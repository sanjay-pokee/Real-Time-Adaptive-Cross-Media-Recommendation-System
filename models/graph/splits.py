"""How a benchmark's interactions become training, validation and test data.

``last-out`` is the split of the paper: every user's last items are held out. It keeps each
user's own order, but the cut falls on a different day for every user, so the models learn
from purchases other people made after a user's test items (``future_share`` measures it).

``date`` cuts everybody at the same two calendar days. Models are trained on what happened
before the first, tuned on the period between them and tested on the period after the second.
In each period a user's target is their last item, and the history is everything they
bought before it: the models stay as they were on the first day, while the user's profile
keeps up, as in the running system. Periods, target and history follow Gusak et al., "Time
to Split" (RecSys 2025), who find that taking the last item agrees with replaying every item
of the period, and that taking the first one does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.graph.evaluate_hybrid_ablation import split_train_val_test

SPLITS = ("last-out", "date")
VAL_QUANTILE, TEST_QUANTILE = 0.8, 0.9  # share of all interactions before each day
MIN_TRAIN = 2  # training items an evaluated user needs, as in the last-out split
DAY = 86400


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    val_history: pd.DataFrame  # what a user had when the validation item was chosen
    val: pd.DataFrame
    test_history: pd.DataFrame
    test: pd.DataFrame
    about: dict  # goes into the report; "split" says in words how the data was cut


def split_interactions(frame: pd.DataFrame, how: str = "last-out") -> Split:
    if how == "last-out":
        train, val, test = split_train_val_test(frame)
        return Split(train, train, val, pd.concat([train, val]), test, {
            "split": "chronological per user; last 2 positives test, previous 1 validation, rest train",
        })
    if how == "date":
        return split_by_date(frame)
    raise ValueError(f"unknown split {how!r}; expected one of {SPLITS}")


def split_by_date(frame: pd.DataFrame, val_quantile: float = VAL_QUANTILE, test_quantile: float = TEST_QUANTILE) -> Split:
    frame = frame.sort_values(["user_id", "timestamp", "entity_id"], kind="stable")
    # The first purchase counts: keeping a later repeat would move it past a cut.
    frame = frame.drop_duplicates(subset=["user_id", "entity_id"], keep="first").reset_index(drop=True)
    times = np.sort(frame["timestamp"].to_numpy())
    val_from, test_from = (int(times[int(q * len(times))]) // DAY * DAY for q in (val_quantile, test_quantile))
    if not times[0] < val_from < test_from:
        raise ValueError("the interactions span too few days for a split by date")

    train = frame[frame["timestamp"] < val_from]
    counts = train.groupby("user_id").size()
    warm = frame["user_id"].isin(counts.index[counts >= MIN_TRAIN])
    # An item nobody bought before the first day is unknown to every trained model.
    known = frame["entity_id"].isin(train["entity_id"].unique())
    in_val = (frame["timestamp"] >= val_from) & (frame["timestamp"] < test_from)
    in_test = frame["timestamp"] >= test_from

    def last_item(period: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Each user's last known item of the period, and all they bought before it."""
        targets = frame[period & warm & known].groupby("user_id", sort=False).tail(1)
        position = frame["user_id"].map(pd.Series(targets.index, index=targets["user_id"]))  # NaN: no target
        return frame[frame.index < position].reset_index(drop=True), targets.reset_index(drop=True)

    val_history, val = last_item(in_val)
    test_history, test = last_item(in_test)

    def share(rows: pd.Series, of: pd.Series) -> float:
        return float((rows & of).sum() / max(1, of.sum()))

    def day(timestamp: int) -> str:
        return pd.Timestamp(timestamp, unit="s").date().isoformat()

    return Split(train.reset_index(drop=True), val_history, val, test_history, test, {
        "split": f"calendar date; train before {day(val_from)}, validation before {day(test_from)}, test after; "
                 "target is a user's last item of the period, history everything before it",
        "val_from": day(val_from), "test_from": day(test_from), "last_day": day(times[-1]),
        "train_interactions": len(train), "val_interactions": int(in_val.sum()), "test_interactions": int(in_test.sum()),
        # Left out for every system alike: nothing was known about them on the first day.
        "test_interactions_of_new_users": share(~warm, in_test),
        "test_interactions_with_new_items": share(~known, in_test & warm),
        "last_out_future_share": future_share(frame),
    })


def future_share(frame: pd.DataFrame) -> float:
    """Of the last-out split's training interactions, the share made after a user's first test
    item, averaged over users: what the models saw from the future."""
    train, _, test = split_train_val_test(frame)
    if test.empty:
        return 0.0
    times = np.sort(train["timestamp"].to_numpy())
    starts = test.groupby("user_id")["timestamp"].min().to_numpy()
    return float(1.0 - np.searchsorted(times, starts, side="right").mean() / len(times))
