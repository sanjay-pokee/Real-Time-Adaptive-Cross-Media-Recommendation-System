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


def _cut_days(frame: pd.DataFrame, val_quantile: float, test_quantile: float) -> tuple[pd.DataFrame, int, int]:
    """The interactions in order, each user's first of every item, and the two days that cut them."""
    frame = frame.sort_values(["user_id", "timestamp", "entity_id"], kind="stable")
    # The first purchase counts: keeping a later repeat would move it past a cut.
    frame = frame.drop_duplicates(subset=["user_id", "entity_id"], keep="first").reset_index(drop=True)
    times = np.sort(frame["timestamp"].to_numpy())
    val_from, test_from = (int(times[int(q * len(times))]) // DAY * DAY for q in (val_quantile, test_quantile))
    if not times[0] < val_from < test_from:
        raise ValueError("the interactions span too few days for a split by date")
    return frame, val_from, test_from


def _day(timestamp: int) -> str:
    return pd.Timestamp(timestamp, unit="s").date().isoformat()


def _last_items(frame: pd.DataFrame, wanted: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each user's last interaction among the wanted ones, and all they had before it."""
    targets = frame[wanted].groupby("user_id", sort=False).tail(1)
    position = frame["user_id"].map(pd.Series(targets.index, index=targets["user_id"]))  # NaN: no target
    return frame[frame.index < position].reset_index(drop=True), targets.reset_index(drop=True)


def split_by_date(frame: pd.DataFrame, val_quantile: float = VAL_QUANTILE, test_quantile: float = TEST_QUANTILE) -> Split:
    frame, val_from, test_from = _cut_days(frame, val_quantile, test_quantile)
    train = frame[frame["timestamp"] < val_from]
    counts = train.groupby("user_id").size()
    warm = frame["user_id"].isin(counts.index[counts >= MIN_TRAIN])
    # An item nobody bought before the first day is unknown to every trained model.
    known = frame["entity_id"].isin(train["entity_id"].unique())
    in_val = (frame["timestamp"] >= val_from) & (frame["timestamp"] < test_from)
    in_test = frame["timestamp"] >= test_from

    val_history, val = _last_items(frame, in_val & warm & known)
    test_history, test = _last_items(frame, in_test & warm & known)

    def share(rows: pd.Series, of: pd.Series) -> float:
        return float((rows & of).sum() / max(1, of.sum()))

    return Split(train.reset_index(drop=True), val_history, val, test_history, test, {
        "split": f"calendar date; train before {_day(val_from)}, validation before {_day(test_from)}, test after; "
                 "target is a user's last item of the period, history everything before it",
        "val_from": _day(val_from), "test_from": _day(test_from), "last_day": _day(frame["timestamp"].max()),
        "train_interactions": len(train), "val_interactions": int(in_val.sum()), "test_interactions": int(in_test.sum()),
        # Left out for every system alike: nothing was known about them on the first day.
        "test_interactions_of_new_users": share(~warm, in_test),
        "test_interactions_with_new_items": share(~known, in_test & warm),
        "last_out_future_share": future_share(frame),
    })


def split_new_items(
    frame: pd.DataFrame, val_quantile: float = VAL_QUANTILE, test_quantile: float = TEST_QUANTILE
) -> tuple[Split, list[str], list[str]]:
    """The other half of ``split_by_date``: only items nobody had touched before the first day.

    Same days, same training data, same users. The target is a user's last such item of the
    period, and the items to choose from are all of them: those that had appeared by the end
    of the validation period for validation, and every one for the test. Returns the split and
    the two lists.
    """
    frame, val_from, test_from = _cut_days(frame, val_quantile, test_quantile)
    train = frame[frame["timestamp"] < val_from]
    counts = train.groupby("user_id").size()
    warm = frame["user_id"].isin(counts.index[counts >= MIN_TRAIN])
    new = ~frame["entity_id"].isin(train["entity_id"].unique())
    in_val = (frame["timestamp"] >= val_from) & (frame["timestamp"] < test_from)
    in_test = frame["timestamp"] >= test_from
    val_history, val = _last_items(frame, in_val & warm & new)
    test_history, test = _last_items(frame, in_test & warm & new)
    for_val, for_test = (sorted(frame.loc[rows, "entity_id"].astype(str).unique()) for rows in (new & in_val, new))
    return Split(train.reset_index(drop=True), val_history, val, test_history, test, {
        "split": f"calendar date, new items; train before {_day(val_from)}, validation before {_day(test_from)}, test after; "
                 "target is a user's last item of the period that no training interaction has, history everything before it",
        "val_from": _day(val_from), "test_from": _day(test_from), "train_interactions": len(train),
        "new_items_validation": len(for_val), "new_items_test": len(for_test),
        "test_interactions_with_new_items": float((new & in_test & warm).sum() / max(1, (in_test & warm).sum())),
    }), for_val, for_test


def future_share(frame: pd.DataFrame) -> float:
    """Of the last-out split's training interactions, the share made after a user's first test
    item, averaged over users: what the models saw from the future."""
    train, _, test = split_train_val_test(frame)
    if test.empty:
        return 0.0
    times = np.sort(train["timestamp"].to_numpy())
    starts = test.groupby("user_id")["timestamp"].min().to_numpy()
    return float(1.0 - np.searchsorted(times, starts, side="right").mean() / len(times))
