import json

from scripts.build_journal_comparison import PAPER, build, load_reports, ordered

LABELS = ["none", "S", "E", "G", "K", "S+E", "S+E+G+K"]


def report(graph, kg, seed, g, k, full, encoder="sentence-transformers/all-MiniLM-L6-v2"):
    values = {"none": 0.01, "S": 0.02, "E": 0.012, "G": g, "K": k, "S+E": 0.021, "S+E+G+K": full}
    return {
        "protocol": {"graph_scoring": graph, "kg_mode": kg, "encoder": encoder, "seed": seed},
        "graph": {"users": 100, "items": 50},
        "factorial": {
            "order": LABELS,
            "results": {c: {"ndcg@20": v, "recall@20": 2 * v} for c, v in values.items()},
            "weights": {c: {"sem": 1.0} for c in LABELS},
        },
    }


def write(folder, name, data):
    (folder / name).write_text(json.dumps(data), encoding="utf-8")


def test_groups_by_settings_not_file_name(tmp_path):
    write(tmp_path, "movies_and_tv_ablation.json", report("cosine", "overlap", 42, 0.010, 0.004, 0.020))
    write(tmp_path, "movies_and_tv_ablation_dot.txt", report("dot", "overlap", 42, 0.020, 0.004, 0.030))
    write(tmp_path, "movies_and_tv_ablation_dot_seed43.json", report("dot", "overlap", 43, 0.022, 0.004, 0.032))
    write(tmp_path, "notes.json", {"factorial": {}})
    grouped = load_reports(tmp_path)
    assert set(grouped) == {"movies_and_tv"}
    dot = grouped["movies_and_tv"][("dot", "overlap", "all-MiniLM-L6-v2")]
    assert [r["_seed"] for r in dot] == [42, 43]


def test_paper_first_and_change_against_it(tmp_path):
    write(tmp_path, "health_and_household_ablation_dot_kgtyped.json", report("dot", "typed", 42, 0.018, 0.009, 0.023))
    write(tmp_path, "health_and_household_ablation.json", report("cosine", "overlap", 42, 0.006, 0.015, 0.0125))
    grouped = load_reports(tmp_path)
    assert ordered(grouped["health_and_household"])[0] == PAPER
    text = build(tmp_path)
    paper_row = next(line for line in text.splitlines() if "(paper)" in line and line.startswith("| cosine"))
    typed_row = next(line for line in text.splitlines() if line.startswith("| dot LightGCN, typed KG | 1"))
    assert "| -- |" in paper_row
    assert "+200%" in typed_row and "-40%" in typed_row and "+84%" in typed_row


def test_seeds_give_mean_and_spread(tmp_path):
    for seed, full in ((42, 0.030), (43, 0.032)):
        write(tmp_path, f"industrial_and_scientific_ablation_dot_s{seed}.json", report("dot", "overlap", seed, 0.02, 0.02, full))
    assert "0.0310 ± 0.0014" in build(tmp_path)


def test_reproduction_check_against_published(tmp_path):
    published = tmp_path / "published"
    published.mkdir()
    write(published, "movies_and_tv_ablation.json", report("cosine", "overlap", 42, 0.010, 0.004, 0.020))
    journal = tmp_path / "journal"
    journal.mkdir()
    write(journal, "movies_and_tv_ablation.json", report("cosine", "overlap", 42, 0.010, 0.004, 0.020))
    write(journal, "movies_and_tv_ablation_dot.json", report("dot", "overlap", 42, 0.020, 0.004, 0.030))
    text = build(journal, published)
    assert "matches the published" in text and "to 0.0e+00 NDCG@20" in text
    assert "combinations without G or K differ by at most 0.0e+00" in text


def test_reference_is_one_setting_away():
    from scripts.build_journal_comparison import reference_of

    have = {PAPER, ("dot", "overlap", PAPER[2]), ("dot", "typed", PAPER[2]), ("dot", "typed", "bge-small-en-v1.5")}
    assert reference_of(("dot", "overlap", PAPER[2]), have) == ("graph", PAPER)
    assert reference_of(("dot", "typed", PAPER[2]), have) == ("kg", ("dot", "overlap", PAPER[2]))
    assert reference_of(("dot", "typed", "bge-small-en-v1.5"), have) == ("encoder", ("dot", "typed", PAPER[2]))
    assert reference_of(PAPER, have) is None
    people = ("dot", "typed+people", PAPER[2])
    assert reference_of(people, have | {people}) == ("kg", ("dot", "typed", PAPER[2]))
    # Without the plain typed run, the people-aware graph is compared with the overlap one.
    assert reference_of(people, {PAPER, ("dot", "overlap", PAPER[2]), people}) == ("kg", ("dot", "overlap", PAPER[2]))


def test_people_entities_are_their_own_variant(tmp_path):
    typed = report("dot", "typed", 42, 0.02, 0.008, 0.028)
    people = report("dot", "typed", 42, 0.02, 0.012, 0.030)
    people["protocol"]["kg_entities"] = "people"
    write(tmp_path, "movies_and_tv_ablation_dot_kgtyped.json", typed)
    write(tmp_path, "movies_and_tv_ablation_dot_kgtyped_people.json", people)
    variants = load_reports(tmp_path)["movies_and_tv"]
    assert set(variants) == {("dot", "typed", PAPER[2]), ("dot", "typed+people", PAPER[2])}
    assert "| dot LightGCN, typed KG with people | 1 |" in build(tmp_path)


def test_paired_tests_from_saved_per_user_scores(tmp_path):
    import numpy as np

    from models.graph.evaluate_hybrid_ablation import COMBINATION_PREFIX, save_per_user

    rng = np.random.default_rng(0)
    users = [f"u{i:03d}" for i in range(200)]
    base = rng.random(200).astype(np.float32) * 0.05
    lift = base + 0.01  # every user better

    def scores(full, g):
        per = {}
        for label in LABELS:
            values = full if label == "S+E+G+K" else g if label == "G" else base
            per[COMBINATION_PREFIX + label] = {"ndcg@20": values, "recall@20": values}
        per["Hybrid (tuned)"] = {"ndcg@20": full, "recall@20": full}  # not a combination: not saved
        return per

    folder = tmp_path / "journal"
    folder.mkdir()
    write(folder, "movies_and_tv_ablation.json",
          report("cosine", "overlap", 42, float(base.mean()), 0.004, float(base.mean())))
    write(folder, "movies_and_tv_ablation_dot.json",
          report("dot", "overlap", 42, float(lift.mean()), 0.004, float(lift.mean())))
    per_user = tmp_path / "peruser"
    save_per_user(per_user / "movies_and_tv_ablation_peruser.npz", users, scores(base, base))
    # The dot run lists its users in another order: pairing must go by id.
    order = rng.permutation(200)
    save_per_user(per_user / "movies_and_tv_ablation_dot_peruser.npz", [users[i] for i in order],
                  scores(lift[order], lift[order]))
    with np.load(per_user / "movies_and_tv_ablation_dot_peruser.npz") as stored:
        assert "ndcg20_S+E+G+K" in stored.files and "ndcg20_Hybrid (tuned)" not in stored.files

    text = build(folder, per_user=per_user)
    rows = [line for line in text.splitlines() if line.startswith("| Movies & TV | LightGCN scoring")]
    assert len(rows) == 2  # G alone and the full hybrid
    assert all("200 / 0" in row for row in rows)
    assert all(float(row.rsplit("|", 2)[-2]) < 1e-30 for row in rows)
    assert "differs from the report" not in text


def _save_scores(path, users, full, other):
    """Per-user file where the full hybrid scores ``full`` and every other combination ``other``."""
    from models.graph.evaluate_hybrid_ablation import COMBINATION_PREFIX, save_per_user

    save_per_user(path, users, {
        COMBINATION_PREFIX + label: {"ndcg@20": full if label == "S+E+G+K" else other,
                                     "recall@20": full if label == "S+E+G+K" else other}
        for label in LABELS
    })


def test_per_user_files_come_from_the_first_folder_holding_them(tmp_path):
    import numpy as np

    from scripts.build_journal_comparison import load_per_user

    users = [f"u{i}" for i in range(5)]
    first, second = tmp_path / "a", tmp_path / "b"
    _save_scores(first / "movies_and_tv_ablation_peruser.npz", users, np.ones(5, np.float32), np.ones(5, np.float32))
    _save_scores(second / "movies_and_tv_ablation_peruser.npz", users, np.zeros(5, np.float32), np.zeros(5, np.float32))
    _save_scores(second / "movies_and_tv_ablation_dot_peruser.npz", users, np.zeros(5, np.float32), np.zeros(5, np.float32))
    paper = load_per_user([first, second], {"_file": "movies_and_tv_ablation.json"})
    assert paper["ndcg20_S+E+G+K"].sum() == 5
    assert load_per_user([first, second], {"_file": "movies_and_tv_ablation_dot.json"}) is not None
    assert load_per_user([first], {"_file": "movies_and_tv_ablation_dot.json"}) is None


def test_paired_tests_repeat_at_every_seed(tmp_path):
    import numpy as np

    rng = np.random.default_rng(1)
    users = [f"u{i:03d}" for i in range(200)]
    folder, seed42, seeds = tmp_path / "journal", tmp_path / "s42", tmp_path / "s4x"
    folder.mkdir()
    for seed in (42, 43):
        base = rng.random(200).astype(np.float32) * 0.05
        lift = base + 0.01  # the dot run is better for every user at both seeds
        tag = "" if seed == 42 else f"_seed{seed}"
        write(folder, f"movies_and_tv_ablation{tag}.json",
              report("cosine", "overlap", seed, float(base.mean()), 0.004, float(base.mean())))
        write(folder, f"movies_and_tv_ablation_dot{tag}.json",
              report("dot", "overlap", seed, float(lift.mean()), 0.004, float(lift.mean())))
        where = seed42 if seed == 42 else seeds
        _save_scores(where / f"movies_and_tv_ablation{tag}_peruser.npz", users, base, base)
        _save_scores(where / f"movies_and_tv_ablation_dot{tag}_peruser.npz", users, lift, base)
    text = build(folder, per_user=[seed42, seeds])
    rows = [line for line in text.splitlines() if line.startswith("| Movies & TV | LightGCN scoring") and "| 42, 43 |" in line]
    assert len(rows) == 2
    full = next(row for row in rows if "| S+E+G+K |" in row)
    assert "higher at every seed, p < 0.05 at 2 of 2" in full
    alone = next(row for row in rows if "| G |" in row)
    assert "identical at every seed" in alone  # this fixture saves G unchanged
    assert "not tested across seeds" not in text
    # A seed without its per-user file is reported, not silently skipped.
    (seeds / "movies_and_tv_ablation_dot_seed43_peruser.npz").unlink()
    assert "a seed has no per-user file, not tested across seeds" in build(folder, per_user=[seed42, seeds])
