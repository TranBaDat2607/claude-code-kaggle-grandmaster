"""Scans (``kgkit scan``): broad, cheap checks that return ranked anomalies for the data-detective to explain. Each
planted problem must come out on top; clean data must give no high anomaly; a slice that only looks bad on the
folds it was found on is not reported."""

import numpy as np
import pandas as pd
import pytest

from kgkit import cli
from kgkit import scans as SC


def _clean(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    cat = rng.choice(list("abcde"), size=n)
    logit = 1.5 * x1 - x2 + (cat == "a") * 1.0
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    df = pd.DataFrame({"id": np.arange(n), "x1": x1, "x2": x2, "cat": cat, "grp": rng.integers(0, 300, size=n),
                       "target": y})
    folds = rng.permutation(np.arange(n) % 5)
    return df, folds, p


def _high(anoms):
    return [a for a in anoms if a["level"] == "high"]


def test_clean_data_gives_no_high_anomaly():
    df, folds, p = _clean()
    test = _clean(500, seed=1)[0].drop(columns="target").assign(id=lambda d: d["id"] + 10_000)
    anoms = SC.run(SC.SCANS, df, test, target="target", id_col="id", folds=folds, oof=p)
    assert _high(anoms) == [], _high(anoms)


def test_order_finds_an_id_sorted_by_target():
    df, _, _ = _clean()
    df = df.sort_values("target", kind="stable").reset_index(drop=True)
    df["id"] = np.arange(len(df))  # ids handed out after sorting by the label
    top = SC.order(df, "target", "id")[0]
    assert top["level"] == "high" and top["scan"] == "order" and "id" in top["what"]


def test_dupes_finds_train_test_copies_and_conflicting_labels():
    df, _, _ = _clean()
    test = df.sample(300, random_state=0).drop(columns="target").assign(id=lambda d: d["id"] + 10_000)
    conflict = df.iloc[:40].copy()
    conflict["target"] = 1 - conflict["target"]
    conflict["id"] = conflict["id"] + 50_000
    train = pd.concat([df, conflict], ignore_index=True)
    anoms = SC.dupes(train, test, "target", "id")
    whats = " | ".join(a["what"] for a in _high(anoms))
    assert "test" in whats and "conflicting" in whats
    copies = next(a for a in anoms if "test" in a["what"])
    assert "300" in copies["evidence"]


def test_entities_finds_a_hidden_group_that_shares_labels():
    rng = np.random.default_rng(2)
    n_users = 250
    user_rate = rng.random(n_users)
    user = rng.integers(0, n_users, size=2000)
    df = pd.DataFrame({"id": np.arange(2000), "user": user, "x": rng.normal(size=2000),
                       "target": (rng.random(2000) < user_rate[user]).astype(int)})
    test = pd.DataFrame({"id": np.arange(500) + 9000, "user": rng.integers(0, n_users, size=500),
                         "x": rng.normal(size=500)})
    top = SC.entities(df, test, "target", "id")[0]
    assert top["level"] == "high" and "user" in top["what"]
    assert "test" in top["evidence"]  # how many test rows belong to entities seen in train


def test_missing_finds_missingness_that_predicts_the_target():
    df, _, _ = _clean()
    rng = np.random.default_rng(3)
    df["income"] = rng.normal(size=len(df))
    df.loc[(df["target"] == 1) & (rng.random(len(df)) < 0.6), "income"] = np.nan
    top = SC.missing(df, None, "target", "id")[0]
    assert top["level"] == "high" and "income" in top["what"]


def test_missing_finds_a_train_test_gap():
    df, _, _ = _clean()
    test = df.drop(columns="target").iloc[:500].copy()
    test.loc[test.index[:250], "x2"] = np.nan  # half missing in test, never in train
    anoms = SC.missing(df, test, "target", "id")
    assert any(a["level"] == "high" and "x2" in a["what"] and "test" in a["what"] for a in anoms)


def test_stability_finds_a_feature_that_flips_across_folds():
    df, folds, _ = _clean()
    rng = np.random.default_rng(4)
    sign = np.where(folds < 3, 1.0, -1.0)  # the relation holds in folds 0-2, reverses in 3-4
    df["flip"] = sign * (df["target"] - 0.5) + rng.normal(0, 0.5, len(df))
    top = SC.stability(df, "target", folds, "id")[0]
    assert top["level"] == "high" and "flip" in top["what"]


def test_slices_finds_a_confirmed_bad_slice():
    df, folds, p = _clean()
    bad = (df["cat"] == "c").to_numpy()
    oof = p.copy()
    oof[bad] = 1 - oof[bad]  # the model gets slice cat=c wrong on every fold
    top = SC.slices(df, "target", oof, folds, "id")[0]
    assert top["level"] == "high" and "cat" in top["what"] and "c" in top["what"]
    assert "confirmed" in top["evidence"]


def test_slices_drops_a_slice_bad_only_where_it_was_found():
    """Searching many slices finds chance patterns: one bad on the discovery folds only is never reported."""
    df, folds, p = _clean()
    bad = (df["cat"] == "c").to_numpy() & np.isin(folds, SC.discovery_folds(folds))
    oof = p.copy()
    oof[bad] = 1 - oof[bad]
    assert not [a for a in SC.slices(df, "target", oof, folds, "id") if "cat = c" in a["what"]]


def test_report_ranks_and_says_what_to_do():
    df, _, _ = _clean()
    df = df.sort_values("target", kind="stable").reset_index(drop=True)
    df["id"] = np.arange(len(df))
    text = SC.report(SC.run(["order"], df, None, target="target", id_col="id"))
    assert text.startswith("# Scan") and "| high |" in text and "kgkit findings add" in text


def test_cli_scan_all_with_workspace_defaults(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    df, _, _ = _clean()
    df = df.sort_values("target", kind="stable").reset_index(drop=True)
    df["id"] = np.arange(len(df))
    df.to_csv(tmp_path / "data" / "train.csv", index=False)
    df.drop(columns="target").iloc[:300].assign(id=lambda d: d["id"] + 10_000).to_csv(
        tmp_path / "data" / "test.csv", index=False)
    cli.main(["folds", "data/train.csv", "--target", "target", "--id-col", "id", "--out", "data/folds.csv"])
    capsys.readouterr()
    cli.main(["scan", "all", "data/train.csv", "--test", "data/test.csv", "--out", "work/scan.md"])
    out = capsys.readouterr().out
    assert "order" in out and (tmp_path / "work" / "scan.md").is_file()
    with pytest.raises(SystemExit, match="unknown scan"):
        cli.main(["scan", "vibes", "data/train.csv"])


def test_scan_calls_are_pre_approved():
    from kgkit import permissions as PM

    assert "Bash(kgkit scan *)" in PM.rules()


def test_order_checks_every_id_like_column_not_only_the_declared_id():
    df, _, _ = _clean()
    rank = df.sort_values("target", kind="stable").index
    df["record_no"] = 0
    df.loc[rank, "record_no"] = np.arange(len(df)) + 100_000  # numbered class by class
    top = SC.order(df, "target", "id")[0]
    assert top["level"] == "high" and "record_no" in top["what"]


def test_dupes_ignore_id_like_columns_when_matching_rows():
    """A copied row keeps its own running number: rows are copies when every other column is equal."""
    df, _, _ = _clean()
    df["record_no"] = np.arange(len(df)) + 100_000
    test = df.drop(columns="target").sample(50, random_state=1).copy()
    test["id"] += 10_000
    test["record_no"] += 50_000
    copies = next(a for a in SC.dupes(df, test, "target", "id") if "test" in a["what"])
    assert copies["level"] == "high" and "50 of 50" in copies["evidence"]


@pytest.mark.parametrize("spec, want", [
    ("data/folds.csv", ("data/folds.csv", "fold")),
    ("data/folds.csv:k", ("data/folds.csv", "k")),
    ("C:\\ws\\data\\folds.csv", ("C:\\ws\\data\\folds.csv", "fold")),  # a Windows path: the drive is not a column
    ("C:\\ws\\data\\folds.csv:fold", ("C:\\ws\\data\\folds.csv", "fold")),
    ("C:/ws/data/folds.csv", ("C:/ws/data/folds.csv", "fold")),
])
def test_folds_spec_keeps_a_windows_drive_in_the_path(spec, want):
    assert SC.folds_spec(spec) == want
