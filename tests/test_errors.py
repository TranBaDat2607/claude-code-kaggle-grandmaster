"""`kgkit errors <run>`: where a run fails, for any metric and any kind of competition (kgkit/errors.py)."""

import json

import numpy as np
import pandas as pd
import pytest

from kgkit import cli
from kgkit import errors as ER
from kgkit import metrics as M
from kgkit import textcap as TC
from kgkit import units as U
from kgkit.experiment import Ledger


# ------------------------------------------------------------------------------------------- what a unit costs
def _data(m, n=300, seed=0):
    """Labels and mediocre predictions a metric accepts."""
    rng = np.random.default_rng(seed)
    if m.kind == "ranking":
        y = [[str(v) for v in rng.choice(30, 3, replace=False)] for _ in range(n)]
        p = [[*(t[: rng.integers(0, 3)]), *(str(v) for v in rng.permutation(30)[:12])] for t in y]
        out = [np.empty(n, dtype=object) for _ in range(2)]
        out[0][:], out[1][:] = y, p
        return out
    if m.kind == "mask":
        y = rng.integers(0, 2, n)
        return y, np.where(rng.random(n) < 0.8, y, 1 - y)
    if m.name in ("multilabel_logloss", "mean_col_auc"):
        y = rng.integers(0, 2, (n, 3))
        return y, np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.15, y.shape), 0.01, 0.99)
    if m.kind == "value":
        y = rng.gamma(2, 2, n)
        return y, np.clip(y + rng.normal(0, 1, n), 0.01, None)
    if m.kind == "label":
        k = 2 if m.name in ("f1", "fbeta2") else 4
        y = rng.integers(0, k, n)
        return y, np.where(rng.random(n) < 0.7, y, rng.integers(0, k, n))
    y = rng.integers(0, 2, n)
    return y, np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.2, n), 0.01, 0.99)


@pytest.mark.parametrize("name", [m.name for m in M.list_metrics()])
def test_the_cost_of_a_row_is_what_really_removing_it_gives(name):
    """For every registered metric, so a new one is held to it too: by a formula that agrees with the removal, or by
    the removal itself, which the report then calls a shortlist."""
    m = M.get(name)
    y, p = _data(m)
    cost, loss, how = ER.costs(m, y, p, limit=60)
    assert len(cost) == len(loss) == len(y) and np.isfinite(loss).all()
    rows = np.flatnonzero(np.isfinite(cost))[:60]
    keep, full, real = np.ones(len(y), dtype=bool), m(y, p), []
    for i in rows:
        keep[i] = False
        real.append((m(y[keep], p[keep]) - full) * (1 if m.greater_is_better else -1))
        keep[i] = True
    if how.startswith("shortlist"):
        assert np.allclose(cost[rows], real)
    else:
        assert np.isfinite(cost).all()
        assert np.corrcoef(cost[rows], real)[0, 1] > 0.99 and np.polyfit(real, cost[rows], 1)[0] == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("cols,agg,params", [
    ({"score": 0, "weight": 1}, "mean", {}), ({"num": 0, "den": 1}, "ratio", {}),
    ({"inter": 0, "union": 1}, "iou", {}), ({"inter": 0, "pred": 1, "true": 1}, "dice", {}),
    ({"tp": 1, "fp": 1, "fn": 1}, "fbeta", {"beta": 4}), ({"tp": 1, "fp": 1}, "precision", {}),
    ({"tp": 1, "fn": 1}, "recall", {}),
    ({"tp_a": 1, "fp_a": 1, "fn_a": 1, "tp_b": 1, "fp_b": 1, "fn_b": 1}, "fbeta", {"class_weights": {"a": 1, "b": 3}})])
def test_the_cost_of_a_unit_is_the_aggregate_without_it(cols, agg, params):
    rng = np.random.default_rng(1)
    u = U.make(range(40), counts={c: rng.integers(1, 9, 40) * (0.5 if lo == 0 else 1) for c, lo in cols.items()},
               agg=agg, params=params)
    w = 1 - np.eye(40)
    assert np.allclose(u.without_each(), u.scores(w))
    assert np.allclose(ER.unit_costs(u)[0], u.scores(w) - u.score())


# ------------------------------------------------------------------------------------------- finding groups
def _find(v, attrs, folds=None, cluster=None):
    a, b, _ = ER.split_half(len(v), folds, cluster)
    return ER.find_groups(v, ER.make_bins(attrs), a, b, cluster)


def test_noise_confirms_next_to_nothing():
    """200 tables with no failing group, 47 groups each: the search finds some, the other half confirms almost none."""
    rng = np.random.default_rng(0)
    n = 2000
    attrs = pd.DataFrame({"num1": rng.normal(size=n), "num2": rng.gamma(1, 1, n), "cat": rng.integers(0, 30, n).astype(str),
                          "few": rng.choice(list("abcde"), n), "two": rng.integers(0, 2, n)})
    bins, sides = ER.make_bins(attrs), ER.split_half(n)
    hits = tried = 0
    for _ in range(200):
        sure, _, k = ER.find_groups(rng.exponential(size=n), bins, *sides[:2])
        hits, tried = hits + len(sure), tried + k
    assert tried > 200 * 30 and hits <= 4


def test_a_group_is_found_named_once_and_weighed():
    rng = np.random.default_rng(0)
    n = 3000
    size = rng.gamma(2, 50, n)
    attrs = pd.DataFrame({"size": size, "area": size * 2 + rng.normal(0, 5, n), "other": rng.normal(size=n)})
    v = rng.exponential(size=n) + 0.8 * (size < np.quantile(size, 0.2))
    sure, _, _ = _find(v, attrs)
    assert len(sure) == 1  # size and area are one lead, not two
    assert sure[0]["column"] in ("size", "area") and len(sure[0]["same"]) >= 1
    assert sure[0]["total"] == pytest.approx(0.8 * 0.2 * n, rel=0.25)


def test_rows_of_one_evaluation_group_do_not_count_as_evidence_each():
    """An attribute of whole groups (a site, a prompt), 20 good or bad groups against 20: by rows chance passes for a
    fact again and again; by groups it does not."""
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(40), 50)
    bins = ER.make_bins(pd.DataFrame({"kind": groups % 2}))
    a, b, _ = ER.split_half(2000, cluster=groups)
    by_rows = by_groups = 0
    for _ in range(60):
        v = rng.normal(0, 1, 40)[groups] + rng.normal(0, 0.1, 2000)
        by_rows += len(ER.find_groups(v, bins, a, b)[0])
        by_groups += len(ER.find_groups(v, bins, a, b, groups)[0])
    assert by_rows >= 10 and by_groups <= 1


def test_free_text_and_ids_are_not_groups():
    s = pd.Series([f"text number {i}" for i in range(500)])
    assert ER._bins("text", s) is None
    codes, names = ER._bins("flag", pd.Series([0, 1, None] * 100))
    assert names == ["`flag` = 0.0", "`flag` = 1.0", "`flag` missing"] and set(codes) == {0, 1, 2}


# ------------------------------------------------------------------------------------------- hard is not failing
def test_a_group_the_model_knows_is_uncertain_is_hard_not_failing():
    rng = np.random.default_rng(0)
    n = 6000
    zone = rng.choice(["easy", "fog"], n, p=[0.7, 0.3])
    q = np.where(zone == "fog", rng.uniform(0.4, 0.6, n), rng.choice([0.05, 0.95], n))
    y = (rng.random(n) < q).astype(int)
    for metric in ("auc", "logloss"):
        cost, _, _ = ER.costs(metric, y, q)
        exp = ER.expected_costs(metric, y, q, None, cost, ER.calibrated(y, q))
        attrs = pd.DataFrame({"zone": zone})
        assert [g["name"] for g in _find(cost, attrs)[0]] == ["`zone` = fog"]  # where the points are
        assert not _find(cost - exp, attrs)[0]  # and nothing to fix
    q = rng.uniform(0.02, 0.98, n)  # now both zones use every score, and in the fog they mean less than elsewhere
    y = (rng.random(n) < np.where(zone == "fog", 0.5, q)).astype(int)
    for metric in ("auc", "logloss"):
        cost, _, _ = ER.costs(metric, y, q)
        exp = ER.expected_costs(metric, y, q, None, cost, ER.calibrated(y, q))
        assert [g["name"] for g in _find(cost - exp, attrs)[0]] == ["`zone` = fog"]


def test_expected_costs_of_a_label_metric_average_to_the_real_ones_when_calibrated():
    rng = np.random.default_rng(1)
    q = rng.dirichlet([1.0, 0.7, 0.5], 8000)
    y = (rng.random((8000, 1)) > q.cumsum(1)).sum(1)
    pred = q.argmax(1)
    for metric in ("balanced_accuracy", "f1_macro", "accuracy"):
        cost, _, _ = ER.costs(metric, y, pred)
        exp = ER.expected_costs(metric, y, q, pred, cost, q)
        assert np.corrcoef(cost, exp)[0, 1] > 0.3
        for k in range(3):  # within each predicted class, not only overall
            d = (cost - exp)[pred == k]
            assert abs(d.mean()) < 3.5 * d.std() / len(d) ** 0.5


# ------------------------------------------------------------------------------------------- the command
def _ws(tmp_path, monkeypatch, df, metric, task="tabular", target="target", folds=True):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", metric, "--target", target, "--id-col", "id", "--task", task])
    df.to_csv(tmp_path / "data" / "train.csv", index=False)
    if folds:
        pd.DataFrame({"id": df["id"], "fold": np.arange(len(df)) % 5}).to_csv(tmp_path / "data" / "folds.csv", index=False)
    return tmp_path


def _log(ws, name, pred, score, **kw):
    led = Ledger(ws)
    return led.log(name=name, cv=score, oof=pred, **kw)


def _errors(capsys, *args) -> str:
    capsys.readouterr()
    cli.main(["errors", *args])
    out = capsys.readouterr().out
    out.encode("ascii")  # Windows consoles
    assert TC.size(out.splitlines()) <= TC.LIST_BYTES + 200
    return out


def _binary(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"id": np.arange(n), "x": rng.normal(size=n), "city": rng.choice(list("abcde"), n),
                       "age": rng.uniform(18, 80, n)})
    df["target"] = (rng.random(n) < 1 / (1 + np.exp(-2 * df["x"]))).astype(int)
    p = 1 / (1 + np.exp(-2 * df["x"].to_numpy()))
    return df, p, rng


def _planted(kind):
    """``(frame, metric, predictions, group)`` with one group the model fails on."""
    df, p, rng = _binary()
    n, bad = len(df), (df["city"] == "c").to_numpy()
    if kind == "binary":
        return df, "auc", np.where(bad, 1 - p, p), "`city` = c"
    if kind == "multiclass":
        y = rng.integers(0, 4, n)
        q = np.full((n, 4), 0.1)
        hit = np.where(rng.random(n) < np.where(bad, 0.2, 0.7), y, rng.integers(0, 4, n))
        q[np.arange(n), hit] = 0.7
        return df.assign(target=np.array(list("wxyz"))[y]), "balanced_accuracy", q, "`city` = c"
    y = 3 * df["x"].to_numpy() + rng.normal(size=n)
    if kind == "regression":
        return df.assign(target=y), "rmse", 3 * df["x"].to_numpy() + 2.5 * bad, "`city` = c"
    truth = [[str(v) for v in rng.choice(50, 2, replace=False)] for _ in range(n)]
    pred = np.array([[*(t if rng.random() < (0.1 if b else 0.6) else []), *map(str, rng.integers(50, 99, 5))][:5]
                     for t, b in zip(truth, bad)])
    return df.assign(target=[" ".join(t) for t in truth]), "map@5", pred, "`city` = c"


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression", "ranking"])
def test_a_planted_failure_is_found_from_predictions(tmp_path, monkeypatch, capsys, kind):
    df, metric, pred, want = _planted(kind)
    ws = _ws(tmp_path, monkeypatch, df, metric)
    m = M.get(metric)
    if kind == "multiclass":
        score = m(pd.factorize(df["target"], sort=True)[0], pred.argmax(1))
    elif kind == "ranking":
        score = m([t.split() for t in df["target"]], pred.tolist())
    else:
        score = m(df["target"].to_numpy(), pred)
    _log(ws, "run", pred, score)
    out = _errors(capsys, "0001")
    assert f"1. {want}: " in out and "z " in out and "confirmed" in out
    assert "\n2. `city`" not in out
    worst = pd.read_csv(ws / "work" / "errors" / "0001_run" / "worst.csv")
    assert len(worst) == 50 and worst["cost"].is_monotonic_decreasing and set(worst["id"]) <= set(df["id"])
    assert (worst["city"] == "c").mean() > (0.3 if kind == "ranking" else 0.4)  # 0.2 of the rows
    if kind == "multiclass":
        assert "labels by argmax" in out and "confusions (true -> predicted):" in out and "the model expects" in out


def test_no_failing_group_is_said_plainly(tmp_path, monkeypatch, capsys):
    df, p, _ = _binary()
    ws = _ws(tmp_path, monkeypatch, df, "auc")
    _log(ws, "clean", p, M.score("auc", df["target"], p))
    out = _errors(capsys, "0001")
    assert "no failing group is confirmed" in out and "\n1. " not in out
    assert "never a reason to keep or drop a run" in out


@pytest.mark.parametrize("agg", ["dice", "fbeta"])
def test_small_objects_are_found_from_a_unit_table(tmp_path, monkeypatch, capsys, agg):
    """A segmentation or detection run keeps no OOF: its unit table is enough."""
    rng = np.random.default_rng(0)
    n = 400
    true = rng.integers(20, 1000, n) if agg == "dice" else rng.integers(1, 40, n)
    small = true < np.quantile(true, 0.2)
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": np.arange(n), "target": 0}), agg if agg == "dice" else "f1",
             task="cv", folds=False)
    if agg == "dice":
        hit = np.where(small, 0.2, 0.85) + rng.normal(0, 0.05, n)
        counts = {"inter": (true * hit).round(), "pred": true, "true": true}
        u = U.make([f"img{i}" for i in range(n)], score=2 * counts["inter"] / (2 * true), agg="mean")
        u.cols["weight"] = np.ones(n)
        table = pd.DataFrame({"id": u.ids, "score": u.cols["score"]})
        attrs = pd.DataFrame({"id": u.ids, "object_size": true})
    else:
        tp = rng.binomial(true, np.where(small, 0.15, 0.9))
        table = pd.DataFrame({"id": [f"img{i}" for i in range(n)], "tp": tp, "fp": rng.integers(0, 3, n) + 6 * small,
                              "fn": true - tp})
        attrs = pd.DataFrame({"id": table["id"], "object_size": true})
    table.to_csv("u.csv", index=False)
    attrs.to_csv("attrs.csv", index=False)
    cli.main(["ledger", "add", "seg", "auto", "--units", "u.csv"])
    out = _errors(capsys, "0001", "--attrs", "attrs.csv")
    assert "over 400 units" in out and "1. `" in out
    first = out.split("\n1. ")[1].splitlines()[0]
    assert "size" in first or "objects" in first
    assert ws.joinpath("work/errors/0001_seg/worst.csv").is_file()


def test_matches_are_reported_by_opponent_never_one_by_one(tmp_path, monkeypatch, capsys):
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": [0], "target": [0]}), "accuracy", task="rl", folds=False)
    rng = np.random.default_rng(0)
    rows = U.schedule(["rush", "turtle", "greedy", "random"], games=200)
    for r in rows:
        r["result"] = int(rng.random() < (0.15 if r["opponent"] == "turtle" else 0.7))
    Ledger(ws).log_units("agent", U.matches(rows))
    out = _errors(capsys, "0001")
    assert "1. `opponent` = turtle: 200 matches (25%)" in out and "the even seeds" in out
    worst = pd.read_csv(ws / "work" / "errors" / "0001_agent" / "worst.csv")
    assert list(worst["opponent"][:2]) == ["turtle", "turtle"] and len(worst) == 8 and "id" not in worst


def test_an_optimisation_is_compared_with_the_best_solution_on_file(tmp_path, monkeypatch, capsys):
    ws = _ws(tmp_path, monkeypatch, pd.DataFrame({"id": [0], "target": [0]}), "mae", task="optimization", folds=False)
    led = Ledger(ws)
    ids = [f"inst{i}" for i in range(6)]
    led.log_units("a", U.make(ids, score=[10, 20, 30, 40, 50, 60.0], greater_is_better=False))
    led.log_units("b", U.make(ids, score=[11, 12, 30, 41, 20, 60.0], greater_is_better=False))
    out = _errors(capsys, "0001")
    assert "2 instance(s) have a better solution in another run" in out
    assert out.index("- inst4: 50, best 20 by 0002_b") < out.index("- inst1: 20, best 12 by 0002_b")
    assert "z " not in out and "P 0" not in out  # nothing is tested: the scores are exact
    led.log_units("one", U.make(["only"], score=[3.0], greater_is_better=False))
    assert "one instance: nothing to rank" in _errors(capsys, "0003")


def test_errors_of_other_labels_than_the_scored_ones_are_refused(tmp_path, monkeypatch, capsys):
    df, p, _ = _binary()
    ws = _ws(tmp_path, monkeypatch, df, "f1")
    tuned = M.score("f1", df["target"], (p >= 0.35).astype(int))
    _log(ws, "tuned", p, tuned)
    with pytest.raises(SystemExit, match="not the logged .*--threshold T.*--pred FILE:COL"):
        cli.main(["errors", "0001"])
    assert "threshold 0.35" in _errors(capsys, "0001", "--threshold", "0.35")
    df.assign(lab=(p >= 0.35).astype(int))[["id", "lab"]].to_csv("lab.csv", index=False)
    assert "errors of 0001_tuned: f1" in _errors(capsys, "0001", "--pred", "lab.csv:lab")


def test_a_change_is_told_by_group_and_by_counts_not_unit_by_unit(tmp_path, monkeypatch, capsys):
    df, metric, q, _ = _planted("multiclass")
    ws = _ws(tmp_path, monkeypatch, df, metric)
    y, bad = pd.factorize(df["target"], sort=True)[0], (df["city"] == "c").to_numpy()
    fixed = q.copy()
    rows = np.flatnonzero(bad)[::2]
    fixed[rows] = 0.1
    fixed[rows, y[rows]] = 0.7
    m = M.get(metric)
    _log(ws, "old", q, m(y, q.argmax(1)))
    cli.main(["ledger", "decide", "0001", "baseline"])
    _log(ws, "new", fixed, m(y, fixed.argmax(1)), parent="0001_old")
    out = _errors(capsys, "0002")
    n = int(((q.argmax(1) != y) & (fixed.argmax(1) == y)).sum())
    assert f"vs 0001_old: fixed {n}, broke 0" in out and "helped: `city` = c" in out
    own = float(next(ln for ln in out.splitlines() if ln.startswith("  helped: `city` = c")).split(", ")[1].split(";")[0])
    assert own == pytest.approx(m(y, fixed.argmax(1)) - m(y, q.argmax(1)), rel=0.05)  # the whole gain is this group's
    assert "hurt" not in out and "less than" not in out  # the others stood still: they gained less, they lost nothing
    assert not (ws / "work/errors/0002_new/moved.csv").exists()  # one seed each: which rows moved is luck
    assert "top failing group: unchanged since 0001_old" in out or "top failing group: CHANGED since 0001_old" in out


def test_with_three_seeds_of_both_the_units_every_seed_agrees_on_are_listed(tmp_path, monkeypatch, capsys):
    df, p, rng = _binary(1500)
    ws = _ws(tmp_path, monkeypatch, df, "logloss")
    y = df["target"].to_numpy()
    better = np.clip(p + 0.15 * (2 * y - 1) * (df["x"].to_numpy() > 1), 0.01, 0.99)
    for name, base, parent in (("old", p, None), ("new", better, "0001_old")):
        first = None
        for s in range(3):
            q = np.clip(base + rng.normal(0, 0.01, len(p)), 0.001, 0.999)
            r = _log(ws, f"{name}{s}", q, M.score("logloss", y, q), parent=parent if first is None else None)
            if first is None:
                first = r["id"]
                if name == "old":
                    cli.main(["ledger", "decide", first, "baseline"])
                    Ledger(ws).update(first, name="old")
            else:
                Ledger(ws).update(r["id"], replica_of=first)
    new = next(r["id"] for r in Ledger(ws).records() if r["id"].endswith("new0"))
    old = next(r["id"] for r in Ledger(ws).records() if r["id"].endswith("old0"))
    out = _errors(capsys, new, "--vs", old)
    assert "every seed agrees on" in out
    moved = pd.read_csv(ws / "work" / "errors" / new / "moved.csv")
    assert (moved["gain"][:20] > 0).all() and (df.set_index("id").loc[moved["id"][:20], "x"] > 1).all()
    assert "150 would by chance" in out


def test_seeds_that_agree_no_more_than_chance_give_no_list(tmp_path, monkeypatch, capsys):
    """Three seeds against three agree on one unit in ten when nothing changed: said, and no list to chase."""
    df, p, rng = _binary(1500)
    ws = _ws(tmp_path, monkeypatch, df, "logloss")
    ids = []
    for i in range(6):
        q = np.clip(p + rng.normal(0, 0.01, len(p)), 0.001, 0.999)
        ids.append(_log(ws, f"r{i}", q, M.score("logloss", df["target"], q))["id"])
    for i in (1, 2, 4, 5):
        Ledger(ws).update(ids[i], replica_of=ids[0 if i < 3 else 3])
    out = _errors(capsys, ids[3], "--vs", ids[0])
    assert "would by chance" in out and "The clearest" not in out
    assert not list((ws / "work").rglob("moved.csv"))


def test_a_small_holdout_gives_counts_not_groups(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 60)
    pd.DataFrame({"id": range(60), "label": y, "site": rng.choice(["a", "b"], 60)}).to_csv("hold.csv", index=False)
    cli.main(["init", "demo", "--metric", "accuracy", "--id-col", "id", "--validation", "holdout+lb", "--eval-truth",
              "hold.csv:label"])
    pd.DataFrame({"id": range(60), "p": np.where(rng.random(60) < 0.8, y, 1 - y)}).to_csv("p.csv", index=False)
    cli.main(["ledger", "add", "leg", "auto", "--pred", "p.csv:p"])
    out = _errors(capsys, "0001")
    assert "60 rows are too few to test groups" in out and "wrong: " in out and "\n1. " not in out


def test_vault_rows_never_appear(tmp_path, monkeypatch, capsys):
    """folds.csv keeps the sealed rows' folds; train.csv, and so the report, does not hold them."""
    df, p, _ = _binary()
    ws = _ws(tmp_path, monkeypatch, df, "auc")
    cli.main(["vault", "seal", "--train", "data/train.csv", "--target", "target", "--frac", "0.2"])
    left = pd.read_csv(ws / "data" / "train.csv")
    assert len(left) < len(df)
    q = p[left["id"].to_numpy()]
    _log(ws, "run", q, M.score("auc", left["target"], q))
    capsys.readouterr()
    cli.main(["errors", "0001", "-n", "4000"])
    assert set(pd.read_csv(ws / "work/errors/0001_run/worst.csv")["id"]) <= set(left["id"])


def test_a_run_with_nothing_to_look_at_says_what_to_log(tmp_path, monkeypatch):
    df, _, _ = _binary(200)
    _ws(tmp_path, monkeypatch, df, "auc")
    cli.main(["ledger", "add", "typed", "0.8"])
    with pytest.raises(SystemExit, match="neither OOF predictions nor a unit table.*--units"):
        cli.main(["errors", "0001"])


# ------------------------------------------------------------------------------------------- after a keep
def test_a_keep_names_the_largest_failing_group_and_whether_it_is_new(tmp_path, monkeypatch, capsys):
    df, p, _ = _binary()
    ws = _ws(tmp_path, monkeypatch, df, "auc")
    y, bad = df["target"].to_numpy(), (df["city"] == "c").to_numpy()
    old, new = np.where(bad, 1 - p, p) * 0.999, np.where(df["city"] == "a", 0.5, np.where(bad, p, p))
    for name, q, parent in (("old", np.where(bad | (df["city"] == "a"), 1 - p, p), None), ("new", old, "0001_old")):
        _log(ws, name, q, M.score("auc", y, q), parent=parent)
        if parent is None:
            cli.main(["ledger", "decide", "0001", "baseline"])
    del new
    capsys.readouterr()
    cli.main(["exp", "finish", "0002", "keep", "x", "--change-kind", "features"])
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("errors: "))
    assert "`city` = c" in line and "since 0001_old" in line and "`kgkit errors 0002_new`" in line


def test_the_line_after_a_keep_never_fails_the_decision(tmp_path, monkeypatch, capsys):
    df, p, _ = _binary()
    ws = _ws(tmp_path, monkeypatch, df, "auc")
    for name, q in (("a", 0.5 + 0 * p + 0.001 * df["age"]), ("b", p)):
        _log(ws, name, q, M.score("auc", df["target"], q))
    cli.main(["ledger", "decide", "0001", "baseline"])
    monkeypatch.setattr(ER, "load_case", lambda *a, **k: 1 / 0)
    cli.main(["exp", "finish", "0002", "keep", "x", "--change-kind", "model", "--parent", "0001"])
    out = capsys.readouterr().out
    assert "0002_b: keep" in out and "errors:" not in out
    assert json.loads((ws / ".kaggle-gm" / "ledger.jsonl").read_text().splitlines()[1])["decision"] == "keep"


def test_a_group_that_gained_less_was_not_hurt(tmp_path, monkeypatch, capsys):
    df, metric, q, _ = _planted("multiclass")
    df["city"] = df["city"].replace("c", "{c}")  # a value is the user's text, never a format string
    ws = _ws(tmp_path, monkeypatch, df, metric)
    y, bad = pd.factorize(df["target"], sort=True)[0], (df["city"] == "{c}").to_numpy()
    better = q.copy()
    rows = np.flatnonzero(~bad & (np.arange(len(df)) % 3 == 0))  # better everywhere but in city c
    better[rows] = 0.1
    better[rows, y[rows]] = 0.7
    m = M.get(metric)
    _log(ws, "old", q, m(y, q.argmax(1)), decision="baseline")
    _log(ws, "new", better, m(y, better.argmax(1)), parent="0001_old")
    out = _errors(capsys, "0002")
    assert "broke 0" in out and "  helped less than the rest: `city` = {c}" in out and "hurt" not in out
