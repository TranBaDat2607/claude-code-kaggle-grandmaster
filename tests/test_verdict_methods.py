"""Each decision has a method that fits it, and its verdict says which one: the bootstrap for label metrics over raw
outputs, time blocks for a time series, no resampling where scores are exact, and what the probability leaves out."""

import json

import numpy as np
import pandas as pd
import pytest

from kgkit import cli
from kgkit import compare as C
from kgkit import evalset as E
from kgkit import finalpick as FP
from kgkit import metrics as M
from kgkit import thresholds as T
from kgkit import units as U
from kgkit.experiment import Ledger


# ----------------------------------------------------------------------------- noise formulas of every kind of metric
def _pair(metric, n, rng):
    k = 2 if metric in ("f1", "fbeta2") else 4
    if M.get(metric).kind == "label":
        y = rng.choice(k, n, p=np.arange(k, 0, -1) / (k * (k + 1) / 2))
        a = np.where(rng.random(n) < 0.7, y, rng.integers(0, k, n))
        return y, a, np.where(rng.random(n) < 0.7, a, rng.integers(0, k, n))
    y = rng.normal(size=n)
    a = y + rng.normal(0, 1, n)
    return y, a, a + rng.normal(0, 0.5, n)


@pytest.mark.parametrize("metric", ["balanced_accuracy", "f1", "f1_macro", "f1_weighted", "fbeta2", "mcc", "qwk",
                                    "cohen_kappa", "r2", "pearson", "spearman"])
def test_the_fast_noise_estimate_agrees_with_the_bootstrap(metric):
    y, a, b = _pair(metric, 2500, np.random.default_rng(5))
    fast = C.estimate(y, a, b, metric)
    boot = C.estimate(y, a, b, metric, method="bootstrap", n_boot=400)
    assert fast["method"] == "clt" and fast["gain"] == pytest.approx(boot["gain"])
    assert fast["se"] / boot["se"] == pytest.approx(1, abs=0.13)  # 400 resamples know their own SE to ~4%


def test_spearman_noise_with_heavy_ties_agrees_too():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 2500)
    a = y + rng.normal(0, 1, 2500)
    b = np.round(a + rng.normal(0, 0.5, 2500))
    fast, boot = (C.estimate(y, a, b, "spearman", method=m, n_boot=400) for m in ("clt", "bootstrap"))
    assert fast["se"] / boot["se"] == pytest.approx(1, abs=0.13)


def test_labels_in_several_columns_fall_back_to_the_bootstrap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (1200, 3))
    a, b = (np.where(rng.random(y.shape) < q, y, 1 - y) for q in (0.8, 0.75))
    res = C.estimate(y, a, b, "f1_macro", n_boot=20)
    assert res["method"] == "bootstrap" and any("influence function failed" in c for c in res["caveats"])


# ----------------------------------------------------------------------------- raw outputs -> the labels that were scored
def test_decode_knows_the_usual_shapes():
    y = np.array([0, 1, 2, 1])
    q = np.array([[.7, .2, .1], [.1, .8, .1], [.2, .3, .5], [.6, .3, .1]])
    assert T.decode(y, q)[0].tolist() == [0, 1, 2, 0] and T.decode(y, q)[1] == "argmax"
    assert T.decode(y + 1, q)[0].tolist() == [1, 2, 3, 1]  # classes 1..3
    assert T.decode([0, 1, 1], np.array([.2, .6, .4]))[0].tolist() == [0, 1, 0]
    assert T.decode([0, 1, 1], np.array([.2, .6, .4]), threshold=.3)[0].tolist() == [0, 1, 1]
    assert T.decode([1, 2, 5, 3], np.array([.2, 2.4, 9., 2.6]))[0].tolist() == [1, 2, 5, 3]  # ordinal: rounded, clipped
    assert T.decode(np.eye(2), np.array([[.9, .2], [.4, .8]]))[0].tolist() == [[1, 0], [0, 1]]
    for labels in (np.array([0, 1, 1]), np.array([0., 1., 1.])):  # labels already
        out, how = T.decode([0, 1, 0], labels)
        assert how == "" and out.tolist() == [0, 1, 1]


def test_decoding_is_checked_against_the_logged_score():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    p = np.clip(0.4 * y + rng.uniform(0, 0.6, 1000), 0, 1)
    folds = np.arange(1000) % 5
    scored = M.score("f1", y, (p >= 0.5).astype(int))
    by_fold = float(np.mean([M.score("f1", y[folds == k], (p[folds == k] >= 0.5).astype(int)) for k in range(5)]))
    assert T.decode_as_scored("f1", y, p, scored)[1] == "threshold 0.5"
    assert T.decode_as_scored("f1", y, p, by_fold, folds)[1] == "threshold 0.5"  # logged as the mean of its folds
    with pytest.raises(ValueError, match="threshold 0.5 score .* not the logged"):
        T.decode_as_scored("f1", y, p, scored + 0.01)


def _ws(tmp_path, monkeypatch, df, metric, task="tabular", extra=()):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", metric, "--target", "target", "--id-col", "id", "--task", task, *extra])
    df.to_csv(tmp_path / "data" / "train.csv", index=False)
    pd.DataFrame({"id": df["id"], "fold": np.arange(len(df)) % 5}).to_csv(tmp_path / "data" / "folds.csv", index=False)
    return Ledger(tmp_path)


def _multiclass(n=2000):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, n)

    def proba(quality):
        q = rng.dirichlet(np.ones(3), n) + quality * np.eye(3)[y]
        return q / q.sum(1, keepdims=True)

    return pd.DataFrame({"id": np.arange(n), "target": np.array(["ant", "bee", "cat"])[y]}), y, proba


def _log(led, name, metric, y, q, score=None, **kw):
    lab = q.argmax(1) if q.ndim == 2 else (q >= 0.5).astype(int)
    f = np.arange(len(y)) % 5
    folds = [M.score(metric, y[f == k], lab[f == k]) for k in range(5)]
    return led.log(name=name, cv=M.score(metric, y, lab) if score is None else score, oof=q, fold_scores=folds, **kw)


def test_a_label_metric_over_probabilities_is_compared_row_by_row(tmp_path, monkeypatch, capsys):
    df, y, proba = _multiclass()
    led = _ws(tmp_path, monkeypatch, df, "balanced_accuracy")
    _log(led, "base", "balanced_accuracy", y, proba(0.3), decision="baseline")
    _log(led, "new", "balanced_accuracy", y, proba(0.6), parent="0001_base")
    capsys.readouterr()
    cli.main(["exp", "finish", "0002"])
    out = capsys.readouterr().out
    assert "raw outputs decoded by argmax" in out and "P(better)=" in out and "2000 rows" in out
    assert "influence CLT over 2000 rows and paired t over 5 folds" in out
    row = E.comparisons(tmp_path)[-1]
    assert row["n_units"] == 2000 and row["method"].startswith("clt") and row["k"] == 5


def test_outputs_scored_another_way_are_compared_by_fold_and_it_says_why(tmp_path, monkeypatch, capsys):
    df, y, proba = _multiclass()
    led = _ws(tmp_path, monkeypatch, df, "balanced_accuracy")
    _log(led, "base", "balanced_accuracy", y, proba(0.3), decision="baseline")
    q = proba(0.6)
    _log(led, "tuned", "balanced_accuracy", y, q, score=M.score("balanced_accuracy", y, q.argmax(1)) + 0.02,
         parent="0001_base")
    capsys.readouterr()
    cli.main(["exp", "finish", "0002"])
    out = capsys.readouterr().out
    assert "not the logged" in out and "on the per-fold scores" in out and "P(better)" not in out
    assert "paired t over 5 folds" in out and E.comparisons(tmp_path)[-1]["method"] == "fold-paired t"


# ----------------------------------------------------------------------------- time series
def test_a_time_series_is_compared_in_time_blocks(tmp_path, monkeypatch, capsys):
    """Neighbouring hours err together: by rows an error that drifts passes for a gain, by blocks its SE is honest."""
    rng = np.random.default_rng(0)
    n = 2000
    y = rng.normal(size=n)
    drift = np.repeat(rng.normal(0, 0.4, 40), n // 40)
    order = rng.permutation(n)
    df = pd.DataFrame({"id": np.arange(n), "date": pd.date_range("2026-01-01", periods=n, freq="h"), "target": y})
    df = df.iloc[order].reset_index(drop=True)
    led = _ws(tmp_path, monkeypatch, df, "rmse", "timeseries")
    noise = rng.normal(0, 1, n)
    for name, p in (("base", y + noise), ("new", y + noise + drift)):
        led.log(name=name, cv=M.score("rmse", y, p), oof=p[order], decision="baseline" if name == "base" else None)
    capsys.readouterr()
    compare = ["ledger", "compare", "0002", "0001", "--truth", "data/train.csv:target"]
    cli.main(compare)
    assert "over 50 time blocks (by date)" in capsys.readouterr().out
    blocks = E.comparisons(tmp_path)[-1]["se"]
    cli.main(["config", "task=tabular"])
    cli.main(compare)
    assert blocks > 1.5 * E.comparisons(tmp_path)[-1]["se"]


def test_rows_of_one_time_share_a_block():
    t = np.repeat(np.arange(130), 7)
    b = FP.time_blocks(t, 50)
    assert all(len(set(b[t == v])) == 1 for v in range(130)) and len(set(b.tolist())) == 50


def test_a_short_series_prints_each_period_instead_of_resampling(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"id": np.arange(600), "date": np.repeat([f"2026-0{m}-01" for m in range(1, 7)], 100),
                       "target": rng.normal(size=600)})
    led = _ws(tmp_path, monkeypatch, df, "rmse", "timeseries")
    y = df["target"].to_numpy()
    for name, s in (("base", 1.0), ("new", 0.7)):
        p = y + rng.normal(0, s, 600)
        led.log(name=name, cv=M.score("rmse", y, p), oof=p, decision="baseline" if name == "base" else None)
    (tmp_path / "data" / "folds.csv").unlink()
    capsys.readouterr()
    cli.main(["ledger", "compare", "0002", "0001", "--truth", "data/train.csv:target"])
    out = capsys.readouterr().out
    assert "6 time block(s) (by date) are too few to resample: the gain of each" in out
    assert "improved 6/6" in out and "P(better)" not in out


# ----------------------------------------------------------------------------- exact scores: optimisation
def _instances(ws, a, b, extra=()):
    cli.main(["init", "opt", "--metric", "mae", "--task", "optimization", *extra])
    led = Ledger(ws)
    for name, s in (("a", a), ("b", b)):
        led.log_units(name, U.make([f"i{k}" for k in range(len(s))], score=s, greater_is_better=False),
                      decision="baseline" if name == "a" else None)
    return led


def test_an_optimisation_is_compared_directly_never_resampled(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _instances(tmp_path, [10., 20, 30, 40], [10., 19, 31, 39])
    monkeypatch.setattr(U, "compare", lambda *a, **k: pytest.fail("resampled"))
    capsys.readouterr()
    cli.main(["exp", "finish", "0002"])
    out = capsys.readouterr().out
    assert "0002_b vs 0001_a: KEEP" in out and "instances better 2, worse 1, equal 1" in out and "SE" not in out
    cli.main(["exp", "finish", "0002", "keep", "better tour", "--change-kind", "model"])
    assert Ledger(tmp_path).get("0002")["decision"] == "keep"


def test_an_optimisation_scored_on_hidden_instances_is_resampled(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    base = rng.uniform(10, 50, 60)
    _instances(tmp_path, base, base - rng.uniform(0, 1, 60), ["--code-competition"])
    capsys.readouterr()
    cli.main(["ledger", "compare", "0002", "0001"])
    assert "unit bootstrap over 60 units" in capsys.readouterr().out


def test_two_optimisation_scores_without_instances_are_compared_directly(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "opt", "--metric", "mae", "--task", "optimization"])
    cli.main(["ledger", "add", "a", "72.5"])
    cli.main(["ledger", "add", "b", "71.9"])
    capsys.readouterr()
    cli.main(["ledger", "compare", "0002", "0001"])
    out = capsys.readouterr().out
    assert "0002_b vs 0001_a: KEEP (gain +0.6" in out and "direct comparison" in out


# ----------------------------------------------------------------------------- the line that says what was decided, and how
def test_a_direction_names_its_bar_and_its_method():
    folds = C.compare_folds([.81, .82, .83], [.80, .81, .825])
    boot = {"gain": .009, "se": .003, "z": 3.0, "p_better": .99, "method": "clt", "n_units": 120, "unit": "groups",
            "n_rows": 5000, "seed_noise": False}
    text = C.format_comparison("b", "a", C.verdict(folds, boot, tries=3))
    assert "direction: " in text and "a new baseline needs" in text
    assert "influence CLT over 120 groups and paired t over 3 folds, seed noise NOT included" in text
    assert "P(better)=0.99 without seed noise" in text
    seeded = C.with_seed_noise({**boot, "caveats": []}, {"sd": .001, "df": 2})
    text = C.format_comparison("b", "a", C.verdict(folds, seeded))
    assert "seed noise included" in text and "without seed noise" not in text and "NOT" not in text


def test_a_member_names_probability_bar_method_and_its_assumption():
    v = C.verdict(None, {"gain": 1.0, "se": 1.0, "z": 1.0, "p_better": .84, "method": "bootstrap", "n_units": 900,
                         "unit": "rows", "n_rows": 900, "seed_noise": True})
    out = C.member_verdict(v, 1.0, 1.0, tau2=4.0, resolution={"mode": "ev", "r": 15}, floor=0.55)
    line = next(r for r in out["reasons"] if r.startswith("member/final"))
    assert "KEEP (P(gain>0) " in line and ">= p* " in line
    assert "taking as many ideas to hurt as to help" in line and "bootstrap over 900 rows, seed noise included" in line
    few = C.member_verdict(v, 1.0, 1.0, tau2=None, resolution={"mode": "ev", "r": 15}, floor=0.55, n_prior=3)
    assert any("3 logged, 5 more to go" in r for r in few["reasons"])


def test_seeds_of_one_model_do_not_pass_for_a_gain_once_seed_noise_is_in(tmp_path, monkeypatch, capsys):
    """Resampling rows cannot see that a re-run scores differently: with the measured seed noise, two seeds of one
    pipeline pass the 2-SE bar about as rarely as they should."""
    rng = np.random.default_rng(0)
    n, sd = 3000, 0.02
    y = rng.integers(0, 2, n)
    raw = seeded = 0
    for _ in range(60):
        shared = y + rng.normal(0, 1.2, n)
        a, b = (shared + rng.normal(0, sd) * (2 * y - 1) + rng.normal(0, 0.02, n) for _ in range(2))  # seed luck
        res = C.estimate(y, a, b, "auc")
        slope = M.score("auc", y, shared + 0.01 * (2 * y - 1)) - M.score("auc", y, shared - 0.01 * (2 * y - 1))
        raw += abs(res["z"]) >= 2
        seeded += abs(C.with_seed_noise(res, {"sd": sd * slope / 0.02, "df": 5})["z"]) >= 2
    assert raw >= 25 and seeded <= 8


def test_an_unmeasured_seed_noise_is_said_beside_the_probability(tmp_path, monkeypatch, capsys):
    df, y, proba = _multiclass()
    led = _ws(tmp_path, monkeypatch, df, "accuracy")
    _log(led, "base", "accuracy", y, proba(0.3), decision="baseline")
    _log(led, "new", "accuracy", y, proba(0.32), parent="0001_base")
    capsys.readouterr()
    cli.main(["exp", "finish", "0002"])
    out = capsys.readouterr().out
    assert "without seed noise" in out and "kgkit ledger seed-noise" in out
    assert json.loads((tmp_path / ".kaggle-gm" / "comparisons.jsonl").read_text().splitlines()[-1])["new"] == "0002_new"


# ----------------------------------------------------------------------------- scan slices uses the same engine
def test_scan_slices_reads_class_probabilities(tmp_path, monkeypatch, capsys):
    df, y, proba = _multiclass(3000)
    rng = np.random.default_rng(1)
    df["site"] = rng.choice(["n", "s", "e", "w"], 3000)
    q = proba(0.9)
    bad = (df["site"] == "s").to_numpy()
    q[bad] = np.roll(q[bad], 1, axis=1)  # confident and wrong at one site
    led = _ws(tmp_path, monkeypatch, df, "logloss")
    led.log(name="m", cv=M.score("logloss", y, q), oof=q)
    capsys.readouterr()
    cli.main(["scan", "slices", "data/train.csv", "--oof", "0001"])
    out = capsys.readouterr().out
    assert "the model fails on `site` = s" in out and "`site` = n" not in out


def test_a_run_added_with_class_probabilities_is_scored_as_labels_and_stored_as_probabilities(tmp_path, monkeypatch, capsys):
    df, y, proba = _multiclass()
    led = _ws(tmp_path, monkeypatch, df, "accuracy")
    q = proba(0.5)
    pd.DataFrame({"id": df["id"], "a": q[:, 0], "b": q[:, 1], "c": q[:, 2]}).to_csv("p.csv", index=False)
    capsys.readouterr()
    cli.main(["ledger", "add", "m", "auto", "--pred", "p.csv:a,b,c", "--truth", "data/train.csv:target", "--folds",
              "data/folds.csv:fold"])
    assert "decoded by argmax" in capsys.readouterr().out
    rec = led.get("0001")
    assert rec["cv"] == pytest.approx(M.score("accuracy", y, q.argmax(1))) and len(rec["fold_scores"]) == 5
    assert led.load_oof("0001").shape == (2000, 3)
