"""#177: `kgkit eda` describes how the target depends on the features, not only each column's profile.

Each test builds data whose answer is known (a peaked shape, a spike at one value, a pairwise or a three-way signal,
an equation between columns that a synthetic copy breaks) and checks the report finds it.
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from kgkit import eda


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


@pytest.fixture
def shaped():
    """A binary target with a peaked feature, a monotone one, a spike at one value and a rare strong category."""
    rng = np.random.default_rng(0)
    n = 6000
    peak = rng.uniform(-3, 3, n)
    mono = rng.normal(size=n)
    spiky = rng.uniform(0, 10, n)
    at5 = rng.random(n) < 0.08
    spiky[at5] = 5.0
    cat = rng.choice(list("abcde"), n, p=[0.4, 0.3, 0.15, 0.1, 0.05])
    noise = rng.normal(size=n)
    logit = -1.5 + 1.2 * mono + 2.5 * (np.abs(peak) < 1) + 1.8 * (cat == "e") + 2.5 * at5
    y = (rng.random(n) < _sigmoid(logit)).astype(int)
    return pd.DataFrame({"id": np.arange(n), "peak": peak, "mono": mono, "spiky": spiky, "cat": cat,
                         "noise": noise, "y": y})


def _feature(res, name):
    return next(f for f in res["features"] if f["feature"] == name)


def test_target_against_each_feature_finds_shapes_and_spikes(shaped):
    res = eda.signal(shaped, "y", id_col="id")
    assert _feature(res, "peak")["shape"] == "non-monotonic"
    assert _feature(res, "mono")["shape"] == "increasing"
    assert _feature(res, "noise")["shape"] == "flat"
    spikes = _feature(res, "spiky")["spikes"]
    assert [s["value"] for s in spikes] == [5.0]
    assert spikes[0]["inside"] > spikes[0]["around"]
    # a non-monotonic signal that a rank correlation misses still ranks high on the binned, out-of-sample score
    order = [f["feature"] for f in res["features"]]
    assert order.index("peak") < order.index("noise") and order.index("mono") < order.index("noise")
    assert "id" not in order


def test_target_rate_per_category_with_intervals(shaped):
    res = eda.signal(shaped, "y", id_col="id")
    levels = {b["bin"]: b for b in _feature(res, "cat")["bins"]}
    e = levels["e"]
    assert e["lo"] <= e["stat"] <= e["hi"] and e["significant"]
    overall = shaped["y"].mean()
    assert e["lo"] > overall
    md = eda.signal_markdown(res)
    assert "## Target against each feature" in md and "`cat`" in md


def test_a_number_with_few_values_is_ordered():
    """A rating 1-5 is shown in its order and gets a shape, not "levels" sorted by count."""
    rng = np.random.default_rng(6)
    n = 5000
    rating = rng.choice([1, 2, 3, 4, 5], n, p=[0.05, 0.15, 0.5, 0.2, 0.1])
    y = (rng.random(n) < _sigmoid(-2 + 0.8 * rating)).astype(int)
    res = eda.signal(pd.DataFrame({"rating": rating, "y": y}), "y")
    f = _feature(res, "rating")
    assert [b["bin"] for b in f["bins"]] == ["1", "2", "3", "4", "5"]
    assert f["shape"] == "increasing"


def _regression(n, seed, f):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (n, 4))
    df = pd.DataFrame(x, columns=["x1", "x2", "x3", "x4"])
    df["y"] = f(x) + rng.normal(0, 0.05, n)
    return df


@pytest.mark.parametrize("f, verdict", [
    (lambda x: x[:, 0] + np.sin(3 * x[:, 1]), "additive"),
    (lambda x: x[:, 0] * x[:, 1], "pairwise"),
    (lambda x: x[:, 0] * x[:, 1] * x[:, 2], "higher-order"),
], ids=["additive", "pairwise", "higher-order"])
def test_shape_of_the_signal(f, verdict):
    res = eda.signal(_regression(6000, 1, f), "y")
    assert res["shape"]["verdict"] == verdict, res["shape"]
    names = [m["model"] for m in res["shape"]["models"]]
    assert names == ["linear", "depth 1", "depth 2", "deep"]


def test_strongest_interacting_pair():
    rng = np.random.default_rng(2)
    n = 6000
    df = pd.DataFrame(rng.normal(size=(n, 5)), columns=["a", "b", "c", "d", "e"])
    df["y"] = 2 * df["a"] * df["b"] + df["c"] + rng.normal(0, 0.3, n)
    res = eda.signal(df, "y")
    top = res["pairs"][0]
    assert {top["a"], top["b"]} == {"a", "b"} and top["z"] >= 3
    assert all({p["a"], p["b"]} != {"c", "d"} for p in res["pairs"])


def test_value_level_structure_beyond_a_smooth_shape():
    """2000 distinct values with an offset each: a depth-1 model's 255 bins average them away, per-value means
    of its residual find them on the other half; a smooth column does not show up."""
    rng = np.random.default_rng(5)
    n = 20000
    tok = rng.integers(0, 2000, n)
    offset = rng.normal(0, 1, 2000)
    df = pd.DataFrame({"tok": tok.astype(float), "smooth": rng.uniform(0, 1, n)})
    df["y"] = offset[tok] + 2 * df["smooth"] + rng.normal(0, 1, n)
    res = eda.signal(df, "y")
    vals = {v["feature"]: v for v in res["values"]}
    assert "tok" in vals and vals["tok"]["value_z"] >= 3
    assert "smooth" not in vals
    assert any("`tok`: per-value means" in lead for lead in res["leads"])


@pytest.fixture
def with_original():
    """An original dataset where c = a * b exactly, and a synthetic copy that adds noise to c (the noise carries
    signal), clips d at the original's maximum, moves part of e off the original's integer grid and copies 100
    original rows."""
    rng = np.random.default_rng(3)
    m, n = 3000, 6000
    a, b = rng.uniform(1, 5, m), rng.uniform(1, 5, m)
    orig = pd.DataFrame({"a": a, "b": b, "c": a * b, "d": rng.uniform(0, 10, m),
                         "e": rng.integers(0, 21, m).astype(float)})
    orig["y"] = (rng.random(m) < _sigmoid(1.5 * (orig["c"] - 9) / 4)).astype(int)
    a, b = rng.uniform(1, 5, n), rng.uniform(1, 5, n)
    eps = rng.normal(0, 0.1, n)
    off = rng.random(n) < 0.3
    tr = pd.DataFrame({"a": a, "b": b, "c": a * b * np.exp(eps), "d": np.minimum(rng.uniform(0, 12, n), 10.0),
                       "e": rng.integers(0, 21, n) + 0.5 * off})
    tr["y"] = (rng.random(n) < _sigmoid(1.5 * (a * b - 9) / 4 + 12 * eps + 1.5 * off)).astype(int)
    tr = pd.concat([tr, orig.sample(100, random_state=0)], ignore_index=True)
    tr.insert(0, "id", np.arange(len(tr)))
    return tr, orig


def test_relations_from_the_original_and_their_residuals(with_original):
    tr, orig = with_original
    res = eda.signal(tr, "y", id_col="id", original=orig)
    rel = {r["column"]: r for r in res["relations"]}
    assert "c" in rel
    c = rel["c"]
    assert c["r2_ref"] > 0.99 and c["r2_train"] < c["r2_ref"]
    assert c["residual_z"] >= 3
    assert {"a", "b"} <= set(c["terms"])


def test_original_clipping_grid_copies_and_transfer(with_original):
    tr, orig = with_original
    res = eda.signal(tr, "y", id_col="id", original=orig)
    o = res["original"]
    cols = {r["column"]: r for r in o["columns"]}
    assert cols["d"]["at_max%"] > 10 and cols["d"]["orig_at_max%"] < 1
    assert 60 < cols["e"]["on_grid%"] < 80 and cols["e"]["grid_z"] >= 3
    assert o["copies"] == 100
    assert 0 < o["transfer"]["original"] and o["transfer"]["train"] > 0
    md = eda.signal_markdown(res)
    assert "## The original dataset" in md and "## Relations between columns" in md
    leads = "\n".join(res["leads"])
    assert "`d`" in leads and "`e`" in leads and "`c`" in leads


def test_original_with_other_labels_says_so(with_original):
    tr, orig = with_original
    orig = orig.assign(y=orig["y"].map({0: "No", 1: "Yes"}))
    o = eda.signal(tr, "y", id_col="id", original=orig)["original"]
    assert not o["transfer"] and "not train's" in o["note"]
    o = eda.signal(tr, "y", id_col="id", original=orig.drop(columns="y"))["original"]
    assert "no `y` values" in o["note"] and o["columns"]


def test_regression_and_multiclass_targets_run():
    rng = np.random.default_rng(4)
    n = 3000
    df = pd.DataFrame({"x": rng.normal(size=n), "k": rng.choice(list("pqr"), n)})
    df["y"] = np.where(df["x"] > 0.5, "hi", np.where(df["x"] < -0.5, "lo", "mid"))
    res = eda.signal(df, "y")
    assert res["kind"] == "multiclass" and _feature(res, "x")["z"] >= 3
    df["y"] = df["x"] ** 2 + rng.normal(0, 0.1, n)
    res = eda.signal(df, "y")
    assert res["kind"] == "regression" and _feature(res, "x")["shape"] == "non-monotonic"
    assert "## Shape of the signal" in eda.signal_markdown(res)


def test_sample_bounds_the_rows_used(shaped):
    res = eda.signal(shaped, "y", id_col="id", sample=1000)
    assert res["rows"] == 1000 and res["of"] == len(shaped)
    assert "sample of 1,000" in eda.signal_markdown(res)


def test_frozen_folds_split_the_halves(shaped):
    folds = np.arange(len(shaped)) % 4
    res = eda.signal(shaped, "y", id_col="id", folds=folds)
    assert res["halves"] == "folds [0, 2] vs [1, 3]"


def test_cli_full_and_quick(tmp_path, plugin_root, with_original):
    tr, orig = with_original
    tr.to_csv(tmp_path / "train.csv", index=False)
    orig.to_csv(tmp_path / "orig.csv", index=False)
    env = dict(os.environ, PYTHONPATH=str(plugin_root))

    def run(*args):
        r = subprocess.run([sys.executable, "-m", "kgkit", "eda", "train.csv", "--target", "y", "--id-col", "id",
                            *args], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        return (tmp_path / "eda.md").read_text(encoding="utf-8")

    full = run("--original", "orig.csv", "--out", "eda.md")
    assert "## Red flags" in full and "## Shape of the signal" in full and "## The original dataset" in full
    assert "## Leads for the data-detective" in full
    quick = run("--quick", "--out", "eda.md")
    assert "## Red flags" in quick and "## Shape of the signal" not in quick
