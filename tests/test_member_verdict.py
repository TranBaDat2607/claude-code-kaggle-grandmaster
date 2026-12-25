"""Two verdicts (#165): a member or a final is kept by expected gain where the competition resolves small gains (the
resolution check says "ev"), a direction keeps the 2-SE bar. The bar is measured per competition, never fixed:

* the gain is shrunk by an empirical-Bayes prior measured from this competition's own comparisons (tau^2: how much
  true gains spread beyond their noise), then by the best-of-k noise;
* P(gain > 0) must reach p* = floor + (0.977 - floor) / (1 + r): near the floor where one SE moves many ranks (r),
  the 2-SE bar (P 0.977) where it moves none; the floor comes from the user's calibration record (part 5).

The member verdict is never stricter than the 2-SE rule, and bias flags block it first."""

import math

import numpy as np
import pytest

from kgkit import cli
from kgkit import compare as C
from kgkit import evalset as E
from kgkit import resolution as R
from kgkit import state as S
from kgkit.experiment import Ledger

U = 1e-5  # one unit: 1e-5 of AUC


@pytest.fixture(autouse=True)
def _no_calibration_record(tmp_path_factory, monkeypatch):
    """The floor of the bar reads ~/.kaggle-gm/calibration.jsonl: none here."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


def _rows(gains, se):
    return [{"question": "paired", "gain": g, "se": se} for g in gains]


def test_tau2_is_the_spread_of_gains_beyond_their_noise():
    rng = np.random.default_rng(0)
    noise_only = _rows(rng.normal(0, 4 * U, 400), 4 * U)
    assert C.prior_tau2(noise_only) == pytest.approx(0, abs=(2 * U) ** 2)
    real = _rows(rng.normal(0, 10 * U, 400) + rng.normal(0, 4 * U, 400), 4 * U)
    assert math.sqrt(C.prior_tau2(real)) == pytest.approx(10 * U, rel=0.15)
    assert C.prior_tau2(real[:7]) is None  # too few comparisons to measure a prior


def test_the_posterior_shrinks_toward_zero_and_pays_for_the_tries():
    se, gain = 4.36 * U, 4.8 * U  # t 1.1
    wide = C.posterior(gain, se, tau2=(10 * U) ** 2, tries=1)
    assert wide["p_gain"] == pytest.approx(0.84, abs=0.02)
    assert C.posterior(gain, se, tau2=(2 * U) ** 2, tries=1)["p_gain"] < wide["p_gain"]  # gains are mostly noise
    assert C.posterior(gain, se, tau2=(10 * U) ** 2, tries=4)["p_gain"] < wide["p_gain"]  # best of 4
    assert C.posterior(gain, se, tau2=0.0, tries=1)["p_gain"] == 0.5  # nothing real to find: no evidence either way


def test_the_bar_moves_with_the_resolution_and_the_record():
    assert C.p_star(0, 0.6) == pytest.approx(0.977)
    assert C.p_star(15, 0.6) == pytest.approx(0.6 + 0.377 / 16)
    assert C.p_star(15, 0.9) > C.p_star(15, 0.6)
    assert R.calibration_floor() == pytest.approx(0.6)  # no record yet


def _direction(gain, se, decision="INCONCLUSIVE"):
    return {"decision": decision, "gain": gain, "reasons": ["folds: ..."], "flags": [], "tries": 1, "z_needed": 2.0,
            "strength": gain / se}


def test_a_sub_se_member_is_kept_where_small_gains_count():
    se, gain = 4.36 * U, 4.8 * U
    res = {"mode": "ev", "r": 15.0}
    v = C.member_verdict(_direction(gain, se), gain, se, tau2=(10 * U) ** 2, resolution=res, floor=0.6)
    assert v["decision"] == "KEEP" and v["kind"] == "member" and v["mode"] == "ev"
    assert v["p_gain"] > v["p_star"] and v["direction"] == "INCONCLUSIVE"
    assert any(r.startswith("member/final: KEEP") for r in v["reasons"])
    assert any(r.startswith("direction: INCONCLUSIVE") for r in v["reasons"])


def test_threshold_mode_or_no_prior_keeps_the_2_se_bar():
    se, gain = 4.36 * U, 4.8 * U
    off = C.member_verdict(_direction(gain, se), gain, se, tau2=(10 * U) ** 2,
                           resolution={"mode": "threshold", "r": 0.2, "reason": "sparse"}, floor=0.6)
    assert off["decision"] == "INCONCLUSIVE" and off["mode"] == "threshold"
    no_prior = C.member_verdict(_direction(gain, se), gain, se, tau2=None, resolution={"mode": "ev", "r": 15},
                                floor=0.6)
    assert no_prior["decision"] == "INCONCLUSIVE" and any("needs 8 comparisons" in r for r in no_prior["reasons"])


def test_never_stricter_than_the_2_se_rule_and_bias_comes_first():
    se = 4 * U
    keep = C.member_verdict(_direction(9 * U, se, "KEEP"), 9 * U, se, tau2=(1 * U) ** 2,
                            resolution={"mode": "ev", "r": 15}, floor=0.6)
    assert keep["decision"] == "KEEP"  # the shrunk P is low, but the 2-SE rule keeps it
    blocked = C.member_verdict({**_direction(9 * U, se, "BLOCKED")}, 9 * U, se, tau2=(10 * U) ** 2,
                               resolution={"mode": "ev", "r": 15}, floor=0.6)
    assert blocked["decision"] == "BLOCKED"
    lost = C.member_verdict(_direction(-1 * U, se, "DISCARD"), -1 * U, se, tau2=(10 * U) ** 2,
                            resolution={"mode": "ev", "r": 15}, floor=0.6)
    assert lost["decision"] == "DISCARD"


def test_rejudge_recomputes_a_member_keep_with_more_tries():
    se, gain = 4.36 * U, 4.8 * U
    v = C.member_verdict(_direction(gain, se), gain, se, tau2=(10 * U) ** 2, resolution={"mode": "ev", "r": 15},
                         floor=0.6)
    logged = {"decision": v["decision"], "gain": gain, "se": se, "strength": gain / se, "tries": 1,
              "kind": "member", "mode": "ev", "tau2": v["tau2"], "p_star": v["p_star"], "p_gain": v["p_gain"]}
    assert C.rejudge(logged, 1)["decision"] == "KEEP"
    later = C.rejudge(logged, 12)
    assert later["decision"] == "INCONCLUSIVE" and later["p_gain"] < v["p_gain"]


# ----------------------------------------------------------------------------- end to end
@pytest.fixture
def ws(tmp_path, monkeypatch, binary_df):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--metric", "auc", "--target", "target", "--id-col", "id"])
    binary_df.to_csv(tmp_path / "data" / "train.csv", index=False)
    cli.main(["folds", "data/train.csv", "--target", "target", "--id-col", "id", "--out", "data/folds.csv"])
    return tmp_path


SPEC = ["--truth", "data/train.csv:target", "--folds", "data/folds.csv:fold"]


def _pair(ws, binary_df):
    """A baseline, and a run a little better than it: positive, under 2 SE."""
    rng = np.random.default_rng(7)
    signal = (1.5 * binary_df["x1"] - binary_df["x2"]).to_numpy()
    base = signal + rng.normal(0, 2.0, len(signal))
    new = base + 0.003 * signal + rng.normal(0, 0.05, len(signal))  # fold t and CLT z both under 2
    for name, oof in (("base", base), ("new", new)):
        np.save(ws / f"{name}.npy", oof)
        cli.main(["ledger", "import", name, f"{name}.npy", *SPEC])
    cli.main(["ledger", "decide", "0001", "baseline"])


def _prior(ws, spread):
    st = S.load(ws)
    key = Ledger(ws).eval_key()
    rng = np.random.default_rng(1)
    for g in rng.normal(0, spread, 40):
        E.log_comparison(ws, {"new": "x", "base": "y", "eval": key, "question": "paired", "gain": float(g),
                              "se": 1e-4, "decision": "INCONCLUSIVE"})
    return st


def test_ledger_compare_member_prints_both_verdicts_and_logs_the_member_one(ws, binary_df, monkeypatch, capsys):
    _pair(ws, binary_df)
    _prior(ws, 0.05)
    monkeypatch.setattr(R, "check", lambda root, st, recs: {"mode": "ev", "r": 15.0, "reason": "", "untrusted": [],
                                                            "target": {"rank": 12, "score": 0.9, "why": "x"},
                                                            "se": 1e-4, "band": 2e-4, "n_close": 60})
    capsys.readouterr()
    cli.main(["ledger", "compare", "0002", "0001", *SPEC, "--member"])
    out = capsys.readouterr().out
    assert "direction: INCONCLUSIVE" in out and "member/final: KEEP" in out and "Resolution: " in out
    row = E.comparisons(ws)[-1]
    assert row["kind"] == "member" and row["mode"] == "ev" and row["decision"] == "KEEP"
    assert 0 < row["strength"] < 2 and row["p_gain"] >= row["p_star"]
    capsys.readouterr()
    cli.main(["exp", "finish", "0002", "keep", "--member", "--change-kind", "model"])  # reuses the logged member verdict
    assert "against the comparison" not in capsys.readouterr().out
    # a plain comparison of the same pair is a direction: the 2-SE bar, no member line
    cli.main(["ledger", "compare", "0002", "0001", *SPEC])
    out = capsys.readouterr().out
    assert "0002_new vs 0001_base: INCONCLUSIVE" in out and "member/final" not in out


def test_in_threshold_mode_the_member_verdict_is_the_2_se_rule(ws, binary_df, capsys):
    _pair(ws, binary_df)
    _prior(ws, 0.05)
    capsys.readouterr()
    cli.main(["ledger", "compare", "0002", "0001", *SPEC, "--member"])  # no public board: threshold mode
    out = capsys.readouterr().out
    assert "member/final: INCONCLUSIVE" in out and "threshold mode" in out
    assert E.comparisons(ws)[-1]["mode"] == "threshold"
