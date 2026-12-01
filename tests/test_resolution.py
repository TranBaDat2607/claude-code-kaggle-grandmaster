"""The resolution check (#165): can this competition's CV resolve gains below the 2-SE bar, and do such gains move
ranks near the target? Small gains count only where the leaderboard is dense around the target rank (a medal
cut-off, or `target_rank`) relative to the paired SE, and the CV is trusted (no strong train/test shift, an
evaluation set large enough, CV that tracks the public board). Everywhere else: threshold mode."""

import ast
import datetime as dt
import sys

import pytest

from kgkit import cli
from kgkit import evalset as E
from kgkit import finals as FN
from kgkit import resolution as R
from kgkit import state as S


@pytest.fixture
def ws(tmp_path):
    st = S.CompetitionState(slug="pg", metric="auc", deadline=(dt.date.today() + dt.timedelta(days=20)).isoformat())
    st.save(tmp_path)
    return tmp_path, st


def _board(root, step, n=1000, private=False):
    """A board of ``n`` teams, ``step`` apart: 0.97, 0.97 - step, ..."""
    scores = [round(0.97 - i * step, 7) for i in range(n)]
    data = {"leaderboard": {"team": "us", "shown": {"scores": scores, "ranks": [], "complete": True}},
            "scored": [{"private_score": 0.9 if private else None}]}
    assert FN.save_board(root, "pg", data)
    return scores


def _noise(root, se=1e-5, n_units=700_000, k=5):
    for _ in range(k):
        E.log_comparison(root, {"question": "paired", "eval": E.current_key(root, S.load(root)), "se": se,
                                "method": "bootstrap", "unit": "rows", "n_units": n_units})


def _recs(ours, n=8, rho=1):
    """Honest records whose CV tracks the public board (rho 1) or runs against it (rho -1); the best public is
    ``ours``."""
    out = []
    for i in range(n):
        lb = ours - (n - 1 - i) * 1e-4
        cv = 0.95 + (i if rho > 0 else n - i) * 1e-4
        out.append({"id": f"{i + 1:04d}_m", "cv": cv, "lb_public": lb, "tags": []})
    return out


def test_a_dense_board_near_the_next_cut_off_lets_small_gains_count(ws):
    root, st = ws
    scores = _board(root, 2e-6)
    _noise(root)
    res = R.check(root, st, _recs(scores[29]))  # rank 30: the next cut-off above is gold (rank 12 of 1,000)
    assert res["mode"] == "ev" and res["target"]["rank"] == 12 and res["target"]["why"] == "the gold cut-off"
    assert res["n_close"] == 21 and res["r"] == pytest.approx(21 / 4)  # teams within +/-2 SE, per SE moved
    line = R.line(res)
    assert line.startswith("Resolution: small gains count here") and "rank 12 (the gold cut-off)" in line


def test_a_sparse_board_is_threshold_mode(ws):
    root, st = ws
    scores = _board(root, 1e-4)
    _noise(root)
    res = R.check(root, st, _recs(scores[29]))
    assert res["mode"] == "threshold" and res["r"] < 1
    assert "below what this competition can resolve" in R.line(res) and "3 team(s) within +/-0.0001" in R.line(res)  # the band: one unit Kaggle shows


@pytest.mark.parametrize("why, setup", [
    ("adversarial AUC 0.85", lambda root, st: setattr(st, "adv_auc", 0.85)),
    ("small evaluation set", lambda root, st: _noise(root, n_units=300)),
])
def test_an_untrusted_cv_is_threshold_mode(ws, why, setup):
    root, st = ws
    scores = _board(root, 2e-6)
    _noise(root)
    setup(root, st)
    res = R.check(root, st, _recs(scores[29]))
    assert res["mode"] == "threshold" and any(why in t for t in res["untrusted"]), res["untrusted"]


def test_cv_that_does_not_track_the_public_board_is_threshold_mode(ws):
    root, st = ws
    scores = _board(root, 2e-6)
    _noise(root)
    res = R.check(root, st, _recs(scores[29], rho=-1))
    assert res["mode"] == "threshold" and any("CV-public Spearman -1.00" in t for t in res["untrusted"])
    assert R.check(root, st, _recs(scores[29], n=5, rho=-1))["mode"] == "ev"  # too few pairs to judge


def test_target_rank_overrides_the_cut_off(ws):
    root, st = ws
    scores = _board(root, 2e-6)
    _noise(root)
    st.target_rank = 100
    res = R.check(root, st, _recs(scores[299]))
    assert res["target"] == {"rank": 100, "score": scores[99], "why": "target_rank"}


def test_inside_the_gold_zone_the_target_is_holding_the_gold_cut_off(ws):
    root, st = ws
    scores = _board(root, 2e-6)
    _noise(root)
    assert R.check(root, st, _recs(scores[4]))["target"]["rank"] == 12


@pytest.mark.parametrize("case", ["no board", "private board", "no noise", "no public score"])
def test_without_what_it_needs_the_check_says_threshold_mode_and_why(ws, case):
    root, st = ws
    if case != "no board":
        _board(root, 2e-6, private=case == "private board")
    if case != "no noise":
        _noise(root)
    recs = [] if case == "no public score" else _recs(0.9699)
    res = R.check(root, st, recs)
    assert res["mode"] == "threshold" and (res["untrusted"] or res["reason"]), res
    assert "threshold mode" in R.line(res)


def test_status_prints_the_resolution_line(ws, monkeypatch, capsys):
    root, st = ws
    monkeypatch.chdir(root)
    _board(root, 2e-6)
    _noise(root)
    cli.main(["status", "--offline"])
    assert "Resolution: " in capsys.readouterr().out


def test_kgkit_adv_records_the_shift_for_the_check(ws, monkeypatch, binary_df):
    root, st = ws
    monkeypatch.chdir(root)
    binary_df.to_csv(root / "train.csv", index=False)
    binary_df.drop(columns=["target"]).to_csv(root / "test.csv", index=False)
    cli.main(["adv", "train.csv", "test.csv", "--drop", "id,target"])
    assert isinstance(S.load(root).adv_auc, float)


def test_resolution_is_standard_library_only(plugin_root):
    tree = ast.parse((plugin_root / "kgkit" / "resolution.py").read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods
