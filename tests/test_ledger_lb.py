"""Regression tests from UAT reports (#17, #25, #61, #65, #112): Ledger and leaderboard: holdout+LB, LB-only records,
noise digits, the LB-only hedge, the accepted baseline."""
from __future__ import annotations

import json
import re
import subprocess

import numpy as np
import pandas as pd
import pytest

from kgkit import kernels as K
from kgkit import state as S
from kgkit import evalset as EV
from kgkit.experiment import Ledger
from uat_support import _session_context
from uat_support import ws  # noqa: F401  (pytest fixtures)


# ----------------------------------------------------------------------------- #17 holdout + LB
def test_config_sets_validation_and_status_shows_holdout(ws, monkeypatch, capsys):
    from kgkit import cli

    monkeypatch.chdir(ws)
    cli.main(["config", "validation=holdout+lb", "holdout_n=58"])
    st = S.load(ws)
    assert st.holdout and st.holdout_n == 58
    with pytest.raises(SystemExit):
        cli.main(["config", "validation=whatever"])
    led = Ledger(ws)
    for i, (cv, lb) in enumerate([(0.90, 0.950), (0.92, 0.951), (0.91, 0.957), (0.93, 0.955)]):
        led.log(f"leg{i}", cv)
        led.attach_lb(str(i + 1), lb)
    capsys.readouterr()
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "validation: holdout+lb (holdout n=58)" in out
    assert "fixed holdout (n=58" in out and "CV-LB correlation over 4 subs" in out
    # #32: no threshold for differences derived from n and the score (a binomial SE of an accuracy)
    assert "not measured yet" in out and "SE ~" not in out and "are noise" not in out


def test_kernel_review_inference_only(tmp_path):
    d = tmp_path / "nb"
    d.mkdir()
    nb = {"cells": [{"cell_type": "code", "source": "!pip install -q x\n"  # helper sources embedded as strings
                                                     "SOURCES = {'train.py': 'model.fit(x, y)\\nloss.backward()'}\n"},
                    {"cell_type": "code", "source": "import torch\nm = torch.load('/kaggle/input/w/m.pt')\n"
                                                     "sub = pd.read_csv('sample_submission.csv')\n"
                                                     "sub.to_csv('submission.csv', index=False)\n"}]}
    (d / "nb.ipynb").write_text(json.dumps(nb))
    (d / "kernel-metadata.json").write_text(json.dumps({"dataset_sources": ["a/w"]}))
    rev = K.analyse_dir(d, "a/nb", "comp", holdout=True)
    text = (d / "REVIEW.md").read_text()
    assert rev["inference_only"] and "CV scheme**: n/a: inference-only notebook" in text
    assert "pinned to a version" in text and "on the holdout" in text and "Re-run on data/folds.csv" not in text
    assert "kaggle.com/code/a/nb" in text


def test_session_brief_in_holdout_mode(plugin_root, ws):
    import shutil

    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("needs a POSIX sh")
    st = S.load(ws)
    st.validation, st.holdout_n = "holdout+lb", 58
    st.save(ws)
    Ledger(ws).log("blend-public", None, notes="fork of public notebooks")
    Ledger(ws).attach_lb("1", 0.957)
    Ledger(ws).decide("1", "baseline")
    r = subprocess.run([sh, str(plugin_root / "hooks" / "run.sh"), "session_start.py"],
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(ws)}),
                       capture_output=True, text=True, timeout=60)
    ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
    assert "folds.csv" not in ctx and "fixed holdout (n=58)" in ctx
    assert "best public LB 0.95700" in ctx and "0001_blend-public LB-only" in ctx


# ----------------------------------------------------------------------------- #25 LB-only records
def test_lb_only_records_stay_out_of_the_correlation(ws, monkeypatch, capsys):
    from kgkit import cli

    led = Ledger(ws)
    stack = led.log("stack", 0.962194)
    led.attach_lb(stack["id"], 0.96185)
    for name in ("blend-a", "blend-b"):  # the UAT: blends logged with the stack's CV
        r = led.log(name, 0.9622, tags=["lb-blend"])
        led.attach_lb(r["id"], 0.96189)
    assert led.cv_lb_correlation() is None
    assert "not reported" in led.cv_lb_summary() and "2 LB-only submission(s) left out" in led.cv_lb_summary()
    monkeypatch.chdir(ws)
    cli.main(["ledger", "add", "blend-c", "lb-only", "public files"])
    rec = led.records()[-1]
    assert rec["cv"] is None and "lb-only" in rec["tags"]
    capsys.readouterr()
    cli.main(["ledger", "lb", rec["id"], "0.9619"])
    out = capsys.readouterr().out
    assert "CV LB-only -> public LB 0.9619" in out and "pearson" not in out
    assert "| LB-only |" in led.table() and led.best(1)[0]["id"] == stack["id"]
    cli.main(["status"])
    assert "best public LB: 0.96190" in capsys.readouterr().out
    for cv, lb in [(0.95, 0.951), (0.955, 0.954), (0.958, 0.957)]:
        led.attach_lb(led.log("m", cv)["id"], lb)
    corr = led.cv_lb_correlation()
    assert corr is not None and corr["n"] == 4


# ----------------------------------------------------------------------------- #61 noise numbers to significant digits
@pytest.mark.parametrize("x, se, gain", [(7.695e-06, "7.7e-06", "+7.7e-06"), (1.539e-05, "1.5e-05", "+1.54e-05"),
                                         (0.0034, "0.0034", "+0.0034"), (0.012345, "0.012", "+0.0123"),
                                         (0.00213, "0.0021", "+0.00213"), (99.7, "100", "+99.7"),
                                         (-340.4, "-340", "-340"), (12345.6, "12346", "+12346"), (0.0, "0", "+0")])
def test_noise_scales_and_gains_are_printed_to_significant_digits(x, se, gain):
    assert (EV.fmt_se(x), EV.fmt_gain(x)) == (se, gain)


@pytest.mark.parametrize("scale", [1e-9, 1e-7, 3e-6, 1e-4, 0.003, 0.2, 7.0, 340.0, 1e5])
def test_a_printed_noise_scale_or_gain_keeps_its_value_at_any_scale(scale):
    for x in scale * np.array([1.0, 1.234, 4.56, 9.49]):
        assert float(EV.fmt_se(x)) == pytest.approx(x, rel=0.05)
        assert float(EV.fmt_gain(-x)) == pytest.approx(-x, rel=0.005)


def _issue_61_noise(root, key):
    """The two paired SEs the issue's comparisons.jsonl held (`ledger compare`, clt, 699635 OOF rows)."""
    for se in (1.27e-05, 2.69e-06):
        EV.log_comparison(root, {"new": "0002", "base": "0001", "eval": key, "question": "paired", "gain": 1e-05,
                                 "se": se, "decision": "inconclusive", "method": "clt", "unit": "rows",
                                 "n_units": 699635})


ISSUE_61_LINE = ("paired SE of differences ~7.7e-06 (clt over 699635 rows, median of 2 compares): gains under "
                 "~1.5e-05 are within noise")


def test_ledger_lb_and_status_print_the_issues_paired_se_and_threshold(ws, monkeypatch, capsys):
    """'~0.0000' and 'gains under ~0.0000' before: :.4f rounded a median SE of 7.7e-06 away."""
    from kgkit import cli

    (ws / "data").mkdir()
    pd.DataFrame({"id": range(10), "fold": [0, 1, 2, 3, 4] * 2}).to_csv(ws / "data" / "folds.csv", index=False)
    led = Ledger(ws)
    led.log("stack_a", 0.96221, decision="baseline")
    new = led.log("stack_b", 0.96222)
    _issue_61_noise(ws, EV.folds_file_hash(ws))
    monkeypatch.chdir(ws)
    cli.main(["ledger", "lb", new["id"], "0.96214"])
    assert f"  noise: {ISSUE_61_LINE}" in capsys.readouterr().out.splitlines()
    cli.main(["status"])
    assert f"  noise: {ISSUE_61_LINE}" in capsys.readouterr().out.splitlines()


def test_the_holdout_noise_note_and_the_brief_print_them_too(tmp_path, plugin_root):
    pd.DataFrame({"y": [0, 1] * 5}).to_csv(tmp_path / "h.csv", index=False)
    S.CompetitionState(slug="demo", metric="auc", validation="holdout+lb", holdout_n=699635, holdout_se=0.00021,
                       eval_truth="h.csv:y").save(tmp_path)
    _issue_61_noise(tmp_path, EV.spec_hash(tmp_path, "h.csv:y"))
    note = Ledger(tmp_path).noise_note()
    assert f"; {ISSUE_61_LINE};" in note and "holdout_se 0.00021 is the SE of one absolute score" in note
    ctx = _session_context(plugin_root, tmp_path)
    assert "measured paired SE of differences ~7.7e-06 (clt over 699635 rows, median of 2 compares)" in ctx


def test_compare_prints_a_measured_paired_se_below_1e_5_and_the_noise_line_reads_it(ws, monkeypatch, capsys):
    """The issue's repro end to end: two models ~1e-5 of an AUC apart, compared paired (clt), then `ledger lb`."""
    from kgkit import cli
    from kgkit import metrics as M

    rng = np.random.default_rng(61)
    n = 20_000
    y = (rng.random(n) < 0.3).astype(int)
    a = y + rng.normal(0, 1.0, n)
    b = a + rng.normal(0, 1e-3, n)
    (ws / "data").mkdir()
    pd.DataFrame({"id": np.arange(n), "target": y}).to_csv(ws / "data" / "train.csv", index=False)
    pd.DataFrame({"id": np.arange(n), "fold": np.arange(n) % 5}).to_csv(ws / "data" / "folds.csv", index=False)
    led = Ledger(ws)
    base = led.log("stack_a", M.score("auc", y, a), oof=a, decision="baseline")
    new = led.log("stack_b", M.score("auc", y, b), oof=b)
    monkeypatch.chdir(ws)
    cli.main(["ledger", "compare", new["id"], base["id"], "--truth", "data/train.csv:target"])
    out = capsys.readouterr().out
    entry = EV.comparisons(ws)[-1]
    se = entry["se"]
    assert entry["method"] == "clt" and se < 1e-5  # :.5f printed it as 0.00000
    shown = re.search(r"paired SE of the difference (\S+) \(influence-function CLT over 20000 rows\)", out)
    assert float(shown[1]) == pytest.approx(se, rel=0.05)
    assert f"gain {EV.fmt_gain(entry['gain'])} +/- {EV.fmt_se(se)} (z=" in out and "0.00000" not in out
    cli.main(["ledger", "lb", new["id"], "0.96214"])
    assert (f"noise: paired SE of differences ~{EV.fmt_se(se)} (clt over 20000 rows): gains under "
            f"~{EV.fmt_se(2 * se)} are within noise") in capsys.readouterr().out


def test_fold_paired_compare_and_recheck_print_gains_and_ses_below_1e_5():
    from kgkit.compare import compare_folds, format_comparison, verdict
    from kgkit.recheck import report

    base = [0.96210, 0.96190, 0.96230, 0.96205, 0.96215]
    new = [s + d for s, d in zip(base, [1.1e-05, 0.9e-05, 1.3e-05, 1.0e-05, 1.2e-05])]
    text = format_comparison("0002", "0001", verdict(compare_folds(new, base)))
    assert "0002 vs 0001: KEEP (gain +1.1e-05, positive = better)" in text
    assert "folds: gain +1.1e-05, improved 5/5, paired SE 7.1e-07 (t=15.56); baseline fold std 0.00013" in text
    rc = report({"id": "0001", "fold_scores": base}, {"id": "0002", "fold_scores": new}, True,
                orig=({"id": "0001", "cv": 0.96210}, {"id": "0002", "cv": 0.962112}))
    assert "original split: 0001 -> 0002 gain +1.2e-05" in rc and "gain +1.1e-05 (92% of the original" in rc


# ----------------------------------------------------------------------------- #65 LB-only hedge in `ledger compare --public-n`
def _sig(x):
    return 1 / (1 + np.exp(-x))


def _world65(rng, n, rho=0.9):
    """Labels from a latent score, and two correlated models (b = a with partly shared noise)."""
    z = rng.normal(size=n)
    y = (rng.random(n) < _sig(1.5 * z - 1)).astype(int)
    e1 = rng.normal(size=n)
    e2 = rho * e1 + np.sqrt(1 - rho**2) * rng.normal(size=n)
    return y, _sig(1.5 * z - 1 + 0.6 * e1), _sig(1.5 * z - 1 + 0.6 * e2)


def _true_sd65(metric, y, pa, pb, size, draws=150, seed=0):
    from kgkit import metrics as M

    m, rng = M.get(metric), np.random.default_rng(seed)
    gaps = []
    for _ in range(draws):
        s = rng.choice(len(y), size, replace=False)
        gaps.append(m(y[s], pa[s]) - m(y[s], pb[s]))
    return float(np.std(gaps, ddof=1))


def test_65_simulated_gap_is_close_to_the_true_public_noise_for_proba_and_value_metrics():
    from kgkit import compare as C

    rng = np.random.default_rng(1)
    y_ref, a_ref, _ = _world65(rng, 4000)
    y, pa, pb = _world65(rng, 20_000)
    for metric in ("auc", "logloss"):
        draw, how = C.label_model("proba", pa, pb, y_ref, a_ref)
        res = C.simulated_gap(pa, pb, metric, draw, 6000, n_sim=100)
        true = _true_sd65(metric, y, pa, pb, 6000)
        assert 0.7 < res["se_public"] / true < 1.7, (metric, res["se_public"], true)
        assert res["se_private"] < res["se_public"] and res["se_shift"] > 0 and "rank" in how
    # regression: residuals resampled from the reference record
    x = rng.normal(size=24_000)
    t = 2 * x + rng.normal(size=24_000)
    ra, rb = 2 * x + 0.3 * rng.normal(size=24_000), 2 * x + 0.3 * rng.normal(size=24_000)
    draw, _ = C.label_model("value", ra[20_000:], rb[20_000:], t[:4000], ra[:4000])
    res = C.simulated_gap(ra[20_000:], rb[20_000:], "rmse", draw, 2000, n_sim=100)
    true = _true_sd65("rmse", t[20_000:], ra[20_000:], rb[20_000:], 2000)
    assert 0.5 < res["se_public"] / true < 2.0, (res["se_public"], true)


def test_65_label_models_say_when_they_cannot():
    from kgkit import compare as C

    rng = np.random.default_rng(2)
    pa, pb = rng.random(500), rng.random(500)
    assert C.label_model("ranking", pa, pb)[0] is None
    assert C.label_model("value", pa, pb)[0] is None and "reference" in C.label_model("value", pa, pb)[1]
    assert C.label_model("label", pa.round(), pb.round())[0] is None
    # scores outside [0, 1] and no reference: no calibration to speak of
    assert C.label_model("proba", pa * 10, pb * 10)[0] is None
    # ... with a reference the ranks are calibrated, whatever the scale
    y_ref = (rng.random(800) < 0.3).astype(int)
    draw, _ = C.label_model("proba", pa * 10, pb * 10, y_ref, rng.random(800) + y_ref)
    assert set(np.unique(draw(rng))) <= {0, 1} and 0.05 < draw(rng).mean() < 0.95
    # multiclass distributions
    q = rng.dirichlet(np.ones(4), 500)
    assert set(np.unique(C.label_model("proba", q, q)[0](rng))) <= {0, 1, 2, 3}
    assert C.label_model("proba", q * 2, q * 2)[0] is None
    # hard labels: P(y | predicted label) of the reference
    yr = rng.integers(0, 3, 900)
    pr = np.where(rng.random(900) < 0.7, yr, rng.integers(0, 3, 900))
    draw, how = C.label_model("label", pr[:500], pr[400:], yr, pr)
    assert set(np.unique(draw(rng))) <= {0, 1, 2} and "predicted label" in how
    assert C.similarity(pr[:500], pr[400:], "label")["disagree"] > 0


def _ws65(root, monkeypatch, *, holdout=False, public_n=6000):
    """A (OOF/holdout predictions, test file) and B (LB-only, test file with shuffled rows), as in the issue."""
    rng = np.random.default_rng(65)
    y_tr, a_tr, _ = _world65(rng, 3000)
    y_te, pa, pb = _world65(rng, 20_000)
    (root / "data").mkdir()
    (root / "subs").mkdir()
    ids = np.arange(20_000)
    pd.DataFrame({"id": np.arange(3000), "target": y_tr}).to_csv(root / "data" / "train.csv", index=False)
    pd.DataFrame({"id": ids, "target": pa}).to_csv(root / "subs" / "a.csv", index=False)
    pd.DataFrame({"id": ids, "target": pb}).sample(frac=1, random_state=3).to_csv(root / "subs" / "b.csv", index=False)
    S.CompetitionState(slug="demo", metric="auc", id_col="id", eval_truth="data/train.csv:target", public_lb_n=public_n,
                       **({"validation": "holdout+lb", "holdout_n": 3000} if holdout else {})).save(root)
    monkeypatch.chdir(root)
    led = Ledger(root)
    from kgkit import metrics as M

    cv = M.score("auc", y_tr, a_tr)
    a = led.log("stack", cv, **({"holdout_pred": a_tr} if holdout else {"oof": a_tr, "fold_scores": [cv] * 5}))
    led.attach_lb(a["id"], 0.8123, submission="subs/a.csv")
    return led, a, (y_te, pa, pb)


def _cli65(*args):
    from kgkit import cli

    cli.main(list(args))


def test_65_compare_estimates_the_lb_noise_for_an_lb_only_record(tmp_path, monkeypatch, capsys):
    from kgkit import evalset as EV

    led, a, (y_te, pa, pb) = _ws65(tmp_path, monkeypatch)
    _cli65("ledger", "add", "blend", "lb-only", "--sub", "subs/b.csv")
    b = led.records()[-1]
    assert b["cv"] is None and b["submission"] == "subs/b.csv"
    _cli65("ledger", "lb", b["id"], "0.8101")
    capsys.readouterr()
    _cli65("ledger", "compare", b["id"], a["id"], "--public-n", "6000")  # the issue's command: used to exit
    out = capsys.readouterr().out
    assert "public-LB noise from the two test files" in out and "0002_blend has no OOF predictions" in out
    assert "20000 rows" in out and "Pearson" in out and "Spearman" in out and "SD of the rank difference" in out
    est = float(re.search(r"ESTIMATED SD of the auc gap between them on the public LB \(n=6000\): (\S+);", out)[1])
    assert 0.6 < est / _true_sd65("auc", y_te, pb, pa, 6000) < 1.8
    assert "observed LB gap -0.00220 = " in out and "private (14000 rows)" in out
    assert "simulated" in out and "decide" not in out and EV.comparisons(tmp_path) == []  # not a keep/discard decision


def test_65_the_file_is_found_through_the_submission_log_and_a_missing_one_says_how_to_attach_it(tmp_path, monkeypatch, capsys):
    led, a, _ = _ws65(tmp_path, monkeypatch)
    _cli65("ledger", "add", "blend", "lb-only")
    b = led.records()[-1]
    with pytest.raises(SystemExit, match=r"ledger lb 0002_blend <public_score> --sub FILE"):
        _cli65("ledger", "compare", b["id"], a["id"], "--public-n", "6000")
    S.submissions_log(tmp_path).write_text(json.dumps(
        {"time_utc": "2026-10-30T10:00:00", "file": "subs/b.csv", "message": f"{b['id']} blend", "status": "complete",
         "exp_id": b["id"]}) + "\n")
    capsys.readouterr()
    _cli65("ledger", "compare", b["id"], a["id"], "--public-n", "6000")
    out = capsys.readouterr().out
    assert "subs/b.csv" in out and "ESTIMATED SD" in out
    _cli65("ledger", "compare", b["id"], a["id"], "--public-n", "6000", "--ref", a["id"], "--boot", "30")
    assert "30 draws" in capsys.readouterr().out


def test_65_without_a_public_n_the_files_are_still_compared(tmp_path, monkeypatch, capsys):
    led, a, _ = _ws65(tmp_path, monkeypatch, public_n=None)
    _cli65("ledger", "compare", "subs/b.csv", "subs/a.csv")  # plain files, no records at all
    out = capsys.readouterr().out
    assert "a prediction file was given" in out and "Pearson" in out and "pass --public-n" in out


def test_65_holdout_workspace_falls_back_to_the_test_files(tmp_path, monkeypatch, capsys):
    led, a, _ = _ws65(tmp_path, monkeypatch, holdout=True)
    _cli65("ledger", "add", "blend", "lb-only", "--sub", "subs/b.csv")
    capsys.readouterr()
    _cli65("ledger", "compare", "2", "1", "--public-n", "6000")
    out = capsys.readouterr().out
    assert "no holdout predictions on the evaluation set" in out and "ESTIMATED SD" in out
    assert "rank" in out  # calibrated on the stored holdout predictions of 0001_stack


def test_65_fold_scores_only_pairs_keep_their_public_n(tmp_path, monkeypatch, capsys):
    led, a, _ = _ws65(tmp_path, monkeypatch)
    b = led.log("other", 0.80, fold_scores=[0.79, 0.81, 0.80, 0.80, 0.80])
    led.attach_lb(b["id"], 0.8101, submission="subs/b.csv")
    led.update(a["id"], oof_path=None)  # no OOF on either side: the fold-paired test applies
    capsys.readouterr()
    _cli65("ledger", "compare", b["id"], a["id"], "--public-n", "6000")
    out = capsys.readouterr().out
    assert re.search(r"(KEEP|DISCARD|INCONCLUSIVE)", out) and "ESTIMATED SD" in out
    assert "the fold scores carry no public-LB noise" in out


# ----------------------------------------------------------------------------- #112 the accepted baseline
def test_the_latest_decision_sets_the_baseline_whatever_the_ledger_order(ws):
    """`decide <earlier-id> baseline` after a later record was kept makes the earlier one the baseline, even when
    the decisions fall in the same second (a script, a sweep)."""
    led = Ledger(ws)
    a, b = led.log("stack", 0.95233), led.log("member", 0.95026)
    led.decide(a["id"], "keep")
    led.decide(b["id"], "keep")
    assert led.baseline()["id"] == b["id"]
    led.decide(a["id"], "baseline", "back to the stack")
    assert led.baseline()["id"] == a["id"]
    # discarding the baseline hands it back to the accepted decision before it
    led.decide(a["id"], "discard")
    assert led.baseline()["id"] == b["id"]


def test_ledgers_decided_before_the_fix_order_by_decision_time(ws):
    led = Ledger(ws)
    a, b = led.log("a", 0.9), led.log("b", 0.8)
    led.update(a["id"], decision="keep", decided_at="2026-11-02T10:00:00")
    led.update(b["id"], decision="keep", decided_at="2026-11-01T10:00:00")
    assert led.baseline()["id"] == a["id"]
    led.decide(b["id"], "keep")  # any new decision is later than the old ones
    assert led.baseline()["id"] == b["id"]


def test_a_member_is_kept_without_becoming_the_baseline(ws):
    led = Ledger(ws)
    stack, member = led.log("stack", 0.95), led.log("lgbm", 0.94)
    led.decide(stack["id"], "baseline")
    r = led.decide(member["id"], "keep", "diverse member", member=True)
    assert r["decision"] == "keep" and r["member"]
    assert led.baseline()["id"] == stack["id"]
    with pytest.raises(ValueError, match="--member"):
        led.decide(member["id"], "baseline", member=True)
    with pytest.raises(ValueError, match="--member"):
        led.decide(member["id"], "discard", member=True)
    # deciding it again without --member makes it a candidate baseline again
    led.decide(member["id"], "keep")
    assert not led.get(member["id"]).get("member") and led.baseline()["id"] == member["id"]


def test_every_baseline_reader_agrees(ws, plugin_root):
    """The session brief, the final-pick candidates and `gpu` --prune-against baseline use the ledger's rule."""
    from kgkit import evalset as EV
    from kgkit import finals as FN
    from kgkit import gpu as GP

    led = Ledger(ws)
    a, b, m = led.log("stack", 0.95, fold_scores=[0.95] * 3), led.log("single", 0.94, fold_scores=[0.94] * 3), \
        led.log("member", 0.93, fold_scores=[0.93] * 3)
    led.decide(a["id"], "keep")
    led.decide(b["id"], "keep")
    led.decide(a["id"], "baseline")
    led.decide(m["id"], "keep", member=True)
    recs = led.records()
    assert EV.accepted_baseline(recs)["id"] == a["id"] == led.baseline()["id"]
    assert GP._accepted_or_best(recs, True)["id"] == a["id"]
    honest = dict(FN._honest(S.load(ws), {r["id"]: r for r in recs}, {}))
    assert "accepted baseline" in honest[a["id"]]
    from tests.test_hooks import hook
    ctx = hook(plugin_root, "session_start.py", {"hook_event_name": "SessionStart", "cwd": str(ws)})["additionalContext"]
    assert f"Accepted baseline (compare new ideas against this): {a['id']}" in ctx


def test_cli_decide_reports_the_baseline_ledger_baseline_returns(ws, monkeypatch, capsys):
    from kgkit import cli

    monkeypatch.chdir(ws)
    led = Ledger(ws)
    a, b, m = led.log("stack", 0.95), led.log("single", 0.94), led.log("member", 0.93)
    cli.main(["ledger", "decide", a["id"], "keep"])
    cli.main(["ledger", "decide", b["id"], "keep"])
    capsys.readouterr()
    cli.main(["ledger", "decide", a["id"], "baseline", "back"])
    assert f"accepted baseline is now {a['id']}" in capsys.readouterr().out
    cli.main(["ledger", "baseline"])
    assert capsys.readouterr().out.startswith(a["id"])

    cli.main(["ledger", "decide", m["id"], "keep", "diverse", "--member"])
    out = capsys.readouterr().out
    assert f"{m['id']}: keep (member)" in out and f"accepted baseline stays {a['id']}" in out

    # discarding the baseline says which record takes over
    cli.main(["ledger", "decide", a["id"], "discard"])
    assert f"accepted baseline is now {b['id']}" in capsys.readouterr().out

    # a record that can never be the baseline: kept, but the command says so instead of claiming it
    r = led.log("rechecked", 0.96)
    led.update(r["id"], recheck="seed-2")
    cli.main(["ledger", "decide", r["id"], "keep"])
    out = capsys.readouterr().out
    assert "accepted baseline is now" not in out and f"accepted baseline stays {b['id']}" in out
    assert "warning" in out and "recheck" in out


def test_ledger_baseline_with_only_members_kept_falls_back_to_the_highest_cv(ws, monkeypatch, capsys):
    from kgkit import cli

    monkeypatch.chdir(ws)
    led = Ledger(ws)
    m, top = led.log("member", 0.90), led.log("top", 0.95)
    cli.main(["ledger", "decide", m["id"], "keep", "--member"])
    assert "accepted baseline" not in capsys.readouterr().out
    cli.main(["ledger", "baseline"])
    out = capsys.readouterr().out
    assert out.startswith(top["id"]) and "nothing accepted yet" in out
