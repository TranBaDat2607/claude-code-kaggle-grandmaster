"""Training curves (kgkit.curves): one trace format for every kind of run, diagnosed in words, digested for Claude."""

import ast
import json
import math
import random
import sys

import pytest

from kgkit import curves as C


def _run(d, shape, folds=5, epochs=10, off=0.0, noise=0.0005, seed=0, select="last", loss=True, lr=True):
    """Write a synthetic run: ``rise`` (still rising at the end), ``peak`` (peaks at 40%, then overfits),
    ``plateau`` (flat from ~40%)."""
    rng = random.Random(seed)
    for k in range(folds):
        tr = C.Trace(d, fold=k, unit="epoch", total=epochs, metric="auc", select=select, echo=False)
        for e in range(epochs):
            f = (e + 1) / epochs
            if loss:
                for _ in range(10):
                    tr.train(loss=0.7 * math.exp(-2 * f) + rng.gauss(0, 0.005))
            v = {"rise": 0.8 + 0.1 * f, "peak": 0.9 - 0.3 * (f - 0.4) ** 2,
                 "plateau": 0.9 - 0.1 * math.exp(-12 * f)}[shape]
            val = {"auc": v + off + rng.gauss(0, noise)}
            if loss:
                val["loss"] = 0.4 + 0.4 * (f - 0.4) ** 2 if shape == "peak" else 0.5 - 0.1 * f
            tr.eval(e + 1, val=val, opt={"lr": 3e-4 * (1 - f)} if lr else None)
            tr.event("kept", x=e + 1)
        tr.end("done")
    return C.find(d)


# ----------------------------------------------------------------------------- writing and reading
def test_trace_writes_header_points_events_and_echo(tmp_path, capsys):
    tr = C.Trace(tmp_path, fold=3, unit="epoch", total=2, metric="rmse", greater_is_better=False, select="holdout")
    for _ in range(4):
        tr.train(loss=1.0)
    tr.train(loss=3.0)
    tr.eval(1, val={"rmse": 0.5}, select={"rmse": 0.55}, opt={"lr": 1e-3})
    tr.end("done")
    lines = (tmp_path / "curves" / "fold3.jsonl").read_text(encoding="utf-8").splitlines()
    meta, pt, end = (json.loads(x) for x in lines)
    assert meta["kind"] == "meta" and meta["unit"] == "epoch" and meta["metric"] == {"name": "rmse",
                                                                                     "greater_is_better": False}
    assert pt["x"] == 1 and pt["train"] == {"loss": 1.4} and pt["val"] == {"rmse": 0.5}
    assert pt["select"] == {"rmse": 0.55} and pt["opt"] == {"lr": 0.001}
    assert end == {"event": "end", "x": 1, "status": "done"}
    out = capsys.readouterr().out
    assert out.startswith(C.TAG) and out.isascii()
    assert json.loads(out[len(C.TAG):]) == {"f": 3, "x": 1, "u": "epoch", "of": 2, "m": "rmse", "hi": 0, "train": {"loss": 1.4},
                                            "val": {"rmse": 0.5}, "select": {"rmse": 0.55}, "opt": {"lr": 0.001}}


def test_trace_has_no_vault_or_test_group(tmp_path):
    tr = C.Trace(tmp_path, echo=False)
    with pytest.raises(TypeError):
        tr.eval(1, vault={"auc": 0.9})
    with pytest.raises(TypeError):
        tr.eval(1, test={"auc": 0.9})


def test_non_finite_steps_are_counted_not_averaged(tmp_path):
    tr = C.Trace(tmp_path, echo=False)
    for v in (1.0, float("nan"), 3.0, float("inf")):
        tr.train(loss=v)
    pt = tr.eval(1, val={"auc": 0.7})
    assert pt["train"] == {"loss": 2} and pt["health"] == {"nan_steps": 2}
    d = C.diagnose(C.find(tmp_path))
    assert "nan 1/1" in d["health"] and d["hint"].startswith("fix the instability")


def test_tensor_losses_are_summed_without_a_sync_per_step(tmp_path):
    torch = pytest.importorskip("torch")
    tr = C.Trace(tmp_path, echo=False)
    for v in (1.0, 2.0, float("nan")):
        tr.train(loss=torch.tensor(v))
    pt = tr.eval(1, val={"auc": torch.tensor(0.75)})
    assert pt["train"] == {"loss": 1.5} and pt["health"] == {"nan_steps": 1} and pt["val"] == {"auc": 0.75}


def test_live_points_between_evaluations(tmp_path, monkeypatch):
    tr = C.Trace(tmp_path, echo=False, live_every=30)
    clock = [1000.0]
    monkeypatch.setattr(C.time, "time", lambda: clock[0])
    tr._live_at = clock[0]
    tr.train(loss=2.0)
    clock[0] += 31
    tr.train(loss=4.0)  # 31 s on: a train-only point
    tr.train(loss=1.0)
    tr.eval(1, val={"auc": 0.6})
    t = C.read(tr.path)
    assert [p.get("live", False) for p in t["points"]] == [True, False]
    assert t["points"][0]["train"] == {"loss": 3} and t["points"][1]["train"] == {"loss": 1}
    assert C.series(t, "train/loss") == [(1.0, 1.0)]
    assert C.series(t, "train/loss", live=True) == [(0.0, 3.0), (1.0, 1.0)]


def test_resumed_trace_replays_from_the_checkpoint_and_keeps_its_clock(tmp_path):
    tr = C.Trace(tmp_path, total=4, metric="auc", echo=False)
    for e in range(3):
        tr.eval(e + 1, val={"auc": 0.5 + e / 10})
    t_before = C.read(tr.path)["points"][-1]["t"]
    tr2 = C.Trace(tmp_path, total=4, metric="auc", echo=False)  # a new session; its checkpoint was after epoch 2
    tr2.eval(3, val={"auc": 0.77})
    tr2.eval(4, val={"auc": 0.8})
    t = C.read(tr2.path)
    assert [p["x"] for p in t["points"]] == [1, 2, 3, 4]
    assert C.series(t, "val/auc")[2] == (3.0, 0.77)
    assert t["points"][2]["t"] >= t_before
    assert any(e["event"] == "resumed" for e in t["events"])


def test_a_cut_last_line_is_skipped(tmp_path):
    tr = C.Trace(tmp_path, echo=False)
    tr.eval(1, val={"auc": 0.6})
    with tr.path.open("a", encoding="utf-8") as f:
        f.write('{"x": 2, "val": {"au')
    assert len(C.read(tr.path)["points"]) == 1


def test_only_the_main_process_writes(tmp_path, capsys):
    tr = C.Trace(tmp_path, echo=True, is_main=False)
    tr.eval(1, val={"auc": 0.6})
    assert not tr.path.exists() and capsys.readouterr().out == ""


def test_trace_names_stage_and_seed(tmp_path):
    assert C.trace_name(2) == "fold2.jsonl"
    assert C.trace_name(2, "detector", 7) == "fold2.detector.s7.jsonl"
    with pytest.raises(ValueError):
        C.trace_name(0, "a/b")
    C.Trace(tmp_path, fold=0, stage="detector", echo=False).eval(1, val={"auc": 0.5})
    C.Trace(tmp_path, fold=0, echo=False).eval(1, val={"auc": 0.6})
    stages = [t["meta"]["stage"] for t in C.find(tmp_path)]
    assert sorted(stages) == ["detector", "main"]


def test_legacy_curve_files_become_traces(tmp_path):
    for k in range(2):
        (tmp_path / f"curve_fold{k}.json").write_text(json.dumps({
            "fold": k, "epochs": 4, "greater_is_better": True,
            "points": [{"epoch": e, "score": 0.6 + e / 20, "seconds": 10.0} for e in range(4)]}), encoding="utf-8")
    traces = C.find(tmp_path, metric="auc")
    assert len(traces) == 2 and traces[0]["meta"]["source"] == "legacy"
    assert C.series(traces[0], "val/auc") == [(1.0, 0.6), (2.0, 0.65), (3.0, 0.7), (4.0, 0.75)]
    assert traces[0]["points"][-1]["t"] == 40.0
    saved = C.save_run(traces, tmp_path / "copy")
    assert [p.name for p in saved] == ["fold0.jsonl", "fold1.jsonl"]
    assert C.find(tmp_path / "copy")[1]["meta"]["source"] == "legacy"


def test_compact_keeps_first_last_and_best():
    pts = [{"x": i, "val": {"auc": 0.5 + (0.3 if i == 1234 else 0) + i / 1e6}} for i in range(1, 6001)]
    out = C.compact_points(pts, cap=300)
    xs = [p["x"] for p in out]
    assert len(out) <= 300 and xs[0] == 1 and xs[-1] == 6000 and 1234 in xs and xs == sorted(xs)


# ----------------------------------------------------------------------------- diagnosis
@pytest.mark.parametrize("shape,expect", [("rise", "still_rising"), ("peak", "peaked_declined"),
                                          ("plateau", "plateau")])
def test_shapes(tmp_path, shape, expect):
    d = C.diagnose(_run(tmp_path, shape))
    assert d["shape"] == expect and d["agree"] == "5/5"
    assert d["health"] == []
    assert d["hint"] == (C.HINTS[expect].format(pf=d["plateau_from"]) if expect == "plateau" else C.HINTS[expect])


def test_overfit_gap_and_kept_below_peak(tmp_path):
    d = C.diagnose(_run(tmp_path, "peak"))
    assert d["gap"] == "overfit" and d["kept_below_peak"] == "5/5"
    assert 0.3 <= d["peak_frac"] <= 0.5


def test_noise_is_not_a_shape(tmp_path):
    """A flat curve with noise has no trend to call rising or declining."""
    rng = random.Random(1)
    for k in range(5):
        tr = C.Trace(tmp_path, fold=k, total=12, metric="auc", echo=False)
        for e in range(12):
            tr.eval(e + 1, val={"auc": 0.85 + rng.gauss(0, 0.002)})
    d = C.diagnose(C.find(tmp_path))
    assert d["shape"] in ("plateau", "mixed")
    assert d["shape"] != "still_rising" or d["agree"] != "5/5"


def test_lower_is_better_metric(tmp_path):
    for k in range(3):
        tr = C.Trace(tmp_path, fold=k, total=10, metric="rmse", greater_is_better=False, echo=False)
        for e in range(10):
            tr.eval(e + 1, val={"rmse": 1.0 - 0.05 * (e + 1)})
    d = C.diagnose(C.find(tmp_path))
    assert d["shape"] == "still_rising"  # rmse still falling: the curve still improves


def test_dead_and_diverged_losses(tmp_path):
    for k, losses in enumerate(([0.69] * 6, [0.7, 0.5, 0.4, 0.6, 1.5, 3.0])):
        tr = C.Trace(tmp_path / str(k), fold=0, total=6, metric="auc", echo=False)
        for e, lv in enumerate(losses):
            tr.train(loss=lv)
            tr.eval(e + 1, val={"auc": 0.5 + 0.01 * e})
    assert "dead 1/1" in C.diagnose(C.find(tmp_path / "0"))["health"]
    d = C.diagnose(C.find(tmp_path / "1"))
    assert "diverged 1/1" in d["health"] and d["hint"] == C.HINTS["diverged"]


def test_folds_that_disagree(tmp_path):
    _run(tmp_path, "rise", folds=2)
    for k in (2, 3):
        tr = C.Trace(tmp_path, fold=k, total=10, metric="auc", echo=False)
        for e in range(10):
            tr.eval(e + 1, val={"auc": 0.9 - 0.3 * ((e + 1) / 10 - 0.3) ** 2})
    d = C.diagnose(C.find(tmp_path))
    assert d["shape"] == "mixed" and d["fold_disagree"] and d["hint"] == C.HINTS["fold_disagree"]


def test_selection_slice_that_does_not_track_the_scored_fold(tmp_path):
    for k in range(3):
        tr = C.Trace(tmp_path, fold=k, total=10, metric="auc", select="holdout", echo=False)
        for e in range(10):
            f = (e + 1) / 10
            tr.eval(e + 1, val={"auc": 0.9 - 0.3 * (f - 0.3) ** 2}, select={"auc": 0.8 + 0.1 * f})
    d = C.diagnose(C.find(tmp_path))
    assert d["select_tracks_val"] is False and d["select_peak"] == 1.0 and d["val_peak"] == 0.3


def test_against_the_parent(tmp_path):
    run = _run(tmp_path / "run", "rise", off=0.02)
    parent = _run(tmp_path / "parent", "rise", seed=1)
    vs = C.diagnose(run, parent)["vs_parent"]
    assert vs["folds"] == 5 and vs["leads_from"] == 0.1 and vs["end_gain"] == pytest.approx(0.02, abs=0.001)
    assert 0.8 <= vs["reaches_parent_final_at"] <= 0.9  # 0.82 + 0.1 f reaches the parent's 0.9 at f = 0.8
    behind = C.diagnose(parent, run)["vs_parent"]
    assert behind["leads_from"] is None and behind["end_gain"] < 0


def test_parent_of_another_schedule_compares_by_fraction(tmp_path):
    run = _run(tmp_path / "run", "rise", epochs=20)
    parent = _run(tmp_path / "parent", "rise", epochs=5, off=-0.01)
    vs = C.compare(run, parent)
    assert vs["leads_from"] is not None and vs["end_gain"] == pytest.approx(0.01, abs=0.002)


def test_no_metric_no_curve(tmp_path):
    assert C.diagnose([])["line"] == "curves: none"
    tr = C.Trace(tmp_path, echo=False)
    tr.eval(1, opt={"lr": 1e-3})
    d = C.diagnose(C.find(tmp_path))
    assert d["shape"] == "none" and d["line"] == "curves: none recorded"


# ----------------------------------------------------------------------------- digest (L0, L1, L2)
def test_digest_size_does_not_grow_with_the_run(tmp_path):
    short = C.digest(_run(tmp_path / "a", "rise", epochs=10), title="a")
    long = C.digest(_run(tmp_path / "b", "rise", epochs=400), title="b")
    assert abs(len(long.splitlines()) - len(short.splitlines())) <= 1
    assert len(long) < 2500 and long.isascii()


def test_digest_states_the_diagnosis_then_the_table(tmp_path):
    run = _run(tmp_path / "run", "rise", off=0.004)
    parent = _run(tmp_path / "parent", "rise", seed=1)
    text = C.digest(run, parent=parent, title="0042_x", parent_id="0037_y")
    lines = text.splitlines()
    assert lines[0].startswith("curves 0042_x | epoch x10 | 5 folds (5 done) | select=last | parent 0037_y")
    assert lines[1].startswith("shape   still rising at the end: 5/5 folds")
    assert any(x.startswith("parent  ahead of it at every fraction of the schedule") for x in lines)
    assert any(x.startswith("hint    a longer schedule") for x in lines)
    head = next(x for x in lines if x.startswith("frac"))
    assert "val_auc med [min..max]" in head and "d_parent" in head and "train_loss" in head and "opt_lr" in head
    rows = [x for x in lines if x[:3] in {f"{g:.1f}" for g in C.GRID}]
    assert len(rows) == 10 and lines[-1].startswith("peak")


def test_digest_warns_that_a_scored_fold_peak_is_optimistic(tmp_path):
    text = C.digest(_run(tmp_path, "peak", select="best"))
    assert "optimistic" in text


def test_summary_line():
    assert C.summary_line({"shape": "still_rising", "agree": "5/5", "gap": "none", "health": []}) == \
        "curves: still rising at the end (5/5 folds), gap none, health ok"
    assert C.summary_line({"shape": "plateau", "agree": "3/5", "health": ["nan 1/5"]}) == \
        "curves: plateau (3/5 folds), health nan 1/5"


def test_raw_points_of_one_fold(tmp_path):
    text = C.raw(_run(tmp_path, "rise", folds=2), fold=1, name="val/auc")
    lines = text.splitlines()
    assert lines[0].startswith("fold 1 stage main") and lines[1] == "x\tt\tval/auc" and len(lines) == 12


# ----------------------------------------------------------------------------- gradient boosting
def test_boosting_checkpoints():
    assert C.boosting_checkpoints(5) == [1, 2, 3, 4, 5]
    cps = C.boosting_checkpoints(5000)
    assert cps[0] == 1 and cps[-1] == 5000 and len(cps) <= 31 and cps == sorted(set(cps))  # k=30
    assert sum(c >= 2500 for c in cps) >= 7  # the late half, where the shape is judged, is not left sparse


def test_from_boosting_lightgbm_never_sees_the_scored_fold(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    np = pytest.importorskip("numpy")
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    X = rng.normal(size=(1500, 5))
    y = (X[:, 0] + rng.normal(0, 1, 1500) > 0).astype(int)
    tr_i, es_i, va_i = np.arange(0, 900), np.arange(900, 1100), np.arange(1100, 1500)
    m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.1, verbose=-1)
    m.fit(X[tr_i], y[tr_i], eval_set=[(X[es_i], y[es_i])], callbacks=[lgb.early_stopping(20, verbose=False)])
    best = m.best_iteration_
    p = C.from_boosting(m, "lgbm", tmp_path, 0, metric="auc", greater_is_better=True, proba=True,
                        X_val=X[va_i], score_fn=lambda pr: roc_auc_score(y[va_i], pr[:, 1]),
                        X_select=X[es_i], select_score_fn=lambda pr: roc_auc_score(y[es_i], pr[:, 1]))
    assert m.best_iteration_ == best  # the curve is read after the fit; nothing changed the chosen round
    t = C.read(p)
    assert t["meta"]["unit"] == "round" and t["status"] == "done"
    assert any(e["event"] == "kept" and e["x"] == best for e in t["events"])
    xs = [x for x, _ in C.series(t, "val/auc")]
    assert best in xs and xs[0] == 1 and len(xs) <= 32
    assert C.series(t, "select/auc")


@pytest.mark.parametrize("kind", ["xgb", "cat"])
def test_from_boosting_xgboost_and_catboost(tmp_path, kind):
    np = pytest.importorskip("numpy")
    lib = pytest.importorskip({"xgb": "xgboost", "cat": "catboost"}[kind])
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    X = rng.normal(size=(1200, 5))
    y = (X[:, 0] + rng.normal(0, 1, 1200) > 0).astype(int)
    tr_i, es_i, va_i = np.arange(0, 700), np.arange(700, 900), np.arange(900, 1200)
    if kind == "xgb":
        m = lib.XGBClassifier(n_estimators=200, learning_rate=0.1, early_stopping_rounds=15)
        m.fit(X[tr_i], y[tr_i], eval_set=[(X[es_i], y[es_i])], verbose=False)
        best = m.best_iteration + 1
    else:
        m = lib.CatBoostClassifier(iterations=200, learning_rate=0.1, verbose=False, allow_writing_files=False)
        m.fit(X[tr_i], y[tr_i], eval_set=(X[es_i], y[es_i]), early_stopping_rounds=15)
        best = m.get_best_iteration() + 1
    p = C.from_boosting(m, kind, tmp_path, 1, metric="auc", greater_is_better=True, proba=True,
                        X_val=X[va_i], score_fn=lambda pr: roc_auc_score(y[va_i], pr[:, 1]))
    t = C.read(p)
    assert any(e["event"] == "kept" and e["x"] == best for e in t["events"])
    assert best in [x for x, _ in C.series(t, "val/auc")]


def test_an_early_stopped_run_is_judged_up_to_its_kept_point(tmp_path):
    for k in range(3):
        tr = C.Trace(tmp_path, fold=k, unit="round", total=40, metric="auc", select="holdout", echo=False)
        for r in range(1, 41):
            tr.eval(r, val={"auc": 0.8 + 0.1 * min(r, 20) / 20 - 0.002 * max(0, r - 20)})
        tr.event("kept", x=20)
    d = C.diagnose(C.find(tmp_path))
    assert d["kept_frac"] == 0.5 and d["shape"] == "still_rising"  # up to its kept round, not the patience after
    assert "kept    at 50% of the run" in C.digest(C.find(tmp_path))


def test_from_boosting_of_a_model_without_rounds(tmp_path):
    class Plain:
        pass

    assert C.from_boosting(Plain(), "lgbm", tmp_path, 0, metric="auc", greater_is_better=True,
                           score_fn=lambda p: 0.5) is None


# ----------------------------------------------------------------------------- pictures
def test_figures(tmp_path):
    pytest.importorskip("matplotlib")
    from kgkit import curveplot as P

    run = _run(tmp_path / "run", "rise", off=0.004)
    parent = _run(tmp_path / "parent", "rise", seed=1)
    path, why = P.run_figure(run, tmp_path / "curves.png", parent, title="0042")
    assert why is None and path.stat().st_size > 1000
    path, alt, why = P.journey_figure([("0037 baseline", parent), ("0042 final", run)], tmp_path / "j.png")
    assert why is None and path.is_file()
    assert alt.startswith("0042 final leads 0037 baseline at every point of the schedule, +0.00")


def test_figures_without_matplotlib(tmp_path, monkeypatch):
    from kgkit import curveplot as P

    monkeypatch.setattr(P, "_plt", lambda: None)
    assert P.run_figure(_run(tmp_path, "rise", folds=1), tmp_path / "c.png") == (None, P.MISSING)
    assert P.journey_figure([], tmp_path / "j.png") == (None, None, P.MISSING)


def test_curves_is_standard_library_only(plugin_root):
    tree = ast.parse((plugin_root / "kgkit" / "curves.py").read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mods.add(node.module.split(".")[0])
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods


# ----------------------------------------------------------------------------- TrainBudget writes the curve
def test_train_budget_writes_the_trace_and_the_pruning_curve(tmp_path, capsys):
    from kgkit.budget import TrainBudget

    tb = TrainBudget(tmp_path, 1, 3, True, env={}, dist=None, metric="auc", select="last")
    for e in range(3):
        tb.start_epoch()
        for v in (0.9, 0.7):
            tb.train(loss=v)
        if e == 1:
            tb.eval(1.5, val={"auc": 0.705})
        assert tb.end_epoch(e, 0.7 + e / 100, val={"loss": 0.5}, opt={"lr": 1e-3}) == "continue"
        tb.kept(e)
    tb.write_status("done")
    legacy = json.loads((tmp_path / "curve_fold1.json").read_text(encoding="utf-8"))
    assert [p["score"] for p in legacy["points"]] == [0.7, 0.71, 0.72]
    t = C.read(tmp_path / "curves" / "fold1.jsonl")
    assert [p["x"] for p in t["points"]] == [1, 1.5, 2, 3] and t["status"] == "done"
    assert t["points"][0]["val"] == {"auc": 0.7, "loss": 0.5} and t["points"][0]["train"] == {"loss": 0.8}
    assert t["meta"]["select"] == "last" and t["meta"]["total"] == 3
    assert capsys.readouterr().out.count(C.TAG) == 4


def test_train_budget_records_why_a_fold_was_pruned(tmp_path):
    from kgkit.budget import TrainBudget

    tb = TrainBudget(tmp_path, 0, 10, True, env={}, dist=None, metric="auc")
    tb.end_epoch(3, 0.6)
    tb.prune_reason = "trails the baseline"  # what should_prune found
    tb.write_status("pruned", epoch=3)
    t = C.read(tmp_path / "curves" / "fold0.jsonl")
    assert t["status"] == "pruned" and t["reason"] == "trails the baseline"


def test_train_budget_without_a_metric_writes_no_trace(tmp_path):
    from kgkit.budget import TrainBudget

    tb = TrainBudget(tmp_path, 0, 2, True, env={}, dist=None)
    tb.train(loss=1.0)
    tb.end_epoch(0, 0.5)
    assert (tmp_path / "curve_fold0.json").is_file() and not (tmp_path / "curves").exists()


def test_a_new_run_of_the_same_name_starts_its_curve_afresh(tmp_path):
    from kgkit.budget import TrainBudget

    old = TrainBudget(tmp_path, 0, 10, True, env={}, dist=None, metric="auc")
    for e in range(10):
        old.end_epoch(e, 0.5 + e / 100)
    old.write_status("done")
    new = TrainBudget(tmp_path, 0, 4, True, env={}, dist=None, metric="auc", resume=False)
    new.end_epoch(0, 0.9)
    t = C.read(tmp_path / "curves" / "fold0.jsonl")
    assert t["meta"]["total"] == 4 and [p["x"] for p in t["points"]] == [1] and t["status"] is None


# ----------------------------------------------------------------------------- the ledger keeps them
def test_ledger_keeps_the_curves_with_digest_figure_and_diagnosis(tmp_path, capsys):
    from kgkit.experiment import Ledger, report_comparison

    led = Ledger(tmp_path)
    _run(tmp_path / "artifacts" / "base", "rise", seed=1)
    base = led.log("base", 0.9, fold_scores=[0.9] * 5, metric="auc", curves=tmp_path / "artifacts" / "base")
    _run(tmp_path / "artifacts" / "new", "rise", off=0.01)
    rec = led.log("new", 0.91, fold_scores=[0.91] * 5, metric="auc", parent=base["id"],
                  curves=tmp_path / "artifacts" / "new")
    cur = rec["curves"]
    assert cur["path"] == f"artifacts/{rec['id']}/curves" and cur["shape"] == "still_rising"
    assert cur["line"] == "curves: still rising at the end (5/5 folds), gap none, health ok"
    assert cur["vs_parent"]["id"] == base["id"] and cur["vs_parent"]["leads_from"] == 0.1
    d = tmp_path / cur["path"]
    assert sorted(p.name for p in d.glob("fold*.jsonl")) == [f"fold{k}.jsonl" for k in range(5)]
    digest = (d / "digest.txt").read_text(encoding="utf-8")
    assert digest.startswith(f"curves {rec['id']} |") and f"parent {base['id']}" in digest
    assert led.get(rec["id"])["curves"] == cur and len(json.dumps(cur)) < 1500
    if cur["plot"].endswith("curves.png"):
        assert (d / "curves.png").is_file()
    else:
        assert cur["plot"].startswith("skipped (matplotlib is not installed")
    assert len(led.load_curves(rec["id"])) == 5
    report_comparison(rec, root=tmp_path)
    assert f"{cur['line']} (digest: `kgkit curves {rec['id']}`)" in capsys.readouterr().out


def test_ledger_reads_a_parent_logged_before_traces(tmp_path):
    from kgkit.experiment import Ledger

    led = Ledger(tmp_path)
    old = tmp_path / "artifacts" / "old"
    old.mkdir(parents=True)
    for k in range(3):
        (old / f"curve_fold{k}.json").write_text(json.dumps({"fold": k, "epochs": 10, "greater_is_better": True,
            "points": [{"epoch": e, "score": 0.8 + e / 100} for e in range(10)]}), encoding="utf-8")
    base = led.log("old", 0.89, metric="auc")
    assert "curves" not in base and len(led.load_curves(base["id"])) == 3
    _run(tmp_path / "artifacts" / "new", "rise", folds=3, off=0.01)
    rec = led.log("new", 0.9, metric="auc", parent=base["id"], curves=tmp_path / "artifacts" / "new")
    assert rec["curves"]["vs_parent"]["folds"] == 3


def test_ledger_without_curves_and_with_broken_ones(tmp_path, capsys):
    from kgkit.experiment import Ledger

    led = Ledger(tmp_path)
    assert "curves" not in led.log("a", 0.5, curves=tmp_path / "nothing-here")
    (tmp_path / "bad" / "curves").mkdir(parents=True)
    (tmp_path / "bad" / "curves" / "fold0.jsonl").write_text("not json\n", encoding="utf-8")
    assert "curves" not in led.log("b", 0.5, curves=tmp_path / "bad")


# ----------------------------------------------------------------------------- kgkit curves
def _cli(args, cwd, plugin_root):
    import os
    import subprocess

    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(plugin_root), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-m", "kgkit", "curves", *args], cwd=cwd, env=env, capture_output=True,
                          text=True, timeout=120)


def test_cli_digest_raw_json_and_dir(tmp_path, plugin_root):
    from kgkit.experiment import Ledger

    led = Ledger(tmp_path)
    _run(tmp_path / "artifacts" / "base", "rise", seed=1)
    base = led.log("base", 0.9, metric="auc", curves=tmp_path / "artifacts" / "base")
    _run(tmp_path / "artifacts" / "new", "peak")
    rec = led.log("new", 0.9, metric="auc", parent=base["id"], curves=tmp_path / "artifacts" / "new")
    r = _cli([rec["id"]], tmp_path, plugin_root)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith(f"curves {rec['id']} |") and "peaked, then declined" in r.stdout
    assert f"parent {base['id']}" in r.stdout and r.stdout.isascii()
    r = _cli([rec["id"], "--fold", "2", "--series", "val/loss"], tmp_path, plugin_root)
    assert r.stdout.splitlines()[1] == "x\tt\tval/loss" and len(r.stdout.splitlines()) == 12
    r = _cli([rec["id"], "--json", "--vs", rec["id"]], tmp_path, plugin_root)
    assert json.loads(r.stdout)["vs_parent"]["end_gain"] == 0
    r = _cli(["artifacts/base"], tmp_path, plugin_root)
    assert r.stdout.startswith("curves base |") and "still rising" in r.stdout


def test_cli_without_curves_and_unknown_records(tmp_path, plugin_root):
    from kgkit.experiment import Ledger

    rec = Ledger(tmp_path).log("plain", 0.5)
    r = _cli([rec["id"]], tmp_path, plugin_root)
    assert r.returncode == 0 and r.stdout.startswith(f"no training curves for {rec['id']}")
    r = _cli(["nope"], tmp_path, plugin_root)
    assert r.returncode != 0 and "not found" in r.stderr


def test_cli_plot_and_showcase(tmp_path, plugin_root):
    pytest.importorskip("matplotlib")
    from kgkit.experiment import Ledger

    led = Ledger(tmp_path)
    ids = []
    for i, off in enumerate((0.0, 0.01, 0.02)):
        _run(tmp_path / "artifacts" / f"r{i}", "rise", off=off, seed=i)
        ids.append(led.log(f"r{i}", 0.9 + off, metric="auc", curves=tmp_path / "artifacts" / f"r{i}")["id"])
    r = _cli([ids[1], "--plot", "figs"], tmp_path, plugin_root)
    assert r.returncode == 0 and (tmp_path / "figs" / "curves.png").is_file()
    r = _cli(["--showcase", ",".join(ids), "--plot", "reports/figures"], tmp_path, plugin_root)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "reports" / "figures" / "learning_curves.png").is_file()
    assert f"alt text: {ids[2]} leads {ids[0]} at every point of the schedule" in r.stdout


# ----------------------------------------------------------------------------- readers: ideas, seeds, time, status
@pytest.mark.parametrize("shape,key,words", [("rise", "still_rising", "longer schedule"),
                                             ("peak", "peaked_declined", "regularize"),
                                             ("plateau", "plateau", "shorter schedule")])
def test_a_diagnosis_suggests_one_backlog_idea(tmp_path, shape, key, words):
    d = C.diagnose(_run(tmp_path, shape))
    assert d["hint_key"] == key
    i = C.idea(d, "e7")
    assert words in i["idea"] and "e7" in i["idea"] and i["source"] == "curves:e7"
    assert i["evidence"].startswith("curves e7: ") and 1 <= i["gain"] <= 5 and 0 < i["prob"] < 1
    cmd = C.idea_command(d, "e7")
    assert cmd.startswith('kgkit backlog add "') and "--first-experiment" in cmd and cmd.isascii()


def test_bugs_and_gains_elsewhere_suggest_no_idea():
    assert C.idea({"shape": "still_rising", "health": ["nan 2/5"]}, "e1") is None
    assert C.idea({"shape": "plateau", "kept_frac": 0.5}, "e1") is None
    assert C.idea({"shape": "short"}, "e1") is None


def test_seed_replicas_measure_the_noise(tmp_path):
    rng = random.Random(3)
    for seed in (0, 1, 2):
        for k in range(3):
            tr = C.Trace(tmp_path, fold=k, unit="epoch", total=5, metric="auc", seed=seed, echo=False)
            for e in range(5):
                tr.eval(e + 1, val={"auc": 0.8 + 0.02 * e + rng.gauss(0, 0.004)})
            tr.end("done")
    traces = C.find(tmp_path)
    s = C.seed_spread(traces, "val/auc")
    assert s["folds"] == 3 and s["seeds"] == 3 and 0 < s["sd"] < 0.02
    d = C.diagnose(traces, traces)
    assert d["seed_sd"] == s["sd"]
    text = C.digest(traces, d, traces, title="x", parent_id="x")
    assert "seeds   3 seeds per fold" in text and "within the seed noise" in text
    assert C.seed_spread(_run(tmp_path / "one", "rise"), "val/auc") is None


def test_the_parent_compared_in_compute_time():
    def tr(fold, total_s, vals):
        n = len(vals)
        return {"meta": {"fold": fold, "unit": "epoch", "total": n, "metric": {"name": "auc", "greater_is_better": True}},
                "points": [{"x": i + 1, "t": total_s * (i + 1) / n, "val": {"auc": v}} for i, v in enumerate(vals)],
                "events": []}
    parent = [tr(k, 100, [0.80, 0.84, 0.86, 0.87, 0.88]) for k in range(3)]
    run = [tr(k, 200, [0.82, 0.86, 0.88, 0.89, 0.90]) for k in range(3)]
    vs = C.compare(run, parent)
    assert vs["time_ratio"] == 2 and vs["reaches_parent_final_time"] == 1.2
    fast = [tr(k, 0.5, [0.8, 0.9]) for k in range(3)]
    assert "time_ratio" not in C.compare(fast, fast)
    d = C.diagnose(run, parent)
    assert "time    compute 2.00x the parent's time; reaches the parent's final score after 120% of the parent's time" in \
        C.digest(run, d, parent, title="r", parent_id="p")


def test_brief_line_of_a_record():
    rec = {"id": "e3", "curves": {"line": "curves: plateau (5/5 folds), gap none, health ok", "hint": "go elsewhere"}}
    assert C.brief_line(rec) == ("Baseline e3 curves: plateau (5/5 folds), gap none, health ok; hint: go elsewhere "
                                 "(`kgkit curves e3`)")
    assert C.brief_line({"id": "e4"}) is None and C.brief_line({"id": "e5", "curves": "odd"}) is None


def test_cli_offers_the_idea_once_and_status_shows_the_baseline_curves(tmp_path, plugin_root):
    import os
    import subprocess

    from kgkit.backlog import Backlog
    from kgkit.experiment import Ledger

    (tmp_path / ".kaggle-gm").mkdir()
    (tmp_path / ".kaggle-gm" / "competition.json").write_text(json.dumps(
        {"slug": "demo", "metric": "auc", "greater_is_better": True}), encoding="utf-8")
    led = Ledger(tmp_path)
    _run(tmp_path / "artifacts" / "base", "rise")
    rec = led.log("base", 0.9, metric="auc", curves=tmp_path / "artifacts" / "base")
    led.decide(rec["id"], "baseline")
    r = _cli([rec["id"]], tmp_path, plugin_root)
    assert "idea    if you agree, queue it" in r.stdout and "kgkit backlog add" in r.stdout
    i = C.idea(led.get(rec["id"])["curves"], rec["id"])
    Backlog(tmp_path).add(i["idea"], source=i["source"])
    r = _cli([rec["id"]], tmp_path, plugin_root)
    assert "idea    already in the backlog: #1" in r.stdout and "kgkit backlog add" not in r.stdout
    assert json.loads(_cli([rec["id"], "--json"], tmp_path, plugin_root).stdout)["idea"]["backlog"] == 1
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(plugin_root), os.environ.get("PYTHONPATH", "")]))
    out = subprocess.run([sys.executable, "-m", "kgkit", "status", "--offline"], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=120).stdout
    assert f"baseline {rec['id']} curves: still rising at the end" in out
    assert f"(`kgkit curves {rec['id']}`)" in out


def test_a_boosting_run_gets_the_idea_in_rounds():
    d = {"shape": "still_rising", "unit": "round", "agree": "5/5", "health": []}
    i = C.idea(d, "e2")
    assert i["idea"] == "more boosting rounds for e2" and "n_estimators" in i["first_experiment"]
    assert "epochs" not in i["first_experiment"]


# ----------------------------------------------------------------------------- live view: the [kgcurve] lines
def test_echo_lines_carry_the_metric_live_points_and_the_baseline(tmp_path, capsys, monkeypatch):
    tr = C.Trace(tmp_path, fold=1, unit="epoch", total=4, metric="logloss", greater_is_better=False, live_every=0.01)
    monkeypatch.setattr(C.time, "time", lambda: 1e9)
    tr.eval(1, val={"logloss": 0.5}, ref=0.52)
    monkeypatch.setattr(C.time, "time", lambda: 1e9 + 1)
    tr.train(loss=0.4)
    lines = [json.loads(x[len(C.TAG):]) for x in capsys.readouterr().out.splitlines() if x.startswith(C.TAG)]
    ev, live = lines
    assert ev["m"] == "logloss" and ev["hi"] == 0 and ev["ref"] == 0.52 and ev["of"] == 4 and "live" not in ev
    assert live["live"] == 1 and live["train"] == {"loss": 0.4} and "ref" not in live


def test_a_log_gives_back_the_running_curves(tmp_path, capsys):
    for k in (0, 1):
        tr = C.Trace(tmp_path, fold=k, unit="epoch", total=10, metric="auc")
        for e in range(6):
            tr.eval(e + 1, val={"auc": 0.8 + 0.02 * min(e, 3) - 0.01 * max(0, e - 3) * (k == 1)},
                    ref=0.79 + 0.02 * e)
    out = capsys.readouterr().out
    log = "\n".join(f"[fold {i % 2}] {line}" for i, line in enumerate(out.splitlines())) + "\nnoise [kgcurve] {bad"
    traces = C.from_log(log)
    assert [t["meta"]["fold"] for t in traces] == [0, 1] and len(traces[0]["points"]) == 6
    assert traces[0]["meta"]["metric"] == {"name": "auc", "greater_is_better": True}
    # a resumed fold re-evaluates from its checkpoint: the later points are replaced
    again = C.from_log(log + '\n[kgcurve] {"f":0,"x":3,"u":"epoch","of":10,"val":{"auc":0.7}}')
    assert [p["x"] for p in again[0]["points"]] == [1, 2, 3] and again[0]["points"][-1]["val"]["auc"] == 0.7
    lines = C.live_lines(traces)
    assert lines[0].startswith("fold 0: auc 0.86 at epoch 6/10 (best 0.86 at 4)") and "health ok" in lines[0]
    assert "baseline 0.89 at the same point (-0.03)" in lines[0]
    assert "past its peak" in lines[1]
    assert C.from_log("no curve here") == [] and C.live_lines([]) == []


def test_live_lines_before_the_first_evaluation():
    tr = C.from_log('[kgcurve] {"f":0,"x":0,"u":"epoch","of":5,"m":"auc","hi":1,"live":1,"train":{"loss":0.61}}')
    assert C.live_lines(tr) == ["fold 0: no evaluation yet; train loss 0.61"]


def test_train_budget_prints_the_baseline_it_prunes_against(tmp_path, capsys):
    from kgkit.budget import TrainBudget

    base = tmp_path / "base"
    base.mkdir()
    (base / "curve_fold0.json").write_text(json.dumps({"fold": 0, "epochs": 4, "greater_is_better": True,
        "points": [{"epoch": e, "score": 0.7 + 0.05 * e} for e in range(4)]}), encoding="utf-8")
    tb = TrainBudget(tmp_path / "run", 0, 8, baseline=base, metric="auc", env={})
    tb.end_epoch(3, 0.8)  # 4 of 8 epochs: half the schedule, where the baseline scored 0.75
    ev = [json.loads(x[len(C.TAG):]) for x in capsys.readouterr().out.splitlines() if x.startswith(C.TAG)][-1]
    assert ev["ref"] == 0.75 and ev["val"]["auc"] == 0.8


def test_gpu_reads_the_curve_lines_of_a_running_log():
    from kgkit import gpu as G

    log = json.dumps([{"stream_name": "stdout", "time": 1.0, "data":
                       '[kgcurve] {"f":0,"x":2,"u":"epoch","of":4,"m":"auc","hi":1,"val":{"auc":0.81}}\n'}])
    # the JSON entries `kaggle kernels logs` prints (what the bad-machine check passes on) and plain text alike
    assert G.live_curve_lines(".", "u/k", log_text=log)[0].startswith("fold 0: auc 0.81 at epoch 2/4")
    text = '[kgcurve] {"f":0,"x":2,"u":"epoch","of":4,"m":"auc","hi":1,"val":{"auc":0.81}}\n'
    assert G.live_curve_lines(".", "u/k", log_text=text)[0].startswith("fold 0: auc 0.81 at epoch 2/4")


def test_gpu_wait_prints_curve_lines_when_they_change(monkeypatch, capsys):
    import datetime as dt

    from kgkit import gpu as G

    seq = iter([["fold 0: a"], ["fold 0: a"], ["fold 0: b"]])
    monkeypatch.setattr(G, "live_curve_lines", lambda root, k, log_text=None: next(seq))
    t0, now = G._now(), [None]
    monkeypatch.setattr(G, "_now", lambda: now[0])
    st: dict = {}
    for s in (0, 100, 400, 800):  # read at 0, 400 and 800: not at 100, inside CURVE_CHECK_EVERY_S
        now[0] = t0 + dt.timedelta(seconds=s)
        G._check_curves(".", "u/k", st)
    out = capsys.readouterr().out
    assert out.count("u/k curve: fold 0: a") == 1 and out.count("u/k curve: fold 0: b") == 1


