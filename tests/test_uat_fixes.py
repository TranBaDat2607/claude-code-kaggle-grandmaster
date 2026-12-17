"""Regression tests for the UAT reports #15-#26 and #30: backlog costs, GPU reservations and TPU support, pushes
of any kernel folder, holdout+LB workspaces, LB-only ledger records, dataset downloads, the GBDT template, the
credential guard and public notebooks' scores on record."""

import ast
import datetime as dt
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kgkit import backlog as B
from kgkit import datasets as DS
from kgkit import gpu as G
from kgkit import kernels as K
from kgkit import state as S
from kgkit.experiment import Ledger


def _cp(stdout="", rc=0, stderr=""):
    return subprocess.CompletedProcess([], rc, stdout, stderr)


class FakeKaggle:
    """Stands in for gpu.run_kaggle: maps a command prefix to output and records every call."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def __call__(self, args, timeout=600, env=None):
        self.calls.append(list(args))
        self.envs = [*getattr(self, "envs", []), env]
        for prefix, out in self.routes:
            if args[:len(prefix)] == list(prefix):
                return out(args) if callable(out) else out
        return _cp("", 1, "no route")


@pytest.fixture
def ws(tmp_path):
    S.CompetitionState(slug="demo", metric="auc", deadline=(dt.date.today() + dt.timedelta(days=20)).isoformat()
                       ).save(tmp_path)
    return tmp_path


def _quota(root, gpu_left=18.0, tpu_left=20.0, fetched=None, refresh="2099-01-03T00:00:00Z"):
    q = {"used_h": 30 - gpu_left, "remaining_h": gpu_left, "total_h": 30.0, "refresh_at": refresh,
         "fetched_at": fetched or G._iso(G._now()),
         "tpu": {"used_h": 20 - tpu_left, "remaining_h": tpu_left, "total_h": 20.0,
                 "refresh_at": "2099-01-03T00:00:00Z", "fetched_at": fetched or G._iso(G._now())}}
    G.quota_path(root).write_text(json.dumps(q))
    return q


# ----------------------------------------------------------------------------- #15 backlog
def test_backlog_add_keeps_status_and_result(ws):
    bl = B.Backlog(ws)
    i = bl.add("S6 as a 4th equal leg", gain=1, prob=0.05, cost=2, status="dropped", result="too correlated")
    assert i["status"] == "dropped" and i["result"] == "too correlated"
    assert bl.ranked() == []  # a dropped idea never enters the ranked to-do list
    with pytest.raises(ValueError):
        bl.add("x", status="maybe")


def test_backlog_background_gpu_hours_rank_against_the_quota(ws):
    _quota(ws, gpu_left=18.0, refresh=G._iso(G._now() + dt.timedelta(hours=32)))  # + 3 resets before the deadline
    bl = B.Backlog(ws)
    bl.add("re-decide final picks", gain=3, prob=0.6, cost=0.5)
    bl.add("R7 OOF teacher", gain=2, prob=0.4, cost=8)
    retrain = bl.add("S6-recipe retrain", gain=3, prob=0.35, cost=2, gpu_hours=28)
    ranked = [i["idea"] for i in bl.ranked()]
    assert ranked.index("S6-recipe retrain") < ranked.index("R7 OOF teacher")
    assert bl.gpu_budget() == pytest.approx(18 + 3 * 30)
    # 28 GPU hours fit in the budget, so they count at GPU_WEIGHT
    assert bl.score(retrain) == pytest.approx(3 * 0.35 / (2 + B.GPU_WEIGHT * 28))
    # beyond the budget the hours count in full
    assert B.score(retrain, gpu_budget=10) == pytest.approx(3 * 0.35 / (2 + B.GPU_WEIGHT * 10 + 18))
    table = bl.table()
    assert "| human h | GPU h |" in table and "GPU budget until the deadline" in table


def test_backlog_cli_add_status(ws, monkeypatch, capsys):
    from kgkit import cli

    monkeypatch.chdir(ws)
    cli.main(["backlog", "add", "idea", "--gain", "2", "--cost", "1", "--status", "dropped", "--result", "no"])
    assert "status dropped" in capsys.readouterr().out
    assert B.Backlog(ws).items()[0]["result"] == "no"


# ----------------------------------------------------------------------------- #111 backlog set fields
def test_backlog_set_updates_every_field_add_records(ws, monkeypatch, capsys):
    """kg-experiment marks an idea running with `backlog set` when it designs the first experiment: every field
    `add` records (the command of the first experiment, its source, ...) must be settable on an existing idea."""
    from kgkit import cli

    add_flags = set(cli._BACKLOG_ACTIONS["add"][2].split())
    set_flags = set(cli._BACKLOG_ACTIONS["set"][2].split())
    assert add_flags <= set_flags, f"backlog set lacks {sorted(add_flags - set_flags)}"

    monkeypatch.chdir(ws)
    cli.main(["backlog", "add", "idea", "--gain", "2", "--prob", "0.5", "--cost", "1"])
    cmd = "python src/train.py --flag"
    cli.main(["backlog", "set", "1", "--first-experiment", cmd, "--source", "forum", "--status", "running"])
    i = B.Backlog(ws).items()[0]
    assert (i["first_experiment"], i["source"], i["status"]) == (cmd, "forum", "running")
    # an option left out keeps the stored value
    cli.main(["backlog", "set", "1", "--result", "ok"])
    i = B.Backlog(ws).items()[0]
    assert (i["first_experiment"], i["source"], i["result"]) == (cmd, "forum", "ok")
    capsys.readouterr()


# ----------------------------------------------------------------------------- #16 reservations
def test_finished_and_superseded_runs_release_their_reservation(ws):
    _quota(ws, gpu_left=18.23)
    now = G._iso(G._now())
    for k in ("u/cache-a", "u/cache-b"):
        G.record_push(ws, {"kernel": k, "version": 1, "hours": 12.0, "pushed_at": now, "status": "pushed"})
    G.record_push(ws, {"kernel": "u/dev", "version": 1, "hours": 12.0, "pushed_at": now, "status": "pushed"})
    G.record_push(ws, {"kernel": "u/dev", "version": 2, "hours": 2.0, "pushed_at": now, "status": "pushed"})
    assert [r["status"] for r in G.runs(ws)] == ["pushed", "pushed", "superseded", "pushed"]
    assert G.available_hours(ws) == pytest.approx(18.23 - 26, abs=0.05)
    G.note_status(ws, "u/cache-a", "complete")
    G.note_status(ws, "u/cache-b", "error")
    assert G.available_hours(ws) == pytest.approx(18.23 - 2, abs=0.05)
    assert G.release(ws, "u/dev") == 1 and G.available_hours(ws) == pytest.approx(18.23)
    assert G.active_runs(ws) == []


def test_refresh_runs_and_quota_report_list_reservations(ws, monkeypatch):
    _quota(ws, gpu_left=10.0)
    G.record_push(ws, {"kernel": "u/a", "version": 3, "hours": 4.0, "pushed_at": G._iso(G._now()),
                       "status": "pushed", "via": "kaggle-cli"})
    txt = G.quota_report(ws, refresh=False)
    assert "u/a v3 [pushed, cap 4h, via kaggle CLI]" in txt and "gpu release" in txt
    fake = FakeKaggle([(["kernels", "status"], _cp('u/a has status "KernelWorkerStatus.COMPLETE"'))])
    monkeypatch.setattr(G, "run_kaggle", fake)
    assert G.refresh_runs(ws) == {"u/a": "complete"}
    assert G.runs(ws)[-1]["status"] == "complete" and G.available_hours(ws) == pytest.approx(10.0)


def test_stale_entries_are_not_in_flight(ws):
    old = G._iso(G._now() - dt.timedelta(hours=30))
    G.log_run(ws, {"kernel": "u/old", "hours": 12.0, "pushed_at": old, "status": "pushed"})
    G.log_run(ws, {"kernel": "u/tpu", "hours": 8.8, "accelerator": "TpuV5E8", "pushed_at": old, "status": "queued"})
    assert [r["kernel"] for r in G.active_runs(ws)] == ["u/tpu"]  # a TPU job may queue for a day
    _quota(ws)
    assert G.in_flight_hours(ws, G.cached_quota(ws, "TPU"), "TPU") == pytest.approx(8.8)  # queued: full cap
    assert G.in_flight_hours(ws, G.cached_quota(ws)) == 0


def test_kaggle_username_from_config_view(monkeypatch, tmp_path):
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path))  # no kaggle.json: an access-token login
    monkeypatch.setattr(G, "_USERNAME", {})
    out = "Configuration values from x\n- username: tranbadat\n- auth_method: ACCESS_TOKEN\n- path: None\n"
    fake = FakeKaggle([(["config", "view"], _cp(out))])
    monkeypatch.setattr(G, "run_kaggle", fake)
    assert G.kaggle_username() == "tranbadat"
    assert G.kaggle_username() == "tranbadat" and len(fake.calls) == 1  # probed once
    (tmp_path / "kaggle.json").write_text(json.dumps({"username": "fromfile", "key": "k"}))
    assert G.kaggle_username() == "fromfile"


def test_diagnose_short_run_is_not_input_bound():
    rep = {"gpus": ["T4", "T4"], "elapsed_s": 324, "resource": "GPU",
           "gpu_util": {"0": {"util_mean": 10.0, "n": 10}, "1": {"util_mean": 0.0, "n": 10}}}
    msgs = " ".join(G.diagnose(rep))
    assert "too short to diagnose" in msgs and "input-bound" not in msgs and "idle" not in msgs
    rep.update(elapsed_s=7200, gpu_util={"0": {"util_mean": 30.0, "n": 240}, "1": {"util_mean": 31.0, "n": 240}})
    assert "input-bound" in " ".join(G.diagnose(rep))


# ----------------------------------------------------------------------------- #19 push of any kernel folder
def _notebook_kernel(root, gpu=True, sources=()):
    k = root / "kernels" / "r6-gold58"
    k.mkdir(parents=True)
    meta = {"id": "me/r6-gold58", "code_file": "nb.ipynb", "kernel_type": "notebook", "enable_gpu": gpu,
            "enable_tpu": False, "kernel_sources": list(sources)}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (k / "kernel-metadata.json").write_text(json.dumps(meta))
    (k / "nb.ipynb").write_text("{}")
    return k


def _push_routes(status_by_kernel=None, busy=()):
    status_by_kernel = status_by_kernel or {}

    def status(args):
        return _cp(f'{args[2]} has status "{status_by_kernel.get(args[2], "KernelWorkerStatus.COMPLETE")}"')

    rows = [{"ref": k, "lastRunTime": G._now().strftime("%Y-%m-%dT%H:%M:%S")} for k in busy]
    return [(["kernels", "status"], status),
            (["kernels", "list"], _cp(json.dumps(rows))),
            (["quota"], _cp(json.dumps([{"resource": "GPU", "used": "10h", "remaining": "20h", "total": "30h",
                                          "refreshAt": "2099-01-03T00:00:00"},
                                         {"resource": "TPU", "used": "0h", "remaining": "20h", "total": "20h",
                                          "refreshAt": "2099-01-03T00:00:00"}]))),
            (["kernels", "push"], _cp("Kernel version 7 successfully pushed.  Please check progress at "
                                      "https://www.kaggle.com/code/me/r6-gold58"))]


def test_push_notebook_folder_needs_hours_then_logs(ws, monkeypatch):
    k = _notebook_kernel(ws)
    fake = FakeKaggle(_push_routes())
    monkeypatch.setattr(G, "run_kaggle", fake)
    with pytest.raises(SystemExit, match="--hours"):
        G.push(ws, k)
    rec = G.push(ws, k, hours=0.75)
    assert rec["kernel"] == "me/r6-gold58" and rec["version"] == 7 and rec["jobs"] == ["notebook"]
    assert rec["accelerator"] == "NvidiaTeslaT4" and rec["resource"] == "GPU"
    push = next(c for c in fake.calls if c[:2] == ["kernels", "push"])
    assert push[push.index("-t") + 1] == "2700" and "--accelerator" in push
    assert G.runs(ws)[-1]["hours"] == 0.75


def test_push_refuses_while_an_input_kernel_runs(ws, monkeypatch):
    k = _notebook_kernel(ws, sources=["me/s6t-r1-train"])
    fake = FakeKaggle(_push_routes({"me/s6t-r1-train": "KernelWorkerStatus.RUNNING"}))
    monkeypatch.setattr(G, "run_kaggle", fake)
    with pytest.raises(SystemExit, match="bound when a kernel is pushed"):
        G.push(ws, k, hours=1)
    assert not any(c[:2] == ["kernels", "push"] for c in fake.calls)


def test_push_refuses_when_gpu_session_slots_are_full(ws, monkeypatch):
    k = _notebook_kernel(ws)
    now = G._iso(G._now())
    for kern in ("me/a", "me/b"):
        G.log_run(ws, {"kernel": kern, "accelerator": "NvidiaTeslaT4", "hours": 3, "pushed_at": now, "status": "running"})
    fake = FakeKaggle(_push_routes({"me/a": "KernelWorkerStatus.RUNNING", "me/b": "KernelWorkerStatus.QUEUED"},
                                   busy=["me/a", "me/b"]))
    monkeypatch.setattr(G, "run_kaggle", fake)
    with pytest.raises(SystemExit, match="2 batch GPU session"):
        G.push(ws, k, hours=1)


def test_cancel_advice():
    assert "kaggle kernels delete me/x -y" in G.cancel_advice("me/x", "queued")
    assert "Stop" in G.cancel_advice("me/x", "running")


# ----------------------------------------------------------------------------- #18 TPU
def test_parse_quota_keeps_tpu(ws):
    q = G.parse_quota('[{"resource": "GPU", "used": "12.86h", "remaining": "17.14h", "total": "30.00h", '
                      '"refreshAt": "2026-10-24T00:00:00"}, {"resource": "TPU", "used": "2.18h", '
                      '"remaining": "17.82h", "total": "20.00h", "refreshAt": "2026-10-24T00:00:00"}]')
    assert q["remaining_h"] == pytest.approx(17.14) and q["tpu"]["remaining_h"] == pytest.approx(17.82)
    G.quota_path(ws).write_text(json.dumps(q))
    assert G.cached_quota(ws, "TPU")["total_h"] == 20
    assert "Kaggle TPU quota" in G.quota_report(ws, refresh=False)


def test_tpu_build_runner_and_collect(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    S.CompetitionState(slug="demo-comp", metric="auc").save(root)
    (root / "data").mkdir()
    pd.DataFrame({"id": range(8), "fold": np.arange(8) % 2}).to_csv(root / "data" / "folds.csv", index=False)
    (root / "src").mkdir()
    (root / "src" / "chip.py").write_text(
        "import os, sys\nprint('fold', sys.argv[1], 'chip', os.environ.get('TPU_VISIBLE_CHIPS'), "
        "os.environ.get('PJRT_DEVICE'), os.environ.get('TPU_PROCESS_ADDRESSES'))\n")
    with pytest.raises(SystemExit, match="session limit"):
        G.build_kernel(root, "x", f'"{sys.executable}" src/chip.py {{fold}}', hours=10, user="me", accelerator="TpuV5E8")
    with pytest.raises(SystemExit, match="TpuV5E8"):
        G.build_kernel(root, "x", "true", hours=1, user="me", accelerator="TpuV5E4")
    kdir = G.build_kernel(root, "x", f'"{sys.executable}" src/chip.py {{fold}}', hours=8.8, user="me",
                          accelerator="TpuV5E8")
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    assert meta["enable_tpu"] is True and meta["enable_gpu"] is False and meta["machine_shape"] == "TpuV5E8"
    assert json.loads((kdir / "kg-train.json").read_text())["resource"] == "TPU"
    base = tmp_path / "k"
    (base / "input" / "demo-comp").mkdir(parents=True)
    env = dict(os.environ, KAGGLE_INPUT=str(base / "input"), KAGGLE_WORKING=str(base / "working"),
               KG_RUN_DIR=str(base / "run"), KG_FAKE_TPU_CHIPS="2")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(kdir / meta["code_file"])], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "tpu chip 0" in r.stdout and "tpu chip 1" in r.stdout and "TPU-hours" in r.stdout
    logs = {f.name: f.read_text() for f in (base / "working" / "logs").glob("x_fold*.log")}
    chips = sorted(l.split()[3] for l in logs.values())
    assert chips == ["0", "1"] and all("TPU localhost:847" in l for l in logs.values())
    rep = json.loads((base / "working" / "kg_run.json").read_text())
    assert rep["resource"] == "TPU" and rep["gpus"] == [] and len(rep["devices"]) == 2
    G.log_run(root, {"kernel": "me/x-train", "version": 1, "accelerator": "TpuV5E8", "resource": "TPU",
                     "hours": 8.8, "pushed_at": G._iso(G._now()), "status": "running"})
    res = G.collect(root, "me/x-train", from_dir=base / "working")
    run = G.runs(root)[-1]
    assert run.get("tpu_hours") is not None and run.get("gpu_hours") is None
    assert "TPU-hours" in res["summary"] and "total GPU-hours accounted: 0.00" in G.run_table(root)


def test_plan_suggests_tpu_when_gpu_is_gone(ws):
    _quota(ws, gpu_left=0.2, tpu_left=20)
    txt = G.plan(ws, refresh=False)
    assert "TPU: 20.0h" in txt and "GPU quota is used up" in txt


def test_hook_resource_for_tpu_metadata(plugin_root):
    sys.path.insert(0, str(plugin_root / "hooks"))
    import _common as C

    assert C.push_resource({}, {"enable_tpu": True, "machine_shape": "TpuV5E8"}) == "TPU"
    assert C.push_resource({}, {"enable_gpu": True}) == "GPU"
    assert C.push_resource({"accelerator": "none"}, {"enable_gpu": True}) is None
    assert C.push_resource({}, {}) is None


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


# ----------------------------------------------------------------------------- #23 datasets
def test_datasets_pull_falls_back_to_per_file(tmp_path, monkeypatch):
    pages = {None: ("Next Page Token = tok2\n", [{"name": "a.csv", "size": 3}, {"name": "sub/b.npy", "size": 4}]),
             "tok2": ("", [{"name": "big.parquet", "size": 5}])}

    def files(args):
        tok = args[args.index("--page-token") + 1] if "--page-token" in args else None
        head, rows = pages[tok]
        return _cp(head + json.dumps(rows))

    def download(args):
        if "-f" not in args:
            return _cp("Dataset URL: x", 1, "404 Client Error: Not Found for url: https://api.kaggle.com/v1/"
                                            "datasets.DatasetApiService/DownloadDataset")
        name, dest = args[args.index("-f") + 1], Path(args[args.index("-p") + 1])
        base = name.split("/")[-1]
        if base.endswith(".parquet"):  # the CLI zips large files
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr(base, b"12345")
            (dest / (base + ".zip")).write_bytes(buf.getvalue())
        else:
            (dest / base).write_bytes(b"x" * (3 if base == "a.csv" else 4))
        return _cp("")

    fake = FakeKaggle([(["datasets", "files"], files), (["datasets", "download"], download)])
    monkeypatch.setattr(DS, "run_kaggle", fake)
    res = DS.pull("o/lib", tmp_path / "out")
    assert res["mode"] == "per-file" and res["failed"] == [] and "404" in res["whole_error"]
    assert sorted(res["files"]) == ["a.csv", "big.parquet", "sub/b.npy"]
    assert (tmp_path / "out" / "sub" / "b.npy").is_file() and (tmp_path / "out" / "big.parquet").read_bytes() == b"12345"
    assert not (tmp_path / "out" / "big.parquet.zip").exists()
    n = len(fake.calls)
    DS.pull("o/lib", tmp_path / "out", files="*.csv")  # present with the right size: skipped
    assert not any(c[:2] == ["datasets", "download"] for c in fake.calls[n:])


# ----------------------------------------------------------------------------- #22 subprocess decoding
@pytest.mark.parametrize("rel", ["kgkit/gpu.py", "kgkit/discussions.py", "kgkit/kernels.py", "kgkit/pages.py",
                                 "kgkit/cli.py", "kgkit/datasets.py"])
def test_captured_kaggle_output_is_decoded_as_utf8(plugin_root, rel):
    """On Windows, text=True alone decodes with cp1252 and the CLI's tqdm bar (byte 0x8f) crashes it."""
    tree = ast.parse((plugin_root / rel).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "run":
            kw = {k.arg: k.value for k in node.keywords}
            first = node.args[0] if node.args else None
            is_git = isinstance(first, ast.List) and first.elts and getattr(first.elts[0], "value", "") == "git"
            if "capture_output" in kw and not is_git:
                assert "encoding" in kw, f"{rel}:{node.lineno} captures output without encoding="


# ----------------------------------------------------------------------------- #24 GBDT template
def test_gbdt_template_name_follows_model(tmp_path, plugin_root):
    from test_templates import _make_ws, _run

    w = _make_ws(tmp_path, plugin_root, "binary")
    out = _run(["src/train_gbdt.py", "--model", "hgb", "--smoke", "--device", "cuda"], w, plugin_root)
    assert "[hgb_baseline]" in out and "no effect on hgb" in out
    src = (plugin_root / "templates" / "train_gbdt.py").read_text(encoding="utf-8")
    assert 'DEVICE_PARAMS = {"cuda": {"xgb": {"device": "cuda"}, "cat": {"task_type": "GPU"}}}' in src


# ----------------------------------------------------------------------------- #26 credential guard
def _pre(plugin_root, cmd, cwd):
    import shutil

    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("needs a POSIX sh")
    r = subprocess.run([sh, str(plugin_root / "hooks" / "run.sh"), "pre_tool.py"],
                       input=json.dumps({"hook_event_name": "PreToolUse", "tool_name": "Bash",
                                         "tool_input": {"command": cmd}, "cwd": str(cwd)}),
                       capture_output=True, text=True, timeout=60)
    return json.loads(r.stdout)["hookSpecificOutput"] if r.stdout.strip() else None


def test_credential_guard_allows_username_and_prose(plugin_root, tmp_path):
    allowed = [
        "python -c \"import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])\"",
        "cat > issue.md <<'EOF'\nThe username comes from the username field of kaggle.json; we ran\n"
        "cat ~/.kaggle/kaggle.json once and the hook blocked it.\nEOF",
        'git commit -m "docs: never print ~/.kaggle/access_token or kaggle.json"',
        'gh issue create --title "hook" --body "reading kaggle.json is blocked; type the path"',
        "python -m kgkit whoami",
    ]
    for cmd in allowed:
        assert _pre(plugin_root, cmd, tmp_path) is None, cmd
    denied = [
        "python -c \"import json;print(json.load(open('/home/u/.kaggle/kaggle.json')))\"",
        "python -c \"print(open('/home/u/.kaggle/kaggle.json').read())\"",
        "python -c \"import json;d=json.load(open('kaggle.json'));print(d['username'], d['key'])\"",
        "python - <<'EOF'\nprint(open('/home/u/.kaggle/kaggle.json').read())\nEOF",
        "ls && cat ~/.kaggle/kaggle.json",
        "(Get-Content $HOME\\.kaggle\\kaggle.json | ConvertFrom-Json).username",
        "jq . ~/.kaggle/kaggle.json",
        "grep key ~/.kaggle/kaggle.json",
        "python -c \"import os; print(os.environ['KAGGLE_KEY'])\"",
    ]
    for cmd in denied:
        out = _pre(plugin_root, cmd, tmp_path)
        assert out and out["permissionDecision"] == "deny", cmd


def test_compound_command_checks_every_push(plugin_root, tmp_path):
    S.CompetitionState(slug="demo").save(tmp_path)
    k = tmp_path / "kernels" / "r6"
    k.mkdir(parents=True)
    (k / "kernel-metadata.json").write_text(json.dumps({"id": "me/r6", "enable_gpu": True,
                                                         "machine_shape": "NvidiaTeslaT4"}))
    _quota(tmp_path, gpu_left=0.5)
    cmd = ("kaggle kernels push --help 2>&1 | grep accel | head; "
           "kaggle kernels push -p kernels/r6 -t 2700 2>&1 | tail -3")
    out = _pre(plugin_root, cmd, tmp_path)
    assert out and out["permissionDecision"] == "ask" and "me/r6" in out["permissionDecisionReason"]
    import shutil

    post = {"hook_event_name": "PostToolUse", "tool_name": "Bash", "tool_input": {"command": cmd},
            "tool_response": {"stdout": "usage: kaggle kernels push ...\nKernel version 5 successfully pushed.  "
                                        "Please check progress at https://www.kaggle.com/code/me/r6"},
            "cwd": str(tmp_path)}
    r = subprocess.run([shutil.which("sh"), str(plugin_root / "hooks" / "run.sh"), "post_tool.py"],
                       input=json.dumps(post), capture_output=True, text=True, timeout=60)
    assert "me/r6 v5 logged" in r.stdout
    run = G.runs(tmp_path)[-1]
    assert run["kernel"] == "me/r6" and run["version"] == 5 and run["hours"] == 0.75


# ----------------------------------------------------------------------------- #30 public scores of notebooks
from types import SimpleNamespace  # noqa: E402

from kgkit import kaggle_search as KS  # noqa: E402


def _doc(ref, score):
    owner, slug = ref.split("/")
    return SimpleNamespace(owner_user=SimpleNamespace(user_name=owner), owner_organization=None, slug=slug,
                           kernel_document=SimpleNamespace(best_public_score=score))


def test_search_lookup_matches_owner_and_slug():
    calls = []

    def search(query, pages, by_votes):
        calls.append((query, pages, by_votes))
        if query == "my comp":
            return [_doc("A/one", 0.958), _doc("x/two", 0.99), _doc("c/none", 0.0)]  # x/two: same slug, other owner
        if query == "Two title":
            return [_doc("b/two", 0.957)]
        raise RuntimeError("HTTP 429")

    items = [("a/one", "One"), ("b/two", "Two title"), ("c/none", "None"), ("d/gone", "Gone")]
    res = KS.lookup(search, items, "my comp", 2)
    assert res["found"] == {"a/one": 0.958, "b/two": 0.957, "c/none": None}  # 0.0: none on record
    assert res["error"] == "RuntimeError: HTTP 429"  # d/gone failed: absent, i.e. unknown
    assert calls == [("my comp", 2, True), ("Two title", 1, False), ("Gone", 1, False)]
    assert KS.lookup(search, items, "my comp", budget=0)["found"].keys() == {"a/one", "c/none"}


def _fake_kaggle_sdk(root):
    """Just enough of the kaggle and kagglesdk packages for the search child, with a chatty authenticate()."""
    files = {
        "kaggle/__init__.py": "",
        "kaggle/api/__init__.py": "",
        "kaggle/api/kaggle_api_extended.py": (
            "from types import SimpleNamespace as N\n"
            "DOCS = {'demo comp': [('a', 'one', 0.958)], 'Two': [('b', 'two', 0.0)]}\n"
            "class Client:\n"
            "    def __enter__(self): return self\n"
            "    def __exit__(self, *a): return False\n"
            "    def list_entities(self, r):\n"
            "        docs = [N(owner_user=N(user_name=o), slug=s, kernel_document=N(best_public_score=v))\n"
            "                for o, s, v in DOCS.get(r.filters.query, [])]\n"
            "        return N(documents=docs, next_page_token='')\n"
            "    @property\n"
            "    def search(self): return N(search_api_client=self)\n"
            "class KaggleApi:\n"
            "    def authenticate(self): print('Warning: outdated API version')\n"
            "    def build_kaggle_client(self): return Client()\n"),
        "kagglesdk/__init__.py": "",
        "kagglesdk/search/__init__.py": "",
        "kagglesdk/search/types/__init__.py": "",
        "kagglesdk/search/types/search_api_service.py": (
            "class ListEntitiesFilters: pass\nclass ListEntitiesRequest: pass\n"),
        "kagglesdk/search/types/search_enums.py": (
            "class DocumentType: KERNEL = 5\n"
            "class ListSearchContentOrderBy: LIST_SEARCH_CONTENT_ORDER_BY_VOTES = 6\n"),
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


def test_public_scores_runs_the_search_child(tmp_path, monkeypatch):
    _fake_kaggle_sdk(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("VERBOSE", "1")
    monkeypatch.setattr(K, "_search_python", lambda: sys.executable)
    found, err = K.public_scores([("a/one", "One"), ("b/two", "Two"), ("c/gone", "Gone")], "demo-comp")
    assert found == {"a/one": 0.958, "b/two": None} and err is None  # the SDK's print did not break the JSON line

    seen = {}

    def fake_run(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 1, "", "Traceback ...\nModuleNotFoundError: no module kgkit\n")
    monkeypatch.setattr(K.subprocess, "run", fake_run)
    assert K.public_scores([("a/b", "t")]) == ({}, "the search lookup failed: ModuleNotFoundError: no module kgkit")
    assert "VERBOSE" not in seen["env"] and seen["encoding"] == "utf-8"

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    monkeypatch.setattr(K.subprocess, "run", timeout)
    assert K.public_scores([("a/b", "t")]) == ({}, "the search lookup timed out")


def test_search_child_reports_missing_sdk(tmp_path):
    (tmp_path / "kaggle").mkdir()
    (tmp_path / "kaggle" / "__init__.py").write_text("raise ImportError('no kaggle here')\n")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    r = subprocess.run([sys.executable, "-m", "kgkit.kaggle_search"], input='{"items": [["a/b", "t"]]}',
                       capture_output=True, encoding="utf-8", cwd=str(Path(K.__file__).resolve().parents[1]), env=env)
    res = json.loads(r.stdout)
    assert r.returncode == 0 and res["found"] == {} and "no Kaggle search API" in res["error"]


@pytest.mark.parametrize("title,score,flag", [
    ("RSNA Knee | CoAtNet + R6 + 2.5D MIL | LB 0.958", 0.958, None),
    ("This is best public dataset new version =0.9586", 0.958, None),        # rounded to the LB's 3 decimals
    ("≈0.957 | Latest dataset| score in one click!", 0.956, None),          # one unit of rounding
    ("RSNA Knee public pipeline slice (measured 0.943, not 0.946)", 0.943, None),
    ("RSNA Knee  CoAtNet + ConvNeXt MIL | LB 0.950", 0.95, None),            # the float drops the trailing 0
    ("R6 2.5D v1.25 blend", 0.957, None),                                    # version numbers are not claims
    ("RSNA Knee 0.956+:Micro-Boost & Clinical Tri-Reader", 0.95, "title claims 0.956; best public score on record 0.95"),
    ("RSNA Knee Fast Parent 0.957 v2", 0.939, "title claims 0.957; best public score on record 0.939"),
    ("[LB 0.94650] EV Purchase GM Ensemble", 0.94638, "title claims 0.94650; best public score on record 0.94638"),
    ("Magic LB 0.960", None, "title claims 0.960; no public score on record"),
    ("Plain title", None, None),
])
def test_title_claims_checked_against_the_record(title, score, flag):
    assert K.claim_note(title, score) == flag


def test_top_table_scores_flags_and_order(monkeypatch):
    rows = [{"ref": "a/x", "title": "LB 0.960", "totalVotes": "500", "lastRunTime": "t"},
            {"ref": "b/y", "title": "Y", "totalVotes": "3", "lastRunTime": "t"},
            {"ref": "c/z", "title": "Z", "totalVotes": "40", "lastRunTime": "t"},
            {"ref": "d/w", "title": "W", "totalVotes": "1", "lastRunTime": "t"},
            {"ref": "e/v", "title": "V", "totalVotes": "9", "lastRunTime": "t"}]
    monkeypatch.setattr(K, "public_scores", lambda items, comp: (
        {"a/x": None, "b/y": 0.957, "c/z": 0.958, "e/v": 0.957}, None))
    assert K.add_public_scores(rows, "comp") is None
    best = [r["ref"] for r in K.sort_by_score(rows)]
    assert best == ["c/z", "b/y", "e/v", "a/x", "d/w"]  # ties keep Kaggle's order; none on record, then unknown
    assert [r["ref"] for r in K.sort_by_score(rows, greater_is_better=False)][:3] == ["b/y", "e/v", "c/z"]
    lines = K.format_top(K.sort_by_score(rows)).splitlines()
    assert lines[0].startswith("score  votes  ref")
    assert lines[1].startswith("0.958     40  c/z")
    assert lines[4].startswith("    -    500  a/x") and lines[4].endswith("<- title claims 0.960; no public score on record")
    assert lines[5].startswith("    ?      1  d/w")
    assert K.format_top(rows, scores=False).splitlines()[1].startswith("  500  a/x")


def test_review_shows_the_public_score_on_record(tmp_path, monkeypatch):
    d = tmp_path / "nb"
    d.mkdir()
    (d / "nb.py").write_text("import lightgbm as lgb\n")
    (d / "kernel-metadata.json").write_text(json.dumps({"title": "Best LB 0.960"}))
    monkeypatch.setattr(K, "public_scores", lambda items, comp: pytest.fail("looked up without score_lookup"))
    K.analyse_dir(d, "a/nb", "comp")
    assert "Public score: unknown (not looked up)" in (d / "REVIEW.md").read_text()

    monkeypatch.setattr(K, "public_scores", lambda items, comp: ({"a/nb": 0.957}, None))
    rev = K.analyse_dir(d, "a/nb", "comp", score_lookup=True)
    text = (d / "REVIEW.md").read_text()
    assert rev["public"]["score"] == 0.957 and "Public score on record: 0.957" in text
    assert "**Title check**: title claims 0.960; best public score on record 0.957" in text
    assert "kaggle.com/code/a/nb" in text

    monkeypatch.setattr(K, "public_scores", lambda items, comp: ({"a/nb": None}, None))
    K.analyse_dir(d, "a/nb", "comp", score_lookup=True)
    text = (d / "REVIEW.md").read_text()
    assert "Public score on record: none" in text and "no public score on record" in text

    monkeypatch.setattr(K, "public_scores", lambda items, comp: ({}, "the search lookup timed out"))
    K.analyse_dir(d, "a/nb", "comp", score_lookup=True)
    text = (d / "REVIEW.md").read_text()
    assert "Public score: unknown (the search lookup timed out)" in text and "Title check" not in text


# ----------------------------------------------------------------------------- #31 CLI papercuts
def test_macro_auc_is_mean_col_auc_however_it_is_meant():
    from sklearn.metrics import roc_auc_score

    from kgkit import metrics as M

    m = M.get("macro_auc")
    assert m is M.get("mean_col_auc") is M.get("Macro AUC") is M.get("column-auc")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)  # multiclass codes against 4 score columns: one-vs-rest macro
    p = rng.random((400, 4)) + 0.4 * np.eye(4)[y]
    p /= p.sum(1, keepdims=True)
    ref = roc_auc_score(y, p, multi_class="ovr")
    assert m(y, p) == pytest.approx(ref) and m.influence(y, p)[0] == pytest.approx(ref)
    ml = (rng.random((300, 3)) < 0.3).astype(int)  # multilabel indicators
    s = rng.random((300, 3)) + 0.3 * ml
    assert m(ml, s) == pytest.approx(roc_auc_score(ml, s, average="macro"))
    yb, sb = ml[:, 0], s[:, 0]  # one binary column
    assert m(yb, sb) == pytest.approx(M.score("auc", yb, sb))


def test_unknown_metric_names_suggest_registered_ones():
    from kgkit import metrics as M

    assert M.suggest("macro_averaged_roc_auc")[0] == "mean_col_auc"
    assert M.suggest("mean_colauc") == ["mean_col_auc"]
    assert M.suggest("rmsee")[0] == "rmse" and M.suggest("xyz") == []
    with pytest.raises(KeyError, match="did you mean rmse"):
        M.get("rmsee")


def test_metric_given_to_adopt_and_config_is_resolved(tmp_path, monkeypatch, capsys):
    from kgkit import cli

    cli.main(["adopt", "rsna", "--dir", str(tmp_path), "--metric", "macro_auc", "--no-submissions"])
    out = capsys.readouterr().out
    st = S.load(tmp_path)
    assert st.metric == "mean_col_auc" and st.greater_is_better
    assert "macro_auc -> mean_col_auc" in out and "registry" not in out
    cli.main(["adopt", "rsna", "--dir", str(tmp_path), "--metric", "macro_averaged_auc_roc", "--no-submissions",
              "--force"])
    out = capsys.readouterr().out
    assert "not in kgkit's registry - did you mean" in out and "mean_col_auc" in out and "src/metric.py" not in out
    assert S.load(tmp_path).metric == "macro_averaged_auc_roc"

    monkeypatch.chdir(tmp_path)
    cli.main(["config", "metric=rmse"])  # the direction follows the metric
    st = S.load(tmp_path)
    assert st.metric == "rmse" and not st.greater_is_better
    cli.main(["config", "greater_is_better=false", "metric=mcauc"])  # unless it is set in the same call
    st = S.load(tmp_path)
    assert st.metric == "mean_col_auc" and not st.greater_is_better

    pd.DataFrame({"y": [0, 1, 1], "p": [0.2, 0.7, 0.9]}).to_csv(tmp_path / "d.csv", index=False)
    with pytest.raises(SystemExit, match="did you mean rmse"):  # any command: the hint, not a traceback
        cli.main(["score", "rmsee", "d.csv:y", "d.csv:p"])


def test_ledger_and_backlog_actions_show_their_own_arguments(ws, monkeypatch, capsys):
    from kgkit import cli

    monkeypatch.chdir(ws)
    monkeypatch.setenv("COLUMNS", "200")

    def help_of(*argv):
        with pytest.raises(SystemExit) as e:
            cli.main(list(argv))
        assert e.value.code == 0
        return capsys.readouterr().out

    out = help_of("ledger", "add", "--help")
    assert "name cv|auto|lb-only [notes ...]" in out and "--pred" in out and "--source" not in out
    out = help_of("ledger", "-h")
    assert "<exp_id> <public_score> [private_score]" in out and "<exp_id> <baseline|keep|discard|inconclusive>" in out
    out = help_of("backlog", "set", "--help")
    assert " id" in out and "--screen-gain" in out and "--first-experiment" in out and "--all" not in out
    with pytest.raises(SystemExit) as e:
        cli.main(["ledger", "lb", "1"])
    assert e.value.code == 2 and "public_score" in capsys.readouterr().err

    # the command bodies still read the positionals in order; --notes joins the notes words
    cli.main(["ledger", "add", "lgbm", "0.81", "first", "try", "--notes", "seed 0"])
    cli.main(["ledger", "lb", "1", "0.8"])
    cli.main(["ledger", "decide", "1", "baseline", "the", "start"])
    r = Ledger(ws).get("1")
    assert r["notes"] == "first try seed 0" and r["lb_public"] == 0.8
    assert r["decision"] == "baseline" and r["decision_note"] == "the start"
    cli.main(["backlog", "add", "pseudo", "label", "--gain", "3"])
    cli.main(["backlog", "set", "1", "--status", "running"])
    assert B.Backlog(ws).items()[0]["idea"] == "pseudo label" and B.Backlog(ws).items()[0]["status"] == "running"


def test_status_shows_submissions_deadline_and_gpu_like_the_brief(plugin_root, ws, monkeypatch, capsys):
    from kgkit import cli

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    S.submissions_log(ws).write_text(json.dumps({"time_utc": now, "status": "submitted"}) + "\n")
    monkeypatch.chdir(ws)
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "Submissions logged today (UTC): 1/5; local log only, not checked against Kaggle today" in out
    assert "days left; phase: exploration" in out
    assert "Kaggle GPU quota: not fetched yet" in out

    with S.submissions_log(ws).open("a") as f:
        f.write(json.dumps({"time_utc": now, "status": "submitted", "remaining_today": 2}) + "\n")
    _quota(ws)
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "Submissions logged today (UTC): 2/5; Kaggle reported 2 left today for the team" in out
    assert "18.0h plannable of 30h" in out
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")],
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(ws)}),
                       capture_output=True, text=True, timeout=60)
    ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
    st = S.load(ws)
    for line in (S.deadline_line(st), S.submissions_line(ws, st), G.quota_line(ws)):
        assert line and line in ctx and line in out


# ----------------------------------------------------------------------------- #37 relative paths after cd
def _hook(plugin_root, script, cmd, cwd, stdout=None):
    payload = {"hook_event_name": "PostToolUse" if stdout is not None else "PreToolUse", "tool_name": "Bash",
               "tool_input": {"command": cmd}, "cwd": str(cwd)}
    if stdout is not None:
        payload["tool_response"] = {"stdout": stdout}
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / script)], input=json.dumps(payload),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"] if r.stdout.strip() else None


def _two_gpu_kernels(ws):
    base = ws / "experiments" / "phase4" / "kernels"
    for name in ("vj-gold58", "oai-a18"):
        (base / name).mkdir(parents=True)
        (base / name / "kernel-metadata.json").write_text(json.dumps(
            {"id": f"me/rsna-knee-{name}", "enable_gpu": True, "machine_shape": "NvidiaTeslaT4"}))
    return base


PUSHED_BOTH = "".join(f"Kernel version 2 successfully pushed.  Please check progress at "
                      f"https://www.kaggle.com/code/me/rsna-knee-{n}\n" for n in ("vj-gold58", "oai-a18"))


def test_each_push_is_read_from_the_folder_its_cd_left(plugin_root, ws):
    base = _two_gpu_kernels(ws)
    cmd = ("cd experiments/phase4/kernels/vj-gold58 && kaggle kernels push -p . -t 3600 && "
           "cd ../oai-a18 && kaggle kernels push -p . -t 3600")
    _quota(ws, gpu_left=0.5)
    out = _hook(plugin_root, "pre_tool.py", cmd, ws)  # before the command: cwd is where it starts
    assert out["permissionDecision"] == "ask" and "me/rsna-knee-vj-gold58 is capped" in out["permissionDecisionReason"]

    ended = base / "oai-a18"  # after the command: cwd is where it left the shell
    ctx = _hook(plugin_root, "post_tool.py", cmd, ended, PUSHED_BOTH)["additionalContext"]
    assert "me/rsna-knee-vj-gold58 v2 logged" in ctx and "me/rsna-knee-oai-a18 v2 logged" in ctx
    runs = [(r["kernel"], r["version"], r["name"], r["status"], r["hours"]) for r in G.runs(ws)]
    assert runs == [("me/rsna-knee-vj-gold58", 2, "vj-gold58", "pushed", 1.0),
                    ("me/rsna-knee-oai-a18", 2, "oai-a18", "pushed", 1.0)]
    assert _hook(plugin_root, "post_tool.py", cmd, ended, PUSHED_BOTH) is None  # each version is logged once
    assert len(G.runs(ws)) == 2


def test_push_after_a_cd_the_hook_cannot_follow_is_reported_not_guessed(plugin_root, ws):
    _two_gpu_kernels(ws)
    cmd = "for k in vj-gold58 oai-a18; do (cd experiments/phase4/kernels/$k && kaggle kernels push -p .); done"
    ctx = _hook(plugin_root, "post_tool.py", cmd, ws, PUSHED_BOTH)["additionalContext"]
    assert "me/rsna-knee-vj-gold58 v2, me/rsna-knee-oai-a18 v2 pushed, but the hook could not tell" in ctx
    assert "absolute `-p` path" in ctx and G.runs(ws) == []


@pytest.mark.parametrize("cmd, ended_in, want", [
    ("(cd A && kaggle kernels push -p .) && (cd B && kaggle kernels push -p .)", "", ["A", "B"]),
    ("pushd A && kaggle kernels push -p . && popd && kaggle kernels push -p B", "", ["A", "B"]),
    ("Set-Location kernels\\A; kaggle kernels push -p .; Set-Location ..\\B; kaggle kernels push -p .", "kernels/B",
     ["kernels/A", "kernels/B"]),
    ("cd A 2>/dev/null \\\n  && kaggle kernels push -p . 2>&1 | tail -3 && cd -", "", ["A"]),
    ('bash -c "cd A && kaggle kernels push -p ." && cd B', "B", ["A"]),
    ("git commit -m 'cd x' && kaggle kernels push -p A && cd A/sub", "A/sub", ["A"]),
    ("cd $KDIR && kaggle kernels push -p .", "A", [None]),
    ("if [ -d A ]; then cd A; fi; kaggle kernels push -p .", "A", [None]),
    ("cd A | cat; kaggle kernels push -p .", "", [None]),
])
def test_push_folder_follows_the_cd_steps_before_it(plugin_root, tmp_path, monkeypatch, cmd, ended_in, want):
    monkeypatch.delenv("CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR", raising=False)
    start = tmp_path / "ws"
    expected = [None if w is None else start / w for w in want]
    assert _push_dirs(plugin_root, cmd, start) == expected  # PreToolUse: cwd is where the command starts
    assert _push_dirs(plugin_root, cmd, start / ended_in, ran=True) == expected  # PostToolUse: where it ended


def _push_dirs(plugin_root, cmd, cwd, ran=False):
    sys.path.insert(0, str(plugin_root / "hooks"))
    import _common as C

    return [C.path_at({"tool_input": {"command": cmd}, "cwd": str(cwd)}, p["path"], p["at"], ran)
            for p in C.parse_pushes(cmd)]


def test_post_hook_undoes_only_the_cd_steps_it_can(plugin_root, tmp_path, monkeypatch):
    monkeypatch.delenv("CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR", raising=False)
    start = tmp_path / "ws"
    cmd = "kaggle kernels push -p . && cd .."
    assert _push_dirs(plugin_root, cmd, start) == [start]
    assert _push_dirs(plugin_root, cmd, tmp_path, ran=True) == [None]  # which child of tmp_path it left is lost
    # Claude Code can be set to return to the start directory after every command
    monkeypatch.setenv("CLAUDE_BASH_MAINTAIN_PROJECT_WORKING_DIR", "1")
    cmd = "cd A && kaggle kernels push -p . && cd ../B && kaggle kernels push -p ."
    assert _push_dirs(plugin_root, cmd, start, ran=True) == [start / "A", start / "B"]


def test_submit_and_upload_paths_follow_the_cd_before_them(plugin_root, ws):
    (ws / "subs").mkdir()
    (ws / "subs" / "good.csv").write_text("id,target\n1,0.1\n")
    cmd = 'cd subs && kaggle competitions submit demo -f good.csv -m "0001_x"'
    assert _hook(plugin_root, "pre_tool.py", cmd, ws) is None  # was denied: "not found: <ws>/good.csv"
    out = _hook(plugin_root, "pre_tool.py", cmd.replace("good", "missing"), ws)
    assert out["permissionDecision"] == "deny" and str(ws / "subs" / "missing.csv") in out["permissionDecisionReason"]
    _hook(plugin_root, "post_tool.py", cmd, ws / "subs", "Successfully submitted to Demo")
    logged = json.loads(S.submissions_log(ws).read_text().splitlines()[-1])
    assert logged["size"] == (ws / "subs" / "good.csv").stat().st_size and len(logged["sha256"]) == 64
    out = _hook(plugin_root, "pre_tool.py", cmd.replace("0001_x", "0002_again"), ws)
    assert out["permissionDecision"] == "ask" and "already submitted" in out["permissionDecisionReason"]

    up = ws / "kernels" / "w"
    up.mkdir(parents=True)
    (up / ".env").write_text("KAGGLE_KEY=1")
    out = _hook(plugin_root, "pre_tool.py", "cd kernels/w && kaggle datasets create -p .", ws)
    assert out["permissionDecision"] == "deny" and ".env" in out["permissionDecisionReason"]


def test_record_push_logs_a_kernel_version_once(ws):
    now = G._iso(G._now())
    first = G.record_push(ws, {"kernel": "u/a", "version": 2, "hours": 1.0, "pushed_at": now, "status": "pushed"})
    again = G.record_push(ws, {"kernel": "u/a", "version": 2, "hours": 9.0, "pushed_at": now, "status": "pushed"})
    assert again == first and G.runs(ws) == [first]
    G.record_push(ws, {"kernel": "u/a", "version": 3, "hours": 2.0, "pushed_at": now, "status": "pushed"})
    assert [(r["version"], r["status"]) for r in G.runs(ws)] == [(2, "superseded"), (3, "pushed")]


# ----------------------------------------------------------------------------- #38 pushes from background commands
def _post_bg(plugin_root, cmd, cwd, asked=True, **response):
    """PostToolUse of a Bash call that went on in the background, as Claude Code sends it: the call returns
    before the command ends, with a task id and none of its output, and the session's cwd is still where the
    command started. ``asked``: run_in_background was set (else the call was moved there, e.g. on its timeout)."""
    payload = {"hook_event_name": "PostToolUse", "tool_name": "Bash", "cwd": str(cwd),
               "tool_input": {"command": cmd, **({"run_in_background": True} if asked else {})},
               "tool_response": {"stdout": "", "stderr": "", "interrupted": False, "backgroundTaskId": "b7x2",
                                 **response}}
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "post_tool.py")], input=json.dumps(payload),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"] if r.stdout.strip() else None


def test_background_push_is_logged_pending_with_its_cap_reserved(plugin_root, ws):
    base = _two_gpu_kernels(ws)
    _quota(ws, gpu_left=1.5)
    kdir = (base / "vj-gold58").as_posix()
    cmd = (f"for i in $(seq 1 120); do out=$(kaggle kernels push -p {kdir} -t 3600 2>&1 | tail -1); "
           'echo "$out" | grep -q "successfully pushed" && break; sleep 120; done')
    ctx = _post_bg(plugin_root, cmd, ws)
    assert "GPU push of me/rsna-knee-vj-gold58" in ctx and "logged as pending" in ctx
    assert "gpu wait me/rsna-knee-vj-gold58" in ctx and "gpu release me/rsna-knee-vj-gold58" in ctx
    run = G.runs(ws)[-1]
    assert (run["kernel"], run["version"], run["status"], run["hours"]) == ("me/rsna-knee-vj-gold58", None,
                                                                           "pending", 1.0)
    assert G.available_hours(ws) == pytest.approx(0.5)  # the whole cap: the run may not even have started
    assert ("me/rsna-knee-vj-gold58 [pending, cap 1h, via kaggle CLI]: ~1.00h reserved"
            in G.quota_report(ws, refresh=False))
    out = _hook(plugin_root, "pre_tool.py", f"kaggle kernels push -p {(base / 'oai-a18').as_posix()} -t 3600", ws)
    assert out["permissionDecision"] == "ask" and "only 0.50h of GPU quota" in out["permissionDecisionReason"]
    # a push of the same kernel that Kaggle confirms takes the reservation over
    _hook(plugin_root, "post_tool.py", f"kaggle kernels push -p {kdir} -t 3600", ws,
          "Kernel version 3 successfully pushed.  Please check progress at "
          "https://www.kaggle.com/code/me/rsna-knee-vj-gold58")
    assert [(r["version"], r["status"]) for r in G.runs(ws)] == [(None, "superseded"), (3, "pushed")]


@pytest.mark.parametrize("asked, response, ran_s", [(True, {}, 0), (False, {"timedOutAfterMs": 120000}, 120)])
def test_background_push_folder_is_read_from_where_the_command_started(plugin_root, ws, asked, response, ran_s):
    _two_gpu_kernels(ws)
    cmd = "cd experiments/phase4/kernels/oai-a18 && kaggle kernels push -p . -t 1800"
    assert "me/rsna-knee-oai-a18" in _post_bg(plugin_root, cmd, ws, asked=asked, **response)
    run = G.runs(ws)[-1]
    assert (run["kernel"], run["status"], run["hours"]) == ("me/rsna-knee-oai-a18", "pending", 0.5)
    # moved to the background on its timeout, the command had been running that long already
    ago = (G._now() - G._parse_time(run["pushed_at"])).total_seconds()
    assert ran_s <= ago < ran_s + 60


def test_background_push_the_hook_cannot_place_is_reported_not_logged(plugin_root, ws):
    _two_gpu_kernels(ws)
    ctx = _post_bg(plugin_root, "cd $KDIR && kaggle kernels push -p .", ws)
    assert "folder the hook cannot tell" in ctx and "absolute `-p` path" in ctx and G.runs(ws) == []


def _pending(ws, since, kernel="me/k", hours=2.0):
    return G.record_push(ws, {"kernel": kernel, "version": None, "name": kernel.split("/")[-1],
                              "accelerator": "NvidiaTeslaT4", "resource": "GPU", "hours": hours,
                              "pushed_at": G._iso(since), "status": G.PENDING, "via": "kaggle-cli",
                              "background": True})


def _kaggle_latest_run(latest):
    """Kaggle for me/k, whose latest version ran at latest["at"] and has status latest["status"] (moved on by
    the test): `kernels list -m` and `kernels status`."""
    def listing(args):
        return _cp(json.dumps([{"ref": "me/k", "lastRunTime": latest["at"].strftime("%Y-%m-%dT%H:%M:%S.%f")}]))

    def status(args):
        return _cp(f'me/k has status "KernelWorkerStatus.{latest["status"]}"')
    return FakeKaggle([(["kernels", "list"], listing), (["kernels", "status"], status)])


def test_pending_push_takes_no_status_until_kaggle_lists_a_run_after_it(ws, monkeypatch, capsys):
    from kgkit import cli

    _quota(ws, gpu_left=10.0)
    t0 = G._now()
    G.log_run(ws, {"kernel": "me/k", "version": 2, "hours": 1.0, "status": "complete",
                   "pushed_at": G._iso(t0 - dt.timedelta(hours=6))})
    _pending(ws, t0)
    latest = {"at": t0 - dt.timedelta(hours=6), "status": "COMPLETE"}  # Kaggle still shows version 2
    fake = _kaggle_latest_run(latest)
    monkeypatch.setattr(G, "run_kaggle", fake)
    assert G.refresh_runs(ws) == {"me/k": "pending"}
    assert not [c for c in fake.calls if c[:2] == ["kernels", "status"]]  # version 2's status is not the push's
    G.note_status(ws, "me/k", "complete")
    G.update_run(ws, "me/k", status="collected")
    assert [r["status"] for r in G.runs(ws)] == ["collected", "pending"]
    assert G.available_hours(ws) == pytest.approx(8.0)
    monkeypatch.chdir(ws)
    cli.main(["gpu", "status"])
    out = capsys.readouterr().out
    assert "me/k: pending (pushed from a background command at" in out and "its cap stays reserved" in out
    latest.update(at=t0 + dt.timedelta(minutes=4), status="RUNNING")  # the push went through
    cli.main(["gpu", "status"])
    assert "me/k: running  (its push from a background command went through)" in capsys.readouterr().out
    run = G.runs(ws)[-1]
    assert run["status"] == "running" and run["pushed_at"] == G._iso(latest["at"]) and run["started_at"]


def test_wait_waits_for_a_pending_push_then_for_its_run(ws, monkeypatch, capsys):
    t0 = G._now()
    _pending(ws, t0)
    latest = {"at": t0 - dt.timedelta(days=1), "status": "COMPLETE"}  # an earlier version
    monkeypatch.setattr(G, "run_kaggle", _kaggle_latest_run(latest))
    polls = iter([{"at": t0 + dt.timedelta(minutes=1), "status": "RUNNING"}, {"status": "COMPLETE"}])
    monkeypatch.setattr(G, "time", SimpleNamespace(time=G.time.time, sleep=lambda s: latest.update(next(polls))))
    assert G.wait(ws, "me/k") == "complete"
    out = capsys.readouterr().out
    assert "me/k: pending (waiting for its push from a background command" in out
    assert "me/k: running" in out and "me/k: complete" in out and G.runs(ws)[-1]["status"] == "complete"


def test_wait_stops_at_a_pending_push_kaggle_never_ran(ws, monkeypatch, capsys):
    from kgkit import cli

    t0 = G._now() - dt.timedelta(hours=4)  # longer ago than its 2h cap plus the hour a GPU job may queue
    _pending(ws, t0)
    monkeypatch.setattr(G, "run_kaggle", _kaggle_latest_run({"at": t0 - dt.timedelta(days=1), "status": "COMPLETE"}))
    assert G.wait(ws, "me/k") == "pending"
    assert "that push most likely failed" in capsys.readouterr().out
    monkeypatch.chdir(ws)
    cli.main(["gpu", "status"])
    assert "its reservation has lapsed" in capsys.readouterr().out
    assert G.active_runs(ws) == [] and G.release(ws, "me/k") == 1


# ----------------------------------------------------------------------------- #39 several submits in one command
def _logged(ws):
    return [(r["kernel"] or r["file"], r["status"], r["remaining_today"]) for r in S.submission_records(ws)]


def _code_submits(*kernels, sep=" ; "):
    return sep.join(f'kaggle competitions submit demo -k me/{k} -v 1 -f submission.csv -m "000{n}_{k}"'
                    for n, k in enumerate(kernels, 1))


@pytest.mark.parametrize("sep", [" ; ", " && ", "\n"])
def test_each_submit_in_a_command_is_logged_with_its_own_count(plugin_root, ws, sep):
    out = "4 submissions remaining today.\n3 submissions remaining today.\n"
    ctx = _hook(plugin_root, "post_tool.py", _code_submits("a23", "a22", sep=sep), ws, out)["additionalContext"]
    assert _logged(ws) == [("me/a23", "submitted", 4), ("me/a22", "submitted", 3)]  # was: me/a23 only
    assert "submission me/a23 v1 logged (Kaggle reports 4 left today" in ctx and "ledger lb 0001_a23" in ctx
    assert "submission me/a22 v1 logged (Kaggle reports 3 left today" in ctx and "ledger lb 0002_a22" in ctx
    assert S.submissions_today(ws) == 2 and S.server_remaining_today(ws) == 3


def test_file_submits_are_told_apart_though_kaggle_ends_its_message_without_a_newline(plugin_root, ws):
    (ws / "subs").mkdir()
    (ws / "subs" / "a.csv").write_text("id,target\n1,0.1\n")
    (ws / "subs" / "b.csv").write_text("id,target\n1,0.2\n")
    cmd = 'kaggle competitions submit demo -f subs/a.csv -m "0001_a" && kaggle c submit demo -f subs/b.csv -m 0002_b'
    title = "Playground Series - Season 5, Episode 10"  # the next count is printed right after it: "...Episode 103"
    _hook(plugin_root, "post_tool.py", cmd, ws, f"4 submissions remaining today.\nSuccessfully submitted to {title}"
                                                f"3 submissions remaining today.\nSuccessfully submitted to {title}")
    assert _logged(ws) == [("subs/a.csv", "submitted", 4), ("subs/b.csv", "submitted", 3)]
    a, b = S.submission_records(ws)
    assert len(a["sha256"]) == 64 and len(b["sha256"]) == 64 and a["sha256"] != b["sha256"]


def test_a_refused_submit_is_logged_failed_and_the_order_is_flagged(plugin_root, ws):
    out = ("400 Client Error: Bad Request for url: https://api.kaggle.com/v1/competitions.CompetitionApiService/"
           "CreateCodeSubmission\n3 submissions remaining today.\n")
    ctx = _hook(plugin_root, "post_tool.py", _code_submits("k1", "k2"), ws, out)["additionalContext"]
    assert _logged(ws) == [("me/k1", "failed", None), ("me/k2", "submitted", 3)]
    assert "refused the submission me/k1 v1 (400)" in ctx and "submission me/k2 v1 logged" in ctx
    assert "accepted 1 and refused 1" in ctx and "kaggle competitions submissions demo" in ctx
    assert S.submissions_today(ws) == 1


def test_submits_in_text_or_after_a_failed_step_are_neither_checked_nor_logged(plugin_root, ws):
    issue = ("cat > body.md <<'EOF'\nRepro: `kaggle competitions submit <comp> -k u/k1 -v 1 -f missing.csv -m \"a\"`\n"
             "EOF\ngh issue create --title t --body-file body.md")
    commit = ("git add -A && git commit -m \"$(cat <<'EOF'\nHooks: check `kaggle competitions submit demo -f "
              "missing.csv -m x`\nEOF\n)\"")
    for cmd in (issue, commit):
        assert _hook(plugin_root, "pre_tool.py", cmd, ws) is None, cmd  # was denied: missing.csv not found
        assert _hook(plugin_root, "post_tool.py", cmd, ws, "https://github.com/o/r/issues/40\n") is None, cmd
    cmd = "kaggle competitions submit -h | head -2; python make_sub.py && kaggle competitions submit demo -f s.csv -m x"
    out = "usage: kaggle competitions submit [-h]\nTraceback (most recent call last):\nFileNotFoundError: test.csv\n"
    assert _hook(plugin_root, "post_tool.py", cmd, ws, out) is None
    assert S.submission_records(ws) == []  # each of these logged an entry, counted against the budget
    script = "cat > s.sh <<'EOF'\nkaggle competitions submit demo -f missing.csv -m x\nEOF\nbash s.sh"
    assert _hook(plugin_root, "pre_tool.py", script, ws)["permissionDecision"] == "deny"  # a script it then runs


def test_submits_in_a_background_command_are_logged_with_an_unknown_outcome(plugin_root, ws):
    ctx = _post_bg(plugin_root, _code_submits("k1", "k2", sep=" && "), ws)
    assert _logged(ws) == [("me/k1", "unknown", None), ("me/k2", "unknown", None)]
    assert "outcome unknown: Kaggle's reply is not in this output" in ctx and S.submissions_today(ws) == 2


def test_a_submit_in_a_loop_is_logged_once_per_reply(plugin_root, ws):
    cmd = 'for k in k1 k2; do kaggle competitions submit demo -k me/$k -v 1 -f submission.csv -m "$k"; done'
    out = "4 submissions remaining today.\n3 submissions remaining today.\n"
    ctx = _hook(plugin_root, "post_tool.py", cmd, ws, out)["additionalContext"]
    assert _logged(ws) == [("me/$k", "submitted", 4), ("me/$k", "submitted", 3)]
    assert "accepted 1 more submit(s) than this command has" in ctx and S.server_remaining_today(ws) == 3


def test_a_quiet_notebook_submit_takes_no_count_from_the_next_one(plugin_root, ws):
    cmd = _code_submits("k1", "k2").replace("submit demo -k me/k1", "submit demo -q -k me/k1")
    _hook(plugin_root, "post_tool.py", cmd, ws, "3 submissions remaining today.\n")  # -q prints nothing when accepted
    _hook(plugin_root, "post_tool.py", cmd.split(" ; ")[0], ws, "Could not find competition - please verify")
    assert _logged(ws) == [("me/k1", "unknown", None), ("me/k2", "submitted", 3), ("me/k1", "failed", None)]


def test_pre_checks_every_submit_and_counts_them_all_against_the_budget(plugin_root, ws):
    (ws / "data").mkdir()
    (ws / "data" / "sample_submission.csv").write_text("id,target\n1,0.5\n2,0.5\n")
    (ws / "subs").mkdir()
    for name, rows in (("good", "1,0.1\n2,0.9\n"), ("other", "1,0.2\n2,0.8\n"), ("bad", "1,0.1\n")):
        (ws / "subs" / f"{name}.csv").write_text("id,target\n" + rows)
    cmd = 'kaggle competitions submit demo -f subs/good.csv -m 0001_a\nkaggle competitions submit demo -f {} -m 0002_b'
    out = _hook(plugin_root, "pre_tool.py", cmd.format("subs/bad.csv"), ws)
    assert out["permissionDecision"] == "deny"  # was: only the first submit was checked
    assert "- submit 2 (subs/bad.csv): 1 rows but sample_submission has 2" in out["permissionDecisionReason"]
    assert "submit 1" not in out["permissionDecisionReason"]

    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    S.submissions_log(ws).write_text((json.dumps({"time_utc": now, "status": "submitted"}) + "\n") * 3)
    assert _hook(plugin_root, "pre_tool.py", cmd.format("subs/other.csv"), ws) is None  # 3 + 2 fits in 5
    with S.submissions_log(ws).open("a") as f:
        f.write(json.dumps({"time_utc": now, "status": "submitted", "remaining_today": 1}) + "\n")
    out = _hook(plugin_root, "pre_tool.py", cmd.format("subs/other.csv"), ws)
    assert out["permissionDecision"] == "ask"
    assert "4/5 submissions already logged today (UTC) and this command submits 2 times" in out[
        "permissionDecisionReason"]
    S.submissions_log(ws).write_text(json.dumps({"time_utc": now, "status": "submitted", "remaining_today": 1}) + "\n")
    out = _hook(plugin_root, "pre_tool.py", cmd.format("subs/other.csv"), ws)
    assert "Kaggle reported 1 submission left today for the team and this command submits 2 times" in out[
        "permissionDecisionReason"]


def test_flags_are_read_up_to_the_end_of_their_line(plugin_root):
    sys.path.insert(0, str(plugin_root / "hooks"))
    import _common as C

    subs = C.parse_submits("kaggle competitions submit c -k u/a -v 1 -m a  # it's a\n"
                           "kaggle competitions submit c -k u/b -v 2 -m b \\\n  -q")
    assert [(s["kernel"], s["version"], s["message"], s["quiet"]) for s in subs] == [("u/a", "1", "a", False),
                                                                                    ("u/b", "2", "b", True)]
    pushes = C.parse_pushes("kaggle kernels push -p A\nkaggle kernels push -p B -t 60")
    assert [(p["path"], p["timeout"]) for p in pushes] == [("A", None), ("B", "60")]  # A took B's flags before
    assert C.parse_submits("kaggle competitions submit --help") == []


# ----------------------------------------------------------------------------- #43 machine shapes, Kaggle's answers
SAVE_400 = "400 Client Error: Bad Request for url: https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel"


def _shaped_kernel(root, shape, **meta):
    k = _notebook_kernel(root)
    m = json.loads((k / "kernel-metadata.json").read_text())
    (k / "kernel-metadata.json").write_text(json.dumps({**m, "machine_shape": shape, **meta}))
    return k


@pytest.mark.parametrize("shape,ask", [("NvidiaTeslaT4Highmem", "NvidiaTeslaT4"), ("TpuV5E8Highmem", "TpuV5E8"),
                                       ("nvidiateslap100", "NvidiaTeslaP100"), ("T4", "NvidiaTeslaT4"),
                                       ("tpu", "TpuV5E8"), ("Bogus", None)])
def test_machine_shape_problem_names_the_shape_to_ask_for(shape, ask):
    problem = G.machine_shape_problem(shape)
    assert f"machine_shape {shape!r}" in problem and "bare 400" in problem and "Tpu1VmV38 (TPU v3-8)" in problem
    assert (f": ask for {ask}." in problem) if ask else ": ask for" not in problem


def test_machine_shapes_kaggle_takes_pass():
    for shape in [*G.MACHINE_SHAPES, "none", "", None]:
        assert G.machine_shape_problem(shape) is None
    assert "stored by Kaggle as TpuV5E8: ask for TpuV5E8" in G.machine_shape_problem("TpuV5E4")


def test_push_refuses_a_machine_shape_kaggle_does_not_take_before_any_kaggle_call(ws, monkeypatch, capsys):
    k = _shaped_kernel(ws, "NvidiaTeslaT4Highmem")
    fake = FakeKaggle(_push_routes())
    monkeypatch.setattr(G, "run_kaggle", fake)
    with pytest.raises(SystemExit, match=r"\(kernel-metadata\.json\): machine_shape 'NvidiaTeslaT4Highmem' .*: ask for "
                                         r"NvidiaTeslaT4\. .* --force pushes it"):
        G.push(ws, k, hours=5.6)
    assert fake.calls == []  # no session, source or quota lookups first: it fails at once
    rec = G.push(ws, k, hours=1, force=True)  # a shape Kaggle may have added since
    push = next(c for c in fake.calls if c[:2] == ["kernels", "push"])
    assert push[push.index("--accelerator") + 1] == "NvidiaTeslaT4Highmem" and rec["version"] == 7
    assert "warning: machine_shape 'NvidiaTeslaT4Highmem'" in capsys.readouterr().out
    k = _shaped_kernel(ws / "tpu", "TpuV5E4", enable_gpu=False, enable_tpu=True)
    with pytest.raises(SystemExit, match="ask for TpuV5E8$"):  # Kaggle runs it as a v5e-8: --force does not help
        G.push(ws, k, hours=1, force=True)


@pytest.mark.parametrize("shape,output,hint", [
    ("NvidiaTeslaT4Highmem", SAVE_400, "Kaggle refused the push: machine_shape 'NvidiaTeslaT4Highmem' "),
    ("NvidiaTeslaT4", f"{SAVE_400}\nKaggle's reason: Invalid docker image (INVALID_ARGUMENT)",
     "Kaggle refused the push; its reason is above."),
    ("NvidiaTeslaT4", SAVE_400, "the Kaggle CLI does not print why. The causes kgkit can check are ruled out (the "
     "source nb.ipynb is 0 KB, under 1 MB; machine_shape NvidiaTeslaT4 is one Kaggle accepts). Check each source in "
     "kernel-metadata.json next: a competition, dataset, kernel or model that does not exist"),
    ("NvidiaTeslaT4", "Kernel push error: Maximum batch GPU session count of 2 reached", "2 batch GPU sessions")])
def test_a_failed_push_says_why(ws, monkeypatch, shape, output, hint):
    k = _shaped_kernel(ws, shape)
    rc = 0 if output.startswith("Kernel push error") else 1  # the CLI exits 0 after that one
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([(["kernels", "push"], _cp("", rc, output)), *_push_routes()]))
    with pytest.raises(SystemExit) as e:
        G.push(ws, k, hours=1, force=True)
    assert str(e.value).startswith("kernel push failed (see output above); nothing was started.")
    assert hint in str(e.value) and G.runs(ws) == []


def test_push_says_which_inputs_kaggle_left_out(ws, monkeypatch, capsys):
    from kgkit import cli

    k = _notebook_kernel(ws)
    out = ("The following are not valid dataset sources and could not be added to the kernel: ['me/knee-png-5l2']\n"
           "Kernel version 7 successfully pushed.  Please check progress at https://www.kaggle.com/code/me/r6-gold58")
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([(["kernels", "push"], _cp(out)), *_push_routes()]))
    monkeypatch.chdir(ws)
    cli.main(["gpu", "push", str(k), "--hours", "1"])
    text = capsys.readouterr().out
    assert ("WARNING: Kaggle accepted the push but left out inputs it could not attach (me/r6-gold58: dataset "
            "['me/knee-png-5l2']), so the run starts without them.") in text and "gpu cancel me/r6-gold58" in text
    assert "It runs without some of its inputs: see the WARNING above." in text and "Next:" not in text
    run = G.runs(ws)[-1]  # it runs all the same: logged, its cap reserved
    assert run["version"] == 7 and run["status"] == "pushed" and run["dropped_sources"] == ["dataset ['me/knee-png-5l2']"]


def test_machine_shape_counts_without_the_enable_flags(ws, monkeypatch, plugin_root):
    assert G.kernel_meta_accelerator({"machine_shape": "TpuV5E8"}) == "TpuV5E8"  # was 'none': no TPU check or log
    assert G.kernel_meta_accelerator({"machine_shape": "None"}) == "none"
    assert G.kernel_meta_accelerator({"enable_gpu": True, "machine_shape": "None"}) == "NvidiaTeslaT4"
    assert G.kernel_meta_accelerator({"enable_tpu": True, "machine_shape": "NvidiaTeslaT4"}) == "TpuV5E8"
    sys.path.insert(0, str(plugin_root / "hooks"))
    import _common as C

    assert C.push_resource({}, {"machine_shape": "TpuV5E8"}) == "TPU"
    # an unknown shape and no flags: checked, not taken for a CPU kernel (the CLI would send that shape all the same)
    k = _shaped_kernel(ws, "Bogus", enable_gpu=False)
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle(_push_routes()))
    with pytest.raises(SystemExit, match="machine_shape 'Bogus'"):
        G.push(ws, k, hours=1)


def test_build_names_the_accelerator_to_ask_for(ws):
    with pytest.raises(SystemExit, match="ask for NvidiaTeslaT4"):
        G.build_kernel(ws, "x", "true", hours=1, user="me", accelerator="NvidiaTeslaT4Highmem")
    with pytest.raises(SystemExit, match="`gpu build` targets NvidiaTeslaT4, NvidiaTeslaP100, TpuV5E8, TpuV6E8 or none"):
        G.build_kernel(ws, "x", "true", hours=1, user="me", accelerator="Tpu1VmV38")  # Kaggle takes it; the runner not


def _fake_kaggle_cli(root):
    """A kaggle package whose CLI fails the way Kaggle CLI 2.2.4 does on a refused request: kagglesdk calls
    requests' raise_for_status on Kaggle's error response (its first argument here), and the CLI's main prints it."""
    (root / "kaggle").mkdir()
    (root / "kaggle" / "__init__.py").write_text("")
    (root / "kaggle" / "cli.py").write_text(
        "import sys\nimport requests\n\n"
        "def main():\n"
        "    print('kgkit on the path:', [p for p in sys.path if p.rstrip('/\\\\').endswith('kgkit')])\n"
        "    r = requests.Response()\n"
        "    r.status_code, r.reason, r._content = 400, 'Bad Request', sys.argv[1].encode()\n"
        "    r.url = 'https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel'\n"
        "    try:\n"
        "        r.raise_for_status()\n"
        "    except requests.HTTPError as e:\n"
        "        print(e, file=sys.stderr)\n"
        "        sys.exit(1)\n")


@pytest.mark.parametrize("body,reason", [
    ('{"error": {"code": 400, "message": "Invalid machine shape", "status": "INVALID_ARGUMENT"}}',
     "Invalid machine shape (INVALID_ARGUMENT)"),
    ('{"code": 9, "message": "FAILED_PRECONDITION: Your Notebook uses non-versioned datasets"}',
     "FAILED_PRECONDITION: Your Notebook uses non-versioned datasets"),
    ("<html>Bad Request</html>", None)])
def test_kaggle_cli_prints_kaggles_reason(tmp_path, plugin_root, body, reason):
    pytest.importorskip("requests")
    _fake_kaggle_cli(tmp_path)
    r = subprocess.run([sys.executable, str(plugin_root / "kgkit" / "kaggle_cli.py"), body], capture_output=True,
                       text=True, timeout=60, env={**os.environ, "PYTHONPATH": str(tmp_path)})
    assert r.returncode == 1 and SAVE_400 in r.stderr
    assert (f"\nKaggle's reason: {reason}" in r.stderr) if reason else "Kaggle's reason" not in r.stderr
    assert "kgkit on the path: []" in r.stdout  # kgkit's modules (cli, datasets, ...) cannot shadow the CLI's imports


def test_kaggle_cli_imports_only_the_standard_library_at_import_time(plugin_root):
    """It runs under the Kaggle CLI's interpreter, and the hooks import it through kgkit.gpu."""
    import ast

    tree = ast.parse((plugin_root / "kgkit" / "kaggle_cli.py").read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods


def test_run_kaggle_falls_back_to_the_plain_cli(tmp_path, monkeypatch):
    (tmp_path / "kaggle").mkdir()
    (tmp_path / "kaggle" / "__init__.py").write_text("raise ImportError('no kaggle here')\n")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setattr(G, "kaggle_python", lambda: sys.executable)
    monkeypatch.setattr(G, "kaggle_cmd", lambda: [sys.executable, "-c", "import sys; print('plain', sys.argv[1:])"])
    monkeypatch.setattr(G, "_PLAIN", set())
    assert G.run_kaggle(["quota", "--format", "json"]).stdout.strip() == "plain ['quota', '--format', 'json']"
    assert G._PLAIN == {sys.executable}  # not tried again in this process
    monkeypatch.setattr(G, "_PLAIN", set())
    monkeypatch.setenv("KGKIT_KAGGLE", "my-kaggle")  # the user's own command: used as given
    monkeypatch.setattr(G, "kaggle_python", lambda: pytest.fail("the launcher was tried"))
    assert G.run_kaggle(["quota"]).stdout.strip() == "plain ['quota']"


def test_datasets_pull_keeps_kaggles_reason():
    url = "404 Client Error: Not Found for url: https://api.kaggle.com/v1/datasets.DatasetApiService/DownloadDataset"
    assert DS._error_line(f"Dataset URL: x\n{url}\nKaggle's reason: Not found (NOT_FOUND)\n") == (
        f"{url} (Kaggle's reason: Not found (NOT_FOUND))")
    assert DS._error_line(f"Dataset URL: x\n{url}\n") == url


def test_kaggle_python_reads_the_cli_script(tmp_path, monkeypatch):
    py, cli = sys.executable, tmp_path / "kaggle"
    which = {"kaggle": None, "python3": py}
    monkeypatch.setattr(G.shutil, "which", lambda name: which.get(name))
    assert G.kaggle_python() == py  # not on PATH: the CLI runs as `python -m kaggle`
    which["kaggle"] = str(cli)
    for script, want in [(f"#!{py}\nfrom kaggle.cli import main\n", py),
                         ("#!/usr/bin/env python3\n", py),
                         (f"#!/bin/sh\n'''exec' \"{py}\" \"$0\" \"$@\"\n' '''\n", py),  # pip, for long paths
                         ("#!/bin/sh\nexec python3 -m kaggle \"$@\"\n", None),  # a shell must never get the .py file
                         ("MZ\x90\x00 a Windows .exe launcher", None)]:
        cli.write_text(script, encoding="utf-8")  # Windows' cp1252 cannot write the .exe header's \x90
        assert G.kaggle_python() == want, script


def test_post_hook_explains_a_refused_push(plugin_root, ws):
    _shaped_kernel(ws, "NvidiaTeslaT4Highmem")
    cmd = "kaggle kernels push -p kernels/r6-gold58 -t 3600"
    ctx = _hook(plugin_root, "post_tool.py", cmd, ws, stdout=SAVE_400)["additionalContext"]
    assert "Kaggle refused the kernel push (a 4xx from SaveKernel), so nothing was started." in ctx
    assert "me/r6-gold58: machine_shape 'NvidiaTeslaT4Highmem'" in ctx and ": ask for NvidiaTeslaT4." in ctx
    assert G.runs(ws) == []
    # --accelerator is what the CLI sends: an accepted one rules the folder's shape out
    ctx = _hook(plugin_root, "post_tool.py", cmd + " --accelerator NvidiaTeslaT4", ws, stdout=SAVE_400)["additionalContext"]
    assert "Highmem" not in ctx and "`kgkit gpu push <dir> --hours H`, which shows it" in ctx


def test_post_hook_names_inputs_kaggle_left_out(plugin_root, ws):
    _notebook_kernel(ws)
    out = ("The following are not valid kernel sources and could not be added to the kernel: ['me/s6t-r1-trian']\n"
           "Kernel version 3 successfully pushed.  Please check progress at https://www.kaggle.com/code/me/r6-gold58\n")
    ctx = _hook(plugin_root, "post_tool.py", "kaggle kernels push -p kernels/r6-gold58 -t 3600", ws,
                stdout=out)["additionalContext"]
    assert "left out inputs it could not attach (me/r6-gold58: kernel ['me/s6t-r1-trian'])" in ctx
    assert "me/r6-gold58 v3 logged" in ctx  # it runs: its cap is reserved


def test_gpu_push_end_to_end_prints_the_cause_after_the_output(ws, tmp_path, plugin_root):
    """The issue's run: a refused push used to end with 'see output above' printed above the output, and no cause."""
    k = _shaped_kernel(ws, "NvidiaTeslaT4Highmem")
    calls = tmp_path / "calls.txt"
    fake = tmp_path / "fake_kaggle.py"
    fake.write_text("import sys\n"
                    f"open({str(calls)!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n"
                    "if sys.argv[1:3] == ['kernels', 'push']:\n"
                    f"    print({SAVE_400!r}, file=sys.stderr)\n"
                    "sys.exit(1)\n")
    import shlex

    cli = [sys.executable, str(fake)]
    if os.name == "nt" and any(" " in a for a in cli):
        pytest.skip("KGKIT_KAGGLE is split without quote handling on Windows")
    env = {**os.environ, "PYTHONPATH": str(plugin_root),
           "KGKIT_KAGGLE": " ".join(cli) if os.name == "nt" else shlex.join(cli)}
    run = [sys.executable, "-m", "kgkit", "gpu", "push", str(k), "--hours", "5.6", "--no-session-check"]
    r = subprocess.run(run, cwd=ws, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
    assert r.returncode == 1 and "ask for NvidiaTeslaT4" in r.stdout and not calls.exists()  # refused at once
    r = subprocess.run([*run, "--force"], cwd=ws, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=120)
    out = r.stdout
    assert r.returncode == 1 and "kernels push" in calls.read_text()
    assert out.index("warning: machine_shape") < out.index(SAVE_400) < out.index("kernel push failed (see output above)")
    assert "Kaggle refused the push: machine_shape 'NvidiaTeslaT4Highmem'" in out


# ----------------------------------------------------------------------------- #44 inputs of a remote run
SHOW_INPUTS = ("import os, sys\n"
               "sys.stdout.reconfigure(encoding='utf-8')\n"  # the runner's own log must be ASCII, not this one's
               "for d, _, files in sorted(os.walk('data', followlinks=True)):\n"
               "    for f in sorted(files):\n"
               "        p = os.path.join(d, f)\n"
               "        print('SEE', p.replace(os.sep, '/'), open(p).read().strip().replace(chr(10), '|'))\n")


def _inputs_ws(tmp_path):
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    S.CompetitionState(slug="demo-comp", metric="auc").save(root)
    (root / "data").mkdir()
    (root / "data" / "folds.csv").write_text("id,fold\n0,0\n1,1\n")
    (root / "src" / "show.py").write_text(SHOW_INPUTS)
    return root


def _run_inputs(root, base, mounted, **build):
    """Build a CPU kernel whose command prints every file under data/, mount ``mounted`` ({path under
    /kaggle/input: text}) and run it: (stdout, {file under data/: text}, kg_run.json)."""
    kdir = G.build_kernel(root, "show", f'"{sys.executable}" src/show.py', hours=1, user="me", accelerator="none",
                          **build)
    return _run_built(kdir, base, mounted)


def _run_built(kdir, base, mounted):
    for rel, text in mounted.items():
        (base / "input" / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / "input" / rel).write_text(text)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    env = dict(os.environ, KAGGLE_INPUT=str(base / "input"), KAGGLE_WORKING=str(base / "working"),
               KG_RUN_DIR=str(base / "run"), KG_FAKE_GPUS="0")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(kdir / meta["code_file"])], env=env, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    seen = dict(l[len("[train] SEE "):].split(" ", 1) for l in r.stdout.splitlines() if l.startswith("[train] SEE "))
    return r.stdout, seen, json.loads((base / "working" / "kg_run.json").read_text())


OOF_LIBRARIES = {
    "competitions/demo-comp/train.csv": "competition train",
    "datasets/megayak/s6e10-oof/oof_predictions.parquet": "megayak oof",
    "datasets/megayak/s6e10-oof/test_predictions.parquet": "megayak test",
    "datasets/mitudru/s6e10-oof/oof_predictions.parquet": "mitudru oof",  # another owner, the same slug
    "datasets/mitudru/s6e10-oof/test_predictions.parquet": "mitudru test",
    "datasets/thisray/s6e10-stack/oof_predictions.parquet": "thisray oof",
    "datasets/thisray/s6e10-stack/folds.csv": "thisray's split",
    "s6e10-stack/oof_members.csv": "kernel output of kagankoral",  # the layout of older Kaggle images
}


def test_flat_inputs_warn_about_every_name_two_inputs_share(tmp_path, capsys):
    root = _inputs_ws(tmp_path)
    mounted = {**OOF_LIBRARIES, "datasets/megayak/s6e10-oof/notes-\u0111.txt": "megayak notes",
               "datasets/mitudru/s6e10-oof/notes-\u0111.txt": "mitudru notes"}  # not in cp1252 (Windows consoles)
    out, seen, rep = _run_inputs(root, tmp_path / "k", mounted, resume_from=["me/old-train"],
                                 datasets=["megayak/s6e10-oof", "mitudru/s6e10-oof", "thisray/s6e10-stack",
                                           "me/not-attached"], kernels=["kagankoral/s6e10-stack"])
    note = capsys.readouterr().out  # said at build time
    assert "5 inputs are linked side by side into data/ (megayak/s6e10-oof, mitudru/s6e10-oof, thisray/s6e10-stack, " \
           "me/not-attached and 1 more): a name two of them share is linked from the first only" in note
    # the first input keeps a name; every other input that has it is named, with what holds it
    assert seen["data/oof_predictions.parquet"] == "megayak oof" and seen["data/train.csv"] == "competition train"
    for line in ["data/oof_predictions.parquet from mitudru/s6e10-oof skipped: already linked from megayak/s6e10-oof",
                 "data/test_predictions.parquet from mitudru/s6e10-oof skipped: already linked from megayak/s6e10-oof",
                 "data/oof_predictions.parquet from thisray/s6e10-stack skipped: already linked from megayak/s6e10-oof",
                 "data/folds.csv from thisray/s6e10-stack skipped: already in the code bundle",
                 "data/notes-?.txt from mitudru/s6e10-oof skipped: already linked from megayak/s6e10-oof"]:
        assert "WARNING: " + line in out
    assert seen["data/folds.csv"] == "id,fold|0,0|1,1"  # the frozen split, not the library's
    # a slug two owners share is read from each owner's folder, not twice from the first one found
    rows = {r["source"]: r for r in rep["inputs"]}
    assert rows["mitudru/s6e10-oof"]["path"].replace("\\", "/").endswith("datasets/mitudru/s6e10-oof")
    assert rows["mitudru/s6e10-oof"]["linked"] == 0 and len(rows["mitudru/s6e10-oof"]["skipped"]) == 3
    assert seen["data/oof_members.csv"] == "kernel output of kagankoral"
    assert rows["kagankoral/s6e10-stack"]["kind"] == "kernel"
    # inputs that are not there are said, the resume source too (its folds would be trained again)
    assert "WARNING: input me/not-attached not found under" in out and "Kaggle could not attach" in out
    assert "WARNING: resume source me/old-train not found under" in out
    assert "5 input entries were not linked" in out.splitlines()[-2]  # repeated at the end of the log
    assert out.isascii() and seen["data/notes-?.txt"] == "megayak notes"
    res = G.collect(root, "me/show-train", from_dir=tmp_path / "k" / "working")
    assert "inputs the run did not have: me/not-attached (not found under " in res["summary"]
    assert "me/old-train (resume source not found under " in res["summary"]
    assert ("5 input entries were not linked, as the name was already taken: data/notes-\u0111.txt "
            "from mitudru/s6e10-oof (already linked from megayak/s6e10-oof); data/oof_predictions.parquet "
            "from mitudru/s6e10-oof (already linked from megayak/s6e10-oof);") in res["summary"]
    assert "`gpu build --input-layout nested`" in res["summary"]


def test_nested_inputs_keep_every_source_in_its_own_folder(tmp_path):
    root = _inputs_ws(tmp_path)
    mounted = {**OOF_LIBRARIES, "datasets/dariushafshar/s6e10-golem-oof-library/oof.npy": "golem",
               "datasets/me/prep/train_512.csv": "preprocessed"}
    out, seen, rep = _run_inputs(root, tmp_path / "k", mounted, input_layout="nested",
                                 datasets=["megayak/s6e10-oof", "mitudru/s6e10-oof=data/ext/mitudru-s6e10-oof",
                                           "thisray/s6e10-stack",
                                           "dariushafshar/s6e10-golem-oof-library=data/ext/golem", "me/prep=data"],
                                 kernels=["kagankoral/s6e10-stack"])
    meta = json.loads((root / ".kaggle-gm" / "build" / "show-train" / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["megayak/s6e10-oof", "mitudru/s6e10-oof", "thisray/s6e10-stack",
                                       "dariushafshar/s6e10-golem-oof-library", "me/prep"]  # Kaggle gets refs only
    assert meta["kernel_sources"] == ["kagankoral/s6e10-stack"]
    assert "WARNING" not in out and rep["input_layout"] == "nested"
    assert seen == {
        "data/folds.csv": "id,fold|0,0|1,1", "data/train.csv": "competition train",
        "data/train_512.csv": "preprocessed",  # =data: this one beside the competition data
        "data/ext/s6e10-oof/oof_predictions.parquet": "megayak oof",
        "data/ext/s6e10-oof/test_predictions.parquet": "megayak test",
        "data/ext/mitudru-s6e10-oof/oof_predictions.parquet": "mitudru oof",
        "data/ext/mitudru-s6e10-oof/test_predictions.parquet": "mitudru test",
        "data/ext/s6e10-stack/oof_predictions.parquet": "thisray oof",
        "data/ext/s6e10-stack/folds.csv": "thisray's split",
        "data/ext/kout-s6e10-stack/oof_members.csv": "kernel output of kagankoral",
        "data/ext/golem/oof.npy": "golem"}
    assert G.diagnose(rep) == []


def test_an_input_is_not_linked_into_a_folder_another_input_holds(tmp_path):
    root = _inputs_ws(tmp_path)
    mounted = {"competitions/demo-comp/train.csv": "competition train", "datasets/me/prep/ext/notes.txt": "notes",
               "datasets/megayak/s6e10-oof/oof_predictions.parquet": "megayak oof"}
    out, seen, rep = _run_inputs(root, tmp_path / "k", mounted, input_layout="nested",
                                 datasets=["me/prep=data", "megayak/s6e10-oof"])
    assert "WARNING: input megayak/s6e10-oof not linked: data/ext is already linked from me/prep" in out
    assert seen["data/ext/notes.txt"] == "notes" and not (tmp_path / "k" / "input" / "datasets" / "me" / "prep" / "ext"
                                                           / "s6e10-oof").exists()  # nothing written into an input
    assert "megayak/s6e10-oof (data/ext is already linked from me/prep)" in G.diagnose(rep)[0]


def _runner_module(plugin_root, inp):
    import importlib.util

    spec = importlib.util.spec_from_file_location("kg_runner_under_test",
                                                  plugin_root / "kgkit" / "kaggle_gpu_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.INPUT = inp
    return mod


def test_each_input_is_found_in_the_folder_of_its_owner_and_kind(tmp_path, plugin_root):
    inp = tmp_path / "input"
    for d in ["competitions/demo/train/lib", "datasets/a/demo", "datasets/a/lib", "datasets/b/lib", "datasets/abc/abc",
              "notebooks/a/lib", "old-style"]:
        (inp / d).mkdir(parents=True)
    R = _runner_module(plugin_root, inp)
    refs = {"demo": "competition", "a/demo": "dataset", "a/lib": "dataset", "b/lib": "dataset", "abc/abc": "dataset",
            "a/lib ": "kernel", "x/old-style": "dataset", "x/missing": "dataset"}
    found = R.scan_inputs([r.strip() for r in refs])
    got = {f"{r.strip()} {k}": R.find_source(found, r.strip(), k) for r, k in refs.items()}
    rel = {k: v.relative_to(inp).as_posix() if v else None for k, v in got.items()}
    assert rel == {"demo competition": "competitions/demo", "a/demo dataset": "datasets/a/demo",
                   "a/lib dataset": "datasets/a/lib", "b/lib dataset": "datasets/b/lib",
                   "abc/abc dataset": "datasets/abc/abc",  # an owner folder named like the slug is walked into
                   "a/lib kernel": "notebooks/a/lib", "x/old-style dataset": "old-style", "x/missing dataset": None}
    assert all("train" not in str(p) for p, _ in found["lib"])  # the walk stays out of an input's own folders


def test_build_places_each_input_and_refuses_folders_outside_data(ws, monkeypatch, capsys):
    from kgkit import cli

    srcs = G.input_sources(["a/lib", "b/lib=data\\ext\\b-lib", "c/x=data"], ["a/lib", "d/run"], "nested")
    assert [(s["ref"], s["kind"], s["dest"]) for s in srcs] == [
        ("a/lib", "dataset", "data/ext/lib"), ("b/lib", "dataset", "data/ext/b-lib"), ("c/x", "dataset", "data"),
        ("a/lib", "kernel", "data/ext/kout-lib"), ("d/run", "kernel", "data/ext/kout-run")]
    assert [s["dest"] for s in G.input_sources(["a/lib", "a/lib"], [], "flat")] == ["data"]
    with pytest.raises(SystemExit, match=r"a/lib and b/lib would share the folder data/ext/lib/: give b/lib its own, "
                                         r"e\.g\. --dataset b/lib=data/ext/lib-b"):
        G.input_sources(["a/lib", "b/lib"], [], "nested")
    with pytest.raises(SystemExit, match="would share the folder data/ext/lib/"):  # also with a folder given to one
        G.input_sources(["a/lib=data/ext/lib", "b/lib"], [], "nested")
    G.input_sources(["a/lib=data/ext", "b/lib=data/ext"], [], "nested")  # given on purpose: one folder for both
    for bad in ["a/lib=../lib", "a/lib=/abs/lib", "a/lib=src/lib", "a/lib=artifacts/lib", "a/lib=", "a/lib=data/../x"]:
        with pytest.raises(SystemExit, match="the folder must be data or one under it"):
            G.input_sources([bad], [], "flat")
    with pytest.raises(SystemExit, match="expected <owner>/<slug>"):
        G.input_sources(["lib"], [], "flat")
    with pytest.raises(SystemExit, match="--input-layout tree"):
        G.input_sources([], [], "tree")
    monkeypatch.chdir(ws)
    cli.main(["gpu", "build", "--name", "stk", "--cmd", "python src/stack.py", "--hours", "1", "--user", "me",
              "--include", "--accelerator", "none", "--input-layout", "nested", "--dataset", "a/lib", "b/x=data",
              "--kernel", "a/lib"])
    text = capsys.readouterr().out
    assert "inputs: data/ <- demo, b/x; data/ext/lib/ <- a/lib; data/ext/kout-lib/ <- a/lib" in text
    assert "side by side" not in text
    tm = json.loads((ws / ".kaggle-gm" / "build" / "stk-train" / "kg-train.json").read_text())
    assert tm["input_layout"] == "nested" and tm["inputs"][0] == {"ref": "demo", "kind": "competition", "dest": "data"}


# ----------------------------------------------------------------------------- #45 vendored kgkit
def _kgkit(cwd, home, *args, **env_extra):
    """``python -m kgkit`` as a session's Bash command runs it with ``PYTHONPATH=<home>``: the plugin, or a folder
    `kgkit vendor` copied kgkit into."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "KGKIT_HOME")}
    return subprocess.run([sys.executable, "-m", "kgkit", *args], cwd=cwd, env={**env, "PYTHONPATH": str(home),
                          **env_extra}, capture_output=True, text=True, timeout=300)


def test_a_vendored_kgkit_builds_a_kernel_with_its_own_runner(tmp_path, plugin_root):
    root = _inputs_ws(tmp_path)
    r = _kgkit(root, plugin_root, "vendor", "src")
    assert r.returncode == 0 and "copied kgkit " in r.stdout, r.stdout + r.stderr
    with (root / "src" / "kgkit" / "kaggle_gpu_runner.py").open("a") as f:
        f.write("# the vendored copy's runner\n")
    r = _kgkit(root, root / "src", "gpu", "build", "--name", "show", "--cmd", f'"{sys.executable}" src/show.py',
               "--hours", "1", "--user", "me", "--accelerator", "none")
    assert r.returncode == 0, r.stdout + r.stderr
    kdir = root / ".kaggle-gm" / "build" / "show-train"
    assert "# the vendored copy's runner" in (kdir / "show_train.py").read_text(encoding="utf-8")
    out, seen, rep = _run_built(kdir, tmp_path / "k", {"competitions/demo-comp/train.csv": "competition train"})
    assert seen == {"data/folds.csv": "id,fold|0,0|1,1", "data/train.csv": "competition train"}
    assert rep["inputs"][0]["source"] == "demo-comp" and rep["inputs"][0]["linked"] == 1


def test_vendor_never_removes_the_kgkit_it_runs_from(tmp_path, plugin_root):
    _kgkit(tmp_path, plugin_root, "vendor", "src")
    r = _kgkit(tmp_path, tmp_path / "src", "vendor", "src")
    assert r.returncode == 1 and "is the kgkit running this command" in r.stderr
    assert "kgkit vendor src" in r.stderr and (tmp_path / "src" / "kgkit" / "gpu.py").is_file()
    r = _kgkit(tmp_path, tmp_path / "src", "vendor", "lib")  # a copy of the copy: nothing is removed
    assert r.returncode == 0 and (tmp_path / "lib" / "kgkit" / "kaggle_gpu_runner.py").is_file()


def test_init_from_a_vendored_kgkit_takes_the_template_from_the_plugin_or_says_why_not(tmp_path, plugin_root):
    _kgkit(tmp_path, plugin_root, "vendor", "lib")
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    r = _kgkit(a, tmp_path / "lib", "init", "demo", "--metric", "auc")
    assert r.returncode == 0 and "CLAUDE.md not written" in r.stdout and not (a / "CLAUDE.md").exists()
    r = _kgkit(b, tmp_path / "lib", "init", "demo", "--metric", "auc", KGKIT_HOME=str(plugin_root))
    assert r.returncode == 0 and "not written" not in r.stdout
    assert "# Kaggle competition: demo" in (b / "CLAUDE.md").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- #46 fold-split fingerprint
from kgkit import evalset as EV  # noqa: E402


def _old_hash(data: bytes, suffix: bytes = b"") -> str:
    """The fingerprint kgkit 1.7.1 took: sha1 of the file's bytes (then '|' and the columns of an eval spec)."""
    import hashlib

    return hashlib.sha1(data + suffix).hexdigest()[:12]


def _split_files(folds) -> dict[str, bytes]:
    """One split as different tools and platforms write it."""
    df = pd.DataFrame({"id": np.arange(len(folds)), "fold": folds})
    rows = list(zip(df["id"], df["fold"]))
    return {
        "pandas on Linux": df.to_csv(index=False, lineterminator="\n").encode(),
        "pandas on Windows": df.to_csv(index=False, lineterminator="\r\n").encode(),
        "no newline at the end": df.to_csv(index=False, lineterminator="\n").rstrip("\n").encode(),
        "quoted": ('"id","fold"\r\n' + "".join(f'"{i}","{f}"\r\n' for i, f in rows)).encode(),
        "BOM, columns reordered, one more": ("\ufefffold,id,note\n" + "".join(f"{f},{i},x\n" for i, f in rows)).encode(),
        "folds written as floats": ("id,fold\n" + "".join(f"{i},{f}.0\n" for i, f in rows)).encode(),
        "no id column": ("fold\n" + "".join(f"{f}\n" for _, f in rows)).encode(),
        "blank lines": ("id,fold\n\n" + "".join(f"{i},{f}\n" for i, f in rows) + "\n\n").encode(),
    }


def test_folds_hash_is_of_the_split_not_of_the_file_bytes(tmp_path):
    folds = np.arange(70_000) % 4  # more rows than one batch of the reader
    (tmp_path / "data").mkdir()
    f = tmp_path / "data" / "folds.csv"
    want = Ledger(tmp_path)._folds_hash(folds)  # what Ledger.log(folds=...) records for the array
    for what, data in _split_files(folds).items():
        f.write_bytes(data)
        assert EV.folds_file_hash(tmp_path) == want, what
        assert EV.fold_ids(data) == [0, 1, 2, 3], what
    moved = folds.copy()
    moved[0] = 1
    f.write_bytes(_split_files(moved)["pandas on Linux"])
    assert EV.folds_file_hash(tmp_path) != want  # one row in another fold: another split
    f.write_bytes(_split_files(folds[::-1])["no id column"])
    assert EV.folds_file_hash(tmp_path) != want  # without ids, the row order is the assignment
    f.write_bytes(b"id,split\r\n0,a\r\n")  # not a split kgkit can read: still one fingerprint for both line endings
    other = EV.folds_file_hash(tmp_path)
    f.write_bytes(b"id,split\n0,a\n")
    assert EV.folds_file_hash(tmp_path) == other and other != want
    with pytest.raises(ValueError, match="no 'fold' column"):
        EV.fold_ids(b"id,split\n0,a\n")
    with pytest.raises(ValueError, match="fold 'x' is not an integer"):
        EV.fold_ids(b"id,fold\n0,1\n1,x\n")


def test_records_from_older_kgkit_stay_on_their_split_after_a_move_to_linux(ws, monkeypatch, capsys):
    """The issue: records logged on Windows carry sha1 of the CRLF bytes of data/folds.csv; on Linux the same split
    was regenerated with LF."""
    from kgkit import cli

    monkeypatch.chdir(ws)
    rng = np.random.default_rng(0)
    folds = np.arange(60) % 5
    y = (rng.random(60) < 0.5).astype(int)
    (ws / "data").mkdir()
    pd.DataFrame({"id": np.arange(60), "target": y}).to_csv(ws / "data" / "train.csv", index=False)
    linux, windows = _split_files(folds)["pandas on Linux"], _split_files(folds)["pandas on Windows"]
    (ws / "data" / "folds.csv").write_bytes(linux)
    led = Ledger(ws)
    win = led.log("win", 0.7, fold_scores=[0.7] * 5, oof=rng.random(60), decision="keep")
    gone = led.log("gone", 0.7, fold_scores=[0.7] * 5, oof=rng.random(60))
    lp = ws / ".kaggle-gm" / "ledger.jsonl"
    old = {win["id"]: _old_hash(windows), gone["id"]: _old_hash(b"id,fold\r\n0,1\r\n")}  # a split no longer on disk
    lp.write_text("".join(json.dumps({**r, "folds_hash": old[r["id"]]}) + "\n" for r in map(json.loads, lp.read_text(
        encoding="utf-8").splitlines())), encoding="utf-8")
    EV.log_comparison(ws, {"new": win["id"], "base": "0000", "eval": _old_hash(windows), "question": "paired",
                           "gain": 0.01, "se": 0.004, "decision": "keep", "method": "bootstrap"})

    new = Ledger(ws).log("linux", 0.71, fold_scores=[0.71] * 5, oof=rng.random(60))
    led = Ledger(ws)
    assert new["folds_hash"] == EV.folds_file_hash(ws) == led.get(win["id"])["folds_hash"]
    assert led.get(gone["id"])["folds_hash"] == old[gone["id"]]  # another split stays another split
    assert led.decisions_on_evalset() == 1
    assert EV.recent_noise(ws, led.eval_key())["se"] == 0.004
    cli.main(["ledger", "compare", new["id"], win["id"], "--truth", "data/train.csv:target", "--boot", "50"])
    assert "different fold splits" not in capsys.readouterr().out
    cli.main(["ledger", "compare", new["id"], gone["id"], "--truth", "data/train.csv:target", "--boot", "50"])
    assert "different fold splits" in capsys.readouterr().out
    cli.main(["ledger", "decide", new["id"], "discard", "no gain"])  # a rewrite of the ledger stores the upgrade
    on_disk = {r["id"]: r["folds_hash"] for r in map(json.loads, lp.read_text(encoding="utf-8").splitlines())}
    assert on_disk[win["id"]] == new["folds_hash"] and on_disk[gone["id"]] == old[gone["id"]]


def test_eval_hash_is_of_the_labels_not_of_the_file_bytes(tmp_path):
    st = S.CompetitionState(slug="x", validation="holdout+lb", eval_truth="h.csv:y,z")
    rows = [(f"s{i}", i % 2, i % 3) for i in range(30)]
    lf = "id,y,z\n" + "".join(f"{i},{y},{z}\n" for i, y, z in rows)

    def key(text: str) -> str:
        (tmp_path / "h.csv").write_bytes(text.encode())
        return EV.current_key(tmp_path, st)

    want = key(lf)
    assert key(lf.replace("\n", "\r\n")) == want
    assert key('"id","y","z"\n' + "".join(f'"{i}","{y}","{z}"\n' for i, y, z in rows)) == want
    assert key("z,note,y,id\n" + "".join(f"{z},x,{y},{i}\n" for i, y, z in rows)) == want
    assert key("id,y,z\n" + "".join(f"{i},{y}.0,{z}\n" for i, y, z in rows)) == want
    assert key(lf.replace("s0,0,0", "s0,1,0")) != want  # one label changed
    assert key("id,y,z\n" + "".join(f"{i},{z},{y}\n" for i, y, z in rows)) != want  # y and z swapped
    key(lf)
    old = _old_hash(lf.replace("\n", "\r\n").encode(), b"|y,z")  # 1.7.1, holdout file written on Windows
    assert EV.upgrades(tmp_path, [old, "zz"], st) == {old: want}
    (tmp_path / "h.parquet").write_bytes(b"PAR1 binary")  # no line endings: still the bytes
    assert EV.spec_hash(tmp_path, "h.parquet:y") == _old_hash(b"PAR1 binary", b"|y")


def test_gpu_build_reads_the_folds_of_any_csv_writer(tmp_path):
    root = _inputs_ws(tmp_path)
    folds = np.arange(12) % 3
    (root / "data" / "folds.csv").write_bytes(_split_files(folds)["quoted"])
    kdir = G.build_kernel(root, "q", "python src/train.py --folds {fold}", hours=1, user="me", accelerator="none")
    assert json.loads((kdir / "kg-train.json").read_text())["folds"] == [0, 1, 2]
    (root / "data" / "folds.csv").write_bytes(b"id,split\n0,a\n")
    with pytest.raises(SystemExit, match="data/folds.csv: no 'fold' column"):
        G.build_kernel(root, "q", "python src/train.py --folds {fold}", hours=1, user="me", accelerator="none")


# ----------------------------------------------------------------------------- #47 kernel source size
SPLIT_SHA = ("import hashlib\n"
             "from kgkit import evalset\n"
             "print('SEE data/folds.csv', hashlib.sha1(open('data/folds.csv', 'rb').read()).hexdigest())\n"
             "print('SEE folds_hash', evalset.folds_file_hash('.'))\n")


def _split_ws(tmp_path, ids, folds, train_ids=None):
    """A workspace with data/train.csv (``train_ids``, default ``ids``) and data/folds.csv (``ids``, ``folds``), both
    as pandas writes them on Linux; its command prints the sha1 of data/folds.csv and its folds_hash."""
    root = tmp_path / "ws"
    (root / "src").mkdir(parents=True)
    (root / "data").mkdir()
    S.CompetitionState(slug="demo-comp", metric="auc", id_col="id").save(root)
    train_ids = ids if train_ids is None else train_ids
    pd.DataFrame({"id": train_ids, "y": np.arange(len(train_ids)) % 2}).to_csv(root / "data" / "train.csv",
                                                                               index=False, lineterminator="\n")
    pd.DataFrame({"id": ids, "fold": folds}).to_csv(root / "data" / "folds.csv", index=False, lineterminator="\n")
    (root / "src" / "split.py").write_text(SPLIT_SHA)
    return root


def _build_split(root, **build):
    return G.build_kernel(root, "split", f'"{sys.executable}" src/split.py', hours=1, user="me", accelerator="none",
                          **build)


def _session(kdir, base, mounted):
    """Run the kernel in ``kdir`` with ``mounted`` ({path under /kaggle/input: bytes}): (process, what its command
    printed with SEE)."""
    for rel, data in mounted.items():
        (base / "input" / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / "input" / rel).write_bytes(data)
    meta = json.loads((kdir / "kernel-metadata.json").read_text())
    env = dict(os.environ, KAGGLE_INPUT=str(base / "input"), KAGGLE_WORKING=str(base / "working"),
               KG_RUN_DIR=str(base / "run"), KG_FAKE_GPUS="0")
    env.pop("PYTHONPATH", None)
    r = subprocess.run([sys.executable, str(kdir / meta["code_file"])], env=env, capture_output=True, text=True,
                       timeout=300)
    return r, dict(l[len("[train] SEE "):].split(" ", 1) for l in r.stdout.splitlines() if l.startswith("[train] SEE "))


def _sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


def _hex_ids(rng, n):
    return np.array([f"{x:016x}" for x in rng.integers(0, 2 ** 62, n)])


def test_the_issues_split_goes_in_a_kernel_script_kaggle_takes(tmp_path):
    """The issue: data/folds.csv as `kgkit folds` writes it (id,fold; 700k rows) went in the bundle as it was, and made
    a 2.6 MB script that Kaggle refused with a bare 400. Packed, it takes a few hundred KB, and the session gets the
    same file."""
    n = 700_000
    root = _split_ws(tmp_path, np.arange(n), np.random.default_rng(0).permutation(np.arange(n) % 5))
    kdir = _build_split(root)
    tm = json.loads((kdir / "kg-train.json").read_text())
    assert tm["split"] == "700000 rows; id: a range, fold: 5 values"
    # the packed split itself takes a few hundred KB; the script around it grows with kgkit, so it is held to the
    # limit Kaggle enforces rather than to a margin under it
    assert 0 < tm["split_kb"] < 400 and tm["script_kb"] * 1024 < G.SOURCE_MAX_BYTES
    assert G.source_problem(kdir) is None
    r, seen = _session(kdir, tmp_path / "k", {})
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "data/folds.csv written from the code bundle (700000 rows; id: a range, fold: 5 values)" in r.stdout
    assert seen["data/folds.csv"] == _sha1(root / "data" / "folds.csv")  # byte for byte
    assert seen["folds_hash"] == EV.folds_file_hash(root)  # remote ledger records stay on the local split


def test_the_session_gets_the_cells_of_any_csv_writer(tmp_path, plugin_root):
    """Every cell of the split comes back as it was, whatever wrote the file: so does its folds_hash. A file written
    with LF line endings and no quotes its cells do not need (pandas on Linux) comes back byte for byte; any other is
    written so, without a BOM or blank lines."""
    (tmp_path / "data").mkdir()
    R = _runner_module(plugin_root, tmp_path / "input")
    folds = np.random.default_rng(1).permutation(np.arange(70_001) % 4)  # more rows than one batch
    as_written = {"pandas on Linux", "folds written as floats", "no id column"}
    for i, (what, data) in enumerate(_split_files(folds).items()):
        R.RUN = tmp_path / f"run{i}"
        split, members = G.pack_split(tmp_path, data)
        for arc, blob in members.items():
            (R.RUN / arc).parent.mkdir(parents=True, exist_ok=True)
            (R.RUN / arc).write_bytes(blob)
        (R.RUN / "data").mkdir(exist_ok=True)
        assert R.write_split(split) is None, what
        back = (R.RUN / "data" / "folds.csv").read_bytes()
        assert list(G._split_rows(back)) == list(G._split_rows(data)), what
        assert EV._content_digest(back) == EV._content_digest(data), what
        assert (back == data) == (what in as_written), what


def test_each_column_of_the_split_takes_its_cheapest_exact_form(tmp_path):
    rng = np.random.default_rng(2)
    n = 20_000
    ids, folds = _hex_ids(rng, n), rng.permutation(np.arange(n) % 5)
    (tmp_path / "data").mkdir()
    pd.DataFrame({"image_id": ids, "y": folds % 2}).to_csv(tmp_path / "data" / "train.csv", index=False)

    def forms(**cols):
        split, _ = G.pack_split(tmp_path, pd.DataFrame(cols).to_csv(index=False).encode())
        return [next(iter(c)) for c in split["columns"]]

    assert forms(id=np.arange(5, 5 + 3 * n, 3), fold=folds) == ["range", "codes"]
    assert forms(image_id=ids, fold=folds) == ["ref", "codes"]  # too big as text, and data/train.csv has it
    assert forms(image_id=ids[::-1], fold=folds) == ["text", "codes"]  # not in data/train.csv's row order
    assert forms(image_id=ids[:2000], fold=folds[:2000]) == ["text", "codes"]  # small: no file of the session needed
    assert forms(id=[f"{i:06d}" for i in range(n)], fold=folds) == ["text", "codes"]  # not as Python writes integers
    assert forms(fold=folds.astype(float), note=["x"] * n) == ["codes", "codes"]  # '3.0', a constant
    # the file `kgkit folds` read comes first
    (tmp_path / ".kaggle-gm").mkdir()
    pd.DataFrame({"image_id": ids[::-1]}).to_csv(tmp_path / "data" / "train_clean.csv", index=False)
    (tmp_path / ".kaggle-gm" / "folds_spec.json").write_text(json.dumps({"train": "data/train_clean.csv"}))
    split, _ = G.pack_split(tmp_path, pd.DataFrame({"image_id": ids[::-1], "fold": folds}).to_csv(index=False).encode())
    assert split["columns"][0] == {"ref": "data/train_clean.csv"}
    # not a table all rows of which have every column, or not UTF-8: it goes in as it is
    assert G.pack_split(tmp_path, b"id,fold\n0,1\n1\n") is None
    assert G.pack_split(tmp_path, "id,fold\n\xe9,1\n".encode("latin-1")) is None


def test_a_split_column_read_in_the_session_stops_the_run_where_it_differs(tmp_path, capsys):
    rng = np.random.default_rng(3)
    n = 20_000
    ids = _hex_ids(rng, n)
    root = _split_ws(tmp_path, ids, rng.permutation(np.arange(n) % 5))
    kdir = _build_split(root)
    assert ("note: the run reads data/folds.csv's column(s) 'id' from data/train.csv in the session (too big to pack as "
            "text), and stops before training if they differ there from yours") in capsys.readouterr().out
    train = (root / "data" / "train.csv").read_bytes()
    r, seen = _session(kdir, tmp_path / "same", {"competitions/demo-comp/train.csv": train})
    assert r.returncode == 0 and seen["data/folds.csv"] == _sha1(root / "data" / "folds.csv")
    for what, data in [("other values here", train.replace(ids[7].encode(), b"0" * 16)),
                       ("fewer rows here", train[:train.rindex(b"\n", 0, len(train) - 1) + 1]),
                       ("more rows here", train + b"ffff,0\n")]:
        r, seen = _session(kdir, tmp_path / what.replace(" ", "-"), {"competitions/demo-comp/train.csv": data})
        assert r.returncode == 1 and not seen, what  # stopped before the command ran
        assert ("ERROR: data/folds.csv not written: its column(s) 'id' are read from data/train.csv, which in this "
                f"session is not the file on your machine ({what}). Rebuild once your data/train.csv is the session's "
                "(the competition's), or put data/folds.csv in a private dataset and build with --split-from "
                "<owner>/<slug>. Nothing was run.") in r.stdout
    r, _ = _session(kdir, tmp_path / "none", {})
    assert r.returncode == 1 and "its column 'id' is read from data/train.csv, which this session does not have" in r.stdout


def test_a_split_too_big_to_pack_is_linked_from_a_dataset_and_checked(tmp_path, capsys):
    """Hash-like ids in another row order than data/train.csv's go in as text: 100k of them make a script Kaggle
    refuses. --split-from links data/folds.csv from a dataset instead, checked against yours."""
    rng = np.random.default_rng(5)
    n = 100_000
    ids = _hex_ids(rng, n)
    root = _split_ws(tmp_path, ids, rng.permutation(np.arange(n) % 5), train_ids=ids[::-1])
    tm = json.loads((_build_split(root) / "kg-train.json").read_text())
    packed_kb = tm["script_kb"]
    out = capsys.readouterr().out
    assert tm["script_kb"] > 1000 and "WARNING: the kernel script is 1." in out
    assert "Its biggest parts: the fold split 1." in out and re.search(r", kgkit/ \d{3} KB", out)
    assert ("Its column(s) 'id' go in as text ('id' is not the column of data/train.csv row for row: written in "
            "data/train.csv's row order with its values, it would be read from there in the session instead). Or put "
            "data/folds.csv in a private dataset (`kaggle datasets create`) and build with --split-from "
            "<owner>/<slug>; the run links it from there, checked against yours.") in out

    kdir = _build_split(root, split_from="me/s47-folds", datasets=["thisray/s6e10-stack"])
    meta, tm = (json.loads((kdir / f).read_text()) for f in ("kernel-metadata.json", "kg-train.json"))
    # linked, the split is not in the script: what is left is mostly the bundled kgkit/ (~500 KB), under 1 MB
    assert meta["dataset_sources"] == ["thisray/s6e10-stack", "me/s47-folds"]
    assert tm["script_kb"] < 1000 and packed_kb - tm["script_kb"] > 500
    assert tm["split"] == "linked from the dataset me/s47-folds" and "WARNING" not in capsys.readouterr().out
    local = (root / "data" / "folds.csv").read_bytes()
    r, seen = _session(kdir, tmp_path / "linked", {"datasets/me/s47-folds/folds_v2.csv": local,  # found by content
                                                   "datasets/thisray/s6e10-stack/folds.csv": b"id,fold\nx,9\n"})
    assert r.returncode == 0 and seen["data/folds.csv"] == _sha1(root / "data" / "folds.csv"), r.stdout[-3000:]
    assert "data/folds.csv linked from the dataset me/s47-folds (the same bytes as yours)" in r.stdout
    assert "data/folds.csv from thisray/s6e10-stack skipped: already taken by the fold split of me/s47-folds" in r.stdout
    r, seen = _session(kdir, tmp_path / "other", {"datasets/me/s47-folds/folds.csv": local.replace(b"\n", b"\r\n")})
    assert r.returncode == 1 and not seen
    assert "ERROR: data/folds.csv not written: the dataset me/s47-folds has no copy of your data/folds.csv (" in r.stdout
    r, _ = _session(kdir, tmp_path / "missing", {})
    assert r.returncode == 1 and "the dataset me/s47-folds that holds it is not under " in r.stdout
    with pytest.raises(SystemExit, match="--split-from folds: expected <owner>/<slug>"):
        _build_split(root, split_from="folds")
    (root / "data" / "folds.csv").unlink()
    with pytest.raises(SystemExit, match="--split-from: there is no data/folds.csv here"):
        _build_split(root, split_from="me/s47-folds")


def test_a_kernel_source_of_1_mb_is_flagged_at_build_and_refused_before_any_kaggle_call(ws, monkeypatch, capsys,
                                                                                         plugin_root):
    import base64

    from kgkit import cli

    (ws / "src").mkdir()
    (ws / "src" / "lookup.txt").write_bytes(base64.b64encode(np.random.default_rng(4).bytes(1_000_000)))
    monkeypatch.chdir(ws)
    cli.main(["gpu", "build", "--name", "big", "--cmd", "python src/x.py", "--hours", "1", "--user", "me"])
    kdir = ws / ".kaggle-gm" / "build" / "big-train"
    out = capsys.readouterr().out
    assert "WARNING: the kernel script is 1." in out and "Its biggest parts: src/ 1." in out
    assert "Keep data out of --include and attach it as a dataset (--dataset)." in out
    assert ", script 1" in out and "next: make room as the WARNING above says and build again" in out
    assert "smoke-test the command locally" not in out
    fake = FakeKaggle(_push_routes())
    monkeypatch.setattr(G, "run_kaggle", fake)
    with pytest.raises(SystemExit, match=r"refusing to push .*: its source big_train\.py is 1\.\d\d MB, and Kaggle "
                                         r"refuses a kernel source of 1 MB or more with a bare 400 Bad Request\. "
                                         r"Rebuild it: `gpu build` prints its biggest parts\. .* --force pushes it\.$"):
        G.push(ws, kdir)
    assert fake.calls == []  # no session, source or quota lookups first
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([(["kernels", "push"], _cp("", 1, SAVE_400)), *_push_routes()]))
    with pytest.raises(SystemExit, match=r"nothing was started\. Kaggle refused the push: its source big_train\.py is "):
        G.push(ws, kdir, force=True)
    assert "warning: its source big_train.py is 1." in capsys.readouterr().out
    # a raw push of it: the hook names the size
    ctx = _hook(plugin_root, "post_tool.py", "kaggle kernels push -p .kaggle-gm/build/big-train", ws,
                stdout=SAVE_400)["additionalContext"]
    assert "Kaggle refused the kernel push (a 4xx from SaveKernel), so nothing was started." in ctx
    assert "me/big-train: its source big_train.py is 1." in ctx and "1 MB or more with a bare 400" in ctx


# ----------------------------------------------------------------------------- #53 cached quota
CONN_ERR = ("Traceback (most recent call last):\n  File \"kaggle\", line 1, in <module>\n"
            "requests.exceptions.ConnectionError: HTTPSConnectionPool(host='www.kaggle.com', port=443): Max retries "
            "exceeded (Temporary failure in name resolution)")
QUOTA_OK = json.dumps([{"resource": "GPU", "used": "14.55h", "remaining": "15.45h", "total": "30h",
                        "refreshAt": "2099-01-03T00:00:00"}])


def _ago(**delta):
    return G._iso(G._now() - dt.timedelta(**delta))


def _old_quota(root, days=3.0, gpu_left=18.38):
    return _quota(root, gpu_left=gpu_left, fetched=_ago(days=days))


def _flaky_quota(fails, out=QUOTA_OK, err=CONN_ERR):
    """`kaggle quota` that fails ``fails`` times, then answers."""
    calls = []

    def route(args):
        calls.append(args)
        return _cp("", 1, err) if len(calls) <= fails else _cp(out)
    route.calls = calls
    return route


@pytest.fixture
def no_retry_wait(monkeypatch):
    monkeypatch.setattr(G, "QUOTA_RETRY_S", 0)


def test_quota_call_is_retried_once(ws, no_retry_wait, monkeypatch):
    _old_quota(ws)
    route = _flaky_quota(1)
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([(["quota"], route)]))
    txt = G.quota_report(ws)
    assert len(route.calls) == 2  # the first call failed on the network, the second was live
    assert "14.55h used, 15.45h of 30.00h left" in txt and "NOT LIVE" not in txt and "cached" not in txt
    assert G.cached_quota(ws)["remaining_h"] == pytest.approx(15.45)


def test_report_says_the_live_call_failed_why_and_how_old_the_cache_is(ws, no_retry_wait, monkeypatch):
    _old_quota(ws, days=3.0)
    route = _flaky_quota(9)
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([(["quota"], route)]))
    txt = G.quota_report(ws)
    assert len(route.calls) == G.QUOTA_TRIES == 2
    assert "NOT LIVE: `kaggle quota` failed twice (requests.exceptions.ConnectionError: HTTPSConnectionPool" in txt
    assert "(Temporary failure in name resolution))" in txt and "Traceback" not in txt  # the exception, not its trace
    assert "showing the cached value from " in txt and "(3.0 days old, may be stale)" in txt
    G.quota_path(ws).unlink()
    assert G.quota_report(ws).startswith("GPU quota unknown: `kaggle quota` failed twice (requests.exceptions.")
    assert "and nothing is cached" in G.quota_report(ws)


def test_cli_failure_is_one_line_with_kaggles_reason_first():
    err = "401 Client Error: Unauthorized for url: https://x\nKaggle's reason: bad token (UNAUTHENTICATED)\n"
    assert G._cli_failure(_cp("", 1, err)) == "Kaggle's reason: bad token (UNAUTHENTICATED)"
    assert G._cli_failure(_cp("", 1, CONN_ERR)).startswith("requests.exceptions.ConnectionError: ")
    assert G._cli_failure(_cp("", 3, "")) == "exit status 3"
    assert len(G._cli_failure(_cp("", 1, "x" * 500))) == 200


def test_quota_call_that_timed_out_or_listed_nothing(ws, no_retry_wait, monkeypatch):
    calls = []

    def hung(args, timeout=600):
        calls.append(args)
        raise subprocess.TimeoutExpired(args, timeout)
    monkeypatch.setattr(G, "run_kaggle", hung)
    assert G.live_quota(ws) == (None, "timed out after 60 s") and len(calls) == 1  # a hung network is not retried
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([(["quota"], _cp("[]"))]))
    assert G.live_quota(ws) == (None, "failed twice (no GPU row in its output)")
    assert G.fetch_quota(ws) is None and not G.quota_path(ws).exists()


def _runs_since_an_old_cache(ws):
    """Runs of the log against a quota fetched 3 days ago (`_old_quota`): two spent some of it after that, three did not."""
    G.log_run(ws, {"kernel": "u/a", "version": 1, "hours": 2.0, "gpu_hours": 1.5, "pushed_at": _ago(hours=48),
                   "finished_at": _ago(hours=40), "collected_at": _ago(hours=40), "status": "collected"})
    G.log_run(ws, {"kernel": "u/b", "version": 1, "hours": 2.0, "pushed_at": _ago(hours=30),
                   "finished_at": _ago(hours=29.5), "status": "error"})  # capped at 2h, seen over 30 min after the push
    G.log_run(ws, {"kernel": "u/c", "version": 1, "hours": 4.0, "pushed_at": _ago(hours=80),
                   "finished_at": _ago(hours=75), "status": "complete"})  # over before the snapshot
    G.log_run(ws, {"kernel": "u/p", "version": None, "hours": 12.0, "pushed_at": _ago(hours=60),
                   "status": G.PENDING})  # never confirmed: its reservation has lapsed
    G.log_run(ws, {"kernel": "u/t", "version": 1, "hours": 8.0, "accelerator": "TpuV5E8", "resource": "TPU",
                   "pushed_at": _ago(hours=20), "finished_at": _ago(hours=10), "tpu_hours": 3.0,
                   "status": "collected"})


def test_runs_logged_after_a_cached_quota_count_against_it(ws):
    _old_quota(ws, days=3.0, gpu_left=18.38)
    _runs_since_an_old_cache(ws)
    q = G.cached_quota(ws)
    assert [(r["kernel"], round(h, 1)) for r, h in G.unseen_spend(ws, q)] == [("u/a", 1.5), ("u/b", 0.5)]
    assert [(r["kernel"], round(h, 1)) for r, h in G.unseen_spend(ws, G.cached_quota(ws, "TPU"), "TPU")] == [("u/t", 3.0)]
    assert G.available_hours(ws) == pytest.approx(18.38 - 2.0, abs=0.01)
    assert G.available_hours(ws, resource="TPU") == pytest.approx(20.0 - 3.0, abs=0.01)
    assert B.gpu_budget(ws) == pytest.approx(18.38 - 2.0, abs=0.02)  # the backlog ranks against the same figure
    line = G.quota_line(ws)
    assert "3.0 days ago" in line and "16.4h plannable of 30h" in line
    assert "(2 run(s) logged since then counted, 2.0h)" in line
    txt = G.quota_report(ws, refresh=False)
    assert "cached: " in txt and "2 run(s) logged since then count 2.00h against it" in txt
    assert "logged since then: u/a v1 ~1.50h, u/b v1 ~0.50h" in txt and "-> 16.38h plannable" in txt
    # the same runs against a quota fetched just now: it saw them all
    _quota(ws, gpu_left=18.38)
    assert G.unseen_spend(ws, G.cached_quota(ws)) == [] and G.available_hours(ws) == pytest.approx(18.38)
    assert "logged since" not in G.quota_line(ws)


def test_a_cache_from_a_week_that_ended_counts_a_full_week_from_its_latest_reset(ws):
    now = G._now()
    _quota(ws, gpu_left=2.0, fetched=_ago(days=12), refresh=_ago(days=10))  # reset 10 days ago, and again 3 days ago
    q = G.cached_quota(ws)
    assert q["stale_reset"] and q["remaining_h"] == 30.0 and q["used_h"] == 0.0
    assert abs((G._parse_time(q["reset_at"]) - (now - dt.timedelta(days=3))).total_seconds()) < 5
    assert 95 < (G._parse_time(q["refresh_at"]) - now).total_seconds() / 3600 < 97  # the next one, in the future
    assert G.resets_before(q, S.load(ws).deadline) == 3  # the two that passed are not weeks still to come
    G.log_run(ws, {"kernel": "u/new", "version": 1, "hours": 3.0, "gpu_hours": 2.5, "pushed_at": _ago(days=2),
                   "finished_at": _ago(days=2, hours=-3), "status": "collected"})
    G.log_run(ws, {"kernel": "u/last-week", "version": 1, "hours": 4.0, "gpu_hours": 4.0, "pushed_at": _ago(days=5),
                   "finished_at": _ago(days=4, hours=22), "status": "collected"})  # before the reset: not this week's
    assert G.available_hours(ws) == pytest.approx(30.0 - 2.5, abs=0.01)
    txt = G.quota_report(ws, refresh=False)
    assert "(in -" not in txt and "the weekly reset at " in txt and "a full week is counted" in txt
    assert "a full week is counted" in G.quota_line(ws)


def test_push_on_a_cached_quota_counts_runs_logged_since_and_says_so(ws, no_retry_wait, monkeypatch, capsys):
    k = _notebook_kernel(ws)
    _old_quota(ws, days=3.0, gpu_left=3.0)
    G.log_run(ws, {"kernel": "me/earlier", "version": 1, "hours": 3.0, "gpu_hours": 2.5, "pushed_at": _ago(hours=48),
                   "finished_at": _ago(hours=44), "status": "collected"})
    fake = FakeKaggle([(["quota"], _cp("", 1, CONN_ERR)), *_push_routes()])
    monkeypatch.setattr(G, "run_kaggle", fake)
    with pytest.raises(SystemExit, match=r"only 0\.50h of GPU quota is plannable before 2099-01-03T00:00:00Z \(a cached "
                                         r"quota: `kaggle quota` failed twice \(requests\.exceptions\.ConnectionError"):
        G.push(ws, k, hours=1)
    assert not any(c[:2] == ["kernels", "push"] for c in fake.calls)
    rec = G.push(ws, k, hours=0.4)  # fits what is left of the cached figure: pushed, with the warning
    out = capsys.readouterr().out
    assert rec["version"] == 7
    assert "warning: GPU budget checked against a cached quota, not a live one: `kaggle quota` failed twice" in out
    assert "(3.0 days old, may be stale); 1 run(s) logged since then count 2.50h against it" in out
    assert "GPU budget: run capped at 0.40h; 0.50h plannable -> 0.10h left in the worst case" in out
    G.quota_path(ws).unlink()
    G.push(ws, k, hours=0.4)
    assert "warning: GPU quota unknown - `kaggle quota` failed twice (" in capsys.readouterr().out


def test_plan_on_a_cached_quota_says_so_once_and_plans_from_the_corrected_figure(ws, no_retry_wait, monkeypatch):
    _old_quota(ws, days=3.0, gpu_left=18.38)
    G.log_run(ws, {"kernel": "u/a", "version": 1, "hours": 2.0, "gpu_hours": 2.0, "pushed_at": _ago(hours=48),
                   "finished_at": _ago(hours=44), "status": "collected"})
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([(["quota"], _cp("", 1, CONN_ERR))]))
    txt = G.plan(ws)
    assert txt.count("NOT LIVE") == 1 and "failed twice" in txt and "3.0 days old" in txt
    assert "16.4h now" in txt  # 18.38h on the cache, less the 2h of the run logged since
    live = G.plan(ws, refresh=False)  # --cached: no API call, still says how old
    assert "cached: " in live and "not checked live" in live and "NOT LIVE" not in live


def test_gpu_quota_cli_after_a_failed_live_call(ws, no_retry_wait, monkeypatch, capsys):
    from kgkit import cli

    _old_quota(ws, days=3.0)
    fake = FakeKaggle([(["quota"], _cp("", 1, CONN_ERR))])
    monkeypatch.setattr(G, "run_kaggle", fake)
    monkeypatch.chdir(ws)
    cli.main(["gpu", "quota"])
    out = capsys.readouterr().out
    assert "18.38h of 30.00h left" in out and "NOT LIVE: `kaggle quota` failed twice (" in out
    assert "(3.0 days old, may be stale)" in out and len(fake.calls) == 2
    fake.calls.clear()
    cli.main(["gpu", "quota", "--cached"])
    out = capsys.readouterr().out
    assert "cached: " in out and "(3.0 days old; not checked live)" in out and "NOT LIVE" not in out
    assert fake.calls == []


def test_push_hook_names_the_age_of_the_cached_quota_and_the_runs_logged_since(plugin_root, ws):
    base = _two_gpu_kernels(ws)
    _old_quota(ws, days=3.0, gpu_left=3.0)
    G.log_run(ws, {"kernel": "me/earlier", "version": 1, "hours": 3.0, "gpu_hours": 2.5, "pushed_at": _ago(hours=48),
                   "finished_at": _ago(hours=44), "status": "collected"})
    out = _hook(plugin_root, "pre_tool.py", f"kaggle kernels push -p {(base / 'vj-gold58').as_posix()} -t 7200", ws)
    assert out["permissionDecision"] == "ask"
    why = out["permissionDecisionReason"]
    assert "only 0.50h of GPU quota is plannable" in why  # 3h on the cache, less the 2.5h logged since
    assert "quota cached " in why and "3.0 days ago, 1 run(s) logged since then counted, resets 2099-01-03" in why


# ----------------------------------------------------------------------------- #54 public-LB-fitted files and auto-selection
import textwrap  # noqa: E402

from kgkit import evalset as E  # noqa: E402
from kgkit import finals as FN  # noqa: E402


def _utc_in(days):
    return (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=days)).isoformat()


def _finals_ws(root, days=3, **state):
    """The issue's workspace: two public-LB-fitted files hold the best public scores; an honest stack (accepted
    baseline) and a blend of public files are below them."""
    S.CompetitionState(slug="demo", metric="auc", deadline=_utc_in(days), **state).save(root)
    led = Ledger(root)
    stack = led.log("stack", 0.9622)
    led.attach_lb(stack["id"], 0.96185)
    led.decide(stack["id"], "keep")
    blend = led.log("blend", None, tags=["lb-blend"])
    led.attach_lb(blend["id"], 0.96214)
    for name, lb in (("tilt-a", 0.96297), ("tilt-b", 0.96285)):
        led.attach_lb(led.log(name, None, tags=["tilt", "public-lb-fitted"])["id"], lb)
    return led


def _session_context(plugin_root, cwd):
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")], capture_output=True,
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(cwd)}), text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


def test_status_and_the_brief_warn_that_kaggle_would_select_the_fitted_files(tmp_path, monkeypatch, capsys, plugin_root):
    from kgkit import cli

    _finals_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    cli.main(["status"])
    out = capsys.readouterr().out
    warning = next(l for l in out.splitlines() if l.startswith("WARNING: with no finals selected"))
    assert "the 2 best public scores: 0004_tilt-b" not in warning  # best first
    assert warning.index("0003_tilt-a 0.96297 [public-LB fitted]") < warning.index("0004_tilt-b 0.96285 [public-LB fitted]")
    assert "all of them public-LB fitted" in warning and "0002_blend" not in warning.split("Honest candidates")[0]
    assert f"by {_utc_in(3)} 23:59 UTC (3 days left)" in warning
    assert "https://www.kaggle.com/competitions/demo/submissions" in warning
    honest = warning.split("Honest candidates: ")[1]
    assert "0001_stack (accepted baseline, best CV; CV 0.96220, LB 0.96185)" in honest
    assert "0002_blend (best public score neither fitted nor public-tuned; LB-only, LB 0.96214)" in honest
    assert "Then run `kgkit final`" in warning and "final_picks=<id>,<id>" not in warning
    assert ("best public LB: 0.96214 (0002_blend, CV LB-only); display only, public-LB fitted (never a final): "
            "0.96297 (0003_tilt-a)") in out  # #85: the honest score leads
    assert "| 0.96297 (fitted) |" in out
    ctx = _session_context(plugin_root, tmp_path)
    assert warning in ctx.splitlines()
    assert ("best public LB 0.96214 (0002_blend) (display only, public-LB fitted (never a final): 0.96297 "
            "(0003_tilt-a))") in ctx


def test_auto_selection_follows_the_picks_the_direction_and_ties():
    def rec(i, lb, *tags):
        return {"id": f"{i:04d}_r", "name": "r", "cv": None, "lb_public": lb, "tags": list(tags)}

    recs = [rec(1, 0.90), rec(2, 0.80, "public-lb-fitted"), rec(3, 0.70), rec(4, 0.60), rec(5, 0.99, "x")]
    recs[4]["recheck"] = "7"  # a re-drawn split is not a submission
    sel = FN.selection(S.CompetitionState(slug="d", metric="auc", final_submissions=3), recs)
    assert [(e["id"][:4], e["fitted"]) for e in sel["auto"]] == [("0001", False), ("0002", True), ("0003", False)]
    low = FN.selection(S.CompetitionState(slug="d", metric="rmse", greater_is_better=False, final_submissions=2), recs)
    assert [e["id"][:4] for e in low["auto"]] == ["0004", "0003"] and not low["fitted_auto"]
    tied = FN.selection(S.CompetitionState(slug="d", metric="auc", final_submissions=2),
                        [rec(1, 0.9), rec(2, 0.8, "public-lb-fitted"), rec(3, 0.8), rec(4, 0.7)])
    assert [e["id"][:4] for e in tied["auto"]] == ["0001", "0002", "0003"]  # a tie at the cut: any of them may be taken
    assert [e["id"][:4] for e in tied["fitted_auto"]] == ["0002"]


def test_a_fitted_file_is_never_an_honest_score_or_a_baseline(ws, monkeypatch, capsys):
    from kgkit import cli

    led = Ledger(ws)
    base = led.log("stack", 0.9620)
    led.attach_lb(base["id"], 0.9615)
    for cv, lb in [(0.95, 0.951), (0.955, 0.954), (0.958, 0.957)]:
        led.attach_lb(led.log("m", cv)["id"], lb)
    fit = led.log("tilt", 0.9999, tags=["public-lb-fitted"])  # logged with a borrowed CV
    led.attach_lb(fit["id"], 0.99)
    assert led.best(1)[0]["id"] == base["id"] and led.baseline()["id"] == base["id"]
    assert fit["id"] in [r["id"] for r in led.borrowed_scores()]
    assert led.cv_lb_correlation()["n"] == 4  # the fitted file's inflated LB is not in it
    led.update(fit["id"], decision="keep")  # a decision made before the file was tagged
    assert led.baseline()["id"] == base["id"] and led.baseline(fallback=False) is None
    assert "| 0.99000 (fitted) |" in led.table()
    assert E.own_score({"cv": 0.9, "holdout_path": "h.npy", "tags": []}, True)
    assert not E.own_score({"cv": 0.9, "holdout_path": "h.npy", "tags": ["public-lb-fitted"]}, True)

    monkeypatch.chdir(ws)
    with pytest.raises(ValueError, match="public-lb-fitted"):
        led.decide(fit["id"], "baseline")
    with pytest.raises(SystemExit) as e:
        cli.main(["ledger", "decide", fit["id"], "keep"])
    assert "display only" in str(e.value) and "ledger tag" in str(e.value)
    cli.main(["ledger", "decide", fit["id"], "discard", "display only"])
    assert led.get(fit["id"])["decision"] == "discard"
    capsys.readouterr()
    cli.main(["status"])
    assert "left out (public-lb-fitted)" in capsys.readouterr().out

    cli.main(["ledger", "tag", base["id"], "public-lb-fitted", "tilt"])
    out = capsys.readouterr().out
    assert "tags public-lb-fitted, tilt" in out and "display only, never a final pick" in out
    assert led.get(base["id"])["tags"] == ["public-lb-fitted", "tilt"]
    cli.main(["ledger", "tag", base["id"], "public-lb-fitted", "--remove"])
    assert led.get(base["id"])["tags"] == ["tilt"] and led.best(1)[0]["id"] == base["id"]
    cli.main(["ledger", "add", "tilt-2", "lb-only", "--tag", "public-lb-fitted"])
    assert "display only, never a final pick" in capsys.readouterr().out


def test_scores_known_only_from_the_submission_log_count(ws):
    led = Ledger(ws)
    honest = led.log("stack", 0.9622)  # the ledger has no public score for it
    log = S.submissions_log(ws)
    log.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"exp_id": honest["id"], "public_score": 0.95, "status": "scored", "message": "stack"},
            {"exp_id": None, "file": "sub/0001_stack.csv", "message": "again", "public_score": 0.96, "status": "scored"},
            {"exp_id": None, "message": "0002 mystery [public-LB fitted]", "public_score": 0.97, "status": "scored"},
            {"exp_id": None, "message": "broken", "public_score": 0.99, "status": "failed"},
            {"exp_id": None, "message": "unscored", "public_score": None, "status": "submitted"}]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = S.load(ws)
    sel = FN.selection(st, led.records(), S.submission_records(ws))
    assert [(e["id"], e["score"], e["fitted"]) for e in sel["auto"]] == [(None, 0.97, True), (honest["id"], 0.96, False)]
    assert sel["unlinked"] == 1
    text = " ".join(FN.lines(ws, st, led.records()))
    assert "unlinked: 0002 mystery [public-LB fitted] 0.97000 [public-LB fitted]" in text
    assert "1 scored submission(s) in the log are not linked to a ledger record" in text


def test_hand_recorded_picks_do_not_silence_the_warning_until_kaggle_confirms(tmp_path, monkeypatch, capsys):
    from kgkit import cli

    _finals_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    cli.main(["config", "final_picks=0001,0002,gone"])
    out = capsys.readouterr().out
    assert "note: 'gone' is not a ledger record; kept as written" in out
    assert "note: 3 picks, but the competition takes 2" in out
    assert "intended picks only" in out
    assert S.load(tmp_path).final_picks == ["0001_stack", "0002_blend", "gone"]
    cli.main(["config", "final_picks=1,2"])
    capsys.readouterr()
    cli.main(["status"])  # the issue's repro: intended honest picks, nothing selected on Kaggle
    out = capsys.readouterr().out
    warning = next(l for l in out.splitlines() if l.startswith("WARNING: with no finals selected"))
    assert "Intended picks (NOT confirmed on Kaggle): 0001_stack, 0002_blend." in warning
    assert "final picks (recorded)" not in out and S.load(tmp_path).final_picks_confirmed == ""

    cli.main(["config", "final_picks=0001,0003"])
    out = capsys.readouterr().out
    assert "WARNING: 0003_tilt-a is tagged public-lb-fitted" in out
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "WARNING: intended final pick(s) 0003_tilt-a are public-LB fitted" in out

    cli.main(["config", "final_picks="])  # cleared: the plain auto-selection warning
    cli.main(["status"])
    out = capsys.readouterr().out
    assert S.load(tmp_path).final_picks == [] and "WARNING: with no finals selected" in out
    assert "Intended picks" not in out

    # no fitted file among the auto-selected ones: intended picks are a reminder, never "recorded"
    plain = tmp_path / "plain"
    plain.mkdir()
    S.CompetitionState(slug="demo", metric="auc", deadline=_utc_in(10), final_picks=["0001_stack"]).save(plain)
    pled = Ledger(plain)
    pled.attach_lb(pled.log("stack", 0.9622)["id"], 0.96185)
    text = " ".join(FN.lines(plain, S.load(plain), pled.records()))
    assert text.startswith("final picks (intended, NOT confirmed on Kaggle): 0001_stack; select them on the website")
    assert "then run `kgkit final`" in text
    st = S.load(plain)  # in the last days the reminder becomes a warning (#70)
    st.deadline = _utc_in(3)
    text = " ".join(FN.lines(plain, st, pled.records()))
    assert text.startswith("WARNING: no finals confirmed on Kaggle (3 days left).")
    assert text.endswith("Intended picks (NOT confirmed on Kaggle): 0001_stack.")

    with pytest.raises(SystemExit, match="set by `kgkit final`"):
        cli.main(["config", "final_picks_confirmed=2026-10-30"])


def test_a_confirmation_belongs_to_the_exact_list_kaggle_returned(tmp_path, monkeypatch, capsys):
    from kgkit import cli

    _finals_ws(tmp_path, final_submissions=1, final_picks=["0001_stack"], final_picks_confirmed="2026-10-30 09:15 UTC")
    monkeypatch.chdir(tmp_path)
    cli.main(["status"])
    out = capsys.readouterr().out
    assert ("finals selected on Kaggle (checked 2026-10-30 09:15 UTC): 0001_stack; after any change on the website "
            "run `kgkit final` again") in out
    assert "WARNING" not in out

    cli.main(["config", "final_picks=0001"])  # the same list: still confirmed
    assert "intended picks only" not in capsys.readouterr().out
    assert S.load(tmp_path).final_picks_confirmed == "2026-10-30 09:15 UTC"

    cli.main(["config", "final_picks=0002"])  # another list: back to intended, and the warning is back
    assert "intended picks only" in capsys.readouterr().out
    assert S.load(tmp_path).final_picks_confirmed == ""
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "Intended picks (NOT confirmed on Kaggle): 0002_blend." in out and "finals selected on Kaggle" not in out

    # confirmed, but a fitted file or too few picks: a warning even though Kaggle was asked
    st = S.load(tmp_path)
    st.final_picks, st.final_picks_confirmed = ["0003_tilt-a"], "2026-10-30 09:15 UTC"
    st.save(tmp_path)
    cli.main(["status"])
    assert "WARNING: final(s) selected on Kaggle (checked 2026-10-30 09:15 UTC) 0003_tilt-a are public-LB fitted" in (
        capsys.readouterr().out)
    st.final_submissions, st.final_picks = 2, ["0001_stack"]
    st.save(tmp_path)
    cli.main(["status"])
    assert "WARNING: only 1 of 2 finals are selected on Kaggle" in capsys.readouterr().out

    state = tmp_path / ".kaggle-gm" / "competition.json"  # a malformed stamp must not break the brief
    state.write_text(json.dumps({**json.loads(state.read_text()), "final_picks_confirmed": 5}))
    cli.main(["status"])
    assert "Intended picks (NOT confirmed on Kaggle): 0001_stack." in capsys.readouterr().out


def test_nothing_is_printed_after_the_deadline_or_early_without_a_fitted_file(tmp_path, monkeypatch, capsys):
    from kgkit import cli

    monkeypatch.chdir(tmp_path)
    _finals_ws(tmp_path, days=-1)
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "WARNING" not in out and "best public LB: 0.96214 (0002_blend, CV LB-only); display only" in out

    plain = tmp_path / "plain"
    plain.mkdir()
    S.CompetitionState(slug="demo", metric="auc", deadline=_utc_in(S.FINAL_DAYS + 1)).save(plain)
    led = Ledger(plain)
    led.attach_lb(led.log("stack", 0.9622)["id"], 0.96185)
    led.attach_lb(led.log("blend", None, tags=["lb-blend"])["id"], 0.96214)
    monkeypatch.chdir(plain)
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "WARNING" not in out and "final picks (recorded)" not in out and "fitted" not in out
    assert FN.lines(plain, S.load(plain), led.records()) == []

    S.CompetitionState(slug="demo", metric="auc").save(plain)  # no deadline: still warns, and says how to set it
    led.attach_lb(led.log("tilt", None, tags=["public-lb-fitted"])["id"], 0.97)
    text = " ".join(FN.lines(plain, S.load(plain), led.records()))
    assert "WARNING" in text and "kgkit config deadline=YYYY-MM-DD" in text


def test_the_brief_survives_malformed_records_and_state(tmp_path, plugin_root):
    _finals_ws(tmp_path)
    ledger = tmp_path / ".kaggle-gm" / "ledger.jsonl"
    ledger.write_text(ledger.read_text() + "{not json\n" + json.dumps({"id": "0009_x", "lb_public": "0.9", "cv": "n/a",
                                                                          "tags": "public-lb-fitted"}) + "\n")
    S.submissions_log(tmp_path).write_text("garbage\n" + json.dumps({"public_score": "high", "exp_id": [1]}) + "\n")
    ctx = _session_context(plugin_root, tmp_path)
    assert "Competition workspace: **demo**" in ctx and "WARNING: with no finals selected" in ctx
    state = tmp_path / ".kaggle-gm" / "competition.json"
    state.write_text(json.dumps({**json.loads(state.read_text()), "final_picks": 5}))  # not a list
    ctx = _session_context(plugin_root, tmp_path)
    assert "Competition workspace: **demo**" in ctx and "Ledger: " in ctx


def _fake_submissions_sdk(root):
    """Just enough of kaggle and kagglesdk for kgkit.kaggle_submissions: three scored submissions over two pages,
    those whose refs are in FAKE_SELECTED selected, an authenticate() that is chatty and fails with FAKE_NO_AUTH."""
    files = {
        "kaggle/__init__.py": "",
        "kaggle/api/__init__.py": "",
        "kaggle/api/kaggle_api_extended.py": textwrap.dedent("""\
            import datetime, os
            from types import SimpleNamespace as N
            ROWS = [(1, '0001_stack.csv', 'honest stack', '0.96185'),
                    (2, 'sub.csv', '0003 [public-LB fitted] tilt', '0.96297'),
                    (3, '0004_tilt-b.csv', 'second tilt', '0.96285')]
            class Client:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                @property
                def competitions(self): return N(competition_api_client=self)
                def list_submissions(self, r):
                    assert r.competition_name == 'demo'
                    rows = [N(ref=ref, date=datetime.datetime(2026, 10, 27, 7, ref), description=d, file_name=f,
                              public_score=s, status=N(name='COMPLETE')) for ref, f, d, s in ROWS]
                    if r.group == 2:
                        chosen = {int(x) for x in os.environ.get('FAKE_SELECTED', '').split(',') if x}
                        return N(submissions=[x for x in rows if x.ref in chosen], next_page_token='')
                    if r.page_token == '':
                        return N(submissions=rows[:2], next_page_token='p2')
                    assert r.page_token == 'p2'
                    return N(submissions=rows[2:], next_page_token='')
            class KaggleApi:
                def authenticate(self):
                    if os.environ.get('FAKE_NO_AUTH'): raise SystemExit(1)
                    print('Warning: outdated API version')
                def build_kaggle_client(self): return Client()
            """),
        "kagglesdk/__init__.py": "",
        "kagglesdk/competitions/__init__.py": "",
        "kagglesdk/competitions/types/__init__.py": "",
        "kagglesdk/competitions/types/competition_api_service.py": "class ApiListSubmissionsRequest:\n    page_token = ''\n",
        "kagglesdk/competitions/types/competition_enums.py": (
            "class SubmissionGroup:\n    SUBMISSION_GROUP_ALL = 0\n    SUBMISSION_GROUP_SUCCESSFUL = 1\n"
            "    SUBMISSION_GROUP_SELECTED = 2\nclass SubmissionSortBy:\n    SUBMISSION_SORT_BY_DATE = 0\n"),
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


@pytest.fixture
def kaggle_sdk(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("sdk")
    _fake_submissions_sdk(root)
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.setenv("VERBOSE", "1")
    monkeypatch.setattr(G, "kaggle_python", lambda: sys.executable)
    return root


def test_final_lists_what_kaggle_would_auto_select(tmp_path, monkeypatch, capsys, kaggle_sdk):
    from kgkit import cli

    _finals_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    data, err = FN.live("demo")
    assert err is None and data["selected"] == [] and [r["ref"] for r in data["scored"]] == [1, 2, 3]  # two pages
    assert data["scored"][1]["public_score"] == 0.96297 and data["scored"][1]["description"].startswith("0003 ")
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "Kaggle lists 3 scored submission(s) for demo; 0 selected as finals." in out
    assert "Nothing is selected. If it stays so, Kaggle takes the 2 best public score(s):" in out
    top = [l for l in out.splitlines() if l.startswith("  0.96")]
    assert [l.split()[1] for l in top] == ["0003_tilt-a", "0004_tilt-b"]  # linked by bare number, and by file name
    assert all(l.endswith("[public-LB fitted]") for l in top)
    assert "WARNING: that includes public-LB fitted file(s)" in out and f"before {_utc_in(3)} 23:59 UTC" in out
    assert "https://www.kaggle.com/competitions/demo/submissions" in out and "Mark 2 submissions" in out
    assert "(= " in out and " local, UTC" in out  # the deadline in this machine's time zone too
    assert S.load(tmp_path).final_picks == []  # nothing selected: nothing to record


def test_final_records_the_selection_and_flags_a_fitted_pick(tmp_path, monkeypatch, capsys, kaggle_sdk):
    from kgkit import cli

    _finals_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_SELECTED", "1,2")
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "3 scored submission(s) for demo; 2 selected as finals." in out and "Selected as finals (2 of 2):" in out
    assert "WARNING: a selected final is public-LB fitted" in out
    assert "recorded final_picks = 0001_stack, 0003_tilt-a (confirmed on Kaggle)" in out
    st = S.load(tmp_path)
    assert st.final_picks == ["0001_stack", "0003_tilt-a"] and st.final_picks_confirmed.endswith(" UTC")
    cli.main(["status"])
    assert "WARNING: final(s) selected on Kaggle (checked " in capsys.readouterr().out
    monkeypatch.setenv("FAKE_SELECTED", "1")
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "Selected as finals (1 of 2):" in out and "Only 1 of 2 are selected" in out
    assert S.load(tmp_path).final_picks == ["0001_stack"]
    cli.main(["status"])
    assert "WARNING: only 1 of 2 finals are selected on Kaggle" in capsys.readouterr().out


def test_final_replaces_intended_picks_and_clears_a_stale_confirmation(tmp_path, monkeypatch, capsys, kaggle_sdk):
    from kgkit import cli

    _finals_ws(tmp_path, final_submissions=1)
    monkeypatch.chdir(tmp_path)
    cli.main(["config", "final_picks=0002"])  # intends the blend; the website has the stack selected
    capsys.readouterr()
    monkeypatch.setenv("FAKE_SELECTED", "1")
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "replaced the intended picks 0002_blend with Kaggle's selection" in out
    cli.main(["status"])
    out = capsys.readouterr().out
    assert "finals selected on Kaggle (checked " in out and "0001_stack" in out and "WARNING" not in out

    monkeypatch.setenv("FAKE_SELECTED", "")  # deselected on the website since: nothing is confirmed any more
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "intended picks 0001_stack are not selected on Kaggle yet" in out
    assert S.load(tmp_path).final_picks == ["0001_stack"] and S.load(tmp_path).final_picks_confirmed == ""
    cli.main(["status"])
    assert "Intended picks (NOT confirmed on Kaggle): 0001_stack." in capsys.readouterr().out


def test_final_says_why_kaggle_could_not_be_asked(tmp_path, monkeypatch, capsys, kaggle_sdk):
    from kgkit import cli

    _finals_ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAKE_NO_AUTH", "1")
    data, err = FN.live("demo")
    assert data is None and "not authenticated with the Kaggle API" in err
    cli.main(["final"])
    out = capsys.readouterr().out
    assert "Could not ask Kaggle which submissions are selected (not authenticated" in out
    assert "WARNING: with no finals selected, Kaggle takes the 2 best public scores: 0003_tilt-a" in out  # the ledger's view
    nosdk = tmp_path / "nosdk"
    (nosdk / "kaggle").mkdir(parents=True)
    (nosdk / "kaggle" / "__init__.py").write_text("raise ImportError('no kaggle here')\n")
    monkeypatch.setenv("PYTHONPATH", str(nosdk))
    data, err = FN.live("demo")
    assert data is None and "no Kaggle SDK" in err

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    monkeypatch.setattr(FN.subprocess, "run", timeout)
    assert FN.live("demo") == (None, "the request to Kaggle timed out")


@pytest.mark.parametrize("child", ["kaggle_submissions.py", "kaggle_outputs.py"])
def test_sdk_children_import_only_the_standard_library_at_import_time(plugin_root, child):
    """They run under the Kaggle CLI's interpreter, which may have nothing else installed."""
    tree = ast.parse((plugin_root / "kgkit" / child).read_text(encoding="utf-8"))
    mods = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods


# ----------------------------------------------------------------------------- #55 the --hours cap is a hard kill
def _kaggle_log(*lines):
    """A session log as `kaggle kernels logs` prints it: a JSON array, one entry per line, `time` in seconds."""
    return "[" + "\n,".join(json.dumps({"stream_name": "stdout", "time": t, "data": d}) for t, d in lines) + "\n]"


CAP_LOG = _kaggle_log((1.5, "start\n"), (12903.5, "[ 214.9 min] test: 102656/299844 rows  ETA 33.9 min\n"),
                      (14229.4, "[ 237.0 min] test: 230656/299844 rows  ETA 11.9 min\n"))  # the issue's run


def _cap_run(ws, ran_h, hours=4.0, **extra):
    """me/k as `wait` finds it: running for ``ran_h`` hours of a cap of ``hours``."""
    t = G._iso(G._now() - dt.timedelta(hours=ran_h))
    G.log_run(ws, {"kernel": "me/k", "version": 3, "hours": hours, "accelerator": "NvidiaTeslaT4", "resource": "GPU",
                   "pushed_at": t, "started_at": t, "status": "running", **extra})


def _ends_as(monkeypatch, status, log=CAP_LOG, files=("llr_train.npy",), more=False, why=None, extra_routes=()):
    """Kaggle reports me/k running, then ``status`` (CANCEL_ACKNOWLEDGED...) after the first sleep; its session has
    ``files`` and ``log`` (`session_output`)."""
    state = {"status": "RUNNING"}
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([
        (["kernels", "status"], lambda a: _cp(f'me/k has status "KernelWorkerStatus.{state["status"]}"')),
        *extra_routes]))
    monkeypatch.setattr(G, "session_output", lambda kernel: (list(files) if files is not None else None, more, log, why))
    monkeypatch.setattr(G, "time", SimpleNamespace(time=G.time.time, sleep=lambda s: state.update(status=status)))


def test_log_entries_read_kaggles_log_and_a_cut_off_one():
    entries = G.log_entries(CAP_LOG)
    assert [e["time"] for e in entries] == [1.5, 12903.5, 14229.4]
    assert G.log_tail(entries, 1) == ["[ 237.0 min] test: 230656/299844 rows  ETA 11.9 min"]
    cut = CAP_LOG[:CAP_LOG.rindex("\n,")] + '\n,{"stream_name": "stdout", "ti'  # cut off in the middle of an entry
    assert [e["time"] for e in G.log_entries(cut)] == [1.5, 12903.5]
    assert G.log_entries("Traceback (most recent call last):\n  File x\n") == [] and G.log_entries("") == []
    assert G.log_entries("[1, 2]") == []  # a JSON array, but not a log


def test_wait_says_the_hours_cap_stopped_the_run_and_lists_what_it_saved(ws, monkeypatch, capsys):
    """The issue's run: a 4 h cap killed it 171 s before the end of the log; `wait` said only 'cancelled'."""
    _cap_run(ws, 3.99)
    _ends_as(monkeypatch, "CANCEL_ACKNOWLEDGED")
    assert G.wait(ws, "me/k") == "cancelled"
    out = capsys.readouterr().out
    assert "me/k: stopped by its --hours cap (4h): it ran at least 3.99h" in out and "hard kill" in out
    assert "files it saved before the stop, still downloadable: llr_train.npy" in out
    assert "`kaggle kernels output me/k -p <dir>`" in out and "save the model" in out
    assert "test: 230656/299844 rows" in out and '"stream_name"' not in out  # the log's text, not its JSON
    run = G.runs(ws)[-1]
    assert run["status"] == "cancelled" and run["stopped_by"] == "cap"
    assert "| cancelled (cap) |" in G.run_table(ws)


def test_wait_bounds_a_silent_log_by_how_long_it_watched_the_run(ws, monkeypatch, capsys):
    """A script that prints rarely leaves a log that ends hours before the kill: `wait` saw it running until then."""
    _cap_run(ws, 3.99)
    _ends_as(monkeypatch, "CANCEL_ACKNOWLEDGED", log=_kaggle_log((1.5, "start\n"), (3600.0, "epoch 1\n")))
    G.wait(ws, "me/k")
    assert "stopped by its --hours cap (4h): it ran at least 3.99h" in capsys.readouterr().out
    assert G.runs(ws)[-1]["stopped_by"] == "cap"


def test_wait_does_not_blame_the_cap_for_a_run_that_stopped_early(ws, monkeypatch, capsys):
    _cap_run(ws, 1.2)
    _ends_as(monkeypatch, "CANCEL_ACKNOWLEDGED", log=_kaggle_log((1.5, "start\n"), (4300.0, "epoch 3\n")))
    G.wait(ws, "me/k")
    out = capsys.readouterr().out
    assert "ran at least 1.20h of its 4h cap; the cap does not look like the cause" in out and "stopped by" not in out
    assert "llr_train.npy" in out  # the files a stopped run saved are listed whatever stopped it
    assert "stopped_by" not in G.runs(ws)[-1]


def test_wait_lists_the_files_of_a_failed_run_without_calling_it_capped(ws, monkeypatch, capsys):
    _cap_run(ws, 3.99)
    _ends_as(monkeypatch, "ERROR", files=("part.npy",))
    assert G.wait(ws, "me/k") == "error"
    out = capsys.readouterr().out
    assert "stopped by" not in out and "part.npy" in out and "stopped_by" not in G.runs(ws)[-1]


def test_wait_says_when_the_files_could_not_be_listed_and_reads_the_log_the_old_way(ws, monkeypatch, capsys):
    _cap_run(ws, 3.99)
    _ends_as(monkeypatch, "CANCEL_ACKNOWLEDGED", log="", files=None, why="not authenticated with the Kaggle API",
             extra_routes=[(["kernels", "logs"], _cp(CAP_LOG))])
    G.wait(ws, "me/k")
    out = capsys.readouterr().out
    assert "could not list the files it saved (not authenticated with the Kaggle API)" in out
    assert "test: 230656/299844 rows" in out and "stopped by its --hours cap (4h)" in out


def test_wait_names_the_resume_for_a_built_kernel_and_says_when_nothing_was_saved(ws, monkeypatch, capsys):
    _cap_run(ws, 3.99, cmd="python src/train.py --folds {fold}", name="x", jobs=["x"])
    _ends_as(monkeypatch, "CANCEL_ACKNOWLEDGED", files=())
    G.wait(ws, "me/k")
    out = capsys.readouterr().out
    assert "it saved no files to /kaggle/working before the stop" in out
    assert "`gpu build ... --resume-from me/k`" in out and "save the model" not in out


def test_stop_lines_cut_a_long_file_list_and_name_a_raw_push_cap_by_its_flag():
    run = {"hours": 2.0, "via": "kaggle-cli"}
    lines = G.stop_lines("me/k", run, "cancelled", 7100.0, [f"f{i}.npy" for i in range(10)], True, None)
    assert "stopped by its -t cap (2h)" in lines[0]
    assert "f7.npy and 2 more (list cut off)" in lines[1] and "f8.npy" not in lines[1]
    assert G.stopped_by_cap({"hours": 2.0}, "cancelled", 6599.0) is False  # more than 600 s short of the cap
    assert G.stopped_by_cap({"hours": 2.0}, "cancelled", 6600.0) is True
    assert G.stopped_by_cap({"hours": 0.5}, "cancelled", 1619.0) is False  # a short cap: 10% of it is the slack
    assert G.stopped_by_cap({"hours": 0.5}, "cancelled", 1620.0) is True
    assert G.stopped_by_cap({}, "cancelled", 9e9) is False  # no cap on record
    assert G.stopped_by_cap({"hours": 2.0}, "error", 7200.0) is False


def test_gpu_status_reports_a_run_that_ended_since_the_log_last_saw_it_once(ws, monkeypatch, capsys):
    from kgkit import cli

    _cap_run(ws, 3.99)
    _ends_as(monkeypatch, "CANCEL_ACKNOWLEDGED")
    monkeypatch.setattr(G, "time", SimpleNamespace(time=G.time.time, sleep=lambda s: None))
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([(["kernels", "status"],
                                                      _cp('me/k has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"'))]))
    monkeypatch.chdir(ws)
    cli.main(["gpu", "status"])
    out = capsys.readouterr().out
    assert "me/k: cancelled" in out and "stopped by its --hours cap (4h)" in out and "llr_train.npy" in out
    assert "test: 230656/299844 rows" not in out  # the log's tail is for `wait`
    cli.main(["gpu", "status"])
    assert "no active remote runs" in capsys.readouterr().out  # said once, when it turned cancelled


def test_push_says_the_cap_is_a_hard_stop(ws, monkeypatch, capsys):
    k = _notebook_kernel(ws)
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle(_push_routes()))
    G.push(ws, k, hours=0.75)
    out = capsys.readouterr().out
    assert "note: the cap of 0.75h is a hard stop, not only a quota reservation" in out
    assert "wherever the script is (status 'cancelled')" in out and "1.3-1.5x the measured runtime" in out
    assert "no deadline of its own" in out and "the session limit is 12h" in out
    built = G.cap_note(2.0, "GPU", True)
    assert "The runner stops its jobs a few minutes before the cap" in built and "no deadline" not in built
    assert "the session limit is 9h" in G.cap_note(2.0, "TPU", False)


@pytest.mark.parametrize("hours, warns", [(0.75, True), (0.5, True), (1.5, False)])
def test_push_warns_when_the_last_run_was_stopped_by_the_same_cap(ws, monkeypatch, capsys, hours, warns):
    k = _notebook_kernel(ws)
    G.log_run(ws, {"kernel": "me/r6-gold58", "version": 6, "hours": 0.75, "accelerator": "NvidiaTeslaT4",
                   "pushed_at": G._iso(G._now() - dt.timedelta(hours=3)), "status": "cancelled", "stopped_by": "cap"})
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle(_push_routes()))
    G.push(ws, k, hours=hours)
    out = capsys.readouterr().out
    assert ("the last run of me/r6-gold58 (v6) was stopped by its 0.75h cap and this push caps at "
            f"{hours:g}h") in out if warns else "was stopped by its" not in out


def test_the_hook_says_a_raw_push_cap_is_a_hard_stop(plugin_root, ws):
    _notebook_kernel(ws)
    pushed = "Kernel version 3 successfully pushed.  Please check progress at https://www.kaggle.com/code/me/r6-gold58\n"
    ctx = _hook(plugin_root, "post_tool.py", "kaggle kernels push -p kernels/r6-gold58 -t 3600", ws,
                stdout=pushed)["additionalContext"]
    assert "(cap 1.0h of weekly quota, a hard stop: Kaggle kills the session at it and keeps only the files" in ctx
    G.release(ws, "me/r6-gold58")
    ctx = _hook(plugin_root, "post_tool.py", "kaggle kernels push -p kernels/r6-gold58",
                ws, stdout=pushed.replace("version 3", "version 4"))["additionalContext"]
    assert "no -t, so the full session limit is reserved" in ctx and "a hard stop" not in ctx


# the child: Kaggle's list_kernel_session_output, behind a fake kaggle / kagglesdk
def _fake_outputs_sdk(root):
    """Just enough of kaggle and kagglesdk for kgkit.kaggle_outputs: me/k's session has three files over two pages
    and a log; FAKE_ENDLESS makes every page one file with a next page; an authenticate() that is chatty and fails
    with FAKE_NO_AUTH."""
    files = {
        "kaggle/__init__.py": "",
        "kaggle/api/__init__.py": "",
        "kaggle/api/kaggle_api_extended.py": textwrap.dedent("""\
            import os
            from types import SimpleNamespace as N
            class Client:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                @property
                def kernels(self): return N(kernels_api_client=self)
                def list_kernel_session_output(self, r):
                    assert (r.user_name, r.kernel_slug, r.page_size) == ('me', 'k', 200)
                    if os.environ.get('FAKE_ENDLESS'):
                        n = len(r.page_token)
                        return N(files=[N(file_name=f'f{n}.bin')], log='L\\n', next_page_token=r.page_token + 'x')
                    if r.page_token == '':
                        return N(files=[N(file_name='a.npy'), N(file_name='b.npy')], log='LOG\\n', next_page_token='p2')
                    assert r.page_token == 'p2'
                    return N(files=[N(file_name='c.npy')], log='not read again', next_page_token='')
            class KaggleApi:
                def authenticate(self):
                    if os.environ.get('FAKE_NO_AUTH'): raise SystemExit(1)
                    print('Warning: outdated API version')
                def build_kaggle_client(self): return Client()
            """),
        "kagglesdk/__init__.py": "",
        "kagglesdk/kernels/__init__.py": "",
        "kagglesdk/kernels/types/__init__.py": "",
        "kagglesdk/kernels/types/kernels_api_service.py": "class ApiListKernelSessionOutputRequest:\n    page_token = ''\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


@pytest.fixture
def outputs_sdk(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("outputs_sdk")
    _fake_outputs_sdk(root)
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.setenv("VERBOSE", "1")
    monkeypatch.setattr(G, "kaggle_python", lambda: sys.executable)
    return root


def test_session_output_lists_every_page_and_takes_the_log_from_the_first(outputs_sdk):
    assert G.session_output("me/k") == (["a.npy", "b.npy", "c.npy"], False, "LOG\n", None)


def test_session_output_says_when_there_are_more_files_than_it_listed(outputs_sdk, monkeypatch):
    monkeypatch.setenv("FAKE_ENDLESS", "1")
    files, more, log, why = G.session_output("me/k")
    assert files == [f"f{i}.bin" for i in range(5)] and more is True and why is None


def test_session_output_says_why_kaggle_could_not_be_asked(outputs_sdk, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_NO_AUTH", "1")
    files, more, log, why = G.session_output("me/k")
    assert files is None and log == "" and "not authenticated with the Kaggle API" in why
    nosdk = tmp_path / "nosdk"
    (nosdk / "kaggle").mkdir(parents=True)
    (nosdk / "kaggle" / "__init__.py").write_text("raise ImportError('no kaggle here')\n")
    monkeypatch.setenv("PYTHONPATH", str(nosdk))
    assert "no Kaggle SDK" in G.session_output("me/k")[3]

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    monkeypatch.setattr(G.subprocess, "run", timeout)
    assert G.session_output("me/k") == (None, False, "", "the request to Kaggle timed out")


def test_outputs_child_leaves_the_log_out_when_asked(outputs_sdk, plugin_root):
    """#104: the kaggle-monitor pane asks for a session's files alone (`"log": false`), every few minutes while
    Kaggle's status lags; one page of them, and whether more follow."""
    r = subprocess.run([sys.executable, "-m", "kgkit.kaggle_outputs"], cwd=str(plugin_root), capture_output=True,
                       text=True, timeout=60, input=json.dumps({"kernel": "me/k", "max_pages": 1, "log": False}))
    assert json.loads(r.stdout.strip().splitlines()[-1]) == {"files": ["a.npy", "b.npy"], "more": True, "log": "",
                                                               "error": None}, r.stderr


# ----------------------------------------------------------------------------- #56 collect of a kernel gpu build did not make
def _kernel_output(files=None, log=None, status="COMPLETE"):
    """Kaggle's side of `gpu collect me/k`: the status of its last session, and `kernels output` writing ``files``
    ({name: text}) and the session log (k.log, as the CLI names it) into -p; --file-pattern picks the files."""
    files = {"llr_train.npy": "a", "llr_test.npy": "b", "model.pt": "w"} if files is None else files

    def output(args):
        dest = Path(args[args.index("-p") + 1])
        pat = re.compile(args[args.index("--file-pattern") + 1]) if "--file-pattern" in args else None
        for name, text in files.items():
            if pat is None or pat.search(name):
                (dest / name).parent.mkdir(parents=True, exist_ok=True)
                (dest / name).write_text(text)
        if log is not None:
            (dest / "k.log").write_text(log)
        return _cp("")
    return FakeKaggle([(["kernels", "status"], lambda a: _cp(f'me/k has status "KernelWorkerStatus.{status}"')),
                       (["kernels", "output"], output)])


def _hand_run(ws, ran_h=3.9, ended=None, **extra):
    """The issue's run of me/k, a kernel folder written by hand: pushed with --hours 4, running for ``ran_h`` hours as
    far as the log knows (``ended``: the log has seen it end by then)."""
    t = G._now() - dt.timedelta(hours=ran_h + (ended or 0) + 0.05)
    start = t + dt.timedelta(minutes=3)
    rec = {"kernel": "me/k", "version": 3, "name": "k", "jobs": ["notebook"], "hours": 4.0, "resource": "GPU",
           "accelerator": "NvidiaTeslaT4", "pushed_at": G._iso(t), "started_at": G._iso(start), "status": "running"}
    if ended is not None:
        rec.update(status="complete", finished_at=G._iso(start + dt.timedelta(hours=ran_h)))
    G.log_run(ws, {**rec, **extra})


def test_collect_of_a_hand_written_kernel_takes_its_outcome_from_kaggle_and_keeps_the_files(ws, monkeypatch, capsys):
    """The issue's run: complete on Kaggle, no kg_run.json (only `gpu build` kernels have one), 0 hours accounted."""
    _hand_run(ws)
    fake = _kernel_output(log=_kaggle_log((1.5, "start\n"), (14000.0, "done\n")))
    monkeypatch.setattr(G, "run_kaggle", fake)
    res = G.collect(ws, "me/k")
    out = capsys.readouterr().out
    dest = ws / "data" / "ext" / "kout-k"
    assert sorted(p.name for p in dest.iterdir()) == ["k.log", "llr_test.npy", "llr_train.npy"]  # weights stay out
    assert not (ws / ".kaggle-gm" / "remote" / "k").exists()
    assert res["status"] == "complete" and res["dir"] == "data/ext/kout-k" and res["report"] is None
    assert "runner did not finish" not in out and "collected me/k v3: complete" in out
    assert "GPU-hours (session wall time)" in out
    assert "2 file(s) in data/ext/kout-k/: llr_test.npy, llr_train.npy (+ k.log, the session log)" in out
    assert "weights (.pt" in out and "nothing went into the ledger" in out
    assert "`kgkit ledger import <name> data/ext/kout-k/<oof>.npy" in out and "ledger add" in out
    run = G.runs(ws)[-1]
    assert run["status"] == "complete" and run["gpu_hours"] == pytest.approx(3.9, abs=0.01)
    assert run["outputs"] == "data/ext/kout-k" and run["collected_at"] and "stopped_by" not in run
    table = G.run_table(ws)
    assert "| complete |" in table and "files in data/ext/kout-k" in table and "total GPU-hours accounted: 3.90" in table
    assert any(c[:2] == ["kernels", "output"] and "--file-pattern" in c for c in fake.calls)


def test_collect_with_weights_downloads_them(ws, monkeypatch, capsys):
    _hand_run(ws)
    monkeypatch.setattr(G, "run_kaggle", _kernel_output())
    G.collect(ws, "me/k", weights=True)
    assert (ws / "data" / "ext" / "kout-k" / "model.pt").is_file() and "not downloaded" not in capsys.readouterr().out


def test_an_error_entry_older_kgkit_left_is_charged_and_collect_corrects_it(ws, monkeypatch, capsys):
    """`status: error` with started_at / finished_at and an empty used-hours column, as the issue's gpu log showed."""
    _hand_run(ws, ended=0.0, status="error", collected_at=_ago(hours=0.5))
    assert "total GPU-hours accounted: 3.90" in G.run_table(ws) and "| error |" in G.run_table(ws)
    folder = ws / "elsewhere"
    folder.mkdir()
    (folder / "llr_train.npy").write_text("a")
    monkeypatch.setattr(G, "run_kaggle", _kernel_output())
    G.collect(ws, "me/k", from_dir=folder)
    assert (folder / "llr_train.npy").is_file() and not (ws / "data").exists()  # a folder given is not moved
    runs = G.runs(ws)
    assert len(runs) == 1 and runs[0]["status"] == "complete" and runs[0]["gpu_hours"] == pytest.approx(3.9, abs=0.001)
    assert runs[0]["outputs"] == folder.as_posix()
    assert "1 file(s) in " + folder.as_posix() in capsys.readouterr().out


@pytest.mark.parametrize("kaggle, ran_h, hours, stopped", [("COMPLETE", 2.0, 2.0, False),
                                                           ("CANCEL_ACKNOWLEDGED", 3.99, 3.99, True),
                                                           ("ERROR", 1.0, 1.0, False)])
def test_wait_accounts_the_session_hours_of_every_run_that_ends(ws, monkeypatch, kaggle, ran_h, hours, stopped):
    """A cap-cancelled sibling, a finished run, a failed one: each leaves its session time in the run log."""
    _cap_run(ws, ran_h)
    _ends_as(monkeypatch, kaggle, log=_kaggle_log((1.5, "start\n"), (60.0, "x\n")))
    G.wait(ws, "me/k")
    run = G.runs(ws)[-1]
    assert run["gpu_hours"] == pytest.approx(hours, abs=0.01) and ("stopped_by" in run) is stopped
    assert f"{hours:.2f}" in G.run_table(ws).splitlines()[2]


def test_the_session_log_raises_the_hours_of_a_run_first_seen_running_late(ws, monkeypatch):
    _cap_run(ws, 0.5)  # `wait` first saw it running half an hour ago; its log runs to 3.95 h
    _ends_as(monkeypatch, "CANCEL_ACKNOWLEDGED")
    G.wait(ws, "me/k")
    assert G.runs(ws)[-1]["gpu_hours"] == pytest.approx(14229.4 / 3600, abs=0.001)


def test_a_run_seen_ended_long_after_charges_at_most_its_cap_and_a_queued_tpu_run_nothing(ws):
    G.log_run(ws, {"kernel": "me/g", "version": 1, "hours": 4.0, "accelerator": "NvidiaTeslaT4", "resource": "GPU",
                   "pushed_at": _ago(days=3), "status": "pushed"})
    G.log_run(ws, {"kernel": "me/t", "version": 1, "hours": 9.0, "accelerator": "TpuV5E8", "resource": "TPU",
                   "pushed_at": _ago(days=3), "status": "queued"})
    G.note_status(ws, "me/g", "complete")
    G.note_status(ws, "me/t", "cancelled")
    g, t = G.runs(ws)
    assert g["gpu_hours"] == 4.0 and "tpu_hours" not in t and G.used_hours(t) is None
    assert "total TPU-hours" not in G.run_table(ws)


def test_session_hours_run_from_the_start_to_the_end_the_log_saw_and_never_past_the_cap():
    base = {"hours": 4.0, "resource": "GPU", "started_at": "2026-10-01T00:00:00Z", "finished_at": "2026-10-01T01:30:00Z"}
    assert G.session_hours(base) == 1.5
    assert G.session_hours(base, 3 * 3600) == 3.0 and G.session_hours(base, 2e5) == 4.0  # the log is a lower bound
    assert G.session_hours({**base, "started_at": None, "pushed_at": "2026-10-01T01:00:00Z"}) == 0.5
    assert G.session_hours({"resource": "TPU", "pushed_at": "2026-10-01T00:00:00Z", "hours": 9.0,
                            "finished_at": "2026-10-02T00:00:00Z"}) is None  # a TPU job may have sat in the queue
    assert G.session_hours({"resource": "TPU", "hours": 9.0}, 7200.0) == 2.0
    assert G.used_hours({**base, "status": "complete"}) == 1.5 and G.used_hours({**base, "status": "running"}) is None
    assert G.used_hours({**base, "status": "superseded"}) is None
    assert G.used_hours({**base, "status": "error", "gpu_hours": 0.25}) == 0.25


def test_a_run_noted_ended_counts_against_a_cached_quota_as_it_did_before(ws):
    _quota(ws, gpu_left=18.0, fetched=_ago(hours=5))
    _hand_run(ws, ran_h=4.4)
    G.note_status(ws, "me/k", "complete")
    (run, h), = G.unseen_spend(ws, G.cached_quota(ws))
    assert run["gpu_hours"] == pytest.approx(4.0, abs=0.001) and h == pytest.approx(4.0, abs=0.01)


def test_collect_of_a_gpu_build_kernel_without_a_report_is_an_error_with_the_log_as_text(ws, monkeypatch):
    _hand_run(ws, ran_h=3.0, cmd="python src/train.py --folds {fold}", name="x", jobs=["x"])
    fake = _kernel_output(log=_kaggle_log((1.5, "start\n"), (9000.0, "fold 0 epoch 3\n")), status="COMPLETE")
    monkeypatch.setattr(G, "run_kaggle", fake)
    with pytest.raises(SystemExit) as e:
        G.collect(ws, "me/k")
    msg = str(e.value)
    assert "Kaggle reports complete, and its output has no kg_run.json: the runner did not finish" in msg
    assert "fold 0 epoch 3" in msg and '"stream_name"' not in msg and "--resume-from me/k" in msg
    run = G.runs(ws)[-1]
    assert run["status"] == "error" and run["gpu_hours"] == pytest.approx(3.0, abs=0.01)
    assert (ws / ".kaggle-gm" / "remote" / "k" / "llr_train.npy").is_file() and not (ws / "data").exists()


def test_collect_refuses_a_kernel_that_is_still_running_before_downloading_anything(ws, monkeypatch):
    _cap_run(ws, 1.0)
    fake = _kernel_output(status="RUNNING")
    monkeypatch.setattr(G, "run_kaggle", fake)
    with pytest.raises(SystemExit, match="me/k is still running.*gpu wait me/k --collect"):
        G.collect(ws, "me/k")
    assert not any(c[:2] == ["kernels", "output"] for c in fake.calls)
    run = G.runs(ws)[-1]
    assert run["status"] == "running" and "gpu_hours" not in run and "collected_at" not in run


def test_collect_of_a_kernel_not_in_the_run_log_moves_the_files_and_keeps_what_was_there(ws, monkeypatch, capsys):
    dest = ws / "data" / "ext" / "kout-k"
    dest.mkdir(parents=True)
    (dest / "old.npy").write_text("older")
    (dest / "llr_train.npy").write_text("older")
    monkeypatch.setattr(G, "run_kaggle", _kernel_output())
    G.collect(ws, "me/k")
    out = capsys.readouterr().out
    assert (dest / "llr_train.npy").read_text() == "a" and (dest / "old.npy").read_text() == "older"
    assert "kept 1 file(s) already there that this version did not write: old.npy" in out
    assert "no hours accounted: it is not in the run log" in out and G.runs(ws) == []


def test_collect_says_when_kaggle_could_not_be_asked_and_leaves_a_run_in_flight_alone(ws, monkeypatch, capsys):
    _cap_run(ws, 1.0)
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle([(["kernels", "output"], lambda a: _cp(""))]))  # status: no route
    G.collect(ws, "me/k")
    out = capsys.readouterr().out
    assert "collected me/k v3: unknown (Kaggle could not be asked for its outcome)" in out
    run = G.runs(ws)[-1]
    assert run["status"] == "running" and "gpu_hours" not in run  # not ended as far as the log knows: not charged
    assert "no hours accounted yet" in out


def test_collect_of_a_failed_hand_written_kernel_shows_the_log_tail(ws, monkeypatch, capsys):
    _hand_run(ws, ran_h=1.0)
    monkeypatch.setattr(G, "run_kaggle", _kernel_output(files={}, log=_kaggle_log((1.5, "start\n"), (3600.0, "boom\n")),
                                                        status="ERROR"))
    G.collect(ws, "me/k")
    out = capsys.readouterr().out
    assert "collected me/k v3: error" in out and "0 file(s) in data/ext/kout-k/ (it saved none)" in out
    assert "last log lines:" in out and "boom" in out and G.runs(ws)[-1]["status"] == "error"


def test_stop_lines_offer_collect_for_every_kernel_and_name_the_folder_of_a_hand_written_one():
    lines = G.stop_lines("me/k", {"hours": 2.0}, "cancelled", 7100.0, ["a.npy"], False, None)
    assert "`kgkit gpu collect me/k` (into data/ext/kout-k/, with the hours it used)" in lines[1]
    built = G.stop_lines("me/k", {"hours": 2.0, "cmd": "x"}, "cancelled", 7100.0, ["a.npy"], False, None)
    assert "`kgkit gpu collect me/k`." in built[1] and "kout" not in built[1]
    assert G.kernel_output_dir("me/k") == "data/ext/kout-k"
    assert G.input_sources([], ["me/k"], "nested")[0]["dest"] == G.kernel_output_dir("me/k")


def test_push_and_the_hook_say_where_collect_puts_a_hand_written_kernels_files(plugin_root, ws, monkeypatch, capsys):
    from kgkit import cli

    k = _notebook_kernel(ws)
    monkeypatch.setattr(G, "run_kaggle", FakeKaggle(_push_routes()))
    monkeypatch.chdir(ws)
    cli.main(["gpu", "push", str(k), "--hours", "0.75"])
    assert "then gpu collect (its files go to data/ext/kout-r6-gold58/)" in capsys.readouterr().out
    G.release(ws, "me/r6-gold58")
    pushed = "Kernel version 4 successfully pushed.  Please check progress at https://www.kaggle.com/code/me/r6-gold58\n"
    ctx = _hook(plugin_root, "post_tool.py", "kaggle kernels push -p kernels/r6-gold58 -t 3600", ws,
                stdout=pushed)["additionalContext"]
    assert "gpu collect me/r6-gold58` then brings its outputs back and accounts its hours" in ctx
    assert "any other kernel's files into data/ext/kout-r6-gold58/" in ctx


def test_collect_of_a_folder_while_kaggle_still_runs_the_kernel_charges_nothing_yet(ws, monkeypatch, capsys):
    _cap_run(ws, 1.0)
    folder = ws / "earlier-output"
    folder.mkdir()
    (folder / "a.npy").write_text("a")
    monkeypatch.setattr(G, "run_kaggle", _kernel_output(status="RUNNING"))
    G.collect(ws, "me/k", from_dir=folder)  # the folder was given: an earlier version's output is not refused
    out = capsys.readouterr().out
    assert "collected me/k v3: running (Kaggle has it running)" in out and "no hours accounted yet" in out
    run = G.runs(ws)[-1]
    assert run["status"] == "running" and "gpu_hours" not in run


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


# ----------------------------------------------------------------------------- #106 every registered account
def _registry(tmp_path, monkeypatch, n=3):
    tokens = tmp_path / "tokens"
    tokens.mkdir()
    reg = {"main": {"user": "me"}}
    for i in range(2, n + 1):
        (tokens / f"access_token_acc{i}").write_text("SECRET-TOKEN")
        reg[f"acc{i}"] = {"user": f"u{i}", "token_file": str(tokens / f"access_token_acc{i}")}
    f = tmp_path / "kg_accounts.json"
    f.write_text(json.dumps(reg))
    monkeypatch.setenv("KGKIT_ACCOUNTS_FILE", str(f))
    monkeypatch.setenv("KAGGLE_USERNAME", "me")
    for home in ("HOME", "USERPROFILE"):  # no ~/.kaggle/access_token: "main" runs on the CLI's own login
        monkeypatch.setenv(home, str(tmp_path / "home"))
    return tokens


def _quota_json(left, refresh="2099-01-03T00:00:00"):
    return json.dumps([{"resource": "GPU", "used": f"{30 - left}h", "remaining": f"{left}h", "total": "30h",
                        "refreshAt": refresh},
                       {"resource": "TPU", "used": "0h", "remaining": "20h", "total": "20h", "refreshAt": refresh}])


def test_quota_all_reads_every_registered_account_as_itself(ws, tmp_path, monkeypatch):
    tokens = _registry(tmp_path, monkeypatch)
    left = {"me": 9.2, "u2": 6.2, "u3": 30.0}
    envs = []

    def fake(args, timeout=600, env=None):  # each account's call runs in its own thread
        envs.append(env)
        return _cp(_quota_json(left[env["KAGGLE_USERNAME"]]))

    monkeypatch.setattr(G, "run_kaggle", fake)
    txt = G.accounts_report(ws)
    assert "Registered Kaggle accounts (3)" in txt
    assert "main (active): GPU 9.2h of 30h, TPU 20.0h" in txt and "acc3: GPU 30.0h" in txt
    assert "Total: GPU 45.4h, TPU 60.0h" in txt and "next reset 2099-01-03" in txt
    assert "SECRET" not in txt and str(tokens) not in txt  # never a token, nor where it is
    by_user = {e["KAGGLE_USERNAME"]: e.get("KAGGLE_API_TOKEN") for e in envs}
    assert by_user["u2"] == str(tokens / "access_token_acc2") and by_user["me"] is None  # no default token file here
    # a failed read keeps the last value, says so, and the cache serves --cached and the brief
    monkeypatch.setattr(G, "run_kaggle", lambda args, timeout=600, env=None: _cp("", 1, "401 Unauthorized")
                        if env["KAGGLE_USERNAME"] == "u3" else _cp(_quota_json(left[env["KAGGLE_USERNAME"]])))
    txt = G.accounts_report(ws)
    assert "acc3: GPU 30.0h of 30h" in txt and "read failed: 401 Unauthorized" in txt
    assert "acc2: GPU 6.2h" in G.accounts_report(ws, refresh=False)
    line = G.quota_line(ws)
    assert "Registered Kaggle accounts, GPU hours left" in line and "main 9.2h · acc2 6.2h · acc3 30.0h = 45.4h" in line
    # the brief names unread accounts too: a newly added one has no reading yet
    reg = json.loads(Path(os.environ["KGKIT_ACCOUNTS_FILE"]).read_text())
    reg["acc6"] = {"user": "u6", "token_file": str(tokens / "access_token_acc6")}
    Path(os.environ["KGKIT_ACCOUNTS_FILE"]).write_text(json.dumps(reg))
    assert "not read: acc6" in G.quota_line(ws)


def test_brief_and_plan_with_accounts_never_read(ws, tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch)
    assert "3 Kaggle accounts are registered" in G.quota_line(ws) and "gpu quota --all" in G.quota_line(ws)
    monkeypatch.delenv("KGKIT_ACCOUNTS_FILE")
    monkeypatch.setenv("KGKIT_ACCOUNTS_FILE", str(tmp_path / "none.json"))
    assert G.quota_line(ws) == "" and G.accounts_report(ws).startswith("No accounts registered")


def test_plan_counts_the_other_accounts_hours_once_read(ws, tmp_path, monkeypatch):
    _registry(tmp_path, monkeypatch)
    st = S.load(ws)
    st.deadline = (dt.date.today() + dt.timedelta(days=1)).isoformat()  # 24-48 h of wall time: under
    # the 69 GPU-hours at any time of day (two days ahead gave ~70 h before 03:00 UTC, and the plan said QUOTA-BOUND)
    st.save(ws)
    soon = G._iso(G._now() + dt.timedelta(days=5)).replace("Z", "")
    _quota(ws, gpu_left=9.0, refresh=soon + "Z")
    end = G._now() - dt.timedelta(days=1)
    for i in range(3):
        G.log_run(ws, {"kernel": f"me/l{i}", "accelerator": "NvidiaTeslaT4", "hours": 12, "status": "collected",
                       "started_at": G._iso(end - dt.timedelta(hours=11)), "finished_at": G._iso(end)})
    left = {"me": 9.0, "u2": 30.0, "u3": 30.0}
    monkeypatch.setattr(G, "run_kaggle",
                        lambda args, timeout=600, env=None: _cp(_quota_json(left[env["KAGGLE_USERNAME"]], soon)))
    G.fetch_account_quotas(ws)
    txt = G.plan(ws, refresh=False)
    assert "Other registered accounts: 2 read (acc2 ~30h, acc3 ~30h until the deadline)" in txt
    assert "Regime: TIME-BOUND. ~69 GPU-hours across 3 accounts" in txt and "Not counted" not in txt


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


# ----------------------------------------------------------------------------- #149 wait --collect after a stop
def _wait_collect(ws, monkeypatch):
    """`kgkit gpu wait me/k --collect`: (exit status, the kernels `collect` was called for)."""
    from kgkit import cli
    got = []
    monkeypatch.setattr(G, "collect", lambda root, kernel, **kw: got.append(kernel))
    monkeypatch.chdir(ws)
    with pytest.raises(SystemExit) as e:
        cli.main(["gpu", "wait", "me/k", "--collect"])
    return e.value.code, got


def test_wait_collect_collects_what_a_run_stopped_by_its_cap_saved(ws, monkeypatch, capsys):
    _cap_run(ws, 3.99)
    _ends_as(monkeypatch, "CANCEL_ACKNOWLEDGED")
    code, got = _wait_collect(ws, monkeypatch)
    assert got == ["me/k"] and code == G.PARTIAL_EXIT  # collected, but not a complete run: a script can tell
    assert "collecting the 1 file(s) me/k saved before it was stopped (cancelled)" in capsys.readouterr().out


def test_wait_collect_says_why_it_collects_nothing(ws, monkeypatch, capsys):
    _cap_run(ws, 1.2)
    _ends_as(monkeypatch, "ERROR", log=_kaggle_log((1.5, "start\n")), files=[])
    code, got = _wait_collect(ws, monkeypatch)
    assert got == [] and code == 1
    assert "not collected: me/k ended error and its session saved no files" in capsys.readouterr().out


def test_wait_collect_points_at_collect_when_kaggle_cannot_list_the_files(ws, monkeypatch, capsys):
    _cap_run(ws, 3.99)
    _ends_as(monkeypatch, "CANCEL_ACKNOWLEDGED", files=None, why="the request to Kaggle timed out")
    code, got = _wait_collect(ws, monkeypatch)
    assert got == [] and code == 1
    out = capsys.readouterr().out
    assert "could not tell whether me/k saved files" in out and "`kgkit gpu collect me/k`" in out
