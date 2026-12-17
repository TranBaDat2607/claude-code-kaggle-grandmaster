"""Fakes and helpers the UAT regression tests share (split out of test_uat_fixes.py)."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kgkit import gpu as G
from kgkit import state as S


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


SAVE_400 = "400 Client Error: Bad Request for url: https://api.kaggle.com/v1/kernels.KernelsApiService/SaveKernel"


def _runner_module(plugin_root, inp):
    import importlib.util

    spec = importlib.util.spec_from_file_location("kg_runner_under_test",
                                                  plugin_root / "kgkit" / "kaggle_gpu_runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.INPUT = inp
    return mod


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


def _ago(**delta):
    return G._iso(G._now() - dt.timedelta(**delta))


def _session_context(plugin_root, cwd):
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")], capture_output=True,
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(cwd)}), text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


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


