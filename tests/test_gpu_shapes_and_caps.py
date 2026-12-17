"""Regression tests from UAT reports (#43, #55): Machine shapes and Kaggle's answers to a push; the --hours cap."""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from kgkit import datasets as DS
from kgkit import gpu as G
from uat_support import (
    CAP_LOG, FakeKaggle, SAVE_400, _cap_run, _cp, _ends_as, _hook, _kaggle_log, _notebook_kernel, _push_routes
)
from uat_support import ws  # noqa: F401  (pytest fixtures)


# ----------------------------------------------------------------------------- #43 machine shapes, Kaggle's answers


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


# ----------------------------------------------------------------------------- #55 the --hours cap is a hard kill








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
