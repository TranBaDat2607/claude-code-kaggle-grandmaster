"""Regression tests from UAT reports (#26, #37, #38, #39): Hooks on shell commands: credential guard, paths after cd,
background pushes, several submits."""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from kgkit import gpu as G
from kgkit import state as S
from uat_support import FakeKaggle, _cp, _hook, _quota, _two_gpu_kernels
from uat_support import ws  # noqa: F401  (pytest fixtures)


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


# ----------------------------------------------------------------------------- #37 relative paths after cd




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
