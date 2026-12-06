"""#125: a /kg-grind loop outlives the conversation that runs it. Its budget, progress and the runs it started are
kept in .kaggle-gm/grind.json, so a compacted conversation or a new session continues it instead of starting over;
one grind at a time per workspace; time spent counts only while a session drives it; on resume every run it
started is checked against the ledger, its artifacts (is the process still alive?) and the Kaggle run log."""

import json
import os
import socket
import subprocess
import sys
import time

import pytest

from kgkit import grind as GR
from kgkit import state as S
from kgkit.experiment import Ledger

T0 = 1_800_000_000.0  # a fixed clock: every call gets `now`


def _ws(tmp_path):
    S.CompetitionState(slug="demo", metric="auc").save(tmp_path)
    return tmp_path


def test_start_records_the_budget_and_one_grind_at_a_time(tmp_path):
    ws = _ws(tmp_path)
    g = GR.start(ws, "sess-a", hours=4, focus="features", now=T0)
    assert g["budget"] == {"hours": 4.0} and g["owner"] == "sess-a" and g["focus"] == "features"
    with pytest.raises(GR.GrindError, match="already in progress"):
        GR.start(ws, "sess-b", experiments=10, now=T0 + 60)  # a second loop would race the first
    with pytest.raises(GR.GrindError, match="already in progress"):
        GR.start(ws, "sess-a", experiments=10, now=T0 + 60)  # the same session too: resume, or stop it first
    assert GR.load(ws)["budget"] == {"hours": 4.0}  # untouched


def test_time_spent_counts_only_while_a_session_drives_it(tmp_path):
    ws = _ws(tmp_path)
    GR.start(ws, "sess-a", hours=4, now=T0)
    GR.status(ws, "sess-a", now=T0 + 3600)  # a heartbeat an hour in
    # the session ends; a new one resumes the next morning: the night does not count
    GR.start(ws, "sess-b", resume=True, now=T0 + 15 * 3600)
    s = GR.status(ws, "sess-b", now=T0 + 15 * 3600 + 1800)
    assert s["active_hours"] == pytest.approx(1.5) and s["hours_left"] == pytest.approx(2.5)
    assert s["owner"] == "sess-b" and len(s["segments"]) == 2


def test_a_live_owner_is_not_taken_over_unless_asked(tmp_path):
    ws = _ws(tmp_path)
    GR.start(ws, "sess-a", hours=4, now=T0)
    GR.status(ws, "sess-a", now=T0 + 600)
    with pytest.raises(GR.GrindError, match="driven by another session"):
        GR.start(ws, "sess-b", resume=True, now=T0 + 900)  # sess-a was active 5 min ago
    g = GR.start(ws, "sess-b", resume=True, takeover=True, now=T0 + 900)
    assert g["owner"] == "sess-b"
    # a heartbeat from a session that does not own it changes nothing
    GR.status(ws, "sess-a", now=T0 + 1200)
    assert GR.load(ws)["segments"][-1]["last"] == T0 + 900


def test_experiments_done_are_counted_from_the_ledger(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    led = Ledger(ws)
    led.log("before", 0.70)  # logged before the grind: not its work
    start = time.time() + 5
    GR.start(ws, "sess-a", experiments=3, now=start)
    for name in ("a", "b"):
        led.log(name, 0.71)
        recs = [json.loads(l) for l in led.path.read_text().splitlines()]
        recs[-1]["time"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start + 60))
        led.path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    s = GR.status(ws, "sess-a", now=start + 120)
    assert s["experiments_done"] == 2 and s["experiments_left"] == 1


def _write_run(art, pid, host=None, finished=False, folds=(0, 1, 2)):
    art.mkdir(parents=True, exist_ok=True)
    (art / f"run_{pid}.json").write_text(json.dumps({
        "pid": pid, "host": host or socket.gethostname(), "cmd": "python src/train_image.py --name cnx",
        "started": T0, "heartbeat": T0 + 60, "folds": list(folds), "all_folds": [0, 1, 2], "finished": finished}))


def _dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_pid_alive_tells_a_live_process_from_a_finished_one():
    assert GR.pid_alive(os.getpid()) is True
    assert GR.pid_alive(_dead_pid()) is False


def test_resume_reconciles_every_run_the_grind_started(tmp_path):
    ws = _ws(tmp_path)
    GR.start(ws, "sess-a", hours=4, now=T0)
    for name in ("done_run", "live_run", "dead_run"):
        GR.note_started(ws, "sess-a", name, f"python src/train_image.py --name {name}", now=T0 + 10)
    # done_run reached the ledger; live_run's process still runs; dead_run's died after fold 0 and mid fold 1
    led = Ledger(ws)
    led.log("done_run", 0.8)
    recs = [json.loads(l) for l in led.path.read_text().splitlines()]
    recs[-1]["time"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(T0 + 100))
    led.path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    _write_run(ws / "artifacts" / "live_run", os.getpid())
    dead = ws / "artifacts" / "dead_run"
    _write_run(dead, _dead_pid())
    (dead / "fold0_status.json").write_text(json.dumps({"fold": 0, "status": "done"}))
    (dead / "fold0_oof.npy").write_bytes(b"x")
    (dead / "fold1_resume.pt").write_bytes(b"x")
    (dead / "curve_fold1.json").write_text(json.dumps({"points": [{"epoch": 0, "score": 0.5}, {"epoch": 1, "score": 0.6}]}))
    # a Kaggle run the grind pushed, finished and not collected yet
    (ws / S.STATE_DIR / "gpu_runs.jsonl").write_text(json.dumps(
        {"kernel": "me/cnx-train", "name": "cnx", "status": "complete", "pushed_at": "2027-01-15T08:05:00Z"}) + "\n")
    by = {r["name"]: r for r in GR.reconcile(ws, GR.load(ws))}
    assert by["done_run"]["state"] == "done"
    assert by["live_run"]["state"] == "running"
    assert by["dead_run"]["state"] == "stopped" and by["dead_run"]["folds_done"] == [0]
    assert by["dead_run"]["folds_left"] == [1, 2] and "--folds 1 2" in by["dead_run"]["resume"]
    assert "fold 1 resumes from its checkpoint" in by["dead_run"]["detail"]
    kag = [r for r in GR.reconcile(ws, GR.load(ws)) if r.get("kernel")]
    assert kag and kag[0]["state"] == "finished" and "kgkit gpu collect me/cnx-train" in kag[0]["resume"]


def test_a_run_of_another_machine_is_not_judged_by_its_pid(tmp_path):
    ws = _ws(tmp_path)
    GR.start(ws, "sess-a", hours=4, now=T0)
    GR.note_started(ws, "sess-a", "remote_box", "python src/train_image.py --name remote_box", now=T0 + 10)
    _write_run(ws / "artifacts" / "remote_box", 1, host="some-other-host")
    (r,) = [x for x in GR.reconcile(ws, GR.load(ws)) if x["name"] == "remote_box"]
    assert r["state"] == "unknown" and "some-other-host" in r["detail"]


def test_stop_archives_the_grind_and_the_brief_shows_an_active_one(tmp_path):
    ws = _ws(tmp_path)
    assert GR.brief_line(ws, now=T0) == ""
    GR.start(ws, "sess-a", hours=4, now=T0)
    line = GR.brief_line(ws, now=T0 + 2400)
    assert "grind in progress" in line.lower() and "/kg-grind resume" in line and "kgkit grind stop" in line
    GR.stop(ws, "sess-a", reason="budget spent", now=T0 + 3000)
    assert GR.load(ws) is None and GR.brief_line(ws, now=T0 + 3000) == ""
    hist = [json.loads(l) for l in (ws / S.STATE_DIR / "grinds.jsonl").read_text().splitlines()]
    assert hist[-1]["stopped_reason"] == "budget spent" and hist[-1]["budget"] == {"hours": 4.0}
    GR.start(ws, "sess-b", experiments=5, now=T0 + 4000)  # a new grind after the last one stopped
    assert GR.load(ws)["budget"] == {"experiments": 5}


def test_grants_are_kept_with_the_grind_and_shown(tmp_path, capsys, monkeypatch):
    """#185: the user's answers (remote GPU hours, submissions, --unaudited) are state, not conversation."""
    from kgkit import cli

    ws = _ws(tmp_path)
    g = GR.start(ws, "sess-a", hours=4, now=T0)
    assert g["grants"] == {"gpu_hours": 0.0, "submit": False, "unaudited": False}  # nothing allowed until said
    GR.start(ws, "sess-b", resume=True, takeover=True, grants={"gpu_hours": 6}, now=T0 + 60)
    assert GR.load(ws)["grants"] == {"gpu_hours": 6.0, "submit": False, "unaudited": False}  # the others unchanged
    s = GR.status(ws, "sess-b", now=T0 + 120)
    assert s["grants_line"].startswith("grants: remote GPU 6 h (0.0 h used, 0.0 h reserved")
    assert "submissions no, --unaudited no" in GR.format_status({**s, "runs": []})
    assert "grants: remote GPU 6 h" in GR.brief_line(ws, now=T0 + 120)
    GR.stop(ws, "sess-b", now=T0 + 180)

    monkeypatch.chdir(ws)
    cli.main(["grind", "start", "--session", "s1", "--budget", "2h", "--gpu-hours", "3", "--submit", "yes"])
    assert "grants: remote GPU 3 h" in capsys.readouterr().out
    assert GR.load(ws)["grants"] == {"gpu_hours": 3.0, "submit": True, "unaudited": False}
    old = GR.load(ws)
    del old["grants"]  # a grind started before #185
    GR._save(ws, old)
    assert GR.gpu_hours_left(ws, old) is None and "ask the user before a push" in GR.grants_line(ws, old)


def test_next_gives_one_iteration_what_it_needs_and_each_warning_once(tmp_path, capsys, monkeypatch):
    """#184: one orient call per iteration instead of grind status + status + ledger tracks + reports."""
    from kgkit import backlog as B
    from kgkit import cli

    ws = _ws(tmp_path)
    led = Ledger(ws)
    led.log("base", 0.80)
    led.decide("0001", "baseline", "first")
    B.Backlog(ws).add("Add feature f3", gain=2, prob=0.5, cost=0.25)
    GR.start(ws, "sess-a", hours=4, grants={"gpu_hours": 2}, now=T0)
    GR.note_started(ws, "sess-a", "lr_f3", "python src/train.py --name lr_f3", now=T0 + 60)
    lines = GR.next_lines(ws, "sess-a", now=T0 + 120, extra=("seed noise: not measured",))
    text = "\n".join(lines)
    assert lines[0].startswith("grind ") and "0 experiments, 0.0 h of 4 h active" in lines[0]
    assert "grants: remote GPU 2 h" in text and "[unknown] lr_f3" in text
    assert "accepted baseline: 0001_base CV 0.80000" in text and "backlog top: #1 Add feature f3" in text
    assert "note: seed noise: not measured" in text and "note: Permissions:" in text
    again = "\n".join(GR.next_lines(ws, "sess-a", now=T0 + 180, extra=("seed noise: not measured",)))
    assert "note:" not in again and "accepted baseline" in again  # said once to this session
    other = "\n".join(GR.next_lines(ws, "sess-b", now=T0 + 180, extra=("seed noise: not measured",)))
    assert "note: seed noise" in other  # another session has not heard it
    GR.forget_said(ws, "sess-a")  # a compaction: said again
    assert "note: seed noise" in "\n".join(GR.next_lines(ws, "sess-a", now=T0 + 240,
                                                          extra=("seed noise: not measured",)))
    monkeypatch.chdir(ws)
    cli.main(["grind", "next", "--session", "sess-c"])
    assert "accepted baseline: 0001_base" in capsys.readouterr().out
    GR.stop(ws, "sess-a", now=T0 + 300)
    with pytest.raises(SystemExit, match="no grind in progress"):
        cli.main(["grind", "next", "--session", "sess-c"])


def test_a_released_grind_resumes_with_no_takeover_and_the_gap_does_not_count(tmp_path, capsys, monkeypatch):
    """#186: a session that ends (or hands over to a fresh context) releases the grind."""
    from kgkit import cli

    ws = _ws(tmp_path)
    GR.start(ws, "sess-a", hours=4, now=T0)
    assert GR.yield_(ws, "sess-b", now=T0 + 600) is None  # not its grind
    assert GR.yield_(ws, "sess-a", now=T0 + 600)["yielded"] == T0 + 600
    GR.status(ws, "sess-a", now=T0 + 900)  # a heartbeat after the release counts nothing
    s = GR.status(ws, None, now=T0 + 900)
    assert s["active_hours"] == pytest.approx(600 / 3600) and "released by session sess-a" in s["driver"]
    assert "released by session" in GR.brief_line(ws, now=T0 + 900)
    GR.start(ws, "sess-b", resume=True, now=T0 + 1000)  # 400 s later: no --takeover needed
    s = GR.status(ws, "sess-b", now=T0 + 1600)
    assert s["owner"] == "sess-b" and "yielded" not in s and s["active_hours"] == pytest.approx(1200 / 3600)
    GR.yield_(ws, "sess-b", now=T0 + 1600)
    GR.start(ws, "sess-b", resume=True, now=T0 + 5000)  # the same session coming back: a new segment, gap not counted
    assert GR.status(ws, "sess-b", now=T0 + 5000)["active_hours"] == pytest.approx(1200 / 3600)

    monkeypatch.chdir(ws)
    cli.main(["grind", "status", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["owner"] == "sess-b" and out["spent"] is False and out["runs"] == [] and "said" not in out
    cli.main(["grind", "yield", "--session", "sess-b"])
    assert "released" in capsys.readouterr().out
    GR.stop(ws, "sess-b")
    cli.main(["grind", "status", "--json"])
    assert capsys.readouterr().out.strip() == "null"
