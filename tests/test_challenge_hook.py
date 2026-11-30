"""hooks/challenge_stop.py, driven through hooks/run.sh as Claude Code does.

SubagentStop of data-detective: a challenge report ends with `CHALLENGED: #<n>`, `VERDICT: GO|PROBE|DROP`,
`PROB: <0-1>` and `KILL: <...>`; the hook records the verdict on the backlog idea, by data-detective. Only that
agent's report is recorded. A challenge report without the lines (or with a bad one) is sent back once; an
investigation report (no challenge waiting, no challenge lines) passes untouched.
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from kgkit import challenge as CH
from kgkit import state as S
from kgkit.backlog import Backlog

SH = shutil.which("sh")
pytestmark = pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
FIXTURE = Path(__file__).parent / "fixtures" / "hook_payloads" / "subagent_stop.json"
DETECTIVE = "kaggle-grandmaster:data-detective"


@pytest.fixture
def tmp(tmp_path):
    d = tmp_path / "tmpdir"
    d.mkdir()
    return d


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    S.CompetitionState(slug="demo", metric="auc", target="target", id_col="id", deadline="2099-01-01").save(root)
    Backlog(root).add("bigger backbone", gain=3, prob=0.6, cost=1, gpu_hours=6)
    return root


def _run(plugin_root, payload, tmp, script="challenge_stop.py"):
    r = subprocess.run([SH, str(plugin_root / "hooks" / "run.sh"), script], input=json.dumps(payload),
                       capture_output=True, text=True, timeout=60, env={**os.environ, "TMPDIR": str(tmp)})
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout) if r.stdout.strip() else None


def _start(plugin_root, ws, tmp, sid="s1"):
    _run(plugin_root, {"session_id": sid, "cwd": str(ws), "source": "startup", "hook_event_name": "SessionStart"},
         tmp, "session_start.py")
    time.sleep(1.1)  # the request is timed after the session start (one-second resolution)


def _stop(ws, message, agent=DETECTIVE, active=False, sid="s1"):
    p = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return {**p, "cwd": str(ws), "session_id": sid, "agent_type": agent, "last_assistant_message": message,
            "stop_hook_active": active}


REPORT = """Assumptions: the backbone fits in 16 GB at 512px; the gain of the last size step carries over.
Checked: the last size step gained +0.004 on 5/5 folds (0007).

CHALLENGED: #1
VERDICT: {verdict}
PROB: {prob}
KILL: {kill}"""


def test_the_detectives_verdict_is_recorded_on_the_idea(ws, plugin_root, tmp):
    _start(plugin_root, ws, tmp)
    CH.dossier(ws, 1)
    out = _run(plugin_root, _stop(ws, REPORT.format(verdict="**PROBE**", prob="0.35",
                                                   kill="`1-fold screen s30: gain <= 0 -> drop`")), tmp)
    assert out is None
    item = Backlog(ws).get(1)
    assert item["challenge"] == "PROBE" and item["prob"] == 0.35 and item["prob_before"] == 0.6
    assert item["kill"] == "1-fold screen s30: gain <= 0 -> drop"
    ev = [json.loads(x) for x in CH.path(ws).read_text(encoding="utf-8").splitlines()]
    assert ev[-1]["op"] == "verdict" and ev[-1]["by"] == "data-detective"
    assert CH.pending(ws) == []


def test_only_the_detective_is_recorded(ws, plugin_root, tmp):
    _start(plugin_root, ws, tmp)
    CH.dossier(ws, 1)
    msg = REPORT.format(verdict="GO", prob="0.9", kill="-")
    assert _run(plugin_root, _stop(ws, msg, agent="kaggle-grandmaster:validation-auditor"), tmp) is None
    assert _run(plugin_root, _stop(ws, msg, agent="kaggle-grandmaster:experiment-runner"), tmp) is None
    assert Backlog(ws).get(1).get("challenge") is None


def test_a_challenge_report_without_its_lines_is_sent_back_once(ws, plugin_root, tmp):
    _start(plugin_root, ws, tmp)
    CH.dossier(ws, 1)
    msg = "I challenged idea #1: the backbone change looks fine to me."
    out = _run(plugin_root, _stop(ws, msg), tmp)
    assert out["decision"] == "block" and "CHALLENGED: #1" in out["reason"] and "VERDICT" in out["reason"]
    assert _run(plugin_root, _stop(ws, msg, active=True), tmp) is None  # the retry goes through
    assert _run(plugin_root, _stop(ws, msg), tmp) is None  # and the same report is not held twice


def test_a_bad_line_is_sent_back_with_the_reason(ws, plugin_root, tmp):
    _start(plugin_root, ws, tmp)
    CH.dossier(ws, 1)
    out = _run(plugin_root, _stop(ws, REPORT.format(verdict="DROP", prob="1.7", kill="f9 absent from test")), tmp)
    assert out["decision"] == "block" and "prob" in out["reason"]
    assert Backlog(ws).get(1)["status"] == "todo"


def test_an_investigation_report_passes(ws, plugin_root, tmp):
    _start(plugin_root, ws, tmp)
    msg = "Investigated the data: 3 findings recorded (kgkit findings list)."
    assert _run(plugin_root, _stop(ws, msg), tmp) is None


def test_a_request_from_an_earlier_session_does_not_hold(ws, plugin_root, tmp):
    CH.dossier(ws, 1)  # requested before this session started
    time.sleep(1.1)
    _start(plugin_root, ws, tmp, sid="s2")
    assert _run(plugin_root, _stop(ws, "challenge of #1 done, it is fine", sid="s2"), tmp) is None


def test_the_hook_is_registered_on_subagent_stop(plugin_root):
    cfg = json.loads((plugin_root / "hooks" / "hooks.json").read_text(encoding="utf-8"))
    cmds = [h["command"] for g in cfg["hooks"]["SubagentStop"] for h in g["hooks"]]
    assert any("challenge_stop.py" in c for c in cmds)
