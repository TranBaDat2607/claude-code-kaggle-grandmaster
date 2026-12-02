"""#176: a subagent that ends its turn with its own background jobs still running is sent back once.

Claude Code keeps an agent with running background work open, and a later report from it can be lost: in #176 a
stuck grep kept data-detective "running" and its second report never reached the main session. hooks/post_tool.py
records which agent started which background command (PostToolUse: `agent_id`, `tool_response.backgroundTaskId`);
hooks/jobs_stop.py, on that agent's SubagentStop, finds those still running in `background_tasks` and holds the turn
once, naming each one and how to end it (read its output, TaskStop it, or name it in the report if it must outlive
the agent). Driven through hooks/run.sh with the payloads recorded from Claude Code 2.1.334.
"""

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

SH = shutil.which("sh")
pytestmark = pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hook_payloads"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _run(plugin_root, script, payload, tmp) -> dict | None:
    data = payload if isinstance(payload, str) else json.dumps(payload)
    r = subprocess.run([SH, str(plugin_root / "hooks" / "run.sh"), script], input=data, capture_output=True,
                       text=True, timeout=60, env={**os.environ, "TMPDIR": str(tmp)})
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout) if r.stdout.strip() else None


@pytest.fixture
def session(tmp_path):
    return {"sid": str(uuid.uuid4()), "tmp": tmp_path, "cwd": str(tmp_path)}


def _started(session, agent="a0000000000000000", task="b000000000", command="sleep 120", **change) -> dict:
    p = _load("post_tool_use_bash_background.json")
    p.update(session_id=session["sid"], cwd=session["cwd"])
    if agent is None:
        p.pop("agent_id")
        p.pop("agent_type")
    else:
        p["agent_id"] = agent
    p["tool_input"]["command"] = command
    p["tool_response"]["backgroundTaskId"] = task
    p.update(change)
    return p


def _stop(session, agent="a0000000000000000", tasks=None, active=False) -> dict:
    p = _load("subagent_stop_background.json")
    p.update(session_id=session["sid"], cwd=session["cwd"], agent_id=agent, stop_hook_active=active)
    if tasks is not None:
        p["background_tasks"] = tasks
    return p


def _shell(task="b000000000", status="running", command="sleep 120") -> dict:
    return {"id": task, "type": "shell", "status": status, "description": command, "command": command}


def test_the_agents_running_job_holds_its_stop_once(plugin_root, session):
    assert _run(plugin_root, "post_tool.py", _started(session), session["tmp"]) is None  # recorded, nothing said
    out = _run(plugin_root, "jobs_stop.py", _stop(session), session["tmp"])
    assert out["decision"] == "block"
    reason = out["reason"]
    assert "b000000000" in reason and "sleep 120" in reason and "TaskStop" in reason
    assert _run(plugin_root, "jobs_stop.py", _stop(session), session["tmp"]) is None  # once per agent
    assert _run(plugin_root, "jobs_stop.py", _stop(dict(session, sid=str(uuid.uuid4()))), session["tmp"]) is None


def test_a_resumed_agent_that_starts_another_job_is_held_again(plugin_root, session):
    _run(plugin_root, "post_tool.py", _started(session), session["tmp"])
    assert _run(plugin_root, "jobs_stop.py", _stop(session), session["tmp"])["decision"] == "block"
    _run(plugin_root, "post_tool.py", _started(session, task="b000000002", command="sleep 5"), session["tmp"])
    tasks = [_shell(), _shell(task="b000000002", command="sleep 5")]
    out = _run(plugin_root, "jobs_stop.py", _stop(session, tasks=tasks), session["tmp"])
    assert out["decision"] == "block" and "b000000002" in out["reason"]


def test_a_stop_hook_continuation_is_never_held(plugin_root, session):
    _run(plugin_root, "post_tool.py", _started(session), session["tmp"])
    assert _run(plugin_root, "jobs_stop.py", _stop(session, active=True), session["tmp"]) is None


@pytest.mark.parametrize("tasks", [
    [],                                                       # it finished
    [_shell(status="completed")],
    [_shell(status="killed")],
    [_shell(task="b999999999")],                              # another job is running, not this agent's
])
def test_a_finished_or_foreign_job_lets_the_agent_stop(plugin_root, session, tasks):
    _run(plugin_root, "post_tool.py", _started(session), session["tmp"])
    assert _run(plugin_root, "jobs_stop.py", _stop(session, tasks=tasks), session["tmp"]) is None


def test_only_the_stopping_agents_own_jobs_count(plugin_root, session):
    _run(plugin_root, "post_tool.py", _started(session, agent="a1111111111111111"), session["tmp"])
    _run(plugin_root, "post_tool.py", _started(session, agent=None, task="b222222222"), session["tmp"])  # main's
    tasks = [_shell(), _shell(task="b222222222")]
    assert _run(plugin_root, "jobs_stop.py", _stop(session, tasks=tasks), session["tmp"]) is None
    out = _run(plugin_root, "jobs_stop.py", _stop(session, agent="a1111111111111111", tasks=tasks), session["tmp"])
    assert out["decision"] == "block" and "b000000000" in out["reason"] and "b222222222" not in out["reason"]


def test_a_command_moved_to_the_background_on_its_timeout_counts_too(plugin_root, session):
    p = _started(session, command="python train.py")
    p["tool_input"].pop("run_in_background")
    _run(plugin_root, "post_tool.py", p, session["tmp"])
    out = _run(plugin_root, "jobs_stop.py", _stop(session, tasks=[_shell(command="python train.py")]),
               session["tmp"])
    assert out["decision"] == "block" and "python train.py" in out["reason"]


def test_every_running_job_is_named(plugin_root, session):
    for i, cmd in enumerate(["sleep 120", "grep -rn x"]):
        _run(plugin_root, "post_tool.py", _started(session, task=f"b00000000{i}", command=cmd), session["tmp"])
    tasks = [_shell(task="b000000000"), _shell(task="b000000001", command="grep -rn x")]
    reason = _run(plugin_root, "jobs_stop.py", _stop(session, tasks=tasks), session["tmp"])["reason"]
    assert "b000000000" in reason and "b000000001" in reason and "grep -rn x" in reason


def test_no_session_no_agent_or_garbage_never_blocks(plugin_root, session):
    _run(plugin_root, "post_tool.py", _started(session), session["tmp"])
    no_sid = _stop(session)
    no_sid.pop("session_id")
    no_agent = _stop(session)
    no_agent.pop("agent_id")
    main_stop = dict(_stop(session), hook_event_name="Stop")
    for payload in (no_sid, no_agent, main_stop, "not json", json.dumps(dict(_stop(session), background_tasks="x"))):
        assert _run(plugin_root, "jobs_stop.py", payload, session["tmp"]) is None


def test_hooks_json_wires_the_gate_on_subagent_stop_only(plugin_root):
    hooks = json.loads((plugin_root / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
    commands = [h["command"] for e in hooks["SubagentStop"] for h in e["hooks"]]
    assert any("jobs_stop.py" in c for c in commands)
    assert not any("jobs_stop.py" in h["command"] for e in hooks["Stop"] for h in e["hooks"])  # main keeps its jobs
