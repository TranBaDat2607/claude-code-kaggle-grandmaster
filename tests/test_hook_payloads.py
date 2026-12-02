"""What Claude Code sends the hooks when Claude calls a plugin agent: payloads recorded from Claude Code 2.1.332
(one `claude -p` session that called validation-auditor once, ids and paths scrubbed), and from 2.1.334 (a
general-purpose agent that started `sleep 120` in the background, ran a `python -c "import kgkit"` that failed, and
reported with the sleep still running: #176).

The experiment audit (kgkit.dag, its hooks) relies on these fields: the Agent tool's `subagent_type`, and the
SubagentStart/SubagentStop `agent_type`, are `<plugin>:<agent>`; SubagentStop carries the agent's final message as
`last_assistant_message`, and `stop_hook_active` to break a loop. A Claude Code that changes them breaks this test
first, not the audit log silently.
"""

import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hook_payloads"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def auditor_type(plugin_root) -> str:
    plugin = json.loads((plugin_root / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))["name"]
    text = (plugin_root / "agents" / "validation-auditor.md").read_text(encoding="utf-8")
    agent = next(line.split(":", 1)[1].strip() for line in text.splitlines() if line.startswith("name:"))
    return f"{plugin}:{agent}"


def test_the_agent_tool_names_a_plugin_agent_as_plugin_colon_agent(auditor_type):
    d = _load("pre_tool_use_agent.json")
    assert d["hook_event_name"] == "PreToolUse" and d["tool_name"] == "Agent"
    assert d["tool_input"]["subagent_type"] == auditor_type
    assert isinstance(d["tool_input"]["prompt"], str) and d["tool_input"]["prompt"]


@pytest.mark.parametrize("name", ["subagent_start.json", "subagent_stop.json"])
def test_subagent_events_carry_the_same_agent_type(name, auditor_type):
    d = _load(name)
    assert d["agent_type"] == auditor_type and d["agent_id"]


def test_subagent_stop_carries_the_final_message_and_the_loop_guard():
    d = _load("subagent_stop.json")
    assert d["hook_event_name"] == "SubagentStop" and d["stop_hook_active"] is False
    assert d["last_assistant_message"].splitlines() == ["AUDITED: 0001_test", "VERDICT: CLEAN"]


def test_a_subagents_background_command_carries_its_agent_and_task_id():
    """#176: hooks/post_tool.py records which agent started which background job from these two fields."""
    d = _load("post_tool_use_bash_background.json")
    assert d["hook_event_name"] == "PostToolUse" and d["tool_name"] == "Bash" and d["agent_id"]
    assert d["tool_input"]["run_in_background"] is True
    assert d["tool_response"]["backgroundTaskId"]


def test_subagent_stop_lists_the_sessions_running_tasks_with_the_agents_own_job():
    """#176: hooks/jobs_stop.py finds the agent's still-running jobs in `background_tasks`, which covers the whole
    session (the stopping agent itself is listed too, by its agent id)."""
    job = _load("post_tool_use_bash_background.json")
    d = _load("subagent_stop_background.json")
    tasks = {t["id"]: t for t in d["background_tasks"]}
    shell = tasks[job["tool_response"]["backgroundTaskId"]]
    assert shell["type"] == "shell" and shell["status"] == "running"
    assert shell["command"] == job["tool_input"]["command"]
    assert tasks[d["agent_id"]]["type"] == "subagent"
    assert d["stop_hook_active"] is False


def test_a_failing_command_comes_as_post_tool_use_failure_with_its_output_in_error():
    """#176: a script that cannot import kgkit is answered on this event (hooks/post_tool.py)."""
    d = _load("post_tool_use_failure_bash.json")
    assert d["hook_event_name"] == "PostToolUseFailure" and d["tool_name"] == "Bash" and d["agent_id"]
    assert "No module named 'kgkit'" in d["error"] and "tool_response" not in d
