"""What Claude Code sends the hooks when Claude calls a plugin agent: payloads recorded from Claude Code 2.1.332
(one `claude -p` session that called validation-auditor once, ids and paths scrubbed).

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
