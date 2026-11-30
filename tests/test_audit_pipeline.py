"""Who runs validation-auditor, when, and on what (the agent pipeline around kgkit.edgecheck).

- /kg-start: a full audit of the first baseline before it is recorded (a root has no parent to diff against).
- /kg-experiment and /kg-grind: after every run, its tier (printed when it logs, or `kgkit audit check`); a run that
  needs an audit gets one from its dossier before it is kept. experiment-runner has the Agent tool and runs the
  auditor itself (a subagent of a subagent: Claude Code allows it below its depth limit); the main conversation
  does when it runs the experiment itself.
- /kg-final: `kgkit audit status <picks>`, and the auditor only on what is missing, never again on what is covered.
- validation-auditor: given a dossier, audits that scope and ends with the dossier's two lines (hooks/audit_stop.py
  records them).
"""

import re
from pathlib import Path

import pytest
import yaml

PLUGIN = Path(__file__).resolve().parents[1] / "plugins" / "kaggle-grandmaster"
AUDIT_RULES = {"Bash(kgkit audit check *)", "Bash(kgkit audit dossier *)", "Bash(kgkit audit status *)"}


def _md(path: Path) -> tuple[dict, str]:
    m = re.match(r"\A---\n(.*?)\n---\n(.*)\Z", path.read_text(encoding="utf-8").replace("\r\n", "\n"), re.S)
    return yaml.safe_load(m.group(1)), m.group(2)


def _skill(name):
    return _md(PLUGIN / "skills" / name / "SKILL.md")


def _agent(name):
    return _md(PLUGIN / "agents" / f"{name}.md")


@pytest.mark.parametrize("name", ["kg-start", "kg-experiment", "kg-grind", "kg-final"])
def test_the_commands_that_audit_pre_approve_the_audit_calls_but_never_a_verdict_by_hand(name):
    fields, body = _skill(name)
    rules = set(fields["allowed-tools"])
    assert AUDIT_RULES <= rules, f"{name}: {AUDIT_RULES - rules}"
    assert not any("audit record" in r for r in rules), name
    assert "validation-auditor" in body and "Agent" in rules


def test_kg_start_audits_the_first_baseline_whole_before_recording_it():
    _, body = _skill("kg-start")
    step = body[body.index("**Baseline**"):body.index("**Backlog**")]
    assert "kgkit audit dossier" in step and "validation-auditor" in step
    assert step.index("kgkit audit dossier") < step.index("ledger decide <id> baseline")


@pytest.mark.parametrize("name", ["kg-experiment", "kg-grind"])
def test_every_run_is_routed_by_its_tier_before_it_is_kept(name):
    _, body = _skill(name)
    assert "tier" in body and "kgkit audit dossier" in body and "LEAKING" in body
    assert "--unaudited" in body


def test_kg_final_audits_only_what_is_missing():
    _, body = _skill("kg-final")
    assert "kgkit audit status" in body
    assert re.search(r"covered.{0,80}(no|never|not).{0,40}(again|re-?run|re-?audit)", body, re.S | re.I)


def test_experiment_runner_runs_the_auditor_itself():
    fields, body = _agent("experiment-runner")
    tools = [t.strip() for t in fields["tools"].split(",")]
    assert "Agent" in tools
    assert "kgkit audit dossier" in body and "validation-auditor" in body
    # never a verdict of its own
    assert "kgkit audit record" not in body


def test_the_auditor_ends_its_report_with_the_dossiers_lines():
    fields, body = _agent("validation-auditor")
    assert "Agent" not in fields["tools"]
    assert "AUDITED:" in body and "dossier" in body
    fmt = body[body.index("## Output format"):]
    lines = [x for x in fmt.splitlines() if x.strip() and not x.startswith("```")]
    assert lines[-2].startswith("AUDITED:") and lines[-1].startswith("VERDICT:")
