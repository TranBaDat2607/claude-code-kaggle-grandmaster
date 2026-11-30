"""The audit hooks (hooks/audit_stop.py), driven through hooks/run.sh as Claude Code does.

SubagentStop of validation-auditor: its report ends with `AUDITED: <id> against <parent>` (or `<id> full`,
`<id> blend`) and `VERDICT: ...`; the hook records that verdict in the audit log, by validation-auditor. Only that
agent's word is recorded. A report without the two lines is sent back once to add them.

Stop (the main conversation) and SubagentStop of experiment-runner: a backstop. A run logged in this session that
is not discarded and still owes its audit (tier 1 or 2 with no verdict), or was never checked, holds the turn once,
naming the run and the call to make; the next stop goes through, so it never loops.
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from test_edgecheck import _rid, preds, ws  # noqa: F401  (fixtures)

from kgkit import dag as D
from kgkit import edgecheck as EC
from kgkit.experiment import Ledger

SH = shutil.which("sh")
pytestmark = pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
FIXTURE = Path(__file__).parent / "fixtures" / "hook_payloads" / "subagent_stop.json"
AUDITOR = "kaggle-grandmaster:validation-auditor"
RUNNER = "kaggle-grandmaster:experiment-runner"


def _hook(plugin_root, payload, tmp) -> dict | None:
    r = subprocess.run([SH, str(plugin_root / "hooks" / "run.sh"), "audit_stop.py"], input=json.dumps(payload),
                       capture_output=True, text=True, timeout=60, env={**os.environ, "TMPDIR": str(tmp)})
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout) if r.stdout.strip() else None


def _start(plugin_root, ws, tmp, sid="s1"):
    """What session_start.py does at the start of a session: remember when it started."""
    r = subprocess.run([SH, str(plugin_root / "hooks" / "run.sh"), "session_start.py"],
                       input=json.dumps({"session_id": sid, "cwd": str(ws), "source": "startup",
                                         "hook_event_name": "SessionStart"}),
                       capture_output=True, text=True, timeout=60, env={**os.environ, "TMPDIR": str(tmp)})
    assert r.returncode == 0, r.stderr


def _auditor(ws, message, agent=AUDITOR, active=False, sid="s1"):
    p = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return {**p, "cwd": str(ws), "session_id": sid, "agent_type": agent, "last_assistant_message": message,
            "stop_hook_active": active}


def _stop(ws, sid="s1", event="Stop", agent=None, active=False):
    p = {"session_id": sid, "cwd": str(ws), "hook_event_name": event, "stop_hook_active": active}
    return {**p, "agent_type": agent, "agent_id": "a1"} if agent else p


REPORT = """Findings (most severe first):
1. [LEAK] y_proxy is the target plus noise - src/train.py:12 - the model reads the label - Fix: drop it
2. [NIT] unused import - src/train.py:1 - none - Fix: remove

AUDITED: {marker}
VERDICT: {verdict}"""


@pytest.fixture
def tmp(tmp_path):
    d = tmp_path / "tmpdir"
    d.mkdir()
    return d


def test_the_auditors_verdict_on_an_edge_is_recorded(ws, plugin_root, tmp):
    rid = _rid(ws, "leak_col")
    out = _hook(plugin_root, _auditor(ws, REPORT.format(marker=f"{rid} against 0001_base", verdict="LEAKING")), tmp)
    assert out is None or out.get("decision") != "block"
    v = D.load(ws).verdict(rid, "0001_base", "edge")
    assert v["verdict"] == "LEAKING" and v["by"] == "validation-auditor"
    assert v["findings"][0].startswith("[LEAK] y_proxy")


def test_a_full_and_a_blend_audit_are_recorded(ws, plugin_root, tmp):
    _hook(plugin_root, _auditor(ws, REPORT.format(marker="0001_base full", verdict="CLEAN")), tmp)
    assert D.load(ws).verdict("0001_base", None, "full")["verdict"] == "CLEAN"
    blend = Ledger(ws).log("blend", 0.9, params={"members": ["0002", "0003"]})["id"]
    _hook(plugin_root, _auditor(ws, REPORT.format(marker=f"{blend} blend", verdict="SUSPICIOUS")), tmp)
    assert D.load(ws).verdict(blend, None, "blend")["verdict"] == "SUSPICIOUS"


def test_the_last_audited_and_verdict_lines_count(ws, plugin_root, tmp):
    rid = _rid(ws, "new_feature")
    msg = ("The dossier asked for `VERDICT: CLEAN | SUSPICIOUS | LEAKING`.\n"
           + REPORT.format(marker=f"{rid} against 0001_base", verdict="CLEAN") + "\n")
    _hook(plugin_root, _auditor(ws, msg.replace("VERDICT: CLEAN\n", "**VERDICT: CLEAN**\n")), tmp)
    assert D.load(ws).verdict(rid, "0001_base", "edge")["verdict"] == "CLEAN"


def test_a_report_without_the_lines_is_sent_back_once(ws, plugin_root, tmp):
    out = _hook(plugin_root, _auditor(ws, "VERDICT: CLEAN\nlooks fine"), tmp)
    assert out["decision"] == "block" and "AUDITED:" in out["reason"]
    assert _hook(plugin_root, _auditor(ws, "looks fine", active=True), tmp) is None


def test_a_report_naming_no_record_is_sent_back(ws, plugin_root, tmp):
    out = _hook(plugin_root, _auditor(ws, REPORT.format(marker="9999_nope against 0001_base", verdict="CLEAN")), tmp)
    assert out["decision"] == "block" and "9999_nope" in out["reason"]


def test_only_validation_auditor_is_recorded(ws, plugin_root, tmp):
    rid = _rid(ws, "leak_col")
    msg = REPORT.format(marker=f"{rid} against 0001_base", verdict="CLEAN")
    _hook(plugin_root, _auditor(ws, msg, agent="kaggle-grandmaster:error-analyst"), tmp)
    assert D.load(ws).verdict(rid, "0001_base", "edge") is None
    _hook(plugin_root, _auditor(ws, msg, agent="validation-auditor"), tmp)  # the plugin loaded as --plugin-dir
    assert D.load(ws).verdict(rid, "0001_base", "edge")["verdict"] == "CLEAN"


def _owing(ws):
    """Back-date the fixture's runs: logged before the session, they are not this session's work."""
    path = ws / ".kaggle-gm" / "ledger.jsonl"
    recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    path.write_text("".join(json.dumps({**r, "time": "2000-01-01T00:00:00"}) + "\n" for r in recs), encoding="utf-8")


def test_stop_holds_the_turn_once_for_a_run_that_owes_its_audit(ws, plugin_root, tmp):
    _owing(ws)
    _start(plugin_root, ws, tmp)
    assert _hook(plugin_root, _stop(ws), tmp) is None  # nothing logged this session
    time.sleep(1.1)
    rec = Ledger(ws).log("te2", 0.9, parent="0001_base", cmd="python src/train.py --name te2 --target-encode-all cat",
                         change={"summary": "te", "kind": "features"})
    EC.record(ws, EC.check(ws, rec["id"]))
    out = _hook(plugin_root, _stop(ws), tmp)
    assert out["decision"] == "block"
    assert rec["id"] in out["reason"] and f"kgkit audit dossier {rec['id']}" in out["reason"]
    assert _hook(plugin_root, _stop(ws), tmp) is None  # once per run


def test_stop_asks_for_the_checks_on_a_run_never_checked(ws, plugin_root, tmp):
    _owing(ws)
    _start(plugin_root, ws, tmp)
    time.sleep(1.1)
    rid = Ledger(ws).log("x", 0.8, parent="0001_base", cmd="python src/train.py --name x --C 3")["id"]
    out = _hook(plugin_root, _stop(ws), tmp)
    assert out["decision"] == "block" and f"kgkit audit check {rid}" in out["reason"]


@pytest.mark.parametrize("case", ["discarded", "tier0", "audited", "unaudited"])
def test_stop_lets_the_turn_end_when_nothing_is_owed(ws, plugin_root, tmp, case):
    _owing(ws)
    _start(plugin_root, ws, tmp)
    time.sleep(1.1)
    led = Ledger(ws)
    if case == "tier0":
        rid = led.log("lr", led.get("0001_base")["cv"], parent="0001_base", cmd="python src/train.py --name lr --C 0.5",
                      change={"summary": "C", "kind": "hparams"})["id"]
    else:
        rid = led.log("te3", 0.95, parent="0001_base", cmd="python src/train.py --name te3 --target-encode-all cat",
                      change={"summary": "te", "kind": "features"})["id"]
    EC.record(ws, EC.check(ws, rid))
    if case == "discarded":
        led.decide(rid, "discard", "too good")
    elif case == "audited":
        D.append_audit(ws, rid, "CLEAN", "edge", by="validation-auditor")
    elif case == "unaudited":
        led.decide(rid, "keep", "x")
        led.update(rid, unaudited="deadline")
    assert _hook(plugin_root, _stop(ws), tmp) is None


def test_the_runner_is_held_too_and_once(ws, plugin_root, tmp):
    _owing(ws)
    _start(plugin_root, ws, tmp)
    time.sleep(1.1)
    rid = Ledger(ws).log("te4", 0.95, parent="0001_base", cmd="python src/train.py --name te4 --target-encode-all c",
                         change={"summary": "te", "kind": "features"})["id"]
    EC.record(ws, EC.check(ws, rid))
    out = _hook(plugin_root, _stop(ws, event="SubagentStop", agent=RUNNER), tmp)
    assert out["decision"] == "block" and "validation-auditor" in out["reason"]
    assert _hook(plugin_root, _stop(ws, event="SubagentStop", agent=RUNNER), tmp) is None
    # other agents are not held
    rid2 = Ledger(ws).log("te5", 0.95, parent="0001_base", cmd="python src/train.py --name te5 --target-encode-all d",
                          change={"summary": "te", "kind": "features"})["id"]
    EC.record(ws, EC.check(ws, rid2))
    assert _hook(plugin_root, _stop(ws, event="SubagentStop", agent="kaggle-grandmaster:error-analyst"), tmp) is None


def test_no_session_start_no_workspace_or_garbage_never_blocks(ws, plugin_root, tmp, tmp_path):
    assert _hook(plugin_root, _stop(ws, sid="never-started"), tmp) is None
    assert _hook(plugin_root, _stop(tmp_path / "nowhere"), tmp) is None
    r = subprocess.run([SH, str(plugin_root / "hooks" / "run.sh"), "audit_stop.py"], input="not json",
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == ""


def test_hooks_json_wires_stop_and_subagent_stop(plugin_root):
    cfg = json.loads((plugin_root / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
    for event in ("Stop", "SubagentStop"):
        cmds = [h["command"] for m in cfg[event] for h in m["hooks"]]
        assert any("audit_stop.py" in c for c in cmds)
