"""#125: after Claude Code compacts a conversation, each skill comes back with only its first 5,000 tokens (25,000
in all, the most recent first). So the plugin's skills stay under that size with their guardrails near the top, the
router forgets the skills that did not come back (so the next prompt loads them again; #188: only those, read from
the transcript), the re-injected session brief names them and shows a grind in progress, and PreCompact tells the
summary what to keep."""

import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from kgkit import grind as GR
from kgkit import state as S

PLUGIN = Path(__file__).resolve().parents[1] / "plugins" / "kaggle-grandmaster"
SH = shutil.which("sh")
SKILL_CAP = 13_500  # characters: Claude Code's estimate is ~2.7 characters a token, 5,000 tokens survive compaction
GUARDRAILS_WITHIN = 4_000  # characters from the top: well inside what survives


def _hook(script: str, payload: dict) -> dict | None:
    r = subprocess.run([SH, str(PLUGIN / "hooks" / "run.sh"), script], input=json.dumps(payload),
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = r.stdout.strip()
    return json.loads(out)["hookSpecificOutput"] if out else None


@pytest.mark.parametrize("path", sorted((PLUGIN / "skills").glob("*/SKILL.md")), ids=lambda p: p.parent.name)
def test_skills_survive_compaction_whole(path):
    text = path.read_text(encoding="utf-8")
    assert len(text) <= SKILL_CAP, (f"{path.parent.name}: {len(text)} characters; after compaction only about the "
                                    f"first {SKILL_CAP} come back: move detail to references/")
    m = re.search(r"^## Guardrails", text, re.M)
    if m:
        assert m.start() <= GUARDRAILS_WITHIN, f"{path.parent.name}: Guardrails at character {m.start()}: put them first"


def test_skill_references_exist():
    for path in (PLUGIN / "skills").glob("*/SKILL.md"):
        for ref in re.findall(r"\]\((references/[\w.-]+\.md)(?:#[\w-]+)?\)", path.read_text(encoding="utf-8")):
            assert (path.parent / ref).is_file(), f"{path.parent.name}: {ref} is missing"


@pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
def test_a_compaction_resets_the_router_and_the_brief_says_why(tmp_path):
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01").save(tmp_path)
    sid = "compact-test-session"
    seen = Path(tempfile.gettempdir()) / "kaggle-gm-router" / f"{sid}.json"
    seen.parent.mkdir(parents=True, exist_ok=True)
    seen.write_text(json.dumps(["grandmaster-playbook", "kaggle-gpu"]))
    other = seen.with_name("another-session.json")
    other.write_text(json.dumps(["ensembling"]))
    out = _hook("session_start.py", {"hook_event_name": "SessionStart", "source": "startup", "session_id": sid,
                                     "cwd": str(tmp_path)})
    assert seen.is_file() and "compacted" not in out["additionalContext"]  # a fresh start keeps it
    out = _hook("session_start.py", {"hook_event_name": "SessionStart", "source": "compact", "session_id": sid,
                                     "cwd": str(tmp_path)})
    assert not seen.exists() and other.is_file()  # only this session's memory is cleared
    assert "compacted" in out["additionalContext"] and "Skill tool" in out["additionalContext"]
    other.unlink()


@pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
def test_the_brief_shows_a_grind_in_progress(tmp_path):
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01").save(tmp_path)
    GR.start(tmp_path, "old-session", hours=4)
    ctx = _hook("session_start.py", {"hook_event_name": "SessionStart", "source": "startup", "session_id": "new",
                                     "cwd": str(tmp_path)})["additionalContext"]
    assert "grind in progress" in ctx.lower() and "/kg-grind resume" in ctx


def test_kg_grind_keeps_its_state_in_the_workspace():
    body = (PLUGIN / "skills" / "kg-grind" / "SKILL.md").read_text(encoding="utf-8")
    for cmd in ("kgkit grind start", "kgkit grind status", "kgkit grind note", "kgkit grind stop", "--resume"):
        assert cmd in body, cmd
    assert "${CLAUDE_SESSION_ID}" in body  # the session that drives it
    assert "'Bash(kgkit grind *)'" in (PLUGIN / "skills" / "kg-grind" / "SKILL.md").read_text(encoding="utf-8")


def _transcript(path: Path, skills: list[str]) -> Path:
    """A session transcript that invoked ``skills`` in this order: the Skill tool, and the first as a slash command."""
    lines = [{"type": "user", "message": {"role": "user", "content":
              f"<command-name>/kaggle-grandmaster:{skills[0]}</command-name>\n<command-args>4h</command-args>"}}]
    for s in skills[1:]:
        lines.append({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "loading it"},
            {"type": "tool_use", "id": f"t-{s}", "name": "Skill", "input": {"skill": f"kaggle-grandmaster:{s}"}}]}})
        lines.append({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t-{s}", "content": "Launching skill"}]}})
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return path


@pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
def test_after_a_compaction_only_the_skills_that_did_not_come_back_are_named(tmp_path):
    """#188: Claude Code re-attaches the newest skills (5,000 tokens each, 25,000 in all): the brief names the older
    ones, and the router forgets only those, so it suggests them again but not the ones still in context."""
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01").save(tmp_path)
    big = sorted((PLUGIN / "skills").glob("*/SKILL.md"), key=lambda p: -len(p.read_text(encoding="utf-8")))
    names = [p.parent.name for p in big[:12]]  # >= 25,000 tokens past the newest 4: the oldest cannot come back
    sid = f"compact-{tmp_path.name}"[:60]
    seen = Path(tempfile.gettempdir()) / "kaggle-gm-router" / f"{sid}.json"
    seen.parent.mkdir(parents=True, exist_ok=True)
    seen.write_text(json.dumps(names + ["hint:kg-submit"]))
    payload = {"hook_event_name": "SessionStart", "source": "compact", "session_id": sid, "cwd": str(tmp_path),
               "transcript_path": str(_transcript(tmp_path / "t.jsonl", names))}
    ctx = _hook("session_start.py", payload)["additionalContext"]
    note = next(line for line in ctx.splitlines() if "did not come back" in line)
    assert names[0] in note and not any(n in note.split(": ", 1)[1] for n in names[-4:])  # the newest came back
    left = json.loads(seen.read_text())
    assert names[0] not in left and set(names[-4:]) | {"hint:kg-submit"} <= set(left)
    # few skills used: all came back, nothing to say, nothing forgotten
    seen.write_text(json.dumps(names[:2]))
    ctx = _hook("session_start.py", {**payload, "transcript_path": str(_transcript(tmp_path / "u.jsonl", names[:2]))})
    assert "compacted" not in ctx["additionalContext"] and json.loads(seen.read_text()) == names[:2]
    seen.unlink()


@pytest.mark.skipif(SH is None, reason="needs a POSIX sh")
def test_pre_compact_says_what_the_summary_keeps_and_drops(tmp_path):
    def run(cwd):
        r = subprocess.run([SH, str(PLUGIN / "hooks" / "run.sh"), "pre_compact.py"], timeout=60, text=True,
                           capture_output=True, input=json.dumps({"hook_event_name": "PreCompact", "trigger": "auto",
                                                                  "session_id": "s", "cwd": str(cwd)}))
        assert r.returncode == 0, r.stderr
        return r.stdout

    assert run(tmp_path) == ""  # not a workspace
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01").save(tmp_path)
    out = run(tmp_path)
    assert "(demo)" in out and "ledger id" in out and "Drop: kgkit and Kaggle CLI output" in out and "grind" not in out.split("Drop:")[0]
    GR.start(tmp_path, "s", hours=4, grants={"gpu_hours": 2, "submit": True})
    GR.note_started(tmp_path, "s", "lr_f3", "python src/train.py --name f3 --features f1,f2,f3")
    out = run(tmp_path)
    assert "budget 4 h" in out and "remote GPU 2 h" in out and "submissions yes" in out
    assert "- run in flight: lr_f3: `python src/train.py --name f3 --features f1,f2,f3`" in out
    assert len(out) < 10_000
