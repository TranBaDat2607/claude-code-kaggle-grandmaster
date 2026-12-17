"""kgkit pin: the few lines every session keeps in mind, kept as records and rendered into CLAUDE.md."""

import datetime as dt
import json
import os
import re
import subprocess
import sys

import pytest

from kgkit import backlog as B
from kgkit import cli
from kgkit import layout as LY
from kgkit import pins as PN
from kgkit import search as SE
from kgkit import state as S


def _ws(root):
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01").save(root)
    return root


def test_add_list_and_remove_in_kind_order(tmp_path):
    _ws(tmp_path)
    PN.add(tmp_path, "Kaggle CLI needs the env's bin on PATH", kind="gotcha")
    PN.add(tmp_path, "Stage 2 of #117 is 0140", kind="plan", idea=117, expires="2026-12-20")
    PN.add(tmp_path, "Submit validated candidates  without\nasking", kind="policy", by="user")
    assert [p["kind"] for p in PN.active(tmp_path)] == ["policy", "gotcha", "plan"]
    assert PN.active(tmp_path)[0]["text"] == "Submit validated candidates without asking"
    assert PN.line(PN.active(tmp_path)[2]) == "[plan, until 2026-12-20, idea #117] Stage 2 of #117 is 0140"
    assert PN.remove(tmp_path, [1, 9]) == [1]
    assert [p["id"] for p in PN.active(tmp_path)] == [3, 2]


def test_limits_on_length_kind_date_and_count(tmp_path):
    _ws(tmp_path)
    with pytest.raises(ValueError, match="at most 120"):
        PN.add(tmp_path, "x" * 121)
    with pytest.raises(ValueError, match="kind"):
        PN.add(tmp_path, "x", kind="note")
    with pytest.raises(ValueError, match="date"):
        PN.add(tmp_path, "x", expires="next week")
    for i in range(PN.MAX_PINS):
        PN.add(tmp_path, f"plan {i}", kind="plan")
    with pytest.raises(ValueError, match="oldest plans: #1 plan 0"):
        PN.add(tmp_path, "one too many")


def test_stale_pins_are_past_their_date_or_their_idea(tmp_path):
    _ws(tmp_path)
    B.Backlog(tmp_path).add("Stacking", status="done")
    PN.add(tmp_path, "old plan", kind="plan", expires="2026-01-01")
    PN.add(tmp_path, "stack plan", kind="plan", idea=1)
    PN.add(tmp_path, "future", kind="plan", expires="2099-01-01")
    old = PN.stale(tmp_path, dt.date(2026, 6, 1))
    assert [(p["id"], why) for p, why in old] == [(1, "expired 2026-01-01"), (2, "idea #1 done")]
    assert PN.brief_line(tmp_path).startswith("Pins to renew or remove (2)") and "`kgkit pin rm 1 2`" in PN.brief_line(
        tmp_path)


def test_render_replaces_the_block_inserts_it_or_adds_the_section(tmp_path):
    _ws(tmp_path)
    PN.add(tmp_path, "Folds are frozen", kind="gotcha")
    blk = PN.block(tmp_path)
    assert blk.splitlines()[1] == "- #1 [gotcha] Folds are frozen"
    with_block = "# r\n## Current state\nrules\n\n" + PN.BEGIN + "\n- old\n" + PN.END + "\n## Commands\n- x\n"
    assert PN.rendered(with_block, blk) == "# r\n## Current state\nrules\n\n" + blk + "\n## Commands\n- x\n"
    no_block = "# r\n## Current state\nrules\n- hand line\n\n## Commands\n- x\n"
    out = PN.rendered(no_block, blk)
    assert out == "# r\n## Current state\nrules\n- hand line\n\n" + blk + "\n\n## Commands\n- x\n"
    assert PN.rendered(out, blk) == out  # idempotent
    assert PN.rendered("# r\n", blk) == "# r\n\n## Current state\n\n" + blk + "\n"


def test_render_writes_claude_md_keeping_line_endings(tmp_path):
    _ws(tmp_path)
    assert PN.render(tmp_path) is None  # no CLAUDE.md: nothing is created
    (tmp_path / "CLAUDE.md").write_bytes(b"# r\r\n## Current state\r\nrules\r\n")
    PN.add(tmp_path, "Folds are frozen")
    PN.render(tmp_path)
    raw = (tmp_path / "CLAUDE.md").read_bytes()
    assert b"- #1 [gotcha] Folds are frozen\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")


def test_import_proposes_pins_from_hand_written_lines(tmp_path):
    _ws(tmp_path)
    (tmp_path / "CLAUDE.md").write_text(
        "## Current state\nrules\n\n- Submitting (user, 2026-12-03): every validated candidate. Then more\n"
        "  detail on a second line.\n- Running (12-12): #100 outside readers.\n- Local box: 15 GB RAM, no GPU.\n"
        + PN.BEGIN + "\n- #1 [gotcha] kept\n" + PN.END + "\n## Next\n- not this\n")
    props = PN.proposals(tmp_path)
    assert props == ['kgkit pin add "Submitting (user, 2026-12-03): every validated candidate." --kind policy',
                     'kgkit pin add "Running (12-12): #100 outside readers." --kind plan',
                     'kgkit pin add "Local box: 15 GB RAM, no GPU." --kind gotcha']


def test_cli_round_trip_renders_claude_md(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--dir", str(tmp_path), "--metric", "auc"])
    capsys.readouterr()
    cli.main(["pin", "add", "Submit", "without", "asking", "--kind", "policy", "--by", "user"])
    out = capsys.readouterr().out
    assert out.startswith("#1 [policy, by user] Submit without asking") and "rendered 1 pin(s) into CLAUDE.md" in out
    text = (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert "- #1 [policy, by user] Submit without asking" in text and "no pins yet" not in text
    assert LY.claude_md_line(tmp_path) == ""
    cli.main(["pin", "list"])
    assert "#1 [policy" in capsys.readouterr().out
    cli.main(["pin", "rm", "1"])
    assert "removed #1" in capsys.readouterr().out
    assert "no pins yet" in (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["pin", "add", "x" * 200])
    assert SE.search(tmp_path, "submit", kinds=["pin"]) == []


def test_a_full_set_of_pins_fits_the_current_state_limit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(["init", "demo", "--dir", str(tmp_path), "--metric", "auc"])
    for i in range(PN.MAX_PINS):
        PN.add(tmp_path, (f"{i:02d} " + "a pin as long as they get, a rule with its numbers and its reason " * 2)[:120],
               kind="plan", expires="2099-01-01", idea=100 + i)
    PN.render(tmp_path)
    assert LY.claude_md_size(tmp_path)["state_bytes"] <= LY.STATE_MAX_BYTES and LY.claude_md_line(tmp_path) == ""
    assert [d["kind"] for d in SE.search(tmp_path, "rule numbers reason")][:1] == ["pin"]


def test_session_brief_names_stale_pins(plugin_root, tmp_path):
    _ws(tmp_path)
    PN.add(tmp_path, "old plan", kind="plan", expires="2020-01-01")
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")],
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(tmp_path)}),
                       capture_output=True, text=True, timeout=60, env=dict(os.environ))
    ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
    assert re.search(r"Pins to renew or remove \(1\): #1 expired 2020-01-01", ctx)
