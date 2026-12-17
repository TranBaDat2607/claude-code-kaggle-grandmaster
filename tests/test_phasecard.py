"""kgkit.phasecard: a closed phase in a few lines, computed from the ledger and the backlog, plus its stored lesson."""

import json
import os
import subprocess
import sys

import pytest

from kgkit import backlog as B
from kgkit import cli
from kgkit import phasecard as PC
from kgkit import search as SE
from kgkit import state as S


def _ws(root, phase="stacking"):
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01", phase=phase).save(root)
    recs = [
        {"id": "0001_base", "cv": 0.70, "decision": "baseline", "phase": "baselines", "time": "2026-11-01T10:00:00",
         "decision_note": "first baseline"},
        {"id": "0002_te", "cv": 0.72, "decision": "keep", "phase": "features", "time": "2026-11-02T10:00:00",
         "decision_note": "Target encoding of city helps. Paired +0.02, 5/5."},
        {"id": "0003_pl", "cv": 0.71, "decision": "discard", "phase": "features", "time": "2026-11-03T10:00:00",
         "decision_note": "Pseudo labels hurt."},
        {"id": "0004_dart", "cv": 0.73, "decision": "keep", "phase": "features", "time": "2026-11-04T10:00:00"},
        {"id": "0005_stack", "cv": 0.74, "decision": "keep", "phase": "stacking", "time": "2026-11-05T10:00:00"},
    ]
    (root / ".kaggle-gm" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    bl = B.Backlog(root)
    bl.add("Pseudo labels from the blend", status="dropped")
    bl.set(1, exp="0003")
    bl.add("Stacking of everything")
    return root


def test_cards_are_computed_from_the_ledger_and_the_backlog(tmp_path):
    _ws(tmp_path)
    cs, current = PC.cards(tmp_path)
    assert current == "stacking" and [c["name"] for c in cs] == ["baselines", "features", "stacking"]
    f = cs[1]
    assert (f["number"], f["n"], f["first_id"], f["last_id"]) == (2, 3, "0002", "0004")
    assert f["best"] == "0004 CV 0.73000" and f["start"] == "0002 CV 0.72000" and f["dates"] == "2026-11-02..2026-11-04"
    assert f["worked"][0].startswith("0004") and f["worked"][1] == "0002 Target encoding of city helps."
    assert f["closed"] == ["#1 Pseudo labels from the blend (dropped)"] and f["discarded"] == 1
    text = "\n".join(PC.lines(f))
    assert text.startswith('P2 "features" 0002..0004, 3 records') and "closed: #1" in text and "lesson" not in text


def test_lessons_are_one_sentence_and_the_last_one_counts(tmp_path):
    _ws(tmp_path)
    PC.set_lesson(tmp_path, "features", "Encodings beat new models here.")
    PC.set_lesson(tmp_path, "features", "Encodings  beat\nnew models.")
    assert PC.lessons(tmp_path) == {"features": "Encodings beat new models."}
    assert PC.find(tmp_path, "P2")["lesson"] == "Encodings beat new models."
    assert PC.find(tmp_path, "2")["name"] == PC.find(tmp_path, "features")["name"] == "features"
    assert PC.find(tmp_path, "P9") is None
    with pytest.raises(ValueError):
        PC.set_lesson(tmp_path, "features", "x" * (PC.LESSON_MAX + 1))


def test_brief_lists_closed_phases_only_the_latest(tmp_path):
    _ws(tmp_path)
    lines = PC.brief_lines(tmp_path)
    assert lines[0].startswith("Closed phases") and len(lines) == 3
    assert lines[1].startswith('  - P1 "baselines"') and lines[2].startswith('  - P2 "features"')
    recs = [{"id": f"{i:04d}_x", "cv": 0.7, "decision": "keep", "phase": f"p{i}"} for i in range(1, 20)]
    (tmp_path / ".kaggle-gm" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    lines = PC.brief_lines(tmp_path)
    assert len(lines) == 1 + PC.BRIEF_PHASES and "13 older not shown" in lines[0]


def test_search_finds_phases_by_lesson_and_what_worked(tmp_path):
    _ws(tmp_path)
    PC.set_lesson(tmp_path, "features", "Encodings beat new models.")
    hits = SE.search(tmp_path, "encodings", kinds=["phase"])
    assert [d["id"] for d in hits] == ["P2"] and hits[0]["closed"]


def test_cli_phase_closes_with_a_lesson_and_card_shows_it(tmp_path, monkeypatch, capsys):
    _ws(tmp_path, phase="features")
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "phase", "stacking", "--lesson", "Encodings beat new models."])
    out = capsys.readouterr().out
    assert "phase is now 'stacking'" in out and 'closed phase:\n  P2 "features"' in out and "lesson: Encodings" in out
    cli.main(["ledger", "card"])
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith('P3 "stacking"') and out[0].endswith("<- current") and "lesson: Encodings" in out[1]
    cli.main(["ledger", "card", "P1", "--lesson", "Freeze folds first."])
    assert "lesson: Freeze folds first." in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(["ledger", "card", "nope"])
    with pytest.raises(SystemExit):
        cli.main(["ledger", "phase", "stacking", "--lesson", "x"])  # nothing is being closed


def test_session_brief_shows_the_closed_phases(plugin_root, tmp_path):
    _ws(tmp_path)
    r = subprocess.run([sys.executable, str(plugin_root / "hooks" / "session_start.py")],
                       input=json.dumps({"hook_event_name": "SessionStart", "cwd": str(tmp_path)}),
                       capture_output=True, text=True, timeout=60, env=dict(os.environ))
    ctx = json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]
    assert 'P2 "features" 0002..0004 (3); best 0004 CV 0.73000' in ctx
