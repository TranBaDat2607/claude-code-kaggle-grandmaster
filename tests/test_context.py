"""kgkit context: what one task needs from everything tracked, in a few KB."""

import json

import pytest

from kgkit import backlog as B
from kgkit import cli
from kgkit import context as CX
from kgkit import findings as F
from kgkit import pins as PN
from kgkit import state as S


def _ws(root):
    S.CompetitionState(slug="demo", metric="auc", deadline="2099-01-01", phase="features").save(root)
    recs = [
        {"id": "0001_base", "cv": 0.70, "decision": "baseline", "phase": "baselines", "decision_seq": 1,
         "decision_note": "first baseline"},
        {"id": "0002_te", "cv": 0.72, "decision": "keep", "phase": "features", "parent": "0001_base",
         "decision_seq": 2, "decision_note": "Target encoding of city helps. Paired +0.02."},
        {"id": "0003_pl", "cv": 0.71, "decision": "discard", "phase": "features", "parent": "0002_te",
         "decision_seq": 3, "decision_note": "Pseudo labels on test rows hurt every fold."},
    ]
    (root / ".kaggle-gm" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    bl = B.Backlog(root)
    bl.add("Pseudo labels from the blend on test rows", evidence="confident test rows", status="dropped",
           result="0003 discard: hurt every fold")
    bl.set(1, exp="0003")
    bl.add("Pseudo labels with a stricter threshold on test rows")
    bl.add("Count encoding of city")
    F.add(root, "Are test rows from the same cities?", idea=2)
    F.add(root, "Pseudo labels drift on the rare classes", kind="finding", status="confirmed")
    PN.add(root, "Never submit without asking", kind="policy", by="user")
    PN.add(root, "Use 5 folds", kind="gotcha")
    return root


def test_idea_pack_has_the_idea_runs_findings_closed_and_policies(tmp_path):
    _ws(tmp_path)
    out = CX.idea_pack(tmp_path, 1)
    assert out.splitlines()[0] == "Idea #1:" and "result: 0003 discard" in out
    assert "Runs on it (and their parents):\n  0003_pl [discard; CV 0.71000] Pseudo labels on test rows hurt every fold." in out
    assert "    parent 0002_te [keep" in out and "parent 0001_base" in out
    assert "User's standing decisions:\n  #1 [policy, by user] Never submit without asking" in out
    assert "Use 5 folds" not in out  # gotchas are in CLAUDE.md already
    two = CX.idea_pack(tmp_path, 2)
    assert "Findings (linked, then related):\n  #1 [open; idea #2] Are test rows" in two
    assert "Closed nearby" in two and "idea #1 [dropped]" in two and "exp 0003_pl" in two
    with pytest.raises(KeyError):
        CX.idea_pack(tmp_path, 9)


def test_phase_and_ideas_packs(tmp_path):
    _ws(tmp_path)
    now = CX.phase_pack(tmp_path)
    assert now.startswith("Now:\n  demo: metric auc") and 'P2 "features" 0002..0003' in now
    assert "Closed phases, latest first:\n  P1 \"baselines\"" in now and "Top ideas:" in now and "Pins:" in now
    assert "Recent decisions:\n  0003_pl" in now
    ideas = CX.ideas_pack(tmp_path)
    assert "Open questions, then confirmed findings no idea uses yet:\n  #1 [open" in ideas
    assert "#1 [dropped] Pseudo labels from the blend on test rows => 0003 discard: hurt every fold" in ideas
    assert "`kgkit search <its words> --closed`" in ideas


def test_packs_stay_within_their_budget(tmp_path):
    _ws(tmp_path)
    bl = B.Backlog(tmp_path)
    for k in range(300):
        bl.add(f"Idea {k} on pseudo labels and city encodings " * 3, evidence="e" * 300, status="dropped",
               result="r" * 300)
        F.add(tmp_path, f"Question {k} about pseudo labels in the city slice " * 3, evidence="x" * 500)
    for fn in (lambda: CX.idea_pack(tmp_path, 2), lambda: CX.phase_pack(tmp_path), lambda: CX.ideas_pack(tmp_path)):
        out = fn()
        assert len(out.encode()) <= CX.BUDGET + 200, len(out.encode())
        assert "more" in out
    assert len(CX.phase_pack(tmp_path, budget=1500).encode()) <= 1700


def test_cli(tmp_path, monkeypatch, capsys):
    _ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    cli.main(["context", "1"])
    assert capsys.readouterr().out.startswith("Idea #1:")
    cli.main(["context"])
    assert capsys.readouterr().out.startswith("Now:")
    cli.main(["context", "--now"])
    assert capsys.readouterr().out.startswith("Now:")
    cli.main(["context", "--ideas"])
    assert capsys.readouterr().out.startswith("Open questions")
    for bad in (["context", "9"], ["context", "1", "--ideas"]):
        with pytest.raises(SystemExit):
            cli.main(bad)
