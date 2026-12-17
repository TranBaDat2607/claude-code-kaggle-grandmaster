"""kgkit note / journal: the narrative as records kgkit keeps, the journal generated from them."""

import json

import pytest

from kgkit import backlog as B
from kgkit import cli
from kgkit import findings as F
from kgkit import notes as N
from kgkit import phasecard as PC
from kgkit import search as SE
from kgkit import state as S
from kgkit import textcap as TC


def _ws(root):
    S.CompetitionState(slug="demo", metric="auc").save(root)
    recs = [
        {"id": "0001_base", "cv": 0.70, "decision": "baseline", "phase": "baselines", "time": "2026-12-01T10:00:00",
         "decided_at": "2026-12-01T11:00:00", "decision_note": "First baseline."},
        {"id": "0002_te", "cv": 0.72, "decision": "keep", "phase": "features", "parent": "0001_base",
         "time": "2026-12-03T09:00:00", "decided_at": "2026-12-03T12:30:00",
         "decision_note": "Target encoding of city helps. Paired +0.02 5/5."},
        {"id": "0003_pl", "cv": 0.71, "phase": "features", "time": "2026-12-04T09:00:00"},
    ]
    (root / ".kaggle-gm" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (root / ".kaggle-gm" / "submissions.jsonl").write_text(json.dumps(
        {"time_utc": "2026-12-03T13:00:00Z", "exp_id": "0002_te", "message": "te v1"}) + "\n")
    return root


def test_note_add_refuses_long_and_feeds_search(tmp_path):
    _ws(tmp_path)
    n = N.add(tmp_path, "User wants a solid  silver, solo", by="user")
    assert n["id"] == 1 and n["text"] == "User wants a solid silver, solo"
    assert N.add(tmp_path, "second")["id"] == 2
    with pytest.raises(ValueError, match="at most 120"):
        N.add(tmp_path, "x" * 121)
    with pytest.raises(ValueError):
        N.add(tmp_path, "  ")
    hits = SE.search(tmp_path, "solid silver", kinds=["note"])
    assert hits and hits[0]["line"].startswith("note #1 (")


def test_journal_digest_by_day_newest_first(tmp_path):
    _ws(tmp_path)
    PC.set_lesson(tmp_path, "baselines", "Linear models cap at 0.70")
    B.Backlog(tmp_path).add("Count encoding of city")
    F.add(tmp_path, "Are test rows from the same cities?")
    N.add(tmp_path, "User chose AUC over speed")
    lines = N.digest(tmp_path)
    days = [x for x in lines if x.startswith("## ")]
    assert days == sorted(days, reverse=True) and "## 2026-12-03" in days and "## 2026-12-01" in days
    body = "\n".join(lines)
    assert "- 12:30 keep 0002_te CV 0.72000: Target encoding of city helps." in body
    assert "- 13:00 submitted 0002_te: te v1" in body
    assert 'phase "features" started' in body and "lesson of \"baselines\": Linear models cap at 0.70" in body
    assert "idea #1 added: Count encoding of city" in body and "finding #1 asked" in body
    assert "note: User chose AUC over speed" in body
    assert "0003_pl" not in body  # undecided: not an event yet
    since = "\n".join(N.digest(tmp_path, since="2026-12-02"))
    assert "2026-12-01" not in since and "2026-12-03" in since
    assert N.digest(tmp_path, since="2099-01-01") == ["nothing recorded since 2099-01-01"]
    p1 = "\n".join(N.digest(tmp_path, phase="P1"))
    assert "0001_base" in p1 and "0002_te" not in p1
    with pytest.raises(ValueError):
        N.digest(tmp_path, phase="P9")


def test_journal_is_capped(tmp_path):
    _ws(tmp_path)
    for k in range(300):
        N.add(tmp_path, f"note {k} " + "w" * 100)
    out = N.digest(tmp_path)
    assert TC.size(out) <= TC.LIST_BYTES + 200 and "kgkit journal --since" in out[-1]
    assert len(N.digest(tmp_path, budget=None)) > 300


def test_since_date():
    import datetime as dt

    assert N.since_date("3d", today=dt.date(2026, 12, 17)) == "2026-12-14"
    assert N.since_date("2026-12-01") == "2026-12-01" and N.since_date(None) == ""
    with pytest.raises(ValueError):
        N.since_date("last week")


def test_render_never_overwrites_a_hand_written_journal(tmp_path):
    _ws(tmp_path)
    dest = N.render(tmp_path)
    text = dest.read_text()
    assert text.startswith(N.MARKER + "\n# Journal: demo") and "0002_te" in text
    N.add(tmp_path, "later")
    assert "note: later" in N.render(tmp_path).read_text()  # kgkit's own: rewritten
    dest.write_text("# My journal\n- day 1: notes\n")
    with pytest.raises(ValueError, match="written by hand"):
        N.render(tmp_path)
    assert dest.read_text() == "# My journal\n- day 1: notes\n"
    other = N.render(tmp_path, "reports/journal-kgkit.md")
    assert other.name == "journal-kgkit.md" and dest.read_text().startswith("# My journal")


def test_cli(tmp_path, monkeypatch, capsys):
    _ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    cli.main(["note", "User", "wants", "silver", "--by", "user"])
    assert capsys.readouterr().out == "note #1: User wants silver\n"
    with pytest.raises(SystemExit, match="at most 120"):
        cli.main(["note", "y" * 130])
    cli.main(["journal", "--since", "2026-12-02"])
    out = capsys.readouterr().out
    assert out.startswith("## 2026-12-") and "2026-12-01" not in out
    cli.main(["journal", "--render"])
    assert capsys.readouterr().out == "wrote reports/journal.md\n"
    (tmp_path / "reports" / "journal.md").write_text("mine\n")
    with pytest.raises(SystemExit, match="written by hand"):
        cli.main(["journal", "--render"])


def test_long_notes_warn_but_are_kept(tmp_path, monkeypatch, capsys):
    _ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert TC.long_note("short", "result") == ""
    assert "250 characters" in TC.long_note("z" * 250, "result")
    B.Backlog(tmp_path).add("Count encoding")
    cli.main(["backlog", "set", "1", "--result", "r" * 250])
    out = capsys.readouterr().out
    assert "this result is 250 characters" in out and B.Backlog(tmp_path).items()[0]["result"] == "r" * 250
    cli.main(["ledger", "decide", "0003", "discard", "w" * 230])
    assert "this decision note is 230 characters" in capsys.readouterr().out


def test_ledger_headline_and_backlog_outcome(tmp_path, monkeypatch, capsys):
    _ws(tmp_path)
    monkeypatch.chdir(tmp_path)
    cli.main(["ledger", "headline", "0002", "Target", "encoding", "+0.02"])
    assert capsys.readouterr().out == "0002_te: Target encoding +0.02\n"
    assert "keep 0002_te CV 0.72000: Target encoding +0.02" in "\n".join(N.digest(tmp_path))
    with pytest.raises(SystemExit, match="at most 120"):
        cli.main(["ledger", "headline", "0002", "h" * 121])
    bl = B.Backlog(tmp_path)
    bl.add("Target encoding")
    bl.set(1, exp="0002_te", result="a long hand-written result")
    assert bl.outcome(bl.items()[0]) == "0002 keep +0.0200"
    assert "| 0002 keep +0.0200 |" in bl.table()
    bl.add("No runs yet")
    bl.set(2, result="hand result")
    assert "| hand result |" in bl.table()
