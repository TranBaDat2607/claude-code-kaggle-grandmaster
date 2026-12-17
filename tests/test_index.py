"""kgkit.index: the SQLite FTS5 index behind kgkit search, a cache that is rebuilt when a record changes."""

import json
import sys

import pytest

from kgkit import backlog as B
from kgkit import findings as F
from kgkit import index as IX
from kgkit import notes as N
from kgkit import search as SE
from kgkit import state as S

try:
    import sqlite3

    con = sqlite3.connect(":memory:")
    con.execute("CREATE VIRTUAL TABLE t USING fts5(a)")
    con.close()
    FTS5 = True
except Exception:  # noqa: BLE001
    FTS5 = False

needs_fts5 = pytest.mark.skipif(not FTS5, reason="this Python's SQLite has no FTS5")


def _ws(root):
    S.CompetitionState(slug="demo", metric="auc").save(root)
    recs = [{"id": f"{k:04d}_r{k}", "cv": 0.7 + k / 1000, "decision": "discard" if k % 3 else "keep",
             "decision_note": f"Run {k}: " + ("pseudo labels on test rows" if k % 4 == 0 else "count encoding")}
            for k in range(1, 40)]
    (root / ".kaggle-gm" / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    bl = B.Backlog(root)
    bl.add("Pseudo labels from the blend", status="dropped", result="hurt every fold")
    bl.add("Target encoding of city")
    F.add(root, "Do pseudo labels drift on rare classes?")
    return root


@needs_fts5
def test_index_answers_like_the_scan(tmp_path):
    _ws(tmp_path)
    for q, kw in [("pseudo labels", {}), ("encoding", {"kinds": ["idea"]}), ("pseudo", {"closed": True})]:
        got = SE.search(tmp_path, q, **kw)
        scan = SE.search(tmp_path, q, index=False, **kw)
        assert IX.path(tmp_path).is_file()
        assert {(d["kind"], d["id"]) for d in got} == {(d["kind"], d["id"]) for d in scan}
        # FTS5's BM25 weighs rare words a little differently: near ties may swap, the best stay near the top
        assert got[0]["line"] in [d["line"] for d in scan[:3]] and all(set(d) >= {"kind", "id", "line", "closed"} for d in got)
    assert all(d["closed"] for d in SE.search(tmp_path, "pseudo", closed=True))
    assert len(SE.search(tmp_path, "pseudo labels", n=3)) == 3


@needs_fts5
def test_rebuilt_when_a_record_changes_and_not_otherwise(tmp_path):
    _ws(tmp_path)
    assert SE.search(tmp_path, "sinkhorn") == []
    p = IX.path(tmp_path)
    first = p.stat().st_mtime_ns
    SE.search(tmp_path, "pseudo")
    assert p.stat().st_mtime_ns == first  # nothing changed: read, not rebuilt
    N.add(tmp_path, "Sinkhorn balancing was tried by hand")
    assert [d["line"][:7] for d in SE.search(tmp_path, "sinkhorn")] == ["note #1"]
    assert (p.parent / ".gitignore").read_text() == "*\n"  # a cache: never committed


@needs_fts5
def test_broken_or_odd_input_falls_back_or_rebuilds(tmp_path, monkeypatch):
    _ws(tmp_path)
    p = IX.path(tmp_path)
    p.write_bytes(b"not a database")
    assert SE.search(tmp_path, "pseudo")  # rebuilt over the broken file
    assert IX.query(tmp_path, 'pseudo" OR NEAR( AND -"x') is not None  # FTS syntax in a query is only words
    assert IX.query(tmp_path, "!!! ??") == []
    monkeypatch.setenv("KGKIT_NO_INDEX", "1")
    assert IX.query(tmp_path, "pseudo") is None and SE.search(tmp_path, "pseudo")


def test_without_sqlite_search_scans(tmp_path, monkeypatch):
    _ws(tmp_path)
    monkeypatch.setitem(sys.modules, "sqlite3", None)  # a Python built without it
    assert IX.query(tmp_path, "pseudo") is None
    assert [d["kind"] for d in SE.search(tmp_path, "pseudo labels")][:1] in (["idea"], ["finding"], ["exp"])
    assert not list(IX.path(tmp_path).parent.glob("*.tmp"))


def test_no_workspace_no_cache(tmp_path):
    assert IX.query(tmp_path, "pseudo") is None and not (tmp_path / ".kaggle-gm").exists()
