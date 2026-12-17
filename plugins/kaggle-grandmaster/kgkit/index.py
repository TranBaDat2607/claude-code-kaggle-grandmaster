"""A search index kept beside the records: SQLite FTS5 in ``.kaggle-gm/cache/`` (docs/design: tracking at scale).

``kgkit search`` reads every finding, idea, experiment, phase, pin and note and ranks them: fine at hundreds of
records, slow at tens of thousands. The index holds the same documents (``kgkit.search.documents``), with their
words already split, and answers the query with FTS5's BM25 (headline weighted twice, as the scan does). It is
rebuilt whole when one of the files it was built from changed (size or modification time), when kgkit's version
changed, or on a new day (a pin's expiry is in its line); a stale index is never read.

It is a cache: ``.kaggle-gm/cache/`` ignores itself in git, deleting it loses nothing, and every failure (no
sqlite3 module, an SQLite without FTS5, a locked or broken file) returns None so the caller scans instead.
``KGKIT_NO_INDEX=1`` turns it off.

Standard library only (sqlite3 is in it, and optional).
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from . import state as S

NAME = "search.sqlite"
SCHEMA = 1
# The files the search documents are made from (kgkit.search's providers): a change to any of them rebuilds.
SOURCES = ("ledger.jsonl", "backlog.json", "findings.jsonl", "phases.jsonl", "pins.jsonl", "notes.jsonl",
           "challenges.jsonl", "competition.json")
HEADLINE_WEIGHT = 2.0


def path(root) -> Path:
    return S.cache_dir(root) / NAME


def signature(root) -> str:
    """What the index was built from: kgkit's version, the day, each source file's size and mtime."""
    from . import __version__

    d = Path(root) / S.STATE_DIR
    files = {}
    for name in SOURCES:
        try:
            st = (d / name).stat()
            files[name] = [st.st_size, st.st_mtime_ns]
        except OSError:
            files[name] = None
    return json.dumps({"schema": SCHEMA, "version": __version__, "day": dt.date.today().isoformat(),
                       "files": files}, sort_keys=True)


def _connect(p: Path):
    import sqlite3

    con = sqlite3.connect(str(p), timeout=2)
    try:
        con.execute("PRAGMA journal_mode=OFF")
    except Exception:
        con.close()  # a broken file: close it, or Windows keeps it open and the rebuild cannot replace it
        raise
    return con


def build(root, sig: str | None = None) -> Path:
    """Write the index from the documents (to a temporary file, then put in place). Raises when SQLite cannot."""
    from . import search as SE

    p = path(root)
    tmp = p.with_name(f"{NAME}.{os.getpid()}.tmp")
    tmp.unlink(missing_ok=True)
    sig = sig or signature(root)
    con = _connect(tmp)
    try:
        con.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)")
        con.execute("CREATE VIRTUAL TABLE docs USING fts5(headline, body, kind UNINDEXED, id UNINDEXED, "
                    "closed UNINDEXED, line UNINDEXED, tokenize='unicode61')")
        rows = [(" ".join(SE.words(d.get("headline"))), " ".join(SE.words(d.get("body"))), d["kind"], str(d["id"]),
                 1 if d.get("closed") else 0, d["line"]) for d in SE.documents(root)]
        con.executemany("INSERT INTO docs VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.execute("INSERT INTO meta VALUES ('signature', ?)", (sig,))
        con.commit()
    finally:
        con.close()
    os.replace(tmp, p)
    return p


def _fresh(root) -> Path | None:
    """The index, rebuilt first when stale; None when it cannot be used."""
    if os.environ.get("KGKIT_NO_INDEX") or not (Path(root) / S.STATE_DIR).is_dir():
        return None  # turned off, or no workspace here: never make a .kaggle-gm/ for a cache
    p = path(root)
    sig = signature(root)
    try:
        con = _connect(p) if p.is_file() else None
        if con is not None:
            try:
                row = con.execute("SELECT v FROM meta WHERE k = 'signature'").fetchone()
            finally:
                con.close()
            if row and row[0] == sig:
                return p
    except Exception:  # noqa: BLE001 - a broken file: build it again below
        pass
    try:
        return build(root, sig)
    except Exception:  # noqa: BLE001 - a cache: no sqlite3, no FTS5, a locked file -> scan instead
        for leftover in p.parent.glob(f"{NAME}.{os.getpid()}.tmp"):
            leftover.unlink(missing_ok=True)
        return None


def query(root, text: str, kinds=None, closed: bool = False, n: int | None = None) -> list[dict] | None:
    """The documents matching ``text``, best first, as ``kgkit.search.search`` returns them; None when the index
    cannot answer (the caller scans)."""
    from . import search as SE

    q = list(dict.fromkeys(SE.words(text)))
    if not q:
        return []
    p = _fresh(root)
    if p is None:
        return None
    where, args = ["docs MATCH ?"], [" OR ".join(f'"{w}"' for w in q)]  # words() leaves [a-z0-9] only: no quoting
    if kinds:
        where.append(f"kind IN ({', '.join('?' * len(kinds))})")
        args += list(kinds)
    if closed:
        where.append("closed = 1")
    sql = (f"SELECT kind, id, headline, closed, line FROM docs WHERE {' AND '.join(where)} "
           f"ORDER BY bm25(docs, {HEADLINE_WEIGHT}, 1.0), kind, id" + (" LIMIT ?" if n else ""))
    if n:
        args.append(int(n))
    try:
        con = _connect(p)
        try:
            rows = con.execute(sql, args).fetchall()
        finally:
            con.close()
    except Exception:  # noqa: BLE001 - see _fresh
        return None
    return [{"kind": k, "id": i, "headline": h, "closed": bool(c), "line": line} for k, i, h, c, line in rows]
