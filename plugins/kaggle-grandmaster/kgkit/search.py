"""Ask, don't read: one search over everything the workspace tracks, with a short, capped answer.

"Did we already try X?", "what did the data say about Y?", "why was Z dropped?": instead of reading every finding,
idea and experiment into the context, `kgkit search` ranks them against the question and prints the best few, one
line each. ``kgkit backlog add`` and ``kgkit findings add`` run the same search on what they record and print the
closest records already there, so nothing is proposed or asked twice without anyone reading the whole list.

    kgkit search "two epoch warm-up"              # every kind, best first
    kgkit search GLM cover --kind idea,finding    # some kinds
    kgkit search pseudo labels --closed           # only what was closed: discarded runs, done/dropped ideas, refuted

A document is one record: an experiment (``exp 0140``), a backlog idea (``idea #118``), a finding (``finding #34``),
a phase card, a pin, a note. Its words are ranked with BM25, the headline's twice. Nothing here writes a record;
the answer comes from an index in .kaggle-gm/cache/ (``kgkit.index``, rebuilt when a record changed) when SQLite has
FTS5, else from reading every record.

Standard library only: the hooks import modules that use it.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from . import state as S
from . import textcap as TC

SEARCH_BYTES = 2000
SIMILAR_COVERAGE = 0.5  # share of the query's (idf-weighted) words a record must have to count as similar
KINDS = ("exp", "idea", "finding", "phase", "pin", "note")
_STOP = frozenset("the and for with from that this are was were has have not but its into over per via any all "
                  "than then them they their our you your can could would should will what when which who how why "
                  "does did done one two use used using more less most also only just about after before same "
                  "each other such may might".split())


# ------------------------------------------------------------------------------------------------- documents
def words(text) -> list[str]:
    """The content words of a text in order (lower case, 3+ characters or digits, no stop words, a plural 's'
    dropped), for matching. Ids like 0140 and names like q38r stay whole."""
    out = []
    for w in re.findall(r"[a-z0-9]+", str(text or "").lower()):
        if (len(w) < 3 and not w.isdigit()) or w in _STOP:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def _jsonl(p: Path) -> list[dict]:
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if isinstance(d, dict):
            out.append(d)
    return out


def ledger_records(root) -> list[dict]:
    """The ledger's records, read as plain JSON (no numpy: hooks call this)."""
    return _jsonl(Path(root) / S.STATE_DIR / "ledger.jsonl")


def exp_headline(r: dict) -> str:
    """An experiment's headline: its own, else the first sentence of why it was decided, else of its notes."""
    return TC.sentence(r.get("headline") or r.get("decision_note") or r.get("notes") or r.get("name") or "")


def _cv(r: dict) -> str:
    return f"CV {r['cv']:.5f}" if isinstance(r.get("cv"), (int, float)) else "CV ?"


def _exp_docs(root) -> list[dict]:
    out = []
    for r in ledger_records(root):
        if not r.get("id"):
            continue
        dec = r.get("decision") or "undecided"
        out.append({"kind": "exp", "id": r["id"], "headline": exp_headline(r),
                    "body": " ".join(str(r.get(k) or "") for k in ("id", "name", "notes", "decision_note", "phase",
                                                                     "model")),
                    "closed": dec == "discard",
                    "line": f"exp {r['id']} [{dec}; {_cv(r)}] {exp_headline(r)}"})
    return out


def _idea_docs(root) -> list[dict]:
    from . import backlog as B

    out = []
    for i in B.Backlog(root).items():
        status = i.get("status") or "?"
        res = TC.sentence(i.get("result") or "", 80)
        out.append({"kind": "idea", "id": str(i["id"]), "headline": TC.cut(i.get("idea") or ""),
                    "body": " ".join(str(i.get(k) or "") for k in ("evidence", "source", "result", "first_experiment")),
                    "closed": status in ("done", "dropped"),
                    "line": f"idea #{i['id']} [{status}] {TC.cut(i.get('idea') or '')}" + (f" => {res}" if res else "")})
    return out


def _finding_docs(root) -> list[dict]:
    from . import findings as F

    return [{"kind": "finding", "id": str(i["id"]), "headline": TC.cut(i.get("text") or ""),
             "body": " ".join(str(i.get(k) or "") for k in ("answer", "evidence", "script", "lens")),
             "closed": i.get("status") == "refuted", "line": "finding " + F.short(i)}
            for i in F.items(root)]


# kind -> function(root) -> documents. Later modules (phase cards, pins, notes) add theirs with `provider`.
PROVIDERS: dict = {"exp": _exp_docs, "idea": _idea_docs, "finding": _finding_docs}


def provider(kind: str):
    """Register ``fn(root) -> [doc]`` as the documents of ``kind``."""
    def deco(fn):
        PROVIDERS[kind] = fn
        return fn
    return deco


def _load_providers() -> None:
    for mod in ("phasecard", "pins", "notes"):  # each registers its kind on import
        try:
            __import__(f"{__package__}.{mod}")
        except ImportError:
            pass


def documents(root, kinds=None) -> list[dict]:
    """Every document of ``kinds`` (all when None); a kind whose files are unreadable gives none."""
    _load_providers()
    out = []
    for kind, fn in PROVIDERS.items():
        if kinds and kind not in kinds:
            continue
        try:
            out.extend(fn(root))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


# ------------------------------------------------------------------------------------------------- ranking
def rank(docs: list[dict], query: str, k1: float = 1.2, b: float = 0.75) -> list[tuple[float, float, dict]]:
    """``[(score, coverage, doc)]`` best first, for the docs sharing a word with ``query``: BM25 over headline (twice)
    and body; coverage is the share of the query's idf mass the doc has."""
    q = list(dict.fromkeys(words(query)))
    if not q or not docs:
        return []
    toks = [words(d.get("headline")) * 2 + words(d.get("body")) for d in docs]
    n = len(docs)
    avg = sum(len(t) for t in toks) / n or 1.0
    df = {w: sum(1 for t in toks if w in t) for w in q}
    idf = {w: math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) for w in q}
    total = sum(idf.values()) or 1.0
    out = []
    for d, t in zip(docs, toks):
        tf = {w: t.count(w) for w in q}
        hit = [w for w in q if tf[w]]
        if not hit:
            continue
        score = sum(idf[w] * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg)) for w in hit)
        out.append((score, sum(idf[w] for w in hit) / total, d))
    out.sort(key=lambda x: (-x[0], x[2]["kind"], x[2]["id"]))
    return out


def search(root, query: str, kinds=None, closed: bool = False, n: int | None = None,
           index: bool = True) -> list[dict]:
    """The documents that match ``query``, best first (only closed ones with ``closed``): from the SQLite index
    (``kgkit.index``) when it can answer, else by reading every record."""
    if index:
        try:
            from . import index as IX

            hits = IX.query(root, query, kinds=kinds, closed=closed, n=n)
        except ImportError:  # pragma: no cover
            hits = None
        if hits is not None:
            return hits
    docs = [d for d in documents(root, kinds) if d.get("closed") or not closed]
    hits = [d for _, _, d in rank(docs, query)]
    return hits[:n] if n else hits


def similar(root, text: str, kinds=None, n: int = 3, skip: tuple = ()) -> list[dict]:
    """The records closest to ``text`` that share most of its words (coverage >= SIMILAR_COVERAGE): what a new idea
    or question may repeat. ``skip``: (kind, id) pairs to leave out (the record just added)."""
    docs = [d for d in documents(root, kinds) if (d["kind"], d["id"]) not in set(skip)]
    return [d for _, cov, d in rank(docs, text) if cov >= SIMILAR_COVERAGE][:n]


def similar_lines(root, text: str, kinds=None, skip: tuple = ()) -> list[str]:
    """The lines `add` prints after recording ``text``: the closest records already there, or nothing."""
    try:
        found = similar(root, text, kinds, skip=skip)
    except Exception:  # noqa: BLE001 - a note, never a failure of the add
        return []
    if not found:
        return []
    return (["similar records already there (`kgkit search` for more; say why this one differs, or drop it):"]
            + [f"  {d['line']}" for d in found])


def cli_search(a) -> None:
    root = S.find_root() or Path.cwd()
    query = " ".join(a.terms)
    kinds = [k.strip() for k in (a.kind or "").split(",") if k.strip()] or None
    bad = [k for k in kinds or [] if k not in KINDS]
    if bad:
        raise SystemExit(f"search: --kind takes {', '.join(KINDS)}, not {', '.join(bad)}")
    hits = search(root, query, kinds=kinds, closed=a.closed)
    if not hits:
        print(f"nothing matches {query!r}" + (" among closed records" if a.closed else ""))
        return
    again = (f"kgkit search {query}" + (f" --kind {a.kind}" if a.kind else "") + (" --closed" if a.closed else "")
             + f" -n {len(hits)}")
    lines = [d["line"] for d in hits[: a.n]] if a.n else TC.fit([d["line"] for d in hits], SEARCH_BYTES, more=again)
    if a.n and len(hits) > a.n:
        lines.append(f"... {len(hits) - a.n} more: `{again}`.")
    print("\n".join(lines))
