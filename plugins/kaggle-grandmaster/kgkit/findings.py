"""The findings ledger: what the data-detective asked of the data and what it found, ``.kaggle-gm/findings.jsonl``.

The detective investigates on its own schedule (after recon, at a new phase, on a plateau, while a GPU run is in
flight), not from the backlog, so it can find what no idea was looking for. Each question it asks and each finding
it confirms or refutes is recorded here; `/kg-ideas` turns findings into ideas (or rules ideas out), a challenge
cites them, and the validation-auditor's dossier lists them as leads. Nothing is asked twice across sessions.

    kgkit findings add "Is the test split by time?" --lens test-split --implication validation
    kgkit findings set 3 --kind finding --status confirmed --evidence "test dates all after 2021-06" \\
        --script src/eda/dates.py
    kgkit findings set 3 --answer "yes: every test date is after the last train date"
    kgkit findings list [--status open|confirmed|refuted|all] [--search "store|patient"] [--by competition-analyst]
    kgkit findings show 3                  # one item in full: text, answer, evidence, script
    kgkit findings render                  # reports/findings.md

An item: ``id``, ``kind`` (question | finding), ``status`` (open | confirmed | refuted), ``text``, ``evidence``
(numbers and aggregates: the file is committed with ``.kaggle-gm/``, so rows of competition data never go in it),
``answer`` (the result in one sentence, at most 120 characters: what lists print after the question),
``script`` (the reproducible check, under ``src/eda/``), ``implication`` (validation, ideas, audit), ``lens`` (where
the question came from), ``idea`` (a backlog id), ``by`` (who recorded it: recon's leads about the data come
in as open questions ``by competition-analyst``, for the detective to settle), ``at``. The file is append-only: an ``add`` event per item
and a ``set`` event per change, folded on read, so the history of a question stays visible.

A list prints one line per item (the question and its answer, else the evidence cut short) and stops at a byte
budget (``kgkit.textcap``): the file grows with the competition, the context each list costs does not. By default it
shows what still asks for action: the open questions, then the confirmed findings no backlog idea uses yet.
``show`` prints an item in full.

Standard library only: the session hook imports it.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import filelock as FL
from . import state as S
from . import textcap as TC

FILE = "findings.jsonl"
KINDS = ("question", "finding")
STATUSES = ("open", "confirmed", "refuted")
IMPLICATIONS = ("validation", "ideas", "audit")
# where a question came from: how the data was made, how the test (and private) split was drawn, an assumption of
# the pipeline or of an idea, a scan's anomaly, the model used as an instrument (residuals, disagreement), a known
# kind of failure from past competitions
LENSES = ("process", "test-split", "assumption", "scan", "signal", "model", "failure-mode")
EVIDENCE_MAX = 600  # characters: a few numbers and a sentence, never a table of rows
EVIDENCE_LINES = 6
ANSWER_MAX = TC.HEADLINE_CHARS  # characters: the result in one sentence, printed after the question in every list
FIELDS = ("kind", "status", "text", "answer", "evidence", "script", "implication", "lens", "idea", "by")
_STOP = frozenset("the and for with from that this are was were has have not but its into over per via any all "
                  "does did can than then them they there what when which while how why who out off our".split())


def path(root) -> Path:
    return Path(root) / S.STATE_DIR / FILE


def _events(root) -> list[dict]:
    p = path(root)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and isinstance(d.get("id"), int):
            out.append(d)
    return out


def _fold(events: list[dict]) -> dict[int, dict]:
    items: dict[int, dict] = {}
    for e in events:
        op = e.get("op")
        if op == "add" and e["id"] not in items:
            items[e["id"]] = {k: v for k, v in e.items() if k != "op"}
        elif op == "set" and e["id"] in items:
            items[e["id"]].update({k: v for k, v in e.items() if k not in ("op", "id", "at")})
            items[e["id"]]["updated"] = e.get("at", "")
    return items


def _check(fields: dict) -> dict:
    out = {}
    for k, v in fields.items():
        if v is None:
            continue
        if k == "kind" and v not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        if k == "status" and v not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        if k == "lens" and v and v not in LENSES:
            raise ValueError(f"lens must be one of {', '.join(LENSES)}")
        if k == "implication":
            v = [x.strip() for x in (v.split(",") if isinstance(v, str) else v) if x and x.strip()]
            bad = [x for x in v if x not in IMPLICATIONS]
            if bad:
                raise ValueError(f"implication must be among {', '.join(IMPLICATIONS)}, not {', '.join(bad)}")
        if k == "text":
            v = " ".join(str(v).split())
            if not v:
                raise ValueError("a finding needs its text")
        if k == "answer":
            v = " ".join(str(v).split())
            if len(v) > ANSWER_MAX:
                raise ValueError(f"the answer is the result in one sentence (at most {ANSWER_MAX} characters, this "
                                 f"is {len(v)}), printed after the question in every list: put the numbers in "
                                 "--evidence")
        if k == "evidence":
            v = str(v).strip()
            if len(v) > EVIDENCE_MAX or v.count("\n") >= EVIDENCE_LINES:
                raise ValueError(f"evidence holds numbers and aggregates, not data rows (at most {EVIDENCE_MAX} "
                                 f"characters, {EVIDENCE_LINES} lines): the file is committed with .kaggle-gm/; put "
                                 "the rows in the script's output under work/ and cite the counts here")
        if k == "idea":
            v = int(v)
        out[k] = v
    return out


def _append(root, event: dict) -> None:
    p = path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def add(root, text: str, kind: str = "question", status: str = "open", lens: str = "", evidence: str = "",
        script: str = "", implication=(), idea: int | None = None, by: str = "", answer: str = "") -> dict:
    """Record a question (or a finding) and return it with its new id."""
    fields = _check({"kind": kind, "status": status, "text": text, "answer": answer, "evidence": evidence,
                     "script": script,
                     "implication": list(implication) if not isinstance(implication, str) else implication,
                     "lens": lens, "idea": idea, "by": by})
    p = path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with FL.locked(p):
        n = 1 + max((e["id"] for e in _events(root)), default=0)
        item = {"id": n, **{k: fields.get(k, "" if k != "implication" else []) for k in FIELDS},
                "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if item["idea"] == "":
            item["idea"] = None
        _append(root, {"op": "add", **item})
    return item


def update(root, item_id: int, **fields) -> dict:
    """Change an item (fields left out, or None, keep their value); KeyError for an unknown id."""
    unknown = set(fields) - set(FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s): {', '.join(sorted(unknown))}")
    changes = _check(fields)
    p = path(root)
    with FL.locked(p):
        items = _fold(_events(root))
        if int(item_id) not in items:
            raise KeyError(f"no finding #{item_id}")
        if changes:
            _append(root, {"op": "set", "id": int(item_id), **changes, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            items[int(item_id)].update(changes)
    return items[int(item_id)]


def items(root, status: str | None = None, kind: str | None = None) -> list[dict]:
    """Every item, in id order (never raises: [] when there is no file)."""
    try:
        out = sorted(_fold(_events(root)).values(), key=lambda i: i["id"])
    except OSError:
        return []
    return [i for i in out if (status is None or i.get("status") == status) and (kind is None or i.get("kind") == kind)]


def open_on_validation(root) -> str:
    """A note naming the open questions that bear on validation (``kgkit folds`` prints it when it draws the folds),
    or "" when there are none. Never raises."""
    try:
        its = [i for i in items(root, status="open") if "validation" in (i.get("implication") or [])]
    except Exception:  # noqa: BLE001 - a note, never a failure
        return ""
    if not its:
        return ""
    n = len(its)
    return (f"note: {n} open question{'s' if n > 1 else ''} on validation: "
            + "; ".join(f"#{i['id']} {i['text'][:80]}" + (f" (by {i['by']})" if i.get("by") else "") for i in its[:5])
            + (f"; and {n - 5} more" if n > 5 else "")
            + ". Settle each, or say why this scheme can ignore it (`kgkit findings set <id> ...`).")


def search(root, pattern: str) -> list[dict]:
    """Items whose text or evidence matches ``pattern`` (a regex; an invalid one is matched literally)."""
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pattern), re.IGNORECASE)
    return [i for i in items(root) if rx.search(f"{i.get('text', '')} {i.get('evidence', '')}")]


def words(text: str) -> set[str]:
    """The content words of a text, for matching an idea with findings (and with earlier ideas)."""
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if len(w) >= 3 and w not in _STOP}


def related(root, text: str, n: int = 5) -> list[dict]:
    """The items sharing most content words with ``text`` (an idea), best first; refuted questions included, since a
    refuted assumption is evidence too."""
    want = words(text)
    scored = []
    for i in items(root):
        k = len(want & words(f"{i.get('text', '')} {i.get('evidence', '')}"))
        if k:
            scored.append((k, i["id"], i))
    return [i for _, _, i in sorted(scored, key=lambda t: (-t[0], t[1]))[:n]]


def brief_line(root) -> str:
    """The session brief's line ('' when nothing was recorded)."""
    its = items(root)
    if not its:
        return ""
    open_ = [i for i in its if i.get("status") == "open"]
    conf = [i for i in its if i.get("status") == "confirmed"]
    val = [i for i in conf if "validation" in (i.get("implication") or [])]
    bits = [f"{len(open_)} open", f"{len(conf)} confirmed" + (f" ({len(val)} on validation)" if val else "")]
    return (f"Findings: {', '.join(bits)} (" + "; ".join(f"#{i['id']} {i['text'][:50]}" for i in (val or open_)[:2])
            + "): `kgkit findings list`.")


def line(i: dict) -> str:
    """An item in full: tags, text, answer, evidence and script (render, show, a challenge's dossier)."""
    tags = [f"{i.get('status')} {i.get('kind')}"]
    if i.get("lens"):
        tags.append(f"lens {i['lens']}")
    if i.get("implication"):
        tags.append("-> " + ", ".join(i["implication"]))
    if i.get("idea"):
        tags.append(f"idea #{i['idea']}")
    if i.get("by") and i["by"] != "data-detective":
        tags.append(f"by {i['by']}")  # a lead another agent handed over (recon's: competition-analyst)
    out = f"#{i['id']} [{'; '.join(tags)}] {i.get('text', '')}"
    if i.get("answer"):
        out += f" => {i['answer']}"
    if i.get("evidence"):
        out += f" -- {i['evidence']}"
    if i.get("script"):
        out += f" ({i['script']})"
    return out


SHORT_EVIDENCE = 100  # characters of evidence a list line shows when the item has no answer


def short(i: dict) -> str:
    """An item on one short line, for lists: id, status, what it bears on, the question cut to a headline, then its
    answer (else the start of its evidence). ``show`` prints the rest."""
    tags = [str(i.get("status") or "?")]
    if i.get("implication"):
        tags.append("-> " + ",".join(i["implication"]))
    if i.get("idea"):
        tags.append(f"idea #{i['idea']}")
    if i.get("by") and i["by"] != "data-detective":
        tags.append(f"by {i['by']}")
    out = f"#{i['id']} [{'; '.join(tags)}] {TC.cut(i.get('text', ''))}"
    if i.get("answer"):
        out += f" => {i['answer']}"
    elif i.get("evidence"):
        out += f" -- {TC.cut(i['evidence'], SHORT_EVIDENCE)}"
    return out


def actionable(its: list[dict]) -> list[dict]:
    """What still asks for action, in that order: the open questions (oldest first: asked longest ago), then the
    confirmed findings no backlog idea uses yet (newest first)."""
    open_ = sorted((i for i in its if i.get("status") == "open"), key=lambda i: i["id"])
    unused = sorted((i for i in its if i.get("status") == "confirmed" and not i.get("idea")), key=lambda i: -i["id"])
    return open_ + unused


def rest_line(its: list[dict], shown: list[dict]) -> str:
    """The default list's last line: what it did not include, and how to see it."""
    ids = {i["id"] for i in shown}
    left = [i for i in its if i["id"] not in ids]
    if not left:
        return ""
    used = sum(1 for i in left if i.get("status") == "confirmed")
    refuted = sum(1 for i in left if i.get("status") == "refuted")
    bits = ([f"{used} confirmed with an idea"] if used else []) + ([f"{refuted} refuted"] if refuted else [])
    return (f"(not listed: {', '.join(bits)}: `kgkit findings list --status confirmed|refuted|all`; "
            "`kgkit findings show <id>` prints one in full)") if bits else ""


def render(root, out=None) -> Path:
    """Write ``reports/findings.md``: open questions, confirmed findings, refuted ones."""
    root = Path(root)
    dest = Path(out) if out else root / "reports" / "findings.md"
    if not dest.is_absolute():
        dest = root / dest
    parts = ["# Findings", "", "What the data-detective asked of the data and found. Generated by "
             "`kgkit findings render`; edit via the CLI."]
    for status, title in (("confirmed", "Confirmed"), ("open", "Open"), ("refuted", "Refuted")):
        its = items(root, status=status)
        parts += ["", f"## {title}", ""] + ([f"- {line(i)}" for i in its] or ["- none"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return dest


def list_lines(root, status: str | None = None, search_: str | None = None, by: str | None = None,
               all_: bool = False, n: int | None = None, full: bool = False) -> list[str]:
    """The lines `kgkit findings list` prints. With no filter: what still asks for action (``actionable``), then a
    line naming what it left out. With ``n``, that many items; without, the items that fit ``textcap.LIST_BYTES``."""
    every = search(root, search_) if search_ else items(root)
    its = [i for i in every if i.get("by") == by] if by else every
    default = not (status or search_ or by or all_)
    if default:
        its = actionable(its)
    else:
        if status and status != "all":
            its = [i for i in its if i.get("status") == status]
        elif not (all_ or status == "all"):
            its = [i for i in its if i.get("status") != "refuted"]
        order = {"open": 0, "confirmed": 1, "refuted": 2}
        its = sorted(its, key=lambda i: (order.get(i.get("status"), 3), i["id"]))
    if not its:
        if default and every:
            return ["no open questions, and every confirmed finding has an idea"] + [rest_line(every, [])]
        return ["no findings" + (" match" if search_ else " yet")]
    fmt = line if full else short
    if n:
        lines = [fmt(i) for i in its[:n]]
        if len(its) > n:
            lines.append(f"... {len(its) - n} more: `-n {len(its)}`, or `--search <regex>`.")
    else:
        lines = TC.fit([fmt(i) for i in its], TC.LIST_BYTES, more=f"-n {len(its)}`, or `--search <regex>")
    if default:
        rest = rest_line(every, its)
        if rest:
            lines.append(rest)
    return lines


def cli_findings(a):
    root = S.find_root() or Path.cwd()
    fields = dict(kind=a.kind, status=a.status, lens=a.lens, evidence=a.evidence, script=a.script,
                  implication=a.implication, idea=a.idea, by=a.by, answer=getattr(a, "answer", None))
    try:
        if a.action == "add":
            i = add(root, " ".join(a.args), **{k: v for k, v in fields.items() if v is not None})
            print(f"#{i['id']} {i['kind']} ({i['status']}): {i['text']}")
            from .search import similar_lines  # asked before? the closest items, instead of reading them all

            for note in similar_lines(root, i["text"], kinds=("finding",), skip=(("finding", str(i["id"])),)):
                print(note)
        elif a.action == "set":
            text = " ".join(a.args[1:]) or None
            i = update(root, int(a.args[0]), text=text, **fields)
            print(line(i))
        elif a.action == "show":
            byid = {i["id"]: i for i in items(root)}
            for n in a.args:
                i = byid.get(int(n))
                if i is None:
                    raise KeyError(f"no finding #{n}")
                print(line(i) + (f" (recorded {i.get('at', '?')}" + (f", changed {i['updated']}" if i.get("updated")
                                                                      else "") + ")"))
        elif a.action == "list":
            print("\n".join(list_lines(root, status=a.status, search_=a.search, by=a.by, all_=a.all, n=a.n,
                                       full=getattr(a, "full", False))))
        elif a.action == "render":
            print(f"wrote {render(root, a.out)}")
    except (ValueError, KeyError) as e:
        raise SystemExit(f"findings: {e.args[0] if e.args else e}")
