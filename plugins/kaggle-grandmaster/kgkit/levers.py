"""Which kinds of change were tried: the kind of change of each run (``change.kind``, one of ``kgkit.dag.KINDS``).

A run says what it changed when it is logged (``--change-kind``), else takes the kind of the backlog idea it tests
when it is decided (`kgkit exp finish`). A kind is never guessed from the command or the code: on two real ledgers
that guess held the declared kind in 14 of 31 runs.

`kgkit ledger levers` counts them. It asks a question ("nothing was ever tried on preprocessing: why?"), it sets no
quota: a kind that cannot matter here (a decision threshold under AUC) is marked once with ``--skip`` and its reason,
and is not brought up again. Runs with no kind are counted beside every "never tried", which they may contradict.

Standard library only: the grind's brief reads it.
"""

from __future__ import annotations

from . import bias as B
from . import dag as D
from . import evalset as E
from . import textcap as TC

QUIET = ("blend", "seed", "speed")  # counted, never asked for: they are not how a model learns something new
MIN_GAIN_RUNS = 5  # runs of a kind before its kept gain is printed: under it the sum says who was lucky
MIN_RUNS = 10  # runs in the ledger before a line about untried kinds is worth reading


def implied_kind(rec: dict) -> str | None:
    """The kind a record is by construction when it declares none: a blend (it is made of other records) or a seed
    re-run."""
    if B.is_stack(rec):
        return "blend"
    return "seed" if rec.get("replica_of") else None


def kind_of(rec: dict) -> str | None:
    """What a run changed: the kind it declared, else the one it is by construction, else None."""
    change = rec.get("change")
    kind = change.get("kind") if isinstance(change, dict) else None
    return kind if kind in D.KINDS else implied_kind(rec)


def runs(recs: list[dict]) -> list[dict]:
    """The records that changed something: not a re-check, not the first model of a line (it has nothing to be a
    change of), unless it declares a kind."""
    return [r for r in recs if not r.get("recheck")
            and (kind_of(r) or r.get("parent") or r.get("decision") != "baseline")]


def unlabelled(recs: list[dict]) -> list[dict]:
    return [r for r in runs(recs) if kind_of(r) is None]


def _gain(rec: dict, by_id: dict, comps: dict, sign: int) -> float | None:
    """What a kept run gained: the paired gain logged when it was compared, else its CV less its parent's."""
    c = comps.get(rec.get("id"))
    if c is not None and isinstance(c.get("gain"), (int, float)):
        return float(c["gain"])
    base = by_id.get(rec.get("parent")) or {}
    if all(isinstance(r.get("cv"), (int, float)) for r in (rec, base)):
        return sign * (rec["cv"] - base["cv"])
    return None


def table(recs: list[dict], ideas: list[dict] = (), comps: list[dict] = (), greater_is_better: bool = True) -> list[dict]:
    """One row per kind, the most tried first: ``runs``, ``kept``, ``gain`` (the kept runs' gains over their parents,
    summed; None under ``MIN_GAIN_RUNS`` runs) and ``ideas`` (open in the backlog)."""
    by_id = {r.get("id"): r for r in recs}
    last = {c.get("new"): c for c in comps}
    sign = 1 if greater_is_better else -1
    out = []
    for kind in D.KINDS:
        mine = [r for r in runs(recs) if kind_of(r) == kind]
        kept = [r for r in mine if E.kept(r)]
        gains = [g for g in (_gain(r, by_id, last, sign) for r in kept if r.get("parent")) if g is not None]
        out.append({"kind": kind, "runs": len(mine), "kept": len(kept),
                    "gain": sum(gains) if gains and len(mine) >= MIN_GAIN_RUNS else None,
                    "ideas": sum(1 for i in ideas if i.get("kind") == kind and i.get("status") in ("todo", "running"))})
    return sorted(out, key=lambda r: -r["runs"])


def untried(recs: list[dict], skipped: dict | None = None) -> list[str]:
    """The kinds no run declares, without the quiet ones and those marked as not applying here."""
    seen = {kind_of(r) for r in recs}
    return [k for k in D.KINDS if k not in seen and k not in QUIET and k not in (skipped or {})]


def _untried_text(recs: list[dict], skipped: dict | None) -> str:
    """'never tried: a, b', or what can be said while some runs have no kind."""
    kinds, blank = untried(recs, skipped), len(unlabelled(recs))
    if not kinds:
        return ""
    names = ", ".join(kinds)
    if not blank:
        return f"never tried: {names}"
    return (f"no run declares: {names} ({blank} of {len(runs(recs))} runs have no kind, so they may have been tried: "
            "`kgkit ledger levers --unlabelled`)")


def gap_line(st, recs: list[dict]) -> str:
    """One line on the kinds nothing was tried on, for a brief; '' under ``MIN_RUNS`` runs or when there is none.
    It opens with the same words whatever the kinds (`kgkit grind next` says a warning once per session, by its first
    80 characters)."""
    if len(runs(recs)) < MIN_RUNS:
        return ""
    text = _untried_text(recs, getattr(st, "skip_kinds", None))
    return ("kinds of change (`kgkit ledger levers`; mark one that cannot help here with --skip): " + text) if text else ""


def report(root, st, recs: list[dict]) -> str:
    from .backlog import Backlog

    if not runs(recs):
        return "no run that changed anything yet: the first model is what later runs change"
    gib = getattr(st, "greater_is_better", True)
    skipped = getattr(st, "skip_kinds", None) or {}
    rows = table(recs, Backlog(root).items(), E.comparisons(root), gib)
    lines = [f"{'kind':<14}{'runs':>5}{'kept':>6}{'kept gain':>12}{'open ideas':>12}"]
    for r in rows:
        if r["runs"] or r["ideas"]:
            gain = E.fmt_gain(r["gain"]) if r["gain"] is not None else "-"
            lines.append(f"{r['kind']:<14}{r['runs']:>5}{r['kept']:>6}{gain:>12}{r['ideas']:>12}")
    if any(r["gain"] is not None for r in rows):
        lines.append("kept gain: the sum over kept runs, each against its parent; it was picked for being high, so it "
                     "says where gains were found, not where the next one is")
    text = _untried_text(recs, skipped)
    blank = len(unlabelled(recs))
    if text:
        lines += [text, "a question, not a target: add an idea for one that could matter (`kgkit backlog add ... "
                        "--kind K`), or `kgkit ledger levers --skip K \"<why it cannot help here>\"`"]
    elif blank:
        lines.append(f"{blank} of {len(runs(recs))} runs have no kind: `kgkit ledger levers --unlabelled`")
    lines += [f"skipped: {k} ({TC.cut(why)})" for k, why in skipped.items()]
    return "\n".join(lines)


def unlabelled_report(recs: list[dict]) -> str:
    """The runs with no kind, newest first, one line each, for the reader to label: never labelled by a guess."""
    from .search import exp_headline

    blank = unlabelled(recs)
    if not blank:
        return "every run has a kind of change"
    head = [f"{len(blank)} run(s) with no kind of change. Label each from what it did (read the record when the line is "
            "not enough): `kgkit ledger change <id> --change-kind <kind>`", "kinds: " + ", ".join(D.KINDS)]
    lines = []
    for r in reversed(blank):
        change = r.get("change")
        said = change.get("summary") if isinstance(change, dict) else None
        lines.append(f"{r['id']}: {TC.cut(said or exp_headline(r))}")
    return "\n".join(head + TC.fit(lines, TC.LIST_BYTES - TC.size(head),
                                   more="kgkit ledger levers --unlabelled` again once these are labelled, or `kgkit "
                                        "ledger list -n 500"))


def skip(root, st, kind: str, why: str) -> str:
    """Mark a kind as not applying to this competition, with the reason, in ``competition.json``."""
    if kind not in D.KINDS:
        raise ValueError(f"--skip takes one kind of change: {', '.join(D.KINDS)}")
    if not why.strip():
        raise ValueError(f"say why {kind} cannot help here: `kgkit ledger levers --skip {kind} \"<why>\"`")
    st.skip_kinds = {**(st.skip_kinds or {}), kind: " ".join(why.split())}
    st.save(root)
    return f"{kind}: not brought up again on this competition ({why.strip()})"
