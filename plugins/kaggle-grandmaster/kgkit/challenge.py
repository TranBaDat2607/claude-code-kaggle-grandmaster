"""Challenges: the data-detective tries to refute a costly or bold idea before it runs.

A model reasoning about an idea predicts poorly whether it will work, and critics left to themselves turn cautious;
a check against the data, the ledger or a cheap run does not. So a challenge is spent only where it saves compute or
catches a bold claim, and it ends in a test, not an opinion:

* **tier** (set by code, :func:`tier`): 0 = run it (a screen settles it faster than a debate); 1 = challenge it (it
  spends GPU quota, claims gain >= 4, takes >= 4 hands-on hours, or repeats a forum/notebook claim at gain >= 3);
  2 = challenge it and check the data first (gain 5, a leak / magic / golden-feature claim, or more GPU hours than
  the quota left).
* **dossier** (:func:`dossier`): the claim and the workspace, *not* the evidence it was proposed on, so the detective
  first writes down what must be true for it to work and checks that against the data. Then
  :func:`evidence` shows what the proposer saw and the closed ideas and ledger runs like it.
* **verdict** (:func:`record`, from the lines the report ends with; ``hooks/challenge_stop.py`` records them):
  GO, PROBE (a doubt a cheap run settles: KILL names the run and the result that drops the idea), DROP (only on hard
  evidence: KILL names it). The idea keeps the proposer's probability as ``prob_before``; ``prob`` becomes the
  detective's.
* **calibration** (:func:`calibration`): over decided ideas, the Brier score of ``prob_before`` against ``prob``, so a
  challenger that does not beat the proposer shows it.

Events go to ``.kaggle-gm/challenges.jsonl`` (``request`` when a dossier is written, ``verdict`` when recorded). A
verdict holds for the idea's text: an idea edited afterwards is a new claim and owes a new challenge.

Standard library only: the SubagentStop hook imports it.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from . import backlog as B
from . import filelock as FL
from . import findings as FD
from . import state as S

FILE = "challenges.jsonl"
VERDICTS = ("GO", "PROBE", "DROP")
TIER1_GAIN = 4.0      # a "solid step" or more is a claim worth checking before it is built
TIER2_GAIN = 5.0      # leak / new-data scale: check the data before believing it
TIER1_COST = 4.0      # hands-on hours: half a day of work earns an hour of scrutiny
SECOND_HAND = ("forum", "notebook")
SECOND_HAND_GAIN = 3.0
# "trick" is left out: every training recipe is a trick; a leak, magic or golden feature is a claim about the data
CLAIM = re.compile(r"\b(leak\w*|magic|golden|exploit\w*)\b", re.IGNORECASE)
OPEN = ("todo", "running")


def path(root) -> Path:
    return Path(root) / S.STATE_DIR / FILE


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def key(item: dict) -> str:
    """What a verdict holds for: the idea's text (normalised)."""
    return hashlib.sha1(" ".join(str(item.get("idea", "")).lower().split()).encode()).hexdigest()[:12]


def _events(root) -> list[dict]:
    p = path(root)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and isinstance(d.get("idea"), int):
            out.append(d)
    return out


def _append(root, event: dict) -> None:
    p = path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with FL.locked(p):
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")


def tier(item: dict, gpu_budget: float | None = None) -> tuple[int, list[str]]:
    """``(tier, reasons)`` for a backlog idea: 0 run it, 1 challenge it, 2 challenge it and check the data first."""
    gain = float(item.get("gain") or 0)
    gpu = float(item.get("gpu_hours") or 0)
    cost = float(item.get("cost") or 0)
    src = str(item.get("source") or "")
    two, one = [], []
    if gain >= TIER2_GAIN:
        two.append(f"gain {gain:g}: a leak or new-data-scale claim")
    m = CLAIM.search(str(item.get("idea") or ""))
    if m:
        two.append(f"claims a {m.group(1).lower()}")
    if gpu and gpu_budget is not None and gpu > gpu_budget:
        two.append(f"{gpu:g} GPU hours, more than the {gpu_budget:.0f} h of quota left")
    if gpu:
        one.append(f"spends {gpu:g} GPU hours of the quota")
    if TIER1_GAIN <= gain < TIER2_GAIN:
        one.append(f"gain {gain:g}")
    if cost >= TIER1_COST:
        one.append(f"{cost:g} hands-on hours")
    if src in SECOND_HAND and gain >= SECOND_HAND_GAIN:
        one.append(f"a {src} claim at gain {gain:g}")
    return (2, two + one) if two else (1, one) if one else (0, [])


def _budget(root) -> float | None:
    try:
        return B.gpu_budget(Path(root))
    except Exception:
        return None


def latest(root, item: dict) -> dict | None:
    """The latest verdict recorded for the idea as it reads now, or None."""
    k = key(item)
    v = [e for e in _events(root) if e.get("op") == "verdict" and e["idea"] == item["id"] and e.get("key") == k]
    return v[-1] if v else None


def owes(root, item: dict, gpu_budget: float | None = None) -> bool:
    """True when an open idea of tier 1-2 has no verdict for its current text."""
    if item.get("status", "todo") not in OPEN:
        return False
    return tier(item, gpu_budget)[0] >= 1 and latest(root, item) is None


def pending(root, since: str | None = None) -> list[int]:
    """Ideas whose dossier was written (since ``since``, a ledger-format time) with no verdict after it."""
    waiting: dict[int, str] = {}
    for e in _events(root):
        if e.get("op") == "request" and (since is None or str(e.get("at", "")) >= since):
            waiting[e["idea"]] = e.get("key", "")
        elif e.get("op") == "verdict" and waiting.get(e["idea"]) == e.get("key"):
            waiting.pop(e["idea"], None)
    return sorted(waiting)


def warning(root, item: dict) -> str:
    """The line printed when an idea that owes its challenge is about to run ('' otherwise)."""
    budget = _budget(root) if item.get("gpu_hours") else None
    if not owes(root, item, budget):
        return ""
    t, reasons = tier(item, budget)
    n = item["id"]
    return (f"challenge: idea #{n} is tier {t} ({'; '.join(reasons)}) and has no verdict. Before spending on it: "
            f"`kgkit challenge dossier {n} --out work/challenge/{n}.md`, then the data-detective agent on that file "
            "(GO runs it, PROBE runs the cheap test its KILL line names first, DROP closes it)")


def top_lines(root, items: list[dict], label: str) -> list[str]:
    """The top ideas as `kgkit status` and the session brief show them: each one that owes a challenge marked
    ``[owes a challenge]`` (an idea is often picked from here, without the `backlog set --status running` that warns),
    a challenged one with its verdict; then how to start the first owed challenge. [] for no items."""
    if not items:
        return []
    parts, first = [], None
    for i in items:
        mark = ""
        budget = _budget(root) if i.get("gpu_hours") else None
        if owes(root, i, budget):
            mark, first = " [owes a challenge]", first or i
        elif (v := latest(root, i)) is not None:
            mark = f" [{v['verdict']}" + (f", kill: {i['kill'][:50]}" if i.get("kill") else "") + "]"
        parts.append(f"#{i['id']} {i['idea'][:60]}{mark}")
    out = [f"{label}: " + "; ".join(parts)]
    if first:
        n = first["id"]
        out.append(f"Before running #{n}: challenge it (`kgkit challenge dossier {n} --out work/challenge/{n}.md`, then "
                   "the data-detective agent on that file): GO runs it, PROBE runs its cheap test first, DROP closes it.")
    return out


def _ledger(root) -> list[dict]:
    p = Path(root) / S.STATE_DIR / "ledger.jsonl"
    out = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(d, dict) and isinstance(d.get("id"), str):
                out.append(d)
    return out


def _accepted(recs: list[dict]) -> dict | None:
    try:
        from . import evalset as E

        return E.accepted_baseline(recs)
    except Exception:
        return None


def _item(root, n: int) -> dict:
    try:
        return B.Backlog(root).get(int(n))
    except KeyError:
        raise ValueError(f"no backlog idea #{n}") from None


def dossier(root, n: int) -> str:
    """Phase 1 of a challenge: the claim and the workspace, without the evidence the idea was proposed on. Records
    the request, so a report that never gives a verdict is noticed."""
    root = Path(root)
    item = _item(root, n)
    budget = _budget(root) if item.get("gpu_hours") else None
    t, reasons = tier(item, budget)
    st = S.load(root)
    recs = _ledger(root)
    base = _accepted(recs)
    lines = [f"# Challenge dossier: idea #{n}", "", "## The claim", "", str(item["idea"]), "",
             f"- expected: gain {item.get('gain', 0):g} (1-5), probability {item.get('prob', 0):g}, "
             f"{item.get('cost', 0):g} hands-on hours, {item.get('gpu_hours') or 0:g} GPU hours",
             f"- tier {t}" + (f": {'; '.join(reasons)}" if reasons else ": no challenge needed (run it as a screen)")]
    lines += ["", "## The workspace", ""]
    if st is not None:
        lines.append(f"- competition {st.slug}; metric {st.metric or '?'} "
                     f"({'higher' if st.greater_is_better else 'lower'} is better); target {st.target or '?'}; "
                     f"id {st.id_col or '?'}; validation {st.validation}" + (f"; phase {st.phase}" if st.phase else ""))
    if base is not None:
        cv = base.get("cv")
        lines.append(f"- accepted baseline {base['id']}" + (f", CV {cv:.5g}" if isinstance(cv, (int, float)) else ""))
    lines.append("- data: data/train.csv, data/test.csv, folds in data/folds.csv; the vault is sealed (never read it)")
    lines += ["", "## Findings that may bear on it", ""]
    rel = FD.related(root, item["idea"])
    lines += [f"- {FD.line(i)}" for i in rel] or ["- none recorded: start from the data"]
    lines += ["", "## Phase 1: before reading the evidence", "",
              "Write down what must be true for this idea to work (its assumptions), how each could fail, and "
              "which you can check now. Check them against the data (`kgkit scan`, scripts in `src/eda/`) and record "
              "each question and what it showed with `kgkit findings add` / `set` (`--idea "
              f"{n}`).", "", "## Phase 2: the evidence", "",
              f"Then read what the idea was proposed on: `kgkit challenge evidence {n}`. Look for evidence against it: "
              "closed ideas and ledger runs like it, `kgkit discussions search \"<terms>\"`, public notebooks that "
              "tried it.", "", "## Verdict", "",
              "- GO: nothing found against it; run it as planned.",
              "- PROBE: a doubt a cheap run settles first (a screen, one fold, a data check). KILL names the run and "
              "the result that would drop the idea.",
              "- DROP: only on hard evidence: a column missing at test time, the ledger or a closed idea shows it "
              "failed, a rule forbids it, a check refutes its premise. KILL names that evidence. Doubt alone is a "
              "PROBE.", "",
              "End the report with these four lines:", "", "```", f"CHALLENGED: #{n}", "VERDICT: GO | PROBE | DROP",
              "PROB: <0-1: your estimate that it works>",
              "KILL: <PROBE: the cheap run and the result that drops it; DROP: the evidence; GO: ->", "```"]
    _append(root, {"op": "request", "idea": int(n), "key": key(item), "tier": t, "at": _now()})
    return "\n".join(lines) + "\n"


def _similar_ideas(root, item: dict, n: int = 5) -> list[dict]:
    want = FD.words(item["idea"])
    scored = []
    for i in B.Backlog(root).items():
        if i["id"] == item["id"]:
            continue
        k = len(want & FD.words(i["idea"]))
        if k >= max(1, min(2, len(want) // 2)):
            scored.append((k, i["id"], i))
    return [i for _, _, i in sorted(scored, key=lambda t: (-t[0], t[1]))[:n]]


def _similar_runs(root, item: dict, n: int = 5) -> list[dict]:
    want = FD.words(item["idea"])
    scored = []
    for r in _ledger(root):
        ch = r.get("change") or {}
        text = f"{ch.get('summary', '') if isinstance(ch, dict) else ch} {r.get('notes', '')} {r.get('name', '')}"
        k = len(want & FD.words(text))
        if k >= 2:
            scored.append((k, r["id"], r, text.strip()))
    return [(r, t) for _, _, r, t in sorted(scored, key=lambda s: (-s[0], s[1]))[:n]]


def evidence(root, n: int) -> str:
    """Phase 2: what the idea was proposed on, and the closed ideas and ledger runs that resemble it."""
    root = Path(root)
    item = _item(root, n)
    lines = [f"# Evidence for idea #{n}: {item['idea']}", "",
             f"- source: {item.get('source') or '(not stated)'}",
             f"- evidence: {item.get('evidence') or '(none given)'}",
             f"- first experiment: {item.get('first_experiment') or '(none given)'}"]
    if item.get("result"):
        lines.append(f"- result so far: {item['result']}")
    lines += ["", "## Ideas like it", ""]
    lines += [f"- #{i['id']} {i['idea']} ({i.get('status')}" + (f", {i['challenge']}" if i.get("challenge") else "")
              + f"): {i.get('result') or '-'}" for i in _similar_ideas(root, item)] or ["- none"]
    lines += ["", "## Ledger runs like it", ""]
    lines += [f"- {r['id']} ({r.get('decision') or 'undecided'}): {t[:120]}" for r, t in _similar_runs(root, item)] \
        or ["- none"]
    return "\n".join(lines) + "\n"


def record(root, n: int, verdict: str, prob: float | None = None, kill: str = "", findings=(), by: str = "",
           why: str = "") -> dict:
    """Record a verdict on idea ``n``: the idea gets ``challenge``, ``kill``, the revised ``prob`` (the proposer's is
    kept once as ``prob_before``); DROP closes it. ValueError for a bad verdict, probability or idea."""
    verdict = str(verdict).strip().upper()
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}")
    if prob is not None:
        prob = float(prob)
        if not 0 <= prob <= 1:
            raise ValueError(f"prob must be between 0 and 1, not {prob:g}")
    item = _item(root, n)
    kill = str(kill or "").strip()
    bl = B.Backlog(root)
    fields = {"challenge": verdict, "kill": kill if kill != "-" else ""}
    if item.get("prob_before") is None:
        fields["prob_before"] = item.get("prob")
    if prob is not None:
        fields["prob"] = prob
    if verdict == "DROP":
        fields["status"] = "dropped"
        fields["result"] = f"dropped by challenge: {kill or why or 'see .kaggle-gm/challenges.jsonl'}"
    updated = bl.set(int(n), **fields)
    event = {"op": "verdict", "idea": int(n), "key": key(item), "verdict": verdict, "prob": prob,
             "prob_before": updated.get("prob_before"), "kill": kill, "findings": list(findings), "by": by,
             "why": why, "at": _now()}
    _append(root, event)
    return event


def table(root) -> list[dict]:
    """Every open idea with its tier, reasons, latest verdict and whether it owes a challenge."""
    bl = B.Backlog(root)
    out = []
    for i in bl.ranked():
        budget = bl.gpu_budget() if i.get("gpu_hours") else None
        t, reasons = tier(i, budget)
        v = latest(root, i)
        out.append({"item": i, "tier": t, "reasons": reasons, "verdict": v,
                    "owed": t >= 1 and v is None})
    return out


def _outcome(item: dict) -> int | None:
    res = str(item.get("result") or "").strip().lower()
    if item.get("status") == "dropped" and res.startswith("dropped by challenge"):
        return None  # never run: no outcome to score the probability on
    if res.startswith("keep"):
        return 1
    if res.startswith("discard"):
        return 0
    return None


def calibration(root, min_n: int = 5) -> dict | None:
    """Brier scores of the proposer's probability (``prob_before``) and the challenged one (``prob``) over the
    challenged ideas that were run and decided (keep = 1, discard = 0). None below ``min_n`` ideas."""
    pairs = []
    for i in B.Backlog(root).items():
        y = _outcome(i)
        if y is None or i.get("prob_before") is None or not i.get("challenge"):
            continue
        pairs.append((float(i["prob_before"]), float(i["prob"]), y))
    if len(pairs) < min_n:
        return None
    n = len(pairs)
    return {"n": n, "brier_before": sum((b - y) ** 2 for b, _, y in pairs) / n,
            "brier_after": sum((a - y) ** 2 for _, a, y in pairs) / n}


def calibration_line(root) -> str:
    c = calibration(root)
    if c is None:
        return "calibration: fewer than 5 challenged ideas decided yet"
    better = c["brier_after"] < c["brier_before"]
    return (f"calibration over {c['n']} challenged ideas: Brier {c['brier_before']:.3f} (proposer) vs "
            f"{c['brier_after']:.3f} (after the challenge): "
            + ("the challenges sharpen the estimates" if better else
               "the challenges do not beat the proposer's estimates: challenge fewer ideas (tier 2 only)"))


def cli_challenge(a):
    root = S.find_root() or Path.cwd()
    try:
        if a.action == "tier":
            rows = table(root)
            if a.args:
                item = B.Backlog(root).get(int(a.args[0]))
                t, reasons = tier(item, _budget(root) if item.get("gpu_hours") else None)
                v = latest(root, item)
                rows = [{"item": item, "tier": t, "reasons": reasons, "verdict": v, "owed": owes(root, item)}]
            if not rows:
                print("no open ideas (kgkit backlog add)")
            for r in rows:
                i, v = r["item"], r["verdict"]
                state = (f"{v['verdict']}" + (f", kill: {v['kill']}" if v.get("kill") else "")) if v else \
                    ("owed: `kgkit challenge dossier %d --out work/challenge/%d.md`" % (i["id"], i["id"])
                     if r["owed"] else "run it")
                print(f"#{i['id']} tier {r['tier']}" + (f" ({'; '.join(r['reasons'])})" if r["reasons"] else "")
                      + f" - {state}: {i['idea'][:70]}")
        elif a.action == "dossier":
            text = dossier(root, int(a.args[0]))
            if a.out:
                out = Path(a.out)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8")
                print(f"wrote {out}: give it to the data-detective agent (\"Challenge the idea in {out.as_posix()} "
                      "and end your report with the four lines it gives\")")
            else:
                print(text)
        elif a.action == "evidence":
            print(evidence(root, int(a.args[0])))
        elif a.action == "status":
            waiting = pending(root)
            if waiting:
                print("waiting for a verdict: " + ", ".join(f"#{n}" for n in waiting))
            rows = table(root)
            owed = [r for r in rows if r["owed"]]
            done = [r for r in rows if r["verdict"]]
            print("owed: " + (", ".join(f"#{r['item']['id']} (tier {r['tier']})" for r in owed) or "none"))
            for r in done:
                v = r["verdict"]
                print(f"#{r['item']['id']} {v['verdict']} (prob {r['item'].get('prob_before', 0):g} -> "
                      f"{r['item'].get('prob', 0):g})" + (f", kill: {v['kill']}" if v.get("kill") else ""))
            print(calibration_line(root))
        elif a.action == "calibration":
            print(calibration_line(root))
        elif a.action == "record":
            n, verdict = int(a.args[0]), a.args[1] if len(a.args) > 1 else ""
            record(root, n, verdict, prob=a.prob, kill=a.kill or "", by=a.by or "by hand", why=a.why or "")
            print(f"#{n}: {verdict.upper()} recorded")
    except (ValueError, KeyError) as e:
        raise SystemExit(f"challenge: {e.args[0] if e.args else e}")
