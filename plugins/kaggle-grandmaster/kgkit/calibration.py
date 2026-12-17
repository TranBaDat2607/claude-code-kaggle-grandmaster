"""After the deadline: did the keeps below 2 paired SE hold on private? (#165)

The member/final bar (``compare.p_star``) has a floor: how low P(gain > 0) may go where one SE moves many ranks.
Whether sub-2-SE keeps are worth taking is an empirical question about the user's own work, so the floor comes from
their record across competitions, not from a constant. Each finished competition adds one line to
``~/.kaggle-gm/calibration.jsonl``:

    {"slug", "at", "metric", "sub_se": {"n", "held"}, "above_se": {"n", "held"}, "families": {family: {...}}}

counting the kept runs whose paired comparison with their parent (``predictiveness.comparison_points``, joined with
the strength logged in ``comparisons.jsonl``) was below / at or above 2 SE, and how many of them also gained on
private (a private tie is no evidence and is left out). ``resolution.calibration_floor`` pools the lines.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from . import dag as D
from . import evalset as E
from . import resolution as R

BAR = 2.0  # paired SE: the threshold rule's bar, below which a keep counts as a sub-SE keep


def _strength(rows: list[dict], child: str, parent: str) -> float | None:
    for c in reversed(rows):
        if c.get("new") == child and c.get("base") == parent and c.get("question") == "paired":
            s = c.get("strength")
            if isinstance(s, (int, float)):
                return float(s)
            if isinstance(c.get("gain"), (int, float)) and isinstance(c.get("se"), (int, float)) and c["se"] > 0:
                return float(c["gain"]) / float(c["se"])
    return None


def _bucket() -> dict:
    return {"sub_se": {"n": 0, "held": 0}, "above_se": {"n": 0, "held": 0}}


def compute(led, st) -> dict:
    """This competition's record: the kept comparisons by strength (and by family), and how many held on private."""
    from . import predictiveness as P

    pts, _ = P.comparison_points(led.records(), D.load(led.root), st.holdout, st.greater_is_better)
    rows = E.comparisons(led.root)
    out = {"slug": st.slug, "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "metric": st.metric, **_bucket(), "families": {}}
    for p in pts:
        if p["decision"] not in E.ACCEPTED or p["private"] == 0:
            continue
        s = _strength(rows, p["child"], p["parent"])
        if s is None:
            continue
        key = "sub_se" if s < BAR else "above_se"
        held = int(p["private"] > 0)
        fam = out["families"].setdefault(p["family"] or P.NO_FAMILY, _bucket())
        for b in (out[key], fam[key]):
            b["n"] += 1
            b["held"] += held
    return out


def _held(b: dict) -> str:
    if not b["n"]:
        return "none"
    lo, hi = R.wilson(b["held"], b["n"])
    return f"{b['held']} of {b['n']} held on private [{100 * lo:.0f}%, {100 * hi:.0f}%]"


def report(rec: dict) -> list[str]:
    out = [f"Calibration of {rec['slug']}: the keeps by the strength of their paired comparison with the parent",
           f"  below {BAR:g} SE: {_held(rec['sub_se'])}",
           f"  {BAR:g} SE or more: {_held(rec['above_se'])}"]
    for fam, b in sorted(rec["families"].items()):
        out.append(f"    {fam}: below {BAR:g} SE {_held(b['sub_se'])}; {BAR:g} SE or more {_held(b['above_se'])}")
    floor = R.calibration_floor(extra=rec)
    out.append(f"  with this competition, the floor of the member/final bar becomes {floor:.2f} "
               f"(default {R.FLOOR:g}; it needs {R.FLOOR_MIN_N} sub-SE keeps on record)")
    return out


def summary(rec: dict) -> str:
    return (f"- calibration: keeps below {BAR:g} paired SE {_held(rec['sub_se'])}; {BAR:g} SE or more "
            f"{_held(rec['above_se'])} (`kgkit ledger calibration`)")


def save(rec: dict, task: str | None = None) -> Path:
    """Write the record to ``calibration.jsonl`` (replacing this competition's line) and note it under the
    competition's heading in ``lessons.md``, once. A heading it adds carries the ``task`` tag (``kgkit.lessons``)."""
    p = R.calibration_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    keep = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                if json.loads(line).get("slug") == rec["slug"]:
                    continue
            except (ValueError, AttributeError):
                pass
            if line.strip():
                keep.append(line)
    p.write_text("".join(f"{line}\n" for line in [*keep, json.dumps(rec)]), encoding="utf-8")
    lessons = p.parent / "lessons.md"
    text = lessons.read_text(encoding="utf-8") if lessons.is_file() else ""
    heading = f"## {rec['slug']}"
    section = text.split(heading, 1)[1].split("\n## ", 1)[0] if heading in text else ""
    if "- calibration:" in section:  # noted once; the numbers live in calibration.jsonl
        return p
    if heading in text:  # at the end of the competition's own section
        start = text.index(heading) + len(heading)
        end = text.find("\n## ", start)
        end = len(text) if end < 0 else end
        body = text[:end].rstrip("\n") + "\n" + summary(rec) + "\n"
        lessons.write_text(body + ("\n" + text[end:].lstrip("\n") if end < len(text) else ""), encoding="utf-8")
    else:
        sep = "" if not text or text.endswith("\n") else "\n"
        tag = f" [{task}]" if task else ""
        lessons.write_text(f"{text}{sep}\n{heading}{tag}\n{summary(rec)}\n", encoding="utf-8")
    return p


def main(led, a) -> None:
    from . import state as S

    st = S.load(led.root)
    if st is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
    rec = compute(led, st)
    if not rec["sub_se"]["n"] + rec["above_se"]["n"]:
        raise SystemExit("no kept run has a private score and a logged comparison with its parent: once the private "
                         "leaderboard is out, run `kgkit ledger sync-lb` first")
    print("\n".join(report(rec)))
    if a.save:
        print(f"saved to {save(rec, getattr(st, 'task', None))} (one line per competition) and noted in lessons.md")
    else:
        print("not saved: `kgkit ledger calibration --save` keeps it for the next competition's bar")
