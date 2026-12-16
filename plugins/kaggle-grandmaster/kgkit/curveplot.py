"""Pictures of training curves (``kgkit.curves``), for people: one figure per run, and the journey for a showcase.

``run_figure`` draws a run's ``curves.png`` (``Ledger.log`` writes it beside the record's traces): its metric on the
scored folds (one thin line per fold, the median bold, the selection slice dashed, the parent's median in grey, a dot
where the kept checkpoint is), the training and validation losses, and the learning rate with a red mark wherever a
step went NaN. ``journey_figure`` draws ``learning_curves.png`` for ``/kg-showcase``: the median curves of several
records on one axis (fraction of each one's schedule), with the alt text that says what it shows.

matplotlib is imported inside the functions: without it they return why nothing was drawn, and the caller goes on.
"""

from __future__ import annotations

import statistics
from pathlib import Path

from . import curves as C


def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


MISSING = "matplotlib is not installed (pip install matplotlib)"


def _median_curve(traces: list[dict], name: str, n: int = 50) -> list[tuple[float, float]]:
    """The folds' median of ``name`` on ``n`` fractions of the schedule where at least half the folds have a value."""
    out = []
    for i in range(1, n + 1):
        f = i / n
        vals = [v for v in (C.interp(C._fracs(tr, name), f) for tr in traces) if v is not None]
        if vals and len(vals) * 2 >= len(traces):
            out.append((f, statistics.median(vals)))
    return out


def run_figure(traces: list[dict], out_png: str | Path, parent: list[dict] | None = None, title: str = "",
               diag: dict | None = None) -> tuple[Path | None, str | None]:
    """Draw a run's ``curves.png``. Returns (path, None), or (None, why it was not drawn)."""
    plt = _plt()
    if plt is None:
        return None, MISSING
    main = [tr for tr in traces if tr["meta"].get("stage") in ("main", None)] or traces
    if not main:
        return None, "no trace"
    name, gib = C.primary(main[0])
    unit = main[0]["meta"].get("unit") or "x"
    has_loss = any(C.series(tr, "train/loss", live=True) or C.series(tr, "val/loss") for tr in main)
    has_opt = any(C.series(tr, "opt/lr") for tr in main)
    panels = 1 + int(has_loss) + int(has_opt)
    fig, axes = plt.subplots(1, panels, figsize=(5.2 * panels, 4), squeeze=False)
    axes = list(axes[0])
    ax = axes.pop(0)
    if name:
        for tr in main:
            pts = C.series(tr, name)
            ax.plot([x for x, _ in pts], [v for _, v in pts], lw=0.8, alpha=0.45,
                    label=f"fold {tr['meta'].get('fold')}" if len(main) <= 6 else None)
            kept = [e["x"] for e in tr["events"] if e.get("event") == "kept" and e.get("x") is not None]
            if kept:
                kv = dict(pts).get(float(kept[-1]))
                if kv is not None:
                    ax.plot([kept[-1]], [kv], "o", ms=3.5, color="black", alpha=0.6)
        tot = C.total_of(main[0])
        med = _median_curve(main, name)
        if len(main) > 1 and med:
            ax.plot([f * tot for f, _ in med], [v for _, v in med], lw=2.2, color="C0", label="median")
        sel = f"select/{name.split('/', 1)[1]}"
        smed = _median_curve(main, sel)
        if smed and sel != name:
            ax.plot([f * tot for f, _ in smed], [v for _, v in smed], lw=1.4, ls="--", color="C2",
                    label="selection slice")
        if parent:
            pname = C.primary(parent[0])[0] or name
            pmed = _median_curve(parent, pname)
            if pmed:
                ax.plot([f * tot for f, _ in pmed], [v for _, v in pmed], lw=1.6, color="grey", label="parent")
        ax.set(xlabel=unit, ylabel=name, title=f"{name} ({'higher' if gib else 'lower'} is better)")
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "no metric recorded", ha="center", va="center", transform=ax.transAxes)
    if has_loss:
        ax = axes.pop(0)
        for s, color in (("train/loss", "C1"), ("val/loss", "C3")):
            live = s.startswith("train")
            if not any(C.series(tr, s, live=live) for tr in main):
                continue
            for tr in main:
                pts = C.series(tr, s, live=live)
                ax.plot([x for x, _ in pts], [v for _, v in pts], lw=0.7, alpha=0.3, color=color)
            med = _median_curve(main, s)
            tot = C.total_of(main[0])
            if med:
                ax.plot([f * tot for f, _ in med], [v for _, v in med], lw=2, color=color, label=s)
        ax.set(xlabel=unit, ylabel="loss", title="loss")
        ax.legend(fontsize=7)
    if has_opt:
        ax = axes.pop(0)
        tr = main[0]
        pts = C.series(tr, "opt/lr")
        ax.plot([x for x, _ in pts], [v for _, v in pts], lw=1.5, color="C4")
        ax.set(xlabel=unit, ylabel="lr", title=f"learning rate (fold {tr['meta'].get('fold')})")
        bad = [p["x"] for t in main for p in t["points"] if (p.get("health") or {}).get("nan_steps")]
        for x in bad:
            ax.axvline(x, color="red", lw=0.8, alpha=0.6)
    line = (diag or {}).get("line") or C.diagnose(traces, parent).get("line", "")
    fig.suptitle(f"{title}  -  {line.removeprefix('curves: ')}" if title else line, fontsize=9)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out, None


def journey_figure(runs: list[tuple[str, list[dict]]], out_png: str | Path,
                   title: str = "") -> tuple[Path | None, str | None, str | None]:
    """Draw ``learning_curves.png``: each record's median curve of its primary metric over the fraction of its own
    schedule, in the order given (first baseline ... final model). Returns (path, alt text, None) or
    (None, None, why)."""
    plt = _plt()
    if plt is None:
        return None, None, MISSING
    drawn = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    name = None
    gib = True
    for i, (label, traces) in enumerate(runs):
        main = [tr for tr in traces if tr["meta"].get("stage") in ("main", None)] or traces
        if not main:
            continue
        n, g = C.primary(main[0])
        if not n:
            continue
        name, gib = name or n, g
        med = _median_curve(main, n)
        if not med:
            continue
        last = i == len(runs) - 1
        ax.plot([f for f, _ in med], [v for _, v in med], lw=2.4 if last else 1.4,
                color="C3" if last else f"C{i % 10}", label=label)
        drawn.append((label, med))
    if len(drawn) < 1:
        plt.close(fig)
        return None, None, "none of the records has a training curve"
    ax.set(xlabel="fraction of the schedule", ylabel=name, title=title or f"{name}: training curves of the journey")
    ax.legend(fontsize=8)
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    alt = journey_alt(drawn, gib)
    return out, alt, None


def journey_alt(drawn: list[tuple[str, list[tuple[float, float]]]], gib: bool) -> str:
    """Alt text that states what the journey figure shows, with its numbers (kg-showcase's rule)."""
    if len(drawn) == 1:
        label, med = drawn[0]
        return f"Training curve of {label}: {med[0][1]:.4f} at {med[0][0]:.0%} of the schedule, {med[-1][1]:.4f} at the end"
    (l0, m0), (l1, m1) = drawn[0], drawn[-1]
    sign = 1 if gib else -1
    grid = [f for f, _ in m1]
    first = dict(m0)
    common = [f for f in grid if f in first]
    ahead = sum(sign * (dict(m1)[f] - first[f]) > 0 for f in common)
    end_gain = sign * (m1[-1][1] - m0[-1][1])
    where = ("at every point of the schedule" if common and ahead == len(common) else
             f"at {ahead} of {len(common)} points of the schedule")
    between = len(drawn) - 2
    steps = f"; {between} kept step{'s' if between != 1 else ''} between them" if between else ""
    return (f"{l1} leads {l0} {where}, {end_gain:+.4f} at the end "
            f"({m0[-1][1]:.4f} to {m1[-1][1]:.4f}){steps}")
