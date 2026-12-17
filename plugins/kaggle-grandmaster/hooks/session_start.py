"""SessionStart: expose kgkit to the session and, inside a competition workspace, inject a compact
status brief (facts, deadline countdown, best CV/LB, accepted baseline, CV-LB agreement, a plateau of the
accepted baseline or a crowd around it on the public LB (``kgkit.progress``), recent experiments, top of the idea
backlog, submissions today, lessons from past competitions). After the deadline the brief is short: what is left to do (standing, finals, post-mortem, repo audit, lessons; ``finals.ended_lines``)
instead of the CV, submission and GPU lines. Outside a
workspace, a repo with signs of Kaggle work (kernel-metadata.json, competition URLs) is pointed at
/kg-adopt rather than the full /kg-start bootstrap."""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path

try:
    import _common as C
    from kgkit import __version__ as KGKIT_VERSION
except Exception:  # pragma: no cover - fail open
    sys.exit(0)
try:
    from kgkit import audit as AU  # imported here only: the tool hooks never need it
except Exception:  # pragma: no cover - the brief works without its audit lines
    AU = None
try:
    from kgkit import layout as LY
except Exception:  # pragma: no cover - the brief works without its layout line
    LY = None

KGKIT_HOME = C.PLUGIN_ROOT.as_posix()
VERSION_RE = re.compile(r"""^__version__\s*=\s*["']([^"']+)["']""", re.MULTILINE)


def _export_env() -> None:
    env_file = os.environ.get("CLAUDE_ENV_FILE")
    if not env_file:
        return
    try:
        with open(env_file, "a", encoding="utf-8") as f:
            f.write(f'export KGKIT_HOME="{KGKIT_HOME}"\n')
    except OSError:
        pass


def _pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def _own_cv(r: dict, holdout: bool = False) -> bool:
    return C.EV.own_score(r, holdout)


def vendored_note(root: Path) -> str:
    """Copies of kgkit in the workspace or a folder of it (`kgkit vendor third_party`) whose version is not the plugin's:
    scripts that import one, and `python -m kgkit` run from one, run that version, which a plugin update leaves as
    it was."""
    found = []
    for d in [root, *sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))]:
        init = d / "kgkit" / "__init__.py"
        try:
            if not init.is_file() or init.resolve().parent == C.PLUGIN_ROOT / "kgkit":
                continue
            m = VERSION_RE.search(init.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        version = m.group(1) if m else "of no known version"
        if version != KGKIT_VERSION:
            found.append((d.relative_to(root).as_posix(), version))
    if not found:
        return ""
    copies = "; ".join(f"{'' if d == '.' else d + '/'}kgkit is {v}" for d, v in found)
    one = len(found) == 1
    return (f"Vendored kgkit not at the plugin's version {KGKIT_VERSION}: {copies}. Scripts that import a copy, and "
            f"`python -m kgkit` run from one, run its version. Refresh {'it' if one else 'each'} with the plugin's "
            f"kgkit: `kgkit vendor {found[0][0] if one else '<folder>'}` (later "
            "experiments then run the new code).")


def ledger_line(st, recs: list[dict]) -> str:
    """Experiments logged, the best score of their own, the best public LB and how CV tracked it."""
    holdout = getattr(st, "holdout", False)
    scored = [r for r in recs if _own_cv(r, holdout) and not r.get("recheck")]
    best = sorted(scored, key=lambda r: r["cv"], reverse=st.greater_is_better)[:1]
    with_lb = [r for r in recs if isinstance(r.get("lb_public"), (int, float))]
    s = f"Ledger: {len(recs)} experiments"
    if best:
        s += f"; best {'holdout' if holdout else 'CV'} {best[0]['cv']:.5f} ({best[0]['id']})"
    if with_lb:
        try:
            bl, fitted = C.FN.public_headline(recs, st)
        except Exception:  # the brief must survive a malformed record
            bl, fitted = None, None
        if bl is not None:
            s += (f"; best public LB {bl['lb_public']:.5f} ({bl['id']}"
                  + (", public-tuned" if C.EV.public_tuned(bl) else "") + ")")
        else:
            s += "; no public LB score that is not public-LB fitted"
        s += f" ({C.FN.fitted_display_note(fitted)})" if fitted is not None else ""
        pairs = [r for r in with_lb if _own_cv(r, holdout) and not r.get("recheck")]
        corr = _pearson([r["cv"] for r in pairs], [r["lb_public"] for r in pairs])
        if corr is not None and len({round(r["cv"], 12) for r in pairs}) >= 4:
            s += (f"; CV-LB pearson {corr:.2f} over {len(pairs)} subs"
                  + (" (holdout CV: noisy)" if holdout else ""))
    return s + "."


def journey_lines(st, recs: list[dict]) -> list[str]:
    return LY.journey_lines(st, recs) if LY is not None else []


def layout_line(root: Path) -> str:
    return LY.brief_line(root) if LY is not None else ""


def ended(st) -> bool:
    days = C.S.deadline_days(st)
    return days is not None and days < 0


def ended_brief(root: Path, st, lines: list[str]) -> str:
    """After the deadline: what is left to do (standing, finals, post-mortem, repo audit, lessons) instead of the
    CV, submission, GPU and inference-budget lines, which no longer apply."""
    lines.extend(C.FN.ended_lines(root, st))
    if AU is not None:
        lines.extend(AU.brief_lines(root))  # competition data in git matters most now, before anything goes public
    recs = C.ledger_records(root)
    if recs:
        lines.append(ledger_line(st, recs))
    layout = layout_line(root)  # before the repo goes public
    if layout:
        lines.append(layout)
    return "\n".join(lines)


def brief(root: Path) -> str:
    st = C.S.load(root)
    lines = []
    if st is None:
        return ""
    direction = "higher" if st.greater_is_better else "lower"
    lines.append(f"Competition workspace: **{st.slug}** — metric {st.metric or '?'} ({direction} is better), "
                 f"task {st.task or '?'}, target `{st.target or '?'}`; {C.S.deadline_line(st)}.")
    if ended(st):
        return ended_brief(root, st, lines)
    if st.code_competition:
        lines.append(f"CODE COMPETITION: runtime limit {st.runtime_limit_hours or '?'}h, internet "
                     f"{'allowed' if st.internet_allowed else 'OFF'} — budget inference early.")
    if AU is not None:
        lines.extend(AU.brief_lines(root))  # competition data in git, from the cached `kgkit audit-repo`
    holdout = getattr(st, "holdout", False)
    if holdout:
        noise = C.EV.recent_noise(root, C.EV.current_key(root, st))
        judge = (f"measured {C.EV.format_noise(noise)} (`kgkit ledger compare`)" if noise else
                 "judge differences with `kgkit ledger compare` on stored holdout predictions (paired), not by the "
                 "holdout size")
        lines.append("Validation: fixed holdout" + (f" (n={st.holdout_n})" if st.holdout_n else "")
                     + f" + public LB, no OOF/K-fold: {judge}; error analysis runs on the holdout predictions; "
                       "public notebooks are judged on inputs and public score.")
    recs = C.ledger_records(root)
    vault_line = C.V.status_line(root, recs)  # the same line as `kgkit status`
    if vault_line:
        lines.append(vault_line + ".")
    if recs:
        scored = [r for r in recs if _own_cv(r, holdout) and not r.get("recheck")]
        lines.append(ledger_line(st, recs))
        accepted = C.EV.accepted_baseline(recs)
        if accepted is not None:
            cv = f"CV {accepted['cv']:.5f}" if isinstance(accepted.get("cv"), (int, float)) else "LB-only"
            lines.append(f"Accepted baseline (compare new ideas against this): {accepted['id']} {cv}.")
            try:
                from kgkit import curves as CU  # what the baseline's training curves say, and their hint

                cline = CU.brief_line(accepted, "Baseline")
            except Exception:  # noqa: BLE001  - the brief never fails on it
                cline = None
            if cline:
                lines.append(cline + ".")
            others = [(t, h) for t, h in C.EV.track_heads(recs).items() if h["id"] != accepted["id"]]
            if others:  # #133: each model line is compared with its own baseline, a blend with the best blend
                lines.append("Other model lines (a record is compared with its nearest kept ancestor, else its "
                             "track's baseline): " + "; ".join(
                                 f"track {t} {h['id']}" + (f" CV {h['cv']:.5f}" if isinstance(h.get("cv"), (int, float))
                                                          else "") for t, h in others) + ".")
            lines.extend(C.EV.ensemble_advice(recs))
        elif len(scored) >= 2:
            lines.append("No accepted baseline yet: decide one (`kgkit ledger decide <id> baseline`) so experiments "
                         "are compared against a deliberate choice, not the luckiest CV.")
        lines.extend(C.FN.lines(root, st, recs))  # a warning when Kaggle would auto-select a public-LB fitted file
        lines.extend(C.PG.lines(root, st, recs))  # a plateau of the honest track, a crowd on the public LB
        for r in recs[-3:]:
            note = (r.get("notes") or "").replace("\n", " ")[:80]
            cv = f"{r['cv']:.5f}" if isinstance(r.get("cv"), (int, float)) else "?"
            lines.append(f"  - {r['id']}: CV {cv} {('— ' + note) if note else ''}")
        lines.extend(journey_lines(st, recs))
        try:
            from kgkit import phasecard as PC  # the history in a line per closed phase, however long it was

            lines.extend(PC.brief_lines(root))
        except Exception:  # noqa: BLE001 - the brief never fails on it
            pass
    else:
        lines.append("Ledger is empty — next step is usually " + ("/kg-baseline (log holdout scores with `kgkit ledger "
                     "add`)." if holdout else "/kg-cv then /kg-baseline."))
    top = C.B.Backlog(root).ranked()[:3]
    try:
        from kgkit import challenge as CH  # which top idea owes a challenge before it runs

        lines.extend(CH.top_lines(root, top, "Backlog top"))
    except Exception:  # noqa: BLE001  - the brief never fails on it
        if top:
            lines.append("Backlog top: " + "; ".join(f"#{i['id']} {i['idea'][:60]}" for i in top) + ".")
    try:
        from kgkit import grind as GR  # a loop in progress: continued, not restarted or forgotten (#125)

        grind = GR.brief_line(root)
    except Exception:
        grind = ""
    if grind:
        lines.append(grind)
    try:
        from kgkit import findings as FD  # what data-detective asked and found: not asked twice, read by /kg-ideas

        found = FD.brief_line(root)
    except Exception:
        found = ""
    if found:
        lines.append(found)
    try:
        from kgkit import pins as PN  # pins past their date or whose idea is over

        pin_line = PN.brief_line(root)
    except Exception:  # noqa: BLE001 - the brief never fails on it
        pin_line = ""
    if pin_line:
        lines.append(pin_line)
    lines.append(C.S.submissions_line(root, st) + ".")
    gq = C.G.quota_line(root)
    if gq:
        lines.append(gq)
    try:
        cpu_torch = C.G.cpu_torch_line()
    except Exception:
        cpu_torch = ""
    if cpu_torch:
        lines.append(cpu_torch)
    if not holdout and not (root / "data" / "folds.csv").exists():
        lines.append("No data/folds.csv yet — freeze the CV scheme before comparing experiments (/kg-cv). If "
                     "decisions are made on a fixed holdout + the public LB instead, record that: "
                     "`kgkit config validation=holdout+lb holdout_n=<rows>`.")
    try:
        vendored = vendored_note(root)
    except OSError:
        vendored = ""
    if vendored:
        lines.append(vendored)
    layout = layout_line(root)
    if layout:
        lines.append(layout)
    return "\n".join(lines)


def lessons(root: Path | None = None) -> str:
    """Lessons of past competitions of this workspace's kind, the rule of each (``kgkit.lessons``)."""
    try:
        from kgkit import lessons as LS

        st = C.S.load(root) if root is not None else None
        return LS.brief_from_home(getattr(st, "task", None))
    except Exception:  # noqa: BLE001 - the brief never fails on it
        return ""


def no_workspace(cwd: str) -> str:
    """Point a mid-competition repo at adoption; /kg-start is the full bootstrap for a new competition."""
    try:
        found = C.A.detect(cwd)
    except (OSError, ValueError):
        found = None
    if not found:
        return "Not in a competition workspace. Start one with /kaggle-grandmaster:kg-start <competition-slug>."
    slug = found["slugs"][0] if len(found["slugs"]) == 1 else "<competition-slug>"
    seen = ", ".join(found["evidence"])
    if found["slugs"]:
        seen += f"; competition {' / '.join(found['slugs'][:3])}"
    flags = " --code-competition --runtime-hours <H> --no-internet" if found["internet_off"] else ""
    return (f"This repo looks like existing Kaggle work ({seen}) but has no .kaggle-gm/ workspace, so submission "
            f"logging, the daily-budget checks, this status brief and `kgkit status`/`ledger` are off. Adopt it in "
            f"place with /kaggle-grandmaster:kg-adopt {slug} (writes only .kaggle-gm/, imports past submissions; "
            f"or `kgkit adopt {slug}{flags} --deadline <date>`). Use /kg-start only for a new competition: "
            f"it bootstraps data, folds and a baseline from scratch.")


# After a compaction Claude Code re-attaches the skills invoked in the session, newest first: each with its first
# 5,000 tokens, 25,000 in all; the older ones are gone (#188). Its estimate: ~2.7 characters a token.
REATTACH_EACH, REATTACH_ALL, CHARS_PER_TOKEN = 5_000, 25_000, 2.7
PLUGIN_NAME = "kaggle-grandmaster"
COMMAND_TAG = re.compile(r"<command-name>/?([\w:.-]+)</command-name>")


def invoked_skills(transcript: str | os.PathLike) -> list[str] | None:
    """The skills invoked in a session (the Skill tool, or a slash command), newest first, each once; plugin skills
    by their bare name, others as named. None when the transcript cannot be read."""
    import json

    order: list[str] = []
    try:
        with open(transcript, encoding="utf-8") as f:
            for line in f:
                if '"Skill"' not in line and "<command-name>" not in line:
                    continue
                try:
                    content = (json.loads(line).get("message") or {}).get("content")
                except (ValueError, AttributeError):
                    continue
                items = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    if it.get("type") == "tool_use" and it.get("name") == "Skill":
                        order.append(str((it.get("input") or {}).get("skill") or ""))
                    elif it.get("type") == "text":
                        order += COMMAND_TAG.findall(str(it.get("text") or ""))
    except OSError:
        return None
    out: list[str] = []
    for name in reversed(order):
        name = name[len(PLUGIN_NAME) + 1:] if name.startswith(PLUGIN_NAME + ":") else name
        if name and name not in out:
            out.append(name)
    return out


def _skill_tokens(name: str) -> int:
    """A plugin skill's size in tokens, as Claude Code estimates it; another skill counts as the most that comes back."""
    try:
        return math.ceil(len((C.PLUGIN_ROOT / "skills" / name / "SKILL.md").read_text(encoding="utf-8"))
                         / CHARS_PER_TOKEN)
    except (OSError, ValueError):
        return REATTACH_EACH


def dropped_skills(invoked: list[str]) -> list[str]:
    """The plugin skills of ``invoked`` (newest first) that a compaction did not re-attach: past the 25,000 tokens."""
    used, out = 0, []
    for name in invoked:
        used += min(_skill_tokens(name), REATTACH_EACH)
        if used > REATTACH_ALL and (C.PLUGIN_ROOT / "skills" / name / "SKILL.md").is_file():
            out.append(name)
    return out


def after_compaction(payload: dict) -> str:
    """The brief's note after a compaction; the router forgets the skills it dropped, so it suggests them again."""
    seen = C.router_seen_file(payload.get("session_id"))
    invoked = invoked_skills(payload["transcript_path"]) if payload.get("transcript_path") else None
    if invoked is None:  # no transcript to tell: as before #188, the router forgets them all
        try:
            if seen is not None:
                seen.unlink(missing_ok=True)
        except OSError:
            pass
        return ("[kaggle-grandmaster] The conversation was compacted: plugin skills came back with only their first "
                "~5,000 tokens, and the oldest may be gone. Before going on, load again with the Skill tool the "
                "kaggle-grandmaster skills the current task needs.")
    gone = dropped_skills(invoked)
    if not gone:
        return ""
    try:
        if seen is not None and seen.is_file():
            import json

            kept = [x for x in json.loads(seen.read_text(encoding="utf-8")) if x not in gone]
            seen.write_text(json.dumps(kept), encoding="utf-8")
    except (OSError, ValueError, TypeError):
        pass
    return ("[kaggle-grandmaster] The conversation was compacted and these skills did not come back (the most "
            "recent come back, 25,000 tokens in all): " + ", ".join(gone) + ". Load again with the Skill tool those "
            "the current task needs, and only those.")


def main() -> None:
    payload = C.read_input()
    _export_env()
    C.mark_session_start(payload)  # the audit backstop (audit_stop.py) asks only about runs logged since
    parts = ["[kaggle-grandmaster] kgkit is a command on the Bash tool's PATH: run `kgkit <cmd>` with the Bash tool "
             f"(also on Windows; `kgkit --help` lists the commands). Templates in {KGKIT_HOME}/templates."]
    if payload.get("source") == "compact":  # skills that did not come back: suggested and loaded again (#125, #188)
        note = after_compaction(payload)
        if note:
            parts.append(note)
    root = C.workspace(payload)
    if root is not None and payload.get("source") == "compact":
        try:  # `kgkit grind next` gives its warnings once per session: once more after the summary (#184)
            from kgkit import grind as GR

            GR.forget_said(root, payload.get("session_id"))
        except Exception:
            pass
    if root is not None:
        C.RG.refresh_hooks(root)  # a plugin update moved kgkit: the git hooks follow it
        b = brief(root)
        if b:
            parts.append(b)
            st = C.S.load(root)
            if st is not None and not ended(st):
                frozen = "fixed holdout" if st.holdout else "frozen folds"
                parts.append(f"Follow the workspace CLAUDE.md rules ({frozen}, log every run, validate before "
                             "submitting).")
        les = lessons(root)
        if les:
            parts.append(les)
    else:
        parts.append(no_workspace(payload.get("cwd") or os.getcwd()))
    C.emit("SessionStart", additionalContext="\n".join(parts))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        pass
    sys.exit(0)
