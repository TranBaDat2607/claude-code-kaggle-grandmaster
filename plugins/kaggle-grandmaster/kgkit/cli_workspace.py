"""`kgkit` commands that set up and look after a workspace: init, adopt, repo-guard, audit-repo, config,
permissions, vendor, update-check, whoami and status."""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from . import __version__
from .cli_compare import _blend_args, _seed_noise_line


PLUGIN_ROOT = Path(__file__).resolve().parents[1]


def _plugin_file(rel: str) -> Path | None:
    """A file of the plugin outside kgkit (a user-facing template such as templates/CLAUDE.competition.md): beside
    this kgkit, else in the plugin at $KGKIT_HOME (exported by its SessionStart hook), which is where it is when this
    kgkit is a copy made by `kgkit vendor` (only the package is copied). None when neither has it."""
    for base in (PLUGIN_ROOT, os.environ.get("KGKIT_HOME")):
        if base and (Path(base) / rel).is_file():
            return Path(base) / rel
    return None


# ---------------------------------------------------------------------------- commands
def _metric_choice(name: str) -> tuple[str, bool | None]:
    """(name to record, greater_is_better) for a metric given to init / adopt / config: a registered name or alias
    becomes the registry name and its direction; an unknown one is kept as given, direction None (the caller
    decides), with the closest registered metrics suggested."""
    from . import metrics as M

    try:
        m = M.get(name)
    except M.UnknownMetric:
        close = M.suggest(name)
        print(f"note: metric {name!r} is not in kgkit's registry"
              + (f" - did you mean {' or '.join(close)}?" if close else "")
              + " (`kgkit metrics` lists names and aliases). Commands that score predictions (`ledger add "
                "--pred`, `ledger compare`/`noise` with --truth, `blend`, `score`) need a registered name: "
                "`kgkit config metric=<name>`. For a metric kgkit lacks, score with the project's own code "
                "and log the number: `ledger add <name> <cv>`.")
        return name, None
    if m.name != M._key(name):
        print(f"metric: {name} -> {m.name} ({m.description})")
    return m.name, m.greater_is_better


def _state_from_args(a):
    from . import state as S

    st = S.CompetitionState(
        slug=a.slug, metric=a.metric or "", task=a.task or "", target=a.target or "", id_col=a.id_col or "",
        code_competition=a.code_competition, runtime_limit_hours=a.runtime_hours, internet_allowed=not a.no_internet,
        daily_submissions=a.daily_subs, deadline=a.deadline or "",
        validation=a.validation, holdout_n=a.holdout_n, eval_truth=a.eval_truth or "",
        eval_groups=a.eval_groups or "", public_lb_n=a.public_lb_n,
    )
    if a.metric:
        st.metric, gib = _metric_choice(a.metric)
        st.greater_is_better = (not a.lower_is_better) if gib is None else gib
        if gib is None:
            print(f"direction recorded: {'higher' if st.greater_is_better else 'lower'} is better"
                  + ("" if a.lower_is_better else " (pass --lower-is-better for an error or loss)"))
    if a.lower_is_better:
        st.greater_is_better = False
    return st


# The workspace layout `kgkit init` creates (templates/CLAUDE.competition.md says what goes where). work/ is ignored by
# git: probes, logs and downloads, so the repository stays readable when the competition ends and goes public.
WORKSPACE_DIRS = ("data", "src", "notebooks", "artifacts", "subs", "reports", "kernels", "studies", "work")


def cmd_init(a):
    from . import state as S

    root = Path(a.dir).resolve()
    st = _state_from_args(a)
    if (root / S.STATE_DIR / S.STATE_FILE).exists() and not a.force:
        raise SystemExit(f"{root / S.STATE_DIR / S.STATE_FILE} exists (use --force to overwrite)")
    st.save(root)
    for d in WORKSPACE_DIRS:
        (root / d).mkdir(exist_ok=True)
    # A repo's own .gitignore often names the downloaded files only, and a file made from them would be committed.
    # Only never-code files are named: what /kg-showcase removes at cleanup stays tracked (kgkit/repoguard.py).
    from . import repoguard as RG

    existed = (root / ".gitignore").is_file()
    added = RG.ensure_gitignore(root)
    if added and existed:
        print(f"added {len(added)} pattern(s) to .gitignore ({', '.join(added[:6])}{' ...' if len(added) > 6 else ''}): "
              "competition data, outputs, logs and credentials stay out of git")
    if (root / ".git").exists() or RG.toplevel(root) is not None:
        for note in RG.install_hooks(root):
            print(f"git hooks: {note}")
    tmpl = _plugin_file("templates/CLAUDE.competition.md")
    cm = root / "CLAUDE.md"
    if not cm.exists() and tmpl is None:
        print(f"note: CLAUDE.md not written: there is no templates/ beside this kgkit ({PLUGIN_ROOT / 'kgkit'}, a copy "
              "made by `kgkit vendor`?) and KGKIT_HOME is not the plugin's folder. Run this init again with --force "
              "and the plugin's kgkit: `kgkit init ...`")
    elif not cm.exists():
        text = tmpl.read_text(encoding="utf-8")
        for k, v in {"{{SLUG}}": st.slug, "{{METRIC}}": st.metric or "TBD",
                     "{{DIRECTION}}": "higher" if st.greater_is_better else "lower",
                     "{{TASK}}": st.task or "TBD", "{{TARGET}}": st.target or "TBD",
                     "{{CODE_COMP}}": "yes" if st.code_competition else "no",
                     "{{DEADLINE}}": st.deadline or "TBD"}.items():
            text = text.replace(k, str(v))
        cm.write_text(text, encoding="utf-8")
    print(f"initialised competition workspace for '{a.slug}' at {root}")


def cmd_adopt(a):
    """Workspace state for an existing project: only .kaggle-gm/ is written, the repo layout is left alone."""
    import datetime as dt

    from . import adopt as A
    from . import state as S

    root = Path(a.dir).resolve()
    found = A.detect(root, max_depth=4, max_dirs=20000, max_seconds=10) or {"slugs": [], "kernels": [],
                                                                          "internet_off": False, "evidence": []}
    if found["evidence"]:
        print(f"found: {', '.join(found['evidence'])}" + (f" ({', '.join(found['kernels'][:8])})" if found["kernels"] else ""))
    slug = a.slug
    if not slug:
        if len(found["slugs"]) != 1:
            raise SystemExit("pass the competition slug: " + (f"candidates {', '.join(found['slugs'])}"
                                                              if found["slugs"] else "none detected"))
        slug = found["slugs"][0]
        print(f"competition: {slug} (detected)")
    a.slug = slug
    state_file = root / S.STATE_DIR / S.STATE_FILE
    if state_file.exists() and not a.force:
        print(f"{state_file} exists: keeping it (use --force to rewrite it)")
        slug = S.load(root).slug
    else:
        st = _state_from_args(a)
        if found["internet_off"] and not a.no_internet:
            st.internet_allowed = False
            print("note: the competition kernels run with internet off; recorded internet_allowed=false")
        if found["internet_off"] and not a.code_competition:
            print("note: offline kernels with competition sources usually mean a code competition - "
                  "re-run with --force --code-competition --runtime-hours H if so")
        st.save(root)
        print(f"wrote {state_file.relative_to(root).as_posix()} for '{slug}' (no folders, .gitignore or CLAUDE.md created)")

    if a.no_submissions:
        text = None
    elif a.submissions_file:
        text = Path(a.submissions_file).read_text(encoding="utf-8")
    else:
        text, err = A.fetch_history(slug)
        if text is None:
            print(f"could not fetch the submission history ({err or 'kaggle CLI failed'}); "
                  f"retry with `kaggle competitions submissions {slug} --format json > subs.json` and "
                  f"`kgkit adopt {slug} --submissions-file subs.json`")
    if text is not None:
        try:
            recs = A.parse_submissions(text, slug)
        except ValueError as e:
            raise SystemExit(f"could not parse the submission history: {e}")
        added, skipped = A.import_submissions(root, recs)
        today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        n_today = sum(r["time_utc"].startswith(today) and r["status"] != "failed" for r in recs)
        scored = [r for r in recs if r["public_score"] is not None]
        print(f"submission history: {len(recs)} on Kaggle, {added} imported, {skipped} already logged; "
              f"{n_today} today (UTC), {len(scored)} with a public score")
    if not a.no_audit:  # an adopted repo has been in git, and maybe on GitHub, for weeks
        from . import audit as AU

        print()
        print("\n".join(AU.report(AU.run(root, max_seconds=120, log=_progress))))
        print()
    print("next: record past experiments in the ledger (`kgkit ledger import <name> <oof> --truth ... --folds ...` "
          "or `kgkit ledger add <name> <cv> <notes>`), mark the accepted one with `kgkit ledger decide <id> baseline`, "
          "then `kgkit status`")


def _progress(line: str) -> None:
    """A progress line on stderr, so a long command is visibly working and its report on stdout stays clean."""
    print(line, file=sys.stderr, flush=True)


def cmd_repo_guard(a):
    """Never-public files in what git would commit or push (kgkit/repoguard.py). Exit 1 when any
    would go."""
    from . import repoguard as RG

    root = RG.toplevel(a.dir)
    if root is None:
        raise SystemExit(f"{Path(a.dir).resolve()} is not in a git repository")
    if a.action == "install":
        added = RG.ensure_gitignore(root)
        print(f"added {len(added)} pattern(s) to .gitignore" if added else ".gitignore already names them all")
        notes = RG.install_hooks(root)
        for note in notes:
            print(f"git hooks: {note}")
        if len(notes) < len(RG.HOOKS):
            print("git hooks: pre-commit and pre-push check your own commits and pushes too")
        return
    if a.action == "hook":
        sys.exit(RG._hook_main(a.paths))
    if a.action == "local":
        if not a.paths:
            raise SystemExit("name the files to keep on this machine only: `kgkit repo-guard local <path> ...`")
        print("\n".join(RG.keep_local(root, a.paths, cwd=Path(a.dir))))
        return
    if a.push is not None:
        items, staged_files = RG.pushed(root, a.push or ["HEAD"], a.remote), False
    else:
        items, staged_files = RG.staged(root) + (RG.modified(root) if a.all else []), True
    refused = RG.check(root, items)
    if refused:
        sys.stderr.write(RG.report(refused, staged_files) + "\n")
        sys.exit(1)


def cmd_audit_repo(a):
    """Is competition data in git (files, history, what `git add -A` would commit), and is the repository public?
    Exit status 1 when a leak is found."""
    from . import audit as AU

    res = AU.run(a.dir, a.data, max_seconds=a.max_seconds, max_blob_mb=a.max_blob_mb, online=not a.offline,
                 fix_gitignore=a.fix_gitignore, log=_progress)
    print("\n".join(AU.report(res)))
    sys.exit(1 if res["leaks"] else 0)


def cmd_config(a):
    """Show or change fields of .kaggle-gm/competition.json (typed like the field's default)."""
    import dataclasses

    from . import state as S

    root = S.find_root()
    st = S.load()
    if st is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
    fields = {f.name: f for f in dataclasses.fields(st)}
    if not a.set:
        for k in fields:
            print(f"{k} = {json.dumps(getattr(st, k))}")
        return
    direction_given = any(kv.partition("=")[0].strip().replace("-", "_") == "greater_is_better" for kv in a.set)
    for kv in a.set:
        k, sep, v = kv.partition("=")
        k = k.strip().replace("-", "_")
        if not sep or k not in fields:
            raise SystemExit(f"expected KEY=VALUE with KEY one of {', '.join(fields)}; got {kv!r}")
        if k == "final_picks_confirmed":
            raise SystemExit("final_picks_confirmed is set by `kgkit final`, which reads Kaggle's selection; "
                             "it cannot be set by hand")
        cur = getattr(st, k)
        if isinstance(cur, dict):
            raise SystemExit("skip_kinds is set by `kgkit ledger levers --skip KIND \"<why>\"`")
        if v.strip().lower() in ("", "none", "null"):
            val = (None if k in ("runtime_limit_hours", "holdout_n", "holdout_se", "public_lb_n", "rope")
                   else [] if isinstance(cur, list) else "")
        elif isinstance(cur, bool):
            val = v.strip().lower() in ("1", "true", "yes", "on")
        elif k in ("daily_submissions", "final_submissions", "holdout_n", "public_lb_n"):
            val = int(v)
        elif k in ("runtime_limit_hours", "holdout_se", "rope"):
            val = float(v)
        elif isinstance(cur, list):
            val = [x.strip() for x in v.split(",") if x.strip()]
            if k == "final_picks":
                val = _final_picks(root, st, val)
        else:
            val = v.strip()
        if k == "validation" and val not in S.VALIDATION_MODES:
            raise SystemExit(f"validation must be one of {', '.join(S.VALIDATION_MODES)}")
        if k == "metric" and val:
            val, gib = _metric_choice(val)
            if gib is not None and not direction_given and gib != st.greater_is_better:
                st.greater_is_better = gib
                print(f"greater_is_better = {json.dumps(gib)} (the metric's direction)")
        setattr(st, k, val)
        print(f"{k} = {json.dumps(val)}")
        if k == "final_picks":
            if val != cur:  # a hand-typed list is only intended until `kgkit final` reads it back from Kaggle
                st.final_picks_confirmed = ""
            if val and not st.final_picks_confirmed:
                print("note: intended picks only; `kgkit status` and the session brief keep warning until "
                      "`kgkit final` reads them back from Kaggle")
    st.save(root)


def _final_picks(root, st, refs: list[str]) -> list[str]:
    """``config final_picks=0027,0025``: ledger ids (a ref that is no record is kept as written), with a warning for a
    fitted pick and for more picks than the competition takes."""
    from . import evalset as E
    from .experiment import Ledger

    led, out = Ledger(root), []
    for ref in refs:
        try:
            r = led.get(ref)
        except KeyError:
            print(f"note: {ref!r} is not a ledger record; kept as written")
            out.append(ref)
            continue
        out.append(r["id"])
        if E.lb_fitted(r):
            print(f"WARNING: {r['id']} is tagged public-lb-fitted: its public score says nothing about the private "
                  "one, so it must not be a final pick")
    if len(out) > max(1, st.final_submissions or 2):
        print(f"note: {len(out)} picks, but the competition takes {st.final_submissions}")
    return out


def cmd_permissions(a):
    """List the allow rules, which are already set, and with --write merge the missing ones into the workspace's
    .claude/settings.local.json."""
    from pathlib import Path

    from . import permissions as PM
    from . import state as S

    root = S.find_root() or Path.cwd()
    if a.write:
        try:
            path, added = PM.write(root)
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"{path}: added {len(added)} rule(s)" if added else f"{path}: every rule was already there")
        print("kgkit calls outside these still ask, and so do submits, pushes and uploads.")
        return
    have = PM.present(root)
    print(f"Allow rules for kgkit's local bookkeeping and read-only calls ({len(have)} of {len(PM.rules())} set):")
    for r in PM.rules():
        print(f"  {'set    ' if r in have else 'missing'}  {r}")
    print("Never included: " + ", ".join(f"kgkit {n}" for n in PM.NEVER) + " (they spend quota, publish, run a "
          "command they are given, or redraw the folds), nor any Kaggle submit, push or upload.")
    if len(have) < len(PM.rules()):
        print("`kgkit permissions --write` adds the missing ones to .claude/settings.local.json (personal, git-ignored).")


def cmd_status(a):
    from . import state as S
    from . import evalset as E
    from . import finals as FN
    from .experiment import Ledger, fmt_cv

    st = S.load(a.dir)
    if st is None:
        print("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json). Run: kgkit init <slug>")
        return
    root = S.find_root(a.dir)
    led = Ledger(root)
    recs = led.records()
    direction = "higher" if st.greater_is_better else "lower"
    print(f"# {st.slug}  —  metric: {st.metric or '?'} ({direction} is better), task: {st.task or '?'}")
    bits = []
    if st.code_competition:
        bits.append(f"CODE COMPETITION (runtime {st.runtime_limit_hours or '?'}h, internet {'on' if st.internet_allowed else 'OFF'})")
    bits.append(f"{st.daily_submissions} subs/day, {st.final_submissions} final picks")
    if st.holdout:
        bits.append(f"validation: {st.validation}" + (f" (holdout n={st.holdout_n})" if st.holdout_n else ""))
    print("; ".join(bits))
    from . import gpu as G

    # the same lines as the session brief (one implementation, so the two cannot drift)
    print(S.deadline_line(st))
    if not a.offline:
        from . import adopt as A

        added, why = A.sync(root, st.slug)
        if why:
            print(f"could not ask Kaggle for the submission list ({why}); counting the local log only")
        elif added:
            print(f"added {added} submission(s) from Kaggle's list that the local log was missing")
    print(S.submissions_line(root, st))
    print(G.quota_line(root) or "Kaggle GPU quota: not fetched yet (`kgkit gpu quota` caches it)")
    if G.cpu_torch_line():
        print(G.cpu_torch_line())
    from . import permissions as PM

    if PM.status_line(root):
        print(PM.status_line(root))
    from . import vault as V

    vault_line = V.status_line(root, recs)  # the same line as the session brief
    if vault_line:
        print(vault_line)
    print(f"experiments logged: {len(recs)}")
    from . import resolution as RS

    print(RS.line(RS.check(root, st, recs)))
    if recs:
        best = led.best(1)
        borrowed = led.borrowed_scores()
        tags = sorted({t for r in borrowed for t in r.get("tags") or ()
                       if t in (*E.LB_ONLY_TAGS, *E.LB_FITTED_TAGS)})
        left_out = (f"; {len(borrowed)} record(s) with a CV that is not their own left out ({', '.join(tags)})"
                    if borrowed else "")
        if best:
            print(f"best CV: {best[0]['cv']:.5f} ({best[0]['id']}{left_out})")
        elif borrowed:
            print(f"best CV: none of its own{left_out}")
        base = led.baseline(fallback=False)
        if base is not None:
            print(f"accepted baseline: {fmt_cv(base)} ({base['id']}, {base.get('decision')}) - new ideas are "
                  f"compared against this, not against the best CV")
        else:
            print("no accepted baseline yet: mark one with `kgkit ledger decide <id> baseline`")
        from . import curves as CV

        cline = CV.brief_line(base if base is not None else best[0] if best else {},
                              "baseline" if base is not None else "best run")
        if cline:
            print(cline)
        for t, h in led.heads().items():  # the other model lines (#133): each compared with its own baseline
            if base is None or h["id"] != base["id"]:
                print(f"  track {t}: {fmt_cv(h)} ({h['id']})")
        if _seed_noise_line(led):
            print(_seed_noise_line(led))
        for line in E.ensemble_advice(recs, _blend_args(led, st)):
            print(line)
        n_dec = led.decisions_on_evalset()
        if st.holdout and n_dec >= 10:
            print(f"{n_dec} keep/discard decisions taken on this fixed holdout: each one spends a little of it, and "
                  "there is no fresh split to re-check on. Settle close calls on the public LB as well, and treat "
                  "marginal KEEPs as provisional (`kgkit ledger lineage`).")
        elif not st.holdout and n_dec >= 20:
            print(f"{n_dec} keep/discard decisions taken on the current folds: the CV is getting optimistic. "
                  f"Re-check the accepted chain on a fresh fold seed: `kgkit recheck --chain "
                  f"{(led.baseline(fallback=False) or {}).get('id', '<baseline>')} --seed 7` (the plan; --execute "
                  "re-runs each kept step and says which held)")
        bl, fitted = FN.public_headline(recs, st)
        if bl is not None or fitted is not None:
            head = (f"best public LB: {bl['lb_public']:.5f} ({bl['id']}, CV {fmt_cv(bl)}"
                    + (", public-tuned" if E.public_tuned(bl) else "") + ")" if bl is not None else
                    "best public LB: none that is not public-LB fitted")
            print(head + (f"; {FN.fitted_display_note(fitted)}" if fitted is not None else ""))
        for line in FN.lines(root, st, recs):  # the same lines as the session brief
            print(line)
        from . import progress as PG

        for line in PG.lines(root, st, recs):  # plateau and crowd, as in the session brief
            print(line)
        agreement = led.cv_lb_summary() or led.noise_note()  # the noise line rides on the CV-LB line when there is one
        if agreement:
            print(agreement)
        from . import layout as LY

        for line in LY.journey_lines(st, recs):  # phase and undecided records, as in the session brief
            print(line)
        print()
        print(led.table(a.n))
    from .backlog import Backlog

    from . import challenge as CH

    top = CH.top_lines(root, Backlog(root).ranked()[:3], "top of the backlog")
    if top:
        print("\n" + "\n".join(top))
    from . import findings as FD

    found = FD.brief_line(root)
    if found:
        print("\n" + found)
    from . import layout as LY

    layout = LY.brief_line(root)
    if layout:
        print("\n" + layout)


def cmd_vendor(a):
    src, dest = PLUGIN_ROOT / "kgkit", Path(a.dest) / "kgkit"
    if dest.resolve() == src or dest.resolve() in src.parents:  # dest is removed before copying: it holds the source
        raise SystemExit(f"{dest} is the kgkit running this command ({__version__}): nothing to copy. A copy is "
                         f"refreshed from the plugin's kgkit: `kgkit vendor {a.dest}`")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"copied kgkit {__version__} from {src} to {dest}")


def cmd_update_check(a):
    from . import update as U

    print(U.report(U.check()))


def cmd_whoami(a):
    from . import gpu as G

    user = G.kaggle_username()
    if not user:
        raise SystemExit("unknown: set KAGGLE_USERNAME, or authenticate the Kaggle CLI (skill kaggle-cli)")
    print(user)
