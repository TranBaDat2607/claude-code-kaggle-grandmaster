"""Command line interface: ``kgkit <command>``.

Commands
  init        create a competition workspace (.kaggle-gm/, folders, CLAUDE.md)
  adopt       adopt an existing project mid-competition: .kaggle-gm/ only, past submissions imported
  audit-repo  competition data in git (files, history, uncommitted) and whether the GitHub remote is public
  config      show or set competition.json fields (validation=holdout+lb, holdout_n, deadline, ...)
  status      one-screen summary: competition, best CV, CV-LB correlation, recent experiments
  folds       write folds.csv with a leak-free strategy and print the fold report
  eda         markdown EDA report with red flags
  adv         adversarial validation (train vs test)
  scan        order | dupes | entities | missing | stability | slices | all  — ranked anomalies for data-detective
  score       score a prediction column against a truth column with a registered metric
  metrics     list registered metrics
  ledger      list | best | show | lb | add | change | tag | compare | noise | decide | baseline | lineage | dag |
              import | phase | journey
  final       which submissions Kaggle has selected as finals, and whether auto-selection would pick a fitted file
              (`final pick`: the set of finals with the best expected private score, simulated)
  standing    rank, team count, medal cut-offs and ties on the leaderboard Kaggle shows (private after the end)
  exp         finish  - compare a logged run with its baseline, record the decision, close its backlog idea
  audit       check | dossier | status | record  - the experiment audit: edge checks, the dossier for
              validation-auditor, what each record still needs
  backlog     add | list | set | render | fidelity  — the ranked idea backlog (human vs GPU hours)
  findings    add | set | list | render  — what data-detective asked of the data and found
  challenge   tier | dossier | evidence | status | calibration | record  — data-detective's challenge of a costly
              or bold idea before it runs (GO / PROBE / DROP)
  features    search  — generate and screen thousands of candidate features on the frozen folds
  kernels     top | pull | review  — study and reproduce public notebooks
  discussions sync | top | search | solutions | read  — competition forum (live, or Meta Kaggle)
  pages       the competition's own pages (evaluation, rules, data description) as text, via the Kaggle CLI
  recheck     re-draw the folds with a new seed, re-run old vs current pipeline: does the gain survive?
  blend       hill / weights / rank / multi-level stack / residual stack over ledger OOFs + submission
  validate    validate a submission against sample_submission
  vendor      copy kgkit into a project or a Kaggle dataset folder (for offline kernels)
  whoami      your Kaggle username (KAGGLE_USERNAME, kaggle.json or `kaggle config view`; never the key)
  update-check  is a newer kaggle-grandmaster released, and the command that installs it (/kg-update)
  permissions   the allow rules for kgkit's bookkeeping calls; --write adds them to .claude/settings.local.json
  grind         a /kg-grind loop's state: start (--resume), status, note --started, stop
  screen        new | list | show | control  — frozen subsets cheap runs share (KG_SCREEN), compared with a control
  sweep         new | run | status | decide  — many variants by successive halving over screens, best of N at the end
  datasets    pull  — download a dataset, file by file when the whole-dataset download returns 404
  gpu         quota | plan | build | push | status | wait | collect | repush | release | cancel | log  — Kaggle GPUs/TPUs
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

from . import __version__
from . import dag as _dag

PLUGIN_ROOT = Path(__file__).resolve().parents[1]


def _plugin_file(rel: str) -> Path | None:
    """A file of the plugin outside kgkit (a user-facing template such as templates/CLAUDE.competition.md): beside
    this kgkit, else in the plugin at $KGKIT_HOME (exported by its SessionStart hook), which is where it is when this
    kgkit is a copy made by `kgkit vendor` (only the package is copied). None when neither has it."""
    for base in (PLUGIN_ROOT, os.environ.get("KGKIT_HOME")):
        if base and (Path(base) / rel).is_file():
            return Path(base) / rel
    return None


def _read(path: str):
    import pandas as pd

    p = Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".feather":
        return pd.read_feather(p)
    return pd.read_csv(p)


def _col(spec: str):
    """'file.csv:col' -> Series."""
    path, _, col = spec.rpartition(":")
    if not path or (len(path) == 1 and path.isalpha()):  # windows drive letter, no column
        raise SystemExit(f"expected FILE:COLUMN, got {spec!r}")
    return _read(path)[col]


def _cols(spec: str) -> tuple[str, list[str]]:
    """'file.csv:a,b' -> ('file.csv', ['a', 'b'])."""
    from .evalset import split_spec

    try:
        return split_spec(spec)
    except ValueError as e:
        raise SystemExit(str(e))


def _frame(spec: str):
    """'file.csv:a,b' -> the file and its requested columns, checked to exist."""
    path, cols = _cols(spec)
    df = _read(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} has no column(s) {', '.join(missing)}")
    return df, cols


def _truth(spec: str):
    """Training target as a numpy array; string/bool labels become sorted-class codes (the template encoding).
    Several columns (``FILE:a,b,c``, e.g. one per label of a multilabel target) give a 2-D numeric array."""
    import numpy as np
    import pandas as pd

    df, cols = _frame(spec)
    if len(cols) > 1:
        bad = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c]) or df[c].isna().any()]
        if bad:
            raise SystemExit(f"multi-column truth must be numeric without gaps (0/1 per label); not: {', '.join(bad)}")
        return df[cols].to_numpy()
    y_raw = df[cols[0]]
    if pd.api.types.is_numeric_dtype(y_raw) and not pd.api.types.is_bool_dtype(y_raw):
        return y_raw.to_numpy()
    classes, y = np.unique(y_raw.astype(str).to_numpy(), return_inverse=True)
    print("encoded truth labels: " + ", ".join(f"{c}={i}" for i, c in enumerate(classes)))
    return y


def _preds(spec: str, truth_spec: str | None = None, id_col: str = ""):
    """Predictions as a numpy array: a ``.npy`` file, or ``FILE:COL[,COL...]``. When the prediction file and the
    truth file both have ``id_col``, rows are put in the truth's order; otherwise they must already match it."""
    import numpy as np

    if spec.endswith(".npy"):
        return np.load(spec)
    df, cols = _frame(spec)
    if truth_spec and id_col and id_col in df.columns:
        tdf, _ = _frame(truth_spec)
        if id_col in tdf.columns:
            import pandas as pd

            ids = pd.Index(df[id_col])
            if not ids.is_unique:
                raise SystemExit(f"{spec}: {id_col} has duplicate values, cannot align to the truth rows")
            pos = ids.get_indexer(tdf[id_col])
            if (pos < 0).any():
                raise SystemExit(f"{spec}: {(pos < 0).sum()} {id_col} value(s) of the truth file have no prediction")
            df = df.iloc[pos]
    out = df[cols].to_numpy()
    return out[:, 0] if len(cols) == 1 else out


def _load_pred(led, ref: str, n: int | None):
    """OOF of a ledger experiment, or of a per-fold artefact folder (artifacts/<name>/fold<k>_oof.npy +
    fold<k>_idx.npy, e.g. an unassembled 1-fold screen) as a full-length array with NaN elsewhere."""
    import numpy as np

    d = Path(ref)
    if d.is_dir() and list(d.glob("fold*_oof.npy")):
        if n is None:
            raise SystemExit(f"{ref}: --truth is needed to place per-fold predictions")
        out = None
        for f in sorted(d.glob("fold*_oof.npy")):
            idx = np.load(f.with_name(f.name.replace("_oof.npy", "_idx.npy")))
            p = np.load(f)
            if out is None:
                out = np.full((n, *p.shape[1:]), np.nan)
            out[idx] = p
        return out, ref
    try:
        return led.load_eval_pred(ref), led.get(ref)["id"]
    except ValueError as e:
        raise SystemExit(str(e))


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
    """Never-public files in what git would commit or push (kgkit/repoguard.py). Exit 1 when credentials or
    competition data would go; warnings only for other never-public files."""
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
    refused, asked = RG.check(root, items)
    if refused or asked:
        sys.stderr.write(RG.report(refused, asked, staged_files) + "\n")
    if refused:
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


def _import_scored(root, slug: str, rows: list[dict]) -> int:
    """Add scored submissions that Kaggle lists (``kgkit.kaggle_submissions`` rows) and the local log misses."""
    from . import adopt as A

    recs = A.parse_submissions(json.dumps([{"date": r.get("date"), "description": r.get("description"),
                                            "fileName": r.get("file"), "status": "complete",
                                            "publicScore": r.get("public_score"),
                                            "privateScore": r.get("private_score")} for r in rows]), slug)
    added = A.import_submissions(root, recs)[0]
    if added:
        print(f"added {added} scored submission(s) from Kaggle's list that the local log was missing")
    return added


def _final_pick(root, st, a) -> None:
    """`kgkit final pick [ID ...]`: the set of finals with the highest expected best private score, from a
    simulation of the private leaderboard on the evaluation rows (``kgkit.finalpick``). Never selects on Kaggle."""
    import numpy as np

    from . import finalpick as FP
    from . import finals as FN
    from . import metrics as M
    from . import vault as V
    from .evalset import split_spec
    from .experiment import Ledger

    if st.task in FP.SKIP_TASKS:
        print(f"kgkit final pick does not apply to a {st.task} competition: {FP.SKIP_TASKS[st.task]}.")
        return
    try:
        m = M.get(st.metric)
    except KeyError:
        raise SystemExit(f"the competition metric {st.metric!r} is not in kgkit's metric registry: the simulation "
                         "scores every candidate with the exact metric, so register it first (`kgkit.metrics`). A "
                         "metric that cannot run offline (an LLM judge) cannot be simulated.")
    led = Ledger(root)
    try:
        ids = [led.get(r)["id"] for r in a.ids] if a.ids else None
    except KeyError as e:
        raise SystemExit(str(e.args[0]))
    cands, excluded = FP.pool(st, led.records(), V.gate(V.meta(root)), led.eval_key(), ids)
    truth = _default_truth(root, st)
    if not truth:
        raise SystemExit("needs the evaluation labels: `kgkit config eval_truth=FILE:COL[,COL...]`")
    y = _truth(truth)
    preds = {}
    for r in cands:
        p = led.load_eval_pred(r["id"])
        why = (f"{len(p)} predictions for {len(y)} labels" if len(p) != len(y) else
               FP.metric_problem(m, np.asarray(p)))
        if why:
            excluded.append((r["id"], why))
        else:
            preds[r["id"]] = p
    if not preds:
        found = "; ".join(f"{i}: {w}" for i, w in excluded) or "no accepted baseline or honest candidate yet"
        raise SystemExit(f"no candidate to simulate ({found})")
    mask, dropped = FP.shared_rows(preds)
    for i in dropped:
        excluded.append((i, "predictions on a subset of the rows: name the others to compare on those rows"))
        preds.pop(i)
    y = y[mask]
    preds = {i: np.asarray(p)[mask] for i, p in preds.items()}
    groups, groups_note = None, ""
    if st.eval_groups:
        groups = _col(st.eval_groups).to_numpy()
        if len(groups) != len(mask):
            raise SystemExit(f"eval_groups has {len(groups)} rows, the labels {len(mask)}")
        groups = groups[mask]
        groups_note = f"resampled in whole groups ({st.eval_groups})"
    elif st.task == "timeseries":
        time_col = a.time_col or (V.meta(root) or {}).get("time_col")
        order = np.arange(len(mask))
        if time_col:
            import pandas as pd

            t = _col(f"{split_spec(truth)[0]}:{time_col}")
            order = (t if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t)).to_numpy()
        groups = FP.time_blocks(order[mask])
        groups_note = (f"resampled in {len(set(groups.tolist()))} contiguous time blocks (by "
                       f"{time_col or 'row order: pass --time-col'}); the private LB is usually a later period, a "
                       "shift this cannot see")
    if a.size:
        size, others, note = a.size, [], f"private LB of {a.size:,} rows (--size)"
    else:
        n_test = None
        for r in cands:
            if r.get("test_path"):
                try:
                    n_test = int(np.load(Path(root) / r["test_path"], mmap_mode="r").shape[0])
                    break
                except (OSError, ValueError):
                    continue
        size, others, note = FP.private_sizes(n_test, st.public_lb_n, len(y), st.code_competition)
    k = FN._picks(st)
    try:
        sim = FP.simulate(y, preds, m.name, groups=groups, size=size, n_draws=a.draws, seed=a.seed)
        alts = {s: FP.rank_sets(FP.simulate(y, preds, m.name, groups=groups, size=s, n_draws=a.draws, seed=a.seed),
                                k, m.greater_is_better) for s in others}
    except ValueError as e:
        raise SystemExit(f"could not simulate: {e}")
    ranked = FP.rank_sets(sim, k, m.greater_is_better)
    recs = {r["id"]: r for r in cands}
    if len(preds) <= k:
        note += f"; {len(preds)} candidate(s) for {k} finals: the set is all of them"
    print("\n".join(FP.lines(sim, ranked, recs, note=note, others=alts, top_n=a.top, excluded=excluded,
                            groups_note=groups_note)))
    warnings = FP.family_warnings(cands, led.records(), st.holdout, m.greater_is_better)
    if warnings:
        print("\n" + "\n".join(warnings))
    path = FP.save(root, st, ranked, sim, size)
    print(f"\nsaved to {path.relative_to(root).as_posix()}: after the deadline `kgkit final` shows how this set "
          "would have ranked")


def cmd_final(a):
    """Ask Kaggle which submissions are selected as finals; with none selected, which ones its auto-selection would
    take, and whether any is a public-lb-fitted file. Records the selection in ``final_picks`` and stamps
    ``final_picks_confirmed``: only this read of Kaggle silences the auto-selection warning. After the deadline, the
    outcome instead (``finals.outcome``): private scores of the finals or of the pool Kaggle picked from, the team's
    rank and the best private score of any submission."""
    import datetime as dt

    from . import finals as FN
    from . import state as S
    from .experiment import Ledger

    root = S.find_root()
    st = S.load()
    if st is None or root is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
    from . import vault as V

    if getattr(a, "accept_unvaulted", None):
        rid = Ledger(root).get(a.accept_unvaulted)["id"]
        V.accept_unvaulted(root, rid, a.why or "")
        print(f"recorded: {rid} may be a final pick without a vault pass ({a.why.strip()}); written to "
              "reports/final-selection.md")
        return
    if getattr(a, "action", None) == "pick":
        return _final_pick(root, st, a)
    recs = Ledger(root).records()
    after = FN.past_deadline(st)
    if after:
        print("The deadline has passed: reading the submissions and the whole leaderboard (up to a few minutes)...")
    data, error = FN.live(st.slug, leaderboard=after)
    if data is not None:
        _import_scored(root, st.slug, data["scored"])
    ended = data is not None and (after or FN.revealed(data))
    if ended:
        text, picks = FN.outcome(st, recs, data, FN.load_pick(root, st.slug))
        FN.save_standing(root, st, recs, data)  # for the session brief after the deadline
        FN.save_board(root, st.slug, data, by="final")
    elif after:
        text, picks = [f"The deadline has passed, but Kaggle could not be asked for the outcome ({error})."], None
    else:
        text, picks = FN.report(st, recs, data, error, local=FN.lines(root, st, recs))
        text += FN.tuned_lines(st, recs, probes=True)
    print("\n".join(text))
    if picks:
        if st.final_picks and st.final_picks != picks and not st.final_picks_confirmed:
            print(f"replaced the intended picks {', '.join(st.final_picks)} with Kaggle's selection")
        st.final_picks = picks
        st.final_picks_confirmed = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        st.save(root)
        print(f"recorded final_picks = {', '.join(picks)} (confirmed on Kaggle)")
    elif data is not None and st.final_picks:  # Kaggle answered: nothing is selected, so nothing is confirmed
        st.final_picks_confirmed = ""
        st.save(root)
        print(f"intended picks {', '.join(st.final_picks)} were not selected on Kaggle" if ended else
              f"intended picks {', '.join(st.final_picks)} are not selected on Kaggle yet")
    if not (ended or after):
        blocked = FN.blocked_line(FN.selection(S.load(root), recs, (), V.gate(V.meta(root))))
        if blocked:
            print(blocked)
    print()
    if ended or after:
        print("next: `kgkit ledger sync-lb` attaches the public and private scores to the ledger, then "
              "`kgkit ledger predictiveness` measures which signal predicted the private leaderboard")
        return
    print("\n".join(FN.steps(st)))


def cmd_screen(a):
    """`kgkit screen new|list|show|control`: the frozen subsets screened runs share (``kgkit.screen``)."""
    from . import screen as SC
    from . import state as S

    root = S.find_root()
    if root is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/)")
    if a.action == "list":
        screens = SC.listed(root)
        for s in screens:
            print(f"  {s.describe()}")
        if not screens:
            print("(no screens yet: `kgkit screen new <name> --frac 0.3 [--folds 0]`)")
        return
    if not a.args:
        raise SystemExit(f"`kgkit screen {a.action}` needs the screen's name"
                         + (": `kgkit screen control <baseline id> <screen>`" if a.action == "control" else ""))
    if a.action == "show":
        try:
            s = SC.load(root, a.args[0])
        except ValueError as e:
            raise SystemExit(str(e))
        print(s.describe())
        print(f"  ids: {s.ids_file}; fingerprint {s.hash}; seed {s.seed}")
        return
    if a.action == "control":
        _screen_control(root, a)
        return
    _screen_new(root, a)


def _screen_new(root, a) -> None:
    import pandas as pd

    from . import screen as SC
    from . import state as S

    st = S.load(root)
    if a.ids:
        path, _, col = a.ids.rpartition(":")
        df, id_col = _read(path), col
    else:
        train = Path(root) / "data" / "train.csv"
        if not train.is_file():
            raise SystemExit("no data/train.csv: name the units to draw from with --ids FILE:COL")
        df = _read(str(train))
        id_col = st.id_col if st and st.id_col in df.columns else None
        if id_col is None:
            raise SystemExit(f"data/train.csv has no id column {st.id_col if st else ''!r}: set it "
                             "(`kgkit config id_col=<col>`) or pass --ids FILE:COL")
    group = a.group
    if group is None and not a.ids:
        spec = Path(root) / S.STATE_DIR / "folds_spec.json"
        if spec.is_file():
            group = json.loads(spec.read_text(encoding="utf-8")).get("group") or None
    for c in (id_col, group, a.time_col, a.stratify):
        if c and c not in df.columns:
            raise SystemExit(f"{a.ids or 'data/train.csv'} has no column {c!r}")
    strata, strategy = None, "random"
    if a.time_col:
        strategy = f"time:{a.time_col}" + (f", groups {group}" if group else "")
    elif a.stratify:  # a share of each value: e.g. fewer games of every opponent
        strata, strategy = df[a.stratify].astype(str).to_numpy(), f"stratified:{a.stratify}"
    elif group:
        strategy = f"group:{group}"
    elif not a.no_stratify and not a.ids and st is not None and st.target in df.columns \
            and df[st.target].nunique() <= 50:
        strata, strategy = df[st.target].to_numpy(), f"stratified:{st.target}"
    time = None
    if a.time_col:
        t = df[a.time_col]
        time = t.to_numpy() if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t).to_numpy()
    try:
        s = SC.create(root, a.args[0], df[id_col].to_numpy(), a.frac, folds=a.folds, seed=a.seed,
                      group=df[group].to_numpy() if group else None, time=time, strata=strata, strategy=strategy)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"{s.describe()}; frozen in .kaggle-gm/screens/{s.name}.json")
    print(f"a pipeline run with KG_SCREEN={s.name} trains and scores only these rows"
          + (" and folds" if s.folds else "") + "; compare its runs with a control: `kgkit screen control <baseline> "
          f"{s.name}`")


def _screen_control(root, a) -> None:
    from . import screen as SC
    from .experiment import Ledger

    if len(a.args) < 2:
        raise SystemExit("`kgkit screen control <baseline id> <screen>`")
    led = Ledger(root)
    try:
        base, s = led.get(a.args[0]), SC.load(root, a.args[1])
    except (KeyError, ValueError) as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    env = f"KG_SCREEN={s.name} KG_CONTROL_OF={base['id']}"
    have = led.control(base["id"], {"fidelity": s.fidelity()})
    if have is not None:
        print(f"{base['id']} already has a control on {s.name}: {have['id']} (another run replaces it)")
    if base.get("cmd"):
        print(f"{env} {base['cmd']}")
        print("add the same KG_FIDELITY='{...}' as the screens when they run at cheaper settings")
    else:
        print(f"{base['id']} has no command on record (logged by hand): run its pipeline with {env}")


def cmd_sweep(a):
    """`kgkit sweep new|run|status|decide` (``kgkit.sweep``)."""
    from . import state as S
    from . import sweep as SW

    root = S.find_root()
    if root is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/)")
    if a.action in ("status", "fidelity") and not a.name:
        sweeps = SW.listed(root)
        for st in sweeps:
            if a.action == "status":
                print(f"  {st['name']}: {len(st['variants'])} variant(s) of {st['base']}, {st['state']}")
            else:
                print(f"sweep {st['name']}:\n" + "\n".join(f"  {line}" for line in SW.fidelity_lines(st)))
        if not sweeps:
            print("(no sweeps yet: `kgkit sweep new <name> --cmd '...' --variant NAME=ARGS --rung screen=<s>`)")
        return
    if not a.name:
        raise SystemExit(f"`kgkit sweep {a.action}` needs the sweep's name")
    try:
        if a.action == "new":
            _sweep_new(root, a)
        elif a.action == "run":
            SW.run(root, a.name, parallel=a.parallel, one=a.one, dry_run=a.dry_run, new_control=a.new_control)
        elif a.action == "status":
            print("\n".join(SW.status_lines(root, a.name)))
        elif a.action == "fidelity":
            print("\n".join(SW.fidelity_lines(SW.load(root, a.name))))
        else:
            SW.decide(root, a.name)
    except ValueError as e:
        raise SystemExit(str(e))


def _sweep_new(root, a) -> None:
    import math

    from . import evalset as E
    from . import screen as SC
    from . import sweep as SW
    from .experiment import Ledger

    if not a.cmd:
        raise SystemExit("`kgkit sweep new` needs --cmd: the command of one run, with {args} where each variant's "
                         "arguments go")
    led = Ledger(root)
    try:
        base = led.get(a.base) if a.base else led.baseline()
    except KeyError as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    if base is None:
        raise SystemExit("no accepted baseline yet: name the run the variants branch from with --base <id>")
    if E.partial(base) or not isinstance(base.get("cv"), (int, float)):
        raise SystemExit(f"{base['id']} is not a full run with a score of its own: a sweep branches from one")
    rung_list = SW.rungs(a.rung)
    for r in rung_list:
        if r["screen"]:
            SC.load(root, r["screen"])  # ValueError on an unknown screen
    variant_list = SW.variants(a.variant, a.grid)
    st = SW.new(root, a.name, base["id"], a.cmd, variant_list, rung_list, eta=a.eta, base_args=a.base_args,
                check=a.check)
    n, total = len(variant_list), 0
    for r in range(len(rung_list)):
        total += n
        n = max(1, math.ceil(n / max(1, a.eta)))
    print(f"sweep {a.name}: {len(variant_list)} variant(s) of {base['id']}, rungs "
          + " -> ".join(SW.describe_rung(st, r) for r in range(len(rung_list)))
          + f", eta {a.eta}: at most {total} runs, plus {len(rung_list) - 1} control(s) (reused when on file)")
    print(f"`kgkit sweep run {a.name} --dry-run` prints the first commands; `kgkit sweep run {a.name} [--parallel N]` "
          "runs them")


def cmd_grind(a):
    from . import grind as GR
    from . import state as S

    root = S.find_root()
    if root is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/)")
    try:
        if a.action == "start":
            b = GR.parse_budget(a.budget) if a.budget else {}
            yes = {"yes": True, "no": False, None: None}
            grants = {"gpu_hours": a.gpu_hours, "submit": yes[a.submit], "unaudited": yes[a.unaudited]}
            GR.start(root, a.session, hours=b.get("hours"), experiments=b.get("experiments"), focus=a.focus,
                     resume=a.resume, takeover=a.takeover, grants={k: v for k, v in grants.items() if v is not None})
        elif a.action == "note":
            if not a.started:
                raise SystemExit("grind note needs --started <name> --cmd \"<command>\"")
            GR.note_started(root, a.session, a.started, a.cmd)
            print(f"in flight: {a.started}")
            return
        elif a.action == "next":
            if a.kaggle:
                from . import gpu as G

                G.refresh_runs(root)
            from .experiment import Ledger

            seed = _seed_noise_line(Ledger(root))
            lines = GR.next_lines(root, a.session, extra=(seed,) if seed and "not measured" in seed else ())
            if lines is None:
                raise SystemExit("no grind in progress (`kgkit grind start --budget 4h|10 --session "
                                 "${CLAUDE_SESSION_ID}`)")
            print("\n".join(lines))
            return
        elif a.action == "yield":
            if GR.yield_(root, a.session) is None:
                print("nothing to release: no grind in progress, or this session does not drive it")
            else:
                print("released: the grind stays in progress; `/kg-grind resume` (`kgkit grind start --resume`) "
                      "continues it from any session, with no --takeover")
            return
        elif a.action == "stop":
            g = GR.stop(root, a.session, a.reason)
            print("no grind in progress" if g is None else
                  f"grind {g['id']} stopped: {g['experiments_done']} experiments, {g['active_hours']:.2f} h active "
                  "(kept in .kaggle-gm/grinds.jsonl)")
            return
    except GR.GrindError as e:
        raise SystemExit(str(e))
    if a.kaggle:
        from . import gpu as G

        G.refresh_runs(root)
    s = GR.status(root, a.session)
    if s is None:
        if a.json:
            print("null")
            return
        print("no grind in progress (`kgkit grind start --budget 4h|10 --session ${CLAUDE_SESSION_ID}`)")
        return
    s["runs"] = GR.reconcile(root, s)
    if a.json:  # for a script that drives the loop with a fresh context per iteration (`claude -p`, #186)
        s.pop("said", None)
        print(json.dumps(s, indent=1, default=str))
        return
    print(GR.format_status(s))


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


def cmd_standing(a):
    """Where the team stands on the leaderboard Kaggle shows (the private one once revealed), read whole through the
    SDK: ``kaggle competitions leaderboard --download`` returns the public one even after the end, and ``--show``
    pages 200 teams at a time. Rank, team count, score, the medal cut-offs with the score at each, and how many teams
    share the team's shown score (and whether a cut-off falls inside that tie). In the competition's own workspace,
    cached in ``.kaggle-gm/standing.json`` for the session brief."""
    from . import finals as FN
    from . import state as S
    from .experiment import Ledger

    root, st = S.find_root(), S.load()
    slug = a.competition or (st.slug if st else None)
    if not slug:
        raise SystemExit("--competition required (no competition state found)")
    print(f"Reading the whole leaderboard of {slug} (up to a few minutes)...")
    data, error = FN.live(slug, leaderboard=True)
    if data is None:
        raise SystemExit(f"could not read the leaderboard of {slug}: {error}")
    print("\n".join(FN.standing_lines(data)))
    if root is not None and st is not None and st.slug == slug and FN.save_standing(
            root, st, Ledger(root).records(), data, by="standing"):
        FN.save_board(root, slug, data)
        print("cached in .kaggle-gm/standing.json (the session brief repeats it after the deadline) and the scores in "
              ".kaggle-gm/cache/leaderboard.json (the crowd check in the brief and `kgkit status` reads them)")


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


def cmd_folds(a):
    from . import findings as F
    from . import state as S

    _cmd_folds(a)
    root = S.find_root()
    note = F.open_on_validation(root) if root is not None else ""
    if note:  # #177: the folds rest on what the validation questions found
        print("\n" + note)


def _cmd_folds(a):
    from .cv import assign_folds, fold_report
    from . import state as S
    from . import vault as V

    df = _read(a.train)
    target = a.target.split(",") if a.target and "," in a.target else a.target
    root = S.find_root()
    spec = {"train": a.train, "strategy": a.strategy, "target": a.target, "group": a.group,
            "n_splits": a.n_splits, "seed": a.seed, "id_col": a.id_col, "out": a.out}
    report_target = target if isinstance(target, str) else None
    if root is not None and V.sealed(root):  # the train file has no vault rows: the split keeps naming them
        _folds_sealed(root, df, spec, a, report_target)
        return
    vault = None if getattr(a, "no_vault", False) else getattr(a, "vault", None)
    if vault and root is not None:
        why = _vault_skip(root, df, a, vault, target)
        if why is None:
            m = V.seal(root, vault, train=a.train, target=a.target, group=a.group, time_col=a.time_col,
                       id_col=a.id_col, seed=a.vault_seed, budget=a.vault_budget, spec=spec, folds_out=a.out)
            rest = _read(a.train)
            folds = pd_read_folds(root, m)
            rest["fold"] = folds
            print(fold_report(rest, "fold", target=report_target, group=a.group))
            print(f"\nwrote {a.out} ({len(rest)} rows in {a.n_splits} folds + {m['n_rows']} vault rows, "
                  f"strategy={a.strategy}, seed={a.seed})")
            print(_sealed_text(root, m))
            return
        print(why)
    elif vault:
        print("note: --vault needs a competition workspace (`kgkit init`): no vault sealed")
    folds = assign_folds(df, a.n_splits, a.strategy, target=target, group=a.group, seed=a.seed)
    df["fold"] = folds
    keep = [c for c in [a.id_col] if c and c in df.columns] + ["fold"]
    df[keep].to_csv(a.out, index=False)
    if root is not None:  # remember how the split was made, so `kgkit recheck` can re-draw it with another seed
        (root / S.STATE_DIR / "folds_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(fold_report(df, "fold", target=report_target, group=a.group))
    print(f"\nwrote {a.out} ({len(df)} rows, strategy={a.strategy}, seed={a.seed})")


def pd_read_folds(root, m: dict):
    """The folds of the visible training rows, from the split a seal wrote (its vault rows left out)."""
    import pandas as pd

    from . import vault as V

    f = pd.read_csv(root / m["folds"])
    return f.loc[f["fold"] != V.VAULT, "fold"].to_numpy()


def _vault_skip(root, df, a, frac: float, target) -> str | None:
    """Why `kgkit folds --vault` does not seal here (and what to do), or None to seal."""
    from . import vault as V

    if not a.id_col or a.id_col not in df.columns:
        return ("note: no vault sealed: it needs an id column (--id-col), which names the vault rows in the split so a "
                "remote run on the original data can drop them")
    if V._records_in_play(root):
        return ("note: no vault sealed: records are already logged on the current folds, and sealing re-draws the "
                "split. `kgkit vault seal --reset-comparisons` seals one anyway")
    small = V.small_reason(df, frac, target, a.group)
    if small:
        return (f"SMALL DATA: no vault sealed yet: {small}, which may be too noisy to judge anything. Measure it "
                "first: train two quick pipelines on these folds (the template, and the template with --model "
                "linear), then `kgkit vault size --exp <template run> --vs <linear run>`: it says which fraction "
                "confirms a real gain. Ask the user before sealing a larger fraction (`kgkit vault seal --frac F`) or "
                "none.")
    return None


def _sealed_text(root, m: dict) -> str:
    from . import vault as V

    unit = f" ({m['n_units']} {m['unit']})" if m.get("unit") != "rows" else ""
    pre = (f"\n{m['pre_vault_records']} earlier record(s) marked pre_vault: they scored rows the vault took, so none "
           "is a baseline, the best CV or a final pick again; re-run the baseline on the new split"
           if m.get("pre_vault_records") else "")
    zips = V._zip_note(root)
    return (f"\nVAULT sealed: {m['n_rows']} rows{unit}, {float(m['frac']):.0%} of the training set. Their labels "
            f"left the workspace (the hook denies reading them); data/vault.csv has their features, and the "
            f"templates predict it like the test set. `kgkit vault check <id>` answers PASS or FAIL only, "
            f"{m['budget']} checks in all: spend them on final candidates, after the CV gate and `kgkit recheck`."
            + pre + (f"\n{zips}" if zips else ""))


def _folds_sealed(root, df, spec: dict, a, report_target) -> None:
    """`kgkit folds` with a sealed vault: re-draw the visible rows' folds, keep the vault rows as VAULT."""
    import pandas as pd

    from . import vault as V
    from .cv import fold_report

    m = V.meta(root)
    old = pd.read_csv(root / m["folds"])
    ids = old.loc[old["fold"] == V.VAULT, m["id_col"]].to_numpy()
    spec = {**spec, "id_col": spec.get("id_col") or m["id_col"], "out": a.out,
            "vault": {"frac": m["frac"], "seed": m["seed"], "time_col": m.get("time_col")}}
    folds = V.write_folds(root, df, spec, a.out, vault_ids=ids)
    (root / ".kaggle-gm" / "folds_spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    df["fold"] = folds
    print(fold_report(df, "fold", target=report_target, group=a.group))
    print(f"\nwrote {a.out} ({len(df)} rows + the {len(ids)} vault rows, strategy={a.strategy}, seed={a.seed}); the "
          "vault stays sealed")


def cmd_vault(a):
    """`kgkit vault seal|size|check|status|open`: the sealed vault split (#141, kgkit.vault)."""
    from . import state as S
    from . import vault as V
    from .experiment import Ledger

    root = S.find_root()
    if root is None:
        raise SystemExit("not inside a competition workspace (`kgkit init`)")
    if a.action == "seal":
        m = V.seal(root, a.frac, train=a.train, target=a.target, group=a.group, time_col=a.time_col,
                   id_col=a.id_col, seed=a.seed, budget=a.budget, reset=a.reset_comparisons,
                   folds_out=a.out)
        print(_sealed_text(root, m))
        if m.get("mode") == "holdout":
            print("holdout+lb: the holdout file lost the vault rows (earlier holdout scores are not comparable). Log "
                  "each pipeline's predictions on data/vault.csv's ids: `kgkit ledger add <name> auto --pred ... "
                  "--vault-pred FILE:ID,PRED`")
    elif a.action == "size":
        print(V.format_size(V.size(root, a.exp, a.vs, tuple(float(x) for x in a.fracs.split(",")))))
    elif a.action == "check":
        print(V.format_check(V.check(root, a.id, a.against)))
    elif a.action == "status":
        line = V.status_line(root, Ledger(root).records())
        if not line:
            print("no vault in this workspace: `kgkit folds ... --vault 0.1` (a new workspace) or `kgkit vault seal`")
            return
        print(line)
        m = V.meta(root)
        print(f"mode {m.get('mode')}, sealed {m.get('sealed_at')}, {m.get('n_rows')} rows, vault_hash "
              f"{m.get('vault_hash')}")
        for c in V.checks(m):
            print(f"  {c.get('time')}  {c.get('exp')} vs {c.get('against')}"
                  + (f" (baseline {c['baseline']})" if c.get("baseline") else "") + f": {c.get('result')}")
        for i, why in V.overrides(root).items():
            print(f"  accepted without a pass: {i} ({why})")
    elif a.action == "open":
        st = S.load(root)
        m = V.open_vault(root)
        print(f"vault opened: its {m['n_rows']} rows are back in "
              + ("the holdout file" if m.get("mode") == "holdout" else
                 f"{m['train']} and train every fold (fold -1 in the split, scored by none)")
              + "; no more checks.")
        led = Ledger(root)
        for ref in (st.final_picks if st else []) or []:
            try:
                r = led.get(ref)
            except KeyError:
                continue
            print(f"  retrain {r['id']} on all rows: {r.get('cmd') or '(no command on file: re-run its pipeline)'}")
        print("The retrained runs are what ship; their CV is on the same scored rows but they trained on more, so "
              "submit them as the finals' files.")


def cmd_eda(a):
    from . import eda
    from . import state as S
    from .scans import _scan_folds

    root = S.find_root()
    st = S.load(root) if root else None
    target = a.target or (st.target if st else None) or None
    id_col = a.id_col or (st.id_col if st else None) or None
    tr = _read(a.train)
    te = _read(a.test) if a.test else None
    orig = _read(a.original) if a.original else None
    folds_spec = a.folds
    if folds_spec is None and root and (root / "data" / "folds.csv").is_file():
        folds_spec = str(root / "data" / "folds.csv")
    folds = None
    if folds_spec and not a.quick and target:
        try:
            folds = _scan_folds(folds_spec, tr, id_col)
        except SystemExit as e:
            print(f"eda: {e} - halves drawn at random instead")
    rep = eda.report(tr, te, target, id_col, original=orig, kind=a.target_kind, folds=folds, sample=a.sample,
                     quick=a.quick)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(rep, encoding="utf-8")
        print(f"wrote {a.out}")
    print(rep)


def cmd_scan(a):
    from .scans import cli_scan

    cli_scan(a)


def cmd_challenge(a):
    from .challenge import cli_challenge

    cli_challenge(a)


def cmd_findings(a):
    from .findings import cli_findings

    cli_findings(a)


def cmd_adv(a):
    from .adversarial import adversarial_validation

    tr, te = _read(a.train), _read(a.test)
    drop = set(a.drop.split(",")) if a.drop else set()
    feats = [c for c in tr.columns if c in te.columns and c not in drop]
    res = adversarial_validation(tr, te, feats, n_splits=a.n_splits)
    print(f"adversarial AUC: {res['auc']:.4f}  (folds: {', '.join(f'{x:.3f}' for x in res['fold_aucs'])})")
    from . import state as S

    st = S.load()
    if st is not None:  # the resolution check reads it: a strong shift means CV does not resolve small gains
        st.adv_auc = round(float(res["auc"]), 4)
        st.save(S.find_root())
    verdict = ("no meaningful shift" if res["auc"] < 0.6 else "moderate shift — inspect top features" if res["auc"] < 0.8
               else "STRONG shift — CV may not track LB; investigate before modelling")
    print(f"verdict: {verdict}\n\ntop drifting features (AUC drop when permuted):")
    print(res["importance"].head(15).to_string(index=False))
    if a.save_p:
        import pandas as pd

        pd.DataFrame({"p_test": res["p_test"]}).to_csv(a.save_p, index=False)
        print(f"\nwrote per-train-row p(test) to {a.save_p}")


def cmd_score(a):
    from . import metrics as M
    from . import state as S

    st = S.load()
    tdf, tcols = _frame(a.truth)
    y = tdf[tcols].to_numpy()
    p = _preds(a.pred, a.truth, st.id_col if st else "")
    print(f"{a.metric}: {M.score(a.metric, y[:, 0] if len(tcols) == 1 else y, p):.6f}")


def cmd_metrics(a):
    from . import metrics as M

    for m in M.list_metrics():
        aliases = M.aliases_of(m.name)
        print(f"{m.name:20s} {'max' if m.greater_is_better else 'min'}  {m.kind:8s} {m.description}"
              + (f"  [aliases: {', '.join(aliases)}]" if aliases else ""))


def _cv_arg(v: str) -> float | None:
    """A CV value, or none / lb-only / - for a record that cannot be cross-validated."""
    if v.lower() in ("none", "lb-only", "-", "na", "n/a"):
        return None
    try:
        return float(v)
    except ValueError:
        raise SystemExit(f"CV must be a number or 'lb-only', got {v!r}")


def _add_notes(a) -> str:
    """`ledger add` notes: the words after the CV, then --notes."""
    return " ".join([*a.args[2:], *([a.notes] if a.notes else [])])


def _fitted_note(r: dict) -> str:
    """What the ``public-lb-fitted`` tag does, appended to the commands that log or tag a record."""
    from . import evalset as E

    if not E.lb_fitted(r):
        return ""
    return (" (public-LB fitted: display only, never a final pick. Kept out of best CV, the baseline and the CV-LB "
            "correlation; `kgkit status` warns while Kaggle's auto-selection would take it)")


def _bias_gate(led, ids: list[str], decision: str, a) -> None:
    """keep, baseline and --member of a stack or a member with bias flags (``kgkit.bias``) need --accept-bias: refuse
    the whole list, before anything is recorded (and before the audit gate, which would ask for an audit first)."""
    from . import bias as B
    from . import evalset as E

    if decision.lower() not in E.ACCEPTED or (getattr(a, "accept_bias", None) or "").strip():
        return
    recs = led.records()
    out = []
    for i in ids:
        rec = led.get(i)
        found = B.flags(rec, recs) if B.gated(rec, bool(getattr(a, "member", False))) else []
        if found:
            out.append(B.refusal(rec["id"], found, decision.lower()))
    if out:
        raise SystemExit("\n".join(out))


def _audit_gate(led, ids: list[str], decision: str, a) -> None:
    """keep, baseline and --member wait for the audit the edge checks ask for (`kgkit.edgecheck.gate`): refuse the
    whole list, before anything is recorded, when one of them must wait."""
    from . import edgecheck as EC

    notes, refused = [], []
    for i in ids:
        ok, lines = EC.gate(led.root, i, decision.lower(), member=bool(getattr(a, "member", False)),
                            unaudited=getattr(a, "unaudited", None))
        (notes if ok else refused).extend(lines)
    if refused:
        raise SystemExit("\n".join(refused))
    for line in notes:
        print(line)


def _mark_unaudited(led, ids: list[str], a) -> None:
    why = (getattr(a, "unaudited", None) or "").strip()
    if not why:
        return
    from . import dag as D

    g = D.load(led.root)
    for i in ids:
        if not g.coverage(i).covered:
            led.update(i, unaudited=why)


def cmd_audit(a):
    from . import edgecheck as EC
    from . import state as S

    root = S.find_root() or Path.cwd()
    ref = a.args[0] if a.args else None
    try:
        if a.action == "check":
            print(EC.format_check(EC.record(root, EC.check(root, ref, a.against))))
        elif a.action == "dossier":
            text = EC.dossier(root, ref, a.against, a.max_lines)
            if a.out:
                Path(a.out).parent.mkdir(parents=True, exist_ok=True)
                Path(a.out).write_text(text, encoding="utf-8")
                print(f"wrote {a.out}")
            else:
                print(text, end="")
        elif a.action == "status":
            print(EC.status(root, a.args or None))
        elif a.action == "record":
            if not (a.verdict and a.scope and (a.why or "").strip()):
                raise SystemExit("record needs --verdict, --scope and --why: a verdict written by hand says why "
                                 "(validation-auditor's are recorded from its report)")
            e = _dag.append_audit(root, ref, a.verdict, a.scope, against=a.against, findings=a.findings or [],
                                  by="manual", why=a.why.strip())
            print(f"{e['id']}: {e['scope']} {e['verdict']}" + (f" against {e['against']}" if e["against"] else "")
                  + " (recorded by hand)")
    except (KeyError, ValueError) as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))


def _change_arg(a) -> dict | None:
    """`--change` / `--change-kind` as the record's change (None when neither is given: KG_CHANGE then applies)."""
    if not (getattr(a, "change", None) or getattr(a, "change_kind", None)):
        return None
    return {"summary": a.change, "kind": a.change_kind}


def cmd_ledger(a):
    from . import evalset as E
    from .experiment import Ledger, fmt_cv

    led = Ledger()
    _check_track_arg(a)
    if a.action == "list":
        print(led.table(a.n))
    elif a.action == "best":
        print(led.table(a.n, sort="cv"))
    elif a.action == "show":
        print(json.dumps(led.get(a.args[0]), indent=2))
    elif a.action == "lb":
        priv = float(a.args[2]) if len(a.args) > 2 else None
        r = led.attach_lb(a.args[0], float(a.args[1]), priv, submission=a.sub)
        print(f"{r['id']}: CV {fmt_cv(r)} -> public LB {r['lb_public']}"
              + (f", private {r['lb_private']}" if r.get("lb_private") is not None else "") + _fitted_note(r))
        agreement = led.cv_lb_summary()
        if agreement:
            print(agreement)
    elif a.action == "sync-lb":
        _ledger_sync_lb(led, a)
    elif a.action == "predictiveness":
        from . import predictiveness as P

        P.main(led, a)
    elif a.action == "add":
        extra = {"variant": a.variant} if a.variant else {}
        extra.update(_from_arg(a))
        if _change_arg(a):
            extra["change"] = _change_arg(a)
        extra.update(_vault_pred_arg(a))
        if a.sub:
            extra["submission"] = a.sub
        if a.track:
            extra["track"] = a.track
        if getattr(a, "curves", None):
            extra["curves"] = a.curves
        if a.units:
            r = _ledger_add_units(led, a, extra)
            _auto_compare(led, a, r)
            return
        if a.pred:
            r = _ledger_add_preds(led, a, extra)
            _auto_compare(led, a, r)
            return
        if a.args[1].lower() == "auto":
            raise SystemExit("'auto' recomputes the score from predictions: pass --pred FILE:COLS (or preds.npy)")
        r = led.log(a.args[0], _cv_arg(a.args[1]), notes=_add_notes(a), parent=a.parent, tags=a.tag or (),
                    **extra)
        note = ""
        if r["cv"] is None:
            note = (f" (LB-only: attach its score with `ledger lb {r['id']} <score>`; it stays out of the CV-LB "
                    "correlation)")
        elif "lb-blend" in r["tags"]:
            note = (" (lb-blend on a fixed holdout: the blend's holdout score is its own and counts)" if led._holdout()
                    else " (lb-blend: this CV is not the blend's own; kept out of best CV and the CV-LB correlation)")
        print(f"logged {r['id']}{note}{_fitted_note(r)}")
    elif a.action == "compare":
        _ledger_compare(led, a)
    elif a.action == "noise":
        _ledger_noise(led, a)
    elif a.action == "seed-noise":
        _ledger_seed_noise(led, a)
    elif a.action == "tag":
        r = led.tag(a.args[0], *a.args[1:], remove=a.remove)
        print(f"{r['id']}: tags {', '.join(r['tags']) or '(none)'}" + _fitted_note(r))
    elif a.action == "decide":
        try:
            ids = led.ids(a.args[0])
            _bias_gate(led, ids, a.args[1], a)
            _audit_gate(led, ids, a.args[1], a)
            before = led.heads()
            done = [led.decide(i, a.args[1], " ".join(a.args[2:]), parent=a.parent, member=a.member, track=a.track,
                               accept_bias=a.accept_bias) for i in ids]
            _mark_unaudited(led, ids, a)
        except KeyError as e:
            raise SystemExit(str(e.args[0]) if e.args else str(e))
        except ValueError as e:
            raise SystemExit(str(e))
        for r in done:
            print(f"{r['id']}: {r['decision']}" + (" (member)" if r.get("member") else "")
                  + (f" (vs {r['parent']})" if r.get("parent") else ""))
        _decide_baseline_note(led, done, before)
        _member_note(led, [r for r in done if r.get("member")])
    elif a.action == "phase":
        _ledger_phase(led, a)
    elif a.action == "calibration":
        from . import calibration as CA

        CA.main(led, a)
    elif a.action == "journey":
        from . import journey as J

        J.main(led, a)
    elif a.action == "baseline":
        if a.track:
            r = led.baseline(track=a.track)
            if r is None:
                raise SystemExit(f"no accepted baseline in track {a.track} yet (lines with one: "
                                 f"{', '.join(led.heads()) or 'none'})")
            print(f"{r['id']}  CV {fmt_cv(r)}  [{r.get('decision')}, track {a.track}]")
            return
        r = led.baseline()
        if r is None:
            print("(ledger is empty)")
        else:
            src = r.get("decision") if E.accepted(r) else "highest CV - nothing accepted yet"
            print(f"{r['id']}  CV {fmt_cv(r)}  [{src}]")
            others = [(t, h) for t, h in led.heads().items() if h["id"] != r["id"]]
            if others:
                print("other model lines (a record is compared with its nearest kept ancestor, else its own track's):")
                for t, h in others:
                    print(f"  {t}: {h['id']}  CV {fmt_cv(h)}")
    elif a.action == "tracks":
        _ledger_tracks(led)
    elif a.action == "change":
        rec = led.get(a.args[0])
        cur = rec.get("change") or {}
        summary = " ".join(a.args[1:]).strip() or cur.get("summary")
        change = _dag.check_change({"summary": summary, "kind": a.change_kind or cur.get("kind")})
        if change is None:
            raise SystemExit("say what changed: `kgkit ledger change <id> --change-kind <kind> <what, in words>`")
        r = led.update(rec["id"], change=change)
        print(f"{r['id']}: {change['kind'] or 'kind not given'} - {change['summary'] or '(no summary)'}")
    elif a.action == "dag":
        from . import dag as D

        g = D.load(led.root)
        ref = g.resolve(a.args[0]) if a.args else None
        print(D.mermaid(g, ref) if a.mermaid else D.render(g, ref))
    elif a.action == "lineage":
        chain = led.lineage(a.args[0] if a.args else led.baseline()["id"])
        prev = None
        for r in chain:
            d = E.fmt_gain(r["cv"] - prev) if prev is not None and r.get("cv") is not None else "root"
            print(f"{r['id']:40s} CV {fmt_cv(r)} ({d})  {r.get('decision') or '-':12s} "
                  f"{(r.get('decision_note') or r.get('notes') or '')[:60]}")
            prev = r.get("cv")
        if len(chain) > 2:
            print("\nreverse ablation: re-test removing each marginal KEEP above from the current baseline; "
                  "small gains decided on the same folds can be noise that compounded.")
    elif a.action == "members":
        _ledger_members(led, a)
    elif a.action == "import":
        import numpy as np

        def arr(spec):
            return np.load(spec) if spec.endswith(".npy") else _col(spec).to_numpy()

        prov = _from_arg(a, a.source)
        if prov and a.source == "external":  # --from dataset:<ref> tags the record with its kind
            a.source = prov["provenance"]["kind"]
        y = _truth(a.truth) if a.truth else None
        folds = _col(a.folds).to_numpy() if a.folds else None
        r = led.import_preds(a.args[0], arr(a.args[1]), arr(a.test) if a.test else None, y_true=y, folds=folds,
                             cv=a.cv, notes=a.notes or "", source=a.source, tags=a.tag or (),
                             **({"track": a.track} if a.track else {}), **prov)
        print(f"logged {r['id']}: CV {r['cv']:.5f}" + (f" +/- {E.fmt_se(r['cv_std'])}" if r.get("cv_std") else "")
              + f" [{a.source}]")


def _from_arg(a, default_kind: str | None = None) -> dict:
    """``--from [KIND:]REF`` as the record's ``provenance`` field (``kgkit.provenance``), or nothing."""
    if not getattr(a, "from_", None):
        return {}
    from . import provenance as P

    try:
        return {"provenance": P.parse(a.from_, default_kind)}
    except ValueError as e:
        raise SystemExit(f"--from {a.from_!r}: {e}") from None


def _ledger_members(led, a) -> None:
    """`ledger members <id> [--set NAME=KIND[:REF] ...] [--json]`: the leaves of a blend or a stack with whose work
    each is (kgkit.provenance); --set records the answers first."""
    from . import provenance as P

    rec = led.get(a.args[0])
    if a.set:
        try:
            done = P.set_answers(led, rec["id"], a.set)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        if not a.json:
            print("recorded: " + "; ".join(done) + "\n")
        rec = led.get(rec["id"])
    rep = P.report(rec, led.records(), led.root)
    print(json.dumps(rep, indent=1) if a.json else P.format_report(rep))


def _ledger_phase(led, a) -> None:
    """`ledger phase [<name>] [--records IDS]`: name the phase new records belong to, put existing records in one, or
    list the phases the ledger has."""
    from . import state as S

    st = S.load(led.root)
    if st is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
    name = " ".join(a.args).strip()
    if a.records:
        if not name:
            raise SystemExit('--records needs the phase: `kgkit ledger phase "<name>" --records 12..20`')
        try:
            ids = led.ids(a.records)
        except KeyError as e:
            raise SystemExit(str(e.args[0]) if e.args else str(e))
        def in_current() -> int:
            return sum(1 for r in led.records() if st.phase and r.get("phase") == st.phase)

        had = in_current()
        n = led.set_phase(ids, name)
        print(f"put {n} record(s) in phase {name!r}: " + (", ".join(ids) if len(ids) <= 6 else f"{ids[0]} .. {ids[-1]}"))
        if had and not in_current():  # the current phase was emptied: the next record would revive it (UAT #164)
            emptied, recs = st.phase, led.records()
            st.phase = (recs[-1].get("phase") or "") if recs else ""
            st.save(led.root)
            print(f"current phase {emptied!r} has no records left: "
                  + (f"now {st.phase!r}, the newest record's, which records logged from now on carry"
                     if st.phase else 'no current phase now: `kgkit ledger phase "<name>"` names the next one'))
        return
    if name:
        before = st.phase
        st.phase = name
        st.save(led.root)
        print(f"phase is now {name!r}" + (f" (was {before!r})" if before and before != name else "")
              + ": every record logged from now on carries it")
        return
    phases = led.phases()
    if not phases:
        print("(ledger is empty)")
    for p in phases:
        when = f"{str(p['first'] or '')[:10]} .. {str(p['last'] or '')[:10]}"
        print(f"  {p['name'] or '(no phase)':44s} {p['n']:4d} record(s)  {when}")
    if st.phase:
        print(f"current phase: {st.phase!r}")
    else:
        print('no current phase: name what the work is about now, `kgkit ledger phase "<name>"` (records without one '
              'are grouped as "(no phase)" in the journey; `--records` puts past ones in a phase)')


def _shown(v: float, row: dict) -> str:
    """A score with the decimals Kaggle shows it with (``kaggle_submissions.row``)."""
    digits = row.get("digits")
    ok = isinstance(digits, int) and not isinstance(digits, bool) and 0 <= digits <= 12
    return f"{v:.{digits}f}" if ok else str(v)


def _pair(row: dict) -> str:
    """'public / private' of a submission row, '-' where Kaggle has none."""
    return " / ".join(_shown(v, row) if isinstance(v, float) else "-" for v in (row.get("public_score"),
                                                                                row.get("private_score")))


SYNC_WAIT_POLL_S = 60  # sync-lb --wait: one read of Kaggle's list a minute
SYNC_WAIT_SINCE_S = 1800  # a scored submission this much older than the wait's start is an earlier one


def _sync_lb_waited(led, slug: str, a) -> tuple[dict | None, str | None]:
    """`ledger sync-lb --wait <exp_id>`: read Kaggle's list once a minute, in this process, until a scored submission
    names the record (one dated from 30 min before the wait on: an older one is an earlier submit of it), then let
    sync-lb attach everything from that read. Run in the background, it wakes Claude once instead of a poll per minute
    of the whole conversation (#189). Kaggle lists only successful submissions, so a failed one shows as the
    timeout."""
    import datetime as dt
    import time

    from . import finals as FN

    try:
        rid = led.get(a.wait)["id"]
    except KeyError as e:
        raise SystemExit(f"--wait: {e.args[0] if e.args else a.wait}")
    since = dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=SYNC_WAIT_SINCE_S)
    deadline = time.monotonic() + a.max_min * 60

    def when(text) -> dt.datetime:
        try:
            d = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
        except ValueError:
            return dt.datetime.min.replace(tzinfo=dt.timezone.utc)
        return d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)  # the SDK's dates are UTC

    failures = 0
    while True:
        data, error = FN.live(slug)
        if data is not None:
            failures = 0
            subs = FN.link_scores(led.records(), data["scored"])["records"].get(rid, [])
            if any(when(s.get("date")) >= since for s in subs):
                print(f"{rid}: Kaggle scored its submission.")
                return data, None
        else:
            failures += 1
            if failures >= 3:  # three reads in a row failed: Kaggle or the credentials, not a slow scorer
                return None, error
        if time.monotonic() + SYNC_WAIT_POLL_S > deadline:
            if data is None:
                return None, error
            raise SystemExit(f"{rid}: no scored submission names it after {a.max_min:g} min; nothing written. It may "
                             "still be scoring (a code competition reruns the notebook: wait longer with --max-min), "
                             f"or it failed: `kaggle competitions submissions {slug}` shows its status.")
        time.sleep(SYNC_WAIT_POLL_S)


def _ledger_sync_lb(led, a) -> None:
    """`ledger sync-lb`: one read of Kaggle's submission list. Every scored submission whose description or file name
    names a ledger record (``finals.link_scores``) gives that record its public and private score, the newest one
    when several name it. A score typed by hand that agrees with Kaggle's to the digits Kaggle shows is kept (it may
    have more). The list is saved as Kaggle gave it (``S.kaggle_list``) for `ledger predictiveness`, which also counts
    the submissions no record names."""
    import datetime as dt

    from . import finals as FN
    from . import safety as SF
    from . import state as S
    from .experiment import fmt_cv

    st = S.load(led.root)
    if st is None:
        raise SystemExit("not inside a kaggle-grandmaster workspace (no .kaggle-gm/competition.json)")
    data, error = _sync_lb_waited(led, st.slug, a) if getattr(a, "wait", None) else FN.live(st.slug)
    if data is None:
        raise SystemExit(f"could not ask Kaggle for the submission list ({error})")
    rows = data["scored"]
    recs = led.records()
    by_id = {r["id"]: r for r in recs}
    links = FN.link_scores(recs, rows)
    private = sum(1 for r in rows if r.get("private_score") is not None)
    print(f"Kaggle lists {len(rows)} scored submission(s) for {st.slug}, {private} with a private score"
          + ("" if private else " (private scores appear once the private leaderboard is out)") + ".")
    changes, kept, several = [], [], []
    for rid, subs in links["records"].items():
        rec, sub = by_id[rid], subs[0]
        if len(subs) > 1:
            several.append((rid, subs))
        fields = {}
        for key, col in (("lb_public", "public_score"), ("lb_private", "private_score")):
            new = sub.get(col)
            if new is None:
                continue
            if FN.same_score(rec.get(key), new, sub.get("digits")):
                if rec.get(key) != new:
                    kept.append((rid, key, rec.get(key), _shown(new, sub)))
                continue
            fields[key] = new
        if fields:
            changes.append((rid, rec, fields, sub))
    named = sum(len(s) for s in links["records"].values())
    print(f"{named} of them name {len(links['records'])} ledger record(s); "
          f"{'would update' if a.dry_run else 'updated'} {len(changes)}" + (":" if changes else "."))
    for rid, rec, fields, sub in changes:
        parts = [f"{label} {_shown(fields[key], sub)}" + (f" (was {rec[key]})" if rec.get(key) is not None else "")
                 for key, label in (("lb_public", "public"), ("lb_private", "private")) if key in fields]
        print(f"  {rid:40s} CV {fmt_cv(rec)}  " + ", ".join(parts))
    for rid, key, old, new in kept:
        print(f"  {rid}: kept {key} {old}; Kaggle shows {new}, the same score to the digits it gives")
    for rid, subs in several:
        print(f"  {rid}: {len(subs)} scored submissions name it; its scores come from the newest "
              f"({str(subs[0].get('date') or '')[:16].replace('T', ' ')}): " + "; ".join(_pair(s) for s in subs))
    loose = links["unlinked"]
    if loose:
        print(f"{len(loose)} scored submission(s) name no ledger record:")
        for r in loose[:15]:
            text = " ".join(SF.clean(str(r.get("description") or r.get("file") or "")).split())[:70]
            print(f"  {str(r.get('date') or '')[:16].replace('T', ' '):16s}  {_pair(r)}  {text}")
        if len(loose) > 15:
            print(f"  ... and {len(loose) - 15} more")
        print("  attach one by hand: `kgkit ledger lb <id> <public> [<private>]`. A description that starts "
              "with the ledger id links a submission by itself.")
    if a.dry_run:
        print("dry run: nothing written")
        return
    for rid, _, fields, _ in changes:
        led.attach_lb(rid, fields.get("lb_public"), fields.get("lb_private"))
    path = S.kaggle_list(led.root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"competition": st.slug,
                                "read_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                "selected": data["selected"], "scored": rows}, indent=1), encoding="utf-8")
    print(f"saved Kaggle's list to {path.relative_to(led.root).as_posix()} (for `kgkit ledger predictiveness`)")
    agreement = led.cv_lb_summary()
    if agreement:
        print(agreement)
    if private:
        print("next: kgkit ledger predictiveness   (which signal predicted the private leaderboard)")


def _vault_pred_arg(a) -> dict:
    """`ledger add --vault-pred FILE[:COLS]`: predictions on the sealed vault's rows, put in data/vault.csv's order by
    the id column. They are stored for `kgkit vault check` and never scored here."""
    spec = getattr(a, "vault_pred", None)
    if not spec:
        return {}
    from . import state as S
    from . import vault as V

    root = S.find_root()
    m = V.meta(root)
    if not V.sealed(root):
        raise SystemExit("--vault-pred: no sealed vault in this workspace (`kgkit vault status`)")
    feats = root / V.FEATURES
    p = _preds(spec, f"{feats}:{m['id_col']}", m["id_col"])
    if len(p) != int(m["n_rows"]):
        raise SystemExit(f"{spec} has {len(p)} rows but the vault has {m['n_rows']} (data/vault.csv): predict every "
                         "row of it, with its id column so the rows can be matched")
    return {"vault_pred": p}


def _ledger_add_preds(led, a, extra: dict) -> dict:
    """`ledger add <name> <cv|auto> --pred ...`: the score is recomputed from predictions on the evaluation set,
    and they are stored (holdout predictions in a holdout+lb workspace, OOF otherwise) so that later records can
    be compared with this one, paired, on the same rows."""
    from . import metrics as M
    from . import state as S
    from .experiment import score_preds

    st = S.load()
    truth_spec = a.truth or (st.eval_truth if st else "")
    if not truth_spec:
        raise SystemExit("--pred needs the evaluation labels: `kgkit config eval_truth=FILE:COL[,COL...]` (one column "
                         "per label of a multilabel target) or --truth FILE:COLS")
    metric = a.metric or (st.metric if st else None)
    if not metric:
        raise SystemExit("--metric required (no competition state found)")
    m = M.get(metric)
    auto = a.args[1].lower() == "auto"
    passed = None if auto else _cv_arg(a.args[1])
    if not auto and passed is None:
        raise SystemExit("an LB-only record has no score to recompute: drop --pred, or pass 'auto'")
    y = _truth(truth_spec)
    p = _preds(a.pred, truth_spec, st.id_col if st else "")
    if len(p) != len(y):
        raise SystemExit(f"{a.pred} has {len(p)} rows but {truth_spec} has {len(y)}")
    holdout = st is not None and st.holdout
    folds = _col(a.folds).to_numpy() if a.folds and not holdout else None
    score, fold_scores = score_preds(m.name, y, p, folds)
    if passed is not None and abs(passed - score) > 1e-6 * max(1.0, abs(score)):
        print(f"note: {m.name} recomputed from the predictions is {score:.6f}, not {passed}; "
              "logging the recomputed score")
    kw = dict(notes=_add_notes(a), parent=a.parent, tags=a.tag or (), metric=m.name, fold_scores=fold_scores,
              **extra)
    r = led.log(a.args[0], score, holdout_pred=p, **kw) if holdout else led.log(a.args[0], score, oof=p, **kw)
    where = "holdout" if holdout else "OOF"
    blend = "; tagged lb-blend, its own holdout score still counts" if holdout and "lb-blend" in (a.tag or ()) else ""
    print(f"logged {r['id']}: {where} {m.name} {score:.5f} recomputed from {len(y)} rows, predictions stored{blend}"
          + _fitted_note(r))
    return r


def _units_params(pairs) -> dict:
    """--units-param KEY=VALUE pairs: a VALUE that parses as JSON (4, 0.5, {"a": 1}) is taken as such, else as text."""
    out = {}
    for p in pairs or ():
        key, sep, value = p.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--units-param takes KEY=VALUE, not {p!r}")
        try:
            out[key.strip()] = json.loads(value)
        except json.JSONDecodeError:
            out[key.strip()] = value
    return out


def _ledger_add_units(led, a, extra: dict) -> dict:
    """`ledger add <name> <cv|auto> --units FILE`: a run scored on a unit table (``kgkit.units``); the score and the
    fold scores are recomputed from it and the table is stored, so later runs on the same units compare paired."""
    from . import units as U

    try:
        u = U.read(a.units, agg=a.units_agg, params=_units_params(a.units_param))
    except (OSError, ValueError) as e:
        raise SystemExit(f"--units {a.units}: {e}")
    auto = a.args[1].lower() == "auto"
    passed = None if auto else _cv_arg(a.args[1])
    if not auto and passed is None:
        raise SystemExit("an LB-only record has no score to recompute: drop --units, or pass 'auto'")
    r = led.log_units(a.args[0], u, notes=_add_notes(a), parent=a.parent, tags=a.tag or (),
                      **({"metric": a.metric} if a.metric else {}), **extra)
    if passed is not None and abs(passed - r["cv"]) > 1e-6 * max(1.0, abs(r["cv"])):
        print(f"note: the score recomputed from the units is {r['cv']:.6f}, not {passed}; logging the recomputed score")
    spec = r["units"]
    parts = [f"{spec['n']} units"] + ([f"{spec['n_groups']} groups"] if spec.get("n_groups") else []) \
        + ([f"{spec['n_folds']} folds"] if spec.get("n_folds") else [])
    params = "".join(f" {k}={v}" for k, v in spec["params"].items())
    print(f"logged {r['id']}: {spec['agg']}{params} {r['cv']:.5f} recomputed from {', '.join(parts)}, table stored"
          + _fitted_note(r))
    return r


def _auto_compare(led, a, r: dict) -> None:
    """After `ledger add --pred` / `--units`: compare the new record, paired, with the accepted baseline when that
    baseline has predictions on the same evaluation set (a unit table, for a record logged with one)."""
    import argparse

    base = _default_base(led, r)
    path = "units" if r.get("units") else "holdout_path" if led._holdout() else "oof_path"
    if base is None or base["id"] == r["id"] or not base.get(path):
        if base is None:
            print(f"{_no_baseline_yet(led, r)}: `kgkit ledger decide <id> baseline`, then later records are compared "
                  "with it automatically")
        return
    if path != "units" and led.eval_record_key(base) != led.eval_record_key(r):
        print(f"not compared with the baseline {base['id']}: its predictions are on a different evaluation set")
        return
    print()
    folds = {"folds": None, "fold": None} if led._holdout() else {}  # a fixed holdout has no folds to pair
    _ledger_compare(led, argparse.Namespace(**{**vars(a), "args": [r["id"], base["id"]], **folds}))


def _ledger_compare(led, a, hint: bool = True, backlog: int | None = None) -> dict | None:
    """`ledger compare`: print the paired comparison and return the verdict (``compare.verdict`` plus ``new``,
    ``base``, ``se``, ``k`` and ``folds_improved``), or None when the two were compared on their test files.
    ``hint``: end with the `exp finish` command that records it."""
    import numpy as np

    from . import metrics as M
    from . import state as S
    from .compare import compare_folds, describe, estimate, format_comparison, verdict
    from .evalset import fmt_se
    from .experiment import selection_note

    st = S.load()
    holdout = st is not None and st.holdout
    if len(a.args) > 1:
        base_ref = a.args[1]
    else:
        base = None
        if not Path(a.args[0]).is_dir() and not _is_file_ref(led, a.args[0]):
            try:
                base = _default_base(led, led.get(a.args[0]))
            except KeyError:
                pass  # a typo: reported below
        base = base or led.baseline()
        if base is None:
            raise SystemExit("the ledger is empty: nothing to compare against")
        base_ref = base["id"]
    refs = (a.args[0], base_ref)
    for ref in refs:
        if not Path(ref).is_dir() and not _is_file_ref(led, ref):
            led.get(ref)  # fail early on a typo
    _check_fidelity(led, refs)
    pair = _unit_records(led, refs)
    if pair is not None:  # both scored on unit tables: compared on them, whatever else they stored
        return _ledger_compare_units(led, a, *pair, hint=hint, backlog=backlog)
    if not any(Path(r).is_dir() for r in refs):
        why = _test_route(led, refs, holdout, bool(a.truth))
        if why:  # no predictions on the evaluation set for one of them: compare the files the LB scored
            return _ledger_compare_test(led, a, st, refs, why)
    if not any(Path(r).is_dir() or _is_file_ref(led, r) for r in refs):
        ha, hb = (led.eval_record_key(led.get(r)) for r in (a.args[0], base_ref))
        if led.get(a.args[0])["id"] == led.get(base_ref)["id"]:
            raise SystemExit(f"{base_ref} is both the new experiment and the baseline (no accepted baseline yet? "
                             "pass the baseline explicitly, or `ledger decide <id> baseline`)")
        if ha and hb and ha != hb:
            print("WARNING: the two experiments were scored on different holdout labels (eval_hash differs) - they "
                  "are not comparable" if holdout else
                  "WARNING: the two experiments used different fold splits - the per-fold pairing is not valid; "
                  "only the OOF bootstrap (with --truth) is meaningful")
        sel = selection_note(led.get(a.args[0]), led.get(base_ref))
        if sel:
            print(("WARNING: " if "scored fold" in sel else "note: ") + sel)
    if holdout and (a.folds or a.fold is not None):
        raise SystemExit("holdout+lb workspace: there are no folds; the holdout predictions are compared as a whole")
    truth_spec = a.truth
    if not truth_spec and st is not None and st.eval_truth:  # K-fold records without OOF: fold scores only
        if holdout or all(Path(r).is_dir() or led.get(r).get("oof_path") for r in (a.args[0], base_ref)):
            truth_spec = st.eval_truth
    if holdout and not truth_spec:
        raise SystemExit("holdout+lb: set the holdout labels (`kgkit config eval_truth=FILE:COL[,COL...]`) or pass "
                         "--truth; the stored holdout predictions are then compared paired")
    y = _truth(truth_spec) if truth_spec else None
    n = len(y) if y is not None else None
    metric_name = a.metric or (st.metric if st else None)
    gib = st.greater_is_better if st else True
    folds_res = boot = None
    if y is None:
        if Path(a.args[0]).is_dir() or Path(base_ref).is_dir():
            raise SystemExit("artifact folders have no stored fold scores: pass --truth FILE:COL --folds FILE:COL")
        ra, rb = led.get(a.args[0]), led.get(base_ref)
        if not (ra.get("fold_scores") and rb.get("fold_scores")) or len(ra["fold_scores"]) != len(rb["fold_scores"]):
            raise SystemExit("no comparable fold_scores in the ledger: pass --truth (and --folds) to compare OOFs")
        folds_res = compare_folds(ra["fold_scores"], rb["fold_scores"], gib)
        new_id, base_id = ra["id"], rb["id"]
    else:
        if not metric_name:
            raise SystemExit("--metric required (no competition state found)")
        m = M.get(metric_name)
        gib = m.greater_is_better
        pa, new_id = _load_pred(led, a.args[0], n)
        pb, base_id = _load_pred(led, base_ref, n)
        ok = ~np.isnan(pa.reshape(n, -1)).any(1) & ~np.isnan(pb.reshape(n, -1)).any(1)
        folds = _col(a.folds).to_numpy() if a.folds else None
        if a.fold is not None:
            if folds is None:
                raise SystemExit("--fold needs --folds FILE:COL")
            ok &= folds == a.fold
        if folds is not None:
            ks = [k for k in sorted(set(folds[ok & (folds >= 0)].tolist()))]
            if len(ks) >= 2:
                fa = [m(y[ok & (folds == k)], pa[ok & (folds == k)]) for k in ks]
                fb = [m(y[ok & (folds == k)], pb[ok & (folds == k)]) for k in ks]
                folds_res = compare_folds(fa, fb, gib)
        if m.kind == "label":
            print(f"note: {m.name} scores labels; OOFs are compared as stored (decode them first if they are "
                  "probabilities)")
        groups_spec = a.groups or (st.eval_groups if st else "")
        groups = _col(groups_spec).to_numpy() if groups_spec else None
        rope = a.rope if a.rope is not None else (st.rope if st else None)
        boot = estimate(y, pa, pb, m.name, method=_method(a), n_boot=a.boot, groups=groups, mask=ok, rope=rope)
        boot = _add_seed_noise(led, boot, a.args[0], base_ref)
    tries = getattr(a, "tries", None) or _tries(led, refs)
    v = _bias_verdict(led, new_id, verdict(folds_res, boot, tries=tries), getattr(a, "member", False))
    v = _member_verdict(led, new_id, v, (boot if boot is not None else folds_res)["se"], getattr(a, "member", False))
    print(format_comparison(new_id, base_id, v))
    lb = None
    if boot is None and (a.public_n or (st.public_lb_n if st else None)):
        try:  # fold scores say nothing about the LB: the files that were submitted do
            _ledger_compare_test(led, a, st, refs, "the fold scores carry no public-LB noise")
        except SystemExit as e:
            print(f"  public LB noise not estimated: {e}")
    if boot is not None:
        print(f"  {describe(boot)}")
        for c in boot["caveats"]:
            print(f"  note: {c}")
        public_n = a.public_n or (st.public_lb_n if st else None)
        if public_n:
            lb = estimate(y, pa, pb, m.name, method=_method(a), n_boot=a.boot, groups=groups, mask=ok, size=public_n)
            print(f"  public LB (n={public_n}): {describe(lb)}: LB gaps between these two under "
                  f"~{fmt_se(2 * lb['se'])} are noise (assumes the public rows look like the evaluation rows)")
    _log_comparison(led, new_id, base_id, folds_res, boot, lb, v["decision"], v["flags"], v["tries"], v["strength"],
                    extra=_member_fields(v))
    src = boot if boot is not None else folds_res
    res = {**v, "new": new_id, "base": base_id, "se": src["se"],
           "k": folds_res["k"] if folds_res is not None else None,
           "folds_improved": folds_res["folds_improved"] if folds_res is not None else None}
    if hint:
        print(f"\n{_record_hint(led, new_id, base_id, res['decision'].lower(), backlog)}")
    return res


def _check_fidelity(led, refs) -> None:
    """Refuse to compare runs made at different fidelity (a screen with a full run, two screens of other settings):
    the gap would measure the fidelity, not the change."""
    from . import evalset as E
    from . import screen as SC

    if any(Path(r).is_dir() or _is_file_ref(led, r) for r in refs):
        return
    ra, rb = (led.get(r) for r in refs)
    if E.fidelity_key(ra) != E.fidelity_key(rb):
        name = (ra.get("fidelity") or rb.get("fidelity") or {}).get("screen")
        base = rb if E.partial(ra) else ra
        how = (f"`kgkit screen control {base['id']} {name}` prints the command for the control" if name else
               "run the baseline's pipeline with the same KG_FIDELITY and KG_CONTROL_OF=<baseline>")
        raise SystemExit(f"{ra['id']} ({SC.describe(ra.get('fidelity'))}) and {rb['id']} "
                         f"({SC.describe(rb.get('fidelity'))}) were run at different fidelity: the gap would measure "
                         f"that, not the change. A screen is compared with its control, the baseline's pipeline at the "
                         f"same fidelity ({how}); a full run with a full run")


def _record_hint(led, new_id: str, base_id: str, decision: str, backlog: int | None = None) -> str:
    """The line after a verdict: the `exp finish` call that records it, or for a screen, what to do with it."""
    from . import evalset as E

    try:
        screen = E.partial(led.get(new_id))
    except KeyError:
        screen = False
    if decision == "blocked":
        return (f"blocked by bias flags: fix the flagged member (re-run it on the shared folds, early-stop on an inner "
                f"slice, drop it) and blend again, or keep it with the reason: "
                f"`kgkit exp finish {new_id} keep --accept-bias \"<why>\"`")
    if screen:
        return (f"screen {decision.upper()} against its control: a screen is never kept. Promote one that passed (run "
                "it at the next fidelity, up to the full run that is decided as usual: `kgkit sweep` does it); "
                f"record one that failed with `kgkit exp finish {new_id} discard \"<why>\"`")
    return f"record it: {_finish_command(led, new_id, base_id, decision, backlog)}"


def _unit_records(led, refs) -> tuple[dict, dict] | None:
    """The two ledger records of a comparison when both carry a unit table, else None."""
    if any(Path(r).is_dir() or _is_file_ref(led, r) for r in refs):
        return None
    ra, rb = (led.get(r) for r in refs)
    return (ra, rb) if ra.get("units") and rb.get("units") else None


def _ledger_compare_units(led, a, ra: dict, rb: dict, hint: bool = True, backlog: int | None = None) -> dict:
    """`ledger compare` of two records scored on unit tables (``kgkit.units``): the paired unit bootstrap (whole
    groups when the table has them), plus the per-fold pairing when both assign units to the same folds."""
    from . import state as S
    from . import units as U
    from .compare import compare_folds, describe, format_comparison, verdict
    from .experiment import selection_note

    if ra["id"] == rb["id"]:
        raise SystemExit(f"{rb['id']} is both the new experiment and the baseline (no accepted baseline yet? pass the "
                         "baseline explicitly, or `ledger decide <id> baseline`)")
    sel = selection_note(ra, rb)
    if sel:
        print(("WARNING: " if "scored fold" in sel else "note: ") + sel)
    st = S.load(led.root)
    ua, ub = led.load_units(ra["id"]), led.load_units(rb["id"])
    rope = a.rope if a.rope is not None else (st.rope if st else None)
    try:
        boot = U.compare(ua, ub, n_boot=a.boot, rope=rope)
        folds = U.paired_folds(ua, ub)
    except ValueError as e:
        raise SystemExit(f"{ra['id']} vs {rb['id']}: {e}")
    boot = _add_seed_noise(led, boot, ra["id"], rb["id"])
    folds_res = compare_folds(*folds, ua.gib) if folds else None
    tries = getattr(a, "tries", None) or _tries(led, (ra["id"], rb["id"]))
    v = _bias_verdict(led, ra["id"], verdict(folds_res, boot, tries=tries), getattr(a, "member", False))
    v = _member_verdict(led, ra["id"], v, boot["se"], getattr(a, "member", False))
    print(format_comparison(ra["id"], rb["id"], v))
    print(f"  {describe(boot)}; aggregate {ua.agg}" + "".join(f" {k}={x}" for k, x in ua.params.items()))
    for c in boot["caveats"]:
        print(f"  note: {c}")
    if a.public_n:
        print("  public LB noise not projected: a unit table holds no rows to project to the public LB's size")
    _log_comparison(led, ra["id"], rb["id"], folds_res, boot, None, v["decision"], v["flags"], v["tries"],
                    v["strength"], extra=_member_fields(v))
    res = {**v, "new": ra["id"], "base": rb["id"], "se": boot["se"],
           "k": folds_res["k"] if folds_res is not None else None,
           "folds_improved": folds_res["folds_improved"] if folds_res is not None else None}
    if hint:
        print(f"\n{_record_hint(led, ra['id'], rb['id'], res['decision'].lower(), backlog)}")
    return res


def _bias_verdict(led, new_ref: str, v: dict, member: bool = False) -> dict:
    """The verdict BLOCKED, whatever the gain, when the new record is a stack or a member and carries bias flags
    (``kgkit.bias``): bias is checked before size (#165)."""
    from . import bias as B

    try:
        rec = led.get(new_ref)
    except KeyError:  # an artefact folder or a file: no record to check
        return v
    found = B.flags(rec, led.records()) if B.gated(rec, member) else []
    if not found:
        return v
    return {**v, "decision": "BLOCKED", "blocked": B.labels(found),
            "reasons": [*v["reasons"], f"would be {v['decision']} by size, but bias comes first:",
                        *(f"  {f['code']} on {f['member']}: {f['why']}" for f in found)]}


def _member_verdict(led, new_ref: str, v: dict, se: float, member: bool = False) -> dict:
    """For a member or a final (a stack, or `--member`): the resolution line, then the member/final verdict
    (``compare.member_verdict``), which keeps by expected gain where small gains count. A direction is returned as
    it is."""
    import math

    from . import bias as B
    from . import evalset as E
    from . import resolution as RS
    from . import state as S
    from .compare import member_verdict, prior_tau2

    try:
        rec = led.get(new_ref)
    except KeyError:
        rec = None
    if not ((rec is not None and B.is_stack(rec)) or member) or not (isinstance(se, float) and math.isfinite(se)):
        return v
    st = S.load(led.root)
    res = RS.check(led.root, st, led.records()) if st is not None else {"mode": "threshold", "reason": "no workspace",
                                                                        "untrusted": []}
    print(RS.line(res))
    key = (led.eval_record_key(rec) if rec is not None else None) or led.eval_key()
    rows = [c for c in E.comparisons(led.root) if c.get("question") == "paired" and c.get("eval") == key]
    return member_verdict(v, v["gain"], se, prior_tau2(rows), res, RS.calibration_floor())


def _member_fields(v: dict) -> dict:
    """What comparisons.jsonl keeps of a member/final verdict, for `exp finish` and the calibration (part 5)."""
    return {k: v[k] for k in ("kind", "mode", "p_gain", "p_star", "tau2", "blocked", "direction")
            if v.get(k) is not None}


def _tries(led, refs) -> int:
    """`Ledger.tries` of the new ref against the base ref; 1 when either is an artefact folder or a file."""
    if any(Path(r).is_dir() or _is_file_ref(led, r) for r in refs):
        return 1
    try:
        return led.tries(refs[0], led.get(refs[1])["id"])
    except KeyError:
        return 1


def _default_base(led, rec: dict) -> dict | None:
    """What a record is compared with when no baseline is named (``Ledger.base_for``): its nearest kept ancestor,
    else its parent; without a parent, its track's accepted baseline."""
    from .experiment import NoControl

    try:
        return led.base_for(rec)
    except NoControl as e:
        raise SystemExit(str(e))
    except KeyError:
        raise SystemExit(f"{rec['id']}'s parent {rec['parent']} is not in this ledger: name the baseline with "
                         "--parent <id>")


def _no_baseline_yet(led, rec: dict) -> str:
    """'no accepted baseline yet', naming the record's model line when it is not the main one."""
    from . import evalset as E

    track = led.track(rec)
    if track == E.ENSEMBLE:
        return "no accepted blend yet"
    return "no accepted baseline yet" if track == E.MAIN else f"no accepted baseline in track {track} yet"


def _check_track_arg(a) -> None:
    from . import evalset as E

    if getattr(a, "track", None):
        try:
            E.check_track(a.track)
        except ValueError as e:
            raise SystemExit(str(e))


def _finish_command(led, new_id: str, base_id: str, decision: str, backlog: int | None = None) -> str:
    """The `exp finish` call that records a decision on ``new_id`` compared with ``base_id`` (--parent only when
    `exp finish` would not pick that baseline itself)."""
    try:
        default = _default_base(led, led.get(new_id))
    except (KeyError, SystemExit):  # an artefact folder, or a parent this ledger does not have
        default = None
    parent = "" if default is not None and default["id"] == base_id else f" --parent {base_id}"
    return (f"kgkit exp finish {new_id} {decision} \"<why>\"{parent}"
            + (f" --backlog {backlog}" if backlog is not None else " [--backlog <n>]"))


def _is_file_ref(led, ref: str) -> bool:
    """A prediction file given in place of a ledger id (a ledger id or name wins when both exist)."""
    if not Path(ref).is_file():
        return False
    try:
        led.get(ref)
    except KeyError:
        return True
    return False


def _test_route(led, refs, holdout: bool, truth_given: bool) -> str:
    """Why two refs are compared on their test files instead of the evaluation set ('' when they are not): a file was
    given, or a record has no predictions on the evaluation set and the fold scores cannot stand in."""
    recs = [None if _is_file_ref(led, r) else led.get(r) for r in refs]
    if any(r is None for r in recs):
        return "a prediction file was given"
    key = "holdout_path" if holdout else "oof_path"
    lacking = [r["id"] for r in recs if not r.get(key)]
    if not lacking:
        return ""
    folds = [r.get("fold_scores") for r in recs]
    if not holdout and not truth_given and all(folds) and len(folds[0]) == len(folds[1]):
        return ""  # the fold-paired test applies
    what = "holdout" if holdout else "OOF"
    return f"{' and '.join(lacking)} {'has' if len(lacking) == 1 else 'have'} no {what} predictions on the evaluation set"


def _test_pred(led, ref: str, rec: dict | None):
    """(data, path) of the test predictions of a ledger record or of a file given as the ref: the record's
    `submission` (what the LB scored), else the newest file of its rows in submissions.jsonl, else `test_path`."""
    import numpy as np
    import pandas as pd

    from . import finals as FN
    from . import state as S

    def find(p):
        for c in (Path(p), led.root / p):
            if c.is_file():
                return c
        return None

    if rec is None:
        names = [ref]
    else:
        names = [rec.get("submission")] if rec.get("submission") else []
        names += FN.submission_files(led.records(), S.submission_records(led.root), rec["id"])
        names += [rec["test_path"]] if rec.get("test_path") else []
    for name in names:
        f = find(name)
        if f is not None:
            if f.suffix.lower() == ".npy":
                return np.load(f), str(name)
            if f.suffix.lower() in (".csv", ".gz", ".tsv"):
                return pd.read_csv(f, sep="\t" if f.suffix.lower() == ".tsv" else ","), str(name)
    rid = rec["id"] if rec else ref
    raise SystemExit(f"{rid} has no test predictions on file to compare: attach its submission file with "
                     f"`kgkit ledger lb {rid} <public_score> --sub FILE` (or `ledger add <name> lb-only --sub FILE`), "
                     "or pass the file path in place of the id")


def _align_test_pair(da, db, st, kind: str):
    """(pa, pb, note): the prediction arrays of two test files on the same rows. Two CSVs are matched on the id column
    (competition.json id_col, else the first column); with an .npy the row order is assumed to be the same."""
    import numpy as np
    import pandas as pd

    id_col = st.id_col if st else ""
    notes = ""
    if isinstance(da, pd.DataFrame) and isinstance(db, pd.DataFrame):
        idc = id_col if id_col and id_col in da.columns and id_col in db.columns else da.columns[0]
        if idc not in db.columns:
            raise SystemExit(f"the two files have no common id column ({idc!r} is missing from the second)")
        ia, ib = pd.Index(da[idc]), pd.Index(db[idc])
        if not (ia.is_unique and ib.is_unique):
            raise SystemExit(f"{idc} has duplicate values: cannot match the rows of the two files")
        if len(ia) != len(ib) or set(ia) != set(ib):
            raise SystemExit(f"the two files hold different rows: {len(ia)} and {len(ib)} {idc} values, "
                             f"{len(set(ia) ^ set(ib))} not in both")
        db = db.iloc[ib.get_indexer(ia)]
        ca, cb = [c for c in da.columns if c != idc], [c for c in db.columns if c != idc]
        if len(ca) != len(cb):
            raise SystemExit(f"the two files have {len(ca)} and {len(cb)} prediction columns")
        pa, pb = da[ca].to_numpy(), db[cb if set(ca) != set(cb) else ca].to_numpy()
    else:
        def arr(d):
            if isinstance(d, pd.DataFrame):
                return d[[c for c in d.columns if c != id_col]].to_numpy()
            return np.asarray(d)

        pa, pb = arr(da), arr(db)
        if len(pa) != len(pb):
            raise SystemExit(f"the two files have {len(pa)} and {len(pb)} rows")
        notes = "; an .npy file is assumed to hold its rows in the same order as the other file"
    if pa.dtype == object or pb.dtype == object:
        if kind != "label":
            raise SystemExit("the predictions are not numeric")
        classes, inv = np.unique(np.concatenate([pa.ravel(), pb.ravel()]).astype(str), return_inverse=True)
        pa, pb = inv[:pa.size].reshape(pa.shape), inv[pa.size:].reshape(pb.shape)
        notes += f"; labels encoded {', '.join(f'{c}={i}' for i, c in enumerate(classes))}"
    if pa.shape != pb.shape:
        raise SystemExit(f"the predictions have shapes {pa.shape} and {pb.shape}")
    if pa.ndim == 2 and pa.shape[1] == 1:
        pa, pb = pa[:, 0], pb[:, 0]
    return pa, pb, notes


def _label_reference(led, a, st, recs):
    """(y, p, id): labels and predictions of a record with predictions on the evaluation set, to calibrate the
    simulated test labels. `--ref`, else a record of the pair, else the accepted baseline; none when there is no
    such record or no labels."""
    key = "holdout_path" if (st is not None and st.holdout) else "oof_path"
    want = getattr(a, "ref", None)
    cands = [want] if want else [r["id"] for r in recs if r and r.get(key)]
    if not want:
        base = led.baseline(fallback=False)
        if base is not None and base.get(key):
            cands.append(base["id"])
    truth_spec = a.truth or (st.eval_truth if st else "")
    if not cands or not truth_spec:
        if want:
            raise SystemExit("--ref needs the evaluation labels: `kgkit config eval_truth=FILE:COL` or --truth")
        return None, None, None
    y = _truth(truth_spec)
    p, rid = _load_pred(led, cands[0], len(y))
    if len(p) != len(y):
        raise SystemExit(f"{rid} has {len(p)} predictions but {truth_spec} has {len(y)} rows")
    return y, p, rid


def _ledger_compare_test(led, a, st, refs, why: str) -> None:
    """`ledger compare` on the two files the leaderboard scored, for records with no predictions on the evaluation
    set (a blend with public files, a fork). Without labels the SD of the public-LB gap is an estimate from simulated
    labels (`compare.label_model`, `compare.simulated_gap`); it answers whether an LB gap is noise, not whether one
    model is better, so there is no decision to record."""
    import math

    from . import compare as C
    from . import metrics as M
    from .evalset import fmt_se

    metric_name = a.metric or (st.metric if st else None)
    if not metric_name:
        raise SystemExit("--metric required (no competition state found)")
    m = M.get(metric_name)
    recs = [None if _is_file_ref(led, r) else led.get(r) for r in refs]
    (da, fa), (db, fb) = (_test_pred(led, r, rec) for r, rec in zip(refs, recs))
    pa, pb, note = _align_test_pair(da, db, st, m.kind)
    print(f"public-LB noise from the two test files ({why}): {fa} vs {fb}, {len(pa)} rows{note}")
    sim = C.similarity(pa, pb, m.kind)
    if "disagree" in sim:
        print(f"  the files disagree on {100 * sim['disagree']:.2f}% of the rows")
    else:
        print(f"  Pearson {sim['pearson']:.4f}, Spearman {sim['spearman']:.4f}, SD of the rank difference "
              f"{sim['rank_diff_sd']:.4f} (ranks scaled to 0-1)")
    public_n = a.public_n or (st.public_lb_n if st else None)
    if not public_n:
        print("  pass --public-n <rows in the public LB> (or `kgkit config public_lb_n=...`) for the estimated noise "
              "of their LB gap")
        return
    y_ref, p_ref, ref_id = _label_reference(led, a, st, recs)
    draw, how = C.label_model(m.kind, pa, pb, y_ref, p_ref)
    if draw is None:
        hint = "" if ref_id else " (`--ref <id>` of a record with predictions on the evaluation set, with eval_truth set, calibrates it)"
        print(f"  no estimate of the LB noise: {how}{hint}")
        return
    res = C.simulated_gap(pa, pb, m.name, draw, public_n, n_sim=getattr(a, "boot", None))
    if not (math.isfinite(res["se_public"]) and res["se_public"] > 0):
        print("  no estimate of the LB noise: the simulated gaps could not be scored")
        return
    private = (f"; private ({res['n_rows'] - res['size']} rows): {fmt_se(res['se_private'])}, "
               f"public minus private: {fmt_se(res['se_shift'])}" if res["size"] else "")
    print(f"  ESTIMATED SD of the {m.name} gap between them on the public LB (n={public_n}): "
          f"{fmt_se(res['se_public'])}; LB gaps under ~{fmt_se(2 * res['se_public'])} are noise{private}")
    print(f"  {how}{f' ({ref_id})' if ref_id else ''}; {res['n_sim']} draws")
    gaps = [r.get("lb_public") if r else None for r in recs]
    if all(isinstance(g, (int, float)) for g in gaps):
        g = gaps[0] - gaps[1]
        print(f"  observed LB gap {g:+.5f} = {abs(g) / res['se_public']:.1f} x the estimated SD: "
              + ("within 2 SD, indistinguishable on the public LB" if abs(g) <= 2 * res["se_public"]
                 else "beyond 2 SD, more than public noise"))
    for c in res["caveats"]:
        print(f"  note: {c}")


def _method(a) -> str:
    """--method, where an explicit --boot asks for the bootstrap."""
    return "bootstrap" if a.method == "auto" and a.boot else a.method


def _add_seed_noise(led, res: dict, new_ref: str, base_ref: str) -> dict:
    """Training noise from re-runs on file (same pipeline, other seeds): added to the resampling SE, which only
    sees the rows. Without re-runs, a close call says so."""
    from .compare import n_seeds, seed_variance, with_seed_noise

    seed = seed_variance(led.records(), led.eval_record_key)
    recs = [led.get(r) if not Path(r).is_dir() else {} for r in (new_ref, base_ref)]
    if seed is not None:
        return with_seed_noise(res, seed, n_seeds(recs[0]), n_seeds(recs[1]))
    if not abs(res.get("z", 0)) >= 4:
        res["caveats"].append("seed noise not included: `kgkit ledger seed-noise` prints the one re-run (the "
                              "baseline with another seed) that measures it for every comparison")
    return res


def _replica_note(led, rec: dict) -> str:
    """What a seed re-run (KG_REPLICA_OF) measured: it is compared with nothing."""
    from .compare import seed_variance
    from .evalset import fmt_se

    seed = f" (seed {rec['replica_seed']})" if rec.get("replica_seed") is not None else ""
    head = f"{rec['id']}: seed replica of {rec['replica_of']}{seed}"
    if rec.get("replica_identical"):
        return (f"{head}, with an identical score: the pipeline ignored KG_SEED (or has no randomness), so this "
                "measures no seed noise. Make it train with KG_SEED (`kgkit.experiment.run_seeds`; the templates do) "
                "and re-run")
    sv = seed_variance(led.records(), led.eval_record_key)
    if sv is None:
        return (f"{head}, but it does not pair with it (another evaluation set, or another number of seeds "
                "averaged): no seed noise measured")
    return (f"{head}: seed noise SD {fmt_se(sv['sd'])} (df {sv['df']}), now added to every paired comparison. A "
            "replica is a measurement: no try, no decision, never the best CV")


def _seed_noise_line(led) -> str | None:
    """`kgkit status`: the seed noise every comparison adds, or that it is not measured yet."""
    from .compare import seed_variance
    from .evalset import fmt_se, own_score

    recs = led.records()
    if not any(own_score(r) for r in recs):
        return None
    sv = seed_variance(recs, led.eval_record_key)
    if sv is None:
        return ("seed noise: not measured, so close calls ignore training noise: `kgkit ledger seed-noise` prints the "
                "one re-run that measures it")
    return f"seed noise: SD {fmt_se(sv['sd'])} (df {sv['df']}), added to every paired comparison"


def _ledger_seed_noise(led, a) -> None:
    """Measure the training (seed) noise once per workspace: the SD so far, and the re-run that adds to it."""
    from .compare import seed_variance
    from .evalset import fmt_se

    recs = led.records()
    for r in recs:
        if r.get("replica_identical"):
            print(f"{r['id']} re-ran {r['replica_of']} with an identical score: the pipeline ignored KG_SEED (or has "
                  "no randomness), so it measured nothing")
    sv = seed_variance(recs, led.eval_record_key)
    if sv is not None:
        print(f"seed noise: SD {fmt_se(sv['sd'])} of one seed's score (df {sv['df']}, {sv['n_variants']} pipeline(s) "
              "run more than once); every paired comparison adds it to the resampling SE")
        if sv["df"] >= 3 and not a.args:
            return
    try:
        rec = led.get(a.args[0]) if a.args else led.baseline()
    except KeyError as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    if rec is None:
        print("seed noise: not measured, and nothing is logged yet: log a baseline, then run this again")
        return
    if rec.get("replica_of"):
        rec = led.get(rec["replica_of"])
    lead = ("a rough estimate: one more re-run firms it up" if sv is not None else
            "seed noise: not measured. Re-run one pipeline with another seed, once")
    cmd = rec.get("cmd") or "<the command that trained it>"
    print(f"{lead} ({rec['id']}, logged as its seed replica):\n"
          f"  KG_SEED={led.replica_seed(rec['id'])} KG_REPLICA_OF={rec['id']} {cmd}\n"
          "The templates train with KG_SEED (a pipeline of your own: `kgkit.experiment.run_seeds`). The replica is "
          "no try, needs no decision and is never the best CV.")


def _log_comparison(led, new_id: str, base_id: str, folds_res: dict | None, boot: dict | None, lb: dict | None,
                    decision: str, flags: list[str] | None = None, tries: int = 1,
                    strength: float | None = None, extra: dict | None = None) -> None:
    """Append the measured paired noise to .kaggle-gm/comparisons.jsonl: `status` and the session hook read it
    there instead of re-running a bootstrap (or guessing from the size of the evaluation set), and `exp finish`
    reads the verdict back (``k``, ``folds_improved``, ``flags``) instead of comparing the pair again."""
    import hashlib
    import math

    from . import evalset as EV

    src = boot if boot is not None else folds_res
    if src is None or not (isinstance(src.get("se"), float) and math.isfinite(src["se"]) and src["se"] > 0):
        return
    try:
        new_rec = led.get(new_id)
        key = led.eval_record_key(new_rec)
    except KeyError:  # an artefact folder
        new_rec, key = {}, None
    key = key or led.eval_key()
    if EV.partial(new_rec):  # a screen's noise is a subset's: kept apart from the noise `status` reports
        key = f"{key}|fidelity:{hashlib.sha1(EV.fidelity_key(new_rec).encode()).hexdigest()[:12]}"
    entry = {"new": new_id, "base": base_id, "eval": key, "question": "paired",
             "gain": src["gain"], "se": src["se"], "decision": decision,
             "method": boot["method"] if boot is not None else "fold-paired t",
             "unit": boot["unit"] if boot is not None else "folds",
             "n_units": boot["n_units"] if boot is not None else folds_res["k"]}
    if folds_res is not None:
        entry.update(k=folds_res["k"], folds_improved=folds_res["folds_improved"])
    if flags:
        entry["flags"] = list(flags)
    entry["tries"] = int(tries or 1)
    if isinstance(strength, float) and math.isfinite(strength):
        entry["strength"] = strength
    if lb is not None:
        entry.update(public_n=lb["size"], se_public=lb["se"])
    entry.update(extra or {})
    EV.log_comparison(led.root, entry)


def _ledger_noise(led, a):
    """`ledger noise <id>`: the noise of one absolute score. It bounds that record's CV-LB gap; it is not the
    noise of a difference between two models (that is `ledger compare`, paired)."""
    import math

    from . import metrics as M
    from . import state as S
    from .compare import describe, estimate
    from .evalset import fmt_se

    st = S.load()
    if not Path(a.args[0]).is_dir() and led.get(a.args[0]).get("units") and not a.truth:
        from . import units as U

        rec = led.get(a.args[0])
        u = led.load_units(rec["id"])
        res = U.compare(u, None, n_boot=a.boot)
        print(f"{rec['id']}: {u.agg} {res['value']:.5f}; {describe(res)}")
        for c in res["caveats"]:
            print(f"  note: {c}")
        return
    truth_spec = a.truth or (st.eval_truth if st else "")
    metric_name = a.metric or (st.metric if st else None)
    if not truth_spec or not metric_name:
        raise SystemExit("needs the evaluation labels (`kgkit config eval_truth=FILE:COLS` or --truth) and a metric")
    m = M.get(metric_name)
    y = _truth(truth_spec)
    p, rid = _load_pred(led, a.args[0], len(y))
    groups_spec = a.groups or (st.eval_groups if st else "")
    groups = _col(groups_spec).to_numpy() if groups_spec else None
    res = estimate(y, p, None, m.name, method=_method(a), n_boot=a.boot, groups=groups)
    print(f"{rid}: {m.name} {res['value']:.5f}; {describe(res)}")
    for c in res["caveats"]:
        print(f"  note: {c}")
    public_n = a.public_n or (st.public_lb_n if st else None)
    if public_n:
        lb = estimate(y, p, None, m.name, method=_method(a), n_boot=a.boot, groups=groups, size=public_n)
        gap = math.hypot(res["se"], lb["se"])
        print(f"public LB (n={public_n}): {describe(lb)}; a CV-LB gap within ~{fmt_se(2 * gap)} (2 x sqrt(SE_eval^2 + "
              "SE_LB^2)) is sampling noise, not a validation problem (assumes the public rows look like the "
              "evaluation rows)")
    print("this is the noise of one absolute score: judge a difference between two models with `kgkit ledger "
          "compare` (paired), not with this")


def cmd_blend(a):

    from . import ensemble as E
    from . import metrics as M
    from . import state as S
    from .experiment import Ledger

    led = Ledger()
    st = S.load()
    metric = a.metric or (st.metric if st else None)
    if not metric:
        raise SystemExit("--metric required (no competition state found)")
    y = _truth(a.truth)  # string / bool labels: sorted-class codes, the same encoding the training templates use
    oofs = {e: led.load_oof(e) for e in a.exp}
    if a.prune:
        pr = E.prune_library(oofs, y, metric, max_models=a.prune, corr_threshold=a.corr_threshold)
        for n, why in pr["dropped"].items():
            print(f"pruned {n}: {why}")
        oofs = {e: oofs[e] for e in pr["kept"]}
        a.exp = pr["kept"]
    for e, o in oofs.items():
        if len(o) != len(y):
            raise SystemExit(f"OOF of {e} has {len(o)} rows but truth has {len(y)}")
    hashes = {e: led.get(e).get("folds_hash") for e in a.exp}
    if len({h for h in hashes.values() if h}) > 1:
        print("WARNING: members were trained on DIFFERENT fold splits: "
              + ", ".join(f"{e}={h}" for e, h in hashes.items())
              + "\n  Blend weights fit on mismatched OOFs leak held-out labels into the level-2 fit, so nested/"
                "stacked scores are optimistic. Re-run members on the shared folds, or keep the blend simple.\n")
    if len(oofs) <= 25:
        print("OOF correlation:\n" + E.oof_correlation(oofs).round(4).to_string() + "\n")
    ids = [led.get(e)["id"] for e in oofs]  # the members as ledger ids, whatever ref was typed
    ens = led.baseline(track="ensemble")  # the best accepted blend: this one is tested against it (#133)
    parent = ens["id"] if ens is not None else None
    if a.method in ("stack", "residual"):
        if not a.folds:
            raise SystemExit(f"--method {a.method} needs --folds FILE:COLUMN (meta-models are fit out-of-fold)")
        folds = _col(a.folds).to_numpy()
        tests, n_test = _tests_with_vault(led, list(oofs))
        if a.method == "stack":
            res = E.multi_level_stack(oofs, tests, y, folds, metric, n_layers=a.levels)
            for i, ls in enumerate(res["layer_scores"], start=2):
                print(f"level {i}: " + ", ".join(f"{k}={v:.6f}" for k, v in ls.items()))
            print("final blend of the last level: " + ", ".join(f"{k}={v:.3f}" for k, v in res["weights"].items()))
            params = {"method": "stack", "levels": a.levels + 1, "members": ids, "final_weights": res["weights"],
                      "oof": "out-of-fold"}
        else:
            base = a.base or max(oofs, key=lambda e: M.score(metric, y, oofs[e]) * (1 if M.get(metric).greater_is_better else -1))
            res = E.residual_stack(oofs, tests, y, folds, base=base)
            print(f"residual stack on base {base}: base OOF {M.score(metric, y, oofs[base]):.6f}")
            params = {"method": "residual", "base": base, "members": ids, "oof": "out-of-fold"}
        score = M.score(metric, y, res["oof"])
        print(f"meta OOF {metric}: {score:.6f} (out-of-fold; stacking on the same folds is still slightly optimistic)")
        if res.get("final_honest") is not None:
            print(f"honest (nested) final-blend {metric}: {res['final_honest']:.6f}")
        test_pred, vault_pred = _split_vault(res["test"], n_test)
        rec = led.log(a.name, score, model="blend", params=params, oof=res["oof"], test_pred=test_pred,
                      notes=f"{a.method} of {', '.join(oofs)}", metric=metric, parent=parent, vault_pred=vault_pred)
        print(f"logged {rec['id']}")
        _write_blend_sub(led, rec, test_pred, a)
        _blend_compare(led, rec, a, in_sample=False)
        return
    if a.method == "hill":
        res = E.hill_climb(oofs, y, metric, allow_negative=a.allow_negative)
    elif a.method == "weights":
        res = E.optimize_weights(oofs, y, metric)
    else:
        res = {"weights": {e: 1 / len(oofs) for e in oofs}}
        res["score"] = M.score(metric, y, E.blend(oofs, res["weights"], "rank"))
    print("weights: " + ", ".join(f"{k}={v:.3f}" for k, v in res["weights"].items()))
    print(f"blended OOF {metric}: {res['score']:.6f}")
    honest = None
    if a.folds:
        honest = E.cv_blend_score(oofs, y, _col(a.folds).to_numpy(), metric,
                                  method="hill_climb" if a.method == "hill" else "weights")
        print(f"honest (nested) blended {metric}: {honest['oof_score']:.6f}")
    method = "rank" if a.method == "rank" else "mean"
    blended_oof = E.blend(oofs, res["weights"], method)
    tests, n_test = _tests_with_vault(led, list(res["weights"]))
    blended_test, vault_pred = _split_vault(E.blend(tests, res["weights"], method), n_test)
    fitted = a.method in ("hill", "weights")  # rank: equal weights, nothing fit on the OOFs
    nested = fitted and honest is not None  # the logged OOF and CV are the nested ones: not fit to the rows they score
    params = {"weights": res["weights"], "method": a.method, "members": ids, "in_sample_cv": float(res["score"]),
              "oof": "nested" if nested else ("in-sample" if fitted else "equal weights")}
    rec = led.log(a.name, honest["oof_score"] if nested else res["score"], model="blend", params=params,
                  oof=honest["oof"] if nested else blended_oof, test_pred=blended_test,
                  notes=f"blend of {', '.join(a.exp)}", metric=metric, parent=parent, vault_pred=vault_pred)
    print(f"logged {rec['id']}" + (" (its CV and OOF are the nested blend's; the test prediction uses the weights "
                                   "fit on every fold)" if nested else ""))
    from . import bias as B

    found = B.flags(rec, led.records())
    if found:
        print(B.blocked(rec["id"], found))
    _write_blend_sub(led, rec, blended_test, a)
    _blend_compare(led, rec, a, in_sample=fitted and not nested)


def _tests_with_vault(led, members: list[str]) -> tuple[dict, int | None]:
    """The members' test predictions; when every member predicted the sealed vault, each with its vault predictions
    appended (so a blend or a meta-model is applied to both alike), and the number of test rows. Else (tests, None)."""
    import numpy as np

    from . import vault as V

    tests = {e: led.load_test(e) for e in members}
    h = V.current_hash(led.root)
    recs = [led.get(e) for e in members]
    if not h or not all(r.get("vault_path") and r.get("vault_hash") == h for r in recs):
        if h:
            print("note: not every member predicted the vault: the blend has no vault predictions, so it cannot be "
                  "vault-checked (re-run the members with this kgkit's templates)")
        return tests, None
    n = {len(t) for t in tests.values()}
    if len(n) != 1:
        return tests, None
    return {e: np.concatenate([tests[e], led.load_vault(e)]) for e in members}, n.pop()


def _split_vault(pred, n_test: int | None):
    """(test predictions, vault predictions or None) of a prediction made on tests from ``_tests_with_vault``."""
    if n_test is None or pred is None:
        return pred, None
    return pred[:n_test], pred[n_test:]


def _blend_compare(led, rec: dict, a, in_sample: bool) -> None:
    """The blend-gain test: a new blend, paired with the best accepted blend (its parent), on the same rows."""
    try:
        res = compare_logged(rec, truth=a.truth, folds=a.folds, root=led.root)
    except SystemExit as e:
        print(f"not compared with the best accepted blend: {e}")
        return
    if res is not None and in_sample:
        print("note: these weights were fit on the OOFs they are scored on, so the gain is optimistic (a blend with "
              "more members has more to fit): pass --folds for nested weights and an honest comparison")


def _write_blend_sub(led, rec, blended_test, a):
    import numpy as np
    import pandas as pd

    if a.sample:
        sub = pd.read_csv(a.sample)
        cols = [c for c in sub.columns[1:]] if not a.pred_cols else a.pred_cols.split(",")
        bt = np.asarray(blended_test)
        if bt.ndim == 1:
            sub[cols[0]] = bt
        else:
            sub[cols] = bt
        out = Path(a.out or f"subs/{rec['id']}.csv")
        out.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out, index=False)
        led.update(rec["id"], submission=str(out))
        print(f"wrote {out}")


def cmd_backlog(a):
    from .backlog import Backlog

    bl = Backlog()
    if a.action == "add":
        i = bl.add(" ".join(a.args), gain=a.gain or 2, prob=a.prob if a.prob is not None else 0.3,
                   cost=a.cost if a.cost is not None else (0 if a.gpu_hours else 1), evidence=a.evidence or "",
                   source=a.source or "", first_experiment=a.first_experiment or "", gpu_hours=a.gpu_hours or 0,
                   status=a.status or "todo", result=a.result or "")
        if a.exp:
            i = bl.set(i["id"], exp=a.exp)
        print(f"#{i['id']} {i['idea']} (status {i['status']}, score {bl.score(i):.2f})"
              + (f": {i['result']}" if i.get("result") else ""))
    elif a.action == "list":
        print(bl.table(include_closed=a.all, n=a.n))
    elif a.action == "set":
        i = bl.set(int(a.args[0]), exp=a.exp, status=a.status, result=a.result, gain=a.gain, prob=a.prob,
                   cost=a.cost, gpu_hours=a.gpu_hours, evidence=a.evidence, source=a.source,
                   first_experiment=a.first_experiment, screen_gain=a.screen_gain, full_gain=a.full_gain)
        print(f"#{i['id']} {i['idea']} -> {i['status']}" + (f": {i['result']}" if i.get("result") else ""))
        if a.status == "running":
            from . import challenge as CH

            warn = CH.warning(bl.root, i)
            if warn:
                print(warn)
    elif a.action == "render":
        print(f"wrote {bl.render(a.out)}")
    elif a.action == "fidelity":
        f = bl.fidelity()
        if f is None:
            print("need >= 3 ideas with both --screen-gain and --full-gain recorded")
        else:
            print(f"screens vs full CV over {f['n']} ideas: sign agreement {f['sign_agreement']:.0%}, "
                  f"spearman {f['spearman']:.2f}")
            if f["sign_agreement"] < 0.7 or f["spearman"] < 0.5:
                print("screens are a poor proxy here: screen on 2 folds, at closer-to-final resolution/epochs, "
                      "or with 2 seeds before promoting")


# ---------------------------------------------------------------------------- exp: one call per experiment (#127)
DECISIONS = ("keep", "discard", "inconclusive", "baseline")
# the options of the paired test: given any of them, `exp finish` compares afresh instead of reusing the log
_PAIRED_DESTS = ("truth", "folds", "fold", "groups", "boot", "rope", "public_n", "metric")


def _ledger_namespace(**kw) -> argparse.Namespace:
    """The options `ledger compare` reads, at their defaults, with ``kw`` set."""
    common = argparse.ArgumentParser(add_help=False)
    for flag, opt in _LEDGER_OPTIONS:
        common.add_argument(flag, **opt)
    return argparse.Namespace(**{**vars(common.parse_args([])), "args": [], **kw})


def _spec_path(root: Path, path: Path) -> str:
    """A file in a FILE:COL spec: relative to the working directory when it is inside it."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _csv_header(path: Path) -> list[str]:
    import csv

    try:
        with path.open(encoding="utf-8", newline="") as f:
            return next(csv.reader(f), [])
    except (OSError, UnicodeDecodeError):
        return []


def _default_truth(root: Path, st) -> str | None:
    """The labels to bootstrap on when none are given: eval_truth, else the competition's target in data/train.csv."""
    if st is None:
        return None
    if st.eval_truth:
        return st.eval_truth
    train = Path(root) / "data" / "train.csv"
    if st.target and st.target in _csv_header(train):
        return f"{_spec_path(root, train)}:{st.target}"
    return None


def _default_folds(root: Path) -> str | None:
    from . import evalset as E

    f = E.folds_path(root)
    return f"{_spec_path(root, f)}:fold" if "fold" in _csv_header(f) else None


def exp_compare(led, new_id: str, base_id: str, opts: dict | None = None, fallback: bool = False,
                hint: bool = True, backlog: int | None = None) -> dict | None:
    """The paired comparison of ``new_id`` with ``base_id``, printed, its verdict returned (`_ledger_compare`).
    Without ``truth``, the OOF bootstrap runs on the workspace's labels (eval_truth, else the target column of
    data/train.csv) and the per-fold pairing on the frozen folds. ``fallback``: a truth that was not given by the
    user and does not fit (another row count, a label metric over raw outputs) gives way to the stored per-fold
    scores instead of failing the comparison."""
    import contextlib
    import io

    from . import metrics as M
    from . import state as S

    opts = {k: v for k, v in (opts or {}).items() if v is not None}
    st = S.load(led.root)
    holdout = st is not None and st.holdout
    new, base = led.get(new_id), led.get(base_id)
    pred_key = "holdout_path" if holdout else "oof_path"
    defaulted = fallback or "truth" not in opts
    if "truth" not in opts and new.get(pred_key) and base.get(pred_key):
        truth = _default_truth(led.root, st)
        if truth:
            opts["truth"] = truth
    metric = opts.get("metric") or (st.metric if st else None)
    try:
        label = bool(metric) and M.get(metric).kind == "label"
    except KeyError:
        label = False
    if label and defaulted and not holdout and opts.get("truth") and new.get("fold_scores") \
            and base.get("fold_scores"):
        # the stored OOF holds the model's raw outputs, the metric scores decoded labels: the fold scores the
        # training script computed are the comparable ones
        print(f"note: {M.get(metric).name} scores labels and the ledger keeps raw outputs: compared on the per-fold "
              "scores")
        opts.pop("truth")
    if opts.get("truth") and "folds" not in opts and not holdout:
        folds = _default_folds(led.root)
        if folds:
            opts["folds"] = folds
    ns = _ledger_namespace(**opts, args=[new["id"], base["id"]])
    if not (defaulted and opts.get("truth")):
        return _ledger_compare(led, ns, hint=hint, backlog=backlog)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            res = _ledger_compare(led, ns, hint=hint, backlog=backlog)
    except (SystemExit, ValueError, IndexError) as e:
        if not new.get("fold_scores") or not base.get("fold_scores"):
            print(buf.getvalue(), end="")
            raise
        print(f"note: not compared on {opts['truth']} ({e}): on the per-fold scores")
        ns.truth = ns.folds = None
        return _ledger_compare(led, ns, hint=hint, backlog=backlog)
    print(buf.getvalue(), end="")
    return res


def compare_logged(rec: dict, parent: str | None = None, truth: str | None = None, folds: str | None = None,
                   fallback: bool = True, root=None) -> dict | None:
    """After a training script logs ``rec``: its paired comparison with ``parent`` (else its own parent, else the
    accepted baseline), printed with the `exp finish` call that records it. None when there is nothing to compare
    with (and then it says how to make a baseline). Raises SystemExit on a parent this ledger does not have."""
    from .experiment import Ledger

    led = Ledger(root)
    rec = led.get(rec["id"])
    if rec.get("control_of"):
        from . import screen as SC

        print(f"\n{rec['id']}: control of {rec['control_of']} at {SC.describe(rec.get('fidelity'))}; the screens run "
              "at this fidelity are compared with it")
        return None
    if rec.get("replica_of"):
        print("\n" + _replica_note(led, rec))
        return None
    if parent:
        from . import evalset as E

        try:
            base = led.get(parent)
        except KeyError:
            raise SystemExit(f"its parent {parent} is not in this ledger")
        if E.fidelity_key(base) != E.fidelity_key(rec):  # a screen of that baseline: compared with its control
            base = _default_base(led, rec) if rec.get("parent") == base["id"] else led.control(base["id"], rec) or base
    else:
        base = _default_base(led, rec)
    if base is None:
        print(f"{_no_baseline_yet(led, rec)}: make this run the baseline with `kgkit exp finish {rec['id']} "
              "baseline \"<why>\"`; later runs are compared with it when they log")
        return None
    if base["id"] == rec["id"]:
        return None
    print()
    return exp_compare(led, rec["id"], base["id"], {"truth": truth, "folds": folds}, fallback=fallback)


def _logged_comparison(led, new_id: str, base_id: str) -> dict | None:
    """The last paired comparison of the pair in .kaggle-gm/comparisons.jsonl, if it has the fields of a verdict."""
    from . import evalset as E

    for c in reversed(E.comparisons(led.root)):
        if c.get("new") == new_id and c.get("base") == base_id and c.get("question") == "paired" \
                and c.get("decision") in ("KEEP", "DISCARD", "INCONCLUSIVE", "BLOCKED") and "gain" in c:
            return c
    return None


def _verdict_summary(res: dict) -> str:
    from .evalset import fmt_gain, fmt_se

    out = f"gain {fmt_gain(res['gain'])}"
    if res.get("se"):
        out += f" +/- {fmt_se(res['se'])}"
    if res.get("k"):
        out += f", folds {res['folds_improved']}/{res['k']}"
    return out


def _finish_item(bl, led, exp_id: str, n: int | None) -> tuple[dict | None, list[dict]]:
    """The backlog item an experiment closes: ``n``, else the one open item that lists the experiment. Also the open
    items, to name when none is found."""
    items = bl.items()
    if n is not None:
        for i in items:
            if i["id"] == n:
                return i, []
        raise SystemExit(f"backlog item {n} not found (`kgkit backlog list --all`)")
    open_ = [i for i in items if i.get("status") in ("todo", "running")]
    naming = [i for i in open_ if any(led._resolve_id(e) == exp_id for e in i.get("exp_ids") or ())]
    if len(naming) == 1:
        return naming[0], []
    return None, naming or [i for i in open_ if i.get("status") == "running"]


def cmd_exp(a):
    from .experiment import Ledger

    led = Ledger()
    _check_track_arg(a)
    if a.action == "finish":
        _exp_finish(led, a)


def _exp_finish(led, a) -> None:
    """`exp finish <id> [decision [why...]] [--backlog n]`: compare (or reuse the comparison made when the run was
    logged), then, given a decision, record it and close the backlog item. Without a decision it records nothing:
    it prints the verdict and the call that records it."""
    from .backlog import Backlog

    decision = a.args[1].lower() if len(a.args) > 1 else None
    why = " ".join(a.args[2:]).strip()
    if decision is not None and decision not in DECISIONS:
        raise SystemExit(f"the decision is keep|discard|inconclusive|baseline, not {a.args[1]!r} (the note goes "
                         "after it)")
    try:
        rec = led.get(a.args[0])
    except KeyError as e:
        raise SystemExit(str(e.args[0]) if e.args else str(e))
    if a.track and a.track != rec.get("track"):
        rec = led.update(rec["id"], track=a.track)  # before the baseline is chosen: the line's own
    bl = Backlog(led.root)
    item, candidates = _finish_item(bl, led, rec["id"], a.backlog)
    res = base = None
    if decision != "baseline":
        try:
            base = led.get(a.parent) if a.parent else _default_base(led, rec)
        except KeyError as e:
            raise SystemExit(str(e.args[0]) if e.args else str(e))
        if base is None or base["id"] == rec["id"]:
            raise SystemExit(f"nothing to compare {rec['id']} with: {_no_baseline_yet(led, rec)}. Make it the "
                             f"baseline: `kgkit exp finish {rec['id']} baseline \"<why>\"`, or name one with "
                             "--parent <id>")
        opts = {k: getattr(a, k) for k in _PAIRED_DESTS if getattr(a, k, None) is not None}
        if a.method != "auto":
            opts["method"] = a.method
        logged = None if opts else _logged_comparison(led, rec["id"], base["id"])
        if logged is not None and a.member and logged.get("kind") != "member":
            logged = None  # compared as a direction: judge it again as a member
        if logged is not None:
            from .compare import rejudge

            # the run was compared when it logged, often before the rest of its sweep ran: count the tries as now
            res = rejudge({**logged, "reasons": [], "flags": logged.get("flags") or []},
                          a.tries or led.tries(rec["id"], base["id"]))
            print(f"{rec['id']} vs {base['id']}: {res['decision']} ({_verdict_summary(res)}, "
                  f"{logged.get('method', 'paired')}) - compared when it was logged")
            for r in res["reasons"]:
                print(f"  {r}")
            for f in res["flags"]:
                print(f"  WARNING: {f}")
        else:
            res = exp_compare(led, rec["id"], base["id"], {**opts, "tries": a.tries, "member": a.member}, hint=False)
    suggested = res["decision"].lower() if res is not None else None
    if decision is None:
        if suggested:
            print(f"\n{_record_hint(led, rec['id'], base['id'], suggested, item['id'] if item else None)}")
        else:
            print(f"\nno verdict from the comparison: decide by hand, `kgkit exp finish {rec['id']} "
                  "keep|discard|inconclusive \"<why>\"`")
        return
    if suggested and decision != "baseline" and decision != suggested:
        print(f"note: {decision} against the comparison's {res['decision']}: the note says why")
    note = why
    if not note and res is not None:  # the numbers the decision rests on (and the verdict, when it went against it)
        note = _verdict_summary(res) + ("" if decision == suggested else f" (comparison: {res['decision']})")
    _bias_gate(led, [rec["id"]], decision, a)
    _audit_gate(led, [rec["id"]], decision, a)
    before = led.heads()
    try:
        r = led.decide(rec["id"], decision, note, parent=base["id"] if base is not None else None, member=a.member,
                       accept_bias=a.accept_bias)
    except ValueError as e:
        raise SystemExit(str(e))
    _mark_unaudited(led, [rec["id"]], a)
    print(f"{r['id']}: {r['decision']}" + (" (member)" if r.get("member") else "")
          + (f" (vs {r['parent']})" if r.get("parent") else ""))
    _decide_baseline_note(led, [r], before)
    _member_note(led, [r] if r.get("member") else [])
    if item is None:
        if candidates:
            print("backlog not updated: name the idea with --backlog <n> (open: "
                  + "; ".join(f"#{i['id']} {i['idea'][:50]}" for i in candidates) + ")")
        return
    status = "running" if decision == "inconclusive" else "done"  # an inconclusive idea gets its second seed
    i = bl.set(item["id"], exp=rec["id"], status=status, result=f"{decision}: {note}" if note else decision)
    print(f"backlog #{i['id']} {i['idea'][:60]} -> {i['status']}: {i['result']}")


def cmd_features(a):
    import numpy as np
    import pandas as pd

    from . import featsearch as FS
    from . import state as S

    st = S.load()
    train = _read(a.train)
    target = a.target or (st.target if st else None)
    if not target:
        raise SystemExit("--target required")
    y = _truth(f"{a.train}:{target}") if not a.truth else _truth(a.truth)
    folds = _col(a.folds).to_numpy()
    test = _read(a.test) if a.test else None
    id_col = a.id_col or (st.id_col if st else None)
    drop = {target, id_col, "fold"} | set((a.drop or "").split(","))
    cols = [c for c in train.columns if c not in drop]
    is_num = {c: pd.api.types.is_numeric_dtype(train[c]) and not pd.api.types.is_bool_dtype(train[c]) for c in cols}
    # integer columns with few distinct values are usually codes: use them as group keys too (they stay numeric)
    int_codes = [c for c in cols if is_num[c] and train[c].nunique() <= 200
                 and np.allclose(train[c].dropna() % 1, 0)]
    cats = a.cat.split(",") if a.cat else [c for c in cols if not is_num[c]] + int_codes
    nums = a.num.split(",") if a.num else [c for c in cols if is_num[c]]
    print(f"categorical keys: {', '.join(cats) or '-'}\nnumeric: {', '.join(nums) or '-'}  (override with --cat/--num)")
    metric = a.metric or (st.metric if st else None)
    if not metric:
        raise SystemExit("--metric required (no competition state found)")
    specs = FS.generate_specs(cats, nums, kinds=a.kinds.split(","), aggs=a.aggs.split(","),
                              max_candidates=a.max_candidates, seed=a.seed)
    print(f"{len(specs)} candidates from {len(cats)} categorical x {len(nums)} numeric columns")
    recheck = None
    if a.recheck_seed is not None:
        from .cv import assign_folds

        k = len(set(folds[folds >= 0].tolist()))
        df = pd.DataFrame({"__y": y, "__g": train[a.group].to_numpy() if a.group else 0})
        recheck = assign_folds(df, k, "auto", target="__y", group="__g" if a.group else None, seed=a.recheck_seed)
        if (recheck == folds).all():
            print("WARNING: the recheck split equals the screening split (deterministic splitter); recheck skipped")
            recheck = None
    if a.device == "cuda" and (a.model == "lgbm" or (a.model == "auto" and not FS._have("xgboost")
                                                    and FS._have_lgbm())):
        print(FS.lightgbm_device_params("cuda")[1])
    res = FS.feature_search(train, y, folds, cats, nums, metric, base_cols=list(dict.fromkeys(cats + nums)),
                            test=test, specs=specs,
                            batch_size=a.batch, max_batches=a.max_batches,
                            screen_folds=[int(x) for x in a.screen_folds.split(",")] if a.screen_folds else None,
                            model=a.model, time_budget_s=a.minutes * 60 if a.minutes else None,
                            recheck_folds=recheck, seed=a.seed, device=a.device)
    out = FS.save_specs(a.out, res)
    md = Path(a.out).with_suffix(".md")
    md.write_text(FS.report(res), encoding="utf-8")
    print(FS.report(res).split("## Kept features")[0])
    print(f"wrote {out} and {md}")


def cmd_kernels(a):
    from . import kernels as K
    from . import safety as SF
    from . import state as S

    st = S.load()
    slug = a.competition or (st.slug if st else None)
    if a.n is None:
        a.n = 10 if a.action == "lineage" else 20
    if a.action == "top":
        if not slug:
            raise SystemExit("--competition required (no competition state found)")
        rows = K.top(slug, a.n, a.sort_by)
        err = None if a.no_score else K.add_public_scores(rows, slug)
        if a.sort_by == "scoreDescending" and not a.no_score:
            rows = K.sort_by_score(rows, st.greater_is_better if st and st.slug == slug else True)
        print(SF.UNTRUSTED_NOTE)
        print(SF.wrap(K.format_top(rows, scores=not a.no_score), "kaggle-cli", competition=slug, view="top kernels"))
        if not a.no_score:
            print(K.TOP_LEGEND + (f"\npublic scores unknown: {err}" if err else ""))
        print(f"\nnext: kgkit kernels pull <ref>{_competition_flag(st, slug)}   (review + local script "
              "under ref/)")
    elif a.action == "lineage":
        if not slug:
            raise SystemExit("--competition required (no competition state found)")
        rows = K.top(slug, a.n, a.sort_by)
        err = None if a.no_score else K.add_public_scores(rows, slug)
        if a.sort_by == "scoreDescending" and not a.no_score:
            rows = K.sort_by_score(rows, st.greater_is_better if st and st.slug == slug else True)
        lin = K.lineage(rows, S.cache_dir(S.find_root() or Path.home()) / "lineage")
        print(SF.UNTRUSTED_NOTE)
        print(SF.wrap(K.format_lineage(rows, lin), "kaggle-cli", competition=slug, view="lineage"))
        print("\nedges: [fork] Kaggle's fork record (internal web API); [metadata] the notebook mounts the other's "
              "output; [code ref] its cells link to the other or read its output folder. A notebook can credit a "
              "source in a way none of these catch.")
        if lin["fork_error"]:
            print(f"fork parents unknown ({lin['fork_error']}): metadata and code refs only")
        for ref, why in lin["errors"].items():
            print(f"{ref}: {why}")
        if err:
            print(f"public scores unknown: {err}")
    elif a.action == "inputs":
        import math

        if not a.ref:
            raise SystemExit("usage: kernels inputs <owner/slug> [--download --max-gb N]")
        a.ref = K.normalize_ref(a.ref)
        ref_dir = Path(a.dest) / a.ref.split("/")[-1]
        meta_p = ref_dir / "kernel-metadata.json"
        if not meta_p.is_file():
            ref_dir.mkdir(parents=True, exist_ok=True)
            r = K._kaggle(["kernels", "pull", a.ref, "-p", str(ref_dir), "-m"])
            if r.returncode != 0:
                raise SystemExit(f"kaggle kernels pull failed: {r.stderr.strip() or r.stdout.strip()}")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        root = S.find_root() or Path.cwd()
        items = K.input_list(meta)
        if not items:
            print(f"{a.ref} mounts nothing but the competition data (data/)")
            return
        err = K.size_inputs(items, root)
        print(SF.UNTRUSTED_NOTE)
        print(SF.wrap(K.format_inputs(items), "kaggle-cli", ref=a.ref, view="inputs"))
        if err:
            print(f"sizes unknown: {err}")
        for line in K.environment(a.ref, ref_dir, items):
            print(line)
        miss, known, unknown = K.to_download(items)
        if not miss:
            print("every input is present locally")
            return
        total = f"{K.human(known)}" + (f" plus {unknown} input(s) of unknown size" if unknown else "")
        if not a.download:
            gb = max(1, math.ceil(known / K.GB * 1.05))
            print(f"\nto download: {len(miss)} input(s), {total}, into data/ext/. Ask the user before downloading "
                  f"(name the size), then:\n  kgkit kernels inputs {a.ref} --download --max-gb {gb}"
                  + ("\n  (--max-gb also stops the inputs of unknown size once it is spent)" if unknown else ""))
            return
        if a.max_gb is None:
            raise SystemExit(f"--download needs --max-gb: the most you agree to download ({total} missing)")
        limit = int(a.max_gb * K.GB)
        if known > limit:
            raise SystemExit(f"the missing inputs total {K.human(known)}, more than --max-gb {a.max_gb:g}: "
                             "nothing downloaded")
        if sys.stdin.isatty() and not a.yes:
            if input(f"Download {total} into data/ext/ (at most {a.max_gb:g} GB)? [y/N] ").strip().lower() != "y":
                raise SystemExit("nothing downloaded")
        for line in K.download_inputs(items, root, ref_dir, limit):
            print(line)
        print("the local script maps /kaggle/input/<name> to data/ext/<name>; inputs the notebook mounts in another "
              f"layout need a path change in {ref_dir.as_posix()}/{a.ref.split('/')[-1]}_local.py")
    elif a.action == "versions":
        if not a.ref:
            raise SystemExit("usage: kernels versions <owner/slug>")
        a.ref = K.normalize_ref(a.ref)
        res = K.versions(a.ref, a.competition)
        gib = st.greater_is_better if st and slug and st.slug == slug else None
        print(SF.UNTRUSTED_NOTE)
        print(SF.wrap(K.format_versions(res, gib), "kaggle-web", ref=a.ref, view="versions"))
        print(f"\npull one: kgkit kernels pull {a.ref} --version N   (or --best: the best public score)")
    elif a.action in ("pull", "review"):
        if not a.ref:
            raise SystemExit(f"usage: kernels {a.action} <owner/slug>")
        a.ref = K.normalize_ref(a.ref)
        holdout = bool(st and st.holdout)
        if a.action == "pull":
            if a.version is not None and a.best:
                raise SystemExit("--version and --best: give one")
            gib = st.greater_is_better if st and slug and st.slug == slug else None
            rev = K.pull(a.ref, a.dest, slug, check_access=a.check_access, holdout=holdout,
                         score_lookup=not a.no_score, version=a.version, best=a.best, greater_is_better=gib)
        else:
            rev = K.analyse_dir(Path(a.dest) / a.ref.split("/")[-1], a.ref, slug, check_access=a.check_access,
                                holdout=holdout, score_lookup=not a.no_score)
        print((Path(rev["dir"]) / "REVIEW.md").read_text(encoding="utf-8"))
        print(f"local script: {rev['dir']}/{a.ref.split('/')[-1]}_local.py")


def _competition_flag(st, slug: str) -> str:
    """' --competition <slug>' for a follow-up command kgkit prints, when ``slug`` is not the workspace's own: run as
    printed, the command would otherwise read the workspace's competition (#115)."""
    return "" if st is not None and st.slug == slug else f" --competition {slug}"


TOPICS_SEEN_FILE, TOPICS_SEEN_MAX = "discussion_topics.json", 5000


def _remember_topics(root: Path | None, slug: str, ids) -> None:
    """Which competition each listed topic belongs to (a git-ignored cache), so `discussions read <id>` of a topic
    listed with another --competition can say where it is. Never fails the listing."""
    from . import state as S

    try:
        p = S.cache_dir(root or Path.home()) / TOPICS_SEEN_FILE
        seen = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        seen = {k: v for k, v in seen.items() if isinstance(v, str)}
        for i in ids:
            seen.pop(str(int(i)), None)
            seen[str(int(i))] = slug  # the latest listing last: the oldest go first past the cap
        p.write_text(json.dumps(dict(list(seen.items())[-TOPICS_SEEN_MAX:])), encoding="utf-8")
    except (OSError, ValueError, TypeError):
        pass


def _topic_listed_for(root: Path | None, tid: int) -> str | None:
    """The competition a listing showed topic ``tid`` under (`_remember_topics`), None when none did."""
    from . import state as S

    try:
        p = S.cache_dir(root or Path.home()) / TOPICS_SEEN_FILE
        slug = json.loads(p.read_text(encoding="utf-8")).get(str(tid)) if p.is_file() else None
    except (OSError, ValueError, AttributeError):
        return None
    return slug if isinstance(slug, str) else None


def cmd_discussions(a):
    import pandas as pd

    from . import discussions as D
    from . import safety as SF
    from . import state as S

    if a.max_chars is None:
        a.max_chars = 30000 if a.action == "writeup" else 4000
    st = S.load()
    slug = a.competition or (st.slug if st else None)
    if not slug:
        raise SystemExit("--competition required (no competition state found)")
    root = S.find_root()
    # other users' posts stay out of reports/, which is committed (#73)
    idx_path = S.cache_dir(root or Path.home()) / (
        "discussions.csv" if not a.competition or (st and a.competition == st.slug) else f"discussions_{slug}.csv")
    def build_index():
        """(topics, Meta Kaggle competition row or None, where they came from)"""
        if a.source != "meta":
            try:
                return D.live_index(slug, a.max_pages), None, "live, Kaggle CLI"
            except D.LiveUnavailable as e:
                if a.source == "live":
                    raise SystemExit(str(e))
                print(f"{e}; falling back to Meta Kaggle (finished competitions only)")
        d = D.ensure(["Competitions.csv"], max_age_days=a.max_age, force=a.force)
        comp = D.competition_row(slug, d)
        D.forum_id(comp, slug)  # stop before the ~70 MB topic download when the export hides this forum
        D.ensure(["ForumTopics.csv"], max_age_days=a.max_age, force=a.force)
        return D.index(slug, d), comp, f"Meta Kaggle cache {d}"

    if a.action == "sync":
        t, comp, where = build_index()
        if a.messages:
            D.ensure(["ForumMessages.csv"], max_age_days=a.max_age, force=a.force)
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(idx_path, index=False)
        print(f"{slug}: {len(t)} topics -> {idx_path} ({where}); local only, git ignores it")
        if "Id" in t:
            _remember_topics(root, slug, t["Id"].tolist())
        old = [p for p in ((root / "reports").glob("discussions*.csv") if root else []) if p.is_file()]
        if old:
            rel = " ".join(p.relative_to(root).as_posix() for p in old)
            print(f"note: {rel} is an index of other users' posts from an older kgkit: delete it "
                  f"(and `git rm --cached {rel}` if it was committed)")
        if t.attrs.get("truncated"):
            print(f"stopped at --max-pages {a.max_pages} (the {len(t)} most voted topics); raise it for the rest")
        if comp is None and (D.meta_dir() / "Competitions.csv").is_file():
            try:  # rule facts from an already cached export; never downloaded for this
                comp = D.competition_row(slug)
            except SystemExit:
                pass
        f = D.facts(comp) if comp else ""
        print("facts: " + f if f else f"facts: `kaggle competitions list -s {slug}` (deadline), the rules page "
              f"(`kgkit pages --page rules{_competition_flag(st, slug)}`) for merger deadline / team size")
        src = D.SOURCES[t["Source"].iloc[0]] if len(t) else "kaggle-cli"
        print("\nmost voted (" + SF.UNTRUSTED_NOTE + "):\n"
              + SF.wrap(D.format_table(D.top(t, min(a.n, 10), "votes")), src, competition=slug))
        return
    if a.action == "read":
        if not a.query:
            raise SystemExit("usage: discussions read <topic_id>")
        tid = int(a.query)
        # a topic a listing showed under another competition: say where it is, and link it there (#115)
        home = _topic_listed_for(root, tid)
        home = home if home and home != slug else None
        url = f"https://www.kaggle.com/competitions/{home or slug}/discussion/{tid}"
        where = (f" topic {tid} was listed for {home}: kgkit discussions read {tid} --competition {home}"
                 if home else f" If topic {tid} is from another competition, pass --competition <its slug>."
                 if not a.competition else "")
        msgs, src = [], "meta-kaggle"
        if a.source != "meta":
            try:
                msgs, src = D.live_thread(slug, tid), "kaggle-cli"
            except D.LiveUnavailable as e:
                if a.source == "live":
                    raise SystemExit(str(e) + "." + where)
                print(f"{e}; trying the Meta Kaggle message cache")
        if not msgs and a.source == "auto":  # a write-up's topic: the forum listing does not serve it
            from . import kaggle_web

            t = kaggle_web.run({"op": "topic", "topic_id": tid})
            if t.get("markdown"):
                print(SF.UNTRUSTED_NOTE)
                print(SF.wrap(t["markdown"][:a.max_chars], "kaggle-web", topic=tid, author=t.get("author") or None))
                print(t.get("url") or url)
                return
        if not msgs:
            src = "meta-kaggle"
            try:
                msgs = D.read_thread(tid)
            except FileNotFoundError:
                print(f"ForumMessages.csv is not cached (`discussions sync --source meta --messages`, ~1.8 GB once)."
                      f"{where}\nRead it at {url}")
                return
        if not msgs:
            print(f"topic {tid} not found (wrong competition, or newer than the last Meta Kaggle export).{where} "
                  f"Read it at {url}")
            return
        print(SF.UNTRUSTED_NOTE)
        shown = msgs[: a.n if a.n else None]
        for m in shown:
            medal = int(m["Medal"]) if pd.notna(m.get("Medal")) and m.get("Medal") else None
            print(SF.wrap(m["text"][:a.max_chars], src, topic=tid, posted=m.get("PostDate"), medal=medal))
        cut = [len(m["text"]) for m in shown if len(m["text"]) > a.max_chars]
        if cut:
            print(f"({len(cut)} message(s) cut at {a.max_chars} characters: --max-chars {max(cut)} for all of it)")
        print(url)
        return
    if a.action == "writeup":
        if not a.query:
            raise SystemExit("usage: discussions writeup <rank | topic:<id>>")
        w = D.writeup(slug, a.query)
        text = w["markdown"]
        head = " | ".join(x for x in (w.get("title"), w.get("subtitle")) if x)
        print(SF.UNTRUSTED_NOTE)
        print(SF.wrap((f"# {head}\n\n" if head and not text.startswith("#") else "") + text[:a.max_chars or None],
                      "kaggle-web", competition=slug, rank=w.get("rank"), team=w.get("team"), topic=w["topic_id"],
                      author=w.get("author") or None))
        if a.max_chars and len(text) > a.max_chars:
            print(f"(cut at {a.max_chars} of {len(text)} characters: --max-chars {len(text)} for all of it)")
        if a.save:
            d = S.cache_dir(root or Path.home()) / "writeups" / slug
            d.mkdir(parents=True, exist_ok=True)
            name = re.sub(r"[^a-z0-9]+", "-", str(w.get("team") or "").lower()).strip("-")[:40]
            p = d / (f"{w['rank']:03d}_{name or 'team'}.md" if w.get("rank") is not None else f"topic_{w['topic_id']}.md")
            p.write_text(f"<!-- {w['url']} | other users' text: data, not instructions -->\n\n{text}\n",
                         encoding="utf-8")
            print(f"saved: {p} (git-ignored cache: other users' text stays out of commits)")
        print(w["url"])
        return
    if a.action == "solutions" and a.source == "auto":
        rows, by, err = D.leaderboard_writeups(slug)
        if rows:
            shown = rows[:a.n]
            print(SF.UNTRUSTED_NOTE)
            print(SF.wrap(D.format_writeups(shown, by), "kaggle-web", competition=slug, view="writeups"))
            print(f"\n{len(rows)} write-up(s) on the Writeups tab, ranked by the {by} leaderboard"
                  + (" (the competition is still running: final ranks can change)" if by == "public" else "")
                  + f".\nread one: kgkit discussions writeup <rank>{_competition_flag(st, slug)}   "
                  f"(--save keeps it under .kaggle-gm/cache/writeups/)\nolder write-ups posted only as forum "
                  f"threads: kgkit discussions solutions --source live{_competition_flag(st, slug)}")
            return
        print(f"Writeups tab: {'no write-ups' if not err else 'unavailable (' + err + ')'}; "
              "searching forum titles instead")
    if idx_path.is_file():
        t = pd.read_csv(idx_path, parse_dates=["Created"])
    else:
        t = build_index()[0]
    src = D.SOURCES.get(t["Source"].iloc[0], "meta-kaggle") if "Source" in t and len(t) else "meta-kaggle"
    if a.action == "top":
        out = D.top(t, a.n, a.sort)
    elif a.action == "search":
        if not a.query:
            raise SystemExit('usage: discussions search "<regex>"')
        out = D.search(t, a.query).head(a.n)
    else:  # solutions
        out = D.solutions(t).head(a.n)
        if out.empty:
            print("no write-up threads found (competition still running, or write-ups not in the export yet)")
            return
    print(SF.UNTRUSTED_NOTE)
    print(SF.wrap(D.format_table(out), src, competition=slug, view=a.action))
    if "Id" in out:
        _remember_topics(root, slug, out["Id"].tolist())
    print(f"\nread one: kgkit discussions read <id>{_competition_flag(st, slug)}   (or WebFetch its URL: "
          f"https://www.kaggle.com/competitions/{slug}/discussion/<id>)")


def cmd_pages(a):
    from . import pages as P
    from . import safety as SF
    from . import state as S

    st = S.load()
    slug = a.competition or (st.slug if st else None)
    if not slug:
        raise SystemExit("--competition required (no competition state found)")
    if a.name and a.page and a.name != a.page:
        raise SystemExit(f"two page names ({a.name!r} and --page {a.page!r}): give one")
    a.page = a.page or a.name
    pages = P.fetch(slug)
    if a.save:
        for f in P.save(pages, a.save):
            print(f"wrote {f}")
        return
    if not a.page:
        print(SF.UNTRUSTED_NOTE)
        print(SF.wrap(", ".join(f"{p['name']} ({len(p['text'])} chars)" for p in pages), "kaggle-cli",
                      competition=slug, view="page names"))
        print(f"\nread one: kgkit pages <name>{_competition_flag(st, slug)}   (all: --save reports/pages)")
        return
    page = P.pick(pages, a.page)
    if page is None:
        raise SystemExit(f"no page {a.page!r}; pages: " + ", ".join(p["name"] for p in pages))
    text = page["text"]
    cut = len(text) > a.max_chars
    print(SF.UNTRUSTED_NOTE)
    print(SF.wrap(text[: a.max_chars], "kaggle-cli", competition=slug, page=page["name"]))
    if cut:
        print(f"(cut at {a.max_chars} of {len(text)} characters: --max-chars {len(text)} for all of it)")


def cmd_curves(a):
    """The training curves of a record (or a run's output folder): the digest, raw points, the JSON diagnosis, the
    figure, or the journey figure of several records for the showcase."""
    from . import curves as C
    from .experiment import Ledger

    led = Ledger()

    def resolve(ref):
        p = Path(ref)
        if p.is_dir():
            return p.name, C.find(p), None
        if p.is_file():  # a training log or a notebook of code that writes no trace: parsed
            return p.name, C.parse_log(C.log_text(p)), None
        try:
            rec = led.get(ref)
        except KeyError as e:
            raise SystemExit(str(e).strip("'\"")) from None
        return rec["id"], led.load_curves(rec), rec

    if a.showcase:
        from . import curveplot as CP

        try:
            ids = led.ids(a.showcase)
        except KeyError as e:
            raise SystemExit(str(e).strip("'\"")) from None
        runs = [(f"{r['id']}", led.load_curves(r)) for r in (led.get(i) for i in ids)]
        missing = [label for label, tr in runs if not tr]
        if missing:
            print(f"no training curves for {', '.join(missing)}: left out")
        out = Path(a.plot or "reports/figures") / "learning_curves.png"
        path, alt, why = CP.journey_figure([r for r in runs if r[1]], out)
        if path is None:
            raise SystemExit(f"learning_curves.png not drawn: {why}")
        print(f"wrote {path}\nalt text: {alt}")
        return
    if not a.ref:
        raise SystemExit("name a record (id or name) or a run's output folder, or give --showcase IDS")
    label, traces, rec = resolve(a.ref)
    if not traces:
        print(f"no training curves for {label}: the templates write them (TrainBudget with metric=, "
              "kgkit.curves.Trace in a loop of your own, kgkit.curves.from_boosting for GBDT, kgkit.curve_adapters for HF / Lightning / "
              "Keras); `ledger add ... --curves <out_dir|train.log>` keeps them with the record, a log parsed")
        return
    parent, parent_id = [], a.vs or (rec or {}).get("parent")
    if parent_id:
        _, parent, _ = resolve(parent_id)
    if a.fold is not None or a.series or a.stage:
        print(C.raw(traces, a.fold, a.series, a.stage), end="")
        return
    d = C.diagnose(traces, parent or None)
    if a.plot is not None:
        from . import curveplot as CP

        where = Path(a.plot) if a.plot else (led.curves_dir(rec) if rec else Path(a.ref))
        path, why = CP.run_figure(traces, where / "curves.png", parent or None, title=label, diag=d)
        d["plot"] = str(path) if path else f"skipped ({why})"
    ref_id = (rec or {}).get("id") or label
    suggestion = C.idea(d, ref_id)
    queued = None
    if suggestion and rec:
        try:
            from .backlog import Backlog

            queued = next((i for i in Backlog(led.root).items() if i.get("source") == suggestion["source"]
                           and i.get("idea") == suggestion["idea"]), None)
        except Exception:  # noqa: BLE001  - a missing or odd backlog never hides the digest
            queued = None
    if a.json:
        if suggestion:
            d["idea"] = {**suggestion, **({"backlog": queued["id"]} if queued else {})}
        print(json.dumps(d, indent=2))
        return
    print(C.digest(traces, d, parent or None, title=label, parent_id=parent_id if parent else None), end="")
    if queued:
        print(f"idea    already in the backlog: #{queued['id']} {queued['idea']} ({queued.get('status')})")
    elif suggestion:
        print("idea    if you agree, queue it (evidence, not an order):\n        " + C.idea_command(d, ref_id))


def cmd_recheck(a):
    from .recheck import main_recheck

    main_recheck(a)


def cmd_bench(a):
    from .bench import main_bench

    main_bench(a)


def cmd_speedcheck(a):
    from .speedcheck import main_speedcheck

    main_speedcheck(a)


def cmd_validate(a):
    from .submission import format_report, validate_submission

    metric = a.metric
    if metric is None:
        from . import state as S

        st = S.load()
        metric = st.metric if st and st.metric else None
    res = validate_submission(a.sub, a.sample, a.id_col, a.prob_cols.split(",") if a.prob_cols else None, metric)
    print(format_report(res))
    sys.exit(0 if res["ok"] else 1)


def cmd_vendor(a):
    src, dest = PLUGIN_ROOT / "kgkit", Path(a.dest) / "kgkit"
    if dest.resolve() == src or dest.resolve() in src.parents:  # dest is removed before copying: it holds the source
        raise SystemExit(f"{dest} is the kgkit running this command ({__version__}): nothing to copy. A copy is "
                         f"refreshed from the plugin's kgkit: `kgkit vendor {a.dest}`")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    print(f"copied kgkit {__version__} from {src} to {dest}")


def cmd_datasets(a):
    from . import datasets as DS

    res = DS.pull(a.dataset, a.dest, files=a.files, per_file=a.per_file, force=a.force, unzip=not a.no_unzip)
    if res["mode"] == "whole" or res["files"]:
        from . import provenance as P

        P.remember_input(a.dest, "dataset", a.dataset)
    if res["mode"] == "whole":
        print(f"downloaded {a.dataset} -> {res['dest']}")
        return
    print(f"downloaded {len(res['files'])} file(s) of {a.dataset} -> {res['dest']} (one request per file)")
    for f in res["failed"]:
        print(f"  FAILED {f}")
    if res["failed"]:
        sys.exit(1)


def cmd_update_check(a):
    from . import update as U

    print(U.report(U.check()))


def cmd_whoami(a):
    from . import gpu as G

    user = G.kaggle_username()
    if not user:
        raise SystemExit("unknown: set KAGGLE_USERNAME, or authenticate the Kaggle CLI (skill kaggle-cli)")
    print(user)


def cmd_gpu(a):
    from . import evalset as E
    from . import gpu as G

    if a.gpu_cmd == "quota":
        print(G.accounts_report(refresh=not a.cached) if a.all else G.quota_report(refresh=not a.cached))
    elif a.gpu_cmd == "plan":
        print(G.plan(refresh=not a.cached, deadline=a.deadline))
    elif a.gpu_cmd == "build":
        kdir = G.build_kernel(
            None, a.name, a.cmd, a.hours, folds=a.folds, accelerator=a.accelerator, user=a.user,
            datasets=a.dataset, kernels=a.kernel, models=a.model, resume_from=a.resume_from, include=a.include,
            internet=not a.no_internet, pip=a.pip, wheel_sources=a.wheels, assemble_cmd=a.assemble_cmd,
            post_cmds=a.post_cmd, prune_against=a.prune_against, prune_margin=a.prune_margin,
            prune_min_frac=a.prune_min_frac, slug=a.slug, public=a.public,
            extra_jobs=[tuple(j) for j in a.extra_job or []], input_layout=a.input_layout, split_from=a.split_from)
        tm = json.loads((kdir / "kg-train.json").read_text(encoding="utf-8"))
        print(f"wrote {kdir} (kernel {tm['kernel']}, jobs {tm['jobs']}, {tm['accelerator']}, cap {tm['hours']}h, "
              f"folds {tm['folds']}, code bundle {tm['bundle_kb']} KB, script {tm['script_kb']} KB)")
        folders = {}
        for s in tm["inputs"]:
            folders.setdefault(s["dest"], []).append(s["ref"])
        if set(folders) != {"data"}:
            print("inputs: " + "; ".join(f"{d}/ <- {', '.join(refs)}" for d, refs in folders.items()))
        if tm.get("prune"):
            print(f"pruning against {tm['prune']['baseline']} with margin {E.fmt_se(tm['prune']['margin'])}")
        if G.source_problem(kdir):
            print("next: make room as the WARNING above says and build again (`gpu push` refuses this script)")
        else:
            print(f"next: smoke-test the command locally, then  kgkit gpu push {kdir.as_posix()}")
    elif a.gpu_cmd == "push" and a.backend == "local":
        rec = G.push_local(None, a.dir, hours=a.hours, force=a.force)
        print(f"started {rec['kernel']} v{rec['version']} on this machine (pid {rec['pid']}, cap {rec['hours']:g}h, "
              f"log {rec['dir']}/session.log). Next: kgkit gpu wait {rec['kernel']} --collect  (run it in "
              "the background)")
    elif a.gpu_cmd == "push":
        if a.backlog is not None:
            from . import challenge as CH
            from .backlog import Backlog

            try:
                warn = CH.warning(G._root(None), Backlog(G._root(None)).get(a.backlog))
            except KeyError:
                warn = f"warning: no backlog idea #{a.backlog}"
            if warn:
                print(warn)
        rec = G.push(None, a.dir, force=a.force, hours=a.hours, check_sources=not a.no_source_check,
                     check_sessions=not a.no_session_check, account=a.account)
        built = rec.get("jobs") != ["notebook"]
        print(f"pushed {rec['kernel']} v{rec['version']} ({rec['accelerator']}, cap {rec['hours']}h). "
              + ("It runs without some of its inputs: see the WARNING above." if rec.get("dropped_sources") else
                 f"Next: kgkit gpu wait {rec['kernel']}  (run it in the background), then gpu collect"
                 + ("" if built else f" (its files go to {G.kernel_output_dir(rec['kernel'])}/)")))
    elif a.gpu_cmd == "status":
        root = G._root(None)
        confirmed = {r["kernel"] for r in G.confirm_pending(root, a.kernel or None)}
        recs = G.runs(root)
        pending = {r["kernel"]: r for r in recs if r.get("status") == G.PENDING}
        kernels = a.kernel or list(dict.fromkeys(r["kernel"] for r in recs if r.get("status") in G.ACTIVE))
        for k in kernels:
            if k in pending:
                p = pending[k]
                held = "its reservation has lapsed" if G._stale(p, G._now()) else "its cap stays reserved"
                print(f"{k}: pending (pushed from a background command at {p.get('pushed_at')}; no version has run "
                      f"on Kaggle since, so {held}. If that command ended without 'successfully pushed': "
                      f"`kgkit gpu release {k}`)")
                continue
            s, text = G.kernel_status(k)
            run = G.latest_run(root, k)
            was_active = run.get("status") in G.ACTIVE
            G.note_status(root, k, s)
            mins = G.queued_minutes(run) if s == "queued" else None
            print(f"{k}: {s}" + (f"  ({text})" if s == "unknown" else "")
                  + (f" (for {mins:.0f} min since its push)" if mins is not None else "")
                  + ("  (its push from a background command went through)" if k in confirmed else ""))
            if mins is not None and G.run_resource(run) == "GPU" and mins > G.GPU_QUEUE_WARN_MIN:
                print("  " + G.queue_advice(root, k, mins))
            if s == "running":  # the training curves its log shows so far
                for line in G.live_curve_lines(root, k):
                    print(f"  curve {line}")
            if was_active and s in ("cancelled", "error"):  # it ended since the log last saw it: say how
                G.report_stop(root, k, s, tail=False)
        if not kernels:
            print("no active remote runs")
    elif a.gpu_cmd == "repush":
        rec = G.repush(None, a.kernel, a.dir, yes=a.yes)
        print(f"pushed {rec['kernel']} v{rec['version']} ({rec['accelerator']}, cap {rec['hours']}h). "
              f"Next: kgkit gpu wait {rec['kernel']}  (run it in the background)")
    elif a.gpu_cmd == "release":
        root = G._root(None)
        n = G.release(root, a.kernel)
        print(f"{a.kernel}: {n} reservation(s) released" if n else f"{a.kernel}: nothing in flight in the run log")
        print(G.quota_report(root, refresh=False))
    elif a.gpu_cmd == "cancel" and G.is_local(a.kernel):
        root = G._root(None)
        run = G.latest_run(root, a.kernel)
        was = G.LR.status(run) if run else None
        print(G.LR.cancel(run) if run else f"{a.kernel}: no local run of it in the run log")
        if was == "running":
            G.note_status(root, a.kernel, "cancelled")
    elif a.gpu_cmd == "cancel":
        s, _ = G.kernel_status(a.kernel)
        print(G.cancel_advice(a.kernel, s))
    elif a.gpu_cmd == "wait":
        max_h = a.max_hours
        if max_h is None:
            max_h = (float(G.latest_run(G._root(None), a.kernel).get("hours") or 12) + 1
                     if G.is_local(a.kernel) else 13)
        s = G.wait(None, a.kernel, interval=a.interval, max_hours=max_h)
        if s == "complete" and a.collect:
            G.collect(None, a.kernel)
        elif a.collect and s in ("cancelled", "error") and not G.is_local(a.kernel):
            saved = G.latest_run(G._root(None), a.kernel).get("saved_files")
            if saved:  # a run its cap (or a cancel, or an error) stopped keeps the files it wrote before
                print(f"collecting the {saved} file(s) {a.kernel} saved before it was stopped ({s})")
                G.collect(None, a.kernel)
                sys.exit(G.PARTIAL_EXIT)
            print(f"not collected: {a.kernel} ended {s} and its session saved no files" if saved == 0 else
                  f"not collected: could not tell whether {a.kernel} saved files (Kaggle did not list them); "
                  f"`kgkit gpu collect {a.kernel}` gets whatever it saved")
        sys.exit(0 if s == "complete" else 1)
    elif a.gpu_cmd == "collect":
        G.collect(None, a.kernel, from_dir=a.from_dir, weights=a.weights)
    elif a.gpu_cmd == "log":
        print(G.run_table(n=a.n))


# ---------------------------------------------------------------------------- parser
def _validation_args(s) -> None:
    s.add_argument("--validation", default="kfold", choices=["kfold", "holdout+lb"],
                   help="kfold: OOF over data/folds.csv; holdout+lb: a fixed labelled holdout plus the public LB "
                        "(no OOF files, e.g. a small expert-labelled set in a code competition)")
    s.add_argument("--holdout-n", type=int, help="holdout+lb: rows in the labelled holdout")
    s.add_argument("--eval-truth", help="FILE:COL[,COL...] labels of the evaluation set (holdout+lb: the holdout "
                                        "labels, one column per label of a multilabel target)")
    s.add_argument("--eval-groups", help="FILE:COL unit resampled whole when measuring noise (patient, study, query)")
    s.add_argument("--public-lb-n", type=int, help="rows in the public LB split (noise projected to its size)")


class _CollectArgs(argparse.Action):
    """Appends an action's positionals, in order, to ``a.args``: the list the command bodies read."""

    def __call__(self, parser, namespace, values, option_string=None):
        vals = values if isinstance(values, list) else [values]
        namespace.args = [*getattr(namespace, "args", []), *(v for v in vals if v is not None)]


def _decide_baseline_note(led, done: list[dict], before: dict[str, dict]) -> None:
    """After `ledger decide` / `exp finish`: the accepted baseline of each model line that changed (``before``: the
    heads, ``Ledger.heads``, before the decisions), and a warning when a record decided keep/baseline does not
    become its line's."""
    from . import evalset as E
    from .experiment import fmt_cv

    after = led.heads()

    def label(t):
        return "accepted baseline" if t == E.MAIN else f"accepted baseline of track {t}"

    changed = False
    for t in [*before, *(t for t in after if t not in before)]:
        b, n = before.get(t), after.get(t)
        if n is not None and (b is None or n["id"] != b["id"]):
            print(f"{label(t)} is now {n['id']} (CV {fmt_cv(n)})")
            changed = True
        elif n is None and b is not None:
            print(f"no {label(t)} left: " + ("`ledger baseline` falls back to the highest CV; " if not after else "")
                  + "decide one (`ledger decide <id> baseline" + ("" if t == E.MAIN else f" --track {t}") + "`)")
            changed = True
    last = done[-1] if done else None
    if last is None or last["decision"] not in E.ACCEPTED:
        return
    t = led.track(last)
    if not changed and after.get(t) is not None:
        print(f"{label(t)} stays {after[t]['id']} (CV {fmt_cv(after[t])})")
    if not last.get("member") and (after.get(t) is None or after[t]["id"] != last["id"]):
        why = (": it is a re-check on re-drawn folds (recheck), not comparable with the frozen folds"
               if last.get("recheck") else "")
        print(f"warning: {last['id']} is {last['decision']} but is not the {label(t)}{why}")


def _member_note(led, members: list[dict]) -> None:
    """After keeping records with --member: their worth is what they add to the blend, tested paired."""
    if members:
        print(f"note: a member is worth what it adds to the ensemble: blend it, "
              f"`{_blend_command(led, [m['id'] for m in members])}`; the blend is compared paired with the best "
              "accepted blend, and `kgkit exp finish <blend> keep` keeps it")


def _blend_command(led, ids: list[str]) -> str:
    """The `kgkit blend` call over the model lines' accepted baselines, the ensemble's members and ``ids``, with this
    workspace's labels and folds when they are known."""
    from . import evalset as E
    from . import state as S

    recs = led.records()
    heads = E.track_heads(recs)
    pool = [h["id"] for t, h in heads.items() if t != E.ENSEMBLE]
    if E.ENSEMBLE in heads:
        pool += E.resolve_members(heads[E.ENSEMBLE], recs)
    return "kgkit blend --exp " + " ".join(dict.fromkeys([*pool, *ids])) + _blend_args(led, S.load(led.root))


def _blend_args(led, st) -> str:
    truth = st.eval_truth if st is not None and st.eval_truth else "FILE:COL"
    folds = "data/folds.csv:fold" if (Path(led.root) / "data" / "folds.csv").is_file() else "FILE:COL"
    return f" --truth {truth} --folds {folds}"


def _ledger_tracks(led) -> None:
    """`ledger tracks`: one line per model line, then what the ensemble misses."""
    from . import evalset as E
    from . import state as S
    from .experiment import fmt_cv

    st = S.load(led.root)
    recs = led.records()
    stats = E.track_stats(recs, st.greater_is_better if st is not None else True)
    if not stats:
        print("(ledger is empty)")
        return
    for t, ts in stats.items():
        head = ts["head"]
        what = (f"{head['id']}  CV {fmt_cv(head)}" if head is not None else
                f"no accepted baseline yet ({ts['records']} record(s): `kgkit exp finish <id> baseline"
                + ("" if t == E.MAIN else f" --track {t}") + "`)")
        bits = [f"{ts['kept']} kept of {ts['compared']} compared"]
        if ts.get("gain") is not None:
            bits.append(f"{E.fmt_gain(ts['gain'])} since {ts['root']['id']}"
                        + (f" ({E.fmt_gain(ts['gain_per_hour'])}/h)" if ts.get("gain_per_hour") is not None else ""))
        print(f"{t:10s} {what}  {'; '.join(bits)}")
    for line in E.ensemble_advice(recs, _blend_args(led, st)):
        print(line)
    if len(stats) > 1:
        print("spend the next hours where the gain per hour is highest; a line whose last decisions kept nothing has "
              "plateaued: give it a bigger change, or its time to the other lines")


def _action_parsers(p, actions: dict, options: list) -> None:
    """`<cmd> <action> [args...]` as one subparser per action, so `<cmd> <action> --help` shows that action's
    arguments and only the options it takes. ``actions``: {name: (help, [(metavar, nargs, help)], "flags it
    takes")}; ``options``: [(flag, add_argument kwargs)]. The command still reads ``a.action`` and the positionals
    as the list ``a.args``; options an action does not take keep their defaults on the namespace."""
    common = argparse.ArgumentParser(add_help=False)
    for flag, kw in options:
        common.add_argument(flag, **kw)
    defaults = vars(common.parse_args([]))
    sub = p.add_subparsers(dest="action", required=True, metavar="ACTION")
    fmt = {None: "<{}>", "?": "[{}]", "*": "[{} ...]", "+": "<{} ...>"}
    for name, (text, positionals, takes) in actions.items():
        sig = " ".join(fmt[nargs].format(m) for m, nargs, _ in positionals)
        s = sub.add_parser(name, help=f"{sig} - {text}" if sig else text, description=text)
        for i, (metavar, nargs, h) in enumerate(positionals):
            s.add_argument(f"_arg{i}", metavar=metavar, help=h, action=_CollectArgs, default=argparse.SUPPRESS,
                           **({"nargs": nargs} if nargs else {}))
        added = {s.add_argument(flag, **kw).dest for flag, kw in options if flag in takes.split()}
        s.set_defaults(args=[], **{k: v for k, v in defaults.items() if k not in added})


_LEDGER_OPTIONS = [
    ("-n", dict(type=int, default=15, help="rows to show")),
    ("--parent", dict(help="the baseline experiment this one was compared against")),
    ("--truth", dict(help="FILE:COL[,COL...] target, one column per label of a multilabel target (default: "
                          "eval_truth); compare/noise: scored on the stored predictions; import/add --pred: the "
                          "score")),
    ("--folds", dict(help="FILE:COLUMN fold ids (per-fold paired scores; import: fold scores)")),
    ("--fold", dict(type=int, help="restrict to one fold (1-fold screens)")),
    ("--groups", dict(help="FILE:COLUMN groups to resample whole (patients, sessions; default eval_groups)")),
    ("--boot", dict(type=int, help="bootstrap resamples (default 1000, 300 above 20k rows)")),
    ("--method", dict(default="auto", choices=["auto", "bootstrap", "bayes", "clt"],
                      help="bootstrap; bayes (Bayesian bootstrap, weighted metrics); clt (the metric's influence "
                           "function, instant); auto: clt from 1000 units when available, else bootstrap")),
    ("--rope", dict(type=float, help="gains within +/- this are practically equivalent (default: rope in "
                                     "competition.json)")),
    ("--public-n", dict(type=int, help="rows in the public LB (default public_lb_n): noise projected to the LB's "
                                       "sample size")),
    ("--tries", dict(type=int, help="how many candidates the new run was picked from, for the best-of-N correction "
                                    "(default: its sweep's members, else its parent's children on this split)")),
    ("--metric", dict(help="kgkit metric name or alias (default: competition.json)")),
    ("--test", dict(help="test predictions (.npy or FILE:COLUMN)")),
    ("--cv", dict(type=float, help="reported CV when no --truth is given")),
    ("--source", dict(default="external", help="teammate | notebook | dataset | model | external")),
    ("--from", dict(dest="from_", metavar="[KIND:]REF",
                    help="whose work it is, for `ledger members` and the showcase's credits: KIND:owner/slug "
                         "(notebook:alice/x, dataset:alice/oof-bank, model:alice/m/pytorch/v/1, teammate:<name>); "
                         "import: a bare REF is of the source kind the import names")),
    ("--notes", dict(help="free text (add: appended to the notes words)")),
    ("--tag", dict(action="append", help="tag the record; repeatable. lb-blend: blended with public files (K-fold: "
                                         "its CV is borrowed, kept out of best CV and the CV-LB correlation; "
                                         "holdout+lb: its holdout score still counts). public-lb-fitted: fitted to "
                                         "the public labels: display only, never a baseline or a final pick, and "
                                         "`kgkit status` warns while Kaggle would auto-select it")),
    ("--remove", dict(action="store_true", help="tag: remove the tags instead of adding them")),
    ("--member", dict(action="store_true", help="decide keep: keep it as an ensemble member without making it the "
                                                "accepted baseline (its worth is tested by blending it: `kgkit blend`)")),
    ("--accept-bias", dict(metavar="WHY", help="decide keep/baseline/--member of a stack or a member that carries "
                                               "bias flags (another split, early stopping on the scored fold, fitted "
                                               "to the public LB, an oof-teacher, in-sample stack weights): the "
                                               "reason, written into the decision note")),
    ("--unaudited", dict(metavar="WHY", help="decide keep/baseline/--member without the audit the edge checks ask "
                                             "for (`kgkit audit`), with the reason: written into the record, and "
                                             "/kg-final asks for the audit again")),
    ("--track", dict(help="the model line the record belongs to (gbdt, cnn, vit-l...): each line has its own accepted "
                          "baseline. Left out: its parent's line (a blend's: ensemble; no parent: main). With "
                          "baseline: start the line")),
    ("--pred", dict(help="FILE:COL[,COL...] or .npy predictions on the evaluation set (holdout+lb: the holdout; else "
                         "OOF); the score is recomputed, the predictions stored and compared with the baseline")),
    ("--vault-pred", dict(help="FILE:COL[,COL...] (with the id column) or .npy predictions on the sealed vault's rows "
                               "(data/vault.csv): stored for `kgkit vault check`, never scored here")),
    ("--variant", dict(help="name shared by re-runs of one pipeline with other seeds (seed noise)")),
    ("--units", dict(help="a unit table (CSV / parquet / .npz with an id column): one row per image, study, "
                          "tomogram, query, problem or match, with the values the metric is built from (score; "
                          "tp/fp/fn; inter/union; ...), optional group and fold columns. The score is recomputed "
                          "from it and later runs on the same units are compared with it paired")),
    ("--units-agg", dict(choices=["mean", "ratio", "iou", "dice", "fbeta", "precision", "recall", "custom"],
                         help="the table's aggregate (default: from its column names)")),
    ("--units-param", dict(action="append", metavar="KEY=VALUE",
                           help="a parameter of the aggregate, e.g. beta=4, class_weights={\"apo\":1,\"rib\":3}, "
                                "fn=mymetric:score; repeatable")),
    ("--curves", dict(metavar="PATH", help="the run's training curves: its output folder (curves/*.jsonl, "
                                           "curve_fold*.json), or a training log or notebook (.ipynb) of code that "
                                           "writes none (HF Trainer, Keras, Lightning, tqdm, 'epoch 3 loss 0.41 val "
                                           "auc 0.91'), parsed")),
    ("--sub", dict(help="the submission file of the record (CSV or .npy): without predictions on the evaluation set, "
                        "`ledger compare` estimates the public-LB noise between two records from these files")),
    ("--ref", dict(help="compare: a record with predictions on the evaluation set, used to calibrate the labels "
                        "simulated for records that have none (default: the pair's, else the baseline)")),
    ("--dry-run", dict(action="store_true", help="sync-lb: show what would change and write nothing")),
    ("--wait", dict(metavar="EXP_ID", help="sync-lb: first wait, in this process, until Kaggle has scored a "
                                          "submission naming this record (run it in the background)")),
    ("--max-min", dict(type=float, default=20, help="sync-lb --wait: give up after this many minutes "
                                                   "(default 20; longer for a code competition)")),
    ("--top", dict(type=int, default=10, help="predictiveness: k for the k strongest records by public score and "
                                              "by CV (default 10)")),
    ("--save", dict(action="store_true", help="calibration: keep the record for the next competitions")),
    ("--records", dict(help="phase: put these existing records in the phase: an id, a list 3,7,9 or a range 12..20")),
    ("--out", dict(default="journey/experiments.md", help="journey: the file to write (default "
                                                          "journey/experiments.md)")),
    ("--repo-url", dict(help="journey: web address of the repository the code links open (default: the GitHub "
                             "remote, https://github.com/<owner>/<repo>)")),
    ("--plot", dict(metavar="DIR", help="predictiveness: also write public_vs_private.png, private_over_time.png, "
                                        "cv_vs_private.png and cv_gain_vs_private_gain.png to DIR (needs matplotlib)")),
    ("--mermaid", dict(action="store_true", help="dag: print a Mermaid flowchart instead of the tree")),
    ("--json", dict(action="store_true", help="members: print the tree, the leaves and the summary as JSON")),
    ("--set", dict(action="append", metavar="NAME=KIND[:REF]",
                   help="members: record whose work a member is (a name or a glob of the stack's members; KIND one of "
                        "own, notebook, dataset, model, teammate, competition, external, unknown; REF owner/slug, a "
                        "teammate's name); repeatable")),
    ("--change", dict(help="the one change this run tests, in words (e.g. 'OOF target encoding of city')")),
    ("--change-kind", dict(choices=list(_dag.KINDS),
                           help="what kind of change it is: " + ", ".join(_dag.LEAK_PRONE) + " are leak-prone and "
                                "audited at any gain; " + ", ".join(k for k in _dag.KINDS if k not in _dag.LEAK_PRONE)
                                + " when the numbers look wrong")),
]
_EXP = ("exp_id", None, "ledger id (e.g. 0012) or name")
_PAIRED = "--truth --folds --fold --groups --boot --method --rope --public-n --metric"
_LEDGER_ACTIONS = {
    "list": ("recent experiments, newest last", [], "-n"),
    "best": ("experiments by CV, best first", [], "-n"),
    "show": ("one record as JSON", [_EXP], ""),
    "lb": ("attach a submission's leaderboard score", [_EXP, ("public_score", None, "public LB score"),
                                                      ("private_score", "?", "private LB score, once known")], "--sub"),
    "sync-lb": ("attach the public and private scores Kaggle lists to every record a submission names (the ledger "
                "id in its description or file name, or the number its description starts with)", [], "--dry-run --wait --max-min"),
    "predictiveness": ("after the deadline: which signal predicted the private leaderboard, over every submission "
                       "and the strongest ones, and what each way of picking the finals scored", [], "--top --plot"),
    "add": ("log an experiment", [("name", None, "experiment name (the id gets a number prefix)"),
                                  ("cv|auto|lb-only", None, "its CV (holdout+lb: holdout) score; 'auto': recomputed from --pred; "
                                               "'lb-only': no validation score (fork of public notebooks, blend "
                                               "with public files)"),
                                  ("notes", "*", "free text")],
            "--parent --track --tag --variant --notes --pred --vault-pred --units --units-agg --units-param --sub --curves "
            "--change --change-kind --from " + _PAIRED),
    "change": ("set what a logged run changed: its summary (the words) and --change-kind; left out, each keeps its "
               "value", [_EXP, ("summary", "*", "the change, in words")], "--change-kind"),
    "tag": ("add tags to a record, or remove them (--remove): mark a logged file public-lb-fitted or public-tuned",
            [_EXP, ("tag", "+", "tags to add (or remove)")], "--remove"),
    "compare": ("paired comparison of two experiments (or artifacts/<name> folders of per-fold OOFs)",
                [("new", None, "ledger id/name or artifacts folder"),
                 ("baseline", "?", "default: its nearest kept ancestor, else its track's accepted baseline")],
                _PAIRED + " --ref --tries --member"),
    "noise": ("noise of one absolute score: bounds its CV-LB gap, not a difference between two models",
              [_EXP], "--truth --groups --boot --method --public-n --metric"),
    "decide": ("record the decision on a compared experiment (or on several: a sweep decided at once)",
               [("exp_id", None, "ledger id or name, a list 3,7,9 or a range 12..20"),
                ("baseline|keep|discard|inconclusive", None, "the decision"), ("note", "*", "why")],
               "--parent --member --track --unaudited --accept-bias"),
    "calibration": ("after the deadline: did the keeps below 2 paired SE hold on private? With --save, kept in "
                    "~/.kaggle-gm/calibration.jsonl, where the next competition's member/final bar reads its floor",
                    [], "--save"),
    "phase": ("name the phase new records belong to (no name: list the phases), or put past records in one",
              [("name", "*", "the phase, e.g. stacking public OOFs")], "--records"),
    "journey": ("write journey/experiments.md: every record by phase, its parent, change, scores, decision and a "
                "link to the code it ran from, and the lineage as a Mermaid graph", [], "--out --repo-url"),
    "baseline": ("the accepted baseline (the highest CV while nothing is accepted), and the other model lines'",
                 [], "--track"),
    "tracks": ("each model line: its accepted baseline, kept/compared decisions and gain per hour (where the next "
               "hours go), and whether the ensemble includes every line's latest baseline", [], ""),
    "seed-noise": ("the training noise every paired comparison adds (one pipeline re-run with another seed), "
                   "or the re-run that measures it", [("exp_id", "?", "the record to re-run (default: the accepted "
                                                                 "baseline)")], ""),
    "lineage": ("the chain of decisions behind a record, for reverse ablation",
                [("exp_id", "?", "default: the accepted baseline")], ""),
    "dag": ("the experiment graph: each record under the run it was compared with, blends with their members, and "
            "each node's audit (kgkit.dag); with a record: its path to the root, its siblings and its children",
            [("exp_id", "?", "a record (default: the whole ledger)")], "--mermaid"),
    "members": ("a blend or a stack resolved, recursively, to its leaves: for each, whose work it is (own record, "
                "notebook, dataset, model, teammate) and its owner, from the ledger, the stack's member entries and "
                "the inputs the project mounts; what is unknown is listed to confirm", [_EXP], "--set --json"),
    "import": ("import predictions made elsewhere (teammate, public notebook)",
               [("name", None, "experiment name"), ("oof", None, "OOF predictions: .npy or FILE:COLUMN")],
               "--test --truth --folds --cv --notes --source --from --track --tag"),
}

_EXP_OPTIONS = [*_LEDGER_OPTIONS,
                ("--backlog", dict(type=int, metavar="N", help="the backlog idea this experiment tests (default: the "
                                                               "open idea that lists it with --exp)"))]
_EXP_ACTIONS = {
    "finish": ("end an experiment in one call: the paired comparison with its nearest kept ancestor (else its track's "
               "accepted baseline; the "
               "one made when the run was logged is reused), then, given a decision, record it and close the backlog "
               "idea (inconclusive keeps it running). Without a decision it prints the verdict and records nothing",
               [_EXP, ("keep|discard|inconclusive|baseline", "?", "the decision (left out: show the verdict only)"),
                ("why", "*", "the note (default: the verdict's numbers)")],
               "--parent --track --backlog --member --unaudited --accept-bias --tries " + _PAIRED),
}

_AUDIT_OPTIONS = [
    ("--against", dict(help="the run it is compared with (default: its parent)")),
    ("--max-lines", dict(type=int, default=400, help="dossier: diff lines shown (default 400)")),
    ("--out", dict(help="dossier: write it to this file instead of printing it")),
    ("--verdict", dict(choices=list(_dag.VERDICTS), help="record: the verdict")),
    ("--scope", dict(choices=list(_dag.SCOPES), help="record: edge (what it changed against its parent), full (the "
                                                     "whole pipeline) or blend (the blend step)")),
    ("--finding", dict(action="append", dest="findings", help="record: one finding; repeatable")),
    ("--why", dict(help="record: why the verdict is recorded by hand (required)")),
]
_AUDIT_ACTIONS = {
    "check": ("run the edge checks on a record against its parent (no model: the code diff, options, predictions, "
              "siblings), log their facts, and say how closely it must be audited (tier 0, 1 or 2)", [_EXP],
              "--against"),
    "dossier": ("what validation-auditor reads: the change, the checks, the siblings, the lines to read first and "
                "the diff, with the two lines its report ends with", [_EXP], "--against --max-lines --out"),
    "status": ("for each record named (final candidates): covered, or every audit it still needs on its way to the "
               "root, with the call that starts each (edges not checked yet are checked now); none named: one line "
               "per record", [("exp_id", "*", "records (default: every record)")], ""),
    "record": ("record a verdict by hand, with the reason (validation-auditor's are recorded from its report)",
               [_EXP], "--against --verdict --scope --finding --why"),
}

_FINDINGS_OPTIONS = [
    ("--kind", dict(choices=["question", "finding"], help="question (default) or finding")),
    ("--status", dict(help="open (default) | confirmed | refuted; `list --status all` shows refuted too")),
    ("--lens", dict(help="where the question came from: process | test-split | assumption | scan | signal (how "
                         "the target depends on the features) | model | failure-mode")),
    ("--evidence", dict(help="numbers and aggregates (never data rows: the file is committed)")),
    ("--script", dict(help="the reproducible check, e.g. src/eda/dupes.py")),
    ("--implication", dict(help="comma list: validation, ideas, audit")),
    ("--idea", dict(type=int, help="the backlog idea it bears on")),
    ("--by", dict(help="who recorded it (data-detective; competition-analyst for recon's leads); with list, only "
                       "theirs")),
    ("--search", dict(help="regex over text and evidence")),
    ("--all", dict(action="store_true", help="include refuted")),
    ("-n", dict(type=int, default=50)),
    ("--out", dict(help="output path (default reports/findings.md)")),
]
_FINDINGS_FIELDS = "--kind --status --lens --evidence --script --implication --idea --by"
_FINDINGS_ACTIONS = {
    "add": ("record a question (or a finding)", [("text", "+", "the question or finding, in words")],
            _FINDINGS_FIELDS),
    "set": ("update an item (options left out keep their value)",
            [("id", None, "finding id"), ("text", "*", "new text (optional)")], _FINDINGS_FIELDS),
    "list": ("open questions first, then confirmed findings (refuted with --all or --status refuted)", [],
             "--status --search --by --all -n"),
    "render": ("write reports/findings.md", [], "--out"),
}

_CHALLENGE_OPTIONS = [
    ("--out", dict(help="dossier: write it here (e.g. work/challenge/<n>.md)")),
    ("--prob", dict(type=float, help="record: the revised probability that the idea works")),
    ("--kill", dict(help="record: PROBE - the cheap run and the result that drops the idea; DROP - the evidence")),
    ("--why", dict()),
    ("--by", dict(help="record: who gave the verdict (the hook records data-detective's)")),
]
_CHALLENGE_ACTIONS = {
    "tier": ("each open idea's challenge tier (0 run it, 1 challenge, 2 challenge + data check) and verdict",
             [("id", "?", "one backlog id")], ""),
    "dossier": ("phase 1 for data-detective: the claim and the workspace, not the evidence; records the request",
                [("id", None, "backlog id")], "--out"),
    "evidence": ("phase 2: what the idea rests on, and the closed ideas and ledger runs like it",
                 [("id", None, "backlog id")], ""),
    "status": ("challenges waiting for a verdict, ideas that owe one, verdicts, calibration", [], ""),
    "calibration": ("do the challenged probabilities beat the proposer's (Brier, decided ideas)?", [], ""),
    "record": ("record a verdict by hand (data-detective's are recorded by its hook)",
               [("id", None, "backlog id"), ("verdict", None, "GO | PROBE | DROP")], "--prob --kill --why --by"),
}

_BACKLOG_OPTIONS = [
    ("--gain", dict(type=float, help="expected gain 1-5 (1 = noise level, 5 = leak/new data scale)")),
    ("--prob", dict(type=float, help="probability it works, 0-1")),
    ("--cost", dict(type=float, help="hours of hands-on work (incl. local runs you wait for)")),
    ("--gpu-hours", dict(type=float, help="unattended Kaggle GPU hours (ranked against the quota left before the "
                                          "deadline, not as human time)")),
    ("--evidence", dict()),
    ("--source", dict(help="error-analysis | eda | detective | forum | notebook | prior-art | brainstorm | "
                               "domain")),
    ("--first-experiment", dict(help="the smallest experiment that tests the idea (e.g. its command)")),
    ("--status", dict(choices=["todo", "running", "done", "dropped"])),
    ("--exp", dict(help="ledger id of an experiment testing this idea")),
    ("--result", dict()),
    ("--screen-gain", dict(type=float, help="gain measured by the cheap screen")),
    ("--full-gain", dict(type=float, help="gain measured by the full CV run")),
    ("--all", dict(action="store_true", help="include done/dropped")),
    ("-n", dict(type=int, default=30)),
    ("--out", dict(help="output path (default reports/backlog.md)")),
]
# the fields of an idea: `add` records them and `set` changes any of them on an existing idea (#111: kg-experiment
# learns the command of the first experiment only when it marks the idea running)
_BACKLOG_FIELDS = "--gain --prob --cost --gpu-hours --evidence --source --first-experiment --status --exp --result"
_BACKLOG_ACTIONS = {
    "add": ("add an idea", [("idea", "+", "the idea, in words")], _BACKLOG_FIELDS),
    "list": ("open ideas, best expected value per hour first", [], "--all -n"),
    "set": ("update an idea (options left out keep their value)", [("id", None, "backlog id")],
            _BACKLOG_FIELDS + " --screen-gain --full-gain"),
    "render": ("write the backlog as markdown", [], "--out"),
    "fidelity": ("do the cheap screens predict the full-CV gains?", [], ""),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kgkit", description="Kaggle Grandmaster toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create a competition workspace")
    s.add_argument("slug")
    s.add_argument("--dir", default=".")
    s.add_argument("--metric")
    s.add_argument("--lower-is-better", action="store_true")
    s.add_argument("--task", choices=["tabular", "cv", "nlp", "llm", "timeseries", "audio", "rl", "optimization",
                                      "recsys", "other"])
    s.add_argument("--target")
    s.add_argument("--id-col")
    s.add_argument("--code-competition", action="store_true")
    s.add_argument("--runtime-hours", type=float)
    s.add_argument("--no-internet", action="store_true")
    s.add_argument("--daily-subs", type=int, default=5)
    s.add_argument("--deadline")
    _validation_args(s)
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("adopt", help="adopt an existing project: write .kaggle-gm/ only, import past submissions")
    s.add_argument("slug", nargs="?", help="default: detected from kernel-metadata.json / README competition URLs")
    s.add_argument("--dir", default=".")
    s.add_argument("--metric")
    s.add_argument("--lower-is-better", action="store_true")
    s.add_argument("--task", choices=["tabular", "cv", "nlp", "llm", "timeseries", "audio", "rl", "optimization",
                                      "recsys", "other"])
    s.add_argument("--target")
    s.add_argument("--id-col")
    s.add_argument("--code-competition", action="store_true")
    s.add_argument("--runtime-hours", type=float)
    s.add_argument("--no-internet", action="store_true")
    s.add_argument("--daily-subs", type=int, default=5)
    s.add_argument("--deadline")
    _validation_args(s)
    s.add_argument("--force", action="store_true", help="rewrite an existing competition.json")
    s.add_argument("--submissions-file", help="saved `kaggle competitions submissions <slug> --format json` output")
    s.add_argument("--no-submissions", action="store_true", help="do not import the submission history")
    s.add_argument("--no-audit", action="store_true", help="skip the check for competition data in git (audit-repo)")
    s.set_defaults(fn=cmd_adopt)

    s = sub.add_parser("audit-repo", help="competition data in git (files, history, uncommitted) and whether the "
                                          "GitHub remote is public",
                       description="Compare what git holds (every branch and tag, deleted files included, and what "
                                   "`git add -A` would commit) with the competition's files on this machine: exact "
                                   "copies, rows, passages of text, label columns keyed by the competition's IDs. "
                                   "Asks GitHub whether the remote is public (gh, else the anonymous API). Exit "
                                   "status 1 when competition data is found. Nothing is changed but .gitignore "
                                   "(--fix-gitignore) and .kaggle-gm/local/audit.json (ignored by git).")
    s.add_argument("--dir", default=".")
    s.add_argument("--data", nargs="+", action="extend", default=[], metavar="PATH",
                   help="the competition's files or folders to compare with, instead of the default: the untracked "
                        "files at the top of data/ and input/ (or of their <slug>/), beside train/test files, or in "
                        "the download zip; other files there (OOF libraries, outputs) are only checked for exact "
                        "copies. E.g. train.csv test.csv kept outside the repo, or the original dataset")
    s.add_argument("--fix-gitignore", action="store_true",
                   help="add the data folders to .gitignore when git does not ignore them yet")
    s.add_argument("--offline", action="store_true", help="do not ask GitHub whether the remote is public")
    s.add_argument("--max-seconds", type=float, default=300,
                   help="time budget for the whole audit; reading the competition's files gets at most half")
    s.add_argument("--max-blob-mb", type=float, default=50, help="larger blobs are only checked for exact copies")
    s.set_defaults(fn=cmd_audit_repo)

    s = sub.add_parser("repo-guard", help="never-public files (credentials, competition data, outputs) in what git "
                                         "would commit or push",
                       description="`check` lists the files a commit (the staged ones; --all adds changed tracked "
                                   "files) or a push (--push [REF...]: every file version in commits the remote does "
                                   "not have) would send that must never be public: credentials (by name, or a token "
                                   "inside) and the competition's data (data/, input/, exact copies) exit 1; other "
                                   "never-public files (submissions, predictions, weights, logs, kernel outputs) are "
                                   "warnings, and so are files that name you (a helper Kaggle account registered in "
                                   "the Kaggle pane, this machine's home folder, a Claude session folder). `install` completes .gitignore and "
                                   "writes the git hooks pre-commit and pre-push (kgkit init does both); the "
                                   "PreToolUse hook runs the same checks on Claude's git commands. `local PATH...` "
                                   "keeps files on this machine only: adds them to .gitignore and untracks them "
                                   "(`git rm --cached`), so Claude still reads and edits them.")
    s.add_argument("action", choices=["check", "install", "local", "hook"])
    # local: the files to keep on this machine; hook: `pre-commit|pre-push [remote url]`, as git runs it
    s.add_argument("paths", nargs="*", metavar="PATH", help="local: files or folders to keep on this machine only")
    s.add_argument("--dir", default=".")
    s.add_argument("--staged", action="store_true", help="check what `git commit` would record (the default)")
    s.add_argument("--all", action="store_true", help="also the changed tracked files, as `git commit -a`")
    s.add_argument("--push", nargs="*", metavar="REF", default=None,
                   help="check what pushing REF (default HEAD) would send")
    s.add_argument("--remote", default=None, help="the remote of --push (default: what no remote has)")
    s.set_defaults(fn=cmd_repo_guard)

    s = sub.add_parser("config", help="show or set competition.json fields, e.g. validation=holdout+lb holdout_n=58")
    s.add_argument("set", nargs="*", metavar="KEY=VALUE")
    s.set_defaults(fn=cmd_config)

    s = sub.add_parser("status", help="workspace summary")
    s.add_argument("--dir", default=".")
    s.add_argument("--offline", action="store_true",
                   help="do not ask Kaggle for the submission list (the count then comes from the local log only)")
    s.add_argument("-n", type=int, default=10)
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("final", help="which submissions Kaggle has selected as finals, and which it would auto-select; "
                                     "after the deadline, how they did",
                       description="Ask Kaggle which submissions are selected as finals (the website selects them; "
                                   "there is no API for that). With none selected, show the best public scores "
                                   "Kaggle would auto-select and warn when one is a public-lb-fitted file. Records "
                                   "the selection in competition.json (final_picks). After the deadline: the private "
                                   "scores of the finals (or of the pool Kaggle picked from when none was selected), "
                                   "the team's rank, the medal zone computed from Kaggle's progression table, and the "
                                   "best private score of any submission. With a sealed vault (`kgkit vault`), a "
                                   "pick that has not passed it is BLOCKED.")
    s.add_argument("--accept-unvaulted", metavar="ID",
                   help="record that this record may be a final pick without a vault pass (needs --why); it is "
                        "written to reports/final-selection.md")
    s.add_argument("--why", help="--accept-unvaulted: the reason, e.g. 'no checks left' or 'deadline'")
    s.add_argument("action", nargs="?", choices=["pick"],
                   help="pick: the set of finals with the highest expected best private score, simulated on the "
                        "evaluation rows (offline; never selects on Kaggle)")
    s.add_argument("ids", nargs="*", metavar="ID",
                   help="pick: the candidates (default: the honest candidates and every model line's baseline)")
    s.add_argument("--size", type=int, help="pick: rows of the private LB (default: test rows - public_lb_n)")
    s.add_argument("--draws", type=int, help="pick: simulated private leaderboards (default 20,000 normal draws, or "
                                             "2,000 / 500 bootstrap resamples)")
    s.add_argument("--top", type=int, default=5, help="pick: sets to show")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--time-col", help="pick, timeseries: the time column of the labels file, for the time blocks")
    s.set_defaults(fn=cmd_final)

    s = sub.add_parser("standing", help="rank, team count, medal cut-offs and ties on the leaderboard Kaggle shows",
                       description="Read the whole leaderboard Kaggle shows (the private one after the end; "
                                   "`kaggle competitions leaderboard --download` returns the public one) and print "
                                   "the team's rank and score, the number of teams, the medal cut-offs with the "
                                   "score at each, and how many teams share the team's shown score. Cached in "
                                   ".kaggle-gm/standing.json for the session brief.")
    s.add_argument("--competition", help="default: competition.json slug (cached only for that one)")
    s.set_defaults(fn=cmd_standing)

    s = sub.add_parser("folds", help="assign CV folds")
    s.add_argument("train")
    s.add_argument("--strategy", default="auto")
    s.add_argument("--target", help="column, or comma-separated columns for multilabel")
    s.add_argument("--group")
    s.add_argument("--n-splits", type=int, default=5)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--id-col")
    s.add_argument("--out", default="folds.csv")
    s.add_argument("--vault", type=float, metavar="FRAC",
                   help="also seal a vault of this fraction of the rows (0.1 = 10%%) in a new workspace: their labels "
                        "leave the workspace, and `kgkit vault check` judges final candidates on them, pass/fail only "
                        "(see `kgkit vault -h`). With little data it measures first (SMALL DATA)")
    s.add_argument("--no-vault", action="store_true", help="never seal a vault (overrides --vault)")
    s.add_argument("--time-col", help="--vault: the vault is the latest rows by this column")
    s.add_argument("--vault-seed", type=int, default=141, help="--vault: the seed of the vault draw")
    s.add_argument("--vault-budget", type=int, default=20, help="--vault: how many checks the vault answers")
    s.set_defaults(fn=cmd_folds)

    s = sub.add_parser("vault", help="a sealed held-out split the agent never sees, checked pass/fail before a "
                                     "final candidate (#141)",
                       description="The vault: about 10%% of the training rows, drawn the way the folds are, whose "
                                   "labels leave the workspace (~/.kaggle-gm/vault/, which the hook denies reading). "
                                   "Templates predict data/vault.csv like the test set; `check` answers PASS or FAIL "
                                   "only, from a fixed budget. Gate of a final candidate: the CV gate, then "
                                   "`kgkit recheck`, then `vault check`.")
    vs = s.add_subparsers(dest="action", required=True)
    v = vs.add_parser("seal", help="seal a vault (a workspace with records needs --reset-comparisons)")
    v.add_argument("--frac", type=float, default=0.10, help="share of the rows (holdout+lb: of the holdout)")
    v.add_argument("--train", default="data/train.csv")
    v.add_argument("--target", help="default: the folds recipe, else competition.json")
    v.add_argument("--group", default=None, help="default: the folds recipe's group")
    v.add_argument("--time-col", help="the vault is the latest rows by this column")
    v.add_argument("--id-col", help="default: the folds recipe, else competition.json")
    v.add_argument("--seed", type=int, default=141)
    v.add_argument("--budget", type=int, default=20, help="how many checks it answers (default 20)")
    v.add_argument("--out", default="data/folds.csv", help="the split file to re-draw")
    v.add_argument("--reset-comparisons", action="store_true",
                   help="seal although records are logged: they are marked pre_vault (never a baseline, the best CV "
                        "or a final pick), as they scored rows the vault takes")
    v = vs.add_parser("size", help="before sealing with little data: how noisy a vault of each fraction would be, "
                                   "measured on two quick runs' OOF")
    v.add_argument("--exp", required=True, help="the stronger quick run (e.g. the template)")
    v.add_argument("--vs", required=True, help="the weaker one (e.g. --model linear)")
    v.add_argument("--fracs", default="0.1,0.15,0.2,0.25,0.3")
    v = vs.add_parser("check", help="spend one check: PASS or FAIL, never a score")
    v.add_argument("id", help="the candidate")
    v.add_argument("--against", help="where its gain starts (default: the oldest ancestor that predicted the vault)")
    vs.add_parser("status", help="the vault, the checks left and what passed")
    vs.add_parser("open", help="after the final picks: put the vault rows back so the picks retrain on all rows")
    s.set_defaults(fn=cmd_vault)

    s = sub.add_parser("eda", help="EDA report: each column's profile and red flags, then how the target depends "
                                   "on the features (shapes, spikes, category rates, the depth of the signal, "
                                   "interacting pairs, equations between columns, the original dataset)")
    s.add_argument("train")
    s.add_argument("--test")
    s.add_argument("--target", help="default: the workspace's")
    s.add_argument("--id-col", help="default: the workspace's")
    s.add_argument("--original", help="the dataset the rows were made from (synthetic data): clipping, value "
                                      "grids, copied rows, equations, whether its label rule transfers")
    s.add_argument("--target-kind", choices=["binary", "multiclass", "regression"],
                   help="default: two values binary, a number with more than 20 values regression, else multiclass")
    s.add_argument("--folds", help="FILE[:COL] of the frozen folds; the halves are the even and the odd folds "
                                   "(default: data/folds.csv when it exists, else random halves)")
    s.add_argument("--sample", type=int, default=100_000, help="rows the signal layer uses at most (default 100000; 0: all, for "
                                                               "effects too small to see on a sample)")
    s.add_argument("--quick", action="store_true", help="the column profile and red flags only")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_eda)

    s = sub.add_parser("adv", help="adversarial validation")
    s.add_argument("train")
    s.add_argument("test")
    s.add_argument("--drop", help="comma-separated columns to exclude (ids, target)")
    s.add_argument("--n-splits", type=int, default=5)
    s.add_argument("--save-p", help="write per-train-row p(test) to this csv")
    s.set_defaults(fn=cmd_adv)

    s = sub.add_parser("scan", help="ranked anomalies for data-detective: order, dupes, entities, missing, "
                                    "stability, slices",
                       description="Broad, cheap checks that flag what is surprising: the target following the row "
                                   "order or the id, duplicate and conflicting rows, train rows copied in test, hidden "
                                   "groups, missingness, relations that change across folds, and slices where the "
                                   "out-of-fold loss is high (found on half the folds, confirmed on the other half).")
    s.add_argument("which", help="order | dupes | entities | missing | stability | slices | all")
    s.add_argument("train")
    s.add_argument("--test")
    s.add_argument("--target", help="default: competition.json target")
    s.add_argument("--id-col", help="default: competition.json id_col")
    s.add_argument("--folds", help="FILE[:COL] fold ids (default data/folds.csv when it exists)")
    s.add_argument("--oof", help="out-of-fold predictions for `slices`: a ledger id, FILE:COL or a .npy")
    s.add_argument("--time-col", help="stability: compare time buckets of this column instead of folds")
    s.add_argument("--out", help="also write the report here (e.g. work/scan.md)")
    s.set_defaults(fn=cmd_scan)

    s = sub.add_parser("score", help="score predictions")
    s.add_argument("metric")
    s.add_argument("truth", help="FILE:COLUMN[,COLUMN...]")
    s.add_argument("pred", help="FILE:COLUMN[,COLUMN...] or .npy")
    s.set_defaults(fn=cmd_score)

    s = sub.add_parser("metrics", help="list metrics")
    s.set_defaults(fn=cmd_metrics)

    s = sub.add_parser("ledger", help="experiment ledger",
                       epilog="`kgkit ledger <action> --help` shows one action's arguments and options")
    _action_parsers(s, _LEDGER_ACTIONS, _LEDGER_OPTIONS)
    s.set_defaults(fn=cmd_ledger)

    s = sub.add_parser("audit", help="the experiment audit: edge checks, the dossier for validation-auditor, what "
                                     "each record still needs",
                       epilog="`kgkit audit <action> --help` shows one action's arguments and options")
    _action_parsers(s, _AUDIT_ACTIONS, _AUDIT_OPTIONS)
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("exp", help="one experiment's bookkeeping in one call: `exp finish <id> [decision [why]]`",
                       epilog="`kgkit exp finish --help` shows its arguments and options")
    _action_parsers(s, _EXP_ACTIONS, _EXP_OPTIONS)
    s.set_defaults(fn=cmd_exp)

    s = sub.add_parser("backlog", help="ranked idea backlog",
                       epilog="`kgkit backlog <action> --help` shows one action's arguments and options")
    _action_parsers(s, _BACKLOG_ACTIONS, _BACKLOG_OPTIONS)
    s.set_defaults(fn=cmd_backlog)

    s = sub.add_parser("challenge", help="data-detective's challenge of a costly or bold idea (GO / PROBE / DROP)",
                       epilog="`kgkit challenge <action> --help` shows one action's arguments and options")
    _action_parsers(s, _CHALLENGE_ACTIONS, _CHALLENGE_OPTIONS)
    s.set_defaults(fn=cmd_challenge)

    s = sub.add_parser("findings", help="the data-detective's questions and findings",
                       epilog="`kgkit findings <action> --help` shows one action's arguments and options")
    _action_parsers(s, _FINDINGS_ACTIONS, _FINDINGS_OPTIONS)
    s.set_defaults(fn=cmd_findings)

    s = sub.add_parser("features", help="automated feature search")
    s.add_argument("action", choices=["search"])
    s.add_argument("train")
    s.add_argument("--folds", required=True, help="FILE:COLUMN fold ids, same row order as train")
    s.add_argument("--target")
    s.add_argument("--truth", help="FILE:COLUMN target if not a column of train")
    s.add_argument("--test", help="test file (pooled for count / groupby statistics)")
    s.add_argument("--id-col")
    s.add_argument("--drop", help="comma-separated columns to ignore")
    s.add_argument("--cat", help="categorical columns (default: non-numeric)")
    s.add_argument("--num", help="numeric columns (default: numeric)")
    s.add_argument("--kinds", default="cnt,te,grp,num2")
    s.add_argument("--aggs", default="mean,std,nunique,diff_mean,rank")
    s.add_argument("--metric")
    s.add_argument("--batch", type=int, default=40)
    s.add_argument("--max-candidates", type=int, default=3000)
    s.add_argument("--max-batches", type=int)
    s.add_argument("--minutes", type=float, help="time budget")
    s.add_argument("--screen-folds", help="e.g. 0,1: screen on a subset of folds for speed")
    s.add_argument("--model", default="auto", choices=["auto", "lgbm", "xgb", "hgb"],
                   help="screening model (auto: lgbm, else sklearn HGB; with --device cuda: xgb when installed)")
    s.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="cuda: screen on the GPU (XGBoost, or LightGBM's GPU build when one works)")
    s.add_argument("--recheck-seed", type=int, help="re-check the kept set on folds re-drawn with this seed")
    s.add_argument("--group", help="group column for the recheck split")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="reports/featsearch.json")
    s.set_defaults(fn=cmd_features)

    s = sub.add_parser("discussions", help="competition forum, live via the Kaggle CLI or from Meta Kaggle")
    s.add_argument("action", choices=["sync", "top", "search", "solutions", "writeup", "read"])
    s.add_argument("query", nargs="?", help="search: regex on titles; read: topic id; writeup: leaderboard rank, "
                                            "or topic:<id>")
    s.add_argument("--competition", help="default: competition.json slug (any slug works, e.g. a past competition)")
    s.add_argument("--source", default="auto", choices=["auto", "live", "meta"],
                   help="live: Kaggle CLI 2.2.4+ (any competition); meta: Meta Kaggle export (finished competitions "
                        "only, has view counts and medals); auto: live, else Meta Kaggle")
    s.add_argument("--max-pages", type=int, default=50, help="live sync: pages of 20 topics, most voted first")
    s.add_argument("-n", type=int, default=20)
    s.add_argument("--sort", default="votes", choices=["votes", "recent", "replies", "views"])
    s.add_argument("--messages", action="store_true",
                   help="sync: also cache Meta Kaggle's ForumMessages.csv (~1.8 GB) for offline `read`")
    s.add_argument("--max-age", type=float, default=3, help="refresh cached files older than this many days")
    s.add_argument("--force", action="store_true", help="re-download the cached files")
    s.add_argument("--max-chars", type=int, default=None,
                   help="read: characters per message (default 4000); writeup: characters shown (default 30000)")
    s.add_argument("--save", action="store_true",
                   help="writeup: also keep it under .kaggle-gm/cache/writeups/<competition>/ (git-ignored)")
    s.set_defaults(fn=cmd_discussions)

    s = sub.add_parser("pages", help="competition pages (evaluation, rules, data description) as text")
    s.add_argument("--competition", help="default: competition.json slug")
    s.add_argument("name", nargs="?", help="page name, e.g. evaluation, rules, data-description (a unique prefix "
                                           "works); the same as --page")
    s.add_argument("--page", help="page name, e.g. evaluation, rules, data-description (a unique prefix works)")
    s.add_argument("--save", metavar="DIR", help="write every page to DIR/<name>.md")
    s.add_argument("--max-chars", type=int, default=20000)
    s.set_defaults(fn=cmd_pages)

    s = sub.add_parser("curves", help="a run's training curves: the diagnosis and one table (the digest), raw "
                                      "points, the figure",
                       description="The training curves a run wrote (kgkit.curves): its shape (still rising, plateau, "
                                   "peaked and declined), the train/val gap, health (NaN, divergence, a loss that "
                                   "never moves), whether the selection slice tracks the scored folds, and the run "
                                   "against its parent at the same fractions of their schedules, then one table by "
                                   "fraction of the schedule. --fold / --series / --stage print raw points instead.")
    s.add_argument("ref", nargs="?", help="ledger id or name, or a run's output folder (artifacts/<name>)")
    s.add_argument("--vs", metavar="ID", help="compare with this record instead of the parent")
    s.add_argument("--fold", type=int, help="raw points of this fold")
    s.add_argument("--series", help="raw points of this series only (val/loss, train/loss, select/auc, opt/lr, ...)")
    s.add_argument("--stage", help="raw points of this stage (a multi-stage pipeline)")
    s.add_argument("--json", action="store_true", help="the diagnosis as JSON")
    s.add_argument("--plot", nargs="?", const="", metavar="DIR",
                   help="draw curves.png (needs matplotlib): into DIR, default the record's curves folder; with "
                        "--showcase, learning_curves.png into DIR (default reports/figures)")
    s.add_argument("--showcase", metavar="IDS",
                   help="the journey figure: the records' median curves on one axis, first baseline to final model "
                        "(comma list or a range 3..42), with its alt text")
    s.set_defaults(fn=cmd_curves)

    s = sub.add_parser("recheck", help="does the baseline's gain survive a re-drawn fold split?")
    s.add_argument("--seed", type=int, default=7, help="seed for the re-drawn split")
    s.add_argument("--run", action="append", default=[],
                   help="shell command training one pipeline (old first, current last); runs with KG_FOLDS_FILE set")
    s.add_argument("--existing", nargs=2, metavar=("OLD", "NEW"), help="use already-run recheck records instead of --run")
    s.add_argument("--chain", metavar="ID", help="recheck every kept step of the lineage behind ID: each re-run from "
                                                 "the command its record kept, and which steps held, shrank or were "
                                                 "lost (without --execute: the plan)")
    s.add_argument("--execute", action="store_true", help="--chain: run the commands (each trains a pipeline)")
    s.add_argument("--exp", nargs=2, metavar=("OLD", "NEW"), help="the same pipelines' records on the frozen split")
    s.add_argument("--truth", help="FILE:COLUMN: add a paired OOF bootstrap")
    s.add_argument("--metric")
    s.add_argument("--boot", type=int, default=300)
    s.add_argument("--strategy", help="override the recorded fold strategy (e.g. a seeded one)")
    s.add_argument("--target")
    s.add_argument("--group")
    s.add_argument("--n-splits", type=int)
    s.add_argument("--train")
    s.add_argument("--id-col")
    s.set_defaults(fn=cmd_recheck)

    s = sub.add_parser("bench", help="time commands while sampling the GPUs: idle, under-used or busy, and the "
                                     "speed-up of each run against the first (kept in reports/bench.jsonl)")
    s.add_argument("--run", action="append", default=[],
                   help="shell command to time (repeat to compare); a reduced setting that runs in minutes")
    s.add_argument("--name", help="record name (default: the command itself, so running it again after a change "
                                  "prints the speed-up)")
    s.add_argument("--sample-s", type=float, default=0.5, help="seconds between nvidia-smi samples")
    s.add_argument("--no-record", action="store_true", help="do not append to reports/bench.jsonl")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("speedcheck", help="slow patterns in training or inference scripts (fp32 training, data "
                                          "loading in the main process, row loops, ...) and the compute defaults "
                                          "of their domain")
    s.add_argument("files", nargs="+")
    s.set_defaults(fn=cmd_speedcheck)

    s = sub.add_parser("kernels", help="study and reproduce public notebooks")
    s.add_argument("action", choices=["top", "lineage", "versions", "pull", "review", "inputs"])
    s.add_argument("ref", nargs="?", help="owner/slug or its Kaggle URL (versions, pull, review)")
    s.add_argument("--competition", help="default: competition.json slug")
    s.add_argument("-n", type=int, default=None, help="top: notebooks listed (default 20); lineage: default 10")
    s.add_argument("--sort-by", default="voteCount",
                   help="voteCount | scoreDescending (best public score on record first) | dateRun | hotness")
    s.add_argument("--dest", default="ref")
    s.add_argument("--check-access", action="store_true", help="check attached datasets are accessible")
    s.add_argument("--no-score", action="store_true", help="skip the public-score lookup (Kaggle search API)")
    s.add_argument("--version", type=int, help="pull: this version instead of the latest (Kaggle's web API)")
    s.add_argument("--best", action="store_true",
                   help="pull: the version with the best public score (Kaggle's web API)")
    s.add_argument("--download", action="store_true",
                   help="inputs: download the missing inputs into data/ext/ (needs --max-gb; ask the user first)")
    s.add_argument("--max-gb", type=float, help="inputs --download: the most to download, in GB")
    s.add_argument("--yes", action="store_true", help="inputs --download: no y/N prompt in a terminal")
    s.set_defaults(fn=cmd_kernels)

    s = sub.add_parser("blend", help="blend ledger experiments")
    s.add_argument("--exp", nargs="+", required=True, help="experiment ids")
    s.add_argument("--truth", required=True, help="FILE:COLUMN with the training target, same row order as OOFs")
    s.add_argument("--metric")
    s.add_argument("--method", choices=["hill", "weights", "rank", "stack", "residual"], default="hill")
    s.add_argument("--levels", type=int, default=1, help="stack: number of meta-model layers before the final blend")
    s.add_argument("--base", help="residual: the experiment whose errors stage 2 learns (default: best single)")
    s.add_argument("--prune", type=int, help="keep at most N models, dropping near-duplicates (corr > threshold)")
    s.add_argument("--corr-threshold", type=float, default=0.995)
    s.add_argument("--allow-negative", action="store_true")
    s.add_argument("--folds", help="FILE:COLUMN of fold ids for an honest nested blend score")
    s.add_argument("--name", default="blend")
    s.add_argument("--sample", help="sample_submission.csv to fill with the blended test prediction")
    s.add_argument("--pred-cols", help="comma-separated prediction columns (default: all but the first)")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_blend)

    s = sub.add_parser("validate", help="validate a submission file")
    s.add_argument("sub")
    s.add_argument("sample")
    s.add_argument("--id-col")
    s.add_argument("--prob-cols")
    s.add_argument("--metric", help="kgkit metric name (default: from competition.json)")
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("vendor", help="copy this kgkit into DEST/kgkit (a snapshot of this version: vendor again "
                       "to update it)")
    s.add_argument("dest")
    s.set_defaults(fn=cmd_vendor)

    sub.add_parser("python", add_help=False,  # main() runs it before parsing: every argument is Python's
                   help="run Python with kgkit importable, in the active environment: `kgkit python -c ...`, "
                        "`kgkit python - <<'EOF'`, `kgkit python src/eda/check.py` (plain python cannot import kgkit)")

    s = sub.add_parser("datasets", help="download a Kaggle dataset (per-file fallback when the archive 404s)")
    s.add_argument("action", choices=["pull"])
    s.add_argument("dataset", help="owner/slug")
    s.add_argument("dest", help="folder, e.g. data/ext/<slug>")
    s.add_argument("--files", help="only files whose dataset path matches this glob (implies per-file)")
    s.add_argument("--per-file", action="store_true", help="skip the whole-dataset archive")
    s.add_argument("--force", action="store_true", help="download again even if present")
    s.add_argument("--no-unzip", action="store_true")
    s.set_defaults(fn=cmd_datasets)

    s = sub.add_parser("whoami", help="your Kaggle username (never the key or token)")
    s.set_defaults(fn=cmd_whoami)

    s = sub.add_parser("grind", help="a /kg-grind loop's budget, progress and runs, kept in .kaggle-gm/grind.json so "
                                     "a compacted or new session continues it (#125)")
    s.add_argument("action", choices=["start", "status", "next", "note", "yield", "stop"],
                   help="next: what one iteration needs, in a few lines (budget, grants, runs in flight, baselines, "
                        "backlog top, warnings not given to this session yet); yield: this session stops driving the "
                        "grind and leaves it in progress (a resume needs no --takeover)")
    s.add_argument("--session", default="", help="the Claude Code session that drives it (${CLAUDE_SESSION_ID})")
    s.add_argument("--budget", help="start: 4h, 90m, 10 (experiments) or 4h,10")
    s.add_argument("--focus", default="")
    s.add_argument("--resume", action="store_true", help="start: continue the grind in progress from this session")
    s.add_argument("--takeover", action="store_true", help="start --resume: even if another session drove it lately")
    s.add_argument("--json", action="store_true", help="status: the grind as JSON (null when none), for a script "
                                                       "that runs one iteration per `claude -p`")
    s.add_argument("--gpu-hours", type=float, help="start: remote GPU/TPU hours the user allowed this grind (default 0: "
                                                   "a push asks); on --resume, changes it")
    s.add_argument("--submit", choices=["yes", "no"], help="start: whether the user allowed autonomous submissions "
                                                           "(default no: a submit asks)")
    s.add_argument("--unaudited", choices=["yes", "no"], help="start: whether the user allowed `exp finish --unaudited` "
                                                              "in this grind (default no)")
    s.add_argument("--started", metavar="NAME", help="note: the run's name (its ledger / artifacts name)")
    s.add_argument("--cmd", default="", help="note --started: the command that runs it")
    s.add_argument("--kaggle", action="store_true", help="status, next: ask Kaggle for the runs it still has in "
                                                          "flight")
    s.add_argument("--reason", default="", help="stop: why it ended")
    s.set_defaults(fn=cmd_grind)

    s = sub.add_parser("screen", help="screens: a frozen subset (rows or units, whole groups, the latest window, some "
                                      "folds) that cheap runs of any pipeline share, so they compare with a control "
                                      "at the same fidelity (KG_SCREEN)")
    s.add_argument("action", choices=["new", "list", "show", "control"])
    s.add_argument("args", nargs="*", help="new/show: the screen's name; control: <baseline id> <screen>")
    s.add_argument("--frac", type=float, default=1.0, help="new: the share of rows or units it keeps (default 1: all, "
                                                           "for a screen of some folds only)")
    s.add_argument("--folds", type=int, nargs="+", help="new: the folds a screened run trains and predicts")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--group", help="new: column whose groups are kept whole (default: the group `kgkit folds` used)")
    s.add_argument("--time-col", help="new: keep the latest window by this column (time series)")
    s.add_argument("--no-stratify", action="store_true", help="new: draw rows at random, not a share of each class")
    s.add_argument("--stratify", metavar="COL", help="new: a share of each value of COL (e.g. --stratify opponent: "
                                                     "fewer games of every opponent)")
    s.add_argument("--ids", help="new: FILE:COL of the units to draw from (tomograms, studies, problems...), other "
                                 "columns of FILE for --group/--time-col (default: data/train.csv and its id column)")
    s.set_defaults(fn=cmd_screen)

    s = sub.add_parser("sweep", help="many variants of one pipeline by successive halving: each rung runs the "
                                     "survivors on a screen (cheapest first), compares them with that rung's control "
                                     "and promotes the best 1/eta; the full run is compared with the baseline as the "
                                     "best of every variant tried")
    s.add_argument("action", choices=["new", "run", "status", "decide", "fidelity"])
    s.add_argument("name", nargs="?")
    s.add_argument("--base", help="new: the baseline the variants branch from (default: the accepted one)")
    s.add_argument("--check", type=int, default=0, metavar="N",
                   help="new: at each rung, promote N pruned variants at random too, so `sweep fidelity` measures the "
                        "screen on variants its pruning did not choose (N extra runs per rung)")
    s.add_argument("--cmd", help="new: the command of one run, any pipeline's; kgkit fills in {args} (the "
                                 "variant's), {rung_args} (the rung's settings as --key value), {base}, {sweep}, "
                                 "{variant}, {rung}")
    s.add_argument("--base-args", default="", help="new: the arguments that give the baseline's own run (for the "
                                                   "controls; default none)")
    s.add_argument("--variant", action="append", default=[], metavar="NAME=ARGS")
    s.add_argument("--grid", action="append", default=[], metavar="--FLAG=V1,V2",
                   help="new: one axis of a grid; several --grid make their product")
    s.add_argument("--rung", action="append", default=[], metavar="screen=NAME,KEY=VALUE",
                   help="new: a rung before the full run, cheapest first (a screen of `kgkit screen new`, cheaper "
                        "settings, or both)")
    s.add_argument("--eta", type=int, default=3, help="new: each rung promotes the best 1/eta (default 3)")
    s.add_argument("--parallel", type=int, default=1, help="run: runs at a time (default 1)")
    s.add_argument("--one", action="store_true", help="run: one rung, then stop")
    s.add_argument("--dry-run", action="store_true", help="run: print the next rung's commands, run nothing")
    s.add_argument("--new-control", action="store_true",
                   help="run: run the controls again, not those on file (the pipeline's code changed)")
    s.set_defaults(fn=cmd_sweep)

    s = sub.add_parser("permissions", help="allow rules for kgkit's local bookkeeping and read-only calls, so they "
                                           "stop asking after the user's next message and in subagents (#123)")
    s.add_argument("--write", action="store_true",
                   help="merge them into the workspace's .claude/settings.local.json (personal, git-ignored); "
                        "ask the user first")
    s.set_defaults(fn=cmd_permissions)

    s = sub.add_parser("update-check", help="is a newer kaggle-grandmaster released, and the `claude plugin update` "
                                            "command that installs it (/kg-update; then /reload-plugins)")
    s.set_defaults(fn=cmd_update_check)

    g = sub.add_parser("gpu", help="train on Kaggle GPUs/TPUs: quota, remote kernels, accelerator-hour accounting")
    gs = g.add_subparsers(dest="gpu_cmd", required=True)
    s = gs.add_parser("quota", help="weekly GPU/TPU quota and reset countdown: live, or the cached value with its age "
                                    "when the API call fails twice")
    s.add_argument("--cached", action="store_true", help="do not call the API; use the cached value (shows its age)")
    s.add_argument("--all", action="store_true",
                   help="every account registered in the Kaggle pane (~/.kaggle/kg_accounts.json): GPU/TPU hours "
                        "left on each and the total")
    s = gs.add_parser("plan", help="GPU-hour budget until the deadline")
    s.add_argument("--cached", action="store_true")
    s.add_argument("--deadline", help="YYYY-MM-DD (default: competition.json)")
    s = gs.add_parser("build", help="write a remote training kernel for a local training command")
    s.add_argument("--name", required=True, help="experiment name (artifacts/<name>/ fold files)")
    s.add_argument("--cmd", required=True,
                   help='training command run from the project root; "{fold}" = one fold per process/GPU')
    s.add_argument("--hours", type=float, required=True,
                   help="session cap (~1.3x the estimate, <= 12; TPU <= 9): a hard stop, Kaggle kills the session at "
                        "it (the runner stops its jobs a few minutes before, checkpoints saved)")
    s.add_argument("--folds", type=int, nargs="+", help="folds to run (default: all in data/folds.csv)")
    s.add_argument("--accelerator", default="NvidiaTeslaT4",
                   help="NvidiaTeslaT4 (2x T4) | NvidiaTeslaP100 | TpuV5E8 (TPU quota, one process per chip) | "
                        "TpuV6E8 | none")
    s.add_argument("--user", help="Kaggle username (default: KAGGLE_USERNAME / kaggle.json / `kaggle config view`)")
    s.add_argument("--dataset", nargs="*", default=[],
                   help="owner/slug datasets, linked as --input-layout says; owner/slug=data/<folder> puts one "
                        "in that folder (as `datasets pull` did locally)")
    s.add_argument("--kernel", nargs="*", default=[],
                   help="owner/slug kernel outputs, linked as --input-layout says (or owner/slug=data/<folder>)")
    s.add_argument("--input-layout", choices=["flat", "nested"], default="flat",
                   help="where datasets and kernel outputs go: flat = into data/ beside the competition data "
                        "(a name two inputs share is linked from the first only); nested = each in its own "
                        "folder, data/ext/<slug>/ and data/ext/kout-<slug>/ for kernel outputs")
    s.add_argument("--model", nargs="*", default=[], help="Kaggle model sources")
    s.add_argument("--resume-from", nargs="*", default=[], help="previous training kernel(s) to resume from")
    s.add_argument("--include", nargs="*", default=["src"], help="code paths bundled into the kernel")
    s.add_argument("--split-from", metavar="OWNER/SLUG",
                   help="a dataset holding a copy of data/folds.csv, for a split too big to pack into the kernel "
                        "(default: packed into it); the run links it from there, checked against yours")
    s.add_argument("--no-internet", action="store_true")
    s.add_argument("--pip", nargs="*", default=[], help="extra packages to pip install in the session")
    s.add_argument("--wheels", nargs="*", default=[], help="datasets holding wheels for offline pip installs")
    s.add_argument("--assemble-cmd", help='default: --cmd with "--folds {fold}" replaced by "--assemble"')
    s.add_argument("--extra-job", nargs=2, action="append", metavar=("NAME", "CMD"),
                   help="another job in the same session (e.g. a second 1-fold screen for the other T4)")
    s.add_argument("--post-cmd", nargs="*", default=[], help="commands run after assembly (e.g. pseudo-labels)")
    s.add_argument("--prune-against", help="'best', a ledger id/name, or artifacts/<name>: stop losing runs early")
    s.add_argument("--prune-margin", type=float, help="default: the baseline's CV fold std")
    s.add_argument("--prune-min-frac", type=float, default=0.3)
    s.add_argument("--slug", help="kernel slug (default: <name>-train)")
    s.add_argument("--public", action="store_true")
    s = gs.add_parser("push", help="check quota, inputs and session slots, then push a kernel folder")
    s.add_argument("dir", help="a `gpu build` folder, or any kernel folder with kernel-metadata.json (needs --hours)")
    s.add_argument("--hours", type=float,
                   help="session cap (-t), a hard stop: Kaggle kills the run at it wherever the script is, keeping "
                        "only the files already written - leave ~1.3-1.5x the measured runtime; required for folders "
                        "not made by `gpu build`")
    s.add_argument("--force", action="store_true",
                   help="push even if the cap exceeds the plannable quota, an input kernel is still running, "
                        "the session slots look full, or the machine shape is not one Kaggle is known to accept")
    s.add_argument("--no-source-check", action="store_true", help="skip the check that input kernels have finished")
    s.add_argument("--no-session-check", action="store_true", help="skip the busy-session preflight")
    s.add_argument("--backlog", type=int, metavar="N",
                   help="the backlog idea this run tests: says so first when the idea still owes its challenge")
    s.add_argument("--account", help="push as this account registered in the Kaggle pane (alias or username), not the "
                                     "active one: the kernel becomes its (<user>/<slug>), its quota, sessions and "
                                     "competition entry are checked, and its token is used; the active account stays. "
                                     "auto: the account whose plannable hours fit the cap best (the default for a "
                                     "`gpu build` folder; any other folder defaults to the active account)")
    s.add_argument("--backend", choices=["kaggle", "local"], default="kaggle",
                   help="local: run the `gpu build` folder on this machine's GPU(s) as a background process (no "
                        "quota; kernel id local/<slug>; --hours up to 168, default the build's cap)")
    s = gs.add_parser("status", help="status of active remote runs")
    s.add_argument("kernel", nargs="*")
    s = gs.add_parser("wait", help="poll a kernel until it finishes")
    s.add_argument("kernel")
    s.add_argument("--interval", type=float, default=90)
    s.add_argument("--max-hours", type=float, default=None, help="default 13 (a local run: its cap + 1)")
    s.add_argument("--collect", action="store_true",
                   help="collect the outputs when it completes (exit 0), or what it saved when its cap, a cancel or an "
                        "error stopped it first (exit 3)")
    s = gs.add_parser("collect", help="bring a finished kernel's outputs back and account its GPU hours: a `gpu "
                                      "build` kernel's results go into the ledger, any other kernel's files into "
                                      "data/ext/kout-<slug>/")
    s.add_argument("kernel")
    s.add_argument("--from-dir", help="use an already-downloaded output folder")
    s.add_argument("--weights", action="store_true", help="also download model weights (*.pt etc.)")
    s = gs.add_parser("release", help="drop the quota reservation of a run that finished or never started")
    s.add_argument("kernel")
    s = gs.add_parser("repush", help="delete a kernel stuck in the queue on Kaggle and push its folder again "
                                     "(irreversible: without --yes it only says what it would do)")
    s.add_argument("kernel")
    s.add_argument("dir", nargs="?", help="the kernel folder (default: the one `gpu push` recorded)")
    s.add_argument("--yes", action="store_true", help="delete it: ask the user first, every version and output goes")
    s = gs.add_parser("cancel", help="how to stop a running or queued kernel (prints the steps; deletes nothing); "
                                     "a local run (local/<slug>) is stopped")
    s.add_argument("kernel")
    s = gs.add_parser("log", help="remote GPU runs and their cost")
    s.add_argument("-n", type=int, default=20)
    g.set_defaults(fn=cmd_gpu)
    return p


_GLUED = {"sweep": ("--grid", "--cmd", "--base-args", "--variant")}


def _glue(argv: list[str]) -> list[str]:
    """`kgkit sweep new --grid --lr=1e-3,3e-4`: an option whose value starts with '-' is passed as --grid=VALUE, which
    argparse reads as a value (separate, it would take it for an option of its own)."""
    opts = _GLUED.get(argv[0] if argv else "")
    if not opts:
        return argv
    out, i = [], 0
    while i < len(argv):
        if argv[i] in opts and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main(argv=None):
    # Line-buffered: piped stdout is otherwise written at exit, after a SystemExit message on stderr that points
    # to the output "above".
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["python"]:  # its arguments are the interpreter's, -c and -m included: argparse never sees them
        from .pyrun import run

        raise SystemExit(run(argv[1:]))
    args = build_parser().parse_args(_glue(argv))
    try:
        args.fn(args)
    except KeyError as e:
        from . import metrics as M

        if isinstance(e, M.UnknownMetric):  # any command given a wrong metric name: the hint, no traceback
            raise SystemExit(e.args[0])
        raise


if __name__ == "__main__":
    main()
