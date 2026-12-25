---
name: kg-experiment
description: "Runs one disciplined experiment against the accepted baseline and records keep or discard. Use when testing an idea, or when deciding and recording a finished experiment."
argument-hint: <hypothesis or change to test>
allowed-tools:
  - Read
  - Glob
  - Grep
  - Agent
  - 'Bash(kgkit audit check *)'
  - 'Bash(kgkit audit dossier *)'
  - 'Bash(kgkit audit status *)'
  - 'Bash(kgkit backlog *)'
  - 'Bash(kgkit challenge dossier *)'
  - 'Bash(kgkit challenge status *)'
  - 'Bash(kgkit challenge tier *)'
  - 'Bash(kgkit curves *)'
  - 'Bash(kgkit exp *)'
  - 'Bash(kgkit ledger *)'
  - 'Bash(kgkit status *)'
  - 'Bash(kgkit pin *)'
  - 'Bash(kgkit note *)'
  - 'Bash(kgkit context *)'
---

# /kg-experiment

Run kgkit with the Bash tool as `kgkit <command>`: the plugin puts it on PATH, also on Windows (Git Bash),
and this command pre-approves the kgkit calls it makes. Submitting, pushing or publishing still asks.

Hypothesis: `$ARGUMENTS`

Workspace state when this command loaded (`kgkit status --offline`):

!`kgkit status --offline -n 10 || true`

Follow the experiment protocol (`grandmaster-playbook` §2). Besides the training run, which prints its own paired
verdict, the bookkeeping is two kgkit calls: mark the idea running, then `kgkit exp finish`.

1. The state above names the **accepted baseline** (last KEEP, not the highest CV) and its CV ± std; run
   `kgkit status` only if it is missing or out of date. If nothing is accepted yet, make one first
   (`kgkit exp finish <id> baseline "<why>"`). If the idea is in the backlog, mark it
   `kgkit backlog set <n> --status running --first-experiment "<command you will run>"`; otherwise add it (same
   options, `--kind` included). Keep its number `<n>` for step 7, and read `kgkit context <n>`: the runs on it, its findings and
   what was closed nearby (do not repeat a closed run without new evidence).
   **Challenge**: when that call prints `challenge: idea #<n> is tier 1|2` (GPU hours, a big claim, a long build),
   challenge it before building anything: `kgkit challenge dossier <n> --out work/challenge/<n>.md`, then the
   `data-detective` agent on that file ("Challenge the idea in work/challenge/<n>.md and end your report with the
   four lines it gives"); its verdict is recorded on the idea when it ends. **GO**: go on. **PROBE**: run the cheap
   test its KILL line names first (a screen, one fold, a data check) and stop with a discard if KILL's result
   shows. **DROP**: stop; the idea is closed with the evidence; tell the user. A run the user asked for by name
   still gets the challenge: it is cheaper than the run.
2. Restate the hypothesis, the *single* change, the baseline id, and the success criterion:
   paired gain ≥ ~2 standard errors of the per-fold differences (or of the OOF bootstrap) with most
   folds improving. Not "Δ > fold std": the fold std measures fold difficulty, which cancels in a
   paired comparison. For a run of hours, also state its stop rule up front: pruned against the baseline's curve
   (`gpu build --prune-against`, or `kgkit.budget` in a loop of your own), so cutting it short is decided in advance
   like the verdict.
3. Implement behind a flag/config in the existing script, never in a copy of it (`train_v2.py`): the record keeps
   the command it ran, so the flag says what changed. A quick probe that is not the experiment goes in `work/`. Smoke test, then full run on frozen folds
   with the baseline's seed(s). When the change touches the input pipeline, the resolution / `max_len` or the
   model size, run the script's `--bench` (or `kgkit bench --run "<cmd>"`) after the smoke test, so the
   cost in GPU time is known before the run. A pure speed change (AMP, compile, caching) is an experiment too:
   keep it on its speed-up with the score unchanged (skill `compute-efficiency`). For long runs (> ~10 min) run in the background and keep working on
   analysis meanwhile; or delegate the whole run to the `experiment-runner` agent.
4. Log to the ledger with OOF/test preds and `parent=<baseline id>` (notes: hypothesis); the templates take
   `--parent <baseline id>`, and `--change "<the one change>" --change-kind <kind>` (features, preprocessing, data,
   postproc, inference, model, training, hparams, seed, speed, blend): the kind decides how closely it is audited, and
   `exp finish` refuses a keep without one (`--change-kind` there too, else the idea's `--kind`). When they log, they print the paired comparison with it (per-fold deltas, folds
   improved, the paired SE, a row-level test on the target) and end with the `kgkit exp finish` call that records
   it: no separate comparison call. A script of your own does the same with
   `kgkit.experiment.report_comparison(rec, truth="data/train.csv:<target>")` after `Ledger().log`, and follows the
   [training contract](training-contract.md): frozen folds, `--folds`/`--assemble`, a unit table for a metric that
   is not one array of row predictions (segmentation, detection, 3D, problem sets, matches), `KG_SCREEN`. Many values
   of one lever are one sweep (`/kg-grind --sweep`), not one experiment each. Nothing about
   the model (stopping round, epoch, checkpoint) may be chosen on the fold it predicts: the templates early-stop on
   an inner slice / keep the last epoch and log `oof_selection`. When the comparison says the baseline was selected
   otherwise, re-run the baseline before deciding a small gain. In a `holdout+lb` workspace log the run with its
   holdout predictions, `kgkit ledger add <new> auto --pred <FILE>:<cols>`: the score is recomputed and compared,
   paired, with the accepted baseline right away (no folds). A run of another model line (a CNN beside the GBDT, a
   new backbone) takes `--track <name>`: the line's first run becomes its baseline (`kgkit exp finish <id>
   baseline --track cnn`), and its later runs are compared with that, not with the main line's. A run is compared
   with its nearest kept ancestor (`--parent`), else its line's baseline.
5. **Audit** a run that could be kept. Its output ends with an `audit:` line from the edge checks (else
   `kgkit audit check <new>`): tier 0 needs nothing; tier 1 (an edge audit) or 2 (a full audit) needs
   `kgkit audit dossier <new> --out work/audit/<new>.md`, then the `validation-auditor` agent on that file ("Audit
   the dossier work/audit/<new>.md and end your report with the two lines it gives"). Its verdict is recorded when
   it ends. CLEAN: decide. SUSPICIOUS: keep only with the reason in the note. LEAKING: discard (`exp finish` refuses
   anything else, for this run and every run built on it). `exp finish` refuses keep while the audit is missing;
   `--unaudited "<why>"` records it without, only when the user accepts that (/kg-final asks again). A run delegated
   to `experiment-runner` comes back audited: it runs the auditor itself.
6. Decide with numbers, from the verdict the run printed: KEEP / DISCARD / INCONCLUSIVE. INCONCLUSIVE → second
   seed, logged with the same `--variant` so its spread counts as seed noise (or keep only if it adds no
   complexity/runtime). BLOCKED (a stack or a member with bias flags): fix the flagged member; `--accept-bias
   "<why>"` keeps it only when the user accepts that. A stack or a `--member` run also gets a `member/final:` line:
   where the `Resolution:` line says small gains count, it keeps by P(gain>0) against a bar measured for this
   competition. Decide members and finals on that line, directions on the 2-SE one. A `best of N` line means
   the run was one of N tries against that baseline (a sweep, or ideas tried in turn): KEEP then needs more than
   2 SE, because the luckiest of N noise runs gets that far; `exp finish` counts the tries as they are when it
   records. Never lower `--tries` to pass a run. `seed noise not included` under the verdict: `kgkit ledger
   seed-noise` prints the one re-run of the baseline that measures it for every later comparison. The comparison needs other
   options (`--groups data/train.csv:<group>` when rows are clustered and `eval_groups` is unset, `--rope <gain>`
   for changes too small to matter)? Give them to `exp finish`: it then compares afresh. With no verdict printed
   (an older script), `kgkit exp finish <new>` alone compares and records nothing.
7. Record it, in one call: `kgkit exp finish <new> keep|discard|inconclusive "<gain, folds k/K>" --backlog <n>`.
   It records the decision with the baseline it was compared against (KEEP makes it the new baseline: the accepted
   decision made last is the baseline; `exp finish <id> baseline` restores any record) and closes the backlog idea
   with the result (`inconclusive` keeps it running for the second seed). Deciding against the verdict is allowed
   with the reason in the note. A model wanted for its diversity is not judged on its own CV: blend it
   (`kgkit blend`), which compares the new blend, paired, with the best accepted blend. The learning goes in the decision's "why" and the idea's result, not in CLAUDE.md, which
   loads into every session. Pin a line (`kgkit pin add|rm`) only when this decision changes the plan, closes a
   direction or adds a standing gotcha; what no record holds goes in `kgkit note "<line>"`. Commit code. A
   sweep of runs is decided at once: `kgkit ledger decide 12..20 discard "<why>"`.
8. Suggest the next experiment based on what was learned, the run's training curves included: the verdict's
   `curves:` line, and `kgkit curves <new>` for the digest and the idea it suggests (still rising: a longer
   schedule; peaked then declined: regularize; a plateau: the gain is elsewhere; a health flag: fix it first). Queue
   that idea with the `kgkit backlog add` line it prints when you agree. When it changes direction (a new model family, new data,
   ensembling, the final week), name the new phase first: `kgkit ledger phase "<name>" --lesson "<what the old one
   taught, one sentence>"`; the old phase becomes a card (`kgkit ledger card`).
