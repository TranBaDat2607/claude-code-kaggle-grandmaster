# Kaggle competition: {{SLUG}}

Workspace managed by the **kaggle-grandmaster** plugin. `kgkit status` says where things stand.

## Facts (`.kaggle-gm/competition.json` is the source of truth)

- Metric: **{{METRIC}}** ({{DIRECTION}} is better), implemented and unit-tested in `src/metric.py`.
- Task: {{TASK}} — target: `{{TARGET}}`
- Code competition: {{CODE_COMP}}
- Final deadline: {{DEADLINE}} (confirm on the competition page; deadlines are 23:59 UTC)

## Layout

`data/` competition files (never edited, never committed) · `src/` the pipeline · `studies/<name>/` an analysis a
decision rests on, with a README · `notebooks/` exploration only · `kernels/` Kaggle notebooks you write ·
`third_party/` code that is not yours · `work/` scratch, probes and every log (ignored) · `artifacts/<exp_id>/` OOF,
test predictions, models (ignored) · `subs/` submissions named after the experiment (ignored) · `reports/` markdown
reports and `journal.md` · `.kaggle-gm/` facts, ledger, backlog (committed).

## Rules

1. **Folds are frozen** in `data/folds.csv`: every model uses them, so OOFs blend. Change them only with a written
   reason in the ledger, then re-run the models that matter.
2. **Every run is logged** (`kgkit.experiment.Ledger().log(...)`, or a template with `--parent <baseline>`): CV, fold
   scores, params, OOF and test predictions.
3. **One change per experiment, decided against the accepted baseline** (`kgkit ledger baseline`), not the highest
   CV, on the same folds and seeds, judged by the paired noise, not the fold std. Record it in one call:
   `kgkit exp finish <new> keep|discard|inconclusive "<why>" --backlog <n>`. Each model line (`--track`) has its own
   baseline; blends are the `ensemble` line. Ideas live in `kgkit backlog`; `/kg-experiment` has the details.
4. **Trust CV, verify with LB**: `kgkit ledger lb <id> <score>` for every public score.
5. **No leakage**: target statistics out-of-fold; scalers, encoders and feature selection fit inside the fold; no
   future information in time-series features.
6. **Validate every submission**: `kgkit validate subs/<file>.csv data/sample_submission.csv`. A wrapper script
   lets `kaggle competitions submit` print Kaggle's reply (no `-q`, no redirect).
7. **Commit at natural points.** Never delete `refs/kg/*`: each record's code snapshot.
8. **Competition data never goes into git**, nor copies, subsets or outputs that print it; labels or predictions
   keyed by its IDs are a decision to make on purpose. `kgkit audit-repo` checks before the repo goes public.
9. **Keep the repo readable: it goes public when the competition ends.** A variant is a flag of its script, never a
   copy (`train_v2.py`); probes and logs go in `work/`. Name each phase (`kgkit ledger phase "<name>"`) and decide
   every record (`kgkit ledger decide 12..20 discard "<why>"`): `/kg-showcase` tells the journey from them.

Commands (`/kaggle-grandmaster:<name>`): `kg-status`, `kg-experiment`, `kg-grind`, `kg-gpu`, `kg-ensemble`,
`kg-submit`, `kg-final`, `kg-postmortem`, `kg-showcase`.

## Current state

Rewrite this section in place; never append to it. Keep it under ~20 lines: this file loads into every session and
most subagents. Only what the tools can't tell you goes here: the baseline, CV, LB and decisions come from
`kgkit status` and the ledger. The dated narrative (what was tried, day by day) goes in `reports/journal.md`,
which loads only when opened; results go in `kgkit exp finish` (the decision and the backlog result).

- Plan: (the next experiments, in order)
- Closed directions: (one line each, with the reason and the ledger id)
- Planned finals: (and why)
- Standing gotchas: (tool bugs, environment quirks, things that waste a day if forgotten)
