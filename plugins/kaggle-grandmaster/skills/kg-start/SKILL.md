---
name: kg-start
description: "Bootstraps a new Kaggle competition workspace up to a first validated submission file. Use when starting a competition from scratch."
argument-hint: <competition-slug> [workspace-dir]
allowed-tools:
  - Read
  - Glob
  - Grep
  - Agent
  - 'Bash(kgkit init *)'
  - 'Bash(kgkit eda *)'
  - 'Bash(kgkit adv *)'
  - 'Bash(kgkit scan *)'
  - 'Bash(kgkit findings *)'
  - 'Bash(kgkit datasets *)'
  - 'Bash(kgkit audit check *)'
  - 'Bash(kgkit audit dossier *)'
  - 'Bash(kgkit audit status *)'
  - 'Bash(kgkit folds *)'
  - 'Bash(kgkit audit-repo *)'
  - 'Bash(kgkit backlog *)'
  - 'Bash(kgkit ledger *)'
  - 'Bash(kgkit validate *)'
  - 'Bash(kgkit status *)'
  - 'Bash(kaggle competitions files *)'
  - 'PowerShell(kaggle competitions files *)'
  - 'Bash(kaggle competitions download *)'
  - 'PowerShell(kaggle competitions download *)'
---

# /kg-start — bootstrap a competition

Run kgkit with the Bash tool as `kgkit <command>`: the plugin puts it on PATH, also on Windows (Git Bash),
and this command pre-approves the kgkit calls it makes. Older text that says `python -m kgkit` means the same
command. Submitting, pushing or publishing still asks.

Arguments: `$ARGUMENTS` (competition slug, optional workspace directory; default: current directory).

kgkit runs with the first real Python on PATH (`python`, then `python3`); `KGKIT_PYTHON=<path>` picks another.

Follow the `grandmaster-playbook` and `competition-recon` skills. Steps:

1. **Preflight**: `kaggle --version` (offer `pip install kaggle` if missing). Check auth by running
   `kaggle competitions files <slug>`; on 401/403 tell the user to create an API token and/or
   accept the competition rules on the website — do not proceed with downloads until fixed. Never
   print credentials.
2. **Workspace**: create/enter the directory; `git init` if not a repo. Run `kgkit permissions`. If rules are missing, offer to add them once (`kgkit permissions --write`: local bookkeeping and read-only kgkit calls only, into the git-ignored `.claude/settings.local.json`). This command's pre-approvals end at the user's next message and never reach the agents it starts; those rules last.
3. **Recon** (in parallel with the download): launch the `competition-analyst` agent for the slug
   (and optionally `solution-researcher` for prior art). It records its leads about the data as open questions for
   the data-detective (step 7). Meanwhile:
4. **Data**: `kaggle competitions download <slug> -p data/` and extract. List files and sizes.
5. **Init**: `kgkit init <slug> --metric <m> --task <t> --target <col> --id-col <id>
   [--code-competition --runtime-hours H --no-internet] --deadline <date>` using facts from recon
   (ask the user only for facts you cannot determine, all in one message, so the bootstrap continues after one reply). It writes or completes
   `.gitignore` with what is never code (data, outputs and weights, logs, credentials, caches), and installs git
   hooks that refuse a commit or push of credentials or competition data. Copies of scripts, probes and scratch
   notebooks stay tracked: experiment snapshots need them, and `/kg-showcase` removes them. Then run `kgkit audit-repo`. It says whether the GitHub remote is public
   and checks that nothing from the competition's files is in git. Kaggle's rules forbid publishing them, and
   that covers copies and subsets too. Init also makes `work/` (scratch: probes, logs; ignored) and `studies/`
   (one folder per analysis that decides something). Name the first phase:
   `kgkit ledger phase "baselines"`: every record carries the phase it ran in, and `/kg-showcase` tells
   the journey phase by phase when the competition ends.
6. **Metric**: write `src/metric.py` implementing the exact competition metric (reuse
   `kgkit.metrics` if identical) with a unit test against a hand-computed example.
7. **EDA and the data's own questions**: once recon (step 3) has finished, so its leads about the data are open
   questions in `kgkit findings list`, run `/kg-eda` (its steps: `${CLAUDE_PLUGIN_ROOT}/skills/kg-eda/SKILL.md`;
   this command pre-approves its calls). It writes `reports/eda.md` (with `--original` when recon named the dataset
   the rows were made from) and starts the `data-detective` agent's first pass, for any kind of data: a validation
   pass and a signal pass side by side, each with its fixed brief. The validation pass's findings (hidden groups,
   time, copies across the split) decide the scheme of step 8: wait for it before freezing folds. The signal pass
   goes on while you freeze folds and train the baseline.
8. **Folds and vault**: once the validation pass has reported, choose the scheme per `validation-strategy`
   (groups? time?) and write `data/folds.csv` with `kgkit folds ... --vault 0.1` (plus `--time-col <col>` for
   time-ordered data); show the fold report. It names any question on validation still open: settle it, or say
   why the scheme can ignore it. `--vault` seals ~10% of the rows, drawn like the folds: their labels leave the
   workspace and `kgkit vault check` later judges final candidates on them, pass/fail only. If it prints **SMALL DATA**, nothing
   is sealed yet: run step 9's template and `--model linear` on these folds, then
   `kgkit vault size --exp <template run> --vs <linear run>`. If 10% is `TOO NOISY`, ask the user whether to seal
   the smallest fraction it calls OK (`kgkit vault seal --frac F`) or no vault; then re-run the baseline on the new
   split. A holdout+lb workspace seals with `kgkit vault seal` once `eval_truth` is set.
9. **Baseline**: adapt the matching template from `${CLAUDE_PLUGIN_ROOT}/templates/`
   (`train_gbdt.py`, `train_image.py`, `train_transformer.py`) into `src/`, run it quickly
   (reduced settings if large), log to the ledger, write `subs/<exp_id>.csv`, and validate it with
   `kgkit validate`. Tabular: also run `--model linear` and `--model mlp` on the same folds
   (diverse baselines, see `/kg-baseline`). Before the main one is recorded, audit it whole: it is the root every
   later run is compared with, and a fold or metric bug is cheapest to fix now. `kgkit audit dossier <id> --out
   work/audit/<id>.md`, then the `validation-auditor` agent on that file ("Audit the dossier work/audit/<id>.md
   and end your report with the two lines it gives"); its verdict is recorded when it ends. Fix a LEAKING or
   SUSPICIOUS finding and re-run first. Then mark it `kgkit ledger decide <id> baseline` (it refuses while the
   full audit is missing). Then give `data-detective` the baseline's out-of-fold predictions for a pass on
   where the model fails (`kgkit scan slices data/train.csv --oof <id>`), in the background while you go on.
10. **Backlog**: add the recon's initial ideas and the ideas the confirmed findings suggest with `kgkit backlog
   add ...` (gain, prob, cost, evidence, source; `--source detective --evidence "finding #<n>: ..."` for a finding)
   and `kgkit backlog render`. The signal pass adds its own: if it is still running, wait for it here, so the first
   experiments are picked with what it found.
11. **Commit** code, folds definition (or seed), CLAUDE.md, `.kaggle-gm/` (its `remote/` and `build/` are ignored). Never commit `data/`, or anything
   made from the competition's files outside it. In what git tracks (notes, code, READMEs, CLAUDE.md), name a helper
   Kaggle account by its alias from the Kaggle pane (`acc2`), never its username, and write paths relative to the
   repository: the guard asks before a commit that names either. A file the user wants kept off GitHub altogether:
   `kgkit repo-guard local <file>` (Claude still reads and edits it). When the audit lists an EMAIL, show the user
   its noreply fix before the first push.

Finish with: recon TL;DR, what the data-detective found (the confirmed findings that shape the first experiments,
and recon's leads still open), CV scheme, baseline CV, the submission file ready (ask before submitting, or run
`/kg-submit`), and the top 5 backlog experiments.
