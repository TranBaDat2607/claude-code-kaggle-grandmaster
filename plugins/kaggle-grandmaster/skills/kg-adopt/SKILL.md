---
name: kg-adopt
description: "Adopts an existing mid-competition Kaggle repo in place so the plugin's hooks and kgkit work. Use instead of kg-start when the competition work already exists."
argument-hint: [competition-slug]
allowed-tools:
  - Read
  - Glob
  - Grep
  - 'Bash(kgkit adopt *)'
  - 'Bash(kgkit audit-repo *)'
  - 'Bash(kgkit config *)'
  - 'Bash(kgkit ledger *)'
  - 'Bash(kgkit metrics *)'
  - 'Bash(kgkit status *)'
  - 'Bash(kgkit whoami *)'
  - 'Bash(kgkit pin *)'
  - 'Bash(kgkit journal *)'
  - 'Bash(kgkit note *)'
  - 'Bash(kaggle competitions list *)'
  - 'PowerShell(kaggle competitions list *)'
  - 'Bash(kaggle competitions submissions *)'
  - 'PowerShell(kaggle competitions submissions *)'
---

# /kg-adopt — adopt an existing competition repo

Run kgkit with the Bash tool as `kgkit <command>`: the plugin puts it on PATH, also on Windows (Git Bash),
and this command pre-approves the kgkit calls it makes. Submitting, pushing or publishing still asks.

Arguments: `$ARGUMENTS` (competition slug; optional when the repo's `kernel-metadata.json` or README names it).

The repo already has its own layout, scripts, ledger and validation. **Adopt, do not rebuild**: no data
download, no new folds, no new baseline, no moving files. The point is to switch on what the plugin
does around the existing work: submission logging and the daily budget, the session status brief,
`kgkit status` / `ledger` / `kernels top` / `discussions`.

1. **Facts.** Read the README, kernel folders (`kernel-metadata.json`: `competition_sources`,
   `enable_internet`, `enable_gpu`) and any notes to find: slug, metric and direction, task, target,
   id column, code competition (runtime limit, internet), daily submissions, deadline. Fill gaps with
   `kaggle competitions list -s <slug>` (deadline) and the `competition-recon` skill; ask the user
   only for what you cannot determine.
2. **Workspace.** Run from the repo root:
   `kgkit adopt <slug> --metric <m> --task <t> --target <col> --id-col <id>
   [--code-competition --runtime-hours H --no-internet] [--daily-subs N] --deadline <YYYY-MM-DD>
   [--validation holdout+lb --holdout-n <rows> --eval-truth <FILE>:<label cols>]`. Use `holdout+lb` when
   the repo decides on a fixed labelled holdout plus the public LB rather than K-fold OOF (no
   `data/folds.csv` will be asked for); `--eval-truth` names the holdout labels (one column per label of a
   multilabel target) so candidates logged with `ledger add <name> auto --pred <FILE>:<cols>` are compared
   paired on them. Add `--public-lb-n <rows>` when the public split's size is known.
   `--metric` takes a name or alias from `kgkit metrics` (e.g. `macro_auc` is recorded as
   `mean_col_auc`); an unknown name is kept as given, with the closest registered metrics suggested.
   Fields can be changed later with `kgkit config key=value`.
   It writes only `.kaggle-gm/` (no folders, `.gitignore` or `CLAUDE.md`) and imports
   the history from `kaggle competitions submissions <slug>` into `.kaggle-gm/submissions.jsonl`, so
   today's used submissions count against the budget. If the CLI is not authenticated, say so and
   continue; the import can be re-run later with `--submissions-file`. Re-running is safe: existing
   state is kept and already-logged submissions are skipped.
   It then runs `kgkit audit-repo` (step 3).
   Run `kgkit permissions`. If rules are missing, offer to add them once (`kgkit permissions --write`: local bookkeeping and read-only kgkit calls only, into the git-ignored `.claude/settings.local.json`). This command's pre-approvals end at the user's next message and never reach the agents it starts; those rules last.
3. **Competition data in git.** The repo has been in git, maybe on a public GitHub, for weeks. The adopt output
   ends with the audit: whether the GitHub remote is public, and what git holds that comes from the competition's
   files. It compares contents, so a file made from `train.csv` under another name counts, and it checks every
   branch and the history. Run it again with `kgkit audit-repo` (add `--data <files>` when the
   competition's tables are not at the top of the repo's `data/`; it replaces the default, so name them all).
   - **LEAK**: tell the user at once, before anything else, and show the steps the audit prints. Rewriting
     history, force-pushing and changing the repo's visibility are the user's decisions: never do them without an
     explicit go-ahead.
   - **CHECK**: ask whether each file is the user's own work, for example labels or predictions they made, keyed
     by the competition's IDs.
   - **NOT IGNORED**: offer `kgkit audit-repo --fix-gitignore`.
   - Offer `kgkit repo-guard install`: it completes `.gitignore` with what is never code and adds git hooks that
     refuse a commit or push of credentials, competition data, outputs or logs (it leaves the repo's own hooks alone).
4. **Ledger.** Find the repo's own experiment record (a CSV/markdown/JSON log, a results folder,
   commit messages). For each experiment that matters (the current best, the ones behind
   submissions, the main alternatives, not every run):
   - with OOF predictions on file: `kgkit ledger import <name> <oof.npy|FILE:COL>
     [--test <test preds>] --truth <train FILE:target> --folds <FILE:fold> --source notebook --notes "<origin>"`
     so the CV is recomputed on the repo's folds and the run is blendable;
   - with a score only: `kgkit ledger add <name> <cv> <notes>`;
   - either way, a training log or a notebook with saved outputs: add `--curves <file>` (parsed: HF Trainer,
     Keras, Lightning, tqdm, `epoch 3 loss 0.41 val auc 0.91`), so `kgkit curves <id>` can say how it trained;
   - with no validation score at all (a fork of public notebooks, a blend with public files):
     `kgkit ledger add <name> lb-only <notes>`, then attach its public score.
   Attach public scores: `kgkit ledger sync-lb` attaches them to every record a submission's
   description or file name gives the ledger id of (`--dry-run` first). Attach the rest you can match by hand with
   `kgkit ledger lb <id> <score>`.
   Mark the model the user currently builds on with `kgkit ledger decide <id> baseline`.
   Do not invent numbers: skip an experiment whose CV you cannot find, and say so.
5. **Folds.** If the repo has a fixed validation split, point to it (or export it as `data/folds.csv`
   with `id,fold` columns when the training code can read it). Do not redraw folds mid-competition.
6. **Rules.** If the repo has a `CLAUDE.md`, leave it alone except, with the user's agreement, a short
   kaggle-grandmaster section (log every run, compare against the accepted baseline, validate before
   submitting, the `/kg-*` commands, and a `## Current state` kept by `kgkit pin` (its markers), never a dated log:
   the history is `kgkit journal`, built from the records and `kgkit note`). If it has none, offer to create one from
   `${CLAUDE_PLUGIN_ROOT}/templates/CLAUDE.competition.md`, adapted to the repo's real paths.
7. **Commit** `.kaggle-gm/` (it is the experiment memory) once the user agrees.

Finish with `kgkit status`: facts, days left and phase, submissions today vs the daily limit,
the accepted baseline and best public LB, what could not be imported, and the next step (usually `/kg-ideas` or
`/kg-experiment`). Do not submit or push kernels from this command.
