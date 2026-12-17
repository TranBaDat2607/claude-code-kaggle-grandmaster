---
name: kg-submit
description: "Validates a submission file, checks the daily budget, submits it to Kaggle and records the score. Use to submit a file."
argument-hint: <submission-file> [experiment-id]
allowed-tools:
  - Read
  - Glob
  - Grep
  - 'Bash(kgkit validate *)'
  - 'Bash(kgkit status *)'
  - 'Bash(kgkit ledger *)'
  - 'Bash(kaggle competitions submission-limits *)'
  - 'PowerShell(kaggle competitions submission-limits *)'
disable-model-invocation: true
---

# /kg-submit

Run kgkit with the Bash tool as `kgkit <command>`: the plugin puts it on PATH, also on Windows (Git Bash),
and this command pre-approves the kgkit calls it makes. Submitting, pushing or publishing still asks.

Arguments: `$ARGUMENTS`

1. Resolve the file and the experiment id (from the argument, the ledger `submission` field, or the
   file name `subs/<exp_id>.csv`). Show the experiment's CV.
2. Validate: `kgkit validate <file> data/sample_submission.csv` — stop on errors.
3. Budget: `kaggle competitions submission-limits <slug> --json` → `numAllowedNow` is what the team has left
   today, teammates' and website submissions included (CLI 2.2.4+; with an older CLI, `kgkit status` counts
   today's UTC submissions, Kaggle's list included, against `daily_submissions`). Warn if this uses the last slot.
4. Sanity: compare this file's prediction distribution with the previous best submission (correlation,
   mean); if it is nearly identical (corr > 0.999) say the slot is probably wasted. The hook asks before
   it sends a byte-identical file again.
5. Submit: `kaggle competitions submit <slug> -f <file> -m "<exp_id> | CV <cv> | <short note>"`.
   (Code competitions: submit the notebook version — see `code-competitions`.)
6. Start `kgkit ledger sync-lb --wait <exp_id>` with the Bash tool's `run_in_background`: it reads Kaggle's list
   once a minute in its own process and attaches the score when it appears, so you are woken once instead of
   polling (code competitions: Kaggle reruns the notebook first, which takes hours: add `--max-min` with the
   runtime limit in minutes plus an hour). When it ends, show the updated CV-LB correlation from `kgkit status`.
7. Interpret: does LB move with CV as expected? If not, suggest `/kg-debug`.
