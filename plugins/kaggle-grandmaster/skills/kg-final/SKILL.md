---
name: kg-final
description: "Chooses the final Kaggle submissions from the ledger's evidence. Use in the last days before the deadline."
allowed-tools:
  - Read
  - Glob
  - Grep
  - Agent
  - 'Bash(kgkit audit check *)'
  - 'Bash(kgkit audit dossier *)'
  - 'Bash(kgkit audit status *)'
  - 'Bash(kgkit final *)'
  - 'Bash(kgkit findings *)'
  - 'Bash(kgkit ledger *)'
  - 'Bash(kgkit status *)'
  - 'Bash(kaggle competitions submissions *)'
  - 'PowerShell(kaggle competitions submissions *)'
---

# /kg-final

Run kgkit with the Bash tool as `kgkit <command>`: the plugin puts it on PATH, also on Windows (Git Bash),
and this command pre-approves the kgkit calls it makes. Older text that says `python -m kgkit` means the same
command. Submitting, pushing or publishing still asks.

Workspace state when this command loaded (`kgkit status`, submissions checked against Kaggle's list):

!`kgkit status -n 10 || true`

Follow the `final-submission-selection` skill.

1. Evidence table from `kgkit ledger best -n 20` + all submissions with LB scores:
   id, CV ± std, honest blend CV, public LB, risk elements, correlation with the top candidate.
   Records tagged `public-lb-fitted` (files tilted toward an estimate of the public labels; `kgkit status`
   marks them `[public-LB fitted]`) go in their own group, "display only": never pick 1, pick 2 or the hedge.
   A file that is fitted but not tagged yet: `kgkit ledger tag <id> public-lb-fitted`. Blends whose
   weights or members were picked by comparing public scores get `public-tuned` (`kgkit final` lists groups of
   blend variants that look probed): mark them `[public-tuned]` in the table.
2. Estimate public-LB noise per pair of candidates (`kgkit ledger compare <a> <b> --public-n <rows>`:
   paired SE of their LB gap; not the SE of one score, see `cv-lb-debugging`) and the CV-LB correlation.
   LB-only records (blends with public files) are left out of that correlation; in a `holdout+lb` workspace
   compare candidates on their stored holdout predictions (`kgkit status` prints the measured paired noise).
   A pair with an LB-only record has no OOF to resample, so the same command compares the two submission files
   instead (a file path works in place of an id; log the blend with `ledger add <name> lb-only --sub FILE`, or
   `ledger lb <id> <score> --sub FILE`). It prints their correlation and an *estimated* SD of the public LB gap
   from simulated labels; say it is an estimate, and `--ref <id>` calibrates it on a record that has OOF.
3. Run `kgkit final pick`: it simulates the private leaderboard on the candidates' OOF and ranks every set of
   k finals by the expected *best* score, with each set's correlation and its gain over the top k by CV. Report
   the recommended set, the records it left out and why, and its caveats (time shift, an assumed private size).
   When it says the sets are within its error, say so: the choice is then a judgement call, not a measured gain.
   When it warns that a family's CV gains never held on public, read what that family changed (a leaky member, a
   step fitted on the OOF) before picking from it, and report the warning.
   Then recommend pick 1 (best honest CV) and pick 2 (credible hedge on a different risk axis), with a
   short argument for each and what scenario each protects against. An LB-only blend can only be the hedge;
   a public-LB-fitted file cannot be either. A public-tuned file is not a hedge: if one is proposed, put the
   CV-chosen alternative next to it.
   **Vault**: when `kgkit status` shows a sealed vault, run `kgkit vault check <id>` on each pick (after it passed
   the CV gate and `kgkit recheck`) and only on the picks: a check costs one of a fixed budget and answers PASS or
   FAIL. A FAIL drops the candidate. `kgkit final` prints BLOCKED for a pick that has not passed; with no checks
   left, `kgkit final --accept-unvaulted <id> --why "..."` records the exception in `reports/final-selection.md`.
   Once the picks are settled, `kgkit vault open` returns the vault rows: retrain each pick with the command it
   prints, submit those files and select them.
4. **Audit the picks**: `kgkit audit status <pick 1> <pick 2> ...` (and each blend's members) says for each one
   whether it is covered (every audit on its way to the root recorded, none LEAKING) or which audits are missing,
   root first, with the call for each (a member with no ledger record, such as a public OOF file, is judged in its
   blend's audit: it is listed, never asked for). Run `validation-auditor` only on what is missing:
   `kgkit audit dossier <id> --out work/audit/<id>.md`, then the agent on that file ("Audit the dossier ... and end your report with the two
   lines it gives"); independent ones in parallel. A pick that is covered is never audited again. A LEAKING verdict
   drops the pick; SUSPICIOUS goes in the table as a risk. Run `kgkit audit status` again until every pick is
   covered.
5. **Open findings**: `kgkit findings list --status open` and the confirmed ones that bear on validation. A question
   still open about the split, a shift or a leak goes in the table as a caveat on each pick it could hit.
6. Robustness checks: reproduce the chosen files from code (or confirm the kernel versions ran on
   the hidden test with runtime margin); validate files.
7. Run `kgkit final`: it asks Kaggle which submissions are selected. With none selected, Kaggle
   auto-selects the best public scores, which late in a Playground are often the fitted files: say which ones
   they are. Then tell the user to **select the picks on the website** before the deadline (Kaggle has no API
   for it), with the steps and the deadline in UTC and local time that `kgkit final` prints. Once they have
   selected, run `kgkit final` again: it reads Kaggle's selection back, records it (`final_picks`) and stamps
   when it did, and only then does the warning in `kgkit status` and the session brief give way to a one-line
   note, or to a louder warning if a selected file is fitted or fewer than the allowed finals are selected.
   That warning shows in the last 3 days whenever no selection is confirmed (earlier, only when a fitted file
   would be auto-selected): an unticked selection leaves the pick to Kaggle, among files that often tie.
   `kgkit config final_picks=...` records *intended* picks only: the warning stays, listing them as not
   confirmed on Kaggle, so never use it as a substitute for `kgkit final`.
Write the decision and reasoning to `reports/final-selection.md`: the picks (with the file name, description
and date as the Submissions page shows them, and their audit verdicts), the submissions Kaggle would auto-select and why that must not
stand when one is fitted, the website steps and the deadline from `kgkit final`.
