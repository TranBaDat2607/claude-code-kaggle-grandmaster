---
name: kg-eda
description: "Competition EDA into reports/eda.md: leaks, drift, hidden groups, the target's signal, data-detective. Use after downloading data, before folds."
argument-hint: "[train-file] [test-file]"
allowed-tools:
  - Read
  - Glob
  - Grep
  - Agent
  - 'Bash(kgkit eda *)'
  - 'Bash(kgkit adv *)'
  - 'Bash(kgkit profile *)'
  - 'Bash(kgkit scan *)'
  - 'Bash(kgkit findings *)'
  - 'Bash(kgkit datasets *)'
  - 'Bash(kgkit pin *)'
---

# /kg-eda

Run kgkit with the Bash tool as `kgkit <command>`: the plugin puts it on PATH, also on Windows (Git Bash),
and this command pre-approves the kgkit calls it makes. Submitting, pushing or publishing still asks.

Arguments: `$ARGUMENTS` (defaults: `data/train.*` and `data/test.*`; target, id and folds from the workspace).

1. **The code layer** (tabular): `kgkit eda <train> --test <test> --out reports/eda.md`. It profiles each column
   (red flags), then measures how the target depends on the features (shapes, spikes, category rates, the depth of
   the signal, interacting pairs, single values, equations between columns) and ends with leads for the detective.
   When the rows were made from an original dataset that the rules allow (recon names it), add `--original <file>`
   (`kgkit datasets pull <owner/slug> data/original` fetches it). Then `kgkit adv <train> <test> --drop <id>,<y>
   --save-p artifacts/adv_p_test.csv` and `kgkit scan all <train> --test <test> --out work/scan.md` (ranked
   anomalies: the target following the row order or the id, copies across the split, hidden groups, missingness,
   unstable relations; add `--oof <id>` once a baseline exists).
   **When the data is not a table** (texts, images, clips, volumes, series, sessions, problem instances), first
   `kgkit profile <folder | FILE.csv:COL> --test <the same for test>` (rows that belong to one session or series:
   `--group <col>`; any other format: `--fn`). It makes the table: one row of cheap attributes per unit, how test
   differs from train, and the near copies within train and across the split (`kgkit folds ... --group near_dup`
   keeps them in one fold). Then run `scan` and `adv` on the two files it writes; `kgkit errors` uses them later.
2. **The data-detective's first pass**, for any kind of data: start the `data-detective` agent twice, side by side
   in the background, with these two briefs word for word. A checklist or example ideas of your own narrow what it
   looks for, so add only the workspace facts it cannot read itself.
   - "First pass, validation brief. Settle the open questions in `kgkit findings list` that bear on validation,
     recon's among them; then ask your own from how the data was made, how the test split was drawn, the
     pipeline's assumptions and the scans. End with the recommended CV scheme."
   - "First pass, signal brief. Settle the leads at the end of reports/eda.md and recon's other open questions;
     then ask your own on how the target depends on the features, with the skill for this kind of data. Put each
     idea a confirmed finding suggests in the backlog."

   The folds wait for the validation pass (`/kg-cv`, or step 8 of `/kg-start`); go on while the signal pass runs.
   When the workspace already has frozen folds and findings, start one pass instead, with its reason (a new phase,
   a plateau, a CV-LB gap, an anomaly nobody can explain).
3. Interpret every red flag and every finding for the user: what it means for validation, features, and leaks;
   the concrete action for each. What a pass settled is in `kgkit findings list`; record what you settle yourself
   the same way (`kgkit findings add "<question>" --lens scan --implication validation`, `kgkit findings set <n>
   --kind finding --status confirmed --evidence "<numbers>"`).
4. The findings stay in `reports/eda.md` and `reports/findings.md`. Pin only what every
   session must keep in mind (a leak, a shift, a trap in the data: `kgkit pin add "<line>" --kind gotcha`), one line
   each with a pointer to the report: pins load into every session, so they hold the conclusions, not the analysis.
