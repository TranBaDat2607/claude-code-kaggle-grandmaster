---
name: kg-grind
description: "Autonomous improvement loop: picks backlog ideas, runs each as an experiment, keeps or discards it, within a time or experiment budget. Use to improve the score hands-off."
argument-hint: "[resume [once] | budget, e.g. 4h or 10 experiments] [focus area] [--sweep]"
allowed-tools:
  - Read
  - Glob
  - Grep
  - Agent
  - 'Bash(kgkit audit check *)'
  - 'Bash(kgkit audit dossier *)'
  - 'Bash(kgkit audit status *)'
  - 'Bash(kgkit backlog *)'
  - 'Bash(kgkit blend *)'
  - 'Bash(kgkit challenge dossier *)'
  - 'Bash(kgkit challenge status *)'
  - 'Bash(kgkit challenge tier *)'
  - 'Bash(kgkit exp *)'
  - 'Bash(kgkit findings *)'
  - 'Bash(kgkit grind *)'
  - 'Bash(kgkit kernels pull *)'
  - 'Bash(kgkit ledger *)'
  - 'Bash(kgkit scan *)'
  - 'Bash(kgkit screen *)'
  - 'Bash(kgkit status *)'
  - 'Bash(kgkit sweep decide *)'
  - 'Bash(kgkit sweep fidelity *)'
  - 'Bash(kgkit sweep status *)'
  - 'Bash(kgkit pin *)'
disable-model-invocation: true
---

# /kg-grind — autonomous grandmaster loop

Run kgkit with the Bash tool as `kgkit <command>`: the plugin puts it on PATH, also on Windows (Git Bash),
and this command pre-approves the kgkit calls it makes. Submitting, pushing or publishing still asks.

Budget / focus: `$ARGUMENTS` (default: 6 experiments, no specific focus; `resume` continues the grind in progress).

If the target is a public rank or score ("public top 10", "LB 0.965"), say once that a gain fitted to the public LB
has zero expected private value. Grind toward the honest equivalent instead: a validation gain over the accepted
baseline beyond the paired noise, which `kgkit status` reports. The loop never fits or probes the public LB.

## Before the loop
The grind's budget, progress and the runs it started live in `.kaggle-gm/grind.json` (`kgkit grind`), not in this
conversation: a compaction or a new session continues it from there.
- **`resume`**: `kgkit grind start --resume --session ${CLAUDE_SESSION_ID}`, then `kgkit grind status --session
  ${CLAUDE_SESSION_ID} --kaggle`. Act on every run it lists before picking new ideas: wait for a running one, re-run
  a stopped one with the folds it names (a fold with a checkpoint resumes mid-schedule), collect a finished Kaggle
  run. It refuses while another session drove the grind in the last 30 min (`--takeover` only if the user says that
  session is gone).
- **A new grind**: `kgkit grind start --session ${CLAUDE_SESSION_ID} --budget <4h | 10 | 4h,10> [--focus "<area>"]
  --gpu-hours <h> --submit yes|no --unaudited yes|no`, with the user's answers (below). It refuses while a grind is
  in progress: offer to resume it, or to end it with `kgkit grind stop`.

- **Seed noise**: when `kgkit status` says `seed noise: not measured`, run the re-run `kgkit ledger seed-noise`
  prints before the first experiment (once per workspace), so a lucky seed stops passing as a gain.

Ask everything the budget needs in one message, before `grind start`: how many hours of remote GPU runs are
authorised (0 for none), whether autonomous submissions are, whether `--unaudited` records are, and anything the
focus leaves open. The answers go into `grind start` (kept across sessions and compactions); a push beyond the granted
hours or an ungranted submit asks the user. Then the loop runs without waiting on the user; never ask the same question again. If `kgkit status` prints a **Permissions** line, offer `kgkit permissions --write` first: otherwise every kgkit call after the user's reply, and in each `experiment-runner`, asks.

## Guardrails
- **Never submit to Kaggle** unless the grind's grants say `submissions yes` (`kgkit grind status`); prepare and
  validate submission files instead.
- Never modify `data/` or the frozen folds; never delete ledger entries, backlog items or artefacts.
- Commit code at natural points (each record keeps the exact code it ran from either way); one hypothesis per
  experiment, behind a flag of the existing script, never a copy of it; everything logged and decided (a sweep at
  once: `kgkit ledger decide 12..20 discard "<why>"`); probes and logs in `work/`.
- Every run that could be kept is audited to its tier before it is (Loop step 5); a LEAKING verdict is discarded,
  and so is every run built on it. Never `--unaudited` unless the grants say `--unaudited yes`.
- Stop early and report if: an audit says LEAKING on the accepted baseline's lineage, repeated crashes, disk/GPU
  memory issues, or the budget is spent.

## Loop
1. **Orient**, in one call: `kgkit grind next --session ${CLAUDE_SESSION_ID}` (budget and grants, runs in flight
   and what to do with each, the accepted baseline of each model line, the backlog top with each idea's challenge
   tier, and the warnings this session has not had yet; on BUDGET SPENT go to the final report). Read `reports/`
   (recon, eda, error analyses, `journal.md`) once, before the first iteration, not in every one. Run
   `kgkit ledger tracks` only when deciding which model line gets the next hours (step 3).
2. **Backlog**: `kgkit backlog list`. Refill it when fewer than ~5 open ideas by
   (a) dispatching `error-analyst` on the accepted baseline, (b) the domain skill's untried levers,
   (c) `solution-researcher` / `kgkit kernels pull` for prior art, (d) when runs are long or `gpu collect` reports
   an idle or input-bound GPU, a speed fix from `compute-efficiency`: a faster loop buys more experiments; (e) the
   confirmed findings no idea uses yet (`kgkit findings list`). Add each with
   `kgkit backlog add "<idea>" --gain --prob --cost --evidence --source`.
3. **Pick** the top idea by (gain × probability) / cost, favouring cheap high-information tests early
   and scaling runs late. With several model lines, give the most hours to the line whose gain per hour is
   highest (`kgkit ledger tracks`) and fewer to a plateaued one; when it says the ensemble is behind, re-blend
   first (the `kgkit blend` call it prints), a cheap experiment. When it starts a new direction (a model family, new data, ensembling), name the phase
   first: `kgkit ledger phase "<name>"`. Batch independent cheap experiments in parallel when hardware allows
   (e.g. two GPUs → two `experiment-runner` agents), but never two code changes at once in one working tree (a
   record's code snapshot would catch the other's half-done change): implement and smoke-test them one after the
   other and commit, then start the runners on the committed flags. Without a local GPU, run GPU experiments
   through `/kg-gpu` (1-fold screens, two per Kaggle session, with pruning). Pushing spends the
   user's weekly quota: only within the grind's granted GPU hours (`kgkit grind status`).
   **Challenge** the picked idea when it owes one (`kgkit challenge tier <n>`; `backlog set --status running`
   prints it too): `kgkit challenge dossier <n> --out work/challenge/<n>.md`, then the `data-detective` agent on
   that file (the /kg-experiment protocol). DROP: the idea is closed, pick the next. PROBE: run the test its KILL line
   names first (a screen) and promote only if KILL's result does not show. GO: run it. Pass `--backlog <n>` to
   `gpu push`.
4. **Run** it in an `experiment-runner` agent: its code, logs and outputs stay out of this conversation, which
   only reads its report. Give it the idea (`#<n>`, its text, the challenge's KILL line), the parent (the accepted
   baseline), the one change and the run name, and say: "Iteration of /kg-grind; the grants are in `kgkit grind
   status`. Before each training run: `kgkit grind note --session ${CLAUDE_SESSION_ID} --started <run name> --cmd
   "<command>"`. Log with `--parent <id> --change "<the change>" --change-kind <kind>`, and record with `kgkit
   exp finish <id> ... --backlog <n>`." A local fold over ~30 min: ask for the template's `--checkpoint-every 1`.
   For a promoted screen, it records both gains on the idea (`--screen-gain`, `--full-gain`). A partial report (the agent hit its turn limit): continue that agent with SendMessage, not a new one. This
   conversation only orients, picks, challenges, delegates and updates; no `/kg-experiment` per iteration. Run one inline only when the user asks to watch it.
5. **Audit**, before a run is kept: the runner audits it to its tier (`validation-auditor`) and reports the
   verdict: check it is in the report. LEAKING → discard; SUSPICIOUS → keep only with the reason in the note. A
   discard or inconclusive needs no audit. A sweep's finalist (tier 1 or 2): `kgkit audit dossier <id> --out
   work/audit/<id>.md`, then `validation-auditor` on that file ("Audit the dossier work/audit/<id>.md and end your
   report with the two lines it gives") before its `exp finish` keep.
6. **Update**: the runner's `kgkit exp finish <id> keep|discard|inconclusive "<gain, folds k/K>" --backlog <n>`
   recorded the decision and closed the idea with its result (the learning goes there and in the decision's
   "why"; inconclusive keeps the idea running for a second seed), then commit. `kgkit pin add|rm` only for a changed plan or gotcha, never per run
   (pins load in every session). At the end of the loop: `kgkit backlog render`, and a dated
   entry in `reports/journal.md` for what the loop tried and learned.
   While a long run is in flight (a Kaggle GPU run, a local fold of more than ~30 min), and at a new phase or on a
   PLATEAU, run the `data-detective` agent's investigation in parallel with it: it needs the data and a CPU, not the
   GPU, and its findings refill the backlog (step 2).
7. Every ~3 kept improvements: refresh the ensemble (`ensemble-architect`) and prepare a candidate
   submission file with its honest CV.
8. When `status` warns about many decisions on the same folds, or every ~20 decisions: run
   `kgkit recheck --chain <baseline_id> --seed <new>` (the plan), then with `--execute` (each kept step
   re-run on fresh folds). If a step SHRANK or was LOST, reverse-ablate it before adding new ideas
   (`grandmaster-playbook`, "Guarding against overfitting the CV itself"). If `kgkit backlog fidelity` or
   `kgkit sweep fidelity` shows screens disagree with full runs, raise screen fidelity before promoting more ideas.
9. Repeat until the budget is exhausted, then `kgkit grind stop --session ${CLAUDE_SESSION_ID} --reason "<budget spent | why it stopped>"`.
   With `resume once`: after one iteration (steps 1-6), `kgkit grind yield --session ${CLAUDE_SESSION_ID}` and end
   the turn with a two-line summary.

## Running a long grind
The grind's state is in `.kaggle-gm/grind.json`, so the conversation can be short-lived. Two ways:
- **One conversation** (with `/goal` or auto-compact): the brief re-injects the grind after each compaction and
  `grind next` gives what the iteration needs. Simplest; the context grows with every iteration. With
  `KG_GRIND_KEEP_GOING=1` in the environment, a turn that ends mid-budget without a question to the user is sent on
  to the next iteration (once per bit of progress, so it never loops).
- **A fresh context per iteration**: `/clear`, then `/kg-grind resume once`; or unattended, after
  `kgkit permissions --write`, a shell loop such as
  `while kgkit grind status --json | grep -q '"spent": false'; do claude -p "/kaggle-grandmaster:kg-grind resume once"; done`.
  Each iteration starts from the same small context. A session that ends releases the grind (a SessionEnd hook,
  or `kgkit grind yield`), so the next one resumes it with no `--takeover`.

## Sweeps (`--sweep`, or an idea that is many values of one lever)
Several values of one lever (learning rates, augmentation sets, backbones, loss weights, prompts) are one
experiment: run them as one sweep, not one experiment each, so the full run that wins is judged as the best of all.
1. **Screen**: `kgkit screen list`; if none fits, `kgkit screen new s30 --frac 0.3 --folds 0` (whole groups as
   `kgkit folds` used; `--time-col` takes the latest window; `--ids FILE:COL` draws units). The pipeline must
   honour `KG_SCREEN`: the templates do; a custom one follows `/kg-experiment`'s training contract.
2. **Define**: `kgkit sweep new <name> --cmd "<pipeline> --parent {base} --name {sweep}_{variant} {rung_args} {args}"
   --grid --lr=1e-3,3e-4,1e-4 --rung screen=s30,epochs=3 [--rung screen=s60] [--check 2]` (`--variant NAME=ARGS`
   for values that are not a grid; `--base-args` when the baseline's own run needs arguments). Show the user
   `kgkit sweep run <name> --dry-run`: it is what will run.
3. **Run**: `kgkit grind note --session ${CLAUDE_SESSION_ID} --started <name> --cmd "kgkit sweep run <name>"`, then
   `kgkit sweep run <name> [--parallel N]` (it asks: it runs the command). A stopped sweep resumes with that call.
4. **Decide**: `kgkit sweep decide <name>`, then the finalist's `exp finish` call it prints (several finalists:
   keep only the best). A screen is never kept. The finalists are full runs with OOF and test predictions: run the
   `kgkit blend` call it prints, since a finalist that lost alone can still add to the ensemble. On a fidelity
   WARNING, raise the screen's fidelity before the next sweep relies on it.

## Final report
Table of experiments (id, hypothesis, paired Δ, folds improved, audit tier and verdict, decision), the challenges
(idea, verdict, what KILL tested, and `kgkit challenge calibration`), the findings recorded, the new accepted baseline and
best blend (honest CV), any CV re-check results, submission files ready for the user's review, and the
refreshed top-5 backlog.
