---
name: kg-ideas
description: "Builds a ranked backlog of next experiments from errors, playbooks, public notebooks and the ledger. Use when deciding what to try next."
argument-hint: "[focus area]"
allowed-tools:
  - Read
  - Glob
  - Grep
  - Agent
  - 'Bash(kgkit backlog *)'
  - 'Bash(kgkit challenge tier *)'
  - 'Bash(kgkit curves *)'
  - 'Bash(kgkit errors *)'
  - 'Bash(kgkit findings *)'
  - 'Bash(kgkit search *)'
  - 'Bash(kgkit context *)'
  - 'Bash(kgkit discussions *)'
  - 'Bash(kgkit kernels top *)'
  - 'Bash(kgkit kernels pull *)'
  - 'Bash(kgkit kernels versions *)'
  - 'Bash(kgkit kernels inputs *)'
  - 'Bash(kgkit ledger *)'
  - 'Bash(kgkit status *)'
---

# /kg-ideas

Run kgkit with the Bash tool as `kgkit <command>`: the plugin puts it on PATH, also on Windows (Git Bash),
and this command pre-approves the kgkit calls it makes. Submitting, pushing or publishing still asks.

Focus: `$ARGUMENTS`

Workspace state and backlog when this command loaded:

!`kgkit status --offline -n 10 || true`

!`kgkit backlog list --all || true`

!`kgkit context --ideas || true`

1. Read what was already tried: the backlog above (done/dropped ideas with their results; don't re-propose a
   failed idea unless the evidence changed). For any idea, `kgkit search "<its key words>" --closed` finds the runs
   and ideas already closed on it, however old (`backlog add` prints the closest too). Check the status for a **PLATEAU** or **CROWD** line. Either one means the stack is saturated:
   the last experiments added ~0, or many teams sit within noise of your score. Then rank first an idea that
   brings what the stack, the public notebooks and the public datasets lack: a new model family, a new data view
   (a representation, another granularity, the data-generation process), or a new signal. Give more members of a
   family already in the stack gain 1, whatever their CV in isolation. Spend the GPU quota left before the
   deadline on that kind of idea first. Read the findings above (`kgkit findings show <id>` prints one in full): a confirmed finding can
   suggest an idea, or rule one out; an open question on validation comes before ideas that rely on the CV.
   `kgkit ledger levers` counts the kinds of change tried so far and names those no run ever changed: for each, an
   idea or the reason it cannot help here (`--skip`). When it says runs have no kind, label them first
   (`--unlabelled`): an idea may be there already.
   Read the training curves of the accepted baseline and of each track's head (`kgkit curves <id>`): an
   undertrained model (still rising), one that overfits past its peak, or one flat from early on each points to a
   different next step, and the digest ends with the idea it suggests (`--source curves:<id>`).
2. `kgkit errors <baseline id>` (`kgkit ledger baseline`): where the accepted baseline fails, in points of the
   metric, from its OOF, holdout predictions or unit table; in `holdout+lb`, once per leg. Then, in parallel: the
   `error-analyst` agent, with that digest in its prompt, to look at the samples and say why. If the command finds
   nothing to read (an LB-only fork of public notebooks), skip the agent and note why;
   `solution-researcher` agent for techniques from similar past competitions (skip if
   `reports/prior-art.md` is recent); `kgkit kernels top --sort-by hotness` for newly popular
   notebooks, and `kgkit kernels pull` on any that look new (read their `REVIEW.md`); refresh the
   discussion index (`kgkit discussions sync`, then `discussions top --sort recent` and
   `discussions search "leak|trick|magic|cv.*lb|shake|external"`) and read the threads that matter
   (`discussions read <id>` or WebFetch the printed URL). Tag ideas from there `--source forum`. When there are no
   findings, or none since the last phase, or the status shows a PLATEAU: also the `data-detective` agent, to
   investigate the data on its own questions (not from this backlog); tag the ideas its findings suggest
   `--source detective`.
3. Walk the relevant domain skill's lever list and mark which levers are untried, the kinds step 1 found first. Then brainstorm
   beyond the lists (data-generation process, metric quirks, what the error slices suggest) and label
   those ideas `--source brainstorm`.
4. Add each idea: `kgkit backlog add "<idea>" --gain <1-5> --prob <0-1> --cost <hands-on hours>
   [--gpu-hours <unattended Kaggle GPU hours>] --evidence "<slice/metric numbers, thread, notebook>"
   --kind <what it changes: features|preprocessing|data|postproc|inference|model|training|hparams|seed|speed|blend>
   --source <error-analysis|forum|notebook|prior-art|domain|brainstorm|detective|curves:<id>> --first-experiment "<smallest
   test>"`.
   Gain scale: 1 = within noise, 3 = solid step, 5 = leak or new data source. Mark cheap high-information
   experiments by giving them a low cost. Put background GPU time in `--gpu-hours`, not `--cost`: hours that
   fit in the quota left before the deadline rank as nearly free (unused quota expires), so a long unattended
   retrain is not buried behind small manual tweaks. Ideas already ruled out go in with
   `--status dropped --result "<why>"` so they are never re-proposed.
5. `kgkit challenge tier`: which ideas owe a challenge before they run (tier 1: GPU hours, gain >= 4, a long
   build, a forum or notebook claim; tier 2: a leak or gain-5 claim). Do not challenge them here: /kg-experiment and
   /kg-grind do when the idea is picked, so an idea never picked costs nothing.
6. `kgkit backlog render` (writes `reports/backlog.md`) and present the top 10, marking those that owe a challenge.
