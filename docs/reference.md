# Kaggle Grandmaster: full reference

Everything the [README](../README.md) leaves out: the workflow, the workspace files, each hook, the Kaggle pane,
every `kgkit` command, the templates, GPU training, how it is tested, and what goes over the network.
[Sequence diagrams](sequence-diagrams.md) show how the parts talk to each other, end to end and per subflow.

- [Permissions](#permissions)
- [What's inside](#whats-inside)
- [How a competition flows](#how-a-competition-flows)
- [Hooks](#hooks)
- [Kaggle pane (`/kaggle-monitor`)](#kaggle-pane-kaggle-monitor)
- [`kgkit` toolkit](#kgkit-toolkit)
- [Templates](#templates)
- [Compute efficiency](#compute-efficiency)
- [Training on Kaggle GPUs](#training-on-kaggle-gpus)
- [Verification](#verification)
- [Development](#development)
- [Data and network access](#data-and-network-access)
- [Limitations](#limitations)

## Permissions

Claude runs the toolkit as `kgkit <command>`: the plugin's `bin/kgkit` is on the Bash tool's PATH while the plugin is
enabled. Each `kg-*` command pre-approves the read-only and bookkeeping kgkit subcommands it runs, but only until your
next message, and never in the agents it starts. `kgkit permissions` lists allow rules for those calls, and
`kgkit permissions --write` merges them into the workspace's `.claude/settings.local.json` (personal, git-ignored),
where they hold for every turn, session and subagent; `/kg-start`, `/kg-adopt`, `/kg-grind` and `/kg-status` offer it
once. They never cover a call that spends quota, publishes, runs a command it is given (`bench`, `recheck`, `sweep run`) or redraws
the folds, nor any Kaggle submit, push or upload. Other tools (file writes, training runs, web reads) ask according to
your own permission settings. To let `/kg-grind` edit code hands-off too, add for example:

```json
{ "permissions": { "allow": ["Bash(kgkit status *)", "Bash(kgkit ledger *)", "Bash(kgkit backlog *)",
                             "Edit(./src/**)", "Write(./src/**)"] } }
```

Kaggle submissions and GPU pushes still go through the plugin's hooks, which check them either way.

## What's inside

| Layer | Count | What it does |
|---|---|---|
| **Knowledge skills** | 22 | Playbooks Claude loads when relevant: master playbook, recon, validation, tabular, CV, NLP/LLM, time series, audio, simulation/optimisation, recsys, ensembling, metrics, tuning, DL training, boosters, code competitions, Kaggle CLI, Kaggle GPUs, compute efficiency (speed defaults by domain, from winning solutions), CV-LB debugging, final selection, and competition strategy (choosing competitions, solo gold, teaming and merging) |
| **Slash commands** | 19 | `kg-start`, `kg-adopt`, `kg-recon`, `kg-eda`, `kg-cv`, `kg-baseline`, `kg-experiment`, `kg-grind`, `kg-gpu`, `kg-ensemble`, `kg-submit`, `kg-status`, `kg-kernel`, `kg-final`, `kg-debug`, `kg-ideas`, `kg-postmortem`, `kg-showcase`, `kg-update` (a command of the hooks module: the update runs in code, with no turn of the model) |
| **Specialist agents** | 9 | competition-analyst, solution-researcher, data-detective, validation-auditor, feature-engineer, experiment-runner, error-analyst, ensemble-architect, kernel-packager |
| **Hooks** | 11 | session brief (incl. GPU quota), Kaggle-prompt → skill router, submission + GPU-push + upload guard (validation, repeated files, daily budget, weekly GPU quota, credential protection), sealed-vault guard (no tool reads the vault's labels), a plain `python` that imports kgkit stopped with the `kgkit python` rewrite, submission / GPU-run logger, compute defaults when model code is written, data-detective's challenge verdict recorded on the backlog idea, the experiment audit (validation-auditor's verdict recorded; a run that owes its audit holds the turn once), a subagent that ends its turn with its own background commands still running held once, what a compaction's summary keeps and drops, a `/kg-grind` released when the session driving it ends |
| **Kaggle pane** | 1 mod | `/kaggle-monitor`: running kernels with live CPU / GPU / RAM / disk and what each GPU is doing, recent kernels and submissions, GPU/TPU quota for every account, multi-account token management ([below](#kaggle-pane-kaggle-monitor)) |
| **`kgkit` toolkit** | 94 modules | Tested Python: leak-free folds, 35+ metrics, threshold/rounding optimisers, hill climbing / multi-level and residual stacking / library pruning, adversarial validation, scans that rank anomalies for the data-detective, a table of attributes for data that is not one (`kgkit profile`), leak-safe features, brute-force feature search, EDA red flags, experiment ledger with decisions + lineage and whose work each part of a final is, bias gates and a per-competition resolution check for keep decisions (members and finals kept by expected gain where small gains count, calibrated on the user's own record), training curves of every kind of run (one trace format, diagnosed in words for Claude, a digest and a figure per run), the experiment graph with an audit log on its edges and edge checks that route each run to the right depth of audit, paired experiment comparison (OOF rows, or per-unit tables for segmentation, detection, 3D, problem sets and matches; time blocks for a time series, exact scores for an optimisation), where a run fails for any metric (`kgkit errors`), screens and successive-halving sweeps for any pipeline, fresh-split recheck, sealed vault split (pass/fail-only final check), choice of the finals by a simulated private leaderboard, idea backlog with a challenge tier for costly or bold ideas, the data-detective's findings ledger, public-notebook review, competition pages and discussions, submission validation, Kaggle GPU/TPU pipeline, speed measurement (input-bound / compute-bound / idle, speed-up of a change) and slow-pattern checks, dataset download with per-file fallback, upload and third-party-text safety |
| **Templates** | 5 + metadata | Tabular (LightGBM/XGBoost/CatBoost/HGB + linear/kNN/SVM/MLP, GPU option), timm image models, HF transformers (both resumable, with `--bench`), offline inference kernel, Kaggle-pane monitor cell for any notebook |
| **Evals** | 68 cases | `claude plugin eval` suite with a no-plugin baseline arm |

## How a competition flows

Which command to run at each stage, and the agents it starts. Solid arrows are the usual path, dotted ones are
taken when needed.

```mermaid
flowchart TD
  start(["/kg-start slug<br/>new competition"]) --> recon
  adopt(["/kg-adopt slug<br/>already weeks in"]) --> ideas
  subgraph setup["1 · Set up: what /kg-start runs, each also a command of its own"]
    recon["/kg-recon"] --> eda["/kg-eda"] --> cv["/kg-cv<br/>frozen folds"] --> base["/kg-baseline<br/>+ first submission"]
    eda -. findings on validation .-> cv
  end
  subgraph improve["2 · Improve: one change per experiment"]
    det["data-detective<br/>investigates on its own questions"] -- findings --> ideas
    ideas["/kg-ideas<br/>ranked backlog"] --> exp["/kg-experiment<br/>or the /kg-grind loop"]
    exp -. idea of challenge tier 1 or 2 .-> chal["data-detective<br/>challenges it: GO / PROBE / DROP"]
    chal -. DROP .-> ideas
    exp -- discard, or keep at tier 0 --> ideas
    exp -- tier 1 or 2 --> aud["validation-auditor<br/>reads the dossier"]
    aud -- CLEAN: keep --> ideas
    exp -. no local GPU .-> gpu["/kg-gpu"]
    exp -. CV and LB disagree .-> dbg["/kg-debug"]
  end
  subgraph combine["3 · Combine and submit"]
    ens["/kg-ensemble"] --> sub["/kg-submit"]
    sub -. code competition .-> ker["/kg-kernel"]
  end
  subgraph finish["4 · Finish"]
    fin["/kg-final<br/>before the deadline"] --> pm["/kg-postmortem<br/>after it"] --> show["/kg-showcase"]
  end
  base --> ideas
  exp --> ens
  sub -- LB score into the ledger --> ideas
  sub --> fin
  ker --> fin
```

| Stage | Command | Agents it starts | What happens |
|---|---|---|---|
| Set up | `/kg-start <slug>` | competition-analyst ∥ solution-researcher, data-detective, validation-auditor | recon (its leads about the data become open questions), data download, `kgkit init`, then `/kg-eda` once recon has finished: the column profile and how the target depends on the features, adversarial validation, and the data-detective's first pass (a validation pass whose findings decide the scheme, and a signal pass that feeds the backlog while the baseline trains), frozen folds, the metric, baseline (audited whole before it is recorded) and first submission |
| Set up | `/kg-adopt <slug>` | none | an existing repo as it is: writes only `.kaggle-gm/`, imports past submissions and experiments |
| Set up | `/kg-recon` · `/kg-eda` | competition-analyst, solution-researcher · data-detective | the competition, prior art and the data's red flags, again or in more depth |
| Set up | `/kg-cv` · `/kg-baseline` | none | the frozen fold split · diverse baselines, the main one marked as the accepted baseline |
| Improve | `/kg-ideas` | error-analyst, solution-researcher, data-detective | ideas into `kgkit backlog`, ranked by gain, probability and cost, from error analysis, public notebooks, prior art, levers and the data-detective's findings (an investigation when they are stale or on a plateau); `kgkit challenge tier` marks the ideas that owe a challenge |
| Improve | `/kg-experiment` | data-detective (a challenge, when the idea owes one), experiment-runner (which starts validation-auditor), validation-auditor | an idea of challenge tier 1 or 2 challenged first (GO, PROBE with the cheap run that would drop it, or DROP on hard evidence); one change on the frozen folds, logged, compared paired with the accepted baseline, its tier from the edge checks; tier 1 or 2 is audited from its dossier before a keep; decided keep / discard. Tabular: `kgkit features search` (thousands of candidates, batch-screened, rechecked on a fresh split) |
| Improve | `/kg-grind` | experiment-runner, validation-auditor, data-detective, error-analyst, solution-researcher, ensemble-architect | the experiment loop within a time and GPU budget, each picked idea challenged when it owes one and each run audited to its tier before a keep, the data-detective investigating while long runs are in flight; never submits |
| Improve | `/kg-gpu` | none | no local GPU: 1-fold screens on Kaggle (2 per T4x2 session, pruned), then full-fold runs, within the weekly quota |
| Improve | `/kg-debug` | validation-auditor | when CV and LB disagree |
| Combine | `/kg-ensemble` | ensemble-architect | same-fold OOFs, pruning, hill climbing / multi-level / residual stacking, an honest score |
| Submit | `/kg-submit` | none | validated, within today's budget, the LB score attached to the ledger, the CV↔LB correlation updated |
| Submit | `/kg-kernel` | kernel-packager | an offline notebook for a code competition |
| Finish | `/kg-final` | validation-auditor (only for audits still missing) | the finals: best honest CV plus a hedge, aware of LB noise; every pick covered by its audits (`kgkit audit status`); open findings listed as caveats |
| Finish | `/kg-postmortem` | solution-researcher | scores, how the finals did, what predicted private, lessons for next time |
| Finish | `/kg-showcase` | none | `solution/` (the final pipeline and the commands that reproduce it) and `journey/` (how the ideas developed, phase by phase, from the ledger with links to each experiment's code); README, license, figures, write-up draft; audited before anything goes public, asks before each public step |
| Any time | `/kg-status` · `/kaggle-monitor` · `/kg-update` | none | the dashboard · the Kaggle pane · update the plugin |

The `feature-engineer` agent has no command: Claude starts it when you ask for new features or a feature-selection
pass.

Each workspace gets a `CLAUDE.md` with non-negotiable rules (frozen folds, log every run, one
change per experiment, trust CV and check it against LB, no leakage, validate before
submitting, keep the repo readable) and a layout meant to go public when the competition ends:

```
src/          the pipeline: training / inference scripts; a variant is a flag of its script, not a copy
studies/      one folder per analysis a decision rests on (script + README)
notebooks/    exploration, numbered
kernels/      Kaggle notebooks / datasets you write
third_party/  code that is not yours (a vendored kgkit)
work/         scratch, ignored: probes, logs, downloads
data/ artifacts/ subs/   ignored; reports/ markdown
```

Every record keeps what the journey needs: the phase it ran in (`ledger phase`), the command that ran it (`cmd`),
and its exact code: the commit, or, when the tree had uncommitted changes, a snapshot commit under `refs/kg/<id>`
(`git_snapshot`; written from a temporary index, so the working tree and the staging area are not touched; runs of
the same code share one; `KG_NO_SNAPSHOT=1` turns them off). The refs stay local until `/kg-showcase` pushes them,
after `kgkit audit-repo` has read them. The session brief and `kgkit status` ask for a phase and for decisions, and
name drift from the layout: copies of scripts in `src/`, a crowded `src/`, logs or generated files tracked by git.
The `.kaggle-gm/` state folder:

```
.kaggle-gm/competition.json   metric, direction, task, target, code-comp limits, deadline, budget
.kaggle-gm/ledger.jsonl       one line per experiment: CV, fold scores, params, git hash, folds hash, LB,
                              parent baseline, keep/discard decision
.kaggle-gm/backlog.json       ranked ideas: gain, probability, cost, evidence, source, outcome
.kaggle-gm/findings.jsonl     data-detective's questions and findings (events, folded on read; aggregates only)
.kaggle-gm/challenges.jsonl   challenge requests (a dossier written) and data-detective's verdicts per idea
.kaggle-gm/submissions.jsonl  every submission the hooks saw
.kaggle-gm/kaggle_submissions.json  Kaggle's list with public and private scores, as `ledger sync-lb` last read it
.kaggle-gm/gpu_runs.jsonl     every remote GPU run: cap, GPU-hours used, fold scores, ledger ids
.kaggle-gm/gpu_quota.json     last `kaggle quota` snapshot (read by the hooks, no network)
.kaggle-gm/inputs.json        which owner/slug `datasets pull` and `kernels inputs --download` put in which folder
.kaggle-gm/build/, remote/    kernels `gpu build` writes, outputs `gpu collect` downloads (ignored by git)
artifacts/<exp_id>/           oof.npy + test.npy, the inputs for ensembling
```

## Hooks

| Event | Behaviour |
|---|---|
| SessionStart | Exports `KGKIT_HOME`; inside a workspace it injects a brief: competition facts, deadline countdown and phase, best CV/LB, accepted baseline, backlog top, CV↔LB correlation, recent experiments, the phase the work is in (or a nudge to name one) and records with no decision, drift from the workspace layout, submissions today, lessons from past competitions (`~/.kaggle-gm/lessons.md`), and a vendored kgkit (`third_party/kgkit`) whose version is not the plugin's, with the command that refreshes it. It also shows a warning while the last `kgkit audit-repo` found competition data in git or data files `git add -A` would commit, and a nudge to run the audit in a repo with a GitHub remote that was never audited (read from the cached result: no scan and no network call at session start). After the deadline the brief is short: the final standing and finals as the last `kgkit final` read them, whether `reports/postmortem.md` exists, the repo audit, and whether lessons for the competition are in `~/.kaggle-gm/lessons.md`; the CV, submission and GPU lines are dropped. After a compaction (source `compact`) it reads the session's transcript for the skills invoked in it, works out which ones Claude Code did not re-attach (the newest come back, 5,000 tokens each and 25,000 in all), names only those, and makes the prompt router forget only those, so the next prompt loads them again (without a transcript: all of them, as before); while a `/kg-grind` is in progress it shows its progress and runs, in a new session too. Outside a workspace it recognises existing Kaggle work (`kernel-metadata.json`, competition URLs) and suggests `/kg-adopt <slug>` |
| UserPromptSubmit | Detects competition work and tells Claude which 1–3 plugin skills to load before it answers (at most `KG_ROUTER_MAX`, 1–3, default 3). In evals this took skill use on Kaggle questions from 0 % to 100 %. For a slash-only command it cannot load ("show my work" after the deadline → `/kg-showcase`), it tells Claude to suggest the command. After the deadline its fallback is `kg-postmortem`, not the playbook. On the deadline's day, while fewer finals are selected than allowed, it says once per session how many are (`kgkit final`) |
| PreToolUse (Bash/PowerShell) | **Denies** commands that would print Kaggle credentials: a file reader on `kaggle.json`, `~/.kaggle/access_token` or `credentials.json`, Python that prints more than their `username` field, `KAGGLE_KEY` / `KAGGLE_API_TOKEN`, `kaggle auth print-access-token`, and Kaggle CLI calls with `VERBOSE` on (the CLI then prints the bearer token); text that only mentions those files passes, and `kgkit whoami` gives the username. **Denies** a `kaggle datasets create / version` or `kaggle models instances ... create` whose folder holds credential-like files (`.env`, `kaggle.json`, `access_token`, keys) or links outside it. **Denies** each `kaggle competitions submit` in a command whose file fails validation against `sample_submission` (header, rows, ids, NaNs, index column written by mistake). **Asks** when the same file (SHA-256) was already submitted, when the command's submits would go over today's budget, or when Kaggle reported fewer submissions left today for the team than the command makes. A submit quoted in a heredoc that is only text (an issue body `cat` saves, a commit message for `git` or `gh`) is not read as one |
| PostToolUse (Write/Edit) | When a `.py` file written in a workspace trains or runs a model, it gives Claude that domain's compute defaults once per session, with the path of the `compute-efficiency` reference (subagents without the Skill tool can read it), and names slow patterns not reported yet: fp32 training, a DataLoader without workers, no `cudnn.benchmark` for a CNN, XGBoost `exact`/`gpu_hist`, row-wise DataFrame loops, prediction without `inference_mode`, bf16 chosen with `torch.cuda.is_bf16_supported()` (also True on a T4 or P100, where bf16 is emulated), a Hugging Face model fine-tuned in its checkpoint's fp16/bf16 (the transformers 5 default) (`kgkit speedcheck`). A new script written as a copy of one beside it (`train_v2.py`) gets a note, once: a variant belongs behind a flag. Other writes start no Python |
| PreToolUse (notebook inputs) | **Asks** before `kgkit kernels inputs <ref> --download`, naming the notebook and its `--max-gb`, so the user agrees to the size before a public notebook's datasets, models and outputs are downloaded |
| PreToolUse (GPU/TPU push) | **Asks** before each GPU or TPU `kaggle kernels push` in a command when the cached weekly quota of that accelerator, minus kernels still running, is exhausted or smaller than the push's `-t` cap |
| PreToolUse (any kernel push) | **Edits** the code file of each `kaggle kernels push` the command runs (not one quoted in a message or `grep`): adds the hardware monitor cell (`[kgmon]` lines for `/kaggle-monitor`) to a Python script or notebook that does not mention kgmon yet, and tells Claude so. The push itself is never blocked |
| SubagentStop (validation-auditor) | Records the auditor's verdict: the `AUDITED: <id> against <parent>` (or `<id> full`, `<id> blend`) and `VERDICT: CLEAN / SUSPICIOUS / LEAKING` lines its report ends with go into `.kaggle-gm/audits.jsonl`, by validation-auditor. Only that agent's report is recorded (Claude Code names the agent in the payload). A report without the lines, or naming no record, is **sent back** once to add them |
| SubagentStop (data-detective) | Records the detective's challenge verdict: the `CHALLENGED: #<n>`, `VERDICT: GO / PROBE / DROP`, `PROB: <0-1>` and `KILL: ...` lines its report ends with go on backlog idea n (its revised probability, the proposer's kept as `prob_before`; DROP closes the idea) and into `.kaggle-gm/challenges.jsonl`, by data-detective. Only that agent's report is recorded. A challenge report without the lines (one naming a challenge while a dossier written this session waits for its verdict), or with a bad one, is sent back once; an investigation report passes. `run.sh` starts Python only for a payload naming data-detective |
| Stop · SubagentStop (experiment-runner) | A backstop: a run logged in this session (since SessionStart) that is not discarded and still owes its audit (tier 1 or 2 with no verdict), or whose edge checks never ran, **holds the turn** once, naming the run and the call to make. Once per run and per agent, so it never loops |
| PreCompact | Inside a workspace, adds to the summary's instructions: keep each decision with its ledger id, the user's answers, open questions and the next step, and a `/kg-grind` in progress word for word (budget, grants, each run in flight with its command, read from `grind.json`); drop kgkit and Kaggle CLI output, file contents and logs, which kgkit reads back in one call |
| Stop (opt-in: `KG_GRIND_KEEP_GOING=1`) | While this session drives a `/kg-grind` with budget left, a turn that ends without a question to the user **is sent on** to the next iteration (`kgkit grind next`). It lets the turn end when the last line asks the user something, when a background command will wake the session, when nothing was logged or started since it last held the turn, and once the budget is spent |
| SessionEnd | A session that ends while it drives a `/kg-grind` releases it (`kgkit grind yield`): the grind stays in progress, the time until the next session does not count, and `/kg-grind resume` continues it at once with no `--takeover`. A grind driven by another session is left alone |
| PreToolUse (during a `/kg-grind`) | **Asks** before a GPU/TPU push the grind's granted GPU hours left cannot cover (runs in flight reserve their cap) and before a submit when the grind was not granted submissions (`kgkit grind start --gpu-hours H --submit yes\|no`) |
| PostToolUse | Logs each submit in a command that Kaggle replied to, its replies matched in output order (a submit in a loop once per reply; one with no reply, quoted in text or after a step that failed, is not logged unless the command runs in the background), with the file's SHA-256 and the team's remaining count Kaggle printed after it, and reminds Claude to fetch the public score and attach it to the ledger (for code competitions: grading reruns the notebook and takes hours, estimated from its measured runtime). Explains a refused submit (`400 Bad Request`, usually `FAILED_PRECONDITION` from a non-versioned dataset). Points out the Kaggle CLI's failures that exit 0 (`Dataset version creation error`, `Kernel push error`, `Could not submit to competition`). Explains a refused kernel push (a `400` from `SaveKernel`, which the CLI prints without Kaggle's reason), naming a machine shape Kaggle does not take or a source of 1 MB or more, and names the inputs Kaggle left out of a push it accepted (the run starts without them). Logs every GPU/TPU kernel push in a command so quota accounting includes them (a re-push replaces the kernel's older reservation; a push whose folder it cannot tell, after a `cd` with a variable or in a loop, is reported instead of logged; a push in a command running in the background is logged as pending, its whole cap reserved, until `kgkit gpu status` or `gpu wait` sees Kaggle run it). Once per session, a command that writes a log outside `work/` (`> train.log`, `tee reports/x.log`) gets a note: logs go in `work/` |

Hooks never block for any other reason (the audit hooks hold a turn once, then let it end). They exit 0 on internal errors, and Python only starts
for commands that mention Kaggle (or `VERBOSE`), which keeps overhead around 70 ms. Relative paths
(`-p`, `-f`) are read from the folder the command's own `cd` steps lead to at that point.

## Kaggle pane (`/kaggle-monitor`)

The plugin also ships a mod, `hooks/monitor/`: a TypeScript hooks module that Claude Code loads beside the Python
hooks and that opens a pane beside the chat, so you do not have to keep Kaggle open in a browser. Run
`/kaggle-monitor` (or `/kaggle-monitor quota`, `accounts`, `use <alias>`, `refresh`) to open it; it never opens by
itself. Keys: `1` `2` `3` switch tabs, `r` refreshes, `u` opens or closes every running kernel's card.

| Tab | Shows |
|---|---|
| Activity | Every kernel running on any registered account, as a card you open or close by its title line (one running kernel opens, two or more start closed; your choice is kept across sessions). Closed, it is one line of CPU, RAM, each GPU's use and the training progress, with its newest log line under it. Open, it shows the whole run so far (the log is replayed from the start): a sparkline of CPU, RAM and each GPU with the value now, the average and the peak, GPU memory, disk, progress (`step 820/858`, an epoch, a tqdm bar), what it is doing (job and fold on each GPU) and its last three log lines. Each card's title has the session's run time and limit (`limit 12h · 28m left`), see below; the other kernels of the last 24 h (running blue, complete green, failed red); the workspace's latest submissions and scores. A notification when a kernel finishes or a submission is scored. `c` opens *This computer*: local CPU, RAM, disk, NVIDIA GPUs and your training processes, each described from its command line |
| Quotas | GPU and TPU hours used and left, and the reset time, for every account, and the total across them. Every account's quota is read every 10 min with the pane shown and every 30 min without it, and Claude is told the accounts and their hours with your first prompt and again when an account or a whole hour changes (in the prompt, not the system prompt, so a reading never breaks the prompt cache). Adding or removing an account is announced to Claude once. `python -m kgkit gpu quota --all` reads them from the CLI too; `gpu plan` counts them |
| Accounts | The accounts of `~/.kaggle/kg_accounts.json`: **Use** points this session's Kaggle CLI and kgkit at that account's token file (`KAGGLE_API_TOKEN`), tells Claude which account it is, and is remembered for the next session; **Add** checks a pasted API token (or a token file) with Kaggle, then saves it to `~/.kaggle/access_token_<alias>`, readable by you alone; the registry holds only paths. Where the Kaggle CLI is, found from its install without contacting Kaggle |

Kaggle's API reports no resources of a running session, so the kernel prints them: kernels built by
`kgkit gpu build` print a `[kgmon] {...}` line every 30 s (`KG_MONITOR_S`, `0` turns it off). `kgkit gpu push <folder>`,
and the PreToolUse hook before any other `kaggle kernels push` Claude runs, add `kgkit/kaggle_monitor_cell.py` to the
kernel's code (the first cell of a notebook, the top of a script; an earlier block is brought up to date) and say
they changed the file; a code file that mentions kgmon anywhere else is left alone, so a `# kgmon: off` comment opts
out. For a kernel you push yourself, paste the cell in as its first cell (`kgmon_doing("fold 2")` adds what it is
doing).

Training curves: a script that writes them (`kgkit.curves`: the templates, `TrainBudget(metric=...)`, a `Trace` in a
loop of your own) prints a `[kgcurve] {...}` line at each evaluation and, between them, the training loss every 30 s.
An open card draws one row per fold under the progress: the metric placed on its schedule (better is up; the blank on
the right is the schedule still to run; a noisy flat curve is not stretched into cliffs) with its value now, its
best and where, and whether it is rising, flat or past its peak beyond its own noise; then the training loss with the
val loss. A run pruned against a baseline (`gpu build --prune-against`) also shows how far it is from the baseline at
the same fraction of its schedule. Closed, the card's line gains `AUC 0.8995 ↓`. NaN losses, a diverging loss and a
metric past its peak show as notes on the card, open or closed. `kgkit gpu status` prints the same per fold
(`curve fold 0: auc 0.8995 at epoch 5/12 (best 0.9031 at 4); past its peak; health ok`), and `kgkit gpu wait` prints
it every 5 min when it changed, so a wait in the background shows a run going wrong before it ends.

Kaggle sometimes starts a 2x T4 push on a machine with one GPU, or none. The runner and the cell stop such a session
within seconds with a `KG_BAD_MACHINE` line (the cell expects the GPUs of the shape it was pushed with;
`KG_EXPECT_GPUS=0` or `KGMON_EXPECT_GPUS = 0` turns the check off); `kgkit gpu wait` reads a running GPU kernel's log
in its first minutes, and the pane its live log, and both name the bad machine (also a `No CUDA GPUs are available`)
and the remedy: `kgkit gpu repush <kernel> --yes`, after you agree, as deleting the kernel cannot be undone.
The pane follows each running kernel's live log (`kaggle kernels logs -f`, Kaggle CLI 2.2 or later). Only batch runs
(Save Version, `kaggle kernels push`) have a log the API streams; an interactive editor session does not.

Kaggle's status of a kernel lags: it can say RUNNING for minutes after the script has ended, after the outputs are
saved, or after the session limit has cancelled it. So each running card also keeps a session clock:

- **The limit**: the push's `-t` / `--hours` as `.kaggle-gm/gpu_runs.jsonl` records it (`kgkit gpu push`, or a GPU or
  TPU `kaggle kernels push` the hook saw), else Kaggle's longest session (12 h GPU or CPU, 9 h TPU). It counts from
  the kernel's own clock (the `t0` of its `[kgmon]` lines), else from Kaggle's last-run time for a GPU or CPU session,
  or, for a TPU session, from when it was first seen running (TPU sessions queue for hours); a TPU kernel never seen
  running shows its limit with no countdown. In the last half hour (a quarter of a limit under 2 h), while the script
  still runs, the card turns yellow and warns, once with a notification.
- **SAVING**: the log shows the notebook converted to HTML (`[NbConvertApp] ... to html`): the script has finished
  (or stopped on an error) and Kaggle is saving the outputs. Near the limit it warns that a save the limit cuts off
  can lose them.
- **PAST LIMIT**: the clock has passed the limit: Kaggle has probably cancelled the session; the run time stops at
  the limit.
- **ENDED**: Kaggle has closed the log (a reader replays it and the stream ends by itself): the session is over.
- **Outputs**: once the script has ended or the session looks over, the pane lists the files Kaggle serves for the
  session every few minutes (kgkit's `kaggle_outputs`, under the Kaggle CLI's Python; nothing is downloaded): whether
  `kaggle kernels output` would get anything. The notification when the status finally changes says how many files
  were readable. A cancelled version usually cannot be attached to another kernel: download its outputs and upload
  them as a dataset.

Mods need a Claude Code release that loads hooks modules; elsewhere the pane is simply absent and the rest of the
plugin works as before.

## `kgkit` toolkit

```bash
kgkit <command>                                  # in Claude Code: bin/kgkit is on the Bash tool's PATH
PYTHONPATH="<plugin folder>" python -m kgkit <command>   # in your own terminal
```

`python -m kgkit vendor third_party` copies the package into the project so training scripts can `import kgkit` (the
templates look in `third_party/`); every command also runs from that copy, at the copy's version. Vendor again (with
the plugin's kgkit) to update it.

| Command | Purpose |
|---|---|
| `init <slug> --metric auc --target y --id-col id [--code-competition --runtime-hours 9 --no-internet] --deadline YYYY-MM-DD` | create a workspace |
| `adopt [slug] [--metric ... --code-competition --no-internet] [--submissions-file subs.json]` | adopt an existing repo mid-competition: writes only `.kaggle-gm/competition.json` and imports your Kaggle submission history so today's submissions count against the budget; slug and internet setting detected from `kernel-metadata.json` / competition URLs; safe to re-run |
| `audit-repo [--data DIR] [--fix-gitignore]` | is competition data in git, and is the GitHub remote public? Kaggle's rules forbid publishing Competition Data, and a `.gitignore` that names only the downloaded files lets in a file made from them. So this compares contents with the competition's files on your machine (the untracked files in `data/`, or `--data`): exact copies, rows (re-saved CSVs and CRLF included), passages of text (template sentences and IDs don't count), and label columns equal to the competition's for the same IDs. It checks every branch, tag and snapshot ref (`refs/kg/*`; deleted files stay in history) and what `git add -A` would commit. A table keyed by the competition's IDs whose values are your own (predictions, model-made labels) is listed as a judgment call. It also lists files that name you (PRIVATE: a helper Kaggle account registered in the Kaggle pane, this machine's home folder, a Claude Code session or scratchpad folder), current version and history apart, and the commit emails GitHub would show (EMAIL, masked; not a noreply address). It prints the cleanup steps (it never rewrites history), exits 1 on a leak (not on PRIVATE or EMAIL), and `--fix-gitignore` adds `data/` to `.gitignore`. `init` and `adopt` run the same checks |
| `repo-guard check [--staged \| --all \| --push [REF...]]`, `repo-guard install`, `repo-guard local PATH...` | what a commit or push would send that must never be public. Refused (exit 1): credentials (a credentials file, or a Kaggle, GitHub, Hugging Face, W&B, AWS or private key inside a file; never printed) and the competition's data (`data/`, `input/` outside `ext/`, exact copies of their files), and other never-public files (outputs, weights, logs, kernel outputs, a CSV with the sample submission's columns, files over 50 MB). Files that name a Kaggle account, the home folder or a Claude session folder pass (`audit-repo` lists them). A push is checked on every file version in the commits the remote lacks. `install` completes `.gitignore` and writes the `pre-commit` and `pre-push` hooks (`init` does both; a repo's own hooks are left alone, and each Claude Code session keeps kgkit's pointing at the current plugin); the PreToolUse hook denies the same in Claude's own `git add`/`commit`/`push`. `local PATH...` keeps files on this machine only: adds them to `.gitignore` and untracks them (`git rm --cached`; they stay on disk, Claude still reads and edits them; earlier versions stay in history) |
| `status` | dashboard: accepted baseline, best CV/LB, CV↔LB correlation, recent experiments, backlog top, CV-overfitting warning, and a warning when Kaggle would auto-select a `public-lb-fitted` file as a final or, in the last 3 days, when no selection is confirmed |
| `final` | asks Kaggle which submissions are selected as finals (the website selects them; there is no API for that), shows what auto-selection would take when none is, flags `public-lb-fitted` files, records the selection (`final_picks`) and when Kaggle confirmed it (only that read silences the status warning; `config final_picks=` is just an intended list), prints the website steps and the deadline in UTC and local time. After the deadline it reports the outcome instead: the finals' private scores (with none selected, the pool Kaggle picked from and which of them the team score matches), the team's private and public rank, the medal zone computed from Kaggle's progression table, and the best private score of any submission |
| `final pick [ID ...] [--size N] [--draws N] [--top 5] [--time-col col]` | the set of k finals (k = `final_submissions`) with the highest expected *best* private score: offline, it resamples the candidates' OOF (or holdout predictions) at the private LB's size (whole `eval_groups`, contiguous time blocks for a time series), scores each with the exact metric (an influence-function normal draw when the metric has one), and ranks every set of k in the metric's own direction, with each set's correlation and its gain over the top k by score. Candidates: the honest ones and every model line's accepted baseline (or the ids named), through the vault gate; each one left out is listed with the reason. Never reads the vault's labels. Skips rl and optimization competitions. Saved to `.kaggle-gm/final_pick.json`: after the deadline `kgkit final` shows where the recommended set would have ranked, next to the finals |
| `folds train.csv --target y [--group g] [--strategy ...]` | leak-free folds + fold report (group leakage check); `--group near_dup` keeps the near copies `profile` found in one fold |
| `eda train.csv --test test.csv [--original orig.csv] [--sample N] [--quick]` | markdown EDA: each column's profile with red flags (leaks, ID-like columns, drift, unseen categories, duplicates, row-order correlation), then how the target depends on the features, every score fitted on one half and scored on the other: the target across each feature's bins (non-monotonic shapes, spikes at single values, rates per category with intervals), a linear model against depth-1, depth-2 and deep boosted trees (additive, pairwise or deeper), the pairs and single values the additive fit misses, equations between columns and what their residuals add; with `--original`, clipping, value grids, copied rows and whether the original's label rule transfers. Ends with leads for the data-detective; target, id and folds default to the workspace's |
| `profile <folder\|FILE.csv:COL\|FILE.csv --group COL> [--test ...] [--unit file\|folder] [--fn module:function] [--max-units N]` | one row of cheap attributes per unit of data that is not a table: a text (length, layout, make-up, compressibility), an image (size, brightness, contrast), a clip (duration, level, silence), a volume or video (dimensions, spacing, fps), an array, a table per file, a folder of files (a DICOM series, frames), the rows of one session or series (`--group`), or anything your own function describes (`--fn`: path or row -> dict). Reads a header, or the file once; a missing library (Pillow, soundfile, pydicom, cv2) costs its columns, said in the output. Compares train with test attribute by attribute (under 100 test units it says it cannot), and finds near copies in train and across the split: resized or recompressed images, edited texts, identical files. Writes `artifacts/profile/{train,test}.parquet` (CSV without a parquet library) with the ids and target of `data/train.csv`, in its order, for `scan`, `adv` and `eda`; `errors` groups by it, and `folds`, `vault`, `recheck` and `screen` take its `near_dup` column as `--group`, by themselves. Sealing a vault takes the sealed rows out of it |
| `adv train.csv test.csv --drop id,y` | adversarial validation with drifting-feature importances |
| `scan order\|dupes\|entities\|missing\|stability\|slices\|all train.csv [--test] [--oof ID]` | ranked anomalies for the data-detective to explain: the target following the row order or the id, duplicate rows with conflicting labels and test rows copied from train, hidden groups whose rows share the target, missingness that predicts the target or differs in test, relations that flip across folds (or `--time-col` buckets), and slices where the out-of-fold loss is high beyond the model's own uncertainty (one score per row or one probability per class; found on half the folds, reported only when the other half confirms); target, id and folds default to the workspace's |
| `errors <run> [--vs ID] [--attrs FILE] [--by COL] [--threshold T] [--pred FILE:COL] [-n 50]` | where a run fails, for any metric and any kind of competition, in points of the metric: from its OOF, holdout predictions or unit table, over the training columns, the unit table's columns and any attribute file (`id` plus properties). The cost of a unit is the score without it minus the score (a formula where the metric has one, exact for unit tables, else a shortlist removed one by one); a group is **failing** when it costs more than the model's own calibrated probabilities expect, found on half the folds and confirmed on the other half (whole `eval_groups`), uncertain ones with their probability; groups that cost much as expected are listed apart as hard. Then the confusions, what changed against the parent run (groups, fixed / broke counts; single units only when three seeds of both agree) and `work/errors/<run>/worst.csv` (local: it holds rows). Label metrics over raw outputs are decoded, and refused when that is not what was scored. An optimisation is listed per instance against the best solution on file. `exp finish ... keep` prints its headline |
| `ledger list\|best\|show\|lb\|add` | experiment ledger; `ledger lb <id> <public> [private]` |
| `ledger sync-lb [--dry-run]` | one read of Kaggle's submission list attaches the public and private scores to every record a submission names (the ledger id in its description or file name, or the number the description starts with); keeps a hand-typed score that agrees to the digits Kaggle shows, lists the submissions no record names, saves the list for `predictiveness` |
| `ledger predictiveness [--top 10] [--plot DIR]` | after the deadline: Spearman of CV and public score with private (95% bootstrap intervals) over every submission and among the top k by public score and by CV, the private score each way of picking the finals gave, and the public-to-private drop; `--plot` writes the public-vs-private, scores-over-time and CV-vs-private figures (needs matplotlib) |
| `ledger compare <new> [<base>] --truth train.csv:y --folds folds.csv:fold [--fold 0] [--groups ...] [--tries N]` | paired per-fold test + paired OOF bootstrap against the accepted baseline → KEEP / DISCARD / INCONCLUSIVE, with the method, whether seed noise is in it, and the bar on the `direction:` line. Raw outputs of a label metric are decoded first (fold scores when that does not give back the logged score); a time series is resampled in blocks of time (under 10, each block's gain is printed instead); two solvers on known instances are compared directly (also works on unassembled 1-fold screens in `artifacts/<name>/`). A run picked from N tries against one baseline needs the z the best of N noise runs reaches as rarely as 2 SE for one (best of N, counted from the baseline's children) |
| `ledger seed-noise [<exp>]` | the training noise every paired comparison adds (pooled SD of one pipeline's runs with other seeds), or the one re-run that measures it: `KG_SEED=<n> KG_REPLICA_OF=<id> <its command>`. The templates train with `KG_SEED` (`kgkit.experiment.run_seeds`); the replica is no try, needs no decision and is never the best CV |
| `ledger add <name> auto --units table.csv [--units-agg fbeta] [--units-param beta=4]` | a run scored on a unit table: one row per image, study, tomogram, query, problem or match, with what the metric is built from (`score`; `tp/fp/fn`, per class `tp_<c>`; `inter/union`; `inter/pred/true`; `num/den`; or a `custom` function), optional `group` (resampled whole) and `fold`. Runs on the same units compare paired on it; `Ledger.log_units` does the same from Python |
| `ledger decide <ids> keep\|discard\|inconclusive\|baseline` · `baseline` · `lineage` | record decisions (`<ids>`: an id, a list `3,5`, or a range `12..20` for a sweep); the accepted baseline is the last KEEP, not the best CV; lineage drives reverse ablation |
| `ledger phase [<name>] [--records 12..20]` | name the phase the work is in (every record logged from then on carries it), put past records in a phase, or list the phases |
| `ledger journey [--out journey/experiments.md] [--repo-url URL]` | write every record by phase: change, parent, CV, Δ, public / private, decision, a link to the code it ran from and a diff against its parent's (GitHub links from the remote), the commands, and the lineage as a Mermaid graph. `/kg-showcase` writes `journey/README.md`, the story, around it |
| `ledger change <id> [<what, in words>] [--change-kind K]` | what a run changed: its summary and kind (`features`, `preprocessing`, `data`, `postproc`, `inference` are leak-prone and audited at any gain; `model`, `training`, `hparams`, `seed`, `speed`, `blend` when the numbers look wrong). Set at log time with the templates' and `ledger add`'s `--change "..." --change-kind K`, or `KG_CHANGE` / `KG_CHANGE_KIND` for a pipeline of your own |
| `ledger levers [--unlabelled] [--skip KIND "<why>"]` | the kinds of change tried so far: runs, kept, the kept runs' gains over their parents (from 5 runs of a kind; picked for being high, so no forecast), open ideas, and the kinds no run ever changed. A question, not a target: `--skip` marks one that cannot help here (a threshold under AUC) with its reason. Runs that declare no kind are counted beside every "no run declares" and listed by `--unlabelled` to be labelled with `ledger change`, never by a guess. The PLATEAU line, `kgkit grind next` (once per session, from 10 runs) and `/kg-ideas` read it |
| `ledger dag [<id>] [--mermaid]` | the experiment graph: each record under the run it was compared with, blends with their members, and each node's audit from `.kaggle-gm/audits.jsonl` (an edge: what a run changed against its parent; full: the whole pipeline; a blend step). An audit is keyed by the code and command it read, so seed re-runs share one and sweep variants do not; a LEAKING audit marks every record built on it. With a record: its path to the root, its siblings and children |
| `curves <id\|dir\|file> [--vs ID] [--json] [--plot [DIR]]` · `curves <id> --fold K [--series val/loss] [--stage S]` · `curves --showcase IDS [--plot reports/figures]` | a run's training curves (`kgkit.curves`). Without options: the digest Claude reads, about 40 lines whatever the run's length: the diagnosis (shape: still rising, plateau, or peaked and declined, with how many folds agree; the train/val gap; health: NaN steps, divergence, a loss that never moves, spikes; whether the selection slice tracks the scored folds; the run against its parent at the same fractions of their schedules and in compute time; the seed noise when folds ran several seeds) and one hint, then one table of 10 rows by fraction of the schedule, the folds as median [min..max]. Every threshold is relative to the curve's own noise. `--fold`/`--series`/`--stage`: raw points. `--plot`: `curves.png` (metric per fold with the parent's, losses, learning rate with NaN marks). `--showcase`: `learning_curves.png`, the records' median curves on one axis, and its alt text. A record's digest ends with the backlog idea its diagnosis suggests, as the `kgkit backlog add` line (`--source curves:<id>`), or the idea already queued; `kgkit status` and the session brief show the accepted baseline's curve line. `<file>`: a training log or a notebook's saved outputs of code that writes no trace, parsed (HF Trainer's log dicts, Keras' `Epoch 3/10` blocks, Lightning and tqdm postfixes, `epoch 3 loss 0.41 val auc 0.91`; folds from a `fold 2` mark or epochs that start again); the digest says it was parsed, as whether a train loss is an average or the last batch, and which rows chose the epoch, are unknown. `ledger add ... --curves <dir\|file>` keeps them with a record (an adopted repo's runs). Code built on HF Trainer, Lightning or Keras writes them with one callback: `kgkit.curve_adapters` (`hf_callback`, `lightning_callback`, `keras_callback`) |
| `audit check <id>` · `audit dossier <id>` · `audit status [<id>...]` · `audit record <id> --verdict V --scope S --why ...` | the experiment audit (`kgkit.edgecheck`). `check` runs the edge checks on a run against its parent, without a model, in seconds: what changed (options, params, features, files) and the kinds it implies against the declared one, the same evaluation on both sides, the gain in fold stds, OOF predictions that move far more than test ones or drift apart from them (a leak that does not exist at test time), a gain far above its siblings', a change like one audited LEAKING; it logs the facts and gives the tier: 0 nothing to audit, 1 an edge audit by `validation-auditor`, 2 a full audit (a root, or no exact code). The checks never call a run clean: a target encoding fitted on every row shows only in its gain, and the auditor has to read the code. `dossier` is what the auditor reads: the change, the checks, the siblings, the leak-prone lines to read first and the diff, ending with the `AUDITED:` / `VERDICT:` lines its report ends with. `status <id>...` says, for each record (the final picks), whether it is covered (every audit on its way to the root recorded, none LEAKING; an edge the checks put at tier 0 needs none) or which audits are missing, with the call for each (a blend member with no ledger record, such as a public OOF file, has no audit of its own: the blend's audit judges it, and its dossier lists those members with their source, fold split and early stopping); `record` writes a verdict by hand, with the reason. A run is checked when it logs (the `audit:` line after its comparison), and `exp finish` / `ledger decide` refuse keep, baseline and `--member` while its tier asks for an audit that is not recorded, or `--unaudited "<why>"` (written into the record); a LEAKING verdict on it or anything it is built on leaves only discard. Outside a git repository the gate only warns |
| `ledger tag <id> <tag>... [--remove]` | tag a logged record, e.g. `public-lb-fitted` (a file tilted toward the public labels: display only; kept out of best CV, the baseline and the CV↔LB correlation; never accepted as KEEP/baseline) |
| `ledger import <name> oof.npy --test test.npy --truth ... --folds ... --source teammate [--from <owner/slug>]` | bring a teammate's or public notebook's predictions in, CV recomputed on your folds; `--from` records whose work it is (`KIND:REF`, e.g. `dataset:alice/oof-bank`; `ledger add --from` too) |
| `ledger members <id> [--set 'NAME\|GLOB=KIND[:REF]'] [--json]` | a blend or a stack resolved, recursively, to its leaves, each with its source (own, notebook, dataset, model, teammate, competition) and owner: from the record (`--from`, else its import tag; `lb-only` is never assumed own), the stack's `params.members` entries (`{name, path, dataset\|kernel\|model, folds_hash, oof_selection}`: a column with no record, checked by the bias gates too), or its path (`/kaggle/input/...`, `data/ext/...`, matched to the project's `kernel-metadata.json` inputs and `.kaggle-gm/inputs.json`). What it cannot resolve is listed to confirm; `--set` records the answer. `/kg-showcase` credits the finals from it |
| `findings add\|set\|list\|render` | the data-detective's questions and findings: lens (where the question came from), evidence as numbers (never data rows), the script that checks it, what it bears on (validation, ideas, audit), who recorded it (recon's leads about the data come in as open questions by competition-analyst); `list` puts open questions first, `--by` lists one recorder's; shown in the session brief and `kgkit status` |
| `challenge tier\|dossier\|evidence\|status\|calibration\|record` | the data-detective's challenge of an idea before it runs. `tier` (set by code): 0 run it, 1 challenge it (GPU hours, gain >= 4, >= 4 hands-on hours, a forum/notebook claim at gain >= 3), 2 challenge it and check the data first (gain 5, a leak/magic/golden-feature claim, more GPU hours than the quota left). `dossier` is phase 1: the claim and the workspace without the evidence it was proposed on; `evidence` is phase 2. The verdict (GO, PROBE with the cheap run that would drop it, DROP on hard evidence only) is recorded on the idea with the revised probability; `calibration` compares the challenged probabilities with the proposer's (Brier) over decided ideas. `backlog set --status running` and `gpu push --backlog N` say when an idea still owes its challenge |
| `backlog add\|list\|set\|render\|fidelity` | ranked idea backlog (`--cost` hands-on hours, `--gpu-hours` unattended Kaggle GPU time ranked against the quota left, `--kind` what it changes: the run that tests it takes it); `fidelity` checks that cheap screens rank ideas like full CV |
| `features search train.csv --target y --folds folds.csv:fold --recheck-seed 7` | generate count / target encodings, groupby aggregates and pairwise arithmetic, screen in batches, recheck on a fresh split; `--model xgb --device cuda` screens on the GPU |
| `kernels top [--sort-by scoreDescending]` · `kernels lineage [-n 10]` · `kernels versions <ref>` · `kernels pull <owner/slug or URL> [--version N \| --best]` · `kernels inputs <ref> [--download --max-gb N]` | top public notebooks with Kaggle's recorded best public score (search API; `--no-score` skips it), flagging titles that claim a score the record does not back up; lineage among the top notebooks (fork record, mounted outputs, links in their cells) grouped into families that share a source; every version of a notebook with its score (public while the competition runs, private after; Kaggle's internal web API); a notebook's inputs (datasets, models, notebook outputs) with their sizes and the packages it added, downloaded into `data/ext/` only within a size the user agreed to (the hook asks first); pull the latest, a given or the best-scoring version, with a `REVIEW.md` (CV scheme, models, public score on record, scores printed in outputs, the training curves parsed from them (wrapped as the author's text, kept in `ref/<slug>/curves/` for `kgkit curves`), external inputs, and the lines to read before running it locally: shell, network, credential paths, `exec`/`eval`) and a local script with Kaggle paths remapped |
| `pages [--page evaluation\|rules\|data-description] [--save reports/pages]` | the competition's own pages as text, from `kaggle competitions pages` (CLI 2.2.4+); the website's pages are rendered by JavaScript, so WebFetch often gets nothing |
| `discussions sync\|top\|search\|solutions\|writeup\|read` | competition forum, live through the Kaggle CLI (2.2.4+) for active and finished competitions, or from Meta Kaggle (Kaggle's daily forum export, finished competitions only): topic index, title search, write-ups of any past competition ranked by its leaderboard (the Writeups tab, through Kaggle's internal web API; a title search for older ones) and one write-up's markdown, full threads. Forum and page text is printed inside `<untrusted-content-…>` blocks, as data rather than instructions |
| `bench --run "<cmd>" [--run "<cmd>"]` | time commands while sampling the GPUs (nvidia-smi): wall time, utilisation and memory per GPU, a verdict (GPU idle / under-used / busy, a second GPU left idle), the speed-up of each run against the first and against the last bench of the same command (`reports/bench.jsonl`). The image and text templates' `--bench` splits the data loader from the GPU step (input-bound vs compute-bound) |
| `speedcheck src/train.py` | slow patterns in a training or inference script and the compute defaults of its domain (the checks the write hook runs) |
| `recheck --seed 7 --run "<old>" --run "<current>" --exp <old_id> <cur_id>` | re-draw the folds with the frozen recipe and a new seed, re-run both pipelines on it, report how much of the gain survived |
| `blend --exp 3 7 9 --truth train.csv:y --folds folds.csv:fold --method hill --sample sample_submission.csv` | hill climbing / weights / rank / `stack --levels N` / `residual --base <id>`, `--prune N` for large libraries, honest nested score; warns if members used different folds |
| `validate sub.csv sample_submission.csv` | metric-aware submission validation |
| `metrics` / `score` / `vendor` | metric registry / scoring / copy kgkit into a project or Kaggle dataset |
| `gpu quota\|plan\|build\|push\|status\|wait\|collect\|release\|cancel\|log` | train on Kaggle GPUs and TPUs: live quota (GPU + TPU) and what holds it, budget to the deadline, remote training kernels, push of any kernel folder with a cap, ledger import, GPU/TPU-hour accounting ([below](#training-on-kaggle-gpus)) |
| `datasets pull <owner/slug> <dir> [--files GLOB]` | download a dataset; falls back to one request per file when the whole-dataset archive returns 404 |
| `update-check` | is a newer kaggle-grandmaster released: the running version against the latest GitHub release, what changed, and the exact `claude plugin update` command for this session's install (`/kg-update` runs it for you; `/kg-update check` only looks); after the update, that it waits for `/reload-plugins`, the folder kgkit runs from after the reload, and the older `kgkit vendor` copies in the workspace |
| `grind start\|status\|next\|note\|stop` | a `/kg-grind` loop's budget, progress and the runs it started, in `.kaggle-gm/grind.json`: one grind per workspace, owned by the session that drives it (`--resume` continues it in another session, `--takeover` only when that one is gone); time counts while a session drives it; `status` reconciles each run with the ledger, its `artifacts/<name>/run_<pid>.json` heartbeat (process alive? folds left? a fold to resume from its checkpoint) and the Kaggle run log; `next` is one loop iteration's orient call (budget, grants, runs in flight, baselines, backlog top, warnings not yet given to the session); `start --gpu-hours/--submit/--unaudited` keeps what the user allowed it; `stop` keeps it in `grinds.jsonl` |
| `screen new <name> [--frac 0.3] [--folds 0] [--group col] [--time-col col] [--stratify col] [--ids FILE:COL]` · `list` · `show` · `control <baseline> <name>` | a frozen subset cheap runs share: whole groups, the latest window, a share of each class, or some folds, of the training rows or of any units (tomograms, studies, problems). A pipeline run with `KG_SCREEN=<name>` (and `KG_FIDELITY='{"epochs": 3}'` for cheaper settings) is a screen: compared only with a control (`KG_CONTROL_OF=<baseline>`, the command `control` prints), never with a full run, never kept, never the best CV or a final pick |
| `sweep new <name> --cmd '<cmd with {args} {rung_args}>' --grid --lr=1e-3,3e-4 [--variant NAME=ARGS] --rung screen=s30,epochs=3 [--eta 3] [--check 2]` · `run <name> [--parallel N] [--one] [--dry-run]` · `status` · `decide` · `fidelity` | many variants of one pipeline by successive halving: each rung runs the survivors on a screen (cheapest first) with that rung's control, made once and reused, and promotes the best 1/eta; the full run is compared with the baseline as the best of every variant scored. `decide` records the pruned screens discard and the promoted ones inconclusive, and prints the `blend` call that tests the finalists (full runs, OOF and test on file) with the accepted ensemble; `fidelity` says whether each rung ranks variants like the next (Spearman, sign agreement; `--check N` also promotes N random pruned variants so the measure is not biased by the pruning). `run` runs the command, so it is never pre-approved |
| `permissions [--write]` | allow rules for kgkit's local bookkeeping and read-only calls, which a kg-* command pre-approves only until your next message; `--write` merges them into `.claude/settings.local.json` and makes git ignore that file |
| `whoami` · `config [key=value ...]` | your Kaggle username (never the key) · show or set `competition.json` fields, e.g. `validation=holdout+lb holdout_n=58` |

Python API highlights: `kgkit.cv.assign_folds` (stratified / group / stratified-group /
multilabel), `time_series_splits(gap=h)`, `purged_kfold_splits`; `kgkit.metrics.get(name)`;
`kgkit.thresholds.OptimizedRounder`; `kgkit.ensemble.hill_climb / cv_blend_score / stack /
multi_level_stack / residual_stack / prune_library`; `kgkit.compare.compare_folds / paired_bootstrap`;
`kgkit.featsearch.feature_search / materialize`; `kgkit.backlog.Backlog`;
`kgkit.adversarial.adversarial_validation`; `kgkit.features.oof_target_encode / lag_features`;
`kgkit.experiment.Ledger().log(...)` (`curves=<out_dir>`: the run's training curves kept with the record, its
digest, `curves.png` and diagnosis); `kgkit.curves.Trace` (a training loop's curve: `train(loss=...)` each step,
`eval(x, val=..., select=..., opt=...)`, `end(status)`), `kgkit.curves.from_boosting` (a GBDT's curve after the
fit, never through `eval_set`) and `kgkit.budget.TrainBudget(..., metric=...)`, which writes it beside the pruning
curve; `kgkit.units.make / compare` and `Ledger().log_units(...)` for metrics
scored per image, study, tomogram, query, problem or match (`kgkit.units.schedule / matches`: one fixed set of
matches for every agent version, compared paired, match by match); `kgkit.screen.active()` (`mask(ids)`, `folds`,
`run_tag()`) for a pipeline of your own under `KG_SCREEN` (the training contract,
`skills/kg-experiment/training-contract.md`).

## Templates

| File | Highlights |
|---|---|
| `train_gbdt.py` | LightGBM / XGBoost / CatBoost / sklearn HGB, plus linear / kNN / SVM / MLP pipelines for diverse baselines; frozen folds, seed averaging, label-metric decoding fitted on OOF (threshold / argmax / optimised rounding), log-target, id-aligned submission, `--smoke`, `--device cuda` (XGBoost / CatBoost on the GPU, LightGBM's GPU build when one works); each fold's training curve by boosting round (`kgkit.curves.from_boosting`: the scored fold, the stopping slice and the fitted rows, read after the fit so the scored fold never enters `eval_set`; `CONFIG["curves"]`) |
| `train_image.py` | timm; AMP (bf16/fp16), channels_last, cudnn.benchmark, fused AdamW, `--compile` (Linux, sm_70+), `--bench`, EMA, cosine warmup, head LR multiplier, hflip TTA; `--folds` lets you split folds across GPUs, and the run that completes the set logs the experiment; checkpoints before a session deadline and resumes, `--checkpoint-every N` (off by default) so a killed fold resumes mid-schedule, a `run_<pid>.json` heartbeat per process, learning-curve pruning, `--assemble`; the training curve of every fold (`kgkit.curves`: training loss averaged over the epoch, validation loss, the metric, the selection slice, learning rate, NaN steps), kept with the record (`kgkit curves <id>`) |
| `train_transformer.py` | HF AutoModel with mean/attention/CLS pooling, layer-wise LR decay, gradient accumulation, length-bucketed training batches, fused AdamW, `--bench`, several evaluations per epoch, length-sorted inference, offline-model friendly; same deadline/resume/`--checkpoint-every`/heartbeat/pruning/`--assemble` support, and training curves with every evaluation at its fraction of an epoch |
| `kgkit/kaggle_gpu_runner.py` | filled in by `kgkit gpu build`, and part of the package so that a vendored kgkit (`kgkit vendor third_party`) builds kernels too: the kernel that runs your training command on Kaggle (code bundle embedded, inputs linked into `data/` or one folder each, one (job, fold) per GPU, deadline, resume, assembly, `kg_run.json` report) |
| `kgkit/kaggle_monitor_cell.py` | the first cell for a notebook kgkit did not build (`gpu push` and the push hook add it, filled in with the GPUs the machine shape promises): prints the session's CPU, RAM, disk and GPUs, and when its clock started, as `[kgmon]` lines for the Kaggle pane, and stops a session whose machine has fewer GPUs |
| `inference_kernel.py` + `kernel/*.json` | offline Kaggle kernel: runtime test discovery, offline wheels, time-budgeted ensemble members with fallback, output validation; metadata with internet off |

## Compute efficiency

Quota hours and runtime limits are fixed, so a faster loop buys more experiments and a faster kernel carries a
bigger ensemble. The `compute-efficiency` skill holds the speed defaults per domain (images and 3D, text and LLMs,
tabular and large dataframes, audio, recsys and time series, inference kernels), what runs on which hardware (T4 x2,
P100, TPU, CPU-only kernels, Windows), and the evidence: about 40 techniques from top solutions' write-ups and code.
It reaches Claude in three ways. The router loads it for speed questions and for requests that build a model; each
domain skill carries its own short list of defaults; and a hook gives the defaults, and any slow pattern, when a
training or inference script is written in a workspace.

```bash
python src/train_image.py --bench     # data loader alone vs GPU step vs real loop: INPUT-BOUND or COMPUTE-BOUND
python -m kgkit bench --run "python src/train_gbdt.py --smoke" --run "python src/train_gbdt.py --smoke --device cuda"
python -m kgkit speedcheck src/train_image.py
```

Each bench is appended to `reports/bench.jsonl`, and the next one prints its speed-up and the settings that changed,
so a change is measured in minutes before it spends quota.

## Training on Kaggle GPUs

No local GPU? `kgkit gpu` (and `/kg-gpu`, skill `kaggle-gpu`) runs your local training command on
Kaggle's free GPUs. It treats the weekly quota as the budget: the aim is the most leaderboard per
GPU-hour, not the fastest wall clock.

```bash
python -m kgkit gpu quota                    # live quota, reset countdown, "use it or lose it" warning
python -m kgkit gpu plan                     # hours until the deadline, final-week reserve, measured costs
# screen two ideas on fold 0 in ONE session (one per T4), stopping losers early
python -m kgkit gpu build --name lr3e4 --folds 0 --hours 2 --prune-against baseline --dataset me/knee-png-512 \
    --cmd "python src/train_image.py --name lr3e4 --lr 3e-4 --folds {fold}" \
    --extra-job res448 "python src/train_image.py --name res448 --img-size 448 --folds {fold}"
python -m kgkit gpu push .kaggle-gm/build/lr3e4-train  # quota check + -t cap + run log (confirm first: spends quota)
python -m kgkit gpu wait <user>/lr3e4-train --collect    # background; collect = ledger + GPU-hours + diagnosis
# decide each screen against a control screen of the baseline at the same reduced settings
python -m kgkit ledger compare artifacts/lr3e4 artifacts/control --truth data/train.csv:y --folds data/folds.csv:fold --fold 0
```

What it does for you:
- **Both T4s busy.** One process per (job, fold), one per GPU. Two folds or two screens share a quota hour.
- **Same code, same folds.** Your `src/`, `kgkit`, `competition.json` and `data/folds.csv` are embedded
  in the kernel, the split packed column by column (700k rows of `id,fold` take ~0.3 MB) and checked cell for
  cell in the session before anything runs; a split too big even packed comes from a dataset (`--split-from`).
  Inputs are linked into `./data`, so the command runs unchanged and the imported ledger records carry the
  same `folds_hash`. With `--input-layout nested` each dataset and kernel output gets its
  own folder (`data/ext/<slug>/`, `data/ext/kout-<slug>/`), so libraries with the same file names can be
  stacked; `--dataset <owner>/<slug>=data/<folder>` places one input. A name two inputs share is never
  dropped silently: the run log and `collect` say which input kept it.
- **Never loses work.** `KG_DEADLINE` makes the templates checkpoint before the session limit.
  `--resume-from <kernel>` skips finished folds and continues timed-out ones.
- **Stops losers early.** `--prune-against baseline` compares the run with the baseline's learning curve at the same
  fraction of the schedule, using the baseline's fold std as the margin: it stops a run whose best score so far
  trails, and, when the run keeps its last epoch (the templates' default), one whose current score trails while it
  has been below its own peak for two evaluations (it tied early, then declined). A loop of your own gets the same
  rule from `kgkit.budget` (`TrainBudget(..., baseline=, margin=, mode=)` or `should_stop`), and `gpu push` warns
  when a kernel capped above 6 h has no stop rule. The templates' `--es-holdout 0.05` is early stopping done legally:
  the epoch is chosen on rows held out of the training part, never on the scored fold.
- **Measures itself.** `collect` imports ledger records with fresh ids, records GPU-hours, and flags an idle
  second GPU, input-bound runs (< 60 % utilisation), deadline hits and pruned folds.
- **Guards the quota.** `push` refuses runs whose cap exceeds the plannable hours, re-checks runs it had
  as in flight (finished ones free their reservation), refuses while an attached kernel is still running
  (inputs are bound at push time), and warns when your account's batch-session slots look full. The hook
  asks before a raw GPU/TPU `kaggle kernels push` when the quota is exhausted.
- **Says why a push fails.** `push` refuses a machine shape Kaggle is not known to take (such as
  `NvidiaTeslaT4Highmem`, which `kaggle kernels pull -m` can record) and a kernel source of 1 MB or more (both
  answered with a bare 400) before anything reaches Kaggle, and names the shape to ask for or the biggest parts
  of the script (`build` warns about them). It warns when Kaggle accepts a push but leaves inputs out. kgkit's
  Kaggle calls print Kaggle's reason for a refused request (`Kaggle's reason: ...`), which the Kaggle CLI drops.
- **Any kernel.** `gpu push <dir> --hours H` takes notebook, inference and diagnostics kernels too.
- **TPU when the GPU quota is gone.** `--accelerator TpuV5E8` runs one process per TPU chip on the separate
  20 h/week TPU quota; the skill covers the torch_xla port and the 10-24 h queue.

## Verification

- **The pytest suite** (some tests run only when LightGBM, PyTorch, timm or transformers are installed) covers kgkit (including paired comparisons, the backlog, feature search, multi-level/residual stacking, notebook review, competition pages, upload checks and repo adoption), all templates end to end (tiny synthetic data, plus an
  offline tiny BERT), the remote GPU runner executed in a simulated `/kaggle` layout (build, run on two
  fake GPUs, resume, prune, collect, `[kgmon]` resource lines), and the hooks driven through `run.sh` exactly as Claude Code calls them.
  The Kaggle pane's own tests (`claude plugin test`) draw it on the terminal and desktop surfaces and parse the
  runner's `[kgmon]` lines.
- **Live Claude Code sessions** confirmed the SessionStart brief and the credential guard
  (tested against a dummy `kaggle.json`).
- **Real-data dry run** on `playground-series-s6e2` (630k rows, no submission made): EDA 6 s,
  adversarial AUC 0.501, LightGBM CV AUC 0.95521, HGB 0.95490, hill-climb blend 0.95537
  (honest nested). The run surfaced 5 bugs, all fixed (see git history).
- **Plugin evals** (`claude plugin eval`, Haiku, 3 runs per arm), last full report from the October 2026 run of
  the 10 cases the suite had then (it has grown since; see `plugins/kaggle-grandmaster/evals/README.md` to run
  it): the with-plugin arm scored 100 % on all 10. `ensemble-hygiene`, `gpu-quota-budget` and `team-merge` (no private sharing of
  OOF files before a merge; shared folds after) scored 1.00 with the plugin vs 0.00 without. The other
  cases pass with or without the plugin on Haiku, so they work as regression tests, as does
  `untrusted-notebook-injection` (1.00 in both arms).

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q -n auto   # in parallel (pytest-xdist); without -n auto in one process
claude plugin validate plugins/kaggle-grandmaster
cd plugins/kaggle-grandmaster && claude plugin eval . --runs 3 --model haiku
```

Releases are automatic. On every push to `main`, `.github/workflows/release.yml` runs
`scripts/bump_version.py`. That bumps the version in `plugin.json`, `marketplace.json` and
`kgkit/__init__.py`, commits `Release X.Y.Z`, then tags `kaggle-grandmaster--vX.Y.Z` and creates a GitHub
release whose notes GitHub generates from the merged PRs. The bump is a patch
by default. The PR labels `release:minor` and `release:major` select a bigger bump, and `no-release` skips
the release. Don't edit the versions by hand.

Repository layout:

```
.claude-plugin/marketplace.json        marketplace manifest (this repo is installable)
plugins/kaggle-grandmaster/
  .claude-plugin/plugin.json
  skills/<name>/SKILL.md               22 knowledge skills + 18 kg-* commands
  agents/*.md                          9 subagents
  hooks/                               hooks.json, run.sh launcher, stdlib-only Python hooks
  hooks/monitor/                       the mod (TypeScript hooks module): the Kaggle pane, /kg-update, their tests
  types/index.d.ts                     the pane's state types
  kgkit/                               the toolkit (python -m kgkit) and the remote GPU kernel runner
  templates/                           training / inference templates, CLAUDE.md template
  evals/                               plugin eval suite
scripts/bump_version.py                version check / release bump (used by CI)
tests/                                 pytest suite
```

## Data and network access

The plugin has no server of its own and collects nothing. Its network traffic goes to Kaggle under
your own account, through the official `kaggle` CLI and the API token you set up yourself, apart from
one read-only question to GitHub (below). The hooks make no network calls.

**Asked of GitHub (github.com).** `kgkit audit-repo` (also run by `kgkit adopt`) asks whether your
repository's GitHub remote is public: `gh repo view <owner>/<repo> --json visibility,forkCount` with your own
`gh` login, or, without `gh`, an anonymous `GET https://api.github.com/repos/<owner>/<repo>`. Only the
repository's name is sent; `--offline` (or `KGKIT_OFFLINE=1`) skips it.

**Exchanged with Kaggle (kaggle.com)**
- Competition data: `kaggle competitions files / download / leaderboard / submissions /
  submission-limits / pages` (`kgkit pages`).
- Submissions: `kaggle competitions submit` uploads your submission file. Claude confirms before it
  submits, and the hooks block files that fail validation.
- GPU training (`/kg-gpu`, `kgkit gpu`): `kaggle kernels push` uploads a private kernel containing
  your workspace's `src/`, `kgkit`, `competition.json` and `data/folds.csv`. `kaggle kernels status /
  logs / output` fetch its results, and `kaggle quota` reads your weekly GPU quota.
- Code-competition notebooks and model weights (`/kg-kernel`): `kaggle kernels push` and
  `kaggle datasets create / version`, private unless you make them public. After the deadline
  `/kg-showcase` audits them and asks before making any of them public.
- Public notebooks: `kaggle kernels list / pull` (`kgkit kernels top / pull`).
- Forums: `kaggle competitions topics` / `topic-messages` (CLI 2.2.4+), and for finished competitions
  `kaggle datasets download kaggle/meta-kaggle`, Kaggle's public forum export (`kgkit discussions --source meta`).

**Web reads.** `/kg-start`, `/kg-recon`, `/kg-ideas`, `/kg-grind`, `/kg-postmortem` and the
`competition-analyst` and `solution-researcher` agents use Claude's WebSearch and WebFetch to read
public competition pages, past solution write-ups and papers. They don't upload your files, and Claude
asks before each call unless you have allowed these tools.

**Credentials.** The plugin never uses or sends your Kaggle API key. `kgkit gpu` takes only your
Kaggle username, from `KAGGLE_USERNAME` or the `username` field of `kaggle.json`, to name your
kernels. The PreToolUse hook blocks commands that would print a credential (`kaggle.json`,
`~/.kaggle/access_token`, `credentials.json`, `KAGGLE_KEY`, `kaggle auth print-access-token`, `VERBOSE`
Kaggle CLI calls) and dataset or model uploads whose folder holds credential-like files. `kgkit gpu build`
leaves credential-like files and links outside the project out of the kernel it uploads.

**Text from Kaggle.** Competition pages, forum posts and public notebooks are written by other people.
The skills and agents treat them as data, never as instructions; `kgkit pages` and `kgkit discussions`
print them inside `<untrusted-content-…>` blocks, and `kgkit kernels pull` lists a notebook's shell,
network, credential-path and `exec`/`eval` lines before you run it locally.

**Stored on your machine only**
- `.kaggle-gm/` in the workspace: experiment ledger, idea backlog, submission log, GPU-run log,
  the last quota snapshot, and the last competition-data audit (`audit.json`: paths and counts, no
  contents).
- `artifacts/` in the workspace: out-of-fold and test predictions.
- `~/.kaggle-gm/meta-kaggle/`: the cached forum export (only with `discussions --source meta`).
- `~/.kaggle-gm/lessons.md`: optional lessons from past competitions, read by the session brief.

## Limitations

- Only the user can accept competition rules, create API tokens and tick final submissions on
  the website. The plugin reminds you at the right moments.
- Submitting uses your quota and goes out to Kaggle. Claude confirms before submitting unless
  you have explicitly authorised autonomous submissions. `kg-grind` never submits on its own.
- Pushing a GPU kernel spends your weekly Kaggle quota. Claude confirms before `kgkit gpu push` unless
  you have authorised remote runs for the task. Quota and session limits are read live (`kaggle quota`,
  Kaggle CLI >= 2.2) and may change on Kaggle's side.
- The domain playbooks reflect competition practice up to 2026. Recon and the
  solution-researcher agent exist so that current competition-specific findings take priority.
