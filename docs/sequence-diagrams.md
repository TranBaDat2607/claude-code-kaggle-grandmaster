# Kaggle Grandmaster: sequence diagrams

How the plugin's parts talk to each other over a competition. The [overview](#overview-a-competition-end-to-end) is
the whole run on one page. Each section after it zooms into one subflow with the hooks, `kgkit` commands and files
involved. The [reference](reference.md) has the detail behind each step.

Participants used throughout:

| Name | What it is |
|---|---|
| User | The person at the Claude Code prompt (and on kaggle.com for the final selection) |
| Claude | The main Claude Code session |
| Hooks | `plugins/kaggle-grandmaster/hooks/*.py`, started through `hooks/run.sh` (standard library only, fail open) |
| Skills | `kg-*` slash commands and knowledge skills under `skills/` |
| Agents | Subagents under `agents/` (`validation-auditor`, `experiment-runner`, `competition-analyst`, ...) |
| kgkit | The toolkit, run as `kgkit <cmd>` through `bin/kgkit` |
| WS | The competition workspace: `.kaggle-gm/` (state, ledger, GPU log, audits), `data/`, `artifacts/`, `subs/` |
| Vault | `~/.kaggle-gm/vault/`: the sealed rows whose labels the agent never reads |
| Kaggle | Kaggle's API, reached through the Kaggle CLI (and `/api/i` for a few reads) |
| Kernel | A Kaggle notebook session running `kgkit/kaggle_gpu_runner.py` |
| Pane | The TypeScript hooks module `hooks/monitor/` behind `/kaggle-monitor` and `/kg-update` |

In the diagrams, `{id}`, `{slug}` and the like are placeholders (Mermaid would drop text in angle brackets). A hook
that lets a command through emits no decision: the normal permission flow then runs.

Contents:

1. [Overview: a competition end to end](#overview-a-competition-end-to-end)
2. [Session start and prompt routing](#1-session-start-and-prompt-routing)
3. [Tool-call guards](#2-tool-call-guards)
4. [Bootstrap: `/kg-start`](#3-bootstrap-kg-start)
5. [One experiment and its audit: `/kg-experiment`](#4-one-experiment-and-its-audit-kg-experiment)
6. [Training on Kaggle GPUs: `/kg-gpu`](#5-training-on-kaggle-gpus-kg-gpu)
7. [Submitting: `/kg-submit`](#6-submitting-kg-submit)
8. [The autonomous loop: `/kg-grind`](#7-the-autonomous-loop-kg-grind)
9. [Final selection and the vault: `/kg-final`](#8-final-selection-and-the-vault-kg-final)
10. [The Kaggle pane: `/kaggle-monitor`](#9-the-kaggle-pane-kaggle-monitor)
11. [Commit and push guard](#10-commit-and-push-guard)

## Overview: a competition end to end

```mermaid
sequenceDiagram
    actor User
    participant Claude
    participant Hooks
    participant Agents
    participant kgkit
    participant WS as Workspace
    participant Vault
    participant Kaggle
    participant Kernel as Kaggle kernel
    participant Pane as Kaggle pane

    rect rgba(128,128,128,0.08)
    Note over User,Pane: Session start
    User->>Claude: open Claude Code in the workspace
    Claude->>Hooks: SessionStart (session_start.py)
    Hooks->>WS: read state, ledger, backlog, submissions, audits
    Hooks-->>Claude: KGKIT_HOME env + status brief (deadline, baseline, CV/LB, top ideas)
    Pane->>Kaggle: poll quota per account (kernels and submissions while shown or live)
    end

    rect rgba(128,128,128,0.08)
    Note over User,Pane: Bootstrap (/kg-start)
    User->>Claude: /kg-start {slug}
    Claude->>Agents: competition-analyst (recon)
    Claude->>Kaggle: kaggle competitions download
    Claude->>kgkit: init, eda, folds --vault 0.1
    kgkit->>WS: competition.json, .gitignore, git hooks, folds.csv
    kgkit->>Vault: seal ~10% of labelled rows
    Claude->>WS: run the baseline template (logs to the ledger)
    Claude->>Agents: validation-auditor (full audit of the root)
    Agents-->>Hooks: SubagentStop (audit_stop.py records verdict)
    Claude->>kgkit: ledger decide {id} baseline
    end

    rect rgba(128,128,128,0.08)
    Note over User,Pane: Experiment loop (/kg-experiment, /kg-gpu, /kg-grind)
    User->>Claude: "write a training script for the image model"
    Claude->>Hooks: UserPromptSubmit (prompt_router.py)
    Hooks-->>Claude: load skills compute-efficiency, computer-vision
    Claude->>WS: edit src/train.py
    Claude->>Hooks: PostToolUse Write (post_write.py)
    Hooks-->>Claude: compute defaults for model code
    Claude->>kgkit: gpu build + gpu push
    kgkit->>Kaggle: kernels push (best-fit account, quota checked)
    Kaggle->>Kernel: start session
    Kernel-->>Pane: [kgmon] lines from the runner in the live log
    Claude->>kgkit: gpu wait --collect
    kgkit->>Kaggle: kernels output
    kgkit->>WS: import ledger records, OOF + test preds, GPU hours
    Claude->>kgkit: audit check {id} (paired comparison + audit tier)
    opt tier 1 or 2
        Claude->>Agents: validation-auditor on the dossier
        Agents-->>Hooks: SubagentStop records CLEAN / SUSPICIOUS / LEAKING
    end
    Claude->>kgkit: exp finish {id} keep|discard
    kgkit->>WS: decision, new baseline, backlog result
    end

    rect rgba(128,128,128,0.08)
    Note over User,Pane: Submission (/kg-submit)
    Claude->>Hooks: PreToolUse Bash: kaggle competitions submit
    Hooks->>WS: validate file, repeat check, account, daily budget
    Hooks-->>Claude: deny, ask the user, or no output
    Claude->>Kaggle: competitions submit
    Claude->>Hooks: PostToolUse (post_tool.py)
    Hooks->>WS: log submission (SHA-256, left today)
    Pane->>Kaggle: poll submissions while one is PENDING
    Pane-->>User: toast "Submission scored 0.912"
    end

    rect rgba(128,128,128,0.08)
    Note over User,Pane: Finals (/kg-final)
    Claude->>kgkit: final pick, audit status, vault check
    kgkit->>Vault: PASS / FAIL only
    Claude->>kgkit: final
    kgkit->>Kaggle: which submissions are selected
    kgkit-->>Claude: selection, deadline, website steps
    Claude-->>User: select the picks on kaggle.com before the deadline
    end

    Claude->>Hooks: Stop (audit_stop.py)
    Hooks->>WS: any run logged this session that owes its audit?
    Hooks-->>Claude: hold the turn once if so
```

## 1. Session start and prompt routing

`SessionStart` runs once per session (and again after a compaction). `UserPromptSubmit` runs on every prompt. The
router exists because skill descriptions alone rarely make the model load a skill (measured with
`scripts/router_ab.py`).

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CC as Claude Code
    participant SS as session_start.py
    participant PR as prompt_router.py
    participant Tmp as Temp dir
    participant WS as Workspace
    participant Claude

    User->>CC: start session
    CC->>SS: SessionStart payload
    SS->>CC: append export KGKIT_HOME=... to CLAUDE_ENV_FILE
    SS->>Tmp: mark session start (for the audit backstop)
    SS->>SS: line: kgkit is a command on the Bash tool's PATH
    opt source is compact
        SS->>Tmp: clear the router's seen-skills file
        SS->>SS: line: load the skills the task needs again
    end
    alt inside a competition workspace
        SS->>WS: refresh the git hooks (they follow kgkit after an update)
        SS->>WS: read state, ledger, backlog, submissions, audits, vault, progress
        SS-->>CC: additionalContext: PATH line + status brief (deadline, baseline, CV-LB, recent runs, ideas, lessons)
    else repo with signs of Kaggle work
        SS-->>CC: additionalContext: PATH line + point at /kg-adopt
    else anywhere else
        SS-->>CC: additionalContext: PATH line + start one with /kg-start
    end

    User->>CC: prompt
    CC->>PR: UserPromptSubmit payload
    opt workspace with a running competition and the prompt names a public-LB rank or score
        PR->>WS: read state, progress
        PR->>PR: note: what a public-LB fitted gain is worth, the honest target (once per session)
    end
    alt slash command or harness-injected text
        PR-->>CC: only the goal note, if any
    else no Kaggle signal and not in a workspace
        PR-->>CC: no output
    else Kaggle vocabulary, or typed in a workspace
        PR->>PR: match routes (SITUATION, domain, BUILD, speed) to at most 3 skills
        PR->>Tmp: drop skills already suggested this session
        opt a slash-only command fits (HINTS: kg-showcase, kg-update, kaggle-monitor)
            PR->>PR: line: suggest the command to the user
        end
        opt deadline day, fewer finals selected than allowed
            PR->>PR: line: how many finals are selected
        end
        PR-->>CC: additionalContext: load skills X, Y first (+ goal note)
    end
    CC->>Claude: prompt + context
    Claude->>CC: Skill(X), Skill(Y), then answer
```

## 2. Tool-call guards

Every Bash/PowerShell and file-tool call passes `hooks/run.sh`, which exits before starting Python unless the
call could matter (it mentions kaggle or a submit, a git add/commit/push, a vault path, a `.py` file...). Hooks
exit 0 on any internal error, so a broken hook never blocks the user. In `pre_tool.py` the first check that
decides ends the run, in the order drawn.

```mermaid
sequenceDiagram
    autonumber
    participant Claude
    participant CC as Claude Code
    participant Run as run.sh
    participant Pre as pre_tool.py
    participant PF as pre_file.py
    participant Tool as Bash / file tool
    participant Post as post_tool.py
    participant PW as post_write.py
    participant WS as Workspace

    Claude->>CC: tool call
    alt Bash or PowerShell
        CC->>Run: PreToolUse payload
        alt command mentions nothing relevant
            Run-->>CC: exit 0 (no Python started)
        else
            Run->>Pre: payload
            Pre->>Pre: 1. prints credentials? names the vault? (deny)
            Pre->>WS: 2. each kernels push: add the [kgmon] monitor cell to the kernel's .py / .ipynb
            Pre->>Pre: 3. kgkit kernels inputs --download (ask, naming --max-gb)
            Pre->>WS: 4. git add / commit / push: repoguard (deny credentials and data, ask other never-public files)
            Pre->>WS: 5. dataset/model upload holding credential files (deny)
            Pre->>WS: 6. each GPU/TPU kernels push: cached weekly quota (ask)
            Pre->>WS: 7. each competitions submit: invalid file (deny), repeat SHA, other account, daily budget (ask)
            Pre-->>CC: deny / ask / no decision (+ a note on what changed)
        end
    else Read, Grep, Glob, Edit, Write, NotebookEdit
        CC->>Run: PreToolUse payload
        Run->>PF: only if the path could be in the vault
        PF-->>CC: deny a path inside ~/.kaggle-gm/vault/
    end

    CC->>Tool: run (if not denied, and approved when asked)
    Tool-->>CC: result

    alt Bash or PowerShell
        CC->>Run: PostToolUse payload
        Run->>Post: kaggle/submit output, or a .log/.out file written
        Post->>WS: log each submit Kaggle replied to (file SHA-256, left today)
        Post->>WS: log each GPU/TPU push in the GPU-hour log (pending if backgrounded)
        Post-->>CC: notes: fetch the score, push refused and why, CLI silent failure, logs go in work/
    else Write or Edit of a .py or CLAUDE.md
        CC->>Run: PostToolUse payload
        Run->>PW: payload
        PW->>WS: model code in a competition workspace?
        PW-->>CC: compute defaults once per session (AMP, workers, batch size), journal size warning
    end
    CC-->>Claude: result + additionalContext
```

## 3. Bootstrap: `/kg-start`

From a competition slug to a validated first submission file and an audited baseline.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant CA as competition-analyst
    participant VA as validation-auditor
    participant AS as audit_stop.py
    participant kgkit
    participant WS as Workspace
    participant Vault
    participant Kaggle

    User->>Claude: /kg-start {slug}
    Claude->>Kaggle: kaggle --version, competitions files {slug} (auth + rules accepted?)
    Claude->>WS: git init if not a repo
    Claude->>kgkit: permissions (offer --write once)
    par recon
        Claude->>CA: research {slug}
        CA->>Kaggle: overview, metric, rules, timeline, top notebooks, discussions
        CA->>WS: reports/recon.md, competition.json facts
        CA-->>Claude: recon summary
    and data
        Claude->>Kaggle: competitions download {slug} -p data/
        Kaggle-->>WS: data/
    end
    Claude->>kgkit: init {slug} --metric --task --target --id-col --deadline
    kgkit->>WS: competition.json, CLAUDE.md, .gitignore, git hooks, src/ artifacts/ subs/ reports/ work/ studies/
    Claude->>kgkit: audit-repo, ledger phase "baselines"
    Claude->>WS: src/metric.py + unit test
    Claude->>kgkit: eda, adv (or data-detective agent for non-tabular data)
    Claude->>kgkit: folds ... --vault 0.1
    alt enough data
        kgkit->>Vault: labels of the sealed rows
        kgkit->>WS: train.csv without them, data/vault.csv without target, folds.csv (vault fold = -2)
    else SMALL DATA or TOO NOISY
        kgkit-->>Claude: nothing sealed yet: vault size test, then vault seal --frac F or no vault
    end
    Claude->>WS: src/train_*.py from templates/
    Claude->>WS: python src/train_*.py (logs to the ledger, writes subs/{id}.csv)
    opt tabular
        Claude->>WS: same script with --model linear and --model mlp
    end
    Claude->>kgkit: validate subs/{id}.csv
    Claude->>kgkit: audit dossier {id} --out work/audit/{id}.md
    Claude->>VA: audit the dossier
    VA-->>AS: SubagentStop with AUDITED / VERDICT lines
    AS->>WS: append to .kaggle-gm/audits.jsonl (by validation-auditor)
    alt LEAKING or SUSPICIOUS
        Claude->>WS: fix, re-run, re-audit
    end
    Claude->>kgkit: ledger decide {id} baseline (refused while the full audit is missing)
    Claude->>kgkit: backlog add ... from recon ideas, backlog render
    Claude->>WS: git commit (code, folds, CLAUDE.md, .kaggle-gm/)
    Claude-->>User: recon summary, CV scheme, baseline CV, submission ready, top 5 ideas
```

## 4. One experiment and its audit: `/kg-experiment`

One change against the accepted baseline, judged by a paired comparison. The edge checks (`kgkit/edgecheck.py`)
decide how closely it must be audited. `exp finish` refuses a keep that owes its audit.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant ER as experiment-runner
    participant VA as validation-auditor
    participant AS as audit_stop.py
    participant kgkit
    participant WS as Workspace

    User->>Claude: /kg-experiment "{hypothesis}"
    Claude->>kgkit: backlog set {n} --status running
    Claude->>Claude: restate the single change, baseline id, success rule (paired gain >= ~2 SE)
    alt delegate the whole run
        Claude->>ER: run this hypothesis
        Note over ER,WS: same steps as the inline branch: implement, train, log, audit, exp finish
        ER-->>Claude: ledger id, verdict, audit verdict, decision recorded
    else inline
        Claude->>WS: change behind a flag in the existing script
        Claude->>WS: script --smoke, then --bench (or kgkit bench --run) when input pipeline or model size changed
        Claude->>WS: full run on frozen folds --parent {baseline} --change "..." --change-kind {kind}
        WS->>kgkit: Ledger().log: record, OOF / test / vault preds
        kgkit->>kgkit: paired comparison with the nearest kept ancestor
        kgkit->>kgkit: edge checks (one-change, gain-size, oof-vs-test, siblings...)
        kgkit-->>Claude: per-fold deltas, verdict, audit: tier N, the exp finish call
        alt tier 0
            Note over Claude: nothing to audit
        else tier 1 (edge or blend step) or tier 2 (root, or no exact code: full audit)
            Claude->>kgkit: audit dossier {id} --out work/audit/{id}.md
            Claude->>VA: audit the dossier
            VA->>WS: read code diff, folds, preds
            VA-->>AS: SubagentStop: report ending AUDITED: {id} against {parent} / VERDICT: ...
            alt lines missing or record unknown
                AS-->>VA: block once: add the two lines
            else
                AS->>WS: record verdict in audits.jsonl
            end
        end
        Claude->>kgkit: exp finish {id} keep|discard|inconclusive "{why}" --backlog {n}
        kgkit->>WS: audit gate: keep needs the audit (or --unaudited), LEAKING lineage cannot be kept
        kgkit->>WS: decision, new accepted baseline on keep, backlog idea result
    end
    Claude-->>User: verdict with numbers, next experiment
    Note over Claude,AS: At Stop / SubagentStop of experiment-runner, audit_stop.py holds the turn once for any run logged this session that still owes its audit
```

## 5. Training on Kaggle GPUs: `/kg-gpu`

`kgkit gpu build` packs the code and the folds into a kernel. `kgkit gpu push` picks the account, checks the
quota and refuses a cap it cannot cover. A hand-written `kaggle kernels push` gets lighter checks from the hooks
(section 2): an ask on the cached quota, the monitor cell, and the GPU-hour log.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant kgkit
    participant WS as Workspace
    participant Kaggle
    participant Kernel as Kaggle kernel (runner)
    participant Pane as Kaggle pane

    User->>Claude: /kg-gpu screen {idea}
    Claude->>kgkit: gpu quota (--all for every account), gpu log, status, ledger baseline
    kgkit->>Kaggle: GPU / TPU hours used
    Claude->>kgkit: gpu build --name --folds 0 --cmd "..." --prune-against baseline --hours H
    kgkit->>WS: .kaggle-gm/build/{slug}/ (runner + zipped src, kgkit, folds, kg-train.json)
    Claude-->>User: stop rule, promote rule, hours: confirm?
    User-->>Claude: yes
    Claude->>kgkit: gpu push {dir}
    kgkit->>kgkit: best-fit account (quota left, runs in flight)
    kgkit->>kgkit: refuse if the cap exceeds the quota left
    Note over kgkit: no monitor cell for a gpu build folder: the runner prints [kgmon] itself
    kgkit->>Kaggle: kernels push -t {cap} (KAGGLE_API_TOKEN={account token file})
    kgkit->>WS: record push in the GPU-hour log
    Kaggle->>Kernel: start session
    alt fewer GPUs than the shape promises
        Kernel->>Kernel: print KG_BAD_MACHINE and exit before any work
    else
        Kernel->>Kernel: unpack code, link inputs into ./data, check folds.csv
        loop each (job, fold), one per GPU
            Kernel->>Kernel: train with KG_DEADLINE, prune against baseline curve
            Kernel-->>Pane: [kgmon] {cpu, ram, disk, gpus, t0} every 30 s
        end
        Kernel->>Kernel: assemble: log to remote ledger, write submission
        Kernel->>Kaggle: save /kaggle/working (kg_run.json, artifacts)
    end
    Claude->>kgkit: gpu wait {kernel} --collect (background)
    loop every 60 s
        kgkit->>Kaggle: kernels status
        opt first minutes of a GPU run
            kgkit->>Kaggle: read the log: KG_BAD_MACHINE?
            kgkit-->>Claude: bad machine: ask the user, then gpu repush {kernel} --yes
        end
    end
    kgkit->>Kaggle: kernels output
    kgkit->>WS: import ledger records (new ids), artifacts, hours used, free the reservation
    kgkit-->>Claude: ledger ids, CV, diagnostics (idle GPU, input-bound, pruned, deadline)
    alt screen
        Claude->>kgkit: ledger compare {a} {control} --fold 0
        Claude-->>User: PROMOTE / DISCARD / RE-TEST, GPU hours spent
    else full run
        Note over Claude,kgkit: edge checks ran remotely and were not imported
        Claude->>kgkit: audit check {id}, then the audit and exp finish of section 4
    end
```

## 6. Submitting: `/kg-submit`

The skill checks first. The hooks check again on the real command, so a submit from any path (a wrapper script,
another skill) gets the same guard.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant Pre as pre_tool.py
    participant Post as post_tool.py
    participant kgkit
    participant WS as Workspace
    participant Kaggle
    participant Pane as Kaggle pane

    User->>Claude: /kg-submit subs/{id}.csv
    Claude->>kgkit: validate {file} data/sample_submission.csv
    Claude->>Kaggle: competitions submission-limits {slug} --json
    Claude->>Claude: compare prediction distribution with the previous best
    Claude->>Pre: Bash: kaggle competitions submit {slug} -f {file} -m "{id} | CV ..."
    Pre->>WS: validate file against sample_submission
    Pre->>WS: same SHA-256 submitted before?
    Pre->>WS: same account as earlier submits? notebook of another owner?
    Pre->>WS: today's count vs daily limit, Kaggle's "N remaining today"
    alt invalid file
        Pre-->>Claude: deny with reasons
    else repeat, other account or over budget
        Pre-->>User: ask to confirm
    end
    opt not denied (and confirmed when asked)
        Claude->>Kaggle: competitions submit
        Kaggle-->>Claude: "Successfully submitted", N remaining today
        Claude->>Post: PostToolUse
        Post->>WS: log submission (file, SHA-256, experiment, left today)
        Post-->>Claude: fetch the public score and attach it to the ledger
        loop every ~60 s, up to ~15 min
            Claude->>Kaggle: competitions submissions --format json
        end
        Pane->>Kaggle: poll submissions every 20 s while one is PENDING
        Pane-->>User: toast: Submission scored {score}
        Claude->>kgkit: ledger: attach LB score
        Claude-->>User: does LB move with CV? if not, /kg-debug
    end
```

## 7. The autonomous loop: `/kg-grind`

Experiments in a loop within a time or experiment budget, each one through the protocol of section 4.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant ER as experiment-runner
    participant VA as validation-auditor
    participant EA as ensemble-architect
    participant kgkit
    participant WS as Workspace

    User->>Claude: /kg-grind 4h [focus]
    Claude->>kgkit: grind start --session {sid} --budget 4h (or --resume)
    loop until BUDGET SPENT
        Claude->>kgkit: grind status (budget left, runs in flight)
        Claude->>kgkit: backlog list (refill from error-analyst / solution-researcher when short)
        Claude->>Claude: pick top idea by gain x prob / cost
        Claude->>kgkit: grind note --started {run} --cmd "..." (so a later session can resume)
        alt delegated
            Claude->>ER: run it
            ER->>WS: train, log, compare
            opt tier 1 or 2
                ER->>VA: audit the dossier
            end
            ER->>kgkit: exp finish {id} keep|discard|inconclusive --backlog {n}
            ER-->>Claude: result, audit verdict, decision recorded
        else inline (/kg-experiment protocol)
            Claude->>WS: train, log, compare
            opt tier 1 or 2
                Claude->>VA: audit the dossier
            end
            Claude->>kgkit: exp finish {id} keep|discard|inconclusive --backlog {n}
        end
        opt every ~3 keeps
            Claude->>EA: refresh the ensemble
            EA->>kgkit: blend, compare with the best accepted blend
        end
        opt many decisions on the same folds
            Claude->>kgkit: recheck
        end
    end
    Claude->>kgkit: grind stop --reason "..."
    Claude-->>User: final report: kept, discarded, CV gain, GPU hours
```

## 8. Final selection and the vault: `/kg-final`

Kaggle has no API to select final submissions, so the user does that on the website, and `kgkit final` reads the
selection back.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant VA as validation-auditor
    participant kgkit
    participant WS as Workspace
    participant Vault
    participant Kaggle

    User->>Claude: /kg-final
    Claude->>kgkit: ledger best -n 20, ledger compare {a} {b} --public-n
    Claude->>kgkit: final pick
    kgkit->>WS: simulate the private LB on candidates' OOF
    kgkit-->>Claude: ranked sets of k finals, caveats
    Claude->>kgkit: recheck
    loop each pick, only the picks
        Claude->>kgkit: vault check {id}
        kgkit->>Vault: score the sealed rows
        kgkit-->>Claude: PASS / FAIL and checks left (never a score)
    end
    opt no checks left for a pick
        Claude->>kgkit: final --accept-unvaulted {id} --why "..."
        kgkit->>WS: record the exception in reports/final-selection.md
    end
    Claude->>kgkit: audit status {picks}
    loop each missing audit, root first
        Claude->>kgkit: audit dossier {id}
        Claude->>VA: audit the dossier
    end
    Claude->>kgkit: vault open
    kgkit->>WS: return vault rows (fold = -1), print a retrain line for each recorded pick
    Claude->>WS: retrain picks, kgkit validate files
    Claude->>Kaggle: submit retrained files (through the submit guard)
    Claude->>kgkit: final
    kgkit->>Kaggle: which submissions are selected?
    kgkit-->>Claude: selection, BLOCKED picks without a vault pass, deadline UTC / local
    Claude->>WS: write reports/final-selection.md
    Claude-->>User: select these on kaggle.com before the deadline
    User->>Kaggle: tick the finals on the Submissions page
    Claude->>kgkit: final
    kgkit->>Kaggle: read the selection back
    kgkit->>WS: record final_picks + final_picks_confirmed in competition.json
```

## 9. The Kaggle pane: `/kaggle-monitor`

A TypeScript hooks module, not a Python hook. It starts ticking at session start (`/kaggle-monitor` only opens the
pane), runs the Kaggle CLI once per account with `KAGGLE_API_TOKEN=<token file>` (it never reads a token's value),
and parses the `[kgmon]` and `KG_BAD_MACHINE` lines the runner prints. `/kg-update` is a command of the same module.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant Pane as Module (register.tsx)
    participant CLI as Kaggle CLI
    participant Kaggle
    participant Kernel as Kaggle kernel
    participant Local as Local machine

    Pane->>CLI: find the CLI (saved path, PATH, python -m kaggle)
    Pane->>Pane: load account registry (token files)
    loop tick (from session start)
        Pane->>Pane: is the pane shown?
        loop each account
            Pane->>CLI: quota (less often when hidden)
            CLI->>Kaggle: GPU / TPU hours used
            opt pane shown or a kernel live
                Pane->>CLI: kernels list
                CLI->>Kaggle: recent kernels and status
            end
            opt a kernel changed status
                Pane-->>User: toast: kernel {ref}: COMPLETE / ERROR
            end
            opt a kernel is running
                Pane->>CLI: kernels logs -f {ref} (one follower per kernel)
                Kernel-->>CLI: log stream
                CLI-->>Pane: [kgmon] lines, progress, KG_BAD_MACHINE
                Pane->>Pane: CPU / GPU / RAM / disk card, session clock
                opt clock reaches near limit / saving / over
                    Pane-->>User: toast
                end
            end
        end
        opt in a workspace, active account, pane shown (5 min) or a submission PENDING (20 s)
            Pane->>CLI: competitions submissions
            Pane-->>User: toast: scored {score}
        end
        opt pane shown and local view on
            Pane->>Local: sample processes, nvidia-smi, log tails
        end
    end

    Claude->>Pane: UserPromptSubmit
    Pane-->>Claude: additionalContext: accounts and quota brief
    Claude->>Pane: tool.call Bash: competitions submit / kernels push / kgkit gpu push
    Pane->>Pane: re-poll submissions or kernels at once

    User->>Pane: add account
    Pane->>CLI: kaggle config view (whoami on the new token file)
    User->>Pane: switch account
    Pane->>Claude: session env KAGGLE_API_TOKEN={token file}, KAGGLE_USERNAME
    Note over Claude,Pane: Claude's Kaggle CLI and kgkit calls now run as that account
    User->>Pane: /kg-update (or /kg-update check)
    Pane->>Local: python -m kgkit.update --apply (check: without --apply)
```

## 10. Commit and push guard

The same checks (`kgkit/repoguard.py`) run in two places: `pre_tool.py` for Claude's git commands, and the
`pre-commit` / `pre-push` git hooks that `kgkit init` installs, which git runs for every commit and push,
Claude's included. In Claude Code a never-public file is asked about. The git hook only warns about it.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant Pre as pre_tool.py
    participant RG as kgkit.repoguard
    participant Git
    participant GH as Git hooks
    participant GitHub

    opt Claude runs the git command
        Claude->>Pre: Bash: git add / commit / push
        Pre->>RG: files staged or sent (every version a push sends)
        alt credentials, data/, input/, copy of a competition file
            RG-->>Pre: refused
            Pre-->>Claude: deny, with the files
        else outputs, weights, logs, kernel outputs, a submission file
            RG-->>Pre: asked
            Pre-->>User: confirm?
        else clean
            Pre-->>Claude: no decision (normal permission flow)
        end
    end
    Note over User,Git: Claude (when not denied) or the user runs the command
    Git->>GH: pre-commit / pre-push
    GH->>RG: same checks
    alt credentials or competition data
        RG-->>GH: refused
        GH-->>Git: exit 1 (commit / push refused)
    else never-public files
        RG-->>GH: asked
        GH-->>Git: warn on stderr, exit 0
    else clean
        GH-->>Git: exit 0
    end
    Git->>GitHub: push (only what passed)
```
