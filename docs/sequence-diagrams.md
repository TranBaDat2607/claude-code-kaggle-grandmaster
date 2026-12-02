# Kaggle Grandmaster: sequence diagrams

How the plugin's parts talk to each other over a competition. The [overview](#overview-a-competition-end-to-end) is
the whole run on one page. Each page under [`flows/`](flows/) zooms into one subflow with the hooks, `kgkit`
commands and files involved. The [reference](reference.md) has the detail behind each step.

Participants used throughout:

| Name | What it is |
|---|---|
| User | The person at the Claude Code prompt (and on kaggle.com for the final selection) |
| Claude | The main Claude Code session |
| Hooks | `plugins/kaggle-grandmaster/hooks/*.py`, started through `hooks/run.sh` (standard library only, fail open) |
| Skills | `kg-*` slash commands and knowledge skills under `skills/` |
| Agents | Subagents under `agents/` (`validation-auditor`, `experiment-runner`, `data-detective`, ...) |
| kgkit | The toolkit, run as `kgkit <cmd>` through `bin/kgkit` |
| WS | The competition workspace: `.kaggle-gm/` (state, ledger, GPU log, audits, findings, challenges), `data/`, `artifacts/`, `subs/` |
| Vault | `~/.kaggle-gm/vault/`: the sealed rows whose labels the agent never reads |
| Kaggle | Kaggle's API, reached through the Kaggle CLI (and `/api/i` for a few reads) |
| Kernel | A Kaggle notebook session running `kgkit/kaggle_gpu_runner.py` |
| Pane | The TypeScript hooks module `hooks/monitor/` behind `/kaggle-monitor` and `/kg-update` |

In the diagrams, `{id}`, `{slug}` and the like are placeholders (Mermaid would drop text in angle brackets). A hook
that lets a command through emits no decision: the normal permission flow then runs.

Contents:

1. [Overview: a competition end to end](#overview-a-competition-end-to-end)
2. [Session start and prompt routing](flows/session-start.md)
3. [Tool-call guards](flows/tool-guards.md)
4. [Bootstrap: `/kg-start`](flows/kg-start.md)
5. [Ideas, findings and challenges: `/kg-ideas`](flows/kg-ideas.md)
6. [One experiment and its audit: `/kg-experiment`](flows/kg-experiment.md)
7. [Training on Kaggle GPUs: `/kg-gpu`](flows/kg-gpu.md)
8. [Submitting: `/kg-submit`](flows/kg-submit.md)
9. [The autonomous loop: `/kg-grind`](flows/kg-grind.md)
10. [Final selection and the vault: `/kg-final`](flows/kg-final.md)
11. [The Kaggle pane: `/kaggle-monitor`](flows/kaggle-monitor.md)
12. [Commit and push guard](flows/commit-guard.md)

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
    Hooks->>WS: read state, ledger, backlog, submissions, audits, findings
    Hooks-->>Claude: KGKIT_HOME env + status brief (deadline, baseline, CV/LB, top ideas, findings)
    Pane->>Kaggle: poll quota per account (kernels and submissions while shown or live)
    end

    rect rgba(128,128,128,0.08)
    Note over User,Pane: Bootstrap (/kg-start)
    User->>Claude: /kg-start {slug}
    Claude->>Agents: competition-analyst (recon)
    Agents->>kgkit: findings add (leads about the data, as open questions)
    Claude->>Kaggle: kaggle competitions download
    Claude->>kgkit: init, then (recon finished) /kg-eda: eda (profile + signal), adv, scan
    Claude->>Agents: data-detective x2: validation pass, signal pass (side by side)
    Agents->>kgkit: scan, findings add / set, backlog add (signal pass)
    Claude->>kgkit: folds --vault 0.1 (scheme from the validation pass; open questions named)
    kgkit->>WS: competition.json, .gitignore, git hooks, folds.csv
    kgkit->>Vault: seal ~10% of labelled rows
    Claude->>WS: run the baseline template (logs to the ledger)
    Claude->>Agents: validation-auditor (full audit of the root)
    Agents-->>Hooks: SubagentStop (audit_stop.py records verdict)
    Claude->>kgkit: ledger decide {id} baseline
    end

    rect rgba(128,128,128,0.08)
    Note over User,Pane: Experiment loop (/kg-ideas, /kg-experiment, /kg-gpu, /kg-grind)
    Claude->>kgkit: backlog set {n} --status running
    opt the idea owes a challenge (tier 1 or 2)
        Claude->>kgkit: challenge dossier {n}
        Claude->>Agents: data-detective challenges it
        Agents-->>Hooks: SubagentStop (challenge_stop.py records GO / PROBE / DROP)
    end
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
    par while a long run is in flight, at a new phase or on a plateau
        Claude->>Agents: data-detective investigates (its findings refill the backlog)
    end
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
    Claude->>kgkit: final pick, audit status, vault check, findings list (open ones are caveats)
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
