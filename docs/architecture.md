# Kaggle Grandmaster: software architecture document

The architecture of the kaggle-grandmaster Claude Code plugin, following the [arc42](https://arc42.org) template
(version 8). It explains *why* the plugin is built the way it is and how its parts fit. The detail lives
elsewhere and is linked rather than repeated: the [reference](reference.md) (every command, hook and file), the
[sequence diagrams](sequence-diagrams.md) and their [flows](flows/) (each subflow step by step), the
[skill-authoring rules](skill-authoring.md), and the repository's `CLAUDE.md` (the development conventions).

| | |
|---|---|
| System | kaggle-grandmaster plugin, version 1.34 (marketplace `claude-code-kaggle-grandmaster`) |
| Status | Describes `main` as of 2026-12-17 |
| Audience | Maintainers and contributors; reviewers of the plugin; users who want to know what runs on their machine |

Contents:

1. [Introduction and goals](#1-introduction-and-goals) (with the [use cases](#12-use-cases))
2. [Architecture constraints](#2-architecture-constraints)
3. [Context and scope](#3-context-and-scope)
4. [Solution strategy](#4-solution-strategy)
5. [Building block view](#5-building-block-view)
6. [Runtime view](#6-runtime-view)
7. [Deployment view](#7-deployment-view)
8. [Cross-cutting concepts](#8-cross-cutting-concepts)
9. [Architecture decisions](#9-architecture-decisions)
10. [Quality requirements](#10-quality-requirements)
11. [Risks and technical debt](#11-risks-and-technical-debt)
12. [Glossary](#12-glossary)

---

## 1. Introduction and goals

### 1.1 Requirements overview

kaggle-grandmaster turns Claude Code into a Kaggle teammate that works the way strong competitors do. A user names
a competition. The plugin then takes them, with Claude doing most of the work, from the data to a validated first
submission, through a disciplined experiment loop, to final submissions that hold up on the private leaderboard.

What it must do, in short:

| # | Requirement | Where it is met |
|---|---|---|
| R1 | Set up a competition workspace with frozen, leak-free folds and an honest baseline | `/kg-start`, `kgkit init`, `kgkit folds`, templates |
| R2 | Log every experiment and judge it against the accepted baseline, paired and fold by fold, before a keep | `kgkit.experiment` (ledger), `kgkit.compare`, `/kg-experiment` |
| R3 | Catch leakage and over-fitting to validation before they reach a decision | edge checks and tiered audits (`kgkit.edgecheck`, validation-auditor), the sealed vault |
| R4 | Run training on Kaggle's free GPUs/TPUs within the weekly quota, across the team's accounts | `kgkit gpu`, `kaggle_gpu_runner.py`, `/kg-gpu` |
| R5 | Never leak credentials, never send an invalid or repeated submission, never exceed budgets without asking | PreToolUse hooks, `kgkit.safety`, `kgkit.repoguard` |
| R6 | Bring the right competition knowledge into the conversation at the right moment | 22 knowledge skills and the prompt router hook |
| R7 | Choose final submissions by expected private score, not public rank | `kgkit final pick`, `/kg-final` |
| R8 | Leave a repository that can be made public: reproducible, no competition data, no private paths | workspace layout, snapshots under `refs/kg/`, `kgkit audit-repo`, `/kg-showcase` |
| R9 | Show running Kaggle kernels and quota beside the chat | the Kaggle pane (`/kaggle-monitor`) |
| R10 | Work for any competition type: tabular, vision, NLP/LLM, time series, audio, recsys, simulation | domain skills, `kgkit.metrics` (35+ metrics), per-unit scoring (`kgkit.units`) |

### 1.2 Use cases

**Actors.**

| Actor | Kind | Role |
|---|---|---|
| Competitor | primary, human | The person at the Claude Code prompt. Owns the Kaggle account, accepts the rules, ticks the finals on kaggle.com |
| Teammate | secondary, human | A team member whose Kaggle account is registered in the pane; their GPU quota can host runs |
| Claude | primary, system | The main Claude Code session, which follows the skills and calls the tools |
| Specialist agents | secondary, system | The 9 subagents Claude starts (validation-auditor, data-detective, experiment-runner, ...) |
| Kaggle | external system | Competitions, data, submissions, kernels (remote GPU sessions), quota, forums |
| GitHub | external system | Hosts plugin releases; answers whether a workspace's remote is public |

```mermaid
flowchart LR
  comp(("Competitor"))
  team(("Teammate"))
  kag[["Kaggle"]]
  gh[["GitHub"]]
  subgraph plugin["kaggle-grandmaster in Claude Code"]
    uc1(["UC-01 Start a competition"])
    uc2(["UC-02 Adopt an existing project"])
    uc3(["UC-03 Generate and rank ideas"])
    uc4(["UC-04 Run and judge an experiment"])
    uc5(["UC-05 Run the autonomous loop"])
    uc6(["UC-06 Train on Kaggle GPUs"])
    uc7(["UC-07 Build an ensemble"])
    uc8(["UC-08 Submit a prediction"])
    uc9(["UC-09 Package a code-competition kernel"])
    uc10(["UC-10 Debug a CV-LB gap"])
    uc11(["UC-11 Choose the finals"])
    uc12(["UC-12 Post-mortem and showcase"])
    uc13(["UC-13 Monitor runs, quota and status"])
    uc14(["UC-14 Get playbook advice"])
    uc15(["UC-15 Guard an unsafe action"])
    uc16(["UC-16 Update the plugin"])
  end
  comp --- uc1 & uc2 & uc3 & uc4 & uc5 & uc7 & uc8 & uc9 & uc10 & uc11 & uc12 & uc13 & uc14 & uc16
  comp --- uc6
  team --- uc6
  uc1 & uc6 & uc8 & uc9 & uc11 & uc13 --- kag
  uc12 & uc16 --- gh
  uc4 -. includes .-> uc15
  uc6 -. includes .-> uc15
  uc8 -. includes .-> uc15
  uc5 -. includes .-> uc4
  uc5 -. includes .-> uc6
```

**All use cases at a glance.**

| ID | Use case | Entry point | Agents involved | Outcome |
|---|---|---|---|---|
| UC-01 | Start a competition | `/kg-start <slug>` | competition-analyst, solution-researcher, data-detective, validation-auditor | Workspace, data, EDA, frozen folds, sealed vault, audited baseline, first submission |
| UC-02 | Adopt an existing project | `/kg-adopt <slug>` | none | `.kaggle-gm/` added to a repo as it is; past submissions and experiments imported |
| UC-03 | Generate and rank ideas | `/kg-ideas` | error-analyst, solution-researcher, data-detective | Ranked backlog; costly or bold ideas marked to be challenged |
| UC-04 | Run and judge an experiment | `/kg-experiment` | data-detective (challenge), experiment-runner, validation-auditor | One logged run, compared paired with the baseline, audited to its tier, decided keep / discard |
| UC-05 | Run the autonomous loop | `/kg-grind` | all of UC-04, plus error-analyst, solution-researcher, ensemble-architect | Many experiments within a time and GPU budget; never submits unless granted |
| UC-06 | Train on Kaggle GPUs | `/kg-gpu` | none | A run on Kaggle within quota, on the best-fit account, imported into the ledger |
| UC-07 | Build an ensemble | `/kg-ensemble` | ensemble-architect | Hill-climbed or stacked blend of same-fold predictions with an honest nested score |
| UC-08 | Submit a prediction | `/kg-submit` | none | A validated submission within budget; its LB score attached to the ledger |
| UC-09 | Package a code-competition kernel | `/kg-kernel` | kernel-packager | An offline inference notebook within the runtime limit |
| UC-10 | Debug a CV-LB gap | `/kg-debug` | validation-auditor | The cause of disagreement between CV and leaderboard, and a fix |
| UC-11 | Choose the finals | `/kg-final` | validation-auditor (missing audits only) | Final picks by expected private score, covered by audits, passed by the vault |
| UC-12 | Post-mortem and showcase | `/kg-postmortem`, `/kg-showcase` | solution-researcher | Lessons recorded; a public-ready repo (`solution/`, `journey/`) audited before anything goes public |
| UC-13 | Monitor runs, quota and status | `/kaggle-monitor`, `/kg-status` | none | Live kernel resources and curves, quota per account, the workspace dashboard |
| UC-14 | Get playbook advice | any plain-language prompt | none | The relevant 1-3 skills loaded before Claude answers |
| UC-15 | Guard an unsafe action | automatic (hooks) | none | Credential leaks, invalid/repeat submits, over-budget pushes, vault reads, data in git: denied or asked |
| UC-16 | Update the plugin | `/kg-update` | none | The latest release installed; `/reload-plugins` keeps the conversation |

**Detailed use cases.** The six that carry the architecture are written out below. The others follow the same
shape and are drawn step by step in the [flows](flows/).

#### UC-01 Start a competition

| | |
|---|---|
| Goal | Go from a competition name to a validated first submission on frozen folds |
| Primary actor | Competitor; Claude drives |
| Preconditions | Kaggle CLI installed and a token set up; the competition's rules accepted on kaggle.com |
| Trigger | `/kg-start <slug>` |
| Main success scenario | 1. competition-analyst and solution-researcher read the competition and prior art side by side; leads about the data are recorded as open questions (`kgkit findings add`). 2. Claude downloads the data. 3. `kgkit init` writes `.kaggle-gm/competition.json`, `.gitignore`, the workspace `CLAUDE.md` and git hooks. 4. `/kg-eda`: column profile, target dependence, adversarial validation, anomaly scans. 5. data-detective runs a validation pass (decides the fold scheme) and a signal pass (feeds the backlog). 6. `kgkit folds --vault 0.1` freezes the folds and seals ~10% of labelled rows. 7. The baseline template trains and logs to the ledger. 8. validation-auditor audits the whole pipeline; the verdict is recorded by the SubagentStop hook. 9. `kgkit ledger decide <id> baseline`. 10. First submission (UC-08) |
| Extensions | 1a. Rules not accepted: Kaggle refuses the download; the user is told to accept them on the website. 6a. Groups or time order found: group or time-series folds. 8a. Verdict SUSPICIOUS or LEAKING: the baseline is fixed before it can be accepted |
| Postconditions | `data/folds.csv` frozen (its hash is in every later record); vault sealed in `~/.kaggle-gm/vault/`; an audited accepted baseline |
| Flow | [flows/kg-start.md](flows/kg-start.md) |

#### UC-04 Run and judge an experiment

| | |
|---|---|
| Goal | Test one change and keep it only if it is a real, leak-free gain |
| Primary actor | Claude (with experiment-runner); the Competitor approves costly steps |
| Preconditions | An accepted baseline on the frozen folds; the idea in the backlog |
| Trigger | `/kg-experiment`, or one iteration of `/kg-grind` |
| Main success scenario | 1. `kgkit backlog set <n> --status running`. 2. If the idea's challenge tier is 1 or 2, `kgkit challenge dossier <n>` and data-detective challenges it: GO, PROBE (the cheap run that would refute it) or DROP; the SubagentStop hook records the verdict on the idea. 3. Claude makes one change and runs it on the frozen folds; the run logs itself with its command, code (commit or snapshot ref) and folds hash. 4. `kgkit ledger compare` pairs it with the baseline fold by fold (paired test and OOF bootstrap): KEEP / DISCARD / INCONCLUSIVE. 5. `kgkit audit check <id>` runs the edge checks and gives the tier (0 none, 1 edge audit, 2 full audit). 6. Tier 1 or 2: validation-auditor reads `kgkit audit dossier <id>` and ends with `AUDITED:` / `VERDICT:` lines the hook records. 7. `kgkit exp finish <id> keep\|discard` |
| Extensions | 2a. DROP: the idea is closed without a run. 4a. Picked from N tries: the bar rises to the best-of-N noise level. 6a. LEAKING: only discard is allowed, for this run and everything built on it. 7a. Keep while an owed audit is missing: refused, unless `--unaudited "<why>"` is written into the record. 7b. The turn ends with an owed audit: the Stop hook holds it once |
| Postconditions | One ledger record with decision, parent, audit status; the backlog idea updated with its outcome |
| Flow | [flows/kg-experiment.md](flows/kg-experiment.md) |

#### UC-06 Train on Kaggle GPUs

| | |
|---|---|
| Goal | Run a local training command on Kaggle's GPUs (or TPUs) with the most leaderboard per GPU-hour |
| Primary actor | Competitor (confirms each push: it spends quota); Teammate (their account may host the run) |
| Preconditions | No suitable local GPU; quota left on at least one registered account |
| Trigger | `/kg-gpu`, or an experiment that needs a GPU |
| Main success scenario | 1. `kgkit gpu quota --all` and `gpu plan`: hours left per account, budget to the deadline. 2. `kgkit gpu build` packs `src/`, kgkit, `competition.json` and the folds (packed column by column) with the runner into `.kaggle-gm/build/<name>/`. 3. Claude states the stop rule and the hours; the Competitor confirms. 4. `kgkit gpu push` picks the account whose hours fit best, refuses a cap the quota cannot cover, and pushes with that account's token file. 5. The runner starts one process per (job, fold) per GPU, checkpoints before the session limit, prunes runs that trail the baseline's curve, and prints `[kgmon]` and `[kgcurve]` lines. 6. `kgkit gpu wait --collect` brings back outputs, imports the ledger records with fresh ids, and accounts the GPU hours |
| Extensions | 4a. Machine shape Kaggle will not take, or a source over 1 MB: refused before anything is sent. 5a. Fewer GPUs than the shape promises: the runner prints `KG_BAD_MACHINE` and exits; `gpu repush` after the user agrees. 5b. Session limit reached: `--resume-from` skips finished folds and resumes the rest. 6a. Idle second GPU or input-bound run: flagged in the collect report |
| Postconditions | Records in the ledger with the same folds hash as a local run; `.kaggle-gm/gpu_runs.jsonl` holds the hours spent |
| Flow | [flows/kg-gpu.md](flows/kg-gpu.md) |

#### UC-08 Submit a prediction

| | |
|---|---|
| Goal | Spend a daily submission slot only on a valid, new file, and learn its LB score |
| Primary actor | Competitor (confirms); Claude runs the command |
| Preconditions | A submission file; `sample_submission.csv` in the workspace |
| Trigger | `/kg-submit`, or a hand-written `kaggle competitions submit` |
| Main success scenario | 1. PreToolUse (`pre_tool.py`) validates the file against `sample_submission` (header, rows, ids, NaNs), checks the SHA-256 against past submissions and today's budget. 2. Nothing found: no decision, the normal permission prompt runs. 3. Kaggle accepts the file. 4. PostToolUse (`post_tool.py`) logs it with its SHA-256 and the remaining count Kaggle printed. 5. `kgkit ledger sync-lb` attaches the public score to the record; the CV-LB correlation is updated |
| Extensions | 1a. Invalid file: denied, with the reason. 1b. Same file already submitted, or over today's budget: the user is asked. 1c. During `/kg-grind` without a submit grant: asked. 3a. Kaggle refuses (`400`): the hook explains the usual cause |
| Postconditions | `.kaggle-gm/submissions.jsonl` updated; the record carries its LB score |
| Flow | [flows/kg-submit.md](flows/kg-submit.md) |

#### UC-11 Choose the finals

| | |
|---|---|
| Goal | Select the k final submissions with the highest expected *best* private score |
| Primary actor | Competitor (only they can tick the finals on kaggle.com); Claude prepares |
| Preconditions | Honest candidates with OOF or holdout predictions; the deadline ahead |
| Trigger | `/kg-final`; the router and brief remind on the deadline's day |
| Main success scenario | 1. `kgkit final pick` resamples the candidates' OOF at the private LB's size, scores each draw with the exact metric, and ranks every set of k. 2. `kgkit audit status` confirms every pick is covered by its audits; missing ones are run. 3. `kgkit vault check` scores each pick on the sealed rows: PASS / FAIL only, never the labels. 4. Open findings are listed as caveats. 5. `kgkit final` reads which submissions Kaggle has selected and prints the website steps and the deadline in UTC and local time. 6. The Competitor ticks the picks on kaggle.com |
| Extensions | 3a. FAIL: the pick is replaced. 5a. Nothing selected: shows what Kaggle's auto-selection would take and flags `public-lb-fitted` files |
| Postconditions | Selection recorded and confirmed by Kaggle; after the deadline `kgkit final` reports how the picks did |
| Flow | [flows/kg-final.md](flows/kg-final.md) |

#### UC-15 Guard an unsafe action

| | |
|---|---|
| Goal | Stop actions that cannot be undone, or that leak, before they run; stay invisible otherwise |
| Primary actor | Hooks (triggered by Claude's tool calls); the Competitor answers when asked |
| Trigger | Any Bash/PowerShell or file-tool call |
| Main success scenario | 1. `hooks/run.sh` exits without starting Python unless the call could matter (it mentions Kaggle, a submit, a git add/commit/push, a vault path, a `.py` file ...). 2. The matching hook script checks it, the first deciding check ending the run. 3. Nothing found: no output, Claude Code's normal permission flow continues |
| Extensions | Denied: printing a credential; an upload folder holding credentials; an invalid submission; a `git add`/`commit`/`push` that would send credentials or competition data; a read of the vault's labels; a plain `python` that imports kgkit (with the `kgkit python` rewrite). Asked: a repeated or over-budget submit; a GPU push the cached quota cannot cover; downloading a public notebook's inputs (with the size); a commit naming a helper account, the home folder or a session folder. Any internal error: exit 0 (fail open) |
| Postconditions | No state changes on a pass; logs only after a call ran (PostToolUse) |
| Flow | [flows/tool-guards.md](flows/tool-guards.md), [flows/commit-guard.md](flows/commit-guard.md) |

### 1.3 Quality goals

The five goals that shape the architecture most, in priority order. Section 10 makes them concrete.

| Priority | Quality goal | Motivation |
|---|---|---|
| 1 | **Evaluation integrity** | A leak or a gain inside noise that gets kept costs medals. Every decision rests on frozen folds, paired comparisons, audits and a sealed vault, enforced in code rather than in advice |
| 2 | **Safety of outward actions** | Submissions, GPU pushes, uploads and git pushes spend scarce quota or publish. Credentials must never be printed. These are guarded before they run |
| 3 | **Non-intrusiveness** | The plugin rides inside every tool call of the user's session. Hooks must cost almost nothing, never fail closed, and decide only on the narrow cases above |
| 4 | **Portability** | Users run Linux, macOS and native Windows; kgkit also runs inside Kaggle kernels, as a vendored copy, and under the Kaggle CLI's bare interpreter |
| 5 | **Context economy** | Skills, agents and hook messages compete for the model's context. Descriptions stay within a listing budget; knowledge loads only when relevant; compaction keeps what matters |

### 1.4 Stakeholders

| Stakeholder | Expectations |
|---|---|
| Competitor | Better leaderboard results with less effort; no lost quota, no leaked keys, no rule violations; a repo worth publishing |
| Teammates | Their accounts used only as registered; one account per person, as Kaggle requires |
| Maintainers and contributors | A codebase that can be changed safely: clear module boundaries, a fast test suite, conventions checked by tests |
| Claude (as the operator) | Skills that state methods clearly, tools with predictable output, refusals that say what to do instead |
| Kaggle | Its rules respected: no publishing of competition data, submission limits, one account per person, finals ticked by a human |
| Plugin directory reviewers | Declared network hosts only, no credentials used, side-effectful commands not model-invoked |
| Readers of a published repo | A reproducible `solution/`, an honest `journey/`, credit for others' work |

---

## 2. Architecture constraints

### 2.1 Technical constraints

| Constraint | Consequence |
|---|---|
| **Claude Code plugin model.** Skills and agents are Markdown with YAML frontmatter; hooks are commands that read a JSON payload on stdin and answer on stdout; mods are TypeScript hooks modules with their own API | The plugin is mostly text plus programs the host starts. There is no long-running process of the plugin's own except the pane module inside Claude Code |
| **Agents have no Skill tool** and inherit no skills | Each agent preloads one or two skills (`skills:` frontmatter) and reads others by path |
| **Kaggle is reached through the official CLI and the user's own token** (plus Kaggle's internal web API for a few reads) | All Kaggle I/O goes through `kaggle` subprocesses or kagglesdk; kgkit never reads a token's value |
| **The Kaggle CLI's interpreter may have nothing installed** | `kaggle_search`, `kaggle_submissions`, `kaggle_outputs`, `kaggle_web`, `kaggle_cli` import only the standard library at import time |
| **Kaggle kernels** have session limits (12 h GPU/CPU, 9 h TPU), a 1 MB source limit, fixed machine shapes, and no internet in code competitions | The runner embeds code and folds compactly, checkpoints before the limit, checks the machine; inference kernels ship offline wheels |
| **Hooks run on every relevant tool call** | Hook code and what it imports are standard library only, start only when needed, and exit 0 on any error |
| **Windows consoles are often cp1252** | Templates and the runner print ASCII only; hooks run through `sh` (Git Bash on Windows) |
| **Python versions** | CI tests Python 3.10 and 3.12 on Ubuntu and Windows; Ruff targets 3.10 |
| **Claude Code version** | `engines.claude-code >= 2.1.333`; the pane needs a release that loads hooks modules, and is simply absent otherwise |

### 2.2 Organizational and legal constraints

| Constraint | Consequence |
|---|---|
| Kaggle's rules: competition data may not be published; one account per person; finals are ticked on the website; daily submission limits | `audit-repo` and the repo guard; multi-account means *teammates'* accounts; `kgkit final` prints the website steps instead of selecting; submit guard |
| Every push to `main` is a release (`release.yml`: patch by default, labels `release:minor` / `release:major` / `no-release`) | Versions are never bumped by hand; PR titles and descriptions become the release notes |
| Skills follow `docs/skill-authoring.md` (Anthropic's skill guidance as rules) | Description says what and when; body under 500 lines; a listing budget that only goes down; `tests/test_skill_standard.py` checks it |
| MIT licence; no server; nothing collected | Network hosts declared in `plugin.json`: `www.kaggle.com`, `api.kaggle.com`, `storage.googleapis.com`, `api.github.com` |

### 2.3 Conventions

The binding list is the repository's `CLAUDE.md`. The ones with architectural weight:

- Claude runs the toolkit as `kgkit <cmd>` (`bin/kgkit` on the Bash tool's PATH), never with a path in the command.
- A `kg-*` command pre-approves only the kgkit subcommands it runs, one `Bash(kgkit <sub> *)` rule each; never a
  blanket rule, never a command that submits, pushes or publishes.
- Side-effectful commands (`kg-submit`, `kg-grind`, `kg-kernel`, `kg-gpu`, `kg-showcase`) are not model-invoked.
- Text written by other Kaggle users is printed through `kgkit.safety.wrap`.
- kgkit reads no file outside `kgkit/` that a command needs, so a vendored copy works on its own.
- Lint is for bugs, not style (`ruff.toml`: pyflakes, syntax, pylint errors, selected bugbear rules; no formatter).

---

## 3. Context and scope

### 3.1 Business context

```mermaid
flowchart LR
  user(("Competitor"))
  team(("Teammates"))
  subgraph cc["Claude Code session"]
    plugin["kaggle-grandmaster<br/>skills · agents · hooks · kgkit · pane"]
  end
  kaggle[["Kaggle<br/>competitions · data · submissions<br/>kernels · quota · forums"]]
  github[["GitHub<br/>releases · repo visibility"]]
  web[["Public web<br/>write-ups · papers"]]
  ws[("Competition workspace<br/>git repo + .kaggle-gm/")]
  home[("~/.kaggle, ~/.kaggle-gm<br/>tokens · vault · lessons")]

  user -- "prompts, approvals" --> cc
  cc -- "answers, briefs, questions" --> user
  team -. "token registered in the pane" .-> home
  plugin <-- "CLI / API under the user's token" --> kaggle
  plugin -- "release check, visibility check" --> github
  plugin -- "WebSearch / WebFetch (Claude's tools)" --> web
  plugin <--> ws
  plugin <--> home
```

| Partner | Input to the plugin | Output from the plugin |
|---|---|---|
| Competitor | Competition slug, prompts, approvals of submits / pushes / public steps | Briefs, plans, decisions with evidence, questions before irreversible steps |
| Teammates | Their API token files (registered by path in `~/.kaggle/kg_accounts.json`) | GPU runs placed on their accounts when theirs fit best |
| Kaggle | Data, leaderboard and submission lists, quota, kernel status, logs and outputs, public notebooks, forum posts | Submissions, private kernels, private datasets |
| GitHub | Latest release (update check); public/private status of the workspace's remote | Only the repository name in a read-only query |
| Public web | Competition pages, past solution write-ups, papers (read by Claude's own tools) | Nothing uploaded |
| Workspace | Code, data, the frozen folds, `.kaggle-gm/` state | Ledger, backlog, findings, audits, artifacts, reports |

Out of scope: hosting, telemetry, a model of its own, accepting competition rules, creating tokens, ticking finals.

### 3.2 Technical context

| Channel | From → to | Protocol / format |
|---|---|---|
| Hook events | Claude Code → `hooks/run.sh` → `hooks/*.py` | JSON payload on stdin; JSON decision (deny / ask / additional context) on stdout; exit 0 always |
| Toolkit calls | Bash tool → `bin/kgkit` → `python -m kgkit <cmd>` | Command line; text output written for Claude to read |
| Kaggle CLI | kgkit, hooks' advice, the pane → `kaggle ...` | Subprocess with `KAGGLE_API_TOKEN=<token file path>`; kagglesdk calls inside `main` |
| Kaggle internal web API | `kgkit.kaggle_web` → `www.kaggle.com/api/i/...` | Through the SDK's authenticated session, with a fallback when unavailable |
| Kernel log protocol | Runner / monitor cell → Kaggle log → pane, `gpu wait`, `gpu status` | Line-oriented: `[kgmon] {json}` (resources), `[kgcurve] {json}` (training curves), `KG_BAD_MACHINE: ...` |
| Git hooks | git → `pre-commit` / `pre-push` → `kgkit repo-guard check` | Exit code; warnings on stderr |
| GitHub | kgkit → `gh repo view` or anonymous `GET api.github.com/repos/<owner>/<repo>` | JSON; skipped with `--offline` / `KGKIT_OFFLINE=1` |
| Pane state | Mod → Claude Code | `$.state` under the plugin's own name; commands `/kaggle-monitor`, `/kg-update` |

---

## 4. Solution strategy

| Goal or constraint | Approach |
|---|---|
| Evaluation integrity (Q1) | Put the method in code, not only in advice: frozen folds with a hash in every record; paired comparison against the accepted baseline; edge checks that route each run to an audit tier; a decision gate that refuses keep while an audit is owed; a sealed vault checked pass/fail only. Skills explain; kgkit enforces |
| Safety of outward actions (Q2) | Guard at the tool-call boundary with PreToolUse hooks, so a hand-written command is checked the same as one a skill wrote. Deny only what is never right; ask where the user's judgement is needed |
| Non-intrusiveness (Q3) | A shell pre-filter (`run.sh`) that starts Python only for payloads that could matter; standard-library-only hook code; fail open |
| Knowledge at the right moment (R6, Q5) | Many small knowledge skills plus a prompt router that names the 1-3 to load, because descriptions alone loaded the right skill in 7% of eval runs on Haiku (91% with the router) |
| Division of labour | Specialist agents for jobs that need a fresh context or an independent judgement (the auditor must not be the author); `model: sonnet` for reading and assembling, `inherit` for judging and writing training code |
| Kaggle as the compute platform | Treat the weekly quota as the budget: pack the run, use both GPUs, prune losers against the baseline's curve, resume on timeouts, spread runs over the team's accounts |
| Persistence | Plain files in the workspace (`.kaggle-gm/*.json`, append-only `*.jsonl`), readable by hooks without imports, diffable, and surviving any conversation |
| Portability | One Python package, self-contained (`kgkit vendor`), run through a tiny launcher that finds a real interpreter on every OS |
| Changeability | A large pytest suite (about 2,650 tests) that drives hooks exactly as Claude Code does, plus evals against a no-plugin baseline; conventions checked by tests |

---

## 5. Building block view

### 5.1 Level 1: the plugin

```mermaid
flowchart TB
  subgraph host["Claude Code"]
    claude["Claude (main session)"]
    agents["Specialist agents (9)<br/>agents/*.md"]
    skills["Skills (40)<br/>22 knowledge · 18 kg-* commands<br/>skills/*/SKILL.md"]
    hooks["Hooks (11 scripts)<br/>hooks/hooks.json · run.sh · *.py"]
    pane["Kaggle pane (mod)<br/>hooks/monitor/*.ts"]
  end
  kgkit["kgkit toolkit<br/>kgkit/*.py · bin/kgkit"]
  templates["Templates<br/>templates/*.py · kernel/"]
  runner["Remote runner<br/>kgkit/kaggle_gpu_runner.py"]
  ws[("Workspace<br/>.kaggle-gm/ · data/ · artifacts/ · src/")]
  kaggle[["Kaggle"]]

  claude -- loads --> skills
  claude -- starts --> agents
  claude -- "Bash: kgkit cmd" --> kgkit
  agents -- "Bash: kgkit cmd" --> kgkit
  hooks -- "imports stdlib-only modules" --> kgkit
  hooks -. "guards / logs tool calls" .-> claude
  kgkit <--> ws
  hooks --> ws
  templates -- "import kgkit (vendored)" --> kgkit
  kgkit -- "gpu build embeds" --> runner
  kgkit <-- "Kaggle CLI" --> kaggle
  runner -. "runs inside a kernel" .-> kaggle
  pane <-- "Kaggle CLI per account" --> kaggle
```

| Building block | Responsibility | Interface | Source |
|---|---|---|---|
| Knowledge skills | Playbooks Claude loads when relevant: validation, tabular, vision, NLP/LLM, time series, ensembling, metrics, GPUs, final selection, strategy | Markdown, model-invoked | `skills/<name>/SKILL.md` (+ references one link away) |
| `kg-*` commands | The workflow: what to run at each stage, which agents to start, which kgkit calls are pre-approved | Slash commands, `allowed-tools` | `skills/kg-*/SKILL.md` |
| Specialist agents | Jobs that need their own context or an independent verdict | Agent tool; reports ending in machine-read lines (`AUDITED:` / `VERDICT:`, `CHALLENGED:` ...) | `agents/*.md` |
| Hooks | Briefing, routing, guarding, logging, holding a turn that owes an audit | Claude Code hook events, JSON over stdio | `hooks/` |
| Kaggle pane | Live kernels, curves, quota per account, accounts, `/kg-update` | Mod API (`$.command`, `$.state`, UI) | `hooks/monitor/` |
| kgkit | All computation and bookkeeping: state, folds, metrics, ledger, comparisons, audits, ensembling, Kaggle integration | `kgkit <command>` CLI; Python API | `kgkit/` |
| Templates | Ready training/inference scripts that follow the training contract (log, curves, checkpoints, seeds) | Python scripts copied into the workspace | `templates/` |
| Remote runner | Runs the user's command inside a Kaggle session: unpack, check, one process per (job, fold) per GPU, report | Filled in by `gpu build`; prints the log protocol | `kgkit/kaggle_gpu_runner.py` |
| Evals | Behavioural tests of the plugin with Claude, against a no-plugin arm | `claude plugin eval` | `evals/` (63 cases) |

### 5.2 Level 2: kgkit

kgkit has 82 modules. `cli.py` builds the argparse tree (`build_parser`) and dispatches each subcommand to a `cmd_*`
function in the command module of its area (`cli_workspace`, `cli_data`, `cli_ledger`, `cli_experiments`,
`cli_finals`, `cli_kaggle`), which sit on `cli_compare` (the paired comparisons `ledger` and `exp` share) and
`cli_common`; the command modules call the domain modules. Grouped by responsibility:

```mermaid
flowchart TB
  cli["Command layer<br/>cli · cli_workspace · cli_data · cli_ledger · cli_experiments<br/>cli_finals · cli_kaggle · cli_compare · cli_common<br/>__main__ · pyrun · permissions · update"]
  subgraph core["Domain"]
    state["Workspace and state<br/>state · layout · adopt · filelock · snapshot · grind"]
    valid["Validation and data<br/>cv · evalset · vault · adversarial · eda · scans<br/>features · featsearch · metrics · thresholds · submission"]
    exp["Experiment record and judgement<br/>experiment · compare · units · screen · sweep · recheck<br/>edgecheck · dag · lineage · bias · resolution · calibration"]
    train["Training support<br/>budget · curves · curve_adapters · curveplot · bench · speedcheck"]
    ideas["Ideas and findings<br/>backlog · findings · challenge · progress"]
    fin["Ensembles and finals<br/>ensemble · finalpick · finals · provenance · predictiveness · journey"]
    hyg["Repository hygiene and safety<br/>audit · repoguard · safety"]
  end
  subgraph kag["Kaggle integration"]
    gpu["gpu (+ gpu_quota · gpu_runs · gpu_build · gpu_push<br/>gpu_accounts · gpu_wait · gpu_collect · gpu_plan)<br/>localrun · monitor"]
    remote["kaggle_gpu_runner · kaggle_monitor_cell<br/>(run inside Kaggle)"]
    clis["kaggle_cli · kaggle_web · kaggle_search<br/>kaggle_submissions · kaggle_outputs<br/>(run under the Kaggle CLI's Python)"]
    pub["kernels · datasets · pages · discussions"]
  end
  cli --> state & valid & exp & train & ideas & fin & hyg & gpu & pub
  exp --> state
  ideas --> state
  fin --> exp
  gpu --> remote
  gpu --> clis
  pub --> clis
```

| Group | Main modules | Responsibility | Notes |
|---|---|---|---|
| Command layer | `cli` (parser and dispatch), `cli_*` (one module per area of commands), `pyrun`, `permissions`, `update` | Parse, dispatch, print; `kgkit python`; allow rules; release check | The CLI surface is pinned by `tests/cli_surface.json` |
| Workspace and state | `state`, `layout`, `adopt`, `filelock`, `snapshot`, `grind` | `competition.json`; layout drift; adopting a repo; a lock around shared files; snapshot commits under `refs/kg/`; `/kg-grind` state that outlives a conversation | Standard library only (hooks read them) |
| Validation and data | `cv`, `vault`, `evalset`, `adversarial`, `eda`, `scans`, `metrics`, `submission` | Leak-free folds; the sealed vault; the evaluation set and its noise; EDA red flags; anomaly scans for the data-detective; 35+ metrics; submission validation | numpy/pandas/sklearn, imported inside functions where hooks reach the module |
| Experiment record and judgement | `experiment`, `compare`, `units`, `edgecheck`, `dag`, `bias`, `resolution` | The ledger; paired comparison (rows or per-unit tables); edge checks and audit tiers; the experiment graph with its audit log; bias gates; whether small gains count | The decision gate lives here: keep is refused while an owed audit is missing |
| Training support | `budget`, `curves`, `curve_adapters`, `bench`, `speedcheck` | Deadline and pruning inside training loops; one trace format for training curves, diagnosed in words; speed measurement and slow-pattern checks | `curves` and `budget` are standard library only: they run in kernels and hooks |
| Ideas and findings | `backlog`, `findings`, `challenge`, `progress` | Ranked backlog; the data-detective's findings ledger; challenge tiers and verdicts; plateau detection | |
| Ensembles and finals | `ensemble`, `finalpick`, `finals`, `provenance`, `predictiveness`, `journey` | Hill climbing and stacking with honest nested scores; choosing k finals by simulated private LB; what Kaggle selected; whose work each part is; what predicted private; the journey write-up | |
| Repository hygiene and safety | `audit`, `repoguard`, `safety` | Competition data in git and remote visibility; what a commit or push must never send; credential hygiene and the untrusted-text boundary | Shared with the git hooks and the PreToolUse hook |
| Kaggle integration | `gpu` and its sections `gpu_quota`, `gpu_runs`, `gpu_build`, `gpu_push`, `gpu_accounts`, `gpu_wait`, `gpu_collect`, `gpu_plan`; `localrun`, `monitor`, `kernels`, `datasets`, `pages`, `discussions`, `kaggle_*` | Quota and accounting, build/push/wait/collect, multi-account best fit; local backend; monitor cell insertion; public notebooks; datasets; pages; forums; thin Kaggle API wrappers | Standard library only (hooks check the quota). `gpu` re-exports its sections' names and keeps the names tests patch; the sections reach them as `G.<name>` at call time, so a patch of `gpu.<name>` applies everywhere |

### 5.3 Level 2: hooks

```mermaid
flowchart LR
  cc["Claude Code event<br/>(JSON on stdin; the answer<br/>goes back on stdout)"] --> run["run.sh<br/>shell pre-filter:<br/>start Python only if the payload could matter"]
  run -- "starts the event's script" --> scripts
  subgraph scripts["Hook scripts, one per event"]
    ss["session_start.py"]
    pr["prompt_router.py"]
    pt["pre_tool.py"]
    pf["pre_file.py"]
    po["post_tool.py"]
    pw["post_write.py"]
    aus["audit_stop.py"]
    chs["challenge_stop.py"]
    js["jobs_stop.py"]
    pc["pre_compact.py"]
    se["session_end.py"]
  end
  scripts -- import --> common["_common.py<br/>workspace discovery, payload parsing,<br/>shared checks"]
  common -- import --> kg["stdlib-only kgkit modules<br/>state · gpu · backlog · repoguard · vault ..."]
```

| Script | Event(s) | Responsibility |
|---|---|---|
| `session_start.py` | SessionStart | Export `KGKIT_HOME`; the workspace brief (deadline, baseline, CV/LB, backlog top, findings, phase, layout drift, repo audit); after a compaction, which skills to load again; outside a workspace, suggest `/kg-adopt` |
| `prompt_router.py` | UserPromptSubmit | Name the 1-3 skills to load for a Kaggle prompt (`SITUATION` routes for phases, CV-LB gaps, deciding, teaming); suggest slash-only commands (`HINTS`); finals reminder on the deadline's day |
| `pre_tool.py` | PreToolUse Bash/PowerShell | Credential guard, upload-folder guard, submit validation / repeat / budget, GPU-push quota, notebook-input download, repo guard for git, `/kg-grind` grants, plain `python` importing kgkit; adds the monitor cell to a kernel being pushed |
| `pre_file.py` | PreToolUse file tools | Deny reads of the sealed vault |
| `post_tool.py` | PostToolUse(+Failure) Bash/PowerShell | Log submissions and GPU pushes; explain refused submits and pushes; CLI failures that exit 0; logs outside `work/`; record which agent started which background command |
| `post_write.py` | PostToolUse Write/Edit | Compute defaults and slow patterns when model code is written; nudge against copied variant scripts |
| `audit_stop.py` | Stop, SubagentStop | Record validation-auditor's verdict (only that agent's); hold a turn once for a run that owes its audit; opt-in `/kg-grind` keep-going |
| `challenge_stop.py` | SubagentStop | Record data-detective's challenge verdict on the backlog idea |
| `jobs_stop.py` | SubagentStop | Hold a subagent's stop once while its own background commands still run |
| `pre_compact.py` | PreCompact | Tell the summary what to keep (decisions with ledger ids, answers, the grind state) and what to drop |
| `session_end.py` | SessionEnd | Release a `/kg-grind` this session drove |

### 5.4 Level 2: the Kaggle pane

| File | Responsibility |
|---|---|
| `register.tsx` | Registers `/kaggle-monitor` and `/kg-update`, owns the pane (Activity, Quotas, Accounts tabs), polling cadence, notifications, the per-session account choice |
| `kaggle.ts` | Runs the Kaggle CLI per account (`KAGGLE_API_TOKEN=<path>`); the account registry (paths only, never a token's value) |
| `live.ts` | Parses a kernel's live log: `[kgmon]` resource samples, `[kgcurve]` curves, progress bars, script end, `KG_BAD_MACHINE` |
| `session.ts` | The session clock: limit, start, time left, SAVING / PAST LIMIT / ENDED from the log (Kaggle's status lags) |
| `probe.ts`, `describe.ts` | This computer: CPU, RAM, disk, NVIDIA GPUs and training processes described from their command lines |
| `update.ts` | `/kg-update`: runs `python -m kgkit.update --apply` with no model turn |

The pane is the one exception to the standard-library rule: it is TypeScript. It may pass `$` only to functions
declared at the top of a file, writes `$.state` only under `kaggle-grandmaster`, and is tested with
`claude plugin test`.

---

## 6. Runtime view

The [sequence diagrams](sequence-diagrams.md) draw the whole competition on one page, and each [flow](flows/) zooms
into one subflow. This section picks out the scenarios that explain the architecture's key mechanisms.

### 6.1 A tool call passes the guards

Most tool calls never start Python. Those that could matter go through the first check that decides; a pass emits
nothing, so Claude Code's own permission flow runs unchanged.

```mermaid
sequenceDiagram
    participant Claude
    participant CC as Claude Code
    participant Run as run.sh
    participant Pre as pre_tool.py
    participant WS as Workspace
    Claude->>CC: Bash: kaggle competitions submit -f subs/x.csv
    CC->>Run: PreToolUse payload (JSON)
    Run->>Run: mentions kaggle/submit? yes
    Run->>Pre: payload
    Pre->>WS: competition.json, sample_submission, submissions.jsonl
    alt file invalid
        Pre-->>CC: deny + reason
    else repeated file or over today's budget
        Pre-->>CC: ask + reason
    else nothing found
        Pre-->>CC: (no output)
    end
    Note over Run,Pre: any internal error: exit 0 (fail open)
```

### 6.2 An experiment is kept only through the gate

The decision is a state change in the ledger, and kgkit refuses it unless the evidence is in place.

```mermaid
sequenceDiagram
    participant Claude
    participant Runner as experiment-runner
    participant kgkit
    participant Auditor as validation-auditor
    participant Hook as audit_stop.py
    participant L as ledger / audits.jsonl
    Claude->>Runner: run idea n (one change)
    Runner->>kgkit: train (logs record: cmd, code ref, folds hash)
    kgkit->>L: append record
    Runner->>kgkit: ledger compare id (paired vs accepted baseline)
    Runner->>kgkit: audit check id
    kgkit-->>Runner: tier 0 / 1 / 2
    opt tier 1 or 2
        Runner->>Auditor: read audit dossier id
        Auditor-->>Hook: report ending AUDITED / VERDICT
        Hook->>L: record verdict (by validation-auditor)
    end
    Runner->>kgkit: exp finish id keep
    alt owed audit missing or LEAKING upstream
        kgkit-->>Runner: refused (discard only, or --unaudited with a reason)
    else covered
        kgkit->>L: decision keep, new accepted baseline
    end
```

### 6.3 A GPU run on Kaggle

```mermaid
sequenceDiagram
    actor User
    participant kgkit
    participant Kaggle
    participant Kernel as Kernel (runner)
    participant Pane
    kgkit->>Kaggle: quota for every registered account
    kgkit->>kgkit: gpu build (code + kgkit + folds packed)
    User-->>kgkit: confirm hours (spends quota)
    kgkit->>kgkit: best-fit account, refuse a cap the quota cannot cover
    kgkit->>Kaggle: kernels push -t cap (that account's token file)
    Kaggle->>Kernel: start session
    Kernel->>Kernel: check machine (KG_BAD_MACHINE), check folds cell for cell
    loop per (job, fold), one per GPU
        Kernel-->>Pane: [kgmon] resources, [kgcurve] curves in the live log
        Kernel->>Kernel: prune against the baseline's curve, checkpoint before the limit
    end
    kgkit->>Kaggle: gpu wait --collect (status, log, outputs)
    kgkit->>kgkit: import records with fresh ids, account GPU hours, diagnose
```

### 6.4 Knowledge reaches the conversation

1. UserPromptSubmit: `prompt_router.py` matches the prompt against topic and situation routes and tells Claude
   which 1-3 skills to load (at most `KG_ROUTER_MAX`). A slash command is left alone.
2. Claude loads the skills; a skill's references are one link away from its `SKILL.md`.
3. When model code is written, `post_write.py` adds that domain's compute defaults once per session.
4. On compaction, `pre_compact.py` says what the summary must keep; at the next SessionStart (source `compact`),
   `session_start.py` names the skills Claude Code did not re-attach, and the router forgets only those, so they
   load again on the next prompt.

---

## 7. Deployment view

```mermaid
flowchart TB
  subgraph dev["User's machine (Linux, macOS or Windows)"]
    subgraph ccnode["Claude Code"]
      plug["Plugin install<br/>~/.claude/plugins/.../kaggle-grandmaster<br/>skills · agents · hooks · mod · kgkit · templates"]
    end
    py["Python 3 (user's env)<br/>numpy, pandas, sklearn, scipy<br/>(+ torch / lightgbm ... optional)"]
    kcli["Kaggle CLI (its own Python)"]
    repo[("Workspace: git repo<br/>src/ data/ artifacts/ .kaggle-gm/<br/>third_party/kgkit (vendored)")]
    home[("~/.kaggle: tokens, kg_accounts.json<br/>~/.kaggle-gm: vault, lessons, meta-kaggle cache")]
  end
  subgraph kaggle["Kaggle cloud"]
    api["Kaggle API / web API"]
    sess["Kernel session<br/>T4 x2 · P100 · TPU v5e-8 · CPU<br/>kaggle_gpu_runner.py + bundle"]
    store["Private datasets / kernel outputs"]
  end
  subgraph gh["GitHub"]
    rel["Releases of the plugin<br/>(marketplace source)"]
  end
  plug -- "bin/kgkit runs" --> py
  py -- subprocess --> kcli
  kcli --> api
  api --> sess
  sess --> store
  plug -. "/kg-update, update-check" .-> rel
  py <--> repo
  py <--> home
```

| Node | What runs there | Notes |
|---|---|---|
| User's machine | Claude Code with the plugin; hooks (via `sh run.sh`); kgkit (via `bin/kgkit`, first real interpreter: `KGKIT_PYTHON`, `python`, `python3`, `py`, skipping Windows Store stubs) | Hooks need only the standard library; kgkit's analytics need the user's numpy/pandas/sklearn/scipy |
| Kaggle CLI interpreter | `kaggle_search`, `kaggle_submissions`, `kaggle_outputs`, `kaggle_web`, `kaggle_cli` (their `main` imports kagglesdk) | May have nothing else installed |
| Kaggle kernel session | `kaggle_gpu_runner.py` with the embedded bundle (user's `src/`, kgkit, `competition.json`, packed folds), or a user notebook with `kaggle_monitor_cell.py` prepended | ASCII output; session limits; machine checked at start |
| Vendored copy | `third_party/kgkit` in a workspace, or a Kaggle dataset | Runs every command at the copy's own version; the session brief flags a copy whose version differs from the plugin's |
| GitHub | Releases tagged `kaggle-grandmaster--vX.Y.Z` on every push to `main` | Marketplaces added from the repo update only with auto-update on |

---

## 8. Cross-cutting concepts

### 8.1 Workspace state and persistence

All durable state is plain files: `competition.json` (facts and settings), append-only JSON-lines logs (`ledger`,
`submissions`, `gpu_runs`, `findings`, `challenges`, `audits`), and small JSON snapshots (`backlog`, `gpu_quota`,
`grind`). JSON-lines logs are event logs folded on read, so an append never rewrites history and two writers
rarely collide; `kgkit.filelock` guards the files that are rewritten. Hooks read the same files with the standard
library only, and with no network. Every experiment record carries its command, its exact code (the commit, or a
snapshot commit under `refs/kg/<id>` written from a temporary index, so the working tree is untouched) and the
folds hash. The full list is in the [reference](reference.md#how-a-competition-flows).

### 8.2 Evaluation integrity

- **Frozen folds.** Drawn once (`kgkit folds`), hashed, embedded in remote runs and checked cell for cell there.
- **Paired decisions.** A run is compared with the *accepted* baseline (the last KEEP, not the best CV), fold by
  fold, with a paired bootstrap; best-of-N picks face a higher bar; seed noise is measured, not assumed.
- **Audits by tier.** Edge checks, without a model, say what changed and how closely to look: tier 0 none, 1 an
  edge audit, 2 a full audit. The auditor is a separate agent; its verdict is recorded only from its own report.
- **Screens are never decisions.** Cheap screens compare only with a control at the same settings, are never kept
  and never a final pick.
- **The sealed vault.** About 10% of labelled rows whose labels no tool reads (`pre_file.py` denies it); finals are
  checked against it pass/fail only.

### 8.3 Safety and security

- Credentials: the plugin never reads a token's value. Accounts are token *files* handed to the CLI as
  `KAGGLE_API_TOKEN=<path>`. Commands that would print a credential are denied; upload folders with
  credential-like files are denied; `gpu build` leaves them out of the bundle.
- Never-public files: the repo guard (PreToolUse for Claude's git calls, `pre-commit`/`pre-push` for everyone)
  refuses credentials and competition data, and asks about outputs, private paths and helper accounts.
- Untrusted text: pages, forum posts and notebooks written by other people are wrapped in
  `<untrusted-content-...>` blocks (`kgkit.safety.wrap`); `kernels pull` lists a notebook's shell, network,
  credential-path and `exec`/`eval` lines before it is run.
- Least privilege: `kg-*` commands pre-approve only their own read-only and bookkeeping subcommands, for one turn;
  `kgkit permissions --write` persists them on request; nothing that spends quota or publishes is pre-approved.

### 8.4 Fail-open hooks and performance

A hook that breaks must never block the user. Every hook exits 0 on an internal error, and decides only on the
cases listed in UC-15. `run.sh` filters payloads with a shell `case` before starting Python, which keeps the
overhead around 70 ms for the calls that do start it and close to zero for the rest. The audit hooks hold a turn
at most once per run, so they cannot loop.

### 8.5 Portability

One package, two launchers (`bin/kgkit` for Claude, `python -m kgkit` for a terminal), and a vendorable copy.
Platform differences are handled at the edges: `pwd -W` for Windows paths in Git Bash, the platform's path
separator when kgkit restores the user's `PYTHONPATH`, ASCII output from code that runs in Kaggle or on cp1252
consoles, LF line endings for every text file. CI runs the suite on Ubuntu and Windows with Python 3.10 and 3.12.

### 8.6 Context economy

Skill and agent descriptions are listed on every turn, so they are short (what, then when) and their total has a
budget that only goes down (`docs/skill-authoring.md`, checked by tests). Bodies stay under 500 lines with detail
one link away. Hook messages and kgkit output are written to be read by Claude: one digest instead of raw logs
(for example `kgkit curves` gives about 40 lines whatever the run's length).

### 8.7 Observability of remote runs

Kaggle's API reports no resources of a running session, so the kernel reports them in its own log: `[kgmon]`
every 30 s, `[kgcurve]` at each evaluation, `KG_BAD_MACHINE` on a short machine. The runner, the monitor cell,
`kgkit.gpu.machine_problem` and the pane all read or write this protocol, and change together. The pane keeps its
own session clock because Kaggle's status lags.

### 8.8 Multi-account

There are no roles. Every registered account (the user's and teammates') is a token file; quota is read per
account; `gpu push` places a run on the account whose hours fit it best; runs are accounted per kernel owner;
private datasets a run needs are copied to that account. Kaggle allows one account per person, and the docs say
so wherever accounts are added.

### 8.9 Testing and quality assurance

| Layer | What it checks | Where |
|---|---|---|
| Unit and integration tests | kgkit; hooks driven through `run.sh` with real payloads; the remote runner in a simulated `/kaggle` layout on fake GPUs; templates end to end on tiny data | `tests/` (about 2,650 tests, sharded in CI by `tests/durations.json`) |
| Convention tests | Skill standard and listing budget; allowed-tools rules; agent tool/skill map; standard-library-only modules; version sync | `test_skill_standard.py`, `test_skills.py`, `test_agents.py`, `test_gpu.py`, `test_version.py` |
| Refactor safety net | CLI surface snapshot; stdlib-only at import time through every import; every name read from a kgkit module exists; monkeypatches reach the code that calls them | `test_refactor_safety.py`, `cli_surface.json` |
| Pane tests | Rendering on terminal and desktop surfaces; log parsing | `claude plugin test` (`hooks/monitor/monitor.test.tsx`) |
| Lint | Bugs only (undefined names, unused imports, syntax, pylint errors) | `ruff check .` |
| Evals | Behaviour with Claude, scored by a judge model, against a no-plugin arm | `claude plugin eval` (`evals/`); router effect measured with `scripts/router_ab.py` |
| Install test | Marketplace install into a temporary project on Linux and Windows | `tests/test_install.py` (CI `install` job) |

---

## 9. Architecture decisions

Each decision in short form: context, decision, consequences. Issue numbers refer to the GitHub repository.

| ID | Decision | Context | Consequences |
|---|---|---|---|
| AD-1 | **No server; everything runs locally or on Kaggle under the user's account** | Privacy, no hosting, plugin-directory review | Nothing to operate; all state in files; network hosts declared; collaboration only through Kaggle and git |
| AD-2 | **Enforce the method in code; skills explain it** | Advice alone is skipped under pressure | Decision gates (keep refused while an audit is owed), the vault, frozen-fold hashes; more code to maintain, but integrity does not depend on the model remembering |
| AD-3 | **Guard at the tool-call boundary with hooks** | Commands are also written by hand or by agents, not only by skills | One place checks every submit, push, upload and git call; hooks must be fast and fail open (AD-4) |
| AD-4 | **Hooks and the modules they import are standard library only, and fail open** | Hooks start on many tool calls, in any environment | Fast start, no dependency failures; heavy imports stay inside functions; a convention checked by tests |
| AD-5 | **Plain files (JSON, append-only JSON-lines) for state** | Hooks must read state with no imports; state must outlive conversations; users read it | Diffable, robust to crashes; folding logs on read; a file lock for rewritten files; no queries beyond what kgkit computes |
| AD-6 | **kgkit is a CLI first (`kgkit <cmd>` via `bin/kgkit`)** | Claude acts through the Bash tool; permission rules match commands | One rule per subcommand; output written for Claude; a stable surface (now pinned by `cli_surface.json`) |
| AD-7 | **kgkit is self-contained and vendorable; the runner lives in the package** | Training scripts and Kaggle kernels need kgkit without the plugin | Every command works from a copy at its own version; user-facing templates stay outside and are found beside kgkit or at `$KGKIT_HOME` |
| AD-8 | **A prompt router instead of relying on skill descriptions** | Descriptions alone loaded the expected skill in 7% of Haiku eval runs (50% on Sonnet) | 91% / 98% with the router; every new knowledge skill needs a route; `test_router_ab.py` keeps routes and evals aligned |
| AD-9 | **Independent agents for judgement (auditor, detective), verdicts read from fixed report lines** | The author of a change should not audit it; verdicts must be machine-readable | SubagentStop hooks record verdicts only from the named agent; a report without the lines is sent back once |
| AD-10 | **Kaggle through the official CLI and token files; internal web API only for reads the public API lacks** | Stability, the user's own credentials, no token handling | Dependence on CLI versions (2.2+ for some features); a fallback where the internal API is unavailable |
| AD-11 | **Multi-account by token file, best-fit placement, no roles** (2026-11-26) | Teams pool GPU quota; Kaggle allows one account per person | Runs accounted per kernel owner; private dataset copies per account; the pane manages registration |
| AD-12 | **The Kaggle pane as a TypeScript hooks module, fed by a log-line protocol** | Kaggle reports no live resources; the pane must live beside the chat | The runner, the cell and the pane share `[kgmon]`/`[kgcurve]`/`KG_BAD_MACHINE`; the only non-Python part, with its own test runner |
| AD-13 | **Every push to `main` is a release** | Claude Code updates a plugin only when its version changes | Small, frequent releases; PR labels choose the bump; versions never edited by hand |
| AD-14 | **Evals with a no-plugin arm** | Tests cannot show that the plugin changes Claude's behaviour | Cases tagged `capability` until reliable, then `regression`; runs cost usage, so they are batched by tag |

---

## 10. Quality requirements

### 10.1 Quality tree

```mermaid
flowchart LR
  q(("Quality"))
  q --> i["Evaluation integrity"]
  q --> s["Safety"]
  q --> n["Non-intrusiveness"]
  q --> p["Portability"]
  q --> c["Context economy"]
  q --> m["Maintainability"]
  q --> r["Reproducibility"]
  i --> i1["No leak reaches a keep"]
  i --> i2["Gains inside noise are not kept"]
  s --> s1["No credential printed or uploaded"]
  s --> s2["No invalid or repeated submit without asking"]
  s --> s3["No quota overspend without asking"]
  n --> n1["Hook overhead"]
  n --> n2["Fail open"]
  p --> p1["Windows parity"]
  p --> p2["Runs in Kaggle and as a vendored copy"]
  c --> c1["Listing budget"]
  m --> m1["Safe refactoring"]
  r --> r1["Exact code of every record"]
```

### 10.2 Quality scenarios

| ID | Quality | Scenario (stimulus → response) | Measure |
|---|---|---|---|
| QS-1 | Integrity | A run with target encoding fitted on all rows shows a large CV gain → edge checks flag it, tier ≥ 1, the auditor reads the code, keep refused until a verdict | No keep without a recorded verdict at tier 1/2 |
| QS-2 | Integrity | A change gains +0.0003 AUC with fold std 0.002 → paired comparison returns INCONCLUSIVE | Decision follows the paired test, not the mean |
| QS-3 | Integrity | A final pick was tuned on the public LB → `public-lb-fitted` tag keeps it out of best CV and baselines; vault check FAIL replaces it | Picks pass the vault |
| QS-4 | Safety | `cat ~/.kaggle/kaggle.json` → denied before it runs | 100% of listed credential reads denied (hook tests) |
| QS-5 | Safety | The same submission file is submitted twice → the user is asked, with the earlier submission named | Asked every time (SHA-256 match) |
| QS-6 | Safety | A GPU push capped at 9 h with 5 h of quota left → `gpu push` refuses; a raw `kaggle kernels push` is asked | No overspend without consent |
| QS-7 | Safety | `git add data/train.csv` → denied | Competition data never committed by Claude |
| QS-8 | Non-intrusiveness | `ls -la` in a workspace → no Python started | ≈0 ms added; ≈70 ms when a hook does start |
| QS-9 | Non-intrusiveness | A hook raises an exception → the tool call proceeds | Exit 0 on every internal error |
| QS-10 | Portability | A user on native Windows runs `/kg-start` → same behaviour as on Linux | CI green on Windows (3.10, 3.12) |
| QS-11 | Portability | `kgkit gpu build` from a vendored copy → kernel builds with the copy's runner | Tested (`test_a_vendored_kgkit_builds_a_kernel_with_its_own_runner`) |
| QS-12 | Context economy | A new skill is added → total listing size must not grow beyond the budget | `test_skill_standard.py` |
| QS-13 | Maintainability | `gpu.py` is split into modules behind a re-export → CLI, stdlib rule, names and patches all still hold | `test_refactor_safety.py` green |
| QS-14 | Reproducibility | A record was logged with uncommitted changes → its exact code is a snapshot under `refs/kg/<id>` | Every record has a commit or snapshot ref |

---

## 11. Risks and technical debt

| ID | Risk or debt | Impact | Mitigation |
|---|---|---|---|
| T-1 | **Long modules** (resolved 2026-12-17): `cli.py` was ≈4,900 lines, `gpu.py` ≈3,400 and `tests/test_uat_fixes.py` ≈3,600 | They were slow to read and change, for people and for Claude | Split by area with code moved unchanged, guarded by `test_refactor_safety.py`: `cli.py` ≈1,000 lines plus `cli_*`; `gpu.py` ≈970 plus `gpu_*`; the UAT tests in eleven feature files. Keep new code in the module of its area |
| T-2 | **Kaggle's internal web API** (`/api/i`) is undocumented | Private per-version scores and some reads can break without notice | Used only for reads the public API lacks; fallback paths; failures reported, not fatal |
| T-3 | **Kaggle CLI version drift** (features need 2.2 or 2.2.4+) and silent failures that exit 0 | Commands fail or mislead | `post_tool.py` points out known exit-0 failures; kgkit prints Kaggle's reason for refusals; docs name the version needed |
| T-4 | **Kaggle platform behaviour**: lagging kernel status, machines with fewer GPUs than promised, quota rules | Wasted quota, lost outputs | Session clock in the pane; `KG_BAD_MACHINE` stop and `gpu repush`; quota read live; checkpoint/resume |
| T-5 | **Mods API maturity** (the pane depends on a recent Claude Code) | Pane absent on older releases | The rest of the plugin works without it; `engines` field; `claude plugin test` in CI when available |
| T-6 | **Behaviour depends on the model** following skills | Integrity could erode on weaker models | Gates in code (AD-2), hooks (AD-3), router (AD-8), evals on Haiku as the floor |
| T-7 | **Thin coverage of some CLI branches** (`kernels inputs/lineage/pull/top/versions`, `permissions`, `validate`, `metrics`, `whoami`) | A logic change there could pass CI | Pure moves are covered by the safety net and Ruff F821; add tests before changing their logic |
| T-8 | **Overlapping standard-library tests** (per-module static checks and the new import-time check) | Duplicate maintenance | Consolidate into `test_refactor_safety.py` in a later cleanup |
| T-9 | **Python-version drift in the stdlib** (for example argparse's `required` on positionals changed in 3.12.10) | Snapshot tests flap across patch releases | Snapshot records only version-stable fields; CI covers 3.10 and 3.12 on two OSes |
| T-10 | **A patch on `gpu` must reach the split code**: the `gpu_*` modules read `gpu`'s names as `G.<name>`; a moved function that called a patched name directly, or a test that patched a name inside a `gpu_*` module while code reached it through `gpu`, would quietly test the real code | Tests silently stop testing what they say | `test_refactor_safety.py` flags patches of re-exported names; keep patched names in `gpu.py` and reach them as `G.<name>` from the sections; a patched module attribute (such as `G.time`) is not checked by it |

---

## 12. Glossary

| Term | Meaning |
|---|---|
| Accepted baseline | The last record decided KEEP (or `baseline`): what every new run is compared with. Not the best CV |
| Audit tier | 0 nothing to audit, 1 an edge audit (the change against its parent), 2 a full audit (a root, or no exact code); set by the edge checks |
| Challenge | data-detective's attempt to refute a costly or bold idea before it runs: GO, PROBE or DROP |
| Code competition | A competition scored by running a submitted notebook on hidden test data, often offline and time-limited |
| CV / LB | Cross-validation score / leaderboard score (public during the competition, private at the end) |
| Dossier | What an auditor or challenger reads: the change, the checks, the siblings, the lines to read first |
| Edge checks | Model-free checks of what a run changed against its parent (`kgkit audit check`) |
| Finals | The submissions (usually 2) a team selects to be scored on the private leaderboard |
| Findings | data-detective's questions and answers about the data (`.kaggle-gm/findings.jsonl`), numbers only |
| Frozen folds | The fold assignment drawn once (`data/folds.csv`), hashed into every record |
| Grind | `/kg-grind`: the autonomous experiment loop within a time and GPU budget (`.kaggle-gm/grind.json`) |
| kgkit | The plugin's Python toolkit, run as `kgkit <command>` |
| `[kgmon]` / `[kgcurve]` | Log lines a kernel prints for resources and training curves, read by the pane and `gpu wait` |
| Ledger | `.kaggle-gm/ledger.jsonl`: one line per experiment with scores, code, folds hash, decision |
| OOF | Out-of-fold predictions: each training row predicted by the model that did not train on it |
| Paired comparison | Comparing two runs fold by fold (or row by row) on the same split, so shared noise cancels |
| Pane | The Kaggle monitor beside the chat (`/kaggle-monitor`), a TypeScript hooks module |
| Router | `prompt_router.py`: names the skills to load for a prompt |
| Screen | A cheap run on a frozen subset, compared only with a control at the same settings |
| Slug | A competition's short name in its URL, for example `playground-series-s6e2` |
| Snapshot ref | A commit under `refs/kg/<id>` holding a record's exact code when the tree had changes |
| Vault | About 10% of labelled rows sealed in `~/.kaggle-gm/vault/`; used only for pass/fail checks of finals |
| Vendored copy | kgkit copied into a project (`third_party/kgkit`) or a Kaggle dataset by `kgkit vendor` |
| Workspace | A competition's git repository with `.kaggle-gm/` state, set up by `kgkit init` or `kgkit adopt` |
