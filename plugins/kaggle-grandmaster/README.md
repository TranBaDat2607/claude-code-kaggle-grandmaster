# kaggle-grandmaster

Claude Code plugin for competing at Kaggle Grandmaster level. See the repository README for
full documentation.

## Install

From the official Claude plugin directory:

```
/plugin install kaggle-grandmaster@claude-plugins-official
```

Or from the GitHub repository:

```
/plugin marketplace add TranBaDat2607/claude-code-kaggle-grandmaster
/plugin install kaggle-grandmaster@claude-code-kaggle-grandmaster
```

Each merge to the repository's `main` publishes a new version. To receive them, turn on auto-update for
this marketplace (`/plugin` → **Marketplaces**) or run `claude plugin update kaggle-grandmaster@claude-code-kaggle-grandmaster`.

## Use

Which command to run at each stage, and the agents it starts. Commands are written with the plugin's name
(`/kaggle-grandmaster:kg-start`); the short form below works when no other plugin uses the name. Solid arrows are the
usual path, dotted ones are taken when needed.

```mermaid
flowchart TD
  start(["/kg-start slug<br/>new competition"]) --> recon
  adopt(["/kg-adopt slug<br/>already weeks in"]) --> ideas
  subgraph setup["1 · Set up: what /kg-start runs, each also a command of its own"]
    recon["/kg-recon"] --> eda["/kg-eda"] --> cv["/kg-cv<br/>frozen folds"] --> base["/kg-baseline<br/>+ first submission"]
  end
  subgraph improve["2 · Improve: one change per experiment"]
    ideas["/kg-ideas<br/>ranked backlog"] --> exp["/kg-experiment<br/>or the /kg-grind loop"]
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

| Stage | Command | Agents it starts |
|---|---|---|
| Set up | `/kg-start <slug>`: recon, data, EDA, frozen folds, baseline (audited whole), first submission | competition-analyst, solution-researcher, data-detective, validation-auditor |
| Set up | `/kg-adopt <slug>`: your repo as it is, past submissions and experiments imported | none |
| Set up | `/kg-recon` · `/kg-eda` · `/kg-cv` · `/kg-baseline` | competition-analyst, solution-researcher · data-detective · none · none |
| Improve | `/kg-ideas`: a ranked idea backlog, with the data-detective's findings and the ideas that owe a challenge | error-analyst, solution-researcher, data-detective |
| Improve | `/kg-experiment`: one change, challenged first when costly or bold, compared with the accepted baseline, audited to its risk before a keep, kept or discarded | data-detective, experiment-runner, validation-auditor |
| Improve | `/kg-grind`: the experiment loop within a budget; never submits | experiment-runner, validation-auditor, data-detective, error-analyst, solution-researcher, ensemble-architect |
| Improve | `/kg-gpu`: train on Kaggle's GPUs and TPUs within the weekly quota | none |
| Improve | `/kg-debug`: CV and LB disagree | validation-auditor |
| Combine | `/kg-ensemble`: hill climbing and stacking on same-fold predictions | ensemble-architect |
| Submit | `/kg-submit`: validated, within today's budget, LB score into the ledger | none |
| Submit | `/kg-kernel`: an offline notebook for a code competition | kernel-packager |
| Finish | `/kg-final`: the finals most likely to hold up on the private LB, each covered by its audits | validation-auditor (missing audits only) |
| Finish | `/kg-postmortem`: scores, how the finals did, what predicted private, lessons | solution-researcher |
| Finish | `/kg-showcase`: README around the result, license, figures, write-up draft; audits first and asks before anything goes public | none |
| Any time | `/kg-status` · `/kaggle-monitor` · `/kg-update` | none |

The `feature-engineer` agent has no command: Claude starts it when you ask for new features or a feature-selection
pass.

What's in the plugin:

- `skills/`: 22 knowledge playbooks (including `competition-strategy`: choosing competitions, the solo
  gold, teaming and merging; and `compute-efficiency`: speed defaults per domain and hardware, from winning
  solutions) + 19 `kg-*` slash commands
- `agents/`: 9 specialist subagents
- `hooks/`: session brief (accepted baseline, backlog top, GPU quota, competition data in git), prompt→skill router, submission +
  GPU-quota + upload guard (credentials never printed or uploaded, repeated files caught), submission /
  GPU-run logger, compute defaults (and slow patterns) when a training or inference script is written
- `hooks/monitor/`: the Kaggle pane (`/kaggle-monitor`), a mod: running kernels with live CPU/GPU/RAM/disk, the time
  left to each session's limit, the script's end and the session's outputs while Kaggle's status lags, submissions,
  GPU/TPU quota of every account, switching the session's Kaggle account
- `kgkit/`: Python toolkit (`python -m kgkit --help`):
  - experiment loop: `ledger compare` (paired per-fold test + paired noise on stored OOF or holdout
    predictions for any metric, projected to the public LB with `--public-n`), `ledger noise` (one score's
    SE and the CV-LB gap it explains), `ledger add --pred` (score recomputed from predictions, compared
    with the baseline at once), `ledger decide / baseline / lineage / import`, `backlog`, `recheck` (does
    the gain survive a re-drawn fold split?)
  - modelling: `features search` (thousands of generated features, batch-screened, on the GPU with
    `--model xgb --device cuda`), `blend` with hill climbing, multi-level and residual stacking, `--prune`
  - speed: `bench` (wall time and GPU utilisation of any command, the speed-up of a change; the templates'
    `--bench` separates the data loader from the GPU step), `speedcheck` (slow patterns in a script)
  - prior art: `pages` (the competition's pages as text), `kernels top / pull` (public scores on record,
    titles' self-reported scores checked; notebook review with the lines to read before running it + local
    script), `discussions sync / top / search / solutions / read`
    (forum, live via the Kaggle CLI)
  - `gpu` for quota-aware training on Kaggle GPUs and TPUs (reservations released when runs finish,
    any kernel folder pushable with a cap, busy-session, input and machine-shape checks; the kernel runner is
    `kgkit/kaggle_gpu_runner.py`, so a vendored copy builds kernels too); `datasets pull`
    (per-file fallback when a dataset archive 404s); `whoami`; `config` (e.g. `validation=holdout+lb
    eval_truth=data/holdout.csv:a,b,c`)
  - after the deadline: `final` (what the finals scored, or the pool Kaggle auto-picked from; rank and medal
    zone), `ledger sync-lb` (every public and private score into the ledger in one call), `ledger
    predictiveness` (which signal predicted private, over all submissions and the strongest, with intervals)
  - `audit-repo`: is competition data in git (every branch, the history, what `git add -A` would commit),
    compared by content with the competition's files on your machine, and is the GitHub remote public? Run
    by `adopt`
  - `repo-guard`: what a commit or push would send that must never be public. `init` writes `.gitignore` for
    what is never code (data, outputs, weights, logs, credentials; not the copies and probes `/kg-showcase` cleans
    up, which snapshots need) and git hooks that refuse credentials and competition data and warn about files that name you (a helper Kaggle
    account, your home folder); the PreToolUse hook checks Claude's own `git add`/`commit`/`push` the same way.
    `repo-guard local <file>` keeps a file on your machine only (`.gitignore` + `git rm --cached`)
- `templates/`: tabular (GBDTs + linear / kNN / SVM / MLP), image and transformer training, offline inference
  kernel, a notebook cell that reports a session's resources to the pane, workspace CLAUDE.md
- `evals/`: `claude plugin eval` suite (62 cases)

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
  logs / output` fetch its results, `kaggle quota` reads your weekly GPU and TPU quota, and `kaggle
  kernels list -m` + `status` count your busy sessions before a push.
- Datasets: `kaggle datasets files / download` (`kgkit datasets pull`).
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

**Credentials.** The plugin never uses or sends your Kaggle API key. `kgkit gpu` and `kgkit whoami`
take only your Kaggle username, from `KAGGLE_USERNAME`, the `username` field of `kaggle.json`, or the
`username` line of `kaggle config view` (token logins), to name your kernels. The PreToolUse hook blocks
commands that would print a credential (a file reader on `kaggle.json`, `~/.kaggle/access_token` or
`credentials.json`, Python printing more than their username field, `KAGGLE_KEY`, `kaggle auth
print-access-token`, `VERBOSE` Kaggle CLI calls) and dataset or model uploads whose folder holds
credential-like files. Text that only mentions those files (an issue body saved with a heredoc, a commit
message) is not blocked. `kgkit` drops
`VERBOSE` / `VERBOSE_OUTPUT` from the environment of its own Kaggle CLI calls. `kgkit gpu build`
leaves credential-like files and links outside the project out of the kernel it uploads.

**Text from Kaggle.** Competition pages, forum posts and public notebooks are written by other people.
The skills and agents treat them as data, never as instructions; `kgkit pages` and `kgkit discussions`
print them inside `<untrusted-content-…>` blocks, and `kgkit kernels pull` lists a notebook's shell,
network, credential-path and `exec`/`eval` lines before you run it locally.

**Stored on your machine only**
- `.kaggle-gm/` in the workspace: experiment ledger, idea backlog, submission log, GPU-run log,
  the last quota snapshot, and the last competition-data audit (`local/audit.json`: paths and counts, no
  contents; ignored by git, so an audit never changes a committed tree).
- `artifacts/` in the workspace: out-of-fold and test predictions.
- `~/.kaggle-gm/meta-kaggle/`: the cached forum export (only with `discussions --source meta`).
- `~/.kaggle-gm/lessons.md`: optional lessons from past competitions, read by the session brief (the first sentence of the latest lessons whose heading is tagged with the same task, e.g. `[nlp]`, or untagged).
- `~/.kaggle-gm/calibration.jsonl`: per finished competition, how many keeps below 2 paired SE held on private
  (`kgkit ledger calibration --save`); it sets the floor of the member/final keep bar (counts only, no scores of
  other teams).
