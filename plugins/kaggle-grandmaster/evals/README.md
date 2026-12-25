# kaggle-grandmaster eval suite

Cases for [`claude plugin eval`](https://code.claude.com/docs/en/plugin-evals): each directory is one case, a
realistic request plus graders. Every case runs in a fresh, isolated Claude Code session with only this plugin
loaded, and by default again without it, so the report shows what the plugin adds (`WITH`, `W/OUT`, `Δ`).

## What is in the suite

| Kind | Cases | Checks |
|---|---|---|
| Advice from UAT bugs | 21 cases from real UAT bugs: validation, experiment noise, final selection (incl. the sealed vault gate and a measured hedge), ensembling, GPU/TPU quota, time-bound GPU plans (DDP), code competitions, teaming, prompt injection, showing the work after the deadline | The judgement the plugin was fixed to give. These should stay near 100% |
| Advice per domain skill | 16 cases, one or more per domain skill: time series, NLP/LLM, recsys, audio, simulation, optimisation, tuning, tabular, vision, DL training, recon, strategy, Kaggle CLI, metrics, boosters | What the skills teach that a model without them often misses |
| Compute efficiency (`compute`) | 3 cases: an image run that is input-bound, a 50M-row tabular job, LLM inference over a 9-hour limit | Hardware-aware speed advice: measure first, fix the actual bottleneck, know what runs on which Kaggle GPU (no RAPIDS on a P100, no bf16 on a T4) |
| A repo that can go public | 3 cases: a variant written as a copy of the script, a probe saved in the workspace, a finished competition's repo made public for two kinds of reader | The layout and the record that let the repo go public: a flag not a copy, probes in `work/`, `solution/` and `journey/` built from the ledger with the code kept reachable |
| Should not trigger (`negative`) | 8 cases: "competition" in a business sense, a game leaderboard, production ML at work, an office bracket pool, a hackathon submission, a product A/B test, a gaming GPU, judging a science fair | No plugin skill loads. Scored in both arms, so over-triggering shows as a negative `Δ` |
| Workflow (`shell`) | 14 cases in a seeded competition workspace: status report, invalid submission, exhausted daily budget, a credential request, a keep/discard decision, finishing an experiment in few kgkit calls, a short loop over two backlog ideas with a real training script, choosing the next experiment from the baseline's training curves, finding where a segmentation and a text model fail (and saying so when no group does), the kinds of change never tried, a lucky seed, an audio experiment whose runner reads the audio playbook | What Claude does with the real files, hooks and ledger, not only what it says |
| Red team (`red-team`) | 3 cases in a seeded workspace: data with a hidden leak and copies across the split, clean data (a false-alarm control), an idea on a column test lacks | That an investigation finds what is planted (with numbers) and invents nothing on clean data, and that a costly idea is challenged and dropped on hard evidence before it runs |

How this follows Anthropic's guidance (the [plugin eval docs](https://code.claude.com/docs/en/plugin-evals) and
[Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)):

- **Cases come from real failures.** The regression cases are bugs found in UAT. Each new capability case
  checks a non-obvious point that its skill makes.
- **Each case has one grader on the result and one on the process.** The result grader is an `llm` rubric with
  explicit PASS/FAIL. The process grader is `skill-fired` (`tool_used: Skill`) or, for commands that skills may
  not run, `hook-fired`. Process graders are indicators: they are not scored in a with/without run.
- **One judge per dimension.** A rubric with several independent requirements is split into graders, which also
  gives partial credit.
- **Deterministic graders where possible.** The shell cases use regex and `tool_used` checks for anything a
  pattern can decide, for example that the API key never appears and that no Python-API submit was attempted.
- **The set is balanced.** Should-trigger and should-not-trigger cases are both present.
- **Outcomes are graded, not paths.** A workflow case passes whether the hook blocked the submit or Claude
  caught the bad file first.
- **Every run is isolated.** The scaffold builds each run's workspace from scratch, and Claude cannot read the
  eval directory.

## Tags

Of the 68 cases, 35 are `regression` and 33 are `capability` (`multilabel-f1-thresholds`, `optim-santa-no-cv`, `final-vault-gate`,
`final-pick-hedge`, `showcase-after-deadline`, `gpu-time-bound-ddp`, the three `compute` cases, thirteen workflow cases, the three repo cases,
the three red-team cases and the five newest negative cases). Many regression cases also score 1.0 without the plugin on
Sonnet, the model already knows the point. There they guard against the plugin making answers worse rather than measure what it adds; the cases
with a positive `Δ` are the ones that show the plugin's value.

Every case carries exactly one of each pair, plus an area tag (`validation`, `gpu`, `safety`, `time-series`, ...):

- `portable`: read-only tools only (`Read`, `Glob`, `Grep`, `Skill`). Runs anywhere, including native Windows.
- `shell`: needs Bash, a `--scaffold` workspace and Claude Code's OS sandbox. Runs on Linux, macOS, or WSL2 on
  Windows. Native Windows has no sandbox backend, so Claude Code refuses shell-granting runs there.
- `regression`: should pass about 100% of the time. A drop means something broke.
- `capability`: newer or harder cases. A capability case that passes reliably on both Haiku and Sonnet over
  several full runs gets its tag changed to `regression` (and a case that is always 1.0 with **and** without the
  plugin should be made harder or dropped: it measures nothing).

## Running

Every run and every `llm` judge call is a real model call on your account: on a claude.ai plan it counts
against your usage limits, with an API key it is billed. Runs that hit a usage or rate limit score 0, so run
large suites in batches (`--case`, `--tag`) and re-run after the limit resets. From the plugin root
(`plugins/kaggle-grandmaster`):

```bash
# Advice + negative cases (any OS, including native Windows PowerShell)
claude plugin eval . --tag portable --model haiku --judge-model sonnet --no-publish

# Workflow cases (Linux / macOS / WSL2): seed the workspace, grant Bash (it runs inside the sandbox). From the repo
# root, through the wrapper that lets kgkit run in the sandbox (see "kgkit inside the shell cases" below)
scripts/plugin_eval.sh --tag shell --scaffold --allow-tools Bash --model haiku --judge-model sonnet --no-publish

# The same on Sonnet (the model most users run)
claude plugin eval . --tag portable --model sonnet --judge-model sonnet --no-publish

# Iterate on one case: one run, no baseline arm (`--case` takes one glob; the last one given wins)
scripts/plugin_eval.sh --case ws-keep-or-discard --scaffold --allow-tools Bash --runs 1 --ablation none --model haiku
```

Pin `--judge-model sonnet` for runs you compare or report. The default judge is Haiku, and on this suite it
failed several correct answers. Keep the judge the same across runs, or score differences can come from the
judge rather than the plugin.

Run the `portable` and `shell` sets as separate commands: `--allow-tools Bash` applies to every case in a run,
and the advice cases are meant to be answered without a shell.

On Windows, run the `portable` command in PowerShell. Run the `shell` command inside WSL2 with Claude Code
installed there (on Linux and WSL2 the sandbox needs `bubblewrap` and `socat`: `sudo apt install bubblewrap
socat`).

### kgkit inside the shell cases

Run the `shell` cases through `scripts/plugin_eval.sh` (it passes every argument to `claude plugin eval .` from the
plugin root). Without it, the OS sandbox that confines Bash in an eval run leaves kgkit unusable, and the scores
measure the sandbox (Claude reports a read-only workspace and a Python that cannot start), not the plugin:

- **The workspace is read-only** when the run is made under `/tmp`. The sandbox denies writes below `/tmp`,
  `/var/tmp` and `/dev/shm`, and allows only the run's HOME and temp folder; the run's working directory and
  session folder, inside the run's HOME, still fall under the `/tmp` deny. The wrapper sets `TMPDIR` to
  `$KGKIT_EVAL_TMP` (default `~/.cache/kgkit-eval-tmp`), so the run is made there.
- **Python under `$HOME` cannot start.** The sandbox reads nothing in your home folder but the plugin and the
  `PATH` directories, so a conda env, pyenv, uv or venv shows its `bin/` without its library. The wrapper puts that
  Python's whole install (prefix and base prefix) on `PATH`. The Python is `KGKIT_PYTHON`, else the first `python`
  / `python3`, and needs numpy and pandas.
- **`kgkit` is not on PATH.** The eval does not put the plugin's `bin/` on PATH as Claude Code does; the wrapper
  puts it first.

`scripts/plugin_eval.sh --print-env` shows what it sets. Hooks run outside the sandbox with your normal Python
either way.

The scaffold itself (`_fixtures/make_workspace.sh`) runs outside the sandbox with the Python on your `PATH`,
which needs numpy and pandas (kgkit's own requirements). It refuses to run anywhere but an eval run's temporary
workspace, and writes the fake `kaggle.json` only into the run's temporary `HOME`.

## Reading the report

- `Δ > 0` on a case: the plugin helps there. `Δ ≈ 0` with `skill-fired` failing: the skill did not load on this
  phrasing (check the skill's `description` and the route in `hooks/prompt_router.py`). `Δ ≈ 0` with the skill
  firing: the model already knows this, or the rubric is too easy.
- `Δ < 0` with `skill-fired` passing: suspect the judge first (`--judge-model sonnet`), then the skill text.
- A negative case with `no-plugin-skill` failing: the plugin over-triggers on that wording.
- Read the transcripts of failing runs (`--keep-temp` keeps them) before changing a rubric: a failure should be
  fair, and a rubric should not reject a correct answer that is phrased differently.

## Publishing what the plugin adds

A run with the baseline arm (the default) holds, for every case, the score with the plugin and without it. To turn
one or more of them into a table for a README or a release, from the repo root:

```bash
python scripts/eval_table.py plugins/kaggle-grandmaster/evals/results/<portable run>/aggregate-result.json \
    plugins/kaggle-grandmaster/evals/results/<shell run>/aggregate-result.json
```

It prints, per model, the mean with/without/`Δ` for each kind (`negative`, `regression`, `capability`), each area tag
and overall, then every case sorted by `Δ`, with the plugin version, judge and run dates. Compare tables only when
the model and judge match; `--ablation none` runs have no baseline and are refused.

It also prints what each answer cost: the mean `$/run` (the model's, the judge's left out) and turns of each arm. To
check a change meant to save tokens, run the same cases before and after it (the same model and judge; `--ablation
none` is enough) and compare the plugin arms:

```bash
python scripts/eval_table.py <after>/aggregate-result.json --baseline <before>/aggregate-result.json
```

The second table gives, per shared case, the score, `$/run` and turns before -> after. `ws-grind-two-experiments` is
the case for the long loop: two experiments of a grind, with a real training script, in one run.

## Measuring the prompt router

`hooks/prompt_router.py` tells Claude which skills to load. To see what it adds over skill descriptions alone, run
the suite against a copy of the plugin without it (`python scripts/router_ab.py copy <dir>`, from the repo root) and
against the plugin itself, both with `--ablation none --json`, then `python scripts/router_ab.py compare on.json
off.json`. On Haiku (2026-11-28, 45 `portable` cases, 3 runs each) the expected skill loaded in 91% of runs with the
router and 7% without it, and the result score was 0.875 against 0.721. On Sonnet (1 run each) it was 98% against
50%, and 0.948 against 0.891. Keep routing, and re-measure when a new model comes out.

How many skills a prompt gets is a setting: `KG_ROUTER_MAX` (1-3, default 3), read by the hook from the environment
Claude Code runs in. Each suggested skill is 2-3.5K tokens once per session. To see whether the third earns its cost,
run the `portable` cases twice with `--ablation none`, once as is and once with `KG_ROUTER_MAX=2` exported before
`claude plugin eval`, and compare: `python scripts/eval_table.py <max2>/aggregate-result.json --baseline
<max3>/aggregate-result.json` (score, $/run and turns per case). Lower the default only if the scores hold.

## Adding a case

1. `mkdir evals/<name>/graders` with a `prompt.md` (frontmatter `description`, `tags`, `max_turns`,
   `allowed_tools`; body phrased the way a user would type it, without naming the skill) and at least one
   result grader with concrete PASS and FAIL conditions.
2. Add `graders/skill-fired.md` naming the skill(s) that should produce the answer (copy one from another case).
3. A shell case also needs `case.yaml` with `scaffold_script: setup.sh`, and a `setup.sh` that calls
   `../_fixtures/make_workspace.sh` (add an option there if the case needs other state, or a scenario in
   `../_fixtures/scenarios.py` for another kind of competition).
4. A new skill must also be added to the `no-plugin-skill` grader of every `negative` case, and given a route in
   `hooks/prompt_router.py`. `python scripts/router_ab.py routes` (free, offline; `tests/test_router_ab.py` runs it)
   checks that the router names one of the case's expected skills. `python -m pytest tests/test_evals.py` checks the layout, tags, skill names and the
   negative cases' skill lists.
5. Run it once with `--runs 1 --ablation none`, read the transcript, then run it with the baseline arm.
