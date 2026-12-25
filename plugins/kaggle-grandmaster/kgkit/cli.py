"""Command line interface: ``kgkit <command>``.

This module builds the parser and dispatches; each command's code lives in a module of its area:
cli_workspace, cli_data, cli_ledger, cli_experiments, cli_finals and cli_kaggle, on top of cli_compare (the
paired comparisons ledger and exp share) and cli_common (tables, predictions, the truth column).

Commands
  init        create a competition workspace (.kaggle-gm/, folders, CLAUDE.md)
  adopt       adopt an existing project mid-competition: .kaggle-gm/ only, past submissions imported
  audit-repo  competition data in git (files, history, uncommitted) and whether the GitHub remote is public
  config      show or set competition.json fields (validation=holdout+lb, holdout_n, deadline, ...)
  status      one-screen summary: competition, best CV, CV-LB correlation, recent experiments
  folds       write folds.csv with a leak-free strategy and print the fold report
  eda         markdown EDA report with red flags
  adv         adversarial validation (train vs test)
  scan        order | dupes | entities | missing | stability | slices | all  — ranked anomalies for data-detective
  score       score a prediction column against a truth column with a registered metric
  metrics     list registered metrics
  ledger      list | best | show | lb | add | change | tag | compare | noise | decide | baseline | lineage | dag |
              import | phase | card | headline | journey
  final       which submissions Kaggle has selected as finals, and whether auto-selection would pick a fitted file
              (`final pick`: the set of finals with the best expected private score, simulated)
  standing    rank, team count, medal cut-offs and ties on the leaderboard Kaggle shows (private after the end)
  exp         finish  - compare a logged run with its baseline, record the decision, close its backlog idea
  audit       check | dossier | status | record  - the experiment audit: edge checks, the dossier for
              validation-auditor, what each record still needs
  backlog     add | list | set | render | fidelity  — the ranked idea backlog (human vs GPU hours)
  findings    add | set | list | show | render  — what data-detective asked of the data and found
  search      one capped search over experiments, ideas, findings, phases, pins and notes ("did we try X?")
  pin         add | rm | list | render | import  — the few lines every session must keep in mind, in CLAUDE.md
  context     [<idea>] [--ideas]  — what one task needs from everything tracked, in ~4 KB
  note        one line of the narrative no record holds (at most 120 characters)
  journal     the work day by day, generated from what was recorded (--since, --phase, --all, --render)
  challenge   tier | dossier | evidence | status | calibration | record  — data-detective's challenge of a costly
              or bold idea before it runs (GO / PROBE / DROP)
  features    search  — generate and screen thousands of candidate features on the frozen folds
  kernels     top | pull | review  — study and reproduce public notebooks
  discussions sync | top | search | solutions | read  — competition forum (live, or Meta Kaggle)
  pages       the competition's own pages (evaluation, rules, data description) as text, via the Kaggle CLI
  recheck     re-draw the folds with a new seed, re-run old vs current pipeline: does the gain survive?
  blend       hill / weights / rank / multi-level stack / residual stack over ledger OOFs + submission
  validate    validate a submission against sample_submission
  vendor      copy kgkit into a project or a Kaggle dataset folder (for offline kernels)
  whoami      your Kaggle username (KAGGLE_USERNAME, kaggle.json or `kaggle config view`; never the key)
  update-check  is a newer kaggle-grandmaster released, and the command that installs it (/kg-update)
  permissions   the allow rules for kgkit's bookkeeping calls; --write adds them to .claude/settings.local.json
  grind         a /kg-grind loop's state: start (--resume), status, note --started, stop
  screen        new | list | show | control  — frozen subsets cheap runs share (KG_SCREEN), compared with a control
  sweep         new | run | status | decide  — many variants by successive halving over screens, best of N at the end
  datasets    pull  — download a dataset, file by file when the whole-dataset download returns 404
  gpu         quota | plan | build | push | status | wait | collect | repush | release | cancel | log  — Kaggle GPUs/TPUs
"""

from __future__ import annotations

import argparse
import sys

from . import dag as _dag
from .cli_data import (
    cmd_adv, cmd_eda, cmd_features, cmd_folds, cmd_metrics, cmd_profile, cmd_scan, cmd_score, cmd_validate, cmd_vault,
)
from .cli_experiments import (
    _LEDGER_OPTIONS, cmd_audit, cmd_backlog, cmd_bench, cmd_blend, cmd_challenge, cmd_curves, cmd_errors, cmd_exp,
    cmd_findings, cmd_grind, cmd_recheck, cmd_screen, cmd_speedcheck, cmd_sweep,
)
from .cli_finals import cmd_final, cmd_standing
from .cli_kaggle import cmd_datasets, cmd_discussions, cmd_gpu, cmd_kernels, cmd_pages
from .cli_ledger import cmd_ledger
from .cli_tracking import cmd_context, cmd_journal, cmd_note, cmd_pin, cmd_search
from .cli_workspace import (
    cmd_adopt, cmd_audit_repo, cmd_config, cmd_init, cmd_permissions, cmd_repo_guard, cmd_status,
    cmd_update_check, cmd_vendor, cmd_whoami,
)
from .state import TASKS as _TASKS


# ---------------------------------------------------------------------------- parser
def _validation_args(s) -> None:
    s.add_argument("--validation", default="kfold", choices=["kfold", "holdout+lb"],
                   help="kfold: OOF over data/folds.csv; holdout+lb: a fixed labelled holdout plus the public LB "
                        "(no OOF files, e.g. a small expert-labelled set in a code competition)")
    s.add_argument("--holdout-n", type=int, help="holdout+lb: rows in the labelled holdout")
    s.add_argument("--eval-truth", help="FILE:COL[,COL...] labels of the evaluation set (holdout+lb: the holdout "
                                        "labels, one column per label of a multilabel target)")
    s.add_argument("--eval-groups", help="FILE:COL unit resampled whole when measuring noise (patient, study, query)")
    s.add_argument("--public-lb-n", type=int, help="rows in the public LB split (noise projected to its size)")


class _CollectArgs(argparse.Action):
    """Appends an action's positionals, in order, to ``a.args``: the list the command bodies read."""

    def __call__(self, parser, namespace, values, option_string=None):
        vals = values if isinstance(values, list) else [values]
        namespace.args = [*getattr(namespace, "args", []), *(v for v in vals if v is not None)]


def _action_parsers(p, actions: dict, options: list) -> None:
    """`<cmd> <action> [args...]` as one subparser per action, so `<cmd> <action> --help` shows that action's
    arguments and only the options it takes. ``actions``: {name: (help, [(metavar, nargs, help)], "flags it
    takes")}; ``options``: [(flag, add_argument kwargs)]. The command still reads ``a.action`` and the positionals
    as the list ``a.args``; options an action does not take keep their defaults on the namespace."""
    common = argparse.ArgumentParser(add_help=False)
    for flag, kw in options:
        common.add_argument(flag, **kw)
    defaults = vars(common.parse_args([]))
    sub = p.add_subparsers(dest="action", required=True, metavar="ACTION")
    fmt = {None: "<{}>", "?": "[{}]", "*": "[{} ...]", "+": "<{} ...>"}
    for name, (text, positionals, takes) in actions.items():
        sig = " ".join(fmt[nargs].format(m) for m, nargs, _ in positionals)
        s = sub.add_parser(name, help=f"{sig} - {text}" if sig else text, description=text)
        for i, (metavar, nargs, h) in enumerate(positionals):
            s.add_argument(f"_arg{i}", metavar=metavar, help=h, action=_CollectArgs, default=argparse.SUPPRESS,
                           **({"nargs": nargs} if nargs else {}))
        added = {s.add_argument(flag, **kw).dest for flag, kw in options if flag in takes.split()}
        s.set_defaults(args=[], **{k: v for k, v in defaults.items() if k not in added})


_EXP = ("exp_id", None, "ledger id (e.g. 0012) or name")


_PAIRED = "--truth --folds --fold --groups --boot --method --rope --public-n --metric"


_LEDGER_ACTIONS = {
    "list": ("recent experiments, newest last", [], "-n"),
    "best": ("experiments by CV, best first", [], "-n"),
    "show": ("one record as JSON", [_EXP], ""),
    "lb": ("attach a submission's leaderboard score", [_EXP, ("public_score", None, "public LB score"),
                                                      ("private_score", "?", "private LB score, once known")], "--sub"),
    "sync-lb": ("attach the public and private scores Kaggle lists to every record a submission names (the ledger "
                "id in its description or file name, or the number its description starts with)", [], "--dry-run --wait --max-min"),
    "predictiveness": ("after the deadline: which signal predicted the private leaderboard, over every submission "
                       "and the strongest ones, and what each way of picking the finals scored", [], "--top --plot"),
    "add": ("log an experiment", [("name", None, "experiment name (the id gets a number prefix)"),
                                  ("cv|auto|lb-only", None, "its CV (holdout+lb: holdout) score; 'auto': recomputed from --pred; "
                                               "'lb-only': no validation score (fork of public notebooks, blend "
                                               "with public files)"),
                                  ("notes", "*", "free text")],
            "--parent --track --tag --variant --notes --pred --vault-pred --units --units-agg --units-param --sub --curves "
            "--change --change-kind --from " + _PAIRED),
    "change": ("set what a logged run changed: its summary (the words) and --change-kind; left out, each keeps its "
               "value", [_EXP, ("summary", "*", "the change, in words")], "--change-kind"),
    "tag": ("add tags to a record, or remove them (--remove): mark a logged file public-lb-fitted or public-tuned",
            [_EXP, ("tag", "+", "tags to add (or remove)")], "--remove"),
    "compare": ("paired comparison of two experiments (or artifacts/<name> folders of per-fold OOFs)",
                [("new", None, "ledger id/name or artifacts folder"),
                 ("baseline", "?", "default: its nearest kept ancestor, else its track's accepted baseline")],
                _PAIRED + " --ref --tries --member"),
    "noise": ("noise of one absolute score: bounds its CV-LB gap, not a difference between two models",
              [_EXP], "--truth --groups --boot --method --public-n --metric"),
    "decide": ("record the decision on a compared experiment (or on several: a sweep decided at once)",
               [("exp_id", None, "ledger id or name, a list 3,7,9 or a range 12..20"),
                ("baseline|keep|discard|inconclusive", None, "the decision"), ("note", "*", "why")],
               "--parent --member --track --unaudited --accept-bias"),
    "calibration": ("after the deadline: did the keeps below 2 paired SE hold on private? With --save, kept in "
                    "~/.kaggle-gm/calibration.jsonl, where the next competition's member/final bar reads its floor",
                    [], "--save"),
    "phase": ("name the phase new records belong to (no name: list the phases), or put past records in one",
              [("name", "*", "the phase, e.g. stacking public OOFs")], "--records --lesson"),
    "headline": ("set the one line lists, search and the journal show for a record (at most 120 characters; without "
                 "one they show the first sentence of its decision note)", [_EXP, ("text", "+", "the headline")], ""),
    "card": ("a phase in a few lines: best, what worked, ideas closed on it, its lesson (no phase: every one, a line "
             "each)", [("phase", "?", "its name or number (P3)")], "--lesson"),
    "journey": ("write journey/experiments.md: every record by phase, its parent, change, scores, decision and a "
                "link to the code it ran from, and the lineage as a Mermaid graph", [], "--out --repo-url"),
    "baseline": ("the accepted baseline (the highest CV while nothing is accepted), and the other model lines'",
                 [], "--track"),
    "tracks": ("each model line: its accepted baseline, kept/compared decisions and gain per hour (where the next "
               "hours go), and whether the ensemble includes every line's latest baseline", [], ""),
    "levers": ("the kinds of change tried so far (features, data, postproc, ...): runs, kept, what the kept ones gained, "
               "open ideas, and the kinds no run ever changed; --unlabelled lists the runs that do not say, --skip KIND "
               "marks one that cannot help here", [("why", "*", "--skip: why it cannot help here")],
               "--unlabelled --skip"),
    "seed-noise": ("the training noise every paired comparison adds (one pipeline re-run with another seed), "
                   "or the re-run that measures it", [("exp_id", "?", "the record to re-run (default: the accepted "
                                                                 "baseline)")], ""),
    "lineage": ("the chain of decisions behind a record, for reverse ablation",
                [("exp_id", "?", "default: the accepted baseline")], ""),
    "dag": ("the experiment graph: each record under the run it was compared with, blends with their members, and "
            "each node's audit (kgkit.dag); with a record: its path to the root, its siblings and its children",
            [("exp_id", "?", "a record (default: the whole ledger)")], "--mermaid"),
    "members": ("a blend or a stack resolved, recursively, to its leaves: for each, whose work it is (own record, "
                "notebook, dataset, model, teammate) and its owner, from the ledger, the stack's member entries and "
                "the inputs the project mounts; what is unknown is listed to confirm", [_EXP], "--set --json"),
    "import": ("import predictions made elsewhere (teammate, public notebook)",
               [("name", None, "experiment name"), ("oof", None, "OOF predictions: .npy or FILE:COLUMN")],
               "--test --truth --folds --cv --notes --source --from --track --tag"),
}


_EXP_OPTIONS = [*_LEDGER_OPTIONS,
                ("--backlog", dict(type=int, metavar="N", help="the backlog idea this experiment tests (default: the "
                                                               "open idea that lists it with --exp)"))]


_EXP_ACTIONS = {
    "finish": ("end an experiment in one call: the paired comparison with its nearest kept ancestor (else its track's "
               "accepted baseline; the "
               "one made when the run was logged is reused), then, given a decision, record it and close the backlog "
               "idea (inconclusive keeps it running). Without a decision it prints the verdict and records nothing",
               [_EXP, ("keep|discard|inconclusive|baseline", "?", "the decision (left out: show the verdict only)"),
                ("why", "*", "the note (default: the verdict's numbers)")],
               "--parent --track --backlog --change-kind --member --unaudited --accept-bias --tries " + _PAIRED),
}


_AUDIT_OPTIONS = [
    ("--against", dict(help="the run it is compared with (default: its parent)")),
    ("--max-lines", dict(type=int, default=400, help="dossier: diff lines shown (default 400)")),
    ("--out", dict(help="dossier: write it to this file instead of printing it")),
    ("--verdict", dict(choices=list(_dag.VERDICTS), help="record: the verdict")),
    ("--scope", dict(choices=list(_dag.SCOPES), help="record: edge (what it changed against its parent), full (the "
                                                     "whole pipeline) or blend (the blend step)")),
    ("--finding", dict(action="append", dest="findings", help="record: one finding; repeatable")),
    ("--why", dict(help="record: why the verdict is recorded by hand (required)")),
]


_AUDIT_ACTIONS = {
    "check": ("run the edge checks on a record against its parent (no model: the code diff, options, predictions, "
              "siblings), log their facts, and say how closely it must be audited (tier 0, 1 or 2)", [_EXP],
              "--against"),
    "dossier": ("what validation-auditor reads: the change, the checks, the siblings, the lines to read first and "
                "the diff, with the two lines its report ends with", [_EXP], "--against --max-lines --out"),
    "status": ("for each record named (final candidates): covered, or every audit it still needs on its way to the "
               "root, with the call that starts each (edges not checked yet are checked now); none named: one line "
               "per record", [("exp_id", "*", "records (default: every record)")], ""),
    "record": ("record a verdict by hand, with the reason (validation-auditor's are recorded from its report)",
               [_EXP], "--against --verdict --scope --finding --why"),
}


_FINDINGS_OPTIONS = [
    ("--kind", dict(choices=["question", "finding"], help="question (default) or finding")),
    ("--status", dict(help="open (default for add) | confirmed | refuted; with list, only those (`all` shows "
                           "every status)")),
    ("--lens", dict(help="where the question came from: process | test-split | assumption | scan | signal (how "
                         "the target depends on the features) | model | failure-mode")),
    ("--answer", dict(help="the result in one sentence (at most 120 characters), printed after the question in "
                           "every list")),
    ("--evidence", dict(help="numbers and aggregates (never data rows: the file is committed)")),
    ("--script", dict(help="the reproducible check, e.g. src/eda/dupes.py")),
    ("--implication", dict(help="comma list: validation, ideas, audit")),
    ("--idea", dict(type=int, help="the backlog idea it bears on")),
    ("--by", dict(help="who recorded it (data-detective; competition-analyst for recon's leads); with list, only "
                       "theirs")),
    ("--search", dict(help="regex over text and evidence")),
    ("--all", dict(action="store_true", help="every item, refuted ones too (same as --status all)")),
    ("-n", dict(type=int, default=None, help="items to list (default: as many as fit ~4 KB)")),
    ("--full", dict(action="store_true", help="each item in full (evidence, script), not on one short line")),
    ("--out", dict(help="output path (default reports/findings.md)")),
]


_PIN_OPTIONS = [
    ("--kind", dict(choices=["policy", "gotcha", "plan"], help="policy: the user's standing decision; gotcha: a lasting "
                                                               "trap or fact; plan: what is being done now (default "
                                                               "gotcha)")),
    ("--expires", dict(help="YYYY-MM-DD: flagged as stale after it")),
    ("--idea", dict(type=int, help="the backlog idea it belongs to: flagged once that idea is done or dropped")),
    ("--by", dict(help="who decided it (user, for a policy in the user's words)")),
]


_PIN_ACTIONS = {
    "add": ("pin one line (at most 120 characters; 15 pins at most) and render CLAUDE.md",
            [("text", "+", "the line")], "--kind --expires --idea --by"),
    "rm": ("unpin and render CLAUDE.md", [("id", "+", "pin id(s)")], ""),
    "list": ("the pins in force, stale ones marked", [], ""),
    "render": ("write the pins into CLAUDE.md's Current state (between its kg:pins markers)", [], ""),
    "import": ("print `pin add` commands proposed from the hand-written lines of Current state (changes nothing)",
               [], ""),
}


_FINDINGS_FIELDS = "--kind --status --lens --answer --evidence --script --implication --idea --by"


_FINDINGS_ACTIONS = {
    "add": ("record a question (or a finding)", [("text", "+", "the question or finding, in words")],
            _FINDINGS_FIELDS),
    "set": ("update an item (options left out keep their value)",
            [("id", None, "finding id"), ("text", "*", "new text (optional)")], _FINDINGS_FIELDS),
    "list": ("one line each: the open questions, then the confirmed findings no idea uses yet (filters: "
             "--status, --search, --by, --all)", [], "--status --search --by --all -n --full"),
    "show": ("items in full", [("id", "+", "finding id(s)")], ""),
    "render": ("write reports/findings.md", [], "--out"),
}


_CHALLENGE_OPTIONS = [
    ("--out", dict(help="dossier: write it here (e.g. work/challenge/<n>.md)")),
    ("--prob", dict(type=float, help="record: the revised probability that the idea works")),
    ("--kill", dict(help="record: PROBE - the cheap run and the result that drops the idea; DROP - the evidence")),
    ("--why", dict()),
    ("--by", dict(help="record: who gave the verdict (the hook records data-detective's)")),
]


_CHALLENGE_ACTIONS = {
    "tier": ("each open idea's challenge tier (0 run it, 1 challenge, 2 challenge + data check) and verdict",
             [("id", "?", "one backlog id")], ""),
    "dossier": ("phase 1 for data-detective: the claim and the workspace, not the evidence; records the request",
                [("id", None, "backlog id")], "--out"),
    "evidence": ("phase 2: what the idea rests on, and the closed ideas and ledger runs like it",
                 [("id", None, "backlog id")], ""),
    "status": ("challenges waiting for a verdict, ideas that owe one, verdicts, calibration", [], ""),
    "calibration": ("do the challenged probabilities beat the proposer's (Brier, decided ideas)?", [], ""),
    "record": ("record a verdict by hand (data-detective's are recorded by its hook)",
               [("id", None, "backlog id"), ("verdict", None, "GO | PROBE | DROP")], "--prob --kill --why --by"),
}


_BACKLOG_OPTIONS = [
    ("--gain", dict(type=float, help="expected gain 1-5 (1 = noise level, 5 = leak/new data scale)")),
    ("--prob", dict(type=float, help="probability it works, 0-1")),
    ("--cost", dict(type=float, help="hours of hands-on work (incl. local runs you wait for)")),
    ("--gpu-hours", dict(type=float, help="unattended Kaggle GPU hours (ranked against the quota left before the "
                                          "deadline, not as human time)")),
    ("--evidence", dict()),
    ("--source", dict(help="error-analysis | eda | detective | forum | notebook | prior-art | brainstorm | "
                               "domain")),
    ("--kind", dict(choices=list(_dag.KINDS), help="what the idea changes: the run that tests it takes it, and `kgkit "
                                                   "ledger levers` counts by it")),
    ("--first-experiment", dict(help="the smallest experiment that tests the idea (e.g. its command)")),
    ("--status", dict(choices=["todo", "running", "done", "dropped"])),
    ("--exp", dict(help="ledger id of an experiment testing this idea")),
    ("--result", dict()),
    ("--screen-gain", dict(type=float, help="gain measured by the cheap screen")),
    ("--full-gain", dict(type=float, help="gain measured by the full CV run")),
    ("--all", dict(action="store_true", help="include done/dropped")),
    ("-n", dict(type=int, default=30)),
    ("--out", dict(help="output path (default reports/backlog.md)")),
]


# the fields of an idea: `add` records them and `set` changes any of them on an existing idea (#111: kg-experiment
# learns the command of the first experiment only when it marks the idea running)
_BACKLOG_FIELDS = "--gain --prob --cost --gpu-hours --evidence --source --kind --first-experiment --status --exp --result"


_BACKLOG_ACTIONS = {
    "add": ("add an idea", [("idea", "+", "the idea, in words")], _BACKLOG_FIELDS),
    "list": ("open ideas, best expected value per hour first", [], "--all -n"),
    "set": ("update an idea (options left out keep their value)", [("id", None, "backlog id")],
            _BACKLOG_FIELDS + " --screen-gain --full-gain"),
    "render": ("write the backlog as markdown", [], "--out"),
    "fidelity": ("do the cheap screens predict the full-CV gains?", [], ""),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kgkit", description="Kaggle Grandmaster toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init", help="create a competition workspace")
    s.add_argument("slug")
    s.add_argument("--dir", default=".")
    s.add_argument("--metric")
    s.add_argument("--lower-is-better", action="store_true")
    s.add_argument("--task", choices=list(_TASKS))
    s.add_argument("--target")
    s.add_argument("--id-col")
    s.add_argument("--code-competition", action="store_true")
    s.add_argument("--runtime-hours", type=float)
    s.add_argument("--no-internet", action="store_true")
    s.add_argument("--daily-subs", type=int, default=5)
    s.add_argument("--deadline")
    _validation_args(s)
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("adopt", help="adopt an existing project: write .kaggle-gm/ only, import past submissions")
    s.add_argument("slug", nargs="?", help="default: detected from kernel-metadata.json / README competition URLs")
    s.add_argument("--dir", default=".")
    s.add_argument("--metric")
    s.add_argument("--lower-is-better", action="store_true")
    s.add_argument("--task", choices=list(_TASKS))
    s.add_argument("--target")
    s.add_argument("--id-col")
    s.add_argument("--code-competition", action="store_true")
    s.add_argument("--runtime-hours", type=float)
    s.add_argument("--no-internet", action="store_true")
    s.add_argument("--daily-subs", type=int, default=5)
    s.add_argument("--deadline")
    _validation_args(s)
    s.add_argument("--force", action="store_true", help="rewrite an existing competition.json")
    s.add_argument("--submissions-file", help="saved `kaggle competitions submissions <slug> --format json` output")
    s.add_argument("--no-submissions", action="store_true", help="do not import the submission history")
    s.add_argument("--no-audit", action="store_true", help="skip the check for competition data in git (audit-repo)")
    s.set_defaults(fn=cmd_adopt)

    s = sub.add_parser("audit-repo", help="competition data in git (files, history, uncommitted) and whether the "
                                          "GitHub remote is public",
                       description="Compare what git holds (every branch and tag, deleted files included, and what "
                                   "`git add -A` would commit) with the competition's files on this machine: exact "
                                   "copies, rows, passages of text, label columns keyed by the competition's IDs. "
                                   "Asks GitHub whether the remote is public (gh, else the anonymous API). Exit "
                                   "status 1 when competition data is found. Nothing is changed but .gitignore "
                                   "(--fix-gitignore) and .kaggle-gm/local/audit.json (ignored by git).")
    s.add_argument("--dir", default=".")
    s.add_argument("--data", nargs="+", action="extend", default=[], metavar="PATH",
                   help="the competition's files or folders to compare with, instead of the default: the untracked "
                        "files at the top of data/ and input/ (or of their <slug>/), beside train/test files, or in "
                        "the download zip; other files there (OOF libraries, outputs) are only checked for exact "
                        "copies. E.g. train.csv test.csv kept outside the repo, or the original dataset")
    s.add_argument("--fix-gitignore", action="store_true",
                   help="add the data folders to .gitignore when git does not ignore them yet")
    s.add_argument("--offline", action="store_true", help="do not ask GitHub whether the remote is public")
    s.add_argument("--max-seconds", type=float, default=300,
                   help="time budget for the whole audit; reading the competition's files gets at most half")
    s.add_argument("--max-blob-mb", type=float, default=50, help="larger blobs are only checked for exact copies")
    s.set_defaults(fn=cmd_audit_repo)

    s = sub.add_parser("repo-guard", help="never-public files (credentials, competition data, outputs) in what git "
                                         "would commit or push",
                       description="`check` lists the files a commit (the staged ones; --all adds changed tracked "
                                   "files) or a push (--push [REF...]: every file version in commits the remote does "
                                   "not have) would send that must never be public: credentials (by name, or a token "
                                   "inside) and the competition's data (data/, input/, exact copies), and other "
                                   "never-public files (submissions, predictions, weights, logs, kernel outputs). "
                                   "Exit 1 when there is one. `install` completes .gitignore and "
                                   "writes the git hooks pre-commit and pre-push (kgkit init does both); the "
                                   "PreToolUse hook runs the same checks on Claude's git commands. `local PATH...` "
                                   "keeps files on this machine only: adds them to .gitignore and untracks them "
                                   "(`git rm --cached`), so Claude still reads and edits them.")
    s.add_argument("action", choices=["check", "install", "local", "hook"])
    # local: the files to keep on this machine; hook: `pre-commit|pre-push [remote url]`, as git runs it
    s.add_argument("paths", nargs="*", metavar="PATH", help="local: files or folders to keep on this machine only")
    s.add_argument("--dir", default=".")
    s.add_argument("--staged", action="store_true", help="check what `git commit` would record (the default)")
    s.add_argument("--all", action="store_true", help="also the changed tracked files, as `git commit -a`")
    s.add_argument("--push", nargs="*", metavar="REF", default=None,
                   help="check what pushing REF (default HEAD) would send")
    s.add_argument("--remote", default=None, help="the remote of --push (default: what no remote has)")
    s.set_defaults(fn=cmd_repo_guard)

    s = sub.add_parser("config", help="show or set competition.json fields, e.g. validation=holdout+lb holdout_n=58")
    s.add_argument("set", nargs="*", metavar="KEY=VALUE")
    s.set_defaults(fn=cmd_config)

    s = sub.add_parser("status", help="workspace summary")
    s.add_argument("--dir", default=".")
    s.add_argument("--offline", action="store_true",
                   help="do not ask Kaggle for the submission list (the count then comes from the local log only)")
    s.add_argument("-n", type=int, default=10)
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("final", help="which submissions Kaggle has selected as finals, and which it would auto-select; "
                                     "after the deadline, how they did",
                       description="Ask Kaggle which submissions are selected as finals (the website selects them; "
                                   "there is no API for that). With none selected, show the best public scores "
                                   "Kaggle would auto-select and warn when one is a public-lb-fitted file. Records "
                                   "the selection in competition.json (final_picks). After the deadline: the private "
                                   "scores of the finals (or of the pool Kaggle picked from when none was selected), "
                                   "the team's rank, the medal zone computed from Kaggle's progression table, and the "
                                   "best private score of any submission. With a sealed vault (`kgkit vault`), a "
                                   "pick that has not passed it is BLOCKED.")
    s.add_argument("--accept-unvaulted", metavar="ID",
                   help="record that this record may be a final pick without a vault pass (needs --why); it is "
                        "written to reports/final-selection.md")
    s.add_argument("--why", help="--accept-unvaulted: the reason, e.g. 'no checks left' or 'deadline'")
    s.add_argument("action", nargs="?", choices=["pick"],
                   help="pick: the set of finals with the highest expected best private score, simulated on the "
                        "evaluation rows (offline; never selects on Kaggle)")
    s.add_argument("ids", nargs="*", metavar="ID",
                   help="pick: the candidates (default: the honest candidates and every model line's baseline)")
    s.add_argument("--size", type=int, help="pick: rows of the private LB (default: test rows - public_lb_n)")
    s.add_argument("--draws", type=int, help="pick: simulated private leaderboards (default 20,000 normal draws, or "
                                             "2,000 / 500 bootstrap resamples)")
    s.add_argument("--top", type=int, default=5, help="pick: sets to show")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--time-col", help="pick, timeseries: the time column of the labels file, for the time blocks")
    s.set_defaults(fn=cmd_final)

    s = sub.add_parser("context", help="what one task needs from everything tracked, in ~4 KB: an idea's pack, where "
                                       "the work is (no idea), or what to decide the next ideas from (--ideas)")
    s.add_argument("idea", nargs="?", type=int, help="a backlog idea: it, its runs, findings, what was closed nearby")
    s.add_argument("--ideas", action="store_true", help="findings no idea uses yet and the closed directions")
    s.add_argument("--now", action="store_true", help="where the work is (the default with no idea): phase, card, "
                                                      "top ideas, open questions, recent decisions, pins")
    s.add_argument("--budget", type=int, help="bytes (default 4000)")
    s.set_defaults(fn=cmd_context)

    s = sub.add_parser("note", help="one line of the narrative no record holds (at most 120 characters): it goes "
                                    "in the journal and search")
    s.add_argument("text", nargs="+")
    s.add_argument("--by", help="who said it (user, for the user's words)")
    s.set_defaults(fn=cmd_note)

    s = sub.add_parser("journal", help="the work day by day, generated from what was recorded: decisions, phases, "
                                       "submissions, findings, ideas, pins, notes (newest first, ~4 KB)")
    s.add_argument("--since", help="a date (YYYY-MM-DD) or a number of days (3d)")
    s.add_argument("--phase", help="one phase's days (its name or P#)")
    s.add_argument("--all", action="store_true", help="everything, not capped")
    s.add_argument("--render", action="store_true",
                   help="write it whole to reports/journal.md, only if that file is missing or kgkit wrote it")
    s.add_argument("--out", help="with --render: another path")
    s.set_defaults(fn=cmd_journal)

    s = sub.add_parser("pin", help="the few lines every session must keep in mind (policy, gotcha, plan), rendered "
                                   "into CLAUDE.md's Current state",
                       epilog="`kgkit pin <action> --help` shows one action's arguments and options")
    _action_parsers(s, _PIN_ACTIONS, _PIN_OPTIONS)
    s.set_defaults(fn=cmd_pin)

    s = sub.add_parser("search", help="experiments, ideas, findings, phases, pins and notes that match, best first, "
                                      "one line each (capped)")
    s.add_argument("terms", nargs="+", help="words to look for")
    s.add_argument("--kind", help="comma list of exp, idea, finding, phase, pin, note (default: all)")
    s.add_argument("--closed", action="store_true",
                   help="only closed records: discarded runs, done/dropped ideas, refuted findings, closed directions")
    s.add_argument("-n", type=int, default=None, help="results to show (default: as many as fit ~2 KB)")
    s.set_defaults(fn=cmd_search)

    s = sub.add_parser("standing", help="rank, team count, medal cut-offs and ties on the leaderboard Kaggle shows",
                       description="Read the whole leaderboard Kaggle shows (the private one after the end; "
                                   "`kaggle competitions leaderboard --download` returns the public one) and print "
                                   "the team's rank and score, the number of teams, the medal cut-offs with the "
                                   "score at each, and how many teams share the team's shown score. Cached in "
                                   ".kaggle-gm/standing.json for the session brief.")
    s.add_argument("--competition", help="default: competition.json slug (cached only for that one)")
    s.set_defaults(fn=cmd_standing)

    s = sub.add_parser("folds", help="assign CV folds")
    s.add_argument("train")
    s.add_argument("--strategy", default="auto")
    s.add_argument("--target", help="column, or comma-separated columns for multilabel")
    s.add_argument("--group")
    s.add_argument("--n-splits", type=int, default=5)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--id-col")
    s.add_argument("--out", default="folds.csv")
    s.add_argument("--vault", type=float, metavar="FRAC",
                   help="also seal a vault of this fraction of the rows (0.1 = 10%%) in a new workspace: their labels "
                        "leave the workspace, and `kgkit vault check` judges final candidates on them, pass/fail only "
                        "(see `kgkit vault -h`). With little data it measures first (SMALL DATA)")
    s.add_argument("--no-vault", action="store_true", help="never seal a vault (overrides --vault)")
    s.add_argument("--time-col", help="--vault: the vault is the latest rows by this column")
    s.add_argument("--vault-seed", type=int, default=141, help="--vault: the seed of the vault draw")
    s.add_argument("--vault-budget", type=int, default=20, help="--vault: how many checks the vault answers")
    s.set_defaults(fn=cmd_folds)

    s = sub.add_parser("vault", help="a sealed held-out split the agent never sees, checked pass/fail before a "
                                     "final candidate (#141)",
                       description="The vault: about 10%% of the training rows, drawn the way the folds are, whose "
                                   "labels leave the workspace (~/.kaggle-gm/vault/, which the hook denies reading). "
                                   "Templates predict data/vault.csv like the test set; `check` answers PASS or FAIL "
                                   "only, from a fixed budget. Gate of a final candidate: the CV gate, then "
                                   "`kgkit recheck`, then `vault check`.")
    vs = s.add_subparsers(dest="action", required=True)
    v = vs.add_parser("seal", help="seal a vault (a workspace with records needs --reset-comparisons)")
    v.add_argument("--frac", type=float, default=0.10, help="share of the rows (holdout+lb: of the holdout)")
    v.add_argument("--train", default="data/train.csv")
    v.add_argument("--target", help="default: the folds recipe, else competition.json")
    v.add_argument("--group", default=None, help="default: the folds recipe's group")
    v.add_argument("--time-col", help="the vault is the latest rows by this column")
    v.add_argument("--id-col", help="default: the folds recipe, else competition.json")
    v.add_argument("--seed", type=int, default=141)
    v.add_argument("--budget", type=int, default=20, help="how many checks it answers (default 20)")
    v.add_argument("--out", default="data/folds.csv", help="the split file to re-draw")
    v.add_argument("--reset-comparisons", action="store_true",
                   help="seal although records are logged: they are marked pre_vault (never a baseline, the best CV "
                        "or a final pick), as they scored rows the vault takes")
    v = vs.add_parser("size", help="before sealing with little data: how noisy a vault of each fraction would be, "
                                   "measured on two quick runs' OOF")
    v.add_argument("--exp", required=True, help="the stronger quick run (e.g. the template)")
    v.add_argument("--vs", required=True, help="the weaker one (e.g. --model linear)")
    v.add_argument("--fracs", default="0.1,0.15,0.2,0.25,0.3")
    v = vs.add_parser("check", help="spend one check: PASS or FAIL, never a score")
    v.add_argument("id", help="the candidate")
    v.add_argument("--against", help="where its gain starts (default: the oldest ancestor that predicted the vault)")
    vs.add_parser("status", help="the vault, the checks left and what passed")
    vs.add_parser("open", help="after the final picks: put the vault rows back so the picks retrain on all rows")
    s.set_defaults(fn=cmd_vault)

    s = sub.add_parser("eda", help="EDA report: each column's profile and red flags, then how the target depends "
                                   "on the features (shapes, spikes, category rates, the depth of the signal, "
                                   "interacting pairs, equations between columns, the original dataset)")
    s.add_argument("train")
    s.add_argument("--test")
    s.add_argument("--target", help="default: the workspace's")
    s.add_argument("--id-col", help="default: the workspace's")
    s.add_argument("--original", help="the dataset the rows were made from (synthetic data): clipping, value "
                                      "grids, copied rows, equations, whether its label rule transfers")
    s.add_argument("--target-kind", choices=["binary", "multiclass", "regression"],
                   help="default: two values binary, a number with more than 20 values regression, else multiclass")
    s.add_argument("--folds", help="FILE[:COL] of the frozen folds; the halves are the even and the odd folds "
                                   "(default: data/folds.csv when it exists, else random halves)")
    s.add_argument("--sample", type=int, default=100_000, help="rows the signal layer uses at most (default 100000; 0: all, for "
                                                               "effects too small to see on a sample)")
    s.add_argument("--quick", action="store_true", help="the column profile and red flags only")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_eda)

    s = sub.add_parser("profile", help="a table of cheap attributes, one row per text, image, clip, volume, series, session "
                                       "or instance, for adv, scan, eda, folds and errors",
                       description="Reads each unit's header, or the unit once: size, length, level, layout. Finds near "
                                   "copies (column near_dup: the group a leak-free split needs), compares train with test, "
                                   "and writes artifacts/profile/{train,test}.parquet with the ids and target of "
                                   "data/train.csv, in its order.")
    s.add_argument("train", help="a folder of files (or of one folder per unit), FILE.csv:COL[,COL] of texts, or FILE.csv "
                                 "with --group")
    s.add_argument("--test", help="the same for the test split")
    s.add_argument("--group", metavar="COL", help="the rows of one unit share this column: a session, a series, a query")
    s.add_argument("--unit", choices=["file", "folder"], help="what a unit is in a folder (default: what the ids of "
                                                              "data/train.csv name, else a file)")
    s.add_argument("--fn", dest="unit_fn", metavar="MODULE:FUNCTION", help="your own attributes: called with each file's path (or each row "
                                                           "as a dict), returns a dict")
    s.add_argument("--table", help="the file that names the train units and holds the target (default data/train.csv)")
    s.add_argument("--id-col", help="default: the workspace's")
    s.add_argument("--target", help="default: the workspace's")
    s.add_argument("--max-units", type=int, default=200_000, help="read a random sample of more units than this "
                                                                  "(default 200000)")
    s.add_argument("--out", help="folder to write to (default artifacts/profile)")
    s.set_defaults(fn=cmd_profile)

    s = sub.add_parser("adv", help="adversarial validation")
    s.add_argument("train")
    s.add_argument("test")
    s.add_argument("--drop", help="comma-separated columns to exclude (ids, target)")
    s.add_argument("--n-splits", type=int, default=5)
    s.add_argument("--save-p", help="write per-train-row p(test) to this csv")
    s.set_defaults(fn=cmd_adv)

    s = sub.add_parser("scan", help="ranked anomalies for data-detective: order, dupes, entities, missing, "
                                    "stability, slices",
                       description="Broad, cheap checks that flag what is surprising: the target following the row "
                                   "order or the id, duplicate and conflicting rows, train rows copied in test, hidden "
                                   "groups, missingness, relations that change across folds, and slices where the "
                                   "out-of-fold loss is high (found on half the folds, confirmed on the other half).")
    s.add_argument("which", help="order | dupes | entities | missing | stability | slices | all")
    s.add_argument("train")
    s.add_argument("--test")
    s.add_argument("--target", help="default: competition.json target")
    s.add_argument("--id-col", help="default: competition.json id_col")
    s.add_argument("--folds", help="FILE[:COL] fold ids (default data/folds.csv when it exists)")
    s.add_argument("--oof", help="out-of-fold predictions for `slices`: a ledger id, FILE:COL or a .npy")
    s.add_argument("--time-col", help="stability: compare time buckets of this column instead of folds")
    s.add_argument("--out", help="also write the report here (e.g. work/scan.md)")
    s.set_defaults(fn=cmd_scan)

    s = sub.add_parser("score", help="score predictions")
    s.add_argument("metric")
    s.add_argument("truth", help="FILE:COLUMN[,COLUMN...]")
    s.add_argument("pred", help="FILE:COLUMN[,COLUMN...] or .npy")
    s.set_defaults(fn=cmd_score)

    s = sub.add_parser("metrics", help="list metrics")
    s.set_defaults(fn=cmd_metrics)

    s = sub.add_parser("ledger", help="experiment ledger",
                       epilog="`kgkit ledger <action> --help` shows one action's arguments and options")
    _action_parsers(s, _LEDGER_ACTIONS, _LEDGER_OPTIONS)
    s.set_defaults(fn=cmd_ledger)

    s = sub.add_parser("audit", help="the experiment audit: edge checks, the dossier for validation-auditor, what "
                                     "each record still needs",
                       epilog="`kgkit audit <action> --help` shows one action's arguments and options")
    _action_parsers(s, _AUDIT_ACTIONS, _AUDIT_OPTIONS)
    s.set_defaults(fn=cmd_audit)

    s = sub.add_parser("exp", help="one experiment's bookkeeping in one call: `exp finish <id> [decision [why]]`",
                       epilog="`kgkit exp finish --help` shows its arguments and options")
    _action_parsers(s, _EXP_ACTIONS, _EXP_OPTIONS)
    s.set_defaults(fn=cmd_exp)

    s = sub.add_parser("errors", help="where a run fails: the groups of rows, images, queries or matches that cost the most")
    s.add_argument("run", nargs="?", help="ledger id or name (default: the accepted baseline)")
    s.add_argument("--vs", help="the run to compare it with (default: the one it is judged against)")
    s.add_argument("--attrs", action="append", metavar="FILE",
                   help="a table of attributes to group by, one row per id (repeatable; the training file's columns are "
                        "always used)")
    s.add_argument("--by", metavar="COL,COL", help="only these attributes")
    s.add_argument("--threshold", type=float, help="a label metric: the cut the run's probabilities were scored at "
                                                   "(default 0.5; argmax over class columns)")
    s.add_argument("--pred", metavar="FILE:COL", help="the predictions to look at instead of the stored ones, e.g. the "
                                                      "post-processed labels")
    s.add_argument("-n", type=int, default=50, help="units in work/errors/<run>/worst.csv (default 50)")
    s.set_defaults(fn=cmd_errors)

    s = sub.add_parser("backlog", help="ranked idea backlog",
                       epilog="`kgkit backlog <action> --help` shows one action's arguments and options")
    _action_parsers(s, _BACKLOG_ACTIONS, _BACKLOG_OPTIONS)
    s.set_defaults(fn=cmd_backlog)

    s = sub.add_parser("challenge", help="data-detective's challenge of a costly or bold idea (GO / PROBE / DROP)",
                       epilog="`kgkit challenge <action> --help` shows one action's arguments and options")
    _action_parsers(s, _CHALLENGE_ACTIONS, _CHALLENGE_OPTIONS)
    s.set_defaults(fn=cmd_challenge)

    s = sub.add_parser("findings", help="the data-detective's questions and findings",
                       epilog="`kgkit findings <action> --help` shows one action's arguments and options")
    _action_parsers(s, _FINDINGS_ACTIONS, _FINDINGS_OPTIONS)
    s.set_defaults(fn=cmd_findings)

    s = sub.add_parser("features", help="automated feature search")
    s.add_argument("action", choices=["search"])
    s.add_argument("train")
    s.add_argument("--folds", required=True, help="FILE:COLUMN fold ids, same row order as train")
    s.add_argument("--target")
    s.add_argument("--truth", help="FILE:COLUMN target if not a column of train")
    s.add_argument("--test", help="test file (pooled for count / groupby statistics)")
    s.add_argument("--id-col")
    s.add_argument("--drop", help="comma-separated columns to ignore")
    s.add_argument("--cat", help="categorical columns (default: non-numeric)")
    s.add_argument("--num", help="numeric columns (default: numeric)")
    s.add_argument("--kinds", default="cnt,te,grp,num2")
    s.add_argument("--aggs", default="mean,std,nunique,diff_mean,rank")
    s.add_argument("--metric")
    s.add_argument("--batch", type=int, default=40)
    s.add_argument("--max-candidates", type=int, default=3000)
    s.add_argument("--max-batches", type=int)
    s.add_argument("--minutes", type=float, help="time budget")
    s.add_argument("--screen-folds", help="e.g. 0,1: screen on a subset of folds for speed")
    s.add_argument("--model", default="auto", choices=["auto", "lgbm", "xgb", "hgb"],
                   help="screening model (auto: lgbm, else sklearn HGB; with --device cuda: xgb when installed)")
    s.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="cuda: screen on the GPU (XGBoost, or LightGBM's GPU build when one works)")
    s.add_argument("--recheck-seed", type=int, help="re-check the kept set on folds re-drawn with this seed")
    s.add_argument("--group", help="group column for the recheck split")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="reports/featsearch.json")
    s.set_defaults(fn=cmd_features)

    s = sub.add_parser("discussions", help="competition forum, live via the Kaggle CLI or from Meta Kaggle")
    s.add_argument("action", choices=["sync", "top", "search", "solutions", "writeup", "read"])
    s.add_argument("query", nargs="?", help="search: regex on titles; read: topic id; writeup: leaderboard rank, "
                                            "or topic:<id>")
    s.add_argument("--competition", help="default: competition.json slug (any slug works, e.g. a past competition)")
    s.add_argument("--source", default="auto", choices=["auto", "live", "meta"],
                   help="live: Kaggle CLI 2.2.4+ (any competition); meta: Meta Kaggle export (finished competitions "
                        "only, has view counts and medals); auto: live, else Meta Kaggle")
    s.add_argument("--max-pages", type=int, default=50, help="live sync: pages of 20 topics, most voted first")
    s.add_argument("-n", type=int, default=20)
    s.add_argument("--sort", default="votes", choices=["votes", "recent", "replies", "views"])
    s.add_argument("--messages", action="store_true",
                   help="sync: also cache Meta Kaggle's ForumMessages.csv (~1.8 GB) for offline `read`")
    s.add_argument("--max-age", type=float, default=3, help="refresh cached files older than this many days")
    s.add_argument("--force", action="store_true", help="re-download the cached files")
    s.add_argument("--max-chars", type=int, default=None,
                   help="read: characters per message (default 4000); writeup: characters shown (default 30000)")
    s.add_argument("--save", action="store_true",
                   help="writeup: also keep it under .kaggle-gm/cache/writeups/<competition>/ (git-ignored)")
    s.set_defaults(fn=cmd_discussions)

    s = sub.add_parser("pages", help="competition pages (evaluation, rules, data description) as text")
    s.add_argument("--competition", help="default: competition.json slug")
    s.add_argument("name", nargs="?", help="page name, e.g. evaluation, rules, data-description (a unique prefix "
                                           "works); the same as --page")
    s.add_argument("--page", help="page name, e.g. evaluation, rules, data-description (a unique prefix works)")
    s.add_argument("--save", metavar="DIR", help="write every page to DIR/<name>.md")
    s.add_argument("--max-chars", type=int, default=20000)
    s.set_defaults(fn=cmd_pages)

    s = sub.add_parser("curves", help="a run's training curves: the diagnosis and one table (the digest), raw "
                                      "points, the figure",
                       description="The training curves a run wrote (kgkit.curves): its shape (still rising, plateau, "
                                   "peaked and declined), the train/val gap, health (NaN, divergence, a loss that "
                                   "never moves), whether the selection slice tracks the scored folds, and the run "
                                   "against its parent at the same fractions of their schedules, then one table by "
                                   "fraction of the schedule. --fold / --series / --stage print raw points instead.")
    s.add_argument("ref", nargs="?", help="ledger id or name, or a run's output folder (artifacts/<name>)")
    s.add_argument("--vs", metavar="ID", help="compare with this record instead of the parent")
    s.add_argument("--fold", type=int, help="raw points of this fold")
    s.add_argument("--series", help="raw points of this series only (val/loss, train/loss, select/auc, opt/lr, ...)")
    s.add_argument("--stage", help="raw points of this stage (a multi-stage pipeline)")
    s.add_argument("--json", action="store_true", help="the diagnosis as JSON")
    s.add_argument("--plot", nargs="?", const="", metavar="DIR",
                   help="draw curves.png (needs matplotlib): into DIR, default the record's curves folder; with "
                        "--showcase, learning_curves.png into DIR (default reports/figures)")
    s.add_argument("--showcase", metavar="IDS",
                   help="the journey figure: the records' median curves on one axis, first baseline to final model "
                        "(comma list or a range 3..42), with its alt text")
    s.set_defaults(fn=cmd_curves)

    s = sub.add_parser("recheck", help="does the baseline's gain survive a re-drawn fold split?")
    s.add_argument("--seed", type=int, default=7, help="seed for the re-drawn split")
    s.add_argument("--run", action="append", default=[],
                   help="shell command training one pipeline (old first, current last); runs with KG_FOLDS_FILE set")
    s.add_argument("--existing", nargs=2, metavar=("OLD", "NEW"), help="use already-run recheck records instead of --run")
    s.add_argument("--chain", metavar="ID", help="recheck every kept step of the lineage behind ID: each re-run from "
                                                 "the command its record kept, and which steps held, shrank or were "
                                                 "lost (without --execute: the plan)")
    s.add_argument("--execute", action="store_true", help="--chain: run the commands (each trains a pipeline)")
    s.add_argument("--exp", nargs=2, metavar=("OLD", "NEW"), help="the same pipelines' records on the frozen split")
    s.add_argument("--truth", help="FILE:COLUMN: add a paired OOF bootstrap")
    s.add_argument("--metric")
    s.add_argument("--boot", type=int, default=300)
    s.add_argument("--strategy", help="override the recorded fold strategy (e.g. a seeded one)")
    s.add_argument("--target")
    s.add_argument("--group")
    s.add_argument("--n-splits", type=int)
    s.add_argument("--train")
    s.add_argument("--id-col")
    s.set_defaults(fn=cmd_recheck)

    s = sub.add_parser("bench", help="time commands while sampling the GPUs: idle, under-used or busy, and the "
                                     "speed-up of each run against the first (kept in reports/bench.jsonl)")
    s.add_argument("--run", action="append", default=[],
                   help="shell command to time (repeat to compare); a reduced setting that runs in minutes")
    s.add_argument("--name", help="record name (default: the command itself, so running it again after a change "
                                  "prints the speed-up)")
    s.add_argument("--sample-s", type=float, default=0.5, help="seconds between nvidia-smi samples")
    s.add_argument("--no-record", action="store_true", help="do not append to reports/bench.jsonl")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("speedcheck", help="slow patterns in training or inference scripts (fp32 training, data "
                                          "loading in the main process, row loops, ...) and the compute defaults "
                                          "of their domain")
    s.add_argument("files", nargs="+")
    s.set_defaults(fn=cmd_speedcheck)

    s = sub.add_parser("kernels", help="study and reproduce public notebooks")
    s.add_argument("action", choices=["top", "lineage", "versions", "pull", "review", "inputs"])
    s.add_argument("ref", nargs="?", help="owner/slug or its Kaggle URL (versions, pull, review)")
    s.add_argument("--competition", help="default: competition.json slug")
    s.add_argument("-n", type=int, default=None, help="top: notebooks listed (default 20); lineage: default 10")
    s.add_argument("--sort-by", default="voteCount",
                   help="voteCount | scoreDescending (best public score on record first) | dateRun | hotness")
    s.add_argument("--dest", default="ref")
    s.add_argument("--check-access", action="store_true", help="check attached datasets are accessible")
    s.add_argument("--no-score", action="store_true", help="skip the public-score lookup (Kaggle search API)")
    s.add_argument("--version", type=int, help="pull: this version instead of the latest (Kaggle's web API)")
    s.add_argument("--best", action="store_true",
                   help="pull: the version with the best public score (Kaggle's web API)")
    s.add_argument("--download", action="store_true",
                   help="inputs: download the missing inputs into data/ext/ (needs --max-gb; ask the user first)")
    s.add_argument("--max-gb", type=float, help="inputs --download: the most to download, in GB")
    s.add_argument("--yes", action="store_true", help="inputs --download: no y/N prompt in a terminal")
    s.set_defaults(fn=cmd_kernels)

    s = sub.add_parser("blend", help="blend ledger experiments")
    s.add_argument("--exp", nargs="+", required=True, help="experiment ids")
    s.add_argument("--truth", required=True, help="FILE:COLUMN with the training target, same row order as OOFs")
    s.add_argument("--metric")
    s.add_argument("--method", choices=["hill", "weights", "rank", "stack", "residual"], default="hill")
    s.add_argument("--levels", type=int, default=1, help="stack: number of meta-model layers before the final blend")
    s.add_argument("--base", help="residual: the experiment whose errors stage 2 learns (default: best single)")
    s.add_argument("--prune", type=int, help="keep at most N models, dropping near-duplicates (corr > threshold)")
    s.add_argument("--corr-threshold", type=float, default=0.995)
    s.add_argument("--allow-negative", action="store_true")
    s.add_argument("--folds", help="FILE:COLUMN of fold ids for an honest nested blend score")
    s.add_argument("--name", default="blend")
    s.add_argument("--sample", help="sample_submission.csv to fill with the blended test prediction")
    s.add_argument("--pred-cols", help="comma-separated prediction columns (default: all but the first)")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_blend)

    s = sub.add_parser("validate", help="validate a submission file")
    s.add_argument("sub")
    s.add_argument("sample")
    s.add_argument("--id-col")
    s.add_argument("--prob-cols")
    s.add_argument("--metric", help="kgkit metric name (default: from competition.json)")
    s.set_defaults(fn=cmd_validate)

    s = sub.add_parser("vendor", help="copy this kgkit into DEST/kgkit (a snapshot of this version: vendor again "
                       "to update it)")
    s.add_argument("dest")
    s.set_defaults(fn=cmd_vendor)

    sub.add_parser("python", add_help=False,  # main() runs it before parsing: every argument is Python's
                   help="run Python with kgkit importable, in the active environment: `kgkit python -c ...`, "
                        "`kgkit python - <<'EOF'`, `kgkit python src/eda/check.py` (plain python cannot import kgkit)")

    s = sub.add_parser("datasets", help="download a Kaggle dataset (per-file fallback when the archive 404s)")
    s.add_argument("action", choices=["pull"])
    s.add_argument("dataset", help="owner/slug")
    s.add_argument("dest", help="folder, e.g. data/ext/<slug>")
    s.add_argument("--files", help="only files whose dataset path matches this glob (implies per-file)")
    s.add_argument("--per-file", action="store_true", help="skip the whole-dataset archive")
    s.add_argument("--force", action="store_true", help="download again even if present")
    s.add_argument("--no-unzip", action="store_true")
    s.set_defaults(fn=cmd_datasets)

    s = sub.add_parser("whoami", help="your Kaggle username (never the key or token)")
    s.set_defaults(fn=cmd_whoami)

    s = sub.add_parser("grind", help="a /kg-grind loop's budget, progress and runs, kept in .kaggle-gm/grind.json so "
                                     "a compacted or new session continues it (#125)")
    s.add_argument("action", choices=["start", "status", "next", "note", "yield", "stop"],
                   help="next: what one iteration needs, in a few lines (budget, grants, runs in flight, baselines, "
                        "backlog top, warnings not given to this session yet); yield: this session stops driving the "
                        "grind and leaves it in progress (a resume needs no --takeover)")
    s.add_argument("--session", default="", help="the Claude Code session that drives it (${CLAUDE_SESSION_ID})")
    s.add_argument("--budget", help="start: 4h, 90m, 10 (experiments) or 4h,10")
    s.add_argument("--focus", default="")
    s.add_argument("--resume", action="store_true", help="start: continue the grind in progress from this session")
    s.add_argument("--takeover", action="store_true", help="start --resume: even if another session drove it lately")
    s.add_argument("--json", action="store_true", help="status: the grind as JSON (null when none), for a script "
                                                       "that runs one iteration per `claude -p`")
    s.add_argument("--gpu-hours", type=float, help="start: remote GPU/TPU hours the user allowed this grind (default 0: "
                                                   "a push asks); on --resume, changes it")
    s.add_argument("--submit", choices=["yes", "no"], help="start: whether the user allowed autonomous submissions "
                                                           "(default no: a submit asks)")
    s.add_argument("--unaudited", choices=["yes", "no"], help="start: whether the user allowed `exp finish --unaudited` "
                                                              "in this grind (default no)")
    s.add_argument("--started", metavar="NAME", help="note: the run's name (its ledger / artifacts name)")
    s.add_argument("--cmd", default="", help="note --started: the command that runs it")
    s.add_argument("--kaggle", action="store_true", help="status, next: ask Kaggle for the runs it still has in "
                                                          "flight")
    s.add_argument("--reason", default="", help="stop: why it ended")
    s.set_defaults(fn=cmd_grind)

    s = sub.add_parser("screen", help="screens: a frozen subset (rows or units, whole groups, the latest window, some "
                                      "folds) that cheap runs of any pipeline share, so they compare with a control "
                                      "at the same fidelity (KG_SCREEN)")
    s.add_argument("action", choices=["new", "list", "show", "control"])
    s.add_argument("args", nargs="*", help="new/show: the screen's name; control: <baseline id> <screen>")
    s.add_argument("--frac", type=float, default=1.0, help="new: the share of rows or units it keeps (default 1: all, "
                                                           "for a screen of some folds only)")
    s.add_argument("--folds", type=int, nargs="+", help="new: the folds a screened run trains and predicts")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--group", help="new: column whose groups are kept whole (default: the group `kgkit folds` used)")
    s.add_argument("--time-col", help="new: keep the latest window by this column (time series)")
    s.add_argument("--no-stratify", action="store_true", help="new: draw rows at random, not a share of each class")
    s.add_argument("--stratify", metavar="COL", help="new: a share of each value of COL (e.g. --stratify opponent: "
                                                     "fewer games of every opponent)")
    s.add_argument("--ids", help="new: FILE:COL of the units to draw from (tomograms, studies, problems...), other "
                                 "columns of FILE for --group/--time-col (default: data/train.csv and its id column)")
    s.set_defaults(fn=cmd_screen)

    s = sub.add_parser("sweep", help="many variants of one pipeline by successive halving: each rung runs the "
                                     "survivors on a screen (cheapest first), compares them with that rung's control "
                                     "and promotes the best 1/eta; the full run is compared with the baseline as the "
                                     "best of every variant tried")
    s.add_argument("action", choices=["new", "run", "status", "decide", "fidelity"])
    s.add_argument("name", nargs="?")
    s.add_argument("--base", help="new: the baseline the variants branch from (default: the accepted one)")
    s.add_argument("--check", type=int, default=0, metavar="N",
                   help="new: at each rung, promote N pruned variants at random too, so `sweep fidelity` measures the "
                        "screen on variants its pruning did not choose (N extra runs per rung)")
    s.add_argument("--cmd", help="new: the command of one run, any pipeline's; kgkit fills in {args} (the "
                                 "variant's), {rung_args} (the rung's settings as --key value), {base}, {sweep}, "
                                 "{variant}, {rung}")
    s.add_argument("--base-args", default="", help="new: the arguments that give the baseline's own run (for the "
                                                   "controls; default none)")
    s.add_argument("--variant", action="append", default=[], metavar="NAME=ARGS")
    s.add_argument("--grid", action="append", default=[], metavar="--FLAG=V1,V2",
                   help="new: one axis of a grid; several --grid make their product")
    s.add_argument("--rung", action="append", default=[], metavar="screen=NAME,KEY=VALUE",
                   help="new: a rung before the full run, cheapest first (a screen of `kgkit screen new`, cheaper "
                        "settings, or both)")
    s.add_argument("--eta", type=int, default=3, help="new: each rung promotes the best 1/eta (default 3)")
    s.add_argument("--parallel", type=int, default=1, help="run: runs at a time (default 1)")
    s.add_argument("--one", action="store_true", help="run: one rung, then stop")
    s.add_argument("--dry-run", action="store_true", help="run: print the next rung's commands, run nothing")
    s.add_argument("--new-control", action="store_true",
                   help="run: run the controls again, not those on file (the pipeline's code changed)")
    s.set_defaults(fn=cmd_sweep)

    s = sub.add_parser("permissions", help="allow rules for kgkit's local bookkeeping and read-only calls, so they "
                                           "stop asking after the user's next message and in subagents (#123)")
    s.add_argument("--write", action="store_true",
                   help="merge them into the workspace's .claude/settings.local.json (personal, git-ignored); "
                        "ask the user first")
    s.set_defaults(fn=cmd_permissions)

    s = sub.add_parser("update-check", help="is a newer kaggle-grandmaster released, and the `claude plugin update` "
                                            "command that installs it (/kg-update; then /reload-plugins)")
    s.set_defaults(fn=cmd_update_check)

    g = sub.add_parser("gpu", help="train on Kaggle GPUs/TPUs: quota, remote kernels, accelerator-hour accounting")
    gs = g.add_subparsers(dest="gpu_cmd", required=True)
    s = gs.add_parser("quota", help="weekly GPU/TPU quota and reset countdown: live, or the cached value with its age "
                                    "when the API call fails twice")
    s.add_argument("--cached", action="store_true", help="do not call the API; use the cached value (shows its age)")
    s.add_argument("--all", action="store_true",
                   help="every account registered in the Kaggle pane (~/.kaggle/kg_accounts.json): GPU/TPU hours "
                        "left on each and the total")
    s = gs.add_parser("plan", help="GPU-hour budget until the deadline")
    s.add_argument("--cached", action="store_true")
    s.add_argument("--deadline", help="YYYY-MM-DD (default: competition.json)")
    s = gs.add_parser("build", help="write a remote training kernel for a local training command")
    s.add_argument("--name", required=True, help="experiment name (artifacts/<name>/ fold files)")
    s.add_argument("--cmd", required=True,
                   help='training command run from the project root; "{fold}" = one fold per process/GPU')
    s.add_argument("--hours", type=float, required=True,
                   help="session cap (~1.3x the estimate, <= 12; TPU <= 9): a hard stop, Kaggle kills the session at "
                        "it (the runner stops its jobs a few minutes before, checkpoints saved)")
    s.add_argument("--folds", type=int, nargs="+", help="folds to run (default: all in data/folds.csv)")
    s.add_argument("--accelerator", default="NvidiaTeslaT4",
                   help="NvidiaTeslaT4 (2x T4) | NvidiaTeslaP100 | TpuV5E8 (TPU quota, one process per chip) | "
                        "TpuV6E8 | none")
    s.add_argument("--user", help="Kaggle username (default: KAGGLE_USERNAME / kaggle.json / `kaggle config view`)")
    s.add_argument("--dataset", nargs="*", default=[],
                   help="owner/slug datasets, linked as --input-layout says; owner/slug=data/<folder> puts one "
                        "in that folder (as `datasets pull` did locally)")
    s.add_argument("--kernel", nargs="*", default=[],
                   help="owner/slug kernel outputs, linked as --input-layout says (or owner/slug=data/<folder>)")
    s.add_argument("--input-layout", choices=["flat", "nested"], default="flat",
                   help="where datasets and kernel outputs go: flat = into data/ beside the competition data "
                        "(a name two inputs share is linked from the first only); nested = each in its own "
                        "folder, data/ext/<slug>/ and data/ext/kout-<slug>/ for kernel outputs")
    s.add_argument("--model", nargs="*", default=[], help="Kaggle model sources")
    s.add_argument("--resume-from", nargs="*", default=[], help="previous training kernel(s) to resume from")
    s.add_argument("--include", nargs="*", default=["src"], help="code paths bundled into the kernel")
    s.add_argument("--split-from", metavar="OWNER/SLUG",
                   help="a dataset holding a copy of data/folds.csv, for a split too big to pack into the kernel "
                        "(default: packed into it); the run links it from there, checked against yours")
    s.add_argument("--no-internet", action="store_true")
    s.add_argument("--pip", nargs="*", default=[], help="extra packages to pip install in the session")
    s.add_argument("--wheels", nargs="*", default=[], help="datasets holding wheels for offline pip installs")
    s.add_argument("--assemble-cmd", help='default: --cmd with "--folds {fold}" replaced by "--assemble"')
    s.add_argument("--extra-job", nargs=2, action="append", metavar=("NAME", "CMD"),
                   help="another job in the same session (e.g. a second 1-fold screen for the other T4)")
    s.add_argument("--post-cmd", nargs="*", default=[], help="commands run after assembly (e.g. pseudo-labels)")
    s.add_argument("--prune-against", help="'best', a ledger id/name, or artifacts/<name>: stop losing runs early")
    s.add_argument("--prune-margin", type=float, help="default: the baseline's CV fold std")
    s.add_argument("--prune-min-frac", type=float, default=0.3)
    s.add_argument("--slug", help="kernel slug (default: <name>-train)")
    s.add_argument("--public", action="store_true")
    s = gs.add_parser("push", help="check quota, inputs and session slots, then push a kernel folder")
    s.add_argument("dir", help="a `gpu build` folder, or any kernel folder with kernel-metadata.json (needs --hours)")
    s.add_argument("--hours", type=float,
                   help="session cap (-t), a hard stop: Kaggle kills the run at it wherever the script is, keeping "
                        "only the files already written - leave ~1.3-1.5x the measured runtime; required for folders "
                        "not made by `gpu build`")
    s.add_argument("--force", action="store_true",
                   help="push even if the cap exceeds the plannable quota, an input kernel is still running, "
                        "the session slots look full, or the machine shape is not one Kaggle is known to accept")
    s.add_argument("--no-source-check", action="store_true", help="skip the check that input kernels have finished")
    s.add_argument("--no-session-check", action="store_true", help="skip the busy-session preflight")
    s.add_argument("--backlog", type=int, metavar="N",
                   help="the backlog idea this run tests: says so first when the idea still owes its challenge")
    s.add_argument("--account", help="push as this account registered in the Kaggle pane (alias or username), not the "
                                     "active one: the kernel becomes its (<user>/<slug>), its quota, sessions and "
                                     "competition entry are checked, and its token is used; the active account stays. "
                                     "auto: the account whose plannable hours fit the cap best (the default for a "
                                     "`gpu build` folder; any other folder defaults to the active account)")
    s.add_argument("--backend", choices=["kaggle", "local"], default="kaggle",
                   help="local: run the `gpu build` folder on this machine's GPU(s) as a background process (no "
                        "quota; kernel id local/<slug>; --hours up to 168, default the build's cap)")
    s = gs.add_parser("status", help="status of active remote runs")
    s.add_argument("kernel", nargs="*")
    s = gs.add_parser("wait", help="poll a kernel until it finishes")
    s.add_argument("kernel")
    s.add_argument("--interval", type=float, default=90)
    s.add_argument("--max-hours", type=float, default=None, help="default 13 (a local run: its cap + 1)")
    s.add_argument("--collect", action="store_true",
                   help="collect the outputs when it completes (exit 0), or what it saved when its cap, a cancel or an "
                        "error stopped it first (exit 3)")
    s = gs.add_parser("collect", help="bring a finished kernel's outputs back and account its GPU hours: a `gpu "
                                      "build` kernel's results go into the ledger, any other kernel's files into "
                                      "data/ext/kout-<slug>/")
    s.add_argument("kernel")
    s.add_argument("--from-dir", help="use an already-downloaded output folder")
    s.add_argument("--weights", action="store_true", help="also download model weights (*.pt etc.)")
    s = gs.add_parser("release", help="drop the quota reservation of a run that finished or never started")
    s.add_argument("kernel")
    s = gs.add_parser("repush", help="delete a kernel stuck in the queue on Kaggle and push its folder again "
                                     "(irreversible: without --yes it only says what it would do)")
    s.add_argument("kernel")
    s.add_argument("dir", nargs="?", help="the kernel folder (default: the one `gpu push` recorded)")
    s.add_argument("--yes", action="store_true", help="delete it: ask the user first, every version and output goes")
    s = gs.add_parser("cancel", help="how to stop a running or queued kernel (prints the steps; deletes nothing); "
                                     "a local run (local/<slug>) is stopped")
    s.add_argument("kernel")
    s = gs.add_parser("log", help="remote GPU runs and their cost")
    s.add_argument("-n", type=int, default=20)
    g.set_defaults(fn=cmd_gpu)
    return p


_GLUED = {"sweep": ("--grid", "--cmd", "--base-args", "--variant")}


def _glue(argv: list[str]) -> list[str]:
    """`kgkit sweep new --grid --lr=1e-3,3e-4`: an option whose value starts with '-' is passed as --grid=VALUE, which
    argparse reads as a value (separate, it would take it for an option of its own)."""
    opts = _GLUED.get(argv[0] if argv else "")
    if not opts:
        return argv
    out, i = [], 0
    while i < len(argv):
        if argv[i] in opts and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main(argv=None):
    # Line-buffered: piped stdout is otherwise written at exit, after a SystemExit message on stderr that points
    # to the output "above".
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
        except (AttributeError, ValueError):
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["python"]:  # its arguments are the interpreter's, -c and -m included: argparse never sees them
        from .pyrun import run

        raise SystemExit(run(argv[1:]))
    args = build_parser().parse_args(_glue(argv))
    try:
        args.fn(args)
    except KeyError as e:
        from . import metrics as M

        if isinstance(e, M.UnknownMetric):  # any command given a wrong metric name: the hint, no traceback
            raise SystemExit(e.args[0])
        raise


if __name__ == "__main__":
    main()
