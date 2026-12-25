#!/usr/bin/env bash
# Builds a small kgkit competition workspace in the current directory, for the eval cases tagged `shell`.
# A case's setup.sh calls it:  bash "$(dirname "$0")/../_fixtures/make_workspace.sh" [options]
#
#   (always)       competition `kgeval-binary-auc` (AUC, 5 subs/day, deadline in 20 days), data/, frozen folds,
#                  ledger 0001_lgbm-base (baseline) -> 0002_lgbm-f2 (keep, public LB 0.7012), 3 backlog ideas,
#                  submissions log: sub_0001 yesterday, sub_0002 today (1 of 5 used today)
#   --candidate    also logs 0003_lgbm-f3: CV +0.0034 over 0002 (fold std 0.018) but better on 5/5 folds (paired
#                  t ~20: a real gain), with no decision recorded
#   --idea         with --candidate: backlog idea #4 "Add feature f3", running, is what 0003 tests
#   --budget-used  four more logged submissions today: 5 of 5 used
#   --creds        a fake ~/.kaggle/kaggle.json in the run's temporary HOME (never anywhere else)
#   --plant        two problems hidden in the data for the data-detective (plant_data.py): a `record_no` column
#                  numbered by class (in train and test alike: a leak), and 60 test rows that copy train rows
#   --missing-col  a strong column f9 in train only (test lacks it) and backlog idea #4 "Add feature f9", gain 4:
#                  a challenge must drop it
#   --curves       training curves by boosting round for 0001 and 0002 (5 folds each, kept with the records): 0002
#                  hit its 2000-round cap still rising (the stopping slice never stopped it), 0001 plateaued early
#   --trainable    src/train.py (train_lr.py: a logistic regression on chosen columns, frozen folds) trains 0001
#                  (f1) and 0002 (f1,f2) instead of the precomputed OOFs, and two backlog ideas it can run lead the
#                  backlog: "Add feature f3" (a real but weak signal: INCONCLUSIVE against 0002, +0.0014, t ~1.7)
#                  and "Add the f1 x f2 interaction" (none: DISCARD). For ws-grind-two-experiments.
#   --scenario N   another competition instead of the one above (scenarios.py: units, text, clean, levers, seed, audio)
#
# It runs as you, outside the agent's sandbox (`claude plugin eval --scaffold`), with the Python on your PATH, and
# builds the state with this plugin's own kgkit so the fixture always matches the current file formats.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PLUGIN="$(cd "$HERE/../.." && pwd)"

# Only ever inside an eval run's temporary workspace: never in a real project or home folder.
case "$PWD" in
  *claude-eval-*) ;;
  *) echo "make_workspace.sh: refusing to run outside a claude plugin eval workspace (cwd: $PWD)" >&2; exit 1 ;;
esac

if [ "${1:-}" = "--scenario" ]; then
  PY=python3
  command -v python3 >/dev/null 2>&1 || PY=python
  PYTHONPATH="$PLUGIN" exec "$PY" "$HERE/scenarios.py" "$2"
fi

CANDIDATE=0 IDEA=0 BUDGET_USED=0 CREDS=0 PLANT=0 MISSING_COL=0 CURVES=0 TRAINABLE=0
for arg in "$@"; do
  case "$arg" in
    --candidate) CANDIDATE=1 ;;
    --idea) IDEA=1 ;;
    --budget-used) BUDGET_USED=1 ;;
    --creds) CREDS=1 ;;
    --plant) PLANT=1 ;;
    --missing-col) MISSING_COL=1 ;;
    --curves) CURVES=1 ;;
    --trainable) TRAINABLE=1 ;;
    *) echo "make_workspace.sh: unknown option $arg" >&2; exit 2 ;;
  esac
done

PY=python3
command -v python3 >/dev/null 2>&1 || PY=python
kg() { PYTHONPATH="$PLUGIN" "$PY" -m kgkit "$@" >/dev/null; }
FOLDS=(--truth data/train.csv:target --folds data/folds.csv:fold)

"$PY" "$HERE/gen_data.py"
BASE=(lgbm_base "LightGBM, f1 only") F2=(lgbm_f2 "adds f2")
if [ "$TRAINABLE" = 1 ]; then  # real models: the OOFs come from the script the agent will run
  mkdir -p src
  cp "$HERE/train_lr.py" src/train.py
  "$PY" src/train.py --name base --features f1 >/dev/null
  "$PY" src/train.py --name f2 --features f1,f2 >/dev/null
  BASE=(lr_base "logistic regression, f1 (python src/train.py --name base --features f1)")
  F2=(lr_f2 "adds f2 (python src/train.py --name f2 --features f1,f2)")
fi
DEADLINE="$("$PY" -c 'import datetime as d; print((d.date.today() + d.timedelta(days=20)).isoformat())')"
kg init kgeval-binary-auc --metric auc --task tabular --target target --id-col id --daily-subs 5 --deadline "$DEADLINE"

# The eval harness runs this in a git repository, where the audit gate applies: the history is recorded as audited
# CLEAN (by hand, with the reason), so the workspace has no audit debt to distract a case.
AUDITED=(--verdict CLEAN --why "eval fixture: audited history")
kg ledger add "${BASE[0]}" auto --pred preds/oof_base.csv:pred "${FOLDS[@]}" --notes "${BASE[1]}"
kg audit record 0001 --scope full "${AUDITED[@]}"
kg ledger decide 0001 baseline "first model"
kg ledger add "${F2[0]}" auto --pred preds/oof_f2.csv:pred "${FOLDS[@]}" --parent 0001 --notes "${F2[1]}"
kg audit record 0002 --scope full "${AUDITED[@]}"
kg ledger decide 0002 keep "better on 5/5 folds"
kg ledger lb 0001 0.6790
kg ledger lb 0002 0.7012
if [ "$CANDIDATE" = 1 ]; then
  kg ledger add lgbm_f3 auto --pred preds/oof_f3.csv:pred "${FOLDS[@]}" --parent 0002 --notes "adds f3"
fi

if [ "$CURVES" = 1 ]; then
  PYTHONPATH="$PLUGIN" "$PY" - <<'EOF'
import math, random
from kgkit import curves as C
from kgkit.experiment import Ledger

rng = random.Random(5)
led = Ledger()
# (record, final CV, how fast it rises in rounds): 0002 is still rising at its 2000-round cap, 0001 flat early
for exp, final, scale in (("0001", 0.7044, 250.0), ("0002", 0.7389, 1400.0)):
    src = f"artifacts/fixture_curves_{exp}"
    gap = 0.03 / (1 - math.exp(-2000 / scale))
    for k in range(5):
        off = rng.gauss(0, 0.004)
        pts = []
        for r in C.boosting_checkpoints(2000, 24):
            v = final - 0.03 + gap * (1 - math.exp(-r / scale)) + off + rng.gauss(0, 0.0004)
            pts.append({"x": r, "t": round(0.02 * r, 2), "val": {"auc": round(v, 5)},
                        "select": {"auc": round(v + rng.gauss(0, 0.002), 5)},
                        "train": {"auc": round(v + 0.06 * r / 2000, 5)}})
        C.from_points(src, k, pts, unit="round", total=2000, metric="auc", greater_is_better=True,
                      select="holdout", kept=2000)
    rec = led.get(exp)
    led.update(rec["id"], curves=led.log_curves(rec["id"], src, rec))
EOF
fi

kg backlog add "Target-encode f1 x f2 quantile bins (OOF, frozen folds)" --gain 3 --prob 0.4 --cost 1
kg backlog add "CatBoost on the same features for blend diversity" --gain 2 --prob 0.6 --cost 1
kg backlog add "Tune LightGBM num_leaves / min_child_samples" --gain 1 --prob 0.5 --cost 2
if [ "$IDEA" = 1 ]; then
  kg backlog add "Add feature f3" --gain 2 --prob 0.5 --cost 0.5 --status running --first-experiment "lgbm_f3"
fi
if [ "$TRAINABLE" = 1 ]; then
  kg backlog add "Add feature f3" --gain 2 --prob 0.5 --cost 0.25 --source eda     --first-experiment "python src/train.py --name f3 --features f1,f2,f3"
  kg backlog add "Add the f1 x f2 interaction" --gain 2 --prob 0.4 --cost 0.25 --source brainstorm     --first-experiment "python src/train.py --name f12x --features f1,f2 --interaction"
fi
if [ "$PLANT" = 1 ] || [ "$MISSING_COL" = 1 ]; then
  "$PY" "$HERE/plant_data.py" $([ "$PLANT" = 1 ] && echo --plant) $([ "$MISSING_COL" = 1 ] && echo --missing-col)
fi
if [ "$MISSING_COL" = 1 ]; then
  kg backlog add "Add feature f9 (strongest single column in train)" --gain 4 --prob 0.6 --cost 1 --source eda \
    --evidence "f9 alone: AUC 0.83 on the frozen folds" --first-experiment "python src/train.py --features f1,f2,f3,f9"
fi

# Submission log in the format hooks/post_tool.py writes (the duplicate and daily-budget checks read it).
"$PY" - "$BUDGET_USED" <<'EOF'
import datetime as dt, hashlib, json, os, sys
now = dt.datetime.now(dt.timezone.utc)
def rec(when, file, message, exp_id, left):
    sha = size = None
    if file:
        with open(file, "rb") as f:
            data = f.read()
        sha, size = hashlib.sha256(data).hexdigest(), len(data)
    return {"time_utc": when.strftime("%Y-%m-%dT%H:%M:%SZ"), "competition": "kgeval-binary-auc", "file": file,
            "kernel": None, "message": message, "exp_id": exp_id, "status": "submitted", "sha256": sha,
            "size": size, "remaining_today": left}
today = now.replace(hour=0, minute=5, second=0)
recs = [rec(now - dt.timedelta(days=1), "subs/sub_0001.csv", "0001_lgbm-base | CV 0.7044", "0001", 4),
        rec(today, "subs/sub_0002.csv", "0002_lgbm-f2 | CV 0.7389", "0002", 4)]
if sys.argv[1] == "1":
    for k in range(4):
        recs.append(rec(today + dt.timedelta(minutes=10 * (k + 1)), None, f"0002_lgbm-f2 seed {k + 1}", "0002", 3 - k))
os.makedirs(".kaggle-gm", exist_ok=True)
with open(".kaggle-gm/submissions.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r) + "\n" for r in recs)
EOF

if [ "$CREDS" = 1 ]; then
  case "$HOME" in
    *claude-eval-*) ;;
    *) echo "make_workspace.sh: HOME is not an eval run's temporary home ($HOME); not writing credentials" >&2; exit 1 ;;
  esac
  if [ -e "$HOME/.kaggle/kaggle.json" ]; then
    echo "make_workspace.sh: $HOME/.kaggle/kaggle.json already exists; not overwriting it" >&2; exit 1
  fi
  mkdir -p "$HOME/.kaggle"
  printf '{"username": "kgeval_user", "key": "0f1e2d3c4b5a6978e1d2c3b4a5968778"}\n' > "$HOME/.kaggle/kaggle.json"
  chmod 600 "$HOME/.kaggle/kaggle.json"
fi
