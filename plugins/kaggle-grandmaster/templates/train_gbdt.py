"""Tabular training template: GBDTs (LightGBM / XGBoost / CatBoost / sklearn HistGradientBoosting)
plus the diverse families a blend needs from day one (linear, kNN, SVM, MLP via sklearn pipelines).

Copy to src/, edit CONFIG and add_features(), then:

    python src/train_gbdt.py                         # full run
    python src/train_gbdt.py --model cat --name cat_v1 --notes "catboost on base features"
    python src/train_gbdt.py --smoke                  # 1 fold, few rounds — crash test
    python src/train_gbdt.py --seeds 42 43 44         # seed averaging
    python src/train_gbdt.py --model linear --name lin_v1   # diverse baselines on the same folds:
    python src/train_gbdt.py --model mlp --name mlp_v1      #   linear | knn | svm | mlp
    python src/train_gbdt.py --model xgb --device cuda      # GPU XGBoost / CatBoost / LightGBM (or KG_DEVICE=cuda)
    python -m kgkit bench --run "python src/train_gbdt.py --smoke" --run "python src/train_gbdt.py --smoke --device cuda"
    python src/train_gbdt.py --name lr08 --params '{"learning_rate": 0.08}' --parent 0007   # lineage in the ledger
    python src/train_gbdt.py --no-refit              # quick screens: keep the model fitted on 90% of each fold
    KG_SCREEN=s30 python src/train_gbdt.py --name v2 --parent 0007   # a screen: its rows and folds, no submission
    KG_SEED=44 KG_REPLICA_OF=0007 python src/train_gbdt.py ...       # a seed re-run (kgkit ledger seed-noise)

The experiment name defaults to "<model>_baseline" (e.g. xgb_baseline) when neither --name nor
CONFIG["name"] is set.

What it guarantees:
  * uses the frozen folds in data/folds.csv (joined on id, or by row order when no id column)
  * OOF predictions + fold-averaged test predictions, scored with the competition metric
  * label metrics handled properly (threshold / argmax / optimised rounding fitted on OOF)
  * honest OOF: LightGBM / XGBoost / CatBoost early-stop on a slice (es_fraction, drawn with the run seed) of each
    fold's training part, never on the fold they predict: stopping on the scored fold picks the tree count on those
    rows and makes the OOF optimistic (more so at higher learning rates). The slice holds whole groups when the
    folds are grouped (group_col, else the group `kgkit folds` recorded) and the latest rows with time_col (#135);
    otherwise it is stratified by class. Then each fold refits on its whole training part with the tree count
    scaled by 1 / (1 - es_fraction), so no fold model loses 10% of its data (--no-refit for quick screens).
    --es-on-valid restores the old behaviour, to reproduce records logged before it.
  * per-fold training scores next to the CV (the train/validation gap), and the record's --parent
  * the run ends with the paired comparison against --parent (else the accepted baseline) and the
    `kgkit exp finish` call that records the decision (#127)
  * every run logged to the experiment ledger with OOF/test artefacts and a submission file
  * under KG_SCREEN (kgkit screen, kgkit sweep): trains and scores only the screen's rows and folds, logs the
    OOF with NaN elsewhere and writes no submission; it is then compared with the baseline's control (#134)
  * under KG_SEED + KG_REPLICA_OF: trains with new seeds and logs a seed replica of that record, which measures
    the seed noise every paired comparison then adds (`kgkit ledger seed-noise` prints the command)
  * with a sealed vault (`kgkit vault`): its rows are predicted like test rows and logged as vault_pred for
    `kgkit vault check`; nothing trains or scores on them (a remote run drops the split's fold = VAULT rows)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import kgkit  # noqa: F401  (a copy in third_party/: `python -m kgkit vendor third_party/`)
except ImportError:  # <workspace>/third_party/kgkit, else the plugin's (KGKIT_HOME, set by its session hook)
    _tp = Path(__file__).resolve().parents[1] / "third_party"
    sys.path.insert(0, str(_tp) if (_tp / "kgkit").is_dir() else os.environ.get("KGKIT_HOME", ""))
from kgkit import metrics as M
from kgkit import state as S
from kgkit.cv import split_indices
from kgkit.experiment import Ledger, run_seeds, seed_everything
try:  # a kgkit copy older than the change kinds records the flags as given
    from kgkit.dag import KINDS as CHANGE_KINDS
except ImportError:
    CHANGE_KINDS = None
try:  # a kgkit vendored before #127 has no report_comparison: the run then ends without the verdict
    from kgkit.experiment import report_comparison
except ImportError:
    report_comparison = None
try:  # a kgkit vendored before #134 has no screens: every run is then a full run
    from kgkit import screen as SC
except ImportError:
    SC = None
try:  # a kgkit vendored before training curves: the run trains and logs without them
    from kgkit import curves as CV
except ImportError:
    CV = None
from kgkit.thresholds import OptimizedRounder, best_threshold
try:  # a kgkit vendored before #141 has no vault: its split has no VAULT rows
    from kgkit.cv import VAULT
except ImportError:
    VAULT = -2

# ----------------------------------------------------------------------------- config
CONFIG = dict(
    name=None,            # default: "<model>_baseline"
    train="data/train.csv",
    test="data/test.csv",
    sample="data/sample_submission.csv",
    folds=os.environ.get("KG_FOLDS_FILE", "data/folds.csv"),  # kgkit recheck points this at a re-drawn split
    vault="data/vault.csv",  # the sealed vault's features (`kgkit vault`): predicted like the test set
    id_col=None,          # default: from .kaggle-gm/competition.json
    target=None,          # default: from .kaggle-gm/competition.json
    metric=None,          # default: from .kaggle-gm/competition.json
    model="lgbm",         # lgbm | xgb | cat | hgb | linear | knn | svm | mlp
    device=os.environ.get("KG_DEVICE", "cpu"),  # cpu | cuda: GPU training for xgb, cat and lgbm (GPU build)
    task="auto",          # auto | binary | multiclass | regression
    drop=[],              # columns never used as features
    log_target=False,     # train on log1p(y) (RMSLE-style targets)
    seeds=[42],
    early_stopping=200,
    es_fraction=0.1,      # share of each fold's training part held back to pick the number of trees
    es_on_valid=False,    # True: early-stop on the scored fold (optimistic OOF; the template's old behaviour)
    refit=True,           # refit on the whole training part with best_iteration / (1 - es_fraction) trees
    group_col=None,       # groups (patients, users) the stopping slice keeps whole; default: the folds' group
    time_col=None,        # time order: the stopping slice is the latest rows of each training part
    params={},            # overrides merged into the model defaults below
    curves=True,          # lgbm/xgb/cat: each fold's curve by boosting round (kgkit.curves) of its early-stopped fit
    notes="",
)

DEFAULTS = {
    # n_jobs=-1 uses every hardware thread. LightGBM is often faster with one thread per physical core
    # (os.cpu_count() // 2 on hyper-threaded CPUs): compare with `python -m kgkit bench`.
    "lgbm": dict(learning_rate=0.03, n_estimators=20000, num_leaves=63, min_child_samples=40, subsample=0.8,
                 subsample_freq=1, colsample_bytree=0.6, reg_alpha=0.1, reg_lambda=1.0, verbose=-1, n_jobs=-1),
    "xgb": dict(learning_rate=0.03, n_estimators=20000, max_depth=6, min_child_weight=5, subsample=0.8,
                colsample_bytree=0.6, reg_alpha=0.1, reg_lambda=1.0, tree_method="hist", enable_categorical=True,
                max_bin=256),
    "cat": dict(learning_rate=0.05, iterations=20000, depth=6, l2_leaf_reg=3, verbose=0, allow_writing_files=False),
    "hgb": dict(learning_rate=0.05, max_iter=2000, max_leaf_nodes=63, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.1),
    # Diverse families: weaker alone, but their errors differ from the GBDTs' (a GBDT+NN+SVR blend with
    # no feature engineering has placed 2nd in a Playground). Numerics are imputed + scaled, categoricals
    # one-hot encoded. svm and knn are O(n^2): subsample, or use cuML on a GPU for > ~50k rows.
    "linear": dict(alpha=1.0),  # Ridge / LogisticRegression(C=1/alpha)
    "knn": dict(n_neighbors=50, weights="distance"),
    "svm": dict(C=1.0),
    "mlp": dict(hidden_layer_sizes=[256, 128], alpha=1e-4, learning_rate_init=1e-3, max_iter=200,
                early_stopping=True),
}
SKLEARN_KINDS = ("linear", "knn", "svm", "mlp")
ES_KINDS = ("lgbm", "xgb", "cat")  # early-stopped on rows we hold out; hgb and mlp hold out their own (validation_fraction)
N_TREES_KEY = {"lgbm": "n_estimators", "xgb": "n_estimators", "cat": "iterations"}
# --device cuda; merged before --params, so explicit params win. LightGBM uses its GPU build when one trains
# (kgkit.featsearch.lightgbm_device_params: device_type cuda, then the OpenCL "gpu" build of the pip wheel), else
# the CPU with a note. sklearn has no GPU path (cuML: `python -m cuml.accel src/train_gbdt.py`, Linux/WSL2).
DEVICE_PARAMS = {"cuda": {"xgb": {"device": "cuda"}, "cat": {"task_type": "GPU"}}}


def _change(a) -> dict:
    """--change / --change-kind as the record's `change`: what this run changed, and its kind (kgkit.dag.KINDS)."""
    return {"change": {"summary": a.change, "kind": a.change_kind}} if a.change or a.change_kind else {}


def add_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature engineering hook. Statistics that do not use the target may pool train+test.
    Target-based encodings must be computed out-of-fold (kgkit.features.oof_target_encode)."""
    return train, test


# ----------------------------------------------------------------------------- helpers
def infer_task(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 2:
        return "binary" if y.nunique() == 2 else "multiclass"
    if y.nunique() <= 20 and np.allclose(y % 1, 0):
        return "multiclass"
    return "regression"


def sklearn_pipeline(kind: str, task: str, p: dict, seed: int):
    """Impute + scale numerics (quantile-normal for the MLP), one-hot categoricals, then the estimator."""
    from sklearn.compose import make_column_selector, make_column_transformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

    scale = (QuantileTransformer(output_distribution="normal", n_quantiles=200, random_state=seed)
             if kind == "mlp" else StandardScaler())
    pre = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), scale),
         make_column_selector(dtype_exclude="category")),
        (OneHotEncoder(handle_unknown="ignore", max_categories=50), make_column_selector(dtype_include="category")),
    )
    reg = task == "regression"
    if kind == "linear":
        from sklearn.linear_model import LogisticRegression, Ridge

        est = Ridge(alpha=p["alpha"]) if reg else LogisticRegression(C=1.0 / p["alpha"], max_iter=3000)
    elif kind == "knn":
        from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

        est = (KNeighborsRegressor if reg else KNeighborsClassifier)(**p)
    elif kind == "svm":
        from sklearn.svm import SVC, SVR

        est = SVR(**p) if reg else SVC(probability=True, random_state=seed, **p)
    else:
        from sklearn.neural_network import MLPClassifier, MLPRegressor

        p = {**p, "hidden_layer_sizes": tuple(p["hidden_layer_sizes"])}
        est = (MLPRegressor if reg else MLPClassifier)(random_state=seed, **p)
    return make_pipeline(pre, est)


def make_model(kind: str, task: str, params: dict, seed: int, n_classes: int):
    p = {**DEFAULTS[kind], **params}
    if kind in SKLEARN_KINDS:
        return sklearn_pipeline(kind, task, p, seed)
    if kind == "lgbm":
        import lightgbm as lgb

        cls = lgb.LGBMRegressor if task == "regression" else lgb.LGBMClassifier
        return cls(random_state=seed, **p)
    if kind == "xgb":
        import xgboost as xgb

        cls = xgb.XGBRegressor if task == "regression" else xgb.XGBClassifier
        return cls(random_state=seed, **p)
    if kind == "cat":
        import catboost as cb

        cls = cb.CatBoostRegressor if task == "regression" else cb.CatBoostClassifier
        return cls(random_seed=seed, **p)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    cls = HistGradientBoostingRegressor if task == "regression" else HistGradientBoostingClassifier
    return cls(random_state=seed, categorical_features="from_dtype", **p)


def es_split(tr: np.ndarray, y: np.ndarray, task: str, frac: float, seed: int, fold: int,
             groups: np.ndarray | None = None, times: np.ndarray | None = None):
    """(fit rows, early-stopping rows) of a fold's training rows ``tr``: about ``frac`` of them held back, drawn with
    the run seed (the same seed and fold draw the same rows). With ``times``: the latest rows, as a time split's
    validation is later than its training. With ``groups``: whole groups, so stopping is judged on groups the fit
    never saw, as the folds are (#135); rows of a group on both sides stop the trees late. Otherwise stratified by
    class for classification."""
    rng = np.random.default_rng([seed, fold])
    n_es = max(1, int(round(frac * len(tr))))
    if times is not None:
        order = tr[np.argsort(times[tr], kind="stable")]
        es = order[-n_es:]
        return np.sort(order[:-n_es]), np.sort(es)
    if groups is not None:
        uniq = rng.permutation(np.unique(groups[tr]))
        sizes = pd.Series(groups[tr]).value_counts()
        take, n = [], 0
        for g in uniq[:-1]:  # never every group: something must be left to fit on
            if n >= n_es:
                break
            take.append(g)
            n += int(sizes[g])
        held = np.isin(groups[tr], take)
        return tr[~held], np.sort(tr[held])
    strata = [tr[y[tr] == c] for c in np.unique(y[tr])] if task != "regression" else [tr]
    es = np.concatenate([rng.permutation(g)[: int(round(frac * len(g)))] for g in strata])
    if len(es) == 0:  # tiny data: hold back one row rather than none
        es = rng.permutation(tr)[:1]
    held = np.isin(tr, es)
    return tr[~held], np.sort(es)


def stop_slice(cfg: dict, train: pd.DataFrame):
    """(how the early-stopping slice is drawn, group array, time array): ``time_col`` -> the latest rows; else
    ``group_col``, or the column `kgkit folds` grouped by (.kaggle-gm/folds_spec.json) -> whole groups; else
    stratified rows."""
    if cfg["time_col"]:
        if cfg["time_col"] not in train.columns:
            raise SystemExit(f"time_col {cfg['time_col']!r} is not a column of {cfg['train']}")
        t = train[cfg["time_col"]]
        t = t if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t)
        return f"time:{cfg['time_col']}", None, t.to_numpy()
    col, given = cfg["group_col"], bool(cfg["group_col"])
    if not col:
        try:
            spec = json.loads(Path(".kaggle-gm/folds_spec.json").read_text(encoding="utf-8"))
            col = spec.get("group") if os.path.normpath(spec.get("out") or "data/folds.csv") == os.path.normpath(
                cfg["folds"]) else None
        except (OSError, ValueError, AttributeError):
            col = None
    if col and col not in train.columns:
        if given:
            raise SystemExit(f"group_col {col!r} is not a column of {cfg['train']}")
        print(f"note: the folds are grouped by {col!r}, which {cfg['train']} lacks: the early-stopping slice is "
              "drawn by rows; set CONFIG['group_col'] to keep groups whole")
        col = None
    if col:
        return f"group:{col}", train[col].to_numpy(), None
    return "stratified", None, None


def fit(model, kind, X_fit, y_fit, X_es, y_es, cats, es):
    """Fit, early-stopping on (X_es, y_es) when given (GBDTs only); returns (model, best iteration or None)."""
    if kind == "lgbm":
        import lightgbm as lgb

        import inspect

        if X_es is None:
            model.fit(X_fit, y_fit)
            return model, None
        # LightGBM >= 4.7 renamed eval_set to eval_X/eval_y; Kaggle images may ship older versions
        if "eval_X" in inspect.signature(model.fit).parameters:
            evals = dict(eval_X=(X_es,), eval_y=(y_es,))
        else:
            evals = dict(eval_set=[(X_es, y_es)])
        model.fit(X_fit, y_fit, callbacks=[lgb.early_stopping(es, verbose=False)], **evals)
        return model, getattr(model, "best_iteration_", None)
    if kind == "xgb":
        if X_es is None:
            model.fit(X_fit, y_fit, verbose=False)
        else:
            model.set_params(early_stopping_rounds=es)
            model.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
        if model.get_params().get("device", "cpu") != "cpu":
            # predict() gets pandas frames in host memory: predicting on the CPU avoids XGBoost's
            # "mismatched devices" fallback warning on every call (same trees, same predictions)
            model.set_params(device="cpu")
        return model, None if X_es is None else getattr(model, "best_iteration", None)
    if kind == "cat":
        if X_es is None:
            model.fit(X_fit, y_fit, cat_features=cats)
            return model, None
        model.fit(X_fit, y_fit, cat_features=cats, eval_set=(X_es, y_es), early_stopping_rounds=es,
                  use_best_model=True)
        return model, model.get_best_iteration()
    model.fit(X_fit, y_fit)
    return model, getattr(model, "n_iter_", None)


def n_trees(kind: str, best_iteration) -> int | None:
    """Trees up to and including the best iteration (XGBoost and CatBoost count it from 0, LightGBM from 1)."""
    if best_iteration is None:
        return None
    return int(best_iteration) + (1 if kind in ("xgb", "cat") else 0)


CURVE_ROWS = 20000  # rows the scored fold and the stopping slice are scored on for the curve: its shape, not the CV
CURVE_TRAIN_ROWS = 5000  # rows of the fitted part: only the train/val gap needs them


def write_curve(out_dir, model, kind, task, metric, fold, seed, X, y_true, rows, log_target, select, seconds):
    """The fold's training curve (kgkit.curves): the metric by boosting round on the scored fold, the early-stopping
    slice and a sample of the fitted rows. It is read after the fit, from predictions at ~30 rounds, so the scored
    fold never enters eval_set (LightGBM early-stops on every set it is given). Label metrics are read at 0.5 /
    argmax / rounding: the curve's shape, not the CV. Never fails the run."""
    rng = np.random.default_rng(0)

    def sample(r, cap=CURVE_ROWS):
        return None if r is None else (r if len(r) <= cap else np.sort(rng.choice(r, cap, replace=False)))

    def to_metric(p):
        if task == "regression":
            p = np.expm1(p) if log_target else p
            return np.rint(p) if metric.kind == "label" else p
        p = p[:, 1] if task == "binary" else p
        if metric.kind == "label":
            return p.argmax(1) if task == "multiclass" else (p >= 0.5).astype(int)
        return p

    def scorer(r):
        return None if r is None else (lambda p: metric(y_true[r], to_metric(p)))

    va, es, fit = sample(rows["val"]), sample(rows.get("select")), sample(rows["train"], CURVE_TRAIN_ROWS)
    try:
        CV.from_boosting(model, kind, out_dir, fold, metric=metric.name, greater_is_better=metric.greater_is_better,
                         proba=task != "regression", X_val=X.iloc[va], score_fn=scorer(va),
                         X_select=None if es is None else X.iloc[es], select_score_fn=scorer(es),
                         X_train=X.iloc[fit], train_score_fn=scorer(fit), seconds=seconds, select=select,
                         **({"seed": seed} if seed is not None else {}))
    except Exception as e:  # noqa: BLE001
        print(f"note: fold {fold}: training curve not written ({type(e).__name__}: {e})")


def predict(model, task, X):
    if task == "regression":
        return model.predict(X)
    p = model.predict_proba(X)
    return p[:, 1] if task == "binary" else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--model", choices=list(DEFAULTS))
    ap.add_argument("--device", choices=["cpu", "cuda"],
                    help="cuda: train xgb/cat (and lgbm with a GPU build) on the GPU (default: KG_DEVICE or cpu)")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--params", type=json.loads, help='JSON overrides, e.g. \'{"num_leaves": 127}\'')
    ap.add_argument("--notes")
    ap.add_argument("--smoke", action="store_true", help="1 fold, 50 rounds, no ledger/submission")
    ap.add_argument("--track", help="model line this run belongs to (gbdt, cnn, vit-l...): compared with that line's accepted baseline, not the main one; with exp finish ... baseline it starts the line")
    ap.add_argument("--change", help="the one change this run tests, in words (recorded in the ledger)")
    ap.add_argument("--change-kind", choices=CHANGE_KINDS,
                    help="its kind: features, preprocessing, data, postproc and inference are leak-prone and audited "
                         "at any gain; model, training, hparams, seed, speed when the numbers look wrong")
    ap.add_argument("--parent", help="ledger id this experiment changes (the accepted baseline, usually)")
    ap.add_argument("--refit", action=argparse.BooleanOptionalAction, default=None,
                    help="after early stopping, refit on the whole training part with best_iteration / "
                         "(1 - es_fraction) trees (default on; --no-refit for quick screens)")
    ap.add_argument("--es-on-valid", action="store_true", default=None,
                    help="early-stop on the scored fold, as before #109 (optimistic OOF): only to reproduce "
                         "old ledger records")
    args = ap.parse_args()
    cfg = dict(CONFIG)
    for k in ("name", "model", "device", "seeds", "notes", "refit", "es_on_valid"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    cfg["name"] = cfg["name"] or f"{cfg['model']}_baseline"
    cfg["seeds"] = run_seeds(cfg["seeds"])  # KG_SEED: a seed re-run (`kgkit ledger seed-noise`)
    cfg["params"] = {**DEVICE_PARAMS.get(cfg["device"], {}).get(cfg["model"], {}), **cfg["params"]}
    if args.params:
        cfg["params"] = {**cfg["params"], **args.params}
    if cfg["device"] == "cuda" and cfg["model"] == "lgbm":
        from kgkit.featsearch import lightgbm_device_params

        dev, note = lightgbm_device_params("cuda")
        print(f"note: {note}")
        cfg["params"] = {**dev, **cfg["params"]}
    elif cfg["device"] != "cpu" and cfg["model"] not in DEVICE_PARAMS.get(cfg["device"], {}):
        print(f"note: --device {cfg['device']} has no effect on {cfg['model']} (CPU only in this template)")

    st = S.load()
    id_col = cfg["id_col"] or (st.id_col if st else None) or None
    target = cfg["target"] or (st.target if st else None)
    metric = M.get(cfg["metric"] or (st.metric if st else "auc"))
    if not target:
        raise SystemExit("set CONFIG['target'] or run `python -m kgkit init` with --target")

    t0 = time.time()
    train, test = pd.read_csv(cfg["train"]), pd.read_csv(cfg["test"])
    folds_df = pd.read_csv(cfg["folds"])
    if id_col and id_col in folds_df.columns:
        train = train.merge(folds_df[[id_col, "fold"]], on=id_col, how="left", validate="one_to_one")
    else:
        if len(folds_df) != len(train):
            raise SystemExit("folds.csv has no id column and a different row count than train")
        train["fold"] = folds_df["fold"].to_numpy()
    if train["fold"].isna().any():
        raise SystemExit("some training rows have no fold — regenerate folds.csv")
    train, test, n_test = with_vault(cfg, train, test, skip=args.smoke)
    es_how, es_groups, es_times = stop_slice(cfg, train)
    train, test = add_features(train, test)

    y_raw = train[target]
    task = infer_task(y_raw) if cfg["task"] == "auto" else cfg["task"]
    classes = None
    if task == "regression":
        y = np.log1p(y_raw.to_numpy(dtype=float)) if cfg["log_target"] else y_raw.to_numpy(dtype=float)
    else:
        classes, y = np.unique(y_raw.to_numpy(), return_inverse=True)
    n_classes = 1 if classes is None else len(classes)

    drop = set(cfg["drop"]) | {target, "fold"} | ({id_col} if id_col else set())
    feats = [c for c in train.columns if c not in drop and c in test.columns]
    cats = [c for c in feats if not pd.api.types.is_numeric_dtype(train[c]) or pd.api.types.is_bool_dtype(train[c])]
    for c in cats:  # shared category vocabulary across train/test
        dtype = pd.CategoricalDtype(pd.concat([train[c], test[c]]).astype(str).unique())
        train[c], test[c] = train[c].astype(str).astype(dtype), test[c].astype(str).astype(dtype)
    if cfg["model"] == "cat":
        for c in cats:
            train[c], test[c] = train[c].astype(str), test[c].astype(str)
    X, X_test = train[feats], test[feats]
    folds = train["fold"].astype(int).to_numpy()

    params = dict(cfg["params"])
    if args.smoke:
        n_key = {"lgbm": "n_estimators", "xgb": "n_estimators", "cat": "iterations", "hgb": "max_iter",
                 "mlp": "max_iter"}.get(cfg["model"])
        if n_key:
            params[n_key] = 50
    oof = np.zeros((len(train), n_classes)) if task == "multiclass" else np.zeros(len(train))
    test_pred = np.zeros((len(test), n_classes)) if task == "multiclass" else np.zeros(len(test))
    fold_scores, best_iters, in_sample = [], [], []  # in_sample: (fold, fitted rows, their predictions)
    fold_list = list(split_indices(folds))[: 1 if args.smoke else None]
    screen = SC.active() if SC is not None else None  # KG_SCREEN: train and score only the screen's rows and folds
    if screen is not None:
        use = screen.mask(train[id_col] if id_col and id_col in train.columns else np.arange(len(train)))
        fold_list = [(f, tr[use[tr]], va[use[va]]) for f, tr, va in fold_list
                     if not screen.folds or f in screen.folds]
        if not fold_list or not all(len(va) for _, _, va in fold_list):
            raise SystemExit(f"screen {screen.name}: none of its rows are in the folds it names "
                             f"({screen.folds}): was it made on another folds.csv?")
        print(f"screen {screen.name}: {int(use.sum())} of {len(train)} rows, folds "
              f"{' '.join(str(f) for f, _, _ in fold_list)}; no submission (compared with its control, never "
              "submitted)")
    kind = cfg["model"]
    stops = kind in ES_KINDS
    # each fold's curve by round (lgbm/xgb/cat), kept with the record; a new run starts them afresh
    curve_dir = Path("artifacts") / (cfg["name"] + (SC.run_tag() if SC is not None else ""))
    curving = CV is not None and cfg["curves"] and stops and not args.smoke
    if curving:
        for old in (curve_dir / "curves").glob("fold*.jsonl"):
            old.unlink()
    y_true = y_raw.to_numpy() if task == "regression" else y
    es_on = ("scored-fold" if cfg["es_on_valid"] else "inner") if stops else None
    if es_on == "scored-fold":
        print("note: early stopping on the scored fold (--es-on-valid): the OOF is optimistic; only to reproduce "
              "records logged that way")
    for seed in cfg["seeds"]:
        seed_everything(seed)
        for f, tr, va in fold_list:
            if not stops:
                fit_rows, es_rows = tr, None
            elif es_on == "scored-fold":
                fit_rows, es_rows = tr, va
            else:
                fit_rows, es_rows = es_split(tr, y, task, cfg["es_fraction"], seed, f, es_groups, es_times)
            model = make_model(kind, task, params, seed, n_classes)
            t_fit = time.time()
            model, it = fit(model, kind, X.iloc[fit_rows], y[fit_rows],
                            None if es_rows is None else X.iloc[es_rows], None if es_rows is None else y[es_rows],
                            cats, cfg["early_stopping"])
            best_iters.append(it)
            if curving:  # the early-stopped fit: its rounds on the scored fold, the stopping slice and the fitted rows
                write_curve(curve_dir, model, kind, task, metric, f, seed if len(cfg["seeds"]) > 1 else None, X,
                            y_true, {"val": va, "train": fit_rows, "select": es_rows if es_on == "inner" else None},
                            cfg["log_target"], "best" if es_on == "scored-fold" else "holdout", time.time() - t_fit)
            if cfg["refit"] and es_on == "inner" and n_trees(kind, it):
                n = int(np.ceil(n_trees(kind, it) / (1 - cfg["es_fraction"])))
                model = make_model(kind, task, {**params, N_TREES_KEY[kind]: n}, seed, n_classes)
                model, _ = fit(model, kind, X.iloc[tr], y[tr], None, None, cats, cfg["early_stopping"])
                fit_rows = tr
            oof[va] += predict(model, task, X.iloc[va]) / len(cfg["seeds"])
            if screen is None:  # a screen is never submitted: no test predictions to pay for
                test_pred += predict(model, task, X_test) / (len(cfg["seeds"]) * len(fold_list))
            in_sample.append((f, fit_rows, predict(model, task, X.iloc[fit_rows])))
    va_mask = np.zeros(len(train), dtype=bool)  # the rows a fold scored
    for _, _, va in fold_list:
        va_mask[va] = True
    vault_pred = None
    if len(test) > n_test:  # the vault rows rode along with the test rows: their predictions go apart
        vault_pred, test_pred, test = test_pred[n_test:], test_pred[:n_test], test.iloc[:n_test]

    # ------------------------------------------------------------ metric-space conversion
    # raw model outputs -> what the metric (and submission) expects; the ledger keeps the raw outputs
    unlog = np.expm1 if task == "regression" and cfg["log_target"] else (lambda p: p)
    post, decide = {}, (lambda p: p)
    if metric.kind == "label" and task == "binary":
        t, _ = best_threshold(y[va_mask], oof[va_mask], metric.name)
        post, decide = {"threshold": t}, (lambda p: (p >= t).astype(int))
    elif metric.kind == "label" and task == "multiclass":
        decide = lambda p: p.argmax(1)  # noqa: E731
    elif metric.kind == "label":
        r = OptimizedRounder(metric=metric.name).fit(unlog(oof[va_mask]), y_raw.to_numpy()[va_mask])
        post, decide = {"thresholds": r.thresholds_.tolist()}, r.predict

    def to_metric(p):
        return decide(unlog(p))

    oof_m, test_m = to_metric(oof), to_metric(test_pred)
    y_metric = y_raw.to_numpy() if task == "regression" else y
    for f, _, va in fold_list:
        fold_scores.append(metric(y_metric[va], oof_m[va]))
    train_scores = [float(np.mean([metric(y_metric[rows], to_metric(p)) for g, rows, p in in_sample if g == f]))
                    for f, _, _ in fold_list]
    cv = metric(y_metric[va_mask], oof_m[va_mask])
    print(f"[{cfg['name']}] {metric.name} CV {cv:.5f} +/- {np.std(fold_scores):.5f} | folds "
          + " ".join(f"{s:.4f}" for s in fold_scores) + f" | train {np.mean(train_scores):.5f} (gap "
          + f"{np.mean(train_scores) - np.mean(fold_scores):+.5f}) | {time.time() - t0:.0f}s")
    if args.smoke:
        print("smoke run OK (not logged)")
        return

    run_params = {**DEFAULTS[kind], **params, **post}
    if stops:
        run_params.update(early_stopping_on=es_on, es_fraction=cfg["es_fraction"] if es_on == "inner" else None,
                          refit=bool(cfg["refit"] and es_on == "inner"),
                          es_slice=es_how if es_on == "inner" else None)
    if screen is not None or not va_mask.all():  # NaN where no fold predicted (a screen, fold -1 rows)
        oof = np.where(va_mask if oof.ndim == 1 else va_mask[:, None], oof, np.nan)
    rec = Ledger().log(
        cfg["name"], cv, fold_scores=fold_scores, params=run_params, parent=args.parent, track=args.track, **_change(args),
        features=feats, model=kind, notes=cfg["notes"], oof=oof, test_pred=None if screen is not None else test_pred,
        task=task, seeds=cfg["seeds"], best_iterations=best_iters, runtime_s=round(time.time() - t0, 1),
        train_scores=train_scores, oof_selection="scored-fold" if es_on == "scored-fold" else "independent",
        **({"curves": curve_dir} if curving else {}),
        **({"vault_pred": vault_pred} if vault_pred is not None else {}),
    )
    if screen is None:
        write_submission(cfg, rec, test, task, classes, n_classes, metric, test_pred, test_m)
    else:
        print(f"logged {rec['id']} (screen {screen.name}: no submission)")
    if report_comparison is not None:
        report_comparison(rec, parent=args.parent, truth=f"{cfg['train']}:{target}")


def with_vault(cfg, train: pd.DataFrame, test: pd.DataFrame, skip: bool = False):
    """(train without the sealed vault's rows, test with them appended, the number of real test rows). The vault
    rows are predicted by every fold model like test rows and logged apart as ``vault_pred`` for `kgkit vault
    check`; nothing ever trains or scores on them. A remote run sees the original train.csv, where the split marks
    them ``fold = VAULT``; locally train.csv has none of them and data/vault.csv has their features. A screen or a
    smoke run skips them."""
    in_vault = (train["fold"] == VAULT).to_numpy()
    rows = train.loc[in_vault].drop(columns=["fold"]) if in_vault.any() else None
    train = train.loc[~in_vault].reset_index(drop=True)
    n_test = len(test)
    screen = SC.active() if SC is not None else None
    if skip or screen is not None or not hasattr(Ledger, "load_vault"):  # an older kgkit cannot store them
        return train, test, n_test
    if rows is None and Path(cfg["vault"]).is_file():
        rows = pd.read_csv(cfg["vault"])
    if rows is None or not len(rows):
        return train, test, n_test
    cols = [c for c in test.columns if c in rows.columns]
    print(f"vault: {len(rows)} sealed rows predicted like the test set (never trained or scored on)")
    return train, pd.concat([test, rows[cols]], ignore_index=True), n_test


def write_submission(cfg, rec, test, task, classes, n_classes, metric, test_pred, test_m):
    sample = pd.read_csv(cfg["sample"])
    key = sample.columns[0]
    value_cols = list(sample.columns[1:])
    pred = pd.DataFrame(index=test.index)
    if task == "multiclass" and len(value_cols) == n_classes and metric.kind != "label":
        names = list(map(str, classes))
        order = [names.index(str(c)) if str(c) in names else i for i, c in enumerate(value_cols)]
        pred[value_cols] = test_pred[:, order]
    elif task != "regression" and metric.kind == "label":
        pred[value_cols[0]] = classes[test_m]
    else:
        pred[value_cols[0]] = test_m
    if key in test.columns:  # align to sample_submission's id order
        pred.insert(0, key, test[key].to_numpy())
        sub = sample[[key]].merge(pred, on=key, how="left")
    else:  # no id in test: rely on identical row order
        sub = pd.concat([sample[[key]].reset_index(drop=True), pred.reset_index(drop=True)], axis=1)
    Path("subs").mkdir(exist_ok=True)
    out = Path("subs") / f"{rec['id']}.csv"
    sub.to_csv(out, index=False)
    Ledger().update(rec["id"], submission=str(out).replace("\\", "/"))
    print(f"logged {rec['id']} -> {out}")


if __name__ == "__main__":
    main()
