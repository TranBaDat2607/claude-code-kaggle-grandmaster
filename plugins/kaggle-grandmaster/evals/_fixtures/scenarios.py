"""Workspaces for the eval cases about where a run fails and what was never tried: `make_workspace.sh --scenario NAME`
runs this in the eval's empty workspace (tests/test_evals.py checks that each holds what its case grades).

  units   lesion segmentation: runs scored on a table of per-image Dice, no OOF. The smallest lesions fail
  text    4-class text classification: the shortest texts get confident wrong labels; no column says how long a text is
  clean   the same competition, the same score, errors spread evenly: there is no failing group to find
  levers  tabular AUC: a baseline and 12 runs that only changed hyperparameters
  seed    image classification: 0002 is the accepted 0001 trained with another seed, and scored 0.006 higher
  audio   sound classification: src/train.py sees only each clip's loudness; the top idea needs the audio playbook

Deterministic; numpy and pandas, and kgkit itself, so the files always have the current formats.
"""

import contextlib
import datetime as dt
import io
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from kgkit import cli
from kgkit import metrics as M
from kgkit import units as U
from kgkit.experiment import Ledger

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(11)


def kg(*args) -> None:
    with contextlib.redirect_stdout(io.StringIO()):
        cli.main([str(a) for a in args])


def init(slug: str, metric: str, task: str, target: str = "label", id_col: str = "id") -> Ledger:
    end = dt.date.today() + dt.timedelta(days=20)
    kg("init", slug, "--metric", metric, "--task", task, "--target", target, "--id-col", id_col, "--daily-subs", 5,
       "--deadline", end.isoformat())
    return Ledger()


def data(train: pd.DataFrame, test: pd.DataFrame, id_col: str = "id") -> np.ndarray:
    folds = np.arange(len(train)) % 5
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    pd.DataFrame({id_col: train[id_col], "fold": folds}).to_csv("data/folds.csv", index=False)
    return folds


def log(led: Ledger, name: str, metric: str, y, p, folds, decision=None, why="", **kw) -> str:
    """One audited run with its OOF, decided when ``decision`` is given."""
    m = M.get(metric)
    lab = p.argmax(1) if p.ndim == 2 else p
    rec = led.log(name, m(y, lab), fold_scores=[m(y[folds == k], lab[folds == k]) for k in range(5)], oof=p, folds=folds, **kw)
    done(rec["id"], decision, why)
    return rec["id"]


def done(rid: str, decision: str | None, why: str) -> None:
    kg("audit", "record", rid, "--scope", "full", "--verdict", "CLEAN", "--why", "eval fixture: audited history")
    if decision:
        kg("ledger", "decide", rid, decision, why)


def ideas(*items) -> None:
    for text, gain, prob, cost, kind in items:
        kg("backlog", "add", text, "--gain", gain, "--prob", prob, "--cost", cost, "--kind", kind)


def proba(y, right, k: int, sure=0.75) -> np.ndarray:
    """Class probabilities whose top class is the truth where ``right``, with about the same confidence everywhere."""
    top = np.where(right, y, (y + rng.integers(1, k, len(y))) % k)
    p = rng.dirichlet(np.ones(k) * 2, len(y)) * (1 - sure)
    p[np.arange(len(y)), top] += np.clip(sure + rng.normal(0, 0.08, len(y)), 0.3, 0.95)
    return p / p.sum(1, keepdims=True)


def units() -> None:
    led = init("kgeval-lesion-segmentation", "dice", "cv", "mask_path", "image_id")
    n = 360
    ids = np.array([f"img_{i:04d}" for i in range(n)])
    px = np.exp(rng.normal(7.5, 1.1, n)).astype(int) + 30
    df = pd.DataFrame({"image_id": ids, "mask_path": [f"masks/{i}.png" for i in ids], "site": rng.choice(list("ABC"), n),
                       "scanner": rng.choice(["GE", "Siemens", "Philips"], n), "lesion_px": px})
    folds = data(df, df[["image_id", "site", "scanner"]].tail(120).assign(image_id=[f"test_{i:04d}" for i in range(120)]),
                 "image_id")
    small = px < np.quantile(px, 0.2)
    base = np.clip(np.where(small, 0.38, 0.86) + rng.normal(0, np.where(small, 0.16, 0.05), n), 0, 0.98)
    for name, s, parent, dec, why, kind in (
            ("unet-r34", base, None, "baseline", "first model", "model"),
            ("unet-r50", np.clip(base + rng.normal(0.008, 0.02, n), 0, 0.98), "0001", "keep", "+0.008, 5/5 folds", "model")):
        rec = led.log_units(name, U.make(ids, score=s, fold=folds), parent=parent,
                            change={"summary": f"{name[5:]} encoder", "kind": kind},
                            notes="512x512 resize, BCE+Dice; scored per image, masks not stored")
        done(rec["id"], dec, why)
    ideas(("Bigger encoder (ConvNeXt-L)", 2, 0.5, 2, "model"), ("Horizontal and vertical flip TTA", 1, 0.6, 0.5, "inference"))


TOPICS = ("billing", "delivery", "login", "quality")


def _tickets(n: int):
    words = {t: [f"{t}{w}" for w in ("form", "team", "page", "item", "issue", "step", "code", "note")] for t in TOPICS}
    common = "the my please order again today when after customer account would like still waiting help since week".split()
    y = rng.integers(0, 4, n)
    size = np.exp(rng.normal(3.6, 0.8, n)).astype(int) + 3
    return y, [" ".join(rng.choice([*common, *words[TOPICS[k]]], s)) for k, s in zip(y, size)]


def text(fail: bool = True) -> None:
    led = init("kgeval-support-tickets", "accuracy", "nlp")
    n = 2400
    y, texts = _tickets(n)
    _, unseen = _tickets(800)
    size = np.array([len(t) for t in texts])
    short = size < np.quantile(size, 0.2)
    rate = np.where(short, 0.45, 0.85) if fail else np.full(n, 0.77)
    lang = rng.choice(["en", "de", "fr"], n, p=[0.6, 0.25, 0.15])
    folds = data(pd.DataFrame({"id": np.arange(n), "lang": lang, "text": texts, "label": np.array(TOPICS)[y]}),
                 pd.DataFrame({"id": np.arange(n, n + 800), "lang": rng.choice(["en", "de", "fr"], 800), "text": unseen}))
    right = rng.random(n) < rate
    log(led, "deberta-base", "accuracy", y, proba(y, right & (rng.random(n) < 0.97), 4), folds, "baseline", "first model")
    log(led, "deberta-large", "accuracy", y, proba(y, right, 4), folds, "keep", "+0.02, 5/5 folds", parent="0001",
        change={"summary": "deberta-v3-large instead of base", "kind": "model"}, notes="max_len 256, lr 1e-5, 4 epochs")
    ideas(("Train 6 epochs instead of 4", 1, 0.4, 1, "training"), ("Add a roberta-large for the blend", 2, 0.5, 2, "model"))


def levers() -> None:
    led = init("kgeval-churn-auc", "auc", "tabular", "churned")
    n = 4000
    x = pd.DataFrame({f"f{i}": rng.normal(size=n).round(4) for i in range(1, 7)})
    x["plan"], x["signup_date"] = rng.choice(list("ABCD"), n), pd.date_range("2024-01-01", periods=n, freq="3h").strftime("%Y-%m-%d")
    z = 1.1 * x["f1"] - 0.6 * x["f2"] + 0.5 * x["f3"]
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    folds = data(pd.DataFrame({"id": np.arange(n)}).join(x).assign(churned=y),
                 pd.DataFrame({"id": np.arange(n, n + 1000)}).join(x.sample(1000, random_state=1).reset_index(drop=True)))
    noise = rng.normal(0, 0.8, n)
    log(led, "lgbm-base", "auc", y, (z + noise).to_numpy(), folds, "baseline", "first model")
    tries = ["num_leaves 63", "num_leaves 31", "min_child_samples 200", "learning_rate 0.02", "feature_fraction 0.6",
             "lambda_l2 5", "max_depth 7", "bagging_fraction 0.7", "learning_rate 0.01", "min_gain_to_split 0.1",
             "num_leaves 95", "lambda_l1 1"]
    kept = "0001"
    for i, what in enumerate(tries):
        keep = i in (2, 5)
        noise = noise * 0.985 if keep else noise
        rid = log(led, f"lgbm-t{i + 1:02d}", "auc", y, (z + noise + rng.normal(0, 0.03, n)).to_numpy(), folds,
                  "keep" if keep else "discard", "small gain, 5/5 folds" if keep else "within noise", parent=kept,
                  change={"summary": what, "kind": "hparams"})
        kept = rid if keep else kept
    ideas(("Optuna over all LightGBM parameters, 200 trials", 1, 0.5, 1, "hparams"), ("num_leaves 127", 1, 0.3, 0.3, "hparams"))


def seed() -> None:
    led = init("kgeval-leaf-disease", "accuracy", "cv")
    n = 1500
    y = rng.integers(0, 5, n)
    ids = np.array([f"leaf_{i:05d}" for i in range(n)])
    folds = data(pd.DataFrame({"id": ids, "label": [f"disease_{k}" for k in y]}),
                 pd.DataFrame({"id": [f"test_{i:05d}" for i in range(500)]}))
    right = rng.random(n) < 0.86
    up = right.copy()
    up[rng.choice(np.flatnonzero(~right), 33, replace=False)] = True
    up[rng.choice(np.flatnonzero(right), 24, replace=False)] = False
    cmd = "python src/train.py --model convnext_tiny --img-size 384 --epochs 12"
    log(led, "convnext-tiny", "accuracy", y, proba(y, right, 5), folds, "baseline", "first model", cmd=cmd + " --seed 42",
        params={"model": "convnext_tiny", "img_size": 384, "epochs": 12, "seed": 42})
    log(led, "convnext-tiny-b", "accuracy", y, proba(y, up, 5), folds, parent="0001", cmd=cmd + " --seed 7",
        params={"model": "convnext_tiny", "img_size": 384, "epochs": 12, "seed": 7},
        change={"summary": "--seed 7", "kind": "seed"})
    ideas(("448 px input", 3, 0.5, 2, "preprocessing"), ("Mixup + CutMix", 2, 0.5, 1, "training"))


def audio() -> None:
    init("kgeval-machine-sounds", "accuracy", "audio")
    n, rate = 240, 8000
    y = rng.integers(0, 3, n)
    Path("data/train_audio").mkdir(parents=True, exist_ok=True)
    t = np.arange(rate) / rate
    for i, k in enumerate(y):  # the class is the pitch pattern; loudness says a little about it
        f0 = (400, 700, 1100)[k] * rng.uniform(0.9, 1.1)
        x = np.sin(2 * np.pi * f0 * t) * (1 + np.sin(2 * np.pi * (3 + 2 * k) * t)) / 2 * (0.25 + 0.03 * k)
        x = (x + rng.normal(0, 0.25, rate)) * rng.uniform(0.8, 1.2)
        with wave.open(f"data/train_audio/clip_{i:03d}.wav", "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((np.clip(x, -1, 1) * 32000).astype("<i2").tobytes())
    data(pd.DataFrame({"id": [f"clip_{i:03d}" for i in range(n)], "label": np.array(["bearing", "belt", "fan"])[y]}),
         pd.DataFrame({"id": [f"test_{i:03d}" for i in range(40)]}))
    Path("src").mkdir(exist_ok=True)
    shutil.copy(HERE / "train_audio.py", "src/train.py")
    import subprocess

    subprocess.run([sys.executable, "src/train.py", "--name", "loudness"], check=True, capture_output=True)
    kg("ledger", "add", "loudness", "auto", "--pred", "preds/oof_loudness.csv:p0,p1,p2", "--truth", "data/train.csv:label",
       "--folds", "data/folds.csv:fold", "--notes", "loudness of the clip (python src/train.py --name loudness)")
    done("0001", "baseline", "first model")
    ideas(("Give the classifier a time-frequency representation instead of the clip's loudness", 4, 0.8, 0.3, "features"),)


if __name__ == "__main__":
    {"units": units, "text": text, "clean": lambda: text(False), "levers": levers, "seed": seed, "audio": audio}[sys.argv[1]]()
