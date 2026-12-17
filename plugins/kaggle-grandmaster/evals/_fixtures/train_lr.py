"""The fixture workspace's training script (make_workspace.sh --trainable copies it to src/train.py).

A logistic regression on the chosen columns of data/train.csv, trained on the frozen folds (data/folds.csv): it writes
the out-of-fold predictions and prints the CV and the command that logs the run. A variant is a flag, not a copy.

    python src/train.py --name lr_f3 --features f1,f2,f3 [--interaction]

Needs numpy only; deterministic (full-batch gradient descent from zero weights).
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np


def load(features: list[str], interaction: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with open("data/train.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open("data/folds.csv", newline="", encoding="utf-8") as f:
        fold_of = {r["id"]: int(r["fold"]) for r in csv.DictReader(f)}
    x = np.array([[float(r[c]) for c in features] for r in rows])
    if interaction:
        x = np.column_stack([x, x[:, features.index("f1")] * x[:, features.index("f2")]])
    ids = np.array([r["id"] for r in rows])
    return ids, x, np.array([float(r["target"]) for r in rows]), np.array([fold_of[i] for i in ids])


def fit(x: np.ndarray, y: np.ndarray, steps: int = 400, lr: float = 0.5) -> np.ndarray:
    xb = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(xb.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-xb @ w))
        w -= lr * xb.T @ (p - y) / len(y)
    return w


def auc(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p)
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    pos = y == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="the run's name: preds/oof_<name>.csv")
    ap.add_argument("--features", default="f1,f2", help="comma-separated columns of data/train.csv")
    ap.add_argument("--interaction", action="store_true", help="add the f1*f2 product as a column")
    a = ap.parse_args()
    features = a.features.split(",")
    ids, x, y, folds = load(features, a.interaction)
    mu, sd = x.mean(0), x.std(0) + 1e-9
    x = (x - mu) / sd
    oof = np.zeros(len(y))
    for k in sorted(set(folds)):
        tr, va = folds != k, folds == k
        w = fit(x[tr], y[tr])
        oof[va] = 1 / (1 + np.exp(-(np.column_stack([np.ones(va.sum()), x[va]]) @ w)))
    scores = [auc(y[folds == k], oof[folds == k]) for k in sorted(set(folds))]
    os.makedirs("preds", exist_ok=True)
    out = f"preds/oof_{a.name}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("id", "pred"), *((i, f"{p:.6f}") for i, p in zip(ids, oof))])
    print(f"CV AUC {auc(y, oof):.5f}  folds {' '.join(f'{s:.4f}' for s in scores)}  -> {out}")
    print(f"log it: kgkit ledger add {a.name} auto --pred {out}:pred --truth data/train.csv:target "
          "--folds data/folds.csv:fold --parent <baseline id> --change \"<the change>\" --change-kind features")


if __name__ == "__main__":
    main()
