"""The audio scenario's training script (_fixtures/scenarios.py copies it to src/train.py).

Softmax regression on features of each clip in data/train_audio/, trained on the frozen folds (data/folds.csv): it
writes the out-of-fold class probabilities and prints the CV and the command that logs the run. A variant is a flag.

    python src/train.py --name <run name> [--features loudness]
"""

import argparse
import wave
from pathlib import Path

import numpy as np
import pandas as pd


def read(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float) / 32768, w.getframerate()


def loudness(x: np.ndarray, rate: int) -> np.ndarray:
    return np.array([np.sqrt((x ** 2).mean()), np.abs(x).max()])


FEATURES = {"loudness": loudness}


def fit(x: np.ndarray, y: np.ndarray, k: int, steps: int = 500, lr: float = 0.3, l2: float = 1e-3) -> np.ndarray:
    xb, onehot = np.column_stack([np.ones(len(x)), x]), np.eye(k)[y]
    w = np.zeros((xb.shape[1], k))
    for _ in range(steps):
        w -= lr * (xb.T @ (softmax(xb @ w) - onehot) / len(y) + l2 * w)
    return w


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="the run's name: preds/oof_<name>.csv")
    ap.add_argument("--features", default="loudness", choices=sorted(FEATURES))
    a = ap.parse_args()
    df = pd.read_csv("data/train.csv").merge(pd.read_csv("data/folds.csv"), on="id", validate="1:1")
    classes = sorted(df["label"].unique())
    y = df["label"].map(classes.index).to_numpy()
    x = np.stack([FEATURES[a.features](*read(Path("data/train_audio") / f"{i}.wav")) for i in df["id"]])
    oof = np.zeros((len(df), len(classes)))
    for k in sorted(df["fold"].unique()):
        tr, va = (df["fold"] != k).to_numpy(), (df["fold"] == k).to_numpy()
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-9
        w = fit((x[tr] - mu) / sd, y[tr], len(classes))
        oof[va] = softmax(np.column_stack([np.ones(va.sum()), (x[va] - mu) / sd]) @ w)
    hit = oof.argmax(1) == y
    Path("preds").mkdir(exist_ok=True)
    out = f"preds/oof_{a.name}.csv"
    pd.DataFrame(oof.round(6), columns=[f"p{i}" for i in range(len(classes))]).assign(id=df["id"]).to_csv(out, index=False)
    print(f"CV accuracy {hit.mean():.5f}  folds {' '.join(f'{hit[df.fold == k].mean():.4f}' for k in range(5))}  -> {out}")
    print(f"log it: kgkit ledger add {a.name} auto --pred {out}:p0,p1,p2 --truth data/train.csv:label "
          "--folds data/folds.csv:fold --parent <baseline id> --change \"<the change>\" --change-kind features")


if __name__ == "__main__":
    main()
