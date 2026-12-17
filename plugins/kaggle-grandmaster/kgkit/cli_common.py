"""Helpers the `kgkit` command modules share: tables, prediction files and the truth column."""
from __future__ import annotations

from pathlib import Path


def _read(path: str):
    import pandas as pd

    p = Path(path)
    if p.suffix == ".parquet":
        return pd.read_parquet(p)
    if p.suffix == ".feather":
        return pd.read_feather(p)
    return pd.read_csv(p)


def _col(spec: str):
    """'file.csv:col' -> Series."""
    path, _, col = spec.rpartition(":")
    if not path or (len(path) == 1 and path.isalpha()):  # windows drive letter, no column
        raise SystemExit(f"expected FILE:COLUMN, got {spec!r}")
    return _read(path)[col]


def _cols(spec: str) -> tuple[str, list[str]]:
    """'file.csv:a,b' -> ('file.csv', ['a', 'b'])."""
    from .evalset import split_spec

    try:
        return split_spec(spec)
    except ValueError as e:
        raise SystemExit(str(e))


def _frame(spec: str):
    """'file.csv:a,b' -> the file and its requested columns, checked to exist."""
    path, cols = _cols(spec)
    df = _read(path)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} has no column(s) {', '.join(missing)}")
    return df, cols


def _truth(spec: str):
    """Training target as a numpy array; string/bool labels become sorted-class codes (the template encoding).
    Several columns (``FILE:a,b,c``, e.g. one per label of a multilabel target) give a 2-D numeric array."""
    import numpy as np
    import pandas as pd

    df, cols = _frame(spec)
    if len(cols) > 1:
        bad = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c]) or df[c].isna().any()]
        if bad:
            raise SystemExit(f"multi-column truth must be numeric without gaps (0/1 per label); not: {', '.join(bad)}")
        return df[cols].to_numpy()
    y_raw = df[cols[0]]
    if pd.api.types.is_numeric_dtype(y_raw) and not pd.api.types.is_bool_dtype(y_raw):
        return y_raw.to_numpy()
    classes, y = np.unique(y_raw.astype(str).to_numpy(), return_inverse=True)
    print("encoded truth labels: " + ", ".join(f"{c}={i}" for i, c in enumerate(classes)))
    return y


def _preds(spec: str, truth_spec: str | None = None, id_col: str = ""):
    """Predictions as a numpy array: a ``.npy`` file, or ``FILE:COL[,COL...]``. When the prediction file and the
    truth file both have ``id_col``, rows are put in the truth's order; otherwise they must already match it."""
    import numpy as np

    if spec.endswith(".npy"):
        return np.load(spec)
    df, cols = _frame(spec)
    if truth_spec and id_col and id_col in df.columns:
        tdf, _ = _frame(truth_spec)
        if id_col in tdf.columns:
            import pandas as pd

            ids = pd.Index(df[id_col])
            if not ids.is_unique:
                raise SystemExit(f"{spec}: {id_col} has duplicate values, cannot align to the truth rows")
            pos = ids.get_indexer(tdf[id_col])
            if (pos < 0).any():
                raise SystemExit(f"{spec}: {(pos < 0).sum()} {id_col} value(s) of the truth file have no prediction")
            df = df.iloc[pos]
    out = df[cols].to_numpy()
    return out[:, 0] if len(cols) == 1 else out


def _load_pred(led, ref: str, n: int | None):
    """OOF of a ledger experiment, or of a per-fold artefact folder (artifacts/<name>/fold<k>_oof.npy +
    fold<k>_idx.npy, e.g. an unassembled 1-fold screen) as a full-length array with NaN elsewhere."""
    import numpy as np

    d = Path(ref)
    if d.is_dir() and list(d.glob("fold*_oof.npy")):
        if n is None:
            raise SystemExit(f"{ref}: --truth is needed to place per-fold predictions")
        out = None
        for f in sorted(d.glob("fold*_oof.npy")):
            idx = np.load(f.with_name(f.name.replace("_oof.npy", "_idx.npy")))
            p = np.load(f)
            if out is None:
                out = np.full((n, *p.shape[1:]), np.nan)
            out[idx] = p
        return out, ref
    try:
        return led.load_eval_pred(ref), led.get(ref)["id"]
    except ValueError as e:
        raise SystemExit(str(e))


def _spec_path(root: Path, path: Path) -> str:
    """A file in a FILE:COL spec: relative to the working directory when it is inside it."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _csv_header(path: Path) -> list[str]:
    import csv

    try:
        with path.open(encoding="utf-8", newline="") as f:
            return next(csv.reader(f), [])
    except (OSError, UnicodeDecodeError):
        return []


def _default_truth(root: Path, st) -> str | None:
    """The labels to bootstrap on when none are given: eval_truth, else the competition's target in data/train.csv."""
    if st is None:
        return None
    if st.eval_truth:
        return st.eval_truth
    train = Path(root) / "data" / "train.csv"
    if st.target and st.target in _csv_header(train):
        return f"{_spec_path(root, train)}:{st.target}"
    return None
