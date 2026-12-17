"""Training curves of every kind of run, one format: written as a run trains, diagnosed in words for Claude.

A *trace* is the sequence of evaluations of one training process (a run's fold, stage and seed), in
``<out_dir>/curves/fold<k>[.<stage>][.s<seed>].jsonl``: a header line, then one line per evaluation or event,
appended as the run goes (a run killed mid-write loses at most its last line)::

    {"kind": "meta", "v": 1, "fold": 2, "unit": "epoch", "total": 10, "metric": {"name": "auc", "greater_is_better": true}, ...}
    {"x": 1, "step": 1200, "t": 160.8, "train": {"loss": 0.481}, "val": {"loss": 0.502, "auc": 0.874}, "opt": {"lr": 3e-4}}
    {"event": "kept", "x": 1}
    {"event": "end", "x": 6, "status": "pruned", "reason": "..."}

``x`` counts the run's own unit (epoch, step, round, iteration, episode, seconds; fractional when it evaluates
several times an epoch), ``t`` its seconds since it started (summed over resumed sessions), and ``total`` in the
header the length of its schedule, so runs of different schedules compare at the same fraction ``x / total``.

The groups of a point are a closed set, because they are where a curve stays honest:

    train   on the rows being trained on (the mean since the last evaluation)
    select  the slice held out of the training part that chooses the epoch / stopping round: the only one that may
    val     the fold the run predicts (its OOF): diagnosis only, never a choice
    eval    the workspace's labelled holdout (``eval_truth``)
    opt     lr, grad_norm, loss_scale, temperature, ...: no better or worse
    health  nan_steps, skipped_steps, ...

There is no vault or test group: the sealed vault is scored by ``kgkit vault check`` alone.

Writing: ``Trace`` (below) or ``kgkit.budget.TrainBudget(..., trace=...)``; GBDT runs: ``from_boosting``. Each
evaluation is also printed as one ``[kgcurve] {...}`` line, so a log is enough to follow a run.

Reading, for Claude, in three layers (a trace itself is storage, never read whole):

    L0  one line (``summary_line``): ``curves: still rising at the end (5/5 folds), gap none, health ok``
    L1  the digest (``digest``): the diagnosis, then one table of 10 rows by fraction of the schedule, the folds
        reduced to median [min..max]; its size does not depend on how long the run was
    L2  the raw points of one fold or series (``kgkit curves <id> --fold k --series val/loss``)

``diagnose`` judges shape (still rising, plateau, peaked and declined), the train/val gap, health (NaN, divergence, a
loss that never moves, instability), whether the selection slice tracks the scored folds, how the folds agree, and the
run against its parent at the same fractions. Every threshold is relative to the curve's own noise.

Standard library only: the remote runner and the training templates import it, and a vendored copy runs anywhere.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

VERSION = 1
TAG = "[kgcurve] "
SPLITS = ("train", "select", "val", "eval")
GROUPS = SPLITS + ("opt", "health")
UNITS = ("epoch", "step", "round", "iteration", "episode", "seconds")
STATUSES = ("done", "pruned", "timeout", "failed", "early_stop")
LIVE_EVERY_S = 30.0   # a train-only point at most this often between evaluations (for a live view of the loss)
MAX_POINTS = 2000     # points a stored trace keeps (``compact``)
GRID = tuple(round(0.1 * i, 1) for i in range(1, 11))
NAME_RE = re.compile(r"^fold(-?\d+)(?:\.([A-Za-z0-9_-]+?))?(?:\.s(\d+))?\.jsonl$")
LEGACY_RE = re.compile(r"^curve_fold(-?\d+)\.json$")


# ============================================================================ writing
def trace_name(fold, stage: str | None = None, seed: int | None = None) -> str:
    """``fold<k>[.<stage>][.s<seed>].jsonl``: the main stage and a run of one seed leave their part out."""
    name = f"fold{int(fold)}"
    if stage and stage != "main":
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(stage)):
            raise ValueError(f"stage {stage!r}: letters, digits, _ and - only")
        name += f".{stage}"
    if seed is not None:
        name += f".s{int(seed)}"
    return name + ".jsonl"


def _num(v):
    """A plain float from a number or a 0-d tensor / array (``.item()``), else None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        v = v.item() if hasattr(v, "item") else v
        return float(v)
    except (TypeError, ValueError):
        return None


def _short(v: float) -> float | int | None:
    """``v`` with 6 significant digits (the trace stays small; no metric needs more), an int when it is whole.
    None for NaN / inf."""
    if v is None or not math.isfinite(v):
        return None
    f = float(f"{v:.6g}")
    return int(f) if f.is_integer() and abs(f) < 1e15 else f


def _clean_group(values: dict | None) -> dict:
    out = {}
    for k, v in (values or {}).items():
        f = _num(v)
        if f is not None:
            out[str(k)] = _short(f) if math.isfinite(f) else None
    return out


class _Mean:
    """A running mean of per-step values that never makes a GPU wait: tensors are summed as tensors (non-finite steps
    counted, not summed) and turned into a float only when read."""

    def __init__(self):
        self.sum = 0.0
        self.n = 0
        self.bad = 0

    def add(self, v) -> None:
        if hasattr(v, "detach") and hasattr(v, "isfinite"):  # a torch tensor: stay on its device
            v = v.detach().float()
            fin = v.isfinite()
            self.sum = self.sum + v.nan_to_num(0.0, posinf=0.0, neginf=0.0)
            self.bad = self.bad + (~fin).int()
            self.n += 1
            return
        f = _num(v)
        if f is None:
            return
        self.n += 1
        if math.isfinite(f):
            self.sum += f
        else:
            self.bad += 1

    def read(self) -> tuple[float | None, int]:
        """(mean of the finite steps, number of non-finite steps), and reset."""
        bad = int(_num(self.bad) or 0)
        total = _num(self.sum) or 0.0
        good = self.n - bad
        mean = total / good if good > 0 else None
        self.sum, self.n, self.bad = 0.0, 0, 0
        return mean, bad


class Trace:
    """The curve of one training process, written as it trains (module docstring)::

        tr = Trace(out_dir, fold=k, unit="epoch", total=epochs, metric="auc", greater_is_better=True, select="last")
        for epoch in range(epochs):
            for batch in loader:
                loss = step(batch)
                tr.train(loss=loss)                    # a running mean; tensors are never synced per step
            tr.eval(epoch + 1, val={"loss": vl, "auc": score}, opt={"lr": lr})
        tr.end("done")

    ``select`` says how the run picks the model it keeps: ``last`` (its final evaluation), ``holdout`` (on the
    ``select`` group) or ``best`` (on the scored fold: an optimistic OOF). A trace that exists already (a resumed
    fold) is continued: its clock goes on from its last point, and a point at an ``x`` it had passed replaces the
    points from there on when read. Only the main process of a DDP run writes (``is_main``). It never raises on a
    file it cannot write (training matters more than its curve): it prints one note and stops writing.
    ``resume=False`` starts the trace afresh even when one exists (a new run of the same name, not a resumed fold);
    the default continues an existing one."""

    def __init__(self, out_dir: str | Path, fold: int = 0, unit: str = "epoch", total: float | None = None,
                 metric: str | None = None, greater_is_better: bool = True, select: str | None = None,
                 stage: str | None = None, seed: int | None = None, series: dict | None = None,
                 echo: bool = True, is_main: bool = True, live_every: float = LIVE_EVERY_S,
                 resume: bool | None = None):
        if unit not in UNITS:
            raise ValueError(f"unit {unit!r}: expected one of {', '.join(UNITS)}")
        self.path = Path(out_dir) / "curves" / trace_name(fold, stage, seed)
        self.fold, self.unit, self.total = int(fold), unit, total
        self.metric, self.gib = metric, bool(greater_is_better)
        self.echo, self.is_main, self.live_every = echo, bool(is_main), float(live_every)
        self.meta = {"kind": "meta", "v": VERSION, "fold": self.fold, "stage": stage or "main", "seed": seed,
                     "unit": unit, "total": total, "metric": {"name": metric, "greater_is_better": self.gib}
                     if metric else None, "select": select, "series": series or {}, "source": "trace"}
        self._means: dict[str, _Mean] = {}
        self._steps = 0
        self._last_step = None
        self._t_offset = 0.0
        self._t0 = time.time()
        self._live_at = self._t0
        self._last_x = None
        self._broken = False
        self._new = True
        if resume is False and self.is_main and self.path.is_file():
            try:
                self.path.unlink()
            except OSError:
                pass
        if self.path.is_file():  # a resumed fold: go on from its clock
            tr = read(self.path)
            if tr is not None:
                self._new = False
                pts = tr["points"]
                if pts:
                    self._t_offset = float(pts[-1].get("t") or 0.0)
                    self._last_x = pts[-1].get("x")
                    self._steps = int(pts[-1].get("step") or 0)
                self.event("resumed", x=self._last_x)

    # ------------------------------------------------------------------ io
    def _t(self) -> float:
        return round(self._t_offset + time.time() - self._t0, 3)

    def _write(self, rec: dict) -> None:
        if not self.is_main or self._broken:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                if self._new:
                    f.write(json.dumps(self.meta) + "\n")
                    self._new = False
                f.write(json.dumps(rec) + "\n")
        except OSError as e:
            self._broken = True
            print(f"note: training curve not written ({self.path}: {e}); training goes on", flush=True)

    def _echo(self, rec: dict, ref: float | None = None) -> None:
        """The ``[kgcurve]`` line of a point (`from_log` reads it back; the /kaggle-monitor pane draws it): fold,
        x, unit, schedule, the metric and its direction, the groups, ``live`` for a training-only point, ``ref`` for
        the baseline's metric at the same fraction of its schedule."""
        if not (self.echo and self.is_main):
            return
        short = {"f": self.fold, "x": rec.get("x"), "u": self.unit}
        if self.total:
            short["of"] = self.total
        m = self.meta.get("metric")
        if m:
            short["m"], short["hi"] = m["name"], int(bool(m["greater_is_better"]))
        if rec.get("live"):
            short["live"] = 1
        for g in GROUPS:
            if rec.get(g):
                short[g] = rec[g]
        if ref is not None and math.isfinite(ref):
            short["ref"] = _short(float(ref))
        print(TAG + json.dumps(short, separators=(",", ":")), flush=True)

    # ------------------------------------------------------------------ api
    def train(self, step: int | None = None, **values) -> None:
        """One training step's values (``loss=...``; floats or tensors), averaged until the next evaluation.
        ``step``: the global step, else steps are counted. At most every ``live_every`` seconds a train-only point
        is written, so a long epoch still shows its loss."""
        self._steps = int(step) if step is not None else self._steps + 1
        for k, v in values.items():
            self._means.setdefault(str(k), _Mean()).add(v)
        if self.live_every > 0 and time.time() - self._live_at >= self.live_every:
            self._live_at = time.time()
            train, health = self._drain()
            if train:
                x = self._last_x if self._last_x is not None else 0
                rec = {"x": x, "step": self._steps, "t": self._t(), "train": train, "live": True}
                if health:
                    rec["health"] = health
                self._write(rec)
                self._echo(rec)

    def _drain(self) -> tuple[dict, dict]:
        train, bad = {}, 0
        for k, m in self._means.items():
            mean, b = m.read()
            bad = max(bad, b)
            if mean is not None:
                train[k] = _short(mean)
        return train, ({"nan_steps": bad} if bad else {})

    def eval(self, x: float, step: int | None = None, train: dict | None = None, val: dict | None = None,
             select: dict | None = None, eval: dict | None = None, opt: dict | None = None,
             health: dict | None = None, ref: float | None = None) -> dict:
        """An evaluation at ``x`` (in the trace's unit: epochs done, rounds, ...): the groups' values. The training
        values averaged since the last evaluation fill ``train`` where it does not name them. ``ref``: the baseline's
        metric at the same fraction of its schedule, printed for a live view only (`TrainBudget` gives it when it
        prunes against a baseline). Returns the point."""
        mean_train, mean_health = self._drain()
        rec: dict = {"x": _short(float(x)), "step": int(step) if step is not None else (self._steps or None),
                     "t": self._t()}
        groups = {"train": {**mean_train, **_clean_group(train)}, "val": _clean_group(val),
                  "select": _clean_group(select), "eval": _clean_group(eval), "opt": _clean_group(opt),
                  "health": {**mean_health, **_clean_group(health)}}
        for g, vals in groups.items():
            if vals:
                rec[g] = vals
        if rec["step"] is None:
            del rec["step"]
        self._last_x = rec["x"]
        self._live_at = time.time()
        self._write(rec)
        self._echo(rec, ref)
        return rec

    def event(self, name: str, x: float | None = None, **info) -> None:
        """A mark on the curve: ``kept`` (the checkpoint kept), ``stage``, ``lr_drop``, ``unfreeze``, ``resumed``."""
        rec = {"event": str(name), "x": _short(float(x)) if x is not None else self._last_x, **info}
        self._write(rec)

    def end(self, status: str = "done", **info) -> None:
        """The run's end: ``done``, ``pruned``, ``timeout``, ``failed`` or ``early_stop`` (``reason=`` why)."""
        if status not in STATUSES:
            raise ValueError(f"status {status!r}: expected one of {', '.join(STATUSES)}")
        self.event("end", status=status, **info)


def from_points(out_dir: str | Path, fold: int, points: list[dict], *, unit: str, total: float | None = None,
                metric: str | None = None, greater_is_better: bool = True, select: str | None = None,
                stage: str | None = None, seed: int | None = None, status: str = "done", kept: float | None = None,
                source: str = "trace") -> Path:
    """Write a whole trace at once (a run that knows its curve only after it fits: GBDT, a converted legacy curve):
    ``points`` as ``Trace.eval`` writes them, thinned to ``MAX_POINTS``. Replaces any trace of that name."""
    path = Path(out_dir) / "curves" / trace_name(fold, stage, seed)
    meta = {"kind": "meta", "v": VERSION, "fold": int(fold), "stage": stage or "main", "seed": seed, "unit": unit,
            "total": total, "metric": {"name": metric, "greater_is_better": bool(greater_is_better)} if metric else None,
            "select": select, "series": {}, "source": source}
    pts = compact_points(sorted(points, key=lambda p: p["x"]), keep_x={kept} if kept is not None else set())
    lines = [meta, *pts]
    if kept is not None:
        lines.append({"event": "kept", "x": _short(float(kept))})
    lines.append({"event": "end", "x": pts[-1]["x"] if pts else None, "status": status})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    os.replace(tmp, path)
    return path


# ============================================================================ GBDT
def boosting_checkpoints(n_rounds: int, k: int = 30) -> list[int]:
    """About ``k`` round counts from 1 to ``n_rounds``: half spaced on a log scale (the curve moves most early), half
    evenly (its late part, where its shape is judged, needs points close enough that their spread is noise)."""
    n = max(1, int(n_rounds))
    if n <= k:
        return list(range(1, n + 1))
    half = max(2, k // 2)
    out = {max(1, min(n, round(math.exp(math.log(n) * i / (half - 1))))) for i in range(half)}
    out |= {max(1, round(n * i / half)) for i in range(1, half + 1)}
    return sorted(out | {n})


def _boosting_rounds(model, kind: str) -> tuple[int, int]:
    """(rounds the model holds, the round it keeps) for a fitted LightGBM / XGBoost / CatBoost model."""
    if kind == "lgbm":
        booster = model.booster_
        n = int(booster.current_iteration())
        best = int(getattr(model, "best_iteration_", 0) or 0) or n
    elif kind == "xgb":
        booster = model.get_booster()
        n = int(booster.num_boosted_rounds())
        best_it = getattr(model, "best_iteration", None)
        best = int(best_it) + 1 if best_it is not None else n
    elif kind == "cat":
        n = int(model.tree_count_)
        best_it = model.get_best_iteration()
        best = int(best_it) + 1 if best_it is not None else n
    else:
        raise ValueError(f"kind {kind!r}: expected lgbm, xgb or cat")
    return n, min(best, n)


CURVE_THREADS = 4  # threads a checkpoint's prediction uses: many short calls on all cores thrash a busy machine


def _predict_at(model, kind: str, X, rounds: int, proba: bool):
    threads = max(1, min(CURVE_THREADS, os.cpu_count() or 1))
    if kind == "lgbm":
        fn = model.predict_proba if proba else model.predict
        return fn(X, num_iteration=rounds, num_threads=threads)
    if kind == "xgb":  # its predictions use the model's own n_jobs (set back by the caller)
        rng = (0, rounds)
        return model.predict_proba(X, iteration_range=rng) if proba else model.predict(X, iteration_range=rng)
    fn = model.predict_proba if proba else model.predict
    return fn(X, ntree_end=rounds, thread_count=threads)


def _stack(parts: list):
    """One table of several row sets (pandas frames or numpy arrays, whichever they are), so a checkpoint is
    predicted in one call. Uses the libraries the caller already imported."""
    if len(parts) == 1:
        return parts[0]
    if all(hasattr(p, "iloc") for p in parts):
        return sys.modules["pandas"].concat(parts, axis=0)
    return sys.modules["numpy"].concatenate(parts, axis=0)


def from_boosting(model, kind: str, out_dir: str | Path, fold: int, *, score_fn, greater_is_better: bool,
                  metric: str, X_val=None, X_select=None, select_score_fn=None, X_train=None, train_score_fn=None,
                  proba: bool = False, seconds: float | None = None, select: str = "holdout",
                  checkpoints: int = 24, seed: int | None = None, stage: str | None = None) -> Path | None:
    """The trace of a fitted gradient-boosting model, written after it fits, at about ``checkpoints`` round counts
    (each set costs about ``checkpoints / 3`` full predictions: score samples of large sets).

    Never pass the scored fold to the model's ``eval_set``: LightGBM early-stops on every validation set it is given,
    so a fold put there "to watch" would choose the stopping round on itself. Its curve is computed here instead,
    from predictions at each checkpoint (``num_iteration`` / ``iteration_range`` / ``ntree_end``), after the round
    was chosen. ``score_fn(pred) -> float`` scores the scored fold (``X_val``), ``select_score_fn`` the slice that
    chose the round (``X_select``), ``train_score_fn`` a sample of the training rows (``X_train``). Returns the path,
    or None when the model has no rounds to walk (a model of another kind)."""
    try:
        n, best = _boosting_rounds(model, kind)
    except (AttributeError, ValueError, TypeError):
        return None
    if n < 2:
        return None
    sets = [(g, X, fn) for g, X, fn in (("val", X_val, score_fn), ("select", X_select, select_score_fn),
                                        ("train", X_train, train_score_fn)) if X is not None and fn is not None]
    if not sets:
        return None
    X_all = _stack([X for _, X, _ in sets])
    bounds, at = [], 0
    for _, X, _ in sets:
        bounds.append((at, at + len(X)))
        at += len(X)
    jobs = None
    if kind == "xgb":
        jobs = model.get_params().get("n_jobs")
        model.set_params(n_jobs=max(1, min(CURVE_THREADS, os.cpu_count() or 1)))
    points = []
    try:
        for r in sorted(set(boosting_checkpoints(n, checkpoints)) | {best}):
            pt: dict = {"x": r}
            if seconds is not None:
                pt["t"] = round(seconds * r / n, 3)
            pred = _predict_at(model, kind, X_all, r, proba)
            for (group, _, fn), (a, b) in zip(sets, bounds):
                v = _num(fn(pred[a:b]))
                if v is not None and math.isfinite(v):
                    pt.setdefault(group, {})[metric] = _short(v)
            points.append(pt)
    finally:
        if kind == "xgb":
            model.set_params(n_jobs=jobs)
    return from_points(out_dir, fold, points, unit="round", total=n, metric=metric,
                       greater_is_better=greater_is_better, select=select, kept=best, seed=seed, stage=stage)


# ============================================================================ reading
def from_log(text: str) -> list[dict]:
    """The traces a log's ``[kgcurve]`` lines carry, one per fold (evaluations and live training points, with the
    replay rule of :func:`read`): a running kernel's curves before its files come back. Lines that do not parse are
    skipped; a log without any gives []."""
    by: dict = {}
    for line in (text or "").splitlines():
        at = line.find(TAG)
        if at < 0:
            continue
        try:
            j = json.loads(line[at + len(TAG):].strip())
        except ValueError:
            continue
        if not isinstance(j, dict) or not isinstance(j.get("x"), (int, float)):
            continue
        f = j.get("f")
        tr = by.get(f)
        if tr is None:
            meta = {"kind": "meta", "v": VERSION, "fold": f, "stage": "main", "unit": j.get("u") or "epoch",
                    "total": j.get("of"), "metric": {"name": j["m"], "greater_is_better": bool(j.get("hi", 1))}
                    if j.get("m") else None, "select": None, "series": {}, "source": "log"}
            tr = by[f] = {"meta": meta, "points": [], "events": [], "status": "running", "reason": None, "path": None}
        pt = {"x": float(j["x"]), **{g: j[g] for g in GROUPS if isinstance(j.get(g), dict)}}
        if j.get("live"):
            pt["live"] = True
        else:
            tr["points"] = [q for q in tr["points"] if q["x"] < pt["x"]]
        if isinstance(j.get("ref"), (int, float)):
            pt["ref"] = float(j["ref"])
        tr["points"].append(pt)
    return [by[k] for k in sorted(by, key=lambda v: (not isinstance(v, (int, float)), v if isinstance(v, (int, float))
                                                     else 0))]


# ----------------------------------------------------------------------------- logs of code that writes no trace
_NUM = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|nan|inf"
_PREFIX = r"(?:(val|valid|validation|eval|train|training)[ _/])?"
_PAIR_RE = re.compile(r"(?<![\w.])" + _PREFIX + r"([A-Za-z][\w@.\-]{0,40}?)\s*(?:[:=]\s*|\s+)(" + _NUM + r")(?![\w/%.])",
                      re.IGNORECASE)
_EPOCH_RE = re.compile(r"\bepoch\b[\s:=#\[]*(\d+(?:\.\d+)?)(?:\s*/\s*(\d+))?", re.IGNORECASE)
_STEP_RE = re.compile(r"\b(?:step|iter(?:ation)?)\b[\s:=#\[]*(\d+)(?:\s*/\s*(\d+))?", re.IGNORECASE)
_FOLD_RE = re.compile(r"\bfold\b[\s:=#_\[]*(\d+)", re.IGNORECASE)
_NAME_RE = re.compile(r"[a-z][a-z0-9_@.\-]{0,40}")
_SKIP_KEYS = {"epoch", "epochs", "step", "steps", "fold", "iter", "iteration", "batch", "v_num", "time", "eta", "it",
              "s", "runtime", "samples_per_second", "steps_per_second", "total_flos", "elapsed", "seed", "of", "best",
              "patience", "train_runtime", "train_samples_per_second", "train_steps_per_second", "ms", "sec",
              "grad_norm", "num_input_tokens_seen", "global_step", "lr_scale"}
_LOWER = ("loss", "rmse", "mse", "mae", "rmsle", "logloss", "error", "err", "wer", "cer", "mape", "smape", "nll",
          "perplexity", "ppl", "mcrmse", "brier")


def _as_float(v) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        return float(v) if isinstance(v, (int, float, str)) else None
    except ValueError:
        return None


def _lower_is_better(name: str) -> bool:
    return any(w in name for w in _LOWER)


def _groups_of(pairs: list[tuple[str, str, float]], keras: bool) -> dict:
    """Groups of one parsed line's ``(prefix, key, value)`` pairs. An unprefixed metric is a training value in a
    Keras line (which prints ``val_`` for validation), else a validation value (what a custom loop prints)."""
    g: dict = {}
    has_val = any(p in ("val", "valid", "validation", "eval") or k.startswith(("val_", "valid_", "eval_"))
                  for p, k, _ in pairs)
    for prefix, key, v in pairs:
        k = key.lower()
        for pre in ("val_", "valid_", "validation_", "eval_"):
            if k.startswith(pre):
                prefix, k = "val", k[len(pre):]
        if k.startswith(("train_", "training_")):
            prefix, k = "train", k.split("_", 1)[1]
        if k in _SKIP_KEYS or k.endswith(("runtime", "per_second")) or not _NAME_RE.fullmatch(k):
            continue
        if k in ("lr", "learning_rate"):
            g.setdefault("opt", {})["lr"] = v
            continue
        if prefix:
            grp = "val" if prefix.lower() in ("val", "valid", "validation", "eval") else "train"
        elif k == "loss":
            grp = "train"
        else:
            grp = "train" if keras or has_val else "val"
        if math.isfinite(v):
            g.setdefault(grp, {})[k] = v
        elif grp == "train":
            g.setdefault("health", {})["nan_steps"] = g.get("health", {}).get("nan_steps", 0) + 1
    return g


def log_text(path: str | Path) -> str:
    """The text of a log file, or of a notebook's saved outputs (``.ipynb``); '' when it cannot be read."""
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if p.suffix != ".ipynb":
        return raw
    try:
        nb = json.loads(raw)
    except ValueError:
        return ""
    parts = []
    for c in nb.get("cells", []) if isinstance(nb, dict) else []:
        for o in c.get("outputs", []) or []:
            t = o.get("text") or (o.get("data") or {}).get("text/plain") or ""
            parts.append("".join(t) if isinstance(t, list) else str(t))
    return "\n".join(parts)


def parse_log(text: str) -> list[dict]:
    """Traces read from a training log written without kgkit (an adopted repo, a public notebook's output): HF
    Trainer's dict lines, Keras' ``Epoch 3/10`` blocks, Lightning or tqdm postfixes (``loss=0.41, val_auc=0.9``) and
    lines like ``epoch 3 loss 0.41 val auc 0.91`` or ``Epoch 3/10 | train_loss=0.41 | val_auc=0.91``. Folds from a
    ``fold 2`` mark, or an epoch count that starts again. ``[kgcurve]`` lines, when the log has any, win. The traces say
    ``"source": "parsed"``: whether a train loss is an average or the last batch, and which rows chose the epoch,
    are unknown. Metric names are kept only when they look like names (the text may be someone else's)."""
    own = from_log(text)
    if own:
        return own
    folds: dict = {}
    order: list = []
    fold, auto = None, 0
    last_x: float | None = None
    keras_epoch: tuple[float, float | None] | None = None
    first_val: list[str] = []
    unit = "epoch"

    def point(f, x: float, groups: dict, total, live: bool = False) -> None:
        tr = folds.get(f)
        if tr is None:
            tr = folds[f] = {"points": {}, "live": [], "total": None}
            order.append(f)
        if total:
            tr["total"] = float(total)
        if live:
            tr["live"].append({"x": x, "live": True, **groups})
            return
        pt = tr["points"].setdefault(x, {"x": x})
        for g, vals in groups.items():
            if g == "health":
                pt.setdefault("health", {})["nan_steps"] = pt.get("health", {}).get("nan_steps", 0) + vals["nan_steps"]
            else:
                pt.setdefault(g, {}).update(vals)
        for k in groups.get("val", {}):
            if k != "loss" and k not in first_val:
                first_val.append(k)

    for raw in re.split(r"\r\n|\r|\n", text or ""):
        line = raw.strip()
        if not line or len(line) > 2000:
            continue
        fm = _FOLD_RE.search(line)
        if fm:
            fold, last_x = int(fm.group(1)), None
        cur = fold if fold is not None else auto
        if line.startswith("{") and line.endswith("}") and "epoch" in line:  # HF Trainer's log dicts
            try:
                d = ast.literal_eval(line)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                d = None
            # values are numbers, or numbers as text in recent transformers (`'loss': '0.7769'`)
            d = {str(k): _as_float(v) for k, v in d.items()} if isinstance(d, dict) else None
            if d and d.get("epoch") is not None:
                d = {k: v for k, v in d.items() if v is not None}
                pairs = [("", k, v) for k, v in d.items()]
                x = d["epoch"]
                if fold is None and last_x is not None and x < last_x - 1e-9 and any(k.startswith("eval_") for k in d):
                    auto += 1
                    cur = auto
                is_eval = any(str(k).startswith("eval_") for k in d)
                g = _groups_of(pairs, keras=False) if is_eval else _groups_of(
                    [("train", k, v) for _, k, v in pairs if k not in ("learning_rate",)], keras=True)
                if not is_eval and "learning_rate" in d:
                    g.setdefault("opt", {})["lr"] = float(d["learning_rate"])
                if g:
                    point(cur, x, g, None, live=not is_eval)
                    if is_eval:
                        last_x = x
                continue
        km = re.match(r"^epoch\s+(\d+)\s*/\s*(\d+)\s*$", line, re.IGNORECASE)  # Keras: the block's header
        if km:
            keras_epoch = (float(km.group(1)), float(km.group(2)))
            continue
        pairs = [(m.group(1) or "", m.group(2), float(m.group(3))) for m in _PAIR_RE.finditer(line)]
        if not pairs:
            continue
        em = _EPOCH_RE.search(line)
        sm = None if em else _STEP_RE.search(line)
        if keras_epoch is not None and " - " in line and any(k.lower() == "loss" for _, k, _ in pairs) and not em:
            x, total = keras_epoch
            g = _groups_of(pairs, keras=True)
            keras_epoch = None if g.get("val") else keras_epoch  # the line with val_ ends the block
        elif em or sm:
            m = em or sm
            unit = "epoch" if em else "step"
            x, total = float(m.group(1)), (float(m.group(2)) if m.group(2) else None)
            g = _groups_of(pairs, keras=False)
        else:
            continue
        if not g.get("val") and not g.get("train"):
            continue
        if fold is None and last_x is not None and x < last_x - 1e-9:
            auto += 1  # the epochs start again: the next fold
            cur = auto
        point(cur, x, g, total)
        last_x = x

    out = []
    for f in order:
        data = folds[f]
        pts = sorted(data["points"].values(), key=lambda p: p["x"])
        if not pts:
            continue
        if pts[0]["x"] == 0:  # counted from 0: shift, so x is the epochs done
            for p in pts:
                p["x"] += 1
        metric = next((k for k in first_val if any(k in (p.get("val") or {}) for p in pts)), None)
        meta = {"kind": "meta", "v": VERSION, "fold": f, "stage": "main", "seed": None, "unit": unit,
                "total": data["total"], "metric": {"name": metric, "greater_is_better": not _lower_is_better(metric)}
                if metric else None, "select": None, "series": {}, "source": "parsed"}
        points = sorted(pts + [p for p in data["live"] if p["x"] <= pts[-1]["x"]], key=lambda p: (p["x"], not p.get("live")))
        out.append({"meta": meta, "points": points, "events": [], "status": None, "reason": None, "path": None})
    return out


LIVE_WORDS = {"still_rising": "still rising", "plateau": "flat", "peaked_declined": "past its peak",
              "mixed": "mixed", "short": "too early to tell", "none": "no metric"}


def live_lines(traces: list[dict]) -> list[str]:
    """One line per fold of a running kernel's curves (:func:`from_log`): where it is, its best, its shape so far,
    its health, and the baseline's metric at the same point when the log carries it."""
    out = []
    for tr in traces:
        name, gib = primary(tr)
        unit, tot = tr["meta"].get("unit") or "epoch", tr["meta"].get("total")
        evals = [p for p in tr["points"] if not p.get("live")]
        head = f"fold {tr['meta'].get('fold')}"
        pts = series(tr, name) if name else []
        if not pts:
            loss = series(tr, "train/loss", live=True)
            out.append(f"{head}: no evaluation yet" + (f"; train loss {_g(loss[-1][1])}" if loss else ""))
            continue
        x, v = pts[-1]
        bx, bv = (max if gib else min)(pts, key=lambda q: q[1])
        d = diagnose([tr])
        where = f"{unit} {_g(x)}" + (f"/{_g(tot)}" if tot else "")
        line = (f"{head}: {name.split('/', 1)[1]} {_g(v)} at {where} (best {_g(bv)} at {_g(bx)}); "
                f"{LIVE_WORDS.get(d.get('shape'), d.get('shape'))}; health "
                + (", ".join(h.split()[0] for h in d["health"]) if d.get("health") else "ok"))
        ref = next((p["ref"] for p in reversed(evals) if "ref" in p), None)
        if ref is not None:
            line += f"; baseline {_g(ref)} at the same point ({'+' if (v - ref) * (1 if gib else -1) >= 0 else '-'}"
            line += f"{abs(v - ref):.4g})"
        out.append(line)
    return out


def read(path: str | Path) -> dict | None:
    """A trace file as ``{"meta", "points", "events", "status", "path"}``, its points in order with the replay rule
    applied (a point at an ``x`` the trace had passed replaces the points from there on: a resumed fold), live
    points included. A line that does not parse (a write cut short) is skipped. None when the file has no header."""
    p = Path(path)
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    meta, points, events = None, [], []
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("kind") == "meta":
            meta = meta or rec
        elif "event" in rec:
            events.append(rec)
        elif isinstance(rec.get("x"), (int, float)):
            if not rec.get("live"):  # a resumed fold re-evaluates from where its checkpoint was
                points = [q for q in points if q["x"] < rec["x"]]
                events = [e for e in events if e["event"] == "resumed" or not isinstance(e.get("x"), (int, float))
                          or e["x"] < rec["x"]]
            points.append(rec)
    if meta is None:
        return None
    ends = [e for e in events if e["event"] == "end"]
    return {"meta": meta, "points": points, "events": events, "status": ends[-1].get("status") if ends else None,
            "reason": ends[-1].get("reason") if ends else None, "path": str(p)}


def from_legacy(path: str | Path, metric: str | None = None) -> dict | None:
    """A ``curve_fold<k>.json`` (``kgkit.budget``: one score an epoch on the scored fold) as a trace: unit epoch,
    ``val/<metric>`` only, ``x`` = epochs done. Runs logged before traces existed keep a curve to compare with."""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pts = data.get("points") or []
    if not pts:
        return None
    name = metric or "score"
    m = LEGACY_RE.match(p.name)
    fold = data.get("fold") if data.get("fold") is not None else (int(m.group(1)) if m else 0)
    t, points = 0.0, []
    for pt in sorted(pts, key=lambda q: q["epoch"]):
        t += float(pt.get("seconds") or 0.0)
        rec = {"x": int(pt["epoch"]) + 1, "val": {name: pt["score"]}}
        if pt.get("seconds") is not None:
            rec["t"] = round(t, 3)
        points.append(rec)
    gib = bool(data.get("greater_is_better", True))
    meta = {"kind": "meta", "v": VERSION, "fold": int(fold), "stage": "main", "seed": None, "unit": "epoch",
            "total": data.get("epochs"), "metric": {"name": name, "greater_is_better": gib}, "select": None,
            "series": {}, "source": "legacy"}
    return {"meta": meta, "points": points, "events": [], "status": None, "reason": None, "path": str(p)}


def find(d: str | Path, metric: str | None = None) -> list[dict]:
    """Every trace of a run directory: ``curves/*.jsonl`` (or ``d`` itself holding them), else the legacy
    ``curve_fold<k>.json`` files converted, in fold order."""
    d = Path(d)
    out = []
    for base in (d / "curves", d):
        if base.is_dir():
            for p in sorted(base.glob("fold*.jsonl")):
                if NAME_RE.match(p.name):
                    tr = read(p)
                    if tr is not None:
                        out.append(tr)
            if out:
                break
    if not out and d.is_dir():
        for p in sorted(d.glob("curve_fold*.json")):
            tr = from_legacy(p, metric)
            if tr is not None:
                out.append(tr)
    return sorted(out, key=lambda tr: (str(tr["meta"].get("stage")), tr["meta"].get("seed") or 0,
                                       tr["meta"].get("fold") or 0))


def compact_points(points: list[dict], cap: int = MAX_POINTS, keep_x: set | None = None) -> list[dict]:
    """At most ``cap`` points: live points thinned first, then evaluations evenly over their index, always keeping
    the first, the last, the best of every series and any ``x`` in ``keep_x``."""
    if len(points) <= cap:
        return points
    evals = [p for p in points if not p.get("live")]
    live = [p for p in points if p.get("live")]
    room = max(0, cap - len(evals))
    if room < len(live):
        live = [live[round(i * (len(live) - 1) / max(1, room - 1))] for i in range(room)] if room > 1 else []
    if len(evals) > cap:
        must = {0, len(evals) - 1}
        keep_x = keep_x or set()
        for i, p in enumerate(evals):
            if p["x"] in keep_x:
                must.add(i)
        for g in SPLITS:
            for k in {k for p in evals for k in (p.get(g) or {})}:
                vals = [(p.get(g) or {}).get(k) for p in evals]
                idx = [i for i, v in enumerate(vals) if isinstance(v, (int, float))]
                if idx:
                    must |= {max(idx, key=lambda i: vals[i]), min(idx, key=lambda i: vals[i])}
        left = max(2, cap - len(must))
        step = (len(evals) - 1) / (left - 1)
        chosen = must | {round(i * step) for i in range(left)}
        evals = [evals[i] for i in sorted(chosen)]
        live = []
    return sorted(evals + live, key=lambda p: (p["x"], bool(p.get("live"))))


def write_trace(tr: dict, path: str | Path) -> Path:
    """Write a read trace back (compacted): the copy a ledger record keeps."""
    path = Path(path)
    kept = {e["x"] for e in tr["events"] if e.get("event") == "kept" and e.get("x") is not None}
    pts = compact_points(tr["points"], keep_x=kept)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in [tr["meta"], *pts, *tr["events"]]), encoding="utf-8")
    os.replace(tmp, path)
    return path


def save_run(traces: list[dict], dest: str | Path) -> list[Path]:
    """Copy a run's traces into ``dest`` (a record's ``artifacts/<id>/curves``), legacy ones converted."""
    out = []
    for tr in traces:
        m = tr["meta"]
        out.append(write_trace(tr, Path(dest) / trace_name(m.get("fold") or 0, m.get("stage"), m.get("seed"))))
    return out


def series(tr: dict, name: str, live: bool = False) -> list[tuple[float, float]]:
    """``(x, value)`` of one series (``val/auc``, ``train/loss``) of a trace, evaluations only unless ``live``."""
    group, _, key = name.partition("/")
    out = []
    for p in tr["points"]:
        if p.get("live") and not live:
            continue
        v = (p.get(group) or {}).get(key)
        if isinstance(v, (int, float)) and math.isfinite(v):
            out.append((float(p["x"]), float(v)))
    return out


def total_of(tr: dict) -> float:
    """The schedule length of a trace: its header's ``total``, else its last ``x``."""
    tot = tr["meta"].get("total")
    if isinstance(tot, (int, float)) and tot > 0:
        return float(tot)
    xs = [p["x"] for p in tr["points"]]
    return float(max(xs)) if xs else 1.0


def metric_of(tr: dict) -> tuple[str | None, bool]:
    m = tr["meta"].get("metric") or {}
    return m.get("name"), bool(m.get("greater_is_better", True))


def primary(tr: dict) -> tuple[str | None, bool]:
    """The series a trace is judged on, and whether higher is better: the metric on the scored fold, else on the
    selection slice, else the validation loss."""
    name, gib = metric_of(tr)
    if name:
        for g in ("val", "select", "eval"):
            if series(tr, f"{g}/{name}"):
                return f"{g}/{name}", gib
    if series(tr, "val/loss"):
        return "val/loss", False
    return None, True


# ============================================================================ diagnosis
def jitter(values: list[float], xs: list[float] | None = None) -> float:
    """The evaluation-to-evaluation noise of a curve (one point's standard deviation): the robust spread of each
    point's distance from the line through its two neighbours, which a smooth trend does not have, at any spacing
    of the points (GBDT checkpoints are log-spaced). With ``xs``, only the later 60% of the schedule counts, where
    the curve has slowed and its shape is judged. 0 for fewer than 4 points."""
    if xs is None:
        xs = list(range(len(values)))
    pts = list(zip(xs, values))
    late = [p for p in pts if p[0] >= 0.4 * pts[-1][0]] if pts else []
    if len(late) >= 5:
        pts = late
    if len(pts) < 4:
        return 0.0
    res, var = [], []
    for (x0, y0), (x1, y1), (x2, y2) in zip(pts, pts[1:], pts[2:]):
        if x2 == x0:
            continue
        w = (x1 - x0) / (x2 - x0)
        res.append(y1 - (y0 + w * (y2 - y0)))
        var.append(1 + w * w + (1 - w) ** 2)
    if len(res) < 2:
        return 0.0
    med = statistics.median(res)
    mad = statistics.median(abs(r - med) for r in res)
    return 1.4826 * mad / math.sqrt(statistics.fmean(var))


def _tol(values: list[float], xs: list[float] | None = None) -> float:
    rng = (max(values) - min(values)) if values else 0.0
    return max(Z * jitter(values, xs), 1e-9 * max(1.0, abs(values[-1]) if values else 1.0), 0.002 * rng)


def interp(pts: list[tuple[float, float]], at: float) -> float | None:
    """Linear interpolation of ``(frac, value)`` points at ``at``; None outside them (no extrapolation)."""
    if not pts:
        return None
    if at < pts[0][0] - 1e-9 or at > pts[-1][0] + 1e-9:
        return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if abs(at - x0) < 1e-9:
            return y0
        if abs(at - x1) < 1e-9:
            return y1
        if x0 < at < x1:
            return y0 + (y1 - y0) * (at - x0) / (x1 - x0)
    return pts[-1][1] if abs(at - pts[-1][0]) < 1e-9 else pts[0][1]


def _fracs(tr: dict, name: str) -> list[tuple[float, float]]:
    tot = total_of(tr)
    return [(x / tot, v) for x, v in series(tr, name)]


def _smooth(s: list[float]) -> list[float]:
    """A centred moving average of three points (two at the ends)."""
    return [statistics.fmean(s[max(0, i - 1):i + 2]) for i in range(len(s))]


Z = 3.0  # how many standard errors of the curve's own noise a change must exceed to count


def _one(tr: dict, name: str, gib: bool) -> dict:
    """The shape of one trace's primary series (values made higher-is-better). A change counts only when it
    exceeds ``Z`` standard errors of the curve's own noise (``jitter``), comparing means of several points, so the
    noise of a flat curve is never called a rise or a decline."""
    pts = _fracs(tr, name)
    kept = [e["x"] for e in tr["events"] if e.get("event") == "kept" and isinstance(e.get("x"), (int, float))]
    out: dict = {"fold": tr["meta"].get("fold"), "status": tr.get("status")}
    if kept and tr["meta"].get("select") in ("holdout", "best"):
        # an early-stopped model is the one at its kept point: the rounds after it are the stopping rule's patience
        cut = float(kept[-1]) / total_of(tr)
        pts = [p for p in pts if p[0] <= cut + 1e-9]
        out["cut_at_kept"] = round(cut, 3)
    out["n"] = len(pts)
    if len(pts) < 3:
        out["shape"] = "short"
        return out
    s = [v if gib else -v for _, v in pts]
    fr = [f for f, _ in pts]
    n = len(s)
    sig = jitter(s, fr)
    floor = 1e-9 * max(1.0, abs(s[-1])) + 0.002 * (max(s) - min(s))

    def gap(a: int, b: int) -> float:
        return Z * sig * math.sqrt(1 / a + 1 / b) + floor

    sm = _smooth(s)
    ipk = sm.index(max(sm))
    last_frac = fr[-1]
    k = max(2, min(4, n // 4))
    end_mean = statistics.fmean(s[-k:])
    tail = [i for i in range(n) if fr[i] >= 0.6 * last_frac - 1e-9]
    if len(tail) < 4:
        tail = list(range(max(0, n - 4), n))
    h = len(tail) // 2
    first, second = [s[i] for i in tail[:h]], [s[i] for i in tail[h:]]
    rise = statistics.fmean(second) - statistics.fmean(first)
    tol = 2 * sig + floor
    plateau = next(i for i, v in enumerate(sm) if v >= sm[ipk] - tol)
    tail_gain = sm[-1] - sm[tail[0]]
    out.update(peak_frac=round(fr[ipk], 3), peak=pts[ipk][1], end=pts[-1][1],
               end_vs_peak=(end_mean - sm[ipk]) * (1 if gib else -1), tail_gain=tail_gain if gib else -tail_gain,
               tail_from=round(fr[tail[0]], 3), plateau_from=round(fr[plateau], 3), tol=tol, jitter=sig,
               last_frac=round(last_frac, 3))
    if sm[ipk] - end_mean > gap(min(3, n), k) and fr[ipk] < 0.8 * last_frac and ipk < n - k:
        out["shape"] = "peaked_declined"
    elif rise > gap(len(first), len(second)) and ipk >= tail[0]:
        out["shape"] = "still_rising"
    else:
        out["shape"] = "plateau"
    if kept and tr["meta"].get("select") in ("last", None):
        kv = dict(series(tr, name)).get(float(kept[-1]))
        if kv is not None and sm[ipk] - (kv if gib else -kv) > Z * sig + floor:
            out["kept_below_peak"] = kv
    rng = max(s) - min(s)
    if n >= 6 and rng > 0 and 2 * jitter(s) > 0.5 * rng:
        out["unstable"] = True
    return out


def _health(tr: dict) -> list[str]:
    flags = []
    nan = sum(int((p.get("health") or {}).get("nan_steps") or 0) for p in tr["points"])
    raw_nan = any(v is None for p in tr["points"] for g in SPLITS for v in (p.get(g) or {}).values())
    if nan or raw_nan:
        flags.append("nan")
    loss = [v for _, v in series(tr, "train/loss", live=True)]
    if len(loss) >= 3:
        lo = min(loss)
        if loss[-1] > 1.5 * lo + 1e-12 and loss[-1] > loss[0] and loss[-1] >= loss[-2]:
            flags.append("diverged")
        elif loss[0] != 0 and abs(loss[0] - loss[-1]) / abs(loss[0]) < 0.01:
            flags.append("dead")
        for i in range(1, len(loss) - 1):
            around = statistics.median([loss[i - 1], loss[i + 1]])
            if around > 0 and loss[i] > 3 * around:
                flags.append("spike")
                break
    return flags


def _gap(tr: dict) -> str | None:
    """``overfit`` (train loss falls while val loss rises over the last evaluations), ``none``, or None without both
    losses."""
    tr_l = dict(series(tr, "train/loss"))
    va_l = series(tr, "val/loss")
    both = [(x, tr_l[x], v) for x, v in va_l if x in tr_l]
    if len(both) < 3:
        return None
    vals = [v for _, _, v in both]
    tol = _tol([-v for v in vals], [x for x, _, _ in both])
    best = min(vals)
    ib = vals.index(best)
    rose = vals[-1] - best > tol and ib < len(vals) - 2
    fell = both[-1][1] < both[ib][1]
    return "overfit" if rose and fell else "none"


def _select_check(tr: dict, name: str, gib: bool) -> dict | None:
    """Whether the point a held-out slice chose (the kept checkpoint, else the slice's own peak) lands on the scored
    fold's peak: what the choice cost on the fold, and whether that is within the curve's noise. The stopping
    criterion may differ from the metric (LightGBM stops on its own loss), which this shows too."""
    if tr["meta"].get("select") != "holdout" or not name.startswith("val/"):
        return None
    val = _fracs(tr, name)
    if len(val) < 3:
        return None
    kept = [e["x"] for e in tr["events"] if e.get("event") == "kept" and isinstance(e.get("x"), (int, float))]
    if kept:
        pick = float(kept[-1]) / total_of(tr)
    else:
        sel = _fracs(tr, f"select/{name.split('/', 1)[1]}")
        if len(sel) < 3:
            return None
        pick = (max if gib else min)(sel, key=lambda p: p[1])[0]
    peak = (max if gib else min)(val, key=lambda p: p[1])[0]
    at_pick = interp(val, pick)
    best = max(v for _, v in val) if gib else min(v for _, v in val)
    cost = abs(best - at_pick) if at_pick is not None else None
    tol = _tol([v if gib else -v for _, v in val], [f for f, _ in val])
    return {"select_peak": round(pick, 3), "val_peak": round(peak, 3), "cost": cost,
            "tracks": cost is not None and cost <= tol}


def _vote(items: list[str]) -> tuple[str, str]:
    if not items:
        return "none", "0/0"
    top = max(set(items), key=lambda s: (items.count(s), s))
    k = items.count(top)
    return (top if k * 2 > len(items) else "mixed"), f"{k}/{len(items)}"


def compare(run: list[dict], parent: list[dict]) -> dict | None:
    """The run against its parent at the same fractions of their schedules, fold by fold (matched by fold, the
    primary metric of the run): the median gain at each of ``GRID`` (positive = better), from where it leads for
    good, and at what fraction it reaches the parent's final score."""
    if not run or not parent:
        return None
    name, gib = primary(run[0])
    if not name:
        return None
    pmap = {tr["meta"].get("fold"): tr for tr in parent}
    pairs = []
    for tr in run:
        ptr = pmap.get(tr["meta"].get("fold"))
        if ptr is None:
            continue
        a, b = _fracs(tr, name), _fracs(ptr, name)
        if len(a) >= 2 and len(b) >= 2:
            pairs.append((a, b))
    if not pairs:
        return None
    sign = 1 if gib else -1
    gains, wins = [], []
    for g in GRID:
        ds = []
        for a, b in pairs:
            va, vb = interp(a, g), interp(b, g)
            if va is not None and vb is not None:
                ds.append(sign * (va - vb))
        gains.append(statistics.median(ds) if ds else None)
        wins.append(f"{sum(d > 0 for d in ds)}/{len(ds)}" if ds else None)
    lead = None
    known = [i for i, d in enumerate(gains) if d is not None]
    for i in range(known[-1] if known else -1, -1, -1):
        d, w = gains[i], wins[i]
        if d is None or d <= 0 or int(w.split("/")[0]) * 2 <= int(w.split("/")[1]):
            break
        lead = GRID[i]
    reach = []
    for a, b in pairs:
        final = b[-1][1]
        hit = next((f for f, v in a if sign * (v - final) >= 0), None)
        if hit is not None:
            reach.append(hit)
    out = {"folds": len(pairs), "gain": gains, "wins": wins, "leads_from": lead,
           "reaches_parent_final_at": round(statistics.median(reach), 3) if len(reach) * 2 > len(pairs) else None,
           "end_gain": next((d for d in reversed(gains) if d is not None), None)}
    # the same question in compute: the run's time over the parent's, and when (in the parent's time) it reaches the
    # parent's final score: a change that wins only by training longer shows a ratio above 1
    ratios, treach = [], []
    for tr in run:
        ptr = pmap.get(tr["meta"].get("fold"))
        if ptr is None:
            continue
        ta, tb = _timed(tr, name), _timed(ptr, name)
        if not ta or not tb or tb[-1][0] < 1.0:  # under a second is not compute worth comparing
            continue
        ratios.append(ta[-1][0] / tb[-1][0])
        hit = next((t for t, v in ta if sign * (v - tb[-1][1]) >= 0), None)
        if hit is not None:
            treach.append(hit / tb[-1][0])
    if ratios and len(ratios) * 2 > len(pairs):
        out["time_ratio"] = round(statistics.median(ratios), 3)
        if len(treach) * 2 > len(ratios):
            out["reaches_parent_final_time"] = round(statistics.median(treach), 3)
    return out


def _timed(tr: dict, name: str) -> list[tuple[float, float]]:
    """``(seconds, value)`` of a series at the points that carry a time."""
    group, _, key = name.partition("/")
    out = []
    for p in tr["points"]:
        v = (p.get(group) or {}).get(key)
        t = p.get("t")
        if (not p.get("live") and isinstance(v, (int, float)) and math.isfinite(v) and isinstance(t, (int, float))
                and math.isfinite(t)):
            out.append((float(t), float(v)))
    return out


def seed_spread(traces: list[dict], name: str) -> dict | None:
    """The seed noise the curves themselves measure: on folds trained with several seeds, the standard deviation
    of their final values (median over those folds). A change between two runs smaller than about twice it is
    noise, whatever the curves look like."""
    by_fold: dict = {}
    for tr in traces:
        pts = series(tr, name)
        if pts and tr["meta"].get("seed") is not None:
            by_fold.setdefault(tr["meta"].get("fold"), []).append(pts[-1][1])
    sds = [statistics.stdev(v) for v in by_fold.values() if len(v) >= 2]
    if not sds:
        return None
    return {"sd": statistics.median(sds), "folds": len(sds), "seeds": max(len(v) for v in by_fold.values())}


HINTS = {
    "nan": "fix the instability (LR, warmup, grad clip, mixed precision) before comparing anything",
    "diverged": "fix the instability (LR, warmup, grad clip, mixed precision) before comparing anything",
    "dead": "the training loss does not move: check the labels, the loss, the LR and frozen layers",
    "fold_disagree": "the folds disagree on the shape: look at the split and the data before tuning",
    "still_rising": "a longer schedule is the cheapest next test (one change)",
    "peaked_declined": "it overfits after the peak: stronger regularization or augmentation, a lower LR, or a "
                       "schedule fixed from these curves (select holdout)",
    "plateau": "no gain after {pf:.0%} of the schedule: a shorter schedule saves compute; the next gain is elsewhere",
    "plateau_stopped": "flat well before the stopping rule ended it: more rounds or epochs will not help; the next gain "
                       "is elsewhere (features, capacity, a lower learning rate)",
    "select_mismatch": "the point the held-out slice chose misses the scored folds' peak: a larger or differently "
                       "drawn slice, or stopping on the competition metric",
}

SHAPE_WORDS = {"still_rising": "still rising at the end", "plateau": "plateau", "peaked_declined":
               "peaked, then declined", "mixed": "mixed across folds", "short": "too few evaluations",
               "none": "no curve"}


def diagnose(traces: list[dict], parent: list[dict] | None = None) -> dict:
    """The diagnosis of a run's traces (main stage; one per fold, seeds pooled as folds), against ``parent``'s when
    given: a JSON-able summary, the record's ``curves`` field without its path."""
    main = [tr for tr in traces if tr["meta"].get("stage") in ("main", None)] or traces
    if not main:
        return {"shape": "none", "line": "curves: none"}
    name, gib = primary(main[0])
    first = main[0]["meta"]
    out: dict = {"unit": first.get("unit"), "total": first.get("total"), "series": name,
                 "metric": metric_of(main[0])[0], "select": first.get("select"), "folds": len(main),
                 "source": first.get("source"), "stages": sorted({str(tr["meta"].get("stage")) for tr in traces})}
    statuses = [tr.get("status") or "unknown" for tr in main]
    out["status"] = {s: statuses.count(s) for s in sorted(set(statuses))}
    health: dict[str, int] = {}
    for tr in main:
        for f in _health(tr):
            health[f] = health.get(f, 0) + 1
    out["health"] = [f"{k} {v}/{len(main)}" for k, v in sorted(health.items())]
    if not name:
        out.update(shape="none", agree="0/0", gap=None)
        out["hint"] = hint(out)
        out["line"] = summary_line(out)
        return out
    per = [_one(tr, name, gib) for tr in main]
    shape, agree = _vote([p["shape"] for p in per])
    out.update(shape=shape, agree=agree)
    judged = [p for p in per if p["shape"] != "short"]
    if judged:
        out["peak_frac"] = round(statistics.median(p["peak_frac"] for p in judged), 3)
        out["plateau_from"] = round(statistics.median(p["plateau_from"] for p in judged), 3)
        out["end_vs_peak"] = statistics.median(p["end_vs_peak"] for p in judged)
        out["tail_gain"] = statistics.median(p["tail_gain"] for p in judged)
        out["tail_from"] = round(statistics.median(p["tail_from"] for p in judged), 3)
        out["jitter"] = statistics.median(p["jitter"] for p in judged)
        out["tol"] = statistics.median(p["tol"] for p in judged)
        pf = [p["peak_frac"] for p in judged]
        # where a flat curve peaks is noise: only peaked curves that peak far apart disagree
        out["fold_disagree"] = shape == "mixed" or (shape == "peaked_declined" and len(pf) >= 3
                                                    and max(pf) - min(pf) > 0.5)
        cuts = [p["cut_at_kept"] for p in per if "cut_at_kept" in p]
        if cuts:
            out["kept_frac"] = round(statistics.median(cuts), 3)
        kb = [p for p in judged if "kept_below_peak" in p]
        if kb:
            out["kept_below_peak"] = f"{len(kb)}/{len(judged)}"
        if sum(bool(p.get("unstable")) for p in judged) * 2 > len(judged):
            out["unstable"] = True
    if out.get("unstable"):
        health["unstable"] = health.get("unstable", 0) + 1
        out["health"] = [f"{k} {v}/{len(main)}" for k, v in sorted(health.items())]
    gaps = [g for g in (_gap(tr) for tr in main) if g]
    out["gap"] = _vote(gaps)[0] if gaps else None
    if gaps:
        out["gap_agree"] = _vote(gaps)[1]
    sel = [c for c in (_select_check(tr, name, gib) for tr in main) if c]
    if sel:
        out["select_tracks_val"] = sum(c["tracks"] for c in sel) * 2 > len(sel)
        out["select_peak"] = round(statistics.median(c["select_peak"] for c in sel), 3)
        out["val_peak"] = round(statistics.median(c["val_peak"] for c in sel), 3)
        costs = [c["cost"] for c in sel if c["cost"] is not None]
        if costs:
            out["select_cost"] = statistics.median(costs)
    seeds = seed_spread(main, name)
    if seeds:
        out["seed_sd"] = seeds["sd"]
        out["seeds"] = seeds["seeds"]
    if parent:
        vs = compare(main, [tr for tr in parent if tr["meta"].get("stage") in ("main", None)] or parent)
        if vs:
            out["vs_parent"] = vs
    out["hint_key"] = hint_key(out)
    out["hint"] = hint(out)
    out["line"] = summary_line(out)
    return out


def hint_key(d: dict) -> str | None:
    """Which of ``HINTS`` a diagnosis gets, most urgent first."""
    flags = {h.split()[0] for h in d.get("health") or []}
    for f in ("nan", "diverged", "dead"):
        if f in flags:
            return f
    if d.get("fold_disagree"):
        return "fold_disagree"
    if d.get("select_tracks_val") is False:
        return "select_mismatch"
    shape = d.get("shape")
    if shape == "plateau":
        return "plateau_stopped" if d.get("kept_frac") is not None else "plateau"
    return shape if shape in HINTS else None


def hint(d: dict) -> str | None:
    """The one suggestion of a diagnosis, most urgent first: evidence for Claude's choice, never an order."""
    k = hint_key(d)
    if k is None:
        return None
    return HINTS[k].format(pf=d.get("plateau_from") or 0) if k == "plateau" else HINTS[k]


# the backlog idea a diagnosis suggests: (idea, first experiment, expected gain 1-5, probability). None where the
# finding is a bug to fix now (nan, diverged, dead) or says the next gain is elsewhere (plateau_stopped)
IDEAS = {
    "still_rising": ("longer schedule for {id}", "the same run with 1.5x the epochs/rounds (the schedule's decay "
                     "stretched with it), nothing else changed", 2, 0.5),
    "peaked_declined": ("regularize {id} past its peak", "one of: stronger augmentation or regularization, a lower "
                        "LR, or the schedule cut to about {peak:.0%} (select holdout), one change", 2, 0.4),
    "plateau": ("shorter schedule for {id} (compute)", "the same run cut to about {pf:.0%} of its schedule: the score "
                "should hold, and every later run gets cheaper", 1, 0.6),
    "select_mismatch": ("fix how {id} chooses its stopping point", "a larger or differently drawn stopping slice, or "
                        "stopping on the competition metric", 1, 0.4),
    "fold_disagree": ("check the folds of {id}", "per-fold curves next to the split's groups and sizes (`kgkit curves "
                      "{id} --fold K`) before any tuning", 1, 0.3),
}


# the same for a gradient-boosting run, whose schedule is its round cap and learning rate
IDEAS_ROUNDS = {
    "still_rising": ("more boosting rounds for {id}", "the same run with the round cap (n_estimators) raised 1.5x, or "
                     "a 1.5x learning rate at the same cap; early stopping on the inner slice still decides", 2, 0.5),
    "plateau": ("fewer rounds or a higher learning rate for {id} (compute)", "the same run with the round cap cut to "
                "about {pf:.0%} of it: the score should hold, and every later run gets cheaper", 1, 0.6),
}


def idea(d: dict, exp_id: str) -> dict | None:
    """The backlog idea a diagnosis suggests, as `kgkit backlog add` fields; None when it suggests none."""
    k = hint_key(d)
    table = {**IDEAS, **IDEAS_ROUNDS} if d.get("unit") == "round" else IDEAS
    if k not in table:
        return None
    text, first, gain, prob = table[k]
    fill = {"id": exp_id, "peak": d.get("peak_frac") or 0, "pf": d.get("plateau_from") or 0}
    return {"idea": text.format(**fill), "first_experiment": first.format(**fill), "gain": gain, "prob": prob,
            "evidence": f"curves {exp_id}: {summary_line(d)[len('curves: '):]}", "source": f"curves:{exp_id}"}


def idea_command(d: dict, exp_id: str) -> str | None:
    """The `kgkit backlog add` line of :func:`idea` (Claude runs it when it agrees), or None."""
    i = idea(d, exp_id)
    if i is None:
        return None
    q = lambda v: '"' + str(v).replace('"', "'") + '"'  # noqa: E731
    return (f"kgkit backlog add {q(i['idea'])} --gain {i['gain']} --prob {i['prob']} --evidence {q(i['evidence'])} "
            f"--first-experiment {q(i['first_experiment'])} --source {q(i['source'])}")


def brief_line(rec: dict, label: str = "Baseline") -> str | None:
    """L0 for `kgkit status` and the session brief: what the record's curves say and their hint."""
    c = rec.get("curves")
    if not isinstance(c, dict) or not c.get("line"):
        return None
    line = f"{label} {rec.get('id')} {c['line']}"
    if c.get("hint"):
        line += f"; hint: {c['hint']}"
    return line + f" (`kgkit curves {rec.get('id')}`)"


def summary_line(d: dict) -> str:
    """L0: ``curves: still rising at the end (5/5 folds), gap none, health ok``."""
    shape = d.get("shape", "none")
    if shape == "none":
        return "curves: none recorded"
    words = SHAPE_WORDS.get(shape, shape)
    parts = [f"curves: {words} ({d.get('agree', '?')} folds)"]
    if d.get("gap"):
        parts.append(f"gap {d['gap']}")
    parts.append("health " + (", ".join(d["health"]) if d.get("health") else "ok"))
    return ", ".join(parts)


# ============================================================================ digest (L1) and raw points (L2)
def _decimals(tol: float | None) -> int:
    if not tol or tol <= 0 or not math.isfinite(tol):
        return 4
    return int(min(6, max(2, math.ceil(-math.log10(tol)) + 1)))


def _fmt(v: float | None, dec: int) -> str:
    return "-" if v is None else f"{v:.{dec}f}"


def _signed(v: float | None, dec: int) -> str:
    return "-" if v is None else f"{v:+.{dec}f}"


def _g(v: float | None) -> str:
    if v is None:
        return "-"
    return f"{v:.1e}" if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5) else f"{v:.4g}"


def _grid(traces: list[dict], name: str) -> list[list[float]]:
    """For each fraction of ``GRID``: the folds' values of ``name`` there (interpolated)."""
    cols = []
    for g in GRID:
        vals = []
        for tr in traces:
            v = interp(_fracs(tr, name), g)
            if v is not None:
                vals.append(v)
        cols.append(vals)
    return cols


def digest(traces: list[dict], diag: dict | None = None, parent: list[dict] | None = None, title: str = "",
           parent_id: str | None = None) -> str:
    """L1: the diagnosis, then one table by fraction of the schedule (the folds as median [min..max]); about 40 lines
    whatever the length of the run. ASCII only."""
    main = [tr for tr in traces if tr["meta"].get("stage") in ("main", None)] or traces
    d = diag if diag is not None else diagnose(traces, parent)
    if not main or d.get("shape") == "none" and not d.get("series"):
        return f"curves {title}: none recorded\n"
    name, gib = d.get("series"), True
    if name:
        gib = primary(main[0])[1]
    dec = _decimals(d.get("tol"))
    status = ", ".join(f"{v} {k}" for k, v in (d.get("status") or {}).items())
    head = (f"curves {title} | {d.get('unit')} x{_g(d.get('total'))} | {d.get('folds')} folds ({status}) | "
            f"select={d.get('select') or '?'}" + (f" | parent {parent_id}" if parent_id else ""))
    if d.get("source") == "legacy":
        head += " | from curve_fold files (scored-fold metric only)"
    elif d.get("source") == "parsed":
        head += " | parsed from a log (train loss may be the last batch; the rows that chose the epoch are unknown)"
    lines = [head]
    shape = d.get("shape")
    sw = SHAPE_WORDS.get(shape, shape)
    if shape not in ("none", "short", "mixed"):
        extra = {"still_rising": f"{d.get('tail_gain', 0):+.{dec}f} from {d.get('tail_from', 0):.0%} to the end",
                 "plateau": f"no gain beyond noise after {d.get('plateau_from', 0):.0%}",
                 "peaked_declined": f"peak at {d.get('peak_frac', 0):.0%}, end {d.get('end_vs_peak', 0):+.{dec}f} "
                                    f"from it"}.get(shape, "")
        sw += f": {d.get('agree')} folds; {extra} ({name}, jitter {_fmt(d.get('jitter'), dec + 1)})"
    else:
        sw += f" ({d.get('agree')} folds)"
    lines.append(f"shape   {sw}")
    if d.get("gap"):
        gap = {"overfit": "overfit: train loss falls while val loss rises", "none": "none: val loss does not rise "
               "while train loss falls (a level gap between them is normal)"}.get(d["gap"], d["gap"])
        lines.append(f"gap     {gap} ({d.get('gap_agree')} folds)")
    lines.append("health  " + (", ".join(d["health"]) if d.get("health") else "ok"))
    if "select_tracks_val" in d:
        cost = d.get("select_cost")
        lines.append(f"select  the held-out slice chose {d.get('select_peak', 0):.0%} of the run, the scored folds peak "
                     f"at {d.get('val_peak', 0):.0%}: " + ("within noise" if d["select_tracks_val"] else
                     "it misses") + (f" (cost {cost:.{dec}f})" if cost is not None else ""))
    if d.get("kept_frac") is not None and d["kept_frac"] < 0.999:
        lines.append(f"kept    at {d['kept_frac']:.0%} of the run (median over folds, chosen by select="
                     f"{d.get('select')}); the shape is judged up to it")
    if d.get("kept_below_peak"):
        lines.append(f"kept    the kept checkpoint is below the run's own peak on {d['kept_below_peak']} folds")
    vs = d.get("vs_parent")
    if vs:
        if vs.get("leads_from") is not None:
            lead = ("ahead of it at every fraction of the schedule" if vs["leads_from"] <= GRID[0] else
                    f"ahead of it for good from {vs['leads_from']:.0%} of the schedule on")
        else:
            lead = "never ahead of it for good"
        reach = vs.get("reaches_parent_final_at")
        rtxt = ("" if reach is None else "; above the parent's final score from its first evaluation" if reach < 0.01
                else f"; reaches the parent's final score at {reach:.0%}")
        noise = d.get("seed_sd")
        within = ""
        if noise and vs.get("end_gain") is not None and abs(vs["end_gain"]) <= 2 * noise:
            within = f": within the seed noise (2 x sd {_fmt(noise, dec + 1)})"
        lines.append(f"parent  {lead} ({vs['folds']} folds paired){rtxt}; end {_signed(vs.get('end_gain'), dec)} "
                     f"(positive = better){within}")
        if vs.get("time_ratio") is not None:
            tr_txt = f"compute {vs['time_ratio']:.2f}x the parent's time"
            if vs.get("reaches_parent_final_time") is not None and (reach is None or reach >= 0.01):
                tr_txt += (f"; reaches the parent's final score after {vs['reaches_parent_final_time']:.0%} of the "
                           "parent's time")
            lines.append(f"time    {tr_txt}")
    if d.get("seed_sd") is not None:
        lines.append(f"seeds   {d.get('seeds')} seeds per fold: their final {name} differ by sd "
                     f"{_fmt(d['seed_sd'], dec + 1)}, the noise any change must beat")
    if d.get("source") == "legacy" or d.get("select") == "best":
        lines.append("note    a peak read off the scored folds is optimistic: use it to fix the next run's schedule, "
                     "never to pick this run's model")
    if d.get("hint"):
        lines.append(f"hint    {d['hint']}")
    if name:
        metric = name.split("/", 1)[1]
        cols = [(f"{name.split('/')[0]}_{metric}", name, "range")]
        if vs:
            cols.append(("d_parent", None, "parent"))
        for s, kind in ((f"select/{metric}", "med"), ("train/loss", "g"), ("val/loss", "g"), ("opt/lr", "g")):
            if s != name and any(series(tr, s) for tr in main):
                cols.append((s.replace("/", "_"), s, kind))
        grids = {s: _grid(main, s) for _, s, _ in cols if s}
        header = ["frac"] + [c[0] + (" med [min..max]" if c[2] == "range" and len(main) > 1 else "") for c in cols]
        rows = []
        for i, g in enumerate(GRID):
            row = [f"{g:.1f}"]
            for label, s, kind in cols:
                if kind == "parent":
                    gv = vs["gain"][i]
                    row.append("-" if gv is None else f"{gv:+.{dec}f}")
                    continue
                vals = grids[s][i]
                if not vals:
                    row.append("-")
                elif kind == "range":
                    med = statistics.median(vals)
                    row.append(_fmt(med, dec) + (f" [{_fmt(min(vals), dec)}..{_fmt(max(vals), dec)}]"
                                                 if len(vals) > 1 else ""))
                elif kind == "med":
                    row.append(_fmt(statistics.median(vals), dec))
                else:
                    row.append(_g(statistics.median(vals)))
            rows.append(row)
        if "peak_frac" in d:
            pk = [p for p in (_one(tr, name, gib) for tr in main) if "peak" in p]
            peak_txt = (f"{_fmt(statistics.median(p['peak'] for p in pk), dec)} @{d['peak_frac']:.1f}"
                        if pk else "-")
            prow = ["peak", peak_txt]
            if parent:
                ppk = [p for p in (_one(tr, name, gib) for tr in parent) if "peak" in p]
                if ppk:
                    prow.append(f"parent {_fmt(statistics.median(p['peak'] for p in ppk), dec)} "
                                f"@{statistics.median(p['peak_frac'] for p in ppk):.1f}")
            rows.append(prow)
        widths = [max(len(r[i]) if i < len(r) else 0 for r in [header, *rows]) for i in range(len(header))]
        lines.append("")
        for r in [header, *rows]:
            lines.append("  ".join(c.ljust(widths[i]) for i, c in enumerate(r)).rstrip())
    others = [s for s in d.get("stages") or [] if s != "main"]
    if others:
        lines.append(f"stages  also {', '.join(others)}: `kgkit curves <id> --stage <name>`")
    if d.get("plot"):
        lines.append(f"plot    {d['plot']}")
    return "\n".join(lines) + "\n"


def raw(traces: list[dict], fold: int | None = None, name: str | None = None, stage: str | None = None) -> str:
    """L2: the raw points of one fold (and series), as a small table."""
    sel = [tr for tr in traces if (fold is None or tr["meta"].get("fold") == fold)
           and (stage is None or str(tr["meta"].get("stage")) == stage)]
    out = []
    for tr in sel:
        m = tr["meta"]
        names = [name] if name else sorted({f"{g}/{k}" for p in tr["points"] if not p.get("live")
                                            for g in GROUPS for k in (p.get(g) or {})})
        out.append(f"fold {m.get('fold')} stage {m.get('stage')} ({m.get('unit')}, total {_g(m.get('total'))}, "
                   f"status {tr.get('status') or '?'})")
        out.append("x\tt\t" + "\t".join(names))
        for p in tr["points"]:
            if p.get("live"):
                continue
            vals = []
            for s in names:
                g, _, k = s.partition("/")
                vals.append(_g((p.get(g) or {}).get(k)))
            out.append(f"{_g(p['x'])}\t{_g(p.get('t'))}\t" + "\t".join(vals))
    return "\n".join(out) + ("\n" if out else "no trace matches\n")
