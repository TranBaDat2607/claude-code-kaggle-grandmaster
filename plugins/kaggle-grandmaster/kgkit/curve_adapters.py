"""Training curves from the training loops of HF Transformers, PyTorch Lightning and Keras: one callback each, so a
pipeline built on one of them writes `kgkit.curves` traces (and the live ``[kgcurve]`` lines) without a loop of its own.

    from kgkit.curve_adapters import hf_callback, lightning_callback, keras_callback

    trainer = Trainer(..., callbacks=[hf_callback(out_dir, fold=k, metric="auc")])          # transformers
    trainer = L.Trainer(..., callbacks=[lightning_callback(out_dir, fold=k, metric="auc")])  # lightning
    model.fit(..., callbacks=[keras_callback(out_dir, fold=k, metric="auc")])                # keras

Then ``Ledger().log(..., curves=out_dir)`` keeps them with the record. Each framework is imported inside its function,
so this module imports with none of them installed. The logic lives in plain classes (``HFCurves``, ``LightningCurves``,
``KerasCurves``) that the callbacks call, testable without the frameworks.

Naming: a framework's validation metrics (``eval_auc``, ``val_auc``, ``val/auc``) become the trace's ``val`` group
(``auc``); its training values the ``train`` group. ``metric`` names the competition metric, without the prefix.
"""

from __future__ import annotations

import math
from pathlib import Path

from . import curves as C

_SKIP = {"epoch", "step", "runtime", "samples_per_second", "steps_per_second", "total_flos", "grad_norm",
         "num_input_tokens_seen", "v_num"}


def _num(v) -> float | None:
    try:
        f = float(v.item() if hasattr(v, "item") else v)
    except (TypeError, ValueError, RuntimeError):
        return None
    return f if math.isfinite(f) or math.isnan(f) else None


def _split(values: dict, prefixes: tuple[str, ...]) -> tuple[dict, dict]:
    """(train, val) of a framework's flat metrics: a key with one of ``prefixes`` is a validation value."""
    train, val = {}, {}
    for k, v in (values or {}).items():
        f = _num(v)
        if f is None:
            continue
        k = str(k)
        for p in prefixes:
            if k.startswith(p):
                name = k[len(p):]
                if name not in _SKIP and not name.endswith(("runtime", "per_second")):
                    val[name] = f
                break
        else:
            name = k[len("train_"):] if k.startswith(("train_", "train/")) else k
            if name not in _SKIP and not name.endswith(("runtime", "per_second")) and name not in ("lr", "learning_rate"):
                train[name] = f
    return train, val


def _finite(d: dict) -> dict:
    return {k: v for k, v in d.items() if math.isfinite(v)}


class HFCurves:
    """What `hf_callback` does with Trainer's events (``args``: TrainingArguments, ``state``: TrainerState)."""

    def __init__(self, out_dir, fold: int = 0, metric: str | None = None, greater_is_better: bool | None = None,
                 select: str | None = None, seed: int | None = None, stage: str | None = None):
        self.out_dir, self.fold, self.metric, self.gib = Path(out_dir), fold, metric, greater_is_better
        self.select, self.seed, self.stage = select, seed, stage
        self.tr: C.Trace | None = None
        self.lr: float | None = None
        self.by_step = False

    def begin(self, args, state) -> None:
        metric = self.metric or (str(args.metric_for_best_model).removeprefix("eval_")
                                 if getattr(args, "metric_for_best_model", None) else None)
        gib = self.gib if self.gib is not None else bool(getattr(args, "greater_is_better", None) is not False
                                                         and not (metric or "").endswith("loss"))
        self.by_step = (getattr(args, "max_steps", -1) or -1) > 0
        total = args.max_steps if self.by_step else float(getattr(args, "num_train_epochs", 0) or 0) or None
        # the model kept: the best checkpoint on the eval set (optimistic when that set is the scored fold), or the last
        select = self.select or ("best" if getattr(args, "load_best_model_at_end", False) else "last")
        self.tr = C.Trace(self.out_dir, fold=self.fold, unit="step" if self.by_step else "epoch", total=total,
                          metric=metric, greater_is_better=gib, select=select, seed=self.seed, stage=self.stage,
                          is_main=bool(getattr(state, "is_world_process_zero", True)), resume=False)
        self.metric = metric

    def log(self, state, logs: dict) -> None:
        if self.tr is None or not logs:
            return
        x = float(state.global_step if self.by_step else (logs.get("epoch") or state.epoch or 0))
        if any(str(k).startswith("eval_") for k in logs):
            _, val = _split(logs, ("eval_",))
            self.tr.eval(x, step=int(state.global_step), val=_finite(val),
                         health={"nan_steps": 1} if any(math.isnan(v) for v in val.values()) else None,
                         opt={"lr": self.lr} if self.lr is not None else None)
            return
        lr = _num(logs.get("learning_rate"))
        if lr is not None:
            self.lr = lr
        loss = _num(logs.get("loss"))
        if loss is not None and "train_runtime" not in logs:
            self.tr.train(step=int(state.global_step), loss=loss)

    def end(self, state) -> None:
        if self.tr is None:
            return
        best = getattr(state, "best_model_checkpoint", None)
        if best and self.select != "last":
            step = str(best).rstrip("/").rsplit("-", 1)[-1]
            if step.isdigit():
                hist = [h for h in getattr(state, "log_history", []) if h.get("step") == int(step) and "epoch" in h]
                x = int(step) if self.by_step else (hist[-1]["epoch"] if hist else None)
                if x is not None:
                    self.tr.event("kept", x=float(x))
        self.tr.end("done")


def hf_callback(out_dir, fold: int = 0, metric: str | None = None, greater_is_better: bool | None = None,
                select: str | None = None, seed: int | None = None, stage: str | None = None):
    """A `transformers.TrainerCallback` that writes the fold's trace: each logged training loss (Trainer's
    ``logging_steps``), each evaluation's ``eval_*`` metrics, the learning rate, the best checkpoint when
    ``load_best_model_at_end``. ``metric``: default ``metric_for_best_model``."""
    from transformers import TrainerCallback

    logic = HFCurves(out_dir, fold, metric, greater_is_better, select, seed, stage)

    class KgCurves(TrainerCallback):
        curves = logic

        def on_train_begin(self, args, state, control, **kw):
            logic.begin(args, state)

        def on_log(self, args, state, control, logs=None, **kw):
            logic.log(state, logs or {})

        def on_train_end(self, args, state, control, **kw):
            logic.end(state)

    return KgCurves()


class LightningCurves:
    """What `lightning_callback` does with Lightning's hooks (``trainer``: the Trainer)."""

    def __init__(self, out_dir, fold: int = 0, metric: str | None = None, greater_is_better: bool = True,
                 select: str = "last", seed: int | None = None, stage: str | None = None):
        self.out_dir, self.fold, self.metric, self.gib = Path(out_dir), fold, metric, greater_is_better
        self.select, self.seed, self.stage = select, seed, stage
        self.tr: C.Trace | None = None

    def begin(self, trainer) -> None:
        epochs = getattr(trainer, "max_epochs", None)
        total = epochs if isinstance(epochs, int) and epochs > 0 else None
        self.tr = C.Trace(self.out_dir, fold=self.fold, unit="epoch", total=total, metric=self.metric,
                          greater_is_better=self.gib, select=self.select, seed=self.seed, stage=self.stage,
                          is_main=bool(getattr(trainer, "is_global_zero", True)), resume=False)

    def batch(self, outputs) -> None:
        if self.tr is None:
            return
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        f = _num(loss) if loss is not None else None
        if f is not None:
            self.tr.train(loss=loss.detach() if hasattr(loss, "detach") else f)

    def validation_end(self, trainer) -> None:
        if self.tr is None or getattr(trainer, "sanity_checking", False):
            return
        metrics = dict(getattr(trainer, "callback_metrics", {}) or {})
        train, val = _split(metrics, ("val_", "val/", "valid_", "valid/"))
        n = getattr(trainer, "num_training_batches", None)
        done = getattr(trainer, "fit_loop", None)
        x = float(trainer.current_epoch + 1)
        try:  # an evaluation inside an epoch (val_check_interval): its fraction of the epoch
            b = done.epoch_loop.batch_progress.current.completed
            if isinstance(n, int) and n > 0 and 0 < b < n:
                x = trainer.current_epoch + b / n
        except AttributeError:
            pass
        lr = None
        try:
            lr = float(trainer.optimizers[0].param_groups[0]["lr"])
        except (AttributeError, IndexError, KeyError, TypeError):
            pass
        train.pop("loss", None)  # the epoch's training loss comes from the batches, averaged by the trace
        self.tr.eval(x, step=int(getattr(trainer, "global_step", 0) or 0) or None, val=_finite(val),
                     opt={"lr": lr} if lr is not None else None)

    def end(self) -> None:
        if self.tr is not None:
            self.tr.end("done")


def lightning_callback(out_dir, fold: int = 0, metric: str | None = None, greater_is_better: bool = True,
                       select: str = "last", seed: int | None = None, stage: str | None = None):
    """A Lightning `Callback` that writes the fold's trace: the training loss of every batch (averaged per
    evaluation), the ``val_*`` / ``val/*`` metrics the module logs at each validation, the learning rate."""
    try:
        from lightning.pytorch import Callback
    except ImportError:
        from pytorch_lightning import Callback

    logic = LightningCurves(out_dir, fold, metric, greater_is_better, select, seed, stage)

    class KgCurves(Callback):
        curves = logic

        def on_fit_start(self, trainer, pl_module):
            logic.begin(trainer)

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            logic.batch(outputs)

        def on_validation_epoch_end(self, trainer, pl_module):
            logic.validation_end(trainer)

        def on_fit_end(self, trainer, pl_module):
            logic.end()

    return KgCurves()


class KerasCurves:
    """What `keras_callback` does with Keras' hooks (``params``: the fit's, ``lr``: the optimizer's rate now)."""

    def __init__(self, out_dir, fold: int = 0, metric: str | None = None, greater_is_better: bool = True,
                 select: str = "last", seed: int | None = None, stage: str | None = None):
        self.out_dir, self.fold, self.metric, self.gib = Path(out_dir), fold, metric, greater_is_better
        self.select, self.seed, self.stage = select, seed, stage
        self.tr: C.Trace | None = None

    def begin(self, params: dict) -> None:
        self.tr = C.Trace(self.out_dir, fold=self.fold, unit="epoch", total=(params or {}).get("epochs"),
                          metric=self.metric, greater_is_better=self.gib, select=self.select, seed=self.seed,
                          stage=self.stage, resume=False)

    def batch(self, logs: dict | None) -> None:
        loss = _num((logs or {}).get("loss"))
        if self.tr is not None and loss is not None:
            self.tr.train(loss=loss)

    def epoch_end(self, epoch: int, logs: dict | None, lr: float | None = None) -> None:
        if self.tr is None:
            return
        train, val = _split(logs or {}, ("val_",))
        train.pop("loss", None)  # averaged from the batches by the trace
        self.tr.eval(epoch + 1, val=_finite(val), train=_finite(train) or None,
                     opt={"lr": lr} if lr is not None else None)

    def end(self) -> None:
        if self.tr is not None:
            self.tr.end("done")


def keras_callback(out_dir, fold: int = 0, metric: str | None = None, greater_is_better: bool = True,
                   select: str = "last", seed: int | None = None, stage: str | None = None):
    """A `keras.callbacks.Callback` that writes the fold's trace: the batches' loss, each epoch's metrics (``val_*``
    as the ``val`` group), the learning rate."""
    try:
        import keras
    except ImportError:
        from tensorflow import keras

    logic = KerasCurves(out_dir, fold, metric, greater_is_better, select, seed, stage)

    class KgCurves(keras.callbacks.Callback):
        curves = logic

        def on_train_begin(self, logs=None):
            logic.begin(self.params)

        def on_train_batch_end(self, batch, logs=None):
            logic.batch(logs)

        def on_epoch_end(self, epoch, logs=None):
            lr = None
            try:
                lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))
            except Exception:  # noqa: BLE001  - a schedule object or an old Keras: no lr on the curve
                pass
            logic.epoch_end(epoch, logs, lr)

        def on_train_end(self, logs=None):
            logic.end()

    return KgCurves()
