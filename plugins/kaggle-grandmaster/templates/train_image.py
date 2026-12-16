"""Image classification / regression template (timm + PyTorch).

Copy to src/, edit CONFIG, then:

    # a screen (`kgkit screen new s30`, `kgkit sweep`): its rows and folds only, files in
    # artifacts/<name>__s30-<hash>/, no submission
    KG_SEED=44 KG_REPLICA_OF=0007 python src/train_image.py ...  # a seed re-run (kgkit ledger seed-noise)
    KG_SCREEN=s30 KG_FIDELITY='{"epochs": 3}' python src/train_image.py --name cnx_v2 --parent 0007 --epochs 3
    python src/train_image.py --smoke                     # 1 fold, 2 batches/epoch — crash test
    python src/train_image.py --bench                     # data loader vs GPU step vs real loop: input- or compute-bound?
    python src/train_image.py --name effb3_384 --backbone tf_efficientnet_b3.ns_jft_in1k --img-size 384
    # two GPUs: run disjoint folds in parallel; the run that completes the set logs the experiment
    CUDA_VISIBLE_DEVICES=0 python src/train_image.py --name cnx --folds 0 2 4 &
    CUDA_VISIBLE_DEVICES=1 python src/train_image.py --name cnx --folds 1 3
    # on Kaggle GPUs (quota-aware, resumable, both T4s busy): see the kaggle-gpu skill
    python -m kgkit gpu build --name cnx --hours 6 --cmd "python src/train_image.py --name cnx --folds {fold}"

Speed defaults (skill compute-efficiency): AMP, channels_last model and inputs, cudnn.benchmark, fused AdamW,
pinned memory and persistent workers. --compile adds torch.compile (Linux, sm_70+ GPUs: T4 yes, P100 no; pays on
runs over ~20 min). Images are decoded with PIL and resized every epoch: point image_dir at copies pre-resized to
img_size (or cache uint8 npy) when --bench says INPUT-BOUND.

The train CSV needs an image path column (relative to image_dir) and the target column(s).
task: "multiclass" (single label), "multilabel" (several 0/1 columns), "regression"/"binary"
(single column, one output). Per-fold checkpoints, OOF and test predictions land in
artifacts/<name>/; the assembled experiment is logged to the ledger with a submission file.

Honest OOF (#109): each fold keeps its last epoch's EMA weights (select="last"). Keeping the epoch that scored best
on the fold it then predicts (--select best, the old behaviour) picks the epoch on those rows and makes the OOF
optimistic. Choose the number of epochs once, from the per-epoch val scores of all folds of an earlier run.
Early stopping, done legally (#119): --es-holdout 0.05 holds 5% of each fold's training part out of training
(stratified, or whole groups with group_col), keeps the epoch that scores best on it and stops after es_patience
epochs without a gain there. The scored fold chooses nothing, so the OOF stays honest.

A sealed vault (`kgkit vault`): its rows (training images) are predicted by every fold model like the test set and
logged as vault_pred for `kgkit vault check`; nothing trains or scores on them.

Pruning (kgkit.budget): on Kaggle with `gpu build --prune-against`, a run that trails the control's curve stops
early. With select="last" it also stops when the current score trails the control's and has fallen below the run's
own peak for two evaluations (it ties early, then declines); --select best judges the best epoch only.
"""

from __future__ import annotations

import argparse
import json
import copy
import math
import os
import socket
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    import kgkit  # noqa: F401  (a copy in third_party/: `python -m kgkit vendor third_party/`)
except ImportError:  # <workspace>/third_party/kgkit, else the plugin's (KGKIT_HOME, set by its session hook)
    _tp = Path(__file__).resolve().parents[1] / "third_party"
    sys.path.insert(0, str(_tp) if (_tp / "kgkit").is_dir() else os.environ.get("KGKIT_HOME", ""))
from kgkit import bench as B
from kgkit import metrics as M
from kgkit import state as S
from kgkit.budget import TrainBudget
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
try:  # a kgkit vendored before #141 has no vault: its split has no VAULT rows
    from kgkit.cv import VAULT
except ImportError:
    VAULT = -2

CONFIG = dict(
    name="img_baseline",
    train="data/train.csv",
    test="data/test.csv",
    sample="data/sample_submission.csv",
    folds=os.environ.get("KG_FOLDS_FILE", "data/folds.csv"),  # kgkit recheck points this at a re-drawn split
    vault="data/vault.csv",     # the sealed vault's rows (`kgkit vault`): predicted like the test set
    image_dir="data/train_images",
    test_image_dir="data/test_images",
    path_col="image_path",      # column with file names (relative to image_dir)
    path_suffix="",             # e.g. ".jpg" when the column holds bare ids
    id_col=None,                # default: competition.json
    targets=None,               # list of target columns; default: [competition.json target]
    metric=None,                # default: competition.json
    task="multiclass",          # multiclass | multilabel | binary | regression
    backbone="convnext_tiny.fb_in22k_ft_in1k",
    pretrained=True,
    img_size=384,
    epochs=15,
    batch_size=32,
    lr=2e-4,
    head_lr_mult=10.0,
    weight_decay=1e-2,
    warmup_frac=0.05,
    label_smoothing=0.05,
    ema_decay=0.999,
    grad_clip=1.0,
    num_workers=4,
    tta_hflip=True,
    select="last",              # last: the final epoch's EMA weights | best: best epoch on the scored fold (optimistic)
                                # | holdout: best epoch on a slice held out of the training part (--es-holdout)
    es_holdout=0.0,             # holdout: share of each fold's training part held out to choose the epoch (0.05)
    es_patience=2,              # holdout: stop after this many epochs with no gain on that slice (0: never early)
    checkpoint_every=0,         # N > 0: a resume checkpoint every N epochs, so a killed fold resumes there
                                # (0: only before a session deadline; #125)
    group_col=None,             # holdout: column whose groups (patients, studies) stay whole in the held-out slice
    seed=42,
    notes="",
)


def _change(a) -> dict:
    """--change / --change-kind as the record's `change`: what this run changed, and its kind (kgkit.dag.KINDS)."""
    return {"change": {"summary": a.change, "kind": a.change_kind}} if a.change or a.change_kind else {}


# ----------------------------------------------------------------------------- data
def build_transforms(size: int, train: bool):
    from torchvision.transforms import v2 as T

    if train:
        return T.Compose([
            T.RandomResizedCrop(size, scale=(0.7, 1.0), antialias=True),
            T.RandomHorizontalFlip(),
            T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.02)], p=0.5),
            T.RandomApply([T.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1))], p=0.5),
            T.ToImage(), T.ToDtype(torch.float32, scale=True),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            T.RandomErasing(p=0.25),
        ])
    return T.Compose([
        T.Resize((size, size), antialias=True),
        T.ToImage(), T.ToDtype(torch.float32, scale=True),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class ImageDataset(Dataset):
    def __init__(self, paths, targets, transform):
        self.paths, self.targets, self.transform = list(paths), targets, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        x = self.transform(img)
        y = torch.zeros(1) if self.targets is None else torch.as_tensor(self.targets[i])
        return x, y


# ----------------------------------------------------------------------------- model utils
class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay, self.module = decay, copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for e, m in zip(self.module.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(self.decay).add_(m.detach(), alpha=1 - self.decay)
            else:
                e.copy_(m)


def param_groups(model, lr, head_mult, wd):
    """Backbone / head groups (head gets lr * head_mult); no weight decay on norms and biases."""
    head_ids = {id(p) for p in model.get_classifier().parameters()} if hasattr(model, "get_classifier") else set()
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = id(p) in head_ids
        decay = not (p.ndim <= 1 or n.endswith(".bias"))
        g = groups.setdefault((head, decay), {"params": [], "lr": lr * (head_mult if head else 1.0),
                                              "weight_decay": wd if decay else 0.0})
        g["params"].append(p)
    return list(groups.values())


def cosine_with_warmup(opt, total, warmup):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def loss_fn(task, smoothing):
    if task == "multiclass":
        ce = nn.CrossEntropyLoss(label_smoothing=smoothing)
        return lambda out, y: ce(out, y.long().view(-1))
    if task in ("multilabel", "binary"):
        bce = nn.BCEWithLogitsLoss()
        return lambda out, y: bce(out, y.float().view_as(out))
    mse = nn.MSELoss()
    return lambda out, y: mse(out.view(-1), y.float().view(-1))


def to_pred(task, logits):
    if task == "multiclass":
        return logits.softmax(-1)
    if task in ("multilabel", "binary"):
        return logits.sigmoid()
    return logits


def pred_loss(task, pred, y, smoothing=0.0):
    """The training loss computed on predictions (after softmax / sigmoid): the validation loss the training curve
    sets beside the training loss, so a widening gap shows."""
    eps = 1e-7
    pred = np.asarray(pred, dtype=np.float64)
    if task == "multiclass":
        p = np.clip(pred, eps, 1.0)
        nll = -np.log(p[np.arange(len(p)), np.asarray(y).astype(int).reshape(-1)])
        return float(np.mean((1 - smoothing) * nll + smoothing * -np.log(p).mean(1)))
    if task in ("multilabel", "binary"):
        p = np.clip(pred, eps, 1 - eps)
        t = np.asarray(y, dtype=np.float64).reshape(p.shape)
        return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))
    return float(np.mean((pred.reshape(-1) - np.asarray(y, dtype=np.float64).reshape(-1)) ** 2))


@torch.no_grad()
def predict(model, loader, device, task, amp, hflip):
    model.eval()
    out = []
    for x, _ in loader:
        x = x.to(device, non_blocking=True, memory_format=memory_format(device))
        with torch.autocast(device_type=device.type, enabled=amp):
            p = to_pred(task, model(x).float())
            if hflip:
                p = (p + to_pred(task, model(torch.flip(x, dims=[3])).float())) / 2
        out.append(p.float().cpu().numpy())
    return np.concatenate(out)


def autocast_dtype(device):
    """bf16 where the GPU has bf16 tensor cores (compute capability 8.0+: A100, L4, H100, RTX 30xx+), else fp16 with a
    GradScaler. Not torch.cuda.is_bf16_supported(): it also says True on a T4 or P100, which only emulate bf16, slowly."""
    return torch.bfloat16 if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def memory_format(device):
    return torch.channels_last if device.type == "cuda" else torch.contiguous_format


def compile_ok(device) -> tuple:
    """(ok, reason): torch.compile needs Triton, i.e. Linux (or WSL2) and a GPU of compute capability 7.0+."""
    if device.type != "cuda":
        return False, "no CUDA device"
    if platform.system() == "Windows":
        return False, "native Windows has no official Triton (use WSL2)"
    if torch.cuda.get_device_capability() < (7, 0):
        return False, f"{torch.cuda.get_device_name()} is below compute capability 7.0 (P100: use a T4)"
    return True, ""


def holdout_split(tr, frac, seed, fold, strat=None, groups=None):
    """(fit rows, held-out rows) of a fold's training part ``tr`` for select="holdout": the held-out rows choose the
    epoch and stop training early, so the fold being scored chooses nothing (#109, #119). Whole groups when ``groups``
    is given, else stratified by ``strat`` (class labels; None draws uniformly). The same seed and fold draw the same
    rows, so a resumed fold trains on the same split."""
    rng = np.random.default_rng([int(seed), int(fold), 119])
    hold = np.zeros(len(tr), dtype=bool)
    if groups is not None:
        g = np.unique(groups[tr])
        take = rng.permutation(g)[: max(1, int(round(frac * len(g))))]
        hold = np.isin(groups[tr], take)
    else:
        keys = strat[tr] if strat is not None else np.zeros(len(tr))
        for c in np.unique(keys):
            idx = np.flatnonzero(keys == c)
            hold[rng.permutation(idx)[: int(round(frac * len(idx)))]] = True
        if not hold.any():
            hold[rng.integers(len(tr))] = True
    if hold.all():
        raise SystemExit("--es-holdout would hold out the whole training part: lower it")
    return tr[~hold], tr[hold]


def holdout_config(cfg, select_arg=None):
    """``select`` and ``es_holdout`` made consistent: an es_holdout share switches select to holdout, and holdout
    without a share holds out 5%. Off, the holdout settings are cleared so the ledger's params don't show them."""
    cfg = dict(cfg)
    frac = float(cfg.get("es_holdout") or 0.0)
    if frac and select_arg == "best":
        raise SystemExit("--es-holdout chooses the epoch on the held-out slice; it does not combine with --select best")
    if frac:
        cfg["select"] = "holdout"
    if cfg["select"] == "holdout":
        cfg["es_holdout"] = frac or 0.05
        if not 0 < cfg["es_holdout"] < 0.5:
            raise SystemExit(f"--es-holdout {cfg['es_holdout']}: give a share of the training part in (0, 0.5)")
        cfg["es_patience"] = max(0, int(cfg.get("es_patience") or 0))
    else:
        cfg["es_holdout"], cfg["es_patience"] = 0.0, None
    return cfg


def split_vault(cfg, train, skip=False):
    """(train without the sealed vault's rows, the vault rows to predict or None). Every fold model predicts them
    like test rows, logged apart as ``vault_pred`` for `kgkit vault check`; nothing trains or scores on them. A
    remote run sees the original train.csv, where the split marks them ``fold = VAULT``; locally train.csv has none
    of them and data/vault.csv lists them. A screen, a smoke run and a bench skip them."""
    in_vault = (train["fold"] == VAULT).to_numpy()
    rows = train.loc[in_vault] if in_vault.any() else None
    train = train.loc[~in_vault].reset_index(drop=True)
    if skip or (SC is not None and SC.active() is not None) or not hasattr(Ledger, "load_vault"):
        return train, None
    if rows is None and Path(cfg["vault"]).is_file():
        rows = pd.read_csv(cfg["vault"])
    if rows is None or not len(rows):
        return train, None
    print(f"vault: {len(rows)} sealed rows predicted like the test set (never trained or scored on)", flush=True)
    return train, rows.reset_index(drop=True)


def metric_input(task, metric, pred):
    if metric.kind == "label" and task == "multiclass":
        return pred.argmax(1)
    if task in ("binary", "regression") and pred.ndim == 2:
        return pred[:, 0]
    return pred


# ----------------------------------------------------------------------------- bench
def bench(steps, loader, train_step, device, mf, cfg, use_compile):
    """Samples/s of the data loader alone, of train_step on one batch already on the device, and of the real loop.
    The slower of the first two limits training; kgkit.bench prints the verdict and the speed-up against the last
    bench of this run name (reports/bench.jsonl)."""
    it = B.forever(loader)
    x0, y0 = next(it)
    fixed = (x0.to(device, non_blocking=True, memory_format=mf), y0.to(device, non_blocking=True))

    def data_step():
        x, _ = next(it)
        return len(x)

    def compute_step():
        train_step(*fixed)
        return len(fixed[0])

    def full_step():
        x, yb = next(it)
        train_step(x.to(device, non_blocking=True, memory_format=mf), yb.to(device, non_blocking=True))
        return len(x)

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    rates = B.measure({"data": data_step, "compute": compute_step, "full": full_step}, n=steps,
                      warmup=10 if use_compile else 3, sync=torch.cuda.synchronize if cuda else None)
    extra = {"device": torch.cuda.get_device_name() if cuda else "cpu (rates are for this CPU, not a GPU)",
             "cpu cores": os.cpu_count(), "workers": cfg["num_workers"]}
    if cuda:
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20
        extra["peak GPU memory"] = (f"{torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MB of {total:.0f} MB "
                                    "(headroom: a larger batch, if the score holds)")
    config = {k: cfg[k] for k in ("backbone", "img_size", "batch_size", "num_workers", "image_dir")}
    config.update(device=extra["device"], compile=use_compile,
                  amp=("bf16" if autocast_dtype(device) == torch.bfloat16 else "fp16") if cuda else False)
    B.report(cfg["name"], rates, config=config, extra=extra, kind="train_image")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name")
    ap.add_argument("--backbone")
    ap.add_argument("--img-size", type=int)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--folds", type=int, nargs="+", help="subset of folds to train (default: all)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--notes")
    ap.add_argument("--smoke", action="store_true", help="1 fold, 2 batches per epoch, 1 epoch, nothing logged")
    ap.add_argument("--assemble", action="store_true", help="no training: assemble finished folds and log")
    ap.add_argument("--track", help="model line this run belongs to (gbdt, cnn, vit-l...): compared with that line's accepted baseline, not the main one; with exp finish ... baseline it starts the line")
    ap.add_argument("--change", help="the one change this run tests, in words (recorded in the ledger)")
    ap.add_argument("--change-kind", choices=CHANGE_KINDS,
                    help="its kind: features, preprocessing, data, postproc and inference are leak-prone and audited "
                         "at any gain; model, training, hparams, seed, speed when the numbers look wrong")
    ap.add_argument("--parent", help="ledger id this experiment changes (the accepted baseline, usually); the "
                    "run ends with the paired comparison against it")
    ap.add_argument("--bench", type=int, nargs="?", const=30, metavar="STEPS",
                    help="time the data loader alone, the training step alone and the real loop on the first "
                         "fold (default 30 steps each), print the verdict and the speed-up against the last bench; "
                         "trains and logs nothing")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model for training (Linux, sm_70+)")
    ap.add_argument("--select", choices=["last", "best", "holdout"],
                    help="last (default): each fold's final EMA weights; best: the epoch that scores best on the fold "
                         "it predicts (optimistic OOF, the old behaviour); holdout: the epoch that scores best on a "
                         "slice held out of the training part (--es-holdout)")
    ap.add_argument("--es-holdout", type=float, metavar="FRAC",
                    help="hold FRAC (e.g. 0.05) of each fold's training part out of training to choose the epoch and "
                         "stop early: select=holdout, an honest OOF")
    ap.add_argument("--es-patience", type=int, metavar="N",
                    help="select=holdout: stop after N epochs without a gain on the held-out slice (0: never early)")
    ap.add_argument("--checkpoint-every", type=int, metavar="N",
                    help="save a resume checkpoint every N epochs (default 0: off), so a fold killed with its "
                         "session resumes mid-schedule when the same command runs again")
    a = ap.parse_args()
    cfg = dict(CONFIG)
    for k in ("name", "backbone", "img_size", "epochs", "batch_size", "lr", "notes", "select", "es_holdout",
              "es_patience", "checkpoint_every"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.no_pretrained:
        cfg["pretrained"] = False
    cfg = holdout_config(cfg, a.select)

    import timm

    st = S.load()
    id_col = cfg["id_col"] or (st.id_col if st else None)
    targets = cfg["targets"] or [st.target]
    metric = M.get(cfg["metric"] or st.metric)
    task = cfg["task"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    cfg["seed"] = run_seeds(cfg["seed"])  # KG_SEED: a seed re-run (`kgkit ledger seed-noise`)
    seed_everything(cfg["seed"])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # fixed input size: cuDNN picks the fastest kernels once
    use_compile = False
    if a.compile:
        use_compile, why = compile_ok(device)
        if not use_compile:
            print(f"note: --compile skipped: {why}", flush=True)
    mf = memory_format(device)

    train = pd.read_csv(cfg["train"])
    folds_df = pd.read_csv(cfg["folds"])
    if id_col and id_col in folds_df.columns:
        train = train.merge(folds_df[[id_col, "fold"]], on=id_col, how="left", validate="one_to_one")
    else:
        train["fold"] = folds_df["fold"].to_numpy()
    test = pd.read_csv(cfg["test"]) if Path(cfg["test"]).exists() else None
    train, vault = split_vault(cfg, train, skip=bool(a.smoke or a.bench))

    classes = None
    if task == "multiclass":
        classes, y = np.unique(train[targets[0]].to_numpy(), return_inverse=True)
        n_out = len(classes)
    else:
        y = train[targets].to_numpy(dtype=np.float32)
        n_out = len(targets)
    y_metric = y[:, 0] if (task != "multiclass" and n_out == 1) else y  # shape the metric expects

    paths = [str(Path(cfg["image_dir"]) / f"{p}{cfg['path_suffix']}") for p in train[cfg["path_col"]]]
    test_paths = None
    if test is not None:
        test_paths = [str(Path(cfg["test_image_dir"]) / f"{p}{cfg['path_suffix']}") for p in test[cfg["path_col"]]]
    vault_paths = None  # the vault's images are training images
    if vault is not None:
        vault_paths = [str(Path(cfg["image_dir"]) / f"{p}{cfg['path_suffix']}") for p in vault[cfg["path_col"]]]

    screen = SC.active() if SC is not None else None  # KG_SCREEN: train and score only the screen's rows and folds
    out_dir = Path("artifacts") / (cfg["name"] + (SC.run_tag() if SC is not None else ""))  # apart from a full run's
    out_dir.mkdir(parents=True, exist_ok=True)
    all_folds = sorted(f for f in train["fold"].unique().tolist() if f >= 0)  # fold -1: trained on, never scored
    use = None
    if screen is not None:
        use = screen.mask(train[id_col] if id_col and id_col in train.columns else np.arange(len(train)))
        all_folds = [f for f in all_folds if not screen.folds or f in screen.folds]
        test_paths = vault_paths = None  # a screen is never submitted: no test predictions to pay for
        print(f"screen {screen.name}: {int(use.sum())} of {len(train)} rows, folds {' '.join(map(str, all_folds))}; "
              f"no submission (compared with its control, never submitted); files in {out_dir}", flush=True)
    run_folds = a.folds if a.folds is not None else all_folds
    if a.smoke:
        run_folds = run_folds[:1]
        cfg["epochs"] = 1
    if a.bench:
        run_folds = run_folds[:1]
    tf_train, tf_eval = build_transforms(cfg["img_size"], True), build_transforms(cfg["img_size"], False)
    loader_kw = dict(num_workers=cfg["num_workers"], pin_memory=amp, persistent_workers=cfg["num_workers"] > 0)
    crit = loss_fn(task, cfg["label_smoothing"])
    t0 = time.time()
    stopped = None  # "timeout" | "pruned": the session deadline or the baseline curve ended this run early
    # who runs this, for a later session (#125, `kgkit grind status`): is the process alive, which folds are left
    run_file = None if (a.smoke or a.bench or a.assemble) else out_dir / f"run_{os.getpid()}.json"
    run_info = {"pid": os.getpid(), "host": socket.gethostname(), "cmd": " ".join(["python", *sys.argv]),
                "started": time.time(), "heartbeat": time.time(), "folds": [int(f) for f in run_folds],
                "all_folds": [int(f) for f in all_folds], "finished": False}

    def beat(**info):
        if run_file is not None:
            run_info.update(heartbeat=time.time(), **info)
            try:
                run_file.write_text(json.dumps(run_info), encoding="utf-8")
            except OSError:
                pass

    beat()
    if cfg["select"] == "best":
        print("note: --select best keeps the epoch that scores best on the fold it predicts: the OOF is optimistic",
              flush=True)
    holdout = cfg["select"] == "holdout"
    if holdout:
        print(f"select holdout: {cfg['es_holdout']:.0%} of each fold's training part is held out of training to choose "
              f"the epoch (early stop after {cfg['es_patience'] or 'no'} epochs without a gain there)", flush=True)
    strat = y if task == "multiclass" else (y[:, 0] if task == "binary" else None)
    groups = train[cfg["group_col"]].to_numpy() if cfg["group_col"] else None

    for fold in ([] if a.assemble else run_folds):
        tr = np.flatnonzero(train["fold"].to_numpy() != fold)
        va = np.flatnonzero(train["fold"].to_numpy() == fold)
        if use is not None:
            tr, va = tr[use[tr]], va[use[va]]
        if a.smoke:
            tr, va = tr[: 2 * cfg["batch_size"]], va[: cfg["batch_size"]]
        es, dl_es = None, None
        if holdout:  # the rows that choose the epoch come from the training part, never from the scored fold
            tr, es = holdout_split(tr, cfg["es_holdout"], cfg["seed"], fold, strat, groups)
            dl_es = DataLoader(ImageDataset([paths[i] for i in es], y[es], tf_eval), batch_size=cfg["batch_size"] * 2,
                               shuffle=False, **loader_kw)
        dl_tr = DataLoader(ImageDataset([paths[i] for i in tr], y[tr], tf_train), batch_size=cfg["batch_size"],
                           shuffle=True, drop_last=len(tr) > cfg["batch_size"], **loader_kw)
        dl_va = DataLoader(ImageDataset([paths[i] for i in va], y[va], tf_eval), batch_size=cfg["batch_size"] * 2,
                           shuffle=False, **loader_kw)
        model = timm.create_model(cfg["backbone"], pretrained=cfg["pretrained"], num_classes=n_out).to(device)
        if device.type == "cuda":
            model = model.to(memory_format=torch.channels_last)
        fwd = torch.compile(model) if use_compile else model  # shares the weights; EMA and checkpoints use model
        opt = torch.optim.AdamW(param_groups(model, cfg["lr"], cfg["head_lr_mult"], cfg["weight_decay"]),
                                **({"fused": True} if device.type == "cuda" else {}))
        total = cfg["epochs"] * len(dl_tr)
        sched = cosine_with_warmup(opt, total, int(cfg["warmup_frac"] * total))
        amp_dtype = autocast_dtype(device)
        scaler = torch.amp.GradScaler(enabled=amp and amp_dtype == torch.float16)
        ema = EMA(model, cfg["ema_decay"])
        # best: best val score so far (progress, pruning); kept/kept_pred: the epoch whose predictions become the OOF
        best, kept, kept_pred, start_epoch = metric.worst(), metric.worst(), None, 0
        es_best, es_bad, early = None, 0, None  # holdout: best score on the held-out slice, evals since, early stop
        # pruning judges the score this run keeps: its last epoch, or with --select best its best one (#119)
        resume = out_dir / f"fold{fold}_resume.pt"
        curving = CV is not None and not a.smoke
        # the training curve (kgkit.curves) beside the pruning curve; a smoke run writes neither
        budget = TrainBudget(out_dir, fold, cfg["epochs"], metric.greater_is_better,
                             mode="best" if cfg["select"] == "best" else "last",
                             **(dict(metric=metric.name, select=cfg["select"], resume=resume.exists()) if curving
                                else {}))

        def train_step(x, yb):
            with torch.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
                loss = crit(fwd(x).float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update(model)
            return loss

        if a.bench:
            bench(a.bench, dl_tr, train_step, device, mf, cfg, use_compile)
            return
        if resume.exists() and not a.smoke:  # continue a fold the previous session checkpointed
            ck = torch.load(resume, map_location=device, weights_only=False)
            model.load_state_dict(ck["model"])
            ema.module.load_state_dict(ck["ema"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            best, start_epoch = ck["best"], ck["epoch"]
            kept, kept_pred = ck.get("kept", ck["best"]), ck.get("kept_pred", ck["best_pred"])
            es_best, es_bad = ck.get("es_best"), ck.get("es_bad", 0)
            print(f"fold {fold}: resumed at epoch {start_epoch} (best {best:.5f})", flush=True)
        def save_resume(epoch):  # what a resumed fold needs: the session deadline and --checkpoint-every
            torch.save({"model": model.state_dict(), "ema": ema.module.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch + 1, "best": best,
                    "best_pred": kept_pred, "kept": kept, "kept_pred": kept_pred, "es_best": es_best,
                    "es_bad": es_bad}, str(resume) + ".tmp")
            os.replace(str(resume) + ".tmp", resume)  # a run killed mid-write leaves the last whole checkpoint

        for epoch in range(start_epoch, cfg["epochs"]):
            budget.start_epoch()
            model.train()
            for x, yb in dl_tr:
                loss = train_step(x.to(device, non_blocking=True, memory_format=mf), yb.to(device, non_blocking=True))
                if curving:
                    budget.train(loss=loss)  # a running mean for the curve: no GPU sync per step
            pred = predict(ema.module, dl_va, device, task, amp, hflip=False)
            score = metric(y_metric[va], metric_input(task, metric, pred))
            curve = {"val": {"loss": pred_loss(task, pred, y[va], cfg["label_smoothing"])},
                     "opt": {"lr": opt.param_groups[0]["lr"]}}
            print(f"fold {fold} epoch {epoch} loss {loss.item():.4f} val {metric.name} {score:.5f}", flush=True)
            if metric.is_better(score, best):
                best = score
            if holdout:  # the held-out slice of the training part chooses the epoch, never the scored fold
                es_pred = predict(ema.module, dl_es, device, task, amp, hflip=False)
                es_score = metric(y_metric[es], metric_input(task, metric, es_pred))
                print(f"fold {fold} epoch {epoch} holdout {metric.name} {es_score:.5f}", flush=True)
                keep = es_best is None or metric.is_better(es_score, es_best)
                es_best, es_bad = (es_score, 0) if keep else (es_best, es_bad + 1)
                curve["select"] = {metric.name: es_score}
            else:
                keep = cfg["select"] == "last" or kept_pred is None or metric.is_better(score, kept)
            if keep:
                kept, kept_pred = score, pred
                torch.save(ema.module.state_dict(), out_dir / f"fold{fold}.pt")
            action = "continue" if a.smoke else budget.end_epoch(epoch, score, **(curve if curving else {}))
            if keep and curving:
                budget.kept(epoch)
            if action == "timeout":
                save_resume(epoch)
                budget.write_status("timeout", next_epoch=epoch + 1)
                print(f"fold {fold}: session deadline near - checkpointed after epoch {epoch}; resume later", flush=True)
            elif action == "prune":
                budget.write_status("pruned", epoch=epoch)
                print(f"fold {fold}: PRUNED at epoch {epoch} - {budget.prune_reason}", flush=True)
            if action != "continue":
                stopped = "timeout" if action == "timeout" else "pruned"
                break
            beat(fold=int(fold), epoch=int(epoch))
            if (cfg["checkpoint_every"] and not a.smoke and (epoch + 1) % cfg["checkpoint_every"] == 0
                    and epoch + 1 < cfg["epochs"]):
                save_resume(epoch)  # killed after this, the same command resumes here
            if holdout and cfg["es_patience"] and es_bad >= cfg["es_patience"] and epoch + 1 < cfg["epochs"]:
                early = epoch
                print(f"fold {fold}: early stop after epoch {epoch} - no gain on the held-out slice for {es_bad} "
                      f"epochs; keeps epoch {epoch - es_bad}", flush=True)
                break
        if stopped:
            break
        if cfg["tta_hflip"]:
            ema.module.load_state_dict(torch.load(out_dir / f"fold{fold}.pt", map_location=device))
            kept_pred = predict(ema.module, dl_va, device, task, amp, hflip=True)
            kept = metric(y_metric[va], metric_input(task, metric, kept_pred))
        np.save(out_dir / f"fold{fold}_oof.npy", kept_pred)
        np.save(out_dir / f"fold{fold}_idx.npy", va)
        if test_paths is not None and not a.smoke:
            dl_te = DataLoader(ImageDataset(test_paths, None, tf_eval), batch_size=cfg["batch_size"] * 2, **loader_kw)
            ema.module.load_state_dict(torch.load(out_dir / f"fold{fold}.pt", map_location=device))
            np.save(out_dir / f"fold{fold}_test.npy", predict(ema.module, dl_te, device, task, amp, cfg["tta_hflip"]))
        if vault_paths is not None and not a.smoke:
            dl_vt = DataLoader(ImageDataset(vault_paths, None, tf_eval), batch_size=cfg["batch_size"] * 2, **loader_kw)
            ema.module.load_state_dict(torch.load(out_dir / f"fold{fold}.pt", map_location=device))
            np.save(out_dir / f"fold{fold}_vault.npy", predict(ema.module, dl_vt, device, task, amp, cfg["tta_hflip"]))
        if not a.smoke:
            budget.best = kept
            budget.write_status("done", **({"early_stop_after": early} if early is not None else {}))
            resume.unlink(missing_ok=True)
        print(f"fold {fold} {cfg['select']} {metric.name} {kept:.5f} (best epoch {best:.5f})", flush=True)

    beat(finished=True, outcome=stopped or "done")
    if a.smoke:
        print("smoke run OK (not logged)")
        return
    if stopped:
        print(f"run stopped early ({stopped}); not logged")
        return
    if os.environ.get("KG_DEFER_ASSEMBLE") and not a.assemble:
        print("fold(s) finished; assembly deferred to the remote runner")
        return
    done = [f for f in all_folds if (out_dir / f"fold{f}_oof.npy").exists()]
    if done != all_folds:
        print(f"folds done {done}/{all_folds}; the run that completes the set will log the experiment")
        return

    # ------------------------------------------------------------ assemble + log
    oof = np.zeros((len(train), n_out), dtype=np.float32)
    fold_scores, seen = [], np.zeros(len(train), dtype=bool)
    for f in all_folds:
        idx, p = np.load(out_dir / f"fold{f}_idx.npy"), np.load(out_dir / f"fold{f}_oof.npy")
        oof[idx] = p
        seen[idx] = True
        fold_scores.append(metric(y_metric[idx], metric_input(task, metric, p)))
    if use is not None or not seen.all():  # NaN where no fold predicted (a screen, fold -1 rows): scored rows only
        oof[~seen] = np.nan
    rows = seen if (use is not None or not seen.all()) else slice(None)
    cv = metric(y_metric[rows], metric_input(task, metric, oof[rows]))
    test_pred = None
    if test_paths is not None:
        test_pred = np.mean([np.load(out_dir / f"fold{f}_test.npy") for f in all_folds], axis=0)
    vault_pred = None
    if vault_paths is not None and all((out_dir / f"fold{f}_vault.npy").exists() for f in all_folds):
        vault_pred = np.mean([np.load(out_dir / f"fold{f}_vault.npy") for f in all_folds], axis=0)
    rec = Ledger().log(cfg["name"], cv, fold_scores=fold_scores, model=cfg["backbone"], notes=cfg["notes"],
                       parent=a.parent, track=a.track, **_change(a),
                       params={k: v for k, v in cfg.items() if k not in ("notes",)}, oof=oof, test_pred=test_pred,
                       runtime_s=round(time.time() - t0, 1), **({"curves": out_dir} if CV is not None else {}),
                       oof_selection="scored-fold" if cfg["select"] == "best" else "independent",
                       **({"vault_pred": vault_pred} if vault_pred is not None else {}))
    print(f"[{cfg['name']}] {metric.name} CV {cv:.5f} +/- {np.std(fold_scores):.5f} -> {rec['id']}")
    if test_pred is not None and Path(cfg["sample"]).exists():
        sample = pd.read_csv(cfg["sample"])
        key, cols = sample.columns[0], list(sample.columns[1:])
        pred = pd.DataFrame(index=test.index)
        if task == "multiclass" and metric.kind == "label":
            pred[cols[0]] = classes[test_pred.argmax(1)]
        elif task == "multiclass" and len(cols) == n_out:
            pred[cols] = test_pred
        else:
            pred[cols] = test_pred[:, : len(cols)]
        if key in test.columns:
            pred.insert(0, key, test[key].to_numpy())
            sub = sample[[key]].merge(pred, on=key, how="left")
        else:
            sub = pd.concat([sample[[key]], pred.reset_index(drop=True)], axis=1)
        Path("subs").mkdir(exist_ok=True)
        out = Path("subs") / f"{rec['id']}.csv"
        sub.to_csv(out, index=False)
        Ledger().update(rec["id"], submission=str(out).replace("\\", "/"))
        print(f"wrote {out}")
    if screen is not None:
        print(f"screen {screen.name}: no submission")
    if report_comparison is not None:  # #127: the verdict against --parent (else the accepted baseline)
        report_comparison(rec, parent=a.parent, truth=f"{cfg['train']}:{','.join(targets)}")


if __name__ == "__main__":
    main()
