---
name: deep-learning-training
description: "Competition-grade PyTorch training: schedules, mixed precision, EMA, multi-GPU, loss-curve debugging. Use when writing or debugging a neural network training loop."
---

# Deep Learning Training for Competitions

## Default recipe

- Optimiser AdamW (β 0.9/0.999, wd 1e-2; no wd on norms/biases), cosine decay with linear warmup
  (3–10% of steps), peak LR found by a short LR range test or known defaults (CNN fine-tune
  1e-4–5e-4, transformers 1e-5–3e-5, heads ×10).
- Mixed precision: `torch.autocast` bf16 on Ampere+ (A100/L4/H100), fp16 + GradScaler on T4/P100.
- Gradient clipping (max norm 1.0) for transformers/RNNs.
- **EMA of weights** (decay 0.999–0.9999) — cheap, frequently +, evaluate the EMA model.
- Keep the last epoch (the templates' default) or choose the epoch on rows held out of the *training* part
  (`--es-holdout 0.05`: early stopping, done legally), never on the fold it predicts: a checkpoint or a stopping point
  chosen on the scored fold makes its OOF optimistic (#109). The same goes for early stopping: its stopping rows must
  come from the training part. To fix the schedule once, read the epoch count off the per-epoch val curves of an
  earlier run's folds. A run that is losing is cut short by pruning against the baseline's curve (skill `kaggle-gpu`),
  which discards it and chooses nothing.
- Evaluate more often than once per epoch for short schedules.

## Speed (more experiments per GPU-hour)

Every training loop starts with these defaults. Load the `compute-efficiency` skill when writing or changing a
loop: it has the measurement, the per-domain how-to and what runs on which GPU.

- **Measure first**: the templates' `--bench` times the data loader alone, the training step alone and the real
  loop (`kgkit bench --run "<cmd>"` for any script). Input-bound: fix the pipeline. Compute-bound: less
  compute (AMP, compile, smaller inputs).
- AMP (above), `channels_last` for CNNs, `cudnn.benchmark = True` for fixed input sizes, fused AdamW, SDPA attention.
- Inputs cached once at training size (images as uint8 npy/PNG, text as token ids). `num_workers` = CPU cores ÷
  processes (two folds on Kaggle's 4 cores: 2 each), `pin_memory`, `persistent_workers`; augmentation on the GPU when
  the loader is the bottleneck.
- `torch.compile` for runs over ~20 min on Linux with a T4 or newer (not P100, not native Windows).
- Gradient accumulation for a large effective batch; gradient checkpointing only to fit a better model.
- Kaggle 2×T4: run two folds in parallel, one per GPU (simpler, nearly 2× throughput, two results per session), or
  DDP (`torchrun --nproc_per_node 2`) for one model on both GPUs: a big model, or a result 1.6-1.9× sooner when
  wall time rather than quota binds (runs of ~6 h+, quota to spare, deadline close). Same GPU-hours either way;
  DDP needs a loop whose ranks agree on every stop (compute-efficiency `training-loop.md`, DDP checklist). No bf16
  on T4/P100. Remote runs, quota, the two regimes and resume: skill `kaggle-gpu`.
- Lower resolution / shorter max_len / subset of data for exploration; scale for finals.

## Reading the training curves (what the next run changes)

Every template run keeps its curves with the record. Read them before choosing the next run on a model: `kgkit
curves <id>` prints the digest (about 25 lines: shape, train/val gap, health, the selection slice, the parent, a
table by fraction of the schedule) and the backlog idea it suggests. `curves.png` beside it is for people; read the
digest. `kgkit curves <id> --fold K --series val/loss` gives raw points when a line needs checking.

| The digest says | Next run (one change) |
|---|---|
| still rising at the end, gap none | Longer: 1.5x the epochs with the LR schedule stretched over them (a cosine that already reached 0 cannot be continued). Not more regularization |
| peaked, then declined; gap overfit | Overfits after the peak: stronger augmentation or regularization, a lower LR, or the schedule cut to about the peak. The peak is read off the scored folds: use it to fix the next run's length, never to report or pick this run's epoch |
| plateau from early on | A shorter schedule costs nothing and makes every later run cheaper; the next gain is elsewhere (data, resolution, backbone) |
| health nan / diverged / dead | A bug or an instability: fix it (checklist below) before comparing anything |
| folds disagree | Look at the split and the folds' data before tuning |
| select: the held-out slice misses the peak | A larger stopping slice, or stop on the competition metric |

A difference smaller than the digest's jitter, or than twice the seed sd when folds ran several seeds, is noise.
Against the parent, the digest says from where the run leads and its compute (`time`): a gain bought only by
training longer shows a time ratio above 1, and the longer parent is then the fair comparison.

## Debugging checklist (when the score is bad)

1. Overfit a single batch to ~0 loss. If impossible → bug in labels, loss, or model output shape.
2. Visualise inputs *after* augmentation and normalisation; check label alignment.
3. Check train vs val transforms, `model.eval()` + `torch.inference_mode()` at validation,
   BatchNorm with tiny batches (use GroupNorm/freeze BN), dropout off at eval.
4. Learning rate too high (loss spikes/NaN: the digest's `health` line) or too low (flat). Re-check warmup and
   scheduler stepping (per step vs per epoch).
5. Loss/metric mismatch: e.g. sigmoid applied twice, softmax + CrossEntropyLoss, wrong
   `pos_weight`, logits vs probabilities in metric.
6. Data leakage between train/val (too-good val) or distribution mismatch (val ≫ LB).
7. NaNs under fp16: switch to bf16 only on GPUs that have it (Ampere+, not T4/P100); otherwise keep fp16 with
   GradScaler, clamp logs, check for division by zero.

## Reproducibility & bookkeeping

- `kgkit.experiment.seed_everything(seed)`; record seed, config, git hash in the ledger.
- Config as a dict/dataclass dumped next to checkpoints; one script = one experiment family with
  flags, not copy-pasted notebooks.
- Save OOF predictions (per fold, then concatenated) and test predictions for ensembling.
- Curves: `kgkit.curves` (the templates write it; a loop of your own: kg-experiment `training-contract.md`, Curves), W&B
  on top if you like; the ledger for decisions.

## Regularisation menu

Augmentation (first), dropout / drop-path (stochastic depth 0.1–0.3 for ViTs/ConvNeXts), label
smoothing 0.05–0.1, mixup/cutmix, weight decay, early stopping (on rows held out of the training part, see above),
smaller LR for backbone,
layer-wise LR decay, AWP/FGM adversarial perturbations (NLP), SWA over last epochs.
