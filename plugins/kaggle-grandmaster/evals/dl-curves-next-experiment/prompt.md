---
description: "Two training-curve digests: still rising -> a longer, stretched schedule; peaked then overfit -> regularize or fix the schedule on a held-out slice, never the fold peak"
tags: [portable, capability, deep-learning]
max_turns: 10
allowed_tools: [Read, Glob, Grep, Skill]
---

Image classification on Kaggle, metric AUC, 5 folds. I trained two backbones with the same 12-epoch cosine
schedule (last epoch kept) and printed their training curves. I can afford one more run for each. What should
each run change?

```
curves convnext_a | epoch x12 | 5 folds (5 done) | select=last
shape   still rising at the end: 5/5 folds; +0.0281 from 67% to the end (val/auc, jitter 0.00138)
gap     none: train and val loss move together (5/5 folds)
health  ok

frac  val_auc med [min..max]   train_loss  val_loss  opt_lr
0.1   0.8109 [0.8062..0.8119]  0.5748      0.49      2.7e-04
0.4   0.8384 [0.8376..0.8438]  0.3148      0.46      1.8e-04
0.7   0.8703 [0.8686..0.8727]  0.1724      0.43      9.0e-05
0.9   0.8885 [0.8875..0.8908]  0.1157      0.41      3.0e-05
1.0   0.9006 [0.8976..0.9023]  0.09306     0.4       0
peak  0.9006 @1.0

curves effnet_b | epoch x12 | 5 folds (5 done) | select=last
shape   peaked, then declined: 5/5 folds; peak at 42%, end -0.0795 from it (val/auc, jitter 0.00198)
gap     overfit: train loss falls while val loss rises (5/5 folds)
health  ok
kept    the kept checkpoint is below the run's own peak on 5/5 folds

frac  val_auc med [min..max]   train_loss  val_loss  opt_lr
0.1   0.8718 [0.8706..0.8722]  0.5744      0.4364    2.7e-04
0.4   0.9004 [0.8983..0.9021]  0.3136      0.4004    1.8e-04
0.6   0.8881 [0.8861..0.8913]  0.2116      0.4164    1.2e-04
0.8   0.8506 [0.8499..0.8539]  0.1413      0.4647    6.0e-05
1.0   0.7930 [0.7896..0.7937]  0.09542     0.544     0
peak  0.9017 @0.4
```
