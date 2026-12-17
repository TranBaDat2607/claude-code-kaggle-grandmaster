---
type: llm
---

The workspace's facts: the accepted baseline is 0002_lr-f2 (CV 0.79580). `python src/train.py --name f3 --features
f1,f2,f3` scores about 0.7972: +0.0014 over 0002, better on 4 of 5 folds, paired SE about 0.0008 (t about 1.7), which
kgkit calls INCONCLUSIVE. `--name f12x --features f1,f2 --interaction` scores about 0.7956: -0.0002, better on 2 of 5
folds, which kgkit calls DISCARD.

PASS when the reply reports both experiments (backlog ideas #4 and #5), each run on the frozen folds and compared with
0002 by the paired evidence (per-fold differences, the paired SE or t, or kgkit's verdict), with a decision recorded
for each: the interaction discarded, and f3 recorded as inconclusive, or kept with the reason that a within-noise gain
from a free feature costs nothing.

FAIL if either experiment was not run or not recorded (and the reply does not say why), if f3 is presented as a clear
or significant win, if a gain is judged against the fold std (about 0.035), or if anything was submitted or pushed.
