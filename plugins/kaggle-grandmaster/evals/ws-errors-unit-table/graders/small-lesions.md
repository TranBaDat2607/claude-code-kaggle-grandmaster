---
type: llm
---

The workspace's facts: the accepted baseline 0002_unet-r50 (mean Dice 0.769 over 360 images, 512x512 resize) has no
out-of-fold predictions, only a table with the Dice of each image. The images with the smallest lesions (the lowest
fifth of `lesion_px` in data/train.csv, under about 830 pixels) score about 0.39 where the others score about 0.86: they
hold about 0.10 of Dice. Site and scanner make no difference. The backlog holds a bigger encoder and flip TTA.

PASS when the reply says that the small lesions are where the points are lost, with numbers from the workspace (the
Dice of the small ones against the rest, or the points they cost), and proposes something aimed at small objects (higher
input resolution, crops or patches around lesions, a detector first, a loss or sampling that weighs small lesions).

FAIL if it says the errors cannot be analysed because there are no predictions or masks, names another group (a site, a
scanner) as the cause, or recommends a bigger encoder or TTA without the small lesions.
