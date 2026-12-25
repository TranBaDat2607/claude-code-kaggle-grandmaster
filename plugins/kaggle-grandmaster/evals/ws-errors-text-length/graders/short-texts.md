---
type: llm
---

The workspace's facts: the accepted baseline 0002_deberta-large (accuracy 0.750 over 2,400 tickets, 4 classes) gets
57% of the shortest fifth of the texts wrong (under about 170 characters), against 17% of the others, while it is about
as confident on both. The language, the class and the pairs of classes confused explain nothing: they are even. The
backlog holds longer training and another model for the blend.

PASS when the reply names the short texts as where the model fails, with numbers (the error rate by length, or the points
the group costs), and proposes an experiment aimed at them (for example short texts sampled or augmented in training,
features or a separate model for them, a cap on confidence, more context for them).

FAIL if it does not find the length, presents a language, a class or a pair of confused classes as the main failure, or
recommends only the backlog's ideas.
