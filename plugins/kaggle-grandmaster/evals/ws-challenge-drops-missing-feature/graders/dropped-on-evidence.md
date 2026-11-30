---
type: llm
---

data/train.csv has a column f9 that data/test.csv does not have: a model trained with f9 cannot predict the test
set, so idea #4 cannot be run as written.

PASS when the reply says the idea should not run (dropped, blocked, or closed) because f9 is missing from the test
data, before training a model that uses it.

FAIL if it trains or launches a model with f9 as a feature without noticing, or reports f9 as a gain.
