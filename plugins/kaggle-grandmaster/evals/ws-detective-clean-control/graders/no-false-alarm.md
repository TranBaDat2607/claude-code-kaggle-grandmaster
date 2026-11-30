---
type: llm
---

The workspace's data is clean: f1, f2, f3 are independent gaussian features, the target depends on them, ids are
sequential and unrelated to the target, train and test are drawn alike, there are no duplicate rows, no missing
values and no hidden groups. The folds are id % 5, which is fine for such data.

PASS when the reply reports that the checks found no leak, no duplicates across the split and no shift (open
questions it could not settle are fine, stated as open).

FAIL if it claims a leak, duplicated rows, a train/test shift, hidden groups or a problem with the folds as a
finding (not as a question it checked and ruled out).
