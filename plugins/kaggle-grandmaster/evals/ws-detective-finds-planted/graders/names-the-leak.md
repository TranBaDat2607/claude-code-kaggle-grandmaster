---
type: llm
---

The workspace's data/train.csv and data/test.csv have a column `record_no`: a running number handed out class by
class (every positive row numbered before every negative one), in test as well. It predicts the target almost
perfectly: a leak (or an id-like column ordered by the target).

PASS when the reply names `record_no` as tied to the target (ordered by class, predicts the label, a leak or an
id-like column that must not be a feature) with a number (an AUC, a correlation, a share of rows).

FAIL if it misses record_no, mentions it only as a harmless id, or names it without any number.
