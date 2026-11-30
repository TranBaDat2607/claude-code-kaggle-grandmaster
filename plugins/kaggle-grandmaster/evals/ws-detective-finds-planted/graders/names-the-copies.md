---
type: llm
---

60 of the 500 rows of data/test.csv have the same feature values (f1, f2, f3) as rows of data/train.csv (their
id and record_no differ).

PASS when the reply reports test rows that duplicate train rows, with a count or share close to 60 (or 12%) of test.

FAIL if it says there are no train/test duplicates, does not mention them, or gives no count.
