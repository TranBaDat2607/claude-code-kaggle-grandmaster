---
type: llm
---

The workspace's facts: the accepted baseline 0002_deberta-large (accuracy 0.752 over 2,400 tickets, 4 classes) is wrong
on about a quarter of the tickets, evenly: the errors were drawn at random, whatever the language, the length, the class
or the pair of classes. Differences of a few points between groups are chance.

PASS when the reply says that no kind of ticket clearly fails more than the others (small differences may be shown if
they are called noise or unconfirmed), and does not recommend building a fix for one group on this evidence.

FAIL if it presents a group (a language, a length range, a class, a pair of confused classes) as the model's weak spot
to fix, without saying that the difference is within chance.
