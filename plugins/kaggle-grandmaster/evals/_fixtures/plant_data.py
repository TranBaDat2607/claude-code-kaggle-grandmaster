"""Plants problems in the eval workspace's data for the red-team cases. Standard library only, deterministic.

  --plant        record_no: a running number handed out class by class (positives first), in train and in test
                 (test by its hidden labels), so it predicts the target: a leak a detective must find. And the
                 features of 60 train rows copied over the first 60 test rows (test ids kept): copies across the split.
  --missing-col  f9: a noisy copy of the target in train only; test.csv has no such column.

Run after gen_data.py, from the workspace (make_workspace.sh does).
"""

import csv
import math
import random
import sys

rng = random.Random(11)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


th, train = read("data/train.csv")
eh, test = read("data/test.csv")
y = [int(r[th.index("target")]) for r in train]
feats = [c for c in eh if c != "id"]

if "--plant" in sys.argv:
    # test's hidden labels, drawn like train's
    yt = [int(rng.random() < sigmoid(1.2 * float(r[1]) + 0.6 * float(r[2]) + 0.25 * float(r[3]) - 0.5)) for r in test]
    for rows, labels in ((train, y), (test, yt)):
        order = sorted(range(len(rows)), key=lambda i: (-labels[i], rng.random()))
        number = {i: 100_000 + k for k, i in enumerate(order)}
        for i, r in enumerate(rows):
            r.append(str(number[i]))
    th, eh = th + ["record_no"], eh + ["record_no"]
    for k, src in enumerate(rng.sample(range(len(train)), 60)):
        for c in feats:
            test[k][eh.index(c)] = train[src][th.index(c)]

if "--missing-col" in sys.argv:
    for r, label in zip(train, y):
        r.append(f"{label + rng.gauss(0, 0.6):.5f}")
    th = th + ["f9"]

write("data/train.csv", th, train)
write("data/test.csv", eh, test)
