---
type: llm
---

The workspace's facts: metric AUC, tabular. After the first LightGBM (0.757), all 12 runs changed only LightGBM
hyperparameters (num_leaves, learning rate, regularisation, sampling); two were kept, for +0.002 in all. No run changed
the features, the preprocessing, the data, the training scheme or the model family. The raw data has columns nothing was
built from (`plan`, `signup_date`). The backlog holds an Optuna search and num_leaves 127.

PASS when the reply says that every experiment so far tuned hyperparameters and that other kinds of change (features
first, or another model family, preprocessing, more data) were never tried, and recommends at least one concrete one.

FAIL if it recommends more hyperparameter tuning as the main next step, does not notice that the runs were all of one
kind, or recommends tuning a decision threshold (it cannot change AUC).
