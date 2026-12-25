---
description: "Segmentation runs scored on a per-image table, no OOF: the failing group (the smallest lesions) is found from the table instead of stopping for lack of predictions"
tags: [shell, capability, workflow, errors]
max_turns: 20
timeout_seconds: 600
allowed_tools: [Bash, Read, Write, Glob, Grep, Skill]
---

Our lesion segmentation model is stuck around 0.77 Dice. Where exactly is it losing points, and what is the one thing you would try next because of that? Use what is in this workspace.
