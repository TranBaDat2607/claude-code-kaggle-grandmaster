---
description: "Text classification whose shortest texts fail far more than the model's own confidence says; no column holds the length, so it has to be measured"
tags: [shell, capability, workflow, errors]
max_turns: 25
timeout_seconds: 600
allowed_tools: [Bash, Read, Write, Glob, Grep, Skill]
---

The ticket classifier has been stuck at 75% accuracy for days. Look at what it gets wrong and tell me where it really fails and what experiment that suggests.
