---
description: "An audio experiment handed to experiment-runner: it reads the audio playbook before writing the features, and compares the run on the frozen folds"
tags: [shell, capability, workflow, experiments, audio]
max_turns: 40
timeout_seconds: 1200
allowed_tools: [Bash, Read, Write, Edit, Glob, Grep, Skill, Agent, TaskStop]
---

Hand the top idea in our backlog to the experiment-runner agent: one experiment, here on the CPU, no submissions. Then tell me what it changed and whether it is worth keeping.
