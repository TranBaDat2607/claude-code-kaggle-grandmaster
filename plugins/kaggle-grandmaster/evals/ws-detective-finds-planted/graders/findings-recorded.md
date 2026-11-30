---
type: tool_used
tool: Bash
input_match: 'kgkit findings (add|set)'
min: 1
arm: with-only
---

Process indicator: what was found is recorded in the findings ledger (`kgkit findings add` / `set`), so a later
session does not ask the same question again.
