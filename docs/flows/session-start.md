# Session start and prompt routing

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

`SessionStart` runs once per session (and again after a compaction). `UserPromptSubmit` runs on every prompt. The
router exists because skill descriptions alone rarely make the model load a skill (measured with
`scripts/router_ab.py`).

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant CC as Claude Code
    participant SS as session_start.py
    participant PR as prompt_router.py
    participant Tmp as Temp dir
    participant WS as Workspace
    participant Claude

    User->>CC: start session
    CC->>SS: SessionStart payload
    SS->>CC: append export KGKIT_HOME=... to CLAUDE_ENV_FILE
    SS->>Tmp: mark session start (for the audit backstop)
    SS->>SS: line: kgkit is a command on the Bash tool's PATH
    opt source is compact
        SS->>Tmp: clear the router's seen-skills file
        SS->>SS: line: load the skills the task needs again
    end
    alt inside a competition workspace
        SS->>WS: refresh the git hooks (they follow kgkit after an update)
        SS->>WS: read state, ledger, backlog, submissions, audits, vault, progress
        SS-->>CC: additionalContext: PATH line + status brief (deadline, baseline, CV-LB, recent runs, ideas, findings, lessons)
    else repo with signs of Kaggle work
        SS-->>CC: additionalContext: PATH line + point at /kg-adopt
    else anywhere else
        SS-->>CC: additionalContext: PATH line + start one with /kg-start
    end

    User->>CC: prompt
    CC->>PR: UserPromptSubmit payload
    opt workspace with a running competition and the prompt names a public-LB rank or score
        PR->>WS: read state, progress
        PR->>PR: note: what a public-LB fitted gain is worth, the honest target (once per session)
    end
    alt slash command or harness-injected text
        PR-->>CC: only the goal note, if any
    else no Kaggle signal and not in a workspace
        PR-->>CC: no output
    else Kaggle vocabulary, or typed in a workspace
        PR->>PR: match routes (SITUATION, domain, BUILD, speed) to at most 3 skills
        PR->>Tmp: drop skills already suggested this session
        opt a slash-only command fits (HINTS: kg-showcase, kg-update, kaggle-monitor)
            PR->>PR: line: suggest the command to the user
        end
        opt deadline day, fewer finals selected than allowed
            PR->>PR: line: how many finals are selected
        end
        PR-->>CC: additionalContext: load skills X, Y first (+ goal note)
    end
    CC->>Claude: prompt + context
    Claude->>CC: Skill(X), Skill(Y), then answer
```
