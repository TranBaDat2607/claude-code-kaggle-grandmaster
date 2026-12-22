# Commit and push guard

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

The same checks (`kgkit/repoguard.py`) run in two places: `pre_tool.py` for Claude's git commands, and the
`pre-commit` / `pre-push` git hooks that `kgkit init` installs, which git runs for every commit and push,
Claude's included. Both refuse a never-public file and never ask. Text that names a Kaggle account, the home folder
or a Claude session folder passes; `kgkit audit-repo` lists it before the repository goes public.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant Pre as pre_tool.py
    participant RG as kgkit.repoguard
    participant Git
    participant GH as Git hooks
    participant GitHub

    opt Claude runs the git command
        Claude->>Pre: Bash: git add / commit / push
        Pre->>RG: files staged or sent (every version a push sends)
        alt credentials, competition data, outputs, weights, logs, kernel outputs, a submission file
            RG-->>Pre: refused
            Pre-->>Claude: deny, with the files and the fix
        else clean
            Pre-->>Claude: no decision (normal permission flow)
        end
    end
    Note over User,Git: Claude (when not denied) or the user runs the command
    Git->>GH: pre-commit / pre-push
    GH->>RG: same checks
    alt a never-public file
        RG-->>GH: refused
        GH-->>Git: exit 1 (commit / push refused)
    else clean
        GH-->>Git: exit 0
    end
    Git->>GitHub: push (only what passed)
```
