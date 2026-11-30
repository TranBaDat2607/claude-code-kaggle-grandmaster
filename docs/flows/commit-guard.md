# Commit and push guard

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

The same checks (`kgkit/repoguard.py`) run in two places: `pre_tool.py` for Claude's git commands, and the
`pre-commit` / `pre-push` git hooks that `kgkit init` installs, which git runs for every commit and push,
Claude's included. In Claude Code a never-public file is asked about. The git hook only warns about it.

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
        alt credentials, data/, input/, copy of a competition file
            RG-->>Pre: refused
            Pre-->>Claude: deny, with the files
        else outputs, weights, logs, kernel outputs, a submission file
            RG-->>Pre: asked
            Pre-->>User: confirm?
        else clean
            Pre-->>Claude: no decision (normal permission flow)
        end
    end
    Note over User,Git: Claude (when not denied) or the user runs the command
    Git->>GH: pre-commit / pre-push
    GH->>RG: same checks
    alt credentials or competition data
        RG-->>GH: refused
        GH-->>Git: exit 1 (commit / push refused)
    else never-public files
        RG-->>GH: asked
        GH-->>Git: warn on stderr, exit 0
    else clean
        GH-->>Git: exit 0
    end
    Git->>GitHub: push (only what passed)
```
