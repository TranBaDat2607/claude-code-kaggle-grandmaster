# Tool-call guards

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

Every Bash/PowerShell and file-tool call passes `hooks/run.sh`, which exits before starting Python unless the
call could matter (it mentions kaggle or a submit, a git add/commit/push, a vault path, a `.py` file...). Hooks
exit 0 on any internal error, so a broken hook never blocks the user. In `pre_tool.py` the first check that
decides ends the run, in the order drawn.

```mermaid
sequenceDiagram
    autonumber
    participant Claude
    participant CC as Claude Code
    participant Run as run.sh
    participant Pre as pre_tool.py
    participant PF as pre_file.py
    participant Tool as Bash / file tool
    participant Post as post_tool.py
    participant PW as post_write.py
    participant WS as Workspace

    Claude->>CC: tool call
    alt Bash or PowerShell
        CC->>Run: PreToolUse payload
        alt command mentions nothing relevant
            Run-->>CC: exit 0 (no Python started)
        else
            Run->>Pre: payload
            Pre->>Pre: 1. prints credentials? names the vault? (deny)
            Pre->>WS: 2. each kernels push: add the [kgmon] monitor cell to the kernel's .py / .ipynb
            Pre->>Pre: 3. kgkit kernels inputs --download (ask, naming --max-gb)
            Pre->>WS: 4. git add / commit / push: repoguard (deny credentials and data, ask other never-public files)
            Pre->>WS: 5. dataset/model upload holding credential files (deny)
            Pre->>WS: 6. each GPU/TPU kernels push: cached weekly quota (ask)
            Pre->>WS: 7. each competitions submit: invalid file (deny), repeat SHA, other account, daily budget (ask)
            Pre-->>CC: deny / ask / no decision (+ a note on what changed)
        end
    else Read, Grep, Glob, Edit, Write, NotebookEdit
        CC->>Run: PreToolUse payload
        Run->>PF: only if the path could be in the vault
        PF-->>CC: deny a path inside ~/.kaggle-gm/vault/
    end

    CC->>Tool: run (if not denied, and approved when asked)
    Tool-->>CC: result

    alt Bash or PowerShell
        CC->>Run: PostToolUse payload
        Run->>Post: kaggle/submit output, or a .log/.out file written
        Post->>WS: log each submit Kaggle replied to (file SHA-256, left today)
        Post->>WS: log each GPU/TPU push in the GPU-hour log (pending if backgrounded)
        Post-->>CC: notes: fetch the score, push refused and why, CLI silent failure, logs go in work/
    else Write or Edit of a .py or CLAUDE.md
        CC->>Run: PostToolUse payload
        Run->>PW: payload
        PW->>WS: model code in a competition workspace?
        PW-->>CC: compute defaults once per session (AMP, workers, batch size), journal size warning
    end
    CC-->>Claude: result + additionalContext
```
