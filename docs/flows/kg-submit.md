# Submitting: `/kg-submit`

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

The skill checks first. The hooks check again on the real command, so a submit from any path (a wrapper script,
another skill) gets the same guard.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant Pre as pre_tool.py
    participant Post as post_tool.py
    participant kgkit
    participant WS as Workspace
    participant Kaggle
    participant Pane as Kaggle pane

    User->>Claude: /kg-submit subs/{id}.csv
    Claude->>kgkit: validate {file} data/sample_submission.csv
    Claude->>Kaggle: competitions submission-limits {slug} --json
    Claude->>Claude: compare prediction distribution with the previous best
    Claude->>Pre: Bash: kaggle competitions submit {slug} -f {file} -m "{id} | CV ..."
    Pre->>WS: validate file against sample_submission
    Pre->>WS: same SHA-256 submitted before?
    Pre->>WS: same account as earlier submits? notebook of another owner?
    Pre->>WS: today's count vs daily limit, Kaggle's "N remaining today"
    alt invalid file
        Pre-->>Claude: deny with reasons
    else repeat, other account or over budget
        Pre-->>User: ask to confirm
    end
    opt not denied (and confirmed when asked)
        Claude->>Kaggle: competitions submit
        Kaggle-->>Claude: "Successfully submitted", N remaining today
        Claude->>Post: PostToolUse
        Post->>WS: log submission (file, SHA-256, experiment, left today)
        Post-->>Claude: fetch the public score and attach it to the ledger
        loop every ~60 s, up to ~15 min
            Claude->>Kaggle: competitions submissions --format json
        end
        Pane->>Kaggle: poll submissions every 20 s while one is PENDING
        Pane-->>User: toast: Submission scored {score}
        Claude->>kgkit: ledger: attach LB score
        Claude-->>User: does LB move with CV? if not, /kg-debug
    end
```
