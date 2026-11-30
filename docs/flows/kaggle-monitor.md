# The Kaggle pane: `/kaggle-monitor`

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

A TypeScript hooks module, not a Python hook. It starts ticking at session start (`/kaggle-monitor` only opens the
pane), runs the Kaggle CLI once per account with `KAGGLE_API_TOKEN=<token file>` (it never reads a token's value),
and parses the `[kgmon]` and `KG_BAD_MACHINE` lines the runner prints. `/kg-update` is a command of the same module.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant Pane as Module (register.tsx)
    participant CLI as Kaggle CLI
    participant Kaggle
    participant Kernel as Kaggle kernel
    participant Local as Local machine

    Pane->>CLI: find the CLI (saved path, PATH, python -m kaggle)
    Pane->>Pane: load account registry (token files)
    loop tick (from session start)
        Pane->>Pane: is the pane shown?
        loop each account
            Pane->>CLI: quota (less often when hidden)
            CLI->>Kaggle: GPU / TPU hours used
            opt pane shown or a kernel live
                Pane->>CLI: kernels list
                CLI->>Kaggle: recent kernels and status
            end
            opt a kernel changed status
                Pane-->>User: toast: kernel {ref}: COMPLETE / ERROR
            end
            opt a kernel is running
                Pane->>CLI: kernels logs -f {ref} (one follower per kernel)
                Kernel-->>CLI: log stream
                CLI-->>Pane: [kgmon] lines, progress, KG_BAD_MACHINE
                Pane->>Pane: CPU / GPU / RAM / disk card, session clock
                opt clock reaches near limit / saving / over
                    Pane-->>User: toast
                end
            end
        end
        opt in a workspace, active account, pane shown (5 min) or a submission PENDING (20 s)
            Pane->>CLI: competitions submissions
            Pane-->>User: toast: scored {score}
        end
        opt pane shown and local view on
            Pane->>Local: sample processes, nvidia-smi, log tails
        end
    end

    Claude->>Pane: UserPromptSubmit
    Pane-->>Claude: additionalContext: accounts and quota brief
    Claude->>Pane: tool.call Bash: competitions submit / kernels push / kgkit gpu push
    Pane->>Pane: re-poll submissions or kernels at once

    User->>Pane: add account
    Pane->>CLI: kaggle config view (whoami on the new token file)
    User->>Pane: switch account
    Pane->>Claude: session env KAGGLE_API_TOKEN={token file}, KAGGLE_USERNAME
    Note over Claude,Pane: Claude's Kaggle CLI and kgkit calls now run as that account
    User->>Pane: /kg-update (or /kg-update check)
    Pane->>Local: python -m kgkit.update --apply (check: without --apply)
```
