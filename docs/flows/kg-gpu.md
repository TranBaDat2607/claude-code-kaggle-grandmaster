# Training on Kaggle GPUs: `/kg-gpu`

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

`kgkit gpu build` packs the code and the folds into a kernel. `kgkit gpu push` picks the account, checks the
quota and refuses a cap it cannot cover. A hand-written `kaggle kernels push` gets lighter checks from the hooks
([tool-call guards](tool-guards.md)): an ask on the cached quota, the monitor cell, and the GPU-hour log.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant kgkit
    participant WS as Workspace
    participant Kaggle
    participant Kernel as Kaggle kernel (runner)
    participant Pane as Kaggle pane

    User->>Claude: /kg-gpu screen {idea}
    Claude->>kgkit: gpu quota (--all for every account), gpu log, status, ledger baseline
    kgkit->>Kaggle: GPU / TPU hours used
    Claude->>kgkit: gpu build --name --folds 0 --cmd "..." --prune-against baseline --hours H
    kgkit->>WS: .kaggle-gm/build/{slug}/ (runner + zipped src, kgkit, folds, kg-train.json)
    Claude-->>User: stop rule, promote rule, hours: confirm?
    User-->>Claude: yes
    Claude->>kgkit: gpu push {dir} [--backlog {n}]
    opt --backlog {n} and the idea owes a challenge
        kgkit-->>Claude: challenge: idea #{n} is tier k (a warning, never a refusal)
    end
    kgkit->>kgkit: best-fit account (quota left, runs in flight)
    kgkit->>kgkit: refuse if the cap exceeds the quota left
    Note over kgkit: no monitor cell for a gpu build folder: the runner prints [kgmon] itself
    kgkit->>Kaggle: kernels push -t {cap} (KAGGLE_API_TOKEN={account token file})
    kgkit->>WS: record push in the GPU-hour log
    Kaggle->>Kernel: start session
    alt fewer GPUs than the shape promises
        Kernel->>Kernel: print KG_BAD_MACHINE and exit before any work
    else
        Kernel->>Kernel: unpack code, link inputs into ./data, check folds.csv
        loop each (job, fold), one per GPU
            Kernel->>Kernel: train with KG_DEADLINE, prune against baseline curve
            Kernel-->>Pane: [kgmon] {cpu, ram, disk, gpus, t0} every 30 s
        end
        Kernel->>Kernel: assemble: log to remote ledger, write submission
        Kernel->>Kaggle: save /kaggle/working (kg_run.json, artifacts)
    end
    Claude->>kgkit: gpu wait {kernel} --collect (background)
    loop every 60 s
        kgkit->>Kaggle: kernels status
        opt first minutes of a GPU run
            kgkit->>Kaggle: read the log: KG_BAD_MACHINE?
            kgkit-->>Claude: bad machine: ask the user, then gpu repush {kernel} --yes
        end
    end
    kgkit->>Kaggle: kernels output
    kgkit->>WS: import ledger records (new ids), artifacts, hours used, free the reservation
    kgkit-->>Claude: ledger ids, CV, diagnostics (idle GPU, input-bound, pruned, deadline)
    alt screen
        Claude->>kgkit: ledger compare {a} {control} --fold 0
        Claude-->>User: PROMOTE / DISCARD / RE-TEST, GPU hours spent
    else full run
        Note over Claude,kgkit: edge checks ran remotely and were not imported
        Claude->>kgkit: audit check {id}, then the audit and exp finish of /kg-experiment
    end
```
