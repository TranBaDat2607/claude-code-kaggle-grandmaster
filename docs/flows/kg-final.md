# Final selection and the vault: `/kg-final`

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

Kaggle has no API to select final submissions, so the user does that on the website, and `kgkit final` reads the
selection back.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant VA as validation-auditor
    participant kgkit
    participant WS as Workspace
    participant Vault
    participant Kaggle

    User->>Claude: /kg-final
    Claude->>kgkit: ledger best -n 20, ledger compare {a} {b} --public-n
    Claude->>kgkit: final pick
    kgkit->>WS: simulate the private LB on candidates' OOF
    kgkit-->>Claude: ranked sets of k finals, caveats
    Claude->>kgkit: recheck
    loop each pick, only the picks
        Claude->>kgkit: vault check {id}
        kgkit->>Vault: score the sealed rows
        kgkit-->>Claude: PASS / FAIL and checks left (never a score)
    end
    opt no checks left for a pick
        Claude->>kgkit: final --accept-unvaulted {id} --why "..."
        kgkit->>WS: record the exception in reports/final-selection.md
    end
    Claude->>kgkit: findings list --status open
    kgkit-->>Claude: open questions on the split, a shift or a leak: a caveat on each pick they could hit
    Claude->>kgkit: audit status {picks}
    loop each missing audit, root first
        Claude->>kgkit: audit dossier {id}
        Claude->>VA: audit the dossier
    end
    Claude->>kgkit: vault open
    kgkit->>WS: return vault rows (fold = -1), print a retrain line for each recorded pick
    Claude->>WS: retrain picks, kgkit validate files
    Claude->>Kaggle: submit retrained files (through the submit guard)
    Claude->>kgkit: final
    kgkit->>Kaggle: which submissions are selected?
    kgkit-->>Claude: selection, BLOCKED picks without a vault pass, deadline UTC / local
    Claude->>WS: write reports/final-selection.md
    Claude-->>User: select these on kaggle.com before the deadline
    User->>Kaggle: tick the finals on the Submissions page
    Claude->>kgkit: final
    kgkit->>Kaggle: read the selection back
    kgkit->>WS: record final_picks + final_picks_confirmed in competition.json
```
