# The autonomous loop: `/kg-grind`

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

Experiments in a loop within a time or experiment budget, each one through the protocol of
[one experiment and its audit](kg-experiment.md).

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant DD as data-detective
    participant ER as experiment-runner
    participant VA as validation-auditor
    participant EA as ensemble-architect
    participant kgkit
    participant WS as Workspace

    User->>Claude: /kg-grind 4h [focus]
    Claude->>kgkit: grind start --session {sid} --budget 4h (or --resume)
    loop until BUDGET SPENT
        Claude->>kgkit: grind status (budget left, runs in flight)
        Claude->>kgkit: backlog list (refill from error-analyst / solution-researcher / findings list when short)
        Claude->>Claude: pick top idea by gain x prob / cost
        opt the idea owes a challenge (challenge tier {n})
            Claude->>kgkit: challenge dossier {n}
            Claude->>DD: challenge it (verdict recorded by challenge_stop.py)
            Note over Claude,DD: DROP: pick the next idea. PROBE: screen with KILL first. GO: run it
        end
        Claude->>kgkit: grind note --started {run} --cmd "..." (so a later session can resume)
        alt delegated
            Claude->>ER: run it
            ER->>WS: train, log, compare
            opt tier 1 or 2
                ER->>VA: audit the dossier
            end
            ER->>kgkit: exp finish {id} keep|discard|inconclusive --backlog {n}
            ER-->>Claude: result, audit verdict, decision recorded
        else inline (/kg-experiment protocol)
            Claude->>WS: train, log, compare
            opt tier 1 or 2
                Claude->>VA: audit the dossier
            end
            Claude->>kgkit: exp finish {id} keep|discard|inconclusive --backlog {n}
        end
        opt a keep whose errors: line says CHANGED
            Claude->>kgkit: errors {id}
            Claude->>Claude: error-analyst on that digest, ideas into the backlog
        end
        par while a long run is in flight, at a new phase or on a PLATEAU
            Claude->>DD: investigate the data (CPU only)
            DD->>kgkit: scan, findings add / set, backlog add --source detective
        end
        opt every ~3 keeps
            Claude->>EA: refresh the ensemble
            EA->>kgkit: blend, compare with the best accepted blend
        end
        opt many decisions on the same folds
            Claude->>kgkit: recheck
        end
    end
    Claude->>kgkit: grind stop --reason "..."
    Claude-->>User: final report: kept, discarded, challenges and calibration, findings, CV gain, GPU hours
```
