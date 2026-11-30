# One experiment and its audit: `/kg-experiment`

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

One change against the accepted baseline, judged by a paired comparison. Before it runs, an idea that owes a
challenge (tier 1 or 2: GPU hours, a big claim, a long build) goes to `data-detective`
([the challenge](kg-ideas.md#the-challenge-when-a-picked-idea-owes-one)). After it, the edge checks
(`kgkit/edgecheck.py`) decide how closely it must be audited. `exp finish` refuses a keep that owes its audit.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant DD as data-detective
    participant ER as experiment-runner
    participant VA as validation-auditor
    participant AS as audit_stop.py
    participant kgkit
    participant WS as Workspace

    User->>Claude: /kg-experiment "{hypothesis}"
    Claude->>kgkit: backlog set {n} --status running
    opt challenge: idea #{n} is tier 1 or 2
        Claude->>kgkit: challenge dossier {n} --out work/challenge/{n}.md
        Claude->>DD: challenge the idea in the dossier
        DD-->>Claude: VERDICT recorded on the idea by challenge_stop.py
        alt DROP
            Claude-->>User: idea closed with the evidence
        else PROBE
            Claude->>WS: the cheap run KILL names first, discard if its result shows
        end
    end
    Claude->>Claude: restate the single change, baseline id, success rule (paired gain >= ~2 SE)
    alt delegate the whole run
        Claude->>ER: run this hypothesis
        Note over ER,WS: same steps as the inline branch: implement, train, log, audit, exp finish
        ER-->>Claude: ledger id, verdict, audit verdict, decision recorded
    else inline
        Claude->>WS: change behind a flag in the existing script
        Claude->>WS: script --smoke, then --bench (or kgkit bench --run) when input pipeline or model size changed
        Claude->>WS: full run on frozen folds --parent {baseline} --change "..." --change-kind {kind}
        WS->>kgkit: Ledger().log: record, OOF / test / vault preds
        kgkit->>kgkit: paired comparison with the nearest kept ancestor
        kgkit->>kgkit: edge checks (one-change, gain-size, oof-vs-test, siblings...)
        kgkit-->>Claude: per-fold deltas, verdict, audit: tier N, the exp finish call
        alt tier 0
            Note over Claude: nothing to audit
        else tier 1 (edge or blend step) or tier 2 (root, or no exact code: full audit)
            Claude->>kgkit: audit dossier {id} --out work/audit/{id}.md
            Claude->>VA: audit the dossier
            VA->>WS: read code diff, folds, preds
            VA-->>AS: SubagentStop: report ending AUDITED: {id} against {parent} / VERDICT: ...
            alt lines missing or record unknown
                AS-->>VA: block once: add the two lines
            else
                AS->>WS: record verdict in audits.jsonl
            end
        end
        Claude->>kgkit: exp finish {id} keep|discard|inconclusive "{why}" --backlog {n}
        kgkit->>WS: audit gate: keep needs the audit (or --unaudited), LEAKING lineage cannot be kept
        kgkit->>WS: decision, new accepted baseline on keep, backlog idea result
    end
    Claude-->>User: verdict with numbers, next experiment
    Note over Claude,AS: At Stop / SubagentStop of experiment-runner, audit_stop.py holds the turn once for any run logged this session that still owes its audit
```
