# Ideas, findings and challenges: `/kg-ideas`

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

The backlog of ranked ideas, and the red team around it. `data-detective` investigates the data on its own questions
(not from the backlog) and records them in the findings ledger, which this command reads. An idea that asks for real
compute or makes a bold claim owes a **challenge** (its tier is set by code, not by the model); the challenge runs
when the idea is picked ([`/kg-experiment`](kg-experiment.md), [`/kg-grind`](kg-grind.md)), so an idea never picked
costs nothing.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant EA as error-analyst
    participant SR as solution-researcher
    participant DD as data-detective
    participant kgkit
    participant WS as Workspace
    participant Kaggle

    User->>Claude: /kg-ideas
    Note over Claude,WS: the command loaded with backlog list --all and findings list
    par error analysis
        Claude->>kgkit: errors {baseline} (failing groups, in points of the metric)
        Claude->>EA: that digest: look at the samples and say why
        EA-->>Claude: causes counted, ideas
    and prior art and the forum
        Claude->>SR: winning solutions, public notebooks
        SR->>Kaggle: kernels, discussions sync / search
        SR-->>Claude: ideas with sources
    and investigation (no findings yet, none since the last phase, or a PLATEAU)
        Claude->>DD: investigate the data
        DD->>kgkit: findings list --all (never ask twice)
        DD->>kgkit: scan all data/train.csv --test ... [--oof {id}]
        loop own questions: how the data was made, the test split, assumptions, scans, the model's errors
            DD->>WS: predict, then a check in src/eda/
            DD->>kgkit: findings add "{question}" --lens ..., findings set {k} --status confirmed|refuted --evidence
        end
        DD->>kgkit: backlog add "{idea}" --source detective --evidence "finding #{k}: ..."
        DD-->>Claude: confirmed findings ranked by what they change, open questions
    end
    Claude->>Claude: drop ideas a confirmed finding rules out
    Claude->>kgkit: backlog add ... --gain --prob --cost --source --first-experiment
    Claude->>kgkit: challenge tier
    kgkit-->>Claude: tier 0 run / 1 challenge (GPU hours, gain >= 4, long build, forum claim) / 2 (leak or gain-5 claim)
    Claude->>kgkit: backlog render
    Claude-->>User: top 10, marking those that owe a challenge
```

## The challenge, when a picked idea owes one

```mermaid
sequenceDiagram
    autonumber
    participant Claude
    participant DD as data-detective
    participant CS as challenge_stop.py
    participant kgkit
    participant WS as Workspace
    participant Kaggle

    Claude->>kgkit: backlog set {n} --status running (or gpu push --backlog {n})
    kgkit-->>Claude: challenge: idea #{n} is tier k, owed
    Claude->>kgkit: challenge dossier {n} --out work/challenge/{n}.md
    kgkit->>WS: request in challenges.jsonl; dossier with the claim only (no evidence) + related findings
    Claude->>DD: challenge the idea in the dossier
    DD->>DD: write each assumption the idea needs and how it could fail (blind)
    DD->>WS: checks in src/eda/, kgkit scan
    DD->>kgkit: findings add ... --idea {n}
    DD->>kgkit: challenge evidence {n} (what it rests on, closed ideas and runs like it)
    DD->>Kaggle: discussions search, notebooks: evidence against it
    DD-->>CS: SubagentStop: report ending CHALLENGED: #{n} / VERDICT / PROB / KILL
    alt lines missing or bad
        CS-->>DD: block once: add the four lines
    else
        CS->>WS: verdict in challenges.jsonl (by data-detective), backlog: challenge, prob (prob_before kept), kill
    end
    alt GO
        Claude->>WS: run the idea
    else PROBE
        Claude->>WS: the cheap run KILL names first (a screen, one fold, a data check)
        Note over Claude,WS: KILL's result shows: discard; otherwise run the idea
    else DROP (hard evidence only)
        kgkit->>WS: idea dropped, result "dropped by challenge: {evidence}"
        Claude->>Claude: pick the next idea
    end
    Note over Claude,kgkit: challenge calibration: Brier of prob_before vs prob against keep / discard, once 5 are decided
```
