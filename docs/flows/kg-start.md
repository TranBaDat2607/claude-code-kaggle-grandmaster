# Bootstrap: `/kg-start`

[All flows](../sequence-diagrams.md): participants, the overview and the other flows. The
[reference](../reference.md) has the detail behind each step.

From a competition slug to a validated first submission file and an audited baseline.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Claude
    participant CA as competition-analyst
    participant VA as validation-auditor
    participant AS as audit_stop.py
    participant kgkit
    participant WS as Workspace
    participant Vault
    participant Kaggle

    User->>Claude: /kg-start {slug}
    Claude->>Kaggle: kaggle --version, competitions files {slug} (auth + rules accepted?)
    Claude->>WS: git init if not a repo
    Claude->>kgkit: permissions (offer --write once)
    par recon
        Claude->>CA: research {slug}
        CA->>Kaggle: overview, metric, rules, timeline, top notebooks, discussions
        CA->>WS: reports/recon.md, competition.json facts
        CA-->>Claude: recon summary
    and data
        Claude->>Kaggle: competitions download {slug} -p data/
        Kaggle-->>WS: data/
    end
    Claude->>kgkit: init {slug} --metric --task --target --id-col --deadline
    kgkit->>WS: competition.json, CLAUDE.md, .gitignore, git hooks, src/ artifacts/ subs/ reports/ work/ studies/
    Claude->>kgkit: audit-repo, ledger phase "baselines"
    Claude->>WS: src/metric.py + unit test
    Claude->>kgkit: eda, adv (or data-detective agent for non-tabular data)
    Claude->>kgkit: folds ... --vault 0.1
    alt enough data
        kgkit->>Vault: labels of the sealed rows
        kgkit->>WS: train.csv without them, data/vault.csv without target, folds.csv (vault fold = -2)
    else SMALL DATA or TOO NOISY
        kgkit-->>Claude: nothing sealed yet: vault size test, then vault seal --frac F or no vault
    end
    Claude->>WS: src/train_*.py from templates/
    Claude->>WS: python src/train_*.py (logs to the ledger, writes subs/{id}.csv)
    opt tabular
        Claude->>WS: same script with --model linear and --model mlp
    end
    Claude->>kgkit: validate subs/{id}.csv
    Claude->>kgkit: audit dossier {id} --out work/audit/{id}.md
    Claude->>VA: audit the dossier
    VA-->>AS: SubagentStop with AUDITED / VERDICT lines
    AS->>WS: append to .kaggle-gm/audits.jsonl (by validation-auditor)
    alt LEAKING or SUSPICIOUS
        Claude->>WS: fix, re-run, re-audit
    end
    Claude->>kgkit: ledger decide {id} baseline (refused while the full audit is missing)
    Claude->>kgkit: backlog add ... from recon ideas, backlog render
    Claude->>WS: git commit (code, folds, CLAUDE.md, .kaggle-gm/)
    Claude-->>User: recon summary, CV scheme, baseline CV, submission ready, top 5 ideas
```
