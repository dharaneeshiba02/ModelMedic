---
trigger: model_decision
description: Full ModelMedic architecture, agents, failure types, stack and folder structure. Read when designing or changing any module.
---

# ModelMedic Architecture

## 6 Agents
1. **Inspector:** Runs detectors on validation data to flag failure types and severity.
2. **Investigator:** Runs diagnostics (SHAP, Fairlearn slice metrics, Evidently drift) to identify root causes.
3. **Strategist:** Uses the Smart Chooser to select the next repair action from diagnostic features.
4. **Fixer:** Applies the chosen repair to the training/validation pipeline without touching the vault.
5. **Verifier:** Plain deterministic code (never an LLM) that evaluates the repaired model on the locked VAULT set and checks stop rules.
6. **Chat Assistant:** Explains run evidence, repairs, and metrics to the user using only saved run logs.

## Failure Types
- **Core (3):** Subgroup drop, noisy labels, data shift.
- **Stretch (3):** Calibration drift, missing data, shortcut learning.

## Workflow
1. Split data 4-way: `train / validation / VAULT / test` (VAULT is locked from tuning).
2. **Detect** failures on validation (Inspector).
3. **Diagnose** root causes (Investigator).
4. **Choose** repair (Strategist / Smart Chooser).
5. **Apply** repair (Fixer).
6. **Verify** on VAULT (Verifier).
7. **Loop or stop** based on stop rules; present final candidate for **human approval**.

### Stop Rules
- Target performance/fairness metric reached.
- No improvement over the last 2-3 repairs.
- Hidden generous time cap exceeded.

## Smart Chooser & Evaluation
- **Model:** Contextual bandit selecting repair actions given diagnostic context.
- **Reward:** `problem_gain - harm_elsewhere - time_cost`.
- **Offline Evaluation:** Evaluated from a cached grid of pre-computed scenario/repair outcomes.
- **Baselines:** `random`, `try-everything`, `fixed playbook`, `LLM-only`.

## Repairs per Failure Type
- **Subgroup drop:** Group reweighting, threshold adjustment per group, Fairlearn mitigation.
- **Noisy labels:** Confident-learning / loss-based sample filtering, label smoothing, robust reweighting.
- **Data shift:** Importance reweighting, feature recalibration/alignment, targeted retraining on recent/shifted slices.
- **Stretch:** Platt/isotonic calibration (calibration), imputation/indicator repair (missing data), spurious-feature regularization/dropping (shortcut learning).

## Tech Stack
- **ML & Diagnostics:** Python, scikit-learn, XGBoost, pandas, SHAP, Fairlearn, Evidently.
- **Orchestration & Tracking:** LangGraph, MLflow (logging only).
- **Backend & Storage:** FastAPI + Server-Sent Events (SSE), MySQL 8 (runtime), SQLite (unit tests only).
- **Frontend:** React + Vite + TypeScript + Tailwind CSS + Recharts.

## Dashboard Pages
1. **Start Run** — upload `.pkl`, CSV, and settings (or launch benchmark scenario).
2. **Live Agent Steps** — real-time SSE stream of agent progress.
3. **Chat** — grounded Q&A with Chat Assistant over saved run evidence.
4. **Changes** — before/after metrics, slices, and applied repairs.
5. **Chooser Compare** — Smart Chooser vs. baselines on cached benchmark grid.
6. **Approve** — human-in-the-loop sign-off and model export.

## Folder Structure
```text
ModelMedic/
├── AGENTS.md
├── .agents/rules/          # Context, LLM, Python, and React rules
├── docs/                   # CONTEXT.md, PROGRESS.md, DECISIONS.md
├── src/modelmedic/         # Python source (splits, injectors, detectors, diagnostics,
│                           #   repairs, chooser, verifier, agents, llm/, api/, benchmark/)
├── tests/                  # Pytest unit, integration, and vault-leakage tests
└── frontend/               # React + Vite + TS + Tailwind + Recharts app
```
