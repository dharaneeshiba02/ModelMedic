# ModelMedic — Project Context

## Overview
ModelMedic is an agentic ML debugging and repair system. Given a trained model (`.pkl` sklearn or XGBoost pipeline), a CSV dataset, and a settings file (target column, sensitive columns), it detects model failures, diagnoses root causes, selects and applies a targeted repair, verifies the result on a locked vault set, and explains all changes via a grounded chatbot and dashboard. A benchmark mode injects synthetic failures with known ground truth to evaluate detection, diagnosis, and repair selection.

## Key Decisions Made
- **3 Core Failure Types:** Subgroup drop, noisy labels, and data shift (stretch goals: calibration drift, missing data, shortcut learning).
- **4-Way Data Split:** `train / validation / VAULT / test`. Only the deterministic Verifier reads VAULT labels and predictions; scenario construction may apply a feature-only transform to VAULT rows.
- **Inputs & Modes:** Production mode accepts `model.pkl` + CSV + settings file (target column, sensitive columns). Benchmark mode injects controlled failures with ground truth.
- **Free Tools Only:** Open-source Python/React stack and free-tier hosted LLM APIs only.
- **No Docker for Now:** Run locally with Python venv and Node/Vite; an optional Dockerfile may be added later.
- **No Local LLM:** Dev machines have 8 GB RAM (~2 GB free), so local LLMs are out of scope; use hosted free LLM APIs (`google_ai_studio`, `groq`, `nvidia_nim`, `deepseek_flash`) plus `fake` and `template` modes.
- **Chunked Benchmarks:** Benchmark runs execute in chunks, persisting each scenario to SQLite so work can run across Colab/Kaggle or teammates' laptops.

## Team Roles (4 Members)
- **Member 1 — Data & Evaluation:** 4-way splits, failure injectors, benchmark runner, SQLite persistence, offline evaluation metrics.
- **Member 2 — ML Research:** Detectors, diagnostics (SHAP, Fairlearn, Evidently), repair implementations, Smart Chooser contextual bandit & baselines.
- **Member 3 — Agents & LLM:** LangGraph 6-agent workflow, Verifier & stop rules, `llm/client.py` provider switch, evidence grounding, number checker.
- **Member 4 — Backend & React:** FastAPI endpoints, SSE streaming, React + Vite + TypeScript + Tailwind + Recharts dashboard (6 pages).

## 12-Week Plan & Minimal-Demo Cut Line
- **Weeks 1–3:** Splits, 3 core injectors, detectors, diagnostics, basic repairs, and unit/leakage tests.
- **Weeks 4–6:** Verifier, LangGraph agent loop, `llm/client.py` + number checker, SQLite logging, FastAPI + SSE skeleton.
- **Weeks 7–9:** Smart Chooser bandit, cached benchmark grid, baseline comparisons, React dashboard (all 6 pages).
- **Weeks 10–12:** Full chunked benchmark runs, end-to-end testing, UI polish, evaluation analysis, and final write-up.
- **Minimal-Demo Cut Line (if time is short):** Deliver the 3 core failure types, deterministic Verifier, grounded Chat Assistant with number checker, FastAPI + SSE backend, and Start Run / Live Agent Steps / Chat / Changes / Approve pages using at least one working repair per core failure type.
