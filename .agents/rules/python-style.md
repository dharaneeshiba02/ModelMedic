---
trigger: glob
globs: "**/*.py"
---

# Python Style & Testing Rules

- **Typing & Layout:** Use type annotations throughout and follow the `src/` package layout (`src/modelmedic/...`).
- **Determinism:** Fix random seeds (`random_state` / `seed`) everywhere so splits, injections, diagnostics, and repairs are reproducible.
- **Test Coverage:** Write a unit test for every injector, detector, and repair module.
- **Vault Leakage Test:** Maintain an explicit leakage test asserting that VAULT row indices/data never appear in training, validation, or repair fitting steps.
- **Resource Limits:** Keep `n_jobs <= 2` in sklearn/XGBoost/parallel calls because dev laptops have ~2 GB free RAM.
- **Benchmark Persistence:** Save benchmark results to SQLite incrementally after every scenario so chunked runs never lose progress.
