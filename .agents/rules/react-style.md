---
trigger: glob
globs: "frontend/**"
---

# React & Frontend Rules

- **Stack:** React + Vite + TypeScript + Tailwind CSS.
- **Typed API Client:** Centralize all backend requests in a typed API client at `src/api/client.ts` (within `frontend/`).
- **Live Updates:** Stream live agent steps via Server-Sent Events (SSE), with polling as an automatic fallback.
- **Visualizations:** Build all charts and metric comparisons with Recharts.
- **Thin UI:** Keep all ML, repair, chooser, and verification business logic in the Python backend—no business logic in the UI.
- **No Secrets:** Never place API keys, tokens, or `.env` secrets in the frontend codebase or Vite build.
