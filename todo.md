# Akilli — Next Session TODO & Ideas

## 1. Semantic Screenshot Retrieval (Beyond Exact Keyword/FTS5 Matching)
Currently, `_select_relevant_steps()` in `agent.py` uses SQLite FTS5 + keyword matching + dynamic distinct-window fallback (with simple plural singularization). It cannot match synonyms or cross-language queries like `"files"` → `"Documents"` or `"movie"` → `"film"`.

Two approaches to evaluate in the next session:
- **Option A — CPU Text Embeddings (`0 MB VRAM`)**
  - Index `window_title + ocr_text` per step using a lightweight CPU-only ONNX embedding model (e.g. `fastembed`) and store vectors in `activity.db`.
  - Best for local 8 GB VRAM setups: zero GPU memory used, fast cosine similarity search.
- **Option B — 2-Pass LLM Step Selection**
  - Pass 1: Send only the lightweight text timeline (`step_id | window_title | OCR snippet`) and let the LLM pick the 1–3 most relevant `step_id`s.
  - Pass 2: Attach the chosen screenshots and generate the final answer.
  - Best for the API backend: the LLM's own reasoning connects synonyms and intent without any extra embedding model.

## 2. Other Future Improvements
- **Global Hotkey for Quick Capture / Ask**: Trigger `"What's on my screen?"` from any app without switching windows first.
- **Session Export**: Export a session timeline + summary to Markdown.
- **Custom App Blocklist Editor in Settings UI**: Edit `excluded_window_titles` directly from the Settings modal instead of editing `akilli_config.json`.
