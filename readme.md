# akilli — Local AI Work Companion

**akilli** is a privacy-first AI assistant that observes your active screen, window titles, and interaction triggers, and lets you ask questions about what you are working on—either **100% locally** within an **8 GB VRAM** budget via Ollama or via an **OpenAI-compatible API** (Gemini, OpenAI, OpenRouter).

> It observes your actions when enabled; it does not perform automated actions on your system.

## Key Capabilities

- **0 MB VRAM Background Indexing (`agent.py`, `recorder.py`)**: Uses CPU-based **RapidOCR** (`rapidocr-onnxruntime`) by default to extract on-screen text without consuming GPU VRAM, leaving the full 8 GB VRAM for the chat VLM. Optional `moondream` VLM tagging is still supported.
- **Dual AI Backends (`agent.py`, `config.py`, `gui.py`)**:
  - **Ollama (Local)**: Supports `qwen3-vl:8b`, `qwen3-vl:4b`, and `qwen2.5vl:3b` with a **Low VRAM Mode (8B)** switch (`num_ctx=4096`, `1` image, `20` timeline steps, `1024px` width, `100`-char OCR snippets) so 8B models fit within 8 GB GPUs.
  - **API (OpenAI-Compat)**: Streams from any OpenAI-compatible endpoint (pre-configured for Google Gemini `gemini-3.5-flash-lite`; works with OpenAI/OpenRouter) using `0 MB` local VRAM, `3` images, `50` steps, and `250`-char OCR snippets. Set your key in **Settings** or via `AKILLI_API_KEY` / `GEMINI_API_KEY` / `OPENAI_API_KEY`.
- **SQLite + FTS5 Storage (`storage.py`)**: Stores session steps in `activity.db` (WAL mode) with full-text BM25 search across window titles, OCR text, tags, and typed text, plus read fallback for legacy `activity_log.json` sessions.
- **Dynamic Context Retrieval (`agent.py`)**: Combines FTS5 + keyword scoring (including automatic singular matching for plurals) + recency boost, and dynamically samples across **distinct open windows** when broad summary prompts have no specific keyword matches.
- **WebP & Rolling Image Retention (`recorder.py`, `storage.py`)**: Captures only the active monitor via `mss`, saves compressed `1280px` **WebP** (`quality=75`), skips near-duplicate frames (`hash_threshold=4`, `min_capture_interval_seconds=0.8`), and keeps the newest `100` images per session while preserving all OCR/timeline rows forever.
- **Privacy Controls (`config.py`, `gui.py`)**: Global keystroke capture defaults to **OFF** (toggleable in Settings), and sensitive windows (`1Password`, `Bitwarden`, `KeePass`, `InPrivate`, `Incognito`) plus all `AI Steps Copilot` windows (main, settings, and screenshot previews) are automatically excluded.
- **Modern Copilot UI (`gui.py`)**: Collapsible sidebar with session **Label** / **Delete**, dedicated **Settings** modal that adapts to the selected backend, Markdown-rendered AI replies, multi-line input (`Enter` to send, `Shift+Enter` for newline), quick-action chips, and clickable attached-screenshot previews.

## Setup

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Choose a backend:
   - **Local (Ollama)**: Install [Ollama](https://ollama.com/) and pull a model (e.g., `ollama pull qwen3-vl:8b` or `ollama pull qwen3-vl:4b`).
   - **API**: Get an API key (e.g., from Google AI Studio) and enter it in **Settings** in the GUI.

## Usage

- **GUI mode (recommended):**
  ```bash
  python gui.py
  ```
- **CLI mode:**
  ```bash
  python main.py
  ```

## Configuration

All defaults live in `config.py` and can be customized from the GUI **Settings** window (persisted to `akilli_config.json`, which is gitignored).

## Tests

```bash
pytest tests/ -v
```
