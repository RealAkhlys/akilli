# akilli — Local AI Work Companion

**akilli** is a privacy-first AI assistant that observes your active screen, window titles, and interaction triggers, and lets you ask questions about what you are working on—either **100% locally** within an **8 GB VRAM** budget via Ollama or via an **OpenAI-compatible API** (Gemini, OpenAI, OpenRouter).

> It observes your actions when enabled; it does not perform automated actions on your system.

## Key Capabilities

- **0 MB VRAM Background Indexing (`agent.py`, `recorder.py`)**: Uses CPU-based **RapidOCR** (`rapidocr-onnxruntime`) by default to extract on-screen text without consuming GPU VRAM, leaving the full 8 GB VRAM for the chat VLM. Optional `moondream` VLM tagging is still supported.
- **Dual AI Backends (`agent.py`, `config.py`, `gui.py`)**:
  - **Ollama (Local)**: Supports `qwen3-vl:8b`, `qwen3-vl:4b`, and `qwen2.5vl:3b` with a **Low VRAM Mode (8B)** switch (`num_ctx=4096`, `1` image, `20` timeline steps, `1024px` width) so 8B models fit within 8 GB GPUs.
  - **API (OpenAI-Compat)**: Streams from any OpenAI-compatible endpoint (pre-configured for Google Gemini `gemini-3.5-flash-lite`; works with OpenAI/OpenRouter) using `0 MB` local VRAM. Set your key in **API Settings...** or via `AKILLI_API_KEY` / `GEMINI_API_KEY` / `OPENAI_API_KEY`.
- **SQLite + FTS5 Storage (`storage.py`)**: Stores session steps in `activity.db` (WAL mode) with full-text BM25 search across window titles, OCR text, tags, and typed text, with read fallback for legacy `activity_log.json` sessions.
- **Active-Monitor & Compressed Capture (`recorder.py`)**: Captures only the monitor containing the foreground window via `mss`, downscales to `1280px` JPEG, and skips near-duplicate frames (`hash_threshold=4`, `min_capture_interval_seconds=0.8`).
- **Privacy Controls (`config.py`, `gui.py`)**: Global keystroke capture defaults to **OFF** (toggleable in the sidebar), and sensitive windows (`1Password`, `Bitwarden`, `KeePass`, `InPrivate`, `Incognito`) plus the `AI Steps Copilot` window itself are automatically excluded.
- **Multi-Turn Copilot UI (`gui.py`, `main.py`)**: Features streaming answers, conversation history per session, quick-action chips (*"What's on my screen?"*, *"Summarize recent activity"*, *"Help with current error"*), and clickable attached screenshot previews.

## Setup

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Choose a backend:
   - **Local (Ollama)**: Install [Ollama](https://ollama.com/) and pull a model (e.g., `ollama pull qwen3-vl:8b` or `ollama pull qwen3-vl:4b`).
   - **API**: Get an API key (e.g., from Google AI Studio) and enter it in **API Settings...** in the GUI sidebar.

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

All defaults live in `config.py` and can be customized from the GUI sidebar (persisted to `akilli_config.json`, which is gitignored).

## Tests

```bash
pytest tests/ -v
```
