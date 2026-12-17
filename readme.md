# akilli — Local AI Work Companion

**akilli** is a local, privacy-first AI assistant that watches your screen activity, window titles, and input triggers, and lets you ask questions about what you have been working on using local vision models via [Ollama](https://ollama.com/).

> It can observe your actions when enabled; it does not perform automated actions on your system.

## Features

- **Passive Activity Recording (`recorder.py`)**: Captures screenshots on mouse clicks, Enter key presses, and periodic heartbeats (`X_SECONDS`), skipping near-duplicate frames via perceptual hashing (`HASH_THRESHOLD`).
- **Auto-Pause on Copilot Focus**: Automatically pauses recording and keystroke buffering while the `AI Steps Copilot` GUI window is focused.
- **Background Screenshot Tagging (`agent.py`)**: Uses a lightweight resident vision model (`moondream`) to generate short tags for captured screenshots, while `qwen3-vl:8b` handles interactive Q&A on demand with explicit VRAM handoff.
- **Relevant Context Retrieval**: Matches your prompt against window titles, tags, and typed text, attaches the top matching screenshots (with temporal neighbors) labeled by step ID, and streams responses.
- **Desktop GUI & CLI**: Run `gui.py` for the `customtkinter` desktop interface or `main.py` for the terminal streaming chat.
- **Automatic Storage Cleanup**: Prunes sessions older than `MAX_SESSION_AGE_DAYS` or when total size exceeds `MAX_TOTAL_STORAGE_MB`.

## Requirements

- Python 3.11+ (tested on Python 3.14)
- [Ollama](https://ollama.com/) running locally with:
  - `qwen3-vl:8b` (chat / reasoning VLM)
  - `moondream` (background screenshot tagger)
- Python packages:
  ```bash
  pip install ollama customtkinter pillow imagehash pynput
  ```

## Usage

- **GUI mode (recommended):**
  ```bash
  python gui.py
  ```
- **CLI mode:**
  ```bash
  python main.py
  ```

## Configurable Parameters

In `recorder.py`:
```python
DEBUG = True
X_SECONDS = 2.0
HASH_THRESHOLD = 1
BASE_DIR = os.getcwd()

MAX_TOTAL_STORAGE_MB = 1000
MAX_SESSION_AGE_DAYS = 7

TAG_MIN_INTERVAL_SECONDS = 6
MAX_IMAGE_WIDTH = 1280
```

In `agent.py`:
```python
MAX_CONTEXT_IMAGES = 3
MAX_TIMELINE_STEPS = 50
VLM_MAX_IMAGE_WIDTH = 1280
TOP_MATCHES_TO_EXPAND = 1

CHAT_NUM_CTX = 8192
TAGGER_KEEP_ALIVE = "60m"
CHAT_MODEL_KEEP_ALIVE = "5m"
```
