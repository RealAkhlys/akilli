import json
import os
from dataclasses import asdict, dataclass, field

CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "akilli_config.json")


@dataclass
class AkilliConfig:
    # Model & Inference (sized for <= 8 GB VRAM)
    backend: str = "ollama"  # "ollama" or "api"
    low_vram_mode: bool = True  # shrinks num_ctx/images/resolution for 8GB GPUs
    chat_model: str = "qwen3-vl:8b"
    available_chat_models: list[str] = field(
        default_factory=lambda: ["qwen3-vl:8b", "qwen3-vl:4b", "qwen2.5vl:3b"]
    )
    tagger_mode: str = "ocr"  # "ocr" (0 MB VRAM), "vlm" (moondream), or "off"
    tagger_model: str = "moondream"
    chat_num_ctx: int = 8192
    max_context_images: int = 3
    max_timeline_steps: int = 50
    top_matches_to_expand: int = 1
    vlm_max_image_width: int = 1280
    tagger_keep_alive: str = "60m"
    chat_model_keep_alive: str = "5m"

    # OpenAI-Compatible API Backend (Gemini, OpenAI, OpenRouter, etc.)
    api_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    api_model: str = "gemini-3.5-flash-lite"
    api_key: str = ""

    # Capture & Tagging
    heartbeat_seconds: float = 2.0
    hash_threshold: int = 4
    min_capture_interval_seconds: float = 0.8
    tag_min_interval_seconds: float = 6.0
    max_image_width: int = 1280
    active_monitor_only: bool = True
    debug: bool = True

    # Storage
    base_dir: str = field(default_factory=os.getcwd)
    max_total_storage_mb: int = 1000
    max_session_age_days: int = 7
    max_images_per_session: int = 100

    # Privacy
    capture_keystrokes: bool = False
    excluded_window_titles: list[str] = field(
        default_factory=lambda: ["1Password", "Bitwarden", "KeePass", "InPrivate", "Incognito"]
    )
    gui_window_title_marker: str = "AI Steps Copilot"

    def effective_chat_params(self) -> tuple[int, int, int, int]:
        """Returns (num_ctx, max_images, max_timeline_steps, vlm_max_width)."""
        if self.backend == "ollama" and self.low_vram_mode:
            return (4096, 1, 20, 1024)
        return (
            self.chat_num_ctx,
            self.max_context_images,
            self.max_timeline_steps,
            self.vlm_max_image_width,
        )


def load_config(config_path: str = CONFIG_FILE) -> AkilliConfig:
    """Loads AkilliConfig from disk if present, otherwise returns defaults."""
    cfg = AkilliConfig()
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for key, value in data.items():
                if hasattr(cfg, key):
                    setattr(cfg, key, value)
        except Exception as e:
            print(f"⚠️ Failed to load config overrides ({config_path}): {e}")
    return cfg


def save_config(cfg: AkilliConfig, config_path: str = CONFIG_FILE) -> None:
    """Persists user-configurable settings to disk atomically."""
    tmp_path = f"{config_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, config_path)


settings = load_config()
