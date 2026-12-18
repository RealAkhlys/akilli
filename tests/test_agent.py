import os
from unittest.mock import MagicMock
from PIL import Image

import agent
from config import settings
import storage


def _make_session_with_images(tmp_path, count=5):
    session_dir = str(tmp_path / "session_agent")
    images_dir = os.path.join(session_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    storage.init_db(session_dir)

    titles = [
        "Yeni Metin Belgesi.txt - Not Defteri",
        "Google Chrome",
        "Windows PowerShell",
        "Yeni Metin Belgesi.txt - Not Defteri",
        "Visual Studio Code",
    ]
    ocrs = [
        "old note text",
        "nvidia-smi documentation",
        "pip install mss",
        "deleted line backup_2026",
        "def main(): pass",
    ]

    for i in range(count):
        rel = f"images/step_{i + 1:03d}.jpg"
        Image.new("RGB", (64, 64), color=(i * 40, 10, 10)).save(os.path.join(session_dir, rel))
        storage.insert_step(session_dir, {
            "timestamp": f"2026-12-18T01:00:0{i}",
            "trigger": "timer_heartbeat",
            "action": None,
            "captured_text_input": None,
            "window_title": titles[i],
            "image_path": rel,
            "caption": None,
            "ocr_text": ocrs[i],
        })
    return session_dir


def test_recency_and_fts_retrieval_caps_images(tmp_path):
    session_dir = _make_session_with_images(tmp_path)
    brain = agent.AIBrain()

    timeline, images = brain.prepare_context(
        session_dir, user_prompt="what did i just delete from txt", max_images=3
    )
    assert "deleted line backup_2026" in timeline
    assert len(images) <= 3
    # Step 4 is the more recent "Yeni Metin Belgesi.txt" match
    assert any("step_004.jpg" in p for p in images)


def test_stream_query_includes_history_and_ocr_skips_vlm_unload(tmp_path, monkeypatch):
    session_dir = _make_session_with_images(tmp_path, count=2)
    monkeypatch.setattr(settings, "backend", "ollama")
    monkeypatch.setattr(settings, "low_vram_mode", True)
    monkeypatch.setattr(settings, "tagger_mode", "ocr")

    brain = agent.AIBrain()
    mock_client = MagicMock()
    mock_client.chat.return_value = iter([{"message": {"content": "Hello!"}}])
    brain.client = mock_client

    history = [
        {"role": "user", "content": "prev q"},
        {"role": "assistant", "content": "prev a"},
    ]
    out = "".join(brain.stream_query(session_dir, "what is on screen", history=history))
    assert out == "Hello!"

    mock_client.generate.assert_not_called()
    call_kwargs = mock_client.chat.call_args.kwargs
    assert call_kwargs["think"] is False
    assert call_kwargs["options"]["num_ctx"] == settings.effective_chat_params()[0]
    msgs = call_kwargs["messages"]
    assert msgs[1]["content"] == "prev q"
    assert msgs[2]["content"] == "prev a"
    assert msgs[-1]["role"] == "user"


def test_low_vram_mode_switches_params(monkeypatch):
    monkeypatch.setattr(settings, "backend", "ollama")
    monkeypatch.setattr(settings, "low_vram_mode", True)
    assert settings.effective_chat_params() == (4096, 1, 20, 1024)

    monkeypatch.setattr(settings, "low_vram_mode", False)
    assert settings.effective_chat_params() == (
        settings.chat_num_ctx,
        settings.max_context_images,
        settings.max_timeline_steps,
        settings.vlm_max_image_width,
    )


def test_api_backend_streaming(tmp_path, monkeypatch):
    session_dir = _make_session_with_images(tmp_path, count=2)
    monkeypatch.setattr(settings, "backend", "api")
    monkeypatch.setattr(settings, "api_key", "test-key")
    monkeypatch.setattr(settings, "api_base_url", "https://api.example.com/v1")
    monkeypatch.setattr(settings, "api_model", "gemini-2.5-flash")

    sse_lines = [
        b'data: {"choices": [{"delta": {"content": "Hello "}}]}\n',
        b'data: {"choices": [{"delta": {"content": "API!"}}]}\n',
        b"data: [DONE]\n",
    ]
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = iter(sse_lines)
    mock_resp.__exit__.return_value = False
    monkeypatch.setattr(agent.urllib.request, "urlopen", lambda req, timeout=60: mock_resp)

    brain = agent.AIBrain()
    out = "".join(brain.stream_query(session_dir, "what is on screen"))
    assert out == "Hello API!"


def test_broad_prompt_samples_distinct_windows(tmp_path):
    session_dir = str(tmp_path / "session_broad")
    images_dir = os.path.join(session_dir, "images")
    os.makedirs(images_dir)
    storage.init_db(session_dir)

    titles = ["Microsoft Edge", "Yeni Metin Belgesi.txt", "VS Code", "VS Code", "VS Code"]
    for i, title in enumerate(titles, start=1):
        rel = f"images/step_{i:03d}.webp"
        Image.new("RGB", (32, 32)).save(os.path.join(session_dir, rel))
        storage.insert_step(session_dir, {
            "timestamp": f"2026-12-18T03:00:0{i}",
            "trigger": "timer_heartbeat",
            "action": None,
            "captured_text_input": None,
            "window_title": title,
            "image_path": rel,
            "caption": None,
            "ocr_text": None,
        })

    brain = agent.AIBrain()
    _, images = brain.prepare_context(session_dir, user_prompt="check everything i did", max_images=3)
    # Should pick Edge (1), Notepad (2), and newest VS Code (5) rather than 3, 4, 5
    assert [os.path.basename(p) for p in images] == ["step_001.webp", "step_002.webp", "step_005.webp"]

