from types import SimpleNamespace
from PIL import Image

import recorder
from config import settings
import storage


def test_excluded_window_blocks_recording(monkeypatch):
    monkeypatch.setattr(settings, "excluded_window_titles", ["1Password", "Incognito"])
    monkeypatch.setattr(recorder, "get_active_window_title", lambda: "Bank Login - InPrivate - Edge")
    assert recorder.is_excluded_window() is False

    monkeypatch.setattr(recorder, "get_active_window_title", lambda: "My Vault - 1Password")
    assert recorder.is_excluded_window() is True
    assert recorder.is_recording_blocked() is True


def test_keystroke_capture_respects_toggle_and_backspace(monkeypatch):
    recorder._reset_session_state()
    monkeypatch.setattr(recorder, "is_recording_blocked", lambda: False)

    # Disabled by default: characters should not buffer
    monkeypatch.setattr(settings, "capture_keystrokes", False)
    recorder.on_press(SimpleNamespace(char="a"))
    assert recorder.input_buffer == []

    # Enabled: characters buffer and backspace pops
    monkeypatch.setattr(settings, "capture_keystrokes", True)
    recorder.on_press(SimpleNamespace(char="a"))
    recorder.on_press(SimpleNamespace(char="b"))
    recorder.on_press(recorder.keyboard.Key.backspace)
    assert recorder.input_buffer == ["a"]


def test_process_and_commit_step_saves_jpeg_and_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "base_dir", str(tmp_path))
    monkeypatch.setattr(settings, "tagger_mode", "off")
    monkeypatch.setattr(recorder, "is_recording_blocked", lambda: False)
    monkeypatch.setattr(recorder, "get_active_window_title", lambda: "Notepad")
    monkeypatch.setattr(recorder, "_grab_screen", lambda: Image.new("RGB", (1920, 1080), color="white"))

    session_dir = recorder.init_new_session()
    step_id = recorder.process_and_commit_step("mouse_click", "Clicked at (10, 10)")

    assert step_id == 1
    steps = storage.load_steps(session_dir)
    assert len(steps) == 1
    assert steps[0]["image_path"] == "images/step_001.webp"
    with Image.open(f"{session_dir}/{steps[0]['image_path']}") as saved:
        assert saved.width == settings.max_image_width


def test_rename_and_delete_session(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "base_dir", str(tmp_path))
    session_dir = recorder.init_new_session()

    recorder.rename_session(session_dir, "Rust Study")
    sessions = recorder.get_all_sessions()
    assert len(sessions) == 1
    assert sessions[0]["label"] == "Rust Study"
    assert sessions[0]["display_name"].startswith("Rust Study (session_")

    assert recorder.delete_session(session_dir) is True
    assert recorder.get_all_sessions() == []
