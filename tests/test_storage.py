import json
import os
import storage


def test_sqlite_insert_update_and_fts_search(tmp_path):
    session_dir = str(tmp_path / "session_test")
    storage.init_db(session_dir)

    sid1 = storage.insert_step(session_dir, {
        "timestamp": "2026-12-18T01:00:00",
        "trigger": "timer_heartbeat",
        "action": None,
        "captured_text_input": None,
        "window_title": "Yeni Metin Belgesi.txt - Not Defteri",
        "image_path": "images/step_001.jpg",
        "caption": None,
        "ocr_text": None,
    })
    sid2 = storage.insert_step(session_dir, {
        "timestamp": "2026-12-18T01:00:05",
        "trigger": "mouse_click",
        "action": "Clicked at (100, 200)",
        "captured_text_input": None,
        "window_title": "Google Chrome",
        "image_path": "images/step_002.jpg",
        "caption": None,
        "ocr_text": None,
    })

    assert sid1 == 1
    assert sid2 == 2
    assert storage.get_last_step_id(session_dir) == 2

    storage.update_step_annotations(session_dir, sid1, ocr_text="hello world secret line")
    steps = storage.load_steps(session_dir)
    assert len(steps) == 2
    assert steps[0]["ocr_text"] == "hello world secret line"

    hits = storage.search_steps_fts(session_dir, {"secret", "metin"})
    assert [h["step_id"] for h in hits] == [1]


def test_legacy_json_fallback(tmp_path):
    session_dir = str(tmp_path / "session_legacy")
    os.makedirs(session_dir)
    legacy_file = os.path.join(session_dir, storage.LEGACY_JSON_FILENAME)
    with open(legacy_file, "w", encoding="utf-8") as f:
        json.dump([
            {"step_id": 1, "timestamp": "t1", "trigger": "timer_heartbeat", "window_title": "VS Code"},
            {"step_id": 2, "timestamp": "t2", "trigger": "mouse_click", "window_title": "Terminal"},
        ], f)

    assert storage.get_last_step_id(session_dir) == 2
    steps = storage.load_steps(session_dir, limit=1)
    assert len(steps) == 1
    assert steps[0]["step_id"] == 2


def test_prune_old_images_keeps_ocr(tmp_path):
    session_dir = str(tmp_path / "session_prune")
    images_dir = os.path.join(session_dir, "images")
    os.makedirs(images_dir)
    storage.init_db(session_dir)

    for i in range(1, 6):
        rel = f"images/step_{i:03d}.webp"
        with open(os.path.join(session_dir, rel), "wb") as f:
            f.write(b"fakewebp")
        storage.insert_step(session_dir, {
            "timestamp": f"2026-12-18T03:00:0{i}",
            "trigger": "timer_heartbeat",
            "action": None,
            "captured_text_input": None,
            "window_title": "Editor",
            "image_path": rel,
            "caption": None,
            "ocr_text": f"ocr text {i}",
        })

    removed = storage.prune_old_images(session_dir, keep_last=2)
    assert removed == 3
    steps = storage.load_steps(session_dir)
    assert [s["image_path"] for s in steps] == [
        None, None, None, "images/step_004.webp", "images/step_005.webp"
    ]
    assert [s["ocr_text"] for s in steps] == [f"ocr text {i}" for i in range(1, 6)]
