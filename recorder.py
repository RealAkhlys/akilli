import ctypes
import ctypes.wintypes
import json
import os
import platform
import queue
import shutil
import threading
import time
from datetime import datetime, timedelta

import imagehash
from PIL import Image, ImageGrab
from pynput import keyboard, mouse

try:
    import mss
except ImportError:
    mss = None

from config import settings
import storage

# Backwards-compatible module aliases (read dynamically from settings where mutable)
DEBUG = settings.debug
X_SECONDS = settings.heartbeat_seconds
HASH_THRESHOLD = settings.hash_threshold
BASE_DIR = settings.base_dir
MAX_TOTAL_STORAGE_MB = settings.max_total_storage_mb
MAX_SESSION_AGE_DAYS = settings.max_session_age_days
TAG_MIN_INTERVAL_SECONDS = settings.tag_min_interval_seconds
MAX_IMAGE_WIDTH = settings.max_image_width
GUI_WINDOW_TITLE_MARKER = settings.gui_window_title_marker

# Global State
last_saved_hash = None
last_capture_time = None
last_captured_window_title = None
last_tag_time = None
last_tagged_window_title = None
step_counter = 0
input_buffer = []
lock = threading.Lock()        # guards screenshot capture + DB writes
input_lock = threading.Lock()  # guards input_buffer only
current_session_dir = ""
current_images_dir = ""

# Listener / thread handles
mouse_listener = None
keyboard_listener = None
heartbeat_thread = None
STOP_EVENT = threading.Event()


def _reset_session_state():
    """Clears per-session tracking state and drains any pending tag jobs."""
    global last_saved_hash, last_capture_time, last_captured_window_title
    global last_tag_time, last_tagged_window_title, input_buffer
    last_saved_hash = None
    last_capture_time = None
    last_captured_window_title = None
    last_tag_time = None
    last_tagged_window_title = None
    with input_lock:
        input_buffer = []
    while not tag_queue.empty():
        try:
            tag_queue.get_nowait()
            tag_queue.task_done()
        except queue.Empty:
            break


# ==========================================
# WINDOW TITLE & PRIVACY GATES
# ==========================================
def get_active_window_title():
    """Returns the foreground window title on Windows, or None."""
    try:
        if platform.system() == "Windows":
            hwnd = ctypes.windll.user32.GetForegroundWindow()
            length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
            if length == 0:
                return None
            buf = ctypes.create_unicode_buffer(length + 1)
            ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
            return buf.value or None
        return None
    except Exception:
        return None


def is_gui_focused(title=None):
    """True if our own copilot window currently has focus."""
    if title is None:
        title = get_active_window_title()
    return bool(title) and settings.gui_window_title_marker in title


def is_excluded_window(title=None):
    """True if the active window matches any configured privacy exclusion pattern."""
    if title is None:
        title = get_active_window_title()
    if not title:
        return False
    lowered = title.lower()
    return any(pat.lower() in lowered for pat in settings.excluded_window_titles if pat.strip())


def is_recording_blocked():
    """True if recording should be skipped for the current foreground window."""
    title = get_active_window_title()
    return is_gui_focused(title) or is_excluded_window(title)


# ==========================================
# ACTIVE-MONITOR SCREEN CAPTURE
# ==========================================
class _MONITORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.wintypes.DWORD),
        ("rcMonitor", ctypes.wintypes.RECT),
        ("rcWork", ctypes.wintypes.RECT),
        ("dwFlags", ctypes.wintypes.DWORD),
    ]


def _get_active_monitor_rect():
    """Returns {'left', 'top', 'width', 'height'} for the foreground window's monitor."""
    if platform.system() != "Windows":
        return None
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        hmon = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
        if not hmon:
            return None
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            return None
        r = mi.rcMonitor
        width = r.right - r.left
        height = r.bottom - r.top
        if width <= 0 or height <= 0:
            return None
        return {"left": r.left, "top": r.top, "width": width, "height": height}
    except Exception:
        return None


def _grab_screen():
    """Captures the active monitor via mss when enabled, falling back to ImageGrab."""
    if mss is not None and settings.active_monitor_only:
        rect = _get_active_monitor_rect()
        if rect:
            try:
                with mss.mss() as sct:
                    shot = sct.grab(rect)
                    return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            except Exception:
                pass
    return ImageGrab.grab()


# ==========================================
# TAGGING / OCR WORKER
# ==========================================
TAG_FN = None  # signature: fn(image_path: str) -> dict | str | None
tag_queue = queue.Queue()


def set_tagger(fn):
    """Register a function that extracts OCR/tags from a screenshot path."""
    global TAG_FN
    TAG_FN = fn


def _tag_worker_loop():
    """Background thread: pulls indexing jobs off the queue and updates SQLite."""
    while True:
        job = tag_queue.get()
        try:
            if job is None:
                continue
            session_dir, img_path, step_id = job
            if TAG_FN is None or settings.tagger_mode == "off":
                continue

            result = None
            try:
                result = TAG_FN(img_path)
            except Exception as e:
                print(f"⚠️ Indexing failed for step {step_id}: {e}")

            if result is None:
                continue

            caption = None
            ocr_text = None
            if isinstance(result, dict):
                caption = result.get("caption")
                ocr_text = result.get("ocr_text")
            elif isinstance(result, str):
                if settings.tagger_mode == "ocr":
                    ocr_text = result
                else:
                    caption = result

            with lock:
                try:
                    storage.update_step_annotations(
                        session_dir,
                        step_id,
                        caption=caption,
                        ocr_text=ocr_text,
                    )
                except Exception as e:
                    print(f"⚠️ Failed to write annotations to DB: {e}")
        finally:
            tag_queue.task_done()


threading.Thread(target=_tag_worker_loop, daemon=True).start()


# ==========================================
# STORAGE CLEANUP ENGINE
# ==========================================
def get_all_sessions():
    """Scans the base directory for valid session folders."""
    sessions = []
    base = settings.base_dir
    if not os.path.exists(base):
        return sessions
    for name in os.listdir(base):
        dir_path = os.path.join(base, name)
        if os.path.isdir(dir_path) and name.startswith("session_"):
            total_size = 0
            for root, _, files in os.walk(dir_path):
                for f in files:
                    total_size += os.path.getsize(os.path.join(root, f))

            creation_time = os.path.getctime(dir_path)
            label = None
            meta_path = os.path.join(dir_path, "session_meta.json")
            if os.path.exists(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as mf:
                        label = (json.load(mf).get("label") or "").strip() or None
                except Exception:
                    label = None
            display_name = f"{label} ({name})" if label else name
            sessions.append({
                "name": name,
                "label": label,
                "display_name": display_name,
                "path": dir_path,
                "size_mb": total_size / (1024 * 1024),
                "created_at": datetime.fromtimestamp(creation_time),
            })
    return sorted(sessions, key=lambda x: x["created_at"])


def rename_session(session_path, label):
    """Stores a user-friendly label in session_meta.json without breaking folder naming."""
    clean_label = (label or "").strip()
    meta_path = os.path.join(session_path, "session_meta.json")
    if not clean_label:
        if os.path.exists(meta_path):
            os.remove(meta_path)
        return None
    tmp_path = f"{meta_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump({"label": clean_label}, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, meta_path)
    return clean_label


def delete_session(session_path):
    """Deletes a session folder from disk and clears active globals if it was loaded."""
    global current_session_dir, current_images_dir, step_counter
    if current_session_dir and os.path.abspath(current_session_dir) == os.path.abspath(session_path):
        stop_monitoring()
        _reset_session_state()
        current_session_dir = ""
        current_images_dir = ""
        step_counter = 0
    if os.path.exists(session_path):
        shutil.rmtree(session_path)
        return True
    return False


def enforce_storage_policies():
    """Enforces both date-based and size-based data pruning."""
    print("🧹 Running background storage check...")
    sessions = get_all_sessions()
    now = datetime.now()

    for session in sessions:
        if now - session["created_at"] > timedelta(days=settings.max_session_age_days):
            print(f"🗑️ Deleting old session (Older than {settings.max_session_age_days} days): {session['name']}")
            shutil.rmtree(session["path"])

    sessions = get_all_sessions()
    total_size_mb = sum(s["size_mb"] for s in sessions)
    while total_size_mb > settings.max_total_storage_mb and sessions:
        oldest_session = sessions.pop(0)
        print(f"⚠️ Total storage ({total_size_mb:.1f}MB) exceeds limit ({settings.max_total_storage_mb}MB).")
        print(f"🗑️ Purging oldest session: {oldest_session['name']} ({oldest_session['size_mb']:.1f}MB)")
        shutil.rmtree(oldest_session["path"])
        total_size_mb = sum(s["size_mb"] for s in sessions)


# ==========================================
# SESSION SETUP HELPERS (shared by CLI + GUI)
# ==========================================
def init_new_session():
    """Creates a brand-new session folder + SQLite DB and resets globals."""
    global current_session_dir, current_images_dir, step_counter
    _reset_session_state()
    session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    current_session_dir = os.path.join(settings.base_dir, session_id)
    current_images_dir = os.path.join(current_session_dir, "images")
    os.makedirs(current_images_dir, exist_ok=True)
    storage.init_db(current_session_dir)
    step_counter = 0
    return current_session_dir


def resume_session(session_path):
    """Points globals at an existing session folder and resumes the step counter."""
    global current_session_dir, current_images_dir, step_counter
    _reset_session_state()
    current_session_dir = session_path
    current_images_dir = os.path.join(current_session_dir, "images")
    os.makedirs(current_images_dir, exist_ok=True)
    storage.init_db(current_session_dir)
    step_counter = storage.get_last_step_id(current_session_dir)
    return current_session_dir


# ==========================================
# INTERACTIVE SESSION MENU (CLI only)
# ==========================================
def select_or_create_session():
    """Presents a clean choice list of historical sessions."""
    enforce_storage_policies()
    sessions = get_all_sessions()

    print("\n" + "=" * 40)
    print("🤖 AI STEPS RECORDER - SESSION MANAGER")
    print("=" * 40)
    print("[0] ✨ START A BRAND NEW SESSION")

    for i, s in enumerate(sessions, start=1):
        print(f"[{i}] 📂 {s['name']} ({s['size_mb']:.2f} MB) - Created: {s['created_at'].strftime('%Y-%m-%d %H:%M')}")
    print("=" * 40)

    while True:
        try:
            choice = int(input("Select a session number: ").strip())
            if choice == 0:
                session_dir = init_new_session()
                print(f"🆕 Initialized fresh session: {os.path.basename(session_dir)}")
                break
            elif 1 <= choice <= len(sessions):
                target = sessions[choice - 1]
                resume_session(target["path"])
                print(f"🔄 Resumed session {target['name']} at Step {step_counter}")
                break
            else:
                print("❌ Invalid selection. Try again.")
        except ValueError:
            print("❌ Please type a valid number.")


# ==========================================
# BACKEND LOGGER ENGINE
# ==========================================
def process_and_commit_step(trigger_type, action_details=None, force=False):
    global last_saved_hash, last_capture_time, last_captured_window_title
    global last_tag_time, last_tagged_window_title, step_counter, input_buffer

    if not current_session_dir:
        return None
    if not force and is_recording_blocked():
        return None

    with lock:
        try:
            window_title = get_active_window_title()
            now_dt = datetime.now()
            if (
                not force
                and last_capture_time is not None
                and window_title == last_captured_window_title
                and (now_dt - last_capture_time).total_seconds() < settings.min_capture_interval_seconds
            ):
                return None

            screenshot = _grab_screen()
            if screenshot.mode != "RGB":
                screenshot = screenshot.convert("RGB")
            if screenshot.width > settings.max_image_width:
                ratio = settings.max_image_width / screenshot.width
                screenshot = screenshot.resize(
                    (settings.max_image_width, int(screenshot.height * ratio)),
                    Image.Resampling.LANCZOS,
                )

            current_hash = imagehash.phash(screenshot)

            if (
                not force
                and last_saved_hash is not None
                and (current_hash - last_saved_hash) <= settings.hash_threshold
            ):
                return None

            step_counter += 1
            last_saved_hash = current_hash
            last_capture_time = now_dt
            last_captured_window_title = window_title
            timestamp = now_dt.isoformat()

            img_filename = f"step_{step_counter:03d}.webp"
            img_path = os.path.join(current_images_dir, img_filename)
            screenshot.save(img_path, "WEBP", quality=75)

            with input_lock:
                text_input = "".join(input_buffer) if (input_buffer and settings.capture_keystrokes) else None
                input_buffer = []

            if settings.tagger_mode == "off":
                should_tag = False
            elif force or trigger_type in ("mouse_click", "keyboard_submit"):
                should_tag = True
            else:
                window_changed = window_title != last_tagged_window_title
                now = datetime.now()
                interval_elapsed = (
                    last_tag_time is None
                    or (now - last_tag_time).total_seconds() >= settings.tag_min_interval_seconds
                )
                should_tag = window_changed or interval_elapsed

            log_entry = {
                "step_id": step_counter,
                "timestamp": timestamp,
                "trigger": trigger_type,
                "action": action_details,
                "captured_text_input": text_input,
                "window_title": window_title,
                "image_path": f"images/{img_filename}",
                "caption": None if should_tag else "(not tagged - throttled)",
                "ocr_text": None,
            }

            storage.insert_step(current_session_dir, log_entry)
            if settings.max_images_per_session > 0 and step_counter % 10 == 0:
                storage.prune_old_images(current_session_dir, settings.max_images_per_session)

            if should_tag:
                last_tag_time = datetime.now()
                last_tagged_window_title = window_title
                tag_queue.put((current_session_dir, img_path, step_counter))

            if settings.debug:
                print(
                    f"📸 [Step {step_counter:03d}] Saved via {trigger_type.upper()}"
                    f"{' (queued for indexing)' if should_tag else ''}"
                )
            return step_counter
        except Exception as e:
            print(f"❌ Processing Error: {e}")
            return None


def background_timer_loop():
    """Heartbeat loop. Uses STOP_EVENT.wait() so it exits immediately on stop_monitoring()."""
    while not STOP_EVENT.wait(settings.heartbeat_seconds):
        process_and_commit_step(trigger_type="timer_heartbeat")


def on_click(x, y, button, pressed):
    if is_recording_blocked():
        return
    if pressed:
        process_and_commit_step(trigger_type="mouse_click", action_details=f"Clicked at ({x}, {y})")


def on_press(key):
    if is_recording_blocked():
        return
    try:
        if key == keyboard.Key.enter:
            if settings.capture_keystrokes:
                with input_lock:
                    input_buffer.append("\n")
            process_and_commit_step(trigger_type="keyboard_submit", action_details="Pressed Enter")
        elif not settings.capture_keystrokes:
            return
        elif key == keyboard.Key.backspace:
            with input_lock:
                if input_buffer:
                    input_buffer.pop()
        elif key == keyboard.Key.space:
            with input_lock:
                input_buffer.append(" ")
        elif hasattr(key, "char") and key.char is not None:
            with input_lock:
                input_buffer.append(key.char)
    except Exception:
        pass


# ==========================================
# MONITORING LIFECYCLE (used by gui.py + main.py)
# ==========================================
def start_monitoring():
    """Starts the heartbeat thread + mouse/keyboard listeners safely (idempotent)."""
    global mouse_listener, keyboard_listener, heartbeat_thread
    stop_monitoring()
    STOP_EVENT.clear()

    heartbeat_thread = threading.Thread(target=background_timer_loop, daemon=True)
    heartbeat_thread.start()

    mouse_listener = mouse.Listener(on_click=on_click)
    keyboard_listener = keyboard.Listener(on_press=on_press)
    mouse_listener.start()
    keyboard_listener.start()
    return mouse_listener, keyboard_listener


def stop_monitoring(drain_timeout=2.0):
    """Stops the heartbeat thread + listeners cleanly and drains pending index jobs."""
    global mouse_listener, keyboard_listener, heartbeat_thread
    STOP_EVENT.set()
    if heartbeat_thread and heartbeat_thread.is_alive():
        heartbeat_thread.join(timeout=1.0)
    heartbeat_thread = None

    try:
        if mouse_listener:
            mouse_listener.stop()
    except Exception:
        pass
    try:
        if keyboard_listener:
            keyboard_listener.stop()
    except Exception:
        pass
    mouse_listener = None
    keyboard_listener = None

    if drain_timeout and not tag_queue.empty():
        deadline = time.time() + drain_timeout
        while not tag_queue.empty() and time.time() < deadline:
            time.sleep(0.05)


if __name__ == "__main__":
    select_or_create_session()
    start_monitoring()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n⏹️ Stopped.")
        stop_monitoring()
