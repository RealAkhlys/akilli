import os
import shutil
import time
import json
import queue
import threading
from datetime import datetime, timedelta
from PIL import ImageGrab
import imagehash
from pynput import mouse, keyboard

# ==========================================
# CONFIGURATION & STORAGE POLICIES
# ==========================================
DEBUG = False
X_SECONDS = 2.0
HASH_THRESHOLD = 2
BASE_DIR = os.getcwd()

# Storage Cleanup Settings
MAX_TOTAL_STORAGE_MB = 1000  # Max size of ALL sessions combined (~1 GB)
MAX_SESSION_AGE_DAYS = 7     # Automatically delete sessions older than 7 days

# Captioning Settings
CAPTION_MIN_INTERVAL_SECONDS = 20  # don't caption heartbeat frames more often than this

# Global State
last_saved_hash = None
last_caption_time = None
step_counter = 0
input_buffer = []
lock = threading.Lock()          # guards screenshot capture + log file read/write
input_lock = threading.Lock()    # guards input_buffer only, so keystrokes never block on screenshotting
current_session_dir = ""
current_log_file = ""
current_images_dir = ""

# Listener / thread handles, managed by start_monitoring()/stop_monitoring()
mouse_listener = None
keyboard_listener = None
STOP_EVENT = threading.Event()

# ==========================================
# CAPTIONING (pluggable — set by agent.py/gui.py/main.py to avoid circular imports)
# ==========================================
CAPTION_FN = None  # signature: fn(image_path: str) -> str
caption_queue = queue.Queue()


def set_captioner(fn):
    """Register a function that turns a screenshot path into a short text caption."""
    global CAPTION_FN
    CAPTION_FN = fn


def _caption_worker_loop():
    """Background thread: pulls captioning jobs off the queue and patches the log file."""
    while True:
        job = caption_queue.get()
        if job is None:
            continue
        log_file, img_path, step_id = job
        if CAPTION_FN is None:
            continue

        caption = None
        try:
            caption = CAPTION_FN(img_path)
        except Exception as e:
            print(f"⚠️ Captioning failed for step {step_id}: {e}")

        with lock:
            try:
                if os.path.exists(log_file):
                    with open(log_file, "r") as f:
                        data = json.load(f)
                    for entry in data:
                        if entry["step_id"] == step_id:
                            entry["caption"] = caption
                            break
                    with open(log_file, "w") as f:
                        json.dump(data, f, indent=2)
            except Exception as e:
                print(f"⚠️ Failed to write caption to log: {e}")


# Start the caption worker once at import time. It just blocks on an empty
# queue if no captioner has been registered, so this is harmless either way.
threading.Thread(target=_caption_worker_loop, daemon=True).start()

# ==========================================
# STORAGE CLEANUP ENGINE
# ==========================================
def get_all_sessions():
    """Scans the directory for valid session folders."""
    sessions = []
    for name in os.listdir(BASE_DIR):
        dir_path = os.path.join(BASE_DIR, name)
        if os.path.isdir(dir_path) and name.startswith("session_"):
            total_size = 0
            for root, _, files in os.walk(dir_path):
                for f in files:
                    total_size += os.path.getsize(os.path.join(root, f))

            creation_time = os.path.getctime(dir_path)

            sessions.append({
                "name": name,
                "path": dir_path,
                "size_mb": total_size / (1024 * 1024),
                "created_at": datetime.fromtimestamp(creation_time)
            })
    return sorted(sessions, key=lambda x: x["created_at"])


def enforce_storage_policies():
    """Enforces both date-based and size-based data pruning."""
    print("🧹 Running background storage check...")
    sessions = get_all_sessions()
    now = datetime.now()

    for session in sessions:
        if now - session["created_at"] > timedelta(days=MAX_SESSION_AGE_DAYS):
            print(f"🗑️ Deleting old session (Older than {MAX_SESSION_AGE_DAYS} days): {session['name']}")
            shutil.rmtree(session["path"])

    sessions = get_all_sessions()

    total_size_mb = sum(s["size_mb"] for s in sessions)
    while total_size_mb > MAX_TOTAL_STORAGE_MB and sessions:
        oldest_session = sessions.pop(0)
        print(f"⚠️ Total storage ({total_size_mb:.1f}MB) exceeds limit ({MAX_TOTAL_STORAGE_MB}MB).")
        print(f"🗑️ Purging oldest session: {oldest_session['name']} ({oldest_session['size_mb']:.1f}MB)")
        shutil.rmtree(oldest_session["path"])
        total_size_mb = sum(s["size_mb"] for s in sessions)

# ==========================================
# SESSION SETUP HELPERS (shared by CLI menu + GUI)
# ==========================================
def init_new_session():
    """Creates a brand-new session folder and resets globals. Returns the session dir."""
    global current_session_dir, current_images_dir, current_log_file, step_counter
    session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    current_session_dir = os.path.join(BASE_DIR, session_id)
    current_images_dir = os.path.join(current_session_dir, "images")
    current_log_file = os.path.join(current_session_dir, "activity_log.json")
    os.makedirs(current_images_dir, exist_ok=True)
    step_counter = 0
    return current_session_dir


def resume_session(session_path):
    """Points globals at an existing session folder and resumes the step counter."""
    global current_session_dir, current_images_dir, current_log_file, step_counter
    current_session_dir = session_path
    current_images_dir = os.path.join(current_session_dir, "images")
    current_log_file = os.path.join(current_session_dir, "activity_log.json")

    step_counter = 0
    if os.path.exists(current_log_file):
        with open(current_log_file, "r") as f:
            try:
                data = json.load(f)
                step_counter = data[-1]["step_id"] if data else 0
            except (json.JSONDecodeError, IndexError):
                step_counter = 0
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
def process_and_commit_step(trigger_type, action_details=None):
    global last_saved_hash, last_caption_time, step_counter, input_buffer
    with lock:
        try:
            screenshot = ImageGrab.grab()
            current_hash = imagehash.phash(screenshot)

            if last_saved_hash is not None and (current_hash - last_saved_hash) <= HASH_THRESHOLD:
                return

            step_counter += 1
            last_saved_hash = current_hash
            timestamp = datetime.now().isoformat()

            img_filename = f"step_{step_counter:03d}.png"
            img_path = os.path.join(current_images_dir, img_filename)
            screenshot.save(img_path, "PNG")

            with input_lock:
                text_input = "".join(input_buffer) if input_buffer else None
                input_buffer = []

            # Decide whether this step is worth an (expensive-ish) VLM caption call.
            # Clicks and submitted text are always meaningful. Heartbeat frames are
            # debounced separately from the phash dedup so we don't caption every 2s.
            should_caption = False
            if trigger_type in ("mouse_click", "keyboard_submit"):
                should_caption = True
            else:
                now = datetime.now()
                if last_caption_time is None or (now - last_caption_time).total_seconds() >= CAPTION_MIN_INTERVAL_SECONDS:
                    should_caption = True

            log_entry = {
                "step_id": step_counter,
                "timestamp": timestamp,
                "trigger": trigger_type,
                "action": action_details,
                "captured_text_input": text_input,
                "image_path": f"images/{img_filename}",
                "caption": None if should_caption else "(not captioned - heartbeat throttled)"
            }

            log_data = []
            if os.path.exists(current_log_file):
                with open(current_log_file, "r") as f:
                    try:
                        log_data = json.load(f)
                    except json.JSONDecodeError:
                        log_data = []

            log_data.append(log_entry)
            with open(current_log_file, "w") as f:
                json.dump(log_data, f, indent=2)

            if should_caption:
                last_caption_time = datetime.now()
                caption_queue.put((current_log_file, img_path, step_counter))

            if DEBUG:
                print(f"📸 [Step {step_counter:03d}] Saved via {trigger_type.upper()}"
                      f"{' (queued for captioning)' if should_caption else ''}")
        except Exception as e:
            print(f"❌ Processing Error: {e}")


def background_timer_loop():
    """Heartbeat loop. Uses STOP_EVENT.wait() so it exits immediately on stop_monitoring()."""
    while not STOP_EVENT.wait(X_SECONDS):
        process_and_commit_step(trigger_type="timer_heartbeat")


def on_click(x, y, button, pressed):
    if pressed:
        process_and_commit_step(trigger_type="mouse_click", action_details=f"Clicked at ({x}, {y})")


def on_press(key):
    try:
        if key == keyboard.Key.enter:
            with input_lock:
                input_buffer.append("\n")
            process_and_commit_step(trigger_type="keyboard_submit", action_details="Pressed Enter")
        elif key == keyboard.Key.space:
            with input_lock:
                input_buffer.append(" ")
        elif hasattr(key, 'char') and key.char is not None:
            with input_lock:
                input_buffer.append(key.char)
    except Exception:
        pass

# ==========================================
# MONITORING LIFECYCLE (used by gui.py + main.py)
# ==========================================
def start_monitoring():
    """Starts the heartbeat thread + mouse/keyboard listeners. Safe to call once per session."""
    global mouse_listener, keyboard_listener
    STOP_EVENT.clear()

    threading.Thread(target=background_timer_loop, daemon=True).start()

    mouse_listener = mouse.Listener(on_click=on_click)
    keyboard_listener = keyboard.Listener(on_press=on_press)
    mouse_listener.start()
    keyboard_listener.start()
    return mouse_listener, keyboard_listener


def stop_monitoring():
    """Stops the heartbeat thread + listeners cleanly."""
    global mouse_listener, keyboard_listener
    STOP_EVENT.set()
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


if __name__ == "__main__":
    select_or_create_session()
    start_monitoring()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n⏹️ Stopped.")
        stop_monitoring()