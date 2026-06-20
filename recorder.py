import os
import shutil
import time
import json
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

# Global State
last_saved_hash = None
step_counter = 0
input_buffer = []
lock = threading.Lock()
current_session_dir = ""
current_log_file = ""
current_images_dir = ""

# ==========================================
# STORAGE CLEANUP ENGINE
# ==========================================
def get_all_sessions():
    """Scans the directory for valid session folders."""
    sessions = []
    for name in os.listdir(BASE_DIR):
        dir_path = os.path.join(BASE_DIR, name)
        if os.path.isdir(dir_path) and name.startswith("session_"):
            # Calculate folder size
            total_size = 0
            for root, _, files in os.walk(dir_path):
                for f in files:
                    total_size += os.path.getsize(os.path.join(root, f))
            
            # Extract creation time from folder name or metadata
            creation_time = os.path.getctime(dir_path)
            
            sessions.append({
                "name": name,
                "path": dir_path,
                "size_mb": total_size / (1024 * 1024),
                "created_at": datetime.fromtimestamp(creation_time)
            })
    # Sort sessions oldest to newest
    return sorted(sessions, key=lambda x: x["created_at"])

def enforce_storage_policies():
    """Enforces both date-based and size-based data pruning."""
    print("🧹 Running background storage check...")
    sessions = get_all_sessions()
    now = datetime.now()
    
    # Policy 1: Age-Based Deletion
    for session in sessions:
        if now - session["created_at"] > timedelta(days=MAX_SESSION_AGE_DAYS):
            print(f"🗑️ Deleting old session (Older than {MAX_SESSION_AGE_DAYS} days): {session['name']}")
            shutil.rmtree(session["path"])
            
    # Refresh session list after age deletion
    sessions = get_all_sessions()
    
    # Policy 2: Total Size Limit Deletion (FIFO)
    total_size_mb = sum(s["size_mb"] for s in sessions)
    while total_size_mb > MAX_TOTAL_STORAGE_MB and sessions:
        oldest_session = sessions.pop(0)  # Grab the oldest
        print(f"⚠️ Total storage ({total_size_mb:.1f}MB) exceeds limit ({MAX_TOTAL_STORAGE_MB}MB).")
        print(f"🗑️ Purging oldest session: {oldest_session['name']} ({oldest_session['size_mb']:.1f}MB)")
        shutil.rmtree(oldest_session["path"])
        
        # Recalculate size
        total_size_mb = sum(s["size_mb"] for s in sessions)

# ==========================================
# INTERACTIVE SESSION MENU
# ==========================================
def select_or_create_session():
    """Presents a clean choice list of historical sessions."""
    global current_session_dir, current_log_file, current_images_dir, step_counter
    
    enforce_storage_policies()
    sessions = get_all_sessions()
    
    print("\n" + "="*40)
    print("🤖 AI STEPS RECORDER - SESSION MANAGER")
    print("="*40)
    print("[0] ✨ START A BRAND NEW SESSION")
    
    for i, s in enumerate(sessions, start=1):
        print(f"[{i}] 📂 {s['name']} ({s['size_mb']:.2f} MB) - Created: {s['created_at'].strftime('%Y-%m-%d %H:%M')}")
    print("="*40)
    
    while True:
        try:
            choice = int(input("Select a session number: ").strip())
            if choice == 0:
                # Setup a fresh session folder
                session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                current_session_dir = os.path.join(BASE_DIR, session_id)
                current_images_dir = os.path.join(current_session_dir, "images")
                current_log_file = os.path.join(current_session_dir, "activity_log.json")
                os.makedirs(current_images_dir, exist_ok=True)
                step_counter = 0
                print(f"🆕 Initialized fresh session: {session_id}")
                break
            elif 1 <= choice <= len(sessions):
                # Target selected old session
                target = sessions[choice - 1]
                current_session_dir = target["path"]
                current_images_dir = os.path.join(current_session_dir, "images")
                current_log_file = os.path.join(current_session_dir, "activity_log.json")
                
                # Scan existing steps to resume counter correctly
                if os.path.exists(current_log_file):
                    with open(current_log_file, "r") as f:
                        try:
                            data = json.load(f)
                            step_counter = data[-1]["step_id"] if data else 0
                        except (json.JSONDecodeError, IndexError):
                            step_counter = 0
                print(f"🔄 Resumed session {target['name']} at Step {step_counter}")
                break
            else:
                print("❌ Invalid selection. Try again.")
        except ValueError:
            print("❌ Please type a valid number.")

# ==========================================
# BACKEND LOGGER ENGINE (From Previous Step)
# ==========================================
def process_and_commit_step(trigger_type, action_details=None):
    global last_saved_hash, step_counter, input_buffer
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
            
            text_input = "".join(input_buffer) if input_buffer else None
            input_buffer = [] 
            
            log_entry = {
                "step_id": step_counter,
                "timestamp": timestamp,
                "trigger": trigger_type,
                "action": action_details,
                "captured_text_input": text_input,
                "image_path": f"images/{img_filename}"
            }
            
            log_data = []
            if os.path.exists(current_log_file):
                with open(current_log_file, "r") as f:
                    try: log_data = json.load(f)
                    except json.JSONDecodeError: log_data = []
                        
            log_data.append(log_entry)
            with open(current_log_file, "w") as f:
                json.dump(log_data, f, indent=2)
                
            if(DEBUG):
                print(f"📸 [Step {step_counter:03d}] Saved via {trigger_type.upper()}")
        except Exception as e:
            print(f"❌ Processing Error: {e}")

def background_timer_loop():
    while True:
        time.sleep(X_SECONDS)
        process_and_commit_step(trigger_type="timer_heartbeat")

def on_click(x, y, button, pressed):
    if pressed:
        process_and_commit_step(trigger_type="mouse_click", action_details=f"Clicked at ({x}, {y})")

def on_press(key):
    global input_buffer
    try:
        if key == keyboard.Key.enter:
            input_buffer.append("\n")
            process_and_commit_step(trigger_type="keyboard_submit", action_details="Pressed Enter")
        elif key == keyboard.Key.space:
            input_buffer.append(" ")
        elif hasattr(key, 'char') and key.char is not None:
            input_buffer.append(key.char)
    except: pass

if __name__ == "__main__":
    # Boot the selector first!
    select_or_create_session()

    # Start recording threads
    threading.Thread(target=background_timer_loop, daemon=True).start()
    mouse_listener = mouse.Listener(on_click=on_click)
    keyboard_listener = keyboard.Listener(on_press=on_press)
    mouse_listener.start()
    keyboard_listener.start()

    try:
        mouse_listener.join()
        keyboard_listener.join()
    except KeyboardInterrupt:
        print("\n⏹️ Stopped.")