import os
import time
import json
import threading
from datetime import datetime
from io import BytesIO
from PIL import Image, ImageGrab
import imagehash
from pynput import mouse, keyboard

# ==========================================
# CONFIGURATION & SESSION SETUP
# ==========================================
X_SECONDS = 2.0  # Screen-check interval
HASH_THRESHOLD = 2  # Max difference between images (lower = stricter)

# Generate a unique session folder for this run
SESSION_ID = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
SESSION_DIR = os.path.join(os.getcwd(), SESSION_ID)
IMAGES_DIR = os.path.join(SESSION_DIR, "images")
LOG_FILE = os.path.join(SESSION_DIR, "activity_log.json")

os.makedirs(IMAGES_DIR, exist_ok=True)

# Application State Variables
last_saved_hash = None
step_counter = 0
input_buffer = []
lock = threading.Lock()  # Prevents race conditions between triggers

print(f"🚀 AI Steps Recorder Active!")
print(f"📂 Saving data to: {SESSION_DIR}\n" + "-"*50)

# ==========================================
# REUSABLE CORE: PROCESSING THE SCREENSHOT
# ==========================================
def process_and_commit_step(trigger_type, action_details=None):
    """
    Captures screen into RAM, computes its perceptual hash, 
    and saves to disk ONLY if a visible change occurred.
    """
    global last_saved_hash, step_counter, input_buffer
    
    with lock:
        try:
            # 1. Capture screen entirely in memory (RAM)
            screenshot = ImageGrab.grab()
            
            # 2. Compute Perceptual Hash (pHash) to detect meaningful changes
            current_hash = imagehash.phash(screenshot)
            
            # 3. Check if screen changed compared to the last successfully saved image
            if last_saved_hash is not None and (current_hash - last_saved_hash) <= HASH_THRESHOLD:
                # Screen hasn't changed. Discard image and ignore buffered keystrokes
                return 

            # --- SCREEN CHANGED: COMMIT DATA ---
            step_counter += 1
            last_saved_hash = current_hash
            timestamp = datetime.now().isoformat()
            
            # Format image names
            img_filename = f"step_{step_counter:03d}.png"
            img_path = os.path.join(IMAGES_DIR, img_filename)
            
            # Save screenshot to disk asynchronously/directly since it's a confirmed state change
            screenshot.save(img_path, "PNG")
            
            # Build text payload
            text_input = "".join(input_buffer) if input_buffer else None
            input_buffer = [] # Clear the buffer for the next chunk
            
            log_entry = {
                "step_id": step_counter,
                "timestamp": timestamp,
                "trigger": trigger_type,
                "action": action_details,
                "captured_text_input": text_input,
                "image_path": f"images/{img_filename}"
            }
            
            # Append entry to activity_log.json
            log_data = []
            if os.path.exists(LOG_FILE):
                with open(LOG_FILE, "r") as f:
                    try:
                        log_data = json.load(f)
                    except json.JSONDecodeError:
                        log_data = []
                        
            log_data.append(log_entry)
            
            with open(LOG_FILE, "w") as f:
                json.dump(log_data, f, indent=2)
                
            print(f"📸 [Step {step_counter:03d}] Logged via {trigger_type.upper()} | Hash: {current_hash}")
            
        except Exception as e:
            print(f"❌ Error processing frame: {e}")

# ==========================================
# TRIGGER 1: THE BACKGROUND HEARTBEAT TIMER
# ==========================================
def background_timer_loop():
    """Constantly checks the screen every X seconds to catch passive changes."""
    while True:
        time.sleep(X_SECONDS)
        process_and_commit_step(trigger_type="timer_heartbeat")

# ==========================================
# TRIGGER 2: USER INPUT LISTENERS (GLOBAL HOOKS)
# ==========================================
def on_click(x, y, button, pressed):
    if pressed:
        details = f"Mouse {button.name} Clicked at ({x}, {y})"
        process_and_commit_step(trigger_type="mouse_click", action_details=details)

def on_press(key):
    global input_buffer
    try:
        # Check for meaningful terminal/chat navigation keys
        if key == keyboard.Key.enter:
            input_buffer.append("\n")
            process_and_commit_step(trigger_type="keyboard_submit", action_details="Pressed Enter")
        elif key == keyboard.Key.tab:
            input_buffer.append("\t")
            process_and_commit_step(trigger_type="keyboard_navigation", action_details="Pressed Tab")
        elif key == keyboard.Key.space:
            input_buffer.append(" ")
        elif hasattr(key, 'char') and key.char is not None:
            # Buffer normal characters in memory without saving yet
            input_buffer.append(key.char)
    except Exception as e:
        pass

# ==========================================
# APPLICATION ENGINE INITIALIZATION
# ==========================================
if __name__ == "__main__":
    # 1. Take an initial base-screenshot so we have a starting comparison reference
    process_and_commit_step(trigger_type="initial_baseline", action_details="Recording Started")

    # 2. Spin up the interval timer loop thread
    timer_thread = threading.Thread(target=background_timer_loop, daemon=True)
    timer_thread.start()

    # 3. Spin up OS-level event listeners
    mouse_listener = mouse.Listener(on_click=on_click)
    keyboard_listener = keyboard.Listener(on_press=on_press)

    mouse_listener.start()
    keyboard_listener.start()

    # Keep the main application thread alive
    try:
        mouse_listener.join()
        keyboard_listener.join()
    except KeyboardInterrupt:
        print("\n⏹️ Recording stopped by user. Session securely stored.")