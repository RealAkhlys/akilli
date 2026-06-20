import os
import sys
import signal
import threading
from recorder import select_or_create_session, background_timer_loop, mouse, keyboard, on_click, on_press
import recorder  
from agent import AIBrain

# Global reference to listeners so we can kill them safely
mouse_listener = None
keyboard_listener = None

def emergency_shutdown(signum, frame):
    """Guarantees a clean, immediate exit when Ctrl+C is pressed."""
    print("\n⏹️ [Shutdown] Cleaning up OS hooks and closing application...")
    try:
        if mouse_listener: mouse_listener.stop()
        if keyboard_listener: keyboard_listener.stop()
    except:
        pass
    # Force kill the process without waiting for stuck threads
    os._exit(0)

# Register the signal handlers for Ctrl+C
signal.signal(signal.SIGINT, emergency_shutdown)

def chat_interface_loop(session_dir):
    # Initialize the local Qwen model
    brain = AIBrain(model_name="qwen3-vl:8b")
    
    print("\n" + "="*50)
    print("💬 LOCAL AI COPILOT CHAT ACTIVE (STREAMING MODE)")
    print("Type your questions below. The AI sees your timeline history.")
    print("Press Ctrl+C or type 'exit' to quit.")
    print("="*50 + "\n")

    while True:
        try:
            user_prompt = input("\n👤 You: ").strip()
            
            if not user_prompt: 
                continue
            if user_prompt.lower() in ['exit', 'quit']:
                emergency_shutdown(None, None)

            # 1. Fetch context data
            timeline, recent_images = brain.prepare_context(session_dir)
            
            if not timeline:
                timeline = "No actions logged yet."

            system_instructions = (
                "You are an advanced local OS context assistant. Below is the text history timeline "
                "of what the user has done. Use it and the recent images to answer accurately.\n\n"
                f"=== USER ACTIVITY TIMELINE ===\n{timeline}\n=============================="
            )

            print("\n🤖 AI Assistant: ", end="", flush=True)

            # 2. Call Ollama with stream=True
            response_stream = brain.client.chat(
                model=brain.model_name,
                messages=[
                    {"role": "system", "content": system_instructions},
                    {"role": "user", "content": user_prompt, "images": recent_images}
                ],
                options={"temperature": 0.3},
                stream=True  
            )

            # 3. Stream tokens to the screen immediately
            for chunk in response_stream:
                content = chunk.get('message', {}).get('content', '')
                print(content, end="", flush=True)
            print() # Print a final newline when done

        except Exception as e:
            print(f"\n❌ Interface Error: {e}")

if __name__ == "__main__":
    # Initialize/Select Session
    select_or_create_session()
    target_session = recorder.current_session_dir

    print("🎛️ Initializing background monitoring...")
    
    # Start timer heartbeat thread
    threading.Thread(target=background_timer_loop, daemon=True).start()
    
    # Hook listeners to global scope variables so emergency_shutdown can access them
    mouse_listener = mouse.Listener(on_click=on_click)
    keyboard_listener = keyboard.Listener(on_press=on_press)
    
    mouse_listener.start()
    keyboard_listener.start()

    # Launch chat loop
    chat_interface_loop(target_session)