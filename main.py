import os
import threading
import sys
from recorder import select_or_create_session, background_timer_loop, mouse, keyboard, on_click, on_press
import recorder  # To access global variables like current_session_dir
from agent import AIBrain

def chat_interface_loop(session_dir):
    """The foreground terminal loop that allows you to chat with the AI model."""
    # Initialize your specific local Qwen3 vision model
    brain = AIBrain(model_name="qwen3-vl:8b")
    
    print("\n" + "="*50)
    print("💬 LOCAL AI COPILOT CHAT ACTIVE")
    print("Type your questions below. The AI sees your timeline history.")
    print("Type 'exit' or 'quit' to securely stop the application.")
    print("="*50 + "\n")

    while True:
        try:
            user_prompt = input("\n👤 You: ").strip()
            
            if not user_prompt:
                continue
                
            if user_prompt.lower() in ['exit', 'quit']:
                print("\n⏹️ Shutting down listeners and saving session. Goodbye!")
                # Force exit the whole script
                os._exit(0)

            # Query the local model using your smart session context
            ai_response = brain.query_with_context(session_dir, user_prompt)
            
            print("\n🤖 AI Assistant:")
            print("-" * 40)
            print(ai_response)
            print("-" * 40)

        except KeyboardInterrupt:
            print("\n⏹️ Exiting application gracefully...")
            os._exit(0)
        except Exception as e:
            print(f"\n❌ Interface Error: {e}")

if __name__ == "__main__":
    # 1. Start the Phase 1 Session Selector
    select_or_create_session()
    
    # Extract the directory chosen by the user from the recorder module variables
    target_session = recorder.current_session_dir

    # 2. Spin up the Background Recorder Systems (from Phase 1 & 2)
    print("🎛️ Starting OS hooks and screen analysis loops...")
    
    # Start timer heartbeat thread
    threading.Thread(target=background_timer_loop, daemon=True).start()
    
    # Start OS input hooks
    mouse_listener = mouse.Listener(on_click=on_click)
    keyboard_listener = keyboard.Listener(on_press=on_press)
    mouse_listener.start()
    keyboard_listener.start()

    # 3. Hand over the primary thread to your interactive chat loop
    chat_interface_loop(target_session)