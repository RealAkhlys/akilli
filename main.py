import os
import signal
import recorder
from agent import AIBrain


def emergency_shutdown(signum, frame):
    """Guarantees a clean, immediate exit when Ctrl+C is pressed."""
    print("\n⏹️ [Shutdown] Cleaning up OS hooks and closing application...")
    try:
        recorder.stop_monitoring()
    except Exception:
        pass
    os._exit(0)


signal.signal(signal.SIGINT, emergency_shutdown)


def chat_interface_loop(session_dir, brain):
    print("\n" + "=" * 50)
    print("💬 LOCAL AI COPILOT CHAT ACTIVE (STREAMING MODE)")
    print("Type your questions below. The AI sees your timeline history.")
    print("Press Ctrl+C or type 'exit' to quit.")
    print("=" * 50 + "\n")

    while True:
        try:
            user_prompt = input("\n👤 You: ").strip()

            if not user_prompt:
                continue
            if user_prompt.lower() in ['exit', 'quit']:
                emergency_shutdown(None, None)

            # Relevance-based image selection, not just "last 3 regardless of question"
            timeline, relevant_images = brain.prepare_context(session_dir, user_prompt=user_prompt)

            if not timeline:
                timeline = "No actions logged yet."

            system_instructions = (
                "You are an advanced local OS context assistant. Below is the text history timeline "
                "of what the user has done, including short screen descriptions captured at the time. "
                "Use it and the attached images to answer accurately.\n\n"
                f"=== USER ACTIVITY TIMELINE ===\n{timeline}\n=============================="
            )

            print("\n🤖 AI Assistant: ", end="", flush=True)

            response_stream = brain.client.chat(
                model=brain.model_name,
                messages=[
                    {"role": "system", "content": system_instructions},
                    {"role": "user", "content": user_prompt, "images": relevant_images}
                ],
                options={"temperature": 0.3},
                stream=True
            )

            for chunk in response_stream:
                content = chunk.get('message', {}).get('content', '')
                print(content, end="", flush=True)
            print()

        except Exception as e:
            print(f"\n❌ Interface Error: {e}")


if __name__ == "__main__":
    brain = AIBrain(model_name="qwen3-vl:8b")

    # Wire the recorder's background captioner to our model — this is what lets
    # each screenshot get a caption without recorder.py needing to import agent.py.
    recorder.set_captioner(brain.caption_image)

    recorder.select_or_create_session()
    target_session = recorder.current_session_dir

    print("🎛️ Initializing background monitoring...")
    recorder.start_monitoring()

    chat_interface_loop(target_session, brain)