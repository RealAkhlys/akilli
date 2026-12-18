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

    history = []

    while True:
        try:
            user_prompt = input("\n👤 You: ").strip()

            if not user_prompt:
                continue
            if user_prompt.lower() in ["exit", "quit"]:
                emergency_shutdown(None, None)

            print("\n🤖 AI Assistant: ", end="", flush=True)

            reply_chunks = []
            for content in brain.stream_query(session_dir, user_prompt=user_prompt, history=history):
                reply_chunks.append(content)
                print(content, end="", flush=True)

            full_reply = "".join(reply_chunks)
            if not full_reply.strip():
                print(
                    "❌ Got an empty response from Ollama — the model may have just unloaded/reloaded. "
                    "Run `ollama ps` in another terminal to check, then try again."
                )
            else:
                history.append({"role": "user", "content": user_prompt})
                history.append({"role": "assistant", "content": full_reply})
            print()

        except Exception as e:
            print(f"\n❌ Interface Error: {e}")


if __name__ == "__main__":
    brain = AIBrain()

    recorder.set_tagger(brain.tag_image)

    recorder.select_or_create_session()
    target_session = recorder.current_session_dir

    print("🎛️ Initializing background monitoring...")
    recorder.start_monitoring()

    chat_interface_loop(target_session, brain)
