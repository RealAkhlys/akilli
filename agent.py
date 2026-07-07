import os
import json
import re
from ollama import Client

# Words too common to be useful as relevance signals when matching a prompt
# against captions/actions.
_STOPWORDS = {
    "what", "when", "where", "which", "that", "this", "with", "from", "have",
    "were", "was", "the", "and", "for", "you", "your", "did", "does", "about",
    "last", "screen", "computer", "recently", "earlier", "before"
}


class AIBrain:
    def __init__(self, model_name="qwen3-vl:8b"):
        """Initializes connection to your local Ollama instance."""
        self.client = Client()
        self.model_name = model_name

    # ==========================================
    # CAPTIONING (called by recorder.py's background worker)
    # ==========================================
    def caption_image(self, image_path):
        """
        Produces a short, one-sentence description of a screenshot.
        This is intentionally cheap/fast — it's called once per meaningful step,
        not per query — so it uses a minimal prompt and no chat history.
        """
        response = self.client.chat(
            model=self.model_name,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "In one concise sentence, describe what's visible on this screen: "
                        "the application/window, the key content, and any notable state "
                        "(e.g. error message, form, code file, browser tab). No preamble."
                    ),
                    "images": [image_path]
                }
            ],
            options={"temperature": 0.2}
        )
        return response['message']['content'].strip()

    # ==========================================
    # CONTEXT ASSEMBLY
    # ==========================================
    def prepare_context(self, session_dir, user_prompt=None, max_images=3):
        """
        Reads the activity log, formats the full text timeline (including any
        captions generated at capture time), and selects which screenshots to
        attach — preferring images relevant to user_prompt, falling back to the
        most recent ones if nothing scores or no prompt was given.
        """
        log_file = os.path.join(session_dir, "activity_log.json")

        if not os.path.exists(log_file):
            return "No history recorded yet.", []

        with open(log_file, "r") as f:
            try:
                steps = json.load(f)
            except json.JSONDecodeError:
                return "History file is empty or corrupted.", []

        if not steps:
            return "No steps recorded in this session yet.", []

        # 1. Build the text timeline, now including captions when available
        timeline_strings = []
        for step in steps:
            action_desc = f"- Step {step['step_id']} [{step['trigger']}]: {step['action'] or 'No action details'}"
            if step.get('captured_text_input'):
                clean_text = step['captured_text_input'].replace('\n', ' ')
                action_desc += f" | Typed: \"{clean_text}\""
            caption = step.get('caption')
            if caption and caption != "(not captioned - heartbeat throttled)":
                action_desc += f" | Screen: {caption}"
            timeline_strings.append(action_desc)

        full_text_timeline = "\n".join(timeline_strings)

        # 2. Pick which screenshots to attach
        steps_with_images = [s for s in steps if s.get("image_path")]
        if not steps_with_images:
            return full_text_timeline, []

        selected_steps = self._select_relevant_steps(steps_with_images, user_prompt, max_images)

        image_paths = []
        for step in selected_steps:
            abs_img_path = os.path.join(session_dir, step["image_path"])  # FIXED: was mangling "images/" -> "images"
            if os.path.exists(abs_img_path):
                image_paths.append(abs_img_path)

        return full_text_timeline, image_paths

    def _select_relevant_steps(self, steps_with_images, user_prompt, max_images):
        """
        Scores steps by keyword overlap between user_prompt and their
        caption/action/typed-text. Falls back to the most recent steps if
        there's no prompt or nothing scores above zero.
        """
        if not user_prompt:
            return steps_with_images[-max_images:]

        keywords = {
            w for w in re.findall(r"[a-zA-Z0-9]+", user_prompt.lower())
            if len(w) > 3 and w not in _STOPWORDS
        }
        if not keywords:
            return steps_with_images[-max_images:]

        scored = []
        for s in steps_with_images:
            blob = " ".join(filter(None, [
                s.get("caption") or "",
                s.get("action") or "",
                s.get("captured_text_input") or ""
            ])).lower()
            score = sum(1 for kw in keywords if kw in blob)
            if score > 0:
                scored.append((score, s["step_id"], s))

        if not scored:
            return steps_with_images[-max_images:]

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [s for _, _, s in scored[:max_images]]

    # ==========================================
    # MAIN QUERY ENTRY POINT
    # ==========================================
    def query_with_context(self, session_dir, user_prompt):
        """Bundles the relevant session context with the user's prompt and asks Ollama."""
        print("\n🧠 Brain: Extracting session timeline and relevant visuals...")
        timeline, relevant_images = self.prepare_context(session_dir, user_prompt=user_prompt)

        system_instructions = (
            "You are an advanced local OS context assistant. Below is the text history timeline "
            "of what the user has done on their computer during this session, including short "
            "screen descriptions captured at the time. You will also be provided images of the "
            "screenshots most relevant to the user's question. Use both to answer accurately.\n\n"
            f"=== USER ACTIVITY TIMELINE ===\n{timeline}\n=============================="
        )

        print(f"📡 Sending request to local Ollama ({self.model_name})...")

        try:
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_instructions},
                    {"role": "user", "content": user_prompt, "images": relevant_images}
                ],
                options={"temperature": 0.3}
            )
            return response['message']['content']

        except Exception as e:
            return f"❌ Ollama Error: Make sure your Ollama app is running! Details: {e}"


# ==========================================
# QUICK STANDALONE TEST
# ==========================================
if __name__ == "__main__":
    TEST_SESSION_FOLDER = "ENTER_A_REAL_SESSION_FOLDER_NAME_HERE"

    if os.path.exists(TEST_SESSION_FOLDER):
        brain = AIBrain(model_name="qwen3-vl:8b")
        answer = brain.query_with_context(
            session_dir=os.path.abspath(TEST_SESSION_FOLDER),
            user_prompt="What was the very last thing I did on my screen?"
        )
        print("\n🤖 AI Response:\n", answer)
    else:
        print("Please paste an existing session folder name into TEST_SESSION_FOLDER to run this standalone test.")