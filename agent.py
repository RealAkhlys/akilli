import io
import os
import json
import re
import threading
from PIL import Image
from ollama import Client

# Words too common to be useful as relevance signals when matching a prompt
# against tags/actions.
_STOPWORDS = {
    "what", "when", "where", "which", "that", "this", "with", "from", "have",
    "were", "was", "the", "and", "for", "you", "your", "did", "does", "about",
    "last", "computer", "recently", "earlier", "before", "check", "just"
}

# How many images (max) to send to the chat model for a single query,
# including neighbor-expansion frames around a relevant match.
MAX_CONTEXT_IMAGES = 3

# Cap the text timeline to the most recent steps so long sessions don't
# overflow the chat model's context window.
MAX_TIMELINE_STEPS = 50

# Downscale screenshots before sending to VLMs to cut vision token count
# and prompt-eval latency while keeping UI text legible.
VLM_MAX_IMAGE_WIDTH = 1280

# How many top-scoring distinct steps to expand with temporal neighbors.
TOP_MATCHES_TO_EXPAND = 1

# Ollama context & keep_alive settings. Keeping num_ctx at 8192 (with 3
# downscaled images) keeps the KV cache small enough to stay in 8GB VRAM
# without spilling to CPU RAM.
CHAT_NUM_CTX = 8192
TAGGER_KEEP_ALIVE = "60m"
CHAT_MODEL_KEEP_ALIVE = "5m"


class AIBrain:
    def __init__(self, chat_model="qwen3-vl:8b", tagger_model="moondream"):
        """
        chat_model: the model used for all chat replies (with or without
            images attached) — loaded on demand, evicted quickly after use.
        tagger_model: the small vision model used to tag every recorded
            screenshot as it's captured — kept resident essentially always.
        """
        self.client = Client()
        self.model_name = chat_model      # kept for backwards compatibility
        self.chat_model = chat_model
        self.tagger_model = tagger_model
        self._ollama_lock = threading.Lock()
        self._chat_active = threading.Event()

    # ==========================================
    # VRAM HANDOFF (explicit, not left to Ollama's automatic LRU eviction)
    # ==========================================
    def unload_model(self, model_name):
        """
        Forces a model out of VRAM immediately, rather than waiting on
        keep_alive expiry or automatic eviction.
        """
        try:
            self.client.generate(model=model_name, prompt="", keep_alive=0)
        except Exception:
            pass

    def _encode_image_for_vlm(self, image_path, max_width=VLM_MAX_IMAGE_WIDTH):
        """Resizes oversized screenshots and encodes as JPEG bytes to cut VLM token/eval time."""
        with Image.open(image_path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            if img.width > max_width:
                ratio = max_width / img.width
                img = img.resize((max_width, int(img.height * ratio)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return buf.getvalue()

    # ==========================================
    # TAGGING (called by recorder.py's background worker)
    # ==========================================
    def tag_image(self, image_path):
        """
        Produces a short, search-friendly tag string for a screenshot using
        the small resident tagger model. Skips if chat inference is currently
        active so the two models don't fight over VRAM.
        """
        if self._chat_active.is_set():
            return None

        img_bytes = self._encode_image_for_vlm(image_path, max_width=1024)

        with self._ollama_lock:
            if self._chat_active.is_set():
                return None
            response = self.client.chat(
                model=self.tagger_model,
                messages=[
                    {
                        "role": "user",
                        "content": "Describe this screenshot in a short phrase: what app is it, and what's on screen?",
                        "images": [img_bytes]
                    }
                ],
                options={
                    "temperature": 0.1,
                    "num_predict": 60,      # hard cap — prevents runaway repetition loops
                    "repeat_penalty": 1.3,  # discourages repetition collapse
                    "num_ctx": 2048,        # moondream's native trained context
                },
                keep_alive=TAGGER_KEEP_ALIVE
            )
            tag = response.get("message", {}).get("content", "").strip()
            return tag or None

    # ==========================================
    # CONTEXT ASSEMBLY
    # ==========================================
    def prepare_context(self, session_dir, user_prompt=None, max_images=MAX_CONTEXT_IMAGES):
        """
        Reads the activity log, formats the full text timeline (window title +
        tags + typed text), and selects which screenshots to attach —
        preferring images relevant to user_prompt (plus their temporal
        neighbors for context), falling back to the most recent ones if
        nothing scores or no prompt was given.
        """
        if not session_dir:
            return "No session selected.", []

        log_file = os.path.join(session_dir, "activity_log.json")

        if not os.path.exists(log_file):
            return "No history recorded yet.", []

        with open(log_file, "r", encoding="utf-8") as f:
            try:
                steps = json.load(f)
            except json.JSONDecodeError:
                return "History file is empty or corrupted.", []

        if not steps:
            return "No steps recorded in this session yet.", []

        # 1. Build the text timeline (capped to recent steps to stay within context)
        timeline_strings = []
        for step in steps[-MAX_TIMELINE_STEPS:]:
            action_desc = f"- Step {step['step_id']} [{step['trigger']}]: {step['action'] or 'No action details'}"
            if step.get("window_title"):
                action_desc += f" | App: \"{step['window_title']}\""
            if step.get("captured_text_input"):
                clean_text = step["captured_text_input"].replace("\n", " ")
                action_desc += f" | Typed: \"{clean_text}\""
            tag_text = step.get("caption")
            if tag_text and tag_text != "(not tagged - throttled)":
                action_desc += f" | Tags: {tag_text}"
            timeline_strings.append(action_desc)

        full_text_timeline = "\n".join(timeline_strings)

        # 2. Pick which screenshots to attach
        steps_with_images = [s for s in steps if s.get("image_path")]
        if not steps_with_images:
            return full_text_timeline, []

        selected_steps = self._select_relevant_steps(steps_with_images, user_prompt, max_images)

        image_paths = []
        image_labels = []
        for step in selected_steps:
            abs_img_path = os.path.join(session_dir, step["image_path"])
            if os.path.exists(abs_img_path):
                idx = len(image_paths) + 1
                title = step.get("window_title") or "Unknown window"
                image_paths.append(abs_img_path)
                image_labels.append(f"Image {idx}: Step {step['step_id']} (App: \"{title}\")")

        if image_labels:
            self._last_image_labels = image_labels
        else:
            self._last_image_labels = []

        return full_text_timeline, image_paths

    def _select_relevant_steps(self, steps_with_images, user_prompt, max_images):
        """
        Scores steps by keyword overlap between user_prompt and their
        window_title/tags/action/typed-text (window_title weighted highest).
        Expands top matches with immediate temporal neighbors and returns
        them in chronological order.
        """
        if not user_prompt:
            return steps_with_images[-max_images:]

        keywords = {
            w for w in re.findall(r"\w+", user_prompt.lower())
            if len(w) >= 2 and w not in _STOPWORDS
        }
        if not keywords:
            return steps_with_images[-max_images:]

        scored = []
        for s in steps_with_images:
            window_title = (s.get("window_title") or "").lower()
            blob = " ".join(filter(None, [
                s.get("caption") or "",
                s.get("action") or "",
                s.get("captured_text_input") or ""
            ])).lower()

            score = 0
            score += sum(5 for kw in keywords if kw in window_title)
            score += sum(1 for kw in keywords if kw in blob)

            if score > 0:
                scored.append((score, s["step_id"], s))

        if not scored:
            return steps_with_images[-max_images:]

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        top_matches = [s for _, _, s in scored[:TOP_MATCHES_TO_EXPAND]]

        id_to_index = {s["step_id"]: i for i, s in enumerate(steps_with_images)}
        seen_ids = set()
        expanded = []
        for match in top_matches:
            idx = id_to_index[match["step_id"]]
            for neighbor_idx in (idx - 1, idx, idx + 1):
                if 0 <= neighbor_idx < len(steps_with_images):
                    candidate = steps_with_images[neighbor_idx]
                    if candidate["step_id"] not in seen_ids:
                        expanded.append(candidate)
                        seen_ids.add(candidate["step_id"])

        selected = expanded[:max_images]
        selected.sort(key=lambda s: s["step_id"])
        return selected

    def _build_system_prompt(self, timeline, image_labels=None):
        images_section = ""
        if image_labels:
            images_section = (
                "\n\n=== ATTACHED SCREENSHOTS (IN ORDER) ===\n"
                + "\n".join(image_labels)
                + "\n======================================="
            )
        return (
            "You are an advanced local OS context assistant. Below is the text history timeline "
            "of what the user has done on their computer during this session, including window "
            "titles and short tags captured at the time, along with the most relevant screenshots.\n\n"
            "Rules:\n"
            "- Read the actual text and UI shown in the attached screenshots carefully.\n"
            "- Base your answer strictly on what is directly visible in the screenshots and timeline.\n"
            "- Do NOT guess or infer deleted/unseen content from unrelated later steps. If the "
            "before-state or exact deleted text is not visible in the screenshots, say so clearly.\n\n"
            f"=== USER ACTIVITY TIMELINE ===\n{timeline}\n=============================="
            f"{images_section}"
        )

    # ==========================================
    # UNIFIED QUERY / STREAMING ENTRY POINTS
    # ==========================================
    def stream_query(self, session_dir, user_prompt):
        """
        Prepares context, unloads the tagger model under lock to free VRAM,
        and yields streamed response chunks from the chat model.
        """
        self._last_image_labels = []
        timeline, relevant_images = self.prepare_context(session_dir, user_prompt=user_prompt)
        system_instructions = self._build_system_prompt(timeline, getattr(self, "_last_image_labels", []))

        encoded_images = [self._encode_image_for_vlm(p) for p in relevant_images]

        self._chat_active.set()
        try:
            with self._ollama_lock:
                self.unload_model(self.tagger_model)
                response_stream = self.client.chat(
                    model=self.chat_model,
                    messages=[
                        {"role": "system", "content": system_instructions},
                        {"role": "user", "content": user_prompt, "images": encoded_images}
                    ],
                    options={"temperature": 0.3, "num_ctx": CHAT_NUM_CTX},
                    keep_alive=CHAT_MODEL_KEEP_ALIVE,
                    think=False,
                    stream=True
                )
                for chunk in response_stream:
                    content = chunk.get("message", {}).get("content", "")
                    if content:
                        yield content
        finally:
            self._chat_active.clear()

    def query_with_context(self, session_dir, user_prompt):
        """Non-streaming wrapper around stream_query."""
        print("\n🧠 Brain: Extracting session timeline and relevant visuals...")
        print(f"📡 Sending request to local Ollama ({self.chat_model})...")
        try:
            chunks = list(self.stream_query(session_dir, user_prompt))
            content = "".join(chunks)
            if not content.strip():
                return (
                    "❌ Ollama returned an empty response. The model may have just been "
                    "unloaded/reloaded — try asking again, or run `ollama ps` to confirm it's resident."
                )
            return content
        except Exception as e:
            return f"❌ Ollama Error: Make sure your Ollama app is running! Details: {e}"


# ==========================================
# QUICK STANDALONE TEST
# ==========================================
if __name__ == "__main__":
    TEST_SESSION_FOLDER = "ENTER_A_REAL_SESSION_FOLDER_NAME_HERE"

    if os.path.exists(TEST_SESSION_FOLDER):
        brain = AIBrain()
        answer = brain.query_with_context(
            session_dir=os.path.abspath(TEST_SESSION_FOLDER),
            user_prompt="What was the very last thing I did on my screen?"
        )
        print("\n🤖 AI Response:\n", answer)
    else:
        print("Please paste an existing session folder name into TEST_SESSION_FOLDER to run this standalone test.")
