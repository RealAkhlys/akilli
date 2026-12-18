import base64
import io
import json
import os
import re
import threading
import urllib.error
import urllib.request
from PIL import Image
from ollama import Client

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None

from config import settings
import storage

_STOPWORDS = {
    "what", "when", "where", "which", "that", "this", "with", "from", "have",
    "were", "was", "the", "and", "for", "you", "your", "did", "does", "about",
    "computer", "earlier", "before", "check", "file", "screen"
}

_RECENCY_WORDS = {
    "just", "last", "latest", "recent", "recently", "now", "currently",
    "az", "önce", "once", "son", "şimdi", "simdi", "şu", "su"
}

# Backwards-compatible module constants
MAX_CONTEXT_IMAGES = settings.max_context_images
MAX_TIMELINE_STEPS = settings.max_timeline_steps
VLM_MAX_IMAGE_WIDTH = settings.vlm_max_image_width
TOP_MATCHES_TO_EXPAND = settings.top_matches_to_expand
CHAT_NUM_CTX = settings.chat_num_ctx
TAGGER_KEEP_ALIVE = settings.tagger_keep_alive
CHAT_MODEL_KEEP_ALIVE = settings.chat_model_keep_alive


class AIBrain:
    def __init__(self, chat_model=None, tagger_model=None):
        self.client = Client()
        self.chat_model = chat_model or settings.chat_model
        self.model_name = self.chat_model  # backwards compatibility
        self.tagger_model = tagger_model or settings.tagger_model
        self._ollama_lock = threading.Lock()
        self._chat_active = threading.Event()
        self._ocr_engine = None
        self._ocr_lock = threading.Lock()
        self._ocr_warned = False
        self._last_selected_steps = []
        self._last_image_labels = []

    def _get_ocr_engine(self):
        if self._ocr_engine is not None:
            return self._ocr_engine
        if RapidOCR is None:
            if not self._ocr_warned:
                print("⚠️ rapidocr-onnxruntime is not installed; OCR indexing disabled.")
                self._ocr_warned = True
            return None
        with self._ocr_lock:
            if self._ocr_engine is None:
                self._ocr_engine = RapidOCR()
        return self._ocr_engine

    # ==========================================
    # VRAM HANDOFF
    # ==========================================
    def unload_model(self, model_name):
        """Forces a model out of VRAM immediately."""
        try:
            self.client.generate(model=model_name, prompt="", keep_alive=0)
        except Exception:
            pass

    def _encode_image_for_vlm(self, image_path, max_width=None):
        """Resizes oversized screenshots and encodes as JPEG bytes to cut VLM token/eval time."""
        target_width = max_width or settings.vlm_max_image_width
        with Image.open(image_path) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            if img.width > target_width:
                ratio = target_width / img.width
                img = img.resize((target_width, int(img.height * ratio)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=85)
            return buf.getvalue()

    # ==========================================
    # INDEXING (CPU OCR or optional VLM tagger)
    # ==========================================
    def _ocr_image(self, image_path):
        """Runs CPU-based RapidOCR (0 MB VRAM) and returns extracted text."""
        engine = self._get_ocr_engine()
        if engine is None:
            return None
        with self._ocr_lock:
            result, _ = engine(image_path)
        if not result:
            return None
        lines = [item[1].strip() for item in result if len(item) >= 2 and item[1].strip()]
        text = " | ".join(lines)
        return text[:1500] if text else None

    def tag_image(self, image_path):
        """
        Indexes a screenshot according to settings.tagger_mode:
        - "ocr": CPU RapidOCR (0 MB VRAM) -> {"ocr_text": ...}
        - "vlm": Ollama tagger_model -> {"caption": ...}
        - "off": returns None
        """
        mode = settings.tagger_mode
        if mode == "off":
            return None

        if mode == "ocr":
            text = self._ocr_image(image_path)
            return {"ocr_text": text} if text else None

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
                    "num_predict": 60,
                    "repeat_penalty": 1.3,
                    "num_ctx": 2048,
                },
                keep_alive=settings.tagger_keep_alive
            )
            tag = response.get("message", {}).get("content", "").strip()
            return {"caption": tag} if tag else None

    # ==========================================
    # CONTEXT ASSEMBLY
    # ==========================================
    def prepare_context(self, session_dir, user_prompt=None, max_images=None):
        """
        Loads session steps from SQLite (or legacy JSON), builds a compact
        timeline, and selects up to `max_images` relevant screenshots.
        """
        self._last_selected_steps = []
        self._last_image_labels = []
        num_ctx, default_max_images, max_timeline_steps, _ = settings.effective_chat_params()
        max_imgs = max_images or default_max_images
        ocr_snippet_len = 100 if num_ctx <= 4096 else 250

        if not session_dir:
            return "No session selected.", []

        all_steps = storage.load_steps(session_dir)
        if not all_steps:
            return "No history recorded yet.", []

        # 1. Build the text timeline (capped to recent steps to stay within context budget)
        timeline_strings = []
        for step in all_steps[-max_timeline_steps:]:
            action_desc = f"- Step {step['step_id']} [{step['trigger']}]: {step.get('action') or 'No action details'}"
            if step.get("window_title"):
                action_desc += f" | App: \"{step['window_title']}\""
            if step.get("captured_text_input"):
                clean_text = step["captured_text_input"].replace("\n", " ")
                action_desc += f" | Typed: \"{clean_text}\""
            ocr_text = step.get("ocr_text")
            if ocr_text:
                snippet = ocr_text[:ocr_snippet_len] + ("..." if len(ocr_text) > ocr_snippet_len else "")
                action_desc += f" | OCR: {snippet}"
            tag_text = step.get("caption")
            if tag_text and tag_text != "(not tagged - throttled)":
                action_desc += f" | Tags: {tag_text}"
            timeline_strings.append(action_desc)

        full_text_timeline = "\n".join(timeline_strings)

        # 2. Pick which screenshots to attach
        steps_with_images = [s for s in all_steps if s.get("image_path")]
        if not steps_with_images:
            return full_text_timeline, []

        selected_steps = self._select_relevant_steps(steps_with_images, user_prompt, max_imgs, session_dir=session_dir)

        image_paths = []
        image_labels = []
        kept_steps = []
        for step in selected_steps:
            abs_img_path = os.path.join(session_dir, step["image_path"])
            if os.path.exists(abs_img_path):
                idx = len(image_paths) + 1
                title = step.get("window_title") or "Unknown window"
                image_paths.append(abs_img_path)
                image_labels.append(f"Image {idx}: Step {step['step_id']} (App: \"{title}\")")
                kept_steps.append(step)

        self._last_selected_steps = kept_steps
        self._last_image_labels = image_labels
        return full_text_timeline, image_paths

    def _fallback_distinct_windows(self, steps_with_images, max_images):
        """
        Walks backward and picks the newest screenshot from up to `max_images`
        distinct window titles, filling any remaining slots with recent frames.
        """
        selected = []
        seen_ids = set()
        seen_windows = set()

        for s in reversed(steps_with_images):
            title = (s.get("window_title") or "").strip().lower()
            if title and title not in seen_windows:
                selected.append(s)
                seen_ids.add(s["step_id"])
                seen_windows.add(title)
                if len(selected) >= max_images:
                    break

        if len(selected) < max_images:
            for s in reversed(steps_with_images):
                if s["step_id"] not in seen_ids:
                    selected.append(s)
                    seen_ids.add(s["step_id"])
                    if len(selected) >= max_images:
                        break

        selected.sort(key=lambda s: s["step_id"])
        return selected

    def _select_relevant_steps(self, steps_with_images, user_prompt, max_images, session_dir=None):
        """
        Scores steps by FTS5/keyword overlap and recency, then expands top
        matches with immediate temporal neighbors in chronological order.
        """
        if not user_prompt:
            return self._fallback_distinct_windows(steps_with_images, max_images)

        tokens = re.findall(r"\w+", user_prompt.lower())
        is_recency_query = any(t in _RECENCY_WORDS for t in tokens)
        keywords = {w for w in tokens if len(w) >= 2 and w not in _STOPWORDS and w not in _RECENCY_WORDS}
        # Also include simple singular forms (e.g. "films" -> "film") so plurals match window/OCR text
        keywords |= {kw[:-1] for kw in list(keywords) if len(kw) >= 4 and kw.endswith("s")}

        if not keywords:
            return self._fallback_distinct_windows(steps_with_images, max_images)

        fts_ids = set()
        if session_dir:
            fts_hits = storage.search_steps_fts(session_dir, keywords, limit=10)
            fts_ids = {h["step_id"] for h in fts_hits}

        total = len(steps_with_images)
        scored = []
        for idx, s in enumerate(steps_with_images):
            window_title = (s.get("window_title") or "").lower()
            blob = " ".join(filter(None, [
                s.get("ocr_text") or "",
                s.get("caption") or "",
                s.get("action") or "",
                s.get("captured_text_input") or "",
            ])).lower()

            score = 0.0
            score += sum(5.0 for kw in keywords if kw in window_title)
            score += sum(2.0 for kw in keywords if kw in blob)
            if s["step_id"] in fts_ids:
                score += 2.0

            if score > 0 and is_recency_query and total > 1:
                # Favor more recent matching steps when user asks about "just"/"last"
                score += 2.0 * (idx / (total - 1))

            if score > 0:
                scored.append((score, s["step_id"], s))

        if not scored:
            return self._fallback_distinct_windows(steps_with_images, max_images)

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if max_images == 1:
            return [scored[0][2]]

        top_matches = [s for _, _, s in scored[:settings.top_matches_to_expand]]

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
            "titles, OCR text, and tags, along with the most relevant screenshots.\n\n"
            "Rules:\n"
            "- Read the actual text and UI shown in the attached screenshots and OCR carefully.\n"
            "- Base your answer strictly on what is directly visible in the screenshots and timeline.\n"
            "- Do NOT guess or infer deleted/unseen content from unrelated later steps. If the "
            "before-state or exact deleted text is not visible in the screenshots, say so clearly.\n\n"
            f"=== USER ACTIVITY TIMELINE ===\n{timeline}\n=============================="
            f"{images_section}"
        )

    # ==========================================
    # UNIFIED QUERY / STREAMING ENTRY POINTS
    # ==========================================
    def _resolve_api_key(self):
        return (
            settings.api_key.strip()
            or os.environ.get("AKILLI_API_KEY", "").strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )

    def _stream_api_chat(self, system_instructions, user_prompt, encoded_images, history=None):
        """Streams chat completions from an OpenAI-compatible REST endpoint."""
        api_key = self._resolve_api_key()
        if not api_key:
            raise ValueError(
                "API key is not set. Open 'API Settings...' in the sidebar or set AKILLI_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY."
            )

        base = settings.api_base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        user_content = [{"type": "text", "text": user_prompt}]
        for img_bytes in encoded_images:
            b64 = base64.b64encode(img_bytes).decode("ascii")
            user_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            })

        messages = [{"role": "system", "content": system_instructions}]
        if history:
            messages.extend(history[-6:])
        messages.append({"role": "user", "content": user_content})

        payload = json.dumps({
            "model": settings.api_model,
            "messages": messages,
            "temperature": 0.3,
            "stream": True,
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice0 = choices[0]
                    delta = choice0.get("delta") or {}
                    content = delta.get("content") or ""
                    if content:
                        yield content
                    finish_reason = choice0.get("finish_reason")
                    if finish_reason and finish_reason not in ("stop", None):
                        yield f"\n\n⚠️ [API stopped early: {finish_reason}]"
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"API HTTP {e.code}: {body[:300]}") from e

    def stream_query(self, session_dir, user_prompt, history=None):
        """
        Prepares context using effective VRAM/API params, then streams from
        either the configured API backend or local Ollama.
        """
        num_ctx, max_imgs, _, max_width = settings.effective_chat_params()
        timeline, relevant_images = self.prepare_context(
            session_dir, user_prompt=user_prompt, max_images=max_imgs
        )
        system_instructions = self._build_system_prompt(timeline, self._last_image_labels)
        encoded_images = [self._encode_image_for_vlm(p, max_width=max_width) for p in relevant_images]

        if settings.backend == "api":
            yield from self._stream_api_chat(
                system_instructions, user_prompt, encoded_images, history=history
            )
            return

        messages = [{"role": "system", "content": system_instructions}]
        if history:
            for h in history[-4:]:
                content = h["content"]
                if h["role"] == "assistant" and len(content) > 600:
                    content = content[:600] + "..."
                messages.append({"role": h["role"], "content": content})
        messages.append({"role": "user", "content": user_prompt, "images": encoded_images})

        self._chat_active.set()
        try:
            with self._ollama_lock:
                if settings.tagger_mode == "vlm":
                    self.unload_model(self.tagger_model)
                response_stream = self.client.chat(
                    model=self.chat_model,
                    messages=messages,
                    options={"temperature": 0.3, "num_ctx": num_ctx, "repeat_penalty": 1.15},
                    keep_alive=settings.chat_model_keep_alive,
                    think=False,
                    stream=True,
                )
                received_content = False
                thinking_chunks = []
                for chunk in response_stream:
                    msg = chunk.get("message") or {}
                    content = msg.get("content") or ""
                    thinking = msg.get("thinking") or ""
                    if content:
                        received_content = True
                        yield content
                    elif thinking:
                        thinking_chunks.append(thinking)

                if not received_content and thinking_chunks:
                    yield (
                        "⚠️ Model spent its context budget on internal thinking without "
                        "producing a final answer. Try switching to the API backend or a "
                        "non-thinking model.\n\nThinking excerpt:\n"
                        + "".join(thinking_chunks)[-500:]
                    )
        finally:
            self._chat_active.clear()

    def query_with_context(self, session_dir, user_prompt, history=None):
        """Non-streaming wrapper around stream_query."""
        print("\n🧠 Brain: Extracting session timeline and relevant visuals...")
        print(f"📡 Sending request to local Ollama ({self.chat_model})...")
        try:
            chunks = list(self.stream_query(session_dir, user_prompt, history=history))
            content = "".join(chunks)
            if not content.strip():
                return (
                    "❌ Ollama returned an empty response. The model may have just been "
                    "unloaded/reloaded — try asking again, or run `ollama ps` to confirm it's resident."
                )
            return content
        except Exception as e:
            return f"❌ Ollama Error: Make sure your Ollama app is running! Details: {e}"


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
