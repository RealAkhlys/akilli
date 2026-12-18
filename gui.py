import os
import threading
import customtkinter as ctk
from PIL import Image

import recorder
from agent import AIBrain
from config import save_config, settings

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

_TAGGER_LABELS = {
    "OCR (0 VRAM)": "ocr",
    "VLM (moondream)": "vlm",
    "Off": "off",
}
_TAGGER_MODES_TO_LABELS = {v: k for k, v in _TAGGER_LABELS.items()}

_BACKEND_LABELS = {
    "Ollama (Local)": "ollama",
    "API (OpenAI-Compat)": "api",
}
_BACKEND_MODES_TO_LABELS = {v: k for k, v in _BACKEND_LABELS.items()}


class AICopilotGUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Must match settings.gui_window_title_marker so recorder pauses on focus.
        self.title("AI Steps Copilot")
        self.geometry("1020x680")

        self.brain = AIBrain()
        self.selected_session_dir = None
        self.recording_active = False
        self.chat_history = []
        self._preview_windows = []

        recorder.set_tagger(self.brain.tag_image)

        self.grid_columnconfigure(0, weight=0, minsize=270)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.build_sidebar()
        self.build_chat_area()

        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ==========================================
    # UI COMPONENT BUILDERS
    # ==========================================
    def build_sidebar(self):
        """Creates the left panel for session management and privacy/model controls."""
        self.sidebar = ctk.CTkFrame(self, corner_radius=0, width=270)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        self.logo_label = ctk.CTkLabel(
            self.sidebar, text="🤖 AI Steps", font=ctk.CTkFont(size=20, weight="bold")
        )
        self.logo_label.pack(padx=20, pady=(20, 12))

        session_header = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        session_header.pack(fill="x", padx=20, pady=(6, 2))
        ctk.CTkLabel(session_header, text="Session:", anchor="w").pack(side="left")
        self.refresh_btn = ctk.CTkButton(
            session_header, text="↻", width=28, height=24, command=self.refresh_sessions
        )
        self.refresh_btn.pack(side="right")

        recorder.enforce_storage_policies()
        self.sessions_list = recorder.get_all_sessions()
        session_names = ["✨ Create New Session"] + [s["name"] for s in self.sessions_list]

        self.session_dropdown = ctk.CTkOptionMenu(self.sidebar, values=session_names)
        self.session_dropdown.pack(fill="x", padx=20, pady=(2, 10))

        self.start_btn = ctk.CTkButton(
            self.sidebar, text="Launch Recorder", command=self.start_session_pipeline
        )
        self.start_btn.pack(fill="x", padx=20, pady=(6, 5))

        self.stop_btn = ctk.CTkButton(
            self.sidebar,
            text="Stop Recording",
            command=self.stop_session_pipeline,
            fg_color="#7a1f1f",
            hover_color="#5c1717",
            state="disabled",
        )
        self.stop_btn.pack(fill="x", padx=20, pady=(4, 14))

        # Backend, Model & Indexing Settings
        ctk.CTkLabel(self.sidebar, text="AI Backend:", anchor="w").pack(
            fill="x", padx=20, pady=(4, 2)
        )
        self.backend_dropdown = ctk.CTkOptionMenu(
            self.sidebar,
            values=list(_BACKEND_LABELS.keys()),
            command=self.on_backend_change,
        )
        self.backend_dropdown.set(_BACKEND_MODES_TO_LABELS.get(settings.backend, "Ollama (Local)"))
        self.backend_dropdown.pack(fill="x", padx=20, pady=(2, 6))

        self.api_settings_btn = ctk.CTkButton(
            self.sidebar,
            text="API Settings...",
            height=26,
            fg_color="#2b2d30",
            hover_color="#3b3e42",
            command=self.open_api_settings_dialog,
        )
        self.api_settings_btn.pack(fill="x", padx=20, pady=(0, 8))

        ctk.CTkLabel(self.sidebar, text="Ollama Model:", anchor="w").pack(
            fill="x", padx=20, pady=(2, 2)
        )
        models = list(settings.available_chat_models)
        if settings.chat_model not in models:
            models.insert(0, settings.chat_model)
        self.model_dropdown = ctk.CTkOptionMenu(
            self.sidebar, values=models, command=self.on_model_change
        )
        self.model_dropdown.set(settings.chat_model)
        self.model_dropdown.pack(fill="x", padx=20, pady=(2, 6))

        self.low_vram_switch = ctk.CTkSwitch(
            self.sidebar, text="Low VRAM Mode (8B)", command=self.on_low_vram_toggle
        )
        if settings.low_vram_mode:
            self.low_vram_switch.select()
        self.low_vram_switch.pack(fill="x", padx=20, pady=(2, 8))

        ctk.CTkLabel(self.sidebar, text="Background Indexer:", anchor="w").pack(
            fill="x", padx=20, pady=(2, 2)
        )
        self.tagger_dropdown = ctk.CTkOptionMenu(
            self.sidebar,
            values=list(_TAGGER_LABELS.keys()),
            command=self.on_tagger_mode_change,
        )
        self.tagger_dropdown.set(_TAGGER_MODES_TO_LABELS.get(settings.tagger_mode, "OCR (0 VRAM)"))
        self.tagger_dropdown.pack(fill="x", padx=20, pady=(2, 10))

        # Privacy & Capture Toggles
        self.keystroke_switch = ctk.CTkSwitch(
            self.sidebar, text="Capture Keystrokes", command=self.on_keystroke_toggle
        )
        if settings.capture_keystrokes:
            self.keystroke_switch.select()
        self.keystroke_switch.pack(fill="x", padx=20, pady=(4, 6))

        self.monitor_switch = ctk.CTkSwitch(
            self.sidebar, text="Active Monitor Only", command=self.on_monitor_toggle
        )
        if settings.active_monitor_only:
            self.monitor_switch.select()
        self.monitor_switch.pack(fill="x", padx=20, pady=(4, 10))

        self.status_label = ctk.CTkLabel(
            self.sidebar, text="Status: Idle", text_color="gray", font=ctk.CTkFont(size=12)
        )
        self.status_label.pack(side="bottom", pady=(0, 6))

        self.focus_note_label = ctk.CTkLabel(
            self.sidebar,
            text="⏸ Recording auto-pauses\nwhile this window is focused",
            text_color="gray",
            font=ctk.CTkFont(size=10),
            justify="center",
        )
        self.focus_note_label.pack(side="bottom", pady=(0, 14))

    def build_chat_area(self):
        """Creates the right panel with chat stream, attached step previews, and quick actions."""
        self.chat_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.chat_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        self.chat_frame.grid_rowconfigure(0, weight=1)
        self.chat_frame.grid_columnconfigure(0, weight=1)

        self.chat_display = ctk.CTkTextbox(
            self.chat_frame, state="disabled", font=ctk.CTkFont(size=14), wrap="word"
        )
        self.chat_display.grid(row=0, column=0, columnspan=2, sticky="nsew", pady=(0, 8))

        # Attached screenshots indicator bar
        self.context_bar = ctk.CTkFrame(self.chat_frame, fg_color="transparent", height=30)
        self.context_bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        # Quick action chips
        self.quick_bar = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
        self.quick_bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self.quick_buttons = []
        quick_prompts = [
            ("What's on my screen?", True),
            ("Summarize recent activity", False),
            ("Help with current error", False),
        ]
        for label, capture_first in quick_prompts:
            btn = ctk.CTkButton(
                self.quick_bar,
                text=label,
                height=26,
                font=ctk.CTkFont(size=12),
                fg_color="#2b2d30",
                hover_color="#3b3e42",
                state="disabled",
                command=lambda p=label, cf=capture_first: self.trigger_quick_action(p, cf),
            )
            btn.pack(side="left", padx=(0, 8))
            self.quick_buttons.append(btn)

        self.entry_box = ctk.CTkEntry(
            self.chat_frame, placeholder_text="Ask your local model something...", state="disabled"
        )
        self.entry_box.grid(row=3, column=0, sticky="ew", padx=(0, 10))
        self.entry_box.bind("<Return>", lambda event: self.send_message())

        self.send_btn = ctk.CTkButton(
            self.chat_frame, text="Ask AI", width=100, command=self.send_message, state="disabled"
        )
        self.send_btn.grid(row=3, column=1, sticky="e")

    # ==========================================
    # SETTINGS & SESSION CALLBACKS
    # ==========================================
    def refresh_sessions(self):
        self.sessions_list = recorder.get_all_sessions()
        session_names = ["✨ Create New Session"] + [s["name"] for s in self.sessions_list]
        self.session_dropdown.configure(values=session_names)
        if self.session_dropdown.get() not in session_names:
            self.session_dropdown.set("✨ Create New Session")

    def on_backend_change(self, choice):
        settings.backend = _BACKEND_LABELS.get(choice, "ollama")
        save_config(settings)
        target = settings.api_model if settings.backend == "api" else settings.chat_model
        self.append_to_chat(f"Switched AI backend to `{choice}` ({target}).")

    def on_low_vram_toggle(self):
        settings.low_vram_mode = bool(self.low_vram_switch.get())
        save_config(settings)
        num_ctx, max_imgs, _, width = settings.effective_chat_params()
        self.append_to_chat(
            f"Low VRAM Mode {'ON' if settings.low_vram_mode else 'OFF'} "
            f"(num_ctx={num_ctx}, max_images={max_imgs}, width={width}px)."
        )

    def open_api_settings_dialog(self):
        win = ctk.CTkToplevel(self)
        win.title("API Backend Settings")
        win.geometry("460x290")
        win.grab_set()

        ctk.CTkLabel(win, text="Base URL (OpenAI-Compatible):", anchor="w").pack(
            fill="x", padx=20, pady=(16, 2)
        )
        url_entry = ctk.CTkEntry(win)
        url_entry.insert(0, settings.api_base_url)
        url_entry.pack(fill="x", padx=20, pady=(0, 10))

        ctk.CTkLabel(win, text="Model Name:", anchor="w").pack(fill="x", padx=20, pady=(2, 2))
        model_entry = ctk.CTkEntry(win)
        model_entry.insert(0, settings.api_model)
        model_entry.pack(fill="x", padx=20, pady=(0, 10))

        ctk.CTkLabel(win, text="API Key (or use AKILLI_API_KEY env var):", anchor="w").pack(
            fill="x", padx=20, pady=(2, 2)
        )
        key_entry = ctk.CTkEntry(win, show="*")
        key_entry.insert(0, settings.api_key)
        key_entry.pack(fill="x", padx=20, pady=(0, 16))

        def save_and_close():
            settings.api_base_url = url_entry.get().strip() or settings.api_base_url
            settings.api_model = model_entry.get().strip() or settings.api_model
            settings.api_key = key_entry.get().strip()
            save_config(settings)
            self.append_to_chat(f"Saved API settings (model: `{settings.api_model}`).")
            win.destroy()

        ctk.CTkButton(win, text="Save", command=save_and_close).pack(padx=20, pady=(0, 12))

    def on_model_change(self, choice):
        settings.chat_model = choice
        self.brain.chat_model = choice
        save_config(settings)
        self.append_to_chat(f"Switched chat model to `{choice}`.")

    def on_tagger_mode_change(self, choice):
        mode = _TAGGER_LABELS.get(choice, "ocr")
        settings.tagger_mode = mode
        save_config(settings)
        self.append_to_chat(f"Background indexer set to `{choice}`.")

    def on_keystroke_toggle(self):
        settings.capture_keystrokes = bool(self.keystroke_switch.get())
        save_config(settings)

    def on_monitor_toggle(self):
        settings.active_monitor_only = bool(self.monitor_switch.get())
        save_config(settings)

    # ==========================================
    # CHAT & SCREENSHOT PREVIEW HELPERS
    # ==========================================
    def append_to_chat(self, text, tag_sender="System"):
        """Safely updates the text container widget."""
        self.chat_display.configure(state="normal")
        if tag_sender == "User":
            self.chat_display.insert("end", f"\n👤 You: {text}\n")
        elif tag_sender == "AI":
            self.chat_display.insert("end", text)
        else:
            self.chat_display.insert("end", f"\n⚙️ {text}\n")
        self.chat_display.configure(state="disabled")
        self.chat_display.see("end")

    def _update_context_bar(self, steps):
        for child in self.context_bar.winfo_children():
            child.destroy()
        if not steps or not self.selected_session_dir:
            return

        ctk.CTkLabel(
            self.context_bar, text="Attached:", text_color="gray", font=ctk.CTkFont(size=11)
        ).pack(side="left", padx=(0, 6))

        for step in steps:
            img_rel = step.get("image_path")
            if not img_rel:
                continue
            img_abs = os.path.join(self.selected_session_dir, img_rel)
            title = (step.get("window_title") or "Window")[:22]
            btn = ctk.CTkButton(
                self.context_bar,
                text=f"Step {step['step_id']} ({title})",
                height=24,
                font=ctk.CTkFont(size=11),
                fg_color="#1f3b5c",
                hover_color="#2a4d78",
                command=lambda p=img_abs, sid=step["step_id"]: self._open_image_preview(p, sid),
            )
            btn.pack(side="left", padx=(0, 6))

    def _open_image_preview(self, image_path, step_id):
        if not os.path.exists(image_path):
            self.append_to_chat(f"Screenshot for Step {step_id} not found on disk.")
            return
        win = ctk.CTkToplevel(self)
        win.title(f"Step {step_id} Screenshot")
        win.geometry("820x500")
        with Image.open(image_path) as img:
            copy = img.copy()
        ctk_img = ctk.CTkImage(light_image=copy, dark_image=copy, size=(780, int(780 * copy.height / copy.width)))
        lbl = ctk.CTkLabel(win, image=ctk_img, text="")
        lbl.image = ctk_img
        lbl.pack(padx=16, pady=16, expand=True)
        self._preview_windows.append(win)

    def _set_input_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        self.entry_box.configure(state=state)
        self.send_btn.configure(state=state)
        for btn in self.quick_buttons:
            btn.configure(state=state)

    # ==========================================
    # WORKFLOW LOGIC
    # ==========================================
    def start_session_pipeline(self):
        """Configures paths based on user choices and triggers OS trackers."""
        selection = self.session_dropdown.get()

        if selection == "✨ Create New Session":
            session_dir = recorder.init_new_session()
            self.refresh_sessions()
        else:
            matched = next((s for s in self.sessions_list if s["name"] == selection), None)
            if not matched or not os.path.exists(matched["path"]):
                self.append_to_chat(
                    f"❌ Session '{selection}' no longer exists on disk. Please create a new session."
                )
                return
            session_dir = recorder.resume_session(matched["path"])

        self.selected_session_dir = session_dir
        self.chat_history = []
        self._update_context_bar([])

        recorder.start_monitoring()
        self.recording_active = True

        self.status_label.configure(text="Status: 🔴 Recording Active", text_color="red")
        self.session_dropdown.configure(state="disabled")
        self.refresh_btn.configure(state="disabled")
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self._set_input_enabled(True)

        self.append_to_chat(
            f"Session setup complete. Monitoring started at Step {recorder.step_counter}. "
            f"(Recording auto-pauses while this window is focused.)"
        )

    def stop_session_pipeline(self):
        """Stops the background listeners/heartbeat without closing the app."""
        recorder.stop_monitoring()
        self.recording_active = False

        self.status_label.configure(text="Status: ⏸️ Paused", text_color="gray")
        self.session_dropdown.configure(state="normal")
        self.refresh_btn.configure(state="normal")
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")

        self.append_to_chat("Recording stopped. You can still chat about what's already been captured.")

    def trigger_quick_action(self, prompt_text, capture_first=False):
        if not self.selected_session_dir:
            return
        if capture_first:
            recorder.process_and_commit_step("manual_capture", "Quick screen check", force=True)
        self.entry_box.delete(0, "end")
        self.entry_box.insert(0, prompt_text)
        self.send_message()

    def send_message(self):
        """Fetches current context layout and dispatches query to background worker."""
        prompt = self.entry_box.get().strip()
        if not prompt:
            return

        self.entry_box.delete(0, "end")
        self.append_to_chat(prompt, tag_sender="User")
        self.append_to_chat("\n🤖 AI Assistant: ", tag_sender="System")

        self._set_input_enabled(False)
        history_snapshot = list(self.chat_history)
        threading.Thread(
            target=self.async_ai_stream, args=(prompt, history_snapshot), daemon=True
        ).start()

    def async_ai_stream(self, prompt, history_snapshot):
        """Queries local Ollama using an asynchronous processing thread."""
        try:
            reply_chunks = []
            first_token = True
            for content in self.brain.stream_query(
                self.selected_session_dir, user_prompt=prompt, history=history_snapshot
            ):
                if first_token:
                    first_token = False
                    steps_snapshot = list(self.brain._last_selected_steps)
                    self.after(0, lambda s=steps_snapshot: self._update_context_bar(s))
                reply_chunks.append(content)
                self.after(0, lambda token=content: self.append_to_chat(token, tag_sender="AI"))

            full_reply = "".join(reply_chunks)
            if not full_reply.strip():
                self.after(
                    0,
                    lambda: self.append_to_chat(
                        "❌ Got an empty response from Ollama — the model may have just unloaded/reloaded. "
                        "Run `ollama ps` to check, then try asking again.\n"
                    ),
                )
            else:
                self.chat_history.append({"role": "user", "content": prompt})
                self.chat_history.append({"role": "assistant", "content": full_reply})

        except Exception as e:
            self.after(0, lambda err=e: self.append_to_chat(f"\n❌ Error: {err}\n"))

        finally:
            self.after(0, lambda: self._set_input_enabled(True))
            self.after(0, lambda: self.entry_box.focus())

    def on_close(self):
        """Safe exit protocol."""
        print("Cleaning up system hooks...")
        try:
            recorder.stop_monitoring()
        except Exception:
            pass
        os._exit(0)


if __name__ == "__main__":
    app = AICopilotGUI()
    app.mainloop()
