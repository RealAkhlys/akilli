import os
import re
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

_NEW_SESSION_LABEL = "Create New Session"


class AICopilotGUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Must match settings.gui_window_title_marker so recorder pauses on focus.
        self.title("AI Steps Copilot")
        self.geometry("1040x680")

        self.brain = AIBrain()
        self.selected_session_dir = None
        self.recording_active = False
        self.sidebar_visible = True
        self.chat_history = []
        self._preview_windows = []

        recorder.set_tagger(self.brain.tag_image)

        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.build_sidebar()
        self.build_chat_area()

        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ==========================================
    # UI COMPONENT BUILDERS
    # ==========================================
    def build_sidebar(self):
        """Creates a clean left panel focused solely on sessions and recording."""
        self.sidebar = ctk.CTkFrame(self, corner_radius=0, width=265)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        self.logo_label = ctk.CTkLabel(
            self.sidebar, text="AI Steps", font=ctk.CTkFont(size=20, weight="bold")
        )
        self.logo_label.pack(padx=20, pady=(20, 14))

        session_header = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        session_header.pack(fill="x", padx=20, pady=(4, 2))
        ctk.CTkLabel(session_header, text="Session:", anchor="w").pack(side="left")
        self.refresh_btn = ctk.CTkButton(
            session_header, text="Refresh", width=64, height=24, command=self.refresh_sessions
        )
        self.refresh_btn.pack(side="right")

        recorder.enforce_storage_policies()
        self.sessions_list = recorder.get_all_sessions()
        session_names = [_NEW_SESSION_LABEL] + [s["display_name"] for s in self.sessions_list]

        self.session_dropdown = ctk.CTkOptionMenu(
            self.sidebar, values=session_names, command=self._on_session_select
        )
        self.session_dropdown.pack(fill="x", padx=20, pady=(4, 6))

        # Session Label / Delete row
        session_actions = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        session_actions.pack(fill="x", padx=20, pady=(0, 14))
        session_actions.grid_columnconfigure(0, weight=1)
        session_actions.grid_columnconfigure(1, weight=1)

        self.label_session_btn = ctk.CTkButton(
            session_actions,
            text="Label",
            height=26,
            fg_color="#2b2d30",
            hover_color="#3b3e42",
            state="disabled",
            command=self.open_label_session_dialog,
        )
        self.label_session_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.delete_session_btn = ctk.CTkButton(
            session_actions,
            text="Delete",
            height=26,
            fg_color="#5c1f1f",
            hover_color="#7a2929",
            state="disabled",
            command=self.confirm_delete_session,
        )
        self.delete_session_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0))

        self.start_btn = ctk.CTkButton(
            self.sidebar, text="Launch Recorder", command=self.start_session_pipeline
        )
        self.start_btn.pack(fill="x", padx=20, pady=(4, 6))

        self.stop_btn = ctk.CTkButton(
            self.sidebar,
            text="Stop Recording",
            command=self.stop_session_pipeline,
            fg_color="#7a1f1f",
            hover_color="#5c1717",
            state="disabled",
        )
        self.stop_btn.pack(fill="x", padx=20, pady=(0, 16))

        self.settings_btn = ctk.CTkButton(
            self.sidebar,
            text="Settings...",
            fg_color="#2b2d30",
            hover_color="#3b3e42",
            command=self.open_settings_dialog,
        )
        self.settings_btn.pack(fill="x", padx=20, pady=(4, 12))

        self.status_label = ctk.CTkLabel(
            self.sidebar, text="Status: Idle", text_color="gray", font=ctk.CTkFont(size=12)
        )
        self.status_label.pack(side="bottom", pady=(0, 6))

        self.focus_note_label = ctk.CTkLabel(
            self.sidebar,
            text="Recording auto-pauses\nwhile this window is focused",
            text_color="gray",
            font=ctk.CTkFont(size=10),
            justify="center",
        )
        self.focus_note_label.pack(side="bottom", pady=(0, 14))

    def build_chat_area(self):
        """Creates the right panel with top bar, chat stream, previews, and quick actions."""
        self.chat_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.chat_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=(12, 20))
        self.chat_frame.grid_rowconfigure(1, weight=1)
        self.chat_frame.grid_columnconfigure(0, weight=1)

        # Top toolbar (collapse sidebar + quick Settings access + active backend pill)
        self.top_bar = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
        self.top_bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        self.toggle_sidebar_btn = ctk.CTkButton(
            self.top_bar,
            text="Hide Sidebar",
            width=105,
            height=26,
            fg_color="#2b2d30",
            hover_color="#3b3e42",
            command=self.toggle_sidebar,
        )
        self.toggle_sidebar_btn.pack(side="left")

        self.top_settings_btn = ctk.CTkButton(
            self.top_bar,
            text="Settings",
            width=80,
            height=26,
            fg_color="#2b2d30",
            hover_color="#3b3e42",
            command=self.open_settings_dialog,
        )
        self.top_settings_btn.pack(side="right")

        self.backend_badge = ctk.CTkLabel(
            self.top_bar, text="", text_color="gray", font=ctk.CTkFont(size=11)
        )
        self.backend_badge.pack(side="right", padx=(0, 12))
        self._refresh_backend_badge()

        self.chat_display = ctk.CTkTextbox(
            self.chat_frame, state="disabled", font=ctk.CTkFont(family="Segoe UI", size=14), wrap="word"
        )
        self.chat_display.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(0, 8))
        self._configure_chat_tags()

        # Attached screenshots indicator bar
        self.context_bar = ctk.CTkFrame(self.chat_frame, fg_color="transparent", height=30)
        self.context_bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 6))

        # Quick action chips
        self.quick_bar = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
        self.quick_bar.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 8))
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

        self.entry_box = ctk.CTkTextbox(
            self.chat_frame,
            height=64,
            font=ctk.CTkFont(family="Segoe UI", size=13),
            wrap="word",
            state="disabled",
        )
        self.entry_box.grid(row=4, column=0, sticky="ew", padx=(0, 10))
        self.entry_box.bind("<Return>", self._on_entry_return)
        self.entry_box.bind("<Shift-Return>", lambda _e: None)

        self.send_btn = ctk.CTkButton(
            self.chat_frame, text="Ask AI", width=100, height=64, command=self.send_message, state="disabled"
        )
        self.send_btn.grid(row=4, column=1, sticky="se")

    # ==========================================
    # SIDEBAR, SESSION & SETTINGS MANAGEMENT
    # ==========================================
    def toggle_sidebar(self):
        if self.sidebar_visible:
            self.sidebar.grid_remove()
            self.toggle_sidebar_btn.configure(text="Show Sidebar")
            self.sidebar_visible = False
        else:
            self.sidebar.grid(row=0, column=0, sticky="nsew")
            self.toggle_sidebar_btn.configure(text="Hide Sidebar")
            self.sidebar_visible = True

    def _refresh_backend_badge(self):
        if settings.backend == "api":
            self.backend_badge.configure(text=f"API: {settings.api_model}")
        else:
            vram_tag = "Low VRAM" if settings.low_vram_mode else "Full"
            self.backend_badge.configure(text=f"Ollama: {settings.chat_model} ({vram_tag})")

    def _get_selected_session_dict(self):
        selection = self.session_dropdown.get()
        if selection == _NEW_SESSION_LABEL:
            return None
        return next((s for s in self.sessions_list if s["display_name"] == selection), None)

    def _on_session_select(self, _choice=None):
        can_manage = (not self.recording_active) and (self._get_selected_session_dict() is not None)
        state = "normal" if can_manage else "disabled"
        self.label_session_btn.configure(state=state)
        self.delete_session_btn.configure(state=state)

    def refresh_sessions(self, select_display_name=None):
        self.sessions_list = recorder.get_all_sessions()
        session_names = [_NEW_SESSION_LABEL] + [s["display_name"] for s in self.sessions_list]
        self.session_dropdown.configure(values=session_names)
        if select_display_name and select_display_name in session_names:
            self.session_dropdown.set(select_display_name)
        elif self.session_dropdown.get() not in session_names:
            self.session_dropdown.set(_NEW_SESSION_LABEL)
        self._on_session_select()

    def open_label_session_dialog(self):
        matched = self._get_selected_session_dict()
        if not matched:
            return

        win = ctk.CTkToplevel(self)
        win.title(f"{settings.gui_window_title_marker} - Label Session")
        win.geometry("380x160")
        win.grab_set()

        ctk.CTkLabel(win, text=f"Label for {matched['name']}:", anchor="w").pack(
            fill="x", padx=20, pady=(16, 4)
        )
        entry = ctk.CTkEntry(win, placeholder_text="e.g. Rust Study, Bug Hunt...")
        if matched.get("label"):
            entry.insert(0, matched["label"])
        entry.pack(fill="x", padx=20, pady=(0, 14))
        entry.focus()

        def save_label():
            new_label = recorder.rename_session(matched["path"], entry.get())
            display = f"{new_label} ({matched['name']})" if new_label else matched["name"]
            self.refresh_sessions(select_display_name=display)
            win.destroy()

        entry.bind("<Return>", lambda _e: save_label())
        ctk.CTkButton(win, text="Save Label", command=save_label).pack(padx=20)

    def confirm_delete_session(self):
        matched = self._get_selected_session_dict()
        if not matched:
            return

        win = ctk.CTkToplevel(self)
        win.title(f"{settings.gui_window_title_marker} - Delete Session")
        win.geometry("380x150")
        win.grab_set()

        ctk.CTkLabel(
            win,
            text=f"Delete '{matched['display_name']}'?\nThis removes all its screenshots and logs.",
            justify="center",
        ).pack(padx=20, pady=(18, 14))

        btn_row = ctk.CTkFrame(win, fg_color="transparent")
        btn_row.pack(pady=(0, 12))

        def do_delete():
            was_current = (
                self.selected_session_dir
                and os.path.abspath(self.selected_session_dir) == os.path.abspath(matched["path"])
            )
            recorder.delete_session(matched["path"])
            if was_current:
                self.selected_session_dir = None
                self.chat_history = []
                self._update_context_bar([])
                self._set_input_enabled(False)
            self.refresh_sessions(select_display_name=_NEW_SESSION_LABEL)
            self.append_to_chat(f"Deleted session '{matched['display_name']}'.")
            win.destroy()

        ctk.CTkButton(btn_row, text="Cancel", width=100, fg_color="#2b2d30", command=win.destroy).pack(
            side="left", padx=8
        )
        ctk.CTkButton(
            btn_row, text="Delete", width=100, fg_color="#7a1f1f", hover_color="#5c1717", command=do_delete
        ).pack(side="left", padx=8)

    def open_settings_dialog(self):
        """Dedicated Settings modal showing only relevant fields for the active backend."""
        win = ctk.CTkToplevel(self)
        win.title(f"{settings.gui_window_title_marker} - Settings")
        win.geometry("460x470")
        win.grab_set()

        ctk.CTkLabel(win, text="AI Backend:", anchor="w", font=ctk.CTkFont(weight="bold")).pack(
            fill="x", padx=20, pady=(16, 4)
        )
        backend_var = ctk.StringVar(value=_BACKEND_MODES_TO_LABELS.get(settings.backend, "Ollama (Local)"))

        # Container whose children swap dynamically based on selected backend
        backend_frame = ctk.CTkFrame(win, fg_color="transparent")

        # --- Ollama widgets ---
        ollama_frame = ctk.CTkFrame(backend_frame, fg_color="transparent")
        ctk.CTkLabel(ollama_frame, text="Ollama Model:", anchor="w").pack(fill="x", pady=(4, 2))
        models = list(settings.available_chat_models)
        if settings.chat_model not in models:
            models.insert(0, settings.chat_model)
        model_menu = ctk.CTkOptionMenu(ollama_frame, values=models)
        model_menu.set(settings.chat_model)
        model_menu.pack(fill="x", pady=(0, 10))

        low_vram_switch = ctk.CTkSwitch(ollama_frame, text="Low VRAM Mode (8B: 4096 ctx, 1 image)")
        if settings.low_vram_mode:
            low_vram_switch.select()
        low_vram_switch.pack(fill="x", pady=(2, 6))

        # --- API widgets ---
        api_frame = ctk.CTkFrame(backend_frame, fg_color="transparent")
        ctk.CTkLabel(api_frame, text="Base URL (OpenAI-Compatible):", anchor="w").pack(fill="x", pady=(4, 2))
        url_entry = ctk.CTkEntry(api_frame)
        url_entry.insert(0, settings.api_base_url)
        url_entry.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(api_frame, text="API Model Name:", anchor="w").pack(fill="x", pady=(2, 2))
        api_model_entry = ctk.CTkEntry(api_frame)
        api_model_entry.insert(0, settings.api_model)
        api_model_entry.pack(fill="x", pady=(0, 8))

        ctk.CTkLabel(api_frame, text="API Key (or use env var):", anchor="w").pack(fill="x", pady=(2, 2))
        key_entry = ctk.CTkEntry(api_frame, show="*")
        key_entry.insert(0, settings.api_key)
        key_entry.pack(fill="x", pady=(0, 6))

        def refresh_backend_fields(choice):
            ollama_frame.pack_forget()
            api_frame.pack_forget()
            if _BACKEND_LABELS.get(choice, "ollama") == "api":
                api_frame.pack(fill="x")
            else:
                ollama_frame.pack(fill="x")

        backend_menu = ctk.CTkOptionMenu(
            win, values=list(_BACKEND_LABELS.keys()), variable=backend_var, command=refresh_backend_fields
        )
        backend_menu.pack(fill="x", padx=20, pady=(0, 10))
        backend_frame.pack(fill="x", padx=20, pady=(0, 10))
        refresh_backend_fields(backend_var.get())

        # --- Indexing & Privacy ---
        ctk.CTkLabel(win, text="Indexing & Privacy:", anchor="w", font=ctk.CTkFont(weight="bold")).pack(
            fill="x", padx=20, pady=(6, 4)
        )
        tagger_menu = ctk.CTkOptionMenu(win, values=list(_TAGGER_LABELS.keys()))
        tagger_menu.set(_TAGGER_MODES_TO_LABELS.get(settings.tagger_mode, "OCR (0 VRAM)"))
        tagger_menu.pack(fill="x", padx=20, pady=(2, 10))

        keystroke_switch = ctk.CTkSwitch(win, text="Capture Keystrokes")
        if settings.capture_keystrokes:
            keystroke_switch.select()
        keystroke_switch.pack(fill="x", padx=20, pady=(2, 6))

        monitor_switch = ctk.CTkSwitch(win, text="Active Monitor Only")
        if settings.active_monitor_only:
            monitor_switch.select()
        monitor_switch.pack(fill="x", padx=20, pady=(2, 16))

        def save_and_close():
            settings.backend = _BACKEND_LABELS.get(backend_var.get(), "ollama")
            settings.chat_model = model_menu.get()
            self.brain.chat_model = settings.chat_model
            settings.low_vram_mode = bool(low_vram_switch.get())
            settings.api_base_url = url_entry.get().strip() or settings.api_base_url
            settings.api_model = api_model_entry.get().strip() or settings.api_model
            settings.api_key = key_entry.get().strip()
            settings.tagger_mode = _TAGGER_LABELS.get(tagger_menu.get(), "ocr")
            settings.capture_keystrokes = bool(keystroke_switch.get())
            settings.active_monitor_only = bool(monitor_switch.get())
            save_config(settings)
            self._refresh_backend_badge()
            target = settings.api_model if settings.backend == "api" else settings.chat_model
            self.append_to_chat(f"Saved settings (Backend: {settings.backend}, Model: {target}).")
            win.destroy()

        ctk.CTkButton(win, text="Save Settings", command=save_and_close).pack(padx=20, pady=(0, 14))

    # ==========================================
    # CHAT & MARKDOWN RENDERING HELPERS
    # ==========================================
    def _configure_chat_tags(self):
        tb = self.chat_display._textbox
        tb.tag_config("user_header", font=("Segoe UI", 14, "bold"), foreground="#7cc4ff")
        tb.tag_config("ai_header", font=("Segoe UI", 14, "bold"), foreground="#8be9fd")
        tb.tag_config("system_note", font=("Segoe UI", 12, "italic"), foreground="#9aa0a6")
        tb.tag_config("bold", font=("Segoe UI", 14, "bold"))
        tb.tag_config("heading", font=("Segoe UI", 15, "bold"), foreground="#7cc4ff")
        tb.tag_config("code_inline", font=("Consolas", 13), background="#2b2d30", foreground="#e6edf3")
        tb.tag_config("code_block", font=("Consolas", 13), background="#1b1d20", foreground="#d4d4d4")

    def _insert_inline_markdown(self, tb, text, base_tag=None):
        """Parses **bold** and `inline code` in a single line and inserts with tags."""
        pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`)")
        pos = 0
        for m in pattern.finditer(text):
            if m.start() > pos:
                tb.insert("end", text[pos:m.start()], (base_tag,) if base_tag else ())
            token = m.group(0)
            if token.startswith("**") and token.endswith("**"):
                tags = ("bold",) if not base_tag else (base_tag, "bold")
                tb.insert("end", token[2:-2], tags)
            elif token.startswith("`") and token.endswith("`"):
                tb.insert("end", token[1:-1], ("code_inline",))
            pos = m.end()
        if pos < len(text):
            tb.insert("end", text[pos:], (base_tag,) if base_tag else ())

    def _insert_markdown(self, tb, text):
        """Renders headings, bullet lists, code fences, bold, and inline code cleanly."""
        in_code_block = False
        lines = text.splitlines(keepends=True)
        for line in lines:
            stripped = line.lstrip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                continue
            if in_code_block:
                tb.insert("end", line, ("code_block",))
                continue

            heading_match = re.match(r"^(#{1,4})\s+(.*)$", line.rstrip("\r\n"))
            if heading_match:
                self._insert_inline_markdown(tb, heading_match.group(2) + "\n", base_tag="heading")
                continue

            bullet_match = re.match(r"^(\s*)[-*]\s+(.*)$", line.rstrip("\r\n"))
            if bullet_match:
                indent = bullet_match.group(1)
                tb.insert("end", f"{indent}• ")
                self._insert_inline_markdown(tb, bullet_match.group(2) + "\n")
                continue

            self._insert_inline_markdown(tb, line)

    def append_to_chat(self, text, tag_sender="System"):
        """Safely updates the text container widget."""
        self.chat_display.configure(state="normal")
        tb = self.chat_display._textbox
        if tag_sender == "User":
            tb.insert("end", "\nYou: ", ("user_header",))
            tb.insert("end", f"{text}\n")
        elif tag_sender == "AI_Header":
            tb.insert("end", "\nAI Assistant:\n", ("ai_header",))
            self._ai_reply_start = tb.index("end-1c")
        elif tag_sender == "AI":
            tb.insert("end", text)
        else:
            tb.insert("end", f"\n[System] {text}\n", ("system_note",))
        self.chat_display.configure(state="disabled")
        self.chat_display.see("end")

    def _finalize_ai_markdown(self, full_reply):
        """Replaces streamed raw markdown with formatted text once streaming finishes."""
        if not hasattr(self, "_ai_reply_start"):
            return
        self.chat_display.configure(state="normal")
        tb = self.chat_display._textbox
        tb.delete(self._ai_reply_start, "end-1c")
        self._insert_markdown(tb, full_reply.rstrip() + "\n")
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
        win.title(f"{settings.gui_window_title_marker} - Step {step_id} Screenshot")
        win.geometry("820x500")
        with Image.open(image_path) as img:
            copy = img.copy()
        ctk_img = ctk.CTkImage(
            light_image=copy, dark_image=copy, size=(780, int(780 * copy.height / copy.width))
        )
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

        if selection == _NEW_SESSION_LABEL:
            session_dir = recorder.init_new_session()
            new_name = os.path.basename(session_dir)
            self.refresh_sessions(select_display_name=new_name)
        else:
            matched = self._get_selected_session_dict()
            if not matched or not os.path.exists(matched["path"]):
                self.append_to_chat(
                    f"Session '{selection}' no longer exists on disk. Please create a new session."
                )
                return
            session_dir = recorder.resume_session(matched["path"])

        self.selected_session_dir = session_dir
        self.chat_history = []
        self._update_context_bar([])

        recorder.start_monitoring()
        self.recording_active = True

        self.status_label.configure(text="Status: Recording Active", text_color="#e06c75")
        self.session_dropdown.configure(state="disabled")
        self.refresh_btn.configure(state="disabled")
        self.label_session_btn.configure(state="disabled")
        self.delete_session_btn.configure(state="disabled")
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

        self.status_label.configure(text="Status: Paused", text_color="gray")
        self.session_dropdown.configure(state="normal")
        self.refresh_btn.configure(state="normal")
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self._on_session_select()

        self.append_to_chat("Recording stopped. You can still chat about what's already been captured.")

    def _on_entry_return(self, event):
        """Sends on Enter; allows Shift+Enter to insert a newline."""
        if event.state & 0x0001:  # Shift held
            return None
        self.send_message()
        return "break"

    def trigger_quick_action(self, prompt_text, capture_first=False):
        if not self.selected_session_dir:
            return
        if capture_first:
            recorder.process_and_commit_step("manual_capture", "Quick screen check", force=True)
        self.entry_box.delete("1.0", "end")
        self.entry_box.insert("1.0", prompt_text)
        self.send_message()

    def send_message(self):
        """Fetches current context layout and dispatches query to background worker."""
        prompt = self.entry_box.get("1.0", "end-1c").strip()
        if not prompt:
            return

        self.entry_box.delete("1.0", "end")
        self.append_to_chat(prompt, tag_sender="User")
        self.append_to_chat("", tag_sender="AI_Header")

        self._set_input_enabled(False)
        history_snapshot = list(self.chat_history)
        threading.Thread(
            target=self.async_ai_stream, args=(prompt, history_snapshot), daemon=True
        ).start()

    def async_ai_stream(self, prompt, history_snapshot):
        """Queries the active AI backend using an asynchronous processing thread."""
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
                        "Got an empty response from Ollama — the model may have just unloaded/reloaded. "
                        "Run `ollama ps` to check, then try asking again."
                    ),
                )
            else:
                self.after(0, lambda r=full_reply: self._finalize_ai_markdown(r))
                self.chat_history.append({"role": "user", "content": prompt})
                self.chat_history.append({"role": "assistant", "content": full_reply})

        except Exception as e:
            self.after(0, lambda err=e: self.append_to_chat(f"Error: {err}"))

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
