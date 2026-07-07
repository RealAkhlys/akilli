import os
import threading
import datetime
import customtkinter as ctk
import recorder  # Your Phase 1 & 2 recorder script
from agent import AIBrain

# Set initial window styling
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class AICopilotGUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("AI Steps Copilot")
        self.geometry("900x600")

        # Initialize backend modules
        self.brain = AIBrain(model_name="qwen3-vl:8b")
        self.selected_session_dir = None
        self.recording_active = False

        # Wire the recorder's background captioner to our model — this is what
        # lets each screenshot get a caption without recorder.py needing to
        # import agent.py (avoids a circular import).
        recorder.set_captioner(self.brain.caption_image)

        # Configure Grid Layout
        self.grid_columnconfigure(0, weight=1, minsize=250)  # Sidebar
        self.grid_columnconfigure(1, weight=3)               # Chat Area
        self.grid_rowconfigure(0, weight=1)

        self.build_sidebar()
        self.build_chat_area()

        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ==========================================
    # UI COMPONENT BUILDERS
    # ==========================================
    def build_sidebar(self):
        """Creates the left panel for managing and launching recording sessions."""
        self.sidebar = ctk.CTkFrame(self, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)

        self.logo_label = ctk.CTkLabel(self.sidebar, text="🤖 AI Steps", font=ctk.CTkFont(size=20, weight="bold"))
        self.logo_label.pack(padx=20, pady=20)

        self.session_label = ctk.CTkLabel(self.sidebar, text="Select or Resume Session:", anchor="w")
        self.session_label.pack(fill="x", padx=20, pady=(10, 5))

        recorder.enforce_storage_policies()
        self.sessions_list = recorder.get_all_sessions()
        session_names = ["✨ Create New Session"] + [s["name"] for s in self.sessions_list]

        self.session_dropdown = ctk.CTkOptionMenu(self.sidebar, values=session_names)
        self.session_dropdown.pack(fill="x", padx=20, pady=10)

        self.start_btn = ctk.CTkButton(self.sidebar, text="Launch Recorder", command=self.start_session_pipeline)
        self.start_btn.pack(fill="x", padx=20, pady=(20, 5))

        self.stop_btn = ctk.CTkButton(
            self.sidebar, text="Stop Recording", command=self.stop_session_pipeline,
            fg_color="#7a1f1f", hover_color="#5c1717", state="disabled"
        )
        self.stop_btn.pack(fill="x", padx=20, pady=(5, 20))

        self.status_label = ctk.CTkLabel(self.sidebar, text="Status: Idle", text_color="gray", font=ctk.CTkFont(size=12))
        self.status_label.pack(side="bottom", pady=20)

    def build_chat_area(self):
        """Creates the right panel featuring the main AI interactive stream."""
        self.chat_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.chat_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        self.chat_frame.grid_rowconfigure(0, weight=1)
        self.chat_frame.grid_columnconfigure(0, weight=1)

        self.chat_display = ctk.CTkTextbox(self.chat_frame, state="disabled", font=ctk.CTkFont(size=14))
        self.chat_display.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=0, pady=(0, 15))

        self.entry_box = ctk.CTkEntry(self.chat_frame, placeholder_text="Ask your local model something...", state="disabled")
        self.entry_box.grid(row=1, column=0, sticky="ew", padx=(0, 10))
        self.entry_box.bind("<Return>", lambda event: self.send_message())

        self.send_btn = ctk.CTkButton(self.chat_frame, text="Ask AI", width=100, command=self.send_message, state="disabled")
        self.send_btn.grid(row=1, column=1, sticky="e")

    # ==========================================
    # WORKFLOW LOGIC ENGAGEMENT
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

    def start_session_pipeline(self):
        """Configures paths based on user choices and triggers OS trackers."""
        selection = self.session_dropdown.get()

        if selection == "✨ Create New Session":
            session_dir = recorder.init_new_session()
        else:
            matched = next(s for s in self.sessions_list if s["name"] == selection)
            session_dir = recorder.resume_session(matched["path"])

        self.selected_session_dir = session_dir

        # Start monitoring (heartbeat thread + mouse/keyboard listeners)
        recorder.start_monitoring()
        self.recording_active = True

        # Update App UI State
        self.status_label.configure(text="Status:🔴 Recording Active", text_color="red")
        self.session_dropdown.configure(state="disabled")
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.entry_box.configure(state="normal")
        self.send_btn.configure(state="normal")

        self.append_to_chat(f"Session setup complete. Monitoring started at Step {recorder.step_counter}.")

    def stop_session_pipeline(self):
        """Stops the background listeners/heartbeat without closing the app."""
        recorder.stop_monitoring()
        self.recording_active = False

        self.status_label.configure(text="Status: ⏸️ Paused", text_color="gray")
        self.session_dropdown.configure(state="normal")
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")

        self.append_to_chat("Recording stopped. You can still chat about what's already been captured.")

    def send_message(self):
        """Fetches current context layout and dispatches query to background worker."""
        prompt = self.entry_box.get().strip()
        if not prompt:
            return

        self.entry_box.delete(0, "end")
        self.append_to_chat(prompt, tag_sender="User")
        self.append_to_chat("\n🤖 AI Assistant: ", tag_sender="System")

        self.entry_box.configure(state="disabled")
        self.send_btn.configure(state="disabled")

        threading.Thread(target=self.async_ai_stream, args=(prompt,), daemon=True).start()

    def async_ai_stream(self, prompt):
        """Queries local Ollama using an asynchronous processing thread."""
        try:
            # Pass the prompt through so image selection is relevance-based,
            # not just "the last 3 screenshots regardless of the question."
            timeline, relevant_images = self.brain.prepare_context(self.selected_session_dir, user_prompt=prompt)
            system_instructions = (
                "You are an advanced local OS context assistant. Below is the text history timeline "
                "of what the user has done, including short screen descriptions captured at the time. "
                "Use it and the attached images (the ones most relevant to the question) to answer accurately.\n\n"
                f"=== USER ACTIVITY TIMELINE ===\n{timeline}\n=============================="
            )

            response_stream = self.brain.client.chat(
                model=self.brain.model_name,
                messages=[
                    {"role": "system", "content": system_instructions},
                    {"role": "user", "content": prompt, "images": relevant_images}
                ],
                options={"temperature": 0.3},
                stream=True
            )

            for chunk in response_stream:
                content = chunk.get('message', {}).get('content', '')
                self.after(0, lambda token=content: self.append_to_chat(token, tag_sender="AI"))

        except Exception as e:
            self.after(0, lambda err=e: self.append_to_chat(f"\n❌ Error: {err}\n"))

        finally:
            self.after(0, lambda: self.entry_box.configure(state="normal"))
            self.after(0, lambda: self.send_btn.configure(state="normal"))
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