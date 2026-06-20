import os
import json
from ollama import Client

class AIBrain:
    def __init__(self, model_name="qwen3-vl:8b"):
        """Initializes connection to your local Ollama instance."""
        self.client = Client()
        self.model_name = model_name

    def prepare_context(self, session_dir, max_images=3):
        """
        Reads the activity log, formats the full text timeline, 
        and extracts only the paths of the most recent images.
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

        # 1. Build a lightweight text timeline of everything the user did
        timeline_strings = []
        for step in steps:
            action_desc = f"- Step {step['step_id']} [{step['trigger']}]: {step['action'] or 'No action details'}"
            if step.get('captured_text_input'):
                # Strip out newlines for clean timeline printing
                clean_text = step['captured_text_input'].replace('\n', ' ')
                action_desc += f" | Typed: \"{clean_text}\""
            timeline_strings.append(action_desc)
            
        full_text_timeline = "\n".join(timeline_strings)

        # 2. Extract ONLY the most recent 'N' screenshots to save VRAM
        recent_steps_with_images = [s for s in steps if s.get("image_path")]
        target_steps = recent_steps_with_images[-max_images:]
        
        image_paths = []
        for step in target_steps:
            # Reconstruct the absolute path to the screenshot image file
            abs_img_path = os.path.join(session_dir, step["image_path"].replace("images/", "images"))
            if os.path.exists(abs_img_path):
                image_paths.append(abs_img_path)

        return full_text_timeline, image_paths

    def query_with_context(self, session_dir, user_prompt):
        """Bundles the trimmed session context with the user's prompt and asks Ollama."""
        print("\n🧠 Brain: Extracting session timeline and fresh visuals...")
        timeline, recent_images = self.prepare_context(session_dir)

        # Structure the system instructions and timeline for the model
        system_instructions = (
            "You are an advanced local OS context assistant. Below is the text history timeline "
            "of what the user has done on their computer during this session. You will also be provided "
            "images of their most recent screen states. Use both to answer their question accurately.\n\n"
            f"=== USER ACTIVITY TIMELINE ===\n{timeline}\n=============================="
        )

        print(f"📡 Sending request to local Ollama ({self.model_name})...")
        
        try:
            # We construct a multimodal message bundle
            response = self.client.chat(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": system_instructions
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                        "images": recent_images  # Ollama takes absolute file paths directly here!
                    }
                ],
                options={"temperature": 0.3} # Keep the AI grounded and precise
            )
            return response['message']['content']
            
        except Exception as e:
            return f"❌ Ollama Error: Make sure your Ollama app is running! Details: {e}"

# ==========================================
# QUICK STANDALONE TEST
# ==========================================
if __name__ == "__main__":
    # Test execution assuming you have a generated session folder nearby
    # Replace this string with a real folder name from your directory to test it out!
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