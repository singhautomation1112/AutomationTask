import sounddevice as sd
import soundfile as sf
import whisper
import numpy as np
import re
import os
import json
import requests
import subprocess
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class VoiceCommandAgent:
    def __init__(self, model_name="medium", language="en", duration=8, sample_rate=44100):
        self.model = whisper.load_model(model_name)
        self.language = language
        self.duration = duration
        self.sample_rate = sample_rate
        self.audio_file = "command.wav"

    def normalize_text(self, text):
        return re.sub(r"[^\w\s]", "", text.lower())

    def record_audio(self):
        print("🎙️ Starting recording...")
        try:
            audio = sd.rec(int(self.duration * self.sample_rate), samplerate=self.sample_rate, channels=1, dtype='float32')
            sd.wait()
            sf.write(self.audio_file, audio, self.sample_rate)
            print(f"✅ Recording complete. Saved to {self.audio_file}")
            print("🔍 Max amplitude:", np.max(audio))
        except Exception as e:
            print(f"❌ Recording failed: {e}")

    def transcribe_audio(self):
        print("📝 Transcribing...")
        try:
            result = self.model.transcribe(self.audio_file, language=self.language)
            text = result.get("text", "").strip()
            print(f"🧠 Transcribed: {text}")
            return text
        except Exception as e:
            print(f"❌ Transcription failed: {e}")
            return ""

    def local_model(self, prompt):
        try:
            process = subprocess.Popen(
                ["ollama", "run", "llama3"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            stdout, stderr = process.communicate(input=prompt)
            if stderr:
                print(f"⚠️ Ollama error: {stderr}")
            return stdout.strip()
        except Exception as e:
            print(f"❌ Failed to call local model: {e}")
            return ""

    def parse_intent_with_ai(self, text):
        prompt = f"""You are a GitHub assistant. Extract the user's intent and repository name from this command:
"{text}"
Respond in JSON format like this:
{{ "intent": "create_repo", "repo_name": "SalesTracker" }}
If intent is unclear, respond with:
{{ "intent": "unknown" }}"""

        response = self.local_model(prompt)
        print(f"🧠 Raw model response:\n{response}\n")

        try:
            match = re.search(r'\{.*?\}', response, re.DOTALL)
            if match:
                parsed = json.loads(match.group())
                return parsed
            else:
                print("⚠️ No JSON block found in model response.")
                return {"intent": "unknown"}
        except Exception as e:
            print(f"⚠️ JSON parsing error: {e}")
            return {"intent": "unknown"}

    def create_repository(self, repo_name):
        print(f"🔐 Creating GitHub repository '{repo_name}' via API...")

        username = os.getenv("GITHUB_USERNAME")
        token = os.getenv("GITHUB_TOKEN")

        if not username or not token:
            print("⚠️ Missing GitHub credentials or token.")
            return

        url = "https://api.github.com/user/repos"
        headers = {
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github+json"
        }
        data = {
            "name": repo_name,
            "description": "Created via voice agent",
            "private": False
        }

        response = requests.post(url, headers=headers, json=data)

        if response.status_code == 201:
            print(f"✅ Repository '{repo_name}' created successfully.")
        elif response.status_code == 422 and "name already exists" in str(response.json()):
            print(f"⚠️ Repository '{repo_name}' already exists.")
        else:
            print(f"❌ Failed to create repository: {response.status_code}")
            print(response.json())

    def execute_intent(self, text):
        parsed = self.parse_intent_with_ai(text)

        if parsed["intent"] == "create_repo":
            repo_name = parsed["repo_name"]
            self.create_repository(repo_name)
        else:
            print("🤷 No matching intent found.")

    def run(self):
        self.record_audio()
        text = self.transcribe_audio()
        self.execute_intent(text)

if __name__ == "__main__":
    agent = VoiceCommandAgent()
    agent.run()