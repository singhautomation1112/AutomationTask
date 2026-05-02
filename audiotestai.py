import sounddevice as sd
import soundfile as sf
import whisper
import numpy as np
import re
import os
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

        # Force correct microphone device (replace with your mic index from sd.query_devices())
        print(sd.query_devices())  # shows all devices
        sd.default.device = 1      # <-- set this to your mic input index

    def record_audio(self):
        print("🎙️ Starting recording...")
        try:
            audio = sd.rec(int(self.duration * self.sample_rate),
                           samplerate=self.sample_rate,
                           channels=1,
                           dtype='float32')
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

    def parse_intent_with_ai(self, text):
        text = text.lower()
        words = text.split()
        repo_name = re.sub(r'\W+$', '', words[-1])  # strip punctuation

        # Flexible matching for repo creation
        if any(kw in text for kw in ["create", "make", "setup"]) and "repo" in text:
            return {"intent": "create_repo", "repo_name": repo_name}

        # Flexible matching for deployment
        elif any(kw in text for kw in ["deploy", "push", "add", "put"]) and "repo" in text:
            return {"intent": "deploy_code", "repo_name": repo_name}

        else:
            return {"intent": "unknown"}

    def create_repository(self, repo_name):
        print(f"🔐 Creating GitHub repository '{repo_name}' via API...")

        username = os.getenv("GITHUB_USERNAME")
        token = os.getenv("GITHUB_TOKEN")

        if not username or not token:
            print("⚠️ Missing GitHub credentials or token.")
            return False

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
            return True
        elif response.status_code == 422 and "name already exists" in str(response.json()):
            print(f"⚠️ Repository '{repo_name}' already exists.")
            return True
        else:
            print(f"❌ Failed to create repository: {response.status_code}")
            print(response.json())
            return False

    def deploy_sample_code(self, repo_name):
        print(f"🚀 Deploying sample code to '{repo_name}'...")

        username = os.getenv("GITHUB_USERNAME")
        token = os.getenv("GITHUB_TOKEN")

        if not username or not token:
            print("⚠️ Missing GitHub credentials or token.")
            return

        repo_url = f"https://{username}:{token}@github.com/{username}/{repo_name}.git"

        try:
            os.makedirs("sample_project", exist_ok=True)
            with open("sample_project/app.py", "w") as f:
                f.write('print("Hello from sample code!")\n')

            subprocess.run(["git", "init"], cwd="sample_project")
            subprocess.run(["git", "add", "."], cwd="sample_project")
            subprocess.run(["git", "commit", "-m", "Initial commit"], cwd="sample_project")
            subprocess.run(["git", "branch", "-M", "main"], cwd="sample_project")
            subprocess.run(["git", "remote", "add", "origin", repo_url], cwd="sample_project")
            subprocess.run(["git", "push", "-u", "origin", "main"], cwd="sample_project")

            print(f"✅ Sample code deployed to '{repo_name}'.")
            print(f"🔗 Repo URL: https://github.com/{username}/{repo_name}")
        except Exception as e:
            print(f"❌ Deployment failed: {e}")

    def execute_intent(self, text):
        parsed = self.parse_intent_with_ai(text)

        if parsed["intent"] == "create_repo":
            repo_name = parsed["repo_name"]
            self.create_repository(repo_name)
        elif parsed["intent"] == "deploy_code":
            repo_name = parsed["repo_name"]
            created = self.create_repository(repo_name)  # fallback
            if created:
                self.deploy_sample_code(repo_name)
        else:
            print("🤷 No matching intent found.")

    def run(self):
        self.record_audio()
        text = self.transcribe_audio()
        self.execute_intent(text)

if __name__ == "__main__":
    agent = VoiceCommandAgent()
    agent.run()
