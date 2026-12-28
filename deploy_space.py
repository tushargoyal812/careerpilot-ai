"""Create a new private Hugging Face Space using the logged-in account."""
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub import HfApi, get_token

root = Path(__file__).resolve().parent
load_dotenv(root / ".env")
if not get_token():
    raise SystemExit("Sign in with backend/.venv/bin/hf auth login first.")
key = os.getenv("GEMINI_API_KEY", "").strip()
if not key:
    raise SystemExit("Set GEMINI_API_KEY in the project .env first.")

files = [
    "Dockerfile", ".dockerignore", "README.md",
    "backend/main.py", "backend/compact_encoder.py", "backend/requirements.txt",
    "frontend/package.json", "frontend/package-lock.json", "frontend/index.html",
    "frontend/tsconfig.json", "frontend/src/main.tsx", "frontend/src/style.css",
]
for name in files:
    if not (root / name).is_file() or (root / name).is_symlink():
        raise SystemExit(f"Missing or unexpected deployment file: {name}")

api = HfApi(endpoint="https://huggingface.co")
repo = api.whoami()["name"] + "/careerpilot-ai"
try:
    url = api.create_repo(
        repo, repo_type="space", private=True, space_sdk="docker",
        space_secrets=[{"key": "GEMINI_API_KEY", "value": key}],
        space_variables=[{"key": "GEMINI_MODEL", "value": os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"}],
    )
except HfHubHTTPError as exc:
    if exc.response is not None and exc.response.status_code == 402:
        raise SystemExit("Hugging Face requires PRO for Docker Spaces on this account. No Space was created. Static Spaces cannot run FastAPI.") from None
    raise
print("Private Space created at", url)
api.upload_folder(repo_id=repo, repo_type="space", folder_path=root, allow_patterns=files)
print("Uploaded. Check build status at", url)
