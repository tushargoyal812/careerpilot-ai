---
title: CareerPilot AI
emoji: ✈️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---

# CareerPilot AI
Candidate-facing GenAI career assistant using React, TypeScript, FastAPI, Google Gemini, Sentence Transformers and LangGraph.

## Deploy to Render

1. Put the contents of the clean upload folder in a private GitHub repository. Check that `render.yaml`, `Dockerfile`, `backend/` and `frontend/` are at the repository root.
2. In the Render dashboard choose **New → Blueprint**, connect the repository and review the Free plan in the preview.
3. Set `GEMINI_API_KEY` to your Google AI Studio key and `APP_PASSWORD` to a new, strong, unique password. Enter only the values. Keep both out of Git.
4. Deploy and open the HTTPS service URL. Sign in as `careerpilot` with your app password. The public `/health` endpoint should return `{"status":"ok"}`.
5. Test with a sample resume and a job title. A free service sleeps after inactivity. Google API usage has separate quotas and billing.

Docker uses the quantized ONNX version of all-MiniLM-L6-v2 to reduce memory use. Its scores may differ slightly from local PyTorch results. The model is downloaded during the build. The server reads the port from Render.

## Run locally
Python 3.11 or 3.12 and Node 22 recommended.

1. In `backend`, run `python -m venv .venv` and activate it (`.venv\Scripts\Activate.ps1` on Windows PowerShell, `source .venv/bin/activate` on macOS/Linux).
2. Run `pip install -r requirements.txt`. Set `GEMINI_API_KEY` in the project root `.env` using `backend/.env.example` as a template.
3. Run `python -m uvicorn main:app --reload`.
4. In another terminal, enter `frontend`, run `npm install` then `npm run dev`. Open http://localhost:5173.

## Architecture
PDF extraction -> local embedding similarity -> LangGraph sequential analysis -> Google Gemini structured output -> React dashboard. Chat retrieves the four most similar overlapping resume chunks in memory and sends them to Google Gemini for grounded answers.

The score is cosine similarity (clamped to 0–100), not an ATS score or hiring probability. Long inputs are truncated by the embedding model. The first analysis downloads an embedding model. Google Gemini availability and quotas depend on your account. Use redacted or synthetic resumes; resume text is transmitted to Google Gemini. Local development has no login by default. The Render deployment uses a shared password. The app does not keep a resume database.

## API
- GET /health
- POST /resume (multipart PDF)
- POST /analyze (resume, job)
- POST /chat (resume, job, question)

## Verification
Open http://localhost:8000/docs. Upload a text PDF, analyze against a job description, check the score and skill gaps, then ask a resume-specific question. Verify unsupported PDFs and invalid API credentials return errors. Run `npm run build` to type-check and bundle the frontend.

## Private Docker deployment on Hugging Face Spaces (check plan eligibility)

If Hugging Face returns HTTP 402, the Docker deployment is unavailable on your plan. Static Spaces cannot run this Python backend.

From the project root, with the backend dependencies installed and GEMINI_API_KEY in .env, run:

```bash
backend/.venv/bin/hf auth login
backend/.venv/bin/python deploy_space.py
```

Use a Hugging Face write token. The script creates a new private careerpilot-ai Docker Space on default CPU Basic hardware. It saves GEMINI_API_KEY as a Space secret and uploads only the listed app files. It stops if the Space already exists. Check the build logs at the printed URL. The Space can sleep when idle. Gemini usage is subject to the Google project's billing tier and quota. Keep the Space private to limit use of your key.
