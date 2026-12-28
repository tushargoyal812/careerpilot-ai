FROM node:22-bookworm-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/index.html frontend/tsconfig.json ./
COPY frontend/src ./src
RUN npm run build

FROM python:3.11-slim
RUN useradd -m -u 1000 app
WORKDIR /app
COPY backend/requirements.txt .
RUN sed -i '/^sentence-transformers$/d' requirements.txt && \
    pip install --no-cache-dir -r requirements.txt onnxruntime tokenizers==0.21.4 numpy
USER app
ENV HOME=/home/app FRONTEND_DIST=/app/dist MINILM_DIR=/home/app/model TOKENIZERS_PARALLELISM=false
RUN python -c "import httpx,pathlib; d=pathlib.Path('/home/app/model'); d.mkdir(); [(d/pathlib.Path(f).name).write_bytes(httpx.get('https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/'+f,follow_redirects=True,timeout=120).raise_for_status().content) for f in ['tokenizer.json','onnx/model_quint8_avx2.onnx']]"
COPY backend/main.py backend/compact_encoder.py ./
COPY --from=web /web/dist ./dist
EXPOSE 7860
CMD ["sh","-c","exec python -m uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
