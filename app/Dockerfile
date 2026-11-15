# syntax=docker/dockerfile:1
# Native linux/arm64 on Apple Silicon, linux/amd64 on Intel/AMD. No forced platform.
FROM python:3.11-slim-bookworm AS api
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface TOKENIZERS_PARALLELISM=false \
    DEVICE=cpu ADAPTER_PATH=/models/adapter
WORKDIR /opt/app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 10001 --create-home worker \
    && mkdir -p /cache/huggingface /models && chown -R worker:worker /cache
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

FROM api AS rules
COPY service ./service
ENV BACKEND=rules
USER worker
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=3)"
CMD ["python", "-m", "uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

FROM api AS runtime
# CPU wheels exist for both target architectures. CUDA wheels are opt-in.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch==2.7.1 --index-url ${TORCH_INDEX_URL}
COPY requirements-model.txt .
RUN pip install --no-cache-dir -r requirements-model.txt
COPY service ./service
ENV BACKEND=transformers
USER worker
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=3)"
CMD ["python", "-m", "uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
