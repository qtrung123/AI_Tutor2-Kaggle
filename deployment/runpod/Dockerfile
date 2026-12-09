# syntax=docker/dockerfile:1
# AI Tutor image for a RunPod GPU Pod. Build from the repository root:
#   docker build -f deployment/runpod/Dockerfile -t <registry>/<user>/ai-tutor-runpod:<git-sha> .
# Every base is pinned to an exact tag (pin the digests too after the first pull, see RUNPOD_DEPLOYMENT.md).
# Nothing user-specific or secret is baked in: models and all state live on the volume at /workspace,
# secrets come from RunPod Secrets / template environment variables at run time.
ARG UBUNTU_TAG=noble-20261120.1
ARG OLLAMA_VERSION=0.40.21
ARG CLOUDFLARED_VERSION=2026.12.0
ARG NODE_VERSION=22.21.1

FROM ollama/ollama:${OLLAMA_VERSION} AS ollama
FROM cloudflare/cloudflared:${CLOUDFLARED_VERSION} AS cloudflared
FROM node:${NODE_VERSION}-bookworm-slim AS node

FROM ubuntu:${UBUNTU_TAG}
ARG OLLAMA_VERSION
ARG CLOUDFLARED_VERSION
ARG NODE_VERSION
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    TZ=UTC \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PATH=/opt/ai-tutor/venv/bin:$PATH

# python3 is 3.12 on Ubuntu 24.04. libgl1/libglib2.0-0: OpenCV (RapidOCR). nginx: same proxy as Kaggle.
# openssh-server is only started when the template sets PUBLIC_KEY (key-only login).
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl nginx zstd sqlite3 tini procps iproute2 util-linux openssh-server \
      python3 python3-venv libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/* \
 && rm -f /etc/nginx/sites-enabled/default

# Pinned binaries copied from their official images (Ollama brings its own CUDA runtime libraries).
COPY --from=ollama /usr/bin/ollama /usr/bin/ollama
COPY --from=ollama /usr/lib/ollama /usr/lib/ollama
COPY --from=cloudflared /usr/local/bin/cloudflared /usr/local/bin/cloudflared
COPY --from=node /usr/local/bin/node /usr/local/bin/node

# Python dependencies first (cached layer), constrained to the versions the test suite runs against.
COPY requirements.txt deployment/runpod/constraints.txt /opt/ai-tutor/build/
RUN python3 -m venv /opt/ai-tutor/venv \
 && pip install --upgrade pip \
 && pip install -r /opt/ai-tutor/build/requirements.txt -c /opt/ai-tutor/build/constraints.txt \
 && pip install kaggle -c /opt/ai-tutor/build/constraints.txt \
 && pip freeze >/opt/ai-tutor/pip-freeze.txt

COPY . /opt/ai-tutor/app
# A Windows checkout (git core.autocrlf=true) has CRLF line endings, which bash and nginx on Linux reject:
# normalize the shell scripts and nginx configs (a no-op for an LF checkout).
# Then a build-time smoke test: the binaries run, native Python libraries load (OpenCV needs libGL), the code compiles.
RUN find /opt/ai-tutor/app/deployment -type f \( -name '*.sh' -o -name '*.template' -o -name '*.conf' \) \
      -exec sed -i 's/\r$//' {} + \
 && chmod +x /opt/ai-tutor/app/deployment/runpod/*.sh /opt/ai-tutor/app/deployment/*.sh \
 && { printf 'ollama=%s\ncloudflared=%s\nnode=%s\n' "$OLLAMA_VERSION" "$CLOUDFLARED_VERSION" "$NODE_VERSION"; \
      ollama --version 2>&1 | tail -n 1; node --version; cloudflared --version; python --version; } >/opt/ai-tutor/versions.txt \
 && cd /opt/ai-tutor/app \
 && python -m compileall -q backend deployment config.py \
 && python -c "import onnxruntime, chromadb, fastapi, uvicorn, langchain_ollama, langchain_chroma, pypdfium2, rapidocr, deployment.cloudflare_gateway, deployment.runpod_state, deployment.request_path_check" \
 && AI_TUTOR_DATA_DIR=/tmp/ocr-build python -c "from backend import pdf_ocr; assert pdf_ocr.available(), 'RapidOCR engine did not load'" \
 && rm -rf /tmp/ocr-build
# The line above also downloads RapidOCR's PP-OCRv6 models into the image (on first use they would otherwise be
# fetched into the container disk on every new Pod), so OCR works offline and adds nothing to the first upload.

WORKDIR /opt/ai-tutor/app
# No EXPOSE: nginx, FastAPI, Node and Ollama listen on 127.0.0.1 only; cloudflared connects outbound.
# tini (PID 1) reaps zombies and forwards SIGTERM to start.sh only (no -g), so start.sh can stop the
# services in order (tunnel, nginx, FastAPI, frontend, Ollama) and take the final backup.
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["bash", "/opt/ai-tutor/app/deployment/runpod/start.sh"]
