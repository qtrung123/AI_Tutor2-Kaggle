# syntax=docker/dockerfile:1
# AI Tutor image for a RunPod GPU Pod. Build from the repository root:
#   docker build -f deployment/runpod/Dockerfile --build-arg GIT_SHA="$(git rev-parse HEAD)" -t ai-tutor-runpod:dev .
# Every base is pinned to an exact tag AND its digest (the digest wins; the tag documents what it is). The
# digests are the ones the CI build + smoke test passed with; to upgrade a base, change both, then rerun CI.
# Published images are built by .github/workflows/runpod-publish.yml (tag sha-<commit>).
# Nothing user-specific or secret is baked in: models and all state live on the volume at /workspace,
# secrets come from RunPod Secrets / template environment variables at run time.
ARG UBUNTU_TAG=noble-20261120.1
ARG OLLAMA_VERSION=0.40.21
ARG CLOUDFLARED_VERSION=2026.12.0
ARG NODE_VERSION=22.21.1
ARG UBUNTU_DIGEST=sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391
ARG OLLAMA_DIGEST=sha256:8079c3b9ed3c128e1eb2f5f59157f5ad895b7050eb8a9fcd4c06f496b282c3fd
ARG CLOUDFLARED_DIGEST=sha256:cfe98613e211b393c5dd7dfd7adc4d302a16d87d7601b5f193edf343cc1e0254
ARG NODE_DIGEST=sha256:25b3eb23a00590b7499f2a2ce939322727fcce1b15fdd69754fcd09536a3ae2c

FROM ollama/ollama:${OLLAMA_VERSION}@${OLLAMA_DIGEST} AS ollama
FROM cloudflare/cloudflared:${CLOUDFLARED_VERSION}@${CLOUDFLARED_DIGEST} AS cloudflared
FROM node:${NODE_VERSION}-bookworm-slim@${NODE_DIGEST} AS node

FROM ubuntu:${UBUNTU_TAG}@${UBUNTU_DIGEST}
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
 && pip install pip==26.3 \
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

# Last, so a new commit only rebuilds this layer: the commit the image is built from (CI passes github.sha).
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.title="ai-tutor-runpod" \
      org.opencontainers.image.source="https://github.com/qtrung123/AI_Tutor2-Kaggle" \
      org.opencontainers.image.revision="${GIT_SHA}"
RUN echo "git_sha=${GIT_SHA}" >>/opt/ai-tutor/versions.txt

WORKDIR /opt/ai-tutor/app
# No EXPOSE: nginx, FastAPI, Node and Ollama listen on 127.0.0.1 only; cloudflared connects outbound.
# tini (PID 1) reaps zombies and forwards SIGTERM to start.sh only (no -g), so start.sh can stop the
# services in order (tunnel, nginx, FastAPI, frontend, Ollama) and take the final backup.
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["bash", "/opt/ai-tutor/app/deployment/runpod/start.sh"]
