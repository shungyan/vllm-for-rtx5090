# Model-specific Dockerfile for google/gemma-4-12B-it.
#
# The shared root Dockerfile pins vLLM 0.22.1 via uv.lock, which predates
# Gemma4UnifiedForConditionalGeneration (requires vLLM >= 0.23.0).
# Pinning vLLM 0.36.0 here keeps other models' images untouched.
FROM nvidia/cuda:13.0.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/*

ENV CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:${PATH}

RUN curl -LsSf https://astral.sh/uv/0.11.19/install.sh | \
    env UV_INSTALL_DIR=/usr/local/bin INSTALLER_NO_MODIFY_PATH=1 sh

ENV UV_PYTHON_PREFERENCE=only-managed \
    HF_HOME=/root/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Create managed Python 3.12 venv and install pinned vLLM 0.36.0 (supports Gemma 4).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv venv --python 3.12 /app/.venv && \
    uv pip install --python /app/.venv/bin/python "vllm==0.36.0"

# Reuse shared app scripts from repo root.
COPY serve.sh test_request.py ./
RUN chmod +x serve.sh

ENV PATH="/app/.venv/bin:${PATH}" \
    VLLM_LAUNCHER=vllm

EXPOSE 8000
CMD ["./serve.sh"]
