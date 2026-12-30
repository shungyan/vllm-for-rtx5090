# Models

One folder per model. Everything model-agnostic (`Dockerfile`, `serve.sh`,
`watchdog.sh`, `monitoring/`, test scripts) lives at the repo root and is shared.

```
models/
  qwen3.8-27b/   live stack
  qwen3.6-27b/   pinned fallback
  <new-model>/   docker-compose.yml + README.md (+ optional files, below)
```

## Use-case profiles

A model can be tuned differently per use case (long-context agent vs. short
high-throughput OCR). Keep `docker-compose.yml` as the default profile and put each
variant in `docker-compose.<use-case>.yml`, holding **only the overridden keys**.
Run it by layering both files:

```bash
docker compose -f models/<model>/docker-compose.yml -f models/<model>/docker-compose.<use-case>.yml up -d
```

List the profiles in the model's README table (file, use case, context, requests at once).

## Hardware budget (every model must fit)

| Resource | Limit | Notes |
|---|---|---|
| GPU | RTX 5090, **32 GB VRAM**, Blackwell (sm_120) | NVFP4 / FP8 run natively |
| RAM | 62 GB, container capped at `mem_limit: 52g` | host OOM locks the box; keep the cap |
| CPU | 24 threads | cap JIT compiles: `MAX_JOBS: "2"`, `FLASHINFER_NVCC_THREADS: "1"` |
| Port | 8000 | only **one** model stack runs at a time |

Rule of thumb: weights + KV cache + ~2 GB scratch must stay under ~28 GB
(`GPU_UTIL` ≈ 0.86). A 27B model only fits at 4-bit (NVFP4/AWQ/GPTQ).

## Adding a model

1. Create a branch `model/<folder-name>` from `main`.
2. Copy the closest existing folder (`cp -r models/qwen3.8-27b models/<folder-name>`).
3. In the new `docker-compose.yml` change at least:
   - top-level `name:` → `vllm-<short-name>`
   - `image:` → `vllm-<short-name>:latest` and `container_name:` → `vllm-<short-name>`
   - `MODEL`, `REVISION` (pin a commit), `SERVED_NAME`, `MAX_LEN`, `GPU_UTIL`
   - `TOOL_CALL_PARSER` / `REASONING_PARSER` for the model family
   - `restart: ${RESTART_POLICY:-no}` until it becomes the primary model
   - drop the watchdog / Prometheus / Grafana services (they belong to the primary stack)
4. If the model needs a different vLLM version, add a `Dockerfile` in its folder
   and set `build.dockerfile`; otherwise keep `context: ../..` and the shared one.
5. Bring the running stack down, start the new one, and test (below).
6. Write `README.md` in the folder (template below), commit, push, open a PR.

## Tests a model must pass before its PR

Run from the repo root with the new stack up:

```bash
curl -sf localhost:8000/health
curl -s localhost:8000/v1/models                 # SERVED_NAME and max_model_len
SERVED_NAME=<served-name> uv run python test_request.py
SERVED_NAME=<served-name> uv run python test_parallel.py
```

Plus, when the model supports them: one tool call (`tools` + `tool_choice: auto`
returns `finish_reason: tool_calls`) and one image request (OCR).

Afterwards, bring the primary stack back up:
`docker compose -f models/qwen3.8-27b/docker-compose.yml up -d`.

## README template for a model folder

```markdown
# <Model name>

- **HF repo / revision:** <org/name> @ <commit>
- **Quantization / weights size:** <e.g. NVFP4, 23 GB>
- **Status:** live | fallback | experimental
- **Served as:** <served-name>, context <MAX_LEN>

## Tuning (what was changed from the copied model, and why)
## Test results (health, tool call, image, tok/s single + parallel)
## Known issues
```
