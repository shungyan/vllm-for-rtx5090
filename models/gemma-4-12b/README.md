# Gemma 4 12B Instruct (FP8)

- **HF repo / revision:** `google/gemma-4-12B-it` @ `43c9d014b231474fa7212dbb48a762566c2b255d`
- **Quantization / weights size:** Online FP8 (`--quantization fp8`) over BF16 checkpoint (23.92 GB on disk, 12.49 GiB loaded in VRAM)
- **Status:** experimental (`restart: ${RESTART_POLICY:-no}`)
- **Served as:** `gemma-4-12b`, context `32768`

```bash
# Start
docker compose -f models/gemma-4-12b/docker-compose.yml up -d --build

# Stop (use stop, not down, to keep the container intact)
docker compose -f models/gemma-4-12b/docker-compose.yml stop
```

## Tuning
Every non-default setting is commented in `docker-compose.yml`.

- **Why online FP8 instead of BF16:** BF16 weights alone took 22.68 GiB in VRAM, leaving only 3.07 GiB for KV cache at `GPU_UTIL=0.86` (3.33 GiB was required for 32k context). Switching to online FP8 (`--quantization fp8`) reduced loaded weights to **12.49 GiB** (12.66 GiB consumed including non-torch overhead) and freed **13.78 GiB** of available KV cache memory (13.25 GiB / 3,392 blocks extended after warmup) — **130,303 KV tokens**, **3.98x** maximum concurrency at 32,768 context.
- **vLLM version:** Model-specific `Dockerfile` installs pinned `vllm==0.36.0` on `nvidia/cuda:13.0.1-devel-ubuntu24.04`, because the repo root image pins vLLM 0.22.1 which predates `Gemma4UnifiedForConditionalGeneration` (requires vLLM >= 0.23.0).
- **Context & concurrency:** `MAX_LEN=32768`, `GPU_UTIL=0.86`, `MAX_NUM_SEQS=1`, `ENFORCE_EAGER=0` (CUDA graphs enabled, 0.02 GiB), `MAX_NUM_BATCHED_TOKENS=4096`.
- **Multimodal & parsers:** `LIMIT_MM='{"image": 1, "audio": 0}'` (skips loading the audio embedder to save VRAM), `TOOL_CALL_PARSER=gemma4`, `REASONING_PARSER=gemma4`.
- **Memory & build caps:** `mem_limit: 52g`, `MAX_JOBS=2`, `FLASHINFER_NVCC_THREADS=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `PREFIX_CACHING=0`.
- **Startup time:** ~17 min on this run (model loading 203.8 s incl. 82.9 s weight load + 0.32 s online FP8 quant; engine init + warmup 175.9 s incl. 49.6 s torch.compile; remainder was host disk I/O + FlashInfer autotune). Subsequent starts with warm `~/.cache/vllm-jit` caches will be faster.

## Test results (2026-12-30)

| Test | Result | Reply / Output | Speed |
|---|---|---|---|
| `GET /health` | PASS (200) | HTTP 200 OK | — |
| `GET /v1/models` | PASS | `id: "gemma-4-12b"`, `max_model_len: 32768` | — |
| Text chat (`"hi"`, `max_tokens: 128`) | PASS | `"Hello! How can I help you today?"` (10 tokens in 0.482 s) | **20.74 tok/s** |
| Image chat (128x128 red circle PNG + `"what is in this image?"`) | PASS | `"The image shows a large, light pink circle centered on a plain white background."` (17 tokens in 7.912 s) | **2.15 tok/s** |

## Known issues
- **Colour accuracy on image test:** The image completion described the red circle (`RGB(220, 20, 20)`) as a "light pink circle" (colour accuracy may be affected by online FP8 quantization or the small synthetic image).
- **First image request latency:** The 7.912 s elapsed time on the image test includes first-request vision encoder warmup.
- **vLLM deprecation notice:** vLLM 0.36.0 warns that `--quantization fp8` is deprecated for online quantization in favour of `--quantization fp8_per_tensor`.
- **Container lifecycle:** Use `docker compose -f models/gemma-4-12b/docker-compose.yml stop` rather than `down` when switching back to the live model so the container is preserved.
