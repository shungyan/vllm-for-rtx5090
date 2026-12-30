# Qwen3.8-27B (NVFP4)

- **HF repo / revision:** `unsloth/Qwen3.8-27B-NVFP4` @ `7d6f8d4d72f56b92b3cdbf22f156b90e1bab0108`
- **Quantization / weights size:** NVFP4, ~23 GB (single 22.5 GB shard)
- **Status:** live (`restart: always`); also runs the stall watchdog, Prometheus and Grafana
- **Served as:** `qwen3.8-27b`, context 40960 (default) or 65536 (Hermes profile)

```bash
docker compose -f models/qwen3.8-27b/docker-compose.yml up -d --build
```

## Use-case profiles
The base `docker-compose.yml` is the default profile. Each `docker-compose.<use-case>.yml`
overrides only what that use case changes; add it with a second `-f`.

| File | Use case | Context | Requests at once |
|---|---|---|---|
| `docker-compose.yml` | SEICA manuals + OCR (default) | 40960 | 2 |
| `docker-compose.hermes.yml` | Hermes Agent | 65536 | 1 |

```bash
docker compose -f models/qwen3.8-27b/docker-compose.yml -f models/qwen3.8-27b/docker-compose.hermes.yml up -d
```

## Tuning
Every setting is commented in `docker-compose.yml`. The main ones:
- `GPU_UTIL 0.86`: 0.93 left too little scratch memory, so the engine crashed with an out-of-memory error in the middle of requests.
- `MAX_LEN 40960`, `MAX_NUM_SEQS 2` by default; the Hermes profile uses 65536 / 1 (Hermes needs at least 64k, and a single request then fills most of the KV cache).
- `REASONING_PARSER qwen3`: the 3.8 chat template no longer strips `<think>` on replay.
- `TOOL_CALL_PARSER qwen3_xml`, vision enabled (`LIMIT_MM` up to 8 images, `max_pixels` capped).
- **First boot:** run `patch_lmhead_bf16.py` (repo root) against the HF cache, because the FP8 `lm_head` won't load in vLLM 0.22.1.

## Test results (2026-12-29/30)
- Health OK on the Hermes profile; `/v1/models` reports `max_model_len` 65536.
- Tool call: `finish_reason: tool_calls` with correct arguments.
- OCR (ocr-box, customs declaration page): correct structured JSON in 15 s.

## Known issues
- The OCR output's `Items` field comes back as a JSON string, not an array.
- On the Hermes profile only one request runs at a time, so other callers queue.
