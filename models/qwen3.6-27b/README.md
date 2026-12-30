# Qwen3.6-27B (NVFP4)

- **HF repo:** `unsloth/Qwen3.6-27B-NVFP4` (no pinned revision)
- **Quantization / weights size:** NVFP4, ~23 GB of VRAM when loaded
- **Status:** fallback (`restart: no` by default; `RESTART_POLICY=always` to make it primary)
- **Served as:** `qwen3.6-27b`, context 40960

```bash
docker compose -f models/qwen3.8-27b/docker-compose.yml down
docker compose -f models/qwen3.6-27b/docker-compose.yml up -d --build
```

## Tuning
- `GPU_UTIL 0.93`, `MAX_NUM_SEQS 8`, CUDA graphs on (10.7 → 61.3 tok/s single stream).
- No reasoning parser: `<think>` stays inline and the 3.6 template strips it on replay.
- `TOOL_CALL_PARSER qwen3_xml`.

## Test results
See `BENCHMARKS.md`.
