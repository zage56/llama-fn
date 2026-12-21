# llama-fn Starter Guide

Quick-start guide for building, running, and tuning `llama-fn` (3-tier VRAM / Wired NUMA RAM / `io_uring` NVMe MoE inference engine with DSpark + SAM-Decoding + DEER).

---

## 1. Prerequisites & Build

### Dependencies
- CMake `>= 3.21`, Ninja, GCC/Clang with C++17
- AMD ROCm/HIP SDK (or CUDA toolkit for NVIDIA GPUs)
- Linux kernel `>= 5.10` (for `io_uring` + `O_DIRECT` + `libnuma` NUMA interleaving)

### Building the Engine
> **Warning:** Stop any running `llama-server` before building to avoid host RAM exhaustion.

```bash
cd engine

# Example: AMD ROCm (RDNA4 / gfx1201) on Skylake-SP (AVX-512 disabled to avoid downclocking)
cmake -B build-hip -G Ninja \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx1201 \
  -DGGML_NATIVE=OFF \
  -DGGML_AVX2=ON \
  -DGGML_FMA=ON \
  -DGGML_F16C=ON \
  -DGGML_AVX512=OFF \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-hip --target llama-server -j 16
```

> **CPU Build Note:** `-DGGML_AVX512=OFF` is **Skylake-SP-specific** (prevents severe AVX-512 turbo downclocking). On AMD Zen 4/5 or Intel Sapphire Rapids+, leave AVX-512 enabled (`-DGGML_NATIVE=ON`).

---

## 2. Running the Server (Fast vs. Lossless Presets)

Use [scripts/run_server.sh](scripts/run_server.sh) for portable deployments:

### Fast Preset (Lossy-Optimized, `30+ t/s` Decode / `31+ t/s` Prefill)
Enables cache-aware routing bias (`0.088`, zeroed on anchor layers `-2,-1`), anchor-protected async SSD tail budgeting, `DEER` dynamic `<think>` early exit, `i306.41` escalating loop recovery, and optional `i381.5`/`i383.5` prefill SSD-tail pruning (`LLAMA_MOE_PREFILL_SSD_KEEP=0.35`).

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf \
DSPARK_PATH=/path/to/DeepSeek-V4.1-Flash-1214-DSpark.gguf \
HOST=0.0.0.0 PORT=8080 ./scripts/run_server.sh --preset fast
```

### Strict Lossless Preset (100% Bit-Exact / Mathematical Parity)
Explicitly disables all lossy routing, pruning, and early-exit flags (`LLAMA_MOE_CACHE_ROUTE_BIAS=0`, `LLAMA_MOE_SSD_ASYNC_TAIL=0`, `LLAMA_MOE_PREFILL_SSD_KEEP=0`, `LLAMA_DEER_ENABLE=0`). Retains 100% lossless speedups (`i352`/`i378` NUMA+strata cache, `i358` fused top-k, `i374` GPU draft argmax, `i379` fused MoE reuse, `i380` Tier-2 RAM prefill reuse, `i382` SSE prefill keepalive, SAM-Decoding, DSpark).

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf \
DSPARK_PATH=/path/to/DeepSeek-V4.1-Flash-1214-DSpark.gguf \
HOST=127.0.0.1 PORT=8080 ./scripts/run_server.sh --preset lossless
```

---

## 3. Tuning Profiles (32 GiB VRAM + 96 GiB RAM Example)

Because `ggml_backend_sched` allocates a layer-sized `ROCm0` offload buffer during prefill when `n_tokens >= 32`, choose your `-ub` and `MOE_CACHE_MIB` pairing based on workload so **at least `2,400 MiB` VRAM remains free at boot**:

| Profile | `-b` / `-ub` | `MOE_CACHE_MIB` | Boot Free VRAM | Prefill Speed | Decode Speed | Best For |
|---|---|---|---|---|---|---|
| **Decode-Max** | `-b 256 -ub 32` | `18900` | `~2,400 MiB` | `~3–8 t/s` | **`30.1 t/s`** | Short prompts, HumanEval/AIME/GPQA benchmarks |
| **Balanced** | `-b 1024 -ub 512` | `13000` | **`2,590 MiB`** | `31.8 t/s` | `~15–22 t/s` | Medium prompts (`<= 8K`) |
| **Long-Prompt / Tunnel (`i383`+`i384`)** | `-b 2048 -ub 2048` | `12600` | **`2,847 MiB`** | **`93–115 t/s`** | `~20–35 t/s` | Long prompts (`17K` in `~2.5m`, `30K` in `~4.5m`) with `+2 GiB` decode cache |

### Safe Launch Wrapper (Linux systemd cgroup)
Always cap host memory so the OS cannot swap-thrash:
```bash
systemd-run --user --scope -p MemoryMax=76G -p MemorySwapMax=0 -p OOMPolicy=kill \
  MODEL_PATH=/path/to/model.gguf DSPARK_PATH=/path/to/dspark.gguf ./scripts/run_fast.sh
```

---

## 4. Key Environment Variables

| Variable | Default (Fast) | Lossless | Purpose |
|---|---|---|---|
| `LLAMA_MOE_RAM_MIB` | `57344` | `57344` | Tier-2 wired NUMA RAM cache (`MiB`) |
| `LLAMA_MOE_IO_URING` | `1` | `1` | `io_uring` + `O_DIRECT` async NVMe reads |
| `LLAMA_MOE_CACHE_ROUTE_BIAS` | `0.088` | `0` | Nudge router toward VRAM-resident experts |
| `LLAMA_MOE_CACHE_RB_ZERO_LAYERS` | `-2,-1` | `—` | Keep final anchor layers unbiased (relative indices work on any model depth) |
| `LLAMA_MOE_SSD_ASYNC_TAIL` | `1` | `0` | Non-blocking SSD tail budgeting on decode |
| `LLAMA_MOE_PREFILL_SSD_KEEP` | `0.35` | `0` | `i381`: Floor keep fraction of Tier-3 SSD experts on non-anchor prefill layers |
| `LLAMA_MOE_PREFILL_SSD_ADAPTIVE` | `1` | `0` | `i383`: Prompt-length-adaptive SSD keep (`1.0` `<=256` delta, `0.65` `<=2K`, `0.45` `<=8K`, floor `>8K`) |
| `LLAMA_MOE_PREFILL_CHUNK` | `64` | `64` | `i384`: Chunk offloaded prefill `MUL_MAT_ID` to `K` experts (100% lossless, saves `~2.0 GiB` VRAM) |
| `LLAMA_DEER_ENABLE` | `1` | `0` | Dynamic `<think>` early exit |
| `LLAMA_LOOP_RECOVERY` | `1` | `0` | Automatic repetition-loop detection & recovery |
| `--sse-ping-interval` | `15` | `15` | `i382`: Emit SSE `:\n\n` keepalive pings during long prefills |

---

## 5. Health Check & Quick Smoke Test

```bash
# Check server readiness
curl -s http://127.0.0.1:8080/health

# Check live VRAM headroom (AMD ROCm)
for d in /sys/class/drm/card*/device; do
  if [[ -f "$d/mem_info_vram_used" ]]; then
    used=$(cat "$d/mem_info_vram_used"); tot=$(cat "$d/mem_info_vram_total")
    echo "VRAM: $((used/1048576)) / $((tot/1048576)) MiB ($(((tot-used)/1048576)) MiB free)"
  fi
done
```

For verified benchmark scores, 128K NIAH recall, and credibility pack artifacts, see [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
