# llama-fn

High-throughput local inference engine for large Mixture-of-Experts (MoE) models on single-GPU workstations with tiered host RAM and NVMe storage, preserving **full native precision weights with zero weight quantization downgrades**.

Built on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp), `llama-fn` is engineered specifically for **DeepSeek-V4.1-Flash-1214** in native **AD-MXFP4** (`UD-Q4_K_XL` / `ffn_gud_exps`) paired with **DSpark** speculative decoding at **128K context (`131072`)**, while remaining compatible with standard GGUF models.

---

## Key Capabilities

- **3-Tier Memory Hierarchy:** GPU VRAM MoE expert cache → NUMA-sharded Tier-2 Wired host RAM (`native` precision) → `O_DIRECT` + `io_uring` NVMe streaming.
- **Two-Phase RAM-First `MUL_MAT_ID`:** Executes Tier-2 RAM-resident experts immediately while asynchronous `io_uring` / `O_DIRECT` transfers complete in the background.
- **AVX2 Exact MXFP4 Kernel (`ds4_mx_kern.inc`):** Unsigned-offset (`+12`) 8-block AVX2 dot-product kernel for native MXFP4 CPU evaluation with zero accuracy loss.
- **Asynchronous `O_DIRECT` Engram Reader:** 4 KiB-aligned coalesced NVMe reader with a 2-way set-associative decoded row cache (`Q5_K`, `MXFP8`, `F8_E4M3`), overlapping I/O under Layer 0 with zero OS page-cache pollution.
- **Lossless Speculative & Cache Pipeline:**
  - `SAM-Decoding` full-128K incremental suffix automaton (`0.42 µs` query)
  - `DSpark` 2-pass speculative drafting with live `E[tok]/ms` draft-width gating (`LLAMA_DSPARK_GATE`)
  - `AdapMoE` online utility-skewed non-uniform VRAM slot allocation (`LLAMA_MOE_ADAP_ALLOC`)
- **Strict Separation of Modes:**
  - `scripts/run_lossless.sh` (**Strict Lossless** — bit/distribution-preserving execution)
  - `scripts/run_fast.sh` (**Opt-In Fast / Lossy-Routed** — route bias, `DEER`, Margin-Gated Adaptive-K, async SSD tail, and sink rejection)

---

## Building

All source code lives in `engine/`. Build with CMake (`Release` mode recommended):

### ROCm / HIP (AMD GPUs)

```bash
cmake -S engine -B engine/build-hip -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP=ON \
  -DGGML_HIP_NO_VMM=ON \
  -DGGML_HIP_GRAPHS=ON \
  -DGGML_HIP_MMQ_MFMA=ON
cmake --build engine/build-hip -j"$(nproc)" --target llama-server llama-cli
```

> [!NOTE]
> **CPU AVX-512 Flag Guidance:** Disabling AVX-512 is **Skylake-SP-only** (where heavy AVX-512 clock throttling degrades mixed MoE workloads and bypasses the AVX2 MXFP4 kernel). On Skylake-SP, pass `-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF` (since `-DGGML_NATIVE=ON` passes `-march=native`, which re-enables AVX-512). **AMD Zen 4 / Zen 5** and **Intel Sapphire Rapids / Granite Rapids** users should leave `-DGGML_NATIVE=ON` / AVX-512 enabled.

### CUDA (NVIDIA GPUs)

```bash
cmake -S engine -B engine/build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON
cmake --build engine/build-cuda -j"$(nproc)" --target llama-server llama-cli
```

`scripts/run_server.sh` automatically searches `engine/build-hip/bin/llama-server`, `engine/build/bin/llama-server`, and `engine/build-cuda/bin/llama-server` (or you can override with `BIN=/path/to/llama-server`).

---

## Quickstart

Launch the OpenAI-compatible HTTP server (`127.0.0.1:8080` by default) using either preset script.

### 1. Strict Lossless (Default)

Guarantees full native precision and exact routing with zero lossy approximations:

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-UD-Q4_K_XL-00001-of-00007.gguf \
DSPARK_PATH=/path/to/DSpark-draft.gguf \
./scripts/run_lossless.sh
```

### 2. Opt-In Fast (Lossy-Routed)

Enables cache-aware route bias (with final-layer `-2,-1` zero-bias protection), `DEER` early reasoning exit, async SSD tail skipping, and `i306.41` escalating dynamic loop recovery:

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-UD-Q4_K_XL-00001-of-00007.gguf \
DSPARK_PATH=/path/to/DSpark-draft.gguf \
./scripts/run_fast.sh
```

### Hardware Auto-Detection

`scripts/run_server.sh` automatically detects your machine's topology on startup:

| Parameter | Auto-Detection Behavior |
| :--- | :--- |
| `MOE_CACHE_MIB` | Queries free VRAM via ROCm DRM sysfs (`/sys/class/drm/card*/device/mem_info_vram_*`) or `nvidia-smi`, subtracts dense/KV/DSpark overhead (`10500 MiB` at `128K` ctx, `9500 MiB` at `<= 32K` ctx, `+1200 MiB` with `DSPARK_PATH`) and `VRAM_RESERVE_MIB` (default `2600 MiB`). |
| `LLAMA_MOE_RAM_MIB` | Reads `MemAvailable` from `/proc/meminfo`, subtracts `RAM_RESERVE_MIB` (default `16384 MiB`) and DSpark RAM (`8700 MiB` if `DSPARK_PATH` is set), and allocates the remainder to Tier-2 Wired RAM (`native` precision). |
| `THREADS` | Counts physical CPU cores via `lscpu -p=CORE,SOCKET` (falling back to `nproc`). |
| Multi-NUMA | Checks `/sys/devices/system/node/node1`; if present, enables `LLAMA_MOE_RAM_NUMA=1` and passes `--numa distribute` to shard Tier-2 Wired RAM across NUMA nodes. |

Any of these values can be overridden explicitly via environment variables (see [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).

---

## Optional NVMe Layout Optimization (`tools/repack_mxfp4_contig.py`)

Un-repacked GGUF shards work **out of the box** with zero conversion required.

For large `AD-MXFP4` models (e.g., DeepSeek-V4.1-Flash `UD-Q4_K_XL`) streamed from NVMe on cold misses, `tools/repack_mxfp4_contig.py` provides an optional in-place, shard-by-shard repacker that interleaves `[gate_e, up_e, down_e]` into contiguous 4 KiB-aligned `ffn_gud_exps` expert stripes (`18,800,640 B` per expert, `general.alignment = 4096`) and consolidates split boundary layers (`blk.6`, `blk.13`, `blk.26`, `blk.33`). This converts 3 separate random seeks per expert miss into a single contiguous `O_DIRECT` read:

```bash
# Validate shard layout without modifying files
python3 tools/repack_mxfp4_contig.py /path/to/model_shards --dry-run

# Repack shards in place with spot-check verification
python3 tools/repack_mxfp4_contig.py /path/to/model_shards --in-place
```

---

## Benchmarks ([`docs/BENCHMARKS.md`](docs/BENCHMARKS.md))

Verified on a **single 32 GiB AMD Radeon AI PRO R9700** + **Dual Xeon Silver 4114 (AVX2-only)** + **96 GiB RAM** + **NVMe** running **DeepSeek-V4.1-Flash-1214 (`AD-MXFP4`, native precision)** + **DSpark-1214** at **`131,072` (`128K`) context**:

| Benchmark | `llama-fn` Fast — Overall | `llama-fn` Fast — Non-Truncated | Mean Decode |
| :--- | :---: | :---: | :---: |
| **HumanEval (164)** | **`95.73%`** (`157/164`) | **`97.52%`** (`157/161`) | **`29.10 t/s`** |
| **AIME 2024 (30)** | **`96.67%`** (`29/30`) | **`96.67%`** (`29/30`, `0` trunc) | **`27.82 t/s`** |
| **GPQA Diamond (198)** | **`88.89%`** (`176/198`) | **`89.34%`** (`176/197`, `0` loops) | **`24.36 t/s`** |
| **128K NIAH (`4K → 118.8K`)** | **`100.0%`** (`4/4` exact passkey) | `min_vram >= 1,925 MiB`, `0 MiB` swap | `59.8–71.2 pp t/s` |

See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for publication charts, step-latency breakdowns, lossless parity audit, and the full checksummed [`docs/credibility/`](docs/credibility/PROVENANCE.md) evidence pack.

---

## Documentation

- [Starter Guide](STARTER_GUIDE.md)
- [Benchmarks & Verification](docs/BENCHMARKS.md)
- [Architecture Deep Dive](docs/ARCHITECTURE.md)
- [Configuration & Environment Reference](docs/CONFIGURATION.md)
- [Changelog](CHANGELOG.md)
- [License & Attributions](LICENSE)

---

## Acknowledgments & Upstream Credits

`llama-fn` builds directly on top of the following open-source repositories and research works — thank you to their authors and maintainers:

- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp)** (MIT License) — Core GGML tensor library, GGUF runtime, HIP/CUDA/CPU backends, speculative decoding framework, HTTP server, and MoE cache foundations (including mainline PR `#29887` for `deepseek41`/`dspark`).
- **[`Niko1221/Strata`](https://github.com/Niko1221/Strata)** & **[`musicurgy/delta-inference-engine`](https://github.com/musicurgy/delta-inference-engine)** (MIT License) — `i288`/`i290` `ds4_mx_kern.inc` unsigned-offset (`+12`) 8-block AVX2 MXFP4 dot-product kernel, `i304` (`LLAMA_DSPARK_GATE`) live `E[tok]/ms` draft-width gating, and `i305.5` (`LLAMA_SINK_REJECT`) attention-sink guard.
- **[`Afterglow231/Tideway`](https://github.com/Afterglow231/Tideway)** — Inspiration for `i398`/`i398.1`/`i398.2` Tideway exclusive Tier-1 VRAM + Tier-2 Wired RAM memory pool and async D2H victim writeback (`+18.4%` decode throughput).
- **DeepSeek-AI** & **Unsloth** — `DeepSeek-V4.1-Flash-1214`, `DSpark-1214`, and the `AD-MXFP4` / `UD-Q4_K_XL` GGUF ecosystem.
- **Research Literature:** **SAM-Decoding** (`i299`/`i311` suffix automaton drafting), **AdapMoE** (`i303` non-uniform VRAM slot allocation), **DEER** (`i301.5` dynamic `<think>` early exit), **AdaMoE** (`i317.5` margin-gated adaptive-K), **EVICT** (`i397` shifted-PAVA isotonic draft truncation), and **Apex** (`i399` token-load CPU‖GPU MoE partitioning).
