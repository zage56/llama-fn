# llama-fn

High-throughput local inference engine for large Mixture-of-Experts (MoE) models on single-GPU workstations with tiered host RAM and NVMe storage, preserving **full native precision weights and FP16 KV caches with zero quantization downgrades**.

Built on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp), `llama-fn` is engineered specifically for **DeepSeek-V4.1-Flash-1214** in native **AD-MXFP4** (`UD-Q4_K_XL` / `ffn_gud_exps`) paired with **DSpark-1214** speculative decoding at **128K–1M context**, while remaining compatible with standard GGUF models.

---

## Key Capabilities (`v1.1`)

### 1. High-Throughput Tiered MoE Decode (`i403–i551`)
- **Exclusive 3-Tier Tideway Memory Hierarchy:** GPU VRAM MoE expert cache → NUMA `MPOL_BIND` Tier-2 Wired host RAM (`native` precision, zero-`memcpy` direct-DMA H2D/D2H) → coalesced `io_uring` + `O_DIRECT` NVMe streaming.
- **Applied-Math Tideway Eviction Trio (`LLAMA_MOE_AM_EVICT=1`):** Combines 16-token lookahead Belady-Hybrid (`AM-05`), Kantorovich dual shadow-price thrash ascent (`AM-01`), and online EMA diagonal Fisher pinning (`AM-10`) in ~420 KB of L3-resident metadata, plus cold-RAM `B<=4` anti-stall gating (`LLAMA_MOE_COLD_RAM_B_CAP=4`).
- **4-Tier Elastic VRAM Governor (`LLAMA_VRAM_DYNAMIC=1`, `LLAMA_VRAM_BORROW_4TIER=1`):** Dynamically borrows contiguous MoE VRAM tail slices for prefill compute scratch (`<=64`, `<=128`, `<=512`, `>512` tok tiers) and returns full Tier-1 VRAM capacity for decode.
- **Zero-Overhead Exact Speculative Stack:**
  - **DSpark-1214** unfrozen VRAM cache (`1536 MiB`, `ram_ring`, `poll`, NUMA-striped) with `SpecFit × SnellContract` dynamic verify-batch contraction (`B ∈ {4,5,6,8}`), Renewal-Rate optimal stopping (`LLAMA_DSPARK_RENEWAL_STOP=1`), and `UniVer` conditional optimal-transport tree verification (`LLAMA_DSPARK_UNIVER_OT=1` for `temp > 0`).
  - **Token Recycling (`LLAMA_TOKEN_RECYCLE=1`) + Saguaro 2-Token Cascade (`LLAMA_SAGUARO_TREE=1`)** merged with **Segmented `SAM-1M`** (`1,048,576`-token incremental suffix automaton).
  - **Overlap & Dispatch Pipeline:** Engram no-drain alias-safe overlap (`LLAMA_MOE_ENGRAM_NO_DRAIN=1`), Zero-Doorbell all-resident bypass (`LLAMA_MOE_ZERO_DOORBELL=1`), ROCm `backend_sampling` + GPU `B3` top-2 tree protection, and TRT-LLM single-slot CPU/GPU overlap (`LLAMA_TRT_OVERLAP_SCHED=1`).
- **Pack & Runtime Integrity Guards (`i540–i541`):** SHA-256 1214/1017 pack fingerprint guard, `io_uring` seccomp startup probe, `SCHED_FIFO` yield fix, sync/async Tier-2 mutual exclusion, E8M0 `0xFF` admission guard, and literal `<｜deepseek_image｜>` template escape.

### 2. Exact Prefill & Cross-Reboot Prompt Caching (`i552–i553`)
- **CED Causal-Cone Pyramid Tapering (`LLAMA_CED_CONE_TAPER=1`):** Exact layer pruning on non-final encoder/decoder prefill chunks (`ced_max_layer = clamp(39 - ced_rem / d_swa, 20, 39)`), tapering prefill layers without changing a single output logit.
- **Layered Prefill & 2× Double-Buffered `ab_wave` (`LLAMA_LAYERED_PREFILL=1`):** Ping-pong prefill staging (`ab_mib=256`) with background `ram_admit_thread` pause during VRAM borrow and `STRATA_KV_GROW_HOLD=1` parked-prefix protection.
- **Persistent 128-Token Rolling Merkle NVMe Prompt Store (`LLAMA_CED_MERKLE_SKIP_SWA=1`):** Single-pass `O(N)` rolling Merkle lookup across all 128-token checkpoints with penultimate-chunk boundary alignment, delivering **`10.99×`** warm 4K TTFT speedup and **`26.9×`** cross-reboot warm 12K TTFT speedup.

### 3. Extended Long-Context Scaling (`128K → 1M`, `i554–i556`)
- **Exact 2-Stage `cand_sel` Gather (`LLAMA_DSV41_CAND_SEL_2STAGE=1`):** Zero-copy `ggml_view_2d` + `ggml_get_rows` two-stage candidate selection on sparse decoder layers `L24/28/32/36` (up to `64×` smaller indexer key scan at 1M context).
- **Zero-Discontinuity `ReWiND` (`LLAMA_DSPARK_REWIND_W=4096`) + `SAM-1M`:** Keeps DSpark draft RoPE inside `[0, 4096)` across 16K–1M contexts with zero wrap discontinuity and zero extra VRAM.
- **`HiSparse`/`LoomKV` FP16 Host-Pinned Overflow (`>131K`) + `WaveKV` Haar-DWT Indexer (`>64K`):** Caps GPU KV VRAM `<= 400 MiB` beyond 131K context while preserving full FP16 KV precision (`LLAMA_DSV41_HISPARSE_LOOMKV=1`, `LLAMA_DSV41_WAVEKV_HAAR=1`).

### 4. Strict Mode Separation
- **`scripts/run_safe_fast.sh` (`--preset safe-fast`, Recommended):** Verified `5/5 --thinking-gate` zero-typo mode (`0` CPU/SSD hard caps, gentle `0.050` route bias with anchor protection, full `<think>` + `temp=0.6` stability).
- **`scripts/run_lossless.sh` (`--preset lossless`):** Strict zero-drop routing, native weights, and FP16 KV (`ROUTE_BIAS=0`, `SSD_ASYNC_TAIL=0`, `B<=4` anti-stall cap).
- **`scripts/run_fast.sh` (`--preset fast`):** Maximum-throughput opt-in lossy-routed preset (`ROUTE_BIAS=0.088`, `BATCH_CPU_CAP=2`, `BATCH_SSD_CAP=1`, escalating loop recovery).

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

Launch the OpenAI-compatible HTTP server (`127.0.0.1:8080` by default) using any preset script.

### 1. Safe-Fast (Recommended — Zero-Typo `<think>` + `temp=0.6` Verified)

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf \
DSPARK_PATH=/path/to/DeepSeek-V4.1-Flash-1214-DSpark.gguf \
./scripts/run_safe_fast.sh
```

### 2. Strict Lossless (Zero Dropped Experts, Exact Routing)

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf \
DSPARK_PATH=/path/to/DeepSeek-V4.1-Flash-1214-DSpark.gguf \
./scripts/run_lossless.sh
```

### 3. Opt-In Fast (Maximum Throughput, `temp=0` Benchmarks)

```bash
MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214-AD-MXFP4-00001-of-00010.gguf \
DSPARK_PATH=/path/to/DeepSeek-V4.1-Flash-1214-DSpark.gguf \
./scripts/run_fast.sh
```

Pass extra `llama-server` flags directly (for example, `CTX=262144 ./scripts/run_safe_fast.sh` to engage `HiSparse`/`LoomKV` FP16 host-pinned KV overflow + `ReWiND` `W=4096`).

### Hardware Auto-Detection

`scripts/run_server.sh` automatically detects your machine's topology on startup:

| Parameter | Auto-Detection Behavior |
| :--- | :--- |
| `MOE_CACHE_MIB` | Queries free VRAM via ROCm DRM sysfs (`/sys/class/drm/card*/device/mem_info_vram_*`) or `nvidia-smi`, subtracts dense/KV/DSpark overhead (tuned for `LLAMA_VRAM_DYNAMIC=1`) and `VRAM_RESERVE_MIB` (default `2500 MiB`, hard floor `2400 MiB`). |
| `LLAMA_MOE_RAM_MIB` | Reads `MemAvailable` from `/proc/meminfo`, subtracts `RAM_RESERVE_MIB` (default `16384 MiB`) and DSpark RAM (`8700 MiB` if `DSPARK_PATH` is set), and allocates the remainder to Tier-2 Wired RAM (`native` precision). |
| `THREADS` | Counts physical CPU cores via `lscpu -p=CORE,SOCKET` (reserving 2 cores for HIP dispatch / `io_uring` on multi-core hosts). |
| Multi-NUMA | Checks `/sys/devices/system/node/node1`; if present, enables `LLAMA_MOE_RAM_NUMA=1` (`shard_bind`) and passes `--numa distribute`. |
| Persistent Caches | Stores session MoE profile (`~/.cache/llama-fn/moe_profile.bin`), persistent SAM (`session_sam.bin`), and 128-tok rolling Merkle prompt snapshots (`LLAMA_CED_CACHE_DIR=~/.cache/llama-fn/ced_merkle`). |

Any parameter can be overridden via environment variables (see [docs/CONFIGURATION.md](docs/CONFIGURATION.md)).

---

## Optional NVMe Layout Optimization (`tools/repack_mxfp4_contig.py`)

Un-repacked GGUF shards work **out of the box** with zero conversion required.

For large `AD-MXFP4` models streamed from NVMe on cold misses, `tools/repack_mxfp4_contig.py` provides an optional in-place, shard-by-shard repacker that interleaves `[gate_e, up_e, down_e]` into contiguous 4 KiB-aligned `ffn_gud_exps` expert stripes (`18,800,640 B` per expert, `general.alignment = 4096`) and consolidates split boundary layers (`blk.6`, `blk.13`, `blk.26`, `blk.33`), converting 3 random seeks per expert miss into a single contiguous `O_DIRECT` read:

```bash
# Validate shard layout without modifying files
python3 tools/repack_mxfp4_contig.py /path/to/model_shards --dry-run

# Repack shards in place with spot-check verification
python3 tools/repack_mxfp4_contig.py /path/to/model_shards --in-place
```

---

## Benchmarks ([`docs/BENCHMARKS.md`](docs/BENCHMARKS.md))

Verified on a **single 32 GiB AMD Radeon AI PRO R9700 (`gfx1201`)** + **Dual Xeon Silver 4114 (AVX2-only, `18t`)** + **96 GiB DDR4-2933 ECC RAM** + **NVMe** running **DeepSeek-V4.1-Flash-1214 (`AD-MXFP4`, native precision)** + **DSpark-1214**:

### v1.1 (`i540–i556`) Measured Decode, Prefill & Long-Context Verification

| Verification Suite | Preset | Measured Result | Key Telemetry |
| :--- | :---: | :---: | :--- |
| **5-Prompt `--thinking-gate` Zero-Typo Suite** | `--safe-fast` | **`5/5 PASS`, `24.13 t/s` mean** | `prose = 15.02`, `hamster_svg = 34.67` (`16 <g>` XML PASS), `hexagon_html = 23.50` (`node --check` PASS), `math_exact = 24.41` (`1885`), `hexagon_think_t06 = 23.06` (`temp=0.6`, `think=2637` chars), `0` stalls |
| **Strict Zero-Drop Sanity Suite** | `--lossless` | **`0` stalls, `0` dropped experts** | `warmup #2 = 4.08 t/s`, `prose_short = 4.41 t/s` (`tg_3s` up to `6.78 t/s`), `math_exact = PASS ('1885')`, `html_think (temp=0.6) = 2.33 t/s` |
| **4K Rolling Merkle Prefill Probe** | Exact Prefill | **`10.99×` warm TTFT speedup** | `4K cold = 210.3s` → **`4K warm = 19.14s`** (`cache_n = 3968`, exact `'COBALT-8319'`) |
| **12K Cross-Reboot Context & Merkle Probe** | Exact Context | **`26.9×` cross-reboot TTFT speedup** | `11,944`-tok passkey exact (`'AURORA-7492-QUARTZ'`), `cold = 411.6s` → `41.7 MiB` Merkle save (`73.4 ms`) → **cross-reboot warm `15.3s`**, `free_vram = 1,703 MiB` |

### v1.0.0 Full Academic Accuracy & 128K NIAH Baseline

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
- **[`Niko1221/Strata`](https://github.com/Niko1221/Strata)** & **[`musicurgy/delta-inference-engine`](https://github.com/musicurgy/delta-inference-engine)** (MIT License) — `ds4_mx_kern.inc` unsigned-offset (`+12`) 8-block AVX2 MXFP4 dot-product kernel, `LLAMA_DSPARK_GATE` live `E[tok]/ms` draft-width gating, `LLAMA_SINK_REJECT`, `STRATA_KV_GROW_HOLD`, and async-tier mutual-exclusion / `E8M0` guard patterns.
- **[`Afterglow231/Tideway`](https://github.com/Afterglow231/Tideway)** — Inspiration for exclusive Tier-1 VRAM + Tier-2 Wired RAM pooling and async D2H victim writeback.
- **DeepSeek-AI** & **Unsloth** — `DeepSeek-V4.1-Flash-1214`, `DSpark-1214`, and the `AD-MXFP4` / `UD-Q4_K_XL` GGUF ecosystem.
- **Research Literature:** **SAM-Decoding** (suffix automaton drafting), **AdapMoE** (non-uniform VRAM slot allocation), **Token Recycling** (`arXiv:2408.08696`), **Saguaro** (`arXiv:2603.03251`), **ReWiND** (AMD ROCm windowed RoPE drafting), **Layered Prefill** (`arXiv:2510.08055`), **HiSparse / LoomKV** (host-pinned lossless FP16 KV overflow), **WaveKV** (Haar-DWT multi-scale KV indexing), **DEER**, **AdaMoE**, **EVICT**, **Apex**, **UniVer** (conditional OT tree verification), and **Almond** (CPU/NVMe wake tuning).
