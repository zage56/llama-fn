# Verification & Provenance Manifest (`llama-fn` v1.0.0)

This directory contains the complete, reproducible evidence pack for all v1.0.0 accuracy, throughput, 128K context recall, and lossless-parity measurements reported in [`docs/BENCHMARKS.md`](../BENCHMARKS.md).

---

## 1. Hardware & System Environment

| Component | Specification |
| :--- | :--- |
| **GPU** | **AMD Radeon AI PRO R9700** (`gfx1201`, RDNA4, `32,624 MiB` VRAM) |
| **ROCm / HIP** | `HIP 7.17.26434-0000000` (`GPU_MAX_HW_QUEUES=2`) |
| **CPU** | **2× Intel Xeon Silver 4114** (20 physical cores / 40 threads, Skylake-SP, `governor=performance`) |
| **Host RAM** | **`95,333 MiB`** (`~93.1 GiB`) across 2 NUMA nodes (`node0: 47,003 MB`, `node1: 48,330 MB`, `kernel.numa_balancing=0`, `THP=0`) |
| **Storage (Tier-3)** | **Inland QN450 NVMe SSD** (`931.5 GB`, `O_DIRECT` + `io_uring`) |
| **OS / Kernel** | `Linux 6.8.0-155-generic x86_64` (`glibc 2.39`) |

Full machine-readable dump: [`hardware_manifest.json`](hardware_manifest.json).

---

## 2. Build Flags & Binary Provenance

- **Binary SHA-256 (`engine/build-hip/bin/llama-server`):**
  ```
  cf068c5b2673ef485676c18c87efb9d1dde2f61b2a65892c516c6426c534a62a
  ```
- **CMake Build Flags (verified from `CMakeCache.txt`):**
  - `GGML_HIP=ON`, `AMDGPU_TARGETS=gfx1201`
  - `GGML_NATIVE=OFF`, `GGML_AVX2=ON`, `GGML_AVX512=OFF` (Skylake-SP downclock guard)
  - **Disassembly check (`objdump -d libggml-cpu.so | grep -c zmm`):** **`0`** (zero AVX-512 instructions emitted)

---

## 3. Model & Runtime Configuration

- **Target Model:** `DeepSeek-V4.1-Flash-1214` (`AD-MXFP4`, full native precision — **zero weight quantization downgrades**)
- **Draft Model:** `DSpark-1214` (`-cmoed -ngld 99 --spec-type ngram-cache,draft-dspark --spec-draft-n-max 15`)
- **Context & Batching:** `-c 131072 -np 1 -b 2048 -ub 2048 -ctk f16 -ctv f16 -t 18 --numa distribute`
- **3-Tier Memory Layout:**
  - Tier-1 GPU VRAM MoE Cache: `MOE_CACHE_MIB=12600` (`i384` `LLAMA_MOE_PREFILL_CHUNK=64`, `i398` Tideway exclusive pool)
  - Tier-2 Wired NUMA RAM Cache: `LLAMA_MOE_RAM_MIB=57344` (`LLAMA_MOE_RAM_QUANT=native`, `LLAMA_MOE_RAM_NUMA_MODE=interleave`, `LLAMA_MOE_RAM_HUGEPAGE=0`)
  - Tier-3 NVMe: `LLAMA_MOE_IO_URING=1`, `LLAMA_MOE_CACHE_DIRECT_IO=1`
- **Fast-Preset Flags (`--preset fast`):**
  - `LLAMA_MOE_CACHE_ROUTE_BIAS=0.088`, `LLAMA_MOE_CACHE_RB_ZERO_LAYERS=-2,-1`
  - `LLAMA_MOE_SSD_ASYNC_TAIL=1`, `LLAMA_MOE_SSD_SKIP_MIN_RANK=2`, `LLAMA_MOE_SSD_MASS_TAU=1.01`, `LLAMA_MOE_SSD_ANCHOR_LAYERS=0,1,-2,-1`
  - `LLAMA_MOE_BATCH_CPU_CAP=2`, `LLAMA_MOE_BATCH_SSD_CAP=1`
  - `LLAMA_MOE_PREFILL_SSD_ADAPTIVE=1`, `LLAMA_MOE_PREFILL_SSD_KEEP=0.35`
  - `LLAMA_DEER_ENABLE=1`, `LLAMA_LOOP_RECOVERY=1` (`i306.41`: `window=2048`, `max_period=512`, escalating 6-gram anti-re-entry)
- **Memory Guard:** Launched inside `systemd-run --user -p MemoryMax=76G -p MemorySwapMax=0 -p OOMPolicy=kill`.

---

## 4. Artifact Inventory & Integrity Verification

All raw per-question JSON results, NIAH logs, lossless parity measurements, and server step-latency excerpts are archived in this directory and checksummed in [`SHA256SUMS.txt`](SHA256SUMS.txt):

| File | Contents |
| :--- | :--- |
| [`humaneval.json`](humaneval.json) | All 164 HumanEval items (pass/fail, tokens, tok/s, extracted code, raw traces on misses) |
| [`aime.json`](aime.json) | All 30 AIME 2024 items (`32K` cap, exact numeric match, tokens, tok/s) |
| [`gpqa.json`](gpqa.json) | All 198 GPQA Diamond items (`32K` cap, exact A–D match, tokens, tok/s, raw traces on misses) |
| [`niah_128k.json`](niah_128k.json) | 128K Needle-in-a-Haystack suite (`4K → 118.8K` tokens, pp/tg tok/s, `min_free_vram_mib`, `server_cgroup_swap_delta_mib`) |
| [`lossless_audit.json`](lossless_audit.json) | Teacher-forced KL divergence, Top-1 agreement, and greedy answer parity (`--preset lossless` vs. `--preset fast`) |
| [`hardware_manifest.json`](hardware_manifest.json) | Machine-readable hardware, ROCm, NUMA, CMake flags, `zmm=0`, and binary SHA-256 |
| [`server_timing_excerpts.log`](server_timing_excerpts.log) | Live server `step breakdown`, `draft acceptance`, and `SAM-Decoding` telemetry excerpts |
| [`SUMMARY.md`](SUMMARY.md) | Automated conveyor summary report across HumanEval, AIME 2024, and GPQA Diamond |
| [`SHA256SUMS.txt`](SHA256SUMS.txt) | SHA-256 checksums for every artifact in `docs/credibility/` |

Verify integrity locally:
```bash
cd docs/credibility && sha256sum -c SHA256SUMS.txt
```
