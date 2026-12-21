# Architecture Overview

`llama-fn` combines a 3-tier tiered-memory MoE execution engine with lossless speculative decoding and optional, tunable fast-path heuristics. This document details the core subsystems implemented in `engine/`.

---

## 1. 3-Tier Memory Hierarchy

Large MoE models (such as DeepSeek-V4.1-Flash-1214 in native `AD-MXFP4`) exceed single-GPU VRAM and often exceed single-socket DRAM working-set budgets once a `128K` KV cache and dense layers are resident. `llama-fn` partitions expert weights across three strictly disjoint tiers (`engine/src/llama-moe-cache.cpp`):

1. **Tier 1 — GPU VRAM MoE Cache (`--moe-cache-mib`)**
   - Holds the hottest expert slices per cache group on GPU using CRF/LRU replacement with batch-generation protection (`fill_gen`) and asynchronous H2D staging (`GGML_SCHED_PINNED_H2D`).
   - Dense attention, shared experts (`shexp`), routers (`prec_policy` F32), and KV cache remain GPU-resident (`-ngl 99`).

2. **Tier 2 — NUMA-Sharded Wired Host RAM (`LLAMA_MOE_RAM_MIB`)**
   - Strictly disjoint from Tier 1: promoting an expert to VRAM releases its Tier-2 RAM slot; cold SSD misses admit into Tier-2 RAM asynchronously.
   - Configured with `LLAMA_MOE_RAM_QUANT=native` (zero weight quantization downgrades).
   - **Multi-NUMA Sharding (`LLAMA_MOE_RAM_NUMA=1`):** When `/sys/devices/system/node/node1` exists, arenas are `mmap`-allocated, bound across NUMA nodes via `mbind(..., MPOL_PREFERRED)` (`shard` mode, splitting slots between node 0 and node 1) or `MPOL_INTERLEAVE`, and pre-faulted up front with `MADV_POPULATE_WRITE` (with clean `ENOMEM` fallback and `MADV_NOHUGEPAGE` by default to prevent synchronous THP `compact_zone` stalls during `O_DIRECT` I/O).
   - Exact-layer cache groups are prioritized first so exact anchor layers can fit 100% in Wired RAM once warm.

3. **Tier 3 — `O_DIRECT` + `io_uring` NVMe Streaming (`LLAMA_MOE_IO_URING=1`, `LLAMA_MOE_CACHE_DIRECT_IO=1`)**
   - Cold misses and VRAM staging reads bypass the Linux OS page cache via `O_RDONLY | O_DIRECT` and batched `io_uring` submission rings (`read_batch_to_host`).
   - With optional `tools/repack_mxfp4_contig.py` (`ffn_gud_exps`), `[gate, up, down]` weights for each expert reside in one contiguous, 4 KiB-aligned stripe (`18.8 MB` for DeepSeek-V4.1 MXFP4), collapsing 3 random seeks into 1 `O_DIRECT` read.

```
Token Router ──► Tier 1: GPU VRAM Cache (AdapMoE non-uniform slots)
                    │ miss
                    ▼
                 Tier 2: NUMA-Sharded Wired RAM (Two-Phase RAM-First MUL_MAT_ID)
                    │ miss (or in-flight)
                    ▼
                 Tier 3: NVMe SSD (O_DIRECT + io_uring coalesced batch reads)
```

---

## 2. Two-Phase RAM-First `MUL_MAT_ID` & Exact AVX2 MXFP4 Kernel

### Two-Phase RAM-First Execution

Implemented across `engine/ggml/src/ggml-cpu/ggml-cpu.c` (`ggml_mmid_prepare_ram_phases`, `ggml_cpu_mmid_set_ram_hook`) and `engine/src/llama-moe-cache.cpp` (`ram_hook_is_inflight`, `ram_hook_wait_slots`):

- Before computing a CPU `GGML_OP_MUL_MAT_ID` batch, `ggml_mmid_prepare_ram_phases` queries `ram_hook_is_inflight` for each active expert slot:
  - **Phase 1:** Experts already resident in Tier-2 Wired RAM (`inflight == 0`) execute immediately on CPU threads without stalling.
  - **Phase 2:** Any expert whose `io_uring` / `O_DIRECT` admission is still in flight (`inflight != 0`) is deferred until Phase 1 finishes, then synchronized via `ram_hook_wait_slots` (`reap_populate_ram_async` + slot wait).
- This overlaps CPU GEMV computation of resident experts with NVMe I/O for cold misses.

### AVX2 MXFP4 Kernel (`ds4_mx_kern.inc` Port)

Implemented in `engine/ggml/src/ggml-cpu/arch/x86/quants.c` (`ggml_vec_dot_mxfp4_q8_0_strata_pack` and `GGML_MXFP4_STRATA_STEP`):

- Uses an unsigned-offset (`+12`) 8-block (`256`-element) AVX2 layout with pre-unpacked FP32 activation scales, a precomputed E8M0 LUT (`s_mxfp4_e8[256]`), and `-12 * sum(y_qs)` integer bias corrections.
- Eliminates per-block `vpsignb` instructions and folds 8 blocks into a 3-instruction `vphaddd` tree + single `vfmadd231ps` with 2-row unrolling and prefetching — **100% mathematically exact**.

---

## 3. Asynchronous `O_DIRECT` Engram Reader (`Q5_K` / `MXFP8` / `F8_E4M3`)

Implemented in `engine/src/models/deepseek41.cpp` (`dsv41_engram_reader`):

- Engram tables (`per_layer_tok_embd`) are skipped from host `mmap` (`TENSOR_SKIP`) and read on demand via an 8-worker `O_DIRECT` pool (`LLAMA_ENGRAM_ODIRECT=1`, default ON).
- Supports `Q5_K` (and any type with `to_float` aligned to `ple_head_dim`), `MXFP8` (`33 B` per 32-element group), and `F8_E4M3`.
- **Execution timeline:**
  1. `begin_read()` is triggered at `t = 0.0 ms` inside `set_input()`, checking an in-memory **2-way set-associative decoded-row cache** (`LLAMA_ENGRAM_CACHE_MIB`, default `256 MiB`).
  2. Unique cache misses are sorted and coalesced into 4 KiB-aligned `O_DIRECT` chunks (`<= 64 KiB` each), overlapping NVMe reads underneath Layer 0 attention.
  3. `copy_module_to()` waits for workers, copies decoded `FP32` rows, and updates the 2-way LRU cache with zero OS page-cache pollution.

---

## 4. Speculative Decoding Pipeline (Lossless)

### `SAM-Decoding` (Full-128K Incremental Suffix Automaton)

Implemented in `engine/common/speculative.cpp` (`dsv41_sam`, `LLAMA_SPEC_SAM=1`):

- Maintains an `O(1)`-amortized incremental suffix automaton over up to `131,072` tokens (`<= 262,144` states) using compact inline transitions (`k0/v0`, `k1/v1`) plus an overflow map (`< 32 MiB` total memory), achieving `~0.42 µs` lookups across the full 128K context.
- **Two integration points:**
  - **Pre-DSpark Exact-Continuation Skip:** When an exact suffix match of length `>= LLAMA_SPEC_SAM_SKIP_L` (default `6`) is found, drafts up to `LLAMA_SPEC_SAM_NDRAFT` (default `15`) tokens directly without invoking the draft model.
  - **Post-DSpark Suffix Extension:** When DSpark produces fewer than `15` tokens, extends the draft sequence using the full-128K suffix automaton (falling back to a 4096-token exact suffix scan if `LLAMA_SPEC_SAM=0`).

### `DSpark` 2-Pass & Live `E[tok]/ms` Draft-Width Gate (`LLAMA_DSPARK_GATE`)

Implemented in `engine/common/speculative.cpp` (`DraftCalib`, `GateCost`) and `engine/tools/server/server-context.cpp`:

- **`LLAMA_DSPARK_2PASS=1`:** Runs a second DSpark block pass when draft confidence exceeds `LLAMA_DSPARK_2PASS_THRESH` (`0.42` in `run_server.sh`, `0.40` engine default), extending chained drafts up to `15` tokens (`B <= 16`).
- **`LLAMA_DSPARK_GATE=1`:**
  - `DraftCalib` performs online per-position, per-confidence-bin calibration (`15` positions × `8` bins) of DSpark's sigmoid confidence head from real target acceptance outcomes.
  - `GateCost` maintains an exponential-decay linear regression of target verification wall-time (`verify_ms`) vs. batch row count to estimate the marginal verify-row cost `lambda * delta_c` (in `E[tok]/ms`).
  - At every step, drafts are truncated at the exact prefix length `k` where calibrated acceptance probability falls below the marginal cost of verifying one additional row.
- **`LLAMA_DSPARK_BURST=1` (`i309` Boilerplate Burst Mode):**
  - 100% lossless confidence-triggered burst mode: when a sequence's rolling acceptance EMA reaches `>= LLAMA_DSPARK_BURST_EMA` (`2.8` tokens/step, e.g., structured code, HTML/JSON, boilerplate), lowers the SAM Point-A skip threshold from `6 -> 3` and maximizes draft length inside `B <= 16` without ever altering target logits.

---

## 5. `AdapMoE` Online Non-Uniform VRAM Allocation (`i303`)

Implemented in `engine/src/llama-moe-cache.cpp` (`LLAMA_MOE_ADAP_ALLOC=1`):

- Instead of statically splitting a cache group's VRAM slots uniformly (`capacity / n_layers`), `AdapMoE` tracks per-layer `miss_cnt`, `weak_hit_cnt`, and `hit_cnt` over a sliding step window (`LLAMA_MOE_ADAP_ALLOC_WINDOW`, default `64`).
- Periodically rebalances target VRAM slot budgets per layer within `[LLAMA_MOE_ADAP_ALLOC_MIN_SLOTS, LLAMA_MOE_ADAP_ALLOC_MAX_SLOTS]` (`8..96` by default) proportional to layer cache-miss pressure, migrating under-utilized slots to high-churn layers without altering router outputs (100% lossless).

---

## 6. Opt-In Fast / Lossy-Routed Stack (`scripts/run_fast.sh`)

All lossy optimizations are **off by default** in `run_lossless.sh` and enabled together in `run_fast.sh`. `server-context.cpp` logs `=== ENGINE MODE: STRICT LOSSLESS ===` vs. `=== ENGINE MODE: LOSSY-OPTIMIZED (...) ===` on startup.

| Feature | Mechanism & Safeguards |
| :--- | :--- |
| **Cache-Aware Route Bias (`i316.5` `ROUTE_BIAS`)** | Applies multiplicative `1 + alpha` (`LLAMA_MOE_CACHE_ROUTE_BIAS=0.088`) bias toward VRAM-resident experts during routing to boost VRAM hit rates. **Final-layer protection:** `LLAMA_MOE_CACHE_RB_ZERO_LAYERS=-2,-1` forces zero bias (`alpha = 0`) on the last two layers to protect output logit fidelity. |
| **Async Non-Blocking SSD Tail (`LLAMA_MOE_SSD_ASYNC_TAIL`)** | Executes 100% of VRAM and Wired RAM hits synchronously, while skipping cold SSD misses with rank `>= LLAMA_MOE_SSD_SKIP_MIN_RANK` (`2`) and relative weight `< LLAMA_MOE_SSD_MASS_TAU` (`1.01`) on non-anchor layers (`LLAMA_MOE_SSD_ANCHOR_LAYERS=0,1,-2,-1`), enqueuing skipped experts for background RAM admission. |
| **Dynamic Early Exit in Reasoning (`i301.5` `DEER`)** | Monitors `<think>` reasoning blocks once `LLAMA_DEER_MIN_THINK` (`160`) tokens have been generated. At reasoning transition markers (`\nwait`, `\nalternatively`, `\nhmm`, `let me double`, etc.) separated by `LLAMA_DEER_COOLDOWN` (`48`) tokens, probes `</think>` probability; when `P(</think>) >= LLAMA_DEER_LAMBDA` (`0.95`) for `LLAMA_DEER_CONSEC` (`1`) consecutive checks, exits thinking early and transitions to the final answer. |
| **Dynamic Loop Recovery (`i306` / `i306.41` `LLAMA_LOOP_RECOVERY`)** | Online sliding-window repetition watchdog (`window=2048`, `max_period=512`, `period=1..512` + trailing `12-gram >= 4`). On trigger, caps slow exact Top-6 SSD recovery at `<= 8` tokens (~1.5s) while escalating **6-gram anti-re-entry banning** (`16 -> 32 -> 64 -> 128` steps) in fast mode so greedy `T=0` cannot snap back into paragraph loops. |
| **Optional: Dynamic Phase Routing (`i307.5` `LLAMA_PHASE_ROUTING`)** | Opt-in (`0` by default in `run_fast.sh`): tracks `<think>` / `</think>` and code/math fences (` ``` ` / `\boxed{`) per slot to modulate route bias across reasoning vs. final-answer/code phases. |
| **Optional: Dynamic Zero-Sync Layer Promotion (`i308.5` `LLAMA_MOE_DYNAMIC_SG`)** | Opt-in (`0` by default in `run_fast.sh`): monitors per-layer VRAM hit rates across `AdapMoE` windows; promotes non-anchor layers sustaining `>= 98.5%` hit rate for 2 consecutive windows to zero-sync GPU execution and demotes immediately below `94%`, inside code/math blocks, during loop recovery, or on prefill (`n_tok > 8`). |
| **Optional: Margin-Gated Adaptive-K (`i317.5` `LLAMA_MOE_ADAP_K_ENABLE`)** | Opt-in (`0` by default in `run_fast.sh`) decode expert pruning (`K = 3..6`) when routing spread `(w_max - w_min) / w_max < 0.55`, with exact L1 renormalization (`<= 2.0x` clamp) on surviving weights. |
| **Optional: Attention-Sink / Noise-Cascade Guard (`i305.5` `LLAMA_SINK_REJECT`)** | Opt-in (`0` by default in `run_fast.sh`; e.g., `85000`): tracks extreme attention-sink activation magnitudes and performs in-pass speculative draft cuts or checkpoint rollbacks with alternate token sampling. **Strictly model-gated** in `server-context.cpp` to `general.architecture == "deepseek41"` (automatically disabled on other architectures). |
| **Niche: DSpark Markov Tree (`i300` `LLAMA_DSPARK_TREE`)** | Batched width `<= 4` Markov tree rollout (`5x11` tree telemetry). Designed for **GPU-resident or dense models** where tree verification rows are cheap; **disabled (`0`) by default** for Tier-2 RAM/NVMe MoE offloading where extra verify rows amplify CPU/SSD expert traffic. |

---

## 7. Tideway Exclusive VRAM+RAM Pool (`i398`) & Dual-Chunk CPU MXFP4 (`i401`)

- **Tideway Exclusive Pool (`i398` / `i398.1` / `i398.2`):** Converts Tier-1 GPU VRAM (`12.6–17.9 GiB`) and Tier-2 Wired NUMA RAM (`56–60 GiB`) from an inclusive cache into an **exclusive `70–74 GiB` aggregate pool**. When an expert is promoted from RAM to VRAM, its RAM slot is reclaimed lazily after pinned H2D staging (`g.ram.release()`); when a VRAM-only victim is evicted, a dedicated 6-slot pinned `ram_d2h_ring` + background reaper thread asynchronously writes it back to RAM (`~1.5 ms` D2H vs. `5.88 ms` NVMe fault).
- **Fused Dual `up+gate` MXFP4 CPU Dispatch (`i401` / `i401.1`):** Dispatches paired `up_exps` + `gate_exps` MXFP4 rows back-to-back inside a single atomic work chunk while `strata_cache` packed activations remain hot in L1d, with `ggml_cpu_try_fuse_ops` widened to `ne[1] <= 16 / <= 512` to cover chained `B <= 16` DSpark batches (`cpu_moe` reduced to `28–33 ms/step`).
- **Execution-Layer Chunked Streaming GPU Prefill (`i384` / `i384.2`):** Chunks offloaded prefill `MUL_MAT_ID` host weights to `K = 64` experts (`LLAMA_MOE_PREFILL_CHUNK=64`), reclaiming `~2.0 GiB` of VRAM at `-ub 2048` without altering `cgraph` topology or invalidating HIP graphs.
