# Changelog

> **Iteration Numbering Convention:** Each distinct optimization or feature carries its own `i###` iteration number. Non-lossy follow-up refinements/bugfixes use `.01`–`.49` (e.g., `i306.41`, `i384.1`, `i401.1`, `i418.2`); lossy iterations strictly use `.5`–`.9` (e.g., `i353.7`, `i357.5`, `i381.5`, `i383.5`, `i395.5`, `i409.5`–`i412.5`).

## Release v1.1.0 (`v1.1`)

### Phase 4 — Wave D1–D3 Exact Decode, Wave P1 Prefill & Wave C1 Context-Limit (`i540`–`i556`, Lossless)
- **`i540`–`i541` — Correctness, Pack Integrity & Race Guards (`D-P0-01..06`, `D-P1-16`):** Literal `<｜deepseek_image｜>` template escape, clean DSpark KV capture guard, SHA-256 1214/1017 pack fingerprint guard, `io_uring` seccomp startup probe, `SCHED_FIFO` yield fix, sync/async Tier-2 mutual exclusion, and E8M0 `0xFF` admission guard.
- **`i544`–`i547` — Wave D1+D2 Exact Decode:** Unfrozen DSpark VRAM cache (`1536 MiB`, `ram_ring`, `poll`, `vram_gov` `LLM_ARCH_DFLASH` fix cutting DSpark H2D `26.6×`: `70.9 GiB → 2.67 GiB`), Engram no-drain alias-safe overlap, Zero-Doorbell all-resident bypass + portable `scripts/almond_wake.sh`, and ROCm `backend_sampling` + GPU `B3` top-2 tree protection (`5/5 --thinking-gate` PASS, `22.51 t/s` mean).
- **`i548`–`i551` — Wave D3 Exact Decode:** `D-P1-13` Token Recycling (`0.00 ms` accepted-transition update) + `EXP-P2-01` Saguaro 2-token cascade; Applied-Math Tideway Eviction Trio (`AM-05` Belady-Hybrid + `AM-01` Kantorovich shadow prices + `AM-10` online EMA diagonal Fisher pinning) + `D15` cold-RAM `B<=4` guard; `SpecFit × SnellContract`, `D-P1-08/20` Renewal Stopping, `UniVer` Conditional OT (`temp > 0`), and `EXP-P2-03` TRT overlap; `ElasticBorrow-4Tier` (`<=64` & `<=128` tok ROCm0 scratch tiers) (`5/5 --thinking-gate` PASS, `23.37–24.13 t/s` mean on `--safe-fast`, `0` stalls).
- **`i552`–`i553` — Wave P1 Exact Prefill:** Exact **CED Causal-Cone Pyramid Tapering** (`LLAMA_CED_CONE_TAPER=1`), **2× Double-Buffered ping-pong `ab_wave`** + `ram_admit_thread` pause on VRAM borrow + `STRATA_KV_GROW_HOLD=1`, and **Persistent 128-Tok Rolling Merkle NVMe Prompt Store** (`LLAMA_CED_MERKLE_SKIP_SWA=1`, 128-tok penultimate boundary alignment, `LLAMA_LAYERED_PREFILL=1`). Live verified **`10.99×`** warm 4K TTFT speedup (`210.3s → 19.14s`, `cache_n=3968`).
- **`i554`–`i556` — Wave C1 Exact Context-Limit (`128K → 1M`):** Exact **2-Stage `cand_sel` Gather (`L24/28/32/36`)** (`LLAMA_DSV41_CAND_SEL_2STAGE=1`, zero-copy `ggml_view_2d` + `ggml_get_rows`), Zero-Discontinuity **`ReWiND` (`W=4096`)** on DSpark + **Segmented `SAM-1M`** (`1,048,576` tokens), **`HiSparse`/`LoomKV`** host-pinned FP16 KV overflow (`>131K` ctx, GPU KV capped `<= 400 MiB`), and **`WaveKV` Haar-DWT** coarse block indexer (`>64K` ctx). Live verified **`26.9×`** cross-reboot warm 12K TTFT speedup (`411.6s → 15.3s`, `41.7 MiB` Merkle save in `73.4 ms`, `free_vram = 1,703 MiB`).
- **Launcher Sanitization & `--preset safe-fast`:** Added `scripts/run_safe_fast.sh` and portable `scripts/almond_wake.sh`, removed all machine-specific paths from `scripts/run_server.sh`, and aligned strict `--preset lossless` to `B<=4` (`LLAMA_SPEC_SAM_NDRAFT=3`) + `DEFER_CPU=4`.

### Phase 1 — Centralized Dynamic VRAM Governor (`i403`–`i408`, Lossless)
- **`i403`–`i405` — Dynamic Prefill ↔ Decode VRAM Handoff (`LLAMA_VRAM_DYNAMIC=1`):** Aliases `-ub 2048` prefill compute scratch inside the MoE cache VRAM buffer and restores full Tier-1 capacity for decode (`MOE_CACHE_MIB=17000` at `128K` ctx boots with `3,940–4,137 MiB` free VRAM vs `420 MiB` free at `12600 MiB` in `v1.0.0`).
- **`i405.1` — Fused 4D `g.gud_bank` & Tiered Prefill Borrow:** Packs `gate/up/down` banks into a single contiguous 4D `gud_bank` so tail slots form a contiguous borrowable slice (`Regime 1 <= 512` tok borrows `2,816 MiB`; `Regime 2 > 512` tok borrows the full prefill slice).
- **`i406`–`i408` — Dynamic DSpark/KV Headroom, Auto-Sizing & Async Prefill Overlap:** Updates `scripts/run_server.sh` VRAM overhead policy for `LLAMA_VRAM_DYNAMIC=1`, caps DSpark `n_ubatch`, and overlaps prefill staging.

### Phase 2 — Fast-Mode Structural Quality Guard (`i409.5`–`i412.5`, `--preset fast` Only)
- **`i409.5` — Structural Risk Table & 5-Regime Automaton (`engine/include/llama-regime.h`):** Classifies vocabulary tokens (`SAFE`/`NORMAL`/`CRITICAL`) and tracks `<think>` / code fence / brace state.
- **`i411.5` — Risk-Aware Batch-Union Protection (`B1`) & CARE Admission (`B2`):** Tightens routing on `CRITICAL` tokens and `t==0` anchors while using cumulative router mass admission.
- **`i412.5` — `LLAMA_QUALITY_GUARD`, `B7` Compositional `DEER` Guard & `B3` Coalesced Speculative Cut (`server-context.cpp`):** Explicitly disabled (`LLAMA_QUALITY_GUARD=0`) on `--preset lossless`; verified `math_exact`, `code_merge_sort`, `niah_4k5`, and direct `hexagon_html` pass with balanced braces and zero stray `</think>`.

### Phase 3 — Lossless Memory, Sync, Mailbox, Co-Occurrence Prefetch & NVMe CED (`i415`–`i419.4`)
- **`i415` / `i415.1` — Whole-Expert `MPOL_BIND` `shard_bind` & Zero-`memcpy` Direct-DMA H2D / Tideway D2H (`llama-moe-cache.cpp`, `run_server.sh`):** Keeps each expert 100% socket-local and registers GPU-local Tier-2 RAM slabs (`hipHostRegister` `0x03`) for direct-DMA H2D and Tideway D2H bypass (`0` page faults, `d2h_skip=0`).
- **`i416` / `i416.1` — Hybrid HIP Spin Wait & HIP-Graph-Safe 1-Warp Coherent Router Mailbox (`ggml-cuda.cu`, `topk-moe.cu`):** Adds bounded user-space `hipStreamQuery`/`hipEventQuery` spin (`GGML_HIP_SPIN_US=2000`) and a 1-warp coherent mapped-memory router mailbox (`LLAMA_ROUTER_MAILBOX=1`, `-3.01 ms/step` sync).
- **`i417` — Router Mailbox Consumer & Online `(token_id, il)` Co-Occurrence Pre-L0 SSD→RAM Prefetcher (`llama-moe-cache.cpp`):** `30 MiB` packed Space-Saving co-occurrence table (`LLAMA_MOE_COOC_PREFETCH=1`) pre-staging likely experts before Layer 0 (`prefetch` `51.38 → 49.51 ms`).
- **`i418` — GPU-Side `ev_layer_inp_written` Overlap for Short `ctx_dft` Batches (`llama-context.cpp`):** Records `ev_layer_inp_written` before logits D2H and uses GPU-side `event_wait` on short DSpark decode/verify batches.
- **`i419.2` — Persistent 2048-Aligned NVMe `CED` Prefix Store (`server-context.cpp`):** Content-addressed NVMe prefix cache (`LLAMA_CED_CACHE_DIR`) with `20.8 ms` cold-server restore (`4,096`-token `niah_4k5` restored with only `368` tail tokens evaluated).
- **`i419.3` / `i419.4` / `i418.1` / `i418.2` — Batched Audit & Verification Fixes:** Fixed `GGML_OP_OFFLOAD_MIN_BATCH=17` (restoring `B<=16` `cpu_map` fast path and lifting warm decode to `32.4–37.7 t/s`), `restore_slot_range` `head[0]` insertion, Tideway `gud_bank` `d2h_compat` & all-bank direct-DMA release guard, `B3` sampler rollback, router mailbox per-split pointer clearing & stream-0 gating, and `g.gud_bank` `+1` `ggml_context` pool sizing (fixing `--preset lossless` boot; verified `3/3 PASS` on strict lossless with `3,942 MiB` free VRAM).

## Release v1.0.0 — Initial Public Release

### Lossless Engine & Architectural Stack (Default / `--preset lossless`)

- **Native `AD-MXFP4` + `DSpark` 128K MoE Inference (`deepseek41`, `dspark`):** Full support for DeepSeek-V4.1-Flash-1214 at `131,072` context with zero weight quantization downgrades.
- **3-Tier Memory Hierarchy (`llama-moe-cache.cpp`):**
  - Tier 1: GPU VRAM MoE expert cache with CRF/LRU eviction and async H2D staging.
  - Tier 2: NUMA-sharded Wired host RAM (`LLAMA_MOE_RAM_QUANT=native`) with `MPOL_PREFERRED` / `MPOL_INTERLEAVE` placement and upfront `MADV_POPULATE_WRITE` pre-faulting.
  - Tier 3: Coalesced `io_uring` + `O_DIRECT` NVMe streaming (`tools/repack_mxfp4_contig.py` optional in-place `ffn_gud_exps` repacker).
- **Two-Phase RAM-First `MUL_MAT_ID` (`ggml-cpu.c`, `llama-moe-cache.cpp`):** Executes Tier-2 RAM-resident experts immediately while overlapping in-flight `io_uring` / `O_DIRECT` reads.
- **Asynchronous `O_DIRECT` Engram Reader (`deepseek41.cpp`):** 4 KiB-aligned coalesced `O_DIRECT` reader overlapping Layer 0 with a 2-way set-associative decoded row cache (`Q5_K`, `MXFP8`, `F8_E4M3`, and generic `to_float` types).
- **`i288` / `i290` — Exact AVX2 MXFP4 Kernel (`quants.c`):** Unsigned-offset (`+12`) 8-block AVX2 MXFP4 dot-product kernel ported from `ds4_mx_kern.inc`.
- **`i299` — `SAM-Decoding` (`speculative.cpp`):** `~0.42 µs` full-128K incremental suffix automaton (`<= 262,144` states, `< 32 MiB`) for pre-DSpark exact-continuation skip and post-DSpark extension.
- **`i303` — `AdapMoE` (`llama-moe-cache.cpp`):** Online utility-skewed non-uniform VRAM slot allocation across layers.
- **`i304` — `LLAMA_DSPARK_GATE` (`speculative.cpp`, `server-context.cpp`):** Online confidence calibration + verify-row wall-time regression for live `E[tok]/ms` draft-width gating.
- **`i306` — Dynamic Loop/Degeneration Watchdog (`server-context.cpp`):** Online sliding-window repetition detector with zero-graph-rebuild exact Top-6 recovery.
  - **`i306.1`:** Widened detection to catch sentence/paragraph loops (`max_period=256`, trailing n-gram repetition + next-token banning).
  - **`i306.2`:** Tightened trailing match to `12-gram >= 4` with `32`-token exact recovery to eliminate false triggers on math/science text.
  - **`i306.41`:** Escalating 6-gram anti-re-entry banning (`16 -> 32 -> 64 -> 128` steps in fast mode, `window=2048`, `max_period=512`, exact SSD recovery capped at `<= 8` tokens); flipped `3/3` looped GPQA truncations from FAIL to PASS.
- **`i309` — `LLAMA_DSPARK_BURST` (`speculative.cpp`):** Confidence-triggered boilerplate burst mode (lowers SAM skip threshold `6 -> 3` and maximizes draft length inside `B <= 16` on high-acceptance streaks).
- **`i310` — `B<=16` Full-Block Chained DSpark (`speculative.cpp`, `llama-graph.cpp`, `llama-moe-cache.cpp`):** Pass-2 (`n_draft=10`) + adaptive Pass-3 (`n_draft=15`), raising `DraftCalib::kPos=15`, `sam_ndraft=15`, `ngram-cache=15`, and `B<=16` MoE fast paths.
- **`i311` — Cross-Request Session SAM (`speculative.cpp`):** Persistent suffix automaton across requests (`append_span`).
- **`i313` — Multi-Token `scan_resist` VRAM Promotion (`llama-moe-cache.cpp`):** Exemption for Wired-RAM experts hit by `>= 2` tokens in `B=2..16` verify batches.
- **`i318` — `B<=16` `DSpark-Tree` Widening + `fork2` Fix (`llama-batch.*`, `llama-kv-cache*.cpp`, `llama-graph.cpp`, `deepseek41.cpp`, `speculative.cpp`):** `uint8_t -> uint16_t` tree visibility masks & `tree_cells[16]` (opt-in `LLAMA_DSPARK_TREE=0` for offloaded MoE, `1` for GPU-resident/dense models).
- **`i319` — Regime-Split `GateCost` (`speculative.cpp`):** Dedicated `gate_cost_fast` (`n_rows >= 5`) with outlier stall guard (`pms > 2000 ms`).
- **`i321` — Sublinear `dc_at(pos)` & Calibrated Pass-2 Unlock (`speculative.cpp`):** Concave marginal verify cost model and calibrated Pass-2 survival gating.
- **`i322` — Zero-SSD RAM->VRAM Promotion Cap (`llama-moe-cache.cpp`):** Raises `exact_fill_max` from `2 -> 8`/step when `no_ssd_fill` guarantees zero SSD I/O.
- **`i352` — `B<=16` Compact `numa_sharded` CPU Path (`ggml-cpu.c`):** Widens the compact multi-token MoE path to `n_tok <= 16`.
- **`i355` — Anchor-Protected VRAM Budgeting (`llama-moe-cache.cpp`):** Unconditional protection for `t==0`, `k==0`, and all multi-token RAM hits.
- **`i358` — Fused Multiplicative `route_bias` Inside `topk_moe_cuda` (`topk-moe.cuh`, `topk-moe.cu`, `fusion.cu`):** Fuses `GGML_OP_MUL` directly into the GPU top-k router kernel (100% bit-identical, eliminates ~480 unfused HIP launches/ubatch, `-5.7 ms/ubatch`; fixed `dispatch_bias` for bias-free MoE architectures).
- **`i359` — Prompt-Cache Eviction Fix (`server-slot-sched.cpp`):** Preserves warm prompt KV prefixes (`f_keep_cur < 0.25f && f_sim_cur < 0.75f`).
- **`i360` — Expanded HIP Graph LRU (`ggml-cuda.cu`):** Raises `MAX_CACHED_GRAPHS` from `160 -> 480` to cover ~6 distinct batch sizes across 82 GPU splits/step.
- **`i363` — Anchor-Weighted Tier-2 RAM Eviction (`llama-moe-cache.cpp`):** Anchor protection (`2.5x` CRF boost, `ref_bit = 2`) in Tier-2 RAM.
- **`i369` — `ctx_dft` GPU Greedy Argmax (`speculative.cpp`):** Uses `GGML_OP_ARGMAX` on `ctx_dft` to skip ~6 MB/step D2H logits copy without touching `ctx_tgt`.
- **`i372` — RAM->VRAM Upload Throttle (`llama-moe-cache.cpp`):** Caps RAM->VRAM promotion (`eff_ub_cap = 4`) to trim upload latency (`5.1 -> 3.6 ms`).
- **`i374` — AVX2 8-Wide Target Argmax (`sampling.cpp`):** Vectorized `greedy_argmax_logits`.
- **`i375.1` — End-to-End `GateCost::lambda()` Draft Overhead Accounting (`speculative.cpp`):** Accounts for draft+sampling overhead in `E[tok]/ms` gating.
- **`i378` — Per-Expert `strata_cache` Reuse on `down_exps` (`ggml-cpu.c`):** Eliminates 80x redundant `strata_pack` calls per CPU expert.
- **`i379` — Token-Reusing `up_exps + gate_exps + swiglu` GPU MMVQ Kernel (`ggml-cuda/mmvq.cu`):** Bit-identical extension of `mul_mat_vec_q_moe_reuse` to fused `up+gate+glu`, deduplicating hot VRAM expert HBM reads across `n_tok = 2..8`.
- **`i380` — Tier-2 Wired RAM Prefill Reuse (`llama-moe-cache.cpp`):** Reuses Tier-2 Wired NUMA RAM experts in `copy_experts()` during large-batch prefill (PCIe H2D instead of NVMe SSD reads).
- **`i382` — SSE Prefill Keepalive (`tools/server/server-context.cpp`):** Switches streaming requests to `text/event-stream` after 2s of prefill and emits `:\n\n` heartbeat pings every `--sse-ping-interval` seconds.
- **`i384` — Execution-Layer Chunked Streaming GPU Prefill (`ggml-backend.cpp`, `mmq.cu`, `quantize.cu`, `llama-context.cpp`):** `K=64` expert chunking (`LLAMA_MOE_PREFILL_CHUNK=64`) for offloaded prefill `MUL_MAT_ID` weights, reclaiming `2,048 MiB` of VRAM at `-ub 2048` (`MOE_CACHE_MIB: 10,600 -> 12,600 MiB`).
  - **`i384.1`:** Per-position `dc_at(pos_k)` Pass-2/3 `GateCost` survival gating, `io_uring` error-path CQE drain/ring tainting, `async_pop_state` mutex sync, `adap_k_keep_cpu` post-renorm cleanup, and multi-card ROCm VRAM auto-detection.
  - **`i384.2`:** Gated `use_chunk` on `!sched->callback_eval && i == split->i_start`, checked `callback_copy()` return value, and fixed `ci_lap(1)` / profile guard (`stats.n_gen > 0`) / SSE keepalive null guard.
- **`i391` — R9700 (`gfx1201`) & Dual-Socket NUMA Runtime Tuning (`scripts/run_server.sh`):** AMD-gated `GPU_MAX_HW_QUEUES=2`, `THREADS = PHYS_CORES - 2`, `LLAMA_MOE_RAM_NUMA_MODE=interleave`, and `LLAMA_MOE_RAM_HUGEPAGE=0` (prevents `lock_mm_and_find_vma` compaction livelocks during long `O_DIRECT` runs).
- **`i392` — DSpark `GateCost` Floor & Fast-Split Controls (`common/speculative.cpp`):** Runtime env controls `LLAMA_DSPARK_GATE_MIN_DC`, `LLAMA_DSPARK_GATE_MIN_THR`, and `LLAMA_DSPARK_GATE_NO_FAST_SPLIT`.
- **`i396` — Per-Request Step-Latency Profiler (`ggml-backend.h`, `ggml-backend.cpp`, `server-context.cpp`):** `ggml_backend_sched_pop_profile()` / `reset_profile()` and per-request `step breakdown` logging (`LLAMA_STEP_PROFILE=1`).
- **`i397` — Shifted-PAVA Isotonic `EVICT` Truncator (`common/speculative.cpp`, opt-in OFF):** `LLAMA_DSPARK_EVICT_PAVA=1` monotonic step-floor renewal-reward truncator.
- **`i397.1` — `Heavy-CSA2-Verify` Gateway (`tools/heavy_csa2_verify_gateway.py`):** Single-slot `-np 1 --cache-ram 1024` 4-branch orthogonal voter with `-I -S` rlimit sandbox, anti-sycophancy arbitration, and Bearer API-key auth.
- **`i398` — Tideway Exclusive VRAM+RAM Pool & Async D2H Victim Writeback (`llama-moe-cache.cpp`, `run_server.sh` — DEFAULT ON):** Converts Tier-1 VRAM + Tier-2 Wired RAM into an exclusive `73.9 GiB` pool via lazy RAM slot reclamation plus a dedicated 6-slot pinned `ram_d2h_ring` + reaper thread (`20.51 -> 24.28 t/s` Timed-4, `+18.4%`, cutting `cpu_moe` `68.2 -> 36.8 ms/step`).
  - **`i398.1`:** Pinning/reclamation refinement on warm pool promotion.
  - **`i398.2`:** Checked `ggml_backend_event_new` in `ram_d2h_ring::init()`, gated `has_exact_layers` on `any_sg`, pinned deferred `min_t > 0` RAM slots under `LLAMA_MOE_ACCEPTED_COMMIT=1`, and gated `O(L^2)` `sync_route_bias` group scans on cross-layer evictions.
- **`i401` — Fused Dual `up+gate` MXFP4 CPU Chunk Dispatch (`ggml/src/ggml-cpu/ggml-cpu.c`):** Single-atomic-chunk dispatch executing paired `up` + `gate` MXFP4 rows back-to-back while `strata_cache` activations stay hot in L1d (`cpu_moe` down to `28.4–32.9 ms/step`).
  - **`i401.1`:** Widened `ggml_cpu_try_fuse_ops` from `ne[1] <= 8 / <= 256` to `<= 16 / <= 512`, unlocking `i401` dual chunking + `gate+up` fusion for chained `n_tok=9..16` DSpark batches.
- **`i402` — Portability & Hardware Parameterization (`llama-moe-cache.cpp`, `speculative.cpp`, `ggml-backend.cpp`, `scripts/run_server.sh`):** Added negative/relative layer index support (`-2,-1`, `0,1,-2,-1`), AMD-gated `GPU_MAX_HW_QUEUES`, and tunable env vars `MOE_OVERHEAD_MIB`, `DSPARK_RAM_MIB`, `LLAMA_MOE_PREFILL_SSD_KEEP_MID/HIGH`, `LLAMA_MOE_PREFILL_MIN_TOK/MIB`, `LLAMA_DSPARK_DRAFT_OH_MS`, `LLAMA_DSPARK_DC_EXP`, `LLAMA_DSPARK_LOW_DC_MS`, and `LLAMA_DSPARK_BURST_EMA`.
- **Experimental Opt-In Tuning (Defaulted OFF after A/B testing):**
  - `i385` (`LLAMA_MOE_CED_QUOTAS`, `LLAMA_MOE_RAM_HUGETLB`), `i386` (`LLAMA_DSV41_ENGRAM_L1_ONLY`), `i387` (`GGML_CUDA_RDNA4_MMVQ_MAX`), `i388` (`LLAMA_CPU_NUMA_NO_REMOTE`), `i389` (`GGML_SCHED_NO_DRAIN_SYNC`), `i390` (`LLAMA_MOE_PINNED_META`), `i393` (`LLAMA_MOE_CACHE_RAM_BIAS`), `i394` (`LLAMA_MOE_ACCEPTED_COMMIT`), `i399` (`LLAMA_MOE_APEX_PART`).

### Opt-In Fast / Lossy-Routed Stack (`--preset fast`, `.5`–`.9` Iterations)

- **`i301.5` — `DEER` Dynamic Early Exit in Reasoning (`server-context.cpp`):** Monitors `<think>` closure confidence for early exit (`LLAMA_DEER_ENABLE`).
- **`i305.5` — `LLAMA_SINK_REJECT` (`server-context.cpp`, opt-in OFF):** Model-gated (`deepseek41` only) attention-sink token rejection.
- **`i307.5` — `LLAMA_PHASE_ROUTING` (`server-context.cpp`, opt-in OFF):** Dynamic `<think>` / code / answer phase routing profiles.
- **`i308.5` — `LLAMA_MOE_DYNAMIC_SG` (`llama-moe-cache.cpp`, opt-in OFF):** Dynamic Super-Graph layer promotion.
- **`i312.5` — `LLAMA_MOE_BATCH_CPU_CAP` (`llama-moe-cache.cpp`):** Per-layer CPU/SSD expert budget cap during speculative verification.
- **`i316.5` — Cache-Aware `ROUTE_BIAS` & Anchor Protection (`llama-moe-cache.cpp`):** Nudges MoE router toward VRAM-resident experts (`0.088`) while keeping final anchor layers (`-2,-1`) exact (`0.000`).
- **`i317.5` — Margin-Gated `AdaMoE` Adaptive-K (`llama-moe-cache.cpp`, opt-in OFF):** Cumulative-mass dynamic Top-K (`LLAMA_MOE_ADAP_K_ENABLE`).
- **`i320.5` — DSpark-Confidence-Gated Tiered Routing (`server-context.cpp`, `llama-moe-cache.cpp`, opt-in OFF):** Per-step `route_profile` switching based on draft confidence.
- **`i353.7` — Contribution-Aware MXFP4 `down_rms` Scoring (`llama-moe-cache.cpp`):** Lazy RAM-only `e8m0` `down_rms` scaling (zero SSD reads) for tail budgeting.
- **`i357.5` — `ZERO_BYPASS` Single-Miss Elimination (`llama-moe-cache.cpp`):** Skips 1 single-token `draft_only` tail miss with L1 weight renormalization (`-20 ms/ubatch`).
- **`i361.5` — `ZERO_BYPASS` Dual-Miss Extension (`llama-moe-cache.cpp`):** Extends `ZERO_BYPASS` to 2 `draft_only` tail misses (`min_rank >= 2/3`).
- **`i381.5` — Dynamic Prefill SSD-Tail Pruning (`llama-moe-cache.cpp`, `llama-context.cpp`):** Retains 100% of anchor layers (`0,1,-2,-1`), Tier-1 VRAM, Tier-2 RAM, and top fraction (`LLAMA_MOE_PREFILL_SSD_KEEP`) of Tier-3 SSD experts during large-batch prefill.
- **`i383.5` — Prompt-Length-Adaptive Prefill SSD Pruning (`llama-moe-cache.cpp`):** Keeps `1.0` (exact) on `<= 256`-token multi-turn deltas, `0.65` (`LLAMA_MOE_PREFILL_SSD_KEEP_MID`) on `<= 2K`, `0.45` (`LLAMA_MOE_PREFILL_SSD_KEEP_HIGH`) on `<= 8K`, and floor `LLAMA_MOE_PREFILL_SSD_KEEP` on `> 8K` prompts.
- **`i395.5` — Commitment-Weighted Selection (`llama-moe-cache.cpp`, `speculative.cpp`, disabled by default):** Disabled (`LLAMA_MOE_COMMIT_WEIGHT=0`) after HumanEval showed `-4.4 pp` non-truncated accuracy regression.

### Release Hygiene & Preset Isolation

- **Strict Preset Isolation (`scripts/run_lossless.sh`, `scripts/run_fast.sh`, `scripts/run_server.sh`):** Cleanly separated Strict Lossless (explicitly zeroing all lossy flags) from Opt-In Fast (`--preset fast`), removed redundant `LLAMA_MOE_CACHE_EXACT_LAYERS=0..39` export, and added startup mode banners.
- **Portable Hardware Auto-Detection (`scripts/run_server.sh`):** Automatic VRAM (`sysfs` / `nvidia-smi`), `MemAvailable`, physical core (`lscpu`), and multi-NUMA (`/sys/devices/system/node/node1`) detection, with opt-in `LLAMA_API_KEY`.
- **Safe NUMA & RAM Pre-Faulting (`llama-moe-cache.cpp`):** Gated multi-NUMA `mbind` on `node1` presence and added clean `ENOMEM` recovery during `MADV_POPULATE_WRITE`.

### Attributions & Upstream Credits

- **[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp):** Base inference engine, GGUF format, HIP/CUDA/CPU backends, and mainline PR `#29887` (`deepseek41` / `dspark` architecture support).
- **[`Niko1221/Strata`](https://github.com/Niko1221/Strata) & [`musicurgy/delta-inference-engine`](https://github.com/musicurgy/delta-inference-engine):** Exact AVX2 MXFP4 dot-product kernel (`i288`/`i290`, `ds4_mx_kern.inc` unsigned `+12` offset), `i304` (`LLAMA_DSPARK_GATE`), and `i305.5` (`LLAMA_SINK_REJECT`).
- **[`Afterglow231/Tideway`](https://github.com/Afterglow231/Tideway):** Exclusive Tier-1 VRAM + Tier-2 Wired RAM pool and async D2H victim writeback architecture (`i398` / `i398.1` / `i398.2`).
- **DeepSeek-AI & Unsloth:** `DeepSeek-V4.1-Flash-1214`, `DSpark-1214`, and `AD-MXFP4` / `UD-Q4_K_XL` GGUF ecosystem.
- **SAM-Decoding:** Suffix-automaton draft acceleration (`i299` / `i311`).
- **AdapMoE:** Non-uniform layer-wise VRAM expert cache allocation (`i303`).
- **DEER:** Dynamic Early Exit in Reasoning (`i301.5`).
- **AdaMoE:** Margin-gated adaptive-K (`i317.5`).
- **EVICT & Apex:** Shifted-PAVA isotonic truncator (`i397`) and token-load CPU‖GPU partitioner (`i399`).
