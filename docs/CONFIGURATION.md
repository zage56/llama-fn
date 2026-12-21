# Configuration & Environment Reference

All presets are managed via `scripts/run_server.sh` (`--preset lossless` via `scripts/run_lossless.sh`, or `--preset fast` via `scripts/run_fast.sh`). Every environment variable below can be overridden before invoking the launcher scripts.

---

## 1. Strict Lossless (Enabled by Default in `run_lossless.sh`)

These settings preserve exact mathematical routing and native weight precision (`=== ENGINE MODE: STRICT LOSSLESS ===`).

| Variable | Default (`run_lossless.sh`) | Engine Default | Description |
| :--- | :--- | :--- | :--- |
| `LLAMA_MOE_RAM_QUANT` | `native` | `native` | Tier-2 Wired RAM storage format (`native` = zero weight quantization downgrades). |
| `LLAMA_MOE_RAM_NUMA` | Auto (`1` if multi-NUMA) | Auto (`1` if `node1` exists) | Enables NUMA-sharded `mbind` allocation across host sockets. |
| `LLAMA_MOE_IO_URING` | `1` | `1` | Enables Linux `io_uring` asynchronous batched reads for Tier-3 NVMe. |
| `LLAMA_MOE_CACHE_DIRECT_IO` | `1` | `1` | Opens model shards with `O_DIRECT` for MoE expert streaming (zero OS page-cache pollution). |
| `LLAMA_MOE_ASYNC_POPULATE` | `1` | `1` | Non-blocking `io_uring` Tier-2 RAM population paired with Two-Phase RAM-First `MUL_MAT_ID`. |
| `LLAMA_MOE_CACHE_LOOKAHEAD` | `0` | `0` | Cross-layer expert prediction lookahead (`0` = disabled). |
| `LLAMA_DRAFT_MLOCK` | `0` | `0` | Lock draft model pages in RAM via `mlock` (`0` = disabled). |
| `LLAMA_DSPARK_MOE_CACHE_MIB` | `1200` | — | GPU MoE cache budget (MiB) reserved for the DSpark draft model. |
| `LLAMA_DSPARK_MOE_CACHE_CPU_SHARE` | `0.98` | — | Fraction of DSpark MoE cache misses dispatched on CPU. |
| `LLAMA_SPEC_SAM` | `1` | `1` | Enables full-128K incremental suffix automaton (`SAM-Decoding`). |
| `LLAMA_SPEC_SAM_SKIP_L` | `6` | `6` (clamped `3..64`) | Minimum SAM suffix match length to skip DSpark and draft directly. |
| `LLAMA_SPEC_SAM_NDRAFT` | `15` | `15` (clamped `1..16`) | Maximum tokens drafted/extended by SAM per step. |
| `LLAMA_DSPARK_2PASS` | `1` | `0` | Enables 2-pass DSpark block drafting when confidence exceeds threshold. |
| `LLAMA_DSPARK_2PASS_THRESH` | `0.42` | `0.40` | Confidence threshold (`0.0..1.0`) triggering the second DSpark draft pass. |
| `LLAMA_DSPARK_GATE` | `1` | `0` | Enables live `E[tok]/ms` marginal verify-cost draft-width gate (requires confidence head). |
| `LLAMA_DSPARK_BURST` | `1` | `0` | Enables confidence-triggered boilerplate burst mode (`i309`, 100% lossless): lowers SAM skip threshold (`6 -> 3`) and boosts draft aggressiveness inside `B <= 16` on high-acceptance streaks. |
| `LLAMA_MOE_ADAP_ALLOC` | `1` | `0` | Enables `AdapMoE` online utility-skewed non-uniform VRAM slot allocation. |
| `LLAMA_ENGRAM_ODIRECT` | `1` (engine default) | `1` | Asynchronous 4 KiB-aligned `O_DIRECT` Engram table reader (`Q5_K`, `MXFP8`, `F8_E4M3`). |
| `LLAMA_ENGRAM_CACHE_MIB` | `256` (engine default) | `256` | Size (MiB) of the lossless 2-way set-associative decoded Engram row cache. |
| `LLAMA_MOE_CACHE_EXACT_LAYERS` | unset (`""`) | — | Leave unset when `SG_SHARE=0.0` (only set when Super-Graph sharing is enabled). |
| `LLAMA_MOE_CACHE_SG_SHARE` | `0.0` | `0.0` | Super-Graph layer share (`0.0` = disabled in lossless mode). |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY` | `0` | `0` | Disables CUDA/HIP unified memory to keep VRAM allocations deterministic. |
| `GGML_CUDA_GRAPH_CHUNK_SIZE` | `0` | — | Disables graph chunking (`0`). |
| `GGML_CUDA_GRAPH_OPT` | `1` | — | Enables CUDA/HIP graph optimization passes. |

*Explicitly zeroed in `run_lossless.sh`:* `LLAMA_MOE_CACHE_ROUTE_BIAS=0`, `LLAMA_MOE_SSD_ASYNC_TAIL=0`, `LLAMA_MOE_ADAP_K_ENABLE=0`, `LLAMA_DEER_ENABLE=0`, `LLAMA_SINK_REJECT=0`, `LLAMA_LOOP_RECOVERY=0`, `LLAMA_PHASE_ROUTING=0`, `LLAMA_MOE_DYNAMIC_SG=0`.

---

## 2. Opt-In Fast / Lossy-Routed (Enabled in `run_fast.sh`)

These settings trade minor, bounded routing/reasoning approximations for maximum throughput (`=== ENGINE MODE: LOSSY-OPTIMIZED (...) ===`).

| Variable | Default (`run_fast.sh`) | Engine Default | Accuracy & Behavior Notes |
| :--- | :--- | :--- | :--- |
| `LLAMA_MOE_CACHE_ROUTE_BIAS` | `0.088` | `0.0` | Adds multiplicative routing bias (`1 + alpha`) toward VRAM-resident experts. |
| `LLAMA_MOE_CACHE_RB_ZERO_LAYERS` | `-2,-1` | none | Forces `alpha = 0` route bias on final anchor layers (negative relative indices work on any model depth). |
| `LLAMA_MOE_SSD_ASYNC_TAIL` | `1` | `0` | Skips low-weight cold SSD misses on non-anchor layers and admits them asynchronously into Tier-2 RAM. All VRAM and RAM hits still execute 100%. |
| `LLAMA_MOE_SSD_SKIP_MIN_RANK` | `2` | `1` | Minimum router rank (`0`-indexed) eligible for async SSD tail skipping on non-anchor layers. |
| `LLAMA_MOE_SSD_MASS_TAU` | `1.01` | `0.22` | Relative weight threshold (`w / w_max`) below which cold SSD misses at `rank >= min_rank` are skipped on non-anchor layers. |
| `LLAMA_MOE_SSD_ANCHOR_LAYERS` | `0,1,-2,-1` | none | Anchor layers where async SSD tail skipping, Dynamic SG, and Adaptive-K pruning are disabled (`100%` exact execution). |
| `LLAMA_MOE_ADAP_K_ENABLE` | `0` | `0` | Optional Margin-Gated Adaptive-K (`i317.5`), reducing decode expert count from `6` down to `3..6` when routing weights lack a sharp winner, with exact L1 renormalization of surviving weights. |
| `LLAMA_MOE_ADAP_K_MIN` | `3` | `3` | Minimum active experts `K` retained per token by Adaptive-K. |
| `LLAMA_MOE_ADAP_TAU_SHARP` | `0.55` | `0.55` | Spread threshold `(w_max - w_min) / w_max`; below this value, `K` scales proportionally between `adap_k_min` and `n_used`. |
| `LLAMA_DEER_ENABLE` | `1` | `0` | Enables `DEER` (`i301`) dynamic early exit from `<think>` reasoning blocks at transition markers when `P(</think>) >= lambda`. Shortens long reasoning chains; disable for tasks requiring exhaustive chain-of-thought. |
| `LLAMA_DEER_MIN_THINK` | `160` (engine default) | `160` | Minimum reasoning tokens generated before DEER probing activates. |
| `LLAMA_DEER_COOLDOWN` | `48` (engine default) | `48` | Minimum tokens between consecutive DEER probe evaluations. |
| `LLAMA_DEER_LAMBDA` | `0.95` (engine default) | `0.95` | Minimum `</think>` probability (`0.0..1.0`) required to trigger early exit. |
| `LLAMA_DEER_CONSEC` | `1` (engine default) | `1` | Consecutive passing probes required before committing `</think>`. |
| `LLAMA_SINK_REJECT` | `0` (opt-in) | `0.0` (disabled) | Optional attention-sink / noise-cascade token rejection threshold (`i305`, e.g. `85000`). **Model-gated to `general.architecture == "deepseek41"`** (automatically ignored on other models). |
| `LLAMA_LOOP_RECOVERY` | `1` | `0` | Online sliding-window repetition watchdog (`i306` / `i306.41`): detects `period=1` (`>= 12`), `period=2..8` (`>= 4`), `period=9..LLAMA_LOOP_MAX_PERIOD` (`>= 3`), and trailing `12-gram >= 4` over `LLAMA_LOOP_WINDOW` (`2048`). Caps slow exact Top-6 SSD recovery at `<= 8` tokens (~1.5s) while escalating 6-gram anti-re-entry banning (`16 -> 32 -> 64 -> 128` steps) in fast mode so greedy `T=0` cannot re-enter paragraph loops. |
| `LLAMA_LOOP_WINDOW` | `2048` | `2048` | Sliding token window for `i306.41` repetition detection (clamped `256..8192`). |
| `LLAMA_LOOP_MAX_PERIOD` | `512` | `512` | Maximum exact repeat period checked by `detect_loop_period` (clamped `64..1024`). |
| `LLAMA_LOOP_BREAK_STEPS` | `16` | `16` | Base anti-re-entry break window (escalates `1x -> 2x -> 4x -> 8x` on repeat triggers, capped at `128`). |
| `LLAMA_PHASE_ROUTING` | `0` (opt-in) | `0` | Optional dynamic `<think>` vs. Final-Answer vs. Code/Math (` ``` ` / `\boxed{`) routing profiles (`i307`). |
| `LLAMA_MOE_DYNAMIC_SG` | `0` (opt-in) | `0` | Optional Dynamic Zero-Sync Layer Promotion (`i308`): promotes non-anchor layers that sustain `>= 98.5%` VRAM hit rate across 2 `AdapMoE` windows to zero-sync GPU execution; demotes immediately below `94%`, inside code/math blocks, during loop recovery, or on prefill (`n_tok > 8`). Disabled by default to prevent rank-0 miss drops during topic transitions. |

---

## 3. Niche & Hardware Overrides

### Launcher & Hardware Sizing Variables (`scripts/run_server.sh`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_PATH` | *(required)* | Path to primary GGUF shard 1. |
| `DSPARK_PATH` | unset | Path to DSpark draft GGUF; enables `-md ... -cmoed -ngld 99 --spec-type ngram-cache,draft-dspark --spec-draft-n-max 15`. |
| `LORA_PATH` | unset | Optional LoRA adapter GGUF (`--lora`). |
| `MMPROJ_PATH` | unset | Optional multimodal vision projector GGUF (`--mmproj`). |
| `BIN` | Auto-detected | Path to `llama-server` binary (checks `engine/build-hip/bin/`, `engine/build/bin/`, `engine/build-cuda/bin/`). |
| `HOST` | `127.0.0.1` | HTTP server bind address (`--host`). |
| `PORT` | `8080` | HTTP server listen port (`--port`). |
| `CTX` | `131072` | Context length (`-c`). |
| `NP` | `1` | Concurrent request slots (`-np`). |
| `THREADS` | Auto (physical cores) | CPU inference threads (`-t`). |
| `MOE_CACHE_MIB` | Auto-detected | Override auto-sized Tier-1 GPU VRAM MoE cache (MiB). |
| `LLAMA_MOE_RAM_MIB` | Auto-detected | Override auto-sized Tier-2 Wired RAM cache (MiB). Set `0` to disable Tier-2 RAM. |
| `VRAM_RESERVE_MIB` | `2600` | Free GPU VRAM headroom preserved during auto-sizing (MiB). |
| `RAM_RESERVE_MIB` | `16384` | Free host RAM headroom preserved during auto-sizing (MiB). |
| `MOE_CPU_SHARE` | `0.95` | Fraction of Tier-1 VRAM misses routed directly to CPU (`--moe-cache-cpu-share`). |
| `CACHE_RAM` | `1024` | Prompt cache RAM budget in MiB (`--cache-ram`). |
| `LLAMA_API_KEY` | unset | Optional bearer API key (`--api-key`). Disabled by default for localhost use. |

### Niche Engine Tuning Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLAMA_DSPARK_TREE` | `0` | **Niche (GPU-resident / dense models only):** Enables batched DSpark Markov tree verification (`i300`). Keep `0` for Tier-2 RAM / NVMe MoE offloading, where larger verify trees increase CPU/SSD expert misses. |
| `LLAMA_DSPARK_BELLMAN` | `0` | Experimental Bellman draft-depth optimizer (automatically disabled when `LLAMA_DSPARK_GATE=1`). |
| `LLAMA_MOE_ADAP_ALLOC_MIN_SLOTS` | `8` | Minimum VRAM slots retained per layer by `AdapMoE`. |
| `LLAMA_MOE_ADAP_ALLOC_MAX_SLOTS` | `96` | Maximum VRAM slots assignable to any single layer by `AdapMoE`. |
| `LLAMA_MOE_ADAP_ALLOC_WINDOW` | `64` | Rebalancing window (in decode steps) for `AdapMoE`. |
| `LLAMA_MOE_RAM_NUMA_MODE` | `interleave` (`run_server.sh`) / `shard` (engine) | NUMA placement mode when `LLAMA_MOE_RAM_NUMA=1` (`shard`, `split`, or `interleave`). |
| `LLAMA_MOE_RAM_HUGEPAGE` | `0` | Opt-in `MADV_HUGEPAGE` on Tier-2 RAM arenas (kept `0` by default to avoid THP compaction stalls during `O_DIRECT`). |
| `LLAMA_MOE_RAM_ADMIT_BATCH` | `2` (clamped `1..16`) | Max background SSD-to-RAM admission requests per batch to avoid head-of-line blocking. |
| `LLAMA_MOE_CACHE_SG_QUANT` | `q3_k` | Quantization format used only when Super-Graph layer sharing (`LLAMA_MOE_CACHE_SG_SHARE > 0`) is enabled. |
| `LLAMA_SINK_COL` | `0` | Attention-sink column index inspected by `LLAMA_SINK_REJECT`. |
| `LLAMA_SINK_TRIES` | `3` | Maximum alternate-token resample attempts per position under `LLAMA_SINK_REJECT`. |
| `LLAMA_DSV41_SPARSE` | `1` | Set `0` to disable DeepSeek-V4.1 sparse attention (`build_attention41`). |

### Portability & Hardware Parameterization (`i402`)

All workstation- and model-specific heuristics can be tuned via environment variables without recompiling:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MOE_OVERHEAD_MIB` | Auto-computed | Override dense+KV+DSpark+prefill VRAM overhead estimate in `scripts/run_server.sh` (MiB). |
| `DSPARK_RAM_MIB` | `8700` (if `DSPARK_PATH` set) | Override DSpark draft model host RAM reservation in `scripts/run_server.sh` (MiB). |
| `GPU_MAX_HW_QUEUES` | `2` (AMD `0x1002` only) | ROCm MES multi-queue stall workaround; automatically gated to AMD GPUs. |
| `LLAMA_MOE_CACHE_RB_ZERO_LAYERS` | `-2,-1` (Fast) | Comma-separated layer indices forced to zero route bias; supports negative relative indices (`-1` = last layer, `-2` = second-to-last). |
| `LLAMA_MOE_SSD_ANCHOR_LAYERS` | `0,1,-2,-1` (Fast) | Comma-separated anchor layers protected from SSD tail skipping; supports negative relative indices. |
| `LLAMA_MOE_PREFILL_CHUNK` | `64` | Lossless `i384` expert chunk size for offloaded prefill `MUL_MAT_ID` weights (set `0` to disable). |
| `LLAMA_MOE_PREFILL_MIN_TOK` | `32` | Minimum batch tokens to activate `i384` chunked prefill. |
| `LLAMA_MOE_PREFILL_MIN_MIB` | `256` | Minimum host expert tensor size (MiB) to activate `i384` chunked prefill. |
| `LLAMA_MOE_PREFILL_SSD_KEEP_MID` | `0.65` | `i383.5` adaptive prefill SSD keep floor for prompts `<= 2048` tokens (Fast preset only). |
| `LLAMA_MOE_PREFILL_SSD_KEEP_HIGH` | `0.45` | `i383.5` adaptive prefill SSD keep floor for prompts `<= 8192` tokens (Fast preset only). |
| `LLAMA_DSPARK_DRAFT_OH_MS` | `18.0` | `GateCost::lambda()` draft+sampling overhead estimate (ms). |
| `LLAMA_DSPARK_DC_EXP` | `-0.30` | Sublinear `dc_at(pos)` coupon-collector exponent for Pass-2/3 verify rows. |
| `LLAMA_DSPARK_LOW_DC_MS` | `10.0` | Marginal verify-row cost threshold (ms) for Pass-1 threshold softening. |
| `LLAMA_DSPARK_BURST_EMA` | `2.8` | Acceptance EMA threshold to activate `i309` DSpark boilerplate burst mode. |
| `LLAMA_STEP_PROFILE` | `1` | Enables `i396` per-request step-latency breakdown (`gpu`, `cpu_moe`, `moe_io_cb`, `wait_pref`, `non_sched`). |
