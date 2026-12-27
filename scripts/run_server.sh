#!/usr/bin/env bash
# Portable, hardware-auto-detecting launcher for llama-fn (DeepSeek-V4.1-Flash & MoE models)
#
# Usage:
#   MODEL_PATH=/path/to/model.gguf DSPARK_PATH=/path/to/dspark.gguf ./scripts/run_server.sh --preset lossless
#   MODEL_PATH=/path/to/model.gguf DSPARK_PATH=/path/to/dspark.gguf ./scripts/run_server.sh --preset safe-fast
#   MODEL_PATH=/path/to/model.gguf DSPARK_PATH=/path/to/dspark.gguf ./scripts/run_server.sh --preset fast
#
# Optional environment variables:
#   MODEL_PATH          Path to primary GGUF shard 1 (required)
#   DSPARK_PATH         Path to DSpark draft GGUF (optional; enables speculative decoding)
#   LORA_PATH           Optional LoRA adapter GGUF
#   MMPROJ_PATH         Optional vision mmproj GGUF
#   LLAMA_API_KEY       Optional API key (disabled by default for localhost)
#   HOST                Bind address (default: 127.0.0.1)
#   PORT                Listen port (default: 8080)
#   CTX                 Context length (default: 131072)
#   VRAM_RESERVE_MIB    Free VRAM headroom to preserve (default: 2600)
#   RAM_RESERVE_MIB     Free host RAM headroom to preserve (default: 16384)
#   MOE_CACHE_MIB       Override auto-detected GPU MoE cache size (MiB)
#   LLAMA_MOE_RAM_MIB   Override auto-detected Tier-2 Wired RAM cache size (MiB)
#   THREADS             Override auto-detected physical CPU core count
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PRESET="lossless"
EXTRA_CLI=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --preset)
            PRESET="${2:?--preset requires lossless or fast}"
            shift 2
            ;;
        --preset=*)
            PRESET="${1#*=}"
            shift
            ;;
        *)
            EXTRA_CLI+=("$1")
            shift
            ;;
    esac
done

if [[ "$PRESET" != "lossless" && "$PRESET" != "safe-fast" && "$PRESET" != "fast" ]]; then
    echo "Error: --preset must be 'lossless', 'safe-fast', or 'fast' (got '$PRESET')" >&2
    exit 1
fi

BIN="${BIN:-$ROOT_DIR/engine/build-hip/bin/llama-server}"
if [[ ! -x "$BIN" ]]; then
    for cand in "$ROOT_DIR/engine/build/bin/llama-server" "$ROOT_DIR/engine/build-cuda/bin/llama-server"; do
        if [[ -x "$cand" ]]; then BIN="$cand"; break; fi
    done
fi
if [[ ! -x "$BIN" ]]; then
    echo "Error: llama-server binary not found at $BIN (build the engine first; see README.md)" >&2
    exit 1
fi

if [[ -z "${MODEL_PATH:-}" ]]; then
    echo "Error: MODEL_PATH is required (path to primary GGUF file)" >&2
    exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-131072}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
UBATCH_SIZE="${UBATCH_SIZE:-2048}"
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-2500}"
RAM_RESERVE_MIB="${RAM_RESERVE_MIB:-16384}"
export LLAMA_VRAM_DYNAMIC="${LLAMA_VRAM_DYNAMIC:-1}"
# i546 (D-P1-07 Almond CPU/NVMe Wake): keep CPU cores on performance governor & NVMe APST awake
if [[ "${LLAMA_ALMOND_WAKE:-0}" == "1" && -x "$SCRIPT_DIR/almond_wake.sh" ]]; then
    "$SCRIPT_DIR/almond_wake.sh" enable >/dev/null 2>&1 || true
fi
if (( VRAM_RESERVE_MIB < 2400 )); then
    echo "Error: VRAM_RESERVE_MIB ($VRAM_RESERVE_MIB) violates hard 2400 MiB safety floor" >&2
    exit 1
fi

# --- Auto-detect free GPU VRAM (ROCm sysfs -> rocm-smi -> nvidia-smi) ---
detect_free_vram_mib() {
    local used total
    for card in /sys/class/drm/card*/device; do
        if [[ -r "$card/mem_info_vram_total" && -r "$card/mem_info_vram_used" ]]; then
            total=$(cat "$card/mem_info_vram_total" 2>/dev/null || echo 0)
            used=$(cat "$card/mem_info_vram_used" 2>/dev/null || echo 0)
            if (( total > 4294967296 )); then
                echo $(( (total - used) / 1048576 ))
                return
            fi
        fi
    done
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' '
        return
    fi
    echo 0
}

# --- Auto-detect available host RAM (MiB) ---
detect_avail_ram_mib() {
    awk '/^MemAvailable:/ {printf "%d", $2 / 1024}' /proc/meminfo 2>/dev/null || echo 0
}

# --- Auto-detect physical CPU cores ---
detect_phys_cores() {
    if command -v lscpu >/dev/null 2>&1; then
        local c s
        c=$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l)
        if (( c > 0 )); then echo "$c"; return; fi
    fi
    nproc 2>/dev/null || echo 8
}

# --- Auto-detect multi-NUMA ---
HAS_MULTI_NUMA=0
if [[ -d /sys/devices/system/node/node1 ]]; then
    HAS_MULTI_NUMA=1
fi

PHYS_CORES="$(detect_phys_cores)"
# Reserve 2 cores for HIP dispatch, io_uring, and ram_ring copy_pool on multi-core hosts
DEFAULT_THREADS="$PHYS_CORES"
if (( PHYS_CORES > 4 )); then DEFAULT_THREADS=$(( PHYS_CORES - 2 )); fi
THREADS="${THREADS:-$DEFAULT_THREADS}"

# Auto-size GPU MoE cache if not explicitly set
if [[ -z "${MOE_CACHE_MIB:-}" ]]; then
    FREE_VRAM_MIB=$(detect_free_vram_mib)
    # Dense weights + KV + DSpark + LoRA/mmproj + prefill compute overhead (overridable via MOE_OVERHEAD_MIB)
    if [[ -n "${MOE_OVERHEAD_MIB:-}" ]]; then
        OVERHEAD_MIB="$MOE_OVERHEAD_MIB"
    elif [[ "${LLAMA_VRAM_DYNAMIC}" == "1" ]]; then
        # i407 + i445.1 + i454: Tuned to measured VRAM (desktop compositor=399 MiB, runtime HIP graph growth=+825 MiB,
        # amdgpu cmd-submission margin=1000 MiB -> ~2450-2550 MiB post-boot free, ~1500+ MiB warm free).
        OVERHEAD_MIB=8800
        if (( CTX <= 32768 )); then OVERHEAD_MIB=8200; fi
        if [[ -n "${DSPARK_PATH:-}" ]]; then
            OVERHEAD_MIB=$((OVERHEAD_MIB + ${LLAMA_DSPARK_MOE_CACHE_MIB:-1200} + 1600))
        fi
        if [[ -n "${LORA_PATH:-}" ]]; then OVERHEAD_MIB=$((OVERHEAD_MIB + 512)); fi
        if [[ -n "${MMPROJ_PATH:-}" ]]; then OVERHEAD_MIB=$((OVERHEAD_MIB + 1024)); fi
    else
        OVERHEAD_MIB=10500
        if (( CTX <= 32768 )); then OVERHEAD_MIB=9500; fi
        if [[ -n "${DSPARK_PATH:-}" ]]; then
            OVERHEAD_MIB=$((OVERHEAD_MIB + ${LLAMA_DSPARK_MOE_CACHE_MIB:-1200}))
        fi
        if [[ -n "${LORA_PATH:-}" ]]; then OVERHEAD_MIB=$((OVERHEAD_MIB + 512)); fi
        if [[ -n "${MMPROJ_PATH:-}" ]]; then OVERHEAD_MIB=$((OVERHEAD_MIB + 1024)); fi
        if (( UBATCH_SIZE >= 1024 )); then
            OVERHEAD_MIB=$((OVERHEAD_MIB + 5300))
        elif (( UBATCH_SIZE >= 256 )); then
            OVERHEAD_MIB=$((OVERHEAD_MIB + 4900))
        elif (( UBATCH_SIZE >= 64 )); then
            OVERHEAD_MIB=$((OVERHEAD_MIB + 2600))
        fi
    fi
    if (( FREE_VRAM_MIB > OVERHEAD_MIB + VRAM_RESERVE_MIB + 1024 )); then
        MOE_CACHE_MIB=$(( FREE_VRAM_MIB - OVERHEAD_MIB - VRAM_RESERVE_MIB ))
    else
        MOE_CACHE_MIB=4096
    fi
fi

# Auto-size Tier-2 Wired RAM cache if not explicitly set
if [[ -z "${LLAMA_MOE_RAM_MIB:-}" ]]; then
    AVAIL_RAM_MIB=$(detect_avail_ram_mib)
    DSPARK_RAM_MIB="${DSPARK_RAM_MIB:-0}"
    if [[ -n "${DSPARK_PATH:-}" && "$DSPARK_RAM_MIB" == "0" ]]; then DSPARK_RAM_MIB=8700; fi
    BUDGET=$(( AVAIL_RAM_MIB - RAM_RESERVE_MIB - DSPARK_RAM_MIB ))
    if (( BUDGET > 4096 )); then
        export LLAMA_MOE_RAM_MIB="$BUDGET"
    else
        export LLAMA_MOE_RAM_MIB=0
    fi
fi

# --- Common Lossless Engine Foundation ---
# AMD ROCm MES multi-queue stall workaround (ROCm/TheRock#9297, rocm-systems#18400) — gated to AMD GPUs (0x1002)
if grep -q "0x1002" /sys/class/drm/card*/device/vendor 2>/dev/null; then
    export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-2}"
    # Avoid hipDeviceScheduleSpin starving amdgpu KFD restore_userptr/svm workers & MES queues on gfx1201
    export GGML_CUDA_SPIN="${GGML_CUDA_SPIN:-0}"
fi
export LLAMA_MOE_RAM_QUANT="${LLAMA_MOE_RAM_QUANT:-native}"
export LLAMA_MOE_RAM_NUMA="${LLAMA_MOE_RAM_NUMA:-$HAS_MULTI_NUMA}"
# i269 / i415: Keep THP=0 to prevent compact_zone stalls; shard_bind (MPOL_BIND) keeps each 18.8 MB expert 100% socket-local for dual-socket DDR4
export LLAMA_MOE_RAM_HUGEPAGE="${LLAMA_MOE_RAM_HUGEPAGE:-0}"
export LLAMA_MOE_RAM_NUMA_MODE="${LLAMA_MOE_RAM_NUMA_MODE:-shard_bind}"
export LLAMA_MOE_IO_URING="${LLAMA_MOE_IO_URING:-1}"
export LLAMA_MOE_CACHE_DIRECT_IO="${LLAMA_MOE_CACHE_DIRECT_IO:-1}"
export LLAMA_DRAFT_MLOCK="${LLAMA_DRAFT_MLOCK:-0}"
# i503: router_mailbox skips pred_t D2H (0/9086 recall in srv_i487_def0.log), so LOOKAHEAD=2 wastes 38 GPU matmul+argsort/graph.
export LLAMA_MOE_CACHE_LOOKAHEAD="${LLAMA_MOE_CACHE_LOOKAHEAD:-0}"
export LLAMA_MOE_ASYNC_POPULATE="${LLAMA_MOE_ASYNC_POPULATE:-1}"
# i479 (100% lossless Persistent Tier-1 VRAM + Tier-2 RAM Warm-Set): auto-load/accumulate MoE profile across sessions
if [[ "${LLAMA_MOE_PROFILE_PERSIST:-1}" != "0" ]]; then
    _MOE_PROF_DIR="${HOME:-/tmp}/.cache/llama-fn"
    mkdir -p "$_MOE_PROF_DIR" 2>/dev/null || true
    _MOE_PROF_FILE="${LLAMA_MOE_PROFILE_PATH:-$_MOE_PROF_DIR/moe_profile.bin}"
    export LLAMA_MOE_CACHE_PROFILE_OUT="${LLAMA_MOE_CACHE_PROFILE_OUT:-$_MOE_PROF_FILE}"
    if [[ -f "$_MOE_PROF_FILE" && -z "${LLAMA_MOE_CACHE_PROFILE_IN:-}" ]]; then
        export LLAMA_MOE_CACHE_PROFILE_IN="$_MOE_PROF_FILE"
    fi
fi

# Lossless DSpark + SAM-Decoding + AdapMoE + Wave D1-D3 / P1 / C1 Exact Foundation
export LLAMA_DSPARK_MOE_CACHE_MIB="${LLAMA_DSPARK_MOE_CACHE_MIB:-1536}"
export LLAMA_DSPARK_MOE_CACHE_CPU_SHARE="${LLAMA_DSPARK_MOE_CACHE_CPU_SHARE:-0.5}"
export LLAMA_DSPARK_EXACT_FILL_MAX="${LLAMA_DSPARK_EXACT_FILL_MAX:-2}"
export LLAMA_DSPARK_EXACT_VICT_RATIO="${LLAMA_DSPARK_EXACT_VICT_RATIO:-1.10}"
export LLAMA_DSPARK_EXACT_MIN_CRF="${LLAMA_DSPARK_EXACT_MIN_CRF:-0.50}"
export LLAMA_DSPARK_NUMA_STRIPE="${LLAMA_DSPARK_NUMA_STRIPE:-1}"
export LLAMA_DSPARK_RAM_RING="${LLAMA_DSPARK_RAM_RING:-1}"
export LLAMA_DSPARK_POLL="${LLAMA_DSPARK_POLL:-1}"
export LLAMA_DSPARK_ROUTE_BIAS="${LLAMA_DSPARK_ROUTE_BIAS:-0.06}"
export LLAMA_SPEC_CONF_SKIP_TIER3="${LLAMA_SPEC_CONF_SKIP_TIER3:-1}"
export LLAMA_SPEC_CONF_MIN_L="${LLAMA_SPEC_CONF_MIN_L:-6}"
export LLAMA_SPEC_NGRAM_CACHE_NDRAFT="${LLAMA_SPEC_NGRAM_CACHE_NDRAFT:-15}"
export LLAMA_DSPARK_SUFFIX_EXTEND="${LLAMA_DSPARK_SUFFIX_EXTEND:-1}"
export LLAMA_SPEC_SAM="${LLAMA_SPEC_SAM:-1}"
export LLAMA_SPEC_SAM_SKIP_L="${LLAMA_SPEC_SAM_SKIP_L:-6}"
export LLAMA_SPEC_SAM_NDRAFT="${LLAMA_SPEC_SAM_NDRAFT:-$([[ "$PRESET" == "lossless" ]] && echo 3 || echo 15)}"
export LLAMA_SPEC_DRAFT_N_MAX="${LLAMA_SPEC_DRAFT_N_MAX:-$([[ "$PRESET" == "lossless" ]] && echo 3 || echo 15)}"
export LLAMA_DSPARK_2PASS="${LLAMA_DSPARK_2PASS:-1}"
export LLAMA_DSPARK_2PASS_THRESH="${LLAMA_DSPARK_2PASS_THRESH:-0.42}"
export LLAMA_DSPARK_GATE="${LLAMA_DSPARK_GATE:-1}"
export LLAMA_DSPARK_GATE_MIN_DC="${LLAMA_DSPARK_GATE_MIN_DC:-3.0}"
export LLAMA_DSPARK_GATE_MIN_THR="${LLAMA_DSPARK_GATE_MIN_THR:-0.16}"
export LLAMA_DSPARK_GATE_NO_FAST_SPLIT="${LLAMA_DSPARK_GATE_NO_FAST_SPLIT:-0}"
export LLAMA_STEP_PROFILE="${LLAMA_STEP_PROFILE:-1}"
export LLAMA_MOE_TIDEWAY="${LLAMA_MOE_TIDEWAY:-1}"
export LLAMA_MOE_TIDEWAY_D2H="${LLAMA_MOE_TIDEWAY_D2H:-1}"
export LLAMA_MOE_ADAP_RAM="${LLAMA_MOE_ADAP_RAM:-1}"
export LLAMA_MOE_AM_EVICT="${LLAMA_MOE_AM_EVICT:-1}"
export LLAMA_MOE_COLD_RAM_B_CAP="${LLAMA_MOE_COLD_RAM_B_CAP:-4}"
export LLAMA_MOE_ENGRAM_NO_DRAIN="${LLAMA_MOE_ENGRAM_NO_DRAIN:-1}"
export LLAMA_MOE_ZERO_DOORBELL="${LLAMA_MOE_ZERO_DOORBELL:-1}"
export LLAMA_BACKEND_SAMPLING="${LLAMA_BACKEND_SAMPLING:-1}"
export LLAMA_GPU_B3_TOP2="${LLAMA_GPU_B3_TOP2:-1}"
export LLAMA_TOKEN_RECYCLE="${LLAMA_TOKEN_RECYCLE:-1}"
export LLAMA_SAGUARO_TREE="${LLAMA_SAGUARO_TREE:-1}"
export LLAMA_DSPARK_SPECFIT_SNELL="${LLAMA_DSPARK_SPECFIT_SNELL:-1}"
export LLAMA_DSPARK_RENEWAL_STOP="${LLAMA_DSPARK_RENEWAL_STOP:-1}"
export LLAMA_DSPARK_UNIVER_OT="${LLAMA_DSPARK_UNIVER_OT:-1}"
export LLAMA_TRT_OVERLAP_SCHED="${LLAMA_TRT_OVERLAP_SCHED:-1}"
export LLAMA_VRAM_BORROW_4TIER="${LLAMA_VRAM_BORROW_4TIER:-1}"
export LLAMA_DSPARK_BURST="${LLAMA_DSPARK_BURST:-1}"
export LLAMA_DSPARK_TREE="${LLAMA_DSPARK_TREE:-1}"
export LLAMA_DSPARK_TREE_WIDTH2="${LLAMA_DSPARK_TREE_WIDTH2:-1}"
export LLAMA_DSPARK_TREE_PASS2="${LLAMA_DSPARK_TREE_PASS2:-0}"
export LLAMA_DSPARK_TREE_FORK0_B8="${LLAMA_DSPARK_TREE_FORK0_B8:-1}"
export LLAMA_DSPARK_TREE_FORK0_MIN_W="${LLAMA_DSPARK_TREE_FORK0_MIN_W:-0.04}"
export LLAMA_DSPARK_EVICT_PAVA="${LLAMA_DSPARK_EVICT_PAVA:-1}"
export LLAMA_MOE_ADAP_ALLOC="${LLAMA_MOE_ADAP_ALLOC:-1}"
export LLAMA_CED_CONE_TAPER="${LLAMA_CED_CONE_TAPER:-1}"
export LLAMA_CED_MERKLE_SKIP_SWA="${LLAMA_CED_MERKLE_SKIP_SWA:-1}"
export LLAMA_CED_CACHE_DIR="${LLAMA_CED_CACHE_DIR:-${HOME:-/tmp}/.cache/llama-fn/ced_merkle}"
export LLAMA_LAYERED_PREFILL="${LLAMA_LAYERED_PREFILL:-1}"
export STRATA_KV_GROW_HOLD="${STRATA_KV_GROW_HOLD:-1}"
export LLAMA_DSV41_CAND_SEL_2STAGE="${LLAMA_DSV41_CAND_SEL_2STAGE:-1}"
export LLAMA_DSPARK_REWIND_W="${LLAMA_DSPARK_REWIND_W:-4096}"
export LLAMA_DSV41_WAVEKV_HAAR="${LLAMA_DSV41_WAVEKV_HAAR:-1}"
export LLAMA_DSV41_HISPARSE_LOOMKV="${LLAMA_DSV41_HISPARSE_LOOMKV:-1}"

export GGML_CUDA_ENABLE_UNIFIED_MEMORY=0
export GGML_CUDA_GRAPH_CHUNK_SIZE=0
export GGML_CUDA_GRAPH_OPT="${GGML_CUDA_GRAPH_OPT:-1}"
# i346 / i384 / i407 / i419.4: Under LLAMA_VRAM_DYNAMIC=1, set offload threshold to 17 (STRICTLY > 16!)
# so B=1..16 decode/speculative verify batches ALWAYS keep CPU MoE split (share_q, exact_gating, ssd_tail, batch_cap),
# while >=17-tok prefill batches run on GPU i384.
if [[ -z "${GGML_OP_OFFLOAD_MIN_BATCH:-}" ]]; then
    if [[ "${LLAMA_VRAM_DYNAMIC}" == "1" ]] && (( UBATCH_SIZE >= 64 )); then
        export GGML_OP_OFFLOAD_MIN_BATCH=17
        export LLAMA_MOE_PREFILL_MIN_TOK="${LLAMA_MOE_PREFILL_MIN_TOK:-17}"
    elif (( UBATCH_SIZE >= 64 )); then
        export GGML_OP_OFFLOAD_MIN_BATCH=32
    else
        export GGML_OP_OFFLOAD_MIN_BATCH=64
    fi
fi
export LLAMA_MOE_PREFILL_CHUNK="${LLAMA_MOE_PREFILL_CHUNK:-64}"
export LLAMA_MOE_CACHE_SG_SHARE="${LLAMA_MOE_CACHE_SG_SHARE:-0.0}"
# Note: Do NOT export LLAMA_MOE_CACHE_EXACT_LAYERS when SG_SHARE=0.0; setting it forces
# has_sg_mode()=true / has_sg_edges()=true, allocating 80 unused tensors and firing 2x extra
# pageable H2D flushes per eviction in sync_route_bias() (and mis-flagging >40-layer models).

# --- Preset-Specific Separation: STRICT LOSSLESS vs OPT-IN FAST (LOSSY) ---
if [[ "$PRESET" == "lossless" ]]; then
    export CTK="${CTK:-f16}"
    export CTV="${CTV:-f16}"
    export LLAMA_MOE_RAM_QUANT=native
    export LLAMA_MOE_CACHE_SG_SHARE=0.0
    export LLAMA_MOE_CACHE_ROUTE_BIAS=0
    export LLAMA_MOE_CACHE_SKIP_WT=0
    export LLAMA_MOE_CACHE_EXACT_LAYERS=""
    export LLAMA_MOE_CACHE_RB_ZERO_LAYERS=""
    export LLAMA_MOE_SSD_ASYNC_TAIL=0
    export LLAMA_MOE_SSD_ANCHOR_LAYERS=""
    export LLAMA_MOE_SSD_MASS_TAU=0
    export LLAMA_MOE_SSD_SKIP_MIN_RANK=0
    export LLAMA_MOE_ADAP_K_ENABLE=0
    export LLAMA_DEER_ENABLE=0
    export LLAMA_SINK_REJECT=0
    export LLAMA_LOOP_RECOVERY=0
    export LLAMA_PHASE_ROUTING=0
    export LLAMA_CONF_ROUTING=0
    export LLAMA_MOE_DYNAMIC_SG=0
    export LLAMA_MOE_BATCH_CPU_CAP=0
    export LLAMA_MOE_BATCH_SSD_CAP=0
    export LLAMA_MOE_MID_CPU_CAP=0
    export LLAMA_MOE_DEFER_CPU="${LLAMA_MOE_DEFER_CPU:-4}"
    export LLAMA_MOE_PREFILL_SSD_KEEP=0
    export LLAMA_MOE_PREFILL_SSD_ADAPTIVE=0
    export LLAMA_MOE_CACHE_RAM_BIAS=0
    export LLAMA_MOE_ACCEPTED_COMMIT=0
    export LLAMA_MOE_COMMIT_WEIGHT=0
    export LLAMA_DSPARK_CPU_CAP=0
    export LLAMA_QUALITY_GUARD=0
elif [[ "$PRESET" == "safe-fast" ]]; then
    export CTK="${CTK:-f16}"
    export CTV="${CTV:-f16}"
    # Verified zero-typo 5/5 --thinking-gate preset (0 CPU/SSD caps, 0.050 route bias, anchor-protected SSD tail)
    export LLAMA_MOE_CACHE_ROUTE_BIAS="${LLAMA_MOE_CACHE_ROUTE_BIAS:-0.050}"
    export LLAMA_MOE_CACHE_RB_ZERO_LAYERS="${LLAMA_MOE_CACHE_RB_ZERO_LAYERS:--2,-1}"
    export LLAMA_MOE_SSD_ASYNC_TAIL="${LLAMA_MOE_SSD_ASYNC_TAIL:-1}"
    export LLAMA_MOE_SSD_SKIP_MIN_RANK="${LLAMA_MOE_SSD_SKIP_MIN_RANK:-2}"
    export LLAMA_MOE_SSD_SYM_MAX_RANK="${LLAMA_MOE_SSD_SYM_MAX_RANK:-2}"
    export LLAMA_MOE_SSD_MASS_TAU="${LLAMA_MOE_SSD_MASS_TAU:-1.01}"
    export LLAMA_MOE_SSD_ANCHOR_LAYERS="${LLAMA_MOE_SSD_ANCHOR_LAYERS:-0,1,-2,-1}"
    export LLAMA_MOE_SSD_DRAFT_R0="${LLAMA_MOE_SSD_DRAFT_R0:-1}"
    export LLAMA_MOE_ADAP_K_ENABLE="${LLAMA_MOE_ADAP_K_ENABLE:-0}"
    export LLAMA_DEER_ENABLE="${LLAMA_DEER_ENABLE:-0}"
    export LLAMA_SINK_REJECT="${LLAMA_SINK_REJECT:-0}"
    export LLAMA_LOOP_RECOVERY="${LLAMA_LOOP_RECOVERY:-1}"
    export LLAMA_LOOP_RECOVERY_STEPS="${LLAMA_LOOP_RECOVERY_STEPS:-32}"
    export LLAMA_CONF_ROUTING="${LLAMA_CONF_ROUTING:-0}"
    export LLAMA_PHASE_ROUTING="${LLAMA_PHASE_ROUTING:-0}"
    export LLAMA_MOE_DYNAMIC_SG="${LLAMA_MOE_DYNAMIC_SG:-0}"
    export LLAMA_MOE_BATCH_CPU_CAP="${LLAMA_MOE_BATCH_CPU_CAP:-0}"
    export LLAMA_MOE_BATCH_SSD_CAP="${LLAMA_MOE_BATCH_SSD_CAP:-0}"
    export LLAMA_MOE_DEFER_CPU="${LLAMA_MOE_DEFER_CPU:-4}"
    export LLAMA_MOE_DEFER_DEPTH="${LLAMA_MOE_DEFER_DEPTH:-1}"
    export LLAMA_MOE_COMMIT_WEIGHT="${LLAMA_MOE_COMMIT_WEIGHT:-0}"
    export LLAMA_MOE_CACHE_RAM_BIAS="${LLAMA_MOE_CACHE_RAM_BIAS:-0}"
    export LLAMA_MOE_ACCEPTED_COMMIT="${LLAMA_MOE_ACCEPTED_COMMIT:-0}"
else
    export CTK="${CTK:-f16}"
    export CTV="${CTV:-f16}"
    # Opt-in Fast (Lossy-Routed + Dynamic Self-Healing) preset — tuned for >=95% accuracy with maximum speed
    export LLAMA_MOE_CACHE_ROUTE_BIAS="${LLAMA_MOE_CACHE_ROUTE_BIAS:-0.088}"
    export LLAMA_MOE_CACHE_RB_ZERO_LAYERS="${LLAMA_MOE_CACHE_RB_ZERO_LAYERS:--2,-1}"
    export LLAMA_MOE_SSD_ASYNC_TAIL="${LLAMA_MOE_SSD_ASYNC_TAIL:-1}"
    export LLAMA_MOE_SSD_SKIP_MIN_RANK="${LLAMA_MOE_SSD_SKIP_MIN_RANK:-2}"
    export LLAMA_MOE_SSD_MASS_TAU="${LLAMA_MOE_SSD_MASS_TAU:-1.01}"
    export LLAMA_MOE_SSD_ANCHOR_LAYERS="${LLAMA_MOE_SSD_ANCHOR_LAYERS:-0,1,-2,-1}"
    export LLAMA_MOE_ADAP_K_ENABLE="${LLAMA_MOE_ADAP_K_ENABLE:-0}"
    export LLAMA_DEER_ENABLE="${LLAMA_DEER_ENABLE:-0}"
    # Model-gated inside server-context.cpp (only active on deepseek41 architecture; opt-in, 0 by default)
    export LLAMA_SINK_REJECT="${LLAMA_SINK_REJECT:-0}"
    export LLAMA_LOOP_RECOVERY="${LLAMA_LOOP_RECOVERY:-1}"
    export LLAMA_LOOP_RECOVERY_STEPS="${LLAMA_LOOP_RECOVERY_STEPS:-32}"
    export LLAMA_CONF_ROUTING="${LLAMA_CONF_ROUTING:-0}"
    export LLAMA_PHASE_ROUTING="${LLAMA_PHASE_ROUTING:-0}"
    export LLAMA_MOE_DYNAMIC_SG="${LLAMA_MOE_DYNAMIC_SG:-0}"
    export LLAMA_MOE_BATCH_CPU_CAP="${LLAMA_MOE_BATCH_CPU_CAP:-2}"
    export LLAMA_MOE_BATCH_SSD_CAP="${LLAMA_MOE_BATCH_SSD_CAP:-1}"
    export LLAMA_MOE_DEFER_CPU="${LLAMA_MOE_DEFER_CPU:-5}"
    export LLAMA_MOE_DEFER_DEPTH="${LLAMA_MOE_DEFER_DEPTH:-1}"
    export LLAMA_MOE_COMMIT_WEIGHT="${LLAMA_MOE_COMMIT_WEIGHT:-0}"
    export LLAMA_MOE_CACHE_RAM_BIAS="${LLAMA_MOE_CACHE_RAM_BIAS:-0}"
    export LLAMA_MOE_ACCEPTED_COMMIT="${LLAMA_MOE_ACCEPTED_COMMIT:-0}"
fi

ARGS=(
    -m "$MODEL_PATH"
    -ngl 99
    --cpu-moe
    -ot "token_embd.weight=CPU"
    --moe-cache-mib "$MOE_CACHE_MIB"
    --moe-cache-cpu-share "${MOE_CPU_SHARE:-0.95}"
    -fit off
    -c "$CTX"
    -np "${NP:-1}"
    -b "$BATCH_SIZE" -ub "$UBATCH_SIZE"
    -fa on
    -ctk "${CTK:-f16}" -ctv "${CTV:-f16}"
    -t "$THREADS"
    --cache-ram "${CACHE_RAM:-1024}"
    --ctx-checkpoints "${CTX_CHECKPOINTS:-0}"
    --host "$HOST"
    --port "$PORT"
)

if (( HAS_MULTI_NUMA == 1 )); then
    ARGS+=(--numa distribute)
fi

if [[ -n "${DSPARK_PATH:-}" ]]; then
    ARGS+=(-md "$DSPARK_PATH" -cmoed -ngld 99 --spec-type ngram-cache,draft-dspark --spec-draft-n-max "${LLAMA_SPEC_DRAFT_N_MAX:-${LLAMA_SPEC_SAM_NDRAFT:-15}}")
fi

if [[ -n "${LORA_PATH:-}" ]]; then
    ARGS+=(--lora "$LORA_PATH")
fi

if [[ -n "${MMPROJ_PATH:-}" ]]; then
    ARGS+=(--mmproj "$MMPROJ_PATH")
fi

if [[ -n "${LLAMA_API_KEY:-}" ]]; then
    ARGS+=(--api-key "$LLAMA_API_KEY")
fi

echo "[llama-fn] preset=$PRESET threads=$THREADS numa=$HAS_MULTI_NUMA moe_cache_mib=$MOE_CACHE_MIB ram_mib=$LLAMA_MOE_RAM_MIB ctx=$CTX" >&2
exec "$BIN" "${ARGS[@]}" "${EXTRA_CLI[@]}"
