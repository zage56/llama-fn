#pragma once

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

// i403: Centralized Dynamic VRAM Governor (v1.1)
// Coordinates elastic GPU VRAM handoff between Tier-1 MoE Expert Cache,
// Prefill compute/staging (sched), and KV context with zero runtime hipMalloc/cudaMalloc.

enum llama_vram_regime {
    LLAMA_VRAM_REGIME_DECODE         = 0,
    LLAMA_VRAM_REGIME_PREFILL        = 1,
    LLAMA_VRAM_REGIME_PRESSURE_GUARD = 2,
};

struct llama_vram_slice {
    ggml_backend_buffer_t buf      = nullptr;
    void *                base_ptr = nullptr;
    size_t                size     = 0;
    int32_t               n_slots  = 0;

    bool valid() const { return buf != nullptr && base_ptr != nullptr && size > 0; }
};

class llama_vram_governor {
public:
    llama_vram_governor();

    bool     is_enabled() const { return enabled; }
    size_t   reserve_bytes() const { return reserve_mib * (1024ULL << 10); }
    int64_t  reserve_mib_val() const { return reserve_mib; }

    llama_vram_regime regime() const { return cur_regime; }
    void              set_regime(llama_vram_regime r) { cur_regime = r; }

    // Query live free / total VRAM (MiB) via ggml_backend_dev_memory (ROCm/CUDA/Metal/Vulkan portable)
    bool query_vram_mib(ggml_backend_t backend, int64_t & free_mib, int64_t & total_mib);

    // Record boot-measured worst-case prefill compute VRAM requirement
    void   set_prefill_bytes(size_t bytes) { prefill_req_bytes = bytes; }
    size_t prefill_bytes() const { return prefill_req_bytes; }
    void   set_tier_bytes(size_t b64, size_t b128) { tier64_req_bytes = b64; tier128_req_bytes = b128; }
    size_t tier64_bytes() const { return tier64_req_bytes; }
    size_t tier128_bytes() const { return tier128_req_bytes; }

    // Track active borrowed prefill slice
    void                    set_active_slice(const llama_vram_slice & s);
    void                    clear_active_slice();
    const llama_vram_slice & active_slice() const { return cur_slice; }
    bool                    has_active_slice() const { return cur_slice.valid(); }

    // Telemetry counters
    uint64_t n_borrows() const { return borrow_count; }
    uint64_t n_returns() const { return return_count; }
    int64_t  min_free_vram_mib() const { return min_free_mib; }

    void log_summary() const;

private:
    bool              enabled           = false;
    int64_t           reserve_mib       = 2400;
    size_t            prefill_req_bytes = 0;
    size_t            tier64_req_bytes  = 0;
    size_t            tier128_req_bytes = 0;
    llama_vram_regime cur_regime        = LLAMA_VRAM_REGIME_DECODE;
    llama_vram_slice  cur_slice         = {};
    uint64_t          borrow_count      = 0;
    uint64_t          return_count      = 0;
    int64_t           min_free_mib      = -1;
};
