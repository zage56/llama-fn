#include "llama-vram-governor.h"
#include "llama-impl.h"

#include <algorithm>
#include <cstdlib>

llama_vram_governor::llama_vram_governor() {
    if (const char * v = getenv("LLAMA_VRAM_DYNAMIC"); v && *v) {
        enabled = std::atoi(v) != 0;
    }
    if (const char * v = getenv("LLAMA_VRAM_RESERVE_MIB"); v && *v) {
        char * end = nullptr;
        long long parsed = std::strtoll(v, &end, 10);
        if (end != v && parsed >= 256) {
            reserve_mib = std::clamp<int64_t>((int64_t) parsed, 256, 32768);
        }
    }
    if (enabled) {
        LLAMA_LOG_INFO("llama_vram_governor (i403): enabled=1, reserve_mib=%lld MiB\n", (long long) reserve_mib);
    }
}

bool llama_vram_governor::query_vram_mib(ggml_backend_t backend, int64_t & free_mib, int64_t & total_mib) {
    free_mib  = -1;
    total_mib = -1;
    if (!backend) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    if (!dev) {
        return false;
    }
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_memory(dev, &free_b, &total_b);
    if (total_b == 0) {
        return false;
    }
    free_mib  = (int64_t) (free_b  >> 20);
    total_mib = (int64_t) (total_b >> 20);
    if (min_free_mib < 0 || free_mib < min_free_mib) {
        min_free_mib = free_mib;
    }
    if (free_mib < reserve_mib) {
        cur_regime = LLAMA_VRAM_REGIME_PRESSURE_GUARD;
    }
    return true;
}

void llama_vram_governor::set_active_slice(const llama_vram_slice & s) {
    cur_slice  = s;
    cur_regime = LLAMA_VRAM_REGIME_PREFILL;
    borrow_count++;
}

void llama_vram_governor::clear_active_slice() {
    cur_slice  = {};
    cur_regime = LLAMA_VRAM_REGIME_DECODE;
    return_count++;
}

void llama_vram_governor::log_summary() const {
    if (!enabled) {
        return;
    }
    LLAMA_LOG_INFO(
        "llama_vram_governor: borrows=%llu, returns=%llu, prefill_slice=%.1f MiB, min_free_vram=%lld MiB\n",
        (unsigned long long) borrow_count,
        (unsigned long long) return_count,
        (double) prefill_req_bytes / (1024.0 * 1024.0),
        (long long) min_free_mib);
}
