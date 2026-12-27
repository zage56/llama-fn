#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <string>
#include <vector>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <atomic>
#include <memory>
#include <map>
#include <array>

#if defined(__linux__)
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sched.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define LLAMA_HAVE_LINUX_IO_URING 1
#endif
#if __has_include(<linux/mempolicy.h>)
#include <linux/mempolicy.h>
#define LLAMA_HAVE_LINUX_MEMPOLICY 1
#endif
#endif
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert
    int32_t n_reserved = 0;       // spare slots unlinked by reserve_free
    int32_t n_ephemeral = 0;      // i475: double-buffered pinned-only PCIeCoExec scratch slots [n_slots - n_ephemeral, n_slots)
    int32_t n_group_layers = 0;   // MoE layers sharing this LRU group
    std::vector<int32_t> n_res_layer; // [n_layer] resident slots per layer
    int32_t capacity() const { return n_slots - n_reserved - n_ephemeral; }
    int32_t layer_floor() const {
        return n_group_layers > 1 ? capacity() / (2 * n_group_layers) : 0;
    }
    int32_t layer_floor_of(int32_t il) const {
        return (adap_alloc && il >= 0 && il < (int32_t) floor_layer.size()) ? floor_layer[il] : layer_floor();
    }

    // i303: AdapMoE online utility-skewed non-uniform VRAM slot allocation
    bool     adap_alloc      = false;
    bool     dyn_sg_track    = false; // i308: track per-layer hit/miss windows even when adap_alloc is off
    int32_t  adap_min_slots  = 8;
    int32_t  adap_max_slots  = 96;
    int32_t  adap_window     = 64;
    uint64_t adap_step_cnt   = 0;
    uint64_t adap_rebalances = 0;
    uint64_t adap_migrations = 0;
    bool     adap_dirty      = false;
    std::vector<int32_t>  group_layers;
    std::vector<int32_t>  floor_layer;     // [n_layer]
    std::vector<int32_t>  target_layer;    // [n_layer]
    std::vector<int32_t>  max_layer;       // [n_layer] i385 (U12): per-layer max VRAM slot cap
    std::vector<float>    layer_rate_w;    // [n_layer] i385 (U12): CED 2:1 effective rate weight
    std::vector<float>    layer_util_w;    // [n_layer]
    std::vector<uint64_t> weak_hit_cnt;    // [n_layer]
    std::vector<uint64_t> miss_cnt;        // [n_layer]
    std::vector<uint64_t> hit_cnt;         // [n_layer]
    std::vector<uint64_t> zero_miss_steps; // [n_layer]

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    // i477 (100% lossless S6 W-TinyLFU): compact 15 KB per-expert frequency sketch with periodic halving
    bool                 tinylfu_enable  = true;
    int32_t              tinylfu_margin  = 2;
    uint64_t             tinylfu_ops     = 0;
    uint64_t             tinylfu_blocked = 0;
    std::vector<uint8_t> tinylfu_freq; // [n_layer*n_expert]

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<uint64_t> fill_gen; // [n_slots] protects newly filled slots from cross-layer eviction in same batch
    uint64_t batch_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<int32_t> promo_cands;
    std::vector<int32_t> cpu_cands;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void begin_batch() { ++batch_gen; }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t n_group_layers = 0, int32_t n_eph = 0) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert       = n_expert;
        this->n_slots        = n_slots;
        this->n_ephemeral    = (n_eph > 0 && n_eph < n_slots) ? n_eph : 0;
        const int32_t lru_n  = n_slots - this->n_ephemeral;
        this->empty          = n_slots; // sentinel index for uncached experts (MUST stay n_slots!)
        this->n_group_layers = n_group_layers;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        n_res_layer.assign(n_layer, 0);
        prev.resize(n_slots, -1);
        next.resize(n_slots, -1);
        for (int32_t s = 0; s < lru_n; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < lru_n ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = lru_n - 1;
        list_of.assign(n_slots, 0);
        for (int32_t s = lru_n; s < n_slots; ++s) {
            list_of[s] = -1;
        }
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        tinylfu_freq.assign((size_t) n_layer*n_expert, 0);
        tinylfu_ops     = 0;
        tinylfu_blocked = 0;
        {
            const char * te = getenv("LLAMA_MOE_TINYLFU");
            tinylfu_enable = (te == nullptr || *te == '\0' || atoi(te) != 0);
            const char * tm = getenv("LLAMA_MOE_TINYLFU_MARGIN");
            tinylfu_margin = (tm != nullptr && *tm != '\0') ? std::clamp(atoi(tm), 0, 16) : 2;
        }
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        fill_gen.assign(n_slots, 0);
        batch_gen = 0;
        adap_alloc      = false;
        dyn_sg_track    = false;
        adap_step_cnt   = 0;
        adap_rebalances = 0;
        adap_migrations = 0;
        adap_dirty      = false;
        group_layers.clear();
        floor_layer.assign(n_layer, layer_floor());
        target_layer.assign(n_layer, n_group_layers > 0 ? capacity() / n_group_layers : capacity());
        max_layer.assign(n_layer, adap_max_slots);
        layer_rate_w.assign(n_layer, 1.0f);
        layer_util_w.assign(n_layer, 1.0f);
        weak_hit_cnt.assign(n_layer, 0);
        miss_cnt.assign(n_layer, 0);
        hit_cnt.assign(n_layer, 0);
        zero_miss_steps.assign(n_layer, 0);
    }

    void configure_adap_alloc(bool enable, const std::vector<int32_t> & grp_layers, int32_t min_slots, int32_t max_slots, int32_t window, bool ced_quotas = false) {
        group_layers = grp_layers;
        adap_window  = std::max<int32_t>(1, window);
        const int32_t cap = capacity();
        const int32_t L   = (int32_t) group_layers.size();
        if (!enable || L <= 1 || cap < L) {
            adap_alloc = false;
            std::fill(floor_layer.begin(), floor_layer.end(), layer_floor());
            std::fill(target_layer.begin(), target_layer.end(), L > 0 ? cap / L : cap);
            std::fill(max_layer.begin(), max_layer.end(), n_expert);
            std::fill(layer_rate_w.begin(), layer_rate_w.end(), 1.0f);
            std::fill(layer_util_w.begin(), layer_util_w.end(), 1.0f);
            return;
        }
        adap_alloc = true;
        const int32_t base = cap / L;
        const int32_t rem  = cap % L;
        adap_min_slots = std::clamp<int32_t>(min_slots, 1, std::max<int32_t>(1, base));
        const int32_t max_lo = std::min<int32_t>(n_expert, std::max<int32_t>(adap_min_slots, base + (rem > 0 ? 1 : 0)));
        adap_max_slots = std::clamp<int32_t>(max_slots, max_lo, n_expert);
        double w_sum = 0.0;
        for (int32_t i = 0; i < L; ++i) {
            const int32_t il = group_layers[i];
            float rw = 1.0f;
            int32_t mc = adap_max_slots;
            if (ced_quotas && (int32_t) floor_layer.size() == 40) {
                // i385 (U12-Scoped, 100% lossless): CED 2:1-weighted non-uniform layer quotas for DeepSeek-V4.1-Flash
                if (il == 0 || il == 1) {
                    rw = 1.00f; mc = std::min(adap_max_slots, 64);
                } else if (il == 2 || il == 8 || il == 14 || il == 20) {
                    rw = 1.25f; mc = std::min(adap_max_slots, 80); // Global CSA2 KV anchors
                } else if (il >= 3 && il <= 19) {
                    rw = 0.50f; mc = std::max(adap_min_slots, std::min(adap_max_slots, 28)); // 2:1 pooled encoder
                } else if (il >= 37 && il <= 39) {
                    rw = 1.15f; mc = std::min(adap_max_slots, 96); // DSpark tap anchors
                } else {
                    rw = 1.00f; mc = std::min(adap_max_slots, 96); // Full-rate decoder core
                }
            }
            layer_rate_w[il] = rw;
            max_layer[il]    = std::clamp<int32_t>(mc, adap_min_slots, n_expert);
            layer_util_w[il] = rw;
            w_sum += (double) rw;
        }
        int32_t assigned = 0;
        for (int32_t i = 0; i < L; ++i) {
            const int32_t il = group_layers[i];
            int32_t t = (ced_quotas && w_sum > 0.0)
                ? (int32_t) std::lround((double) cap * (double) layer_rate_w[il] / w_sum)
                : (base + (i < rem ? 1 : 0));
            t = std::clamp<int32_t>(t, adap_min_slots, max_layer[il]);
            target_layer[il] = t;
            assigned += t;
        }
        // Normalize exact sum == cap
        while (assigned < cap) {
            bool prog = false;
            for (int32_t i = L - 1; i >= 0 && assigned < cap; --i) {
                const int32_t il = group_layers[i];
                if (target_layer[il] < max_layer[il]) { target_layer[il]++; assigned++; prog = true; }
            }
            if (!prog) { break; }
        }
        while (assigned > cap) {
            bool prog = false;
            for (int32_t i = 0; i < L && assigned > cap; ++i) {
                const int32_t il = group_layers[i];
                if (target_layer[il] > adap_min_slots) { target_layer[il]--; assigned--; prog = true; }
            }
            if (!prog) { break; }
        }
        for (int32_t i = 0; i < L; ++i) {
            const int32_t il = group_layers[i];
            floor_layer[il] = std::max(adap_min_slots, target_layer[il] / 2);
        }
    }

    void decay_window_counts() {
        for (int32_t il : group_layers) {
            weak_hit_cnt[il]    >>= 1;
            miss_cnt[il]        >>= 1;
            hit_cnt[il]         >>= 1;
            zero_miss_steps[il] >>= 1;
        }
    }

    void rebalance_adap_alloc() {
        const size_t n_grp = group_layers.size();
        if (!adap_alloc || n_grp <= 1) {
            return;
        }
        std::vector<double> util(floor_layer.size(), 0.0);
        std::vector<int32_t> active;
        active.reserve(n_grp);
        double util_sum = 0.0;
        for (int32_t il : group_layers) {
            const uint64_t tot = hit_cnt[il] + miss_cnt[il];
            if (tot == 0) {
                continue;
            }
            // i488 (100% lossless): Anchor layers L0,1,38,39 are now 100% hard-pinned in Tier-2 RAM (i485, ssd_anc=0),
            // so the old i424 edge_w=2.5 bonus was hoarding 317+ VRAM slots on flat-distribution edge layers while starving
            // high-skew interior layers (L6..L33) down to 12 slots. Allocate VRAM purely by true marginal hit pressure!
            // i502 (100% lossless): Marginal-yield utility prevents flat-entropy layers from hoarding 96 slots
            // and starving interior layers (e.g. live i501 L37:0). Anchors L0,1,38,39 are RAM-pinned (i485, ssd=0).
            const bool is_anc_40 = (n_grp == 40) && (il == 0 || il == 1 || il == 38 || il == 39);
            const double miss_pressure = (double) miss_cnt[il] / (double) tot;
            const double marginal_hit  = (double) weak_hit_cnt[il] / (double) std::max<int32_t>(1, n_res_layer[il]);
            const double starve_bonus  = std::max(0.0, (16.0 - (double) n_res_layer[il]) / 16.0) * miss_pressure * 0.50;
            // i504: Soften anchor VRAM penalty (0.50 -> 0.75) so high-churn L38/L39 aren't starved (real trace: 37.5% VRAM vs 90.8% L0/1).
            static const double anc_w_ssd_env = [] {
                const char * v = getenv("LLAMA_MOE_ADAP_ANCHOR_W_SSD");
                return (v != nullptr && *v != '\0') ? std::clamp(atof(v), 0.25, 2.0) : 0.75;
            }();
            const double w_ssd         = is_anc_40 ? anc_w_ssd_env : 1.00;
            const double u             = (0.20 * miss_pressure + 0.80 * marginal_hit + starve_bonus) * (double) layer_rate_w[il] * w_ssd;
            util[il] = u;
            util_sum += u;
            active.push_back(il);
        }
        if (!active.empty()) {
            const double mean_util = util_sum / (double) active.size();
            if (mean_util > 1e-12) {
                for (int32_t il : active) {
                    layer_util_w[il] = std::clamp((float) (util[il] / mean_util), 0.35f, 3.0f);
                }
                std::vector<int32_t> hi_cands;
                std::vector<int32_t> lo_cands;
                hi_cands.reserve(active.size());
                lo_cands.reserve(active.size());
                static const int32_t anc_min_env = [] {
                    const char * v = getenv("LLAMA_MOE_ADAP_ANCHOR_MIN");
                    return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 0, 96) : 0;
                }();
                auto layer_min_of = [&](int32_t il) -> int32_t {
                    const bool is_anc_40 = (n_grp == 40) && (il == 0 || il == 1 || il == 38 || il == 39);
                    return (is_anc_40 && anc_min_env > 0)
                        ? std::clamp<int32_t>(anc_min_env, adap_min_slots, max_layer[il])
                        : adap_min_slots;
                };
                for (int32_t il : active) {
                    if (target_layer[il] < max_layer[il]) { hi_cands.push_back(il); }
                    if (target_layer[il] > layer_min_of(il)) { lo_cands.push_back(il); }
                }
                std::sort(hi_cands.begin(), hi_cands.end(), [&](int32_t a, int32_t b) {
                    return util[a] != util[b] ? util[a] > util[b] : a < b;
                });
                std::sort(lo_cands.begin(), lo_cands.end(), [&](int32_t a, int32_t b) {
                    return util[a] != util[b] ? util[a] < util[b] : a < b;
                });
                const size_t k_mig   = std::max<size_t>(1, std::min<size_t>(12, n_grp / 3));
                const size_t n_pairs = std::min({ k_mig, hi_cands.size(), lo_cands.size() });
                for (size_t p = 0; p < n_pairs; ++p) {
                    const int32_t hi = hi_cands[p];
                    const int32_t lo = lo_cands[p];
                    // drwolfen v6.14.0 placement hysteresis (Batch #6: default 3.00 cuts migrations -7.4% on real 208-step trace)
                    static const double rebal_ratio_env = [] {
                        const char * v = getenv("LLAMA_MOE_ADAP_REBAL_RATIO");
                        return (v != nullptr && *v != '\0') ? std::clamp(atof(v), 1.0, 5.0) : 3.00;
                    }();
                    if (hi == lo || util[hi] <= util[lo] * rebal_ratio_env) {
                        break;
                    }
                    const int32_t delta = std::min<int32_t>(4, std::min(max_layer[hi] - target_layer[hi], target_layer[lo] - layer_min_of(lo)));
                    if (delta > 0) {
                        target_layer[hi] += delta;
                        target_layer[lo] -= delta;
                        adap_migrations  += (uint64_t) delta;
                    }
                }
                for (int32_t il : group_layers) {
                    floor_layer[il] = std::max(adap_min_slots, target_layer[il] / 2);
                }
                adap_rebalances++;
            }
        }
        decay_window_counts();
    }

    bool step_adap_alloc() {
        if ((!adap_alloc && !dyn_sg_track) || !adap_dirty) {
            return false;
        }
        if (adap_alloc && !dyn_sg_track && group_layers.size() <= 1) {
            return false;
        }
        adap_dirty = false;
        adap_step_cnt++;
        return (adap_step_cnt % (uint64_t) adap_window == 0);
    }

    // unlink the last n slots from list 0 at init for zero-hole concurrent H2D staging
    void reserve_free(int32_t n, std::vector<int32_t> & out) {
        n = std::max<int32_t>(0, std::min<int32_t>(n, n_slots - 1));
        if (n <= 0) { return; }
        const int32_t new_tail = n_slots - n - 1;
        next[new_tail] = -1;
        tail[0] = new_tail;
        for (int32_t s = n_slots - n; s < n_slots; ++s) {
            prev[s] = -1;
            next[s] = -1;
            list_of[s] = -1;
            out.push_back(s);
        }
        n_reserved += n;
    }

    // i431: Pin a VRAM slot while deferred async H2D DMA is in flight (prevents re-eviction in layers il+1..39)
    void pin_deferred(int32_t s) {
        if (s < 0 || s >= n_slots) { return; }
        const int c = list_of[s];
        if (c < 0) { return; }
        if (prev[s] >= 0) { next[prev[s]] = next[s]; } else { head[c] = next[s]; }
        if (next[s] >= 0) { prev[next[s]] = prev[s]; } else { tail[c] = prev[s]; }
        prev[s] = -1;
        next[s] = -1;
        list_of[s] = -3;
    }

    // i431: Commit a deferred-H2D VRAM slot back into LRU and expose it in slot_map[il][e]
    void unpin_deferred(int32_t s, int32_t il, int32_t e) {
        if (s < 0 || s >= n_slots || list_of[s] != -3) { return; }
        const int c = (key_of[s] >= 0) ? class_of(key_of[s]) : 0;
        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) { next[tail[c]] = s; } else { head[c] = s; }
        tail[c] = s;
        list_of[s] = c;
        if (il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr && e >= 0 && e < n_expert) {
            slot_map[il][e] = s;
        }
    }

    // i405.1: Evict ONLY slots [lo .. hi) for tiered partial prefill borrow, keeping [0 .. lo) 100% warm in VRAM!
    void evict_slot_range(int32_t lo, int32_t hi) {
        lo = std::max<int32_t>(0, lo);
        hi = std::min<int32_t>(n_slots, hi);
        for (int32_t s = lo; s < hi; ++s) {
            const int c = list_of[s];
            if (c < 0) {
                continue; // reserved (-1) or already borrowed (-2)
            }
            if (prev[s] >= 0) { next[prev[s]] = next[s]; } else { head[c] = next[s]; }
            if (next[s] >= 0) { prev[next[s]] = prev[s]; } else { tail[c] = prev[s]; }
            prev[s] = -1;
            next[s] = -1;
            list_of[s] = -2;
            if (key_of[s] >= 0) {
                const int32_t il = key_of[s] / n_expert;
                const int32_t e  = key_of[s] % n_expert;
                if (il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr) {
                    slot_map[il][e] = empty;
                }
                if (il >= 0 && il < (int32_t) n_res_layer.size() && n_res_layer[il] > 0) {
                    n_res_layer[il]--;
                }
                if (n_filled > 0) {
                    n_filled--;
                }
                key_of[s] = -1;
            }
            fill_gen[s] = 0;
        }
    }

    // i405.1 / i419.4: Return borrowed empty slots [lo .. hi) to HEAD of list 0 (eviction front)
    // so victim() consumes empty slots immediately and n_filled returns to capacity() within ~2 steps
    // (restoring share_q and exact_gating instead of stranding empty slots behind occupied ones at tail[0]).
    void restore_slot_range(int32_t lo, int32_t hi) {
        lo = std::max<int32_t>(0, lo);
        hi = std::min<int32_t>(n_slots, hi);
        for (int32_t s = hi - 1; s >= lo; --s) {
            if (list_of[s] != -2) {
                continue;
            }
            prev[s] = -1;
            next[s] = head[0];
            if (head[0] >= 0) {
                prev[head[0]] = s;
            } else {
                tail[0] = s;
            }
            head[0] = s;
            list_of[s] = 0;
        }
    }

    // i404: Clear all active (non-reserved) slots cleanly for prefill VRAM handoff while preserving
    // reserved staging slots (list_of == -1) and AdapMoE learned layer weights.
    void clear_slots_keep_reserved() {
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        std::fill(n_res_layer.begin(), n_res_layer.end(), 0);
        n_filled = 0;
        int32_t last_free = -1;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (list_of[s] < 0) {
                continue; // keep reserved staging slot untouched
            }
            if (key_of[s] >= 0) {
                const int32_t il = key_of[s] / n_expert;
                const int32_t e  = key_of[s] % n_expert;
                if (il >= 0 && il < (int32_t) slot_map.size() && slot_map[il] != nullptr) {
                    slot_map[il][e] = empty;
                }
                key_of[s] = -1;
            }
            fill_gen[s] = 0;
            list_of[s]  = 0;
            prev[s]     = last_free;
            next[s]     = -1;
            if (last_free >= 0) {
                next[last_free] = s;
            } else {
                head[0] = s;
            }
            last_free = s;
        }
        tail[0] = last_free;
    }

    // atomically splice pre-uploaded s_new into v's LRU position and unlink v
    void swap_slot(int32_t v, int32_t s_new) {
        const int c = list_of[v];
        const int32_t p = prev[v];
        const int32_t n = next[v];
        prev[s_new] = p;
        next[s_new] = n;
        list_of[s_new] = (int8_t) c;
        if (p >= 0) { next[p] = s_new; } else { head[c] = s_new; }
        if (n >= 0) { prev[n] = s_new; } else { tail[c] = s_new; }
        prev[v] = -1;
        next[v] = -1;
        list_of[v] = -1;
        const int32_t key = key_of[v];
        key_of[s_new] = key;
        key_of[v] = -1;
        fill_gen[s_new] = batch_gen;
        if (key >= 0) {
            slot_map[key_layer(key)][key_expert(key)] = s_new;
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return crf[key] >= 1.0f ? std::min(n_class - 1, (int) std::log2(crf[key])) : 0;
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 2.0 (class 1) so newly admitted domain experts are not immediately cannibalized by stale .mcp slots
    void use(int32_t il, int32_t key) {
        const float prev = decayed_crf(il, key);
        crf[key]      = (prev == 0.0f) ? 2.0f : (prev + 1.0f);
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    double slot_evict_score(int32_t s, int c) const {
        const int32_t key = key_of[s];
        if (key < 0) {
            return 1e30;
        }
        const int32_t old_il = key_layer(key);
        const int64_t age    = clock[old_il] - last_use[key];
        double score = std::ldexp((double) (adap_alloc ? std::max<int64_t>(1, age) : age), -c); // age/2^class
        if (adap_alloc) {
            score /= (double) std::max(0.01f, layer_util_w[old_il]);
            if (n_res_layer[old_il] > target_layer[old_il]) {
                // i342: Squared excess ratio overrides class 2..4 decay on bloated layers (e.g. L38/L39)
                const double ratio = (double) n_res_layer[old_il] / (double) std::max<int32_t>(1, target_layer[old_il]);
                score *= 4.0 * ratio * ratio;
            }
        }
        return score;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il, bool skip_batch, int32_t floor) const {
        int32_t best_s     = -1;
        double  best_score = -1.0;
        int     peek       = 0;
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (skip_batch && batch_gen > 0 && fill_gen[s] == batch_gen) {
                continue;
            }
            const int32_t key = key_of[s];
            if (is_selected(il, key)) {
                continue;
            }
            if (floor > 0 && key >= 0) {
                const int32_t old_il = key_layer(key);
                const int32_t fl_il  = adap_alloc ? floor_layer[old_il] : floor;
                if (fl_il > 0 && n_res_layer[old_il] <= fl_il) {
                    continue;
                }
            }
            if (!adap_alloc || key < 0 || n_res_layer[key_layer(key)] > target_layer[key_layer(key)]) {
                return s;
            }
            const double sc = slot_evict_score(s, c);
            if (sc > best_score) {
                best_s     = s;
                best_score = sc;
            }
            if (++peek >= 16) {
                break;
            }
        }
        return best_s;
    }

    int32_t victim(int32_t il, bool strict_batch = false) const {
        // i502: Enforce adap_min_slots on attempts 0..1 so interior layers (e.g. L37) never drain to n_res=0
        const int32_t fl = adap_alloc ? adap_min_slots : layer_floor();
        // i270: Evict same-batch surplus (n_res_layer > fl) before relaxing floor to 0 so cold SG layers warm in 1 ubatch.
        // strict_batch skips attempt 1 so multi-layer simultaneous plans (resolve_tid_groups) never evict same-batch slots.
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (strict_batch && attempt == 1) { continue; }
            const bool    skip_batch = (attempt == 0 || attempt == 2);
            const int32_t floor      = (attempt < 2) ? fl : 0;
            int32_t res = -1;
            double res_score = -1.0;
            for (int c = 0; c < n_class; ++c) {
                const int32_t s = candidate(c, il, skip_batch, floor);
                if (s < 0) {
                    continue;
                }
                const int32_t key = key_of[s];
                if (key < 0) {
                    return s; // unused slot
                }
                const double score = slot_evict_score(s, c);
                if (score > res_score) {
                    res       = s;
                    res_score = score;
                }
            }
            if (res >= 0) {
                return res;
            }
        }
        GGML_ABORT("no MoE cache victim");
    }

    struct fill {
        int32_t expert;
        int32_t slot;
        int32_t evict_il = -1;
        int32_t evict_e  = -1;
    };

    struct exact_gate {
        bool     enabled     = false;
        int32_t  max_fills   = 0;
        float    min_crf     = 3.0f;
        float    vict_ratio  = 1.60f;
        size_t * n_fills     = nullptr;
        size_t * n_to_cpu    = nullptr;
        size_t * n_no_ram    = nullptr;
        size_t * n_low_crf   = nullptr;
        size_t * n_capped    = nullptr;
        bool     no_ssd_fill = false;
        const uint8_t * tok_hits = nullptr; // i333: batch token hit count per expert (n_tok >= 2)
        bool     apex_part    = false;      // i399 (Apex): token-load CPU||GPU partitioner (100% lossless)
        int32_t  apex_min_tok = 3;
    };

    void commit_fill(int32_t il, int32_t e, int32_t s, const uint8_t * draft_only, std::vector<fill> & fills, bool keep_c0 = false) {
        int32_t ev_il = -1;
        int32_t ev_e  = -1;
        if (key_of[s] >= 0) {
            ev_il = key_layer(key_of[s]);
            ev_e  = key_expert(key_of[s]);
            slot_map[ev_il][ev_e] = empty;
            n_res_layer[ev_il]--;
        } else {
            n_filled++;
        }
        const int32_t key = make_key(il, e);
        if (!keep_c0 && draft_only != nullptr && draft_only[e] != 0) {
            use(il, key);
        }
        key_of[s]       = key;
        slot_map[il][e] = s;
        n_res_layer[il]++;
        fill_gen[s]     = batch_gen;
        move(s, keep_c0 ? 0 : class_of(key));
        fills.push_back({ e, s, ev_il, ev_e });
    }

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F, typename RamFn>
    bool plan_impl(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool strict_batch,
            const uint8_t * draft_only, const exact_gate & gate, RamFn && in_ram, bool track_adap = false) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids[i] < 0) {
                continue;
            }
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) capacity()) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        // i337: Prompt eval (n_tokens > 16) does not inflate crf or promote slots out of class 0,
        // so one-off prompt experts rotate in class 0 instead of evicting warm decode-hot experts.
        const bool skip_crf = (n_tokens > 32);
        misses.clear();
        size_t n_draft_only_misses = 0;
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            const bool is_donly_miss = (n_zero > 0) && (slots[e] >= n_slots) && (draft_only != nullptr && draft_only[e] != 0);
            if (!is_donly_miss && !skip_crf) {
                use(il, key);
                if (tinylfu_enable && (size_t) key < tinylfu_freq.size()) {
                    if (tinylfu_freq[key] < 255) {
                        tinylfu_freq[key]++;
                    }
                    if ((++tinylfu_ops & 65535ULL) == 0ULL) {
                        for (uint8_t & f : tinylfu_freq) { f >>= 1; }
                    }
                }
            }
            if (slots[e] < n_slots) {
                if (adap_alloc && track_adap && n_tokens <= 32 && list_of[slots[e]] >= 0 && list_of[slots[e]] <= 1) {
                    weak_hit_cnt[il]++;
                }
                if (!skip_crf) {
                    move(slots[e], class_of(key));
                }
                n_hit++;
            } else {
                misses.push_back(e);
                if (is_donly_miss) { n_draft_only_misses++; }
            }
        }
        if ((adap_alloc || dyn_sg_track) && track_adap && n_tokens <= 32) {
            const uint64_t n_miss_total = (uint64_t) misses.size();
            hit_cnt[il]  += (uint64_t) n_hit;
            miss_cnt[il] += n_miss_total;
            if (n_miss_total <= 2) {
                zero_miss_steps[il]++;
            }
            adap_dirty = true;
        }

        size_t n_c = 0;
        if (gate.enabled) {
            if (!misses.empty()) {
                promo_cands.clear();
                cpu_cands.clear();
                for (int32_t e : misses) {
                    const bool is_donly = (n_zero > 0) && (draft_only != nullptr && draft_only[e] != 0);
                    if (is_donly) {
                        cpu_cands.push_back(e);
                        if (gate.n_to_cpu) { (*gate.n_to_cpu)++; }
                        continue;
                    }
                    if (!in_ram(e)) {
                        cpu_cands.push_back(e);
                        if (gate.n_no_ram) { (*gate.n_no_ram)++; }
                        if (gate.n_to_cpu) { (*gate.n_to_cpu)++; }
                        continue;
                    }
                    const int32_t key = make_key(il, e);
                    const uint8_t n_hits = gate.tok_hits ? std::max<uint8_t>(1, gate.tok_hits[e]) : (uint8_t) 1;
                    const float hit_mul = (float) n_hits;
                    const float cand_crf = ((last_use[key] >= 0 && crf[key] > 0.0f) ? decayed_crf(il, key) : 0.0f) * hit_mul;
                    // i338.1 + i486: Starved layers (n_res < target) promote at lower crf (1.0) and bypass Apex's 6.0 wall
                    // so AdapMoE immediately refills skewed hot layers (Twin v5.2 W75/W88 unlocker, 100% lossless).
                    const bool starved_layer = (adap_alloc && n_res_layer[il] < target_layer[il]);
                    float eff_min_crf = starved_layer ? std::min(gate.min_crf, 1.0f) : gate.min_crf;
                    // i399 (Apex): On multi-token verify (n_tokens >= 2), keep 1-token RAM misses in-situ on CPU unless super-hot (>= 2x min_crf),
                    // while prioritizing heavy multi-token misses (n_hits >= apex_min_tok) for GPU H2D offload.
                    if (gate.apex_part && n_tokens >= 2 && gate.tok_hits != nullptr) {
                        if (n_hits == 1 && !starved_layer) {
                            eff_min_crf = std::max(eff_min_crf * 2.0f, 6.0f);
                        } else if ((int32_t) n_hits >= gate.apex_min_tok) {
                            eff_min_crf = std::min(eff_min_crf, 1.0f);
                        }
                    }
                    if (cand_crf < eff_min_crf) {
                        cpu_cands.push_back(e);
                        if (gate.n_low_crf) { (*gate.n_low_crf)++; }
                        if (gate.n_to_cpu)  { (*gate.n_to_cpu)++; }
                        continue;
                    }
                    promo_cands.push_back(e);
                }
                if (!promo_cands.empty()) {
                    if (gate.max_fills > 0 && promo_cands.size() > 1) {
                        std::sort(promo_cands.begin(), promo_cands.end(), [&](int32_t a, int32_t b) {
                            const uint8_t ha = gate.tok_hits ? std::max<uint8_t>(1, gate.tok_hits[a]) : (uint8_t) 1;
                            const uint8_t hb = gate.tok_hits ? std::max<uint8_t>(1, gate.tok_hits[b]) : (uint8_t) 1;
                            if (gate.apex_part && n_tokens >= 2 && gate.tok_hits != nullptr) {
                                const bool heavy_a = (int32_t) ha >= gate.apex_min_tok;
                                const bool heavy_b = (int32_t) hb >= gate.apex_min_tok;
                                if (heavy_a != heavy_b) { return heavy_a; }
                            }
                            const float ca = decayed_crf(il, make_key(il, a)) * (float) ha;
                            const float cb = decayed_crf(il, make_key(il, b)) * (float) hb;
                            return ca != cb ? ca > cb : a < b;
                        });
                    }
                    int32_t promoted = 0;
                    for (int32_t e : promo_cands) {
                        if (promoted < gate.max_fills) {
                            // Never evict slots already filled in this ubatch when gating exact promotions
                            const int32_t s = victim(il, /*strict_batch=*/true);
                            if (batch_gen > 0 && fill_gen[s] == batch_gen) {
                                cpu_cands.push_back(e);
                                if (gate.n_capped) { (*gate.n_capped)++; }
                                if (gate.n_to_cpu) { (*gate.n_to_cpu)++; }
                                continue;
                            }
                            const int32_t v_key = key_of[s];
                            const float v_crf = (v_key >= 0 && last_use[v_key] >= 0 && crf[v_key] > 0.0f)
                                ? decayed_crf(key_layer(v_key), v_key) : 0.0f;
                            const uint8_t n_hits = gate.tok_hits ? std::max<uint8_t>(1, gate.tok_hits[e]) : (uint8_t) 1;
                            const float hit_mul = (float) n_hits;
                            const float cand_crf = decayed_crf(il, make_key(il, e)) * hit_mul;
                            const float eff_vict_ratio = (gate.apex_part && n_tokens >= 2 && gate.tok_hits != nullptr && (int32_t) n_hits >= gate.apex_min_tok)
                                ? (gate.vict_ratio * 0.8f) : gate.vict_ratio;
                            bool allow_promo = false;
                            if (adap_alloc) {
                                const int32_t old_il     = (v_key >= 0) ? key_layer(v_key) : -1;
                                const float   cand_scale = (n_res_layer[il] < target_layer[il] ? 1.25f : 0.85f) * layer_util_w[il];
                                // i338: Apply surplus victim discount matching slot_evict_score so starved layers reclaim surplus slots
                                const float   surplus_w  = (old_il >= 0 && n_res_layer[old_il] > target_layer[old_il]) ? 0.25f : 1.0f;
                                const float   vict_scale = (old_il >= 0) ? (layer_util_w[old_il] * surplus_w) : 1.0f;
                                allow_promo = (cand_crf * cand_scale > v_crf * eff_vict_ratio * vict_scale);
                                // i338.1: Hard surplus ceiling — block already-bloated layers (e.g. L38/L39) from stealing non-surplus slots
                                if (n_res_layer[il] >= target_layer[il] + 6 && (old_il < 0 || n_res_layer[old_il] <= target_layer[old_il] + 4)) {
                                    allow_promo = false;
                                }
                            } else {
                                allow_promo = (cand_crf > v_crf * eff_vict_ratio);
                            }
                            if (allow_promo && tinylfu_enable && v_key >= 0 && !tinylfu_freq.empty()) {
                                const int32_t c_key = make_key(il, e);
                                const int32_t old_il = key_layer(v_key);
                                const bool starving_reclaim = adap_alloc && old_il >= 0 &&
                                    n_res_layer[old_il] > target_layer[old_il] + 2 &&
                                    n_res_layer[il] < target_layer[il];
                                // i486 (100% lossless): Multi-token hot experts (n_hits >= 3 in active batch) bypass W-TinyLFU
                                // stale-history blocking so VRAM adapts rapidly to active domains (Twin v5.2 W75/W88 unlocker).
                                const bool multi_tok_hot = (n_tokens >= 4 && n_hits >= 3);
                                if (!starving_reclaim && !multi_tok_hot && (size_t) c_key < tinylfu_freq.size() && (size_t) v_key < tinylfu_freq.size()) {
                                    if ((int32_t) tinylfu_freq[c_key] < (int32_t) tinylfu_freq[v_key] + tinylfu_margin) {
                                        allow_promo = false;
                                        tinylfu_blocked++;
                                    }
                                }
                            }
                            if (allow_promo) {
                                commit_fill(il, e, s, draft_only, fills, skip_crf);
                                promoted++;
                                if (gate.n_fills) { (*gate.n_fills)++; }
                                continue;
                            }
                            cpu_cands.push_back(e);
                            if (gate.n_low_crf) { (*gate.n_low_crf)++; }
                            if (gate.n_to_cpu)  { (*gate.n_to_cpu)++; }
                        } else {
                            cpu_cands.push_back(e);
                            if (gate.n_capped) { (*gate.n_capped)++; }
                            if (gate.n_to_cpu) { (*gate.n_to_cpu)++; }
                        }
                    }
                }
                misses.swap(cpu_cands);
            }
            n_c = misses.size();
        } else {
            // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
            // i274/i283: Keep anchor-first ordering while allowing balanced VRAM promotion (now 10+ GB/s via parallel ram_ring)
            size_t n_no_ram_misses = 0;
            if (gate.no_ssd_fill) {
                for (int32_t e : misses) {
                    const bool is_donly = (n_zero > 0) && (draft_only != nullptr && draft_only[e] != 0);
                    if (!is_donly && !in_ram(e)) {
                        n_no_ram_misses++;
                        if (gate.n_no_ram) { (*gate.n_no_ram)++; }
                        if (gate.n_to_cpu) { (*gate.n_to_cpu)++; }
                    }
                }
            }
            const size_t n_forced_cpu = n_draft_only_misses + n_no_ram_misses;
            n_c = std::min(std::max(n_cpu(misses.size()), n_forced_cpu), misses.size());
        }
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const bool da = (draft_only != nullptr && draft_only[a] != 0);
                const bool db = (draft_only != nullptr && draft_only[b] != 0);
                if (da != db) { return da; } // draft-only misses first -> CPU zero-slots
                if (gate.no_ssd_fill) {
                    const bool na = !in_ram(a);
                    const bool nb = !in_ram(b);
                    if (na != nb) { return na; } // !in_ram misses next -> CPU zero-slots (never sync SSD fill during warmup)
                }
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il, strict_batch);
            commit_fill(il, e, s, draft_only, fills, skip_crf);
        }
        clock[il] += n_tokens;
        return true;
    }

    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool strict_batch = false,
            const uint8_t * draft_only = nullptr) {
        return plan_impl(il, ids, n_ids, n_tokens, n_used, n_zero, std::forward<F>(n_cpu), fills, cpu, n_hit,
            strict_batch, draft_only, exact_gate{}, [](int32_t) { return true; });
    }

    template <typename F, typename RamFn>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, bool strict_batch,
            const uint8_t * draft_only, const exact_gate & gate, RamFn && in_ram, bool track_adap = false) {
        return plan_impl(il, ids, n_ids, n_tokens, n_used, n_zero, std::forward<F>(n_cpu), fills, cpu, n_hit,
            strict_batch, draft_only, gate, std::forward<RamFn>(in_ram), track_adap);
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

static inline size_t llama_moe_expert_bytes(const ggml_tensor * t) {
    return t != nullptr ? (size_t) t->ne[1] * t->nb[1] : 0;
}

static inline size_t llama_moe_expert_span(const ggml_tensor * t) {
    if (t == nullptr || t->ne[2] <= 0) {
        return 0;
    }
    return (size_t) (t->ne[2] - 1) * t->nb[2] + llama_moe_expert_bytes(t);
}

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || llama_moe_expert_bytes(a[i]) != llama_moe_expert_bytes(b[i])) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// memory the page cache of the model files can use: MemAvailable, or less under a cgroup memory limit, 0 if unknown
static size_t llama_moe_cache_mem_available() {
#if defined(__linux__)
    size_t avail = 0;
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        size_t kib;
        std::string unit;
        while (f >> key >> kib) {
            std::getline(f, unit);
            if (key == "MemAvailable:") {
                avail = kib*1024;
                break;
            }
        }
    }
    std::string cg;
    {
        std::ifstream f("/proc/self/cgroup");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("0::", 0) == 0) {
                cg = line.substr(3);
            }
        }
    }
    auto read_file = [](const std::string & path) {
        std::ifstream f(path);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    // the limits of the cgroup and of its parents, the file pages charged to them can be reclaimed
    while (!cg.empty()) {
        const std::string dir = "/sys/fs/cgroup" + cg;
        const std::string max = read_file(dir + "/memory.max");
        if (!max.empty() && max.rfind("max", 0) != 0) {
            const size_t limit   = std::strtoull(max.c_str(), nullptr, 10);
            const size_t current = std::strtoull(read_file(dir + "/memory.current").c_str(), nullptr, 10);
            size_t file = 0;
            std::istringstream stat(read_file(dir + "/memory.stat"));
            std::string key;
            size_t val;
            while (stat >> key >> val) {
                if (key == "file") {
                    file = val;
                    break;
                }
            }
            const size_t used     = current > file ? current - file : 0;
            const size_t cg_avail = limit > used ? limit - used : 0;
            avail = avail == 0 ? cg_avail : std::min(avail, cg_avail);
        }
        const size_t pos = cg.find_last_of('/');
        cg = pos == std::string::npos || pos == 0 ? "" : cg.substr(0, pos);
    }
    return avail;
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (size_t) st.ullAvailPhys : 0;
#else
    return 0;
#endif
}

static int read_sysfs_numa_int(const char * path) {
    FILE * f = fopen(path, "r");
    if (!f) { return -1; }
    int val = -1;
    if (fscanf(f, "%d", &val) != 1) { val = -1; }
    fclose(f);
    return val;
}

static int detect_numa_node_from_dev(unsigned int maj, unsigned int min) {
#if defined(__linux__)
    struct stat st_n1 = {};
    if (stat("/sys/devices/system/node/node1", &st_n1) != 0) { return -1; }
    char path[256];
    snprintf(path, sizeof(path), "/sys/dev/block/%u:%u/device/numa_node", maj, min);
    int node = read_sysfs_numa_int(path);
    if (node >= 0) { return node; }
    snprintf(path, sizeof(path), "/sys/dev/block/%u:%u/../device/numa_node", maj, min);
    node = read_sysfs_numa_int(path);
    if (node >= 0) { return node; }
    snprintf(path, sizeof(path), "/sys/dev/block/%u:%u/slaves", maj, min);
    if (DIR * d = opendir(path)) {
        struct dirent * ent;
        while ((ent = readdir(d)) != nullptr) {
            if (ent->d_name[0] == '.') { continue; }
            const std::string base = std::string(path) + "/" + ent->d_name;
            node = read_sysfs_numa_int((base + "/device/numa_node").c_str());
            if (node >= 0) { closedir(d); return node; }
            node = read_sysfs_numa_int((base + "/../device/numa_node").c_str());
            if (node >= 0) { closedir(d); return node; }
        }
        closedir(d);
    }
    if (DIR * d = opendir("/sys/class/nvme")) {
        struct dirent * ent;
        while ((ent = readdir(d)) != nullptr) {
            if (ent->d_name[0] == '.') { continue; }
            const std::string p = std::string("/sys/class/nvme/") + ent->d_name + "/device/numa_node";
            node = read_sysfs_numa_int(p.c_str());
            if (node >= 0) { closedir(d); return node; }
        }
        closedir(d);
    }
#else
    GGML_UNUSED(maj); GGML_UNUSED(min);
#endif
    return -1;
}

static int detect_gpu_numa_node(ggml_backend_t backend) {
#if defined(__linux__)
    struct stat st_n1 = {};
    if (stat("/sys/devices/system/node/node1", &st_n1) != 0) { return -1; }
    if (backend != nullptr) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        if (dev != nullptr) {
            ggml_backend_dev_props props = {};
            ggml_backend_dev_get_props(dev, &props);
            if (props.device_id != nullptr && props.device_id[0] != '\0') {
                std::string bdf(props.device_id);
                const size_t vpos = bdf.find("-v");
                if (vpos != std::string::npos) { bdf.resize(vpos); }
                const std::string p = "/sys/bus/pci/devices/" + bdf + "/numa_node";
                const int node = read_sysfs_numa_int(p.c_str());
                if (node >= 0) { return node; }
            }
        }
    }
#else
    GGML_UNUSED(backend);
#endif
    return -1;
}

static void mbind_preferred_node(void * ptr, size_t len, int node) {
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_MEMPOLICY)
    if (ptr == nullptr || len == 0 || node < 0 || node >= 63) { return; }
    const uintptr_t p0 = ((uintptr_t) ptr + 4095u) & ~uintptr_t(4095u);
    const uintptr_t p1 = ((uintptr_t) ptr + len) & ~uintptr_t(4095u);
    if (p1 <= p0) { return; }
    const unsigned long mask = 1UL << node;
    if (syscall(__NR_mbind, (void *) p0, (size_t) (p1 - p0), MPOL_PREFERRED, &mask, 64, MPOL_MF_MOVE) != 0) {
        syscall(__NR_mbind, (void *) p0, (size_t) (p1 - p0), MPOL_PREFERRED, &mask, 64, 0);
    }
#else
    GGML_UNUSED(ptr); GGML_UNUSED(len); GGML_UNUSED(node);
#endif
}

struct scoped_numa_preferred {
    bool active = false;
    int old_mode = 0;
    unsigned long old_mask = 0;
    bool have_old = false;
    explicit scoped_numa_preferred(int node) {
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_MEMPOLICY) && defined(__NR_set_mempolicy)
        if (node >= 0 && node < 63) {
#ifdef __NR_get_mempolicy
            if (syscall(__NR_get_mempolicy, &old_mode, &old_mask, 64, nullptr, 0) == 0) {
                have_old = true;
            }
#endif
            const unsigned long mask = 1UL << node;
            if (syscall(__NR_set_mempolicy, MPOL_PREFERRED, &mask, 64) == 0) {
                active = true;
            }
        }
#else
        GGML_UNUSED(node);
#endif
    }
    ~scoped_numa_preferred() {
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_MEMPOLICY) && defined(__NR_set_mempolicy)
        if (active) {
            if (have_old && old_mode != MPOL_DEFAULT && old_mode != MPOL_LOCAL) {
                syscall(__NR_set_mempolicy, old_mode, &old_mask, 64);
            } else {
                syscall(__NR_set_mempolicy, MPOL_DEFAULT, nullptr, 0);
            }
        }
#endif
    }
};

static bool pin_thread_to_numa_node(int node) {
#if defined(__linux__)
    if (node < 0) { return false; }
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    std::ifstream f(path);
    std::string line;
    if (!std::getline(f, line) || line.empty()) { return false; }
    cpu_set_t mask;
    CPU_ZERO(&mask);
    const char * p = line.c_str();
    while (*p) {
        char * end = nullptr;
        long a = strtol(p, &end, 10);
        if (end == p) { break; }
        long b = a;
        if (*end == '-') {
            b = strtol(end + 1, &end, 10);
        }
        for (long cpu = a; cpu <= b && cpu < CPU_SETSIZE; ++cpu) {
            if (cpu >= 0) { CPU_SET((int) cpu, &mask); }
        }
        p = (*end == ',') ? end + 1 : end;
    }
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) == 0) {
        cpu_set_t inter;
        CPU_AND(&inter, &mask, &cur);
        if (CPU_COUNT(&inter) > 0) { mask = inter; }
    }
    if (CPU_COUNT(&mask) == 0) { return false; }
    return sched_setaffinity(0, sizeof(mask), &mask) == 0;
#else
    GGML_UNUSED(node);
    return false;
#endif
}

#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_IO_URING)
struct linux_uring_ctx {
    struct req {
        int       fd     = -1;
        uint8_t * buf    = nullptr;
        size_t    size   = 0;
        size_t    n_need = 0;
        size_t    offs   = 0;
        size_t    align  = 4096;
    };

    int        ring_fd   = -1;
    void     * sq_ptr    = nullptr;
    size_t     sq_sz     = 0;
    void     * cq_ptr    = nullptr;
    size_t     cq_sz     = 0;
    struct io_uring_sqe * sqes = nullptr;
    size_t     sqes_sz   = 0;

    uint32_t * sq_head   = nullptr;
    uint32_t * sq_tail   = nullptr;
    uint32_t * sq_mask   = nullptr;
    uint32_t * sq_array  = nullptr;

    uint32_t * cq_head   = nullptr;
    uint32_t * cq_tail   = nullptr;
    uint32_t * cq_mask   = nullptr;
    struct io_uring_cqe * cqes = nullptr;

    uint32_t   sq_entries = 0;
    std::mutex mu;

    bool init(uint32_t entries = 256) {
        const char * env = getenv("LLAMA_MOE_IO_URING");
        if (env != nullptr && atoi(env) == 0) {
            return false;
        }
        struct io_uring_params p = {};
        ring_fd = (int) syscall(__NR_io_uring_setup, entries, &p);
        if (ring_fd < 0 && entries > 128) {
            p = {};
            ring_fd = (int) syscall(__NR_io_uring_setup, 128u, &p);
        }
        if (ring_fd < 0) {
            const int err = errno;
            static std::atomic<bool> warned_uring{false};
            if (!warned_uring.exchange(true, std::memory_order_relaxed)) {
                if (err == EPERM || err == ENOSYS) {
                    LLAMA_LOG_WARN("moe_cache: io_uring_setup blocked (errno=%d: %s) — likely Docker/seccomp policy; falling back to pread (may slow SSD/Engram I/O)\n",
                                   err, strerror(err));
                } else if (err == ENOMEM) {
                    LLAMA_LOG_WARN("moe_cache: io_uring_setup failed with ENOMEM (check RLIMIT_MEMLOCK); falling back to pread\n");
                } else {
                    LLAMA_LOG_WARN("moe_cache: io_uring_setup failed (errno=%d: %s); falling back to pread\n", err, strerror(err));
                }
            }
            const char * strict_env = getenv("LLAMA_MOE_IO_URING_STRICT");
            if (strict_env != nullptr && atoi(strict_env) != 0) {
                throw std::runtime_error(format("moe_cache: LLAMA_MOE_IO_URING_STRICT=1 and io_uring_setup failed (errno=%d: %s)", err, strerror(err)));
            }
            return false;
        }
        static std::atomic<bool> logged_uring_ok{false};
        if (!logged_uring_ok.exchange(true, std::memory_order_relaxed)) {
            LLAMA_LOG_INFO("moe_cache: io_uring startup probe OK (sq_entries=%u, features=0x%x)\n",
                           p.sq_entries, p.features);
        }
        sq_entries = p.sq_entries;
        sq_sz = p.sq_off.array + p.sq_entries * sizeof(uint32_t);
        cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            if (cq_sz > sq_sz) { sq_sz = cq_sz; }
            cq_sz = sq_sz;
        }
        sq_ptr = mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQ_RING);
        if (sq_ptr == MAP_FAILED) { sq_ptr = nullptr; destroy(); return false; }
        if (p.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ptr = sq_ptr;
        } else {
            cq_ptr = mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_CQ_RING);
            if (cq_ptr == MAP_FAILED) { cq_ptr = nullptr; destroy(); return false; }
        }
        sqes_sz = p.sq_entries * sizeof(struct io_uring_sqe);
        sqes = (struct io_uring_sqe *) mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd, IORING_OFF_SQES);
        if (sqes == MAP_FAILED) { sqes = nullptr; destroy(); return false; }

        auto * sqb = (uint8_t *) sq_ptr;
        auto * cqb = (uint8_t *) cq_ptr;
        sq_head  = (uint32_t *) (sqb + p.sq_off.head);
        sq_tail  = (uint32_t *) (sqb + p.sq_off.tail);
        sq_mask  = (uint32_t *) (sqb + p.sq_off.ring_mask);
        sq_array = (uint32_t *) (sqb + p.sq_off.array);

        cq_head  = (uint32_t *) (cqb + p.cq_off.head);
        cq_tail  = (uint32_t *) (cqb + p.cq_off.tail);
        cq_mask  = (uint32_t *) (cqb + p.cq_off.ring_mask);
        cqes     = (struct io_uring_cqe *) (cqb + p.cq_off.cqes);
        return true;
    }

    void destroy() {
        if (sqes) { munmap(sqes, sqes_sz); sqes = nullptr; }
        if (cq_ptr && cq_ptr != sq_ptr) { munmap(cq_ptr, cq_sz); }
        cq_ptr = nullptr;
        if (sq_ptr) { munmap(sq_ptr, sq_sz); sq_ptr = nullptr; }
        if (ring_fd >= 0) { close(ring_fd); ring_fd = -1; }
    }

    ~linux_uring_ctx() { destroy(); }

    bool ready() const { return ring_fd >= 0; }

    struct async_state {
        std::vector<req>     reqs;
        std::vector<size_t>  done_bytes;
        std::vector<uint8_t> done;
        std::vector<size_t>  retry_q;
        size_t               next_idx = 0;
        uint32_t             inflight = 0;
        bool                 ok       = true;
    };

    uint32_t sq_free() const {
        const uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
        const uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        const uint32_t used = tail - head;
        return used < sq_entries ? (sq_entries - used) : 0;
    }

    void push_sqe(const req & r, size_t off_done, uint64_t user_data) {
        const uint32_t tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        const uint32_t slot = tail & *sq_mask;
        struct io_uring_sqe & sqe = sqes[slot];
        memset(&sqe, 0, sizeof(sqe));
        sqe.opcode    = IORING_OP_READ;
        sqe.fd        = r.fd;
        sqe.off       = r.offs + off_done;
        sqe.addr      = (uint64_t) (uintptr_t) (r.buf + off_done);
        sqe.len       = (uint32_t) (r.size - off_done);
        sqe.user_data = user_data;
        sq_array[slot] = slot;
        __atomic_store_n(sq_tail, tail + 1, __ATOMIC_RELEASE);
    }

    long enter(uint32_t submitted, uint32_t min_comp) const {
        long ret;
        do {
            ret = syscall(__NR_io_uring_enter, ring_fd, submitted, min_comp,
                min_comp > 0 ? IORING_ENTER_GETEVENTS : 0u, nullptr, 0);
        } while (ret < 0 && errno == EINTR);
        return ret;
    }

    template <typename OnDone, typename StopPred>
    bool drive_async_locked(async_state & st, OnDone && on_done, StopPred && should_stop) {
        const uint32_t max_inflight = std::max<uint32_t>(1, std::min<uint32_t>(128, sq_entries / 2));
        uint32_t pending_sq = 0;
        uint32_t zero_submits = 0;
        while (st.inflight > pending_sq || (st.ok && (pending_sq > 0 || st.next_idx < st.reqs.size() || !st.retry_q.empty()))) {
            if (pending_sq == 0 && should_stop()) {
                return st.ok;
            }
            uint32_t submitted = 0;
            if (st.ok) {
                const uint32_t cap = std::min<uint32_t>(max_inflight, st.inflight + sq_free());
                while (st.inflight < cap && (!st.retry_q.empty() || st.next_idx < st.reqs.size())) {
                    size_t idx;
                    if (!st.retry_q.empty()) {
                        idx = st.retry_q.back();
                        st.retry_q.pop_back();
                    } else {
                        idx = st.next_idx++;
                    }
                    push_sqe(st.reqs[idx], st.done_bytes[idx], (uint64_t) idx);
                    st.inflight++;
                    submitted++;
                }
            }
            uint32_t head = __atomic_load_n(cq_head, __ATOMIC_RELAXED);
            uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            if (!st.ok && pending_sq > 0 && ring_fd >= 0) {
                const uint32_t cur_tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
                __atomic_store_n(sq_tail, cur_tail - pending_sq, __ATOMIC_RELEASE);
                st.inflight -= pending_sq;
                pending_sq = 0;
            }
            const uint32_t to_submit = st.ok ? (pending_sq + submitted) : 0u;
            if (to_submit > 0 || (st.inflight > pending_sq && head == tail)) {
                const uint32_t min_comp = (st.inflight > pending_sq && head == tail) ? 1u : 0u;
                const auto te0 = std::chrono::steady_clock::now();
                const long ret = enter(to_submit, min_comp);
                const int saved_errno = (ret < 0) ? errno : 0;
                const double enter_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count() * 1000.0;
                if (enter_ms > 500.0) {
                    LLAMA_LOG_WARN("moe_cache: io_uring_enter STALL %.1f ms (ring_fd=%d, to_submit=%u, min_comp=%u, inflight=%u, ret=%ld, errno=%d)\n",
                        enter_ms, ring_fd, to_submit, min_comp, st.inflight, ret, saved_errno);
                }
                if (ret < 0) {
                    st.ok = false;
                    if (pending_sq + submitted > 0 && ring_fd >= 0) {
                        const uint32_t cur_tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
                        __atomic_store_n(sq_tail, cur_tail - (pending_sq + submitted), __ATOMIC_RELEASE);
                        st.inflight -= (pending_sq + submitted);
                        pending_sq = 0;
                    }
                    // Drain any previously submitted in-flight CQEs so kernel DMA never writes
                    // into freed/reused buffers and orphaned CQEs never corrupt future batches.
                    if (st.inflight > 0 && to_submit > 0 && enter(0, 1) >= 0) {
                        tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                    } else {
                        if (st.inflight > 0) {
                            destroy(); // taint ring so orphaned CQEs are never reaped by a later batch
                        }
                        break;
                    }
                } else {
                    if (to_submit > 0) {
                        const uint32_t got = std::min<uint32_t>(to_submit, (uint32_t) ret);
                        if (got < to_submit) {
                            LLAMA_LOG_WARN("moe_cache: io_uring_enter short submit %u/%u (inflight=%u, min_comp=%u)\n",
                                got, to_submit, st.inflight, min_comp);
                        }
                        pending_sq = to_submit - got;
                        if (got == 0) {
                            if (++zero_submits >= 8) {
                                LLAMA_LOG_WARN("moe_cache: io_uring_enter zero-submit loop abort (pending_sq=%u, inflight=%u)\n",
                                    pending_sq, st.inflight);
                                st.ok = false;
                                if (ring_fd >= 0) {
                                    const uint32_t cur_tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
                                    __atomic_store_n(sq_tail, cur_tail - pending_sq, __ATOMIC_RELEASE);
                                    st.inflight -= pending_sq;
                                    pending_sq = 0;
                                }
                                if (st.inflight == 0) { break; }
                            }
                        } else {
                            zero_submits = 0;
                        }
                    }
                    tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
                }
            }
            while (head != tail) {
                const struct io_uring_cqe & cqe = cqes[head & *cq_mask];
                const size_t idx = (size_t) cqe.user_data;
                const int32_t res = cqe.res;
                head++;
                st.inflight--;
                if (res == -EINTR || res == -EAGAIN) {
                    if (st.ok) {
                        st.retry_q.push_back(idx);
                    } else {
                        st.done[idx] = 1;
                        on_done(idx, false);
                    }
                } else if (res <= 0) {
                    st.ok = false;
                    st.done[idx] = 1;
                    on_done(idx, false);
                } else {
                    const req & r = st.reqs[idx];
                    if (st.done_bytes[idx] + (size_t) res < r.n_need) {
                        const size_t nxt = (st.done_bytes[idx] + (size_t) res) & ~(r.align - 1);
                        if (nxt <= st.done_bytes[idx]) {
                            st.ok = false;
                            st.done[idx] = 1;
                            on_done(idx, false);
                        } else if (st.ok) {
                            st.done_bytes[idx] = nxt;
                            st.retry_q.push_back(idx);
                        } else {
                            st.done[idx] = 1;
                            on_done(idx, false);
                        }
                    } else {
                        st.done[idx] = 1;
                        on_done(idx, true);
                    }
                }
            }
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
            if (pending_sq == 0 && should_stop()) {
                return st.ok;
            }
        }
        if (!st.ok) {
            if (pending_sq > 0 && ring_fd >= 0) {
                const uint32_t cur_tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
                __atomic_store_n(sq_tail, cur_tail - pending_sq, __ATOMIC_RELEASE);
                st.inflight -= pending_sq;
                pending_sq = 0;
            }
            st.retry_q.clear();
            st.next_idx = st.reqs.size();
            for (size_t idx = 0; idx < st.reqs.size(); ++idx) {
                if (st.done[idx] == 0) {
                    st.done[idx] = 1;
                    on_done(idx, false);
                }
            }
        }
        return st.ok;
    }

    template <typename OnDone>
    bool drive_async_locked(async_state & st, OnDone && on_done) {
        return drive_async_locked(st, std::forward<OnDone>(on_done), [] { return false; });
    }

    template <typename OnDone, typename StopPred>
    bool reap_async_until(async_state & st, OnDone && on_done, StopPred && should_stop) {
        if (st.reqs.empty()) { return true; }
        std::lock_guard<std::mutex> lock(mu);
        if (ring_fd < 0) {
            st.ok = false;
            return false;
        }
        return drive_async_locked(st, std::forward<OnDone>(on_done), std::forward<StopPred>(should_stop));
    }

    // i463 (BP1): Append new requests onto an already-active async_state without reaping in-flight SQEs first,
    // enabling multi-layer QD=12..24 overlap (layer il's down overlaps layer il+1's gate+up on NVMe).
    bool append_async(async_state & st) {
        if (st.reqs.empty()) { return true; }
        std::lock_guard<std::mutex> lock(mu);
        if (ring_fd < 0) { st.ok = false; return false; }
        if (st.done_bytes.size() < st.reqs.size()) {
            st.done_bytes.resize(st.reqs.size(), 0);
            st.done.resize(st.reqs.size(), 0);
        }
        const uint32_t max_inflight = std::max<uint32_t>(1, std::min<uint32_t>(128, sq_entries / 2));
        const uint32_t orig_tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        const uint32_t cap = std::min<uint32_t>(max_inflight, st.inflight + sq_free());
        uint32_t submitted = 0;
        while (st.inflight < cap && st.next_idx < st.reqs.size()) {
            const size_t idx = st.next_idx++;
            push_sqe(st.reqs[idx], 0, (uint64_t) idx);
            st.inflight++;
            submitted++;
        }
        if (submitted > 0) {
            const long ret = enter(submitted, 0);
            if (ret < 0) {
                __atomic_store_n(sq_tail, orig_tail, __ATOMIC_RELEASE);
                st.inflight -= submitted;
                st.next_idx -= submitted;
                return false;
            }
            const uint32_t got = std::min<uint32_t>(submitted, (uint32_t) ret);
            if (got < submitted) {
                const uint32_t unsub = submitted - got;
                LLAMA_LOG_WARN("moe_cache: io_uring append short submit %u/%u\n", got, submitted);
                __atomic_store_n(sq_tail, orig_tail + got, __ATOMIC_RELEASE);
                st.inflight -= unsub;
                st.next_idx -= unsub;
            }
        }
        return true;
    }

    // Non-blocking submit of up to sq_entries reads; call reap_async later to complete
    bool submit_async(async_state & st) {
        if (st.reqs.empty()) { return true; }
        std::lock_guard<std::mutex> lock(mu);
        if (ring_fd < 0) { st.ok = false; return false; }
        st.done_bytes.assign(st.reqs.size(), 0);
        st.done.assign(st.reqs.size(), 0);
        st.retry_q.clear();
        st.next_idx = 0;
        st.inflight = 0;
        st.ok = true;
        const uint32_t orig_tail = __atomic_load_n(sq_tail, __ATOMIC_RELAXED);
        const uint32_t cap = std::min<uint32_t>(sq_entries, sq_free());
        uint32_t submitted = 0;
        while (st.inflight < cap && st.next_idx < st.reqs.size()) {
            const size_t idx = st.next_idx++;
            push_sqe(st.reqs[idx], 0, (uint64_t) idx);
            st.inflight++;
            submitted++;
        }
        if (submitted > 0) {
            const long ret = enter(submitted, 0);
            if (ret <= 0) {
                __atomic_store_n(sq_tail, orig_tail, __ATOMIC_RELEASE);
                st.ok = false;
                st.inflight = 0;
                st.next_idx = 0;
                return false;
            }
            const uint32_t got = std::min<uint32_t>(submitted, (uint32_t) ret);
            if (got < submitted) {
                const uint32_t unsub = submitted - got;
                LLAMA_LOG_WARN("moe_cache: io_uring submit short submit %u/%u\n", got, submitted);
                __atomic_store_n(sq_tail, orig_tail + got, __ATOMIC_RELEASE);
                st.inflight -= unsub;
                st.next_idx -= unsub;
            }
        }
        return true;
    }

    template <typename OnDone>
    bool reap_async(async_state & st, OnDone && on_done) {
        std::lock_guard<std::mutex> lock(mu);
        if (ring_fd < 0) {
            st.ok = false;
            for (size_t idx = 0; idx < st.reqs.size(); ++idx) {
                if (st.done[idx] == 0) {
                    st.done[idx] = 1;
                    on_done(idx, false);
                }
            }
            return false;
        }
        return drive_async_locked(st, std::forward<OnDone>(on_done));
    }

    // Submit up to sq_entries/2 reads in flight at once; handles short reads cleanly
    bool read_batch(const std::vector<req> & reqs) {
        if (reqs.empty()) { return true; }
        async_state st;
        st.reqs = reqs;
        st.done_bytes.assign(reqs.size(), 0);
        st.done.assign(reqs.size(), 0);
        std::lock_guard<std::mutex> lock(mu);
        if (ring_fd < 0) { return false; }
        return drive_async_locked(st, [](size_t, bool) {});
    }
};
#endif

// reads host experts from the mmap'd model files with O_DIRECT into a ring of pinned slots, and uploads each slot as soon as its read is done
// when the model does not fit in RAM, an upload from mmap reads the missing pages one fault at a time, and faults from more threads wait on the page cache lock of the file
struct moe_cache_reader {
    using requant_fn_t = bool (*)(ggml_backend_t, ggml_tensor *, const void *, size_t, int, size_t, int64_t);

    struct range {
        ggml_tensor   * dst;
        size_t          offs; // in dst
        const uint8_t * src;  // in a mapping
        size_t          size;
        int             src_type   = -1;
        int64_t         nelem      = 0;
        requant_fn_t    requant_fn = nullptr;
    };

    struct host_req {
        const uint8_t * src;
        size_t          size;
        uint8_t       * dst;
    };

    static constexpr int32_t n_threads = 12;
    static constexpr size_t  slot_size = 20ull*1024*1024; // 20 MiB per read: 1 single O_DIRECT op per 18.8 MB MXFP4 [gate,up,down] stripe
    static constexpr int32_t n_slots   = 16;              // 320 MiB pinned staging per device (16 concurrent 20 MiB slots)

#ifdef _WIN32
    using native_file = HANDLE; // opened for overlapped I/O, so that the reads of the threads run concurrently
#else
    using native_file = int;
#endif

    struct file {
        const uint8_t * addr;
        size_t size;
        size_t align;
        std::unique_ptr<llama_file> f;
        native_file fd;
    };

    struct sub_copy {
        ggml_tensor   * dst;
        size_t          dst_offs;
        const uint8_t * src;
        size_t          buf_offs; // offset within piece.buf
        size_t          n;
        int             src_type   = -1;
        int64_t         nelem      = 0;
        requant_fn_t    requant_fn = nullptr;
    };

    // a read into a slot and the upload(s) from it (coalesces contiguous [gate, up, down] stripes into 1 read)
    struct piece {
        native_file     fd;
        size_t          offs;   // aligned
        size_t          size;   // aligned
        size_t          n_need; // bytes that must be read, less than size at the end of the file
        size_t          align;
        uint8_t       * buf;    // the slot, nullptr if the piece is uploaded from src
        std::vector<sub_copy> subs;
    };

    struct slot {
        uint8_t            * data;
        ggml_backend_event_t event; // recorded after the upload from the slot, nullptr if the device has no events
        bool                 busy;
    };

    struct stage {
        ggml_backend_buffer_ptr buf;
        std::vector<slot> slots;
        size_t next = 0; // slot of the next piece
    };

    std::vector<file> files;
    std::unordered_map<ggml_backend_t, stage> stages;
    std::atomic<bool>   ok{true}; // false after a failed read, then the uploads read through mmap
    std::atomic<size_t> bytes{0}; // read with direct I/O (atomic for concurrent uring / uring_bg)
    int nvme_node = -1;
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_IO_URING)
    std::unique_ptr<linux_uring_ctx> uring;
    std::unique_ptr<linux_uring_ctx> uring_bg;  // i277: dedicated background ring for worker_loop (SG refresh)
    std::unique_ptr<linux_uring_ctx> uring_ram; // dedicated background ring for ram_admit_thread (no mutex contention with SG refresh)
    static constexpr int kPopLanes = 4;
    std::unique_ptr<linux_uring_ctx> uring_pop_lanes[kPopLanes]; // i505: 4 lock-free lanes eliminate pop_st.mu inversion under DEFER_CPU=4/5
#endif

    // the workers read pieces[n_taken, n_ready), the calling thread uploads them in order
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<piece>   pieces;
    std::vector<uint8_t> state; // of each piece: 0 = pending, 1 = read, 2 = failed
    size_t n_ready = 0;
    size_t n_taken = 0;
    bool   stop    = false;

    moe_cache_reader(const llama_model & model, const std::vector<ggml_backend_t> & backends) {
#if defined(__linux__) || defined(_WIN32)
        size_t align_max = 1;
        for (const auto & m : model.get_mappings()) {
            auto f = std::make_unique<llama_file>(m.path.c_str(), "rb", true);
            const size_t align = f->read_alignment();
            if (!f->has_direct_io() || f->size() != m.size || align == 0 || (align & (align - 1)) != 0 || align > slot_size) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#ifdef _WIN32
            const HANDLE fd = ReOpenFile((HANDLE) _get_osfhandle(f->file_id()), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED);
            if (fd == INVALID_HANDLE_VALUE) {
                LLAMA_LOG_WARN("%s: no direct I/O for %s, its experts are read through mmap\n", __func__, m.path.c_str());
                continue;
            }
#else
            const int fd = f->file_id();
#endif
            align_max = std::max(align_max, align);
            files.push_back({ (const uint8_t *) m.addr, m.size, align, std::move(f), fd });
        }
        if (files.empty()) {
            LLAMA_LOG_WARN("%s: the experts are not mmap'd from the model files, direct I/O is not used\n", __func__);
            return;
        }
#if defined(__linux__)
        {
            struct stat fst = {};
            if (fstat(files[0].fd, &fst) == 0) {
                nvme_node = detect_numa_node_from_dev(major(fst.st_dev), minor(fst.st_dev));
            }
        }
#endif
        for (ggml_backend_t backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend);
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
            const int gpu_node = detect_gpu_numa_node(backend);
            ggml_backend_buffer_ptr buf;
            {
                scoped_numa_preferred numa_gpu(gpu_node);
                buf.reset(buft ? ggml_backend_buft_alloc_buffer(buft, n_slots*slot_size) : nullptr);
            }
            uint8_t * base = buf ? (uint8_t *) ggml_backend_buffer_get_base(buf.get()) : nullptr;
            if (base == nullptr || (uintptr_t) base % align_max != 0) {
                LLAMA_LOG_WARN("%s: no pinned buffer for %s, its experts are read through mmap\n", __func__, ggml_backend_name(backend));
                continue;
            }
            mbind_preferred_node(base, (size_t) n_slots * slot_size, gpu_node);
            stage & st = stages[backend];
            st.buf = std::move(buf);
            for (int32_t i = 0; i < n_slots; ++i) {
                st.slots.push_back({ base + i*slot_size, ggml_backend_event_new(dev), false });
            }
        }
        if (stages.empty()) {
            return;
        }
        for (int32_t i = 0; i < n_threads; ++i) {
            workers.emplace_back([this] { worker(); });
        }
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_IO_URING)
        {
            auto u = std::make_unique<linux_uring_ctx>();
            if (u->init(256)) {
                uring = std::move(u);
            }
            scoped_numa_preferred numa_nvme(nvme_node);
            auto ub = std::make_unique<linux_uring_ctx>();
            if (ub->init(256)) {
                uring_bg = std::move(ub);
            }
            auto ur = std::make_unique<linux_uring_ctx>();
            if (ur->init(256)) {
                uring_ram = std::move(ur);
            }
            for (int lane = 0; lane < kPopLanes; ++lane) {
                auto up = std::make_unique<linux_uring_ctx>();
                if (up->init(256)) {
                    uring_pop_lanes[lane] = std::move(up);
                }
            }
        }
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O (%s), %d threads, %d pinned slots of %zu MiB per device\n",
            __func__, (uring && uring->ready()) ? "io_uring" : "pread", n_threads, n_slots, slot_size/1024/1024);
#else
        LLAMA_LOG_INFO("%s: reading the uploaded experts with direct I/O, %d threads, %d pinned slots of %zu MiB per device\n", __func__, n_threads, n_slots, slot_size/1024/1024);
#endif
#else
        GGML_UNUSED(model);
        GGML_UNUSED(backends);
        GGML_UNUSED(n_slots);
        LLAMA_LOG_WARN("%s: direct I/O is not supported on this platform, the experts are read through mmap\n", __func__);
#endif
    }

    ~moe_cache_reader() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            t.join();
        }
        // the backends may already be freed, the events belong to the devices
        for (auto & [backend, st] : stages) {
            for (slot & s : st.slots) {
                if (s.event) {
                    if (s.busy) {
                        ggml_backend_event_synchronize(s.event);
                    }
                    ggml_backend_event_free(s.event);
                }
            }
        }
#ifdef _WIN32
        for (const file & f : files) {
            CloseHandle(f.fd);
        }
#endif
    }

    const file * find(const uint8_t * p, size_t size) const {
        for (const file & f : files) {
            if (p >= f.addr && p + size <= f.addr + f.size) {
                return &f;
            }
        }
        return nullptr;
    }

    // a short read continues at an aligned offset
    static bool read_piece(const piece & p) {
#if defined(__linux__) || defined(_WIN32)
        size_t done = 0;
        while (done < p.n_need) {
#ifdef _WIN32
            struct tl_event_t {
                HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                ~tl_event_t() { if (h != nullptr) { CloseHandle(h); } }
            };
            thread_local tl_event_t tl_ev;
            if (tl_ev.h == nullptr) {
                return false;
            }
            ResetEvent(tl_ev.h);
            const uint64_t offs = p.offs + done;
            OVERLAPPED ov = {};
            ov.Offset     = (DWORD) offs;
            ov.OffsetHigh = (DWORD) (offs >> 32);
            ov.hEvent     = tl_ev.h;
            DWORD n = 0;
            const bool res = (ReadFile(p.fd, p.buf + done, (DWORD) (p.size - done), nullptr, &ov) || GetLastError() == ERROR_IO_PENDING) &&
                GetOverlappedResult(p.fd, &ov, &n, TRUE);
            if (!res || n == 0) {
                return false;
            }
#else
            const ssize_t n = pread(p.fd, p.buf + done, p.size - done, (off_t) (p.offs + done));
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
#endif
            if (done + (size_t) n >= p.n_need) {
                break;
            }
            const size_t next = (done + (size_t) n) & ~(p.align - 1);
            if (next <= done) {
                return false;
            }
            done = next;
        }
        return true;
#else
        GGML_UNUSED(p);
        return false;
#endif
    }

    void worker() {
        pin_thread_to_numa_node(nvme_node);
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            cv_work.wait(lock, [this] { return stop || n_taken < n_ready; });
            if (stop) {
                return;
            }
            const size_t i = n_taken++;
            const piece p = pieces[i];
            lock.unlock();
            const bool res = read_piece(p);
            lock.lock();
            state[i] = res ? 1 : 2;
            cv_done.notify_all();
        }
    }

    // the ranges outside of the mappings with direct I/O are uploaded from their source
    void upload(ggml_backend_t backend, const std::vector<range> & ranges) {
        const auto it = stages.find(backend);
        if (!ok || it == stages.end()) {
            for (const range & r : ranges) {
                if (r.requant_fn != nullptr) {
                    r.requant_fn(backend, r.dst, r.src, r.offs, r.src_type, r.size, r.nelem);
                } else {
                    ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                }
            }
            return;
        }
        stage & st = it->second;

        // the workers are idle between uploads; coalesce contiguous file ranges (e.g. [gate_e, up_e, down_e]) into 1 read
        pieces.clear();
        struct mapped_range {
            const file * f;
            size_t       offs;
            range        r;
        };
        std::vector<mapped_range> mranges;
        mranges.reserve(ranges.size());
        for (const range & r : ranges) {
            const file * f = (r.requant_fn != nullptr && r.size > slot_size) ? nullptr : find(r.src, r.size);
            if (f == nullptr) {
                if (r.requant_fn != nullptr) {
                    r.requant_fn(backend, r.dst, r.src, r.offs, r.src_type, r.size, r.nelem);
                } else {
                    ggml_backend_tensor_set_async(backend, r.dst, r.src, r.offs, r.size);
                }
                continue;
            }
            mranges.push_back({ f, (size_t) (r.src - f->addr), r });
        }
        std::sort(mranges.begin(), mranges.end(), [](const mapped_range & a, const mapped_range & b) {
            if (a.f != b.f) { return a.f < b.f; }
            return a.offs < b.offs;
        });

        for (size_t mi = 0; mi < mranges.size(); ) {
            const file * f = mranges[mi].f;
            if (mranges[mi].r.size > slot_size) {
                const range & r = mranges[mi].r;
                for (size_t done = 0; done < r.size; ) {
                    const size_t offs   = (size_t) (r.src - f->addr) + done;
                    const size_t skew   = offs & (f->align - 1);
                    const size_t n      = std::min(r.size - done, slot_size - skew);
                    const size_t n_read = GGML_PAD(skew + n, f->align);
                    const size_t start  = offs - skew;
                    piece p = { f->fd, start, n_read, std::min(n_read, f->size - start), f->align, nullptr, {} };
                    p.subs.push_back({ r.dst, r.offs + done, r.src + done, skew, n, r.src_type, r.nelem, r.requant_fn });
                    pieces.push_back(std::move(p));
                    done += n;
                }
                mi++;
                continue;
            }
            const size_t start_offs = mranges[mi].offs;
            const size_t skew0      = start_offs & (f->align - 1);
            const size_t aligned_st = start_offs - skew0;
            size_t end_offs         = start_offs + mranges[mi].r.size;
            size_t mj = mi + 1;
            while (mj < mranges.size() && mranges[mj].f == f && mranges[mj].offs == end_offs) {
                const size_t cand_end = mranges[mj].offs + mranges[mj].r.size;
                if (GGML_PAD(cand_end - aligned_st, f->align) > slot_size) {
                    break;
                }
                end_offs = cand_end;
                mj++;
            }
            const size_t n_read = GGML_PAD(end_offs - aligned_st, f->align);
            piece p = { f->fd, aligned_st, n_read, std::min(n_read, f->size - aligned_st), f->align, nullptr, {} };
            p.subs.reserve(mj - mi);
            for (size_t k = mi; k < mj; ++k) {
                p.subs.push_back({ mranges[k].r.dst, mranges[k].r.offs, mranges[k].r.src, mranges[k].offs - aligned_st, mranges[k].r.size,
                                   mranges[k].r.src_type, mranges[k].r.nelem, mranges[k].r.requant_fn });
            }
            pieces.push_back(std::move(p));
            mi = mj;
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            state.assign(pieces.size(), 0);
            n_ready = 0;
            n_taken = 0;
        }

        // keep up to n_slots reads in flight, a slot is reused once the upload from it is done
        size_t n_disp = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            while (ok && n_disp < pieces.size() && n_disp < i + st.slots.size()) {
                slot & s = st.slots[(st.next + n_disp) % st.slots.size()];
                if (s.busy) {
                    if (s.event) {
                        ggml_backend_event_synchronize(s.event);
                    } else {
                        ggml_backend_synchronize(backend);
                    }
                    s.busy = false;
                }
                pieces[n_disp].buf = s.data;
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    n_ready = ++n_disp;
                }
                cv_work.notify_one();
            }

            const piece & p = pieces[i];
            if (p.buf != nullptr) {
                std::unique_lock<std::mutex> lock(mutex);
                cv_done.wait(lock, [&] { return state[i] != 0; });
                if (state[i] == 2 && ok) {
                    LLAMA_LOG_WARN("%s: direct I/O read failed, reading the experts through mmap from now on\n", __func__);
                    ok = false;
                }
            }
            if (p.buf != nullptr && state[i] == 1) {
                for (const sub_copy & sc : p.subs) {
                    if (sc.requant_fn != nullptr) {
                        sc.requant_fn(backend, sc.dst, p.buf + sc.buf_offs, sc.dst_offs, sc.src_type, sc.n, sc.nelem);
                    } else {
                        ggml_backend_tensor_set_async(backend, sc.dst, p.buf + sc.buf_offs, sc.dst_offs, sc.n);
                    }
                    bytes += sc.n;
                }
                slot & s = st.slots[(st.next + i) % st.slots.size()];
                if (s.event) {
                    ggml_backend_event_record(s.event, backend);
                }
                s.busy = true;
            } else {
                for (const sub_copy & sc : p.subs) {
                    if (sc.requant_fn != nullptr) {
                        sc.requant_fn(backend, sc.dst, sc.src, sc.dst_offs, sc.src_type, sc.n, sc.nelem);
                    } else {
                        ggml_backend_tensor_set_async(backend, sc.dst, sc.src, sc.dst_offs, sc.n);
                    }
                }
            }
        }

        st.next = (st.next + n_disp) % st.slots.size();
    }

    // Thread-safe direct I/O read into an arbitrary host buffer (used by background sg_async_refresh worker_loop)
    bool read_to_host(const uint8_t * src, size_t nbytes, uint8_t * dst) {
#if defined(__linux__) || defined(_WIN32)
        if (!ok || nbytes == 0) {
            return false;
        }
        const file * f = find(src, nbytes);
        if (f == nullptr || f->align == 0) {
            return false;
        }
        struct tl_buf_t {
            uint8_t * ptr = nullptr;
            size_t    cap = 0;
            ~tl_buf_t() {
#ifdef _WIN32
                if (ptr) { _aligned_free(ptr); }
#else
                free(ptr);
#endif
            }
            uint8_t * ensure(size_t need, size_t align) {
                if (cap >= need && ptr != nullptr) { return ptr; }
#ifdef _WIN32
                if (ptr) { _aligned_free(ptr); }
                ptr = (uint8_t *) _aligned_malloc(need, align);
#else
                free(ptr);
                void * p = nullptr;
                ptr = (posix_memalign(&p, align, need) == 0) ? (uint8_t *) p : nullptr;
#endif
                cap = ptr ? need : 0;
                return ptr;
            }
        };
        thread_local tl_buf_t tl_buf;
        const size_t align = f->align;
        const size_t chunk_cap = slot_size;
        uint8_t * bounce = tl_buf.ensure(chunk_cap, std::max<size_t>(align, 4096));
        if (bounce == nullptr) {
            return false;
        }
        size_t off = 0;
        while (off < nbytes) {
            const uint64_t foffs = (size_t) (src + off - f->addr);
            const size_t   skew  = (size_t) (foffs % align);
            const size_t   take  = std::min<size_t>(nbytes - off, chunk_cap - skew - align);
            const size_t   need  = skew + take;
            const size_t   rsize = GGML_PAD(need, align);
            piece p = {};
            p.fd     = f->fd;
            p.offs   = (size_t) (foffs - skew);
            p.size   = rsize;
            p.n_need = need;
            p.align  = align;
            p.buf    = bounce;
            if (!read_piece(p)) {
                return false;
            }
            memcpy(dst + off, bounce + skew, take);
            off += take;
        }
        return true;
#else
        GGML_UNUSED(src); GGML_UNUSED(nbytes); GGML_UNUSED(dst);
        return false;
#endif
    }

    // Batched coalesced O_DIRECT read into host buffers using io_uring (Linux) or parallel pread
    // ring_sel: 0 = foreground uring, 1 = worker_loop uring_bg, 2 = ram_admit_thread uring_ram
    bool read_batch_to_host(const std::vector<host_req> & reqs, int ring_sel = 0) {
        if (reqs.empty()) { return true; }
        if (!ok) {
            for (const auto & r : reqs) { memcpy(r.dst, r.src, r.size); }
            return false;
        }
        struct item {
            const file * f;
            size_t       offs;
            host_req     r;
        };
        std::vector<item> items;
        items.reserve(reqs.size());
        for (const auto & r : reqs) {
            const file * f = find(r.src, r.size);
            if (f == nullptr || f->align == 0) {
                memcpy(r.dst, r.src, r.size);
                continue;
            }
            items.push_back({ f, (size_t) (r.src - f->addr), r });
        }
        if (items.empty()) { return true; }
        std::sort(items.begin(), items.end(), [](const item & a, const item & b) {
            if (a.f != b.f) { return a.f < b.f; }
            return a.offs < b.offs;
        });

        struct stripe {
            const file * f;
            size_t       aligned_st;
            size_t       n_read;
            size_t       n_need;
            size_t       i0, i1; // range in items
            uint8_t    * direct_dst = nullptr; // non-null if single aligned dst needs zero bounce copy
        };
        std::vector<stripe> stripes;
        for (size_t i = 0; i < items.size(); ) {
            const file * f = items[i].f;
            const size_t st0 = items[i].offs;
            const size_t skew0 = st0 & (f->align - 1);
            const size_t ast = st0 - skew0;
            // Fast path: if this item is already 4K-aligned on disk and in destination RAM (e.g. 6.0 MiB MXFP4 matrix
            // straight into MADV_HUGEPAGE Tier-2 Wired RAM), emit a zero-copy direct_dst IORING_OP_READ with zero
            // bounce allocation, zero page faults, and zero memcpy!
            if (skew0 == 0 && (items[i].r.size & (f->align - 1)) == 0 &&
                ((uintptr_t) items[i].r.dst & (f->align - 1)) == 0) {
                const size_t n_read = items[i].r.size;
                const size_t n_need = std::min(n_read, f->size - ast);
                stripes.push_back({ f, ast, n_read, n_need, i, i + 1, items[i].r.dst });
                i++;
                continue;
            }
            size_t end = st0 + items[i].r.size;
            size_t j = i + 1;
            while (j < items.size() && items[j].f == f && items[j].offs == end) {
                const size_t cend = items[j].offs + items[j].r.size;
                if (GGML_PAD(cend - ast, f->align) > slot_size) { break; }
                end = cend;
                j++;
            }
            const size_t n_read = GGML_PAD(end - ast, f->align);
            const size_t n_need = std::min(n_read, f->size - ast);
            stripes.push_back({ f, ast, n_read, n_need, i, j, nullptr });
            i = j;
        }

#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_IO_URING)
        linux_uring_ctx * uctx =
            (ring_sel == 2 && uring_ram && uring_ram->ready()) ? uring_ram.get() :
            (ring_sel >= 1 && uring_bg  && uring_bg->ready())  ? uring_bg.get()  :
            uring.get();
        if (uctx && uctx->ready()) {
            size_t bounce_total = 0;
            size_t align_max = 4096;
            for (const auto & s : stripes) {
                align_max = std::max(align_max, s.f->align);
                if (!s.direct_dst) {
                    bounce_total += GGML_PAD(s.n_read, s.f->align);
                }
            }
            uint8_t * bounce_mem = nullptr;
            if (bounce_total > 0) {
                void * p = nullptr;
                if (posix_memalign(&p, align_max, bounce_total) == 0) {
                    bounce_mem = (uint8_t *) p;
                }
            }
            if (bounce_total == 0 || bounce_mem != nullptr) {
                std::vector<linux_uring_ctx::req> ureqs;
                ureqs.reserve(stripes.size());
                std::vector<uint8_t *> sbufs(stripes.size(), nullptr);
                size_t boff = 0;
                for (size_t si = 0; si < stripes.size(); ++si) {
                    const auto & s = stripes[si];
                    uint8_t * dstp = s.direct_dst ? s.direct_dst : (bounce_mem + boff);
                    if (!s.direct_dst) { boff += GGML_PAD(s.n_read, s.f->align); }
                    sbufs[si] = dstp;
                    ureqs.push_back({ s.f->fd, dstp, s.n_read, s.n_need, s.aligned_st, s.f->align });
                }
                const auto trb0 = std::chrono::steady_clock::now();
                const bool uok = uctx->read_batch(ureqs);
                const double trb_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - trb0).count() * 1000.0;
                if (trb_ms > 500.0) {
                    size_t tot_rb = 0;
                    for (const auto & ur : ureqs) { tot_rb += ur.size; }
                    LLAMA_LOG_WARN("moe_cache: read_batch_to_host STALL %.1f ms (ring_sel=%d, stripes=%zu, bytes=%.1f MiB, ok=%d)\n",
                        trb_ms, ring_sel, ureqs.size(), tot_rb / 1048576.0, uok ? 1 : 0);
                }
                if (uok) {
                    for (size_t si = 0; si < stripes.size(); ++si) {
                        const auto & s = stripes[si];
                        if (!s.direct_dst) {
                            for (size_t k = s.i0; k < s.i1; ++k) {
                                memcpy(items[k].r.dst, sbufs[si] + (items[k].offs - s.aligned_st), items[k].r.size);
                                bytes.fetch_add(items[k].r.size, std::memory_order_relaxed);
                            }
                        } else {
                            bytes.fetch_add(items[s.i0].r.size, std::memory_order_relaxed);
                        }
                    }
                    free(bounce_mem);
                    return true;
                }
                free(bounce_mem);
            }
        }
#endif
        // Fallback: parallel read_to_host across items
        std::atomic<bool> all_dio{ true };
        const size_t n_thr = std::min<size_t>(8, stripes.size());
        auto do_stripe = [&](size_t si) {
            const auto & s = stripes[si];
            if (s.direct_dst) {
                piece p = {};
                p.fd = s.f->fd; p.offs = s.aligned_st; p.size = s.n_read; p.n_need = s.n_need;
                p.align = s.f->align; p.buf = s.direct_dst;
                if (!read_piece(p)) {
                    memcpy(items[s.i0].r.dst, items[s.i0].r.src, items[s.i0].r.size);
                    all_dio.store(false, std::memory_order_relaxed);
                }
                return;
            }
            for (size_t k = s.i0; k < s.i1; ++k) {
                if (!read_to_host(items[k].r.src, items[k].r.size, items[k].r.dst)) {
                    memcpy(items[k].r.dst, items[k].r.src, items[k].r.size);
                    all_dio.store(false, std::memory_order_relaxed);
                }
            }
        };
        if (n_thr > 1) {
            std::vector<std::thread> pool;
            pool.reserve(n_thr - 1);
            for (size_t t = 1; t < n_thr; ++t) {
                pool.emplace_back([&, t]() { for (size_t si = t; si < stripes.size(); si += n_thr) { do_stripe(si); } });
            }
            for (size_t si = 0; si < stripes.size(); si += n_thr) { do_stripe(si); }
            for (auto & th : pool) { th.join(); }
        } else {
            for (size_t si = 0; si < stripes.size(); ++si) { do_stripe(si); }
        }
        return all_dio.load(std::memory_order_relaxed);
    }
};

}

// Batch #7 (100% lossless): Process-local Engram L1 Wave-0 NVMe fence (zero header/.cuh edits).
static std::atomic<bool>                    g_engram_l1_busy{false};
static std::mutex                           g_engram_notify_mu;
static std::vector<std::condition_variable *> g_engram_notify_cvs;

static void llama_moe_engram_set_l1_busy(bool busy) {
    const bool prev = g_engram_l1_busy.exchange(busy, std::memory_order_acq_rel);
    if (prev && !busy) {
        std::lock_guard<std::mutex> lk(g_engram_notify_mu);
        for (std::condition_variable * cv : g_engram_notify_cvs) {
            if (cv != nullptr) {
                cv->notify_one();
            }
        }
    }
}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    using requant_set_fn = bool (*)(ggml_backend_t, ggml_tensor *, const void *, size_t, int, size_t, int64_t);
    using read_router_mailbox_fn_t = bool (*)(ggml_backend_t, const void *, const void *, int32_t *, size_t, float *);
    using h2d_begin_fn_t  = void (*)(ggml_backend_t);
    using h2d_copy_fn_t   = void (*)(ggml_backend_t, ggml_tensor *, const void *, size_t, size_t);
    using h2d_wait_fn_t   = void (*)(ggml_backend_t);
    using h2d_query_fn_t  = bool (*)(ggml_backend_t);
    using h2d_ev_rec_fn_t = void (*)(ggml_backend_t, ggml_backend_event_t);

    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        requant_set_fn requant_fn = nullptr;
        read_router_mailbox_fn_t read_router_mailbox_fn = nullptr;
        h2d_begin_fn_t h2d_begin_fn         = nullptr;
        h2d_copy_fn_t  h2d_copy_fn          = nullptr;
        h2d_wait_fn_t  h2d_wait_fn          = nullptr;
        h2d_copy_fn_t  h2d_copy_deferred_fn = nullptr;
        h2d_wait_fn_t  h2d_wait_deferred_fn = nullptr;
        h2d_wait_fn_t  h2d_sync_deferred_fn = nullptr;
        h2d_query_fn_t  h2d_query_deferred_fn = nullptr;
        h2d_ev_rec_fn_t h2d_event_record_fn   = nullptr;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget
        int numa_node = -1;

        // banks and their views (100% pure weight banks so top of d.buf can be lent to prefill in i404/i405)
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
        // i404: separate small metadata buffer (scale_banks, route_bias, slot_map_dev, renorm_dev, sg_logits_bank)
        ggml_context_ptr meta_ctx;
        ggml_backend_buffer_ptr meta_buf;
        size_t meta_buf_size = 0;
        ggml_backend_event_t sg_d2h_event = nullptr;

        // i271/i283: 128 MiB pinned host block-ring (16 x 8 MiB) with 4-thread parallel NUMA memcpy & wave events
        struct ram_promo_ring {
            static constexpr size_t DEFAULT_MIB   = 128;
            static constexpr size_t DEFAULT_CHUNK = 8ULL << 20;
            struct h2d_op {
                ggml_tensor   * dst;
                size_t          dst_offset;
                const uint8_t * src;
                size_t          nbytes;
            };
            struct copy_pool {
                struct task { uint8_t * dst; const uint8_t * src; size_t nbytes; };
                std::mutex mu;
                std::condition_variable cv_work, cv_done;
                std::vector<std::thread> workers;
                std::vector<task> tasks;
                std::atomic<size_t> next_idx{0};
                uint64_t gen = 0;
                size_t active_done = 0;
                bool stop = false;
                int numa_node = -1;

                void ensure(int n_extra = 3) {
                    if (!workers.empty()) { return; }
                    for (int t = 0; t < n_extra; ++t) {
                        workers.emplace_back([this] {
                            pin_thread_to_numa_node(numa_node);
                            uint64_t my_gen = 0;
                            for (;;) {
                                {
                                    std::unique_lock<std::mutex> lk(mu);
                                    cv_work.wait(lk, [&] { return stop || gen != my_gen; });
                                    if (stop) { return; }
                                    my_gen = gen;
                                }
                                for (;;) {
                                    const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                                    if (idx >= tasks.size()) { break; }
                                    std::memcpy(tasks[idx].dst, tasks[idx].src, tasks[idx].nbytes);
                                }
                                {
                                    std::lock_guard<std::mutex> lk(mu);
                                    if (++active_done == workers.size()) { cv_done.notify_one(); }
                                }
                            }
                        });
                    }
                }
                ~copy_pool() {
                    if (workers.empty()) { return; }
                    { std::lock_guard<std::mutex> lk(mu); stop = true; }
                    cv_work.notify_all();
                    for (auto & th : workers) { th.join(); }
                }
                void run_parallel(std::vector<task> && jobs) {
                    if (jobs.empty()) { return; }
                    size_t tot = 0;
                    for (const auto & j : jobs) { tot += j.nbytes; }
                    if (tot < (2ULL << 20)) {
                        for (const auto & j : jobs) { std::memcpy(j.dst, j.src, j.nbytes); }
                        return;
                    }
                    ensure(3);
                    tasks.clear();
                    constexpr size_t SLICE = 2ULL << 20;
                    for (const auto & j : jobs) {
                        for (size_t off = 0; off < j.nbytes; off += SLICE) {
                            tasks.push_back({ j.dst + off, j.src + off, std::min(SLICE, j.nbytes - off) });
                        }
                    }
                    next_idx.store(0, std::memory_order_relaxed);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        active_done = 0;
                        ++gen;
                    }
                    cv_work.notify_all();
                    for (;;) {
                        const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= tasks.size()) { break; }
                        std::memcpy(tasks[idx].dst, tasks[idx].src, tasks[idx].nbytes);
                    }
                    std::unique_lock<std::mutex> lk(mu);
                    cv_done.wait(lk, [&] { return active_done == workers.size(); });
                }
            };

            ggml_backend_buffer_ptr buf;
            uint8_t * base      = nullptr;
            size_t    cap       = 0;
            size_t    slot_size = DEFAULT_CHUNK;
            size_t    n_slots   = 0;
            size_t    next      = 0;
            struct slot {
                uint8_t *            data  = nullptr;
                ggml_backend_event_t event = nullptr;
                bool                 busy  = false;
                size_t               wait_ev_slot = SIZE_MAX;
            };
            std::vector<slot> slots;
            std::unique_ptr<copy_pool> pool;
            // i415: Registered in-arena pinned DMA spans (0 extra RSS, bypasses staging memcpy)
            struct pinned_dma_span { const uint8_t * lo; const uint8_t * hi; };
            std::vector<pinned_dma_span> pinned_spans;

            bool is_pinned_dma(const uint8_t * p, size_t n) const {
                if (pinned_spans.empty() || p == nullptr || n == 0) { return false; }
                const uint8_t * end = p + n;
                for (const auto & sp : pinned_spans) {
                    if (p >= sp.lo && end <= sp.hi) { return true; }
                }
                return false;
            }

            bool ready() const { return base != nullptr && n_slots > 0 && slots.size() == n_slots; }

            bool init(ggml_backend_t dev_backend, int gpu_node = -1) {
                if (ready() || dev_backend == nullptr) { return ready(); }
                const char * mib_v = getenv("LLAMA_MOE_RAM_PINNED_MIB");
                if (mib_v != nullptr && atoi(mib_v) == 0) { return false; }
                const size_t want_mib = (mib_v && *mib_v) ? (size_t) std::max(8LL, atoll(mib_v)) : DEFAULT_MIB;
                const size_t want_cap = want_mib << 20;
                ggml_backend_dev_t dev = ggml_backend_get_device(dev_backend);
                ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
                if (hbt == nullptr) { return false; }
                {
                    scoped_numa_preferred numa_gpu(gpu_node);
                    buf.reset(ggml_backend_buft_alloc_buffer(hbt, want_cap + 4096));
                }
                if (!buf) { return false; }
                uintptr_t raw = (uintptr_t) ggml_backend_buffer_get_base(buf.get());
                base = (uint8_t *) ((raw + 4095) & ~uintptr_t(4095));
                cap  = want_cap;
                mbind_preferred_node(base, cap, gpu_node);
                slot_size = std::min(DEFAULT_CHUNK, cap);
                n_slots   = cap / slot_size;
                next      = 0;
                slots.resize(n_slots);
                for (size_t i = 0; i < n_slots; ++i) {
                    slots[i].data  = base + i * slot_size;
                    slots[i].event = ggml_backend_event_new(dev);
                    slots[i].busy  = false;
                    slots[i].wait_ev_slot = i;
                }
                pool = std::make_unique<copy_pool>();
                pool->numa_node = gpu_node;
                return true;
            }

            void wait_slot(ggml_backend_t dev_backend, slot & s) {
                if (!s.busy) { return; }
                const size_t ev_i = (s.wait_ev_slot < slots.size()) ? s.wait_ev_slot : (size_t) (&s - slots.data());
                if (slots[ev_i].event != nullptr) {
                    ggml_backend_event_synchronize(slots[ev_i].event);
                } else {
                    ggml_backend_synchronize(dev_backend);
                }
                for (auto & o : slots) {
                    if (o.busy && o.wait_ev_slot == ev_i) { o.busy = false; }
                }
                s.busy = false;
            }

            bool stream_batch(ggml_backend_t dev_backend, const std::vector<h2d_op> & ops,
                              h2d_begin_fn_t h2d_begin = nullptr, h2d_copy_fn_t h2d_copy = nullptr,
                              h2d_ev_rec_fn_t h2d_ev_rec = nullptr) {
                if (ops.empty()) { return false; }
                const bool use_async_stream = (h2d_begin != nullptr && h2d_copy != nullptr);
                const bool use_async_staged = use_async_stream && (h2d_ev_rec != nullptr);
                bool h2d_started = false;
                auto ensure_h2d = [&]() {
                    if (use_async_stream && !h2d_started) {
                        h2d_begin(dev_backend);
                        h2d_started = true;
                    }
                };
                struct chunk_op { ggml_tensor * dst; size_t dst_off; const uint8_t * src; size_t len; size_t sidx; };
                std::vector<chunk_op> chunks;
                chunks.reserve(ops.size());
                size_t n_direct = 0;
                for (const auto & op : ops) {
                    // i415 + i428: Direct zero-copy H2D DMA on dedicated async h2d_stream for registered pinned spans
                    if (is_pinned_dma(op.src, op.nbytes)) {
                        if (use_async_stream) {
                            ensure_h2d();
                            h2d_copy(dev_backend, op.dst, op.src, op.dst_offset, op.nbytes);
                        } else {
                            ggml_backend_tensor_set_async(dev_backend, op.dst, op.src, op.dst_offset, op.nbytes);
                        }
                        n_direct++;
                        continue;
                    }
                    if (!ready()) { continue; }
                    for (size_t off = 0; off < op.nbytes; ) {
                        const size_t len = std::min(slot_size, op.nbytes - off);
                        chunks.push_back({ op.dst, op.dst_offset + off, op.src + off, len, 0 });
                        off += len;
                    }
                }
                if (chunks.empty()) { return n_direct > 0; }
                if (!ready()) { return false; }
                const size_t wave_cap = std::max<size_t>(1, n_slots / 2);
                for (size_t base_c = 0; base_c < chunks.size(); base_c += wave_cap) {
                    const size_t end_c = std::min(chunks.size(), base_c + wave_cap);
                    std::vector<copy_pool::task> ctasks;
                    ctasks.reserve(end_c - base_c);
                    for (size_t ci = base_c; ci < end_c; ++ci) {
                        const size_t sidx = next;
                        next = (next + 1) % n_slots;
                        wait_slot(dev_backend, slots[sidx]);
                        chunks[ci].sidx = sidx;
                        ctasks.push_back({ slots[sidx].data, chunks[ci].src, chunks[ci].len });
                    }
                    pool->run_parallel(std::move(ctasks));
                    if (use_async_staged) {
                        ensure_h2d();
                    }
                    for (size_t ci = base_c; ci < end_c; ++ci) {
                        const auto & c = chunks[ci];
                        if (use_async_staged) {
                            h2d_copy(dev_backend, c.dst, slots[c.sidx].data, c.dst_off, c.len);
                        } else {
                            ggml_backend_tensor_set_async(dev_backend, c.dst, slots[c.sidx].data, c.dst_off, c.len);
                        }
                    }
                    const size_t ev_owner = chunks[end_c - 1].sidx;
                    if (slots[ev_owner].event != nullptr) {
                        if (use_async_staged) {
                            h2d_ev_rec(dev_backend, slots[ev_owner].event);
                        } else {
                            ggml_backend_event_record(slots[ev_owner].event, dev_backend);
                        }
                    }
                    for (size_t ci = base_c; ci < end_c; ++ci) {
                        slots[chunks[ci].sidx].wait_ev_slot = ev_owner;
                        slots[chunks[ci].sidx].busy = true;
                    }
                }
                return true;
            }

            bool stream_h2d(ggml_backend_t dev_backend, ggml_tensor * dst, size_t dst_offset, const uint8_t * src, size_t nbytes) {
                std::vector<h2d_op> one = {{ dst, dst_offset, src, nbytes }};
                return stream_batch(dev_backend, one);
            }

            uint8_t * acquire_contig(ggml_backend_t dev_backend, size_t nbytes, size_t & first_blk, size_t & n_blks) {
                if (!ready() || nbytes == 0 || nbytes > n_slots * slot_size) { return nullptr; }
                n_blks = (nbytes + slot_size - 1) / slot_size;
                if (next + n_blks > n_slots) { next = 0; }
                first_blk = next;
                for (size_t j = 0; j < n_blks; ++j) {
                    wait_slot(dev_backend, slots[first_blk + j]);
                }
                next = (first_blk + n_blks) % n_slots;
                return slots[first_blk].data;
            }

            void release_contig(ggml_backend_t dev_backend, size_t first_blk, size_t n_blks) {
                const size_t ev_owner = first_blk + n_blks - 1;
                if (slots[ev_owner].event != nullptr) {
                    ggml_backend_event_record(slots[ev_owner].event, dev_backend);
                }
                for (size_t j = 0; j < n_blks; ++j) {
                    slots[first_blk + j].wait_ev_slot = ev_owner;
                    slots[first_blk + j].busy = true;
                }
            }

            void destroy(ggml_backend_t dev_backend) {
                if (buf && dev_backend != nullptr) {
                    ggml_backend_synchronize(dev_backend);
                }
                pool.reset();
                for (auto & s : slots) {
                    if (s.event != nullptr) {
                        ggml_backend_event_free(s.event);
                        s.event = nullptr;
                    }
                }
                slots.clear();
                buf.reset();
                base    = nullptr;
                cap     = 0;
                n_slots = 0;
                next    = 0;
            }
        } ram_ring;

        // i398 (Tideway): Dedicated async pinned D2H ring + reaper thread for VRAM-only victim writeback into Tier-2 RAM
        struct ram_d2h_ring {
            static constexpr size_t N_SLOTS  = 12;
            static constexpr size_t SLOT_CAP = 24ULL << 20; // 24 MiB/slot (> 18.8 MiB AD-MXFP4 expert)
            struct slot {
                uint8_t *            data  = nullptr;
                ggml_backend_event_t event = nullptr;
                std::atomic<bool>    busy{false};
            };
            struct job {
                size_t slot_idx = 0;
                int    n_projs  = 0;
                struct proj {
                    uint8_t * dst_ram = nullptr;
                    size_t    src_off = 0;
                    size_t    nbytes  = 0;
                } projs[4];
                std::atomic<uint8_t> * inflight_flag = nullptr;
            };
            struct state {
                ggml_backend_buffer_ptr buf;
                uint8_t * base   = nullptr;
                size_t    next   = 0;
                slot      slots[N_SLOTS];
                std::mutex              mu;
                std::condition_variable cv;
                std::deque<job>         queue;
                std::thread             reaper;
                bool                    stop = false;
            };
            std::unique_ptr<state> st;

            bool ready() const { return st && st->base != nullptr && st->reaper.joinable(); }

            bool init(ggml_backend_t dev_backend, int gpu_node = -1) {
                if (ready() || dev_backend == nullptr) { return ready(); }
                ggml_backend_dev_t dev = ggml_backend_get_device(dev_backend);
                ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(dev);
                if (hbt == nullptr) { return false; }
                auto s = std::make_unique<state>();
                const size_t total_cap = N_SLOTS * SLOT_CAP;
                {
                    scoped_numa_preferred numa_gpu(gpu_node);
                    s->buf.reset(ggml_backend_buft_alloc_buffer(hbt, total_cap + 4096));
                }
                if (!s->buf) { return false; }
                uintptr_t raw = (uintptr_t) ggml_backend_buffer_get_base(s->buf.get());
                s->base = (uint8_t *) ((raw + 4095) & ~uintptr_t(4095));
                mbind_preferred_node(s->base, total_cap, gpu_node);
                s->next = 0;
                for (size_t i = 0; i < N_SLOTS; ++i) {
                    s->slots[i].data  = s->base + i * SLOT_CAP;
                    s->slots[i].event = ggml_backend_event_new(dev);
                    if (s->slots[i].event == nullptr) {
                        for (size_t j = 0; j < i; ++j) {
                            ggml_backend_event_free(s->slots[j].event);
                            s->slots[j].event = nullptr;
                        }
                        return false;
                    }
                    s->slots[i].busy.store(false, std::memory_order_relaxed);
                }
                s->stop = false;
                state * sp = s.get();
                s->reaper = std::thread([sp, gpu_node] {
                    pin_thread_to_numa_node(gpu_node);
                    for (;;) {
                        job j;
                        {
                            std::unique_lock<std::mutex> lk(sp->mu);
                            sp->cv.wait(lk, [&] { return sp->stop || !sp->queue.empty(); });
                            if (sp->stop && sp->queue.empty()) { return; }
                            j = sp->queue.front();
                            sp->queue.pop_front();
                        }
                        if (sp->slots[j.slot_idx].event != nullptr) {
                            ggml_backend_event_synchronize(sp->slots[j.slot_idx].event);
                        }
                        for (int p = 0; p < j.n_projs; ++p) {
                            if (j.projs[p].nbytes > 0) {
                                std::memcpy(j.projs[p].dst_ram, sp->slots[j.slot_idx].data + j.projs[p].src_off, j.projs[p].nbytes);
                            }
                        }
                        if (j.inflight_flag != nullptr) {
                            j.inflight_flag->store(0, std::memory_order_release);
                        }
                        sp->slots[j.slot_idx].busy.store(false, std::memory_order_release);
                    }
                });
                st = std::move(s);
                return true;
            }

            int try_pick_slot(size_t total_bytes) {
                if (!ready() || total_bytes == 0 || total_bytes > SLOT_CAP) { return -1; }
                for (size_t k = 0; k < N_SLOTS; ++k) {
                    const size_t idx = (st->next + k) % N_SLOTS;
                    if (!st->slots[idx].busy.load(std::memory_order_acquire)) {
                        st->next = (idx + 1) % N_SLOTS;
                        return (int) idx;
                    }
                }
                return -1;
            }

            void submit_slot(ggml_backend_t dev_backend, int slot_idx, int n_projs,
                    ggml_tensor * const * vram_banks, int32_t vram_slot,
                    uint8_t * const * dst_ram_ptrs, const size_t * nbytes_arr,
                    std::atomic<uint8_t> * inflight_flag,
                    const ram_promo_ring * h2d_ring = nullptr) {
                st->slots[slot_idx].busy.store(true, std::memory_order_relaxed);
                job j;
                j.slot_idx      = (size_t) slot_idx;
                j.n_projs       = n_projs;
                j.inflight_flag = inflight_flag;
                size_t off = 0;
                for (int p = 0; p < n_projs; ++p) {
                    const size_t sz = nbytes_arr[p];
                    // i415.1: Direct zero-copy D2H DMA straight into pinned Tier-2 RAM arena slot
                    if (h2d_ring != nullptr && h2d_ring->is_pinned_dma(dst_ram_ptrs[p], sz)) {
                        ggml_backend_tensor_get_async(dev_backend, vram_banks[p], dst_ram_ptrs[p],
                            (size_t) vram_slot * vram_banks[p]->nb[2], sz);
                        j.projs[p] = { dst_ram_ptrs[p], 0, 0 };
                    } else {
                        ggml_backend_tensor_get_async(dev_backend, vram_banks[p], st->slots[slot_idx].data + off,
                            (size_t) vram_slot * vram_banks[p]->nb[2], sz);
                        j.projs[p] = { dst_ram_ptrs[p], off, sz };
                        off += sz;
                    }
                }
                if (st->slots[slot_idx].event != nullptr) {
                    ggml_backend_event_record(st->slots[slot_idx].event, dev_backend);
                }
                {
                    std::lock_guard<std::mutex> lk(st->mu);
                    st->queue.push_back(j);
                }
                st->cv.notify_one();
            }

            void drain() {
                if (!ready()) { return; }
                for (size_t i = 0; i < N_SLOTS; ++i) {
                    while (st->slots[i].busy.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                }
            }

            void destroy(ggml_backend_t dev_backend) {
                if (!st) { return; }
                if (st->reaper.joinable()) {
                    {
                        std::lock_guard<std::mutex> lk(st->mu);
                        st->stop = true;
                    }
                    st->cv.notify_all();
                    st->reaper.join();
                }
                if (st->buf && dev_backend != nullptr) {
                    ggml_backend_synchronize(dev_backend);
                }
                for (size_t i = 0; i < N_SLOTS; ++i) {
                    if (st->slots[i].event != nullptr) {
                        ggml_backend_event_free(st->slots[i].event);
                        st->slots[i].event = nullptr;
                    }
                    st->slots[i].data = nullptr;
                    st->slots[i].busy.store(false, std::memory_order_relaxed);
                }
                st->buf.reset();
                st->base = nullptr;
                st->next = 0;
                st.reset();
            }
        } d2h_ring;
    };

    // i545 (D-P0-10/11, D-P1-22): Applied-Math Tideway Eviction Trio (100% Exact, ~420 KB L3-resident host CPU):
    //   1) AM-05: 16-Tok Lookahead Belady-Hybrid (CV-gated inter-arrival residual life + lookahead gen stamp)
    //   2) AM-01: Kantorovich Dual Shadow Prices (ghost re-miss thrash ascent within 32 steps)
    //   3) AM-10: Online EMA Diagonal Fisher Pinning (router squared-weight sensitivity w_e^2)
    struct am_evict_table {
        bool                 enabled    = [] {
            const char * v = getenv("LLAMA_MOE_AM_EVICT");
            return v == nullptr || *v == '\0' || atoi(v) != 0;
        }();
        int32_t              n_layers   = 0;
        int32_t              n_experts  = 0;
        int32_t              cur_step   = 0;
        uint32_t             cur_la_gen = 1;
        uint64_t             ghost_hits = 0;
        uint64_t             evict_cnt  = 0;
        std::vector<int32_t>  last_step;
        std::vector<float>    mean_gap;
        std::vector<float>    var_gap;
        std::vector<uint32_t> lookahead_gen;
        std::vector<float>    shadow_price;
        std::vector<int32_t>  evict_step;
        std::vector<float>    fisher_ema;

        void init(int32_t nl, int32_t ne) {
            if (!enabled || nl <= 0 || ne <= 0) { return; }
            if (n_layers == nl && n_experts == ne && !last_step.empty()) { return; }
            n_layers  = nl;
            n_experts = ne;
            const size_t n = (size_t) nl * (size_t) ne;
            last_step.assign(n, -1);
            mean_gap.assign(n, 16.0f);
            var_gap.assign(n, 64.0f);
            lookahead_gen.assign(n, 0u);
            shadow_price.assign(n, 0.0f);
            evict_step.assign(n, -10000);
            fisher_ema.assign(n, 0.0f);
        }

        inline bool ready() const { return enabled && !last_step.empty(); }

        void observe_layer(int32_t il, int64_t n_tok, int32_t n_used, const int32_t * sel_ids, const float * weights, int32_t step_id) {
            if (!ready() || il < 0 || il >= n_layers || sel_ids == nullptr) { return; }
            cur_step = step_id;
            const int32_t base = il * n_experts;
            const int64_t total = n_tok * (int64_t) n_used;
            for (int64_t i = 0; i < total; ++i) {
                const int32_t e = sel_ids[i];
                if (e < 0 || e >= n_experts) { continue; }
                const int32_t key = base + e;
                if (last_step[key] != step_id) {
                    if (last_step[key] >= 0 && step_id > last_step[key]) {
                        const float gap = std::min<float>(256.0f, (float) (step_id - last_step[key]));
                        const float diff = gap - mean_gap[key];
                        mean_gap[key] = 0.75f * mean_gap[key] + 0.25f * gap;
                        var_gap[key]  = 0.75f * var_gap[key]  + 0.25f * (diff * diff);
                    }
                    last_step[key] = step_id;
                    shadow_price[key] *= 0.992f;
                }
                if (weights != nullptr) {
                    const float w = weights[i];
                    if (std::isfinite(w)) {
                        const float w2 = std::min<float>(1.0f, w * w);
                        fisher_ema[key] = 0.92f * fisher_ema[key] + 0.08f * w2;
                    }
                }
            }
        }

        inline void on_admit_miss(int32_t key) {
            if (!ready() || key < 0 || key >= (int32_t) evict_step.size()) { return; }
            const int32_t dt = cur_step - evict_step[key];
            if (evict_step[key] >= 0 && dt >= 0 && dt <= 32) {
                shadow_price[key] = std::min<float>(8.0f, shadow_price[key] + 1.5f);
                ghost_hits++;
            }
        }

        inline void on_evict(int32_t key) {
            if (!ready() || key < 0 || key >= (int32_t) evict_step.size()) { return; }
            evict_step[key] = cur_step;
            evict_cnt++;
        }

        inline void stamp_lookahead(int32_t il, int32_t e) {
            if (!ready() || il < 0 || il >= n_layers || e < 0 || e >= n_experts) { return; }
            lookahead_gen[(size_t) il * (size_t) n_experts + (size_t) e] = cur_la_gen;
        }

        inline float bonus(int32_t key) const {
            if (!ready() || key < 0 || key >= (int32_t) last_step.size()) { return 0.0f; }
            float b = shadow_price[key] + 3.0f * fisher_ema[key];
            if (lookahead_gen[key] == cur_la_gen) {
                b += 6.0f;
            }
            const int32_t ls = last_step[key];
            if (ls >= 0 && cur_step >= ls) {
                const float age = (float) (cur_step - ls);
                const float mg  = std::max<float>(1.0f, mean_gap[key]);
                // CV-gated Belady residual-life estimator: protect periodic/recurrent experts near next arrival
                if (var_gap[key] < 0.72f * mg * mg && age <= mg * 1.5f) {
                    const float d_hat = std::max<float>(1.0f, mg - age);
                    b += 4.0f / (1.0f + 0.12f * d_hat);
                }
            }
            return b;
        }
    };

    // Tier-2 NUMA-sharded Wired multi-NUMA host RAM cache (opt-in via LLAMA_MOE_RAM_MIB > 0)
    // Strictly disjoint from VRAM: promotions to VRAM release their RAM slot; cold SSD misses admit into RAM via io_uring O_DIRECT.
    struct ram_tier_t {
        int32_t  n_slots     = 0;
        int32_t  n_half0     = 0;   // slots [0, n_half0) bound to NUMA node 0; [n_half0, n_slots) to node 1
        int32_t  split_layer = 0;   // layers < split_layer use half 0, >= split_layer use half 1
        int32_t  n_expert    = 0;
        bool     numa        = false;
        bool     numa_shard  = false;
        void   * arena       = nullptr;
        size_t   arena_size  = 0;
        ggml_context_ptr        ctx;
        ggml_backend_buffer_ptr buf;
        std::vector<ggml_tensor *> banks;
        std::vector<ggml_type>     types;

        std::vector<int32_t> key_of;      // [n_slots] il * n_expert + e, -1 if free
        std::vector<uint8_t> ref_bit;     // [n_slots] clock second-chance bit
        std::vector<uint64_t> pinned_gen; // [n_slots] protected during current copy() call
        std::vector<uint8_t>  dma_pin_cnt; // [n_slots] i431: >0 while deferred async h2d_stream DMA is reading slot
        std::unique_ptr<std::atomic<uint8_t>[]> inflight; // [n_slots] 1 while background uring_bg populates slot
        std::vector<std::vector<int32_t>> slot_of; // [n_layer][n_expert] -> slot or -1
        std::vector<int32_t> n_layer_slots; // i504: [n_layer] resident Tier-2 RAM slot count (O(1))
        std::vector<int32_t> free_list[2];
        int32_t  clock_hand[2] = { 0, 0 };
        uint64_t batch_gen     = 0;
        size_t   n_used        = 0;
        const std::vector<uint8_t> * anchor_mask = nullptr; // i363: protect anchor experts from Tier-2 RAM eviction
        am_evict_table             * am_evict    = nullptr; // i545: Applied-Math eviction (Belady + Kantorovich + Fisher)
        std::vector<std::pair<void *, size_t>> pinned_dma_regs; // i415: hipHostRegister ranges to unregister before munmap

        bool active() const { return n_slots > 0 && arena != nullptr && !banks.empty(); }

        int half_of(int32_t il, int32_t e = 0) const {
            if (!numa || n_half0 <= 0 || n_half0 >= n_slots) { return 0; }
            if (numa_shard) {
                return (int) (((uint32_t) il + (uint32_t) e) & 1u);
            }
            return il >= split_layer ? 1 : 0;
        }
        int32_t half_begin(int h) const { return h == 0 ? 0 : n_half0; }
        int32_t half_end  (int h) const { return (numa && h == 0 && n_half0 < n_slots) ? n_half0 : n_slots; }

        int32_t lookup(int32_t il, int32_t e) const {
            if (!active() || il < 0 || il >= (int32_t) slot_of.size() || e < 0 || e >= n_expert) {
                return -1;
            }
            return slot_of[il][e];
        }

        static constexpr uint8_t REF_MAX = 3;

        void touch(int32_t s) {
            if (s >= 0 && s < n_slots) {
                if (pinned_gen[s] != batch_gen && ref_bit[s] < REF_MAX) {
                    ref_bit[s]++;
                }
                pinned_gen[s] = batch_gen;
            }
        }

        std::function<void(int32_t)> on_wait_inflight;

        void wait_inflight(int32_t s) const {
            if (inflight && s >= 0 && s < n_slots) {
                if (inflight[s].load(std::memory_order_acquire) != 0) {
                    if (on_wait_inflight) {
                        on_wait_inflight(s);
                    }
                    const auto tw0 = std::chrono::steady_clock::now();
                    bool reboosted = false;
                    bool warned    = false;
                    uint32_t spin  = 0;
                    while (inflight[s].load(std::memory_order_acquire) != 0) {
                        // i541 (D-P0-05 / PR #35018): sleep after brief spin so SCHED_FIFO callers cannot livelock lower-prio I/O workers
                        if (++spin < 64u) {
                            std::this_thread::yield();
                        } else {
                            std::this_thread::sleep_for(std::chrono::microseconds(50));
                        }
                        const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count() * 1000.0;
                        if (!reboosted && ms >= 10.0) {
                            reboosted = true;
                            if (on_wait_inflight) {
                                on_wait_inflight(s);
                            }
                        }
                        if (!warned && ms >= 500.0) {
                            warned = true;
                            const int32_t k = (s < (int32_t) key_of.size()) ? key_of[s] : -1;
                            const int32_t il_k = (k >= 0 && n_expert > 0) ? (k / n_expert) : -1;
                            const int32_t e_k  = (k >= 0 && n_expert > 0) ? (k % n_expert) : -1;
                            LLAMA_LOG_WARN("moe_cache: wait_inflight STALL >500ms (slot=%d, il=%d, e=%d, key=%d)\n",
                                s, il_k, e_k, k);
                        }
                    }
                    if (warned) {
                        const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count() * 1000.0;
                        const int32_t k = (s < (int32_t) key_of.size()) ? key_of[s] : -1;
                        const int32_t il_k = (k >= 0 && n_expert > 0) ? (k / n_expert) : -1;
                        const int32_t e_k  = (k >= 0 && n_expert > 0) ? (k % n_expert) : -1;
                        LLAMA_LOG_WARN("moe_cache: wait_inflight DONE %.1f ms (slot=%d, il=%d, e=%d)\n",
                            ms, s, il_k, e_k);
                    }
                }
            }
        }

        // Release expert from Wired RAM (enforcing strict VRAM ⊔ Wired RAM disjointness on promotion)
        void release(int32_t il, int32_t e) {
            const int32_t s = lookup(il, e);
            if (s < 0) { return; }
            if (!dma_pin_cnt.empty() && dma_pin_cnt[s] != 0) { return; } // i431: never release while h2d_stream reads slot
            wait_inflight(s);
            slot_of[il][e] = -1;
            if (il >= 0 && il < (int32_t) n_layer_slots.size() && n_layer_slots[il] > 0) { n_layer_slots[il]--; }
            key_of[s] = -1;
            ref_bit[s] = 0;
            const int h = (numa && n_half0 < n_slots && s >= n_half0) ? 1 : 0;
            free_list[h].push_back(s);
            if (n_used > 0) { n_used--; }
        }

        // Allocate a Wired RAM slot in layer il's NUMA half (returns -1 only if every slot in half is pinned in current batch,
        // or if a low-CRF speculative lookahead would evict a hot domain expert)
        int32_t alloc_slot(int32_t il, int32_t e, bool speculative = false, const moe_cache_lru * lru = nullptr) {
            if (!active()) { return -1; }
            const int32_t cur = lookup(il, e);
            if (cur >= 0) {
                touch(cur);
                return cur;
            }
            if (!speculative && am_evict != nullptr && am_evict->ready()) {
                am_evict->on_admit_miss(il * n_expert + e);
            }
            float in_crf = -1.0f;
            if (lru != nullptr && il >= 0 && il < (int32_t) lru->clock.size() && e >= 0 && e < lru->n_expert) {
                const int32_t lkey = lru->make_key(il, e);
                in_crf = (lru->last_use[lkey] >= 0 && lru->crf[lkey] > 0.0f) ? lru->decayed_crf(il, lkey) : 0.0f;
            }
            const int h = half_of(il, e);
            int32_t s = -1;
            if (!free_list[h].empty()) {
                s = free_list[h].back();
                free_list[h].pop_back();
                n_used++;
            } else {
                const int32_t lo = half_begin(h);
                const int32_t hi = half_end(h);
                const int32_t span = hi - lo;
                if (span <= 0) { return -1; }
                int32_t hand = clock_hand[h];
                if (hand < lo || hand >= hi) { hand = lo; }
                int32_t best_s = -1;
                float best_crf = 1e30f;
                int32_t best_next_hand = hand;
                int32_t cold_probes = 0;
                int32_t peek_steps = 0;
                static constexpr int32_t MAX_COLD_PROBES = 16;
                static constexpr int32_t MAX_PEEK_STEPS  = 64;
                for (int32_t pass = 0; pass < (REF_MAX + 1) * span; ++pass) {
                    if (best_s >= 0 && ++peek_steps > MAX_PEEK_STEPS) {
                        break;
                    }
                    const int32_t cand = hand;
                    hand = (hand + 1 < hi) ? (hand + 1) : lo;
                    if (pinned_gen[cand] != 0 && batch_gen < pinned_gen[cand] + 10) { continue; } // i506: protect async_cpu kRingCap=8 reads
                    if (!dma_pin_cnt.empty() && dma_pin_cnt[cand] != 0) { continue; } // i431: protect deferred H2D source
                    if (inflight && inflight[cand].load(std::memory_order_acquire) != 0) { continue; }
                    if (ref_bit[cand] != 0) {
                        if (best_s < 0) {
                            ref_bit[cand]--;
                        }
                        continue;
                    }
                    const int32_t old_key = key_of[cand];
                    if (lru == nullptr || old_key < 0) {
                        s = cand;
                        break;
                    }
                    const int32_t old_il = old_key / n_expert;
                    const int32_t old_e  = old_key % n_expert;
                    const int32_t lkey   = lru->make_key(old_il, old_e);
                    float c_crf = (old_il >= 0 && old_il < (int32_t) lru->clock.size() && lkey >= 0 && lkey < (int32_t) lru->crf.size() &&
                                         lru->last_use[lkey] >= 0 && lru->crf[lkey] > 0.0f)
                        ? lru->decayed_crf(old_il, lkey) : 0.0f;
                    // i363 + i481 + i485 (lossless): Anchor layers (L0,1,38,39) account for 46% of synchronous NVMe stalls.
                    // When Tier-2 RAM has >= 2048 slots (~38+ GiB), hard-pin anchor layers so they are NEVER evicted
                    // by interior layers (ssd_anc -> 0.00/st, Twin v5.2 +7.5 t/s stacked).
                    static const bool adap_ram_weight = [] {
                        const char * v = getenv("LLAMA_MOE_ADAP_RAM");
                        return v == nullptr || *v == '\0' || atoi(v) != 0;
                    }();
                    // i504 (100% lossless): Asymmetric AnchorPin — L0/L1 hit 100.0% RAM in Top-105 on real trace,
                    // while L38/L39 hit only 84%. Cap shallow anchors (old_il < 2) at 128 RAM slots (env
                    // LLAMA_MOE_ANCHOR_RAM_CAP_SHALLOW) so +512 slots (+9.2 GiB) shift to L15..L37 (-33%..-47% SSD!)
                    static const int32_t anc_cap_shallow = [] {
                        const char * v = getenv("LLAMA_MOE_ANCHOR_RAM_CAP_SHALLOW");
                        return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 32, 384) : 96;
                    }();
                    static const int32_t anc_cap_deep = [] {
                        const char * v = getenv("LLAMA_MOE_ANCHOR_RAM_CAP_DEEP");
                        return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 64, 384) : 384;
                    }();
                    if (anchor_mask != nullptr && old_il >= 0 && old_il < (int32_t) anchor_mask->size() && (*anchor_mask)[old_il] != 0) {
                        const int32_t n_al = (int32_t) anchor_mask->size();
                        int32_t n_anc_on = 0;
                        for (int32_t ai = 0; ai < n_al; ++ai) { n_anc_on += ((*anchor_mask)[ai] != 0) ? 1 : 0; }
                        // v64: Never hard-pin >4 anchors (10*384=3328 > 58GiB RAM starves L15..L35!); hard-pin only the 4 edges.
                        const bool is_edge_anc = (old_il < 2 || old_il >= n_al - 2);
                        const bool hard_pin_ok = (n_slots >= 2048) && (n_anc_on <= 4 || is_edge_anc);
                        const int32_t cap_l = (old_il < 2) ? anc_cap_shallow : anc_cap_deep;
                        const int32_t cur_l = (old_il < (int32_t) n_layer_slots.size()) ? n_layer_slots[old_il] : 0;
                        if (hard_pin_ok && cur_l <= cap_l) { continue; }
                        c_crf = std::max(c_crf * ((cur_l <= cap_l) ? 8.0f : 2.0f), (cur_l <= cap_l) ? 12.0f : 3.5f);
                    } else if (adap_ram_weight && old_il >= 2 && old_il < 40) {
                        // i502 (100% lossless AdapRAM): Retain high-churn decoder layers (L15..L37, 61% of SSD misses)
                        // over low-entropy encoder layers (L2..L14, 41-59 uniq experts) once the RAM CLOCK ring fills.
                        const float low_w = (am_evict != nullptr && am_evict->ready()) ? 0.72f : 0.50f;
                        c_crf *= (old_il >= 15) ? 2.0f : low_w;
                    }
                    const bool am_on = (am_evict != nullptr && am_evict->ready());
                    if (am_on) {
                        c_crf += am_evict->bonus(old_key);
                    }
                    if (!am_on && c_crf < 3.0f) {
                        s = cand;
                        break;
                    }
                    if (am_on && c_crf <= 0.0f) {
                        s = cand;
                        break;
                    }
                    if (c_crf < best_crf) {
                        best_crf = c_crf;
                        best_s   = cand;
                        best_next_hand = hand;
                    }
                    if (++cold_probes >= MAX_COLD_PROBES) {
                        break;
                    }
                }
                if (s < 0 && best_s >= 0) {
                    if (speculative && in_crf >= 0.0f && in_crf < 3.0f) {
                        clock_hand[h] = best_next_hand;
                        return -1;
                    }
                    s = best_s;
                    clock_hand[h] = best_next_hand;
                } else {
                    clock_hand[h] = hand;
                }
                if (s < 0) { return -1; }
                const int32_t old_key = key_of[s];
                if (old_key >= 0) {
                    if (am_evict != nullptr && am_evict->ready()) {
                        am_evict->on_evict(old_key);
                    }
                    const int32_t old_il2 = old_key / n_expert;
                    slot_of[old_il2][old_key % n_expert] = -1;
                    if (old_il2 >= 0 && old_il2 < (int32_t) n_layer_slots.size() && n_layer_slots[old_il2] > 0) { n_layer_slots[old_il2]--; }
                }
            }
            key_of[s] = il * n_expert + e;
            slot_of[il][e] = s;
            if (il >= 0 && il < (int32_t) n_layer_slots.size()) { n_layer_slots[il]++; }
            const bool in_is_anchor = anchor_mask != nullptr && il >= 0 && il < (int32_t) anchor_mask->size() && (*anchor_mask)[il] != 0;
            if (speculative) {
                ref_bit[s] = 0;
            } else if (in_crf >= 3.0f || in_is_anchor) {
                ref_bit[s] = 2;
            } else if (in_crf >= 0.0f && in_crf <= 2.05f) {
                ref_bit[s] = 0;
            } else {
                ref_bit[s] = 1;
            }
            pinned_gen[s] = batch_gen;
            return s;
        }

        ram_tier_t() = default;
        ram_tier_t(const ram_tier_t &) = delete;
        ram_tier_t & operator=(const ram_tier_t &) = delete;
        ram_tier_t(ram_tier_t && o) noexcept
            : n_slots(o.n_slots), n_half0(o.n_half0), split_layer(o.split_layer), n_expert(o.n_expert),
              numa(o.numa), numa_shard(o.numa_shard), arena(o.arena), arena_size(o.arena_size), ctx(std::move(o.ctx)),
              buf(std::move(o.buf)), banks(std::move(o.banks)), types(std::move(o.types)),
              key_of(std::move(o.key_of)), ref_bit(std::move(o.ref_bit)), pinned_gen(std::move(o.pinned_gen)),
              dma_pin_cnt(std::move(o.dma_pin_cnt)),
              inflight(std::move(o.inflight)),
              slot_of(std::move(o.slot_of)), n_layer_slots(std::move(o.n_layer_slots)), free_list{std::move(o.free_list[0]), std::move(o.free_list[1])},
              clock_hand{o.clock_hand[0], o.clock_hand[1]}, batch_gen(o.batch_gen), n_used(o.n_used), anchor_mask(o.anchor_mask),
              am_evict(o.am_evict),
              pinned_dma_regs(std::move(o.pinned_dma_regs)) {
            o.arena = nullptr;
            o.arena_size = 0;
            o.n_slots = 0;
        }
        ram_tier_t & operator=(ram_tier_t && o) noexcept {
            if (this != &o) {
                destroy();
                n_slots = o.n_slots; n_half0 = o.n_half0; split_layer = o.split_layer; n_expert = o.n_expert;
                numa = o.numa; numa_shard = o.numa_shard; arena = o.arena; arena_size = o.arena_size; ctx = std::move(o.ctx);
                buf = std::move(o.buf); banks = std::move(o.banks); types = std::move(o.types);
                key_of = std::move(o.key_of); ref_bit = std::move(o.ref_bit); pinned_gen = std::move(o.pinned_gen);
                dma_pin_cnt = std::move(o.dma_pin_cnt);
                inflight = std::move(o.inflight);
                slot_of = std::move(o.slot_of);
                n_layer_slots = std::move(o.n_layer_slots);
                free_list[0] = std::move(o.free_list[0]); free_list[1] = std::move(o.free_list[1]);
                clock_hand[0] = o.clock_hand[0]; clock_hand[1] = o.clock_hand[1];
                batch_gen = o.batch_gen; n_used = o.n_used; anchor_mask = o.anchor_mask; am_evict = o.am_evict;
                pinned_dma_regs = std::move(o.pinned_dma_regs);
                o.arena = nullptr; o.arena_size = 0; o.n_slots = 0;
            }
            return *this;
        }

        void destroy() {
            inflight.reset();
            buf.reset();
            ctx.reset();
            banks.clear();
#if defined(__linux__)
            if (!pinned_dma_regs.empty()) {
                using hip_unreg_fn = int (*)(void *);
                auto unreg = reinterpret_cast<hip_unreg_fn>(dlsym(RTLD_DEFAULT, "hipHostUnregister"));
                if (unreg != nullptr) {
                    for (const auto & r : pinned_dma_regs) {
                        unreg(r.first);
                    }
                }
                pinned_dma_regs.clear();
            }
#endif
            if (arena != nullptr) {
#if defined(__linux__)
                munmap(arena, arena_size);
#else
                free(arena);
#endif
                arena = nullptr;
                arena_size = 0;
            }
            n_slots = 0;
        }
        ~ram_tier_t() { destroy(); }
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    static size_t bank_matrix_bytes(const ggml_tensor * bank) {
        return (size_t) bank->ne[1] * bank->nb[1];
    }

    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        ggml_tensor * gud_bank = nullptr; // i405.1: fused 4D [ne0, ne1, 3, n_slots + g_extra] contiguous slot arena
        int32_t borrowed_from_slot = -1;  // i405.1: lower bound of currently borrowed tail slots (-1 if none)
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        bool pinned_full = false; // 100% lossless full-resident pinned layers (0 splits, 0 misses)
        bool tid_preresolve = false; // host-side pre-launch tid2eid resolution (0 splits, 100% lossless, dynamic LRU)
        bool tid_preresolved_active = false; // true for current ubatch when all tid2eid experts are resident in VRAM
        std::vector<uint8_t> tid_ram_buf; // RAM-pinned native experts for tid_preresolve layers (0 SSD reads)
        std::vector<size_t>  tid_ram_off; // byte offset per (layer_idx_in_group * n_experts_per_layer + ip)
        moe_cache_lru lru;
        ram_tier_t    ram; // Tier-2 Wired multi-NUMA host RAM (opt-in via LLAMA_MOE_RAM_MIB)
        // Zero-graph-flip shadow-logit async refresh bank: [n_expert, n_sg] F32 on device
        ggml_tensor * sg_logits_bank = nullptr;
        std::vector<float> sg_logits_host;
        float * sg_logits_ptr = nullptr; // points into pinned sg_ctrl_pinned when available, else sg_logits_host.data()
        std::vector<int32_t> sg_layers;
        std::vector<int32_t> free_slots; // spare VRAM slots unlinked from lru for zero-hole concurrent H2D
        // i431: Deferred-commit async RAM->VRAM promotion state (zero stream 0 H2D stall per layer)
        struct deferred_h2d_item { int32_t il, e, s, ram_slot, evict_il; int64_t tok; };
        std::vector<deferred_h2d_item> deferred_h2d;
        int64_t deferred_h2d_tok = -1;
        std::vector<int32_t> pending_ram_unpins;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        std::vector<int32_t> eph_experts;   // i475: pinned-only PCIeCoExec ephemeral experts mapped in slot_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        ggml_tensor * pred_ids = nullptr;   // i31: [k_la, n_tokens] predicted experts for layer il + 1
        ggml_tensor * route_bias = nullptr; // [n_expert] F32 GPU tensor for Deterministic Cache-Aware Routing
        std::vector<float> route_bias_host;
        const ggml_tensor * exp_probs_b_src = nullptr; // folded into route_bias for SG layers to preserve single-ADD topk_moe fusion
        std::vector<float> exp_probs_b_host;
        float * route_bias_ptr = nullptr;   // points into pinned sg_ctrl_pinned when available, else route_bias_host.data()
        ggml_tensor * route_bias_sg = nullptr; // [n_expert] F32 GPU {0,-1} mask for edge layers in self-spec draft_mode
        std::vector<float> route_bias_sg_host;
        ggml_tensor * weights_src = nullptr; // [1, n_used, n_tokens] router weights for weight-aware dynamic skip
        ggml_tensor * renorm_dev  = nullptr; // [1, n_expert_used, 32] F32 GPU tensor for surviving-weight renormalization
        ggml_tensor * renorm_cpu  = nullptr; // [1, n_expert_used, 32] F32 host tensor (avoids S_gpu_moe -> S_cpu_moe fallback sync)
        std::vector<float> renorm_host;      // pre-sized to 32 * rd_n_used when renorm_dev != nullptr (per-layer to avoid async H2D DMA race)
        std::vector<float> down_rms;         // i353.5: lazy MXFP4 e8m0 scale RMS of ffn_down_exps[e] (computed only on settled RAM hits)
        double down_rms_sum = 0.0;
        int32_t down_rms_cnt = 0;
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        ggml_tensor * slot_map_dev = nullptr; // [1, n_expert] I32 GPU-resident slot map for Zero-Sync Pure-VRAM Super-Graph
        std::vector<int32_t> slot_map_dev_shadow; // dirty-check shadow so unchanged layers skip redundant H2D flush
        ggml_tensor * sg_logits_dev = nullptr; // [n_expert, 1] F32 view into group.sg_logits_bank for async refresh
        std::vector<int32_t> tid2eid_host; // host mirror of ffn_gate_tid2eid [k, n_vocab] for pre-launch resolution
        int32_t tid2eid_k = 0;
        int32_t tid2eid_v = 0;
        struct graph_aux {
            ggml_tensor * pred_ids    = nullptr;
            ggml_tensor * weights_src = nullptr;
            const void  * res         = nullptr;
            const void  * ctx0        = nullptr;
            int           n_nodes     = 0;
            uint64_t      seq         = 0;
        };
        std::unordered_map<const ggml_tensor *, graph_aux> graph_aux_by_slots;
        uint64_t graph_aux_seq = 0;
    };

    struct binding {
        int32_t il;
        int32_t ip;             // index of the bank
        ggml_tensor * cached;   // view of the VRAM bank used in place of the host experts
        ggml_tensor * ram_bank; // Tier-2 Wired RAM bank for CPU misses (nullptr when Wired RAM tier is off)
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    size_t ram_hits_cpu   = 0;
    size_t ram_hits_promo = 0;
    size_t ram_misses_ssd = 0;
    // i398 (Tideway): Exclusive VRAM+RAM pool (lazy RAM release on VRAM promotion) + Async D2H victim writeback (100% lossless)
    const bool tideway_exclusive = [] { const char * v = getenv("LLAMA_MOE_TIDEWAY"); return v != nullptr && atoi(v) != 0; }();
    const bool tideway_d2h       = [] {
        const char * vd = getenv("LLAMA_MOE_TIDEWAY_D2H");
        if (vd != nullptr && *vd != '\0') { return atoi(vd) != 0; }
        const char * vt = getenv("LLAMA_MOE_TIDEWAY");
        return vt != nullptr && atoi(vt) != 0;
    }();
    size_t tideway_ram_releases = 0;
    size_t tideway_d2h_wb       = 0;
    size_t tideway_d2h_skip     = 0;
    // i399 (Apex): Token-load-aware CPU||GPU partitioner (keep 1-tok RAM misses on CPU, offload n>=3 to GPU; 100% lossless)
    const bool    apex_part    = [] { const char * v = getenv("LLAMA_MOE_APEX_PART"); return v != nullptr && atoi(v) != 0; }();
    const int32_t apex_min_tok = [] { const char * v = getenv("LLAMA_MOE_APEX_MIN_TOK"); return v && *v ? std::max(2, atoi(v)) : 3; }();
    size_t ssd_tail_async_skipped  = 0;
    std::atomic<size_t> ssd_tail_async_admitted{0};

    // Priority 1A: Frequency-gated, RAM-only, capped exact-layer VRAM promotions (-1 restores legacy cpu_share)
    const int32_t exact_fill_max   = [] { const char * v = getenv("LLAMA_MOE_CACHE_EXACT_FILL_MAX");   return v && *v ? atoi(v) : 2; }();
    const float   exact_min_crf    = [] { const char * v = getenv("LLAMA_MOE_CACHE_EXACT_MIN_CRF");    return v && *v ? std::max(0.0f, (float) atof(v)) : 3.0f; }();
    const float   exact_vict_ratio = [] { const char * v = getenv("LLAMA_MOE_CACHE_EXACT_VICT_RATIO"); return v && *v ? std::max(0.0f, (float) atof(v)) : 1.60f; }();
    // i544: DSpark unfrozen exact gating + pinned ram_ring H2D (opt-in; pairs with LLAMA_DSPARK_NUMA_STRIPE=1)
    const int32_t dspark_exact_fill_max   = [] { const char * v = getenv("LLAMA_DSPARK_EXACT_FILL_MAX");   return v && *v ? atoi(v) : -1; }();
    const float   dspark_exact_min_crf    = [] { const char * v = getenv("LLAMA_DSPARK_EXACT_MIN_CRF");    return v && *v ? std::max(0.0f, (float) atof(v)) : 0.50f; }();
    const float   dspark_exact_vict_ratio = [] { const char * v = getenv("LLAMA_DSPARK_EXACT_VICT_RATIO"); return v && *v ? std::max(0.0f, (float) atof(v)) : 1.10f; }();
    const bool    dspark_ram_ring         = [] { const char * v = getenv("LLAMA_DSPARK_RAM_RING");         return v && *v && atoi(v) != 0; }();
    int32_t ubatch_exact_fills = 0;
    // i327: SP-MoE Async Lookahead RAM->VRAM Pre-Staging budgets & cutoff-layer policy
    const int32_t la_vram_max    = [] { const char * v = getenv("LLAMA_MOE_LA_VRAM_MAX"); return v && *v ? std::max(0, atoi(v)) : 1; }();
    const int32_t la_vram_ub_max = [] { const char * v = getenv("LLAMA_MOE_LA_VRAM_UB_MAX"); return v && *v ? std::max(0, atoi(v)) : 6; }();
    const int32_t la_cutoff_hi   = [] { const char * v = getenv("LLAMA_MOE_LA_CUTOFF_HI"); return v && *v ? std::max(0, atoi(v)) : 2; }();
    int32_t ubatch_la_vram       = 0;
    size_t  la_vram_promos       = 0;
    size_t  exact_gate_fills   = 0;
    size_t  exact_gate_to_cpu  = 0;
    size_t  exact_gate_no_ram  = 0;
    size_t  exact_gate_low_crf = 0;
    size_t  exact_gate_capped  = 0;

    // Priority 2B + Batch #7: Cap background RAM admit batch=1 (5.76ms fits 14-17ms DSpark gap), queue<=8, 1 read/gap.
    const int32_t ram_admit_batch_max = [] {
        const char * v = getenv("LLAMA_MOE_RAM_ADMIT_BATCH");
        return (v && *v) ? std::clamp(atoi(v), 1, 16) : 1;
    }();
    const int32_t ram_admit_max_q = [] {
        const char * v = getenv("LLAMA_MOE_RAM_ADMIT_MAX_Q");
        return (v && *v) ? std::clamp(atoi(v), 1, 64) : 8;
    }();
    const int32_t admit_gap_budget_max = [] {
        const char * v = getenv("LLAMA_MOE_ADMIT_GAP_BUDGET");
        return (v && *v) ? std::clamp(atoi(v), 0, 8) : 2;
    }();
    // v64 (Pillar A, 100% lossless): Defer skipped-tail RAM slot allocation to end_decode_step()
    // with priority ranking (L15..L39 & lower rank first), eliminating inflight=1 limbo wait_inflight stalls.
    const bool zero_limbo_admit = [] {
        const char * v = getenv("LLAMA_MOE_ZERO_LIMBO_ADMIT");
        return v == nullptr || *v == '\0' || atoi(v) != 0;
    }();

    // Phase 4 Policy 1: Opt-in Async Non-Blocking SSD Tail (LLAMA_MOE_SSD_ASYNC_TAIL=1)
    bool          ssd_async_tail    = [] { const char * v = getenv("LLAMA_MOE_SSD_ASYNC_TAIL"); return v != nullptr && atoi(v) != 0; }();
    const float   ssd_mass_tau      = [] { const char * v = getenv("LLAMA_MOE_SSD_MASS_TAU"); return v && *v ? std::max(0.0f, (float) atof(v)) : 0.22f; }();
    // i478 (Pillar B TAT: Tier-Aware TailDrop): skip tiny-weight non-VRAM RAM tail experts (rank>=2, L2..L37, 100% VRAM & anchors exact + renorm)
    const float   tat_ram_tau       = [] { const char * v = getenv("LLAMA_MOE_TAT_RAM_TAU"); return v && *v ? std::clamp((float) atof(v), 0.0f, 0.50f) : 0.0f; }();
    int32_t       ssd_skip_min_rank = [] { const char * v = getenv("LLAMA_MOE_SSD_SKIP_MIN_RANK"); return v && *v ? std::max(1, atoi(v)) : 1; }();
    int32_t       base_ssd_skip_min_rank = 1;
    std::vector<uint8_t> ssd_anchor_mask;
    am_evict_table       am_evict;
    std::vector<uint8_t> exact_mask;
    bool has_exact_layers = false;

    // i302: Crash-Free Margin-Gated Adaptive Expert Count (Top-6 -> K=3..6)
    bool          adap_k_enable    = [] { const char * v = getenv("LLAMA_MOE_ADAP_K_ENABLE"); return v != nullptr && atoi(v) != 0; }();
    int32_t       adap_k_min       = [] { const char * v = getenv("LLAMA_MOE_ADAP_K_MIN"); return v && *v ? atoi(v) : 3; }();
    const float   adap_tau_sharp   = [] { const char * v = getenv("LLAMA_MOE_ADAP_TAU_SHARP"); return v && *v ? std::max(0.0f, (float) atof(v)) : 0.55f; }();
    struct adap_k_cand {
        int32_t k;
        int32_t in_ram;
        float   w;
    };
    std::vector<uint8_t>     adap_k_kept;
    std::vector<uint8_t>     adap_k_keep_cpu;
    std::vector<adap_k_cand> adap_k_misses;
    std::vector<uint8_t>     scan_draft_only; // i324: persistent scratch for i313 scan_resist (0 heap allocs/layer)
    std::vector<uint8_t>     scan_hit_cnt;
    size_t                   adap_k_pruned_slots       = 0;
    size_t                   adap_k_skipped_cpu_exps   = 0;
    size_t                   adap_k_zero_bypass_layers = 0;

    // i303: AdapMoE Online Utility-Skewed Non-Uniform VRAM Layer Allocation (default OFF)
    bool          adap_alloc_enable    = [] { const char * v = getenv("LLAMA_MOE_ADAP_ALLOC"); return v != nullptr && atoi(v) != 0; }();
    const int32_t adap_alloc_min_slots = [] { const char * v = getenv("LLAMA_MOE_ADAP_ALLOC_MIN_SLOTS"); return v && *v ? std::max(1, atoi(v)) : 14; }();
    const int32_t adap_alloc_max_slots = [] { const char * v = getenv("LLAMA_MOE_ADAP_ALLOC_MAX_SLOTS"); return v && *v ? std::max(1, atoi(v)) : 64; }();
    const int32_t adap_alloc_window    = [] { const char * v = getenv("LLAMA_MOE_ADAP_ALLOC_WINDOW"); return v && *v ? std::max(1, atoi(v)) : 16; }();

    // i307 / i316: Dynamic Phase Routing / DSpark-Confidence-Gated Dynamic ROUTE_BIAS + SSD_SKIP_MIN_RANK
    bool          phase_routing_enable = [] {
        const char * v1 = getenv("LLAMA_PHASE_ROUTING");
        const char * v2 = getenv("LLAMA_CONF_ROUTING");
        return (v1 != nullptr && atoi(v1) != 0) || (v2 != nullptr && atoi(v2) != 0);
    }();
    bool          conf_routing_enable = [] { const char * v = getenv("LLAMA_CONF_ROUTING"); return v != nullptr && atoi(v) != 0; }();
    const float   phase_think_rb_scale = [] { const char * v = getenv("LLAMA_PHASE_THINK_RB_SCALE"); return v && *v ? std::max(0.0f, (float) atof(v)) : 1.35f; }();
    const float   phase_ans_rb_scale   = [] { const char * v = getenv("LLAMA_PHASE_ANS_RB_SCALE");   return v && *v ? std::max(0.0f, (float) atof(v)) : 0.60f; }();
    bool          base_ssd_async_tail  = false;
    bool          base_adap_k_enable   = false;
    int32_t       route_profile        = 0;
    size_t        phase_switches       = 0;

    // i312 + i371 + i373.5: Batch-Mass-Ranked CPU/SSD Budget Cap (target + draft-model)
    const int32_t batch_cpu_cap   = [] { const char * v = getenv("LLAMA_MOE_BATCH_CPU_CAP"); return v && *v ? std::max(0, atoi(v)) : 0; }();
    const int32_t mid_cpu_cap     = [] { const char * v = getenv("LLAMA_MOE_MID_CPU_CAP"); return v && *v ? std::max(0, atoi(v)) : 0; }();
    const int32_t dspark_cpu_cap  = [] { const char * v = getenv("LLAMA_DSPARK_CPU_CAP"); return v && *v ? std::max(0, atoi(v)) : 0; }();
    const float   dspark_rb_alpha = [] { const char * v = getenv("LLAMA_DSPARK_ROUTE_BIAS"); return v && *v ? std::clamp((float) atof(v), 0.0f, 0.5f) : 0.0f; }();
    const int32_t batch_ssd_cap   = [] { const char * v = getenv("LLAMA_MOE_BATCH_SSD_CAP"); return v && *v ? std::max(0, atoi(v)) : 1; }();
    // i381 (Fast-preset only): keep top fraction of used Tier-3 SSD experts on non-anchor layers during large-batch prefill (0 = off / lossless)
    const float   prefill_ssd_keep = [] { const char * v = getenv("LLAMA_MOE_PREFILL_SSD_KEEP"); return v && *v ? std::clamp((float) atof(v), 0.0f, 1.0f) : 0.0f; }();
    // i383 (Fast-preset only): dynamically scale prefill_ssd_keep by prompt length (1.0 on <=256 tok deltas, 0.65 <=2K, 0.45 <=8K, prefill_ssd_keep >8K)
    const bool    prefill_ssd_adaptive = [] { const char * v = getenv("LLAMA_MOE_PREFILL_SSD_ADAPTIVE"); return v != nullptr && atoi(v) != 0; }();
    int64_t       prefill_tokens_seen  = 0;
    bool          prefill_ubatch_counted = false;
    std::vector<float>   batch_mass;
    std::vector<uint8_t> batch_dom_r0;
    size_t               batch_cap_skipped = 0;

    // i308: Dynamic Zero-Sync Layer Promotion (default OFF)
    int                  defer_cpu_mode         = [] { const char * v = getenv("LLAMA_MOE_DEFER_CPU"); return v && *v ? atoi(v) : 0; }();
    ggml_tensor *        deferred_cpu_raw       = nullptr;
    ggml_tensor *        deferred_cpu_info_raw  = nullptr;
    ggml_tensor *        deferred_cpu_info_w    = nullptr;
    bool                 dyn_sg_enable          = [] { const char * v = getenv("LLAMA_MOE_DYNAMIC_SG"); return v != nullptr && atoi(v) != 0; }();
    const float          dyn_sg_thresh          = [] { const char * v = getenv("LLAMA_MOE_DYNAMIC_SG_THRESH"); return v && *v ? std::clamp((float) atof(v), 0.50f, 1.0f) : 0.985f; }();
    std::vector<uint8_t> dyn_sg_active;
    std::vector<uint8_t> dyn_sg_high_streak;
    std::vector<uint8_t> dyn_sg_ever_promoted;
    size_t               dyn_sg_promoted_layers = 0;
    size_t               dyn_sg_promotions      = 0;
    size_t               dyn_sg_demotions       = 0;
    size_t               dyn_sg_bypassed_steps  = 0;
    size_t               dyn_sg_skipped_misses  = 0;

    bool has_sg_mode()  const { return supergraph_edge_lo != 0 || supergraph_edge_hi != 0 || has_exact_layers; }
    bool has_sg_edges() const { return supergraph_edge_lo > 0  || supergraph_edge_hi > 0  || has_exact_layers; }

    int nvme_node = -1;

    struct ram_admit_req {
        int32_t ig;
        int32_t il;
        int32_t e;
        int32_t rs;      // pre-allocated slot in groups[ig].ram with inflight[rs] == 1
        bool    is_tail = false;
        bool    is_warm = false; // i331: low-priority startup profile pre-warm
        bool    urgent  = false; // i463: hoisted by live decode hit (never blocked by pop_st_inflight)
    };
    std::thread              ram_admit_thread;
    std::mutex               ram_admit_mu;
    std::condition_variable  ram_admit_cv;
    std::deque<ram_admit_req> ram_admit_q;
    std::deque<ram_admit_req> ram_warm_q;
    struct warm_backlog_item {
        int32_t         ig;
        int32_t         il;
        int32_t         e;
        const uint8_t * file_ptr;
    };
    std::deque<warm_backlog_item> ram_warm_backlog;
    std::atomic<int32_t>     ram_admit_pending{0};
    std::atomic<int32_t>     ram_warm_pending{0};
    std::atomic<bool>        pop_st_inflight{false};
    std::atomic<bool>        decode_active{false};
    std::atomic<bool>        saw_decode_step{false};
    std::atomic<int32_t>     admit_gap_budget{2};
    struct tail_cand_t {
        int32_t ig;
        int32_t il;
        int32_t e;
        float   prio;
        bool    is_tail;
    };
    std::vector<tail_cand_t> tail_cands; // main-thread only, flushed at end_decode_step()
    bool                     ram_admit_cv_reg = false;
    bool                     ram_admit_stop = false;

    // i456 + i480: Zero-poisoning idle warm pump — never pre-allocate inflight=1 slots while decode is active,
    // and keep <= 4 slots in ram_warm_q so live decode never spin-yields on poisoned warm slots!
    void pump_ram_warm_backlog(size_t max_add = 4) {
        if (ram_warm_backlog.empty() || decode_active.load(std::memory_order_acquire) ||
            ram_warm_pending.load(std::memory_order_acquire) >= 4) {
            return;
        }
        std::vector<ram_admit_req> batch;
        batch.reserve(max_add);
        while (!ram_warm_backlog.empty() && batch.size() < max_add) {
            const warm_backlog_item it = ram_warm_backlog.front();
            ram_warm_backlog.pop_front();
            if (it.ig < 0 || it.ig >= (int32_t) groups.size()) { continue; }
            group & g = groups[it.ig];
            if (!g.ram.active() || !g.ram.inflight) { continue; }
            const layer & l = layers[it.il];
            if (l.slot_map && l.slot_map->data) {
                const int32_t * slots = (const int32_t *) l.slot_map->data;
                if (slots[it.e] < g.n_slots) { continue; } // already in VRAM
            }
            if (g.ram.lookup(it.il, it.e) >= 0) { continue; } // already in RAM
            if (g.ram.free_list[g.ram.half_of(it.il, it.e)].size() <= 64) { continue; }
            const int32_t rs = g.ram.alloc_slot(it.il, it.e, /*speculative=*/true, &g.lru);
            if (rs < 0) { continue; }
            g.ram.inflight[rs].store(1, std::memory_order_release);
            batch.push_back({ it.ig, it.il, it.e, rs, false, true });
        }
        if (!batch.empty()) {
            ram_admit_start();
            {
                std::lock_guard<std::mutex> lk(ram_admit_mu);
                for (const auto & r : batch) {
                    ram_warm_q.push_back(r);
                }
                ram_warm_pending.fetch_add((int32_t) batch.size(), std::memory_order_relaxed);
            }
            ram_admit_cv.notify_one();
        }
    }

    // i331 + i463: If a live decode hits a slot still waiting in ram_warm_q or ram_admit_q, hoist it to front as urgent (0 HoL stall, deadlock-free)
    void ram_warm_boost(int32_t ig, int32_t rs) {
        if (ram_warm_pending.load(std::memory_order_acquire) <= 0 &&
            ram_admit_pending.load(std::memory_order_acquire) <= 0) { return; }
        std::lock_guard<std::mutex> lk(ram_admit_mu);
        for (auto it = ram_warm_q.begin(); it != ram_warm_q.end(); ++it) {
            if (it->ig == ig && it->rs == rs) {
                ram_admit_req r = *it;
                r.urgent = true;
                ram_warm_q.erase(it);
                ram_warm_pending.fetch_sub(1, std::memory_order_relaxed);
                ram_admit_q.push_front(r);
                ram_admit_cv.notify_one();
                return;
            }
        }
        for (auto it = ram_admit_q.begin(); it != ram_admit_q.end(); ++it) {
            if (it->ig == ig && it->rs == rs) {
                ram_admit_req r = *it;
                r.urgent = true;
                ram_admit_q.erase(it);
                ram_admit_q.push_front(r);
                ram_admit_cv.notify_one();
                return;
            }
        }
    }

    void ram_admit_start() {
        if (ram_admit_thread.joinable()) { return; }
        if (!ram_admit_cv_reg) {
            std::lock_guard<std::mutex> elk(g_engram_notify_mu);
            g_engram_notify_cvs.push_back(&ram_admit_cv);
            ram_admit_cv_reg = true;
        }
        ram_admit_thread = std::thread([this] {
            pin_thread_to_numa_node(nvme_node);
            for (;;) {
                std::vector<ram_admit_req> batch;
                {
                    std::unique_lock<std::mutex> lk(ram_admit_mu);
                    ram_admit_cv.wait(lk, [this] {
                        const bool pop_busy = pop_st_inflight.load(std::memory_order_acquire);
                        const bool dec_busy = decode_active.load(std::memory_order_acquire);
                        const bool l1_busy  = g_engram_l1_busy.load(std::memory_order_acquire);
                        const bool pf_busy  = vram_borrowed_atomic.load(std::memory_order_acquire);
                        const bool dec_seen = saw_decode_step.load(std::memory_order_acquire);
                        const bool gap_ok   = !dec_seen || admit_gap_budget.load(std::memory_order_acquire) > 0;
                        // i503 + Batch #7 + i552: Yield non-urgent NVMe reads while decode, prefill borrow, pop_st, or Engram L1 owns NVMe.
                        const bool bg_ok       = !pop_busy && !dec_busy && !l1_busy && !pf_busy && gap_ok;
                        const bool admit_ready = !ram_admit_q.empty() && (ram_admit_q.front().urgent || bg_ok);
                        const bool warm_ready  = !ram_warm_q.empty() && bg_ok;
                        return ram_admit_stop || admit_ready || warm_ready;
                    });
                    if (ram_admit_stop) {
                        auto drain_q = [&](std::deque<ram_admit_req> & q, bool is_warm_q) {
                            while (!q.empty()) {
                                const auto & r = q.front();
                                if (r.ig >= 0 && r.ig < (int32_t) groups.size() && groups[r.ig].ram.inflight &&
                                    r.rs >= 0 && r.rs < groups[r.ig].ram.n_slots) {
                                    groups[r.ig].ram.inflight[r.rs].store(0, std::memory_order_release);
                                }
                                if (is_warm_q) {
                                    ram_warm_pending.fetch_sub(1, std::memory_order_relaxed);
                                } else if (!r.is_warm) {
                                    ram_admit_pending.fetch_sub(1, std::memory_order_relaxed);
                                }
                                q.pop_front();
                            }
                        };
                        drain_q(ram_admit_q, false);
                        drain_q(ram_warm_q, true);
                        return;
                    }
                    const bool pop_busy = pop_st_inflight.load(std::memory_order_acquire);
                    const bool dec_busy = decode_active.load(std::memory_order_acquire);
                    const bool l1_busy  = g_engram_l1_busy.load(std::memory_order_acquire);
                    const bool pf_busy  = vram_borrowed_atomic.load(std::memory_order_acquire);
                    const bool dec_seen = saw_decode_step.load(std::memory_order_acquire);
                    int32_t gap_rem     = dec_seen ? std::max<int32_t>(0, admit_gap_budget.load(std::memory_order_acquire)) : ram_admit_batch_max;
                    const bool bg_ok    = !pop_busy && !dec_busy && !l1_busy && !pf_busy && (!dec_seen || gap_rem > 0);
                    int32_t bg_taken    = 0;
                    while (!ram_admit_q.empty() && (int32_t) batch.size() < ram_admit_batch_max) {
                        const bool is_urg = ram_admit_q.front().urgent;
                        if (!is_urg && (!bg_ok || (dec_seen && bg_taken >= gap_rem))) {
                            break;
                        }
                        batch.push_back(ram_admit_q.front());
                        ram_admit_q.pop_front();
                        if (!is_urg) { bg_taken++; }
                    }
                    // i463 + i480 + Batch #7: Pace ram_warm_q to <= gap_rem (1 expert = 5.76ms) during decode gaps
                    if (batch.empty() && !ram_warm_q.empty() && bg_ok) {
                        const int32_t max_warm = dec_seen ? std::min<int32_t>(1, gap_rem) : 4;
                        while (!ram_warm_q.empty() && (int32_t) batch.size() < max_warm) {
                            batch.push_back(ram_warm_q.front());
                            ram_warm_q.pop_front();
                            ram_warm_pending.fetch_sub(1, std::memory_order_relaxed);
                            bg_taken++;
                        }
                    }
                    if (dec_seen && bg_taken > 0) {
                        int32_t cur = admit_gap_budget.load(std::memory_order_relaxed);
                        while (cur > 0 && !admit_gap_budget.compare_exchange_weak(
                                cur, std::max<int32_t>(0, cur - bg_taken),
                                std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        }
                    }
                }

                struct q_item {
                    const uint8_t *     src;
                    const ggml_tensor * w;
                    ggml_tensor *       rb;
                    int32_t             rs;
                    size_t              raw_off;
                    size_t              raw_sz;
                };
                std::vector<moe_cache_reader::host_req> reqs;
                reqs.reserve(batch.size() * 3);
                std::vector<q_item> qjobs;
                size_t raw_total = 0;

                for (const auto & r : batch) {
                    if (r.ig < 0 || r.ig >= (int32_t) groups.size()) { continue; }
                    group & g = groups[r.ig];
                    const layer & l = layers[r.il];
                    if (!g.ram.active()) { continue; }
                    for (size_t ip = 0; ip < l.experts.size() && ip < g.ram.banks.size(); ++ip) {
                        const ggml_tensor * w = l.experts[ip];
                        ggml_tensor * rb = g.ram.banks[ip];
                        const size_t sz = llama_moe_expert_bytes(w);
                        const uint8_t * src_p = (const uint8_t *) w->data + (size_t) r.e * w->nb[2];
                        if (rb->type == w->type) {
                            uint8_t * dst_p = (uint8_t *) rb->data + (size_t) r.rs * rb->nb[2];
                            reqs.push_back({ src_p, sz, dst_p });
                        } else {
                            qjobs.push_back({ src_p, w, rb, r.rs, raw_total, sz });
                            raw_total += sz;
                        }
                    }
                }

                std::vector<uint8_t> raw_stage;
                if (raw_total > 0) {
                    raw_stage.resize(raw_total);
                    for (const auto & q : qjobs) {
                        reqs.push_back({ q.src, q.raw_sz, raw_stage.data() + q.raw_off });
                    }
                }

                if (!reqs.empty()) {
                    const auto tra0 = std::chrono::steady_clock::now();
                    if (reader != nullptr && reader->ok) {
                        reader->read_batch_to_host(reqs, /*ring_sel=*/2);
                    } else {
                        for (const auto & rq : reqs) { memcpy(rq.dst, rq.src, rq.size); }
                    }
                    const double tra_ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - tra0).count() * 1000.0;
                    if (tra_ms > 500.0) {
                        const int32_t il0 = batch.empty() ? -1 : batch[0].il;
                        const int32_t e0  = batch.empty() ? -1 : batch[0].e;
                        const int urg0    = (!batch.empty() && batch[0].urgent) ? 1 : 0;
                        const int warm0   = (!batch.empty() && batch[0].is_warm) ? 1 : 0;
                        LLAMA_LOG_WARN("moe_cache: ram_admit STALL %.1f ms (batch=%zu, reqs=%zu, il0=%d, e0=%d, urgent=%d, warm=%d)\n",
                            tra_ms, batch.size(), reqs.size(), il0, e0, urg0, warm0);
                    }
                }

                for (const auto & q : qjobs) {
                    const int64_t ncols = q.w->ne[0], nrows = q.w->ne[1];
                    const float * f32_ptr = nullptr;
                    std::vector<float> f32;
                    if (q.w->type == GGML_TYPE_F32) {
                        f32_ptr = (const float *) (raw_stage.data() + q.raw_off);
                    } else {
                        f32.resize((size_t) ncols * (size_t) nrows);
                        ggml_get_type_traits(q.w->type)->to_float(raw_stage.data() + q.raw_off, f32.data(), ncols * nrows);
                        f32_ptr = f32.data();
                    }
                    uint8_t * dst_p = (uint8_t *) q.rb->data + (size_t) q.rs * q.rb->nb[2];
                    ggml_quantize_chunk(q.rb->type, f32_ptr, dst_p, 0, nrows, ncols, nullptr);
                }

                for (const auto & r : batch) {
                    // i541 (D-P1-16 / ro99/strata): Off-critical-path E8M0 0xFF (NaN) scale-byte admission guard on MXFP4 experts
                    static const bool e8m0_guard_on = [] {
                        const char * v = getenv("LLAMA_MOE_E8M0_GUARD");
                        return v == nullptr || *v == '\0' || atoi(v) != 0;
                    }();
                    if (e8m0_guard_on && r.ig >= 0 && r.ig < (int32_t) groups.size() &&
                        r.il >= 0 && r.il < (int32_t) layers.size()) {
                        group & g = groups[r.ig];
                        const layer & l = layers[r.il];
                        if (g.ram.active() && r.rs >= 0 && r.rs < g.ram.n_slots) {
                            for (size_t ip = 0; ip < l.experts.size() && ip < g.ram.banks.size(); ++ip) {
                                ggml_tensor * rb = g.ram.banks[ip];
                                if (rb->type == GGML_TYPE_MXFP4) {
                                    const uint8_t * ptr = (const uint8_t *) rb->data + (size_t) r.rs * rb->nb[2];
                                    const size_t nbytes = llama_moe_expert_bytes(l.experts[ip]);
                                    for (size_t off = 0; off + 17 <= nbytes; off += 17) {
                                        if (ptr[off] == 0xFFu) {
                                            LLAMA_LOG_ERROR("moe_cache: E8M0 NaN scale byte (0xFF) detected on admission (il=%d, e=%d, bank=%zu, off=%zu)\n",
                                                            r.il, r.e, ip, off);
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (r.ig >= 0 && r.ig < (int32_t) groups.size() && groups[r.ig].ram.inflight &&
                        r.rs >= 0 && r.rs < groups[r.ig].ram.n_slots) {
                        groups[r.ig].ram.inflight[r.rs].store(0, std::memory_order_release);
                    }
                    if (r.is_tail) {
                        ssd_tail_async_admitted.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (!r.is_warm) {
                        ram_admit_pending.fetch_sub(1, std::memory_order_relaxed);
                    }
                }
            }
        });
    }

    void ram_admit_shutdown() {
        if (!ram_admit_thread.joinable()) { return; }
        {
            std::lock_guard<std::mutex> lk(ram_admit_mu);
            ram_admit_stop = true;
        }
        ram_admit_cv.notify_all();
        ram_admit_thread.join();
        if (ram_admit_cv_reg) {
            std::lock_guard<std::mutex> elk(g_engram_notify_mu);
            auto it = std::find(g_engram_notify_cvs.begin(), g_engram_notify_cvs.end(), &ram_admit_cv);
            if (it != g_engram_notify_cvs.end()) {
                g_engram_notify_cvs.erase(it);
            }
            ram_admit_cv_reg = false;
        }
    }

    void ram_admit_enqueue_batch(std::vector<ram_admit_req> && reqs) {
        if (reqs.empty()) { return; }
        {
            std::lock_guard<std::mutex> lk(ram_admit_mu);
            ram_admit_pending.fetch_add((int32_t) reqs.size(), std::memory_order_relaxed);
            for (auto & r : reqs) {
                ram_admit_q.push_back(r);
            }
        }
        ram_admit_start();
        ram_admit_cv.notify_one();
    }

    // Main-thread caller for ssd_async_tail: when zero_limbo_admit is active during decode,
    // record priority-scored candidate without allocating an inflight=1 limbo slot;
    // end_decode_step() allocates and dispatches only the top admit_gap_budget_max items for the DSpark gap.
    void ram_admit_enqueue(int32_t ig, int32_t il, int32_t e, bool is_tail = true, float prio = 1.0f) {
        if (ig < 0 || ig >= (int32_t) groups.size()) { return; }
        group & g = groups[ig];
        if (!g.ram.active() || !g.ram.inflight) { return; }
        if (g.ram.lookup(il, e) >= 0) { return; }
        if (zero_limbo_admit && decode_active.load(std::memory_order_relaxed)) {
            if (tail_cands.size() < 128) {
                tail_cands.push_back({ ig, il, e, prio, is_tail });
            }
            return;
        }
        if (ram_admit_pending.load(std::memory_order_relaxed) >= ram_admit_max_q) { return; }
        const int32_t rs = g.ram.alloc_slot(il, e, /*speculative=*/!is_tail, &g.lru);
        if (rs < 0) { return; }
        g.ram.inflight[rs].store(1, std::memory_order_release);
        ram_admit_enqueue_batch({ { ig, il, e, rs, is_tail } });
    }

    void flush_tail_cands_for_gap() {
        if (tail_cands.empty()) { return; }
        const int32_t inflight_now = ram_admit_pending.load(std::memory_order_acquire);
        const int32_t budget = std::max<int32_t>(0, admit_gap_budget_max - inflight_now);
        if (budget <= 0) {
            tail_cands.clear();
            return;
        }
        std::sort(tail_cands.begin(), tail_cands.end(), [](const tail_cand_t & a, const tail_cand_t & b) {
            return a.prio > b.prio;
        });
        std::vector<ram_admit_req> reqs;
        reqs.reserve((size_t) budget);
        for (const auto & c : tail_cands) {
            if ((int32_t) reqs.size() >= budget) { break; }
            if (c.ig < 0 || c.ig >= (int32_t) groups.size() || c.il < 0 || c.il >= (int32_t) layers.size()) { continue; }
            group & g = groups[c.ig];
            const layer & l = layers[c.il];
            if (!g.ram.active() || !g.ram.inflight) { continue; }
            if (l.slot_map != nullptr && l.slot_map->data != nullptr && c.e >= 0 && c.e < n_expert_model) {
                const int32_t * sm = (const int32_t *) l.slot_map->data;
                if (sm[c.e] < g.n_slots) { continue; }
            }
            if (g.ram.lookup(c.il, c.e) >= 0) { continue; }
            const int32_t rs = g.ram.alloc_slot(c.il, c.e, /*speculative=*/!c.is_tail, &g.lru);
            if (rs < 0) { continue; }
            g.ram.inflight[rs].store(1, std::memory_order_release);
            reqs.push_back({ c.ig, c.il, c.e, rs, c.is_tail });
        }
        tail_cands.clear();
        if (!reqs.empty()) {
            ram_admit_enqueue_batch(std::move(reqs));
        }
    }

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    // LLAMA_MOE_CACHE_TIMERS=1: wall time of each step of copy(), per ubatch, logged at exit (i12.1 measurement build)
    // between = from the end of one layer's copy() to the start of the next layer's in the same ubatch: the CPU part of
    // the graph (CPU-miss matmuls) plus scheduling; sync = waiting for the GPU to finish everything up to the router
    struct timers {
        double scan = 0, sync = 0, plan = 0, prefetch = 0, upload = 0, evict = 0, between = 0; // seconds
        size_t ubatches = 0, layers = 0, prefetch_bytes = 0;
        size_t faults = 0; // i14.1: process page faults (soft + hard) between consecutive copy() calls, charged to this bucket
    };
    size_t tm_last_faults = 0;
    const bool timing = [] { const char * v = getenv("LLAMA_MOE_CACHE_TIMERS"); return v != nullptr && atoi(v) != 0; }();
    timers tm_small, tm_large;
    int32_t tm_last_il = -1;
    std::chrono::steady_clock::time_point tm_last_exit;
    double tm_prepare_cpu_last = 0.0;
    int64_t last_n_tok = 0;

    // i14: one I/O worker for the CPU-miss prefetch and the evict of uploaded experts in generation-sized ubatches
    // (LLAMA_MOE_CACHE_ASYNC=0 keeps both synchronous, as i12)
    const bool async_io = [] { const char * v = getenv("LLAMA_MOE_CACHE_ASYNC"); return v == nullptr || atoi(v) != 0; }();
    struct io_job {
        bool evict;
        llama_memory_ranges mr;
        std::chrono::steady_clock::time_point pushed;
        // i16: copies into pinned staging (dst, src); done is set and *outstanding decremented when they are complete
        std::vector<std::pair<uint8_t *, llama_memory_range>> stage;
        std::shared_ptr<std::atomic<bool>> done;
        std::atomic<int> * outstanding = nullptr;
        int arm = -1; // i18: A/B arm of the token that pushed it (generation only), -1 otherwise
        bool cached = false; // i20: filter resident ranges, then read the cold ones with buffered ReadFile
        struct h2d_copy {
            ggml_tensor *  tensor;
            const void  *  src;
            size_t         offset;
            size_t         size;
            int            src_type = -1;
            int64_t        nelem = 0;
            requant_set_fn requant_fn = nullptr;
        };
        std::vector<h2d_copy> h2d;
    };
    // i15: LLAMA_MOE_CACHE_IO_THREADS = number of I/O workers (default 1); with several, the CPU-miss prefetch of each
    // expert tensor is its own job, so reads of one layer run at queue depth > 1
    const int io_n_threads = [] { const char * v = getenv("LLAMA_MOE_CACHE_IO_THREADS"); const int n = v ? atoi(v) : 1; return n < 1 ? 1 : (n > 16 ? 16 : n); }();
    std::vector<std::thread> io_threads;
    std::mutex              io_mutex;
    std::condition_variable io_cv;
    std::deque<io_job>      io_jobs;
    bool                    io_stop = false;
    double                  io_prefetch_s = 0, io_evict_s = 0; // worker-side time, under io_mutex
    double                  io_prefetch_lat_s = 0;             // push-to-done of the prefetch jobs (queueing + read)
    size_t                  io_n_prefetch = 0, io_n_evict = 0;
    double                  io_stage_s = 0;
    size_t                  io_n_stage = 0;

    // i16: deferred uploads. A fill of a one-token ubatch is computed on the CPU this token (its slot is reserved), a worker
    // copies it from the mmap into pinned staging, and the next copy() of the layer uploads it from there without the
    // pageable-memory staging copy on this thread. LLAMA_MOE_CACHE_DEFER=1 enables it; LLAMA_MOE_CACHE_AB=N alternates
    // on/off in blocks of N generated tokens and logs both arms (needs LLAMA_MOE_CACHE_TIMERS=1 for the timing part)
    const int  ab_block  = [] { const char * v = getenv("LLAMA_MOE_CACHE_AB"); return v ? std::max(0, atoi(v)) : 0; }();
    // i23.1: LLAMA_MOE_CACHE_AB_FLIP=1 inverts the per-request parity, so a pair of runs (0 and 1) gives every request both orders
    const int  ab_flip   = [] { const char * v = getenv("LLAMA_MOE_CACHE_AB_FLIP"); return v != nullptr && atoi(v) != 0 ? 1 : 0; }();
    const bool defer_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_DEFER"); return v != nullptr && atoi(v) != 0; }();
    struct defer_stage {
        ggml_backend_buffer_ptr buf;
        uint8_t * base = nullptr;
        size_t    cap  = 0;           // per half
        size_t    used[2] = {0, 0};
        int64_t   tok[2]  = {-1, -1}; // generated token that last reset the half
        std::atomic<int> outstanding[2];
    };
    std::vector<std::unique_ptr<defer_stage>> dstages; // per device, null if none
    struct pending {
        int32_t e, s, key;
        std::vector<uint8_t *> ptr; // per expert tensor of the layer
        std::shared_ptr<std::atomic<bool>> done;
        int     half = 0;   // staging half the copy went to
        int64_t tok  = -1;  // ds.tok[half] when the copy was queued
        bool    early = false; // i27: already uploaded from staging by another device's copy()
    };
    // i27: LLAMA_MOE_CACHE_EARLY_COMMIT=1 - in a one-token ubatch, copy() of a layer on one device uploads the staged
    // deferred fills of the OTHER device's layers right away, on that device's stream, while that device is idle; the
    // owning layer's commit then keeps the bookkeeping and skips the upload. A/B bit 16384.
    const bool early_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_EARLY_COMMIT"); return v != nullptr && atoi(v) != 0; }();
    bool   early_on = false;
    size_t n_commit_early = 0, n_commit_late = 0;
    std::vector<std::vector<pending>> pend; // per layer
    int64_t tok_gen  = 0;     // one-token ubatches so far
    int32_t last_il_any = -1;
    bool    ubatch_signalled = false; // llama_context calls begin_ubatch() before each ubatch (looped layers revisit il)
    bool    ubatch_started   = false;
    int64_t gen_run  = 0;     // consecutive one-token ubatches
    bool    defer_on = false; // arm of the current token
    size_t  n_deferred = 0, n_commit_staged = 0, n_commit_fallback = 0, n_commit_stale = 0, n_defer_full = 0;
    size_t  n_commit_reused = 0; // commits whose staging half had been reused (uploaded from the mmap)

    // A/B bookkeeping: token period = layer-0 entry to the next layer-0 entry of consecutive one-token ubatches
    struct arm_stats {
        std::vector<double> periods; // s
        double upload = 0, prefetch = 0, between = 0, sum = 0; // s
        size_t faults = 0;
    };
    arm_stats arms[2]; // [0] off, [1] on
    std::vector<std::pair<double, int>> blocks; // per block: summed period, count
    bool    ab_prev_valid = false;
    bool    ab_prev_arm   = false;
    int64_t ab_prev_tok   = 0;
    std::chrono::steady_clock::time_point ab_prev_start;
    timers ab_snap; // tm_small at the last boundary

    // i17: in the on arm the I/O worker takes prefetch and staging jobs before evicts (evicts only when nothing else waits)
    std::atomic<bool> worker_prio{false};
    // i28: LLAMA_MOE_CACHE_IO_AUX=1 - a second I/O thread runs the staging copies and evicts while aux_on is set, and
    // the main worker then runs only prefetch jobs. A/B bit 32768. Counters: push-to-pick and a per-job fit
    // service = a + b x MiB for prefetch jobs, by arm.
    const bool aux_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_IO_AUX"); return v != nullptr && atoi(v) != 0; }();
    std::atomic<bool> aux_on{false};
    bool   aux_started = false;
    double pick_lat_s[2] = {0, 0}; size_t pick_n[2] = {0, 0};
    double fit_n[2] = {0, 0}, fit_x[2] = {0, 0}, fit_y[2] = {0, 0}, fit_xx[2] = {0, 0}, fit_xy[2] = {0, 0};
    std::atomic<bool> worker_prio2{false}; // i18.2 (A/B bit 8): prefetch jobs first, then staging copies, then evicts
    // i17: robust A/B judging and the slow-token log
    // i16.1: arm fix - blocks count from the start of each request (gen_run) and the order flips every request, so every
    // in-request position gets both arms; LLAMA_MOE_CACHE_AB_WHAT selects what the arm switches (1 defer, 2 prio, 3 both)
    struct tok_rec { int64_t req; int64_t pos_block; bool arm; double period; };
    std::vector<tok_rec> tok_periods;  // every counted token (position > 2 in its request)
    int64_t req_n = 0;                 // requests seen (a non-generation ubatch after generation starts a new one)
    int64_t ab_prev_req = 0, ab_prev_pos = 0;
    bool    ab_prev_gen = false;       // the previous ubatch was a one-token ubatch (its period can be measured)
    const int ab_what = [] { const char * v = getenv("LLAMA_MOE_CACHE_AB_WHAT"); const int w = v ? atoi(v) : 1; return w < 1 || w > 65535 ? 1 : w; }();
    // i25: LLAMA_MOE_CACHE_WS_FLOOR_MIB=F - at each request start the process gets a hard working-set maximum of
    // working set + available - F, so about F MiB of RAM stays available (excess pages go to standby, still cached).
    // A/B bit 2048, per request like i24 (the cap is process-wide); the off arm removes the cap.
    const int64_t ws_floor_mib = [] { const char * v = getenv("LLAMA_MOE_CACHE_WS_FLOOR_MIB"); return v ? std::max(0LL, atoll(v)) : 0LL; }();
    size_t ws_cap_set = 0, ws_cap_fail = 0; double ws_cap_ms = 0, ws_avail_sum[2] = {0, 0}; size_t ws_avail_n[2] = {0, 0};
    int    req_arm_floor = 0; // arm of the current request for the floor
    int64_t ws_floor_req = -1;
    // i24: LLAMA_MOE_CACHE_PROMPT_ASYNC=1 - prompt ubatches (n_tok > 8) send their CPU-miss prefetch and their evicts to the
    // I/O worker like one-token ubatches do, instead of blocking the caller. A/B bit 1024: the arm is per request (on, off,
    // off, on by request number, inverted by AB_FLIP). Wall time of each large ubatch is summed per arm.
    const bool prompt_async_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_PROMPT_ASYNC"); return v != nullptr && atoi(v) != 0; }();
    bool   prompt_async_on = false;
    bool   lg_prev = false; int lg_prev_arm = 0;
    std::chrono::steady_clock::time_point lg_prev_start;
    double lg_sum[2] = {0, 0}; size_t lg_n[2] = {0, 0};
    std::vector<std::pair<int64_t, std::pair<int, double>>> lg_recs; // (request, (arm, seconds))
    // i22: the shared expert in the GPU split of the cached experts, so it runs while the CPU computes the misses
    // i271: -1 = unset (auto-on for Exact-Anchor layers with il >= 0), 0 = force off, 1 = force on
    const int shexp_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_SHEXP_EARLY"); return v != nullptr ? (atoi(v) != 0 ? 1 : 0) : -1; }();
    ggml_tensor * early_expand = nullptr;
    int  shexp_pred = -1;           // arm predicted at the last one-token graph build, -1 none
    size_t shexp_pred_ok = 0, shexp_pred_bad = 0, shexp_graphs[2] = {0, 0};
    // i21: A/B bit 128 switches work stealing in the one-token expert matmul (GGML_MMID_STEAL) per token, through the CPU
    // backend's proc address; outside the A/B the env decides
    void (*mmid_set_steal)(int) = [] {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
        return reg ? (void (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_cpu_mmid_set_steal") : nullptr;
    }();
    using mmid_is_inflight_fn  = bool (*)(void * ctx, const struct ggml_tensor * src0, int32_t slot);
    using mmid_wait_slots_fn   = void (*)(void * ctx, const struct ggml_tensor * src0, const int32_t * slots, const uint8_t * wait_mask, int n);
    using mmid_set_ram_hook_fn = void (*)(mmid_is_inflight_fn is_inf, mmid_wait_slots_fn wait_fn, void * ctx);
    mmid_set_ram_hook_fn mmid_set_ram_hook = [] {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
        return reg ? (mmid_set_ram_hook_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cpu_mmid_set_ram_hook") : nullptr;
    }();
    std::unordered_map<const ggml_tensor *, group *> ram_bank_group;
    bool ram_hook_registered = false;
    size_t io_fast_jobs[2] = {0, 0}, io_cold_jobs[2] = {0, 0}; // i21 rider: prefetch jobs under / over 0.2 ms, by arm
    // i18.5 (LOSSY): LLAMA_MOE_CACHE_SKIP_RANK=R - a CPU-miss expert whose best rank among the ubatch's tokens is R or
    // worse (0 = highest router weight) is dropped: it reads a zero slot on the device and is not computed on the CPU,
    // so it contributes nothing and costs no read. Cached experts and deferred uploads are never dropped. A/B bit 32.
    // i29a / i30 Gate 0: LLAMA_MOE_CACHE_SKIP_RANK=all drops all CPU misses (skip_rank = 0, VRAM-only); 0 stays off.
    const int skip_rank = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SKIP_RANK");
        if (!v || !*v) { return -1; }
        if (strcmp(v, "all") == 0) { return 0; }
        const int r = atoi(v);
        return r > 0 ? r : -1;
    }();
    bool skip_on = false;
    std::vector<int8_t>  min_rank;   // [n_expert] best rank of the expert in the current ubatch, 127 if not selected
    std::vector<uint8_t> skip_mark;  // [n_expert] 1 if the expert is dropped in the current layer
    size_t n_skipped_arm[2] = {0, 0}, n_cpu_arm[2] = {0, 0}; // dropped / CPU-miss experts in one-token ubatches, by arm
    size_t n_skipped_total = 0, n_cpu_total = 0;
    // i18: LLAMA_MOE_CACHE_PF_COLD=N - skip the CPU-miss prefetch of experts the CPU split touched in the last N tokens
    // (their pages are likely still resident); on by itself with N > 0, or on the A/B arm with LLAMA_MOE_CACHE_AB_WHAT bit 4
    const int pf_cold_n = [] { const char * v = getenv("LLAMA_MOE_CACHE_PF_COLD"); return v ? std::max(0, atoi(v)) : 0; }();
    bool   pf_cold_on = false;
    // i19: LLAMA_MOE_CACHE_PF_WS=1 - before the worker prefetch, drop the CPU-miss ranges whose sampled pages (first,
    // middle, last) are already in the working set: PrefetchVirtualMemory would only walk them. A/B bit 16.
    const bool pf_ws_env = [] { const char * v = getenv("LLAMA_MOE_CACHE_PF_WS"); return v != nullptr && atoi(v) != 0; }();
    bool   pf_ws_on = false;
    // i20: LLAMA_MOE_CACHE_PF_READ=K - the CPU-miss ranges of a generation token are cut into <= 512 KiB pieces and spread
    // over K worker jobs; each job drops its resident ranges (working-set query on the worker) and reads the cold ones
    // through the file cache with buffered ReadFile, K in parallel. A/B bit 64.
    const int pf_read_k = [] { const char * v = getenv("LLAMA_MOE_CACHE_PF_READ"); return v ? std::max(0, std::min(16, atoi(v))) : 0; }();
    bool   pf_read_on = false;
    size_t io_cold_read_bytes[2] = {0, 0}; // under io_mutex
    size_t pf_ws_skipped[2] = {0, 0}, pf_ws_checked[2] = {0, 0}; // bytes, by arm (generation tokens)
    std::vector<uint8_t> ws_resident;
    std::vector<std::vector<int64_t>> last_cpu_tok; // [layer][expert] generated token that last computed it on the CPU
    // i31: cross-layer quasi-hidden-state lookahead prefetch (100% lossless, prefetch-only)
    int32_t lookahead_k    = [] { const char * v = getenv("LLAMA_MOE_CACHE_LOOKAHEAD"); return v ? std::max(0, std::min(64, atoi(v))) : 0; }();
    const int32_t lookahead_dist = [] { const char * v = getenv("LLAMA_MOE_CACHE_LOOKAHEAD_DIST"); return v ? std::max(1, std::min(3, atoi(v))) : 1; }();
    const int32_t lookahead_ram_max = [] { const char * v = getenv("LLAMA_MOE_CACHE_LOOKAHEAD_RAM_MAX"); return v ? std::max(1, std::min(16, atoi(v))) : 6; }();
    // Zero-Sync Pure-VRAM Middle-Layer Super-Graph: LLAMA_MOE_CACHE_SUPERGRAPH_EDGE=E or "E_lo,E_hi" (-1 = all layers)
    int32_t supergraph_edge_lo = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SUPERGRAPH_EDGE");
        if (v && *v) { return atoi(v); }
        const char * sg = getenv("LLAMA_MOE_CACHE_SUPERGRAPH");
        return (sg && atoi(sg) != 0) ? -1 : 0;
    }();
    int32_t supergraph_edge_hi = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SUPERGRAPH_EDGE");
        if (v && *v) {
            const char * c = strchr(v, ',');
            return c ? atoi(c + 1) : atoi(v);
        }
        const char * sg = getenv("LLAMA_MOE_CACHE_SUPERGRAPH");
        return (sg && atoi(sg) != 0) ? -1 : 0;
    }();
    const bool wht32_moe = [] {
        const char * vm = getenv("LLAMA_WHT32_MOE");
        if (vm && *vm) { return atoi(vm) != 0; }
        const char * va = getenv("LLAMA_WHT32");
        return va && atoi(va) != 0;
    }();
    static void wht32_f32_inplace(float * x, int64_t n) {
        constexpr float inv_sqrt32 = 0.17677669529663689f;
        for (int64_t base = 0; base < n; base += 32) {
            float * b = x + base;
            for (int h = 1; h < 32; h <<= 1) {
                for (int i = 0; i < 32; i += 2 * h) {
                    for (int j = 0; j < h; ++j) {
                        const float u = b[i + j], v = b[i + j + h];
                        b[i + j] = u + v; b[i + j + h] = u - v;
                    }
                }
            }
            for (int i = 0; i < 32; ++i) { b[i] *= inv_sqrt32; }
        }
    }
    int32_t supergraph_protect_gqa = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_PROTECT_GQA");
        return v && *v ? std::max(0, atoi(v)) : 0;
    }();
    const int64_t supergraph_max_tok = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_MAX_TOK");
        return v && *v ? std::max<int64_t>(1, (int64_t) atoi(v)) : 16;
    }();
    int64_t sg_refresh_n = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_REFRESH");
        return v && *v ? std::max<int64_t>(0, (int64_t) atoi(v)) : 0;
    }();
    int64_t sg_refresh_edge_n = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_REFRESH_EDGE_N");
        return v && *v ? std::max<int64_t>(0, (int64_t) atoi(v)) : 0;
    }();
    const int64_t sg_refresh_first = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_REFRESH_FIRST");
        return v && *v ? std::max<int64_t>(1, (int64_t) atoi(v)) : 4;
    }();
    bool sg_async_refresh = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_ASYNC_REFRESH");
        return v && atoi(v) != 0;
    }();
    int64_t sg_decode_step = 0;
    int32_t sg_sync_stage = 0;      // 0=need step1 sync, 1=need sg_refresh_first sync, 2=done
    int64_t sg_last_full_step = 0;
    int64_t sg_last_edge_step = 0;
    int32_t sg_refresh_mode = 0; // 0=normal SG, 1=edge-only refresh, 2=full refresh, 3=prompt-tail unmasked
    int32_t sg_last_decode_mode = -1; // preserves sched_small[1..8] across transient prompt 0->3->0 flips
    int32_t sg_d2h_mode = 0;     // 0=none, 1=edge, 2=full, 3=prompt-sum
    int64_t sg_d2h_step = 0;     // decode step at which async D2H was enqueued
    bool    sg_prompt_active = false;
    bool    sg_prompt_used_sg = false;
    bool    sg_prompt_staged = false;
    bool    sg_logits_prompt_dirty = false;
    bool    scan_verify_ubatch     = false;
    int32_t sg_prompt_chunks = 0;
    struct sg_staged {
        int32_t il;
        int32_t e;
        int32_t spare_slot = -1;
        std::vector<size_t> offs; // per bank ip
    };
    std::vector<sg_staged> sg_pend;
    size_t                 sg_commit_pos = 0;
    const size_t           sg_commit_max = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_COMMIT_MAX");
        return v && *v ? (size_t) std::max(0, atoi(v)) : (size_t) 0;
    }();
    const bool sg_sync_full = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_SYNC_FULL");
        return v && atoi(v) != 0;
    }();
    int32_t sg_prompt = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_PROMPT");
        return v && *v ? std::max(0, atoi(v)) : 0;
    }();
    const int64_t sg_prompt_min = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_PROMPT_MIN");
        return v && *v ? (int64_t) std::max(0, atoi(v)) : (int64_t) 128;
    }();
    const float sg_prompt_min_fill = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_PROMPT_MIN_FILL");
        return v && *v ? std::max(0.0f, std::min(1.0f, (float) atof(v))) : 0.50f;
    }();
    int32_t sg_last_prompt_state = -1;
    bool sg_prompt_cache_warm() const {
        if (sg_prompt_min_fill <= 0.0f) { return true; }
        for (const auto & g : groups) {
            const int32_t cap = g.lru.capacity();
            if (cap <= 0) { continue; }
            int32_t n_sg_l = 0;
            for (int32_t il : g.layers) {
                if (is_supergraph_layer(il) && !is_full_resident_layer(il)) { ++n_sg_l; }
            }
            if (n_sg_l == 0) { continue; }
            if (g.lru.n_filled < (int32_t) (sg_prompt_min_fill * (float) cap)) {
                return false;
            }
            const int32_t avg_per_layer = std::max<int32_t>(1, cap / (int32_t) std::max<size_t>(1, g.layers.size()));
            const int32_t feasible_floor = std::min<int32_t>(n_expert_used, avg_per_layer);
            const int32_t per_layer_need = std::min<int32_t>(
                std::max<int32_t>((int32_t) (sg_prompt_min_fill * (float) avg_per_layer), feasible_floor),
                avg_per_layer);
            for (int32_t il : g.layers) {
                if (is_supergraph_layer(il) && !is_full_resident_layer(il) && g.lru.n_res_layer[il] < per_layer_need) {
                    return false;
                }
            }
        }
        return true;
    }
    const bool sg_fast_sync = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_FAST_SYNC");
        return v && atoi(v) != 0;
    }();
    const bool sg_fast_sync_periodic = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_FAST_SYNC_PERIODIC");
        return v && atoi(v) != 0;
    }();
    struct sg_h2d_entry { int32_t il; int32_t e; int32_t slot; };
    std::vector<sg_h2d_entry> sg_h2d_commit;

    void return_sg_spare_slots() {
        for (auto & item : sg_pend) {
            if (item.spare_slot >= 0) {
                groups[layers[item.il].ig].free_slots.push_back(item.spare_slot);
                item.spare_slot = -1;
            }
        }
    }

    void commit_sg_h2d() {
        std::vector<bool> group_touched(groups.size(), false);
        for (const auto & c : sg_h2d_commit) {
            auto & l = layers[c.il];
            ((int32_t *) l.slot_map->data)[c.e] = c.slot;
            group_touched[l.ig] = true;
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (group_touched[ig]) {
                for (int32_t jl : groups[ig].layers) {
                    sync_route_bias(jl);
                }
            }
        }
        return_sg_spare_slots();
        sg_h2d_commit.clear();
        sg_pend.clear();
        sg_stage_done.reset();
        sg_commit_pos = 0;
    }
    ggml_backend_buffer_ptr sg_ctrl_pinned;
    ggml_backend_buffer_ptr sg_stage_pinned;
    uint8_t *              sg_stage_pinned_base = nullptr;
    size_t                 sg_stage_pinned_cap  = 0;
    std::vector<std::vector<int32_t>> sg_hits;
    std::vector<uint8_t>   sg_stage_buf;
    uint8_t *              sg_stage_ptr = nullptr; // points to pinned dstages[0]->base when available, else sg_stage_buf.data()
    std::shared_ptr<std::atomic<bool>> sg_stage_done;
    std::atomic<int>       sg_stage_outstanding{0};
    std::vector<uint8_t> sg_mask;
    bool is_draft_model = false;
    bool draft_mode = false;
    bool exact_recovery_mode = false;
    bool is_supergraph_layer(int32_t il) const {
        if (il < 0 || il >= (int32_t) sg_mask.size()) { return false; }
        return sg_mask[il] != 0;
    }
    bool is_full_resident_layer(int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) { return false; }
        const group & g = groups[layers[il].ig];
        return layers[il].slot_map_dev != nullptr &&
               g.n_slots >= (int32_t) g.layers.size() * n_expert_model &&
               g.lru.n_filled >= g.n_slots;
    }
    const bool evict_env_set = getenv("LLAMA_MOE_CACHE_EVICT") != nullptr;
    const bool evict_enabled = [] { const char * v = getenv("LLAMA_MOE_CACHE_EVICT"); return !v || atoi(v) != 0; }();
    bool ram_resident_dyn = false;
    bool should_evict_layer(int32_t il) const {
        if (is_draft_model) { return false; }
        if (ram_resident_dyn && !evict_env_set) { return false; }
        return evict_enabled && !(!is_supergraph_layer(il) && has_sg_edges());
    }
    // i537 (100% lossless KFD MMU-notifier freeze fix): use POSIX_FADV_DONTNEED instead of madvise(MADV_DONTNEED)
    // so clean file page cache is reclaimed WITHOUT firing MMU notifiers that trigger amdgpu KFD 18-38s queue evictions.
    const bool evict_fadvise_only = [] {
        const char * v = getenv("LLAMA_MOE_EVICT_FADVISE_ONLY");
#ifdef __linux__
        return !v || !*v || atoi(v) != 0;
#else
        return v && *v && atoi(v) != 0;
#endif
    }();
    void evict_ranges(const llama_memory_ranges & mr) const {
#ifdef __linux__
        if (evict_fadvise_only && reader != nullptr && reader->ok && !reader->files.empty()) {
            for (const auto & range : mr) {
                if (!range.addr || range.size == 0) { continue; }
                const uintptr_t p = (uintptr_t) range.addr;
                for (const auto & rf : reader->files) {
                    const uintptr_t b = (uintptr_t) rf.addr;
                    if (rf.fd >= 0 && p >= b && p + range.size <= b + rf.size) {
                        (void) posix_fadvise(rf.fd, (off_t) (p - b), (off_t) range.size, POSIX_FADV_DONTNEED);
                        break;
                    }
                }
            }
            return;
        }
#endif
        llama_evict(mr);
    }
    static bool is_gpu_requant_pair(ggml_type dst_t, ggml_type src_t) {
        return (dst_t == GGML_TYPE_Q3_K || dst_t == GGML_TYPE_Q2_K || dst_t == GGML_TYPE_Q2_0) &&
               (src_t == GGML_TYPE_Q4_K || src_t == GGML_TYPE_Q5_K || src_t == GGML_TYPE_Q6_K ||
                src_t == GGML_TYPE_IQ4_XS || src_t == GGML_TYPE_MXFP4 ||
                ((dst_t == GGML_TYPE_Q2_K || dst_t == GGML_TYPE_Q2_0) && src_t == GGML_TYPE_Q3_K));
    }
    // Deterministic Cache-Aware Routing (near-lossless): LLAMA_MOE_CACHE_ROUTE_BIAS=alpha (e.g. 0.05..1.00)
    // Optional layer-tiered overrides: LLAMA_MOE_CACHE_RB_ZERO_LAYERS (alpha=0) and LLAMA_MOE_CACHE_RB_MID_LAYERS (LLAMA_MOE_CACHE_RB_MID_ALPHA)
    // i393 (Survivor 3A): 3-tier VRAM > RAM > SSD route bias (LLAMA_MOE_CACHE_RAM_BIAS, default 0.0)
    float         route_bias_alpha     = [] { const char * v = getenv("LLAMA_MOE_CACHE_ROUTE_BIAS"); return v && *v ? std::max(0.0f, (float) atof(v)) : 0.0f; }();
    float         route_bias_mid_alpha = [] { const char * v = getenv("LLAMA_MOE_CACHE_RB_MID_ALPHA"); return v && *v ? std::max(0.0f, (float) atof(v)) : 0.05f; }();
    float         ram_rb_alpha         = [] { const char * v = getenv("LLAMA_MOE_CACHE_RAM_BIAS"); return v && *v ? std::clamp((float) atof(v), 0.0f, 0.5f) : 0.0f; }();
    // i394 (Survivor 3B): Post-verify accepted-only Tier-2 RAM LRU commit (LLAMA_MOE_ACCEPTED_COMMIT=1, default OFF)
    bool          accepted_commit_on   = [] { const char * v = getenv("LLAMA_MOE_ACCEPTED_COMMIT"); return v && atoi(v) != 0; }();
    struct pending_ram_touch { int32_t ig; int32_t rs; };
    std::vector<pending_ram_touch> pending_ram_touches[32];
    // i395 (Survivor 4): Calibrated per-token survival weights + DSpark extract-layer exemption (LLAMA_MOE_COMMIT_WEIGHT=1, default OFF)
    bool          commit_weight_on     = [] { const char * v = getenv("LLAMA_MOE_COMMIT_WEIGHT"); return v && atoi(v) != 0; }();
    float         token_commit_w[32]   = { 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1 };
    int32_t       token_commit_n       = 0;
    // i417 + Batch #7: Default OFF because begin_decode_step() sets decode_active=true before pre-L0 enqueue,
    // trapping inflight=1 slots in ram_admit_q all step and dumping bursts into Engram L1 Wave 0.
    // Opt-in LLAMA_MOE_COOC_PREFETCH=1 uses tightened cnt>=3, budget=2, is_tail=false, and skips during L1 busy.
    bool cooc_prefetch_on = [] {
        const char * v = getenv("LLAMA_MOE_COOC_PREFETCH");
        return v != nullptr && atoi(v) != 0;
    }();
    static constexpr size_t COOC_BUCKETS = 65536;
#pragma pack(push, 1)
    struct tok_cooc_entry {
        uint16_t e[4];
        uint8_t  cnt[4];
    };
#pragma pack(pop)
    std::vector<tok_cooc_entry> cooc_table;
    int32_t cooc_n_layers = 0;
    std::vector<int32_t> step_tokens_cooc;

    void ensure_cooc_table() {
        if (!cooc_prefetch_on || draft_mode || !cooc_table.empty() || layers.empty()) { return; }
        cooc_n_layers = (int32_t) layers.size();
        tok_cooc_entry empty_e;
        for (int i = 0; i < 4; ++i) { empty_e.e[i] = 0xFFFFu; empty_e.cnt[i] = 0; }
        cooc_table.assign(COOC_BUCKETS * (size_t) cooc_n_layers, empty_e);
    }

    void cooc_update(int32_t il, int64_t n_tok, int32_t n_used, const int32_t * sel_ids) {
        if (cooc_table.empty() || il < 0 || il >= cooc_n_layers || step_tokens_cooc.empty()) { return; }
        const int64_t nt = std::min<int64_t>(n_tok, (int64_t) step_tokens_cooc.size());
        const int32_t ku = std::min<int32_t>(n_used, 4);
        for (int64_t t = 0; t < nt; ++t) {
            const uint32_t bkt = ((uint32_t) step_tokens_cooc[t]) & (COOC_BUCKETS - 1);
            tok_cooc_entry & ent = cooc_table[(size_t) bkt * (size_t) cooc_n_layers + (size_t) il];
            for (int32_t k = 0; k < ku; ++k) {
                const int32_t e = sel_ids[t * n_used + k];
                if (e < 0 || e >= 65535) { continue; }
                const uint16_t eu = (uint16_t) e;
                int hit = -1, min_i = 0;
                for (int j = 0; j < 4; ++j) {
                    if (ent.e[j] == eu) { hit = j; break; }
                    if (ent.e[j] == 0xFFFFu) { min_i = j; break; }
                    if (ent.cnt[j] < ent.cnt[min_i]) { min_i = j; }
                }
                if (hit >= 0) {
                    if (ent.cnt[hit] == 255) {
                        for (int j = 0; j < 4; ++j) { ent.cnt[j] >>= 1; }
                    }
                    ent.cnt[hit]++;
                } else {
                    ent.e[min_i]   = eu;
                    ent.cnt[min_i] = 1;
                }
            }
        }
    }

    void cooc_prefetch_pre_l0(int64_t n_tokens, const int32_t * tokens) {
        if (!cooc_prefetch_on || draft_mode || tokens == nullptr || n_tokens <= 0 || n_tokens > 32 || (n_tokens > 16 && !scan_verify_ubatch)) {
            step_tokens_cooc.clear();
            return;
        }
        ensure_cooc_table();
        step_tokens_cooc.assign(tokens, tokens + n_tokens);
        if (cooc_table.empty() || g_engram_l1_busy.load(std::memory_order_acquire) ||
            ram_admit_pending.load(std::memory_order_relaxed) >= std::min<int32_t>(ram_admit_max_q, 4)) { return; }
        int32_t queued = 0;
        constexpr int32_t BUDGET = 2;
        // i460 (Entropy-Skewed AdapRAM): Scan deep high-miss layers (L39..L15, 86.9% of real-trace SSD misses) FIRST.
        for (int32_t il = cooc_n_layers - 1; il >= 15 && queued < BUDGET; --il) {
            const layer & l = layers[il];
            if (l.ig < 0) { continue; }
            group & g = groups[l.ig];
            if (!g.ram.active()) { continue; }
            const int32_t * slots = (const int32_t *) l.slot_map->data;
            for (int64_t t = 0; t < n_tokens && queued < BUDGET; ++t) {
                const uint32_t bkt = ((uint32_t) tokens[t]) & (COOC_BUCKETS - 1);
                const tok_cooc_entry & ent = cooc_table[(size_t) bkt * (size_t) cooc_n_layers + (size_t) il];
                for (int j = 0; j < 4 && queued < BUDGET; ++j) {
                    if (ent.e[j] == 0xFFFFu || ent.cnt[j] < 3) { continue; }
                    const int32_t e = (int32_t) ent.e[j];
                    if (e >= n_expert_model) { continue; }
                    if (slots[e] < g.n_slots) { continue; }
                    if (g.ram.lookup(il, e) >= 0) { continue; }
                    ram_admit_enqueue(l.ig, il, e, /*is_tail=*/false);
                    queued++;
                }
            }
        }
    }

    // i409.5/i411.5/i412.5 (Phase 2 B1/B2/B3): Per-token structural risk mask + CARE tau_mass + step skip counts
    uint8_t       token_risk_mask[32]  = {};
    int32_t       token_risk_n         = 0;
    float         token_tau_mass_base  = 0.85f;
    int32_t       step_tok_skips[32]   = {};
    std::vector<uint8_t> dspark_extract_mask;
    std::vector<uint8_t> rb_zero_mask;
    std::vector<uint8_t> rb_mid_mask;
    float base_layer_rb_alpha(int32_t il) const {
        if (il >= 0 && il < (int32_t) rb_zero_mask.size() && rb_zero_mask[il] != 0) {
            return 0.0f;
        }
        if (il >= 0 && il < (int32_t) rb_mid_mask.size() && rb_mid_mask[il] != 0) {
            return route_bias_mid_alpha;
        }
        return route_bias_alpha;
    }
    float layer_rb_alpha(int32_t il) const {
        const float base = base_layer_rb_alpha(il);
        if (base <= 0.0f || exact_recovery_mode) {
            return 0.0f;
        }
        if (phase_routing_enable) {
            if (route_profile == 1) {
                return base * phase_think_rb_scale;
            }
            if (route_profile == 2) {
                return base * phase_ans_rb_scale;
            }
            return base * phase_ans_rb_scale;
        }
        return base;
    }
    void demote_all_dyn_sg() {
        if (!dyn_sg_enable) {
            return;
        }
        for (size_t il = 0; il < dyn_sg_active.size(); ++il) {
            if (dyn_sg_active[il] != 0) {
                dyn_sg_active[il] = 0;
                dyn_sg_demotions++;
            }
            dyn_sg_high_streak[il] = 0;
        }
    }
    bool has_any_route_bias() const {
        if (route_bias_alpha > 0.0f) { return true; }
        if (route_bias_mid_alpha > 0.0f) {
            for (uint8_t m : rb_mid_mask) {
                if (m != 0) { return true; }
            }
        }
        return false;
    }
    // Opt-in-by-default non-blocking io_uring populate_ram_slots (LLAMA_MOE_ASYNC_POPULATE=1, 0 disables)
    const bool    async_populate = [] { const char * v = getenv("LLAMA_MOE_ASYNC_POPULATE"); return v == nullptr || *v == '\0' || atoi(v) != 0; }();
    // Router-Weight-Aware Dynamic Expert Skip + Surviving-Weight Renormalization: LLAMA_MOE_CACHE_SKIP_WT=tau (e.g. 0.25..0.55)
    // Drops a CPU-miss expert if for every token selecting it, w < tau * w_max (never drops rank 0 or VRAM hits), and renormalizes surviving weights.
    const float   skip_wt_ratio    = [] { const char * v = getenv("LLAMA_MOE_CACHE_SKIP_WT"); return v && *v ? std::max(0.0f, (float) atof(v)) : 0.0f; }();
    std::vector<float> weights_buf;
    std::vector<float> max_rel_w;
    const bool    lookahead_dry  = [] { const char * v = getenv("LLAMA_MOE_CACHE_LOOKAHEAD_DRY"); return v != nullptr && atoi(v) != 0; }();
    std::vector<int32_t> pred_ids_buf;
    std::vector<std::vector<int64_t>> la_pred_tok;   // [layer][expert] tok_gen when predicted by layer il - 1
    std::vector<std::vector<int64_t>> la_pushed_tok; // [layer][expert] tok_gen when prefetched by layer il - 1
    size_t la_cold_total = 0, la_cold_hit = 0, la_pred_cold = 0, la_pushed_bytes = 0, la_dup_skipped = 0, la_ram_hits = 0;
    double io_prefetch_arm_s[2] = {0, 0};            // worker prefetch time by arm of the pushing token, under io_mutex
    size_t io_n_prefetch_arm[2] = {0, 0};
    double io_prefetch_lat_arm_s[2] = {0, 0}, io_stage_lat_arm_s[2] = {0, 0}; // push-to-done, by arm, under io_mutex
    size_t io_n_stage_arm[2] = {0, 0};
    double defer_spin_s = 0; // main thread waiting for a staging half to drain
    size_t pf_skipped_bytes[2] = {0, 0}, pf_pushed_bytes[2] = {0, 0}; // CPU-miss ranges skipped / pushed, by arm
    bool defer_sel = false;            // deferral is active for the current token
    // LLAMA_MOE_CACHE_TOKLOG=path: one CSV line per generated token (including tokens #1 and #2)
    FILE * toklog = [] { const char * v = getenv("LLAMA_MOE_CACHE_TOKLOG"); FILE * f = v && *v ? fopen(v, "w") : nullptr;
        if (f) { fprintf(f, "req,pos,arm,period_ms,sync_ms,prefetch_ms,upload_ms,evict_ms,between_ms,rest_ms,faults,fills,cpu_misses,io_qmax,max_between_ms,max_between_layer,kernel_ms\n"); }
        return f; }();
    size_t  tok_fills_n = 0, tok_cpu_n = 0;             // misses of the current token (before deferral)
    // i23.1: LLAMA_MOE_CACHE_STALL_LOG=1 - a one-token layer gap over 250 ms logs memory state (at token begin and now),
    // kernel ms over the gap and the I/O worker's job in flight
    const bool stall_log = [] { const char * v = getenv("LLAMA_MOE_CACHE_STALL_LOG"); return v != nullptr && atoi(v) != 0; }();
    double stall_avail0 = 0, stall_cache0 = 0, stall_ws0 = 0, stall_kern_exit = 0;
    std::atomic<int>     wk_kind{0};   // 0 idle, 1 prefetch, 2 evict, 3 stage, 4 cached read
    std::atomic<size_t>  wk_bytes{0};
    std::atomic<int64_t> wk_t0{0};     // steady_clock ns at job start
    size_t n_stalls = 0;
    double  tok_max_between = 0;                        // largest single-layer gap of the current token, s
    int32_t tok_max_between_il = -1;
    size_t  io_qmax = 0;                                // longest I/O queue since the last token, under io_mutex
    size_t  n_slow_logged = 0;
    double  tok_last_kern = -1; // i18: process kernel CPU time (ms) at the last token boundary
    static bool ab_arm_of(size_t b) { return b % 4 == 0 || b % 4 == 3; } // blocks on, off, off, on, ...

    // a new ubatch starts: A/B accounting and the CSV line of the token that just ended, then the arm of this one
    void on_new_ubatch(int64_t n_tok, std::chrono::steady_clock::time_point t) {
        on_new_ubatch_inner(n_tok, t);
        skip_on = skip_rank >= 0 && ((ab_block > 0 && (ab_what & 32)) ? (n_tok <= 16 && defer_on) : true);
    }

    void on_new_ubatch_inner(int64_t n_tok, std::chrono::steady_clock::time_point t) {
        const bool measure = timing && (ab_block > 0 || toklog != nullptr);
        if (measure) {
            if (n_tok == 1 && ab_prev_gen) {
                const double per    = std::chrono::duration<double>(t - ab_prev_start).count();
                const double phases = (tm_small.scan + tm_small.sync + tm_small.plan + tm_small.prefetch + tm_small.upload + tm_small.evict + tm_small.between)
                                    - (ab_snap.scan + ab_snap.sync + ab_snap.plan + ab_snap.prefetch + ab_snap.upload + ab_snap.evict + ab_snap.between);
                size_t qmax;
                {
                    std::lock_guard<std::mutex> lock(io_mutex);
                    qmax = io_qmax;
                }
                const size_t faults = tm_small.faults - ab_snap.faults;
                if (toklog) {
                    const double kern = llama_process_kernel_ms();
                    fprintf(toklog, "%lld,%lld,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%zu,%zu,%zu,%zu,%.3f,%d,%.3f\n",
                        (long long) ab_prev_req, (long long) ab_prev_pos, ab_prev_arm ? 1 : 0, per*1000.0,
                        (tm_small.sync - ab_snap.sync)*1000.0, (tm_small.prefetch - ab_snap.prefetch)*1000.0,
                        (tm_small.upload - ab_snap.upload)*1000.0, (tm_small.evict - ab_snap.evict)*1000.0,
                        (tm_small.between - ab_snap.between)*1000.0, (per - phases)*1000.0, faults, tok_fills_n, tok_cpu_n, qmax,
                        tok_max_between*1000.0, tok_max_between_il, tok_last_kern >= 0 ? kern - tok_last_kern : 0.0);
                    tok_last_kern = kern;
                }
                if (ab_block > 0 && ab_prev_valid) {
                    arm_stats & a = arms[ab_prev_arm ? 1 : 0];
                    a.periods.push_back(per);
                    a.upload   += tm_small.upload   - ab_snap.upload;
                    a.prefetch += tm_small.prefetch - ab_snap.prefetch;
                    a.between  += tm_small.between  - ab_snap.between;
                    a.sum      += phases;
                    a.faults   += faults;
                    tok_periods.push_back({ ab_prev_req, (ab_prev_pos - 1)/ab_block, ab_prev_arm, per });
                    if (per > 0.150 && n_slow_logged < 200) {
                        n_slow_logged++;
                        LLAMA_LOG_INFO("llama_moe_cache: slow token (request %lld, #%lld, %s): %.1f ms = sync %.1f, prefetch %.1f, upload %.1f, "
                            "evict %.1f, between %.1f (max %.1f at layer %d), rest %.1f; faults %zu, fills %zu, CPU misses %zu, io queue max %zu\n",
                            (long long) ab_prev_req, (long long) ab_prev_pos, ab_prev_arm ? "on" : "off", per*1000.0,
                            (tm_small.sync - ab_snap.sync)*1000.0, (tm_small.prefetch - ab_snap.prefetch)*1000.0,
                            (tm_small.upload - ab_snap.upload)*1000.0, (tm_small.evict - ab_snap.evict)*1000.0,
                            (tm_small.between - ab_snap.between)*1000.0, tok_max_between*1000.0, tok_max_between_il,
                            (per - phases)*1000.0, faults, tok_fills_n, tok_cpu_n, qmax);
                    }
                }
            }
            ab_snap       = tm_small;
            ab_prev_start = t;
        }
        tok_fills_n = tok_cpu_n = 0;
        ubatch_exact_fills = 0;
        ubatch_la_vram     = 0;
        tok_max_between = 0;
        tok_max_between_il = -1;
        if (stall_log && n_tok == 1) {
            llama_mem_state(stall_avail0, stall_cache0, stall_ws0);
            if (ws_floor_mib > 0) {
                ws_avail_sum[req_arm_floor] += stall_avail0;
                ws_avail_n[req_arm_floor]++;
            }
        }
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            io_qmax = io_jobs.size();
        }
        if (lg_prev) {
            const double d = std::chrono::duration<double>(t - lg_prev_start).count();
            lg_sum[lg_prev_arm] += d;
            lg_n[lg_prev_arm]++;
            lg_recs.push_back({ req_n, { lg_prev_arm, d } });
            lg_prev = false;
        }
        if (n_tok > 8 && gen_run > 0) {
            req_n++; // generation ended: the next prompt is a new request
            tok_gen += pf_cold_n + 1; // i18.2: the prompt's reads churn RAM, so no stamp counts as recent across requests
            gen_run = 0;
        }
        // i25.3: the floor is refreshed at every request start, also when the whole prompt is <= 8 tokens
        if (ws_floor_mib > 0 && ws_floor_req != req_n) {
            ws_floor_req = req_n;
            const bool fab = ab_block > 0 && (ab_what & 2048);
            const bool farm = fab ? ab_arm_of((size_t) req_n) != (bool) ab_flip : true;
            req_arm_floor = farm ? 1 : 0;
            const auto t0 = std::chrono::steady_clock::now();
            bool ok;
            if (farm) {
                double av, ca, ws;
                llama_mem_state(av, ca, ws);
                const double cap_gib = ws + av - ws_floor_mib/1024.0;
                ok = cap_gib > 4.0 && llama_ws_hard_max((size_t) (cap_gib*1073741824.0));
                if (timing) {
                    double pws, pb;
                    llama_mem_private(pws, pb);
                    LLAMA_LOG_INFO("llama_moe_cache: request %lld mem: working set %.2f GiB (private %.2f, mapped %.2f), "
                        "private bytes %.2f GiB, avail %.2f GiB, sys cache %.2f GiB -> cap %.2f GiB\n",
                        (long long) req_n, ws, pws, ws - pws, pb, av, ca, cap_gib);
                }
            } else {
                ok = llama_ws_hard_max(0);
            }
            (ok ? ws_cap_set : ws_cap_fail)++;
            ws_cap_ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()*1000.0;
        }
        if (n_tok <= 16 || (n_tok <= 32 && scan_verify_ubatch)) {
            tok_gen++;
            gen_run++;
            if (ab_block > 0) {
                // blocks from the start of the request, order on-off-off-on, flipped on odd requests
                defer_on = ab_arm_of((size_t) ((gen_run - 1)/ab_block)) != (bool) ((req_n + ab_flip) & 1);
            } else {
                defer_on = defer_env;
            }
            defer_sel = (ab_block > 0 && (ab_what & 1)) ? defer_on : defer_env;
            worker_prio.store(defer_on && ab_block > 0 && (ab_what & 2), std::memory_order_relaxed);
            worker_prio2.store(defer_on && ab_block > 0 && (ab_what & 8), std::memory_order_relaxed);
            {
                const bool a = (ab_block > 0 && (ab_what & 32768)) ? defer_on : aux_env;
                if (a != aux_on.load(std::memory_order_relaxed)) {
                    aux_on.store(a, std::memory_order_relaxed);
                    io_cv.notify_all();
                }
            }
            pf_cold_on = pf_cold_n > 0 && ((ab_block > 0 && (ab_what & 4)) ? defer_on : true);
            early_on   = (ab_block > 0 && (ab_what & 16384)) ? defer_on : early_env;
            pf_ws_on   = (ab_block > 0 && (ab_what & 16)) ? defer_on : pf_ws_env;
            pf_read_on = pf_read_k > 0 && ((ab_block > 0 && (ab_what & 64)) ? defer_on : true);
            if (mmid_set_steal && ab_block > 0 && (ab_what & 128)) {
                mmid_set_steal(defer_on ? 1 : 0);
            }
            if (ab_block > 0 && (ab_what & 256) && shexp_pred >= 0) {
                (shexp_pred == (int) defer_on ? shexp_pred_ok : shexp_pred_bad)++;
                shexp_pred = -1;
            }
            ab_prev_valid = n_tok == 1 && gen_run > 2; // the A/B statistic skips the first two tokens of each request
            ab_prev_arm   = defer_on;
            ab_prev_tok   = tok_gen;
            ab_prev_req   = req_n;
            ab_prev_pos   = gen_run;
            ab_prev_gen   = n_tok == 1;
        } else {
            const bool ab = ab_block > 0 && (ab_what & 1024);
            const bool arm = ab ? ab_arm_of((size_t) req_n) != (bool) ab_flip : prompt_async_env;
            prompt_async_on = arm;
            lg_prev = true; lg_prev_arm = arm ? 1 : 0; lg_prev_start = t;
            ab_prev_valid = false;
            ab_prev_gen   = false;
            defer_sel     = false;
            early_on      = false;
            pf_cold_on    = false;
            worker_prio.store(false, std::memory_order_relaxed);
            if (mmid_set_steal && ab_block > 0 && (ab_what & 128)) {
                mmid_set_steal(0);
            }
        }
    }

    void init_defer() {
        pend.resize(layers.size());
        const size_t ne = n_expert_model > 0 ? (size_t) n_expert_model : 1024;
        last_cpu_tok.assign(layers.size(), std::vector<int64_t>(ne, -1));
        if (lookahead_k > 0) {
            la_pred_tok.assign(layers.size(), std::vector<int64_t>(ne, -1));
            la_pushed_tok.assign(layers.size(), std::vector<int64_t>(ne, -1));
        }
        if (is_draft_model || (!defer_env && ab_block == 0)) {
            return;
        }
        size_t cap = (size_t) 64 << 20;
        if (const char * v = getenv("LLAMA_MOE_CACHE_DEFER_MIB"); v != nullptr && *v != '\0') {
            cap = (size_t) std::max(8LL, atoll(v)) << 20;
        }
        dstages.resize(devices.size());
        for (size_t id = 0; id < devices.size(); ++id) {
            if (!devices[id].buf) {
                continue;
            }
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[id].backend));
            if (hbt == nullptr) {
                continue;
            }
            auto ds = std::make_unique<defer_stage>();
            ds->buf.reset(ggml_backend_buft_alloc_buffer(hbt, 2*cap + 4096));
            if (!ds->buf) {
                continue;
            }
            ds->base = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(ds->buf.get()), 4096);
            ds->cap  = cap;
            ds->outstanding[0] = 0;
            ds->outstanding[1] = 0;
            dstages[id] = std::move(ds);
        }
        LLAMA_LOG_INFO("llama_moe_cache: deferred uploads through 2 x %zu MiB pinned staging per GPU (%s)\n", cap >> 20,
            ab_block > 0 ? "A/B blocks" : "on");
    }

    void worker_push(bool evict, llama_memory_ranges && mr) {
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            if (io_threads.empty()) {
                for (int i = 0; i < std::max(io_n_threads, pf_read_k); ++i) {
                    io_threads.emplace_back([this] { worker_loop(0); });
                }
                if (aux_env || (ab_block > 0 && (ab_what & 32768))) {
                    io_threads.emplace_back([this] { worker_loop(2); });
                }
            }
            io_jobs.push_back({ evict, std::move(mr), std::chrono::steady_clock::now(), {}, nullptr, nullptr,
                ab_prev_gen ? (defer_on ? 1 : 0) : -1, {} });
            io_qmax = std::max(io_qmax, io_jobs.size());
        }
        io_cv.notify_all();
    }

    void worker_push_cached(llama_memory_ranges && mr) {
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            if (io_threads.empty()) {
                for (int i = 0; i < std::max(io_n_threads, pf_read_k); ++i) {
                    io_threads.emplace_back([this] { worker_loop(0); });
                }
                if (aux_env || (ab_block > 0 && (ab_what & 32768))) {
                    io_threads.emplace_back([this] { worker_loop(2); });
                }
            }
            io_job j { false, std::move(mr), std::chrono::steady_clock::now(), {}, nullptr, nullptr, ab_prev_gen ? (defer_on ? 1 : 0) : -1, {} };
            j.cached = true;
            io_jobs.push_back(std::move(j));
            io_qmax = std::max(io_qmax, io_jobs.size());
        }
        io_cv.notify_all();
    }

    void worker_push_stage(std::vector<std::pair<uint8_t *, llama_memory_range>> && stage, std::shared_ptr<std::atomic<bool>> done,
            std::atomic<int> * outstanding, std::vector<io_job::h2d_copy> && h2d = {}) {
        outstanding->fetch_add(1);
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            if (io_threads.empty()) {
                for (int i = 0; i < std::max(io_n_threads, pf_read_k); ++i) {
                    io_threads.emplace_back([this] { worker_loop(0); });
                }
                if (aux_env || (ab_block > 0 && (ab_what & 32768))) {
                    io_threads.emplace_back([this] { worker_loop(2); });
                }
            }
            io_jobs.push_back({ false, {}, std::chrono::steady_clock::now(), std::move(stage), std::move(done), outstanding,
                ab_prev_gen ? (defer_on ? 1 : 0) : -1, false, std::move(h2d) });
            io_qmax = std::max(io_qmax, io_jobs.size());
        }
        io_cv.notify_all();
    }

    void worker_loop(int role) {
        pin_thread_to_numa_node(nvme_node);
        // role 0: any job (only prefetch jobs while aux_on and not stopping); role 2: staging copies and evicts while aux_on
        auto is_aux_job = [](const io_job & j) { return j.evict || !j.stage.empty(); };
        auto find = [&]() {
            const bool aux = aux_on.load(std::memory_order_relaxed) && !io_stop;
            if (role == 2) {
                if (!aux) {
                    return io_jobs.end();
                }
                for (auto j = io_jobs.begin(); j != io_jobs.end(); ++j) { if (is_aux_job(*j)) { return j; } }
                return io_jobs.end();
            }
            if (aux) {
                for (auto j = io_jobs.begin(); j != io_jobs.end(); ++j) { if (!is_aux_job(*j)) { return j; } }
                return io_jobs.end();
            }
            return io_jobs.begin();
        };
        for (;;) {
            io_job job;
            {
                std::unique_lock<std::mutex> lock(io_mutex);
                io_cv.wait(lock, [&] { return (io_stop && (role == 2 || io_jobs.empty())) || find() != io_jobs.end(); });
                if (io_stop && (role == 2 || io_jobs.empty())) {
                    return; // stop requested (the main worker drains the queue)
                }
                auto pick = find();
                if (role == 0 && !(aux_on.load(std::memory_order_relaxed) && !io_stop) && worker_prio2.load(std::memory_order_relaxed)) {
                    auto first_stage = io_jobs.end();
                    bool found = false;
                    for (auto j = io_jobs.begin(); j != io_jobs.end(); ++j) {
                        if (!j->evict && j->stage.empty()) {
                            pick = j;
                            found = true;
                            break;
                        }
                        if (!j->stage.empty() && first_stage == io_jobs.end()) {
                            first_stage = j;
                        }
                    }
                    if (!found && first_stage != io_jobs.end()) {
                        pick = first_stage;
                    }
                } else if (worker_prio.load(std::memory_order_relaxed)) {
                    for (auto j = io_jobs.begin(); j != io_jobs.end(); ++j) {
                        if (!j->evict) {
                            pick = j;
                            break;
                        }
                    }
                }
                job = std::move(*pick);
                io_jobs.erase(pick);
                if (!job.evict && job.stage.empty() && job.arm >= 0) {
                    pick_lat_s[job.arm] += std::chrono::duration<double>(std::chrono::steady_clock::now() - job.pushed).count();
                    pick_n[job.arm]++;
                }
            }
            auto wk_set = [&](int kind, size_t bytes) {
                if (stall_log) {
                    wk_bytes.store(bytes, std::memory_order_relaxed);
                    wk_t0.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
                    wk_kind.store(kind, std::memory_order_release);
                }
            };
            auto mr_bytes = [](const llama_memory_ranges & mr) { size_t b = 0; for (const auto & r : mr) { b += r.size; } return b; };
            if (!job.stage.empty()) {
                if (stall_log) {
                    size_t b = 0;
                    for (const auto & c : job.stage) { b += c.second.size; }
                    wk_set(3, b);
                }
                const auto t0 = std::chrono::steady_clock::now();
                const bool use_dio = (reader != nullptr && reader->ok);
                if (use_dio && job.stage.size() > 1u) {
                    // i264: Coalesced io_uring O_DIRECT batch read into pinned staging buffer (replaces bounce pread loop)
                    std::vector<moe_cache_reader::host_req> reqs;
                    reqs.reserve(job.stage.size());
                    for (const auto & c : job.stage) {
                        reqs.push_back({ (const uint8_t *) c.second.addr, c.second.size, c.first });
                    }
                    reader->read_batch_to_host(reqs, /*ring_sel=*/1);
                } else {
                    auto copy_one = [&](const std::pair<uint8_t *, llama_memory_range> & c) {
                        if (use_dio && reader->read_to_host((const uint8_t *) c.second.addr, c.second.size, c.first)) {
                            return;
                        }
                        memcpy(c.first, c.second.addr, c.second.size);
                    };
                    if (job.stage.size() > (use_dio ? 8u : 24u)) {
                        if (!use_dio) {
                            llama_memory_ranges mr;
                            mr.reserve(job.stage.size());
                            for (const auto & c : job.stage) { mr.push_back(c.second); }
                            llama_prefetch(std::move(mr));
                        }
                        const size_t n_thr = std::min<size_t>(4, job.stage.size());
                        std::vector<std::thread> pool;
                        pool.reserve(n_thr - 1);
                        for (size_t t = 1; t < n_thr; ++t) {
                            pool.emplace_back([&, t]() {
                                for (size_t i = t; i < job.stage.size(); i += n_thr) {
                                    copy_one(job.stage[i]);
                                }
                            });
                        }
                        for (size_t i = 0; i < job.stage.size(); i += n_thr) {
                            copy_one(job.stage[i]);
                        }
                        for (auto & th : pool) { th.join(); }
                    } else {
                        for (const auto & c : job.stage) {
                            copy_one(c);
                        }
                    }
                }
                std::vector<decltype(job.h2d[0].requant_fn)> batch_sync_fns;
                auto note_sync_fn = [&](auto fn) {
                    if (fn && std::find(batch_sync_fns.begin(), batch_sync_fns.end(), fn) == batch_sync_fns.end()) {
                        batch_sync_fns.push_back(fn);
                    }
                };
                for (const auto & h : job.h2d) {
                    if (h.src_type >= 0 && h.src_type != (int) h.tensor->type) {
                        if (h.requant_fn && h.requant_fn(nullptr, h.tensor, h.src, h.offset, h.src_type, h.size, h.nelem)) {
                            note_sync_fn(h.requant_fn);
                            continue;
                        }
                        continue; // never write mismatched src_sz into dst_sz bank
                    }
                    if (h.requant_fn && h.requant_fn(nullptr, h.tensor, h.src, h.offset, (int) h.tensor->type, h.size, 0)) {
                        note_sync_fn(h.requant_fn);
                        continue;
                    }
                    ggml_backend_tensor_set(h.tensor, h.src, h.offset, h.size);
                }
                for (auto fn : batch_sync_fns) {
                    fn(nullptr, nullptr, nullptr, 0, 0, 0, 0);
                }
                job.done->store(true, std::memory_order_release);
                job.outstanding->fetch_sub(1, std::memory_order_release);
                const auto t1_st = std::chrono::steady_clock::now();
                const double st_ms = std::chrono::duration<double>(t1_st - t0).count() * 1000.0;
                if (st_ms > 500.0) {
                    LLAMA_LOG_WARN("moe_cache: worker stage STALL %.1f ms (n_stage=%zu, n_h2d=%zu, role=%d)\n",
                        st_ms, job.stage.size(), job.h2d.size(), role);
                }
                wk_set(0, 0);
                std::lock_guard<std::mutex> lock(io_mutex);
                io_stage_s += st_ms / 1000.0;
                io_n_stage++;
                if (job.arm >= 0) {
                    io_stage_lat_arm_s[job.arm] += std::chrono::duration<double>(std::chrono::steady_clock::now() - job.pushed).count();
                    io_n_stage_arm[job.arm]++;
                }
                continue;
            }
            const size_t job_bytes = mr_bytes(job.mr);
            wk_set(job.evict ? 2 : job.cached ? 4 : 1, stall_log ? job_bytes : 0);
            const auto t0 = std::chrono::steady_clock::now();
            size_t cold_read = 0;
            if (job.evict) {
                evict_ranges(job.mr);
            } else if (job.cached) {
                static thread_local std::vector<uint8_t> res;
                llama_ranges_resident(job.mr, res);
                size_t k = 0;
                for (size_t i = 0; i < job.mr.size(); ++i) {
                    if (!res[i]) {
                        job.mr[k++] = job.mr[i];
                    }
                }
                job.mr.resize(k);
                cold_read = llama_read_cached(job.mr);
            } else {
                llama_prefetch(std::move(job.mr));
            }
            const auto t1 = std::chrono::steady_clock::now();
            const double job_ms = std::chrono::duration<double>(t1 - t0).count() * 1000.0;
            if (job_ms > 500.0) {
                LLAMA_LOG_WARN("moe_cache: worker job STALL %.1f ms (kind=%s, bytes=%.1f MiB, role=%d)\n",
                    job_ms, job.evict ? "evict" : (job.cached ? "cached-read" : "prefetch"),
                    job_bytes / 1048576.0, role);
            }
            wk_set(0, 0);
            std::lock_guard<std::mutex> lock(io_mutex);
            (job.evict ? io_evict_s : io_prefetch_s) += std::chrono::duration<double>(t1 - t0).count();
            (job.evict ? io_n_evict : io_n_prefetch)++;
            if (!job.evict && job.arm >= 0) {
                (std::chrono::duration<double>(t1 - t0).count() < 0.0002 ? io_fast_jobs : io_cold_jobs)[job.arm]++;
                io_cold_read_bytes[job.arm] += cold_read;
                io_prefetch_arm_s[job.arm] += std::chrono::duration<double>(t1 - t0).count();
                io_prefetch_lat_arm_s[job.arm] += std::chrono::duration<double>(t1 - job.pushed).count();
                io_n_prefetch_arm[job.arm]++;
                {
                    const double x = job_bytes/1048576.0, y = std::chrono::duration<double>(t1 - t0).count()*1000.0;
                    fit_n[job.arm] += 1; fit_x[job.arm] += x; fit_y[job.arm] += y; fit_xx[job.arm] += x*x; fit_xy[job.arm] += x*y;
                }
            }
            if (!job.evict) {
                io_prefetch_lat_s += std::chrono::duration<double>(t1 - job.pushed).count();
            }
        }
    }

    void worker_stop() {
        {
            std::lock_guard<std::mutex> lock(io_mutex);
            io_stop = true;
        }
        io_cv.notify_all();
        for (auto & t : io_threads) {
            t.join();
        }
        io_threads.clear();
    }

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part
    std::unordered_map<const ggml_tensor *, int32_t> layer_of_cpu_map;

    std::vector<int32_t> ids;
    ggml_backend_buffer_ptr d2h_pin_buf; // persistent pinned host buffer for fast D2H readback of ids/pred/weights
    uint8_t * d2h_pin_ptr = nullptr;
    size_t    d2h_pin_cap = 0;
    ggml_backend_buffer_ptr h2d_meta_pin_buf; // 1 MiB pinned host ring for per-layer metadata H2D (slot_map, route_bias, renorm)
    uint8_t * h2d_meta_pin_ptr = nullptr;
    size_t    h2d_meta_pin_cap = 0;
    size_t    h2d_meta_pin_off = 0;
    bool      h2d_meta_pin_tried = false;

    void set_meta_async(ggml_backend_t b, ggml_tensor * dst, const void * src, size_t nbytes) {
        if (nbytes == 0 || dst == nullptr || src == nullptr) {
            return;
        }
        static const bool pinned_meta_on = [] {
            const char * v = getenv("LLAMA_MOE_PINNED_META");
            return v != nullptr && atoi(v) != 0; // i390 (Patch 02): opt-in (default OFF; A/B p01+p02 regressed vs control)
        }();
        if (pinned_meta_on && nbytes <= 65536) {
            if (!h2d_meta_pin_tried) {
                h2d_meta_pin_tried = true;
                ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(b));
                if (hbt != nullptr) {
                    constexpr size_t cap = 1ULL << 20;
                    h2d_meta_pin_buf.reset(ggml_backend_buft_alloc_buffer(hbt, cap));
                    h2d_meta_pin_ptr = h2d_meta_pin_buf ? (uint8_t *) ggml_backend_buffer_get_base(h2d_meta_pin_buf.get()) : nullptr;
                    h2d_meta_pin_cap = h2d_meta_pin_ptr ? cap : 0;
                    h2d_meta_pin_off = 0;
                }
            }
            if (h2d_meta_pin_ptr != nullptr) {
                const size_t pad = GGML_PAD(nbytes, 64);
                if (h2d_meta_pin_off + pad > h2d_meta_pin_cap) {
                    ggml_backend_synchronize(b);
                    h2d_meta_pin_off = 0;
                }
                uint8_t * p = h2d_meta_pin_ptr + h2d_meta_pin_off;
                h2d_meta_pin_off += pad;
                memcpy(p, src, nbytes);
                ggml_backend_tensor_set_async(b, dst, p, 0, nbytes);
                return;
            }
        }
        ggml_backend_tensor_set_async(b, dst, src, 0, nbytes);
    }
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    std::unique_ptr<moe_cache_reader> reader;
    std::vector<moe_cache_reader::range> uploads;

    // i466 (ESPA/LUMI Alternating A/B Prefill Waves, 100% lossless)
    struct ab_wave_entry {
        const uint8_t * src = nullptr;
        size_t          size = 0;
        size_t          buf_off = 0;
        bool            ok = false;
    };
    // i552: 2x Double-Buffered ping-pong ab_wave (overlaps NVMe read of chunk k+1 with async H2D DMA of chunk k)
    struct prefill_ab_wave {
        std::mutex              mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::thread             worker;
        bool                    started = false;
        bool                    stop    = false;
        bool                    busy    = false;
        uint64_t                gen     = 0;
        int                     prod    = 0;
        int                     cons    = 0;
        bool                    dma_pending[2] = { false, false };
        ggml_backend_t          dma_backend[2] = { nullptr, nullptr };
        moe_cache_reader *      rd      = nullptr;
        std::vector<uint8_t>    buf[2];
        std::vector<ab_wave_entry> entries[2];
        size_t                  hit_bytes = 0;
        size_t                  hit_chunks = 0;

        void start_if_needed(moe_cache_reader * reader_ptr) {
            if (started) { return; }
            rd = reader_ptr;
            started = true;
            worker = std::thread([this]() {
                uint64_t seen = 0;
                for (;;) {
                    int slot = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != seen; });
                        if (stop) { return; }
                        seen = gen;
                        slot = prod;
                    }
                    for (auto & e : entries[slot]) {
                        if (stop) { break; }
                        e.ok = (rd != nullptr) && rd->read_to_host(e.src, e.size, buf[slot].data() + e.buf_off);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        busy = false;
                    }
                    cv_done.notify_all();
                }
            });
        }

        void wait() {
            if (!started) { return; }
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return !busy; });
        }

        void drain_dma(int slot) {
            if (dma_pending[slot] && dma_backend[slot] != nullptr) {
                ggml_backend_synchronize(dma_backend[slot]);
                dma_pending[slot] = false;
                dma_backend[slot] = nullptr;
            }
        }

        void shutdown() {
            if (!started) { return; }
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
                ++gen;
            }
            cv_work.notify_all();
            if (worker.joinable()) { worker.join(); }
            started = false;
            for (int k = 0; k < 2; ++k) {
                dma_pending[k] = false;
                dma_backend[k] = nullptr;
                entries[k].clear();
                buf[k].clear();
                buf[k].shrink_to_fit();
            }
        }
    };
    prefill_ab_wave ab_wave;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // use counts of each (layer, expert) in generation-sized ubatches; LLAMA_MOE_CACHE_PROFILE_OUT accumulates them into a
    // file at exit, LLAMA_MOE_CACHE_PROFILE_IN prefills the cache (and warms RAM) from such a file at load
    int32_t n_expert_model = 0;
    std::vector<uint32_t> prof;

    // direct uploads: misses are read from the model files without buffering into pinned staging memory and uploaded from
    // there, instead of faulting the mmap pages in (and through the page cache); opt-in with LLAMA_MOE_CACHE_DIRECT=1
    struct staging {
        ggml_backend_buffer_ptr buf;
        uint8_t * base = nullptr; // 4096-aligned
        size_t    cap  = 0;
    };
    bool direct = false;
    std::vector<staging> stagings; // per device
    std::vector<llama_direct_op> dops;
    struct dst_of { ggml_tensor * bank; size_t off; size_t size; };
    std::vector<dst_of> ddsts;

    // reads the fills of layer l from disk into the device's staging and uploads them to the banks of g
    // async: the next copy() on this backend synchronizes before the staging is reused; returns false if direct reads fail
    bool upload_direct(group & g, const layer & l, ggml_backend_t backend, bool async, size_t & bytes) {
        staging & st = stagings[g.id];
        size_t used = 0;
        dops.clear();
        ddsts.clear();
        auto flush = [&]() -> bool {
            if (dops.empty()) {
                return true;
            }
            if (!llama_direct_read(dops)) {
                return false;
            }
            for (size_t k = 0; k < dops.size(); ++k) {
                if (async) {
                    ggml_backend_tensor_set_async(backend, ddsts[k].bank, dops[k].data, ddsts[k].off, ddsts[k].size);
                } else {
                    ggml_backend_tensor_set(ddsts[k].bank, dops[k].data, ddsts[k].off, ddsts[k].size);
                }
                bytes += ddsts[k].size;
            }
            if (async) {
                ggml_backend_synchronize(backend); // the staging is reused by the next batch
            }
            dops.clear();
            ddsts.clear();
            used = 0;
            return true;
        };
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w  = l.experts[ip];
            const size_t        sz = llama_moe_expert_bytes(w);
            const size_t        dst_sz = g.banks[ip]->nb[2];
            const size_t span = GGML_PAD(llama_direct_span(sz), 4096);
            if (span > st.cap) {
                return false;
            }
            for (const auto & f : fills) {
                if (used + span > st.cap && !flush()) {
                    return false;
                }
                dops.push_back({ (const uint8_t *) w->data + (size_t) f.expert*w->nb[2], sz, st.base + used });
                ddsts.push_back({ g.banks[ip], (size_t) f.slot*dst_sz, sz });
                used += span;
            }
        }
        // the last batch stays in flight when async: the next copy() synchronizes this backend before reusing the staging
        if (dops.empty()) {
            return true;
        }
        if (!llama_direct_read(dops)) {
            return false;
        }
        for (size_t k = 0; k < dops.size(); ++k) {
            if (async) {
                ggml_backend_tensor_set_async(backend, ddsts[k].bank, dops[k].data, ddsts[k].off, ddsts[k].size);
            } else {
                ggml_backend_tensor_set(ddsts[k].bank, dops[k].data, ddsts[k].off, ddsts[k].size);
            }
            bytes += ddsts[k].size;
        }
        return true;
    }

    void init_direct() {
        if (is_draft_model) {
            return;
        }
        // opt-in: i10 measured it slower (session -22%), unbuffered reads skip experts the page cache already holds
        const char * env = getenv("LLAMA_MOE_CACHE_DIRECT");
        if (env == nullptr || strcmp(env, "1") != 0) {
            return;
        }
        const ggml_tensor * probe = nullptr;
        for (const group & g : groups) {
            if (g.n_slots > 0) {
                probe = layers[g.layers[0]].experts[0];
                break;
            }
        }
        if (probe == nullptr || !llama_direct_available(probe->data)) {
            return;
        }
        size_t cap = (size_t) 64 << 20;
        if (const char * v = getenv("LLAMA_MOE_CACHE_STAGING_MIB"); v != nullptr && *v != '\0') {
            cap = (size_t) std::max(8LL, atoll(v)) << 20;
        }
        stagings.resize(devices.size());
        for (size_t id = 0; id < devices.size(); ++id) {
            if (!devices[id].buf) {
                continue;
            }
            ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[id].backend));
            if (hbt == nullptr) {
                stagings.clear();
                return;
            }
            stagings[id].buf.reset(ggml_backend_buft_alloc_buffer(hbt, cap + 4096));
            if (!stagings[id].buf) {
                stagings.clear();
                return;
            }
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(stagings[id].buf.get());
            stagings[id].base = (uint8_t *) GGML_PAD((uintptr_t) base, 4096);
            stagings[id].cap  = cap;
        }
        direct = true;
        LLAMA_LOG_INFO("llama_moe_cache: direct unbuffered uploads through %zu MiB pinned staging per GPU\n", cap >> 20);
    }

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
            n_expert_used(model.hparams.n_expert_used_max()),
            is_draft_model(model.arch == LLM_ARCH_DFLASH || model.hparams.n_layer() <= 8),
            layers(model.layers.size()),
            cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
        if (is_draft_model) {
            lookahead_k            = 0;
            supergraph_edge_lo     = 0;
            supergraph_edge_hi     = 0;
            supergraph_protect_gqa = 0;
            sg_refresh_n           = 0;
            sg_refresh_edge_n      = 0;
            sg_async_refresh       = false;
            sg_prompt              = 0;
            // i371: Allow opt-in draft-model route_bias (100% lossless to target output!)
            route_bias_alpha       = dspark_rb_alpha;
            route_bias_mid_alpha   = 0.0f;
            ssd_async_tail         = false;
            adap_k_enable          = false;
            adap_alloc_enable      = false;
            phase_routing_enable   = false;
            dyn_sg_enable          = false;
            LLAMA_LOG_INFO("llama_moe_cache: draft-model guard active (n_layer=%u, arch=%d): pure VRAM LRU/LFU, ram_mib=0, direct_io=off\n",
                model.hparams.n_layer(), (int) model.arch);
        }
        base_ssd_async_tail = ssd_async_tail;
        base_ssd_skip_min_rank = ssd_skip_min_rank;
        base_adap_k_enable  = adap_k_enable;
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
                d.numa_node = detect_gpu_numa_node(d.backend);
                if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[i]))) {
                    d.requant_fn = (requant_set_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_tensor_requant_async");
                    d.read_router_mailbox_fn = (read_router_mailbox_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_try_read_router_mailbox");
                    d.h2d_begin_fn = (h2d_begin_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_begin");
                    d.h2d_copy_fn  = (h2d_copy_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_copy_async");
                    d.h2d_wait_fn  = (h2d_wait_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_wait_on_compute");
                    d.h2d_copy_deferred_fn  = (h2d_copy_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_copy_deferred_async");
                    d.h2d_wait_deferred_fn  = (h2d_wait_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_wait_deferred_on_compute");
                    d.h2d_sync_deferred_fn  = (h2d_wait_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_sync_deferred_host");
                    d.h2d_query_deferred_fn = (h2d_query_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_query_deferred");
                    d.h2d_event_record_fn   = (h2d_ev_rec_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_event_record");
                }
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }
        adap_k_min = std::clamp<int32_t>(adap_k_min, 1, n_expert_used);

        n_expert_model = (int32_t) model.hparams.n_expert;
        prof.assign((size_t) model.layers.size()*n_expert_model, 0);
        sg_mask.assign(model.layers.size(), 0);
        exact_mask.assign(model.layers.size(), 0);
        ssd_anchor_mask.assign(model.layers.size(), 0);
        dyn_sg_active.assign(model.layers.size(), 0);
        dyn_sg_high_streak.assign(model.layers.size(), 0);
        dyn_sg_ever_promoted.assign(model.layers.size(), 0);
        rb_zero_mask.assign(model.layers.size(), 0);
        rb_mid_mask.assign(model.layers.size(), 0);
        auto parse_layer_list = [&](const char * s, std::vector<uint8_t> & mask) {
            const int32_t nl = (int32_t) mask.size();
            const char * p = s;
            while (*p) {
                char * end = nullptr;
                long idx = strtol(p, &end, 10);
                if (end == p) { break; }
                if (idx < 0) { idx += nl; }
                if (idx >= 0 && idx < nl) { mask[idx] = 1; }
                p = (*end == ',') ? end + 1 : end;
            }
        };
        if (!is_draft_model) {
            const char * rb_z = getenv("LLAMA_MOE_CACHE_RB_ZERO_LAYERS");
            const char * rb_m = getenv("LLAMA_MOE_CACHE_RB_MID_LAYERS");
            if (rb_z != nullptr && *rb_z != '\0') { parse_layer_list(rb_z, rb_zero_mask); }
            if (rb_m != nullptr && *rb_m != '\0') { parse_layer_list(rb_m, rb_mid_mask); }
            if ((rb_z != nullptr && *rb_z != '\0') || (rb_m != nullptr && *rb_m != '\0')) {
                LLAMA_LOG_INFO("llama_moe_cache: layer-tiered route_bias: default=%.3f, mid=%.3f (%s), zero=(%s)\n",
                    route_bias_alpha, route_bias_mid_alpha,
                    (rb_m && *rb_m) ? rb_m : "none", (rb_z && *rb_z) ? rb_z : "none");
            }
        }
        if (is_draft_model) {
            // Draft models keep pure exact LRU/LFU without target Super-Graph / exact-layer masks
        } else if (const char * ex_env = getenv("LLAMA_MOE_CACHE_EXACT_LAYERS"); ex_env != nullptr && *ex_env != '\0') {
            parse_layer_list(ex_env, exact_mask);
            const int32_t nl = (int32_t) model.layers.size();
            bool any_sg = false;
            for (int32_t il = 0; il < nl; ++il) {
                sg_mask[il] = (exact_mask[il] == 0 && model.layers[il].ffn_gate_tid2eid == nullptr) ? 1 : 0;
                if (sg_mask[il] != 0) { any_sg = true; }
            }
            has_exact_layers = any_sg;
            if (any_sg) {
                LLAMA_LOG_INFO("llama_moe_cache: Phase 4 Policy 2 exact anchor layers = %s (non-anchor segments run as Super-Graph)\n", ex_env);
            }
        } else if (supergraph_edge_lo != 0 || supergraph_edge_hi != 0) {
            const int32_t nl = (int32_t) model.layers.size();
            for (int32_t il = 0; il < nl; ++il) {
                if (supergraph_edge_lo < 0) {
                    sg_mask[il] = 1;
                } else if (il >= supergraph_edge_lo && il < nl - supergraph_edge_hi) {
                    sg_mask[il] = 1;
                }
                if (model.layers[il].ffn_gate_tid2eid != nullptr) {
                    sg_mask[il] = 0; // hash-routed layers bypass route_bias
                }
            }
            if (supergraph_protect_gqa > 0) {
                int32_t rem = supergraph_protect_gqa;
                for (int32_t il = nl - 1; il >= 0 && rem > 0; --il) {
                    if (!model.hparams.is_recr((uint32_t) il)) {
                        sg_mask[il] = 0;
                        rem--;
                    }
                }
            }
        }
        if (!is_draft_model && (ssd_async_tail || adap_k_enable || phase_routing_enable || dyn_sg_enable || batch_cpu_cap > 0)) {
            const bool exact_is_subset = has_exact_layers &&
                std::any_of(exact_mask.begin(), exact_mask.end(), [](uint8_t m) { return m == 0; });
            if (const char * an_env = getenv("LLAMA_MOE_SSD_ANCHOR_LAYERS"); an_env != nullptr && *an_env != '\0') {
                parse_layer_list(an_env, ssd_anchor_mask);
            } else if ((ssd_async_tail || phase_routing_enable) && exact_is_subset) {
                ssd_anchor_mask = exact_mask;
            } else if ((ssd_async_tail || phase_routing_enable) && model.layers.size() == 40) {
                // Default DeepSeek-V4.1 10-Anchor set: L0, L1, L2, L8, L14, L20, L21, L37, L38, L39
                for (int32_t il : { 0, 1, 2, 8, 14, 20, 21, 37, 38, 39 }) { ssd_anchor_mask[il] = 1; }
            } else if (model.layers.size() >= 4) {
                for (int32_t il : { 0, 1, (int32_t) model.layers.size() - 2, (int32_t) model.layers.size() - 1 }) {
                    ssd_anchor_mask[il] = 1;
                }
            } else if (!model.layers.empty()) {
                ssd_anchor_mask[0] = 1;
                ssd_anchor_mask[model.layers.size() - 1] = 1;
            }
            if (ssd_async_tail) {
                LLAMA_LOG_INFO("llama_moe_cache: Phase 4 Policy 1 async SSD tail ON (mass_tau=%.2f)\n", ssd_mass_tau);
            }
            if (adap_k_enable && !no_alloc) {
                std::string anchor_str;
                for (size_t il = 0; il < ssd_anchor_mask.size(); ++il) {
                    if (ssd_anchor_mask[il] != 0) {
                        if (!anchor_str.empty()) { anchor_str += ","; }
                        anchor_str += std::to_string(il);
                    }
                }
                LLAMA_LOG_INFO("llama_moe_cache: i302 Adaptive-K ON (K=%d..%d, tau_sharp=%.3f, anchors=[%s])\n",
                    adap_k_min, n_expert_used, adap_tau_sharp, anchor_str.empty() ? "none" : anchor_str.c_str());
            }
        }
        if (phase_routing_enable && !is_draft_model) {
            apply_route_profile(/*sync_gpu=*/false);
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        // looped architectures give their extra passes their own layer entries that point at the same expert tensors:
        // cache each physical layer once (build_lookup maps the passes back to it)
        auto is_skipped_ffn = [&](size_t il) {
            if (const char * v = getenv("LLAMA_MOE_CACHE_SKIP_LAYERS"); v && *v) {
                const char * p = v;
                while (*p) {
                    char * end = nullptr;
                    long idx = strtol(p, &end, 10);
                    if (end == p) { break; }
                    if (idx == (long) il) { return true; }
                    p = (*end == ',') ? end + 1 : end;
                }
            }
            return false;
        };

        std::unordered_map<const ggml_tensor *, size_t> seen_experts;
        for (size_t il = 0; il < model.layers.size(); ++il) {
            if (is_skipped_ffn(il)) {
                continue;
            }
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            if (!seen_experts.emplace(experts[0], il).second) {
                continue; // a later pass of a looped layer
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            // Optional 2-tier pure-VRAM SG: isolate edge layers into their own weighted SG group (LLAMA_MOE_CACHE_SG_EDGE_TIERS=lo,hi + LLAMA_MOE_CACHE_SG_EDGE_WEIGHT=W).
            int32_t sg_edge_lo = 0, sg_edge_hi = 0;
            if (const char * et = getenv("LLAMA_MOE_CACHE_SG_EDGE_TIERS"); et && *et) {
                if (strchr(et, ',')) {
                    sscanf(et, "%d,%d", &sg_edge_lo, &sg_edge_hi);
                } else {
                    sg_edge_lo = sg_edge_hi = atoi(et);
                }
            }
            auto is_sg_edge_tier = [&](int32_t l) -> bool {
                return (sg_edge_lo > 0 && l < sg_edge_lo) || (sg_edge_hi > 0 && l >= (int32_t) model.layers.size() - sg_edge_hi);
            };
            static const bool edge_keep_ends_grp = [] {
                const char * v = getenv("LLAMA_MOE_CACHE_EDGE_QUANT");
                return v && (strcmp(v, "q2_k_gu_keep_ends") == 0 || strcmp(v, "q3_k_keep_ends") == 0 || strcmp(v, "q3_k_gu_q4d_ends") == 0);
            }();
            auto tier_of = [&](int32_t l) -> int {
                if (model.layers[l].ffn_gate_tid2eid != nullptr) { return 4; }
                const bool s = is_supergraph_layer(l);
                if (!s && edge_keep_ends_grp && (l == 0 || l == (int32_t) model.layers.size() - 1)) { return 3; }
                return (s && is_sg_edge_tier(l)) ? 2 : (s ? 1 : 0);
            };
            const int tier_il = tier_of((int32_t) il);
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) {
                return g.id == id && tier_of(g.layers[0]) == tier_il && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows;
            });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = llama_moe_expert_bytes(experts[ip])*(size_t) experts[ip]->ne[2] + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        // Keep default n_zero <= 16 so extra zero slots do not consume >100 MiB VRAM per exact group; overridable via env.
        const int32_t default_n_zero = std::min<int32_t>(std::max<int32_t>(n_expert_used * 2, std::min<int32_t>(n_expert_used * 3, 16)), 64);
        const char * n_zero_env = getenv("LLAMA_MOE_CACHE_N_ZERO");
        const int32_t cfg_n_zero = (!is_draft_model && n_zero_env != nullptr && *n_zero_env != '\0')
            ? std::clamp<int32_t>(atoi(n_zero_env), 1, 64)
            : default_n_zero;
        n_zero = cpu_share > 0.0f ? cfg_n_zero : 0;
        const bool sg_q3k = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_SG_Q3K");
            return v && atoi(v) != 0;
        }();
        int32_t sg_et_lo_q = 0, sg_et_hi_q = 0;
        if (const char * et = getenv("LLAMA_MOE_CACHE_SG_EDGE_TIERS"); et && *et) {
            if (strchr(et, ',')) { sscanf(et, "%d,%d", &sg_et_lo_q, &sg_et_hi_q); } else { sg_et_lo_q = sg_et_hi_q = atoi(et); }
        }
        const bool sg_q4k = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_SG_Q4K");
            return v && atoi(v) != 0;
        }();
        const int sg_quant_gu_mode = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_SG_QUANT");
            if (v && strcmp(v, "q2_k_gu_nd") == 0)   { return 2; } // gate+up Q2_K, down native
            if (v && strcmp(v, "q2_k_gu") == 0)      { return 1; } // gate+up Q2_K, down Q3_K
            if (v && strcmp(v, "q2_0_gu") == 0)      { return 4; } // gate+up Q2_0, down Q2_K
            if (v && strcmp(v, "q1_0_gu") == 0)      { return 4; } // gate+up Q1_0, down Q2_K
            if (v && strcmp(v, "iq2_s_gu") == 0)     { return 3; } // gate+up IQ2_S, down IQ3_XXS
            if (v && strcmp(v, "iq2_s_gu_q3k") == 0) { return 1; } // gate+up IQ2_S, down Q3_K
            return 0;
        }();
        const ggml_type sg_quant_bt = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_SG_QUANT");
            if (!v || !*v) { return GGML_TYPE_COUNT; }
            if (strcmp(v, "q3_k") == 0) { return GGML_TYPE_Q3_K; }
            if (strcmp(v, "q2_0") == 0 || strcmp(v, "q2_0_gu") == 0) { return GGML_TYPE_Q2_0; }
            if (strcmp(v, "q1_0") == 0 || strcmp(v, "q1_0_gu") == 0) { return GGML_TYPE_Q1_0; }
            if (strcmp(v, "iq3_xxs") == 0) { return GGML_TYPE_IQ3_XXS; }
            if (strcmp(v, "iq2_s") == 0 || strcmp(v, "iq2_s_gu") == 0 || strcmp(v, "iq2_s_gu_q3k") == 0) { return GGML_TYPE_IQ2_S; }
            if (strcmp(v, "q2_k") == 0 || strcmp(v, "q2_k_gu") == 0 || strcmp(v, "q2_k_gu_nd") == 0) { return GGML_TYPE_Q2_K; }
            return GGML_TYPE_COUNT;
        }();
        const ggml_type edge_quant_bt = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_EDGE_QUANT");
            if (!v || !*v) { return GGML_TYPE_COUNT; }
            if (strcmp(v, "q4_k") == 0) { return GGML_TYPE_Q4_K; }
            if (strcmp(v, "q3_k") == 0 || strcmp(v, "q3_k_gu") == 0 || strcmp(v, "q3_k_keep_ends") == 0 ||
                strcmp(v, "q3_k_gu_q4d") == 0 || strcmp(v, "q3_k_gu_q4d_ends") == 0) { return GGML_TYPE_Q3_K; }
            if (strcmp(v, "iq3_xxs") == 0 || strcmp(v, "iq3_xxs_gu") == 0) { return GGML_TYPE_IQ3_XXS; }
            if (strcmp(v, "iq2_s") == 0 || strcmp(v, "iq2_s_gu") == 0) { return GGML_TYPE_IQ2_S; }
            if (strcmp(v, "q2_k") == 0 || strcmp(v, "q2_k_gu") == 0 || strcmp(v, "q2_k_gu_keep_ends") == 0) { return GGML_TYPE_Q2_K; }
            return GGML_TYPE_COUNT;
        }();
        const int edge_quant_gu_mode = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_EDGE_QUANT");
            if (v && (strcmp(v, "q3_k_gu") == 0 || strcmp(v, "iq3_xxs_gu") == 0)) { return 2; } // gate+up quant, down native
            if (v && (strcmp(v, "q2_k_gu") == 0 || strcmp(v, "q2_k_gu_keep_ends") == 0)) { return 1; } // gate+up Q2_K, down Q3_K
            if (v && strcmp(v, "iq2_s_gu") == 0) { return 3; } // gate+up IQ2_S, down IQ3_XXS
            if (v && strcmp(v, "q3_k_gu_q4d") == 0) { return 4; } // gate+up Q3_K, down Q4_K (all edge layers)
            if (v && strcmp(v, "q3_k_gu_q4d_ends") == 0) { return 5; } // gate+up Q3_K, down Q4_K on L0/Llast only
            return 0;
        }();
        const bool edge_keep_ends = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_EDGE_QUANT");
            return v && (strcmp(v, "q2_k_gu_keep_ends") == 0 || strcmp(v, "q3_k_keep_ends") == 0);
        }();
        const ggml_type sg_edge_quant_bt = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_SG_EDGE_QUANT");
            if (!v || !*v) { return GGML_TYPE_COUNT; }
            if (strcmp(v, "q4_k") == 0) { return GGML_TYPE_Q4_K; }
            if (strcmp(v, "q3_k") == 0) { return GGML_TYPE_Q3_K; }
            if (strcmp(v, "q2_k") == 0 || strcmp(v, "q2_k_gu") == 0) { return GGML_TYPE_Q2_K; }
            return GGML_TYPE_COUNT;
        }();
        const int sg_edge_quant_gu_mode = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_SG_EDGE_QUANT");
            if (v && strcmp(v, "q2_k_gu") == 0) { return 1; }
            return 0;
        }();
        // Pre-init IQ lookup tables on the main thread before any parallel ggml_quantize_chunk calls
        if (sg_quant_bt != GGML_TYPE_COUNT)   { ggml_quantize_init(sg_quant_bt); }
        if (edge_quant_bt != GGML_TYPE_COUNT) { ggml_quantize_init(edge_quant_bt); }
        if (sg_quant_gu_mode == 3 || edge_quant_gu_mode == 3) { ggml_quantize_init(GGML_TYPE_IQ3_XXS); }
        if (edge_quant_gu_mode == 4 || edge_quant_gu_mode == 5) { ggml_quantize_init(GGML_TYPE_Q4_K); }
        const ggml_type tid_quant_bt = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_TID_QUANT");
            if (!v || !*v) { return GGML_TYPE_COUNT; }
            if (strcmp(v, "q4_k") == 0) { return GGML_TYPE_Q4_K; }
            if (strcmp(v, "q3_k") == 0) { return GGML_TYPE_Q3_K; }
            if (strcmp(v, "q2_k") == 0 || strcmp(v, "q2_k_gu") == 0) { return GGML_TYPE_Q2_K; }
            return GGML_TYPE_COUNT;
        }();
        const int tid_quant_gu_mode = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_TID_QUANT");
            if (v && strcmp(v, "q2_k_gu") == 0) { return 1; }
            return 0;
        }();
        auto is_rq_src = [](ggml_type tp) -> bool {
            return tp == GGML_TYPE_Q4_K || tp == GGML_TYPE_Q5_K || tp == GGML_TYPE_Q6_K ||
                   tp == GGML_TYPE_MXFP4 || tp == GGML_TYPE_IQ4_XS;
        };
        auto bank_type_for = [&](const group & g, const ggml_tensor * t) -> ggml_type {
            if (is_draft_model) {
                return t->type;
            }
            const int32_t l0 = g.layers[0];
            if (model.layers[l0].ffn_gate_tid2eid != nullptr) {
                if (tid_quant_bt != GGML_TYPE_COUNT && is_rq_src(t->type)) {
                    const bool is_down = (t == model.layers[l0].ffn_down_exps);
                    const ggml_type bt = (is_down && tid_quant_gu_mode == 1) ? GGML_TYPE_Q3_K : tid_quant_bt;
                    if (t->ne[0] % ggml_blck_size(bt) == 0) {
                        return bt;
                    }
                }
                return t->type; // keep hash-routed tier-4 layers lossless native by default
            }
            if (edge_quant_bt != GGML_TYPE_COUNT && !is_supergraph_layer(l0) &&
                !(edge_keep_ends && (l0 == 0 || l0 == (int32_t) model.layers.size() - 1)) &&
                is_rq_src(t->type)) {
                const bool is_down = (t == model.layers[l0].ffn_down_exps);
                const bool is_end_layer = (l0 == 0 || l0 == (int32_t) model.layers.size() - 1);
                const ggml_type bt = (is_down && edge_quant_gu_mode == 2) ? t->type :
                                     (is_down && edge_quant_gu_mode == 3) ? GGML_TYPE_IQ3_XXS :
                                     (is_down && (edge_quant_gu_mode == 4 || (edge_quant_gu_mode == 5 && is_end_layer))) ? GGML_TYPE_Q4_K :
                                     (is_down && edge_quant_gu_mode == 1) ? GGML_TYPE_Q3_K : edge_quant_bt;
                if (t->ne[0] % ggml_blck_size(bt) == 0) {
                    return bt;
                }
            }
            const bool is_edge = (sg_et_lo_q > 0 && l0 < sg_et_lo_q) || (sg_et_hi_q > 0 && l0 >= (int32_t) model.layers.size() - sg_et_hi_q);
            if (sg_edge_quant_bt != GGML_TYPE_COUNT && is_supergraph_layer(l0) && is_edge &&
                is_rq_src(t->type)) {
                const bool is_down = (t == model.layers[l0].ffn_down_exps);
                const ggml_type bt = (is_down && sg_edge_quant_gu_mode == 1) ? GGML_TYPE_Q3_K : sg_edge_quant_bt;
                if (t->ne[0] % ggml_blck_size(bt) == 0) {
                    return bt;
                }
            }
            if (sg_quant_bt != GGML_TYPE_COUNT && is_supergraph_layer(l0) && !is_edge &&
                is_rq_src(t->type)) {
                const bool is_down = (t == model.layers[l0].ffn_down_exps);
                const ggml_type bt = (is_down && sg_quant_gu_mode == 2) ? t->type :
                                     (is_down && sg_quant_gu_mode == 3) ? GGML_TYPE_IQ3_XXS :
                                     (is_down && sg_quant_gu_mode == 4) ? GGML_TYPE_Q2_K :
                                     (is_down && sg_quant_gu_mode == 1) ? GGML_TYPE_Q3_K : sg_quant_bt;
                if (t->ne[0] % ggml_blck_size(bt) == 0) {
                    return bt;
                }
            }
            if (sg_q3k && is_supergraph_layer(l0) && !is_edge &&
                t->type == GGML_TYPE_Q4_K && (t->ne[0] % ggml_blck_size(GGML_TYPE_Q3_K) == 0)) {
                return GGML_TYPE_Q3_K;
            }
            if (sg_q4k && is_supergraph_layer(l0) &&
                t->type == GGML_TYPE_Q5_K && (t->ne[0] % ggml_blck_size(GGML_TYPE_Q4_K) == 0)) {
                return GGML_TYPE_Q4_K;
            }
            return t->type;
        };
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            const bool full_res_g = n_slots >= (int32_t) g.layers.size() * (int32_t) g.ref[0]->ne[2];
            const bool sg_only_g  = !g.layers.empty() && std::all_of(g.layers.begin(), g.layers.end(),
                [&](int32_t il) { return is_supergraph_layer(il); });
            const int32_t g_extra = ((full_res_g || sg_only_g) ? 0 : n_zero) + 1;
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_type bt = bank_type_for(g, g.ref[ip]);
                const size_t slice_sz = (bt == g.ref[ip]->type) ? llama_moe_expert_bytes(g.ref[ip]) : (ggml_row_size(bt, g.ref[ip]->ne[0]) * g.ref[ip]->ne[1]);
                res += GGML_PAD(slice_sz*(n_slots + g_extra), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + g_extra), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            if (!full_res_g && sg_async_refresh && (sg_refresh_n > 0 || sg_refresh_edge_n > 0 || sg_prompt)) {
                size_t n_sg_g = 0;
                for (int32_t il : g.layers) { if (is_supergraph_layer(il)) { n_sg_g++; } }
                if (n_sg_g > 0) {
                    res += GGML_PAD(n_sg_g * (size_t) g.ref[0]->ne[2] * sizeof(float), alignment);
                }
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        // LLAMA_MOE_CACHE_SPLIT=a,b: budget share per GPU in device order; unlike -ts, the dense layers stay where they are
        if (const char * v = getenv("LLAMA_MOE_CACHE_SPLIT"); v != nullptr && *v != '\0') {
            split_sum = 0.0;
            for (device & d : devices) {
                char * end = nullptr;
                const double x = strtod(v, &end);
                v = *end == ',' ? end + 1 : end;
                d.split = d.host_bytes > 0 ? std::max(x, 0.0) : 0.0;
                split_sum += d.split;
            }
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        const double sg_share = is_draft_model ? 0.0 : [] {
            const char * v = getenv("LLAMA_MOE_CACHE_SG_SHARE");
            return v && *v ? std::clamp(atof(v), 0.0, 0.98) : 0.0;
        }();
        const double sg_edge_weight = is_draft_model ? 1.0 : [] {
            const char * v = getenv("LLAMA_MOE_CACHE_SG_EDGE_WEIGHT");
            return v && *v ? std::max(1.0, atof(v)) : 1.0;
        }();
        int32_t sg_et_lo = 0, sg_et_hi = 0;
        if (!is_draft_model) {
            if (const char * et = getenv("LLAMA_MOE_CACHE_SG_EDGE_TIERS"); et && *et) {
                if (strchr(et, ',')) { sscanf(et, "%d,%d", &sg_et_lo, &sg_et_hi); } else { sg_et_lo = sg_et_hi = atoi(et); }
            }
        }
        auto is_sg_et = [&](int32_t l) -> bool {
            return is_supergraph_layer(l) && ((sg_et_lo > 0 && l < sg_et_lo) || (sg_et_hi > 0 && l >= (int32_t) model.layers.size() - sg_et_hi));
        };
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        // Pre-pin tier-4 hash-routed layers 100% resident if within TID_PIN_MAX_FRAC of VRAM budget;
        // otherwise use host-side pre-launch tid2eid resolution (0 splits, 100% lossless, reclaims VRAM for routed layers).
        {
            const int tid_pre_env = [] {
                const char * v = getenv("LLAMA_MOE_CACHE_TID_PRERESOLVE");
                return v && *v ? atoi(v) : -1;
            }();
            const double tid_pin_max_frac = [] {
                const char * v = getenv("LLAMA_MOE_CACHE_TID_PIN_MAX_FRAC");
                return v && *v ? std::clamp(atof(v), 0.0, 1.0) : 0.25;
            }();
            std::vector<size_t> pinned_used(devices.size(), 0);
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                group & g = groups[gi];
                if (model.layers[g.layers[0]].ffn_gate_tid2eid == nullptr) { continue; }
                const device & d = devices[g.id];
                const size_t dev_budget = (size_t) ((double) size * d.split / split_sum);
                const int32_t max_slots = (int32_t) g.layers.size() * (int32_t) g.ref[0]->ne[2];
                const size_t full_sz = alloc_size(g, max_slots);
                bool can_preresolve = true;
                for (int32_t il : g.layers) {
                    const ggml_tensor * t = model.layers[il].ffn_gate_tid2eid;
                    if (t == nullptr || t->type != GGML_TYPE_I32 || !ggml_is_contiguous(t)) {
                        can_preresolve = false;
                        break;
                    }
                }
                const bool use_preresolve = can_preresolve && (tid_pre_env == 1 ||
                    (tid_pre_env < 0 && (double) (pinned_used[g.id] + full_sz) > tid_pin_max_frac * (double) dev_budget));
                if (use_preresolve) {
                    g.tid_preresolve = true;
                } else if (pinned_used[g.id] + full_sz < dev_budget) {
                    g.pinned_full = true;
                    pinned_used[g.id] += full_sz;
                }
            }
        }
        // Pre-compute per-group slot counts with water-filling so capped 100%-resident edge groups
        // donate any leftover budget back to the remaining groups on the same device.
        std::vector<int32_t> group_slots(groups.size(), 0);
        if (sg_edge_weight > 1.0 && (sg_et_lo > 0 || sg_et_hi > 0)) {
            for (size_t di = 0; di < devices.size(); ++di) {
                const device & d = devices[di];
                if (d.host_bytes == 0) { continue; }
                size_t rem_budget = (size_t) ((double) size * d.split / split_sum);
                std::vector<bool> done(groups.size(), false);
                // Pass -2: reserve pre-pinned tier-4 hash-routed groups (and capped tid_preresolve VRAM hot caches) first
                const int32_t tid_slots_env = [] {
                    const char * v = getenv("LLAMA_MOE_CACHE_TID_SLOTS");
                    return v && *v ? std::max(0, atoi(v)) : 192;
                }();
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    if (groups[gi].id == (int32_t) di && groups[gi].pinned_full) {
                        const int32_t max_slots = (int32_t) groups[gi].layers.size() * (int32_t) groups[gi].ref[0]->ne[2];
                        const size_t full_sz = alloc_size(groups[gi], max_slots);
                        group_slots[gi] = max_slots;
                        rem_budget = (rem_budget > full_sz) ? (rem_budget - full_sz) : 0;
                        done[gi] = true;
                    } else if (groups[gi].id == (int32_t) di && groups[gi].tid_preresolve && tid_slots_env > 0) {
                        const int32_t max_slots = (int32_t) groups[gi].layers.size() * (int32_t) groups[gi].ref[0]->ne[2];
                        const int32_t min_slots = (int32_t) groups[gi].layers.size() * std::max<int32_t>(n_expert_used, 1) * 4;
                        int32_t s = std::clamp(tid_slots_env, std::min(min_slots, max_slots), max_slots);
                        while (s > min_slots && alloc_size(groups[gi], s) > rem_budget) { --s; }
                        const size_t sz = alloc_size(groups[gi], s);
                        group_slots[gi] = s;
                        rem_budget = (rem_budget > sz) ? (rem_budget - sz) : 0;
                        done[gi] = true;
                    }
                }
                // Pass -1: honor exact edge groups (!is_supergraph_layer) first (capped at 100% residency) so splits=1/1 stays intact
                if (sg_share > 0.0) {
                    size_t edge_bytes = 0;
                    for (size_t gi = 0; gi < groups.size(); ++gi) {
                        if (groups[gi].id == (int32_t) di && !done[gi] && !is_supergraph_layer(groups[gi].layers[0])) {
                            edge_bytes += groups[gi].host_bytes;
                        }
                    }
                    if (edge_bytes > 0) {
                        const size_t edge_cap_budget = (size_t) ((double) rem_budget * (1.0 - sg_share));
                        for (size_t gi = 0; gi < groups.size(); ++gi) {
                            if (groups[gi].id != (int32_t) di || done[gi] || is_supergraph_layer(groups[gi].layers[0])) { continue; }
                            const group & g = groups[gi];
                            const int32_t max_slots = (int32_t) g.layers.size() * g.ref[0]->ne[2];
                            const size_t b = (size_t) ((double) edge_cap_budget * (double) g.host_bytes / (double) edge_bytes);
                            const size_t full_sz = alloc_size(g, max_slots);
                            int32_t ns = 0;
                            if (full_sz <= b) {
                                ns = max_slots;
                            } else {
                                while (ns < max_slots && alloc_size(g, ns + 1) <= b) { ns++; }
                            }
                            const size_t used_sz = alloc_size(g, ns);
                            group_slots[gi] = ns;
                            rem_budget = (rem_budget > used_sz) ? (rem_budget - used_sz) : 0;
                            done[gi] = true;
                        }
                    }
                }
                for (int pass = 0; pass < 4; ++pass) {
                    double w_sum = 0.0;
                    for (size_t gi = 0; gi < groups.size(); ++gi) {
                        if (groups[gi].id == (int32_t) di && !done[gi]) {
                            w_sum += (double) groups[gi].host_bytes * (is_sg_et(groups[gi].layers[0]) ? sg_edge_weight : 1.0);
                        }
                    }
                    if (w_sum <= 0.0) { break; }
                    bool any_capped = false;
                    for (size_t gi = 0; gi < groups.size(); ++gi) {
                        if (groups[gi].id != (int32_t) di || done[gi]) { continue; }
                        const group & g = groups[gi];
                        const int32_t n_expert  = g.ref[0]->ne[2];
                        const int32_t max_slots = (int32_t) g.layers.size() * n_expert;
                        const double w = (double) g.host_bytes * (is_sg_et(g.layers[0]) ? sg_edge_weight : 1.0);
                        const size_t b = (size_t) ((double) rem_budget * w / w_sum);
                        const size_t full_sz = alloc_size(g, max_slots);
                        if (full_sz <= b) {
                            group_slots[gi] = max_slots;
                            rem_budget = (rem_budget > full_sz) ? (rem_budget - full_sz) : 0;
                            done[gi] = true;
                            any_capped = true;
                        }
                    }
                    if (!any_capped) {
                        for (size_t gi = 0; gi < groups.size(); ++gi) {
                            if (groups[gi].id != (int32_t) di || done[gi]) { continue; }
                            const group & g = groups[gi];
                            const int32_t n_expert  = g.ref[0]->ne[2];
                            const int32_t max_slots = (int32_t) g.layers.size() * n_expert;
                            const double w = (double) g.host_bytes * (is_sg_et(g.layers[0]) ? sg_edge_weight : 1.0);
                            const size_t b = (size_t) ((double) rem_budget * w / w_sum);
                            int32_t ns = 0;
                            while (ns < max_slots && alloc_size(g, ns + 1) <= b) { ns++; }
                            group_slots[gi] = ns;
                            done[gi] = true;
                        }
                        break;
                    }
                }
            }
        }
        // 100% lossless full-resident layer pinning: when >50% of a uniform MoE group fits in VRAM
        // (and Super-Graph is off), pin as many layers as possible 100% resident in VRAM (0 splits, 0 misses)
        // while keeping the remaining dynamic LRU layers at >=50% residency so they do not thrash.
        const bool pin_full_enabled = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_PIN_FULL");
            return !v || atoi(v) != 0;
        }();
        if (pin_full_enabled && !has_sg_mode() && sg_share == 0.0 &&
            !(sg_edge_weight > 1.0 && (sg_et_lo > 0 || sg_et_hi > 0))) {
            const size_t n_orig = groups.size();
            for (size_t gi = 0; gi < n_orig; ++gi) {
                group & g = groups[gi];
                if (g.pinned_full) { continue; }
                const int32_t L = (int32_t) g.layers.size();
                if (L < 1) { continue; }
                const device & d = devices[g.id];
                const int32_t n_expert = (int32_t) g.ref[0]->ne[2];
                const size_t dev_budget = (size_t) ((double) size * d.split / split_sum);
                const size_t g_budget = (size_t) ((double) dev_budget * g.host_bytes / std::max<size_t>(1, d.host_bytes));
                if (alloc_size(g, L * n_expert) <= g_budget) {
                    g.pinned_full = true;
                    continue;
                }
                if (L <= 2) { continue; }
                const size_t layer_bytes = std::max<size_t>(1, g.host_bytes / (size_t) L);
                int32_t n_full = (int32_t) std::floor(2.0 * (double) g_budget / (double) layer_bytes - (double) L);
                n_full = std::min(n_full, L - 2);
                if (n_full > 0) {
                    group g_full;
                    g_full.id = g.id;
                    g_full.ref = g.ref;
                    g_full.scale_rows = g.scale_rows;
                    g_full.layers.assign(g.layers.begin(), g.layers.begin() + n_full);
                    g_full.host_bytes = (size_t) n_full * layer_bytes;
                    g_full.pinned_full = true;
                    g_full.n_scalar = g.n_scalar;
                    // shrink n_full if alloc_size (with alignment + tail safety) leaves <50% for the dynamic group
                    while (n_full > 0) {
                        g_full.layers.assign(g.layers.begin(), g.layers.begin() + n_full);
                        const size_t fsz = alloc_size(g_full, n_full * n_expert);
                        if (fsz < g_budget && (g_budget - fsz) * 2 >= (size_t) (L - n_full) * layer_bytes) {
                            break;
                        }
                        n_full--;
                    }
                    if (n_full > 0) {
                        g_full.layers.assign(g.layers.begin(), g.layers.begin() + n_full);
                        g_full.host_bytes = (size_t) n_full * layer_bytes;
                        g.layers.erase(g.layers.begin(), g.layers.begin() + n_full);
                        g.host_bytes = (g.host_bytes > g_full.host_bytes) ? (g.host_bytes - g_full.host_bytes) : 0;
                        groups.push_back(std::move(g_full));
                    }
                }
            }
        }
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            group & g = groups[gi];
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            if (g.pinned_full) {
                g.n_slots = (int32_t) g.layers.size() * n_expert;
            } else if (sg_edge_weight > 1.0 && (sg_et_lo > 0 || sg_et_hi > 0)) {
                g.n_slots = group_slots[gi];
            } else {
                const size_t dev_budget = (size_t) ((double) size * d.split / split_sum);
                size_t pinned_bytes = 0, dyn_host_bytes = 0;
                for (const group & o : groups) {
                    if (o.id == g.id) {
                        if (o.pinned_full) {
                            pinned_bytes += alloc_size(o, (int32_t) o.layers.size() * (int32_t) o.ref[0]->ne[2]);
                        } else {
                            dyn_host_bytes += o.host_bytes;
                        }
                    }
                }
                const size_t rem_dev_budget = (dev_budget > pinned_bytes) ? (dev_budget - pinned_bytes) : 0;
                double group_frac = (double) g.host_bytes / std::max<size_t>(1, pinned_bytes > 0 ? dyn_host_bytes : d.host_bytes);
                size_t budget = (size_t) ((double) (pinned_bytes > 0 ? rem_dev_budget : dev_budget) * group_frac);
                const int32_t max_slots = g.layers.size()*n_expert;
                bool edge_full_ok = false;
                if (sg_share > 0.0) {
                    auto is_end_grp = [&](const group & o) {
                        const int32_t l0 = o.layers[0];
                        return edge_keep_ends && !is_supergraph_layer(l0) && (l0 == 0 || l0 == (int32_t) model.layers.size() - 1);
                    };
                    size_t sg_bytes = 0, edge_bytes = 0, edge_full_bytes = 0, inner_full_bytes = 0, end_full_bytes = 0;
                    for (const group & o : groups) {
                        if (o.id == g.id && !o.pinned_full) {
                            if (is_supergraph_layer(o.layers[0])) {
                                sg_bytes += o.host_bytes;
                            } else {
                                edge_bytes += o.host_bytes;
                                const size_t ofull = alloc_size(o, (int32_t) o.layers.size() * (int32_t) o.ref[0]->ne[2]);
                                edge_full_bytes += ofull;
                                if (is_end_grp(o)) { end_full_bytes += ofull; } else { inner_full_bytes += ofull; }
                            }
                        }
                    }
                    if (sg_bytes > 0 && edge_bytes > 0) {
                        const size_t eff_budget = pinned_bytes > 0 ? rem_dev_budget : dev_budget;
                        const size_t edge_raw  = (size_t) ((1.0 - sg_share) * eff_budget);
                        const size_t edge_cap  = std::min<size_t>(edge_raw, edge_full_bytes);
                        const size_t sg_budget = eff_budget - edge_cap;
                        const bool is_sg = is_supergraph_layer(g.layers[0]);
                        if (is_sg) {
                            budget = (size_t) ((double) sg_budget * g.host_bytes / sg_bytes);
                        } else if (edge_raw >= edge_full_bytes) {
                            edge_full_ok = true;
                        } else if (edge_keep_ends && inner_full_bytes > 0 && edge_cap >= inner_full_bytes) {
                            // Water-fill inner edge layers (L1, L43..L46) to 100% full_res (0 splits), remainder to native L0/Llast
                            if (!is_end_grp(g)) {
                                edge_full_ok = true;
                            } else {
                                const size_t g_full = alloc_size(g, max_slots);
                                budget = (size_t) ((double) (edge_cap - inner_full_bytes) * ((double) g_full / (double) std::max<size_t>(1, end_full_bytes)));
                            }
                        } else {
                            const size_t g_full = alloc_size(g, max_slots);
                            budget = (size_t) ((double) edge_cap * ((double) g_full / (double) edge_full_bytes));
                        }
                    }
                }
                if (edge_full_ok) {
                    g.n_slots = max_slots;
                } else {
                    while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                        g.n_slots++;
                    }
                }
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            // i475.4: Disable ephemeral PCIeCoExec by default (Gen3 x16 PCIe is 8x slower than Dual-Xeon DDR4; opt-in via LLAMA_MOE_PCIE_COEXEC_K)
            static const int32_t pcie_coexec_k = [] {
                const char * v = getenv("LLAMA_MOE_PCIE_COEXEC_K");
                return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 0, 4) : 0;
            }();
            const int32_t n_eph_g = (!is_draft_model && pcie_coexec_k > 0 && g.n_slots > 64 &&
                                     g.n_slots < (int32_t) g.layers.size() * n_expert)
                ? (pcie_coexec_k * 2) : 0;
            g.lru.init(model.layers.size(), n_expert, g.n_slots, (int32_t) g.layers.size(), n_eph_g);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            size_t n_sg = 0;
            for (int32_t il : g.layers) { if (is_supergraph_layer(il)) { n_sg++; } }
            const bool full_res_g = (g.n_slots >= (int32_t) g.layers.size() * n_expert);
            if (sg_async_refresh && n_sg > 0 && !full_res_g && (sg_refresh_n > 0 || sg_refresh_edge_n > 0 || sg_prompt)) {
                static const int32_t sg_ref_max = [] {
                    const char * v = getenv("LLAMA_MOE_CACHE_SG_REFRESH_MAX");
                    return v && *v ? std::max(1, atoi(v)) : 48;
                }();
                const int32_t n_spare = std::min<int32_t>(sg_ref_max, std::min<int32_t>(g.n_slots - n_expert_used, std::min<int32_t>(g.n_slots / 4, (int32_t) n_sg * 4)));
                g.lru.reserve_free(n_spare, g.free_slots);
            }
            const bool group_adap_alloc = adap_alloc_enable && !is_draft_model && !g.pinned_full && !g.tid_preresolve &&
                n_sg == 0 && !full_res_g && g.layers.size() > 1 && g.lru.capacity() >= (int32_t) g.layers.size() * 2;
            const bool ced_quotas_on = (model.arch == LLM_ARCH_DEEPSEEK41 && model.layers.size() == 40) &&
                ([] { const char * v = getenv("LLAMA_MOE_CED_QUOTAS"); return v != nullptr && atoi(v) != 0; }()); // i385: opt-in (default OFF; A/B regressed -9.1% on warm decode)
            g.lru.configure_adap_alloc(group_adap_alloc, g.layers, adap_alloc_min_slots, adap_alloc_max_slots, adap_alloc_window, ced_quotas_on);
            g.lru.dyn_sg_track = dyn_sg_enable && !is_draft_model && !g.pinned_full && !g.tid_preresolve &&
                n_sg == 0 && !full_res_g;
            const size_t sg_log_t = (sg_async_refresh && n_sg > 0 && !full_res_g && (sg_refresh_n > 0 || sg_refresh_edge_n > 0 || sg_prompt)) ? (1 + n_sg) : 0;
            const bool have_sg_edge = has_sg_edges();
            const size_t n_edge_g = have_sg_edge ? (g.layers.size() - n_sg) : 0;
            const size_t n_shadow_g = (!is_draft_model && g.n_slots > 0) ? g.layers.size() : 0;
            const size_t n_slot_map_dev = (full_res_g || g.tid_preresolve || n_shadow_g > 0) ? g.layers.size() : (n_sg + n_edge_g);
            size_t n_rb = 0;
            for (int32_t il : g.layers) {
                if (is_supergraph_layer(il) || route_bias_alpha > 0.0f || base_layer_rb_alpha(il) > 0.0f) { n_rb++; }
            }
            const bool need_renorm_g = skip_wt_ratio > 0.0f || ssd_async_tail || tat_ram_tau > 0.0f || adap_k_enable || phase_routing_enable || dyn_sg_enable || batch_cpu_cap > 0;
            const size_t extra_dev = n_rb + std::max(n_edge_g, n_shadow_g) + n_slot_map_dev + sg_log_t + (need_renorm_g ? g.layers.size() : 0);
            // i418.2: +1 per group for the fused 4D g.gud_bank tensor (i405.1) allocated alongside the 3 bank views in devices[g.id].ctx
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar + extra_dev + 1;
            n_tensors_host  += g.layers.size()*((n_zero > 0 ? 3 : 1) + ((n_zero > 0 && need_renorm_g) ? 1 : 0)); // slot maps, CPU map, renorm_cpu
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx      = init_ctx(n_tensors[id]);
                devices[id].meta_ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales; // device copy, model tensor

        ggml_backend_buffer_type_t buft_host = (!devices.empty() && devices[0].backend != nullptr)
            ? ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[0].backend)) : nullptr;
        if (buft_host == nullptr) {
            buft_host = ggml_backend_cpu_buffer_type();
        }
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx      = devices[g.id].ctx.get();
            ggml_context * meta_ctx = devices[g.id].meta_ctx.get();
            const bool full_res_g = g.n_slots >= (int32_t) g.layers.size() * (int32_t) g.ref[0]->ne[2];
            const bool sg_only_g  = !g.layers.empty() && std::all_of(g.layers.begin(), g.layers.end(),
                [&](int32_t il) { return is_supergraph_layer(il); });
            const int32_t g_zero  = (full_res_g || sg_only_g) ? 0 : n_zero;
            const int32_t g_extra = g_zero + 1;
            // i405.1: Use fused 4D g.gud_bank [ne0, ne1, 3, n_slots + g_extra] when all 3 projections have identical
            // native expert byte size & type so tail slots [new_cap .. n_slots + g_extra) form one contiguous VRAM slice.
            bool can_fuse_gud = (g.ref.size() == 3);
            if (can_fuse_gud) {
                const ggml_type bt0 = bank_type_for(g, g.ref[0]);
                const size_t    sz0 = llama_moe_expert_bytes(g.ref[0]);
                for (size_t ip = 1; ip < 3; ++ip) {
                    if (bank_type_for(g, g.ref[ip]) != bt0 || llama_moe_expert_bytes(g.ref[ip]) != sz0) {
                        can_fuse_gud = false;
                        break;
                    }
                }
                if (bt0 != g.ref[0]->type || (sz0 % 256) != 0) {
                    can_fuse_gud = false;
                }
            }
            if (can_fuse_gud) {
                const ggml_tensor * t0 = g.ref[0];
                const ggml_type     bt = bank_type_for(g, t0);
                g.gud_bank = ggml_new_tensor_4d(ctx, bt, t0->ne[0], t0->ne[1], 3, g.n_slots + g_extra);
                ggml_format_name(g.gud_bank, "moe_cache.%zu.gud_bank", ig);
                const size_t slice_nb = g.gud_bank->nb[2];
                const size_t slot_nb  = g.gud_bank->nb[3];
                for (size_t ip = 0; ip < 3; ++ip) {
                    const ggml_tensor * t = g.ref[ip];
                    const size_t t_nb1 = ggml_row_size(bt, t->ne[0]);
                    ggml_tensor * bank = ggml_view_3d(ctx, g.gud_bank, t->ne[0], t->ne[1], g.n_slots + g_extra, t_nb1, slot_nb, ip * slice_nb);
                    GGML_ASSERT(bank_matrix_bytes(bank) == llama_moe_expert_bytes(t));
                    ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                    g.banks.push_back(bank);
                    llama_moe_cache_scales scale_banks = {};
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.scale_rows[ip][k] > 0) {
                            scale_banks[k] = ggml_new_tensor_2d(meta_ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + g_extra);
                            ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        }
                    }
                    g.scale_banks.push_back(scale_banks);
                }
            } else {
                for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                    const ggml_tensor * t = g.ref[ip];
                    const ggml_type bt = bank_type_for(g, t);
                    ggml_tensor * bank = ggml_new_tensor_3d(ctx, bt, t->ne[0], t->ne[1], g.n_slots + g_extra);
                    if (wht32_moe && bt != t->type &&
                        (bt == GGML_TYPE_Q2_K || bt == GGML_TYPE_Q3_K || bt == GGML_TYPE_Q2_0 || bt == GGML_TYPE_Q1_0) &&
                        (t->ne[0] % 32 == 0)) {
                        bank->flags |= GGML_TENSOR_FLAG_WHT32;
                    }
                    GGML_ASSERT(bt != t->type || bank->nb[2] == llama_moe_expert_bytes(t));
                    ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                    g.banks.push_back(bank);
                    llama_moe_cache_scales scale_banks = {};
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.scale_rows[ip][k] > 0) {
                            scale_banks[k] = ggml_new_tensor_2d(meta_ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + g_extra);
                            ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                        }
                    }
                    g.scale_banks.push_back(scale_banks);
                }
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                const int32_t view_extra = std::max<int32_t>(g_zero, 1);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + view_extra, bank->nb[1], bank->nb[2], 0);
                    cached->flags |= (bank->flags & GGML_TENSOR_FLAG_WHT32);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(meta_ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        bound[k] = rows == 1 ? ggml_view_1d(meta_ctx, scale_bank, g.n_slots + view_extra, 0) :
                            ggml_view_2d(meta_ctx, scale_bank, rows, g.n_slots + view_extra, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, nullptr, bound };
                }
                const bool sg = is_supergraph_layer(il);
                const bool edge_draft = !sg && has_sg_edges();
                if (route_bias_alpha > 0.0f || base_layer_rb_alpha(il) > 0.0f || sg) {
                    l.route_bias = ggml_new_tensor_1d(meta_ctx, GGML_TYPE_F32, g.ref[0]->ne[2]);
                    ggml_format_name(l.route_bias, "moe_cache.route_bias-%d", il);
                    l.route_bias_host.assign((size_t) g.ref[0]->ne[2], sg ? -1e6f : 1.0f);
                    if (sg && !no_alloc && model.layers[il].ffn_exp_probs_b != nullptr &&
                        model.layers[il].ffn_exp_probs_b->type == GGML_TYPE_F32 &&
                        model.layers[il].ffn_exp_probs_b->ne[0] == g.ref[0]->ne[2] &&
                        ggml_is_contiguous(model.layers[il].ffn_exp_probs_b)) {
                        l.exp_probs_b_src = model.layers[il].ffn_exp_probs_b;
                        l.exp_probs_b_host.resize((size_t) g.ref[0]->ne[2]);
                        ggml_backend_tensor_get(l.exp_probs_b_src, l.exp_probs_b_host.data(), 0, ggml_nbytes(l.exp_probs_b_src));
                    }
                }
                // i474 (100% lossless Shadow40L unlock): allocate 60 KiB route_bias_sg & slot_map_dev unconditionally
                // for cached target MoE layers so GPU-only draft_mode works even in strict lossless mode (ROUTE_BIAS=0).
                const bool shadow_draft_ready = !is_draft_model && g.n_slots > 0;
                if (edge_draft || shadow_draft_ready) {
                    l.route_bias_sg = ggml_new_tensor_1d(meta_ctx, GGML_TYPE_F32, g.ref[0]->ne[2]);
                    ggml_format_name(l.route_bias_sg, "moe_cache.route_bias_sg-%d", il);
                    l.route_bias_sg_host.assign((size_t) g.ref[0]->ne[2], -1e6f);
                }
                const bool full_res_g_il = g.pinned_full || (g.n_slots >= (int32_t) g.layers.size() * (int32_t) g.ref[0]->ne[2]);
                if (sg || edge_draft || full_res_g_il || g.tid_preresolve || shadow_draft_ready) {
                    l.slot_map_dev = ggml_new_tensor_2d(meta_ctx, GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_dev, "moe_cache.slot_map_dev-%d", il);
                }
                if (skip_wt_ratio > 0.0f || ssd_async_tail || tat_ram_tau > 0.0f || adap_k_enable || phase_routing_enable || dyn_sg_enable || batch_cpu_cap > 0) {
                    l.renorm_dev = ggml_new_tensor_3d(meta_ctx, GGML_TYPE_F32, 1, std::max<int32_t>(1, (int32_t) model.hparams.n_expert_used((uint32_t) il)), 32);
                    ggml_format_name(l.renorm_dev, "moe_cache.renorm-%d", il);
                    l.renorm_host.assign((size_t) 32 * (size_t) l.renorm_dev->ne[1], 1.0f);
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    layer_of_cpu_map[l.cpu_map] = il;
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                    if (l.renorm_dev != nullptr) {
                        l.renorm_cpu = ggml_new_tensor_3d(ctx_host.get(), GGML_TYPE_F32, 1, l.renorm_dev->ne[1], 32);
                        ggml_format_name(l.renorm_cpu, "moe_cache.renorm_cpu-%d", il);
                        buf_host_size += GGML_PAD(ggml_nbytes(l.renorm_cpu), alignment_host);
                    }
                }
            }
            if (!full_res_g && sg_async_refresh && (sg_refresh_n > 0 || sg_refresh_edge_n > 0 || sg_prompt)) {
                for (int32_t il : g.layers) {
                    if (is_supergraph_layer(il)) {
                        g.sg_layers.push_back(il);
                    }
                }
                if (!g.sg_layers.empty()) {
                    const int64_t n_exp = g.ref[0]->ne[2];
                    g.sg_logits_bank = ggml_new_tensor_2d(meta_ctx, GGML_TYPE_F32, n_exp, (int64_t) g.sg_layers.size());
                    ggml_format_name(g.sg_logits_bank, "moe_cache.%zu.sg_logits_bank", ig);
                    g.sg_logits_host.resize((size_t) n_exp * g.sg_layers.size(), 0.0f);
                    for (size_t idx = 0; idx < g.sg_layers.size(); ++idx) {
                        layer & ls = layers[g.sg_layers[idx]];
                        ls.sg_logits_dev = ggml_view_2d(meta_ctx, g.sg_logits_bank, n_exp, 1, g.sg_logits_bank->nb[1], idx * g.sg_logits_bank->nb[1]);
                        ggml_format_name(ls.sg_logits_dev, "moe_cache.sg_logits-%d", g.sg_layers[idx]);
                    }
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
            if (d.meta_ctx && ggml_get_first_tensor(d.meta_ctx.get()) != nullptr) {
                d.meta_buf = llama_memory_bufs::alloc_buf(d.meta_ctx.get(), d.buft, no_alloc, "MoE cache meta");
                if (!no_alloc && d.meta_buf) {
                    ggml_backend_buffer_clear(d.meta_buf.get(), 0);
                    d.meta_buf_size = ggml_backend_buffer_get_size(d.meta_buf.get());
                }
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            // zero and unfilled slots keep a unit input scale: activations are divided by it
            for (group & g : groups) {
                for (const auto & banks : g.scale_banks) {
                    if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                        const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                        ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                    }
                }
            }

            for (const auto & [dst, src] : scalar_scales) {
                float v;
                ggml_backend_tensor_get(src, &v, 0, sizeof(v));
                ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
            }

            // Pin sg_logits_host and route_bias_host in one small host-pinned buffer so D2H/H2D never forces a sync CUDA drain
            size_t ctrl_bytes = 0;
            auto pad64 = [](size_t n) { return (n + 63) & ~size_t(63); };
            for (const group & g : groups) {
                if (!g.sg_logits_host.empty()) { ctrl_bytes += pad64(g.sg_logits_host.size() * sizeof(float)); }
                for (int32_t il : g.layers) {
                    if (!layers[il].route_bias_host.empty()) { ctrl_bytes += pad64(layers[il].route_bias_host.size() * sizeof(float)); }
                }
            }
            if (ctrl_bytes > 0) {
                sg_ctrl_pinned.reset(ggml_backend_buft_alloc_buffer(buft_host, ctrl_bytes));
            }
            if (sg_async_refresh && buft_host != nullptr) {
                const size_t want_stage = 320ULL << 20; // i277: fits 16 x 17.93 MiB = 287 MiB MXFP4 SG refresh in pinned staging
                const int sg_gpu_node = devices.empty() ? -1 : devices[0].numa_node;
                {
                    scoped_numa_preferred numa_gpu(sg_gpu_node);
                    sg_stage_pinned.reset(ggml_backend_buft_alloc_buffer(buft_host, want_stage + 4096));
                }
                if (sg_stage_pinned) {
                    uintptr_t raw = (uintptr_t) ggml_backend_buffer_get_base(sg_stage_pinned.get());
                    uintptr_t aligned = (raw + 4095) & ~uintptr_t(4095);
                    sg_stage_pinned_base = (uint8_t *) aligned;
                    sg_stage_pinned_cap  = want_stage;
                    mbind_preferred_node(sg_stage_pinned_base, sg_stage_pinned_cap, sg_gpu_node);
                }
            }
            uint8_t * ctrl_base = sg_ctrl_pinned ? (uint8_t *) ggml_backend_buffer_get_base(sg_ctrl_pinned.get()) : nullptr;
            size_t ctrl_off = 0;
            for (group & g : groups) {
                if (!g.sg_logits_host.empty()) {
                    if (ctrl_base) {
                        g.sg_logits_ptr = (float *) (ctrl_base + ctrl_off);
                        std::memcpy(g.sg_logits_ptr, g.sg_logits_host.data(), g.sg_logits_host.size() * sizeof(float));
                        ctrl_off += pad64(g.sg_logits_host.size() * sizeof(float));
                    } else {
                        g.sg_logits_ptr = g.sg_logits_host.data();
                    }
                }
                for (int32_t il : g.layers) {
                    if (!layers[il].route_bias_host.empty()) {
                        if (ctrl_base) {
                            layers[il].route_bias_ptr = (float *) (ctrl_base + ctrl_off);
                            std::memcpy(layers[il].route_bias_ptr, layers[il].route_bias_host.data(), layers[il].route_bias_host.size() * sizeof(float));
                            ctrl_off += pad64(layers[il].route_bias_host.size() * sizeof(float));
                        } else {
                            layers[il].route_bias_ptr = layers[il].route_bias_host.data();
                        }
                    }
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                    if (layers[il].route_bias != nullptr && layers[il].route_bias_ptr != nullptr) {
                        ggml_backend_tensor_set(layers[il].route_bias, layers[il].route_bias_ptr, 0, ggml_nbytes(layers[il].route_bias));
                    }
                    if (layers[il].route_bias_sg != nullptr && !layers[il].route_bias_sg_host.empty()) {
                        ggml_backend_tensor_set(layers[il].route_bias_sg, layers[il].route_bias_sg_host.data(), 0, ggml_nbytes(layers[il].route_bias_sg));
                    }
                    if (layers[il].slot_map_dev != nullptr && layers[il].slot_map != nullptr) {
                        ggml_backend_tensor_set(layers[il].slot_map_dev, layers[il].slot_map->data, 0, ggml_nbytes(layers[il].slot_map_dev));
                    }
                    if (layers[il].renorm_dev != nullptr) {
                        ggml_backend_tensor_set(layers[il].renorm_dev, layers[il].renorm_host.data(), 0, ggml_nbytes(layers[il].renorm_dev));
                        if (layers[il].renorm_cpu != nullptr && layers[il].renorm_cpu->data != nullptr) {
                            std::memcpy(layers[il].renorm_cpu->data, layers[il].renorm_host.data(), ggml_nbytes(layers[il].renorm_cpu));
                        }
                    }
                    if (g.tid_preresolve && !no_alloc) {
                        const ggml_tensor * tid = model.layers[il].ffn_gate_tid2eid;
                        if (tid != nullptr && tid->type == GGML_TYPE_I32 && ggml_is_contiguous(tid)) {
                            layers[il].tid2eid_k = (int32_t) tid->ne[0];
                            layers[il].tid2eid_v = (int32_t) tid->ne[1];
                            layers[il].tid2eid_host.resize((size_t) ggml_nelements(tid));
                            ggml_backend_tensor_get(tid, layers[il].tid2eid_host.data(), 0, ggml_nbytes(tid));
                        } else {
                            g.tid_preresolve = false;
                        }
                    }
                }
                if (g.tid_preresolve && !no_alloc) {
                    LLAMA_LOG_INFO("%s: group %td (%zu hash-routed layers, %d slots) using host-side tid2eid pre-resolution (0 splits, lossless)\n",
                        __func__, (ptrdiff_t) (&g - groups.data()), g.layers.size(), g.n_slots);
                }
            }
        }
        // Measure mmap'd host experts & available RAM BEFORE PIN_FULL preload (preload otherwise shrinks ullAvailPhys on Windows)
        size_t mapped = 0;
        size_t mapped_dyn = 0;
        if (!no_alloc) {
            const auto mappings = model.get_mappings();
            for (const layer & l : layers) {
                const bool is_pinned = (l.ig >= 0 && groups[l.ig].pinned_full);
                for (const ggml_tensor * t : l.experts) {
                    const uint8_t * data = (const uint8_t *) t->data;
                    const size_t span = llama_moe_expert_span(t);
                    const size_t payload = llama_moe_expert_bytes(t) * (size_t) t->ne[2];
                    for (const auto & m : mappings) {
                        if (data >= (const uint8_t *) m.addr && data + span <= (const uint8_t *) m.addr + m.size) {
                            mapped += payload;
                            if (!is_pinned) {
                                mapped_dyn += payload;
                            }
                            break;
                        }
                    }
                }
            }
        }
        const char * env_direct_io = getenv("LLAMA_MOE_CACHE_DIRECT_IO");
        const size_t mem_avail     = mapped > 0 ? llama_moe_cache_mem_available() : 0;
        bool direct_io = !is_draft_model && !draft_mode && mem_avail > 0 && (double) mapped_dyn > 1.2*(double) mem_avail;
        if (!is_draft_model && !draft_mode && env_direct_io != nullptr && *env_direct_io != '\0') {
            direct_io = atoi(env_direct_io) != 0;
        }
        ram_resident_dyn = !no_alloc && mapped_dyn > 0 && mem_avail > 0 &&
            (double) mapped_dyn < 0.5*(double) mem_avail && !direct_io;
        if (mapped > 0 && !no_alloc) {
            LLAMA_LOG_INFO("%s: %.2f GiB of mmap'd host experts (%.2f GiB dynamic), %.2f GiB of memory available, direct I/O %s%s\n", __func__,
                mapped/1024.0/1024.0/1024.0, mapped_dyn/1024.0/1024.0/1024.0, mem_avail/1024.0/1024.0/1024.0, direct_io ? "on" : "off",
                (!is_draft_model && !draft_mode && env_direct_io != nullptr && *env_direct_io != '\0') ? " (LLAMA_MOE_CACHE_DIRECT_IO)" : "");
        }
        if (direct_io && mapped > 0 && !no_alloc) {
            std::vector<ggml_backend_t> cache_backends;
            for (const device & d : devices) {
                if (d.host_bytes > 0) {
                    cache_backends.push_back(d.backend);
                }
            }
            reader = std::make_unique<moe_cache_reader>(model, cache_backends);
            if (reader->stages.empty()) {
                reader.reset();
            }
        }
        if (reader) {
            nvme_node = reader->nvme_node;
        }
#if defined(__linux__)
        if (nvme_node < 0 && !no_alloc && !is_draft_model) {
            const auto mappings = model.get_mappings();
            if (!mappings.empty()) {
                struct stat mst = {};
                if (stat(mappings[0].path.c_str(), &mst) == 0) {
                    nvme_node = detect_numa_node_from_dev(major(mst.st_dev), minor(mst.st_dev));
                }
            }
        }
#endif
        if (!no_alloc && !is_draft_model && (nvme_node >= 0 || (!devices.empty() && devices[0].numa_node >= 0))) {
            LLAMA_LOG_INFO("llama_moe_cache: NUMA pinning: gpu_node=%d, nvme_node=%d\n",
                devices.empty() ? -1 : devices[0].numa_node, nvme_node);
        }

        // Phase 2b: Opt-in Tier-2 NUMA-Sharded Wired multi-NUMA host RAM (LLAMA_MOE_RAM_MIB > 0)
        if (!no_alloc && !is_draft_model && !draft_mode) {
            const char * ram_env = getenv("LLAMA_MOE_RAM_MIB");
            const int64_t ram_mib = (is_draft_model || draft_mode) ? 0 : ((ram_env != nullptr && *ram_env != '\0') ? atoll(ram_env) : 0);
            if (ram_mib > 0) {
                const size_t total_ram_budget = (size_t) ram_mib << 20;
                const char * rq_env = getenv("LLAMA_MOE_RAM_QUANT");
                const int rq_mode = (rq_env && strcmp(rq_env, "q3_k") == 0) ? 1 :
                                    (rq_env && strcmp(rq_env, "q2_k_gu") == 0) ? 2 : 0;
                if (rq_mode == 1) { ggml_quantize_init(GGML_TYPE_Q3_K); }
                if (rq_mode == 2) { ggml_quantize_init(GGML_TYPE_Q2_K); ggml_quantize_init(GGML_TYPE_Q3_K); }

                bool numa_on = false;
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_MEMPOLICY)
                struct stat st_n1 = {};
                const bool has_node1 = (stat("/sys/devices/system/node/node1", &st_n1) == 0);
                const char * numa_env = getenv("LLAMA_MOE_RAM_NUMA");
                numa_on = has_node1 && (!numa_env || atoi(numa_env) != 0);
#endif
                // Prioritize exact-layer groups first so all exact anchor layers fit 100% in Tier-2 Wired RAM
                // when budget allows (-> 0 SSD reads once warm), then allocate remainder to SG groups.
                std::vector<size_t> g_budgets(groups.size(), 0);
                size_t rem_budget = total_ram_budget;
                size_t exact_hb = 0, sg_hb = 0;
                std::vector<bool> g_has_exact(groups.size(), false);
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    const group & g = groups[gi];
                    if (g.n_slots == 0 || g.pinned_full) { continue; }
                    bool any_ex = false;
                    for (int32_t il : g.layers) {
                        if (!is_supergraph_layer(il)) { any_ex = true; break; }
                    }
                    g_has_exact[gi] = any_ex;
                    if (any_ex) { exact_hb += g.host_bytes; } else { sg_hb += g.host_bytes; }
                }
                // Allocate Tier-2 Wired RAM only to groups with exact layers (Super-Graph-only groups never run on CPU
                // during decode, and skipping them prevents small leftover RAM pools from racing with async H2D).
                if (exact_hb > 0) {
                    for (size_t gi = 0; gi < groups.size(); ++gi) {
                        const group & g = groups[gi];
                        if (g.n_slots == 0 || g.pinned_full || !g_has_exact[gi]) { continue; }
                        const size_t share = (exact_hb <= total_ram_budget)
                            ? g.host_bytes
                            : (size_t) ((double) total_ram_budget * ((double) g.host_bytes / (double) exact_hb));
                        g_budgets[gi] = std::min(share, rem_budget);
                        rem_budget -= g_budgets[gi];
                    }
                }
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    group & g = groups[gi];
                    if (g.n_slots == 0 || g.pinned_full || g_budgets[gi] == 0) { continue; }
                    const size_t g_budget = g_budgets[gi];
                    const int32_t l0 = g.layers[0];
                    const int32_t n_exp = (int32_t) g.ref[0]->ne[2];

                    std::vector<ggml_type> rtypes(g.ref.size());
                    std::vector<size_t>    rslice(g.ref.size());
                    size_t bytes_per_slot = 0;
                    for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                        const ggml_tensor * t = g.ref[ip];
                        ggml_type rt = t->type;
                        if (rq_mode == 1 && (t->ne[0] % ggml_blck_size(GGML_TYPE_Q3_K) == 0)) {
                            rt = GGML_TYPE_Q3_K;
                        } else if (rq_mode == 2) {
                            const bool is_down = (t == model.layers[l0].ffn_down_exps);
                            const ggml_type cand = is_down ? GGML_TYPE_Q3_K : GGML_TYPE_Q2_K;
                            if (t->ne[0] % ggml_blck_size(cand) == 0) { rt = cand; }
                        }
                        rtypes[ip] = rt;
                        rslice[ip] = (rt == t->type) ? llama_moe_expert_bytes(t) : (ggml_row_size(rt, t->ne[0]) * (size_t) t->ne[1]);
                        bytes_per_slot += rslice[ip];
                    }
                    if (bytes_per_slot == 0) { continue; }
                    const int32_t max_ram_slots = (int32_t) g.layers.size() * n_exp;
                    const int32_t n_rs = std::min<int32_t>(max_ram_slots, (int32_t) (g_budget / bytes_per_slot));
                    if (n_rs < std::max<int32_t>(n_expert_used, 2)) {
                        LLAMA_LOG_WARN("%s: LLAMA_MOE_RAM_MIB too small for group %zu (%d slots), skipping Wired RAM tier\n", __func__, gi, n_rs);
                        continue;
                    }
                    const int32_t n_rs_alloc = n_rs + 1; // +1 safety pad slot
                    size_t total_arena = 0;
                    std::vector<size_t> bank_offs(g.ref.size(), 0);
                    for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                        bank_offs[ip] = total_arena;
                        total_arena += GGML_PAD(rslice[ip] * (size_t) n_rs_alloc, 4096);
                    }
                    void * arena = nullptr;
#if defined(__linux__)
                    bool arena_hugetlb = false;
                    size_t arena_page_sz = 4096;
                    {
                        const char * htlb_env = getenv("LLAMA_MOE_RAM_HUGETLB");
                        if (htlb_env && atoi(htlb_env) != 0) {
#if defined(MAP_HUGETLB) && defined(MAP_HUGE_SHIFT)
                            const size_t sz_1g = (total_arena + (1ULL << 30) - 1) & ~((1ULL << 30) - 1);
                            arena = mmap(nullptr, sz_1g, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (30 << MAP_HUGE_SHIFT), -1, 0);
                            if (arena != MAP_FAILED) {
                                total_arena = sz_1g;
                                arena_hugetlb = true;
                                arena_page_sz = (1ULL << 30);
                                LLAMA_LOG_INFO("%s: allocated %.1f GiB Tier-2 RAM arena with static 1 GiB hugetlbfs\n", __func__, total_arena / 1073741824.0);
                            } else {
                                const size_t sz_2m = (total_arena + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
                                arena = mmap(nullptr, sz_2m, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (21 << MAP_HUGE_SHIFT), -1, 0);
                                if (arena != MAP_FAILED) {
                                    total_arena = sz_2m;
                                    arena_hugetlb = true;
                                    arena_page_sz = (2ULL << 20);
                                    LLAMA_LOG_INFO("%s: allocated %.1f GiB Tier-2 RAM arena with static 2 MiB hugetlbfs\n", __func__, total_arena / 1073741824.0);
                                } else {
                                    arena = nullptr;
                                }
                            }
#endif
                        }
                    }
                    if (arena == nullptr) {
                        arena = mmap(nullptr, total_arena, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                        if (arena == MAP_FAILED) { arena = nullptr; }
                    }
                    if (arena != nullptr && !arena_hugetlb) {
                        // i269: Gate MADV_HUGEPAGE behind opt-in env var to avoid synchronous THP compact_zone stalls during O_DIRECT faults
                        const char * hp_env = getenv("LLAMA_MOE_RAM_HUGEPAGE");
                        if (hp_env && atoi(hp_env) != 0) {
                            madvise(arena, total_arena, MADV_HUGEPAGE);
                        }
                    }
#else
                    arena = malloc(total_arena);
#endif
                    if (arena == nullptr) {
                        LLAMA_LOG_WARN("%s: failed to allocate %.1f GiB Wired RAM arena for group %zu\n", __func__, total_arena / 1073741824.0, gi);
                        continue;
                    }

                    const int32_t n_half0 = numa_on ? (n_rs / 2) : n_rs;
                    const int32_t split_l = (int32_t) model.layers.size() / 2;
                    bool is_shard = false;
                    bool is_split_mbind = false;
                    bool is_page_stripe = false;
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_MEMPOLICY)
                    if (numa_on) {
                        const char * numa_mode = getenv("LLAMA_MOE_RAM_NUMA_MODE");
                        const char * stripe_env = getenv("LLAMA_MOE_RAM_PAGE_STRIPE");
                        const bool allow_stripe = (stripe_env == nullptr || *stripe_env == '\0' || atoi(stripe_env) != 0) &&
                            (!numa_mode || !*numa_mode || strcmp(numa_mode, "shard_bind") == 0 || strcmp(numa_mode, "stripe") == 0);
                        is_page_stripe = allow_stripe && !arena_hugetlb && arena_page_sz == 4096 && n_rs_alloc > 0;
                        for (size_t ip = 0; ip < g.ref.size() && is_page_stripe; ++ip) {
                            if ((bank_offs[ip] & 4095) != 0 || (rslice[ip] & 8191) != 0 || (g.ref[ip]->ne[1] & 63) != 0) {
                                is_page_stripe = false;
                            }
                        }
                        if (is_page_stripe) {
                            // i459 (Pillar A, 100% bit-exact): Intra-Expert Page-Striped Dual-Socket MPOL_BIND.
                            // Every AD-MXFP4 matrix slice is an exact multiple of 8192 B (e.g. 6,266,880 B = 2 * 765 * 4096 B),
                            // so lower half of EVERY expert sits on NUMA Node 0 and upper half on NUMA Node 1 -> 0% cross-UPI!
                            const char * strict_env = getenv("LLAMA_MOE_RAM_PAGE_STRIPE_STRICT");
                            const bool stripe_strict = (strict_env != nullptr && *strict_env != '\0' && atoi(strict_env) != 0);
                            size_t mbind_bind_ok = 0, mbind_pref_fb = 0;
                            unsigned long mask0 = 1UL << 0;
                            unsigned long mask1 = 1UL << 1;
                            for (size_t ip = 0; ip < g.ref.size() && is_page_stripe; ++ip) {
                                const size_t half_s = rslice[ip] / 2;
                                for (int32_t s = 0; s < n_rs_alloc && is_page_stripe; ++s) {
                                    const size_t base_s = bank_offs[ip] + (size_t) s * rslice[ip];
                                    if (base_s + rslice[ip] <= total_arena) {
                                        if (syscall(__NR_mbind, (uint8_t *) arena + base_s, half_s, MPOL_BIND, &mask0, 64, 0) == 0) {
                                            ++mbind_bind_ok;
                                        } else if (errno != ENOMEM && !stripe_strict && syscall(__NR_mbind, (uint8_t *) arena + base_s, half_s, MPOL_PREFERRED, &mask0, 64, 0) == 0) {
                                            ++mbind_pref_fb;
                                        } else {
                                            is_page_stripe = false;
                                            break;
                                        }
                                        if (syscall(__NR_mbind, (uint8_t *) arena + base_s + half_s, half_s, MPOL_BIND, &mask1, 64, 0) == 0) {
                                            ++mbind_bind_ok;
                                        } else if (errno != ENOMEM && !stripe_strict && syscall(__NR_mbind, (uint8_t *) arena + base_s + half_s, half_s, MPOL_PREFERRED, &mask1, 64, 0) == 0) {
                                            ++mbind_pref_fb;
                                        } else {
                                            is_page_stripe = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (is_page_stripe) {
                                LLAMA_LOG_INFO("%s: i459 intra-expert page-striped %d Tier-2 RAM slots (%zu projs, half=%zu B = %zu pages/node, bind_ok=%zu pref_fb=%zu) across NUMA 0/1\n",
                                    __func__, n_rs_alloc, g.ref.size(), rslice[0] / 2, (rslice[0] / 2) / 4096, mbind_bind_ok, mbind_pref_fb);
                                if (mbind_pref_fb > 0) {
                                    LLAMA_LOG_WARN("%s: %zu page-stripe mbind calls degraded MPOL_BIND -> MPOL_PREFERRED (possible cross-UPI spillover)\n", __func__, mbind_pref_fb);
                                }
                            } else {
                                LLAMA_LOG_WARN("%s: i462.1 mbind failed (ENOMEM/limit) during page-stripe setup — falling back to shard\n", __func__);
                            }
                        }
                        if (!is_page_stripe) {
                            const bool is_bind = (numa_mode && strcmp(numa_mode, "shard_bind") == 0);
                            is_shard = (!numa_mode || !*numa_mode || strcmp(numa_mode, "shard") == 0 || is_bind) && n_half0 > 0 && n_half0 < n_rs;
                            is_split_mbind = is_shard || (numa_mode && strcmp(numa_mode, "split") == 0 && n_half0 > 0 && n_half0 < n_rs);
                            if (is_split_mbind) {
                                unsigned long mask0 = 1UL << 0;
                                unsigned long mask1 = 1UL << 1;
                                const int pol = is_bind ? MPOL_BIND : MPOL_PREFERRED;
                                for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                                    const size_t b_off   = bank_offs[ip];
                                    const size_t split_b = GGML_PAD(rslice[ip] * (size_t) n_half0, 4096);
                                    const size_t full_b  = GGML_PAD(rslice[ip] * (size_t) n_rs_alloc, 4096);
                                    const size_t pmask   = arena_page_sz - 1;
                                    const size_t s0      = (b_off + pmask) & ~pmask;
                                    const size_t mid     = (b_off + split_b) & ~pmask;
                                    const size_t e1      = (b_off + full_b) & ~pmask;
                                    if (mid > s0 && mid <= total_arena) {
                                        if (syscall(__NR_mbind, (uint8_t *) arena + s0, mid - s0, pol, &mask0, 64, 0) != 0 && is_bind) {
                                            syscall(__NR_mbind, (uint8_t *) arena + s0, mid - s0, MPOL_PREFERRED, &mask0, 64, 0);
                                        }
                                    }
                                    if (e1 > mid && e1 <= total_arena) {
                                        if (syscall(__NR_mbind, (uint8_t *) arena + mid, e1 - mid, pol, &mask1, 64, 0) != 0 && is_bind) {
                                            syscall(__NR_mbind, (uint8_t *) arena + mid, e1 - mid, MPOL_PREFERRED, &mask1, 64, 0);
                                        }
                                    }
                                }
                            } else {
                                unsigned long mask01 = (1UL << 0) | (1UL << 1);
                                syscall(__NR_mbind, arena, total_arena, MPOL_INTERLEAVE, &mask01, 64, 0);
                            }
                        }
                    }
#endif
#if defined(__linux__)
                    {
                        const char * hp_env = getenv("LLAMA_MOE_RAM_HUGEPAGE");
#ifdef MADV_NOHUGEPAGE
                        if (!arena_hugetlb && !(hp_env && atoi(hp_env) != 0)) {
                            madvise(arena, total_arena, MADV_NOHUGEPAGE);
                        }
#endif
#ifdef MADV_POPULATE_WRITE
                        // i277/i280.1: Pre-fault 4K pages after mbind; bail cleanly on ENOMEM
                        if (madvise(arena, total_arena, MADV_POPULATE_WRITE) != 0 && errno == ENOMEM) {
                            LLAMA_LOG_WARN("%s: MADV_POPULATE_WRITE ENOMEM for %.1f GiB Wired RAM group %zu, skipping\n",
                                __func__, total_arena / 1073741824.0, gi);
                            munmap(arena, total_arena);
                            continue;
                        }
#endif
                    }
#endif
                    ggml_init_params rparams = {
                        /*.mem_size   =*/ (g.ref.size() + 1) * ggml_tensor_overhead() + 1024,
                        /*.mem_buffer =*/ nullptr,
                        /*.no_alloc   =*/ true,
                    };
                    g.ram.ctx.reset(ggml_init(rparams));
                    g.ram.buf.reset(ggml_backend_cpu_buffer_from_ptr(arena, total_arena));
                    ggml_backend_buffer_set_usage(g.ram.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    g.ram.arena      = arena;
                    g.ram.arena_size = total_arena;
                    g.ram.n_slots    = n_rs;
                    g.ram.anchor_mask = &ssd_anchor_mask;
                    if (!draft_mode) {
                        am_evict.init((int32_t) layers.size(), n_exp);
                        g.ram.am_evict = &am_evict;
                    }
                    g.ram.n_half0    = n_half0;
                    g.ram.split_layer = split_l;
                    g.ram.n_expert   = n_exp;
                    g.ram.numa       = numa_on;
                    g.ram.numa_shard = is_shard;
                    g.ram.types      = rtypes;
                    g.ram.key_of.assign(n_rs, -1);
                    g.ram.ref_bit.assign(n_rs, 0);
                    g.ram.pinned_gen.assign(n_rs, 0);
                    g.ram.dma_pin_cnt.assign(n_rs, 0);
                    g.ram.inflight = std::make_unique<std::atomic<uint8_t>[]>(n_rs);
                    for (int32_t s = 0; s < n_rs; ++s) {
                        g.ram.inflight[s].store(0, std::memory_order_relaxed);
                    }
                    const int32_t ig_cb = (int32_t) gi;
                    g.ram.on_wait_inflight = [this, ig_cb](int32_t rs) {
                        this->ram_warm_boost(ig_cb, rs);
                    };
                    g.ram.slot_of.assign(model.layers.size(), std::vector<int32_t>(n_exp, -1));
                    g.ram.n_layer_slots.assign(model.layers.size(), 0);
                    g.ram.free_list[0].reserve(n_half0);
                    for (int32_t s = n_half0 - 1; s >= 0; --s) { g.ram.free_list[0].push_back(s); }
                    if (numa_on && n_half0 < n_rs) {
                        g.ram.free_list[1].reserve(n_rs - n_half0);
                        for (int32_t s = n_rs - 1; s >= n_half0; --s) { g.ram.free_list[1].push_back(s); }
                    }
                    g.ram.clock_hand[0] = 0;
                    g.ram.clock_hand[1] = n_half0;

                    g.ram.banks.resize(g.ref.size(), nullptr);
                    for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                        const ggml_tensor * t = g.ref[ip];
                        ggml_tensor * rb = ggml_new_tensor_3d(g.ram.ctx.get(), rtypes[ip], t->ne[0], t->ne[1], n_rs_alloc);
                        ggml_format_name(rb, is_page_stripe ? "moe_ram_p.%zu.%s" : (is_shard ? "moe_ram_s.%zu.%s" : "moe_ram.%zu.%s"), gi, t->name);
                        rb->buffer = g.ram.buf.get();
                        rb->data   = (uint8_t *) arena + bank_offs[ip];
                        g.ram.banks[ip] = rb;
                        ram_bank_group[rb] = &g;
                    }
                    for (int32_t il : g.layers) {
                        for (size_t ip = 0; ip < layers[il].experts.size(); ++ip) {
                            auto itb = bindings.find(layers[il].experts[ip]);
                            if (itb != bindings.end()) {
                                itb->second.ram_bank = g.ram.banks[ip];
                            }
                        }
                    }
                    LLAMA_LOG_INFO("llama_moe_cache: Tier-2 Wired RAM group %zu: %.2f GiB (%d slots, %s, quant=%s)\n",
                        gi, total_arena / 1073741824.0, n_rs,
                        is_page_stripe ? "NUMA Node0/Node1 intra-expert page-striped" : (is_shard ? "NUMA Node0/Node1 intra-layer sharded" : (numa_on ? (is_split_mbind ? "NUMA layer-split" : "NUMA interleaved") : "unified")),
                        rq_mode == 1 ? "q3_k" : (rq_mode == 2 ? "q2_k_gu" : "native"));

#if defined(__linux__)
                    // i415: In-arena SoA pinned DMA registration (0 extra host RSS, bypasses staging memcpy on hot turnover frontier)
                    {
                        const char * pin_env = getenv("LLAMA_MOE_RAM_PIN_DMA");
                        const bool pin_on = (pin_env == nullptr || *pin_env == '\0' || atoi(pin_env) != 0);
                        using hip_reg_fn = int (*)(void *, size_t, unsigned int);
                        auto hip_reg = pin_on ? reinterpret_cast<hip_reg_fn>(dlsym(RTLD_DEFAULT, "hipHostRegister")) : nullptr;
                        if (hip_reg != nullptr) {
                            auto read_u64 = [](const char * path, uint64_t def) -> uint64_t {
                                FILE * f = fopen(path, "r");
                                if (!f) return def;
                                unsigned long long v = def;
                                if (fscanf(f, "%llu", &v) != 1) v = def;
                                fclose(f);
                                return (uint64_t) v;
                            };
                            // i475.4: Gate full-arena hipHostRegister behind LLAMA_MOE_RAM_PIN_FULL=1 (default 0: safe GPU-local NUMA-0 pinning, zero Engram/page-cache starvation)
                            const char * pin_full_env = getenv("LLAMA_MOE_RAM_PIN_FULL");
                            const bool pin_full_req = (pin_full_env != nullptr && *pin_full_env != '\0' && atoi(pin_full_env) != 0);
                            const uint64_t ttm_lim = read_u64("/sys/module/ttm/parameters/pages_limit", UINT64_MAX);
                            const uint64_t numa_bal = read_u64("/proc/sys/kernel/numa_balancing", 1ULL);
                            constexpr unsigned int kHipHostRegisterMapped = 0x03u; // hipHostRegisterPortable | hipHostRegisterMapped
                            const int gpu_node = devices[g.id].numa_node;
                            size_t pinned_tot = 0;
                            bool full_pinned = false;
                            if (pin_full_req && ttm_lim >= 18874368ULL && numa_bal == 0 && hip_reg(arena, total_arena, kHipHostRegisterMapped) == 0) {
                                g.ram.pinned_dma_regs.push_back({ arena, total_arena });
                                devices[g.id].ram_ring.pinned_spans.push_back({ (const uint8_t *) arena, (const uint8_t *) arena + total_arena });
                                pinned_tot = total_arena;
                                full_pinned = true;
                            } else {
                                // Fallback safe mode: register GPU-local NUMA node spans (avoids remote-QPI direct DMA stalls)
                                const int32_t n_pin_half = std::min<int32_t>(114, std::min(n_half0, std::max(1, n_rs - n_half0)));
                                const bool pin_n0 = (gpu_node <= 0 || !numa_on);
                                const bool pin_n1 = (gpu_node == 1 && numa_on && n_half0 > 0 && n_half0 + n_pin_half <= n_rs);
                                for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                                    const size_t span_b = (size_t) n_pin_half * rslice[ip];
                                    if (span_b == 0 || (span_b & 4095ULL) != 0) { continue; }
                                    if (pin_n0) {
                                        uint8_t * p0 = (uint8_t *) arena + bank_offs[ip];
                                        if (hip_reg(p0, span_b, kHipHostRegisterMapped) == 0) {
                                            g.ram.pinned_dma_regs.push_back({ p0, span_b });
                                            devices[g.id].ram_ring.pinned_spans.push_back({ p0, p0 + span_b });
                                            pinned_tot += span_b;
                                        }
                                    }
                                    if (pin_n1) {
                                        uint8_t * p1 = (uint8_t *) arena + bank_offs[ip] + (size_t) n_half0 * rslice[ip];
                                        if (((uintptr_t) p1 & 4095ULL) == 0 && hip_reg(p1, span_b, kHipHostRegisterMapped) == 0) {
                                            g.ram.pinned_dma_regs.push_back({ p1, span_b });
                                            devices[g.id].ram_ring.pinned_spans.push_back({ p1, p1 + span_b });
                                            pinned_tot += span_b;
                                        }
                                    }
                                }
                            }
                            if (pinned_tot > 0) {
                                LLAMA_LOG_INFO("llama_moe_cache: i415 in-arena pinned DMA: %.2f GiB (%zu spans, full=%d, ttm_lim=%llu, numa_bal=%llu)\n",
                                    pinned_tot / 1073741824.0, g.ram.pinned_dma_regs.size(), full_pinned ? 1 : 0,
                                    (unsigned long long) ttm_lim, (unsigned long long) numa_bal);
                            }
                        }
                    }
#endif
                }
            }
            for (const group & g : groups) {
                if (g.ram.active() && !devices[g.id].ram_ring.ready()) {
                    devices[g.id].ram_ring.init(devices[g.id].backend, devices[g.id].numa_node);
                }
                if (g.ram.active() && tideway_d2h && !devices[g.id].d2h_ring.ready()) {
                    devices[g.id].d2h_ring.init(devices[g.id].backend, devices[g.id].numa_node);
                }
            }
        }
        if (!no_alloc && is_draft_model && dspark_ram_ring) {
            for (const group & g : groups) {
                if (g.n_slots > 0 && !devices[g.id].ram_ring.ready()) {
                    devices[g.id].ram_ring.init(devices[g.id].backend, devices[g.id].numa_node);
                }
            }
        }

        if (!no_alloc) {
            for (group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                if (g.pinned_full && g.n_slots >= (int32_t) g.layers.size() * (int32_t) g.ref[0]->ne[2]) {
                    const int32_t n_exp = (int32_t) g.ref[0]->ne[2];
                    int32_t slot = 0;
                    std::vector<moe_cache_reader::range> preload_ranges;
                    llama_memory_ranges evict_mr;
                    for (int32_t il : g.layers) {
                        layer & l = layers[il];
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            const ggml_tensor * w = l.experts[ip];
                            ggml_tensor * bank = g.banks[ip];
                            const size_t exp_sz = llama_moe_expert_bytes(w);
                            const bool need_wht32 = (bank->flags & GGML_TENSOR_FLAG_WHT32) != 0;
                            if ((bank->type != w->type || need_wht32) && devices[g.id].requant_fn && is_gpu_requant_pair(bank->type, w->type)) {
                                const size_t dst_sz = bank->nb[2];
                                const int64_t nelem = w->ne[0] * w->ne[1];
                                std::vector<uint8_t> tmp(exp_sz);
                                for (int32_t e = 0; e < n_exp; ++e) {
                                    const uint8_t * s = (const uint8_t *) w->data + (size_t) e * w->nb[2];
                                    const uint8_t * src_p = (reader && reader->ok && reader->read_to_host(s, exp_sz, tmp.data())) ? tmp.data() : s;
                                    devices[g.id].requant_fn(devices[g.id].backend, bank, src_p, (size_t) (slot + e) * dst_sz, (int) w->type, exp_sz, nelem);
                                }
                                if (!(reader && reader->ok)) {
                                    evict_mr.push_back({ (const uint8_t *) w->data, llama_moe_expert_span(w) });
                                }
                            } else if (bank->type != w->type || need_wht32) {
                                const size_t dst_sz = bank->nb[2];
                                const int64_t ncols = w->ne[0];
                                const int64_t nrows = w->ne[1];
                                const auto * traits = ggml_get_type_traits(w->type);
                                std::vector<uint8_t> tmp(exp_sz);
                                std::vector<float> f32_buf((size_t) ncols * (size_t) nrows);
                                std::vector<uint8_t> q_buf(dst_sz);
                                for (int32_t e = 0; e < n_exp; ++e) {
                                    const uint8_t * s = (const uint8_t *) w->data + (size_t) e * w->nb[2];
                                    const uint8_t * src_p = (reader && reader->ok && reader->read_to_host(s, exp_sz, tmp.data())) ? tmp.data() : s;
                                    traits->to_float(src_p, f32_buf.data(), ncols * nrows);
                                    if (need_wht32) {
                                        wht32_f32_inplace(f32_buf.data(), ncols * nrows);
                                    }
                                    ggml_quantize_chunk(bank->type, f32_buf.data(), q_buf.data(), 0, nrows, ncols, nullptr);
                                    ggml_backend_tensor_set(bank, q_buf.data(), (size_t) (slot + e) * dst_sz, dst_sz);
                                }
                                if (!(reader && reader->ok)) {
                                    evict_mr.push_back({ (const uint8_t *) w->data, llama_moe_expert_span(w) });
                                }
                            } else if (reader && reader->ok) {
                                if (w->nb[2] == exp_sz) {
                                    preload_ranges.push_back({ bank, (size_t) slot * exp_sz, (const uint8_t *) w->data, (size_t) n_exp * exp_sz });
                                } else {
                                    for (int32_t e = 0; e < n_exp; ++e) {
                                        preload_ranges.push_back({ bank, (size_t) (slot + e) * exp_sz, (const uint8_t *) w->data + (size_t) e * w->nb[2], exp_sz });
                                    }
                                }
                            } else {
                                if (w->nb[2] == exp_sz) {
                                    ggml_backend_tensor_set(bank, w->data, (size_t) slot * exp_sz, (size_t) n_exp * exp_sz);
                                } else {
                                    for (int32_t e = 0; e < n_exp; ++e) {
                                        ggml_backend_tensor_set(bank, (const uint8_t *) w->data + (size_t) e * w->nb[2], (size_t) (slot + e) * exp_sz, exp_sz);
                                    }
                                }
                                evict_mr.push_back({ (const uint8_t *) w->data, llama_moe_expert_span(w) });
                            }
                            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                                if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                                    const int64_t rows = g.scale_rows[ip][k];
                                    const size_t sc_sz = (size_t) rows * sizeof(float);
                                    ggml_backend_tensor_set(scale_bank, l.scales[ip][k].data(), (size_t) slot * sc_sz, (size_t) n_exp * sc_sz);
                                }
                            }
                        }
                        int32_t * slots = g.lru.slot_map[il];
                        for (int32_t e = 0; e < n_exp; ++e) {
                            slots[e] = slot + e;
                        }
                        if (l.slot_map_dev != nullptr && (draft_mode || is_supergraph_layer(il) || has_sg_edges() || g.pinned_full || g.tid_preresolve)) {
                            ggml_backend_tensor_set(l.slot_map_dev, slots, 0, ggml_nbytes(l.slot_map_dev));
                        }
                        slot += n_exp;
                    }
                    if (!preload_ranges.empty()) {
                        reader->upload(devices[g.id].backend, preload_ranges);
                        ggml_backend_synchronize(devices[g.id].backend);
                    }
                    if (!evict_mr.empty() && evict_enabled) {
                        llama_evict(evict_mr);
                    }
                    g.lru.n_filled = slot;
                    LLAMA_LOG_INFO("llama_moe_cache: pinned %zu layers (%d slots) 100%% resident in VRAM (0 splits, lossless)\n",
                        g.layers.size(), slot);
                } else if (g.tid_preresolve && g.n_slots > 0) {
                    const bool tid_ram_en = [] {
                        const char * v = getenv("LLAMA_MOE_CACHE_TID_RAM");
                        return !v || !*v || atoi(v) != 0;
                    }();
                    if (tid_ram_en) {
                        size_t total_ram = 0;
                        bool type_match = true;
                        for (int32_t il : g.layers) {
                            const layer & l = layers[il];
                            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                if (g.banks[ip]->type != l.experts[ip]->type) { type_match = false; break; }
                                total_ram += ggml_nbytes(l.experts[ip]);
                            }
                            if (!type_match) { break; }
                        }
                        if (type_match && total_ram > 0 && total_ram <= (12ULL << 30)) {
                            g.tid_ram_buf.resize(total_ram);
                            g.tid_ram_off.clear();
                            size_t off = 0;
                            llama_memory_ranges evict_mr;
                            for (int32_t il : g.layers) {
                                const layer & l = layers[il];
                                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                    const ggml_tensor * w = l.experts[ip];
                                    const size_t nb = ggml_nbytes(w);
                                    g.tid_ram_off.push_back(off);
                                    std::memcpy(g.tid_ram_buf.data() + off, w->data, nb);
                                    evict_mr.push_back({ (const uint8_t *) w->data, nb });
                                    off += nb;
                                }
                            }
                            if (!evict_mr.empty() && evict_enabled) {
                                llama_evict(evict_mr);
                            }
                            LLAMA_LOG_INFO("llama_moe_cache: pinned %zu hash layers (%.2f GiB) in host RAM + %d VRAM hot slots (0 splits, 0 SSD reads)\n",
                                g.layers.size(), (double) total_ram / (double) (1ULL << 30), g.n_slots);
                        }
                    }
                }
            }
        }

        // i473 (100% lossless O_DIRECT + fadvise(DONTNEED) duplicate page-cache reclaim):
        // Drop OS page cache on expert GGUF shards so Tier-2 RAM can safely expand from 52 -> 64+ GiB inside 84G cgroup.
#ifdef __linux__
        if (reader != nullptr && reader->ok && !is_draft_model) {
            static const bool fadvise_on = [] {
                const char * v = getenv("LLAMA_MOE_FADVISE_DONTNEED");
                return v == nullptr || atoi(v) != 0;
            }();
            if (fadvise_on && !reader->files.empty()) {
                size_t reclaimed_b = 0;
                for (const auto & rf : reader->files) {
                    if (rf.fd >= 0 && rf.size > 0) {
                        (void) posix_fadvise(rf.fd, 0, 0, POSIX_FADV_DONTNEED);
                        reclaimed_b += rf.size;
                    }
                }
                LLAMA_LOG_INFO("i473 O_DIRECT+fadvise(DONTNEED): reclaimed duplicate page cache across %zu shards (%.1f GiB mapped)\n",
                    reader->files.size(), (double) reclaimed_b / (double) (1ULL << 30));
            }
        }
#endif

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
        if (!no_alloc && adap_alloc_enable && !is_draft_model) {
            size_t n_adap_groups = 0;
            for (const group & g : groups) {
                if (g.lru.adap_alloc) { n_adap_groups++; }
            }
            if (n_adap_groups > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: i303 AdapMoE online non-uniform VRAM allocation ON "
                    "(groups=%zu, min_slots=%d, max_slots=%d, window=%d)\n",
                    n_adap_groups, adap_alloc_min_slots, adap_alloc_max_slots, adap_alloc_window);
            }
        }
        if (!no_alloc && phase_routing_enable && !is_draft_model) {
            LLAMA_LOG_INFO("llama_moe_cache: i307 Dynamic Phase Routing ON "
                "(think_rb_scale=%.2f, ans_rb_scale=%.2f, code_rb_scale=%.2f)\n",
                phase_think_rb_scale, phase_ans_rb_scale, phase_ans_rb_scale * 0.75f);
        }
        if (!no_alloc && dyn_sg_enable && !is_draft_model) {
            LLAMA_LOG_INFO("llama_moe_cache: i308 Dynamic Zero-Sync SG ON "
                "(thresh=%.3f, demote=%.3f, window=%d)\n",
                dyn_sg_thresh, 0.94f, adap_alloc_window);
        }
        if (!no_alloc) {
            init_direct();
            init_defer();
            if (!is_draft_model) {
                if (const char * path = getenv("LLAMA_MOE_CACHE_PROFILE_IN"); path != nullptr && *path != '\0') {
                    prefill(path);
                }
            }
            if (mmid_set_ram_hook && !ram_bank_group.empty()) {
                mmid_set_ram_hook(&impl::ram_hook_is_inflight, &impl::ram_hook_wait_slots, this);
                ram_hook_registered = true;
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(llama_moe_expert_bytes(t));
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    static bool read_profile(const char * path, uint32_t n_layer, uint32_t n_expert, std::vector<uint32_t> & cnt) {
        FILE * f = fopen(path, "rb");
        if (f == nullptr) {
            return false;
        }
        char magic[4];
        uint32_t nl = 0, ne = 0;
        bool ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "MCP1", 4) == 0 &&
                  fread(&nl, sizeof(nl), 1, f) == 1 && fread(&ne, sizeof(ne), 1, f) == 1 && nl == n_layer && ne == n_expert;
        if (ok) {
            cnt.assign((size_t) nl*ne, 0);
            ok = fread(cnt.data(), sizeof(uint32_t), cnt.size(), f) == cnt.size();
        }
        fclose(f);
        return ok;
    }

    void save_profile(const char * path) const {
        std::vector<uint32_t> cnt;
        if (!read_profile(path, (uint32_t) layers.size(), (uint32_t) n_expert_model, cnt)) {
            cnt.assign(prof.size(), 0);
        }
        uint64_t added = 0;
        for (size_t i = 0; i < prof.size(); ++i) {
            cnt[i] += prof[i];
            added  += prof[i];
        }
        if (added == 0) {
            return;
        }
        const std::string tmp = std::string(path) + ".tmp";
        FILE * f = fopen(tmp.c_str(), "wb");
        if (f == nullptr) {
            LLAMA_LOG_WARN("llama_moe_cache: cannot write the profile %s\n", tmp.c_str());
            return;
        }
        const uint32_t hdr[2] = { (uint32_t) layers.size(), (uint32_t) n_expert_model };
        const bool ok = fwrite("MCP1", 1, 4, f) == 4 && fwrite(hdr, sizeof(uint32_t), 2, f) == 2 &&
                        fwrite(cnt.data(), sizeof(uint32_t), cnt.size(), f) == cnt.size();
        fclose(f);
        if (ok) {
            std::remove(path);
            std::rename(tmp.c_str(), path);
            LLAMA_LOG_INFO("llama_moe_cache: profile %s: +%llu expert uses\n", path, (unsigned long long) added);
        }
    }

    void sync_route_bias(int32_t il) {
        if (il < 0 || il >= (int32_t) layers.size()) { return; }
        layer & l = layers[il];
        if ((l.route_bias == nullptr && l.route_bias_sg == nullptr && l.slot_map_dev == nullptr) || l.ig < 0) { return; }
        if (l.slot_map == nullptr || l.slot_map->data == nullptr) { return; }
        const group & g = groups[l.ig];
        const int32_t * slots = (const int32_t *) l.slot_map->data;
        const size_t ne = (size_t) l.slot_map->ne[1];
        const bool sg = is_supergraph_layer(il);
        if (l.route_bias != nullptr) {
            const float eff_vram_alpha = layer_rb_alpha(il);
            const float hi = sg ? 0.0f : (1.0f + eff_vram_alpha);
            const float lo = sg ? -1024.0f : 1.0f;
            // i393 (Survivor 3A): 3-tier VRAM > RAM > SSD bias (strictly < VRAM bias, 0 on anchor/zero/lossless layers)
            const float hi_ram = (!sg && !is_draft_model && !exact_recovery_mode && ram_rb_alpha > 0.0f && eff_vram_alpha > 0.0f && g.ram.active())
                ? (1.0f + std::min(ram_rb_alpha, eff_vram_alpha * 0.90f))
                : lo;
            const bool has_exp_b = sg && l.exp_probs_b_host.size() == ne;
            // Use pageable route_bias_host so cudaMemcpyAsync stages before returning (prevents pinned reuse race)
            float * rb = l.route_bias_host.data();
            bool changed = false;
            for (size_t e = 0; e < ne; ++e) {
                const float eb = has_exp_b ? l.exp_probs_b_host[e] : 0.0f;
                float v;
                if (slots[e] < g.n_slots) {
                    v = has_exp_b ? eb : hi;
                } else if (!sg && hi_ram > lo && g.ram.lookup(il, (int32_t) e) >= 0) {
                    v = hi_ram;
                } else {
                    v = has_exp_b ? (lo + eb) : lo;
                }
                if (rb[e] != v) {
                    rb[e] = v;
                    changed = true;
                }
            }
            if (changed) {
                set_meta_async(backend(il), l.route_bias, rb, ggml_nbytes(l.route_bias));
            }
        }
        if (l.route_bias_sg != nullptr && (draft_mode || has_sg_edges())) {
            bool sg_changed = false;
            for (size_t e = 0; e < l.route_bias_sg_host.size(); ++e) {
                const float v = slots[e] < g.n_slots ? 0.0f : -1e6f;
                if (l.route_bias_sg_host[e] != v) {
                    l.route_bias_sg_host[e] = v;
                    sg_changed = true;
                }
            }
            if (sg_changed) {
                set_meta_async(backend(il), l.route_bias_sg, l.route_bias_sg_host.data(), ggml_nbytes(l.route_bias_sg));
            }
        }
        if (l.slot_map_dev != nullptr && (draft_mode || is_supergraph_layer(il) || has_sg_edges() || g.pinned_full || g.tid_preresolve)) {
            // Dirty-only flush from pageable shadow so async H2D cannot race with pinned slot_map mutations
            const size_t nb = ggml_nbytes(l.slot_map_dev);
            if (l.slot_map_dev_shadow.size() != ne || std::memcmp(l.slot_map_dev_shadow.data(), slots, nb) != 0) {
                l.slot_map_dev_shadow.assign(slots, slots + ne);
                set_meta_async(backend(il), l.slot_map_dev, l.slot_map_dev_shadow.data(), nb);
            }
        }
    }

    void update_dyn_sg_window(const group & g) {
        if (!dyn_sg_enable || is_draft_model) {
            return;
        }
        if (exact_recovery_mode || route_profile == 2) {
            demote_all_dyn_sg();
            return;
        }
        for (int32_t il : g.layers) {
            if (il < 0 || il >= (int32_t) dyn_sg_active.size()) {
                continue;
            }
            const bool is_anchor = il < (int32_t) ssd_anchor_mask.size() && ssd_anchor_mask[il] != 0;
            if (is_anchor || is_supergraph_layer(il)) {
                dyn_sg_active[il]      = 0;
                dyn_sg_high_streak[il] = 0;
                continue;
            }
            const uint64_t tot = g.lru.hit_cnt[il] + g.lru.miss_cnt[il];
            if (tot == 0) {
                continue;
            }
            const double hit_rate = (double) g.lru.hit_cnt[il] / (double) tot;
            if (hit_rate < std::max(0.50, (double) dyn_sg_thresh - 0.04)) {
                if (dyn_sg_active[il] != 0) {
                    dyn_sg_active[il] = 0;
                    dyn_sg_demotions++;
                }
                dyn_sg_high_streak[il] = 0;
            } else if (hit_rate >= (double) dyn_sg_thresh) {
                if (dyn_sg_high_streak[il] < 255) {
                    dyn_sg_high_streak[il]++;
                }
                if (dyn_sg_high_streak[il] >= 2 && dyn_sg_active[il] == 0) {
                    dyn_sg_active[il] = 1;
                    dyn_sg_promotions++;
                    if (dyn_sg_ever_promoted[il] == 0) {
                        dyn_sg_ever_promoted[il] = 1;
                        dyn_sg_promoted_layers++;
                    }
                }
            } else {
                dyn_sg_high_streak[il] = 0;
            }
        }
    }

    void apply_route_profile(bool sync_gpu = true) {
        if (is_draft_model) {
            return;
        }
        if (exact_recovery_mode) {
            adap_k_enable     = false;
            ssd_async_tail    = false;
            ssd_skip_min_rank = std::max(base_ssd_skip_min_rank, 5);
        } else if (phase_routing_enable) {
            if (route_profile == 1) {
                adap_k_enable     = base_adap_k_enable;
                ssd_async_tail    = base_ssd_async_tail;
                ssd_skip_min_rank = conf_routing_enable ? std::min(base_ssd_skip_min_rank, 3) : base_ssd_skip_min_rank;
            } else if (route_profile == 2) {
                adap_k_enable     = false;
                ssd_async_tail    = base_ssd_async_tail;
                ssd_skip_min_rank = base_ssd_skip_min_rank;
            } else {
                adap_k_enable     = false;
                ssd_async_tail    = base_ssd_async_tail;
                ssd_skip_min_rank = conf_routing_enable ? std::max(base_ssd_skip_min_rank, 5) : base_ssd_skip_min_rank;
            }
        } else {
            adap_k_enable     = base_adap_k_enable;
            ssd_async_tail    = base_ssd_async_tail;
            ssd_skip_min_rank = base_ssd_skip_min_rank;
        }
        if (exact_recovery_mode || (phase_routing_enable && route_profile == 2)) {
            demote_all_dyn_sg();
        }
        if (!sync_gpu) {
            return;
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig >= 0 && layers[il].route_bias != nullptr && !is_supergraph_layer((int32_t) il)) {
                sync_route_bias((int32_t) il);
            }
        }
    }

    // Host-side pre-launch tid2eid resolution: for hash-routed groups (ffn_gate_tid2eid != nullptr) that did not
    // full-pin, resolve every selected expert from input token IDs before graph execution, stage misses via Direct I/O
    // or async H2D, and flush slot_map_dev so build_lookup runs with 0 GPU->CPU splits and 100% lossless exact experts.
    bool resolve_tid_groups(int64_t n_tokens, const int32_t * tokens) {
        bool topo_changed = false;
        std::vector<int32_t> layer_ids;
        for (group & g : groups) {
            if (!g.tid_preresolve || g.n_slots <= 0) {
                continue;
            }
            const bool prev_active = g.tid_preresolved_active;
            g.tid_preresolved_active = false;
            if (tokens == nullptr || n_tokens <= 0 || n_tokens > supergraph_max_tok) {
                if (prev_active) { topo_changed = true; }
                continue;
            }
            // Cross-layer hit-pin pre-pass: pin all already-resident experts needed by any layer in g for this ubatch
            // so planning an earlier layer cannot evict an expert needed by a later layer in the same group.
            size_t total_needed = 0;
            bool ok = true;
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                if (l.tid2eid_k <= 0 || l.tid2eid_v <= 0 || l.tid2eid_host.empty() || l.slot_map_dev == nullptr) {
                    ok = false;
                    break;
                }
                const int32_t * slots = g.lru.slot_map[il];
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const int32_t tok = tokens[t];
                    if (tok < 0 || tok >= l.tid2eid_v) {
                        ok = false;
                        break;
                    }
                    const int32_t * row = l.tid2eid_host.data() + (size_t) tok * (size_t) l.tid2eid_k;
                    for (int32_t k = 0; k < l.tid2eid_k; ++k) {
                        const int32_t e = row[k];
                        if (e < 0 || e >= n_expert_model) {
                            ok = false;
                            break;
                        }
                        const int32_t s = slots[e];
                        if (s >= 0 && s < g.n_slots) {
                            g.lru.fill_gen[s] = g.lru.batch_gen;
                        }
                    }
                    if (!ok) { break; }
                }
                if (!ok) { break; }
                total_needed += (size_t) n_tokens * (size_t) l.tid2eid_k;
            }
            if (!ok || (int32_t) total_needed > g.n_slots) {
                if (prev_active) { topo_changed = true; }
                continue;
            }
            ggml_backend_t dev_backend = devices[g.id].backend;
            const bool use_ram = !g.tid_ram_buf.empty();
            const bool use_dio = !use_ram && (reader != nullptr && reader->ok);
            uploads.clear();
            bool all_planned = true;
            for (size_t li = 0; li < g.layers.size(); ++li) {
                const int32_t il = g.layers[li];
                layer & l = layers[il];
                layer_ids.resize((size_t) n_tokens * (size_t) l.tid2eid_k);
                for (int64_t t = 0; t < n_tokens; ++t) {
                    const int32_t * row = l.tid2eid_host.data() + (size_t) tokens[t] * (size_t) l.tid2eid_k;
                    std::memcpy(layer_ids.data() + (size_t) t * (size_t) l.tid2eid_k, row, (size_t) l.tid2eid_k * sizeof(int32_t));
                }
                // i431 + i431.1: Safety fallback BEFORE g.lru.plan() if copy() runs without a preceding begin_decode_step()
        if (!g.deferred_h2d.empty() && g.deferred_h2d_tok != tok_gen) {
            commit_deferred_h2d_group(g, /*host_sync=*/ false);
        }

        size_t n_hit = 0;
                auto no_cpu = [](size_t) -> size_t { return 0; };
                if (!g.lru.plan(il, layer_ids.data(), layer_ids.size(), n_tokens, l.tid2eid_k, 0, no_cpu, fills, cpu, n_hit, /*strict_batch=*/true)) {
                    all_planned = false;
                    break;
                }
                stats_small.hits   += n_hit;
                stats_small.misses += fills.size();
                if (!fills.empty()) {
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const ggml_tensor * w = l.experts[ip];
                        ggml_tensor * bank = g.banks[ip];
                        const size_t expert_size = llama_moe_expert_bytes(w);
                        const size_t src_stride = use_ram ? expert_size : w->nb[2];
                        const uint8_t * base_ptr = use_ram
                            ? (g.tid_ram_buf.data() + g.tid_ram_off[li * l.experts.size() + ip])
                            : (const uint8_t *) w->data;
                        for (size_t i = 0; i < fills.size();) {
                            size_t n = 1;
                            while (i + n < fills.size() && src_stride == expert_size && bank->nb[2] == expert_size &&
                                   fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                                n++;
                            }
                            const uint8_t * src = base_ptr + (size_t) fills[i].expert * src_stride;
                            if (use_dio) {
                                uploads.push_back({ bank, (size_t) fills[i].slot * bank->nb[2], src, n * expert_size });
                            } else {
                                ggml_backend_tensor_set_async(dev_backend, bank, src, (size_t) fills[i].slot * bank->nb[2], n * expert_size);
                            }
                            stats_small.bytes += n * expert_size;
                            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                                if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                                    const int64_t rows = g.scale_rows[ip][k];
                                    const size_t scale_size = (size_t) rows * sizeof(float);
                                    ggml_backend_tensor_set_async(dev_backend, scale_bank,
                                        l.scales[ip][k].data() + (size_t) fills[i].expert * (size_t) rows,
                                        (size_t) fills[i].slot * scale_size, n * scale_size);
                                    stats_small.bytes += n * scale_size;
                                }
                            }
                            i += n;
                        }
                    }
                }
            }
            if (!uploads.empty()) {
                reader->upload(dev_backend, uploads);
                uploads.clear();
            }
            if (all_planned) {
                for (int32_t il : g.layers) {
                    sync_route_bias(il);
                }
                g.tid_preresolved_active = true;
            }
            if (g.tid_preresolved_active != prev_active) {
                topo_changed = true;
            }
        }
        return topo_changed;
    }

    // fill each group's slots with its most used experts of the profile, then warm RAM with the next most used ones
    void prefill(const char * path) {
        std::vector<uint32_t> cnt;
        if (!read_profile(path, (uint32_t) layers.size(), (uint32_t) n_expert_model, cnt)) {
            LLAMA_LOG_WARN("llama_moe_cache: no usable profile %s, not prefilling\n", path);
            return;
        }
        const int64_t t_start = ggml_time_us();

        // seed the CRF of every profiled expert with its steady-state value for its use frequency, so the prefilled slots
        // rank by profile (classes by count) instead of all starting at CRF 1 in class 0, and profiled misses outrank one-offs
        const float crf_max = 1.0f/(1.0f - std::exp2(-1.0f/moe_cache_lru::crf_half_life));
        for (group & g : groups) {
            if (g.n_slots == 0 || g.pinned_full) {
                continue;
            }
            for (int32_t il : g.layers) {
                uint64_t sum = 0;
                for (int32_t e = 0; e < n_expert_model; ++e) {
                    sum += cnt[(size_t) il*n_expert_model + e];
                }
                if (sum == 0) {
                    continue;
                }
                for (int32_t e = 0; e < n_expert_model; ++e) {
                    if (const uint32_t c = cnt[(size_t) il*n_expert_model + e]; c > 0) {
                        const int32_t key = g.lru.make_key(il, e);
                        const float crf_val = crf_max*(float) c*(float) n_expert_used/(float) sum;
                        // Cap SG .mcp seed CRF so newly admitted task experts aren't immediately evicted by stale profile slots
                        g.lru.crf[key]      = is_supergraph_layer(il) ? std::min(4.0f, crf_val) : crf_val;
                        g.lru.last_use[key] = 0;
                    }
                }
            }
        }

        struct cand { uint32_t c; int32_t il; int32_t e; };
        auto by_count = [](const cand & a, const cand & b) { return a.c != b.c ? a.c > b.c : (a.il != b.il ? a.il < b.il : a.e < b.e); };
        std::vector<cand> rest;
        size_t n_up = 0, bytes_up = 0;
        for (group & g : groups) {
            if (g.n_slots == 0 || g.pinned_full) {
                continue;
            }
            std::vector<cand> cs;
            const bool full_res = (g.n_slots >= (int32_t) g.layers.size() * n_expert_model);
            for (int32_t il : g.layers) {
                for (int32_t e = 0; e < n_expert_model; ++e) {
                    const uint32_t c = cnt[(size_t) il*n_expert_model + e];
                    if (c > 0 || full_res) {
                        cs.push_back({ c, il, e });
                    }
                }
            }
            std::sort(cs.begin(), cs.end(), by_count);
            const size_t n_take = std::min(cs.size(), (size_t) std::max<int32_t>(0, g.n_slots - (int32_t) g.free_slots.size()));
            // i342: Cap per-layer prefill VRAM share (~1.5x average) so L38/L39 don't hog 65+ slots at boot
            const size_t per_layer_cap = full_res ? (size_t) n_expert_model
                : std::max<size_t>(32, 3 * (size_t) g.n_slots / (2 * std::max<size_t>(1, g.layers.size())));
            std::vector<std::vector<int32_t>> sel(layers.size());
            size_t taken = 0;
            for (const cand & c : cs) {
                if (taken < n_take && sel[c.il].size() < per_layer_cap) {
                    sel[c.il].push_back(c.e);
                    taken++;
                } else {
                    rest.push_back(c);
                }
            }
            for (int32_t il : g.layers) {
                if (sel[il].empty()) {
                    continue;
                }
                // i431 + i431.1: Safety fallback BEFORE g.lru.plan() if copy() runs without a preceding begin_decode_step()
        if (!g.deferred_h2d.empty() && g.deferred_h2d_tok != tok_gen) {
            commit_deferred_h2d_group(g, /*host_sync=*/ false);
        }

        size_t n_hit = 0;
                auto no_cpu = [](size_t) { return (size_t) 0; };
                if (!g.lru.plan(il, sel[il].data(), sel[il].size(), 1, (int32_t) sel[il].size(), n_zero, no_cpu, fills, cpu, n_hit)) {
                    continue;
                }
                const layer & l = layers[il];
                bool needs_requant = false;
                for (size_t ip = 0; ip < l.experts.size() && ip < g.banks.size(); ++ip) {
                    if (g.banks[ip]->type != l.experts[ip]->type) { needs_requant = true; break; }
                }
                if (direct && !needs_requant) {
                    size_t b = 0;
                    if (upload_direct(g, l, devices[g.id].backend, false, b)) {
                        bytes_up += b;
                        n_up += fills.size();
                        continue;
                    }
                }
                const bool use_dio = (reader != nullptr && reader->ok);
                llama_memory_ranges mr;
                if (!use_dio) {
                    for (const ggml_tensor * w : l.experts) {
                        const size_t esz = llama_moe_expert_bytes(w);
                        for (const auto & f : fills) {
                            mr.push_back({ (const uint8_t *) w->data + (size_t) f.expert*w->nb[2], esz });
                        }
                    }
                    llama_prefetch(mr);
                }
                std::vector<uint8_t> dio_buf;
                std::vector<moe_cache_reader::range> pf_uploads;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank    = g.banks[ip];
                    const size_t src_sz   = llama_moe_expert_bytes(w);
                    const size_t dst_sz   = bank->nb[2];
                    if (bank->type != w->type) {
                        if (use_dio && !fills.empty()) {
                            dio_buf.resize(fills.size() * src_sz);
                            const size_t n_thr = std::min<size_t>(8, std::max<size_t>(1, fills.size()));
                            auto read_fi = [&](size_t fi) {
                                const uint8_t * s = (const uint8_t *) w->data + (size_t) fills[fi].expert * w->nb[2];
                                uint8_t * d = dio_buf.data() + fi * src_sz;
                                if (!reader->read_to_host(s, src_sz, d)) { memcpy(d, s, src_sz); }
                            };
                            if (n_thr > 1) {
                                std::vector<std::thread> rpool;
                                rpool.reserve(n_thr - 1);
                                for (size_t t = 1; t < n_thr; ++t) {
                                    rpool.emplace_back([&, t]() { for (size_t fi = t; fi < fills.size(); fi += n_thr) { read_fi(fi); } });
                                }
                                for (size_t fi = 0; fi < fills.size(); fi += n_thr) { read_fi(fi); }
                                for (auto & th : rpool) { th.join(); }
                            } else {
                                read_fi(0);
                            }
                        }
                        const int64_t nelem = w->ne[0] * w->ne[1];
                        if (devices[g.id].requant_fn && is_gpu_requant_pair(bank->type, w->type)) {
                            for (size_t fi = 0; fi < fills.size(); ++fi) {
                                const auto & f = fills[fi];
                                const uint8_t * src_p = use_dio ? (dio_buf.data() + fi * src_sz) : ((const uint8_t *) w->data + (size_t) f.expert * src_sz);
                                devices[g.id].requant_fn(devices[g.id].backend, bank,
                                    src_p,
                                    (size_t) f.slot * dst_sz, (int) w->type, src_sz, nelem);
                                bytes_up += dst_sz;
                            }
                            continue;
                        }
                        const auto to_float = ggml_get_type_traits(w->type)->to_float;
                        std::vector<uint8_t> q_all(fills.size() * dst_sz);
                        const size_t n_thr = std::min<size_t>(16, std::max<size_t>(1, fills.size()));
                        std::vector<std::thread> pool;
                        pool.reserve(n_thr);
                        for (size_t t = 0; t < n_thr; ++t) {
                            pool.emplace_back([&, t]() {
                                std::vector<float> f32_local(nelem);
                                for (size_t fi = t; fi < fills.size(); fi += n_thr) {
                                    const uint8_t * src_p = use_dio ? (dio_buf.data() + fi * src_sz) : ((const uint8_t *) w->data + (size_t) fills[fi].expert * src_sz);
                                    to_float(src_p, f32_local.data(), nelem);
                                    if (bank->flags & GGML_TENSOR_FLAG_WHT32) {
                                        wht32_f32_inplace(f32_local.data(), nelem);
                                    }
                                    ggml_quantize_chunk(bank->type, f32_local.data(), q_all.data() + fi * dst_sz, 0, w->ne[1], w->ne[0], nullptr);
                                }
                            });
                        }
                        for (auto & th : pool) { th.join(); }
                        for (size_t fi = 0; fi < fills.size(); ++fi) {
                            ggml_backend_tensor_set(bank, q_all.data() + fi * dst_sz, (size_t) fills[fi].slot * dst_sz, dst_sz);
                            bytes_up += dst_sz;
                        }
                    } else if (use_dio) {
                        for (const auto & f : fills) {
                            pf_uploads.push_back({ bank, (size_t) f.slot * dst_sz, (const uint8_t *) w->data + (size_t) f.expert * w->nb[2], src_sz });
                            bytes_up += dst_sz;
                        }
                    } else {
                        for (const auto & f : fills) {
                            ggml_backend_tensor_set(bank, (const uint8_t *) w->data + (size_t) f.expert*w->nb[2], (size_t) f.slot*dst_sz, dst_sz);
                            bytes_up += dst_sz;
                        }
                    }
                }
                if (!pf_uploads.empty()) {
                    reader->upload(devices[g.id].backend, pf_uploads);
                    pf_uploads.clear();
                }
                n_up += fills.size();
                if (!use_dio && should_evict_layer(il)) {
                    evict_ranges(mr);
                }
            }
            if (reader != nullptr && reader->ok) {
                ggml_backend_synchronize(devices[g.id].backend);
            }
        }
        size_t ram_budget = (size_t) 12288 << 20;
        if (const char * v = getenv("LLAMA_MOE_CACHE_PREFILL_RAM_MIB"); v != nullptr && *v != '\0') {
            ram_budget = (size_t) std::max(0LL, atoll(v)) << 20;
        }
        // i331.2 + i460 (Entropy-Skewed AdapRAM): Prioritize anchor layers first, then weight deep high-miss
        // layers (il >= 15, >75% of all SSD misses on DeepSeek-V4.1-Flash) 2.0x over shallow L0..14 layers!
        const auto is_an = [&](int32_t il) {
            return il >= 0 && il < (int32_t) ssd_anchor_mask.size() && ssd_anchor_mask[il] != 0;
        };
        const auto depth_score = [&](const cand & c) -> uint64_t {
            return (uint64_t) c.c * (c.il >= 15 ? 2ULL : 1ULL);
        };
        std::sort(rest.begin(), rest.end(), [&](const cand & a, const cand & b) {
            if (is_an(a.il) != is_an(b.il)) { return is_an(a.il) > is_an(b.il); }
            if (has_sg_edges()) {
                const bool ea = !is_supergraph_layer(a.il);
                const bool eb = !is_supergraph_layer(b.il);
                if (ea != eb) { return ea > eb; }
            }
            const uint64_t sa = depth_score(a);
            const uint64_t sb = depth_score(b);
            if (sa != sb) { return sa > sb; }
            return by_count(a, b);
        });
        llama_memory_ranges mr;
        size_t bytes_ram = 0;
        bool any_ram_tier = false;
        for (const group & g : groups) { if (g.ram.active()) { any_ram_tier = true; break; } }
        if (any_ram_tier) {
            const bool async_warm = [] {
                const char * v = getenv("LLAMA_MOE_CACHE_PROFILE_ASYNC");
                return v == nullptr || *v == '\0' || atoi(v) != 0;
            }();
            const size_t warm_max = [] {
                const char * v = getenv("LLAMA_MOE_RAM_WARM_MAX");
                return (v != nullptr && *v != '\0') ? (size_t) std::max(0, atoi(v)) : (size_t) 2800;
            }();
            size_t n_warm_queued = 0;
            for (group & g : groups) {
                if (!g.ram.active()) { continue; }
                const int32_t ig = (int32_t) (&g - groups.data());
                g.ram.batch_gen++;
                if (async_warm) {
                    std::vector<warm_backlog_item> cands_ig;
                    cands_ig.reserve(warm_max);
                    for (const cand & c : rest) {
                        if (c.c == 0) { continue; }
                        if (cands_ig.size() >= warm_max) { break; }
                        if (layers[c.il].ig != ig) { continue; }
                        const uint8_t * fp = (!layers[c.il].experts.empty() && layers[c.il].experts[0] != nullptr)
                            ? (const uint8_t *) layers[c.il].experts[0]->data + (size_t) c.e * layers[c.il].experts[0]->nb[2]
                            : nullptr;
                        cands_ig.push_back({ ig, c.il, c.e, fp });
                        for (size_t ip = 0; ip < g.ram.banks.size(); ++ip) {
                            bytes_ram += g.ram.banks[ip]->nb[2];
                        }
                    }
                    // i456: Sort by GGUF file offset for sequential 3.1 GB/s O_DIRECT reads!
                    std::sort(cands_ig.begin(), cands_ig.end(), [](const warm_backlog_item & a, const warm_backlog_item & b) {
                        return a.file_ptr < b.file_ptr;
                    });
                    for (const auto & item : cands_ig) {
                        ram_warm_backlog.push_back(item);
                    }
                    if (!cands_ig.empty()) {
                        g.ram.on_wait_inflight = [this, ig](int32_t rs) {
                            this->ram_warm_boost(ig, rs);
                        };
                        n_warm_queued += cands_ig.size();
                    }
                } else {
                    std::vector<ram_load_item> to_load;
                    for (const cand & c : rest) {
                        if (layers[c.il].ig != ig) { continue; }
                        if (g.ram.free_list[g.ram.half_of(c.il, c.e)].empty()) { continue; }
                        const int32_t rs = g.ram.alloc_slot(c.il, c.e);
                        if (rs < 0) { continue; }
                        to_load.push_back({ c.il, c.e, rs });
                        for (size_t ip = 0; ip < g.ram.banks.size(); ++ip) {
                            bytes_ram += g.ram.banks[ip]->nb[2];
                        }
                    }
                    if (!to_load.empty()) {
                        populate_ram_slots(g, to_load);
                    }
                }
            }
            if (async_warm && n_warm_queued > 0) {
                pump_ram_warm_backlog(16);
                LLAMA_LOG_INFO("llama_moe_cache: i456 lazy-trickle queued %zu Tier-2 RAM experts (%.1f MiB, file-offset sorted, <=16 inflight)\n",
                    n_warm_queued, bytes_ram / 1048576.0);
            }
        } else {
            for (const cand & c : rest) {
                const layer & l = layers[c.il];
                size_t sz = 0;
                for (const ggml_tensor * w : l.experts) {
                    sz += llama_moe_expert_bytes(w);
                }
                if (bytes_ram + sz > ram_budget) {
                    break;
                }
                for (const ggml_tensor * w : l.experts) {
                    const size_t esz = llama_moe_expert_bytes(w);
                    mr.push_back({ (const uint8_t *) w->data + (size_t) c.e*w->nb[2], esz });
                }
                bytes_ram += sz;
            }
            llama_prefetch(std::move(mr));
        }
        if (has_any_route_bias() || has_sg_mode()) {
            for (const group & g : groups) {
                for (int32_t il : g.layers) {
                    sync_route_bias(il);
                }
            }
        }
        LLAMA_LOG_INFO("llama_moe_cache: prefilled %zu experts (%.0f MiB) into VRAM and prefetched %.0f MiB into RAM from %s in %.1f s\n",
            n_up, bytes_up/1048576.0, bytes_ram/1048576.0, path, (ggml_time_us() - t_start)/1e6);
    }

    // i431: Zero-stall deferred-commit async RAM->VRAM promotion on h2d_stream (default ON)
    const bool h2d_defer_on = [] { const char * v = getenv("LLAMA_MOE_H2D_DEFER"); return v == nullptr || atoi(v) != 0; }();
    // Batch #6: Opt-in defer depth (default 1; real-trace replay showed depth=2 raises cpu/st 124.8->132.1 if forced).
    const int32_t h2d_defer_depth = [] { const char * v = getenv("LLAMA_MOE_DEFER_DEPTH"); return (v && *v) ? std::clamp(atoi(v), 1, 4) : 1; }();

    bool should_commit_deferred_h2d(const group & g) const {
        if (g.deferred_h2d.empty()) { return false; }
        const device & d = devices[g.id];
        if (h2d_defer_depth <= 1) {
            return g.deferred_h2d_tok != tok_gen;
        }
        if (d.h2d_query_deferred_fn != nullptr && d.h2d_query_deferred_fn(d.backend)) {
            return true; // already finished on h2d_stream: commit immediately with zero stall & zero extra staleness
        }
        return g.deferred_h2d.front().tok + h2d_defer_depth <= tok_gen;
    }

    void commit_deferred_h2d_group(group & g, bool host_sync) {
        device & d = devices[g.id];
        if (!g.deferred_h2d.empty()) {
            if (host_sync && d.h2d_sync_deferred_fn != nullptr) {
                d.h2d_sync_deferred_fn(d.backend);
            } else if (!host_sync && d.h2d_wait_deferred_fn != nullptr) {
                d.h2d_wait_deferred_fn(d.backend);
            }
            for (const auto & it : g.deferred_h2d) {
                g.lru.unpin_deferred(it.s, it.il, it.e);
                if (it.ram_slot >= 0) {
                    g.pending_ram_unpins.push_back(it.ram_slot);
                }
                if (it.il >= 0 && it.il < (int32_t) layers.size() &&
                    (layers[it.il].slot_map_dev != nullptr || layers[it.il].route_bias != nullptr || base_layer_rb_alpha(it.il) > 0.0f)) {
                    sync_route_bias(it.il);
                }
            }
            g.deferred_h2d.clear();
        }
        if (!g.pending_ram_unpins.empty() &&
            (host_sync || d.h2d_query_deferred_fn == nullptr || d.h2d_query_deferred_fn(d.backend))) {
            for (int32_t rs : g.pending_ram_unpins) {
                if (rs >= 0 && (size_t) rs < g.ram.dma_pin_cnt.size() && g.ram.dma_pin_cnt[rs] > 0) {
                    g.ram.dma_pin_cnt[rs]--;
                }
                // i485 (Leak-Free Exclusive Tier-2 RAM for full-pinned arenas): Once h2d_stream completes copying rs -> VRAM,
                // release the duplicate RAM copy so VRAM + RAM form an exclusive pool (+1,038 free unique RAM experts).
                if (tideway_exclusive && rs >= 0 && (size_t) rs < g.ram.key_of.size() &&
                    (g.ram.dma_pin_cnt.empty() || g.ram.dma_pin_cnt[rs] == 0) &&
                    !(g.ram.pinned_gen[rs] != 0 && g.ram.batch_gen < g.ram.pinned_gen[rs] + 10)) {
                    const int32_t rk = g.ram.key_of[rs];
                    if (rk >= 0) {
                        const int32_t r_il = rk / g.ram.n_expert;
                        const int32_t r_e  = rk % g.ram.n_expert;
                        if (r_il >= 0 && r_il < (int32_t) g.lru.slot_map.size() &&
                            g.lru.slot_map[r_il] != nullptr && g.lru.slot_map[r_il][r_e] < g.n_slots) {
                            g.ram.release(r_il, r_e);
                            tideway_ram_releases++;
                        }
                    }
                }
            }
            g.pending_ram_unpins.clear();
        }
    }

    // i431: Flush & host-sync all deferred H2D promotions for a backend (used before prefill borrow / destruction)
    void flush_deferred_h2d(ggml_backend_t backend) {
        for (group & g : groups) {
            if (backend == nullptr || devices[g.id].backend == backend) {
                commit_deferred_h2d_group(g, /*host_sync=*/ true);
            }
        }
    }

    ~impl() {
        ab_wave.shutdown();
        flush_deferred_h2d(nullptr);
        if (ram_hook_registered && mmid_set_ram_hook) {
            mmid_set_ram_hook(nullptr, nullptr, nullptr);
            ram_hook_registered = false;
        }
        reap_populate_ram_async();
        ram_admit_shutdown();
        worker_stop(); // drains the queue first, so no range is touched after the cache is gone
        if (toklog) {
            fclose(toklog);
        }
        if (!is_draft_model) {
            if (const char * path = getenv("LLAMA_MOE_CACHE_PROFILE_OUT"); path != nullptr && *path != '\0') {
                save_profile(path);
            }
        }
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
        for (auto & d : devices) {
            if (d.sg_d2h_event != nullptr) {
                ggml_backend_event_synchronize(d.sg_d2h_event);
                ggml_backend_event_free(d.sg_d2h_event);
                d.sg_d2h_event = nullptr;
            }
            d.d2h_ring.destroy(d.backend);
            d.ram_ring.destroy(d.backend);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (vram_borrowed || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].lru.capacity()) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr || is_supergraph_layer(il)) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    ggml_tensor * get_cpu_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        if (it != bindings.end() && it->second.ram_bank != nullptr) {
            return it->second.ram_bank;
        }
        return const_cast<ggml_tensor *>(w);
    }

    struct ram_load_item {
        int32_t il;
        int32_t e;
        int32_t ram_slot;
    };

    struct async_pop_item_meta {
        group * g;
        int32_t il;
        int32_t e;
        int32_t ram_slot;
        int32_t rem_reads;
        int32_t gu_rem_reads;
    };
    struct async_pop_req_meta {
        int32_t         item_idx;
        uint8_t       * dst_p;
        const uint8_t * src_p;
        size_t          src_sz;
        size_t          skew;
        bool            is_bounce;
        bool            is_gu;
    };
    static constexpr int kPopLanes = 4;
    static constexpr int kPopFastSlots = 16;
    struct async_pop_state {
        std::mutex                       mu;
        group *                          g = nullptr;
        std::atomic<group *>             g_a{nullptr};
        std::vector<async_pop_item_meta> items;
        std::vector<async_pop_req_meta>  metas;
        uint8_t *                        bounce_mem  = nullptr;
        size_t                           bounce_cap  = 0;
        size_t                           bounce_used = 0;
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_IO_URING)
        linux_uring_ctx::async_state     uring_st;
#endif
        int32_t                          gu_rem_reads = 0;
        std::atomic<int32_t>             gu_rem_a{0};
        bool                             active = false;
        std::atomic<bool>                active_a{false};
        std::atomic<int32_t>             n_fast_slots{0};
        std::atomic<bool>                fast_overflow{false};
        std::atomic<int32_t>             fast_slots[kPopFastSlots];

        async_pop_state() {
            for (int i = 0; i < kPopFastSlots; ++i) { fast_slots[i].store(-1, std::memory_order_relaxed); }
        }

        ~async_pop_state() {
            free(bounce_mem);
            bounce_mem = nullptr;
            bounce_cap = 0;
        }

        uint8_t * ensure_bounce(size_t need, size_t align) {
            if (need == 0) { return nullptr; }
            if (bounce_cap >= need && bounce_mem != nullptr) { return bounce_mem; }
            const size_t alloc_sz = std::max<size_t>(need, 64ULL << 20); // i505: 64 MiB/lane lazy append-arena (AD-MXFP4 direct O_DIRECT allocates 0)
            free(bounce_mem);
            void * p = nullptr;
            if (posix_memalign(&p, std::max<size_t>(align, 4096), alloc_sz) == 0) {
                bounce_mem = (uint8_t *) p;
                bounce_cap = alloc_sz;
            } else {
                bounce_mem = nullptr;
                bounce_cap = 0;
            }
            return bounce_mem;
        }
    };
    async_pop_state       pop_lanes[kPopLanes];
    std::atomic<uint8_t>  pop_active_mask{0};

    bool pop_any_active() const {
        return pop_active_mask.load(std::memory_order_acquire) != 0;
    }
    void set_pop_lane_active(int lane, bool on) {
        const uint8_t bit = (uint8_t) (1u << lane);
        uint8_t prev = on ? pop_active_mask.fetch_or(bit, std::memory_order_acq_rel)
                          : pop_active_mask.fetch_and((uint8_t) ~bit, std::memory_order_acq_rel);
        const uint8_t next = on ? (uint8_t) (prev | bit) : (uint8_t) (prev & (uint8_t) ~bit);
        pop_st_inflight.store(next != 0, std::memory_order_release);
    }
    void record_pop_fast_slots_locked(async_pop_state & st) {
        const size_t n = st.items.size();
        if (n <= (size_t) kPopFastSlots) {
            for (size_t i = 0; i < n; ++i) {
                st.fast_slots[i].store(st.items[i].ram_slot, std::memory_order_relaxed);
            }
            st.fast_overflow.store(false, std::memory_order_relaxed);
            st.n_fast_slots.store((int32_t) n, std::memory_order_release);
        } else {
            st.fast_overflow.store(true, std::memory_order_relaxed);
            st.n_fast_slots.store(kPopFastSlots, std::memory_order_release);
        }
    }
    void clear_pop_fast_slots_locked(async_pop_state & st) {
        st.n_fast_slots.store(0, std::memory_order_release);
        st.fast_overflow.store(false, std::memory_order_relaxed);
        for (int i = 0; i < kPopFastSlots; ++i) { st.fast_slots[i].store(-1, std::memory_order_relaxed); }
    }
    bool pop_lane_may_own_slot(int lane, const group * target_g, int32_t slot) const {
        const async_pop_state & st = pop_lanes[lane];
        if (!st.active_a.load(std::memory_order_acquire)) { return false; }
        if (target_g != nullptr && st.g_a.load(std::memory_order_acquire) != target_g) { return false; }
        if (st.fast_overflow.load(std::memory_order_acquire)) { return true; }
        const int32_t n = st.n_fast_slots.load(std::memory_order_acquire);
        for (int32_t i = 0; i < n; ++i) {
            if (st.fast_slots[i].load(std::memory_order_relaxed) == slot) { return true; }
        }
        return false;
    }
    bool is_expert_in_pop_lanes(int32_t il, int32_t e) {
        const uint8_t mask = pop_active_mask.load(std::memory_order_acquire);
        if (mask == 0) { return false; }
        for (int lane = 0; lane < kPopLanes; ++lane) {
            if ((mask & (1u << lane)) == 0) { continue; }
            async_pop_state & st = pop_lanes[lane];
            std::unique_lock<std::mutex> lk(st.mu, std::try_to_lock);
            if (!lk.owns_lock()) { return true; } // conservative: never block main thread on async_cpu reap
            if (st.active) {
                for (const auto & pi : st.items) {
                    if (pi.il == il && pi.e == e) { return true; }
                }
            }
        }
        return false;
    }

    bool submit_populate_ram_async(group & g, const std::vector<ram_load_item> & items) {
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_IO_URING)
        if (!async_populate || items.empty() || !g.ram.active() || !g.ram.inflight ||
            reader == nullptr || !reader->ok.load(std::memory_order_acquire)) {
            return false;
        }
        bool any_ring = false;
        for (int l = 0; l < kPopLanes; ++l) {
            if (reader->uring_pop_lanes[l] && reader->uring_pop_lanes[l]->ready()) { any_ring = true; break; }
        }
        if (!any_ring) { return false; }
        const size_t n_ip = g.ram.banks.size();
        for (size_t ip = 0; ip < n_ip; ++ip) {
            if (g.ram.types[ip] != g.ref[ip]->type) {
                return false;
            }
        }
        const size_t max_reqs = items.size() * n_ip;
        // i505: Pick an idle, unlocked io_uring lane first so copy(il+1) NEVER blocks on async_cpu's reap(il)!
        int chosen = -1;
        const int pref = items[0].il & (kPopLanes - 1);
        std::unique_lock<std::mutex> pop_lk;
        for (int off = 0; off < kPopLanes; ++off) {
            const int l = (pref + off) & (kPopLanes - 1);
            if (!reader->uring_pop_lanes[l] || !reader->uring_pop_lanes[l]->ready()) { continue; }
            if (pop_lanes[l].active_a.load(std::memory_order_acquire)) { continue; }
            std::unique_lock<std::mutex> try_lk(pop_lanes[l].mu, std::try_to_lock);
            if (try_lk.owns_lock() && !pop_lanes[l].active) {
                chosen = l;
                pop_lk = std::move(try_lk);
                break;
            }
        }
        if (chosen < 0) {
            for (int off = 0; off < kPopLanes; ++off) {
                const int l = (pref + off) & (kPopLanes - 1);
                if (!reader->uring_pop_lanes[l] || !reader->uring_pop_lanes[l]->ready()) { continue; }
                std::unique_lock<std::mutex> try_lk(pop_lanes[l].mu, std::try_to_lock);
                if (try_lk.owns_lock()) {
                    chosen = l;
                    pop_lk = std::move(try_lk);
                    break;
                }
            }
        }
        if (chosen < 0) {
            for (int off = 0; off < kPopLanes; ++off) {
                const int l = (pref + off) & (kPopLanes - 1);
                if (reader->uring_pop_lanes[l] && reader->uring_pop_lanes[l]->ready()) {
                    chosen = l;
                    pop_lk = std::unique_lock<std::mutex>(pop_lanes[l].mu);
                    break;
                }
            }
        }
        if (chosen < 0) { return false; }
        linux_uring_ctx * ring = reader->uring_pop_lanes[chosen].get();
        if (max_reqs > ring->sq_entries) { return false; }
        async_pop_state & pop_st = pop_lanes[chosen];
        size_t bounce_total = 0;
        size_t align_max = 4096;
        for (const auto & it : items) {
            const layer & l = layers[it.il];
            for (size_t ip = 0; ip < n_ip; ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * rb = g.ram.banks[ip];
                if (rb->type != w->type) { return false; }
                const size_t src_sz = llama_moe_expert_bytes(w);
                const uint8_t * src_p = (const uint8_t *) w->data + (size_t) it.e * w->nb[2];
                const moe_cache_reader::file * f = reader->find(src_p, src_sz);
                if (f == nullptr || f->align == 0) { continue; }
                const size_t offs = (size_t) (src_p - f->addr);
                const size_t skew = offs & (f->align - 1);
                const uint8_t * dst_p = (const uint8_t *) rb->data + (size_t) it.ram_slot * rb->nb[2];
                const bool direct_ok = (skew == 0) && ((src_sz & (f->align - 1)) == 0) &&
                    (((uintptr_t) dst_p & (f->align - 1)) == 0);
                if (!direct_ok) {
                    align_max = std::max(align_max, f->align);
                    bounce_total += GGML_PAD(skew + src_sz, f->align);
                }
            }
        }
        bool need_reap = false;
        if (pop_st.active) {
            if (pop_st.uring_st.reqs.size() + max_reqs > 256 || pop_st.g != &g) {
                need_reap = true;
            } else if (bounce_total > 0 && (pop_st.bounce_mem == nullptr || pop_st.bounce_used + bounce_total > pop_st.bounce_cap)) {
                need_reap = true;
            }
        }
        if (need_reap) {
            pop_lk.unlock();
            reap_pop_lane_async(chosen);
            pop_lk.lock();
            if (pop_st.active && (pop_st.uring_st.reqs.size() + max_reqs > 256 || pop_st.g != &g ||
                (bounce_total > 0 && (pop_st.bounce_mem == nullptr || pop_st.bounce_used + bounce_total > pop_st.bounce_cap)))) {
                return false;
            }
        }
        const bool was_active = pop_st.active;
        if (!was_active) { pop_st.bounce_used = 0; }
        if (bounce_total > 0 && !was_active && pop_st.ensure_bounce(bounce_total, align_max) == nullptr) {
            return false;
        }
        const size_t item_base = was_active ? pop_st.items.size() : 0;
        const size_t req_base  = was_active ? pop_st.uring_st.reqs.size() : 0;
        if (!was_active) {
            pop_st.g = &g;
            pop_st.g_a.store(&g, std::memory_order_release);
            pop_st.items.clear();
            pop_st.metas.clear();
            pop_st.uring_st.reqs.clear();
            pop_st.gu_rem_reads = 0;
            pop_st.gu_rem_a.store(0, std::memory_order_relaxed);
        }
        pop_st.items.resize(item_base + items.size());
        pop_st.metas.reserve(req_base + max_reqs);
        pop_st.uring_st.reqs.reserve(req_base + max_reqs);
        size_t boff = was_active ? pop_st.bounce_used : 0;
        pop_st.bounce_used = boff;
        for (size_t ii = 0; ii < items.size(); ++ii) {
            const auto & it = items[ii];
            pop_st.items[item_base + ii] = { &g, it.il, it.e, it.ram_slot, 0, 0 };
        }
        const size_t n_passes_ip = (n_ip == 3) ? 2 : 1;
        for (size_t pass_ip = 0; pass_ip < n_passes_ip; ++pass_ip) {
            pop_st.bounce_used = boff;
            for (size_t ii = 0; ii < items.size(); ++ii) {
                const auto & it = items[ii];
                const layer & l = layers[it.il];
                const size_t ip_beg = (n_ip == 3) ? (pass_ip == 0 ? 0 : 2) : 0;
                const size_t ip_end = (n_ip == 3) ? (pass_ip == 0 ? 2 : 3) : n_ip;
                for (size_t ip = ip_beg; ip < ip_end; ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * rb = g.ram.banks[ip];
                    const size_t src_sz = llama_moe_expert_bytes(w);
                    const uint8_t * src_p = (const uint8_t *) w->data + (size_t) it.e * w->nb[2];
                    uint8_t * dst_p = (uint8_t *) rb->data + (size_t) it.ram_slot * rb->nb[2];
                    const moe_cache_reader::file * f = reader->find(src_p, src_sz);
                    if (f == nullptr || f->align == 0) {
                        std::memcpy(dst_p, src_p, src_sz);
                        continue;
                    }
                    const size_t offs = (size_t) (src_p - f->addr);
                    const size_t skew = offs & (f->align - 1);
                    const bool direct_ok = (skew == 0) && ((src_sz & (f->align - 1)) == 0) &&
                        (((uintptr_t) dst_p & (f->align - 1)) == 0);
                    size_t ast, n_read, n_need;
                    uint8_t * rbuf;
                    if (direct_ok) {
                        ast    = offs;
                        n_read = src_sz;
                        n_need = std::min(n_read, f->size - ast);
                        rbuf   = dst_p;
                    } else {
                        ast    = offs - skew;
                        n_read = GGML_PAD(skew + src_sz, f->align);
                        n_need = std::min(n_read, f->size - ast);
                        rbuf   = pop_st.bounce_mem + boff;
                        boff  += n_read;
                    }
                    const bool is_gu = (n_ip != 3) || (ip < 2);
                    pop_st.items[item_base + ii].rem_reads++;
                    if (is_gu) {
                        pop_st.items[item_base + ii].gu_rem_reads++;
                        pop_st.gu_rem_reads++;
                    }
                    pop_st.metas.push_back({ (int32_t) (item_base + ii), dst_p, src_p, src_sz, skew, !direct_ok, is_gu });
                    pop_st.uring_st.reqs.push_back({ f->fd, rbuf, n_read, n_need, ast, f->align });
                }
            }
        }
        pop_st.bounce_used = boff;
        pop_st.gu_rem_a.store(pop_st.gu_rem_reads, std::memory_order_release);
        if (pop_st.uring_st.reqs.size() == req_base) {
            if (!was_active) {
                pop_st.g = nullptr;
                pop_st.g_a.store(nullptr, std::memory_order_release);
                pop_st.items.clear();
                pop_st.metas.clear();
                clear_pop_fast_slots_locked(pop_st);
            } else {
                pop_st.items.resize(item_base);
                record_pop_fast_slots_locked(pop_st);
            }
            return true;
        }
        const bool sub_ok = was_active ? ring->append_async(pop_st.uring_st)
                                       : ring->submit_async(pop_st.uring_st);
        if (!sub_ok) {
            if (!was_active) {
                pop_st.g = nullptr;
                pop_st.g_a.store(nullptr, std::memory_order_release);
                pop_st.items.clear();
                pop_st.metas.clear();
                pop_st.uring_st.reqs.clear();
                clear_pop_fast_slots_locked(pop_st);
            } else {
                pop_st.items.resize(item_base);
                pop_st.metas.resize(req_base);
                pop_st.uring_st.reqs.resize(req_base);
                record_pop_fast_slots_locked(pop_st);
            }
            return false;
        }
        record_pop_fast_slots_locked(pop_st);
        pop_st.active = true;
        pop_st.active_a.store(true, std::memory_order_release);
        set_pop_lane_active(chosen, true);
        // Publish inflight=1 strictly AFTER lane metadata/active mask so readers have happens-before guarantee.
        for (size_t ii = 0; ii < items.size(); ++ii) {
            if (pop_st.items[item_base + ii].rem_reads > 0) {
                g.ram.inflight[items[ii].ram_slot].store(1, std::memory_order_release);
            }
        }
        return true;
#else
        GGML_UNUSED(g);
        GGML_UNUSED(items);
        return false;
#endif
    }

    void reap_pop_lane_for_slots(int lane, const group * target_g, const int32_t * slots, const uint8_t * wait_mask, int n, bool gu_only) {
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_IO_URING)
        async_pop_state & pop_st = pop_lanes[lane];
        std::lock_guard<std::mutex> pop_lk(pop_st.mu);
        if (!pop_st.active) { return; }
        group * g = pop_st.g;
        auto target_ready = [&]() -> bool {
            if (target_g != g || slots == nullptr || n <= 0) {
                return gu_only ? (pop_st.gu_rem_reads <= 0) : false;
            }
            for (int i = 0; i < n; ++i) {
                if (wait_mask != nullptr && wait_mask[i] == 0) { continue; }
                const int32_t s = slots[i];
                for (const auto & im : pop_st.items) {
                    if (im.ram_slot == s) {
                        if (gu_only ? (im.gu_rem_reads > 0) : (im.rem_reads > 0)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        };
        if (target_ready()) { return; }
        auto on_done = [&](size_t idx, bool ok) {
            const auto & m = pop_st.metas[idx];
            if (ok) {
                if (m.is_bounce) {
                    std::memcpy(m.dst_p, pop_st.uring_st.reqs[idx].buf + m.skew, m.src_sz);
                }
                reader->bytes.fetch_add(m.src_sz, std::memory_order_relaxed);
            } else {
                if (!reader || !reader->read_to_host(m.src_p, m.src_sz, m.dst_p)) {
                    std::memcpy(m.dst_p, m.src_p, m.src_sz);
                }
            }
            auto & im = pop_st.items[m.item_idx];
            if (m.is_gu) {
                if (im.gu_rem_reads > 0) { im.gu_rem_reads--; }
                if (pop_st.gu_rem_reads > 0) {
                    pop_st.gu_rem_reads--;
                    pop_st.gu_rem_a.store(pop_st.gu_rem_reads, std::memory_order_release);
                }
            }
            if (--im.rem_reads == 0 && g != nullptr && g->ram.inflight &&
                im.ram_slot >= 0 && im.ram_slot < g->ram.n_slots) {
                g->ram.inflight[im.ram_slot].store(0, std::memory_order_release);
            }
        };
        if (reader && reader->uring_pop_lanes[lane]) {
            reader->uring_pop_lanes[lane]->reap_async_until(pop_st.uring_st, on_done, target_ready);
        }
        const bool ring_dead = !pop_st.uring_st.ok || !reader || !reader->uring_pop_lanes[lane] || !reader->uring_pop_lanes[lane]->ready();
        if (ring_dead || (pop_st.uring_st.inflight == 0 && pop_st.uring_st.next_idx >= pop_st.uring_st.reqs.size() && pop_st.uring_st.retry_q.empty())) {
            if (g != nullptr && g->ram.inflight) {
                for (const auto & im : pop_st.items) {
                    if (im.rem_reads > 0 && im.ram_slot >= 0 && im.ram_slot < g->ram.n_slots) {
                        g->ram.inflight[im.ram_slot].store(0, std::memory_order_release);
                    }
                }
            }
            pop_st.active = false;
            pop_st.active_a.store(false, std::memory_order_release);
            pop_st.g = nullptr;
            pop_st.g_a.store(nullptr, std::memory_order_release);
            pop_st.gu_rem_reads = 0;
            pop_st.gu_rem_a.store(0, std::memory_order_release);
            clear_pop_fast_slots_locked(pop_st);
            pop_st.items.clear();
            pop_st.metas.clear();
            pop_st.uring_st.reqs.clear();
            set_pop_lane_active(lane, false);
            if (ram_warm_pending.load(std::memory_order_acquire) > 0 ||
                ram_admit_pending.load(std::memory_order_acquire) > 0) {
                ram_admit_cv.notify_one();
            }
        }
#else
        GGML_UNUSED(lane); GGML_UNUSED(target_g); GGML_UNUSED(slots); GGML_UNUSED(wait_mask); GGML_UNUSED(n); GGML_UNUSED(gu_only);
#endif
    }

    void reap_populate_ram_for_slots(const group * target_g, const int32_t * slots, const uint8_t * wait_mask, int n, bool gu_only) {
        const uint8_t mask = pop_active_mask.load(std::memory_order_acquire);
        if (mask == 0) { return; }
        for (int lane = 0; lane < kPopLanes; ++lane) {
            if ((mask & (1u << lane)) == 0) { continue; }
            if (slots == nullptr || n <= 0) {
                if (!gu_only || pop_lanes[lane].gu_rem_a.load(std::memory_order_acquire) > 0) {
                    reap_pop_lane_for_slots(lane, target_g, slots, wait_mask, n, gu_only);
                }
                continue;
            }
            bool hit = false;
            for (int i = 0; i < n; ++i) {
                if (wait_mask != nullptr && wait_mask[i] == 0) { continue; }
                if (pop_lane_may_own_slot(lane, target_g, slots[i])) { hit = true; break; }
            }
            if (hit) {
                reap_pop_lane_for_slots(lane, target_g, slots, wait_mask, n, gu_only);
            }
        }
    }

    void reap_populate_ram_gu_only() {
        reap_populate_ram_for_slots(nullptr, nullptr, nullptr, 0, true);
    }

    bool is_slot_in_pop_st(const group * g, int32_t slot) {
        const uint8_t mask = pop_active_mask.load(std::memory_order_acquire);
        if (mask == 0) { return false; }
        for (int lane = 0; lane < kPopLanes; ++lane) {
            if ((mask & (1u << lane)) == 0) { continue; }
            if (!pop_lane_may_own_slot(lane, g, slot)) { continue; }
            async_pop_state & pop_st = pop_lanes[lane];
            std::lock_guard<std::mutex> pop_lk(pop_st.mu);
            if (!pop_st.active || pop_st.g != g) { continue; }
            for (const auto & im : pop_st.items) {
                if (im.ram_slot == slot && im.rem_reads > 0) { return true; }
            }
        }
        return false;
    }

    void reap_pop_lane_async(int lane) {
#if defined(__linux__) && defined(LLAMA_HAVE_LINUX_IO_URING)
        async_pop_state & pop_st = pop_lanes[lane];
        std::lock_guard<std::mutex> pop_lk(pop_st.mu);
        if (!pop_st.active) { return; }
        group * g = pop_st.g;
        auto on_done = [&](size_t idx, bool ok) {
            const auto & m = pop_st.metas[idx];
            if (ok) {
                if (m.is_bounce) {
                    std::memcpy(m.dst_p, pop_st.uring_st.reqs[idx].buf + m.skew, m.src_sz);
                }
                reader->bytes.fetch_add(m.src_sz, std::memory_order_relaxed);
            } else {
                if (!reader || !reader->read_to_host(m.src_p, m.src_sz, m.dst_p)) {
                    std::memcpy(m.dst_p, m.src_p, m.src_sz);
                }
            }
            if (m.is_gu && pop_st.gu_rem_reads > 0) {
                pop_st.gu_rem_reads--;
                pop_st.gu_rem_a.store(pop_st.gu_rem_reads, std::memory_order_release);
            }
            auto & im = pop_st.items[m.item_idx];
            if (--im.rem_reads == 0 && g != nullptr && g->ram.inflight &&
                im.ram_slot >= 0 && im.ram_slot < g->ram.n_slots) {
                g->ram.inflight[im.ram_slot].store(0, std::memory_order_release);
            }
        };
        if (reader && reader->uring_pop_lanes[lane]) {
            reader->uring_pop_lanes[lane]->reap_async(pop_st.uring_st, on_done);
        } else {
            for (size_t idx = 0; idx < pop_st.metas.size(); ++idx) {
                on_done(idx, false);
            }
        }
        if (g != nullptr && g->ram.inflight) {
            for (const auto & im : pop_st.items) {
                if (im.rem_reads > 0 && im.ram_slot >= 0 && im.ram_slot < g->ram.n_slots) {
                    g->ram.inflight[im.ram_slot].store(0, std::memory_order_release);
                }
            }
        }
        pop_st.active = false;
        pop_st.active_a.store(false, std::memory_order_release);
        pop_st.g = nullptr;
        pop_st.g_a.store(nullptr, std::memory_order_release);
        pop_st.gu_rem_reads = 0;
        pop_st.gu_rem_a.store(0, std::memory_order_release);
        clear_pop_fast_slots_locked(pop_st);
        pop_st.items.clear();
        pop_st.metas.clear();
        pop_st.uring_st.reqs.clear();
        set_pop_lane_active(lane, false);
        if (ram_warm_pending.load(std::memory_order_acquire) > 0 ||
            ram_admit_pending.load(std::memory_order_acquire) > 0) {
            ram_admit_cv.notify_one();
        }
#else
        GGML_UNUSED(lane);
#endif
    }

    void reap_populate_ram_async() {
        const uint8_t mask = pop_active_mask.load(std::memory_order_acquire);
        if (mask == 0) { return; }
        for (int lane = 0; lane < kPopLanes; ++lane) {
            if ((mask & (1u << lane)) != 0) {
                reap_pop_lane_async(lane);
            }
        }
    }

    // Populate Tier-2 Wired RAM slots from SSD via coalesced io_uring O_DIRECT (with optional online quant)
    void populate_ram_slots(group & g, const std::vector<ram_load_item> & items) {
        if (items.empty() || !g.ram.active()) { return; }
        const size_t n_ip = g.ram.banks.size();
        bool any_quant = false;
        size_t q_raw_bytes = 0;
        for (size_t ip = 0; ip < n_ip; ++ip) {
            if (g.ram.types[ip] != g.ref[ip]->type) {
                any_quant = true;
                q_raw_bytes += llama_moe_expert_bytes(g.ref[ip]);
            }
        }
        std::vector<uint8_t> raw_stage;
        if (any_quant) {
            raw_stage.resize(items.size() * q_raw_bytes);
        }
        std::vector<moe_cache_reader::host_req> reqs;
        reqs.reserve(items.size() * n_ip);

        struct quant_job {
            size_t          ip;
            const ggml_tensor * w;
            ggml_tensor   * ram_bank;
            int32_t         ram_slot;
            const uint8_t * raw_ptr;
        };
        std::vector<quant_job> qjobs;

        size_t stage_off = 0;
        for (const auto & it : items) {
            const layer & l = layers[it.il];
            for (size_t ip = 0; ip < n_ip; ++ip) {
                const ggml_tensor * w = l.experts[ip];
                ggml_tensor * rb = g.ram.banks[ip];
                const size_t src_sz = llama_moe_expert_bytes(w);
                const uint8_t * src_p = (const uint8_t *) w->data + (size_t) it.e * w->nb[2];
                if (rb->type == w->type) {
                    uint8_t * dst_p = (uint8_t *) rb->data + (size_t) it.ram_slot * rb->nb[2];
                    reqs.push_back({ src_p, src_sz, dst_p });
                } else {
                    uint8_t * tmp_p = raw_stage.data() + stage_off;
                    stage_off += src_sz;
                    reqs.push_back({ src_p, src_sz, tmp_p });
                    qjobs.push_back({ ip, w, rb, it.ram_slot, tmp_p });
                }
            }
        }

        if (reader != nullptr && reader->ok) {
            reader->read_batch_to_host(reqs);
        } else {
            for (const auto & r : reqs) { memcpy(r.dst, r.src, r.size); }
        }

        if (!qjobs.empty()) {
            const size_t n_thr = std::min<size_t>(8, qjobs.size());
            auto do_q = [&](size_t qi) {
                const auto & q = qjobs[qi];
                const int64_t ncols = q.w->ne[0];
                const int64_t nrows = q.w->ne[1];
                std::vector<float> f32((size_t) ncols * (size_t) nrows);
                ggml_get_type_traits(q.w->type)->to_float(q.raw_ptr, f32.data(), ncols * nrows);
                uint8_t * dst_p = (uint8_t *) q.ram_bank->data + (size_t) q.ram_slot * q.ram_bank->nb[2];
                ggml_quantize_chunk(q.ram_bank->type, f32.data(), dst_p, 0, nrows, ncols, nullptr);
            };
            if (n_thr > 1) {
                std::vector<std::thread> pool;
                pool.reserve(n_thr - 1);
                for (size_t t = 1; t < n_thr; ++t) {
                    pool.emplace_back([&, t]() { for (size_t qi = t; qi < qjobs.size(); qi += n_thr) { do_q(qi); } });
                }
                for (size_t qi = 0; qi < qjobs.size(); qi += n_thr) { do_q(qi); }
                for (auto & th : pool) { th.join(); }
            } else {
                do_q(0);
            }
        }
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    bool vram_borrowed = false; // i404: true while top of d.buf is lent to sched for -ub 2048 prefill
    std::atomic<bool> vram_borrowed_atomic { false }; // i552: pause ram_admit_thread during prefill borrow

    llama_vram_slice borrow_for_prefill(ggml_backend_t backend, size_t need_bytes) {
        if (!backend || need_bytes == 0) {
            return {};
        }
        for (device & d : devices) {
            if (d.backend != backend || !d.buf || d.buf_size < need_bytes) {
                continue;
            }
            ggml_backend_synchronize(backend);
            flush_deferred_h2d(backend);
            if (d.d2h_ring.ready()) {
                d.d2h_ring.drain();
            }
            // i405.1: If single fused gud_bank group on this device, do a tiered partial borrow from the top
            // so lower warm Tier-1 slots [0 .. new_cap) remain 100% intact across small/medium prompts!
            group * gud_g = nullptr;
            int n_dev_groups = 0;
            for (group & g : groups) {
                if (g.id == (int) (&d - devices.data()) && g.n_slots > 0) {
                    n_dev_groups++;
                    if (g.gud_bank != nullptr) {
                        gud_g = &g;
                    }
                }
            }
            if (n_dev_groups == 1 && gud_g != nullptr) {
                const size_t slot_nb   = gud_g->gud_bank->nb[3];
                const int32_t tot_s    = (int32_t) gud_g->gud_bank->ne[3];
                const int32_t need_s   = (int32_t) ((need_bytes + slot_nb - 1) / slot_nb);
                const int32_t new_cap  = std::max<int32_t>(0, tot_s - need_s);
                const int32_t lru_end  = gud_g->n_slots - gud_g->lru.n_ephemeral;
                if (gud_g->borrowed_from_slot >= 0) {
                    if (new_cap < gud_g->borrowed_from_slot) {
                        const int32_t hi = std::min(gud_g->borrowed_from_slot, lru_end);
                        if (new_cap < hi) { gud_g->lru.evict_slot_range(new_cap, hi); }
                        gud_g->borrowed_from_slot = new_cap;
                    }
                } else {
                    if (new_cap < lru_end) { gud_g->lru.evict_slot_range(new_cap, lru_end); }
                    gud_g->borrowed_from_slot = new_cap;
                }
                vram_borrowed = true;
                vram_borrowed_atomic.store(true, std::memory_order_release);
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                void * base = (uint8_t *) gud_g->gud_bank->data + (size_t) gud_g->borrowed_from_slot * slot_nb;
                const size_t avail = (size_t) (tot_s - gud_g->borrowed_from_slot) * slot_nb;
                return { d.buf.get(), base, avail, 0 };
            }
            for (group & g : groups) {
                if (g.id != (int) (&d - devices.data()) || g.n_slots == 0) {
                    continue;
                }
                g.lru.clear_slots_keep_reserved();
                for (int32_t il : g.layers) {
                    layer & l = layers[il];
                    if (l.route_bias != nullptr && !is_supergraph_layer(il)) {
                        std::fill(l.route_bias_host.begin(), l.route_bias_host.end(), 1.0f);
                        ggml_backend_tensor_set(l.route_bias, l.route_bias_host.data(), 0, ggml_nbytes(l.route_bias));
                    }
                }
            }
            vram_borrowed = true;
            vram_borrowed_atomic.store(true, std::memory_order_release);
            ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
            const size_t tail_off = (d.buf_size - need_bytes) & ~255ULL;
            void * base = (uint8_t *) ggml_backend_buffer_get_base(d.buf.get()) + tail_off;
            return { d.buf.get(), base, d.buf_size - tail_off, 0 };
        }
        return {};
    }

    void restore_after_prefill(ggml_backend_t backend) {
        if (!vram_borrowed || !backend) {
            return;
        }
        ggml_backend_synchronize(backend);
        for (size_t id = 0; id < devices.size(); ++id) {
            if (devices[id].backend != backend) {
                continue;
            }
            for (group & g : groups) {
                if (g.id != (int) id || g.n_slots == 0) {
                    continue;
                }
                if (g.gud_bank != nullptr) {
                    if (g.gud_bank->ne[3] > g.n_slots) {
                        const size_t z_off   = (size_t) g.n_slots * g.gud_bank->nb[3];
                        const size_t z_bytes = (size_t) (g.gud_bank->ne[3] - g.n_slots) * g.gud_bank->nb[3];
                        ggml_backend_tensor_memset(g.gud_bank, 0, z_off, z_bytes);
                    }
                    if (g.borrowed_from_slot >= 0) {
                        const int32_t lru_end = g.n_slots - g.lru.n_ephemeral;
                        if (g.borrowed_from_slot < lru_end) {
                            g.lru.restore_slot_range(g.borrowed_from_slot, lru_end);
                        }
                        g.borrowed_from_slot = -1;
                    }
                } else {
                    for (ggml_tensor * bank : g.banks) {
                        if (bank != nullptr && bank->ne[2] > g.n_slots) {
                            const size_t z_off   = (size_t) g.n_slots * bank->nb[2];
                            const size_t z_bytes = (size_t) (bank->ne[2] - g.n_slots) * bank->nb[2];
                            ggml_backend_tensor_memset(bank, 0, z_off, z_bytes);
                        }
                    }
                }
            }
            if (devices[id].buf) {
                ggml_backend_buffer_set_usage(devices[id].buf.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
            }
        }
        ab_wave.wait();
        ab_wave.drain_dma(0);
        ab_wave.drain_dma(1);
        vram_borrowed = false;
        vram_borrowed_atomic.store(false, std::memory_order_release);
        ram_admit_cv.notify_one();
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, int64_t dst_e_off = 0) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        if (b.cached->type != dst->type ||
            (b.cached->flags & GGML_TENSOR_FLAG_WHT32) != (dst->flags & GGML_TENSOR_FLAG_WHT32)) {
            return 0;
        }
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        const int32_t valid_cap_raw = (vram_borrowed && g.gud_bank != nullptr && g.borrowed_from_slot >= 0)
            ? g.borrowed_from_slot
            : (vram_borrowed ? 0 : g.n_slots);
        const int32_t valid_cap = std::max<int32_t>(0, valid_cap_raw - g.lru.n_ephemeral);
        if (slots != nullptr && slots[e] < valid_cap) {
            ggml_tensor * bank = g.banks[b.ip];
            const size_t mat_sz = bank_matrix_bytes(bank);
            int64_t n = 1;
            while (bank->nb[2] == mat_sz && e + n <= last && slots[e + n] < valid_cap && slots[e + n] == slots[e] + n) {
                n++;
            }

            ggml_reset(ctx_views.get());
            ggml_tensor * src_view = (n == 1)
                ? ggml_view_2d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], bank->nb[1], slots[e]*bank->nb[2])
                : ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
            ggml_tensor * dst_view = (n == 1)
                ? ggml_view_2d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  dst->nb[1],  (e - dst_e_off)*dst->nb[2])
                : ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  (e - dst_e_off)*dst->nb[2]);
            ggml_backend_view_init(src_view);
            ggml_backend_view_init(dst_view);
            ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

            stats_copy.hits  += n;
            stats_copy.bytes += (size_t) n * mat_sz;

            return n;
        }

        // i380 (100% lossless): Reuse Tier-2 Wired NUMA RAM experts during prefill instead of re-reading from NVMe SSD
        if (g.ram.active() && b.ip < (int32_t) g.ram.banks.size() && g.ram.banks[b.ip] != nullptr &&
            g.ram.types[b.ip] == dst->type && g.ram.banks[b.ip]->nb[2] == dst->nb[2]) {
            const int32_t rslot = g.ram.lookup(b.il, e);
            if (rslot >= 0) {
                g.ram.wait_inflight(rslot);
                int64_t n = 1;
                while (e + n <= last && (vram_borrowed || slots == nullptr || slots[e + n] >= g.n_slots) &&
                       g.ram.lookup(b.il, e + n) == rslot + n) {
                    g.ram.wait_inflight(rslot + (int32_t) n);
                    n++;
                }
                const ggml_tensor * rbank = g.ram.banks[b.ip];
                const size_t expert_size  = dst->nb[2];
                const size_t copy_bytes   = (size_t) n * expert_size;
                ggml_backend_tensor_set_async(backend, dst,
                    (const uint8_t *) rbank->data + (size_t) rslot * rbank->nb[2],
                    (size_t) (e - dst_e_off) * expert_size, copy_bytes);

                stats_copy.hits  += n;
                stats_copy.bytes += copy_bytes;

                return n;
            }
        }

        return 0;
    }

    int32_t prune_prefill_ssd_experts(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * ids,
                                      std::vector<int32_t> & ids_data, std::vector<bool> & used, bool rewrite_gpu_ids = true) {
        // i539 (100% lossless Pillar A Prefill Topic-Adaptive Cache Seeding):
        // Record prompt routing hotness during prefill (ids->ne[1] >= 17), boost VRAM CRF for RAM-resident topic experts,
        // and asynchronously pre-admit top-hot prompt SSD experts into Tier-2 RAM so decode step 1 starts warm on new topics.
        static const int32_t prefill_seed_budget = [] {
            const char * v = getenv("LLAMA_MOE_PREFILL_SEED_MAX");
            return (v && *v) ? std::clamp(atoi(v), 0, 16) : 4;
        }();
        if (prefill_seed_budget > 0 && !is_draft_model && ids != nullptr && ids->ne[1] >= 17 && w != nullptr) {
            const auto it_s = bindings.find(w);
            if (it_s != bindings.end() && it_s->second.ip == 0) {
                const int32_t il_s = it_s->second.il;
                if (il_s >= 0 && il_s < (int32_t) layers.size() && layers[il_s].ig >= 0) {
                    const int32_t ig_s = layers[il_s].ig;
                    group & g_s = groups[ig_s];
                    const int32_t n_exp = (int32_t) used.size();
                    const int32_t * slots_s = (il_s < (int32_t) g_s.lru.slot_map.size()) ? g_s.lru.slot_map[il_s] : nullptr;
                    std::vector<int32_t> hw(n_exp, 0);
                    const size_t ss0 = ids->nb[0] / sizeof(int32_t);
                    const size_t ss1 = ids->nb[1] / sizeof(int32_t);
                    for (int64_t i1 = 0; i1 < ids->ne[1]; ++i1) {
                        for (int64_t i0 = 0; i0 < ids->ne[0]; ++i0) {
                            const int32_t id = ids_data[i1 * ss1 + i0 * ss0];
                            if (id >= 0 && id < n_exp) {
                                hw[id] += (i0 == 0 ? 3 : (i0 == 1 ? 2 : 1));
                            }
                        }
                    }
                    std::vector<std::pair<int32_t, int32_t>> hot;
                    hot.reserve(32);
                    for (int32_t e = 0; e < n_exp; ++e) {
                        if (hw[e] >= 3) {
                            hot.emplace_back(hw[e], e);
                        }
                    }
                    std::sort(hot.begin(), hot.end(), [](const auto & a, const auto & b) {
                        return a.first != b.first ? a.first > b.first : a.second < b.second;
                    });
                    int32_t seeded_ram = 0;
                    int32_t boosted_crf = 0;
                    for (const auto & kv : hot) {
                        const int32_t e = kv.second;
                        const bool in_vram = (slots_s != nullptr && slots_s[e] < g_s.n_slots);
                        if (in_vram) { continue; }
                        if (boosted_crf < prefill_seed_budget * 2) {
                            const int32_t key = g_s.lru.make_key(il_s, e);
                            if (key >= 0 && key < (int32_t) g_s.lru.crf.size()) {
                                g_s.lru.crf[key] = std::max(g_s.lru.crf[key], 2.5f) + 0.5f;
                                g_s.lru.last_use[key] = g_s.lru.clock[il_s];
                            }
                            boosted_crf++;
                        }
                        if (g_s.ram.active() && seeded_ram < prefill_seed_budget) {
                            const int32_t rslot = g_s.ram.lookup(il_s, e);
                            if (rslot >= 0) {
                                g_s.ram.touch(rslot);
                            } else {
                                ram_admit_enqueue(ig_s, il_s, e, /*is_tail=*/true);
                                seeded_ram++;
                            }
                        }
                        if (boosted_crf >= prefill_seed_budget * 2 && seeded_ram >= prefill_seed_budget) {
                            break;
                        }
                    }
                }
            }
        }
        if (prefill_ssd_keep <= 0.0f || prefill_ssd_keep >= 1.0f || is_draft_model || exact_recovery_mode) {
            return -1;
        }
        if (ids == nullptr || ids->ne[1] <= 32 || w == nullptr) {
            return -1;
        }
        if (!prefill_ubatch_counted) {
            prefill_tokens_seen += ids->ne[1];
            prefill_ubatch_counted = true;
        }
        float eff_keep = prefill_ssd_keep;
        if (prefill_ssd_adaptive) {
            static const float keep_mid = [] {
                const char * v = getenv("LLAMA_MOE_PREFILL_SSD_KEEP_MID");
                return v && *v ? std::clamp((float) atof(v), 0.0f, 1.0f) : 0.65f;
            }();
            static const float keep_high = [] {
                const char * v = getenv("LLAMA_MOE_PREFILL_SSD_KEEP_HIGH");
                return v && *v ? std::clamp((float) atof(v), 0.0f, 1.0f) : 0.45f;
            }();
            if (ids->ne[1] <= 256 && prefill_tokens_seen <= 512) {
                eff_keep = 1.0f;
            } else if (prefill_tokens_seen <= 2048) {
                eff_keep = std::max(prefill_ssd_keep, keep_mid);
            } else if (prefill_tokens_seen <= 8192) {
                eff_keep = std::max(prefill_ssd_keep, keep_high);
            } else {
                eff_keep = prefill_ssd_keep;
            }
            if (eff_keep >= 1.0f) {
                return -1;
            }
        }
        // Only prune quantized types where all-zero blocks decode to exact 0.0f
        if (w->type != GGML_TYPE_MXFP4 && w->type != GGML_TYPE_Q4_0 && w->type != GGML_TYPE_Q4_K &&
            w->type != GGML_TYPE_Q6_K  && w->type != GGML_TYPE_Q8_0) {
            return -1;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return -1;
        }
        const int32_t il = it->second.il;
        // Anchor layers (e.g. 0, 1, 38, 39) stay 100% exact
        if (il < 0 || il >= (int32_t) layers.size() ||
            (il < (int32_t) ssd_anchor_mask.size() && ssd_anchor_mask[il] != 0)) {
            return -1;
        }
        const group & g = groups[layers[il].ig];
        const int32_t n_expert = (int32_t) used.size();
        const int32_t * slots  = g.lru.slot_map[il];

        // Weighted hit count per expert (protect top-1/top-2 router picks 3x/2x)
        std::vector<int32_t> hit_w(n_expert, 0);
        const size_t s0 = ids->nb[0] / sizeof(int32_t);
        const size_t s1 = ids->nb[1] / sizeof(int32_t);
        for (int64_t i1 = 0; i1 < ids->ne[1]; ++i1) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; ++i0) {
                const int32_t id = ids_data[i1 * s1 + i0 * s0];
                if (id >= 0 && id < n_expert) {
                    hit_w[id] += (i0 == 0 ? 3 : (i0 == 1 ? 2 : 1));
                }
            }
        }

        // Partition: Tier-1 VRAM & Tier-2 Wired RAM are always kept (0 SSD cost); collect Tier-3 SSD used experts
        std::vector<std::pair<int32_t, int32_t>> ssd_used;
        ssd_used.reserve(n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            if (!used[e]) { continue; }
            const bool in_vram = (slots != nullptr && slots[e] < g.n_slots);
            const bool in_ram  = (g.ram.active() && g.ram.lookup(il, e) >= 0);
            if (!in_vram && !in_ram) {
                ssd_used.emplace_back(hit_w[e], e);
            }
        }

        const size_t n_keep = std::max<size_t>(1, (size_t) std::ceil(ssd_used.size() * (double) eff_keep));
        if (n_keep >= ssd_used.size()) {
            return -1;
        }

        std::sort(ssd_used.begin(), ssd_used.end(), [](const auto & a, const auto & b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });

        std::vector<uint8_t> pruned(n_expert, 0);
        const int32_t e_zero = ssd_used[n_keep].second;
        for (size_t i = n_keep; i < ssd_used.size(); ++i) {
            const int32_t e = ssd_used[i].second;
            pruned[e] = 1;
            used[e]   = false;
        }

        if (!rewrite_gpu_ids) {
            return -1;
        }

        // Rewrite pruned expert IDs to e_zero (whose slice in dst is zeroed by sched_copy_experts)
        for (int64_t i1 = 0; i1 < ids->ne[1]; ++i1) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; ++i0) {
                int32_t & id = ids_data[i1 * s1 + i0 * s0];
                if (id >= 0 && id < n_expert && pruned[id]) {
                    id = e_zero;
                }
            }
        }

        ggml_backend_tensor_set_async(backend, const_cast<ggml_tensor *>(ids), ids_data.data(), 0, ggml_nbytes(ids));
        return e_zero;
    }

    bool prepare_cpu(const ggml_tensor * cpu_map) {
        const auto it = layer_of_cpu_map.find(cpu_map);
        if (it == layer_of_cpu_map.end()) {
            return false;
        }
        if (async_populate && ram_hook_registered) {
            return true;
        }
        const int32_t il = it->second;
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        if (g.ram.active() && (!l.cpu_experts.empty() || pop_any_active())) {
            using clk = std::chrono::steady_clock;
            const clk::time_point tw0 = timing ? clk::now() : clk::time_point();
            reap_populate_ram_async();
            if (!l.cpu_experts.empty()) {
                const int32_t * cmap = (const int32_t *) l.cpu_map->data;
                for (int32_t e : l.cpu_experts) {
                    g.ram.wait_inflight(cmap[e]);
                }
            }
            if (timing) {
                const double dt = std::chrono::duration<double>(clk::now() - tw0).count();
                (last_n_tok <= 16 ? tm_small : tm_large).prefetch += dt;
                tm_prepare_cpu_last += dt;
            }
        }
        return true;
    }

    static bool ram_hook_is_inflight(void * ctx, const struct ggml_tensor * src0, int32_t slot) {
        if (ctx == nullptr || src0 == nullptr || slot < 0) {
            return false;
        }
        const auto * self = static_cast<const impl *>(ctx);
        const auto it = self->ram_bank_group.find(src0);
        if (it == self->ram_bank_group.end()) {
            return false;
        }
        const group * g = it->second;
        if (!g->ram.inflight || slot >= g->ram.n_slots) {
            return false;
        }
        return g->ram.inflight[slot].load(std::memory_order_acquire) != 0;
    }

    static void ram_hook_wait_slots(void * ctx, const struct ggml_tensor * src0, const int32_t * slots, const uint8_t * wait_mask, int n) {
        if (ctx == nullptr || src0 == nullptr) {
            return;
        }
        auto * self = static_cast<impl *>(ctx);
        const auto it = self->ram_bank_group.find(src0);
        if (it == self->ram_bank_group.end()) {
            return;
        }
        const group * g = it->second;
        using clk = std::chrono::steady_clock;
        const clk::time_point tw0 = clk::now();
        const bool is_gu_bank = (g->ram.banks.size() == 3) && (src0 == g->ram.banks[0] || src0 == g->ram.banks[1]);
        self->reap_populate_ram_for_slots(g, slots, wait_mask, n, is_gu_bank);
        const int32_t g_idx = (int32_t) (g - self->groups.data());
        if (wait_mask != nullptr) {
            for (int i = 0; i < n; ++i) {
                if (wait_mask[i] != 0) {
                    const int32_t s = slots != nullptr ? slots[i] : i;
                    if (!is_gu_bank || !self->is_slot_in_pop_st(g, s)) {
                        if (g->ram.inflight && s >= 0 && s < g->ram.n_slots &&
                            g->ram.inflight[s].load(std::memory_order_acquire) != 0) {
                            self->ram_warm_boost(g_idx, s);
                        }
                        g->ram.wait_inflight(s);
                    }
                }
            }
        } else if (slots != nullptr && n > 0) {
            for (int i = 0; i < n; ++i) {
                const int32_t s = slots[i];
                if (!is_gu_bank || !self->is_slot_in_pop_st(g, s)) {
                    if (g->ram.inflight && s >= 0 && s < g->ram.n_slots &&
                        g->ram.inflight[s].load(std::memory_order_acquire) != 0) {
                        self->ram_warm_boost(g_idx, s);
                    }
                    g->ram.wait_inflight(s);
                }
            }
        }
        const double dt = std::chrono::duration<double>(clk::now() - tw0).count();
        if (dt * 1000.0 > 500.0) {
            LLAMA_LOG_WARN("moe_cache: ram_hook_wait_slots STALL %.1f ms (n=%d, gu_only=%d, pop_mask=0x%x)\n",
                dt * 1000.0, n, is_gu_bank ? 1 : 0, (unsigned) self->pop_active_mask.load(std::memory_order_acquire));
        }
        (self->last_n_tok <= 16 ? self->tm_small : self->tm_large).prefetch += dt;
        self->tm_prepare_cpu_last += dt;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        prefill_tokens_seen = 0;
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];

        using clk = std::chrono::steady_clock;
        const clk::time_point st_t0 = clk::now();
        clk::time_point st_mark = st_t0;
        double st_scan_ms = 0, st_sync_ms = 0, st_plan_ms = 0, st_dspin_ms = 0;
        double st_pref_ms = 0, st_upload_ms = 0, st_winf_ms = 0, st_evict_ms = 0, st_meta_ms = 0;
        auto st_lap = [&](double & acc_ms) {
            const clk::time_point t = clk::now();
            acc_ms += std::chrono::duration<double>(t - st_mark).count() * 1000.0;
            st_mark = t;
        };
        const clk::time_point t_entry = timing ? st_t0 : clk::time_point();
        clk::time_point t_mark = t_entry;
        auto lap = [&](double & acc) {
            if (timing) {
                const clk::time_point t = clk::now();
                acc += std::chrono::duration<double>(t - t_mark).count();
                t_mark = t;
            }
        };
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tok  = ggml_nelements(sel)/n_used;
        last_n_tok = n_tok;
        if (dyn_sg_enable && (n_tok > 8 || exact_recovery_mode || route_profile == 2)) {
            demote_all_dyn_sg();
        }
        // a new ubatch: signalled by llama_context (begin_ubatch); without that signal, inferred from the layer order
        const bool new_ub = ubatch_signalled ? ubatch_started : !(last_il_any >= 0 && il > last_il_any);
        ubatch_started = false;
        if (new_ub) {
            on_new_ubatch(n_tok, t_entry);
        }
        last_il_any = il;

        timers & tm = n_tok <= 16 ? tm_small : tm_large;
        if (timing) {
            if (!new_ub && tm_last_il >= 0) {
                const double gap = std::max(0.0, std::chrono::duration<double>(t_entry - tm_last_exit).count() - tm_prepare_cpu_last);
                tm.between += gap;
                if (n_tok == 1 && gap > tok_max_between) {
                    tok_max_between    = gap;
                    tok_max_between_il = il;
                }
                if (stall_log && n_tok == 1 && gap > 0.250) {
                    double av, ca, ws;
                    llama_mem_state(av, ca, ws);
                    const int    kind = wk_kind.load(std::memory_order_acquire);
                    const double wk_ms = kind ? (std::chrono::steady_clock::now().time_since_epoch().count() - wk_t0.load(std::memory_order_relaxed))/1e6 : 0.0;
                    size_t qn;
                    {
                        std::lock_guard<std::mutex> lock(io_mutex);
                        qn = io_jobs.size();
                    }
                    n_stalls++;
                    LLAMA_LOG_INFO("llama_moe_cache: STALL #%zu layer %d gap %.1f ms (token #%lld %s): kernel %.1f ms over the gap; "
                        "avail %.2f -> %.2f GiB, sys cache %.2f -> %.2f GiB, working set %.2f -> %.2f GiB; "
                        "worker %s %.1f MiB for %.1f ms, queue %zu\n",
                        n_stalls, il, gap*1000.0, (long long) gen_run, defer_on ? "on" : "off",
                        llama_process_kernel_ms() - stall_kern_exit, stall_avail0, av, stall_cache0, ca, stall_ws0, ws,
                        kind == 1 ? "prefetch" : kind == 2 ? "evict" : kind == 3 ? "stage" : kind == 4 ? "cached-read" : "idle",
                        wk_bytes.load(std::memory_order_relaxed)/1048576.0, wk_ms, qn);
                }
            } else {
                tm.ubatches++;
            }
            tm_prepare_cpu_last = 0.0;
            tm.layers++;
            const size_t pf = llama_page_fault_count();
            if (tm_last_faults != 0 && pf >= tm_last_faults) {
                tm.faults += pf - tm_last_faults;
            }
            tm_last_faults = pf;
        }
        lap(tm.scan);
        st_lap(st_scan_ms);

        ids.resize(ggml_nelements(sel));
        const size_t sel_nb = ggml_nbytes(sel);
        const auto aux_it = l.graph_aux_by_slots.find(lookup);
        const ggml_tensor * pred_t = (aux_it != l.graph_aux_by_slots.end()) ? aux_it->second.pred_ids : nullptr;
        const ggml_tensor * wt_t   = (aux_it != l.graph_aux_by_slots.end()) ? aux_it->second.weights_src : nullptr;
        const bool has_pred = lookahead_k > 0 && n_tok <= 32 && pred_t != nullptr && pred_t->buffer != nullptr &&
                              ggml_is_contiguous(pred_t) && pred_t->type == GGML_TYPE_I32 &&
                              pred_t->ne[1] == n_tok &&
                              il + lookahead_dist < (int32_t) layers.size() && layers[il + lookahead_dist].ig >= 0;
        const size_t pred_nb = has_pred ? ggml_nbytes(pred_t) : 0;
        const bool is_dyn_sg_layer = dyn_sg_enable && !is_draft_model && il >= 0 && il < (int32_t) dyn_sg_active.size() && dyn_sg_active[il] != 0;
        const bool has_weights = (skip_wt_ratio > 0.0f || ssd_async_tail || adap_k_enable || is_dyn_sg_layer || batch_cpu_cap > 0) && n_tok <= 32 && wt_t != nullptr && wt_t->buffer != nullptr &&
                                 ggml_is_contiguous(wt_t) && wt_t->type == GGML_TYPE_F32 &&
                                 ggml_nelements(wt_t) == (int64_t) ids.size();
        const size_t wt_nb = has_weights ? ggml_nbytes(wt_t) : 0;
        // i416.1 + i420 + i468: Try HIP-graph-safe coherent router mailbox first (zero SDMA D2H, zero KFD ioctl!)
        // Even when has_pred is true, prefer zero-sync mailbox for ids+weights (skipping optional lookahead D2H sync).
        bool used_mailbox = false;
        if (n_tok <= 32 && devices[g.id].read_router_mailbox_fn != nullptr) {
            if (has_weights) {
                weights_buf.resize(ids.size());
            }
            const ggml_tensor * sel_raw = sel;
            while (sel_raw != nullptr && sel_raw->src[0] != nullptr &&
                   (sel_raw->op == GGML_OP_RESHAPE || sel_raw->op == GGML_OP_CONT || sel_raw->op == GGML_OP_VIEW)) {
                if (sel_raw->op == GGML_OP_VIEW && (sel_raw->view_offs != 0 || sel_raw->nb[0] != sizeof(int32_t))) {
                    break;
                }
                if (sel_raw->op == GGML_OP_CONT && sel_raw->src[0]->nb[0] != sizeof(int32_t)) {
                    break;
                }
                sel_raw = sel_raw->src[0];
            }
            const ggml_tensor * wt_raw = has_weights ? wt_t : nullptr;
            while (wt_raw != nullptr && wt_raw->src[0] != nullptr &&
                   (wt_raw->op == GGML_OP_RESHAPE || wt_raw->op == GGML_OP_CONT || wt_raw->op == GGML_OP_VIEW)) {
                if (wt_raw->op == GGML_OP_VIEW && (wt_raw->view_offs != 0 || wt_raw->nb[0] != sizeof(float))) {
                    break;
                }
                if (wt_raw->op == GGML_OP_CONT && wt_raw->src[0]->nb[0] != sizeof(float)) {
                    break;
                }
                wt_raw = wt_raw->src[0];
            }
            used_mailbox = devices[g.id].read_router_mailbox_fn(
                backend, sel_raw ? sel_raw->data : sel->data, wt_raw ? wt_raw->data : nullptr,
                ids.data(), ids.size(), has_weights ? weights_buf.data() : nullptr);
        }
        if (!used_mailbox) {
            const size_t need_pin = GGML_PAD(sel_nb, 64) + GGML_PAD(pred_nb, 64) + GGML_PAD(wt_nb, 64);
            if (need_pin > d2h_pin_cap) {
                ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
                if (hbt != nullptr) {
                    const size_t alloc_sz = std::max<size_t>(need_pin, 65536);
                    d2h_pin_buf.reset(ggml_backend_buft_alloc_buffer(hbt, alloc_sz));
                    d2h_pin_ptr = d2h_pin_buf ? (uint8_t *) ggml_backend_buffer_get_base(d2h_pin_buf.get()) : nullptr;
                    d2h_pin_cap = d2h_pin_ptr ? alloc_sz : 0;
                }
            }
            uint8_t * pin_sel  = d2h_pin_ptr ? d2h_pin_ptr : nullptr;
            uint8_t * pin_pred = pin_sel ? (pin_sel + GGML_PAD(sel_nb, 64)) : nullptr;
            uint8_t * pin_wt   = pin_pred ? (pin_pred + GGML_PAD(pred_nb, 64)) : nullptr;
            ggml_backend_tensor_get_async(backend, sel, pin_sel ? (void *) pin_sel : (void *) ids.data(), 0, sel_nb);
            if (has_pred && !used_mailbox) {
                pred_ids_buf.resize(ggml_nelements(pred_t));
                ggml_backend_tensor_get_async(backend, pred_t, pin_pred ? (void *) pin_pred : (void *) pred_ids_buf.data(), 0, pred_nb);
            }
            if (has_weights) {
                weights_buf.resize(ids.size());
                ggml_backend_tensor_get_async(backend, wt_t, pin_wt ? (void *) pin_wt : (void *) weights_buf.data(), 0, wt_nb);
            }
            ggml_backend_synchronize(backend);
            if (pin_sel) {
                memcpy(ids.data(), pin_sel, sel_nb);
                if (has_pred)    { memcpy(pred_ids_buf.data(), pin_pred, pred_nb); }
                if (has_weights) { memcpy(weights_buf.data(), pin_wt, wt_nb); }
            }
        }
        lap(tm.sync);
        st_lap(st_sync_ms);
        if ((n_tok <= 16 || (n_tok <= 32 && scan_verify_ubatch)) && !draft_mode) {
            cooc_update(il, n_tok, n_used, ids.data());
            am_evict.observe_layer(il, n_tok, n_used, ids.data(), has_weights ? weights_buf.data() : nullptr, (int32_t) tok_gen);
        }

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        // Super-Graph layers use full admission (share_q = 0) during prompt eval so prompt topic experts populate VRAM before decode
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.capacity() && !is_supergraph_layer(il) ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        const bool to_worker = async_io && (n_tok <= 32 || prompt_async_on);

        // i16: upload the fills deferred by the last ubatch, before plan() so that they count as hits
        size_t commit_bytes = 0;
        if (!pend[il].empty()) {
            int32_t * slots = g.lru.slot_map[il];
            llama_memory_ranges mr_ev;
            for (const pending & p : pend[il]) {
                if (g.lru.key_of[p.s] != p.key) {
                    n_commit_stale++; // the slot was given to another expert meanwhile
                    continue;
                }
                if (p.early) {
                    // i27: the bytes are on the device already; only the bookkeeping is left
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const size_t sz = llama_moe_expert_bytes(l.experts[ip]);
                        mr_ev.push_back({ (const uint8_t *) l.experts[ip]->data + (size_t) p.e*l.experts[ip]->nb[2], sz });
                    }
                    slots[p.e] = p.s;
                    if (!last_cpu_tok.empty() && should_evict_layer(il)) {
                        last_cpu_tok[il][p.e] = -1;
                    }
                    n_commit_staged++;
                    continue;
                }
                if (early_on) {
                    n_commit_late++;
                }
                static const bool nostage = [] { const char * v = getenv("LLAMA_MOE_CACHE_DEFER_NOSTAGE"); return v && atoi(v) != 0; }();
                // a layer can go several ubatches without a copy() (e.g. the last layer when a ubatch has no outputs);
                // if its staging half was reused meanwhile, the staged bytes are gone: upload from the mmap instead
                const bool fresh  = dstages[g.id] && dstages[g.id]->tok[p.half] == p.tok;
                const bool staged = !nostage && fresh && p.done->load(std::memory_order_acquire);
                if (!fresh) {
                    n_commit_reused++;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w  = l.experts[ip];
                    const size_t        sz = llama_moe_expert_bytes(w);
                    const uint8_t * src_e  = (const uint8_t *) w->data + (size_t) p.e*w->nb[2];
                    // debug: LLAMA_MOE_CACHE_DEFER_VERIFY=1 compares the staged copy with the mmap before the upload
                    static const bool verify = [] { const char * v = getenv("LLAMA_MOE_CACHE_DEFER_VERIFY"); return v && atoi(v) != 0; }();
                    if (verify && staged && memcmp(p.ptr[ip], src_e, sz) != 0) {
                        size_t off = 0;
                        while (off < sz && p.ptr[ip][off] == src_e[off]) { off++; }
                        const defer_stage & ds = *dstages[g.id];
                        const size_t rel = (size_t) (p.ptr[ip] - ds.base);
                        LLAMA_LOG_WARN("DEFER_VERIFY: mismatch tok %lld layer %d expert %d tensor %zu slot %d: first diff at %zu of %zu; "
                            "staging half %zu offset %zu; half tok %lld/%lld used %zu/%zu\n",
                            (long long) tok_gen, il, p.e, ip, p.s, off, sz, rel/ds.cap, rel%ds.cap,
                            (long long) ds.tok[0], (long long) ds.tok[1], ds.used[0], ds.used[1]);
                    }
                    ggml_backend_tensor_set_async(backend, g.banks[ip], staged ? p.ptr[ip] : src_e, (size_t) p.s*g.banks[ip]->nb[2], sz);
                    commit_bytes += sz;
                    mr_ev.push_back({ src_e, sz });
                }
                slots[p.e] = p.s;
                if (!last_cpu_tok.empty() && should_evict_layer(il)) {
                    last_cpu_tok[il][p.e] = -1; // i18.2: its host pages are evicted below, so it is cold again
                }
                (staged ? n_commit_staged : n_commit_fallback)++;
            }
            pend[il].clear();
            if (!mr_ev.empty() && should_evict_layer(il)) {
                if (to_worker) {
                    worker_push(true, std::move(mr_ev));
                } else {
                    evict_ranges(mr_ev);
                }
            }
        }

        // i27 / i29a: upload the other device's staged deferred fills now, while that device is idle
        if (early_on && n_tok <= 16) {
            for (size_t jl = 0; jl < pend.size(); ++jl) {
                if (pend[jl].empty() || layers[jl].ig < 0) {
                    continue;
                }
                group & gj = groups[layers[jl].ig];
                if (gj.id == g.id || !dstages[gj.id]) {
                    continue;
                }
                ggml_backend_t bj = devices[gj.id].backend;
                for (pending & p : pend[jl]) {
                    if (p.early || gj.lru.key_of[p.s] != p.key || dstages[gj.id]->tok[p.half] != p.tok ||
                        !p.done->load(std::memory_order_acquire)) {
                        continue;
                    }
                    for (size_t ip = 0; ip < layers[jl].experts.size(); ++ip) {
                        const size_t sz = llama_moe_expert_bytes(layers[jl].experts[ip]);
                        ggml_backend_tensor_set_async(bj, gj.banks[ip], p.ptr[ip], (size_t) p.s*gj.banks[ip]->nb[2], sz);
                    }
                    p.early = true;
                    n_commit_early++;
                }
            }
        }

        // i274/i276.1: Scan-resistant speculative verify — only on single-seq verify ubatches with per-group zero-slots
        static const bool scan_resist = [] {
            const char * v = getenv("LLAMA_MOE_CACHE_SCAN_RESIST");
            return !v || atoi(v) != 0;
        }();
        const bool sg_only_g = !g.layers.empty() && std::all_of(g.layers.begin(), g.layers.end(),
            [&](int32_t il_g) { return is_supergraph_layer(il_g); });
        const int32_t g_zero = (g.n_slots >= (int32_t) g.layers.size() * g.lru.n_expert || sg_only_g) ? 0 : n_zero;
        const uint8_t * draft_only_ptr = nullptr;
        if (!is_draft_model && scan_resist && scan_verify_ubatch && has_cpu && n_tok > 1 && n_tok <= 32 && g_zero > 0) {
            scan_draft_only.assign((size_t) n_expert_model, 1);
            // i313/i324: Exempt anchor token 0 AND any Wired-RAM expert hit by >= 2 tokens in the verify batch (0 heap allocs/layer)
            scan_hit_cnt.assign((size_t) n_expert_model, 0);
            auto & draft_only_mask = scan_draft_only;
            auto & hit_cnt = scan_hit_cnt;
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int32_t k = 0; k < n_used; ++k) {
                    const int32_t e = ids[t * n_used + k];
                    if (e >= 0 && e < n_expert_model) {
                        if (t == 0) {
                            draft_only_mask[e] = 0; // anchor token 0 is always accepted
                        } else {
                            // i506 (Pillar B): Scale-invariant multi-token consensus (prevents mt2 explosion at B=9..16)
                            static const bool mt_scaled_on = [] {
                                const char * v = getenv("LLAMA_MOE_MT_SCALED");
                                return v == nullptr || *v == '\0' || atoi(v) != 0;
                            }();
                            const int32_t mt_min_hits = (mt_scaled_on && n_tok >= 8)
                                ? std::max<int32_t>(2, (int32_t) ((n_tok + 3) / 4))
                                : 2;
                            if (hit_cnt[e] < mt_min_hits) {
                                hit_cnt[e]++;
                                if (hit_cnt[e] >= mt_min_hits && g.ram.active() && g.ram.lookup(il, e) >= 0) {
                                    draft_only_mask[e] = 0;
                                }
                            }
                        }
                    }
                }
            }
            draft_only_ptr = draft_only_mask.data();
        }

        const bool ram_active = g.ram.active();
        // i346: Extend no_ssd_fill to n_tok <= 32 so prompt eval routed via Tier-2 RAM never flushes VRAM with cold SSD misses
        const bool no_ssd_fill = !is_draft_model && ram_active && has_cpu && g_zero > 0 &&
            !is_supergraph_layer(il) && !is_full_resident_layer(il) && n_tok <= 32;
        const int32_t eff_exact_fill_max   = is_draft_model ? dspark_exact_fill_max   : exact_fill_max;
        const float   eff_exact_min_crf    = is_draft_model ? dspark_exact_min_crf    : exact_min_crf;
        const float   eff_exact_vict_ratio = is_draft_model ? dspark_exact_vict_ratio : exact_vict_ratio;
        const bool exact_gating = eff_exact_fill_max >= 0 && has_cpu && g_zero > 0 &&
            !is_supergraph_layer(il) && n_tok <= 32 && g.lru.n_filled == g.lru.capacity();
        // i333 + i372 + i424: Spread RAM->VRAM promotion across heavy layers; burst-refill up to exact_fill_max+8 (10)
        // via async ram_ring (zero SSD I/O) when post-borrow slots are open or layer il is below its AdapMoE target.
        const bool fast_ram_h2d = ram_active && !g.banks.empty() && !l.experts.empty() &&
                                  g.banks[0]->type == l.experts[0]->type;
        const bool burst_refill = !is_draft_model && fast_ram_h2d &&
            g.lru.adap_alloc && il >= 0 && il < (int32_t) g.lru.target_layer.size() &&
            g.lru.n_res_layer[il] < g.lru.target_layer[il];
        const int32_t eff_ub_cap_raw = burst_refill
            ? (eff_exact_fill_max + 8)
            : (fast_ram_h2d ? (eff_exact_fill_max + (n_tok >= 4 ? 2 : 1)) : eff_exact_fill_max);
        // i477 + i486 (S6 W-TinyLFU): cap per-step H2D promotions to <= 8 (fast domain warm-up without thrash)
        static const int32_t tinylfu_max_promo = [] {
            const char * v = getenv("LLAMA_MOE_TINYLFU_MAX_PROMO");
            return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 1, 16) : 8;
        }();
        const int32_t eff_ub_cap = (!is_draft_model && g.lru.tinylfu_enable && !burst_refill)
            ? std::min<int32_t>(eff_ub_cap_raw, tinylfu_max_promo)
            : eff_ub_cap_raw;
        const int32_t rem_fills = std::max<int32_t>(0, eff_ub_cap - ubatch_exact_fills);
        const int32_t layer_max_fills = !exact_gating ? 0 :
            (ubatch_exact_fills >= eff_exact_fill_max ? std::min<int32_t>(1, rem_fills) : rem_fills);
        const moe_cache_lru::exact_gate gate {
            exact_gating,
            layer_max_fills,
            eff_exact_min_crf,
            eff_exact_vict_ratio,
            &exact_gate_fills,
            &exact_gate_to_cpu,
            &exact_gate_no_ram,
            &exact_gate_low_crf,
            &exact_gate_capped,
            no_ssd_fill,
            (n_tok >= 2 && n_tok <= 32 && !scan_hit_cnt.empty()) ? scan_hit_cnt.data() : nullptr,
            apex_part,
            apex_min_tok,
        };
        auto in_ram = [&](int32_t e) -> bool {
            if (!ram_active) { return true; }
            const int32_t rs = g.ram.lookup(il, e);
            if (rs < 0) { return false; }
            return !g.ram.inflight || g.ram.inflight[rs].load(std::memory_order_acquire) == 0;
        };

        // i431 + i431.1: Safety fallback BEFORE g.lru.plan() if copy() runs without a preceding begin_decode_step()
        if (should_commit_deferred_h2d(g)) {
            commit_deferred_h2d_group(g, /*host_sync=*/ false);
        }

        // i475: Clear previous ubatch's ephemeral pinned-DMA PCIeCoExec mappings for layer il before planning
        if (!l.eph_experts.empty()) {
            int32_t * sm = g.lru.slot_map[il];
            if (sm != nullptr) {
                for (int32_t e : l.eph_experts) {
                    if (e >= 0 && e < n_expert_model && sm[e] >= g.n_slots - g.lru.n_ephemeral && sm[e] < g.n_slots) {
                        sm[e] = g.n_slots;
                    }
                }
            }
            l.eph_experts.clear();
        }

        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tok, n_used, g_zero, n_cpu, fills, cpu, n_hit,
                /*strict_batch=*/false, draft_only_ptr, gate, in_ram, /*track_adap=*/(n_tok <= 32))) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (exact_gating) {
            ubatch_exact_fills += (int32_t) fills.size();
        }
        // i475 (100% lossless Pinned-Only PCIeCoExec): steal up to k=2 heavy multi-token Tier-2 RAM experts
        // ONLY when ALL projections pass is_pinned_dma() (zero CPU copy_pool memcpy, 20 GB/s parallel SDMA || 88 GB/s CPU).
        if (!is_draft_model && g.lru.n_ephemeral >= 2 && n_tok >= 2 && n_tok <= 32 && has_cpu &&
            ram_active && fast_ram_h2d && !direct && !vram_borrowed && !cpu.empty() &&
            !is_supergraph_layer(il) && !is_full_resident_layer(il) && !g.tid_preresolve &&
            !devices[g.id].ram_ring.pinned_spans.empty()) {
            const int32_t bank_cap = g.lru.n_ephemeral / 2;
            const int32_t eph_base = (g.n_slots - g.lru.n_ephemeral) + ((il & 1) * bank_cap);
            std::vector<std::pair<int32_t, int32_t>> cands;
            cands.reserve(cpu.size());
            for (const auto & cf : cpu) {
                const int32_t e = cf.expert;
                const int32_t rs = g.ram.lookup(il, e);
                if (rs < 0 || (g.ram.inflight && g.ram.inflight[rs].load(std::memory_order_acquire) != 0)) {
                    continue;
                }
                bool all_pinned = true;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    if (ip >= g.ram.banks.size() || g.ram.banks[ip]->type != g.banks[ip]->type ||
                        (g.banks[ip]->flags & GGML_TENSOR_FLAG_WHT32)) {
                        all_pinned = false; break;
                    }
                    const size_t mat_sz = bank_matrix_bytes(g.banks[ip]);
                    const uint8_t * rsrc = (const uint8_t *) g.ram.banks[ip]->data + (size_t) rs * g.ram.banks[ip]->nb[2];
                    if (!devices[g.id].ram_ring.is_pinned_dma(rsrc, mat_sz)) {
                        all_pinned = false; break;
                    }
                }
                if (!all_pinned) { continue; }
                int32_t hits = 0;
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[t * n_used + k] == e) { ++hits; break; }
                    }
                }
                if (hits >= 2) {
                    cands.push_back({ hits, e });
                }
            }
            if (!cands.empty()) {
                std::sort(cands.begin(), cands.end(), [](const auto & a, const auto & b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                });
                const int32_t n_steal = std::min<int32_t>(bank_cap, (int32_t) cands.size());
                int32_t * sm = g.lru.slot_map[il];
                for (int32_t k = 0; k < n_steal; ++k) {
                    const int32_t e = cands[k].second;
                    const int32_t s_eph = eph_base + k;
                    sm[e] = s_eph;
                    l.eph_experts.push_back(e);
                    fills.push_back({ e, s_eph });
                    auto it_c = std::find_if(cpu.begin(), cpu.end(), [e](const auto & cf) { return cf.expert == e; });
                    if (it_c != cpu.end()) { cpu.erase(it_c); }
                }
            }
        }
        if (dyn_sg_enable && !is_draft_model && il >= 0 && il < (int32_t) dyn_sg_active.size() && dyn_sg_active[il] != 0) {
            const uint64_t tot = g.lru.hit_cnt[il] + g.lru.miss_cnt[il];
            if (n_tok > 8 || exact_recovery_mode || route_profile == 2 ||
                (tot > 0 && (double) g.lru.hit_cnt[il] / (double) tot < 0.94)) {
                dyn_sg_active[il]      = 0;
                dyn_sg_high_streak[il] = 0;
                dyn_sg_demotions++;
            }
        }

        if (n_tok == 1) {
            tok_fills_n += fills.size();
            tok_cpu_n   += cpu.size();
        }

        if (ram_active) {
            g.ram.batch_gen++;
        }

        // i16 / i29a: defer this ubatch's fills (n_tok <= 8) BEFORE adaptive-K and dynamic skip so deferred fills
        // are already moved to cpu and marked with zero-slots rather than treated as free VRAM hits.
        std::vector<std::pair<uint8_t *, llama_memory_range>> stage_job;
        std::shared_ptr<std::atomic<bool>> stage_done;
        std::atomic<int> * stage_out = nullptr;
        bool any_requant_l = false;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            if (g.banks[ip]->type != l.experts[ip]->type) { any_requant_l = true; break; }
        }
        if (defer_sel && n_tok <= 16 && has_cpu && to_worker && !direct && !fills.empty() &&
                !is_supergraph_layer(il) && !is_full_resident_layer(il) && !g.tid_preresolve && !any_requant_l &&
                g.id < (int) dstages.size() && dstages[g.id]) {
            defer_stage & ds = *dstages[g.id];
            const int h = (int) (tok_gen & 1);
            if (ds.tok[h] != tok_gen) {
                const auto ts = std::chrono::steady_clock::now();
                uint32_t ds_spin = 0;
                while (ds.outstanding[h].load(std::memory_order_acquire) > 0) {
                    if (++ds_spin < 64u) {
                        std::this_thread::yield(); // a staging job of two ubatches ago is still copying
                    } else {
                        std::this_thread::sleep_for(std::chrono::microseconds(50));
                    }
                }
                const double ds_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
                defer_spin_s += ds_dt;
                st_dspin_ms  += ds_dt * 1000.0;
                ds.used[h] = 0;
                ds.tok[h]  = tok_gen;
            }
            size_t one_need = 0;
            for (const ggml_tensor * w : l.experts) {
                one_need += GGML_PAD(llama_moe_expert_bytes(w), 256);
            }
            if (cpu.empty()) {
                g.lru.token_zero.assign(n_tok, 0);
            }
            int32_t * slots = g.lru.slot_map[il];
            decltype(fills) keep_fills;
            bool full_hit = false;
            for (const auto & f : fills) {
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tok; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == f.expert) {
                            used |= g.lru.token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < n_zero && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    keep_fills.push_back(f);
                    continue;
                }
                if (ds.used[h] + one_need > ds.cap) {
                    full_hit = true;
                    keep_fills.push_back(f);
                    continue;
                }
                if (!stage_done) {
                    stage_done = std::make_shared<std::atomic<bool>>(false);
                    stage_out  = &ds.outstanding[h];
                }
                for (int64_t it = 0; it < n_tok; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == f.expert) {
                            g.lru.token_zero[it] |= 1ull << z;
                        }
                    }
                }
                pending p { f.expert, f.slot, g.lru.key_of[f.slot], {}, stage_done, h, ds.tok[h] };
                for (const ggml_tensor * w : l.experts) {
                    const size_t sz = llama_moe_expert_bytes(w);
                    uint8_t * dstp = ds.base + (size_t) h*ds.cap + ds.used[h];
                    ds.used[h] += GGML_PAD(sz, 256);
                    p.ptr.push_back(dstp);
                    stage_job.push_back({ dstp, { (const uint8_t *) w->data + (size_t) f.expert*w->nb[2], sz } });
                }
                slots[f.expert] = g.lru.n_slots + z;
                cpu.push_back({ f.expert, g.lru.n_slots + z });
                pend[il].push_back(std::move(p));
                n_deferred++;
            }
            if (full_hit) {
                n_defer_full++;
            }
            fills.swap(keep_fills);
        }

        // i18.5 / weight-aware dynamic skip + Phase 4 Policy 1 async SSD tail + i302 margin-gated Adaptive-K + i308 dynamic zero-sync SG + exact L1 renormalization
        size_t n_skip_layer = 0;
        const bool is_extract  = commit_weight_on && !is_draft_model && il >= 0 && il < (int32_t) dspark_extract_mask.size() && dspark_extract_mask[il] != 0;
        const bool is_anchor   = (il >= 0 && il < (int32_t) ssd_anchor_mask.size() && ssd_anchor_mask[il] != 0) || is_extract;
        const bool do_dyn_sg   = dyn_sg_enable && !exact_recovery_mode && route_profile != 2 &&
                                 n_tok <= 16 && !is_draft_model && !is_anchor && !is_supergraph_layer(il) &&
                                 il >= 0 && il < (int32_t) dyn_sg_active.size() && dyn_sg_active[il] != 0;
        const bool do_wt_skip  = !exact_recovery_mode && !do_dyn_sg && (skip_wt_ratio > 0.0f) && has_weights && has_cpu && !cpu.empty();
        // i355: On is_anchor layers (10/40), keep t==0, k<=1, and all multi-token hits 100% exact,
        // while allowing strictly draft_only (t>=1 single-token) rank>=2 cold SSD/CPU tail budgeting.
        const bool anchor_draft_ok = is_anchor && draft_only_ptr != nullptr && n_tok >= 2 && n_tok <= 32 && !is_draft_model;
        const bool do_ssd_tail = !exact_recovery_mode && !do_dyn_sg && ssd_async_tail && g.ram.active() && has_cpu && !cpu.empty() && n_tok <= 32 && (!is_anchor || anchor_draft_ok);
        static const float tat_draft_tau = [] {
            const char * v = getenv("LLAMA_MOE_TAT_DRAFT_TAU");
            return (v && *v) ? std::clamp((float) atof(v), 0.0f, 0.65f) : 0.0f;
        }();
        const bool do_tat_ram  = !exact_recovery_mode && !do_dyn_sg && (tat_ram_tau > 0.0f || tat_draft_tau > 0.0f) && has_weights && has_cpu && !cpu.empty() && n_tok <= 32 && !is_draft_model && !is_anchor;
        const bool is_mid_adap = (il >= 6 && il <= 33);
        const bool do_adap_k   = !exact_recovery_mode && !do_dyn_sg && adap_k_enable && is_mid_adap && has_weights && has_cpu && !cpu.empty() && n_tok <= 32 && !is_draft_model && !is_anchor;
        // i345 + i355 + i371 + i373.5 + i501: Anchor-protected draft-only expert budgeting on target (n_tok=2..32),
        // plus opt-in draft-model (DSpark) CPU cap (100% lossless to target accuracy!) and mid-layer cap (L10..33 !is_anchor).
        const int32_t eff_batch_cpu_cap = is_draft_model
            ? dspark_cpu_cap
            : ((!is_anchor && mid_cpu_cap > 0 && il >= 10 && il <= 33) ? mid_cpu_cap : batch_cpu_cap);
        const bool do_batch_cap = !exact_recovery_mode && !do_dyn_sg && eff_batch_cpu_cap > 0 && has_weights && has_cpu &&
                                  (int32_t) cpu.size() > eff_batch_cpu_cap && n_tok >= 2 && n_tok <= 32 &&
                                  (is_draft_model || !is_anchor || anchor_draft_ok);
        if ((skip_on || do_wt_skip || do_ssd_tail || do_tat_ram || do_adap_k || do_dyn_sg || do_batch_cap) && has_cpu && !cpu.empty()) {
            if (min_rank.size() < (size_t) n_expert_model) {
                min_rank.assign(n_expert_model, 127);
                skip_mark.assign(n_expert_model, 0);
            }
            if (has_weights && max_rel_w.size() < (size_t) n_expert_model) {
                max_rel_w.assign(n_expert_model, 0.0f);
            }
            if (do_batch_cap && batch_mass.size() < (size_t) n_expert_model) {
                batch_mass.assign(n_expert_model, 0.0f);
                batch_dom_r0.assign(n_expert_model, 0);
            }
            if (do_adap_k) {
                if (adap_k_keep_cpu.size() < (size_t) n_expert_model) {
                    adap_k_keep_cpu.assign(n_expert_model, 0);
                }
                adap_k_kept.assign((size_t) n_tok * (size_t) n_used, 0);
            }
            auto expert_contrib_scale = [&](int32_t e) -> float {
                if (e < 0 || e >= n_expert_model) { return 1.0f; }
                if (l.down_rms.size() < (size_t) n_expert_model) {
                    l.down_rms.assign(n_expert_model, -1.0f);
                }
                float rms = l.down_rms[e];
                if (rms < 0.0f && g.ram.active() && !g.ram.banks.empty()) {
                    const int32_t rs = g.ram.lookup(il, e);
                    const ggml_tensor * rb = g.ram.banks.back();
                    if (rs >= 0 && rb != nullptr && rb->type == GGML_TYPE_MXFP4 &&
                        (!g.ram.inflight || g.ram.inflight[rs].load(std::memory_order_acquire) == 0)) {
                        const uint8_t * p = (const uint8_t *) rb->data + (size_t) rs * rb->nb[2];
                        const size_t n_blk = rb->nb[2] / 17;
                        if (n_blk > 0) {
                            const size_t step = std::max<size_t>(1, n_blk / 256);
                            double sum_sq = 0.0;
                            size_t cnt = 0;
                            for (size_t b = 0; b < n_blk; b += step) {
                                const uint8_t e8 = p[b * 17];
                                if (e8 != 0) {
                                    const double sc = std::ldexp(1.0, (int) e8 - 127);
                                    sum_sq += sc * sc;
                                }
                                ++cnt;
                            }
                            rms = cnt > 0 ? (float) std::sqrt(sum_sq / (double) cnt) : 1.0f;
                            l.down_rms[e] = rms;
                            l.down_rms_sum += (double) rms;
                            l.down_rms_cnt++;
                        }
                    }
                }
                if (rms > 0.0f && l.down_rms_cnt >= 8) {
                    const float mean = (float) (l.down_rms_sum / (double) l.down_rms_cnt);
                    if (mean > 1e-12f) {
                        return std::clamp(rms / mean, 0.5f, 2.0f);
                    }
                }
                return 1.0f;
            };
            static const bool ssd_sym_own_t0_rank = [] {
                const char * v = getenv("LLAMA_MOE_SSD_SYM_OWN_T0_RANK");
                return v != nullptr && atoi(v) != 0;
            }();
            static const bool ssd_admit_prio_t0 = [] {
                const char * v = getenv("LLAMA_MOE_SSD_ADMIT_PRIO_T0");
                return v != nullptr && atoi(v) != 0;
            }();
            const bool track_t0_rank = do_ssd_tail && !is_draft_model && (ssd_sym_own_t0_rank || ssd_admit_prio_t0);
            std::vector<int8_t> t0_min_rank;
            if (track_t0_rank) {
                t0_min_rank.assign(n_expert_model, 127);
            }
            const int32_t * slots = g.lru.slot_map[il];
            for (int64_t t = 0; t < n_tok; ++t) {
                float w_max = 0.0f;
                float w_min = (has_weights && n_used > 0) ? weights_buf[t*n_used] : 0.0f;
                int32_t tok_n_vram = 0;
                for (int32_t k = 0; k < n_used; ++k) {
                    const int32_t e = ids[t*n_used + k];
                    if (e >= 0 && e < n_expert_model && slots[e] < g.n_slots) { ++tok_n_vram; }
                    if (has_weights) {
                        const float w = weights_buf[t*n_used + k];
                        w_max = std::max(w_max, w);
                        w_min = std::min(w_min, w);
                    }
                }
                for (int32_t k = 0; k < n_used; ++k) {
                    const int32_t e = ids[t*n_used + k];
                    if (e < 0 || e >= n_expert_model) { continue; }
                    int8_t & r = min_rank[e];
                    r = std::min<int8_t>(r, (int8_t) k);
                    if (track_t0_rank && t == 0) {
                        t0_min_rank[e] = std::min<int8_t>(t0_min_rank[e], (int8_t) k);
                    }
                    if (has_weights && w_max > 1e-8f) {
                        const float rw = weights_buf[t*n_used + k] / w_max;
                        max_rel_w[e] = std::max(max_rel_w[e], rw);
                        if (do_batch_cap) {
                            // i349 + i353.7 + i371 + i395: Contribution-aware (w * MXFP4 down_rms) + calibrated survival depth weighting.
                            const float depth_w = (commit_weight_on && !is_draft_model && t < token_commit_n)
                                ? token_commit_w[t]
                                : (t <= 1 ? 1.0f : 0.25f);
                            batch_mass[e] += weights_buf[t*n_used + k] * (is_draft_model ? 1.0f : expert_contrib_scale(e)) * depth_w;
                            // i345 + i353.7 + i355: Target unconditionally protects t==0, is_anchor k<=1, and Tier-2 RAM k==0/multi-token hits.
                            // i371: Draft model (DSpark) protects k==0 (100% lossless to target output!).
                            // i419.4/i503: Never let t>=1 non-anchor cold SSD misses bypass batch_ssd_cap (matches line 9239; cuts 21-24% cold SSD reads).
                            static const bool batch_dom_ssd_protect = [] {
                                const char * v = getenv("LLAMA_MOE_BATCH_DOM_SSD_PROTECT");
                                return v != nullptr && atoi(v) != 0;
                            }();
                            const bool in_ram_e = !g.ram.active() || g.ram.lookup(il, e) >= 0;
                            const bool multi_tok_protect = (!is_draft_model && draft_only_ptr != nullptr && draft_only_ptr[e] == 0);
                            // i504: Target verifies every draft token strictly (100% lossless to target output).
                            // Previously k==0 on all 5 DSpark rows bypassed LLAMA_DSPARK_CPU_CAP=2 (up to 5 CPU exps/layer).
                            static const bool dspark_t0_only = [] {
                                const char * v = getenv("LLAMA_DSPARK_PROTECT_T0_ONLY");
                                return v == nullptr || *v == '\0' || atoi(v) != 0;
                            }();
                            if (is_draft_model) {
                                if (k == 0 && (!dspark_t0_only || t == 0)) { batch_dom_r0[e] = 2; }
                            } else if (t == 0 || (is_anchor && k <= 1)) {
                                batch_dom_r0[e] = 2;
                            } else if ((k == 0 || multi_tok_protect) && (in_ram_e || batch_dom_ssd_protect)) {
                                if (batch_dom_r0[e] < 1) { batch_dom_r0[e] = 1; }
                            }
                        }
                    }
                }
                if (do_adap_k) {
                    // i317: VRAM-Density + Step-Confidence Expert Pruning on middle layers 6..33
                    // Only prunes rank 4..5 CPU/SSD misses when step is high-confidence (route_profile == 1) AND VRAM already holds >= 4/6 experts
                    int32_t n_vram = 0;
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = ids[t*n_used + k];
                        if (e >= 0 && e < n_expert_model && slots[e] < g.n_slots) { ++n_vram; }
                    }
                    const bool prune_tail = (route_profile == 1) && (n_vram >= 4);
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = ids[t*n_used + k];
                        if (e < 0 || e >= n_expert_model) { continue; }
                        const bool in_vram = (slots[e] < g.n_slots);
                        if (in_vram || !prune_tail || k < 4) {
                            adap_k_kept[(size_t) t*n_used + k] = 1;
                            if (!in_vram) {
                                adap_k_keep_cpu[e] = 1;
                            }
                        } else {
                            adap_k_pruned_slots++;
                        }
                    }
                }
            }
            // i409.5 (B1) + i411.5 (B2): Per-token structural-risk protection (t==0 + RISK_CRITICAL) & CARE cumulative-mass admission
            const bool use_b1_b2 = !is_draft_model && !exact_recovery_mode && token_risk_n > 0 && (do_ssd_tail || do_batch_cap);
            std::vector<uint8_t> b1_protected;
            std::vector<uint8_t> b2_care_keep;
            if (use_b1_b2) {
                b1_protected.assign(n_expert_model, 0);
                b2_care_keep.assign(n_expert_model, 0);
                const int32_t n_layers_tot = (int32_t) layers.size();
                const bool in_think_regime = (token_tau_mass_base <= 0.78f);
                const float depth_ramp = (il >= n_layers_tot - 2) ? 0.15f
                    : ((il > n_layers_tot - 7) ? 0.025f * (float) (il - (n_layers_tot - 7)) : 0.0f);
                for (int64_t t = 0; t < n_tok; ++t) {
                    const uint8_t risk = (t < token_risk_n) ? token_risk_mask[t] : (t == 0 ? 2u : 1u);
                    if (t == 0) {
                        for (int32_t k = 0; k < n_used; ++k) {
                            const int32_t e = ids[t * n_used + k];
                            if (e >= 0 && e < n_expert_model) {
                                b1_protected[e] = 1;
                                if (do_batch_cap) {
                                    batch_dom_r0[e] = 2;
                                }
                            }
                        }
                        continue;
                    }
                    if (risk >= 2u) {
                        const int32_t k_prot = in_think_regime ? 2 : 3;
                        const int32_t k_dom  = in_think_regime ? 1 : 2;
                        for (int32_t k = 0; k < std::min(n_used, k_prot); ++k) {
                            const int32_t e = ids[t * n_used + k];
                            if (e >= 0 && e < n_expert_model) {
                                // i504: Guard t>=1 RISK_CRITICAL cold-SSD bypass (matches i419.4 line 9247 & b1 line 9173).
                                static const bool b2_no_cold_ssd = [] {
                                    const char * v = getenv("LLAMA_MOE_B2_NO_COLD_SSD");
                                    return v == nullptr || *v == '\0' || atoi(v) != 0;
                                }();
                                const bool in_ram_e = g.ram.active() && g.ram.lookup(il, e) >= 0;
                                if (in_ram_e || (!in_think_regime && !b2_no_cold_ssd)) {
                                    b1_protected[e] = 1;
                                }
                                // i419.4: Never let t>=1 cold SSD misses bypass batch_ssd_cap (avoids synchronous NVMe reap in moe_io_cb)
                                if (do_batch_cap && k < k_dom && in_ram_e) {
                                    if (batch_dom_r0[e] < 1) { batch_dom_r0[e] = 1; }
                                }
                            }
                        }
                        continue;
                    }
                    if (has_weights && n_used <= 16) {
                        float w_reg[16];
                        float w_tot = 0.0f, w_acc = 0.0f;
                        uint16_t admit = 0;
                        for (int32_t k = 0; k < n_used; ++k) {
                            const int32_t e = ids[t * n_used + k];
                            if (e < 0 || e >= n_expert_model) { w_reg[k] = 0.0f; continue; }
                            w_reg[k] = weights_buf[t * n_used + k] * expert_contrib_scale(e);
                            w_tot += w_reg[k];
                            const bool is_warm = (slots[e] < g.n_slots) || (g.ram.active() && g.ram.lookup(il, e) >= 0);
                            if (is_warm) {
                                admit |= (uint16_t) (1u << k);
                                w_acc += w_reg[k];
                            }
                        }
                        const float risk_delta = (risk == 0u) ? -0.05f : 0.0f;
                        const float think_delta = in_think_regime ? -0.12f : 0.0f;
                        // i426.5 + i427 (B6): Modulate per-token CARE tau_eff by DSpark survival weight sv[t] when active
                        const float sv_t = (commit_weight_on && !is_draft_model && t >= 0 && t < 32 && t < token_commit_n && token_commit_w[t] >= 0.0f)
                            ? token_commit_w[t] : 1.0f;
                        const float sv_delta = -0.15f * std::clamp(1.0f - sv_t, 0.0f, 1.0f);
                        const float tau_eff = std::clamp(token_tau_mass_base + risk_delta + think_delta + sv_delta + depth_ramp, 0.50f, 0.88f);
                        if (w_acc < tau_eff * w_tot || admit == 0) {
                            int32_t cold_ord[16], n_cold = 0;
                            for (int32_t k = 0; k < n_used; ++k) {
                                if (!(admit & (1u << k))) { cold_ord[n_cold++] = k; }
                            }
                            std::sort(cold_ord, cold_ord + n_cold, [&](int32_t a, int32_t b) { return w_reg[a] > w_reg[b]; });
                            for (int32_t c = 0; c < n_cold && (w_acc < tau_eff * w_tot || admit == 0); ++c) {
                                const int32_t idx = cold_ord[c];
                                admit |= (uint16_t) (1u << idx);
                                w_acc += w_reg[idx];
                            }
                        }
                        for (int32_t k = 0; k < n_used; ++k) {
                            if (admit & (1u << k)) {
                                const int32_t e = ids[t * n_used + k];
                                // i504: Keep ALL Tier-2 RAM hits protected while stopping b2_care_keep from
                                // overriding SSD_MASS_TAU=1.01 & BATCH_SSD_CAP=1 on cold SSD misses (5.76 ms/exp).
                                static const bool b2_no_cold_ssd_c = [] {
                                    const char * v = getenv("LLAMA_MOE_B2_NO_COLD_SSD");
                                    return v == nullptr || *v == '\0' || atoi(v) != 0;
                                }();
                                if (e >= 0 && e < n_expert_model && slots[e] >= g.n_slots) {
                                    const bool in_ram_c = !g.ram.active() || g.ram.lookup(il, e) >= 0;
                                    if (!b2_no_cold_ssd_c || in_ram_c) {
                                        b2_care_keep[e] = 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (const auto & f : cpu) {
                const bool by_rank = skip_on && min_rank[f.expert] >= skip_rank;
                const bool by_wt   = do_wt_skip && min_rank[f.expert] > 0 && max_rel_w[f.expert] < skip_wt_ratio;
                // Policy 1 + i345 + i355 (MoE-Spec) + i409.5/i411.5 (B1/B2):
                // Never drop experts needed by t==0 / RISK_CRITICAL or retained by CARE cumulative-mass gate!
                const bool protected_e = use_b1_b2 && (b1_protected[f.expert] != 0 || b2_care_keep[f.expert] != 0);
                const bool is_draft_only_e = (draft_only_ptr != nullptr && draft_only_ptr[f.expert] != 0);
                const bool is_ssd_miss = do_ssd_tail && (g.ram.lookup(il, f.expert) < 0) && (!is_anchor || is_draft_only_e);
                static const int32_t ssd_mid_min_rank = [] {
                    const char * v = getenv("LLAMA_MOE_SSD_MID_MIN_RANK");
                    return (v && *v) ? std::clamp(atoi(v), 1, 6) : 0;
                }();
                const bool is_mid_ssd_layer = !is_anchor && il >= 4 && il <= (int32_t) layers.size() - 5;
                static const bool ssd_draft_all_r0 = [] {
                    const char * v = getenv("LLAMA_MOE_SSD_DRAFT_R0");
                    return v != nullptr && atoi(v) != 0;
                }();
                const bool in_t0_e = track_t0_rank && (t0_min_rank[f.expert] < 127);
                const bool is_mt_draft_e = track_t0_rank && ssd_sym_own_t0_rank && !in_t0_e && !is_draft_only_e;
                const int32_t eff_ssd_min_rank = is_anchor
                    ? std::max(ssd_skip_min_rank, 2)
                    : ((ssd_mid_min_rank > 0 && is_mid_ssd_layer)
                        ? ssd_mid_min_rank
                        : ((is_draft_only_e || is_mt_draft_e) ? (ssd_draft_all_r0 ? 0 : std::min(ssd_skip_min_rank, 1)) : ssd_skip_min_rank));
                // i504 + i533 (Pillar B): Symmetric cold-SSD tail skip on non-anchor layers (keeps 100% VRAM, 100% RAM, 100% anchors).
                // When LLAMA_MOE_SSD_SYM_OWN_T0_RANK=1, check t==0's own min rank (stops t>=1 draft tokens from rescuing
                // t==0 rank>=sym_max cold tail experts) and apply ssd_draft_all_r0 symmetrically to multi-token draft-only cold misses.
                static const int32_t ssd_sym_max_rank = [] {
                    const char * v = getenv("LLAMA_MOE_SSD_SYM_MAX_RANK");
                    return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 0, 6) : 0;
                }();
                const int32_t sym_chk_rank = (track_t0_rank && ssd_sym_own_t0_rank && in_t0_e)
                    ? (int32_t) t0_min_rank[f.expert]
                    : (int32_t) min_rank[f.expert];
                const bool is_cold_ssd_e = (g.ram.lookup(il, f.expert) < 0);
                const bool by_ssd_sym = !is_draft_model && !is_anchor && do_ssd_tail && ssd_sym_max_rank > 0 &&
                                        is_cold_ssd_e &&
                                        (sym_chk_rank >= ssd_sym_max_rank ||
                                         (ssd_sym_own_t0_rank && ssd_draft_all_r0 && is_mt_draft_e));
                const bool by_ssd_tail = by_ssd_sym || (!protected_e && is_ssd_miss &&
                                         min_rank[f.expert] >= eff_ssd_min_rank &&
                                         (use_b1_b2 ? true : (!has_weights || max_rel_w[f.expert] < ssd_mass_tau)));
                // i478 + i487 (Draft-Only Interior Gating): When tat_draft_tau > 0, keep t==0 (anchor token) and
                // multi-token RAM hits 100% EXACT (eliminates XML/code typos!), and prune only single-token draft-only
                // (t>=1, rank>=2) tail experts with max_rel_w < max(tat_ram_tau, tat_draft_tau) (Twin v5.2 +6.5 t/s, kld=0.004).
                const bool by_tat_ram = !protected_e && do_tat_ram && min_rank[f.expert] >= 2 &&
                                        (is_draft_only_e
                                            ? (max_rel_w[f.expert] < std::max(tat_ram_tau, tat_draft_tau))
                                            : (tat_draft_tau <= 0.0f && max_rel_w[f.expert] < tat_ram_tau));
                const bool by_adap_k = !protected_e && do_adap_k && !adap_k_keep_cpu[f.expert];
                const bool by_dyn_sg = !protected_e && do_dyn_sg && min_rank[f.expert] > 0;
                if (by_rank || by_wt || by_ssd_tail || by_tat_ram || by_adap_k || by_dyn_sg) {
                    skip_mark[f.expert] = 1;
                    n_skip_layer++;
                    if (by_dyn_sg) {
                        dyn_sg_skipped_misses++;
                    } else if (by_adap_k) {
                        adap_k_skipped_cpu_exps++;
                    } else if (by_ssd_tail) {
                        ssd_tail_async_skipped++;
                        float prio_w = (float) std::max<int32_t>(1, 7 - sym_chk_rank) *
                            (il >= 38 ? 3.0f : (il >= 15 ? 2.5f : (is_anchor ? 1.5f : 0.5f)));
                        if (track_t0_rank && ssd_admit_prio_t0) {
                            if (in_t0_e) {
                                prio_w *= (t0_min_rank[f.expert] <= 1) ? 4.0f : 2.5f;
                            } else if (draft_only_ptr != nullptr && !is_draft_only_e) {
                                prio_w *= 2.0f;
                            } else if (min_rank[f.expert] == 0) {
                                prio_w *= 1.5f;
                            }
                        }
                        ram_admit_enqueue(l.ig, il, f.expert, /*is_tail=*/true, prio_w);
                    }
                }
            }
            // i312: Batch-Mass-Ranked CPU/SSD Budget Cap for speculative verify batches
            if (do_batch_cap) {
                // i506 (Pillar B): Two-tier dom_r0 cap (tier 2 = t==0 / anchor k<=1 exact unbounded;
                // tier 1 = t>=1 non-anchor k==0 / multi_tok / RISK_CRITICAL capped at LLAMA_MOE_BATCH_DOM_CAP by survival-weighted mass).
                static const int32_t batch_dom_cap = [] {
                    const char * v = getenv("LLAMA_MOE_BATCH_DOM_CAP");
                    return (v != nullptr && *v != '\0') ? std::max<int32_t>(0, atoi(v)) : 0;
                }();
                struct bcap_cand { int32_t e; bool in_ram; uint8_t dom_tier; float score; };
                std::vector<bcap_cand> cands;
                cands.reserve(cpu.size());
                for (const auto & f : cpu) {
                    if (skip_mark[f.expert]) { continue; }
                    const bool in_ram = g.ram.active() && g.ram.lookup(il, f.expert) >= 0;
                    const uint8_t dom_tier = batch_dom_r0[f.expert];
                    const float score = batch_mass[f.expert] * (in_ram ? 1.75f : 1.0f);
                    cands.push_back({ f.expert, in_ram, dom_tier, score });
                }
                if ((int32_t) cands.size() > eff_batch_cpu_cap) {
                    std::sort(cands.begin(), cands.end(), [](const bcap_cand & a, const bcap_cand & b) {
                        if (a.dom_tier != b.dom_tier) { return a.dom_tier > b.dom_tier; }
                        return a.score > b.score;
                    });
                    int32_t kept_ram = 0;
                    int32_t kept_ssd = 0;
                    for (const auto & c : cands) {
                        if (c.dom_tier >= 2) {
                            if (c.in_ram) { kept_ram++; } else { kept_ssd++; }
                            continue;
                        }
                        if (c.dom_tier == 1 && (batch_dom_cap <= 0 || is_draft_model || (kept_ram + kept_ssd) < batch_dom_cap)) {
                            if (c.in_ram) { kept_ram++; } else { kept_ssd++; }
                            continue;
                        }
                        if (c.in_ram || is_draft_model) {
                            if ((kept_ram + kept_ssd) < eff_batch_cpu_cap) {
                                kept_ram++;
                            } else {
                                skip_mark[c.e] = 1;
                                n_skip_layer++;
                                batch_cap_skipped++;
                            }
                        } else {
                            if (kept_ssd < batch_ssd_cap && (kept_ram + kept_ssd) < eff_batch_cpu_cap) {
                                kept_ssd++;
                            } else {
                                skip_mark[c.e] = 1;
                                n_skip_layer++;
                                batch_cap_skipped++;
                                if (g.ram.active()) {
                                    const float prio_w = (float) std::max<int32_t>(1, 7 - (int32_t) min_rank[c.e]) *
                                        (il >= 38 ? 3.0f : (il >= 15 ? 2.5f : (is_anchor ? 1.5f : 0.5f)));
                                    ram_admit_enqueue(l.ig, il, c.e, /*is_tail=*/false, prio_w);
                                }
                            }
                        }
                    }
                }
            }
            // i412.5 (B3): Record per-token skip counts across layers for surgical 1-token exact re-verify
            if (n_skip_layer > 0 && !is_draft_model && n_tok <= 32) {
                for (int64_t t = 0; t < n_tok; ++t) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = ids[t * n_used + k];
                        if (e >= 0 && e < n_expert_model && skip_mark[e]) {
                            step_tok_skips[t]++;
                        }
                    }
                }
            }
            // i357.5 + i361.5 + i371 + i373.5 + i501: ZERO_BYPASS low-miss elimination (target + opt-in DSpark draft model)
            if (!exact_recovery_mode && has_weights && n_tok >= 2 && n_tok <= 32 &&
                ((is_draft_model && dspark_cpu_cap > 0) ||
                 (!is_draft_model && (!is_anchor || anchor_draft_ok) && draft_only_ptr != nullptr))) {
                int32_t kept_cnt = 0;
                int32_t kept_e[2] = { -1, -1 };
                for (const auto & f : cpu) {
                    if (!skip_mark[f.expert]) {
                        if (kept_cnt < 2) {
                            kept_e[kept_cnt] = f.expert;
                        }
                        kept_cnt++;
                        if (kept_cnt > 2) { break; }
                    }
                }
                bool can_zero_bypass = false;
                if (is_draft_model) {
                    if (kept_cnt == 1) {
                        can_zero_bypass = (min_rank[kept_e[0]] >= 2);
                    } else if (kept_cnt == 2) {
                        can_zero_bypass = (min_rank[kept_e[0]] >= 2 && min_rank[kept_e[1]] >= 2);
                    }
                } else {
                    const bool mid_wide = (!is_anchor && mid_cpu_cap > 0 && il >= 10 && il <= 33);
                    if (kept_cnt == 1) {
                        const int32_t e0 = kept_e[0];
                        const int32_t req_rank = is_anchor ? 3 : (mid_wide ? 1 : 2);
                        can_zero_bypass = (draft_only_ptr[e0] != 0 && min_rank[e0] >= req_rank);
                    } else if (kept_cnt == 2 && !is_anchor) {
                        const int32_t e0 = kept_e[0], e1 = kept_e[1];
                        const int32_t req_rank = mid_wide ? 2 : 3;
                        can_zero_bypass = (draft_only_ptr[e0] != 0 && min_rank[e0] >= req_rank &&
                                           draft_only_ptr[e1] != 0 && min_rank[e1] >= req_rank);
                    }
                }
                if (can_zero_bypass) {
                    for (int32_t ki = 0; ki < kept_cnt; ++ki) {
                        const int32_t e0 = kept_e[ki];
                        skip_mark[e0] = 1;
                        n_skip_layer++;
                        batch_cap_skipped++;
                        if (g.ram.active() && g.ram.lookup(il, e0) < 0) {
                            const float prio_w = (float) std::max<int32_t>(1, 7 - (int32_t) min_rank[e0]) *
                                (il >= 38 ? 3.0f : (il >= 15 ? 2.5f : (is_anchor ? 1.5f : 0.5f)));
                            ram_admit_enqueue(l.ig, il, e0, /*is_tail=*/false, prio_w);
                        }
                    }
                }
            }
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int32_t k = 0; k < n_used; ++k) {
                    const int32_t e = ids[t*n_used + k];
                    if (e < 0 || e >= n_expert_model) { continue; }
                    min_rank[e] = 127;
                    if (has_weights) { max_rel_w[e] = 0.0f; }
                    if (do_batch_cap) { batch_mass[e] = 0.0f; batch_dom_r0[e] = 0; }
                }
            }
        }
        if (l.renorm_dev != nullptr && n_tok <= 32) {
            const int32_t rd_n_used = (int32_t) l.renorm_dev->ne[1];
            GGML_ASSERT(l.renorm_host.size() >= (size_t) n_tok * (size_t) rd_n_used);
            std::fill_n(l.renorm_host.begin(), (size_t) n_tok * (size_t) rd_n_used, 1.0f);
            if (do_adap_k) {
                for (int64_t t = 0; t < n_tok; ++t) {
                    float s_all = 0.0f, s_kept = 0.0f;
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = ids[t*n_used + k];
                        if (e < 0 || e >= n_expert_model) { continue; }
                        const float w = weights_buf[t*n_used + k];
                        s_all += w;
                        if ((adap_k_kept[(size_t) t*n_used + k] || adap_k_keep_cpu[e]) && (skip_mark.empty() || !skip_mark[e])) {
                            s_kept += w;
                        }
                    }
                    const float factor = (s_kept > 1e-6f) ? std::min(s_all / s_kept, 2.0f) : 1.0f;
                    for (int32_t k = 0; k < n_used && k < rd_n_used; ++k) {
                        const int32_t e = ids[t*n_used + k];
                        const bool is_kept = (e >= 0 && e < n_expert_model) &&
                                             (adap_k_kept[(size_t) t*n_used + k] || adap_k_keep_cpu[e]) &&
                                             (skip_mark.empty() || !skip_mark[e]);
                        l.renorm_host[(size_t) t*rd_n_used + k] = is_kept ? factor : 0.0f;
                    }
                }
            } else if (has_weights && n_skip_layer > 0) {
                for (int64_t t = 0; t < n_tok; ++t) {
                    float s_all = 0.0f, s_kept = 0.0f;
                    for (int32_t k = 0; k < n_used; ++k) {
                        const int32_t e = ids[t*n_used + k];
                        if (e < 0 || e >= n_expert_model) { continue; }
                        const float   w = weights_buf[t*n_used + k];
                        s_all += w;
                        if (skip_mark.empty() || !skip_mark[e]) {
                            s_kept += w;
                        }
                    }
                    const float factor = s_kept > 1e-6f ? std::min(s_all / s_kept, 2.0f) : 1.0f;
                    for (int32_t k = 0; k < n_used && k < rd_n_used; ++k) {
                        const int32_t e = ids[t*n_used + k];
                        const bool is_skipped = (e >= 0 && e < n_expert_model) && !skip_mark.empty() && skip_mark[e] != 0;
                        l.renorm_host[(size_t) t*rd_n_used + k] = is_skipped ? 0.0f : factor;
                    }
                }
            }
            set_meta_async(backend, l.renorm_dev, l.renorm_host.data(), (size_t) n_tok * (size_t) rd_n_used * sizeof(float));
            if (l.renorm_cpu != nullptr && l.renorm_cpu->data != nullptr) {
                std::memcpy(l.renorm_cpu->data, l.renorm_host.data(), (size_t) n_tok * (size_t) rd_n_used * sizeof(float));
            }
        }
        if (do_adap_k && !adap_k_keep_cpu.empty()) {
            for (int64_t t = 0; t < n_tok; ++t) {
                for (int32_t k = 0; k < n_used; ++k) {
                    const int32_t e = ids[t*n_used + k];
                    if (e >= 0 && e < n_expert_model) { adap_k_keep_cpu[e] = 0; }
                }
            }
        }
        if (n_tok == 1 && ab_prev_gen) {
            const int a = defer_on ? 1 : 0;
            n_skipped_arm[a] += n_skip_layer;
            n_cpu_arm[a]     += cpu.size();
        }
        n_skipped_total += n_skip_layer;
        n_cpu_total     += cpu.size();
        auto skipped = [&](int32_t e) { return n_skip_layer > 0 && skip_mark[e] != 0; };
        // i431: Defer zero-copy pinned RAM->VRAM promotions by 1 ubatch (zero stream 0 H2D stall on layer il!)
        struct defer_fill_entry { moe_cache_lru::fill f; int32_t rs; };
        std::vector<defer_fill_entry> layer_defer_fills;
        if (h2d_defer_on && !is_draft_model && n_tok <= 32 && has_cpu && g_zero > 0 && ram_active &&
            fast_ram_h2d && !direct && !is_supergraph_layer(il) && !is_full_resident_layer(il) &&
            !g.tid_preresolve && !fills.empty() &&
            devices[g.id].h2d_begin_fn != nullptr &&
            devices[g.id].h2d_copy_deferred_fn != nullptr &&
            devices[g.id].h2d_wait_deferred_fn != nullptr) {
            if (cpu.empty()) {
                g.lru.token_zero.assign(n_tok, 0);
            }
            std::vector<moe_cache_lru::fill> keep_fills;
            keep_fills.reserve(fills.size());
            int32_t * slot_map_l = (int32_t *) l.slot_map->data;
            for (const auto & f : fills) {
                if (g.lru.n_ephemeral > 0 && f.slot >= g.n_slots - g.lru.n_ephemeral) {
                    keep_fills.push_back(f);
                    continue;
                }
                const int32_t rs = g.ram.lookup(il, f.expert);
                bool can_defer = (rs >= 0) &&
                    (!g.ram.inflight || g.ram.inflight[rs].load(std::memory_order_acquire) == 0);
                if (can_defer && pop_any_active() && is_expert_in_pop_lanes(il, f.expert)) {
                    can_defer = false;
                }
                if (can_defer) {
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        if (ip >= g.ram.banks.size() || g.ram.banks[ip]->type != g.banks[ip]->type ||
                            (g.banks[ip]->flags & GGML_TENSOR_FLAG_WHT32)) {
                            can_defer = false; break;
                        }
                        const size_t mat_sz = bank_matrix_bytes(g.banks[ip]);
                        const uint8_t * rsrc = (const uint8_t *) g.ram.banks[ip]->data + (size_t) rs * g.ram.banks[ip]->nb[2];
                        const bool staged_ok = devices[g.id].ram_ring.ready() && devices[g.id].h2d_event_record_fn != nullptr;
                        if (!staged_ok && !devices[g.id].ram_ring.is_pinned_dma(rsrc, mat_sz)) {
                            can_defer = false; break;
                        }
                    }
                }
                int32_t z_pick = -1;
                if (can_defer) {
                    uint32_t used_mask = 0;
                    for (int32_t tt = 0; tt < (int32_t) n_tok; ++tt) {
                        for (int32_t kk = 0; kk < n_used; ++kk) {
                            if (ids[tt * n_used + kk] == f.expert) {
                                used_mask |= g.lru.token_zero[tt];
                                break;
                            }
                        }
                    }
                    for (int32_t z = 0; z < g_zero && z < 32; ++z) {
                        if ((used_mask & (1u << z)) == 0) { z_pick = z; break; }
                    }
                }
                if (can_defer && z_pick >= 0 && (size_t) rs < g.ram.dma_pin_cnt.size() && g.ram.dma_pin_cnt[rs] < 250) {
                    for (int32_t tt = 0; tt < (int32_t) n_tok; ++tt) {
                        for (int32_t kk = 0; kk < n_used; ++kk) {
                            if (ids[tt * n_used + kk] == f.expert) {
                                g.lru.token_zero[tt] |= (1u << z_pick);
                                break;
                            }
                        }
                    }
                    const int32_t z_slot = g.lru.n_slots + z_pick;
                    slot_map_l[f.expert] = z_slot;
                    g.lru.pin_deferred(f.slot);
                    g.ram.dma_pin_cnt[rs]++;
                    cpu.push_back({ f.expert, z_slot });
                    layer_defer_fills.push_back({ f, rs });
                } else {
                    keep_fills.push_back(f);
                }
            }
            if (!layer_defer_fills.empty()) {
                fills = std::move(keep_fills);
            }
        }
        std::vector<ram_load_item> ram_loads;
        static const bool zero_doorbell_on = [] {
            const char * v = getenv("LLAMA_MOE_ZERO_DOORBELL");
            return v != nullptr && atoi(v) != 0;
        }();
        if (has_cpu && (!zero_doorbell_on || !cpu.empty() || !l.cpu_experts.empty())) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            if (ram_active) {
                for (const auto & f : cpu) {
                    if (skipped(f.expert)) {
                        continue; // dropped: no CPU compute, its zero slot gives 0 on the device
                    }
                    const int32_t rs = g.ram.lookup(il, f.expert);
                    if (rs >= 0) {
                        if (g.ram.inflight && g.ram.inflight[rs].load(std::memory_order_acquire) != 0) {
                            ram_warm_boost(l.ig, rs);
                        }
                        // i394 + i501 (Survivor 3B): Defer Tier-2 RAM LRU touch for draft-only tokens until post-verify commit_accepted_tokens()
                        if (accepted_commit_on && !is_draft_model && n_tok >= 2 && n_tok <= 32) {
                            int32_t min_t = (int32_t) n_tok;
                            for (int32_t tt = 0; tt < (int32_t) n_tok && min_t > 0; ++tt) {
                                for (int32_t kk = 0; kk < n_used; ++kk) {
                                    if (ids[tt * n_used + kk] == f.expert) {
                                        min_t = tt;
                                        break;
                                    }
                                }
                            }
                            if (min_t == 0) {
                                g.ram.touch(rs);
                            } else if (min_t < 32) {
                                // Pin slot for this batch without advancing LRU ref_bit so later alloc_slot() in copy() cannot evict it before CPU split reads it
                                g.ram.pinned_gen[rs] = g.ram.batch_gen;
                                pending_ram_touches[min_t].push_back({ l.ig, rs });
                            }
                        } else {
                            g.ram.touch(rs);
                        }
                        cpu_map[f.expert] = rs;
                        l.cpu_experts.push_back(f.expert);
                        ram_hits_cpu++;
                        if (lookahead_k > 0 && !la_pushed_tok.empty() && la_pushed_tok[il][f.expert] == tok_gen) {
                            la_ram_hits++;
                        }
                    } else {
                        const int32_t ns = g.ram.alloc_slot(il, f.expert, /*speculative=*/false, &g.lru);
                        if (ns >= 0) {
                            // i541 (D-P1-16 / Strata #5814): hard mutual-exclusion assertion — sync admission must never alias an async inflight slot
                            GGML_ASSERT(!g.ram.inflight || g.ram.inflight[ns].load(std::memory_order_acquire) == 0);
                            ram_loads.push_back({ il, f.expert, ns });
                            cpu_map[f.expert] = ns;
                            l.cpu_experts.push_back(f.expert);
                            ram_misses_ssd++;
                        }
                    }
                }
            } else {
                for (const auto & f : cpu) {
                    if (skipped(f.expert)) {
                        continue; // dropped: no CPU compute, its zero slot gives 0 on the device
                    }
                    cpu_map[f.expert] = f.expert;
                    l.cpu_experts.push_back(f.expert);
                }
            }
            if (do_adap_k && l.cpu_experts.empty()) {
                adap_k_zero_bypass_layers++;
            }
        }
        if (do_dyn_sg && (!has_cpu || l.cpu_experts.empty())) {
            dyn_sg_bypassed_steps++;
        }
        // i277 / Batch 7: Keep Tier-2 RAM touch for RAM-hit fills across all ram_active groups so lookahead never evicts fill_ram_slots.
        if (ram_active && !fills.empty()) {
            for (const auto & f : fills) {
                const int32_t rs = g.ram.lookup(il, f.expert);
                if (rs >= 0) {
                    g.ram.touch(rs);
                }
            }
        }
        lap(tm.plan);
        st_lap(st_plan_ms);
        if (!ram_loads.empty()) {
            if (timing) {
                for (const auto & it : ram_loads) {
                    for (const ggml_tensor * w : layers[it.il].experts) {
                        tm.prefetch_bytes += llama_moe_expert_bytes(w);
                    }
                }
            }
            if (!submit_populate_ram_async(g, ram_loads)) {
                populate_ram_slots(g, ram_loads);
            }
        }

        // prefetch the host pages of every expert this layer still reads from the mmap (uploads and CPU misses) in one
        // call: large concurrent reads instead of single-thread 4K faults inside the uploads and the CPU matmul
        // i14: in generation-sized ubatches the CPU-miss ranges go to the worker first (the matmul waits on in-flight pages
        // instead of the whole read blocking here); the upload ranges stay synchronous so the uploads never take 4K faults
        const bool use_reader_fill = reader != nullptr && reader->ok && !direct;

        llama_memory_ranges mr_cpu;
        if ((!direct && !use_reader_fill && !fills.empty()) || (!ram_active && !cpu.empty())) {
            llama_memory_ranges mr;
            mr.reserve(l.experts.size()*(fills.size() + cpu.size()));
            for (const ggml_tensor * w : l.experts) {
                const size_t sz = llama_moe_expert_bytes(w);
                if (!direct && !use_reader_fill) {
                    for (const auto & f : fills) { mr.push_back({ (const uint8_t *) w->data + (size_t) f.expert*w->nb[2], sz }); }
                }
                if (ram_active) { continue; }
                for (const auto & f : cpu) {
                    if (skipped(f.expert)) {
                        continue; // dropped: nothing to read
                    }
                    if (to_worker && n_tok <= 16 && !last_cpu_tok.empty()) {
                        const int64_t last = last_cpu_tok[il][f.expert];
                        const int a = defer_on ? 1 : 0;
                        if (pf_cold_on && last >= 0 && tok_gen - last <= pf_cold_n) {
                            pf_skipped_bytes[a] += sz; // i18 / i29a: touched by the CPU in the last N ubatches, likely resident
                            continue;
                        }
                        if (lookahead_k > 0 && !la_pushed_tok.empty() && la_pushed_tok[il][f.expert] == tok_gen) {
                            if (w == l.experts[0]) {
                                la_dup_skipped++;
                            }
                            continue; // i31: already prefetched by layer il - 1 lookahead
                        }
                        pf_pushed_bytes[a] += sz;
                    }
                    (to_worker ? mr_cpu : mr).push_back({ (const uint8_t *) w->data + (size_t) f.expert*w->nb[2], sz });
                }
                // i15: with several workers, one job per expert tensor (gate, up, down) so they read in parallel; each job
                // keeps its own adjacent ranges together for the merge in llama_prefetch
                if (io_n_threads > 1 && !mr_cpu.empty()) {
                    if (timing) {
                        for (const auto & r : mr_cpu) { tm.prefetch_bytes += r.size; }
                    }
                    worker_push(false, std::move(mr_cpu));
                    mr_cpu.clear();
                }
            }
            if (timing) {
                for (const auto & r : mr)     { tm.prefetch_bytes += r.size; }
                for (const auto & r : mr_cpu) { tm.prefetch_bytes += r.size; }
            }
            if (pf_ws_on && to_worker && n_tok <= 16 && !mr_cpu.empty()) {
                llama_ranges_resident(mr_cpu, ws_resident);
                const int a = defer_on ? 1 : 0;
                size_t k = 0;
                for (size_t i = 0; i < mr_cpu.size(); ++i) {
                    pf_ws_checked[a] += mr_cpu[i].size;
                    if (ws_resident[i]) {
                        pf_ws_skipped[a] += mr_cpu[i].size;
                    } else {
                        mr_cpu[k++] = mr_cpu[i];
                    }
                }
                mr_cpu.resize(k);
            }
            if (pf_read_on && to_worker && n_tok <= 16 && !mr_cpu.empty()) {
                if (pf_read_k == 1) {
                    worker_push_cached(std::move(mr_cpu));
                } else {
                    std::vector<llama_memory_ranges> parts(pf_read_k);
                    size_t next = 0;
                    const size_t piece = (size_t) 512 << 10;
                    for (const auto & r : mr_cpu) {
                        for (size_t o = 0; o < r.size; o += piece) {
                            parts[next++ % pf_read_k].push_back({ (const uint8_t *) r.addr + o, std::min(piece, r.size - o) });
                        }
                    }
                    for (auto & p : parts) {
                        if (!p.empty()) {
                            worker_push_cached(std::move(p));
                        }
                    }
                }
                mr_cpu.clear();
            }
            if (!mr.empty()) {
                llama_prefetch(std::move(mr));
            }
        }
        // i31 / Batch 7: cold-miss recall + zero-copy 1-layer lookahead directly into g.ram via uring_bg
        if (lookahead_k > 0 && n_tok <= 16 && !la_pred_tok.empty()) {
            if (il >= lookahead_dist) {
                for (const auto & f : cpu) {
                    if (skipped(f.expert)) { continue; }
                    if (ram_active) {
                        const bool was_la_pushed = !la_pushed_tok.empty() && la_pushed_tok[il][f.expert] == tok_gen;
                        const bool is_cold_ssd = was_la_pushed || std::any_of(ram_loads.begin(), ram_loads.end(),
                            [&](const ram_load_item & it) { return it.e == f.expert; });
                        if (!is_cold_ssd) { continue; }
                        la_cold_total++;
                        if (la_pred_tok[il][f.expert] == tok_gen) {
                            la_cold_hit++;
                        }
                    } else {
                        const int64_t last = !last_cpu_tok.empty() ? last_cpu_tok[il][f.expert] : -1;
                        if (pf_cold_on && last >= 0 && tok_gen - last <= pf_cold_n) { continue; }
                        la_cold_total++;
                        if (la_pred_tok[il][f.expert] == tok_gen) {
                            la_cold_hit++;
                        }
                    }
                }
            }
            if (has_pred && !used_mailbox) {
                const int32_t nl = il + lookahead_dist;
                const layer & ln = layers[nl];
                group & gn = groups[ln.ig];
                const int32_t * slots_n = gn.lru.slot_map[nl];
                const bool gn_ram = gn.ram.active();
                if (gn_ram && &gn != &g) {
                    gn.ram.batch_gen++;
                }
                const int32_t k_la = std::max<int32_t>(1, (int32_t) pred_t->ne[0]);
                const int32_t n_ptok = (int32_t) (pred_ids_buf.size() / (size_t) k_la);
                const int32_t max_inflight_la = gn_ram ? 4 : 0;
                const bool can_enqueue_ram = gn_ram && gn.ram.inflight && !lookahead_dry &&
                    ram_admit_pending.load(std::memory_order_relaxed) < max_inflight_la;
                int32_t admitted_nl = 0;
                std::vector<ram_admit_req> la_reqs;
                if (can_enqueue_ram) {
                    la_reqs.reserve((size_t) lookahead_ram_max);
                }
                // Rank-outer order: prioritize rank-0 across all batch tokens before rank-1..k_la-1
                // i355: For Tier-2 RAM async lookahead, restrict to rank-0 only (r == 0) so NVMe never saturates.
                for (int32_t r = 0; r < k_la; ++r) {
                    if (r > 0 && gn_ram) { break; }
                    for (int32_t t = 0; t < n_ptok; ++t) {
                        const int32_t e = pred_ids_buf[(size_t) t * (size_t) k_la + (size_t) r];
                        if (e < 0 || e >= n_expert_model) { continue; }
                        if (la_pred_tok[nl][e] == tok_gen) { continue; }         // dedup across tokens
                        if (slots_n && slots_n[e] < gn.n_slots) { continue; }    // already in VRAM
                        if (gn_ram) {
                            if (gn.ram.lookup(nl, e) >= 0) { continue; }         // already in g.ram (or inflight!)
                            la_pred_tok[nl][e] = tok_gen;
                            la_pred_cold++;
                            if (can_enqueue_ram && admitted_nl < lookahead_ram_max) {
                                const int32_t rs = gn.ram.alloc_slot(nl, e, /*speculative=*/true, &gn.lru);
                                if (rs >= 0) {
                                    gn.ram.inflight[rs].store(1, std::memory_order_release);
                                    la_pushed_tok[nl][e] = tok_gen;
                                    la_reqs.push_back({ ln.ig, nl, e, rs, /*is_tail=*/false });
                                    admitted_nl++;
                                    for (const ggml_tensor * w : ln.experts) {
                                        la_pushed_bytes += llama_moe_expert_bytes(w);
                                    }
                                }
                            }
                        } else {
                            const int64_t last = !last_cpu_tok.empty() ? last_cpu_tok[nl][e] : -1;
                            if (pf_cold_on && last >= 0 && tok_gen - last <= pf_cold_n) { continue; }
                            la_pred_tok[nl][e] = tok_gen;
                            la_pred_cold++;
                            if (!lookahead_dry && to_worker) {
                                la_pushed_tok[nl][e] = tok_gen;
                                for (const ggml_tensor * w : ln.experts) {
                                    const size_t sz = llama_moe_expert_bytes(w);
                                    mr_cpu.push_back({ (const uint8_t *) w->data + (size_t) e*w->nb[2], sz });
                                    la_pushed_bytes += sz;
                                }
                            }
                        }
                    }
                }
                if (!la_reqs.empty()) {
                    ram_admit_enqueue_batch(std::move(la_reqs));
                }
            }
        }
        if (!mr_cpu.empty()) {
            worker_push(false, std::move(mr_cpu));
        }
        if (!stage_job.empty()) {
            worker_push_stage(std::move(stage_job), stage_done, stage_out);
        }
        // i18 / i29a: stamps for the cold-only prefetch (both arms, so the arm only changes what is skipped); a filled expert's
        // host pages get evicted after its upload, so it is cold again
        if (!last_cpu_tok.empty() && (n_tok <= 16 || (n_tok <= 32 && scan_verify_ubatch))) {
            for (const auto & f : cpu)   { if (!skipped(f.expert)) { last_cpu_tok[il][f.expert] = tok_gen; } }
            if (should_evict_layer(il)) {
                for (const auto & f : fills) { last_cpu_tok[il][f.expert] = -1; }
            }
        }
        lap(tm.prefetch);
        st_lap(st_pref_ms);

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        bool uploaded = false;
        bool needs_requant = false;
        for (size_t ip = 0; ip < l.experts.size() && ip < g.banks.size(); ++ip) {
            if (g.banks[ip]->type != l.experts[ip]->type) { needs_requant = true; break; }
        }
        if (direct && !needs_requant && !fills.empty()) {
            uploaded = upload_direct(g, l, backend, true, bytes);
            if (!uploaded) {
                bytes = 0;
                ggml_backend_synchronize(backend);
            }
        }
        // Promote VRAM fills that are already resident in Tier-2 Wired RAM (0.15 ms H2D, 0 SSD reads)
        // and release promoted experts from Tier-2 RAM to keep VRAM ⊔ Wired RAM strictly disjoint.
        std::vector<int32_t> fill_ram_slots;
        // i485.1: Include !layer_defer_fills.empty() so Tideway D2H writeback actually runs for deferred H2D promotions!
        if (ram_active && (!fills.empty() || !layer_defer_fills.empty())) {
            fill_ram_slots.assign(fills.size(), -1);
            for (size_t fi = 0; fi < fills.size(); ++fi) {
                fill_ram_slots[fi] = g.ram.lookup(il, fills[fi].expert);
                if (fill_ram_slots[fi] >= 0) {
                    const clk::time_point twi0 = clk::now();
                    if (pop_any_active()) {
                        const int32_t rs_chk = fill_ram_slots[fi];
                        reap_populate_ram_for_slots(&g, &rs_chk, nullptr, 1, /*gu_only=*/ false);
                    }
                    g.ram.wait_inflight(fill_ram_slots[fi]);
                    st_winf_ms += std::chrono::duration<double>(clk::now() - twi0).count() * 1000.0;
                }
            }
            // i398 (Tideway): Before H2D overwrites VRAM slot f.slot, async D2H writeback any VRAM-only evicted victim into Tier-2 RAM.
            // Queued on the same HIP stream before ram_h2d_ops/uploads -> 100% race-free with respect to GPU reads and upcoming H2D writes.
            // Guard on !uploaded so upload_direct() cannot have already overwritten f.slot with the new expert.
            if (!uploaded && tideway_d2h && n_tok <= 32 && devices[g.id].d2h_ring.ready() && l.experts.size() <= 4 && l.experts.size() <= g.ram.banks.size()) {
                bool d2h_compat = true;
                size_t total_wb_bytes = 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * bank  = g.banks[ip];
                    const ggml_tensor * rbank = g.ram.banks[ip];
                    const size_t bank_mb = bank ? bank_matrix_bytes(bank) : 0;
                    if (bank == nullptr || rbank == nullptr || bank->type != rbank->type ||
                            bank_mb != rbank->nb[2] || (bank->flags & GGML_TENSOR_FLAG_WHT32)) {
                        d2h_compat = false;
                        break;
                    }
                    total_wb_bytes += bank_mb;
                }
                if (d2h_compat && total_wb_bytes > 0) {
                    auto submit_d2h_victim = [&](const moe_cache_lru::fill & f) {
                        if (f.evict_il < 0 || f.evict_e < 0) { return; }
                        if (g.ram.lookup(f.evict_il, f.evict_e) >= 0) { return; } // already in RAM
                        const int dslot = devices[g.id].d2h_ring.try_pick_slot(total_wb_bytes);
                        if (dslot < 0) {
                            tideway_d2h_skip++;
                            return;
                        }
                        const int32_t vrs = g.ram.alloc_slot(f.evict_il, f.evict_e, /*speculative=*/false, &g.lru);
                        if (vrs < 0) {
                            tideway_d2h_skip++;
                            return;
                        }
                        if (g.ram.inflight) {
                            g.ram.inflight[vrs].store(1, std::memory_order_release);
                        }
                        ggml_tensor * vram_banks[4] = {};
                        uint8_t *     dst_ptrs[4]   = {};
                        size_t        nbytes_arr[4] = {};
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            vram_banks[ip] = g.banks[ip];
                            dst_ptrs[ip]   = (uint8_t *) g.ram.banks[ip]->data + (size_t) vrs * g.ram.banks[ip]->nb[2];
                            nbytes_arr[ip] = bank_matrix_bytes(g.banks[ip]);
                        }
                        devices[g.id].d2h_ring.submit_slot(backend, dslot, (int) l.experts.size(),
                            vram_banks, f.slot, dst_ptrs, nbytes_arr,
                            g.ram.inflight ? &g.ram.inflight[vrs] : nullptr,
                            &devices[g.id].ram_ring);
                        tideway_d2h_wb++;
                    };
                    for (size_t fi = 0; fi < fills.size(); ++fi) {
                        submit_d2h_victim(fills[fi]);
                    }
                    for (const auto & df : layer_defer_fills) {
                        submit_d2h_victim(df.f);
                    }
                }
            }
        }
        std::vector<float> rq_f32;
        std::vector<uint8_t> rq_dst;
        std::vector<uint8_t> rq_src;
        bool dio_all_rq = (reader != nullptr && reader->ok && needs_requant && !fills.empty());
        std::vector<device::ram_promo_ring::h2d_op> ram_h2d_ops;
        for (size_t ip = 0; ip < l.experts.size() && !uploaded; ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t src_sz      = llama_moe_expert_bytes(w);
            const size_t dst_sz      = bank->nb[2];
            if (bank->type != w->type) {
                const int64_t nelem = w->ne[0] * w->ne[1];
                const bool use_dio = (reader != nullptr && reader->ok && !fills.empty());
                const bool use_gpu_rq = (devices[g.id].requant_fn && is_gpu_requant_pair(bank->type, w->type));
                // i270/i272.1: Route GPU requant through Tier-2 Wired RAM + pinned ram_ring, and O_DIRECT upload() for SSD misses
                if (use_gpu_rq) {
                    auto & ring = devices[g.id].ram_ring;
                    for (size_t fi = 0; fi < fills.size(); ++fi) {
                        const auto & f = fills[fi];
                        const ggml_tensor * rbank = (ip < g.ram.banks.size()) ? g.ram.banks[ip] : nullptr;
                        const bool ram_hit = ram_active && fill_ram_slots[fi] >= 0 && rbank != nullptr && rbank->type == w->type;
                        if (ram_hit) {
                            const uint8_t * rsrc = (const uint8_t *) rbank->data + (size_t) fill_ram_slots[fi] * rbank->nb[2];
                            size_t blk0 = 0, n_blks = 0;
                            uint8_t * pin_p = ring.acquire_contig(backend, src_sz, blk0, n_blks);
                            if (pin_p != nullptr) {
                                memcpy(pin_p, rsrc, src_sz);
                                devices[g.id].requant_fn(backend, bank, pin_p, (size_t) f.slot * dst_sz, (int) w->type, src_sz, nelem);
                                ring.release_contig(backend, blk0, n_blks);
                            } else {
                                devices[g.id].requant_fn(backend, bank, rsrc, (size_t) f.slot * dst_sz, (int) w->type, src_sz, nelem);
                            }
                            if (ip == 0) { ram_hits_promo++; }
                        } else {
                            const uint8_t * s = (const uint8_t *) w->data + (size_t) f.expert * w->nb[2];
                            if (use_dio) {
                                uploads.push_back({ bank, (size_t) f.slot * dst_sz, s, src_sz, (int) w->type, nelem, devices[g.id].requant_fn });
                            } else {
                                size_t blk0 = 0, n_blks = 0;
                                uint8_t * pin_p = ring.acquire_contig(backend, src_sz, blk0, n_blks);
                                if (pin_p != nullptr) {
                                    memcpy(pin_p, s, src_sz);
                                    devices[g.id].requant_fn(backend, bank, pin_p, (size_t) f.slot * dst_sz, (int) w->type, src_sz, nelem);
                                    ring.release_contig(backend, blk0, n_blks);
                                } else {
                                    devices[g.id].requant_fn(backend, bank, s, (size_t) f.slot * dst_sz, (int) w->type, src_sz, nelem);
                                }
                            }
                        }
                        bytes += dst_sz;
                    }
                    continue;
                }
                const size_t src_stride_4k = GGML_PAD(src_sz, 4096);
                uint8_t * rq_base = nullptr;
                if (use_dio) {
                    // 4096-byte aligned base + per-expert 4K stride so read_batch_to_host hits zero-copy direct_dst O_DIRECT
                    rq_src.resize(fills.size() * src_stride_4k + 4096);
                    rq_base = (uint8_t *) GGML_PAD((uintptr_t) rq_src.data(), 4096);
                    std::vector<moe_cache_reader::host_req> reqs;
                    reqs.reserve(fills.size());
                    for (size_t fi = 0; fi < fills.size(); ++fi) {
                        const uint8_t * s = (const uint8_t *) w->data + (size_t) fills[fi].expert * w->nb[2];
                        uint8_t * d = rq_base + fi * src_stride_4k;
                        if (ram_active && fill_ram_slots[fi] >= 0 && ip < g.ram.banks.size() && g.ram.banks[ip]->type == w->type) {
                            memcpy(d, (const uint8_t *) g.ram.banks[ip]->data + (size_t) fill_ram_slots[fi] * g.ram.banks[ip]->nb[2], src_sz);
                            continue;
                        }
                        reqs.push_back({ s, src_sz, d });
                    }
                    if (!reqs.empty()) {
                        if (!reader->read_batch_to_host(reqs)) {
                            dio_all_rq = false;
                        }
                    }
                }
                rq_f32.resize(nelem);
                rq_dst.resize(dst_sz);
                const auto to_float = ggml_get_type_traits(w->type)->to_float;
                for (size_t fi = 0; fi < fills.size(); ++fi) {
                    const auto & f = fills[fi];
                    const uint8_t * src_p = use_dio ? (rq_base + fi * src_stride_4k) : ((const uint8_t *) w->data + (size_t) f.expert * w->nb[2]);
                    to_float(src_p, rq_f32.data(), nelem);
                    if (bank->flags & GGML_TENSOR_FLAG_WHT32) {
                        wht32_f32_inplace(rq_f32.data(), nelem);
                    }
                    ggml_quantize_chunk(bank->type, rq_f32.data(), rq_dst.data(), 0, w->ne[1], w->ne[0], nullptr);
                    ggml_backend_tensor_set(bank, rq_dst.data(), (size_t) f.slot*dst_sz, dst_sz);
                    bytes += dst_sz;
                }
                continue;
            }
            const size_t expert_size = src_sz;
            const size_t mat_sz      = bank_matrix_bytes(bank);
            auto & ring = devices[g.id].ram_ring;
            for (size_t i = 0; i < fills.size();) {
                if (ram_active && fill_ram_slots[i] >= 0 && ip < g.ram.banks.size() &&
                        g.ram.banks[ip]->type == bank->type && !(bank->flags & GGML_TENSOR_FLAG_WHT32)) {
                    const uint8_t * rsrc = (const uint8_t *) g.ram.banks[ip]->data + (size_t) fill_ram_slots[i] * g.ram.banks[ip]->nb[2];
                    if (ring.ready()) {
                        ram_h2d_ops.push_back({ bank, (size_t) fills[i].slot * dst_sz, rsrc, mat_sz });
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, rsrc, (size_t) fills[i].slot * dst_sz, mat_sz);
                    }
                    bytes += mat_sz;
                    if (ip == 0) { ram_hits_promo++; }
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows * sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert * rows, fills[i].slot * scale_size, scale_size);
                            bytes += scale_size;
                        }
                    }
                    i++;
                    continue;
                }
                size_t n = 1;
                while (i + n < fills.size() && w->nb[2] == expert_size && dst_sz == mat_sz &&
                       !(ram_active && fill_ram_slots[i + n] >= 0) &&
                       fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src = (const uint8_t *) w->data + (size_t) fills[i].expert * w->nb[2];
                if (reader) {
                    uploads.push_back({ bank, (size_t) fills[i].slot * dst_sz, src, n * expert_size });
                } else if (is_draft_model && dspark_ram_ring && ring.ready() && !(bank->flags & GGML_TENSOR_FLAG_WHT32)) {
                    ram_h2d_ops.push_back({ bank, (size_t) fills[i].slot * dst_sz, src, n * expert_size });
                } else {
                    ggml_backend_tensor_set_async(backend, bank, src, (size_t) fills[i].slot * dst_sz, n * expert_size);
                }
                bytes += n * expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }
        if (!ram_h2d_ops.empty()) {
            devices[g.id].ram_ring.stream_batch(backend, ram_h2d_ops, devices[g.id].h2d_begin_fn, devices[g.id].h2d_copy_fn, devices[g.id].h2d_event_record_fn);
        }
        // i431 + i464: Launch deferred-commit async H2D copies onto h2d_stream (zero stream 0 wait on layer il!),
        // supporting both pinned DMA and unpinned Tier-2 RAM via pinned ram_ring staging.
        if (!layer_defer_fills.empty()) {
            decltype(ram_h2d_ops) defer_ops;
            defer_ops.reserve(layer_defer_fills.size() * l.experts.size());
            for (const auto & df : layer_defer_fills) {
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank = g.banks[ip];
                    const size_t dst_sz = bank->nb[2];
                    const size_t mat_sz = bank_matrix_bytes(bank);
                    const uint8_t * rsrc = (const uint8_t *) g.ram.banks[ip]->data + (size_t) df.rs * g.ram.banks[ip]->nb[2];
                    defer_ops.push_back({ bank, (size_t) df.f.slot * dst_sz, rsrc, mat_sz });
                    bytes += mat_sz;
                    if (ip == 0) { ram_hits_promo++; }
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows * sizeof(float);
                            ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + df.f.expert * rows, df.f.slot * scale_size, scale_size);
                            bytes += scale_size;
                        }
                    }
                }
                g.deferred_h2d.push_back({ il, df.f.expert, df.f.slot, df.rs, df.f.evict_il, tok_gen });
            }
            if (!defer_ops.empty()) {
                devices[g.id].ram_ring.stream_batch(backend, defer_ops, devices[g.id].h2d_begin_fn, devices[g.id].h2d_copy_deferred_fn, devices[g.id].h2d_event_record_fn);
            }
            g.deferred_h2d_tok = tok_gen;
        }
        // i398 (Tideway): When exclusive mode is enabled and ram_ring already copied rsrc into pinned H2D staging,
        // lazily release promoted experts from Tier-2 RAM so VRAM + RAM form an exclusive ~73.9 GiB pool (+~1,000 unique experts).
        if (ram_active && !fills.empty()) {
            const bool can_release = tideway_exclusive && !needs_requant && devices[g.id].ram_ring.ready();
            for (size_t fi = 0; fi < fills.size(); ++fi) {
                if (fill_ram_slots[fi] >= 0) {
                    bool is_direct_dma = false;
                    for (const ggml_tensor * bk : g.ram.banks) {
                        if (bk != nullptr) {
                            const uint8_t * rb = (const uint8_t *) bk->data + (size_t) fill_ram_slots[fi] * bk->nb[2];
                            if (devices[g.id].ram_ring.is_pinned_dma(rb, bk->nb[2])) {
                                is_direct_dma = true;
                                break;
                            }
                        }
                    }
                    // i419.4 + i475: Never release a pinned direct-DMA slot or ephemeral PCIeCoExec slot from g.ram!
                    const bool is_eph_fill = (g.lru.n_ephemeral > 0 && fills[fi].slot >= g.n_slots - g.lru.n_ephemeral);
                    if (can_release && !is_direct_dma && !is_eph_fill) {
                        g.ram.release(il, fills[fi].expert);
                        tideway_ram_releases++;
                    } else {
                        g.ram.touch(fill_ram_slots[fi]);
                    }
                }
            }
        }
        if (!uploads.empty()) {
            reader->upload(backend, uploads);
            uploads.clear();
            if (reader->ok) {
                uploaded = true;
            }
        } else if (dio_all_rq) {
            uploaded = true;
        }
        lap(tm.upload);
        st_lap(st_upload_ms);

        // the uploaded experts now live in VRAM: drop their host pages so RAM holds the CPU-side experts instead of duplicates
        // (cudaMemcpyAsync from pageable memory has copied to staging before returning; a re-touch just faults back in)
        if (!fills.empty() && !uploaded && should_evict_layer(il)) {
            llama_memory_ranges mr;
            mr.reserve(l.experts.size()*fills.size());
            for (const ggml_tensor * w : l.experts) {
                const size_t sz = llama_moe_expert_bytes(w);
                for (const auto & f : fills) { mr.push_back({ (const uint8_t *) w->data + (size_t) f.expert*w->nb[2], sz }); }
            }
            if (to_worker) {
                worker_push(true, std::move(mr));
            } else {
                evict_ranges(mr);
            }
        }
        lap(tm.evict);
        st_lap(st_evict_ms);

        if (ids.size() <= (size_t) 8*n_expert_used) {
            for (int32_t e : g.lru.uniq) {
                prof[(size_t) il*n_expert_model + e]++;
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        if (n_skip_layer > 0) {
            for (const auto & f : cpu) { skip_mark[f.expert] = 0; }
        }
        st.bytes  += bytes + commit_bytes;

        // pinned ring H2D avoids ROCm/HIP synchronous pageable-memory staging on every layer
        set_meta_async(backend, dst, l.slot_map->data, ggml_nbytes(l.slot_map));

        // i431.1: Check both fills and layer_defer_fills for cross-layer evictions so evicted SG/route_bias layers stay synced
        const bool any_fills = !fills.empty() || !layer_defer_fills.empty();
        bool evict_other = false;
        for (const auto & f : fills) {
            if (f.evict_il >= 0 && f.evict_il != il) { evict_other = true; break; }
        }
        if (!evict_other) {
            for (const auto & df : layer_defer_fills) {
                if (df.f.evict_il >= 0 && df.f.evict_il != il) { evict_other = true; break; }
            }
        }
        if (evict_other) {
            for (int32_t jl : g.layers) {
                if (layers[jl].slot_map_dev != nullptr || layers[jl].route_bias != nullptr || base_layer_rb_alpha(jl) > 0.0f) {
                    sync_route_bias(jl);
                }
            }
        } else if (l.slot_map_dev != nullptr) {
            if (any_fills) {
                sync_route_bias(il);
            }
        } else if (base_layer_rb_alpha(il) > 0.0f) {
            sync_route_bias(il);
        }

        // Reap non-blocking io_uring populate_ram_slots and wait ONLY on l.cpu_experts hits still in flight before S_cpu runs.
        // When async_populate is enabled, leave uring_pop in flight across S_gpu_moe(il) and reap in prepare_cpu() right before S_cpu_moe(il).
        if (!async_populate && ram_active && (!l.cpu_experts.empty() || pop_any_active())) {
            const clk::time_point tw0 = timing ? clk::now() : clk::time_point();
            reap_populate_ram_async();
            if (!l.cpu_experts.empty()) {
                const int32_t * cmap = (const int32_t *) l.cpu_map->data;
                for (int32_t e : l.cpu_experts) {
                    g.ram.wait_inflight(cmap[e]);
                }
            }
            if (timing) {
                tm.prefetch += std::chrono::duration<double>(clk::now() - tw0).count();
            }
        }

        st_lap(st_meta_ms);
        const double st_total_ms = std::chrono::duration<double>(st_mark - st_t0).count() * 1000.0;
        if (st_total_ms > 500.0) {
            size_t st_io_q = 0;
            bool st_io_locked = false;
            {
                std::unique_lock<std::mutex> lk(io_mutex, std::try_to_lock);
                if (lk.owns_lock()) {
                    st_io_q = io_jobs.size();
                    st_io_locked = true;
                }
            }
            const int st_wk = stall_log ? wk_kind.load(std::memory_order_acquire) : 0;
            const double st_wk_ms = st_wk ? (clk::now().time_since_epoch().count() - wk_t0.load(std::memory_order_relaxed)) / 1e6 : 0.0;
            LLAMA_LOG_WARN("moe_io_cb STALL: il=%d n_tok=%lld total=%.1fms {scan=%.1f sync=%.1f (mb=%d) plan=%.1f (dspin=%.1f) pref=%.1f upload=%.1f (winf=%.1f) evict=%.1f meta=%.1f} fills=%zu cpu=%zu ram_loads=%zu pop_mask=0x%x admit_q=%d warm_q=%d l1_busy=%d wk=%d wk_ms=%.1f io_q=%zu%s\n",
                il, (long long) n_tok, st_total_ms, st_scan_ms, st_sync_ms, used_mailbox ? 1 : 0,
                st_plan_ms, st_dspin_ms, st_pref_ms, st_upload_ms, st_winf_ms, st_evict_ms, st_meta_ms,
                fills.size(), cpu.size(), ram_loads.size(),
                (unsigned) pop_active_mask.load(std::memory_order_acquire),
                ram_admit_pending.load(std::memory_order_relaxed),
                ram_warm_pending.load(std::memory_order_relaxed),
                g_engram_l1_busy.load(std::memory_order_acquire) ? 1 : 0,
                st_wk, st_wk_ms, st_io_q, st_io_locked ? "" : "?");
        }
        if (timing) {
            tm_last_il   = il;
            tm_last_exit = clk::now();
            if (stall_log) {
                stall_kern_exit = llama_process_kernel_ms();
            }
        }

        return true;
    }

#pragma push_macro("LLAMA_LOG_INFO")
#undef LLAMA_LOG_INFO
#define LLAMA_LOG_INFO(...) llama_log_internal(this->timing ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO, __VA_ARGS__)
    void log_stats() const {
        auto log = [this](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (ram_hits_cpu > 0 || ram_hits_promo > 0 || ram_misses_ssd > 0) {
            const size_t ram_tot = ram_hits_cpu + ram_misses_ssd;
            LLAMA_LOG_INFO("llama_moe_cache: Tier-2 Wired RAM: cpu_hits = %zu, ssd_misses = %zu (hit rate = %.2f%%), vram_promos_from_ram = %zu\n",
                ram_hits_cpu, ram_misses_ssd, ram_tot ? 100.0 * ram_hits_cpu / ram_tot : 0.0, ram_hits_promo);
        }
        if (tideway_exclusive || tideway_d2h) {
            LLAMA_LOG_INFO("llama_moe_cache: i398 Tideway (excl=%d, d2h=%d): ram_releases = %zu, d2h_wb = %zu, d2h_skip = %zu\n",
                (int) tideway_exclusive, (int) tideway_d2h, tideway_ram_releases, tideway_d2h_wb, tideway_d2h_skip);
        }
        const int32_t log_ef = is_draft_model ? dspark_exact_fill_max : exact_fill_max;
        if (log_ef >= 0 && (exact_gate_fills > 0 || exact_gate_to_cpu > 0)) {
            LLAMA_LOG_INFO("llama_moe_cache: exact gated fills (max=%d/ub, min_crf=%.2f, vict_ratio=%.2f, n_zero=%d): "
                "promoted = %zu, cpu = %zu (not_in_ram = %zu, low_crf = %zu, capped = %zu)\n",
                log_ef, is_draft_model ? dspark_exact_min_crf : exact_min_crf, is_draft_model ? dspark_exact_vict_ratio : exact_vict_ratio, n_zero,
                exact_gate_fills, exact_gate_to_cpu, exact_gate_no_ram, exact_gate_low_crf, exact_gate_capped);
        }
        const size_t tail_admitted = ssd_tail_async_admitted.load(std::memory_order_relaxed);
        if ((ssd_async_tail || base_ssd_async_tail || phase_routing_enable) && (ssd_tail_async_skipped > 0 || tail_admitted > 0)) {
            LLAMA_LOG_INFO("llama_moe_cache: Phase 4 async SSD tail: skipped = %zu, async_admitted = %zu (tau=%.2f)\n",
                ssd_tail_async_skipped, tail_admitted, ssd_mass_tau);
        }
        if ((adap_k_enable || base_adap_k_enable || adap_k_pruned_slots > 0 || adap_k_skipped_cpu_exps > 0 || adap_k_zero_bypass_layers > 0) &&
                (stats_small.hits + stats_small.misses > 0 || adap_k_pruned_slots > 0 || adap_k_skipped_cpu_exps > 0 || adap_k_zero_bypass_layers > 0)) {
            LLAMA_LOG_INFO("llama_moe_cache: i302 Adaptive-K (K=%d..%d, tau_sharp=%.3f): pruned_slots = %zu, skipped_cpu_exps = %zu, zero_bypass_layers = %zu\n",
                adap_k_min, n_expert_used, adap_tau_sharp,
                adap_k_pruned_slots, adap_k_skipped_cpu_exps, adap_k_zero_bypass_layers);
        }
        if (phase_routing_enable && !is_draft_model && (phase_switches > 0 || stats_small.hits + stats_small.misses > 0)) {
            LLAMA_LOG_INFO("llama_moe_cache: i307 Phase Routing: phase_switches = %zu, final_profile = %d\n",
                phase_switches, route_profile);
        }
        if (dyn_sg_enable && !is_draft_model && (dyn_sg_promoted_layers > 0 || dyn_sg_bypassed_steps > 0 || stats_small.hits + stats_small.misses > 0)) {
            LLAMA_LOG_INFO("llama_moe_cache: i308 Dynamic Zero-Sync SG: dyn_sg_promoted_layers = %zu, dyn_sg_bypassed_steps = %zu (promotions=%zu, demotions=%zu, skipped_misses=%zu)\n",
                dyn_sg_promoted_layers, dyn_sg_bypassed_steps, dyn_sg_promotions, dyn_sg_demotions, dyn_sg_skipped_misses);
        }
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const group & g = groups[gi];
            if (!g.lru.adap_alloc || (g.lru.n_filled == 0 && g.lru.adap_step_cnt == 0)) {
                continue;
            }
            struct adap_stat_row {
                int32_t il;
                int32_t res;
                int32_t tgt;
                float   util_w;
                uint64_t zms;
            };
            std::vector<adap_stat_row> rows;
            rows.reserve(g.lru.group_layers.size());
            int32_t min_res = g.lru.capacity(), max_res = -1;
            int32_t min_il = -1, max_il = -1;
            for (int32_t il : g.lru.group_layers) {
                const int32_t r = g.lru.n_res_layer[il];
                if (r < min_res) { min_res = r; min_il = il; }
                if (r > max_res) { max_res = r; max_il = il; }
                rows.push_back({ il, r, g.lru.target_layer[il], g.lru.layer_util_w[il], g.lru.zero_miss_steps[il] });
            }
            std::sort(rows.begin(), rows.end(), [](const adap_stat_row & a, const adap_stat_row & b) {
                return a.res != b.res ? a.res > b.res : a.il < b.il;
            });
            std::string top5;
            const size_t n_top = std::min<size_t>(5, rows.size());
            for (size_t i = 0; i < n_top; ++i) {
                char buf[96];
                snprintf(buf, sizeof(buf), "%sL%d:%d(tgt=%d,u=%.2f,zms=%llu)",
                    i > 0 ? ", " : "", rows[i].il, rows[i].res, rows[i].tgt, rows[i].util_w, (unsigned long long) rows[i].zms);
                top5 += buf;
            }
            LLAMA_LOG_INFO("llama_moe_cache: i303 AdapMoE group %zu (layers=%zu, cap=%d, steps=%llu, rebalances=%llu, migrations=%llu): "
                "n_res min=%d(L%d) max=%d(L%d), top5=[%s]\n",
                gi, g.lru.group_layers.size(), g.lru.capacity(),
                (unsigned long long) g.lru.adap_step_cnt,
                (unsigned long long) g.lru.adap_rebalances,
                (unsigned long long) g.lru.adap_migrations,
                min_res, min_il, max_res, max_il, top5.c_str());
        }
        auto log_tm = [this](const char * name, const timers & t) {
            if (t.ubatches == 0) {
                return;
            }
            const double k = 1000.0/t.ubatches; // ms per ubatch
            LLAMA_LOG_INFO("llama_moe_cache: timers %s: %zu ubatches, %zu layer lookups; ms per ubatch: scan %.2f, sync %.2f, plan %.2f, "
                "prefetch %.2f, upload %.2f, evict %.2f, between %.2f, sum %.2f; prefetched %.2f MiB per ubatch; page faults %.0f per ubatch\n",
                name, t.ubatches, t.layers, t.scan*k, t.sync*k, t.plan*k, t.prefetch*k, t.upload*k, t.evict*k, t.between*k,
                (t.scan + t.sync + t.plan + t.prefetch + t.upload + t.evict + t.between)*k, t.prefetch_bytes/1048576.0/t.ubatches,
                (double) t.faults/t.ubatches);
        };
        log_tm("ubatch <= 8", tm_small);
        if (n_deferred > 0 || ab_block > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: deferred uploads: %zu deferred, committed %zu from staging, %zu fallback, %zu stale; "
                "%zu tokens with staging full; staging copies %.2f ms per job (%zu jobs); %zu commits after their staging half was reused\n",
                n_deferred, n_commit_staged, n_commit_fallback, n_commit_stale, n_defer_full,
                io_n_stage ? io_stage_s*1000.0/io_n_stage : 0.0, io_n_stage, n_commit_reused);
        }
        if (ab_block > 0 && timing) {
            for (int a = 1; a >= 0; --a) {
                const arm_stats & s = arms[a];
                if (s.periods.empty()) {
                    continue;
                }
                std::vector<double> v = s.periods;
                std::sort(v.begin(), v.end());
                double sum = 0;
                for (double x : v) { sum += x; }
                const double n = (double) v.size();
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s: %zu tokens, period mean %.2f ms, median %.2f ms; per token: upload %.2f, prefetch %.2f, "
                    "between %.2f, copy-timer sum %.2f ms, page faults %.0f\n",
                    a ? "on " : "off", v.size(), sum*1000.0/n, v[v.size()/2]*1000.0, s.upload*1000.0/n, s.prefetch*1000.0/n,
                    s.between*1000.0/n, s.sum*1000.0/n, (double) s.faults/n);
            }
            // i16.1: paired difference of the in-request block pairs (2k, 2k+1), which always have opposite arms, raw and
            // winsorised (each period capped at 2x the pooled median); and the per-position readout (mean on - off per
            // in-request block, averaged over the positions that have both arms)
            std::vector<double> all;
            for (const auto & tp : tok_periods) { all.push_back(tp.period); }
            std::sort(all.begin(), all.end());
            const double cap = all.empty() ? 0.0 : 2.0*all[all.size()/2];
            for (int w = 0; w < 2; ++w) {
                std::map<std::pair<int64_t, int64_t>, std::pair<double, int>> bl; // (request, block) -> sum, n
                std::map<int64_t, std::array<std::pair<double, int>, 2>> pos;      // block position -> per arm sum, n
                double off_sum = 0;
                size_t off_n = 0;
                std::map<std::pair<int64_t, int64_t>, bool> arm_of_block;
                for (const auto & tp : tok_periods) {
                    const double v = w ? std::min(tp.period, cap) : tp.period;
                    auto & e = bl[{ tp.req, tp.pos_block }];
                    e.first += v;
                    e.second++;
                    arm_of_block[{ tp.req, tp.pos_block }] = tp.arm;
                    auto & q = pos[tp.pos_block][tp.arm ? 1 : 0];
                    q.first += v;
                    q.second++;
                    if (!tp.arm) {
                        off_sum += v;
                        off_n++;
                    }
                }
                std::vector<double> d;
                for (const auto & kv : bl) {
                    if (kv.first.second % 2 != 0) {
                        continue;
                    }
                    const auto it2 = bl.find({ kv.first.first, kv.first.second + 1 });
                    if (it2 == bl.end()) {
                        continue;
                    }
                    const double m0 = kv.second.first/kv.second.second, m1 = it2->second.first/it2->second.second;
                    d.push_back(arm_of_block[kv.first] ? m0 - m1 : m1 - m0);
                }
                const double off_mean = off_n ? off_sum/off_n : 0.0;
                if (d.size() >= 2) {
                    double m = 0;
                    for (double x : d) { m += x; }
                    m /= d.size();
                    double var = 0;
                    for (double x : d) { var += (x - m)*(x - m); }
                    var /= (d.size() - 1);
                    const double se = std::sqrt(var/d.size());
                    LLAMA_LOG_INFO("llama_moe_cache: A/B paired %s (on - off): %zu in-request block pairs, mean %+.2f ms, SE %.2f ms (%.1f SE), %+.1f%% of the off period%s\n",
                        w ? "winsorised" : "raw", d.size(), m*1000.0, se*1000.0, se > 0 ? m/se : 0.0, off_mean > 0 ? 100.0*m/off_mean : 0.0,
                        w ? " (cap 2x pooled median)" : "");
                }
                double pd = 0;
                int np = 0;
                std::string per_pos;
                for (const auto & kv : pos) {
                    if (kv.second[0].second == 0 || kv.second[1].second == 0) {
                        continue;
                    }
                    const double diff = kv.second[1].first/kv.second[1].second - kv.second[0].first/kv.second[0].second;
                    pd += diff;
                    np++;
                    char buf[64];
                    snprintf(buf, sizeof(buf), " b%lld:%+.1f(%d/%d)", (long long) kv.first, diff*1000.0, kv.second[1].second, kv.second[0].second);
                    per_pos += buf;
                }
                if (np > 0) {
                    LLAMA_LOG_INFO("llama_moe_cache: A/B by position %s (on - off): mean over %d positions %+.2f ms;%s\n",
                        w ? "winsorised" : "raw", np, pd/np*1000.0, per_pos.c_str());
                }
            }
        }
        if (io_n_prefetch_arm[0] + io_n_prefetch_arm[1] > 0 || pf_skipped_bytes[0] + pf_skipped_bytes[1] > 0) {
            for (int a = 1; a >= 0; --a) {
                const size_t ntok = arms[a].periods.size();
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: worker prefetch %.2f ms per token (%zu jobs), CPU-miss ranges pushed %.1f MiB, "
                    "skipped %.1f MiB per token (cold-only N=%d)\n", a ? "on " : "off",
                    ntok ? io_prefetch_arm_s[a]*1000.0/ntok : 0.0, io_n_prefetch_arm[a],
                    ntok ? pf_pushed_bytes[a]/1048576.0/ntok : 0.0, ntok ? pf_skipped_bytes[a]/1048576.0/ntok : 0.0, pf_cold_n);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s shexp-early graphs %zu (arm predicted ok %zu, wrong %zu)\n",
                    a ? "on " : "off", shexp_graphs[a], shexp_pred_ok, shexp_pred_bad);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s ws-floor: mean avail at token start %.2f GiB (%zu tokens); cap set %zu, failed %zu, %.1f ms total\n",
                    a ? "on " : "off", ws_avail_n[a] ? ws_avail_sum[a]/ws_avail_n[a] : 0.0, ws_avail_n[a], ws_cap_set, ws_cap_fail, ws_cap_ms);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s early commit: %zu early, %zu late in early-arm tokens\n",
                    a ? "on " : "off", n_commit_early, n_commit_late);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s prompt ubatches: %zu, mean wall %.1f ms (PROMPT_ASYNC arm)\n",
                    a ? "on " : "off", lg_n[a], lg_n[a] ? lg_sum[a]*1000.0/lg_n[a] : 0.0);
                if (a == 1 && !lg_recs.empty()) {
                    std::string rl;
                    for (const auto & r : lg_recs) { rl += " " + std::to_string(r.first) + ":" + std::to_string(r.second.first) + ":" + std::to_string((int) (r.second.second*1000.0)); }
                    LLAMA_LOG_INFO("llama_moe_cache: prompt ubatches (request:arm:ms):%s\n", rl.c_str());
                }
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: prefetch jobs < 0.2 ms %zu, >= 0.2 ms %zu\n",
                    a ? "on " : "off", io_fast_jobs[a], io_cold_jobs[a]);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: cached-read cold %.1f MiB per token (PF_READ=%d)\n",
                    a ? "on " : "off", ntok ? io_cold_read_bytes[a]/1048576.0/ntok : 0.0, pf_read_k);
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: working-set filter checked %.1f MiB, skipped %.1f MiB per token\n",
                    a ? "on " : "off", ntok ? pf_ws_checked[a]/1048576.0/ntok : 0.0, ntok ? pf_ws_skipped[a]/1048576.0/ntok : 0.0);
                {
                    const double n = fit_n[a], den = n*fit_xx[a] - fit_x[a]*fit_x[a];
                    const double b = den > 0 ? (n*fit_xy[a] - fit_x[a]*fit_y[a])/den : 0.0, c = n > 0 ? (fit_y[a] - b*fit_x[a])/n : 0.0;
                    LLAMA_LOG_INFO("llama_moe_cache: A/B %s io-aux: prefetch push-to-pick %.3f ms per job (%zu); service fit %.3f ms + %.3f ms/MiB, mean %.2f MiB %.3f ms\n",
                        a ? "on " : "off", pick_n[a] ? pick_lat_s[a]*1000.0/pick_n[a] : 0.0, pick_n[a], c, b,
                        n > 0 ? fit_x[a]/n : 0.0, n > 0 ? fit_y[a]/n : 0.0);
                }
                LLAMA_LOG_INFO("llama_moe_cache: A/B %s io: prefetch push-to-done %.3f ms per job, staging push-to-done %.3f ms per job (%zu jobs)\n",
                    a ? "on " : "off", io_n_prefetch_arm[a] ? io_prefetch_lat_arm_s[a]*1000.0/io_n_prefetch_arm[a] : 0.0,
                    io_n_stage_arm[a] ? io_stage_lat_arm_s[a]*1000.0/io_n_stage_arm[a] : 0.0, io_n_stage_arm[a]);
            }
            LLAMA_LOG_INFO("llama_moe_cache: staging half-reuse wait %.1f ms total\n", defer_spin_s*1000.0);
        }
        if ((skip_rank > 0 || skip_wt_ratio > 0.0f) && n_cpu_total > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: LOSSY skip (R=%d, WT=%.2f): dropped %zu of %zu CPU-miss experts (%.1f%%); generation on arm %zu/%zu, off arm %zu/%zu\n",
                skip_rank, skip_wt_ratio, n_skipped_total, n_cpu_total, 100.0*n_skipped_total/n_cpu_total,
                n_skipped_arm[1], n_cpu_arm[1], n_skipped_arm[0], n_cpu_arm[0]);
        }
        if (lookahead_k > 0 && la_cold_total > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: i31 lookahead K=%d D=%d (%s): cold-miss recall = %.1f%% (%zu/%zu), pred cold = %zu (%.1f MiB/ub), dup skipped = %zu, ram hits = %zu\n",
                lookahead_k, lookahead_dist, lookahead_dry ? "DRY" : "ACTIVE",
                100.0*la_cold_hit/la_cold_total, la_cold_hit, la_cold_total, la_pred_cold,
                tm_small.ubatches ? la_pushed_bytes/1048576.0/tm_small.ubatches : 0.0, la_dup_skipped, la_ram_hits);
        }
        log_tm("ubatch  > 8", tm_large);
        if (timing && tm_small.ubatches > 0 && (io_n_prefetch > 0 || io_n_evict > 0)) {
            LLAMA_LOG_INFO("llama_moe_cache: timers io worker (%d threads): %zu prefetch jobs, %zu evict jobs; ms per ubatch <= 8: prefetch %.2f, evict %.2f "
                "(summed over threads); prefetch push-to-done %.3f ms per job\n",
                io_n_threads, io_n_prefetch, io_n_evict, io_prefetch_s*1000.0/tm_small.ubatches, io_evict_s*1000.0/tm_small.ubatches,
                io_n_prefetch ? io_prefetch_lat_s*1000.0/io_n_prefetch : 0.0);
        }
        if (reader) {
            LLAMA_LOG_INFO("llama_moe_cache: direct I/O: %.2f MiB read%s\n", reader->bytes.load()/1024.0/1024.0, reader->ok.load() ? "" : ", disabled after a failed read");
        }
    }
#pragma pop_macro("LLAMA_LOG_INFO")
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

ggml_tensor * llama_moe_cache::get_cpu_experts(const ggml_tensor * w) const {
    return pimpl->get_cpu_experts(w);
}

int32_t llama_moe_cache::lookahead_k() const {
    return pimpl->lookahead_k;
}

int32_t llama_moe_cache::lookahead_dist() const {
    return pimpl->lookahead_dist;
}

static bool sg_is_edge_tier_layer(int32_t il, int32_t n_layers) {
    static int32_t lo = -1, hi = -1;
    if (lo < 0) {
        lo = hi = 0;
        if (const char * et = getenv("LLAMA_MOE_CACHE_SG_EDGE_TIERS"); et && *et) {
            if (strchr(et, ',')) { sscanf(et, "%d,%d", &lo, &hi); } else { lo = hi = atoi(et); }
        }
    }
    return (lo > 0 && il < lo) || (hi > 0 && il >= n_layers - hi);
}

static bool sg_refresh_edge_only_enabled() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_MOE_CACHE_SG_REFRESH_EDGE");
        return v && atoi(v) != 0;
    }();
    return on;
}

ggml_tensor * llama_moe_cache::route_bias(int32_t il) const {
    if (il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return nullptr;
    }
    if (pimpl->is_full_resident_layer(il)) {
        return nullptr;
    }
    if (pimpl->draft_mode) {
        return pimpl->layers[il].route_bias_sg ? pimpl->layers[il].route_bias_sg : pimpl->layers[il].route_bias;
    }
    // During SG_REFRESH or prompt-tail ubatches, route refreshed SG layers 100% unbiased so true domain experts are discovered and admitted
    const bool refresh_il = pimpl->sg_refresh_mode != 0 && pimpl->is_supergraph_layer(il) &&
        (pimpl->sg_refresh_mode == 3 ||
         (pimpl->sg_refresh_mode == 2 && (!sg_refresh_edge_only_enabled() || sg_is_edge_tier_layer(il, (int32_t) pimpl->layers.size()))) ||
         (pimpl->sg_refresh_mode == 1 && sg_is_edge_tier_layer(il, (int32_t) pimpl->layers.size())));
    if (refresh_il) {
        return nullptr;
    }
    if (!pimpl->is_supergraph_layer(il) && pimpl->base_layer_rb_alpha(il) <= 0.0f) {
        return nullptr;
    }
    return pimpl->layers[il].route_bias;
}

bool llama_moe_cache::route_bias_includes_exp_b(int32_t il, const ggml_tensor * exp_probs_b) const {
    if (exp_probs_b == nullptr || il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return false;
    }
    const ggml_tensor * rb = route_bias(il);
    return rb != nullptr && rb == pimpl->layers[il].route_bias && pimpl->layers[il].exp_probs_b_src == exp_probs_b;
}

bool llama_moe_cache::is_supergraph(int32_t il) const {
    if (il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return false;
    }
    if (pimpl->is_full_resident_layer(il)) {
        return true;
    }
    if (pimpl->layers[il].ig >= 0 && pimpl->groups[pimpl->layers[il].ig].tid_preresolve) {
        return false;
    }
    if (pimpl->draft_mode) {
        return pimpl->layers[il].slot_map_dev != nullptr;
    }
    const bool refresh_il = pimpl->sg_refresh_mode != 0 && pimpl->is_supergraph_layer(il) &&
        (pimpl->sg_refresh_mode == 3 ||
         (pimpl->sg_refresh_mode == 2 && (!sg_refresh_edge_only_enabled() || sg_is_edge_tier_layer(il, (int32_t) pimpl->layers.size()))) ||
         (pimpl->sg_refresh_mode == 1 && sg_is_edge_tier_layer(il, (int32_t) pimpl->layers.size())));
    return !refresh_il && pimpl->is_supergraph_layer(il);
}

bool llama_moe_cache::is_full_resident(int32_t il) const {
    return pimpl->is_full_resident_layer(il);
}

int64_t llama_moe_cache::supergraph_max_tok() const {
    return pimpl->supergraph_max_tok;
}

bool llama_moe_cache::sg_active_for(int64_t n_tokens) const {
    return n_tokens > 0 && (n_tokens <= pimpl->supergraph_max_tok ||
        (pimpl->sg_prompt && n_tokens >= pimpl->sg_prompt_min && pimpl->sg_prompt_cache_warm()));
}

void llama_moe_cache::set_draft_mode(bool value) {
    pimpl->draft_mode = value;
}

bool llama_moe_cache::is_draft_mode() const {
    return pimpl->draft_mode;
}

void llama_moe_cache::set_exact_recovery(bool enable) {
    if (pimpl->exact_recovery_mode == enable) {
        return;
    }
    pimpl->exact_recovery_mode = enable;
    if (enable) {
        pimpl->demote_all_dyn_sg();
    }
    pimpl->apply_route_profile();
}

bool llama_moe_cache::is_exact_recovery() const {
    return pimpl->exact_recovery_mode;
}

void llama_moe_cache::set_route_profile(int32_t profile) {
    if (!pimpl->phase_routing_enable || pimpl->is_draft_model) {
        return;
    }
    const int32_t p = (profile < 0 || profile > 2) ? 0 : profile;
    if (pimpl->route_profile == p) {
        return;
    }
    pimpl->route_profile = p;
    pimpl->phase_switches++;
    pimpl->apply_route_profile();
}

int32_t llama_moe_cache::get_route_profile() const {
    return pimpl->route_profile;
}

void llama_moe_cache::commit_accepted_tokens(int32_t n_accepted) {
    if (!pimpl->accepted_commit_on || pimpl->is_draft_model) {
        return;
    }
    const int32_t hi = std::clamp<int32_t>(n_accepted, 0, 31);
    for (int32_t t = 1; t <= hi; ++t) {
        for (const auto & item : pimpl->pending_ram_touches[t]) {
            if (item.ig >= 0 && item.ig < (int32_t) pimpl->groups.size()) {
                pimpl->groups[item.ig].ram.touch(item.rs);
            }
        }
    }
    for (int32_t t = 0; t < 32; ++t) {
        pimpl->pending_ram_touches[t].clear();
    }
}

void llama_moe_cache::set_token_commit_weights(const float * sv, int32_t n_tok) {
    if (!pimpl->commit_weight_on || pimpl->is_draft_model) {
        return;
    }
    const int32_t n = std::clamp<int32_t>(n_tok, 0, 32);
    pimpl->token_commit_n = n;
    for (int32_t i = 0; i < n; ++i) {
        pimpl->token_commit_w[i] = (sv != nullptr && std::isfinite(sv[i])) ? std::clamp(sv[i], 0.0f, 1.0f) : 1.0f;
    }
}

void llama_moe_cache::set_dspark_extract_layers(const int32_t * layer_ids, int32_t n_extract) {
    if (pimpl->is_draft_model || layer_ids == nullptr || n_extract <= 0) {
        return;
    }
    if (pimpl->dspark_extract_mask.size() < pimpl->layers.size()) {
        pimpl->dspark_extract_mask.assign(pimpl->layers.size(), 0);
    }
    for (int32_t i = 0; i < n_extract; ++i) {
        const int32_t lid = layer_ids[i];
        if (lid >= 0 && lid < (int32_t) pimpl->dspark_extract_mask.size()) {
            pimpl->dspark_extract_mask[lid] = 1;
        }
    }
}

void llama_moe_cache::set_token_risk_mask(const uint8_t * risk, int32_t n_tok, float tau_mass_base) {
    if (pimpl->is_draft_model) {
        return;
    }
    const int32_t n = std::clamp<int32_t>(n_tok, 0, 32);
    pimpl->token_risk_n = n;
    pimpl->token_tau_mass_base = std::clamp(tau_mass_base, 0.65f, 1.00f);
    for (int32_t i = 0; i < n; ++i) {
        pimpl->token_risk_mask[i] = risk ? risk[i] : (i == 0 ? 2u : 1u);
    }
    for (int32_t i = 0; i < 32; ++i) {
        pimpl->step_tok_skips[i] = 0;
    }
}

void llama_moe_cache::get_step_skips(int32_t * out_skips, int32_t max_tok) const {
    if (!out_skips || max_tok <= 0) {
        return;
    }
    const int32_t n = std::min<int32_t>(max_tok, 32);
    for (int32_t i = 0; i < n; ++i) {
        out_skips[i] = pimpl->step_tok_skips[i];
    }
}

bool llama_moe_cache::is_cold_ram_lossless() const {
    if (!pimpl || pimpl->is_draft_model || pimpl->ssd_async_tail) { return false; }
    for (const auto & g : pimpl->groups) {
        if (g.ram.active() && g.ram.n_slots > 0 && (g.ram.n_used * 4 < (size_t) g.ram.n_slots * 3)) { return true; }
    }
    return false;
}

ggml_tensor * llama_moe_cache::sg_logits_dst(int32_t il) const {
    if (pimpl->draft_mode || pimpl->is_full_resident_layer(il) || !pimpl->sg_async_refresh || il < 0 || il >= (int32_t) pimpl->layers.size()) {
        return nullptr;
    }
    return pimpl->layers[il].sg_logits_dev;
}

bool llama_moe_cache::sg_decode_refresh_enabled() const {
    return pimpl->sg_async_refresh && (pimpl->sg_refresh_n > 0 || pimpl->sg_refresh_edge_n > 0);
}

bool llama_moe_cache::begin_decode_step(int64_t n_tokens, int64_t n_outputs, const int32_t * tokens, uint32_t n_seqs_unq) {
    if (!pimpl->draft_mode && n_tokens > 0 && n_tokens <= 32) {
        pimpl->decode_active.store(true, std::memory_order_release);
    }
    if (pimpl->accepted_commit_on) {
        for (int32_t t = 0; t < 32; ++t) { pimpl->pending_ram_touches[t].clear(); }
    }
    if (pimpl->pop_any_active()) {
        pimpl->reap_populate_ram_async();
    }
    pimpl->scan_verify_ubatch = (n_tokens > 1 && n_tokens <= 32 && n_outputs == n_tokens && n_seqs_unq == 1);
    if (pimpl->dyn_sg_enable && n_tokens > 32) {
        pimpl->demote_all_dyn_sg();
    }
    for (auto & g : pimpl->groups) {
        pimpl->commit_deferred_h2d_group(g, /*host_sync=*/ false);
        g.lru.begin_batch();
    }
    if (pimpl->draft_mode) {
        return false;
    }
    const bool tid_topo_changed = pimpl->resolve_tid_groups(n_tokens, tokens);
    pimpl->cooc_prefetch_pre_l0(n_tokens, tokens);
    if (!pimpl->has_sg_mode()) {
        return tid_topo_changed;
    }
    const int32_t prev = pimpl->sg_refresh_mode;
    auto wait_stage = [&]() {
        if (pimpl->sg_stage_done) {
            uint32_t sp = 0;
            while (!pimpl->sg_stage_done->load(std::memory_order_acquire)) {
                if (++sp < 64u) {
                    std::this_thread::yield();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
    };
    bool first_decode = false;
    if (n_tokens > 1 && (n_tokens > pimpl->supergraph_max_tok || n_outputs < n_tokens)) {
        if (!pimpl->sg_prompt_active) {
            wait_stage();
            pimpl->commit_sg_h2d();
            pimpl->sg_d2h_mode      = 0;
            pimpl->sg_prompt_active = true;
            pimpl->sg_prompt_staged = false;
            pimpl->sg_logits_prompt_dirty = true;
            pimpl->sg_prompt_chunks = 0;
            if (pimpl->sg_async_refresh) {
                for (auto & g : pimpl->groups) {
                    if (g.sg_logits_bank != nullptr) {
                        if (auto * ev = pimpl->devices[g.id].sg_d2h_event) {
                            ggml_backend_event_synchronize(ev);
                        }
                        float * p = g.sg_logits_ptr ? g.sg_logits_ptr : g.sg_logits_host.data();
                        std::memset(p, 0, g.sg_logits_host.size() * sizeof(float));
                        ggml_backend_tensor_set_async(pimpl->devices[g.id].backend, g.sg_logits_bank, p, 0, ggml_nbytes(g.sg_logits_bank));
                    }
                }
            }
        }
        pimpl->sg_decode_step    = 0;
        pimpl->sg_d2h_step       = 0;
        pimpl->sg_sync_stage     = 0;
        pimpl->sg_last_full_step = 0;
        pimpl->sg_last_edge_step = 0;
        const bool allow_sg_prompt = pimpl->sg_prompt && n_tokens >= pimpl->sg_prompt_min && pimpl->sg_prompt_cache_warm();
        pimpl->sg_prompt_used_sg = allow_sg_prompt;
        pimpl->sg_refresh_mode   = (allow_sg_prompt && pimpl->sg_prompt == 1) ? 0
            : (allow_sg_prompt && pimpl->sg_prompt == 2) ? 1
            : (n_tokens > pimpl->supergraph_max_tok ? 0 : 3);
        const int32_t cur_prompt_state = (allow_sg_prompt ? 10 : 0) + pimpl->sg_refresh_mode;
        const int32_t prev_prompt_state = pimpl->sg_last_prompt_state;
        pimpl->sg_last_prompt_state = cur_prompt_state;
        if (!allow_sg_prompt || !pimpl->sg_async_refresh || pimpl->sg_prompt_staged ||
                pimpl->sg_d2h_mode != 3 || (n_outputs == 0 && pimpl->sg_prompt_chunks < 2)) {
            return tid_topo_changed || (prev_prompt_state >= 0 && cur_prompt_state != prev_prompt_state);
        }
        pimpl->sg_prompt_staged = true; // fall through once to stage prompt-hot experts during multi-chunk prefill
    } else if (pimpl->sg_async_refresh) {
        pimpl->sg_prompt_active = false;
        first_decode = (pimpl->sg_decode_step == 0);
        pimpl->sg_decode_step += n_tokens;
        const int64_t step = pimpl->sg_decode_step;
        if (pimpl->sg_prompt_staged && pimpl->sg_sync_stage < 2) {
            pimpl->sg_sync_stage = 2;
            pimpl->sg_last_full_step = step;
            pimpl->sg_last_edge_step = step;
        }
        bool do_sync_full = false;
        // i268: Allow speculative verify batches (n_tokens <= 8) to trigger cold-start SG sync once at decode start + sg_refresh_first
        if (!pimpl->sg_prompt_cache_warm() && pimpl->sg_refresh_n > 0 && n_tokens <= 16 &&
            (first_decode || (step >= pimpl->sg_refresh_first && pimpl->sg_sync_stage < 2))) {
            do_sync_full = true;
            if (pimpl->sg_sync_stage < 2) {
                pimpl->sg_sync_stage = (step >= pimpl->sg_refresh_first) ? 2 : 1;
            }
        }
        if (!pimpl->sg_fast_sync && pimpl->sg_sync_full && !pimpl->sg_prompt && pimpl->sg_refresh_n > 0 && n_tokens == 1) {
            if (pimpl->sg_sync_stage == 0) {
                do_sync_full = true;
                pimpl->sg_sync_stage = (step >= pimpl->sg_refresh_first) ? 2 : 1;
            } else if (pimpl->sg_sync_stage == 1 && pimpl->sg_sync_full && step >= pimpl->sg_refresh_first) {
                do_sync_full = true;
                pimpl->sg_sync_stage = 2;
            }
        }
        if (do_sync_full) {
            wait_stage();
            pimpl->commit_sg_h2d();
            if (pimpl->sg_logits_prompt_dirty) {
                for (auto & g : pimpl->groups) {
                    if (g.sg_logits_bank != nullptr) {
                        if (auto * ev = pimpl->devices[g.id].sg_d2h_event) {
                            ggml_backend_event_synchronize(ev);
                        }
                        float * p = g.sg_logits_ptr ? g.sg_logits_ptr : g.sg_logits_host.data();
                        std::memset(p, 0, g.sg_logits_host.size() * sizeof(float));
                        ggml_backend_tensor_set_async(pimpl->devices[g.id].backend, g.sg_logits_bank, p, 0, ggml_nbytes(g.sg_logits_bank));
                    }
                }
                pimpl->sg_logits_prompt_dirty = false;
            }
            pimpl->sg_d2h_mode = 0;
            pimpl->sg_last_full_step = step;
            pimpl->sg_last_edge_step = step;
            pimpl->sg_refresh_mode = 2;
            const int32_t prev_dec = pimpl->sg_last_decode_mode;
            pimpl->sg_last_decode_mode = pimpl->sg_refresh_mode;
            return tid_topo_changed || (prev_dec >= 0 && pimpl->sg_refresh_mode != prev_dec);
        }
        pimpl->sg_refresh_mode = 0;
    } else {
        first_decode = (pimpl->sg_decode_step == 0);
        pimpl->sg_decode_step += n_tokens;
        const int64_t step = pimpl->sg_decode_step;
        const bool full_ref = pimpl->sg_refresh_n > 0 &&
            (first_decode || step == pimpl->sg_refresh_first ||
             (step > pimpl->sg_refresh_first && (step % pimpl->sg_refresh_n) < n_tokens));
        const bool edge_ref = pimpl->sg_refresh_edge_n > 0 &&
            (first_decode || (step % pimpl->sg_refresh_edge_n) < n_tokens);
        pimpl->sg_refresh_mode = full_ref ? 2 : (edge_ref ? 1 : 0);
        const int32_t prev_dec = pimpl->sg_last_decode_mode;
        pimpl->sg_last_decode_mode = pimpl->sg_refresh_mode;
        return tid_topo_changed || (prev_dec >= 0 && pimpl->sg_refresh_mode != prev_dec);
    }

    if (pimpl->sg_async_refresh) {
        // 1. Fast-sync (mode=4) or prompt-sum (mode=3) staging
        const bool stage_now = (pimpl->sg_d2h_mode != 0 && !pimpl->sg_stage_done);
        if (stage_now && (pimpl->sg_d2h_mode == 4 || pimpl->sg_prompt_active || (first_decode && pimpl->sg_d2h_mode == 3))) {
            const bool prompt_only_commit = (pimpl->sg_d2h_mode == 3 && first_decode);
            const int32_t mode = (prompt_only_commit && pimpl->sg_fast_sync) ? 4 : pimpl->sg_d2h_mode;
            if (prompt_only_commit && pimpl->sg_sync_stage < 2) {
                pimpl->sg_sync_stage = 2;
            }
            pimpl->sg_d2h_mode = 0;
            const int32_t n_layers = (int32_t) pimpl->layers.size();
            const int32_t k_top = pimpl->n_expert_used;
            // Scale stage_cap dynamically by expert size so large-expert models do not starve layers
            size_t max_exp_bytes = 0;
            for (const auto & l : pimpl->layers) {
                size_t eb = 0;
                for (const auto * e : l.experts) { if (e) { eb += llama_moe_expert_bytes(e); } }
                if (eb > max_exp_bytes) { max_exp_bytes = eb; }
            }
            const size_t stage_cap = (mode == 4)
                ? std::max<size_t>(128ULL << 20, 64ULL * max_exp_bytes)
                : std::max<size_t>(64ULL << 20, 48ULL * max_exp_bytes);
            std::vector<std::pair<uint8_t *, llama_memory_range>> stage;
            size_t total_bytes = 0;
            pimpl->return_sg_spare_slots();
            pimpl->sg_pend.clear();
            pimpl->sg_hits.assign(n_layers, {});
            std::vector<int32_t> top_idx;
            struct sg_fs_cand { int32_t il; int32_t e; int32_t rank; float prio; bool is_edge; };
            std::vector<sg_fs_cand> cands;
            cands.reserve((size_t) n_layers * (size_t) k_top);
            std::vector<bool> dev_synced(pimpl->devices.size(), false);
            const bool edge_only = (mode == 1 || (mode != 3 && mode != 4 && sg_refresh_edge_only_enabled()));
            for (auto & g : pimpl->groups) {
                if (g.sg_logits_bank == nullptr) { continue; }
                if (!dev_synced[g.id]) {
                    auto & dev = pimpl->devices[g.id];
                    if (dev.sg_d2h_event != nullptr) {
                        ggml_backend_event_synchronize(dev.sg_d2h_event);
                    } else {
                        ggml_backend_synchronize(dev.backend);
                    }
                    dev_synced[g.id] = true;
                }
                const int32_t n_exp = (int32_t) g.ref[0]->ne[2];
                const size_t n_sgl = g.sg_layers.size();
                for (size_t s = 0; s < n_sgl; ++s) {
                    const int32_t il = g.sg_layers[s];
                    const bool is_edge = sg_is_edge_tier_layer(il, n_layers);
                    if (edge_only && !is_edge) { continue; }
                    const float * row = (g.sg_logits_ptr ? g.sg_logits_ptr : g.sg_logits_host.data()) + s * (size_t) n_exp;
                    const int32_t * slots = (const int32_t *) pimpl->layers[il].slot_map->data;
                    top_idx.resize(n_exp);
                    for (int32_t i = 0; i < n_exp; ++i) { top_idx[i] = i; }
                    const int32_t k = std::min((mode == 4 || is_edge) ? k_top : std::min(k_top, 6), n_exp);
                    const auto & eb = pimpl->layers[il].exp_probs_b_host;
                    const bool has_eb = (mode != 3 && !prompt_only_commit && (int32_t) eb.size() == n_exp);
                    std::partial_sort(top_idx.begin(), top_idx.begin() + k, top_idx.end(),
                        [row, &eb, has_eb](int32_t a, int32_t b) {
                            return (has_eb ? (row[a] + eb[a]) : row[a]) > (has_eb ? (row[b] + eb[b]) : row[b]);
                        });
                    float w_sum = 0.0f;
                    for (int32_t i = 0; i < k; ++i) { w_sum += std::max(0.0f, row[top_idx[i]]); }
                    const float inv_w = 1.0f / std::max(w_sum, 1e-6f);
                    for (int32_t i = 0; i < k; ++i) {
                        const int32_t e = top_idx[i];
                        if (slots[e] < g.n_slots) { pimpl->sg_hits[il].push_back(e); continue; }
                        cands.push_back({ il, e, i, std::max(0.0f, row[e]) * inv_w * (is_edge ? 1.25f : 1.0f), is_edge });
                    }
                }
                // i269: Reset sg_logits_bank AFTER reading prompt sums on prompt->decode transition so decode EMA starts clean
                if (prompt_only_commit) {
                    float * p = g.sg_logits_ptr ? g.sg_logits_ptr : g.sg_logits_host.data();
                    std::memset(p, 0, g.sg_logits_host.size() * sizeof(float));
                    ggml_backend_tensor_set_async(pimpl->devices[g.id].backend, g.sg_logits_bank, p, 0, ggml_nbytes(g.sg_logits_bank));
                }
            }
            if (prompt_only_commit) {
                pimpl->sg_logits_prompt_dirty = false;
            }
            // Fair global admission: rank-0/1 misses across ALL layers first, then rank-2+
            std::sort(cands.begin(), cands.end(), [](const sg_fs_cand & a, const sg_fs_cand & b) {
                const bool a01 = a.rank < 2, b01 = b.rank < 2;
                return a01 != b01 ? a01 : (a.prio != b.prio ? a.prio > b.prio : a.il < b.il);
            });
            std::vector<int32_t> added_layer(n_layers, 0);
            static const int32_t sg_prompt_max_exp = [] {
                const char * v = getenv("LLAMA_MOE_CACHE_SG_PROMPT_MAX");
                return v && *v ? std::max(1, atoi(v)) : 0;
            }();
            const int32_t max_total_m3 = (mode == 3 && sg_prompt_max_exp > 0) ? sg_prompt_max_exp : INT32_MAX;
            for (const auto & c : cands) {
                if ((int32_t) pimpl->sg_pend.size() >= max_total_m3) { break; }
                const int32_t max_per_layer = (mode == 4) ? 4 : (c.is_edge ? 2 : 1);
                if (added_layer[c.il] >= max_per_layer) { continue; }
                auto & l = pimpl->layers[c.il];
                auto & g = pimpl->groups[l.ig];
                const bool can_rq = pimpl->devices[g.id].requant_fn != nullptr;
                bool type_ok = true;
                size_t exp_bytes = 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    if (g.banks[ip]->type != l.experts[ip]->type &&
                        !(can_rq && impl::is_gpu_requant_pair(g.banks[ip]->type, l.experts[ip]->type))) {
                        type_ok = false; break;
                    }
                    exp_bytes += llama_moe_expert_bytes(l.experts[ip]);
                }
                if (!type_ok || total_bytes + exp_bytes > stage_cap) { continue; }
                // i260: when mode==3 has no explicit SG_PROMPT_MAX override, cap to available free_slots
                // so cold prompt staging never falls back to synchronous main-stream H2D+requant during decode.
                if (mode == 3 && sg_prompt_max_exp == 0 && g.free_slots.empty()) { continue; }
                llama_moe_cache::impl::sg_staged item;
                item.il = c.il; item.e = c.e; item.offs.resize(l.experts.size());
                if (mode == 3 && !g.free_slots.empty()) {
                    item.spare_slot = g.free_slots.back();
                    g.free_slots.pop_back();
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    item.offs[ip] = total_bytes;
                    total_bytes += llama_moe_expert_bytes(l.experts[ip]);
                }
                pimpl->sg_pend.push_back(std::move(item));
                added_layer[c.il]++;
            }
            if (!pimpl->sg_pend.empty()) {
                // Keep mode==3/4 staging in pageable sg_stage_buf so main-stream async H2D cannot race with next staging
                pimpl->sg_stage_buf.resize(total_bytes);
                pimpl->sg_stage_ptr = pimpl->sg_stage_buf.data();
                stage.reserve(pimpl->sg_pend.size() * 3);
                std::vector<llama_moe_cache::impl::io_job::h2d_copy> h2d;
                if (mode == 3) {
                    h2d.reserve(pimpl->sg_pend.size() * 3);
                }
                for (const auto & item : pimpl->sg_pend) {
                    const auto & l = pimpl->layers[item.il];
                    const auto & g = pimpl->groups[l.ig];
                    auto rq_fn = pimpl->devices[g.id].requant_fn;
                    const int32_t ram_slot = g.ram.active() ? g.ram.lookup(item.il, item.e) : -1;
                    if (ram_slot >= 0) { g.ram.wait_inflight(ram_slot); }
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const ggml_tensor * w = l.experts[ip];
                        const size_t src_sz = llama_moe_expert_bytes(w);
                        const size_t dst_sz = g.banks[ip]->nb[2];
                        uint8_t * dst_host = pimpl->sg_stage_ptr + item.offs[ip];
                        const uint8_t * src_ptr = (ram_slot >= 0 && g.ram.banks[ip]->type == w->type)
                            ? ((const uint8_t *) g.ram.banks[ip]->data + (size_t) ram_slot * g.ram.banks[ip]->nb[2])
                            : ((const uint8_t *) w->data + (size_t) item.e * w->nb[2]);
                        stage.push_back({ dst_host, { src_ptr, src_sz } });
                        if (mode == 3 && item.spare_slot >= 0) {
                            h2d.push_back({ g.banks[ip], dst_host, (size_t) item.spare_slot * dst_sz, src_sz,
                                (int) w->type, w->ne[0] * w->ne[1], rq_fn });
                            for (int sc = 0; sc < LLAMA_MOE_CACHE_SCALE_COUNT; ++sc) {
                                if (g.scale_banks[ip][sc] != nullptr) {
                                    const size_t rsz = (size_t) g.scale_rows[ip][sc] * sizeof(float);
                                    h2d.push_back({ g.scale_banks[ip][sc],
                                        l.scales[ip][sc].data() + (size_t) item.e * g.scale_rows[ip][sc],
                                        (size_t) item.spare_slot * rsz, rsz });
                                }
                            }
                        }
                    }
                }
                if (mode == 4) {
                    // Batched cross-layer direct I/O (or prefetch) + 4-thread parallel copy into staging RAM (0 graph flips!)
                    const bool use_dio = (pimpl->reader != nullptr && pimpl->reader->ok);
                    auto copy_one = [&](const std::pair<uint8_t *, llama_memory_range> & c) {
                        if (use_dio && pimpl->reader->read_to_host((const uint8_t *) c.second.addr, c.second.size, c.first)) {
                            return;
                        }
                        memcpy(c.first, c.second.addr, c.second.size);
                    };
                    if (!use_dio) {
                        llama_memory_ranges mr;
                        mr.reserve(stage.size());
                        for (const auto & c : stage) { mr.push_back(c.second); }
                        llama_prefetch(std::move(mr));
                    }
                    const size_t n_thr = std::min<size_t>(4, std::max<size_t>(1, stage.size()));
                    if (n_thr > 1) {
                        std::vector<std::thread> pool;
                        pool.reserve(n_thr - 1);
                        for (size_t t = 1; t < n_thr; ++t) {
                            pool.emplace_back([&, t]() {
                                for (size_t i = t; i < stage.size(); i += n_thr) {
                                    copy_one(stage[i]);
                                }
                            });
                        }
                        for (size_t i = 0; i < stage.size(); i += n_thr) {
                            copy_one(stage[i]);
                        }
                        for (auto & th : pool) { th.join(); }
                    } else {
                        for (const auto & c : stage) { copy_one(c); }
                    }
                    std::stable_sort(pimpl->sg_pend.begin(), pimpl->sg_pend.end(),
                        [](const llama_moe_cache::impl::sg_staged & a, const llama_moe_cache::impl::sg_staged & b) {
                            return a.il < b.il;
                        });
                    pimpl->sg_stage_done = std::make_shared<std::atomic<bool>>(true);
                    // Fall through immediately to atomic commit below!
                } else {
                    std::stable_sort(pimpl->sg_pend.begin(), pimpl->sg_pend.end(),
                        [](const llama_moe_cache::impl::sg_staged & a, const llama_moe_cache::impl::sg_staged & b) {
                            return a.il < b.il;
                        });
                    pimpl->sg_stage_done = std::make_shared<std::atomic<bool>>(false);
                    pimpl->worker_push_stage(std::move(stage), pimpl->sg_stage_done, &pimpl->sg_stage_outstanding, std::move(h2d));
                    if (!pimpl->sg_prompt_active) {
        const int32_t prev_dec = pimpl->sg_last_decode_mode;
        pimpl->sg_last_decode_mode = pimpl->sg_refresh_mode;
        return tid_topo_changed || (prev_dec >= 0 && pimpl->sg_refresh_mode != prev_dec);
    }
    return tid_topo_changed || pimpl->sg_refresh_mode != prev;
                }
            } else if (mode != 4) {
                if (!pimpl->sg_prompt_active) {
        const int32_t prev_dec = pimpl->sg_last_decode_mode;
        pimpl->sg_last_decode_mode = pimpl->sg_refresh_mode;
        return tid_topo_changed || (prev_dec >= 0 && pimpl->sg_refresh_mode != prev_dec);
    }
    return tid_topo_changed || pimpl->sg_refresh_mode != prev;
            }
        }
        if (first_decode && pimpl->sg_logits_prompt_dirty) {
            for (auto & g : pimpl->groups) {
                if (g.sg_logits_bank != nullptr) {
                    if (auto * ev = pimpl->devices[g.id].sg_d2h_event) {
                        ggml_backend_event_synchronize(ev);
                    }
                    float * p = g.sg_logits_ptr ? g.sg_logits_ptr : g.sg_logits_host.data();
                    std::memset(p, 0, g.sg_logits_host.size() * sizeof(float));
                    ggml_backend_tensor_set_async(pimpl->devices[g.id].backend, g.sg_logits_bank, p, 0, ggml_nbytes(g.sg_logits_bank));
                }
            }
            pimpl->sg_logits_prompt_dirty = false;
        }

        // 2. Atomically commit background-staged misses into VRAM (zero quarantine holes during NVMe read!)
        if (pimpl->sg_stage_done && pimpl->sg_stage_done->load(std::memory_order_acquire)) {
            if (pimpl->sg_commit_pos == 0) {
                // Promote active top-k hits across all SG layers BEFORE evicting victims for misses
                const int64_t delta_tok = std::max<int64_t>(1, pimpl->sg_refresh_n);
                for (size_t hl = 0; hl < pimpl->sg_hits.size(); ++hl) {
                    if (pimpl->sg_hits[hl].empty()) { continue; }
                    const int32_t ig = pimpl->layers[hl].ig;
                    if (ig >= 0) {
                        auto & g = pimpl->groups[ig];
                        const int32_t * slots = (const int32_t *) pimpl->layers[hl].slot_map->data;
                        std::vector<int32_t> live_hits;
                        live_hits.reserve(pimpl->sg_hits[hl].size());
                        for (int32_t he : pimpl->sg_hits[hl]) {
                            if (slots[he] < g.n_slots) { live_hits.push_back(he); }
                        }
                        if (!live_hits.empty()) {
                            std::vector<moe_cache_lru::fill> dummy_f, dummy_c;
                            size_t dummy_h = 0;
                            g.lru.plan((int32_t) hl, live_hits.data(), live_hits.size(),
                                delta_tok, 0, pimpl->n_zero, [](size_t) { return (size_t) 0; }, dummy_f, dummy_c, dummy_h);
                        }
                    }
                    // Keep sg_hits[hl] intact so live_hits stay protected inside plan_ids during miss admission below
                }
            }
            std::vector<moe_cache_lru::fill> fills, cpu;
            size_t n_hit = 0;
            std::vector<bool> group_touched(pimpl->groups.size(), false);
            size_t idx = pimpl->sg_commit_pos;
            size_t committed = 0;
            while (idx < pimpl->sg_pend.size() && (pimpl->sg_commit_max == 0 || committed < pimpl->sg_commit_max)) {
                const int32_t il = pimpl->sg_pend[idx].il;
                size_t j = idx;
                std::vector<int32_t> plan_ids;
                while (j < pimpl->sg_pend.size() && pimpl->sg_pend[j].il == il &&
                       (pimpl->sg_commit_max == 0 || committed + (j - idx) < pimpl->sg_commit_max || j == idx)) {
                    plan_ids.push_back(pimpl->sg_pend[j].e);
                    ++j;
                }
                auto & l = pimpl->layers[il];
                auto & g = pimpl->groups[l.ig];
                if ((size_t) il < pimpl->sg_hits.size()) {
                    const int32_t * slots = (const int32_t *) l.slot_map->data;
                    for (int32_t he : pimpl->sg_hits[il]) {
                        if (slots[he] < g.n_slots) { plan_ids.push_back(he); }
                    }
                    pimpl->sg_hits[il].clear();
                }
                ggml_backend_t b = pimpl->devices[g.id].backend;
                const int64_t delta_tok = std::max<int64_t>(1, pimpl->sg_refresh_n);
                if (g.lru.plan(il, plan_ids.data(), plan_ids.size(), delta_tok, (int32_t) plan_ids.size(), pimpl->n_zero,
                        [](size_t) { return (size_t) 0; }, fills, cpu, n_hit)) {
                    for (const auto & f : fills) {
                        for (size_t k = idx; k < j; ++k) {
                            if (pimpl->sg_pend[k].e == f.expert) {
                                if (pimpl->sg_pend[k].spare_slot >= 0) {
                                    // Zero-stall atomic pointer swap: weights + scales were already uploaded concurrently to spare_slot
                                    g.lru.swap_slot(f.slot, pimpl->sg_pend[k].spare_slot);
                                    g.free_slots.push_back(f.slot);
                                    pimpl->sg_pend[k].spare_slot = -1;
                                } else {
                                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                                        ggml_tensor * bank = g.banks[ip];
                                        const ggml_tensor * w = l.experts[ip];
                                        const size_t dst_off = (size_t) f.slot * bank->nb[2];
                                        if (bank->type != w->type && pimpl->devices[g.id].requant_fn) {
                                            pimpl->devices[g.id].requant_fn(b, bank,
                                                pimpl->sg_stage_ptr + pimpl->sg_pend[k].offs[ip],
                                                dst_off, (int) w->type, llama_moe_expert_bytes(w), w->ne[0] * w->ne[1]);
                                        } else {
                                            ggml_backend_tensor_set_async(b, bank, pimpl->sg_stage_ptr + pimpl->sg_pend[k].offs[ip], dst_off, bank->nb[2]);
                                        }
                                        for (int sc = 0; sc < LLAMA_MOE_CACHE_SCALE_COUNT; ++sc) {
                                            if (g.scale_banks[ip][sc] != nullptr) {
                                                const size_t rsz = (size_t) g.scale_rows[ip][sc] * sizeof(float);
                                                ggml_backend_tensor_set_async(b, g.scale_banks[ip][sc],
                                                    l.scales[ip][sc].data() + (size_t) f.expert * g.scale_rows[ip][sc],
                                                    (size_t) f.slot * rsz, rsz);
                                            }
                                        }
                                    }
                                }
                                break;
                            }
                        }
                    }
                    group_touched[l.ig] = true;
                }
                for (size_t k = idx; k < j; ++k) {
                    if (pimpl->sg_pend[k].spare_slot >= 0) {
                        g.free_slots.push_back(pimpl->sg_pend[k].spare_slot);
                        pimpl->sg_pend[k].spare_slot = -1;
                    }
                }
                committed += (j - idx);
                idx = j;
            }
            for (size_t ig = 0; ig < pimpl->groups.size(); ++ig) {
                if (group_touched[ig]) {
                    for (int32_t jl : pimpl->groups[ig].layers) {
                        pimpl->sync_route_bias(jl);
                    }
                }
            }
            pimpl->sg_commit_pos = idx;
            if (pimpl->sg_commit_pos >= pimpl->sg_pend.size()) {
                // Promote hit-only SG layers too so their LRU clocks advance uniformly and don't starve/immortalize
                const int64_t delta_tok = std::max<int64_t>(1, pimpl->sg_refresh_n);
                for (size_t hl = 0; hl < pimpl->sg_hits.size(); ++hl) {
                    if (pimpl->sg_hits[hl].empty()) { continue; }
                    const int32_t ig = pimpl->layers[hl].ig;
                    if (ig >= 0) {
                        auto & g = pimpl->groups[ig];
                        const int32_t * slots = (const int32_t *) pimpl->layers[hl].slot_map->data;
                        std::vector<int32_t> live_hits;
                        live_hits.reserve(pimpl->sg_hits[hl].size());
                        for (int32_t he : pimpl->sg_hits[hl]) {
                            if (slots[he] < g.n_slots) { live_hits.push_back(he); }
                        }
                        if (!live_hits.empty()) {
                            std::vector<moe_cache_lru::fill> dummy_f, dummy_c;
                            size_t dummy_h = 0;
                            g.lru.plan((int32_t) hl, live_hits.data(), live_hits.size(),
                                delta_tok, 0, pimpl->n_zero, [](size_t) { return (size_t) 0; }, dummy_f, dummy_c, dummy_h);
                        }
                    }
                    // Keep sg_hits[hl] intact so live_hits stay protected inside plan_ids during miss admission below
                }
                pimpl->sg_pend.clear();
                pimpl->sg_stage_done.reset();
                pimpl->sg_commit_pos = 0;
            }
        } else if (pimpl->sg_d2h_mode != 0 && !pimpl->sg_stage_done && pimpl->sg_decode_step >= pimpl->sg_d2h_step + 2) {
            // 2. Process completed async D2H logits, cap misses per layer, stage into pinned dstages[0] (<= 64 MiB)
            const int32_t mode = pimpl->sg_d2h_mode;
            pimpl->sg_d2h_mode = 0;
            const int32_t n_layers = (int32_t) pimpl->layers.size();
            const int32_t k_top = pimpl->n_expert_used;
            // Scale stage_cap dynamically by expert size so large-expert models do not starve layers
            size_t max_exp_bytes = 0;
            for (const auto & l : pimpl->layers) {
                size_t eb = 0;
                for (const auto * e : l.experts) { if (e) { eb += llama_moe_expert_bytes(e); } }
                if (eb > max_exp_bytes) { max_exp_bytes = eb; }
            }
            const size_t stage_cap = (mode == 2)
                ? std::max<size_t>(128ULL << 20, 48ULL * max_exp_bytes)
                : std::max<size_t>(64ULL << 20, 32ULL * max_exp_bytes);
            std::vector<std::pair<uint8_t *, llama_memory_range>> stage;
            size_t total_bytes = 0;
            pimpl->return_sg_spare_slots();
            pimpl->sg_pend.clear();
            pimpl->sg_hits.assign(n_layers, {});
            std::vector<int32_t> top_idx;

            struct sg_cand { int32_t il; int32_t e; int32_t rank; float prio; bool is_edge; };
            std::vector<sg_cand> cands;
            cands.reserve((size_t) n_layers * (size_t) k_top);
            std::vector<bool> dev_synced(pimpl->devices.size(), false);
            const bool edge_only = (mode == 1 || sg_refresh_edge_only_enabled());
            for (auto & g : pimpl->groups) {
                if (g.sg_logits_bank == nullptr) { continue; }
                if (!dev_synced[g.id]) {
                    auto & dev = pimpl->devices[g.id];
                    if (dev.sg_d2h_event != nullptr) {
                        ggml_backend_event_synchronize(dev.sg_d2h_event);
                    } else {
                        ggml_backend_synchronize(dev.backend);
                    }
                    dev_synced[g.id] = true;
                }
                const int32_t n_exp = (int32_t) g.ref[0]->ne[2];
                for (size_t s = 0; s < g.sg_layers.size(); ++s) {
                    const int32_t il = g.sg_layers[s];
                    const bool is_edge = sg_is_edge_tier_layer(il, n_layers);
                    if (edge_only && !is_edge) { continue; }
                    const float * row = (g.sg_logits_ptr ? g.sg_logits_ptr : g.sg_logits_host.data()) + s * (size_t) n_exp;
                    const int32_t * slots = (const int32_t *) pimpl->layers[il].slot_map->data;
                    top_idx.resize(n_exp);
                    for (int32_t i = 0; i < n_exp; ++i) { top_idx[i] = i; }
                    const int32_t k = std::min((mode == 2 || is_edge) ? k_top : std::min(k_top, 6), n_exp);
                    const auto & eb = pimpl->layers[il].exp_probs_b_host;
                    const bool has_eb = ((int32_t) eb.size() == n_exp);
                    std::partial_sort(top_idx.begin(), top_idx.begin() + k, top_idx.end(),
                        [row, &eb, has_eb](int32_t a, int32_t b) {
                            return (has_eb ? (row[a] + eb[a]) : row[a]) > (has_eb ? (row[b] + eb[b]) : row[b]);
                        });
                    float w_sum = 0.0f;
                    float miss_w = 0.0f;
                    for (int32_t i = 0; i < k; ++i) {
                        const float wi = std::max(0.0f, row[top_idx[i]]);
                        w_sum += wi;
                        if (slots[top_idx[i]] >= g.n_slots) { miss_w += wi; }
                    }
                    const float inv_w = 1.0f / std::max(w_sum, 1e-6f);
                    const float miss_mass = miss_w * inv_w;
                    static const float sg_ref_min_miss_mass = [] {
                        const char * v = getenv("LLAMA_MOE_CACHE_SG_REFRESH_MIN_MISS");
                        return v && *v ? (float) atof(v) : 0.15f;
                    }();
                    const bool is_cold_layer = (g.lru.n_res_layer[il] <= g.lru.layer_floor_of(il));
                    for (int32_t i = 0; i < k; ++i) {
                        const int32_t e = top_idx[i];
                        if (slots[e] < g.n_slots) {
                            pimpl->sg_hits[il].push_back(e);
                            continue;
                        }
                        const float norm_p = std::max(0.0f, row[e]) * inv_w;
                        if (!is_cold_layer && miss_mass < sg_ref_min_miss_mass && i >= 1) { continue; }
                        if (!is_cold_layer && i >= 2 && norm_p < 0.12f) { continue; }
                        cands.push_back({ il, e, i, norm_p * (is_edge ? 1.25f : 1.0f), is_edge });
                    }
                }
            }
            // Admit all rank-0/1 misses across all layers first (ordered by normalized routing weight), then rank-2+
            std::sort(cands.begin(), cands.end(), [](const sg_cand & a, const sg_cand & b) {
                const bool a01 = a.rank < 2, b01 = b.rank < 2;
                return a01 != b01 ? a01 : (a.prio != b.prio ? a.prio > b.prio : a.il < b.il);
            });
            static const int32_t sg_ref_max_exp = [] {
                const char * v = getenv("LLAMA_MOE_CACHE_SG_REFRESH_MAX");
                return v && *v ? std::max(1, atoi(v)) : 0;
            }();
            std::vector<int32_t> added_layer(n_layers, 0);
            for (const auto & c : cands) {
                if (sg_ref_max_exp > 0 && (int32_t) pimpl->sg_pend.size() >= sg_ref_max_exp) { break; }
                const int32_t max_per_layer = (sg_ref_max_exp > 0 && sg_ref_max_exp <= 16) ? 1 : ((mode == 2 || c.is_edge) ? 2 : 1);
                if (added_layer[c.il] >= max_per_layer) { continue; }
                auto & l = pimpl->layers[c.il];
                auto & g = pimpl->groups[l.ig];
                const bool can_rq = pimpl->devices[g.id].requant_fn != nullptr;
                bool type_ok = true;
                size_t exp_bytes = 0;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    if (g.banks[ip]->type != l.experts[ip]->type &&
                        !(can_rq && impl::is_gpu_requant_pair(g.banks[ip]->type, l.experts[ip]->type))) {
                        type_ok = false; break;
                    }
                    exp_bytes += llama_moe_expert_bytes(l.experts[ip]);
                }
                if (!type_ok || total_bytes + exp_bytes > stage_cap || g.free_slots.empty()) { continue; }
                llama_moe_cache::impl::sg_staged item;
                item.il = c.il;
                item.e  = c.e;
                item.spare_slot = g.free_slots.back();
                g.free_slots.pop_back();
                item.offs.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    item.offs[ip] = total_bytes;
                    total_bytes += llama_moe_expert_bytes(l.experts[ip]);
                }
                pimpl->sg_pend.push_back(std::move(item));
                added_layer[c.il]++;
            }
            // Keep per-layer items contiguous so commit loop calls g.lru.plan() once per layer
            std::sort(pimpl->sg_pend.begin(), pimpl->sg_pend.end(),
                [](const auto & a, const auto & b) { return a.il < b.il; });
            if (!pimpl->sg_pend.empty()) {
                const bool use_sg_pinned = (pimpl->devices.size() == 1 && pimpl->sg_stage_pinned_base != nullptr && total_bytes <= pimpl->sg_stage_pinned_cap);
                if (use_sg_pinned) {
                    pimpl->sg_stage_ptr = pimpl->sg_stage_pinned_base;
                } else {
                    pimpl->sg_stage_buf.resize(total_bytes);
                    pimpl->sg_stage_ptr = pimpl->sg_stage_buf.data();
                }
                stage.reserve(pimpl->sg_pend.size() * 3);
                std::vector<llama_moe_cache::impl::io_job::h2d_copy> h2d;
                h2d.reserve(pimpl->sg_pend.size() * 3);
                for (const auto & item : pimpl->sg_pend) {
                    const auto & l = pimpl->layers[item.il];
                    const auto & g = pimpl->groups[l.ig];
                    auto rq_fn = pimpl->devices[g.id].requant_fn;
                    const int32_t ram_slot = g.ram.active() ? g.ram.lookup(item.il, item.e) : -1;
                    if (ram_slot >= 0) { g.ram.wait_inflight(ram_slot); }
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        const ggml_tensor * w = l.experts[ip];
                        const size_t src_sz = llama_moe_expert_bytes(w);
                        const size_t dst_sz = g.banks[ip]->nb[2];
                        uint8_t * dst_host = pimpl->sg_stage_ptr + item.offs[ip];
                        const uint8_t * src_ptr = (ram_slot >= 0 && g.ram.banks[ip]->type == w->type)
                            ? ((const uint8_t *) g.ram.banks[ip]->data + (size_t) ram_slot * g.ram.banks[ip]->nb[2])
                            : ((const uint8_t *) w->data + (size_t) item.e * w->nb[2]);
                        stage.push_back({ dst_host, { src_ptr, src_sz } });
                        if (item.spare_slot >= 0) {
                            h2d.push_back({ g.banks[ip], dst_host, (size_t) item.spare_slot * dst_sz, src_sz,
                                (int) w->type, w->ne[0] * w->ne[1], rq_fn });
                            for (int sc = 0; sc < LLAMA_MOE_CACHE_SCALE_COUNT; ++sc) {
                                if (g.scale_banks[ip][sc] != nullptr) {
                                    const size_t rsz = (size_t) g.scale_rows[ip][sc] * sizeof(float);
                                    h2d.push_back({ g.scale_banks[ip][sc],
                                        l.scales[ip][sc].data() + (size_t) item.e * g.scale_rows[ip][sc],
                                        (size_t) item.spare_slot * rsz, rsz });
                                }
                            }
                        }
                    }
                }
                pimpl->sg_stage_done = std::make_shared<std::atomic<bool>>(false);
                pimpl->worker_push_stage(std::move(stage), pimpl->sg_stage_done, &pimpl->sg_stage_outstanding, std::move(h2d));
            }
        }
    }
    if (!pimpl->sg_prompt_active) {
        const int32_t prev_dec = pimpl->sg_last_decode_mode;
        pimpl->sg_last_decode_mode = pimpl->sg_refresh_mode;
        return tid_topo_changed || (prev_dec >= 0 && pimpl->sg_refresh_mode != prev_dec);
    }
    return tid_topo_changed || pimpl->sg_refresh_mode != prev;
}

void llama_moe_cache::end_decode_step(int64_t n_tokens) {
    if (!pimpl->draft_mode) {
        if (pimpl->zero_limbo_admit) {
            if (n_tokens > 0 && (n_tokens <= 16 || (n_tokens <= 32 && pimpl->scan_verify_ubatch)) &&
                !g_engram_l1_busy.load(std::memory_order_acquire)) {
                pimpl->flush_tail_cands_for_gap();
            } else {
                pimpl->tail_cands.clear();
            }
        }
        pimpl->saw_decode_step.store(true, std::memory_order_release);
        pimpl->admit_gap_budget.store(pimpl->admit_gap_budget_max, std::memory_order_release);
        pimpl->decode_active.store(false, std::memory_order_release);
        if (pimpl->admit_gap_budget_max > 0 && !g_engram_l1_busy.load(std::memory_order_acquire) &&
            (pimpl->ram_warm_pending.load(std::memory_order_acquire) > 0 ||
             pimpl->ram_admit_pending.load(std::memory_order_acquire) > 0)) {
            pimpl->ram_admit_cv.notify_one();
        }
    }
    if (!pimpl->draft_mode && pimpl->admit_gap_budget_max > 0 &&
        pimpl->ram_admit_pending.load(std::memory_order_acquire) == 0 &&
        !g_engram_l1_busy.load(std::memory_order_acquire) &&
        n_tokens > 0 && (n_tokens <= 16 || (n_tokens <= 32 && pimpl->scan_verify_ubatch))) {
        pimpl->pump_ram_warm_backlog(1);
    }
    if (!pimpl->draft_mode && (pimpl->adap_alloc_enable || pimpl->dyn_sg_enable)) {
        if (n_tokens > 32 || (n_tokens > 16 && !pimpl->scan_verify_ubatch)) {
            pimpl->demote_all_dyn_sg();
        } else if (n_tokens > 0) {
            for (auto & g : pimpl->groups) {
                if ((g.lru.adap_alloc || g.lru.dyn_sg_track) && g.lru.step_adap_alloc()) {
                    pimpl->update_dyn_sg_window(g);
                    if (g.lru.adap_alloc && g.lru.group_layers.size() > 1) {
                        g.lru.rebalance_adap_alloc();
                    } else {
                        g.lru.decay_window_counts();
                    }
                }
            }
        }
    }
    if (pimpl->draft_mode || !pimpl->sg_async_refresh ||
        (pimpl->sg_refresh_mode != 0 && !(pimpl->sg_prompt_active && pimpl->sg_prompt == 2)) ||
        pimpl->sg_stage_done) {
        return;
    }
    if (pimpl->sg_prompt_active) {
        if (!pimpl->sg_prompt || !pimpl->sg_prompt_used_sg || pimpl->sg_prompt_staged) {
            return;
        }
        pimpl->sg_prompt_chunks++;
        pimpl->sg_d2h_mode = 3;
    } else {
        if (n_tokens <= 0 || pimpl->sg_d2h_mode != 0) {
            return;
        }
        const int64_t step = pimpl->sg_decode_step;
        if (pimpl->sg_prompt_staged && (step == 1 || step == pimpl->sg_refresh_first)) {
            return;
        }
        bool fast_sync_now = false;
        if (pimpl->sg_fast_sync && pimpl->sg_refresh_n > 0) {
            if (pimpl->sg_sync_stage == 0) {
                fast_sync_now = true;
                pimpl->sg_sync_stage = (step >= pimpl->sg_refresh_first) ? 2 : 1;
            } else if (pimpl->sg_sync_stage == 1 && pimpl->sg_sync_full && step >= pimpl->sg_refresh_first) {
                fast_sync_now = true;
                pimpl->sg_sync_stage = 2;
            }
        }
        const bool full_ref = pimpl->sg_refresh_n > 0 &&
            step >= pimpl->sg_refresh_first &&
            (step - pimpl->sg_last_full_step) >= pimpl->sg_refresh_n;
        const bool edge_ref = pimpl->sg_refresh_edge_n > 0 &&
            (step - pimpl->sg_last_edge_step) >= pimpl->sg_refresh_edge_n;
        if (fast_sync_now || (pimpl->sg_fast_sync_periodic && full_ref)) {
            pimpl->sg_last_full_step = step;
            pimpl->sg_last_edge_step = step;
            pimpl->sg_d2h_mode = 4;
        } else {
            if (!full_ref && !edge_ref) {
                return;
            }
            pimpl->sg_last_edge_step = step;
            if (full_ref) {
                pimpl->sg_last_full_step = step;
            }
            pimpl->sg_d2h_mode = full_ref ? 2 : 1;
        }
    }
    pimpl->sg_d2h_step = pimpl->sg_decode_step;
    std::vector<bool> dev_rec(pimpl->devices.size(), false);
    for (auto & g : pimpl->groups) {
        if (g.sg_logits_bank != nullptr) {
            auto & dev = pimpl->devices[g.id];
            ggml_backend_tensor_get_async(dev.backend, g.sg_logits_bank,
                g.sg_logits_ptr ? g.sg_logits_ptr : g.sg_logits_host.data(), 0, ggml_nbytes(g.sg_logits_bank));
            dev_rec[g.id] = true;
        }
    }
    for (size_t id = 0; id < pimpl->devices.size(); ++id) {
        if (dev_rec[id]) {
            auto & dev = pimpl->devices[id];
            if (dev.sg_d2h_event == nullptr) {
                dev.sg_d2h_event = ggml_backend_event_new(ggml_backend_get_device(dev.backend));
            }
            if (dev.sg_d2h_event != nullptr) {
                ggml_backend_event_record(dev.sg_d2h_event, dev.backend);
            }
        }
    }
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts, ggml_tensor * pred_next_experts) const {
    if (pimpl->vram_borrowed) {
        return {};
    }
    // looped architectures (e.g. inkling2_loop) number the extra passes as virtual layers past the physical ones; the
    // cache is per physical layer, which the binding of the layer's expert tensor names
    int32_t il = layer.il;
    for (ggml_tensor * w : { layer.down_exps, layer.gate_up_exps, layer.up_exps, layer.gate_exps }) {
        if (w != nullptr) {
            const auto it = pimpl->bindings.find(w);
            if (it != pimpl->bindings.end()) {
                il = it->second.il;
            }
            break;
        }
    }
    const int cur_gf_nodes = g.gf ? ggml_graph_n_nodes(g.gf) : 0;
    if (il >= 0 && il < (int32_t) pimpl->layers.size() && g.res != nullptr) {
        auto & aux_map = pimpl->layers[il].graph_aux_by_slots;
        for (auto it = aux_map.begin(); it != aux_map.end(); ) {
            if (it->second.res == g.res && (it->second.ctx0 != g.ctx0 || cur_gf_nodes <= it->second.n_nodes)) {
                it = aux_map.erase(it);
            } else {
                ++it;
            }
        }
    }
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    const bool full_res_il = pimpl->is_full_resident_layer(il);
    if (full_res_il && selected_experts->ne[1] > pimpl->supergraph_max_tok) {
        const auto & l = pimpl->layers[il];
        const auto & g = pimpl->groups[l.ig];
        for (size_t ip = 0; ip < l.experts.size() && ip < g.banks.size(); ++ip) {
            if (g.banks[ip]->type != l.experts[ip]->type) {
                return {}; // prefill uses native host precision; decode (<= supergraph_max_tok) keeps splits=1/1
            }
        }
    }
    const bool sg_refresh_layer = !pimpl->draft_mode && !full_res_il && pimpl->sg_refresh_mode != 0 && il >= 0 && il < (int32_t) pimpl->layers.size() &&
        pimpl->is_supergraph_layer(il) &&
        (pimpl->sg_refresh_mode == 3 ||
         (pimpl->sg_refresh_mode == 2 && (!sg_refresh_edge_only_enabled() || sg_is_edge_tier_layer(il, (int32_t) pimpl->layers.size()))) ||
         (pimpl->sg_refresh_mode == 1 && sg_is_edge_tier_layer(il, (int32_t) pimpl->layers.size())));
    bool sg_layer_ready = false;
    if (!sg_refresh_layer && il >= 0 && il < (int32_t) pimpl->layers.size() && pimpl->layers[il].ig >= 0 &&
        pimpl->layers[il].slot_map_dev != nullptr && pimpl->layers[il].slot_map != nullptr) {
        const auto & g_il = pimpl->groups[pimpl->layers[il].ig];
        if (full_res_il || g_il.lru.n_filled == g_il.lru.capacity()) {
            sg_layer_ready = true;
        } else if (g_il.lru.n_filled > 0) {
            const int32_t * sm = (const int32_t *) pimpl->layers[il].slot_map->data;
            const int32_t ne = (int32_t) pimpl->layers[il].slot_map->ne[1];
            const int32_t need = std::max<int32_t>(1, (int32_t) selected_experts->ne[0]);
            int32_t n_res = 0;
            for (int32_t e = 0; e < ne; ++e) {
                if (sm[e] >= 0 && sm[e] < g_il.n_slots && ++n_res >= need) {
                    sg_layer_ready = true;
                    break;
                }
            }
        }
    }
    const bool tid_direct = il >= 0 && il < (int32_t) pimpl->layers.size() && pimpl->layers[il].ig >= 0 &&
        pimpl->groups[pimpl->layers[il].ig].tid_preresolved_active &&
        pimpl->layers[il].slot_map_dev != nullptr;
    const bool sg_direct = tid_direct || (sg_layer_ready &&
        selected_experts->ne[1] > 0 &&
        (full_res_il || sg_active_for(selected_experts->ne[1])) &&
        (full_res_il || pimpl->draft_mode || pimpl->is_supergraph_layer(il)));
    ggml_tensor * cpu_map  = (!sg_direct && cpu_part && !sg_refresh_layer) ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = sg_direct ? pimpl->layers[il].slot_map_dev :
        pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // Zero-Sync Pure-VRAM Super-Graph: for protected middle layers on decode / speculative verify (n_tokens <= supergraph_max_tok),
    // read GPU-resident slot_map_dev directly with no host-weight split, no copy() callback, and no CPU split.
    if (sg_direct) {
        ggml_tensor * slots = ggml_get_rows(ctx0, pimpl->layers[il].slot_map_dev, ids);
        if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
            return {};
        }
        ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
        g.cb(slots, "ffn_moe_slots", il);
        ggml_build_forward_expand(g.gf, slots);
        return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), nullptr, nullptr };
    }

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    if (il >= 0 && il < (int32_t) pimpl->layers.size()) {
        auto & l_il = pimpl->layers[il];
        auto & aux_map = l_il.graph_aux_by_slots;
        if (aux_map.size() >= 64 && aux_map.find(slots) == aux_map.end()) {
            auto oldest = std::min_element(aux_map.begin(), aux_map.end(),
                [](const auto & a, const auto & b) { return a.second.seq < b.second.seq; });
            if (oldest != aux_map.end()) { aux_map.erase(oldest); }
        }
        aux_map[slots] = { pred_next_experts, layer.weights, g.res, g.ctx0, cur_gf_nodes, ++l_il.graph_aux_seq };
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    ggml_tensor * renorm     = nullptr;
    ggml_tensor * renorm_cpu = nullptr;
    if (pimpl->layers[il].renorm_dev != nullptr && selected_experts->ne[1] <= 32 &&
            selected_experts->ne[0] <= pimpl->layers[il].renorm_dev->ne[1]) {
        ggml_tensor * rd = pimpl->layers[il].renorm_dev;
        renorm = ggml_view_3d(ctx0, rd, 1, selected_experts->ne[0], selected_experts->ne[1], rd->nb[1], rd->nb[2], 0);
        if (cpu_map != nullptr && pimpl->layers[il].renorm_cpu != nullptr) {
            ggml_tensor * rc = pimpl->layers[il].renorm_cpu;
            renorm_cpu = ggml_view_3d(ctx0, rc, 1, selected_experts->ne[0], selected_experts->ne[1], rc->nb[1], rc->nb[2], 0);
        }
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids, renorm, renorm_cpu };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        if (pimpl->early_expand != nullptr) {
            ggml_build_forward_expand(g.gf, pimpl->early_expand); // i22: same GPU split as the cached experts
            pimpl->early_expand = nullptr;
        }
        ggml_tensor * cpu_experts = build(cur, selected_experts, lookup.cpu_ids, false, user_data);
        if (defer_cpu_layer(lookup.il, selected_experts->ne[1])) {
            // i370.1: Do not expand cpu_experts yet; llama-graph.cpp reduces cpu_experts * weights -> [n_embd, n_tok]
            // on CPU and expands the reduced tensor right after GPU moe_out so Split B runs async during hc_post+Attn+Router.
            pimpl->deferred_cpu_raw = cpu_experts;
        } else {
            experts = ggml_add(g.ctx0, experts, cpu_experts);
            g.cb(experts, "ffn_moe_down_merged", lookup.il);
        }
    }

    return experts;
}

bool llama_moe_cache::defer_cpu_layer(int32_t il, int64_t n_tokens) const {
    const auto & p = *pimpl;
    if (p.defer_cpu_mode <= 0 || p.is_draft_model || p.draft_mode || p.exact_recovery_mode) {
        return false;
    }
    const int32_t max_il = (p.defer_cpu_mode == 5) ? ((int32_t) p.layers.size() - 2) : 36;
    const int32_t min_il = (p.defer_cpu_mode == 5) ? 2 : 3;
    if (n_tokens > 32 || il < min_il || il > max_il || il >= (int32_t) p.layers.size()) {
        return false;
    }
    // i432.5 + i441.5 + i504: mode 3=[10..33], mode 4=[6..35], mode 5=[2..38] (keeps L0,L1,L39 sync; flushes L38 after L39 hc_post)
    if (p.defer_cpu_mode == 3 && (il < 10 || il > 33)) {
        return false;
    }
    if (p.defer_cpu_mode == 4 && (il < 6 || il > 35)) {
        return false;
    }
    if (p.defer_cpu_mode != 5 && il < (int32_t) p.ssd_anchor_mask.size() && p.ssd_anchor_mask[il] != 0) {
        return false;
    }
    if (p.is_full_resident_layer(il) || p.is_supergraph_layer(il)) {
        return false;
    }
    if (p.get_cpu_map(il, n_tokens) == nullptr) {
        return false;
    }
    if (p.defer_cpu_mode == 2 && (il % 2 == 0)) {
        return false;
    }
    return true;
}

ggml_tensor * llama_moe_cache::take_deferred_cpu_raw() const {
    ggml_tensor * t = pimpl->deferred_cpu_raw;
    pimpl->deferred_cpu_raw = nullptr;
    return t;
}

void llama_moe_cache::set_deferred_cpu_info(ggml_tensor * raw, ggml_tensor * weights) const {
    pimpl->deferred_cpu_info_raw = raw;
    pimpl->deferred_cpu_info_w   = weights;
}

bool llama_moe_cache::take_deferred_cpu_info(ggml_tensor * & raw, ggml_tensor * & weights) const {
    if (pimpl->deferred_cpu_info_raw == nullptr) {
        return false;
    }
    raw     = pimpl->deferred_cpu_info_raw;
    weights = pimpl->deferred_cpu_info_w;
    pimpl->deferred_cpu_info_raw = nullptr;
    pimpl->deferred_cpu_info_w   = nullptr;
    return true;
}

bool llama_moe_cache::shexp_early(int64_t n_tokens, int32_t il) const {
    auto & p = *pimpl;
    if (il >= 0) {
        if (p.shexp_env == 0 || il >= (int32_t) p.layers.size() || p.layers[il].ig < 0) {
            return false;
        }
        // Preserve FUSED_MUL_MAT_ID_6 + moe_reuse on all Super-Graph layers (even during SG_REFRESH) and draft/full-resident modes.
        if (p.draft_mode || p.is_full_resident_layer(il) || p.is_supergraph_layer(il)) {
            return false;
        }
        if (p.get_cpu_map(il, n_tokens) == nullptr) {
            return false;
        }
        if (p.shexp_env < 0) {
            return !p.has_exact_layers || (il < (int32_t) p.exact_mask.size() && p.exact_mask[il] != 0);
        }
        return true;
    }
    if (p.ab_block > 0 && (p.ab_what & 256)) {
        if (n_tokens != 1) {
            return false;
        }
        // the arm on_new_ubatch will give this token: gen_run is still the previous count here
        const bool arm = p.ab_arm_of((size_t) (p.gen_run/p.ab_block)) != (bool) ((p.req_n + p.ab_flip) & 1);
        p.shexp_pred = arm ? 1 : 0;
        p.shexp_graphs[arm ? 1 : 0]++;
        return arm;
    }
    return p.shexp_env > 0;
}

void llama_moe_cache::set_early(ggml_tensor * t) const {
    pimpl->early_expand = t;
}

void llama_moe_cache::begin_ubatch() {
    if (pimpl->pop_any_active()) {
        pimpl->reap_populate_ram_async();
    }
    pimpl->prefill_ubatch_counted = false;
    pimpl->ubatch_signalled = true;
    pimpl->ubatch_started   = true;
}

ggml_tensor * llama_moe_cache::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

bool llama_moe_cache::prepare_cpu(const ggml_tensor * cpu_map) {
    return pimpl->prepare_cpu(cpu_map);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last, int64_t dst_e_off) {
    return pimpl->copy_experts(backend, w, dst, e, last, dst_e_off);
}

int32_t llama_moe_cache::prune_prefill_ssd_experts(ggml_backend_t backend, const ggml_tensor * w, const ggml_tensor * ids,
                                                   std::vector<int32_t> & ids_data, std::vector<bool> & used, bool rewrite_gpu_ids) {
    return pimpl->prune_prefill_ssd_experts(backend, w, ids, ids_data, used, rewrite_gpu_ids);
}

bool llama_moe_cache::upload_experts(const ggml_tensor * w, ggml_tensor * dst, size_t offset, size_t size) {
    return upload_experts_at(w, dst, offset, offset, size);
}

bool llama_moe_cache::upload_experts_at(const ggml_tensor * w, ggml_tensor * dst, size_t src_offset, size_t dst_offset, size_t size) {
    if (!pimpl->reader) {
        return false;
    }
    pimpl->uploads.push_back({ dst, dst_offset, (const uint8_t *) w->data + src_offset, size });
    return true;
}

void llama_moe_cache::flush_uploads(ggml_backend_t backend) {
    if (!pimpl->uploads.empty()) {
        pimpl->ab_wave.wait();
        const int slot = pimpl->ab_wave.prod;
        if (!pimpl->ab_wave.entries[slot].empty()) {
            std::vector<moe_cache_reader::range> misses;
            misses.reserve(pimpl->uploads.size());
            bool any_hit = false;
            for (const auto & r : pimpl->uploads) {
                bool hit = false;
                if (r.requant_fn == nullptr) {
                    for (const auto & e : pimpl->ab_wave.entries[slot]) {
                        if (e.ok && r.src >= e.src && (size_t) (r.src - e.src) + r.size <= e.size) {
                            const size_t rel = (size_t) (r.src - e.src);
                            ggml_backend_tensor_set_async(backend, r.dst,
                                pimpl->ab_wave.buf[slot].data() + e.buf_off + rel, r.offs, r.size);
                            pimpl->ab_wave.hit_bytes += r.size;
                            hit = true;
                            any_hit = true;
                            break;
                        }
                    }
                }
                if (!hit) {
                    misses.push_back(r);
                }
            }
            if (any_hit) {
                // i552: Defer sync to next reuse of this ping-pong slot so H2D overlaps with GPU compute!
                pimpl->ab_wave.dma_pending[slot] = true;
                pimpl->ab_wave.dma_backend[slot] = backend;
                pimpl->ab_wave.hit_chunks++;
            }
            pimpl->ab_wave.entries[slot].clear();
            if (!misses.empty()) {
                pimpl->reader->upload(backend, misses);
            }
        } else {
            pimpl->reader->upload(backend, pimpl->uploads);
        }
        pimpl->uploads.clear();
    }
}

void llama_moe_cache::prefetch_prefill_chunk(const ggml_tensor * w, int64_t c0, int64_t c1, const std::vector<bool> & used) {
    static const int ab_mib = []() {
        const char * en = getenv("LLAMA_MOE_PREFILL_AB_WAVES");
        if (en != nullptr && atoi(en) == 0) { return 0; }
        const char * mv = getenv("LLAMA_MOE_PREFILL_AB_MIB");
        if (mv != nullptr && *mv != '\0') { return std::max(0, atoi(mv)); }
        const char * lp = getenv("LLAMA_LAYERED_PREFILL");
        return (lp != nullptr && atoi(lp) != 0) ? 256 : 128;
    }();
    if (ab_mib <= 0 || !pimpl->reader || !pimpl->reader->ok || w == nullptr || c0 >= c1) {
        return;
    }
    const auto it = pimpl->bindings.find(w);
    if (it == pimpl->bindings.end()) {
        return;
    }
    const auto & b = it->second;
    const auto & g = pimpl->groups[pimpl->layers[b.il].ig];
    const int32_t * slots = g.lru.slot_map[b.il];
    const int32_t valid_cap = (pimpl->vram_borrowed && g.gud_bank != nullptr && g.borrowed_from_slot >= 0)
        ? g.borrowed_from_slot
        : (pimpl->vram_borrowed ? 0 : g.n_slots);
    const size_t expert_size = w->nb[2];
    const size_t cap_bytes   = (size_t) ab_mib * 1024ULL * 1024ULL;

    pimpl->ab_wave.wait();
    const int next_slot = 1 - pimpl->ab_wave.prod;
    pimpl->ab_wave.drain_dma(next_slot);
    pimpl->ab_wave.prod = next_slot;
    auto & w_entries = pimpl->ab_wave.entries[next_slot];
    auto & w_buf     = pimpl->ab_wave.buf[next_slot];
    w_entries.clear();

    size_t used_bytes = 0;
    const int64_t n_expert = w->ne[2];
    for (int64_t first = c0; first < c1; ) {
        const bool cold = (first < (int64_t) used.size() && used[first]) &&
                          !(slots != nullptr && slots[first] < valid_cap) &&
                          !(g.ram.active() && g.ram.lookup(b.il, first) >= 0);
        if (!cold) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < c1) {
            const int64_t nxt = last + 1;
            const bool nxt_cold = (nxt < (int64_t) used.size() && used[nxt]) &&
                                  !(slots != nullptr && slots[nxt] < valid_cap) &&
                                  !(g.ram.active() && g.ram.lookup(b.il, nxt) >= 0);
            if (!nxt_cold) { break; }
            last = nxt;
        }
        const size_t padding = (last < n_expert - 1) ? std::min<size_t>(expert_size, 512) : 0;
        const size_t sz      = (size_t) (last + 1 - first) * expert_size + padding;
        if (used_bytes + sz > cap_bytes) {
            // Fit as many whole experts from this run as possible
            const size_t rem = cap_bytes - used_bytes;
            if (rem >= expert_size) {
                const int64_t fit = (int64_t) (rem / expert_size);
                const size_t fit_sz = (size_t) fit * expert_size;
                w_entries.push_back({ (const uint8_t *) w->data + (size_t) first * expert_size, fit_sz, used_bytes, false });
                used_bytes += fit_sz;
            }
            break;
        }
        w_entries.push_back({ (const uint8_t *) w->data + (size_t) first * expert_size, sz, used_bytes, false });
        used_bytes += sz;
        first = last + 1;
    }

    if (w_entries.empty()) {
        return;
    }
    if (w_buf.size() < used_bytes) {
        w_buf.resize(std::min(cap_bytes, std::max(used_bytes, (size_t) 32ULL << 20)));
    }
    pimpl->ab_wave.start_if_needed(pimpl->reader.get());
    {
        std::lock_guard<std::mutex> lk(pimpl->ab_wave.mu);
        pimpl->ab_wave.busy = true;
        ++pimpl->ab_wave.gen;
    }
    pimpl->ab_wave.cv_work.notify_one();
}

llama_vram_slice llama_moe_cache::borrow_for_prefill(ggml_backend_t backend, size_t need_bytes) {
    return pimpl->borrow_for_prefill(backend, need_bytes);
}

void llama_moe_cache::restore_after_prefill(ggml_backend_t backend) {
    pimpl->restore_after_prefill(backend);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
        if (d.meta_buf) {
            res[ggml_backend_buffer_get_type(d.meta_buf.get())] += d.meta_buf_size;
        }
        if (d.ram_ring.buf) {
            res[ggml_backend_buffer_get_type(d.ram_ring.buf.get())] += ggml_backend_buffer_get_size(d.ram_ring.buf.get());
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    if (pimpl->reader) {
        for (const auto & [backend, st] : pimpl->reader->stages) {
            res[ggml_backend_buffer_get_type(st.buf.get())] += ggml_backend_buffer_get_size(st.buf.get());
        }
    }
    return res;
}

extern "C" void llama_engram_set_l1_busy(bool busy) {
    llama_moe_engram_set_l1_busy(busy);
}
