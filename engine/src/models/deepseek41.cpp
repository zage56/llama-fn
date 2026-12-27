#include "models.h"
#include "llama-impl.h"

#include "llama-kv-cache-dsv4.h"
#include "llama-moe-cache.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

// ref: deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/model.py, engram.py
// LLAMA_DSV41_SPARSE=0 disables the sparse attention path (see build_attention41)

static constexpr int64_t DSV41_ENGRAM_DEAD = -1;

extern "C" void llama_engram_set_l1_busy(bool busy) __attribute__((weak));

static inline void dsv41_notify_l1_busy(bool busy) {
    if (llama_engram_set_l1_busy != nullptr) {
        llama_engram_set_l1_busy(busy);
    }
}

static bool dsv41_env_on(const char * name) {
    const char * v = getenv(name);
    return !v || atoi(v) != 0;
}

// Asynchronous 4 KiB-aligned O_DIRECT Engram reader with PR #30817 MXFP8 (264 B/row) decode.
// Starts reading at t = 0.0 ms inside set_input() and overlaps NVMe I/O under Layer 0.
struct dsv41_engram_reader {
    struct read_task {
        size_t aligned_off;
        size_t aligned_len;
        size_t miss_beg;
        size_t miss_end;
    };

    std::string path;
    size_t      tensor_offs  = 0;
    int64_t     head_dim     = 0;
    int64_t     n_rows_total = 0;
    size_t      n_modules    = 0;
    size_t      n_heads      = 0;
    size_t          row_bytes    = 0;
    ggml_type       row_type     = GGML_TYPE_F8_E4M3;
    ggml_to_float_t to_float_fn  = nullptr;
    size_t          file_size    = 0;
    bool            is_mxfp8     = false;
    bool        use_direct   = false;
    int         fd_direct    = -1;
    int         fd_buf       = -1;

    float e8m0_lut[256]{};
    float f8_e4m3_lut[256]{};

    // i273 + Batch #7: Lossless 2-way set-associative cache with raw FP8/MXFP8 storage (default ON: ~2.82x L1 rows
    // inside the exact same 256 MiB budget via fastrange64 + dedicated L1/L14 split so L14+ never evicts L1!).
    struct row_cache {
        size_t                sets        = 0;
        size_t                entry_bytes = 0;
        bool                  store_raw   = true;
        std::vector<uint64_t> tags; // [sets * 2]
        std::vector<uint8_t>  lru;  // [sets] victim way (0 or 1)
        std::vector<uint8_t>  vals; // [sets * 2 * entry_bytes]

        void init(size_t budget_bytes, size_t ebytes, bool raw_mode) {
            store_raw   = raw_mode;
            entry_bytes = ebytes;
            sets        = 0;
            tags.clear();
            lru.clear();
            vals.clear();
            if (budget_bytes == 0 || entry_bytes == 0) { return; }
            const size_t set_bytes = 2 * (entry_bytes + sizeof(uint64_t)) + 1;
            const size_t n_sets    = budget_bytes / set_bytes;
            if (n_sets < 64) { return; }
            sets = n_sets;
            tags.assign(sets * 2, UINT64_MAX);
            lru.assign(sets, 0);
            vals.resize(sets * 2 * entry_bytes, 0);
        }

        inline size_t mem_bytes() const {
            return tags.size() * sizeof(uint64_t) + lru.size() + vals.size();
        }

        inline size_t set_of(uint64_t row_id) const {
            const uint64_t h = row_id * 0x9E3779B97F4A7C15ULL;
#if defined(__SIZEOF_INT128__)
            return (size_t) (((unsigned __int128) h * (unsigned __int128) sets) >> 64);
#else
            return (size_t) (h % (uint64_t) sets);
#endif
        }

        inline int lookup_way(uint64_t row_id, size_t & set_out) const {
            if (sets == 0) { return -1; }
            const size_t s = set_of(row_id);
            set_out = s;
            if (tags[s * 2 + 0] == row_id) { return 0; }
            if (tags[s * 2 + 1] == row_id) { return 1; }
            return -1;
        }

        inline void insert(uint64_t row_id, const uint8_t * src) {
            if (sets == 0) { return; }
            const size_t s = set_of(row_id);
            size_t w;
            if (tags[s * 2 + 0] == row_id) {
                w = 0;
            } else if (tags[s * 2 + 1] == row_id) {
                w = 1;
            } else {
                w = lru[s];
                tags[s * 2 + w] = row_id;
            }
            std::memcpy(vals.data() + (s * 2 + w) * entry_bytes, src, entry_bytes);
            lru[s] = (uint8_t) (w ^ 1u);
        }
    };

    bool      cache_raw_mode = [] { const char * v = getenv("LLAMA_ENGRAM_RAW_CACHE"); return v == nullptr || *v == '\0' || atoi(v) != 0; }();
    int       l1_split_pct   = [] { const char * v = getenv("LLAMA_ENGRAM_L1_SPLIT_PCT"); return (v && *v) ? std::clamp(atoi(v), 10, 95) : 75; }();
    row_cache l1_cache;
    row_cache l14_cache;

    // Current batch state
    std::vector<std::vector<int32_t>> cur_ids;
    std::vector<int32_t>              unique_misses;
    std::vector<int32_t>              l1_misses; // i386 (D15): L1-exclusive cache admission set
    std::vector<float>                miss_decoded;
    std::vector<uint8_t>              miss_raw;
    std::vector<read_task>            tasks;
    // SlackTier (arXiv:2611.13413): Split L1 (0.3 ms deadline) vs L14 (42-157 ms L1..L13 slack) waves (100% lossless)
    bool                              slacktier_split = [] { const char * v = getenv("LLAMA_DSV41_ENGRAM_SLACKTIER"); return v == nullptr || *v == '\0' || atoi(v) != 0; }();
    std::vector<int32_t>              l1_unique_misses;
    std::vector<int32_t>              l14_unique_misses;
    std::vector<float>                l1_miss_decoded;
    std::vector<float>                l14_miss_decoded;
    std::vector<uint8_t>              l1_miss_raw;
    std::vector<uint8_t>              l14_miss_raw;
    std::vector<read_task>            l1_tasks;
    std::vector<read_task>            l14_tasks;
    size_t                            cur_wave        = 0;
    bool                              wave_pending    = false;
    bool                              l1_cache_only = [] { const char * v = getenv("LLAMA_DSV41_ENGRAM_L1_ONLY"); return v != nullptr && atoi(v) != 0; }(); // i386 (D15): opt-in (default OFF)
    bool                              cache_updated = false;

    // Persistent worker pool with 4 KiB-aligned staging buffers
    std::vector<std::thread> workers;
    std::vector<uint8_t *>   worker_bufs;
    std::vector<size_t>      worker_buf_caps;
    std::mutex               mu;
    std::condition_variable  cv_work;
    std::condition_variable  cv_done;
    std::atomic<size_t>      next_task{0};
    size_t                   pending_workers = 0;
    uint64_t                 generation      = 0;
    bool                     in_flight       = false;
    bool                     stop            = false;
    std::exception_ptr       worker_err;

    // i465 + Batch #7 (reap-thor): Separate true worker NVMe completion latency from wait_done wall (which includes L0!)
    int64_t                  batch_t0_us        = 0;
    int64_t                  batch_nvme_done_us = 0;
    bool                     batch_timed        = false;
    bool                     l1_busy_held       = false;
    bool                     p95_warned         = false;
    bool                     l1_p95_warned      = false;
    std::vector<int64_t>     lat_us_samples;
    std::vector<int64_t>     l1_lat_us_samples;
    std::vector<int64_t>     l14_lat_us_samples;
    std::vector<int64_t>     nvme_lat_us_samples;
    std::vector<int64_t>     l1_nvme_lat_us_samples;
    std::vector<int64_t>     l14_nvme_lat_us_samples;

    static float decode_e8m0(uint8_t x) {
        uint32_t bits = (x == 0) ? 0x00400000u : ((uint32_t) x << 23);
        float res;
        std::memcpy(&res, &bits, sizeof(res));
        return res;
    }

    static float decode_f8_e4m3(uint8_t x) {
        const uint8_t ax = x & 0x7Fu;
        if (ax == 0x7Fu) {
            return NAN;
        }
        const uint32_t exp = (ax >> 3) & 0xFu;
        const uint32_t man = ax & 0x7u;
        float val = 0.0f;
        if (exp == 0) {
            val = (float) man * (1.0f / 512.0f);
        } else {
            const uint32_t bits = ((exp + 120u) << 23) | (man << 20);
            std::memcpy(&val, &bits, sizeof(val));
        }
        uint32_t u = 0;
        std::memcpy(&u, &val, sizeof(u));
        u |= ((uint32_t) (x & 0x80u) << 24);
        std::memcpy(&val, &u, sizeof(val));
        return val;
    }

    dsv41_engram_reader(const std::string & p, size_t offs, int64_t hdim, int64_t nrows,
                        uint32_t nmod, uint32_t nheads, bool mxfp8,
                        ggml_type rtype = GGML_TYPE_F8_E4M3, size_t fsize = 0)
        : path(p), tensor_offs(offs), head_dim(hdim), n_rows_total(nrows),
          n_modules(nmod), n_heads(nheads),
          row_bytes(mxfp8 ? (size_t) (hdim / 32) * 33 : (rtype == GGML_TYPE_F8_E4M3 ? (size_t) hdim : ggml_row_size(rtype, hdim))),
          row_type(rtype),
          to_float_fn((!mxfp8 && rtype != GGML_TYPE_F8_E4M3) ? ggml_get_type_traits(rtype)->to_float : nullptr),
          file_size(fsize),
          is_mxfp8(mxfp8) {
        for (int i = 0; i < 256; ++i) {
            e8m0_lut[i]    = decode_e8m0((uint8_t) i);
            f8_e4m3_lut[i] = decode_f8_e4m3((uint8_t) i);
        }

        const char * env_mib = getenv("LLAMA_ENGRAM_CACHE_MIB");
        const size_t cache_mib = (env_mib && *env_mib) ? (size_t) std::max(0, atoi(env_mib)) : 256u;
        if (cache_mib > 0 && head_dim > 0) {
            const size_t total_b   = cache_mib * 1024ULL * 1024ULL;
            const size_t fp32_b    = (size_t) head_dim * sizeof(float);
            const bool   use_raw   = cache_raw_mode && (row_bytes > 0 && row_bytes < fp32_b);
            const size_t ebytes    = use_raw ? row_bytes : fp32_b;
            const bool   do_split  = slacktier_split && n_modules > 1 && !l1_cache_only;
            const size_t l1_budget = do_split ? (total_b * (size_t) l1_split_pct) / 100ULL : total_b;
            const size_t l14_budget = do_split ? (total_b - l1_budget) : 0ULL;
            l1_cache.init(l1_budget, ebytes, use_raw);
            l14_cache.init(l14_budget, ebytes, use_raw);
        }

#ifdef __linux__
        fd_buf = open(path.c_str(), O_RDONLY);
        if (fd_buf < 0) {
            throw std::runtime_error(format("dsv41_engram_reader: failed to open %s: %s", path.c_str(), strerror(errno)));
        }
        // i449 (P0 11_handoff): 1214/1017 Engram collision guard — fast 3x64 KiB head/mid/tail FNV-1a-64 fingerprint
        {
            uint64_t fp = 14695981039346656037ULL;
            auto mix_slice = [&](size_t off, size_t len) {
                if (len == 0) { return; }
                std::vector<uint8_t> tmp(len);
                const ssize_t rd = pread(fd_buf, tmp.data(), len, (off_t) off);
                if (rd > 0) {
                    for (ssize_t i = 0; i < rd; ++i) {
                        fp ^= (uint64_t) tmp[i];
                        fp *= 1099511628211ULL;
                    }
                }
            };
            const size_t total_b = (size_t) n_rows_total * row_bytes;
            const size_t slice_b = std::min<size_t>(65536, total_b);
            mix_slice(tensor_offs, slice_b);
            if (total_b > slice_b * 2) {
                mix_slice(tensor_offs + total_b / 2, slice_b);
            }
            if (total_b > slice_b) {
                mix_slice(tensor_offs + total_b - slice_b, slice_b);
            }
            char fp_hex[17];
            snprintf(fp_hex, sizeof(fp_hex), "%016" PRIx64, fp);
            LLAMA_LOG_INFO("%s: Engram fingerprint=%s (%s, %zu bytes)\n", __func__, fp_hex, path.c_str(), total_b);
            if (const char * want = getenv("LLAMA_DSV41_ENGRAM_HASH"); want != nullptr && *want != '\0') {
                if (strcasecmp(want, fp_hex) != 0) {
                    close(fd_buf);
                    throw std::runtime_error(format("dsv41_engram_reader: Engram fingerprint mismatch (got %s, expected %s) — possible 1214/1017 file collision!", fp_hex, want));
                }
            }
        }
        fd_direct = open(path.c_str(), O_RDONLY | O_DIRECT);
        use_direct = (fd_direct >= 0);
#endif

        const int n_workers = 8;
        worker_bufs.resize(n_workers, nullptr);
        worker_buf_caps.assign(n_workers, 64 * 1024);
        for (int w = 0; w < n_workers; ++w) {
            void * aligned = nullptr;
#ifdef __linux__
            if (posix_memalign(&aligned, 4096, worker_buf_caps[w]) != 0) {
                throw std::bad_alloc();
            }
#else
            aligned = std::malloc(worker_buf_caps[w]);
            if (!aligned) {
                throw std::bad_alloc();
            }
#endif
            worker_bufs[w] = static_cast<uint8_t *>(aligned);
        }
        workers.reserve(n_workers);
        for (int w = 0; w < n_workers; ++w) {
            workers.emplace_back([this, w]() { worker_loop(w); });
        }

        LLAMA_LOG_INFO("%s: Engram %s reader (%s, %zu B/row, %" PRId64 " rows, %zu MiB %s cache: L1=%zu rows, L14+=%zu rows)\n",
                __func__, use_direct ? "O_DIRECT" : "pread",
                is_mxfp8 ? "MXFP8 Type 43" : ggml_type_name(row_type),
                row_bytes, n_rows_total, (l1_cache.mem_bytes() + l14_cache.mem_bytes()) >> 20,
                l1_cache.store_raw ? "raw" : "f32",
                l1_cache.sets * 2, l14_cache.sets * 2);
    }

    ~dsv41_engram_reader() {
        try {
            wait_done();
        } catch (...) {
        }
        auto log_lat = [&](const char * label, const std::vector<int64_t> & samples) {
            if (samples.empty()) { return; }
            std::vector<int64_t> s = samples;
            std::sort(s.begin(), s.end());
            const size_t n = s.size();
            const double p50 = (double) s[n / 2] / 1000.0;
            const double p95 = (double) s[(size_t) ((n - 1) * 95 / 100)] / 1000.0;
            const double mx  = (double) s.back() / 1000.0;
            LLAMA_LOG_INFO("%s: Engram %s NVMe latency (reap-thor): n=%zu p50=%.2f ms p95=%.2f ms max=%.2f ms\n",
                    __func__, label, n, p50, p95, mx);
        };
        log_lat("merged-wall", lat_us_samples);
        log_lat("L1-wall",     l1_lat_us_samples);
        log_lat("L14+-wall",   l14_lat_us_samples);
        log_lat("merged-nvme", nvme_lat_us_samples);
        log_lat("L1-nvme",     l1_nvme_lat_us_samples);
        log_lat("L14+-nvme",   l14_nvme_lat_us_samples);
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++generation;
        }
        cv_work.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) { t.join(); }
        }
        for (uint8_t * p : worker_bufs) {
            std::free(p);
        }
#ifdef __linux__
        if (fd_direct >= 0) { close(fd_direct); }
        if (fd_buf    >= 0) { close(fd_buf); }
#endif
    }

    inline row_cache & select_cache(bool is_l1) {
        return (is_l1 || l14_cache.sets == 0) ? l1_cache : l14_cache;
    }

    inline bool cache_contains(bool is_l1, uint64_t row_id) const {
        const row_cache & rc = (is_l1 || l14_cache.sets == 0) ? l1_cache : l14_cache;
        size_t s = 0;
        return rc.lookup_way(row_id, s) >= 0;
    }

    inline void cache_read_to_f32(bool is_l1, uint64_t row_id, float * out) {
        row_cache & rc = select_cache(is_l1);
        size_t s = 0;
        const int w = rc.lookup_way(row_id, s);
        GGML_ASSERT(w >= 0);
        rc.lru[s] = (uint8_t) (w ^ 1u);
        const uint8_t * ptr = rc.vals.data() + (s * 2 + (size_t) w) * rc.entry_bytes;
        if (rc.store_raw) {
            decode_row(ptr, out);
        } else {
            std::memcpy(out, ptr, (size_t) head_dim * sizeof(float));
        }
    }

    inline void cache_insert_miss(bool is_l1, uint64_t row_id, const uint8_t * raw_ptr, const float * f32_ptr) {
        row_cache & rc = select_cache(is_l1);
        if (rc.sets == 0) { return; }
        rc.insert(row_id, rc.store_raw ? raw_ptr : (const uint8_t *) f32_ptr);
    }

    void decode_row(const uint8_t * src, float * dst) const {
        if (is_mxfp8) {
            const int64_t n_blk = head_dim / 32;
            for (int64_t b = 0; b < n_blk; ++b) {
                const uint8_t * blk = src + (size_t) b * 33;
                if (blk[0] == 0xFFu) {
                    static std::atomic<bool> logged_nan_scale{false};
                    if (!logged_nan_scale.exchange(true, std::memory_order_relaxed)) {
                        LLAMA_LOG_ERROR("dsv41_engram_reader: E8M0 NaN scale byte (0xFF) detected in MXFP8 Engram row!\n");
                    }
                }
                const float d = e8m0_lut[blk[0]];
                const uint8_t * qs = blk + 1;
                float * out = dst + (size_t) b * 32;
                for (int j = 0; j < 32; ++j) {
                    out[j] = d * f8_e4m3_lut[qs[j]];
                }
            }
        } else if (to_float_fn != nullptr) {
            to_float_fn(src, dst, head_dim);
        } else {
            for (int64_t j = 0; j < head_dim; ++j) {
                dst[j] = f8_e4m3_lut[src[j]];
            }
        }
    }

    void read_range(int w, size_t off, size_t len) {
#ifdef __linux__
        uint8_t * buf = worker_bufs[w];
        if (len > worker_buf_caps[w]) {
            void * bigger = nullptr;
            const size_t new_cap = (len + 4095ULL) & ~4095ULL;
            if (posix_memalign(&bigger, 4096, new_cap) != 0) {
                throw std::runtime_error(format("dsv41_engram_reader: posix_memalign(%zu) failed", new_cap));
            }
            std::free(buf);
            worker_bufs[w] = static_cast<uint8_t *>(bigger);
            worker_buf_caps[w] = new_cap;
            buf = worker_bufs[w];
        }
        int fd = use_direct ? fd_direct : fd_buf;
        size_t done = 0;
        while (done < len) {
            const ssize_t n = pread(fd, buf + done, len - done, (off_t) (off + done));
            if (n < 0) {
                if (errno == EINTR) { continue; }
                if (fd == fd_direct && errno == EINVAL) {
                    fd = fd_buf;
                    continue;
                }
                throw std::runtime_error(format("dsv41_engram_reader: pread failed at %zu: %s", off + done, strerror(errno)));
            }
            if (n == 0) {
                // Zero-pad past EOF if aligned tail crossed file end
                std::memset(buf + done, 0, len - done);
                break;
            }
            done += (size_t) n;
            if (file_size > 0 && off + done >= file_size && done < len) {
                std::memset(buf + done, 0, len - done);
                break;
            }
        }
#else
        GGML_UNUSED(w);
        GGML_UNUSED(off);
        GGML_UNUSED(len);
#endif
    }

    void worker_loop(int w) {
        uint64_t seen_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stop || generation != seen_gen; });
                if (stop) { return; }
                seen_gen = generation;
            }
            try {
                const bool split_active = slacktier_split && cur_ids.size() > 1;
                const auto & w_tasks  = split_active ? (cur_wave == 0 ? l1_tasks : l14_tasks) : tasks;
                const auto & w_misses = split_active ? (cur_wave == 0 ? l1_unique_misses : l14_unique_misses) : unique_misses;
                float *      w_dst    = split_active ? (cur_wave == 0 ? l1_miss_decoded.data() : l14_miss_decoded.data()) : miss_decoded.data();
                uint8_t *    w_raw    = split_active ? (cur_wave == 0 ? l1_miss_raw.data() : l14_miss_raw.data()) : miss_raw.data();
                for (;;) {
                    const size_t t_idx = next_task.fetch_add(1, std::memory_order_relaxed);
                    if (t_idx >= w_tasks.size()) { break; }
                    const read_task & t = w_tasks[t_idx];
                    read_range(w, t.aligned_off, t.aligned_len);
                    const uint8_t * buf = worker_bufs[w];
                    for (size_t m = t.miss_beg; m < t.miss_end; ++m) {
                        const size_t r_off = tensor_offs + (size_t) w_misses[m] * row_bytes;
                        const uint8_t * src_row = buf + (r_off - t.aligned_off);
                        if (w_raw != nullptr) {
                            std::memcpy(w_raw + m * row_bytes, src_row, row_bytes);
                        }
                        decode_row(src_row, w_dst + m * (size_t) head_dim);
                    }
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                if (!worker_err) {
                    worker_err = std::current_exception();
                }
            }
            bool clear_l1_busy = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--pending_workers == 0) {
                    batch_nvme_done_us = ggml_time_us();
                    in_flight = false;
                    clear_l1_busy = l1_busy_held;
                    l1_busy_held = false;
                    cv_done.notify_all();
                }
            }
            if (clear_l1_busy) {
                dsv41_notify_l1_busy(false);
            }
        }
    }

    void wait_done() {
        bool clear_l1_busy = false;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return !in_flight; });
            clear_l1_busy = l1_busy_held;
            l1_busy_held = false;
            if (batch_timed) {
                const int64_t now_us  = ggml_time_us();
                const int64_t dt_wall = now_us - batch_t0_us;
                const int64_t dt_nvme = (batch_nvme_done_us >= batch_t0_us) ? (batch_nvme_done_us - batch_t0_us) : dt_wall;
                batch_timed = false;
                const bool split_active = slacktier_split && cur_ids.size() > 1;
                auto & wall_s = split_active ? (cur_wave == 0 ? l1_lat_us_samples : l14_lat_us_samples) : lat_us_samples;
                auto & nvme_s = split_active ? (cur_wave == 0 ? l1_nvme_lat_us_samples : l14_nvme_lat_us_samples) : nvme_lat_us_samples;
                if (wall_s.size() < 4096) {
                    wall_s.push_back(dt_wall);
                    nvme_s.push_back(dt_nvme);
                } else {
                    wall_s[generation & 4095u] = dt_wall;
                    nvme_s[generation & 4095u] = dt_nvme;
                }
                bool & warned = (split_active && cur_wave == 0) ? l1_p95_warned : p95_warned;
                const bool do_warn = !split_active || cur_wave == 0;
                if (do_warn && !warned && nvme_s.size() >= 32 && (nvme_s.size() & 31u) == 0) {
                    std::vector<int64_t> sn = nvme_s;
                    std::vector<int64_t> sw = wall_s;
                    std::sort(sn.begin(), sn.end());
                    std::sort(sw.begin(), sw.end());
                    const double p95_nvme_ms = (double) sn[(size_t) ((sn.size() - 1) * 95 / 100)] / 1000.0;
                    const double p95_wall_ms = (double) sw[(size_t) ((sw.size() - 1) * 95 / 100)] / 1000.0;
                    if (p95_nvme_ms > 4.6) {
                        warned = true;
                        LLAMA_LOG_WARN("%s: Engram %s NVMe worker p95=%.2f ms (wall p95=%.2f ms incl L0) exceeds 4.6 ms reap-thor cliff\n",
                                __func__, split_active ? "L1" : "merged", p95_nvme_ms, p95_wall_ms);
                    }
                }
            }
            if (worker_err) {
                std::exception_ptr e = worker_err;
                worker_err = nullptr;
                lk.unlock();
                if (clear_l1_busy) { dsv41_notify_l1_busy(false); }
                std::rethrow_exception(e);
            }
        }
        if (clear_l1_busy) {
            dsv41_notify_l1_busy(false);
        }
    }

    void build_tasks_for_misses(const std::vector<int32_t> & misses, std::vector<read_task> & out) const {
        out.clear();
        constexpr size_t max_chunk = 64 * 1024;
        size_t i = 0;
        while (i < misses.size()) {
            const size_t r0 = tensor_offs + (size_t) misses[i] * row_bytes;
            const size_t a0 = r0 & ~4095ULL;
            size_t       a1 = (r0 + row_bytes + 4095ULL) & ~4095ULL;
            size_t       j  = i + 1;
            while (j < misses.size()) {
                const size_t rn0 = tensor_offs + (size_t) misses[j] * row_bytes;
                const size_t na1 = (rn0 + row_bytes + 4095ULL) & ~4095ULL;
                if (na1 - a0 <= max_chunk && rn0 <= a1 + 4096ULL) {
                    a1 = std::max(a1, na1);
                    ++j;
                } else {
                    break;
                }
            }
            out.push_back({ a0, a1 - a0, i, j });
            i = j;
        }
    }

    void launch_wave(size_t wave) {
        const bool hold_busy = (wave == 0);
        if (hold_busy) {
            dsv41_notify_l1_busy(true);
        }
        next_task.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_wave = wave;
            pending_workers = workers.size();
            in_flight = true;
            l1_busy_held = hold_busy;
            batch_t0_us = ggml_time_us();
            batch_nvme_done_us = 0;
            batch_timed = true;
            ++generation;
        }
        cv_work.notify_all();
    }

    void begin_read(std::vector<std::vector<int32_t>> && ids) {
        wait_done();
        cur_ids = std::move(ids);
        unique_misses.clear();
        l1_misses.clear();
        l1_unique_misses.clear();
        l14_unique_misses.clear();
        tasks.clear();
        l1_tasks.clear();
        l14_tasks.clear();
        cur_wave = 0;
        wave_pending = false;
        cache_updated = false;

        if (slacktier_split && cur_ids.size() > 1) {
            for (size_t mod_i = 0; mod_i < cur_ids.size(); ++mod_i) {
                const bool is_l1 = (mod_i == 0);
                auto & dst_m = is_l1 ? l1_unique_misses : l14_unique_misses;
                for (int32_t r : cur_ids[mod_i]) {
                    GGML_ASSERT(r >= 0 && r < n_rows_total);
                    if (cache_contains(is_l1, (uint64_t) r)) {
                        continue;
                    }
                    dst_m.push_back(r);
                }
            }
            auto dedup = [](std::vector<int32_t> & v) {
                std::sort(v.begin(), v.end());
                v.erase(std::unique(v.begin(), v.end()), v.end());
            };
            dedup(l1_unique_misses);
            dedup(l14_unique_misses);
            if (!l1_unique_misses.empty()) {
                l1_miss_decoded.resize(l1_unique_misses.size() * (size_t) head_dim);
                if (l1_cache.store_raw) { l1_miss_raw.resize(l1_unique_misses.size() * row_bytes); } else { l1_miss_raw.clear(); }
                build_tasks_for_misses(l1_unique_misses, l1_tasks);
            }
            if (!l14_unique_misses.empty()) {
                l14_miss_decoded.resize(l14_unique_misses.size() * (size_t) head_dim);
                if (select_cache(false).store_raw) { l14_miss_raw.resize(l14_unique_misses.size() * row_bytes); } else { l14_miss_raw.clear(); }
                build_tasks_for_misses(l14_unique_misses, l14_tasks);
            }
            if (!l1_tasks.empty()) {
                // Zero-contention SlackTier Wave 0: issue L1 reads exclusively first; hold L14 until L1 completes
                wave_pending = !l14_tasks.empty();
                launch_wave(0);
            } else if (!l14_tasks.empty()) {
                // L1 was 100% cache hit -> launch L14 immediately to maximize L0..L13 overlap
                launch_wave(1);
            }
            return;
        }

        for (size_t mod_i = 0; mod_i < cur_ids.size(); ++mod_i) {
            for (int32_t r : cur_ids[mod_i]) {
                GGML_ASSERT(r >= 0 && r < n_rows_total);
                if (cache_contains(true, (uint64_t) r)) {
                    continue;
                }
                unique_misses.push_back(r);
                if (mod_i == 0 && l1_cache_only) {
                    l1_misses.push_back(r);
                }
            }
        }
        if (unique_misses.empty()) {
            return;
        }
        std::sort(unique_misses.begin(), unique_misses.end());
        unique_misses.erase(std::unique(unique_misses.begin(), unique_misses.end()), unique_misses.end());
        if (l1_cache_only && !l1_misses.empty()) {
            std::sort(l1_misses.begin(), l1_misses.end());
            l1_misses.erase(std::unique(l1_misses.begin(), l1_misses.end()), l1_misses.end());
        }
        miss_decoded.resize(unique_misses.size() * (size_t) head_dim);
        if (l1_cache.store_raw) { miss_raw.resize(unique_misses.size() * row_bytes); } else { miss_raw.clear(); }
        build_tasks_for_misses(unique_misses, tasks);
        launch_wave(0);
    }

    void copy_module_to(int32_t e, float * dst, size_t n_floats) {
        const bool split_active = slacktier_split && cur_ids.size() > 1;
        if (split_active) {
            // At L1 (e==0), only wait if wave 0 (L1) is actually in flight; never stall L1 on L14!
            if (e > 0 || cur_wave == 0) {
                wait_done();
            }
            const auto & ids      = cur_ids.at((size_t) e);
            const auto & misses   = (e == 0) ? l1_unique_misses : l14_unique_misses;
            const auto & decoded  = (e == 0) ? l1_miss_decoded  : l14_miss_decoded;
            GGML_ASSERT(n_floats == ids.size() * (size_t) head_dim);
            for (size_t i = 0; i < ids.size(); ++i) {
                const int32_t r = ids[i];
                float * out = dst + i * (size_t) head_dim;
                const auto it = std::lower_bound(misses.begin(), misses.end(), r);
                if (it != misses.end() && *it == r) {
                    const size_t m = (size_t) (it - misses.begin());
                    std::memcpy(out, decoded.data() + m * (size_t) head_dim,
                                (size_t) head_dim * sizeof(float));
                } else {
                    cache_read_to_f32(e == 0, (uint64_t) r, out);
                }
            }
            if (e == 0 && wave_pending) {
                // Immediately kick off L14 wave so it overlaps all of L1..L13 (42-157 ms slack)
                wave_pending = false;
                launch_wave(1);
            }
            // Defer all cache inserts until the final Engram module completes so mid-batch hits are never evicted
            if (!cache_updated && (size_t) (e + 1) >= cur_ids.size() && (l1_cache.sets > 0 || l14_cache.sets > 0)) {
                for (size_t m = 0; m < l1_unique_misses.size(); ++m) {
                    const uint8_t * rp = l1_miss_raw.empty() ? nullptr : (l1_miss_raw.data() + m * row_bytes);
                    cache_insert_miss(true, (uint64_t) l1_unique_misses[m], rp, l1_miss_decoded.data() + m * (size_t) head_dim);
                }
                if (!l1_cache_only) {
                    for (size_t m = 0; m < l14_unique_misses.size(); ++m) {
                        const uint8_t * rp = l14_miss_raw.empty() ? nullptr : (l14_miss_raw.data() + m * row_bytes);
                        cache_insert_miss(false, (uint64_t) l14_unique_misses[m], rp, l14_miss_decoded.data() + m * (size_t) head_dim);
                    }
                }
                cache_updated = true;
            }
            return;
        }

        wait_done();

        const auto & ids = cur_ids.at((size_t) e);
        GGML_ASSERT(n_floats == ids.size() * (size_t) head_dim);
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t r = ids[i];
            float * out = dst + i * (size_t) head_dim;
            const auto it = std::lower_bound(unique_misses.begin(), unique_misses.end(), r);
            if (it != unique_misses.end() && *it == r) {
                const size_t m = (size_t) (it - unique_misses.begin());
                std::memcpy(out, miss_decoded.data() + m * (size_t) head_dim,
                            (size_t) head_dim * sizeof(float));
            } else {
                cache_read_to_f32(true, (uint64_t) r, out);
            }
        }

        // Only populate 2-way cache after the last Engram module in this ubatch has read its hits,
        // so two rows in the same ubatch hashing to the same cache set can never evict each other mid-batch.
        if (!cache_updated && (size_t) (e + 1) >= cur_ids.size() && l1_cache.sets > 0 && !unique_misses.empty()) {
            for (size_t m = 0; m < unique_misses.size(); ++m) {
                if (l1_cache_only && cur_ids.size() > 1 &&
                    !std::binary_search(l1_misses.begin(), l1_misses.end(), unique_misses[m])) {
                    continue;
                }
                const uint8_t * rp = miss_raw.empty() ? nullptr : (miss_raw.data() + m * row_bytes);
                cache_insert_miss(true, (uint64_t) unique_misses[m], rp, miss_decoded.data() + m * (size_t) head_dim);
            }
            cache_updated = true;
        }
    }

    // i266: Copy all Engram modules in one wait op at the first Engram layer so later Engram layers (L14) need zero CPU splits.
    void copy_all_modules_to(float * dst, size_t n_floats_total) {
        wait_done();

        const size_t n_mods = cur_ids.size();
        const size_t n_per_mod = n_mods > 0 ? (n_floats_total / n_mods) : 0;
        GGML_ASSERT(n_per_mod * n_mods == n_floats_total);

        for (size_t e = 0; e < n_mods; ++e) {
            const auto & ids = cur_ids[e];
            GGML_ASSERT(n_per_mod == ids.size() * (size_t) head_dim);
            float * mod_dst = dst + e * n_per_mod;
            for (size_t i = 0; i < ids.size(); ++i) {
                const int32_t r = ids[i];
                float * out = mod_dst + i * (size_t) head_dim;
                const auto it = std::lower_bound(unique_misses.begin(), unique_misses.end(), r);
                if (it != unique_misses.end() && *it == r) {
                    const size_t m = (size_t) (it - unique_misses.begin());
                    std::memcpy(out, miss_decoded.data() + m * (size_t) head_dim,
                                (size_t) head_dim * sizeof(float));
                } else {
                    cache_read_to_f32(true, (uint64_t) r, out);
                }
            }
        }

        if (!cache_updated && l1_cache.sets > 0 && !unique_misses.empty()) {
            for (size_t m = 0; m < unique_misses.size(); ++m) {
                if (l1_cache_only && cur_ids.size() > 1 &&
                    !std::binary_search(l1_misses.begin(), l1_misses.end(), unique_misses[m])) {
                    continue;
                }
                const uint8_t * rp = miss_raw.empty() ? nullptr : (miss_raw.data() + m * row_bytes);
                cache_insert_miss(true, (uint64_t) unique_misses[m], rp, miss_decoded.data() + m * (size_t) head_dim);
            }
            cache_updated = true;
        }
    }
};

static void dsv41_engram_wait_all_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(nth);
    if (ith != 0) { return; }
    auto * arg = static_cast<llama_model_deepseek41::engram_wait_arg *>(userdata);
    if (arg && arg->reader) {
        arg->reader->copy_all_modules_to((float *) dst->data, (size_t) ggml_nelements(dst));
    }
}

static void dsv41_engram_wait_op(
        struct ggml_tensor * dst,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(nth);
    if (ith != 0) { return; }
    auto * arg = static_cast<llama_model_deepseek41::engram_wait_arg *>(userdata);
    if (arg && arg->reader) {
        arg->reader->copy_module_to(arg->module_idx, (float *) dst->data, (size_t) ggml_nelements(dst));
    }
}

void llama_model_deepseek41::load_arch_hparams(llama_model_loader & ml) {
    llama_model_deepseek4::load_arch_hparams(ml);

    hparams.n_embd_out_impl = hparams.n_embd; // no hc_head
    if (hparams.indexer_top_k == 0) {
        throw std::runtime_error("DeepSeek-V4.1 indexer top_k must be > 0");
    }

    // each compressed layer reads the KV / top-k of the latest source layer at or before it
    std::vector<uint32_t> kv_src;
    std::vector<uint32_t> idx_src;
    ml.get_arr(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,      kv_src);
    ml.get_arr(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS, idx_src);

    const uint32_t n_layer = hparams.n_layer();
    const auto out_of_range = [&](const std::vector<uint32_t> & v) {
        return std::any_of(v.begin(), v.end(), [&](uint32_t il) { return il >= n_layer; });
    };
    if (out_of_range(kv_src) || out_of_range(idx_src)) {
        throw std::runtime_error("DeepSeek-V4.1 kv/index source layer out of range");
    }
    hparams.dsv41_kv_src.fill(-1);
    hparams.dsv41_topk_src.fill(-1);
    int32_t last_kv  = -1;
    int32_t last_idx = -1;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t ratio = hparams.dsv4_compress_ratios[il];
        const bool is_kv  = std::find(kv_src.begin(),  kv_src.end(),  il) != kv_src.end();
        const bool is_idx = std::find(idx_src.begin(), idx_src.end(), il) != idx_src.end();
        if ((is_kv || is_idx) && ratio == 0) {
            throw std::runtime_error(format("DeepSeek-V4.1 source layer %u has compress ratio 0", il));
        }
        last_kv  = is_kv  ? (int32_t) il : last_kv;
        last_idx = is_idx ? (int32_t) il : last_idx;
        if (ratio == 0) {
            continue;
        }
        if (ratio > 2 || last_kv < 0 || last_idx < last_kv ||
                hparams.dsv4_compress_ratios[last_kv] != ratio || hparams.dsv4_compress_ratios[last_idx] != ratio) {
            throw std::runtime_error(format("DeepSeek-V4.1 layer %u: ratio %u without a matching kv/index source", il, ratio));
        }
        hparams.dsv41_kv_src[il]   = last_kv;
        hparams.dsv41_topk_src[il] = last_idx;
    }

    ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, hparams.dsv41_cand_src, false);
    if (hparams.dsv41_cand_src >= 0) {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, hparams.dsv41_cand_topk_blocks);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   hparams.dsv41_cand_block_size);
        const int32_t cs = hparams.dsv41_cand_src;
        if ((uint32_t) cs >= n_layer || hparams.dsv41_topk_src[cs] != cs || hparams.dsv41_cand_block_size == 0 ||
                hparams.dsv41_cand_topk_blocks == 0) {
            throw std::runtime_error("DeepSeek-V4.1 invalid candidate selection (source must be an index source, block size and top-k blocks > 0)");
        }
        for (uint32_t il = cs + 1; il < n_layer; ++il) {
            if (hparams.dsv41_topk_src[il] == (int32_t) il && hparams.dsv4_compress_ratios[il] != hparams.dsv4_compress_ratios[cs]) {
                throw std::runtime_error("DeepSeek-V4.1 candidate consumers must share the source's compress ratio");
            }
        }
    }

    // Engram: the PLE n-gram hash of qwen4exp with one set of hash constants per Engram layer, stored back to back
    std::vector<uint32_t> e_layers;
    ml.get_arr(LLM_KV_PLE_LAYERS, e_layers, false);
    if (!e_layers.empty()) {
        std::vector<uint64_t> mult;
        std::vector<uint64_t> offsets;
        std::vector<uint64_t> primes;
        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,             hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM,        hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);
        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS,      mult);
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,           offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES,       primes);
        ml.get_key(LLM_KV_ENGRAM_PAD_TOKEN_ID,        hparams.engram_pad_id);
        ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP,           engram_token_map);

        const size_t n_e    = e_layers.size();
        const size_t n_gram = hparams.ple_ngram_size;
        const size_t n_cols = n_gram >= 2 ? (n_gram - 1)*hparams.ple_heads_per_ngram : 0;
        if (n_cols == 0 || hparams.ple_head_dim == 0 ||
                mult.size() != n_e*n_gram || primes.size() != n_e*n_cols || offsets.size() != n_e*n_cols ||
                mult.size() > LLAMA_MAX_PLE_NGRAM || primes.size() > LLAMA_MAX_PLE_HEADS ||
                hparams.engram_pad_id >= engram_token_map.size()) {
            throw std::runtime_error("DeepSeek-V4.1 engram metadata is inconsistent");
        }
        for (size_t e = 0; e < n_e; ++e) {
            // module e belongs to the e-th Engram layer
            if (e_layers[e] >= n_layer || (e > 0 && e_layers[e] <= e_layers[e - 1])) {
                throw std::runtime_error(format("DeepSeek-V4.1 engram layer %u is out of range or out of order", e_layers[e]));
            }
            hparams.is_ple_impl.set(e_layers[e]);
        }
        for (size_t c = 0; c < n_e*n_cols; ++c) {
            // a bucket count of 0 traps in the hash; row ids are int32
            if (primes[c] < 2 || offsets[c] + primes[c] > (uint64_t) INT32_MAX) {
                throw std::runtime_error(format("DeepSeek-V4.1 engram head %zu: bucket range out of range", c));
            }
            hparams.ple_head_offsets[c]     = (uint32_t) offsets[c];
            hparams.ple_head_vocab_sizes[c] = (uint32_t) primes[c];
        }
        std::copy(mult.begin(), mult.end(), hparams.ple_layer_multipliers.begin());
        hparams.ple_n_heads   = (uint32_t) n_cols;
        hparams.ple_n_modules = (uint32_t) n_e;
    }
}

void llama_model_deepseek41::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t n_embd_head     = hparams.n_embd_head_k();
    const int64_t o_groups        = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank     = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult         = hparams.dsv4_hc_mult;
    const int64_t hc_dim          = hc_mult * n_embd;
    const int64_t hc_mix_dim      = (2 + hc_mult) * hc_mult;
    const int64_t n_idx_embd      = hparams.indexer_head_size;
    const int64_t n_idx_head      = hparams.indexer_n_head;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    // all Engram tables in one lazily read tensor, or O_DIRECT MXFP8/F8_E4M3 reader (0 GiB page-cache pollution)
    if (hparams.ple_n_heads > 0) {
        int64_t n_rows = 0;
        for (size_t c = 0; c < (size_t) hparams.ple_n_modules*hparams.ple_n_heads; ++c) {
            n_rows = std::max(n_rows, (int64_t) hparams.ple_head_offsets[c] + hparams.ple_head_vocab_sizes[c]);
        }
        const std::string name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        bool skip_ple_tensor = false;
        if (const auto * w = ml.get_weight(name.c_str())) {
            if (w->tensor->ne[1] < n_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the Engram heads (%" PRId64 ")",
                                                name.c_str(), w->tensor->ne[1], n_rows));
            }
            n_rows = w->tensor->ne[1];
            const size_t row_mxfp8 = (hparams.ple_head_dim % 32 == 0) ? (size_t) (hparams.ple_head_dim / 32) * 33 : 0;
            const llama_file * f = (w->idx < ml.files.size()) ? ml.files[w->idx].get() : nullptr;
            const bool is_mxfp8 = w->tensor->type == GGML_TYPE_F8_E4M3 && row_mxfp8 > 0 && f != nullptr &&
                w->offs + (uint64_t) n_rows * row_mxfp8 <= f->size() &&
                w->offs + (uint64_t) n_rows * hparams.ple_head_dim != f->size();
            const bool has_to_float = w->tensor->type == GGML_TYPE_F8_E4M3 ||
                (ggml_get_type_traits(w->tensor->type)->to_float != nullptr &&
                 hparams.ple_head_dim % ggml_blck_size(w->tensor->type) == 0);
            const bool use_odirect = is_mxfp8 || dsv41_env_on("LLAMA_ENGRAM_ODIRECT");
            if (use_odirect && has_to_float && f != nullptr) {
                if (!ml.no_alloc) {
                    engram_reader = std::make_shared<dsv41_engram_reader>(
                        f->path(), w->offs, hparams.ple_head_dim, n_rows,
                        hparams.ple_n_modules, hparams.ple_n_heads, is_mxfp8,
                        w->tensor->type, f->size());
                    for (uint32_t e = 0; e < hparams.ple_n_modules && e < engram_wait_args.size(); ++e) {
                        engram_wait_args[e] = { engram_reader.get(), (int32_t) e };
                    }
                }
                ml.lazy.skip_file(w->idx, f->size());
                skip_ple_tensor = true;
            }
        }
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
            {(int64_t) hparams.ple_head_dim, n_rows},
            skip_ple_tensor ? TENSOR_SKIP : TENSOR_READ_LAZY);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

        if (hparams.dsv41_kv_src[i] == i) {
            layer.attn_comp_wkv  = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WKV,  "weight", i), {n_embd, n_embd_head}, 0);
            layer.attn_comp_norm = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_NORM, "weight", i), {n_embd_head}, 0);
            if (hparams.dsv4_compress_ratios[i] > 1) {
                layer.attn_comp_wgate = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WGATE, "weight", i), {n_embd, n_embd_head}, 0);
            }
            layer.indexer_attn_k = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K, "weight", i), {n_embd_head, n_idx_embd}, 0);
            layer.indexer_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), {n_idx_embd}, 0);
        }
        if (hparams.dsv41_topk_src[i] == i) {
            layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, n_idx_head * n_idx_embd}, 0);
            layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, n_idx_head}, 0);
        }

        if (engram_index(i) >= 0) {
            layer.engram_kv   = create_tensor(tn(LLM_TENSOR_ENGRAM_KV,   "weight", i), {(int64_t) hparams.ple_n_heads * hparams.ple_head_dim, n_embd * (hc_mult + 1)}, 0);
            layer.engram_gate = create_tensor(tn(LLM_TENSOR_ENGRAM_GATE, "weight", i), {n_embd, hc_mult}, 0);
        }

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        // the reference computes the router in F32: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py#L813
        prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
        layer.ffn_exp_probs_b_vl = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_norm        = create_tensor(tn(LLM_TENSOR_FFN_NORM,        "weight", i), {n_embd}, 0);

        layer.ffn_gud_exps = create_tensor(tn(LLM_TENSOR_FFN_GUD_EXPS, "weight", i), {n_embd, n_ff_exp, 3, n_expert}, TENSOR_NOT_REQUIRED);
        if (layer.ffn_gud_exps == nullptr) {
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
        }

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd}, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, 0);
    }
}

void llama_model_deepseek41::on_tensors_loaded() {
    size_t n_gud = 0;
    for (const auto & layer : layers) {
        if (layer.ffn_gud_exps != nullptr && layer.ffn_gate_exps == nullptr) {
            n_gud++;
        }
    }
    if (n_gud == 0) {
        return;
    }

    ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead() * n_gud * 3 + 4096,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    gud_view_ctx.reset(ggml_init(params));
    ggml_context * ctx = gud_view_ctx.get();
    GGML_ASSERT(ctx != nullptr);

    const bool amax_skip = getenv("LLAMA_MOE_AMAX_SKIP") != nullptr;
    for (size_t il = 0; il < layers.size(); ++il) {
        auto & layer = layers[il];
        ggml_tensor * gud = layer.ffn_gud_exps;
        if (gud == nullptr || layer.ffn_gate_exps != nullptr) {
            continue;
        }
        const int64_t ne0         = gud->ne[0]; // n_embd
        const int64_t ne1         = gud->ne[1]; // n_ff_exp
        const int64_t ne_exp      = gud->ne[3]; // n_expert
        const size_t  slice_bytes = gud->nb[2];
        const size_t  exp_stride  = gud->nb[3];
        const size_t  down_nb1    = ggml_row_size(gud->type, ne1);
        GGML_ASSERT(ne0 % ggml_blck_size(gud->type) == 0);
        GGML_ASSERT(ne1 % ggml_blck_size(gud->type) == 0);
        GGML_ASSERT(ne0 * down_nb1 == slice_bytes);

        auto make_view = [&](int64_t v0, int64_t v1, size_t vnb1, int slot_idx, const char * suffix) -> ggml_tensor * {
            const size_t off = (size_t) slot_idx * slice_bytes;
            ggml_tensor * t = ggml_view_3d(ctx, gud, v0, v1, ne_exp, vnb1, exp_stride, off);
            ggml_format_name(t, "blk.%zu.%s.weight", il, suffix);
            t->buffer = gud->buffer;
            t->data   = gud->data ? (void *) ((uint8_t *) gud->data + off) : nullptr;
            return t;
        };

        layer.ffn_gate_exps = make_view(ne0, ne1, gud->nb[1], 0, "ffn_gate_exps");
        layer.ffn_up_exps   = make_view(ne0, ne1, gud->nb[1], 1, "ffn_up_exps");
        layer.ffn_down_exps = make_view(ne1, ne0, down_nb1,   2, "ffn_down_exps");
        if (amax_skip) {
            prec_policy.set_src1(layer.ffn_down_exps, GGML_PREC_BF16);
        }
    }
    LLAMA_LOG_INFO("%s: bound %zu contiguous MXFP4 [gate, up, down] layer views (%zu B/expert stride)\n",
        __func__, n_gud, layers[0].ffn_gud_exps ? layers[0].ffn_gud_exps->nb[3] : (size_t) 0);
}

std::unique_ptr<llm_graph_context> llama_model_deepseek41::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        throw std::runtime_error("DeepSeek-V4.1 has no MTP graph: its DSpark draft is a separate DFLASH GGUF "
                "(convert_hf_to_gguf.py --dspark), used with --spec-type draft-dspark");
    }
    return std::make_unique<graph>(params);
}

// Engram n-gram hash (engram.py NgramHashState.forward)
int llama_model_deepseek41::engram_index(int il) const {
    if (hparams.ple_n_heads == 0 || !hparams.is_ple(il)) {
        return -1;
    }
    int e = 0;
    for (int j = 0; j < il; ++j) {
        e += hparams.is_ple(j);
    }
    return e;
}

void llama_model_deepseek41::engram_hash(int e, const llama_ubatch & ubatch, const std::vector<llama_token> & prev, std::vector<int32_t> & out) const {
    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t n_prev = n_gram - 1;
    const int64_t n_head = hparams.ple_heads_per_ngram;
    const int64_t n_cols = hparams.ple_n_heads;

    const uint64_t * mult   = hparams.ple_layer_multipliers.data() + (size_t) e*n_gram;
    const uint32_t * primes = hparams.ple_head_vocab_sizes.data()  + (size_t) e*n_cols;
    const int64_t    pad    = engram_token_map[hparams.engram_pad_id];
    const uint32_t * offs   = hparams.ple_head_offsets.data()      + (size_t) e*n_cols;

    const auto cid = [&](llama_token t) -> int64_t {
        return t < 0 || t >= (llama_token) engram_token_map.size() ? DSV41_ENGRAM_DEAD : engram_token_map[t];
    };

    out.resize(ubatch.n_tokens*n_cols);
    std::vector<uint64_t> toks(n_gram);
    for (int64_t i = 0; i < ubatch.n_tokens; ++i) {
        // shift 0 is the token itself; once a shift is blocked (sequence start or dead token) every longer one is too
        const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);
        int64_t c = is_embd ? DSV41_ENGRAM_DEAD : cid(ubatch.token[i]);
        bool blocked = c == DSV41_ENGRAM_DEAD;
        toks[0] = blocked ? pad : c;
        for (int64_t s = 1; s < n_gram; ++s) {
            c = ubatch.pos[i] - s < 0 ? DSV41_ENGRAM_DEAD : cid(prev[i*n_prev + (n_prev - s)]);
            blocked = blocked || c == DSV41_ENGRAM_DEAD;
            toks[s] = blocked ? pad : c;
        }

        uint64_t rolling = toks[0]*mult[0];
        for (int64_t o = 1; o < n_gram; ++o) {
            rolling ^= toks[o]*mult[o];
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t col = (o - 1)*n_head + h;
                out[i*n_cols + col] = (int32_t) (rolling % primes[col] + offs[col]);
            }
        }
    }
}

// cand_pin: +1e30 on the block with the newest compressed row of each query, so a partly filled block is always kept; the reference uses +inf, but a finite pin keeps fully masked blocks at -inf instead of NaN
class llm_graph_input_dsv41 : public llm_graph_input_i {
public:
    llm_graph_input_dsv41(const llama_model_deepseek41 & model, const llama_kv_cache_dsv4_context * mctx) :
        model(model), mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::vector<ggml_tensor *> engram_ids;
    std::vector<ggml_tensor *> engram_bufs; // O_DIRECT reader mode: [ple_head_dim * ple_n_heads, n_tokens]
    ggml_tensor * engram_keep = nullptr;    // 0 for embedding (image) tokens; only in mixed ubatches
    ggml_tensor * cand_pin = nullptr;
    bool cand_csa = false;

    const llama_model_deepseek41 & model;
    const llama_kv_cache_dsv4_context * mctx;

private:
    const llama_kv_cache_dsv4_context::comp_plan & cand_plan(const llama_ubatch & ubatch) const {
        return cand_csa ? mctx->get_csa_plan(ubatch) : mctx->get_hca_plan(ubatch);
    }
};

void llm_graph_input_dsv41::set_input(const llama_ubatch * ubatch) {
    if (!engram_bufs.empty() && model.engram_reader) {
        std::vector<llama_token> prev;
        mctx->get_raw()->get_prev_tokens(*ubatch, model.hparams.ple_ngram_size - 1, prev);
        std::vector<std::vector<int32_t>> ids(engram_bufs.size());
        for (size_t e = 0; e < engram_bufs.size(); ++e) {
            model.engram_hash((int) e, *ubatch, prev, ids[e]);
        }
        model.engram_reader->begin_read(std::move(ids));
    } else if (!engram_ids.empty()) {
        // a token shared by several sequences has the same history in each, so its first sequence resolves it
        std::vector<llama_token> prev;
        mctx->get_raw()->get_prev_tokens(*ubatch, model.hparams.ple_ngram_size - 1, prev);
        // hash all Engram layers first so a lazily read table gets one batched readahead before the first gather
        std::vector<std::vector<int32_t>> ids(engram_ids.size());
        std::vector<int32_t> all;
        for (size_t e = 0; e < engram_ids.size(); ++e) {
            model.engram_hash((int) e, *ubatch, prev, ids[e]);
            all.insert(all.end(), ids[e].begin(), ids[e].end());
        }
        if (model.can_prefetch.count(model.per_layer_tok_embd)) {
            llama_prefetch_rows(model.per_layer_tok_embd, all.data(), all.size());
        }
        for (size_t e = 0; e < engram_ids.size(); ++e) {
            if (engram_ids[e]->buffer) {
                ggml_backend_tensor_set(engram_ids[e], ids[e].data(), 0, ids[e].size()*sizeof(int32_t));
            }
        }
    }

    // embedding (image) tokens are hashed DEAD and get no Engram contribution (gate 0)
    if (engram_keep && engram_keep->buffer) {
        std::vector<float> keep(ubatch->n_tokens);
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            keep[i] = is_embd ? 0.0f : 1.0f;
        }
        ggml_backend_tensor_set(engram_keep, keep.data(), 0, keep.size()*sizeof(float));
    }

    if (cand_pin && cand_pin->buffer) {
        const auto & plan = cand_plan(*ubatch);
        const int64_t n_blk = cand_pin->ne[0];
        const int64_t bs    = model.hparams.dsv41_cand_block_size;
        GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) ubatch->n_tokens);
        std::vector<float> pin(n_blk*ubatch->n_tokens, 0.0f);
        const bool use_tree_vis = !plan.tree_comp_vis.empty();
        GGML_ASSERT(!use_tree_vis || (int64_t) plan.tree_comp_vis.size() == (int64_t) ubatch->n_tokens);
        for (int64_t i = 0; i < (int64_t) ubatch->n_tokens; ++i) {
            if (use_tree_vis) {
                if (plan.n_comp_hist > 0) {
                    const int64_t blk = (int64_t) (plan.n_comp_hist - 1)/bs;
                    GGML_ASSERT(blk < n_blk);
                    pin[i*n_blk + blk] = 1e30f;
                }
                const uint16_t vis_mask = plan.tree_comp_vis[i];
                for (int64_t k = 0; k < 16; ++k) {
                    if ((vis_mask >> k) & 1u) {
                        const int64_t blk = (int64_t) (plan.n_comp_hist + k)/bs;
                        GGML_ASSERT(blk < n_blk);
                        pin[i*n_blk + blk] = 1e30f;
                    }
                }
            } else {
                const int64_t nv = plan.n_visible[i];
                if (nv > 0) {
                    GGML_ASSERT((nv - 1)/bs < n_blk);
                    pin[i*n_blk + (nv - 1)/bs] = 1e30f;
                }
            }
        }
        ggml_backend_tensor_set(cand_pin, pin.data(), 0, pin.size()*sizeof(float));
    }
}

bool llm_graph_input_dsv41::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    bool res = true;
    for (auto * t : engram_ids) {
        res &= t->ne[0] == (int64_t) model.hparams.ple_n_heads*params.ubatch.n_tokens;
    }
    for (auto * t : engram_bufs) {
        res &= t->ne[1] == (int64_t) params.ubatch.n_tokens;
    }
    const bool has_engram = !engram_ids.empty() || !engram_bufs.empty();
    res &= (engram_keep != nullptr) == (has_engram && params.ubatch.embd != nullptr);
    if (engram_keep) {
        res &= engram_keep->ne[2] == (int64_t) params.ubatch.n_tokens;
    }
    if (cand_pin) {
        const auto & plan = cand_plan(params.ubatch);
        const int64_t bs = model.hparams.dsv41_cand_block_size;
        res &= plan.n_kv > 0 && cand_pin->ne[0] == (plan.n_kv + bs - 1)/bs;
        res &= cand_pin->ne[1]*cand_pin->ne[3] == (int64_t) params.ubatch.n_tokens;
    }
    return res;
}

ggml_tensor * llama_model_deepseek41::graph::build_engram(
        const llama_model_deepseek41 & model,
        ggml_tensor * x,
        ggml_tensor * rows,
        ggml_tensor * keep,
        int il) const {
    const auto & layer = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    GGML_ASSERT(rows->ne[0] == (int64_t) (hparams.ple_head_dim*hparams.ple_n_heads) && rows->ne[1] == nt);

    ggml_tensor * kv = build_lora_mm(layer.engram_kv, rows);
    cb(kv, "engram_kv", il);

    ggml_tensor * key   = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, hc, nt, ggml_row_size(kv->type, n_embd), kv->nb[1], 0));
    ggml_tensor * value = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, 1,  nt, ggml_row_size(kv->type, n_embd), kv->nb[1],
            ggml_row_size(kv->type, hc*n_embd)));

    // quantized copy has no binary-op kernel
    ggml_tensor * egate = ggml_is_quantized(layer.engram_gate->type) ? ggml_cast(ctx0, layer.engram_gate, GGML_TYPE_F32) : layer.engram_gate;
    ggml_tensor * dot = ggml_mul(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, x, norm_rms_eps), ggml_rms_norm(ctx0, key, norm_rms_eps)), egate);
    dot = ggml_scale(ctx0, ggml_sum_rows(ctx0, dot), 1.0f/sqrtf((float) n_embd));
    cb(dot, "engram_dot", il);

    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1 as in copysign
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_neg(ctx0, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, mag, sign));
    if (keep) {
        gate = ggml_mul(ctx0, gate, keep);
    }
    cb(gate, "engram_gate", il);

    return ggml_add(ctx0, x, ggml_mul(ctx0, ggml_repeat_4d(ctx0, value, n_embd, hc, nt, 1), gate));
}

ggml_tensor * llama_model_deepseek41::graph::build_attention41(
        const llama_model_deepseek41 & model,
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        ggml_tensor * cand_pin,
        int il) {
    const auto & layer = model.layers[il];
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_groups         = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank      = hparams.dsv4_o_lora_rank;
    const int64_t n_idx_embd       = hparams.indexer_head_size;
    const int64_t n_idx_head       = hparams.indexer_n_head;
    const int64_t nt               = cur->ne[1];
    const float   kq_scale         = 1.0f/sqrtf(float(n_embd_head));
    const int64_t ratio            = hparams.dsv4_compress_ratios[il];

    const bool    comp_rope     = ratio != 0;
    const float   freq_base_l   = comp_rope ? hparams.dsv4_compress_rope_base : freq_base;
    const float   freq_scale_l  = comp_rope ? freq_scale : 1.0f;
    const float   ext_factor_l  = comp_rope ? ext_factor : 0.0f;
    const float   attn_factor_l = dsv4_rope_attn_factor(freq_scale_l, ext_factor_l);
    const float   beta_fast_l   = comp_rope ? beta_fast : 0.0f;
    const float   beta_slow_l   = comp_rope ? beta_slow : 0.0f;
    const int32_t n_ctx_orig_l  = comp_rope ? n_ctx_orig : 0;

    const auto rope = [&](ggml_tensor * t, ggml_tensor * pos, int64_t n_nope) {
        t = ggml_rope_ext(ctx0, t, pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
                freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
        return ggml_rope_set_offset(t, n_nope);
    };

    ggml_tensor * qr = build_norm(build_lora_mm(layer.wq_a, cur), layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "qr_norm", il);

    ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq_b, qr), n_embd_head, n_head, nt);
    q = rope(q, inp_pos, n_embd_head_nope);
    cb(q, "q", il);

    ggml_tensor * kv = build_norm(build_lora_mm(layer.wkv, cur), layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = rope(ggml_reshape_3d(ctx0, kv, n_embd_head, 1, nt), inp_pos, n_embd_head_nope);
    cb(kv, "kv", il);

    const auto & ci         = ratio == 2 ? inp_dsv4->get_csa()             : inp_dsv4->get_hca();
    const auto * comp_ctx   = ratio == 2 ? inp_dsv4->mctx->get_csa()       : inp_dsv4->mctx->get_hca();
    const auto * comp_state = ratio == 2 ? inp_dsv4->mctx->get_csa_state() : inp_dsv4->mctx->get_hca_state();

    const int32_t rd = inp_dsv4->mctx->get_comp_read_layer(il);

    if (ratio != 0) {
        GGML_ASSERT(hparams.dsv41_kv_src[il] >= 0 && (int64_t) comp_state->get_ratio() == ratio);

        if (hparams.dsv41_kv_src[il] == il && ci.state_pos) {
            ggml_tensor * state_kv    = build_lora_mm(layer.attn_comp_wkv, cur);
            ggml_tensor * state_score = ratio > 1 ? build_lora_mm(layer.attn_comp_wgate, cur) : ggml_fill(ctx0, state_kv, 0.0f);

            ggml_tensor * restored_kv    = comp_state->get_kv_all(ctx0, il);
            ggml_tensor * restored_score = comp_state->get_score_all(ctx0, il);
            if (ci.state_restore_src_idxs && ci.state_restore_dst_idxs) {
                restored_kv    = comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, restored_kv,    ci.state_restore_src_idxs), ci.state_restore_dst_idxs, il);
                restored_score = comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, restored_score, ci.state_restore_src_idxs), ci.state_restore_dst_idxs, il);
                ggml_build_forward_expand(gf, restored_kv);
                ggml_build_forward_expand(gf, restored_score);
            }

            if (ci.state_write_idxs) {
                const int64_t n_blocks = ci.state_write_pos->ne[0];
                const int64_t n_state  = comp_state->get_n_rows();
                GGML_ASSERT(ci.state_read_idxs->ne[0] == ratio*n_blocks);

                ggml_tensor * src_kv = ggml_concat(ctx0, ggml_view_2d(ctx0, restored_kv, restored_kv->ne[0], n_state, restored_kv->nb[1], 0), state_kv, 1);
                ggml_tensor * v = ggml_get_rows(ctx0, src_kv, ci.state_read_idxs);
                ggml_tensor * comp = nullptr;
                if (ratio == 1) {
                    // i524: length-1 softmax(0) is identically 1.0f; skip dead score concat/get_rows/permute/cont/softmax/mul/sum_rows (L20 HCA).
                    comp = ggml_reshape_3d(ctx0, v, n_embd_head, 1, n_blocks);
                } else {
                    ggml_tensor * src_score = ggml_concat(ctx0, ggml_view_2d(ctx0, restored_score, restored_score->ne[0], n_state, restored_score->nb[1], 0), state_score, 1);
                    ggml_tensor * s = ggml_get_rows(ctx0, src_score, ci.state_read_idxs);
                    v = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, v, n_embd_head, ratio, n_blocks), 1, 0, 2, 3));
                    s = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, s, n_embd_head, ratio, n_blocks), 1, 0, 2, 3));

                    comp = ggml_sum_rows(ctx0, ggml_mul(ctx0, v, ggml_soft_max(ctx0, s)));
                    comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
                }
                comp = build_norm(comp, layer.attn_comp_norm, nullptr, LLM_NORM_RMS, il);
                cb(comp, "comp_latent", il);

                // index K from the RoPE-free latent; a latent stands for the first token of its group
                ggml_tensor * ik = build_norm(build_lora_mm(layer.indexer_attn_k, comp), layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
                ik = rope(ik, ci.state_write_pos, n_idx_embd - n_embd_head_rope);
                comp = rope(comp, ci.state_write_pos, n_embd_head_nope);

                ggml_tensor * row = ggml_concat(ctx0, comp, ik, 0);
                ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, row, ci.state_write_idxs, il));
                comp_row_of[il] = row;
            }

            if (ci.state_snapshot_src_idxs && ci.state_snapshot_dst_idxs) {
                const bool single_stream_snap = (comp_state->get_n_stream() == 1);
                ggml_tensor * snap_base_kv = single_stream_snap
                    ? ggml_view_2d(ctx0, restored_kv, restored_kv->ne[0], comp_state->get_n_rows(), restored_kv->nb[1], 0)
                    : restored_kv;
                ggml_tensor * snap_base_score = single_stream_snap
                    ? ggml_view_2d(ctx0, restored_score, restored_score->ne[0], comp_state->get_n_rows(), restored_score->nb[1], 0)
                    : restored_score;
                ggml_tensor * snap_kv    = ggml_concat(ctx0, snap_base_kv,    state_kv,    1);
                ggml_tensor * snap_score = ggml_concat(ctx0, snap_base_score, state_score, 1);
                ggml_build_forward_expand(gf, comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, snap_kv,    ci.state_snapshot_src_idxs), ci.state_snapshot_dst_idxs, il));
                ggml_build_forward_expand(gf, comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, snap_score, ci.state_snapshot_src_idxs), ci.state_snapshot_dst_idxs, il));
            }
            if (ci.state_persist_src_idxs && ci.state_persist_dst_idxs) {
                ggml_build_forward_expand(gf, comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, state_kv,    ci.state_persist_src_idxs), ci.state_persist_dst_idxs, il));
                ggml_build_forward_expand(gf, comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, state_score, ci.state_persist_src_idxs), ci.state_persist_dst_idxs, il));
            }
        }

        if (rd == il && hparams.dsv41_kv_src[il] != il && comp_row_of[hparams.dsv41_kv_src[il]]) {
            // first consumer on this device: append the source's new rows to the local mirror
            ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, comp_row_of[hparams.dsv41_kv_src[il]], ci.state_write_idxs, il));
        }
    }

    ggml_tensor * out = nullptr;
    if (ratio == 0 || !ci.kq_mask) {
        // no compressed row visible yet: window only
        out = build_raw_attention(inp_attn, q, kv, layer.attn_sinks, kq_scale, il);
    } else {
        const int64_t n_comp = ci.kq_mask->ne[0];

        ggml_tensor * comp_all = comp_ctx->get_k(ctx0, rd);
        GGML_ASSERT(comp_all->ne[0] == n_embd_head + n_idx_embd && n_comp <= comp_all->ne[2]);
        const int64_t n_stream = comp_all->ne[3];

        ggml_tensor * top_k = topk_of[hparams.dsv41_topk_src[il]];
        if (hparams.dsv41_topk_src[il] == il) {
            ggml_tensor * ik = ggml_view_4d(ctx0, comp_all, n_idx_embd, 1, n_comp, n_stream,
                    comp_all->nb[1], comp_all->nb[2], comp_all->nb[3], ggml_row_size(comp_all->type, n_embd_head));
            // the fused indexer reads the strided view in place, the unfused path needs it contiguous; CUDA has no same-type copy of quantized views, so dequantize them
            const bool fused_idx = sparse && ci.kq_mask->type == GGML_TYPE_F16;
            if (ggml_is_quantized(ik->type) && !fused_idx) {
                ik = ggml_cast(ctx0, ik, GGML_TYPE_F32);
            } else if (!fused_idx) {
                ik = ggml_cont(ctx0, ik);
            }

            ggml_tensor * iq = ggml_reshape_3d(ctx0, build_lora_mm(layer.indexer_attn_q_b, qr), n_idx_embd, n_idx_head, nt);
            iq = rope(iq, inp_pos, n_idx_embd - n_embd_head_rope);
            iq = ggml_view_4d(ctx0, iq, iq->ne[0], iq->ne[1], nt/n_stream, n_stream, iq->nb[1], iq->nb[2], iq->nb[2]*(nt/n_stream), 0);

            ggml_tensor * iw = ggml_scale(ctx0, build_lora_mm(layer.indexer_proj, cur), 1.0f/sqrtf(float(n_idx_embd*n_idx_head)));
            iw = ggml_view_4d(ctx0, iw, iw->ne[0], nt/n_stream, 1, n_stream, iw->nb[1], iw->nb[1]*(nt/n_stream), iw->nb[1]*(nt/n_stream), 0);

            // chunk queries so the [n_ih, tokens, n_comp] scores stay near 2^26 elements (at most 64 chunks); the fused indexer runs as one chunk
            const int64_t n_tok = nt/n_stream;
            GGML_ASSERT(ci.kq_mask->ne[1] == n_tok);
            const int64_t chunk = fused_idx ? n_tok :
                std::max({ (n_tok + 63)/64, (INT64_C(1) << 26)/(n_idx_head*n_comp*n_stream), INT64_C(1) });

            const int32_t cand_src = hparams.dsv41_cand_src;
            const bool    pick_blk = cand_src == il && cand_pin;              // level one: pick the candidate blocks
            const bool    use_blk  = cand_src >= 0 && cand_src < il && cand_sel; // level two: score inside them
            const int64_t bs       = hparams.dsv41_cand_block_size;
            const int64_t n_blk    = pick_blk || use_blk ? (n_comp + bs - 1)/bs : 0;
            GGML_ASSERT(!pick_blk || cand_pin->ne[0] == n_blk);
            GGML_ASSERT(!use_blk  || cand_n_comp == n_comp);

            static const bool wavekv_haar_on = [] {
                const char * v = getenv("LLAMA_DSV41_WAVEKV_HAAR");
                return v != nullptr && *v != '\0' && atoi(v) != 0;
            }();
            ggml_tensor * ik_p = fused_idx ? nullptr : ggml_permute(ctx0, ik, 0, 2, 1, 3);
            std::vector<ggml_tensor *> parts_top_k;
            std::vector<ggml_tensor *> parts_sel;
            if (wavekv_haar_on && !use_blk && !pick_blk && fused_idx && n_stream == 1 && n_tok == 1 && n_comp > 65536) {
                // i556 (WaveKV Haar-DWT Coarse Block Indexer on L2/8/14/20 for >64K context, 16x less ik scan at 1M!)
                const int64_t hb = 16;
                const int64_t n_hb = n_comp / hb;
                const int64_t n_trim = n_hb * hb;
                ggml_tensor * ik_tr = ggml_cont(ctx0, ggml_view_2d(ctx0, ik, n_idx_embd, n_trim, ik->nb[2], 0));
                ggml_tensor * ik_blk = ggml_reshape_3d(ctx0, ik_tr, n_idx_embd, hb, n_hb);
                ggml_tensor * ik_coarse = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, ik_blk, 1, 0, 2, 3))), 1.0f / (float) hb);
                ik_coarse = ggml_reshape_4d(ctx0, ik_coarse, n_idx_embd, 1, n_hb, 1);
                ggml_tensor * m_coarse = ggml_pool_1d(ctx0, ggml_reshape_2d(ctx0, ggml_cast(ctx0, ggml_view_2d(ctx0, ci.kq_mask, n_trim, 1, ci.kq_mask->nb[1], 0), GGML_TYPE_F32), n_trim, 1), GGML_OP_POOL_MAX, hb, hb, 0);
                m_coarse = ggml_reshape_4d(ctx0, ggml_cast(ctx0, m_coarse, GGML_TYPE_F16), n_hb, 1, 1, 1);
                ggml_tensor * sc_c = ggml_lightning_indexer(ctx0, iq, ik_coarse, iw, m_coarse);
                const int64_t k_hb = std::min<int64_t>(n_hb, std::max<int64_t>(256, (hparams.indexer_top_k * 2 + hb - 1) / hb));
                ggml_tensor * top_hb = ggml_top_k(ctx0, sc_c, k_hb);
                const int64_t n_fine = k_hb * hb;
                ggml_tensor * hb_f32 = ggml_scale(ctx0, ggml_cast(ctx0, ggml_reshape_2d(ctx0, top_hb, 1, k_hb), GGML_TYPE_F32), (float) hb);
                ggml_tensor * offs_h = ggml_arange(ctx0, 0.0f, (float) hb, 1.0f);
                ggml_tensor * pos_hf = ggml_clamp(ctx0, ggml_add(ctx0, ggml_repeat_4d(ctx0, hb_f32, hb, k_hb, 1, 1), offs_h), 0.0f, (float) (n_comp - 1));
                ggml_tensor * pos_hi = ggml_cast(ctx0, ggml_reshape_1d(ctx0, pos_hf, n_fine), GGML_TYPE_I32);
                ggml_tensor * ik_2d_h = ggml_view_2d(ctx0, ik, n_idx_embd, n_comp, ik->nb[2], 0);
                ggml_tensor * ik_fine = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, ik_2d_h, pos_hi), n_idx_embd, 1, n_fine, 1);
                ggml_tensor * m_fine = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, ggml_cont(ctx0, ci.kq_mask), 1, n_comp), pos_hi), n_fine, 1, 1, 1);
                if (m_fine->type != GGML_TYPE_F16) { m_fine = ggml_cast(ctx0, m_fine, GGML_TYPE_F16); }
                ggml_tensor * sc_f = ggml_lightning_indexer(ctx0, iq, ik_fine, iw, m_fine);
                ggml_tensor * loc_tk = ggml_top_k(ctx0, sc_f, std::min<int64_t>(n_fine, hparams.indexer_top_k));
                ggml_tensor * pos_tbl_h = ggml_reshape_2d(ctx0, ggml_reshape_1d(ctx0, pos_hf, n_fine), 1, n_fine);
                ggml_tensor * glob_tk_h = ggml_cast(ctx0, ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, pos_tbl_h, ggml_reshape_1d(ctx0, loc_tk, loc_tk->ne[0])), loc_tk->ne[0], 1, 1, 1), GGML_TYPE_I32);
                parts_top_k.push_back(glob_tk_h);
            } else
            for (int64_t t0 = 0; t0 < n_tok; t0 += chunk) {
                const int64_t nc = std::min(chunk, n_tok - t0);
                const auto rows = [&](ggml_tensor * t) {
                    return ggml_view_4d(ctx0, t, t->ne[0], nc, 1, n_stream, t->nb[1], t->nb[2], t->nb[3], t0*t->nb[1]);
                };
                static const bool cand_sel_2stage_on = [] {
                    const char * v = getenv("LLAMA_DSV41_CAND_SEL_2STAGE");
                    return v == nullptr || *v == '\0' || atoi(v) != 0;
                }();
                // i554: Exact 2-stage cand_sel gather on L24/28/32/36 when n_comp > 2 * (k_b * bs) (64K..1M ctx -> up to 64x less ik scan!)
                const bool do_2stage_cand = cand_sel_2stage_on && use_blk && fused_idx && n_stream == 1 && nc == 1 &&
                    cand_sel != nullptr && n_comp > cand_sel->ne[0] * bs * 2;
                if (do_2stage_cand) {
                    ggml_tensor * bsel = ggml_cont(ctx0, rows(cand_sel)); // [k_b, 1, 1, 1] I32
                    const int64_t k_b  = bsel->ne[0];
                    const int64_t n_sub = k_b * bs;
                    // Expand block ids b -> global row indices clamp(b*bs + 0..bs-1, 0, n_comp-1) in exact F32 (exact up to 2^24)
                    ggml_tensor * b_f32 = ggml_scale(ctx0, ggml_cast(ctx0, ggml_reshape_2d(ctx0, bsel, 1, k_b), GGML_TYPE_F32), (float) bs);
                    ggml_tensor * offs  = ggml_arange(ctx0, 0.0f, (float) bs, 1.0f);
                    ggml_tensor * pos_f = ggml_clamp(ctx0, ggml_add(ctx0, ggml_repeat_4d(ctx0, b_f32, bs, k_b, 1, 1), offs), 0.0f, (float) (n_comp - 1));
                    ggml_tensor * pos_i = ggml_cast(ctx0, ggml_reshape_1d(ctx0, pos_f, n_sub), GGML_TYPE_I32);
                    ggml_tensor * ik_2d = ggml_view_2d(ctx0, ik, n_idx_embd, n_comp, ik->nb[2], 0);
                    ggml_tensor * ik_sub = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, ik_2d, pos_i), n_idx_embd, 1, n_sub, 1);
                    ggml_tensor * m_1d  = ggml_reshape_2d(ctx0, ggml_cont(ctx0, rows(ci.kq_mask)), 1, n_comp);
                    ggml_tensor * m_sub = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, m_1d, pos_i), n_sub, 1, 1, 1);
                    if (m_sub->type != GGML_TYPE_F16) { m_sub = ggml_cast(ctx0, m_sub, GGML_TYPE_F16); }
                    ggml_tensor * score_sub = ggml_lightning_indexer(ctx0, iq, ik_sub, iw, m_sub);
                    cb(score_sub, "idx_score_2stage", il);
                    ggml_tensor * local_tk = ggml_top_k(ctx0, score_sub, std::min<int64_t>(n_sub, hparams.indexer_top_k));
                    ggml_tensor * pos_tbl  = ggml_reshape_2d(ctx0, ggml_reshape_1d(ctx0, pos_f, n_sub), 1, n_sub);
                    ggml_tensor * glob_tk  = ggml_cast(ctx0, ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, pos_tbl, ggml_reshape_1d(ctx0, local_tk, local_tk->ne[0])), local_tk->ne[0], 1, 1, 1), GGML_TYPE_I32);
                    parts_top_k.push_back(glob_tk);
                    continue;
                }
                ggml_tensor * score = nullptr;
                if (fused_idx) {
                    score = ggml_lightning_indexer(ctx0, iq, ik, iw, ci.kq_mask);
                } else {
                    ggml_tensor * iqc = ggml_view_4d(ctx0, iq, iq->ne[0], iq->ne[1], nc, n_stream, iq->nb[1], iq->nb[2], iq->nb[3], t0*iq->nb[2]);

                    ggml_tensor * kq = ggml_mul_mat(ctx0, ik_p, ggml_permute(ctx0, iqc, 0, 2, 1, 3));
                    kq = ggml_cont(ctx0, ggml_permute(ctx0, kq, 2, 1, 0, 3));
                    score = ggml_sum_rows(ctx0, ggml_mul(ctx0, ggml_relu(ctx0, kq), rows(iw)));
                    ggml_tensor * mask  = rows(ci.kq_mask);
                    score = ggml_add(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, score, 2, 1, 0, 3)),
                            mask->type == GGML_TYPE_F32 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F32));
                }
                cb(score, "idx_score", il);

                if (pick_blk) {
                    // best position per block, pin the newest block, keep the top blocks
                    ggml_tensor * s2 = ggml_reshape_2d(ctx0, score, n_comp, nc*n_stream);
                    if (n_blk*bs != n_comp) {
                        s2 = ggml_concat(ctx0, s2, ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_blk*bs - n_comp, nc*n_stream), -INFINITY), 0);
                    }
                    ggml_tensor * bmax = ggml_pool_1d(ctx0, s2, GGML_OP_POOL_MAX, bs, bs, 0);
                    bmax = ggml_add(ctx0, ggml_reshape_4d(ctx0, bmax, n_blk, nc, 1, n_stream), rows(cand_pin));
                    cb(bmax, "cand_block_score", il);
                    parts_sel.push_back(ggml_top_k(ctx0, bmax, std::min<int64_t>(hparams.dsv41_cand_topk_blocks, n_blk)));
                } else if (use_blk) {
                    // own scores, restricted to the source's candidate blocks: 0 inside them, -inf elsewhere
                    ggml_tensor * bsel = ggml_cont(ctx0, rows(cand_sel));
                    const int64_t k_b = bsel->ne[0];
                    ggml_tensor * zeros = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, k_b, nc*n_stream, 1), 0.0f);
                    if (n_blk*bs == n_comp && ggml_is_contiguous(score)) {
                        // add the per-block mask with broadcast, in place: no [n_comp, tokens] mask tensor
                        // fill a computed node, not a new leaf: a leaf stays allocated for the whole graph
                        ggml_tensor * bm = ggml_cont(ctx0, ggml_view_3d(ctx0, score, 1, n_blk, nc*n_stream, bs*ggml_element_size(score), score->nb[1], 0));
                        bm = ggml_fill(ctx0, bm, -INFINITY);
                        bm = ggml_set_rows(ctx0, bm, zeros, ggml_reshape_3d(ctx0, bsel, k_b, nc*n_stream, 1));
                        bm = ggml_reshape_4d(ctx0, bm, 1, n_blk, nc, n_stream);
                        cb(bm, "cand_mask", il);
                        score = ggml_add(ctx0, ggml_reshape_4d(ctx0, score, bs, n_blk, nc, n_stream), bm);
                        score = ggml_reshape_4d(ctx0, score, n_comp, nc, 1, n_stream);
                    } else {
                        ggml_tensor * bm = ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, n_blk, nc*n_stream, 1), -INFINITY);
                        bm = ggml_set_rows(ctx0, bm, zeros, ggml_reshape_3d(ctx0, bsel, k_b, nc*n_stream, 1));
                        bm = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, bm, bs, n_blk, nc*n_stream, 1), bs*n_blk, nc*n_stream);
                        bm = ggml_reshape_4d(ctx0, ggml_cont(ctx0, ggml_view_2d(ctx0, bm, n_comp, nc*n_stream, bm->nb[1], 0)), n_comp, nc, 1, n_stream);
                        cb(bm, "cand_mask", il);
                        score = ggml_add(ctx0, score, bm);
                    }
                }

                parts_top_k.push_back(ggml_top_k(ctx0, score, std::min<int64_t>(n_comp, hparams.indexer_top_k)));
            }

            const auto join = [&](std::vector<ggml_tensor *> v) {
                while (v.size() > 1) {
                    std::vector<ggml_tensor *> w;
                    for (size_t i = 0; i < v.size(); i += 2) {
                        w.push_back(i + 1 < v.size() ? ggml_concat(ctx0, v[i], v[i + 1], 1) : v[i]);
                    }
                    v.swap(w);
                }
                return v[0];
            };
            if (pick_blk) {
                cand_sel    = join(parts_sel);
                cand_n_comp = n_comp;
                // compute it here: else the scores of this layer stay allocated until the first consumer layer
                ggml_build_forward_expand(gf, cand_sel);
            }
            top_k = ggml_cont(ctx0, join(parts_top_k));
            cb(top_k, "idx_top_k", il);
            topk_of[il] = top_k;
        }
        GGML_ASSERT(top_k && "DeepSeek-V4.1: top-k source layer produced no top-k");

        // a quantized K cache stores the window Hadamard-rotated (as build_raw_attention)
        ggml_tensor * k_rot = inp_attn->self_k_rot[il];
        if (k_rot) {
            q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
            kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
        }
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, kv);
        ggml_build_forward_expand(gf, inp_attn->mctx->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));

        ggml_tensor * raw_k    = inp_attn->mctx->get_k(ctx0, il);
        ggml_tensor * raw_mask = inp_attn->self_attn_mask.raw;

        const int32_t topk_src = hparams.dsv41_topk_src[il];
        const int64_t k_sel    = top_k->ne[0];
        const int64_t n_raw    = raw_k->ne[2];

        // i523: Pillar A 100%-lossless DSA shared-KV fast path (eliminates 38x raw_k repeat_4d / doubling concats,
        // 8x argsort, and 16x comp_k expansion when n_comp <= LLAMA_DSV41_DENSE_MAX_COMP; default 1024 = 2 * k_sel,
        // covering N_ctx<=2048 CSA L2..19 and N_ctx<=1024 HCA L20..39; set 0 to restore upstream gather).
        static const int64_t dense_max_comp = [] {
            const char * v = getenv("LLAMA_DSV41_DENSE_MAX_COMP");
            return (v != nullptr && *v != '\0') ? std::max<int64_t>(0, atoll(v)) : INT64_C(1024);
        }();
        const bool dense_shared_kv = (n_stream == 1 && nt > 1 && n_comp <= dense_max_comp);
        // few queries per stream: attend over [window | top-k rows of the query], one FA stream per query; same keys and mask as dense, different key order
        const bool gather = !dense_shared_kv && sparse && cparams.flash_attn && raw_mask->type == GGML_TYPE_F16 && ci.kq_mask->type == GGML_TYPE_F16 &&
                ((n_stream == 1 && nt <= 32) || nt == n_stream);

        if (gather) {
            // ggml_top_k returns the rows in no fixed order and FA sums the keys in that order: sort them so the result is deterministic
            ggml_tensor *& sel = gather_sel_of[topk_src];
            if (!sel) {
                GGML_ASSERT(n_comp <= (INT64_C(1) << 24)); // row ids are exact in F32
                ggml_tensor * ids = ggml_reshape_2d(ctx0, top_k, k_sel, nt);
                ggml_tensor * ord = ggml_argsort(ctx0, ggml_cast(ctx0, ids, GGML_TYPE_F32), GGML_SORT_ORDER_ASC);
                sel = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ids, 1, k_sel, nt), ord), k_sel, nt);
                cb(sel, "comp_top_k_sorted", il);
            }

            // built once per (storage, top-k) pair
            ggml_tensor *& comp_k = gather_k_of[{rd, topk_src}];
            if (!comp_k) {
                if (n_stream == 1) {
                    ggml_tensor * src_rows = ggml_view_3d(ctx0, comp_all, n_embd_head, n_comp, 1, comp_all->nb[2], comp_all->nb[3], 0);
                    comp_k = ggml_get_rows(ctx0, src_rows, ggml_reshape_1d(ctx0, sel, k_sel*nt));
                } else {
                    ggml_tensor * src_rows = ggml_view_3d(ctx0, comp_all, n_embd_head, n_comp, n_stream, comp_all->nb[2], comp_all->nb[3], 0);
                    comp_k = ggml_get_rows(ctx0, src_rows, sel);
                }
                comp_k = ggml_reshape_4d(ctx0, comp_k, n_embd_head, 1, k_sel, nt); // F32 (get_rows dequantizes)
                if (k_rot) {
                    // quantized K cache: the window is stored rotated, the compressed rows are not
                    comp_k = llama_mul_mat_hadamard(ctx0, comp_k, k_rot);
                }
                if (comp_k->type != raw_k->type) {
                    comp_k = ggml_cast(ctx0, comp_k, raw_k->type); // exact: rows are raw_k->type values
                }
                cb(comp_k, "comp_k_sel", il);
            }

            if (n_stream == 1 && nt > 1) {
                if (ggml_is_quantized(raw_k->type)) {
                    // no REPEAT kernel for quantized types: byte-exact copies by doubling concats
                    ggml_tensor * rep = nullptr;
                    ggml_tensor * pw  = raw_k;
                    for (int64_t n = nt; n > 0; n >>= 1) {
                        if (n & 1) {
                            rep = rep ? ggml_concat(ctx0, rep, pw, 3) : pw;
                        }
                        if (n > 1) {
                            pw = ggml_concat(ctx0, pw, pw, 3);
                        }
                    }
                    raw_k = rep;
                } else {
                    raw_k = ggml_repeat_4d(ctx0, raw_k, n_embd_head, 1, n_raw, nt);
                }
            }
            ggml_tensor * k_all = ggml_concat(ctx0, raw_k, comp_k, 2);

            // window mask, then the comp mask at the selected rows (-inf where top-k picked an invisible row); one per top-k source
            ggml_tensor *& kq_mask = gather_mask_of[topk_src];
            if (!kq_mask) {
                ggml_tensor * sel_mask = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, ci.kq_mask, 1, n_comp, nt), sel);
                sel_mask = ggml_cast(ctx0, ggml_reshape_4d(ctx0, sel_mask, k_sel, 1, 1, nt), GGML_TYPE_F16);
                kq_mask = ggml_concat(ctx0, ggml_reshape_4d(ctx0, raw_mask, raw_mask->ne[0], 1, 1, nt), sel_mask, 0);
                cb(kq_mask, "comp_kq_mask_sel", il);
            }

            out = build_attn_mha(q, k_all, k_all, kq_mask, nullptr, nullptr, nullptr, layer.attn_sinks, nullptr, 0, kq_scale, il);
        } else {
            // dense attention over [window | all compressed rows], selection applied as a mask
            // i523: cache comp_k per KV source (38x -> 4x) and kq_mask per top-k source (38x -> 8x)
            // using disjoint negative sentinel keys in existing gather_k_of / gather_mask_of maps (no header edits).
            ggml_tensor *& comp_k = gather_k_of[{rd, k_rot ? -2 : -1}];
            if (!comp_k) {
                comp_k = ggml_view_4d(ctx0, comp_all, n_embd_head, 1, n_comp, n_stream,
                        comp_all->nb[1], comp_all->nb[2], comp_all->nb[3], 0);
                if (k_rot) {
                    // compressed rows are stored unrotated: rotate in F32, then cast to the cache type
                    comp_k = comp_k->type != GGML_TYPE_F32 ? ggml_cast(ctx0, comp_k, GGML_TYPE_F32) : ggml_cont(ctx0, comp_k);
                    comp_k = llama_mul_mat_hadamard(ctx0, comp_k, k_rot);
                    if (comp_k->type != raw_k->type) {
                        comp_k = ggml_cast(ctx0, comp_k, raw_k->type);
                    }
                } else if (ggml_is_quantized(comp_k->type)) {
                    // quantized cache without rotation (LLAMA_ATTN_ROT_DISABLE=1): via F32 for the same reason
                    comp_k = ggml_cast(ctx0, ggml_cast(ctx0, comp_k, GGML_TYPE_F32), raw_k->type);
                } else {
                    comp_k = comp_k->type != raw_k->type ? ggml_cast(ctx0, comp_k, raw_k->type) : ggml_cont(ctx0, comp_k);
                }
                cb(comp_k, "comp_k", il);
            }
            ggml_tensor * k_all = ggml_concat(ctx0, raw_k, comp_k, 2);

            ggml_tensor *& kq_mask = gather_mask_of[-(topk_src + 1)];
            if (!kq_mask) {
                ggml_tensor * sel_mask = build_top_k_mask(ci.kq_mask, top_k, "comp_top_k_mask", il);
                kq_mask = ggml_concat(ctx0, raw_mask, sel_mask, 0);
                cb(kq_mask, "comp_kq_mask", il);
            }

            // at most window + top-k visible columns per query: lets CUDA FA gather only those
            const int64_t n_kv_max = sparse ? std::min<int64_t>(raw_mask->ne[0], hparams.n_swa) + k_sel : 0;
            out = build_attn_mha(q, k_all, k_all, kq_mask, nullptr, nullptr, nullptr, layer.attn_sinks, nullptr, n_kv_max, kq_scale, il);
        }
        if (k_rot) {
            out = llama_mul_mat_hadamard(ctx0, out, k_rot);
        }
        cb(out, "attn_comp", il);
    }

    out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, nt);
    out = ggml_rope_ext_back(ctx0, out, inp_pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig_l,
            freq_base_l, freq_scale_l, ext_factor_l, attn_factor_l, beta_fast_l, beta_slow_l);
    out = ggml_rope_set_offset(out, n_embd_head_nope);
    cb(out, "attn_derope", il);

    out = ggml_permute(ctx0, ggml_reshape_3d(ctx0, out, n_head/n_groups*n_embd_head, n_groups, nt), 0, 2, 1, 3);
    // i465/i503 (P0 #1 1214 parity): truly opt-in (default OFF) exact 32-block ue8m0 FP8 E4M3 rounding of `o` before `wo_a`.
    // dsv41_env_on() returned true when unset, inserting 40 CPU ggml_map_custom1 splits/graph (CPU=42->82, GPU=82->122),
    // 8.28-9.82 ms/graph backend-1 fallback sync (27.6-46.9 ms/step gpu.drain, 45-87 ms/step wait_pref), 69 ms/compute prefill
    // fallback sync, and breaking DEFER_CPU=4 S_gpu_moe || S_cpu_moe overlap on all 40 layers.
    static const bool o_fp8_round = [] {
        const char * v = getenv("LLAMA_DSV41_O_FP8_ROUND");
        return v != nullptr && atoi(v) != 0;
    }();
    if (o_fp8_round) {
        out = ggml_cont(ctx0, out);
        out = ggml_map_custom1(ctx0, out,
            [](struct ggml_tensor * dst, const struct ggml_tensor * src, int ith, int nth, void * /*userdata*/) {
                const int64_t ne0 = src->ne[0];
                const int64_t nrows = ggml_nrows(src);
                const int64_t r0 = (nrows * ith) / nth;
                const int64_t r1 = (nrows * (ith + 1)) / nth;
                for (int64_t r = r0; r < r1; ++r) {
                    const float * s = (const float *) ((const char *) src->data + r * src->nb[1]);
                    float       * d = (float *)       ((char *)       dst->data + r * dst->nb[1]);
                    for (int64_t i = 0; i < ne0; i += 32) {
                        const int64_t blk = std::min<int64_t>(32, ne0 - i);
                        float amax = 0.0f;
                        for (int64_t j = 0; j < blk; ++j) {
                            amax = std::max(amax, std::fabs(s[i + j]));
                        }
                        if (amax <= 0.0f) {
                            for (int64_t j = 0; j < blk; ++j) { d[i + j] = 0.0f; }
                            continue;
                        }
                        // ue8m0 power-of-two scale: ceil(log2(amax / 448.0f))
                        const float raw_scale = amax / 448.0f;
                        int exp2 = 0;
                        const float frac = std::frexp(raw_scale, &exp2);
                        const int ue8m0_exp = (frac > 0.5f) ? exp2 : (exp2 - 1);
                        const float scale = std::ldexp(1.0f, ue8m0_exp);
                        const float inv_scale = 1.0f / scale;
                        for (int64_t j = 0; j < blk; ++j) {
                            float v = s[i + j] * inv_scale;
                            const float sgn = v < 0.0f ? -1.0f : 1.0f;
                            float av = std::min(std::fabs(v), 448.0f);
                            if (av < (1.0f / 512.0f)) {
                                av = std::round(av * 512.0f) * (1.0f / 512.0f);
                            } else {
                                int e = 0;
                                float m = std::frexp(av, &e); // m in [0.5, 1.0)
                                // E4M3 has 3 mantissa bits (step = 1/16 in [0.5, 1.0))
                                float mq = std::round(m * 16.0f) * (1.0f / 16.0f);
                                av = std::ldexp(mq, e);
                                if (av > 448.0f) { av = 448.0f; }
                            }
                            d[i + j] = sgn * av * scale;
                        }
                    }
                }
            }, GGML_N_TASKS_MAX, nullptr);
        cb(out, "attn_o_fp8_round", il);
    }
    ggml_tensor * oa = build_lora_mm(layer.wo_a, out);
    cb(oa, "attn_wo_a", il);
    oa = ggml_cont_2d(ctx0, ggml_permute(ctx0, oa, 0, 2, 1, 3), o_lora_rank*n_groups, nt);

    out = build_lora_mm(layer.wo_b, oa);
    cb(out, "attn_out", il);

    return out;
}

llama_model_deepseek41::graph::graph(const llm_graph_params & params) :
    llama_model_deepseek4::graph(params, no_build{}) {
    const auto & model = static_cast<const llama_model_deepseek41 &>(this->model);

    static const bool sparse_env = dsv41_env_on("LLAMA_DSV41_SPARSE");
    sparse = sparse_env;

    topk_of.assign(n_layer, nullptr);
    comp_row_of.assign(n_layer, nullptr);

    ggml_tensor * cur;

    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    const bool ced_cone_taper = !cparams.ced_encoder_only && cparams.ced_max_layer >= 20 && cparams.ced_max_layer < n_layer - 1;
    ggml_tensor * inp_out_ids = (cparams.ced_encoder_only || ced_cone_taper) ? nullptr : build_inp_out_ids();
    llm_graph_input_dsv4 * inp_dsv4 = build_inp_dsv4();
    ggml_build_forward_expand(gf, inp_dsv4->get_raw()->self_attn_mask.raw);

    auto inp41 = std::make_unique<llm_graph_input_dsv41>(model, inp_dsv4->mctx);
    // embedding input has no token ids: it skips Engram, like the reference's masked (image) positions
    std::vector<ggml_tensor *> engram_rows;
    std::vector<ggml_tensor *> engram_bufs;
    for (int il = 0; ubatch.token && hparams.ple_n_heads > 0 && il < n_layer; ++il) {
        if (!hparams.is_ple(il)) {
            continue;
        }
        if (model.engram_reader || model.per_layer_tok_embd == nullptr) {
            ggml_tensor * buf = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, (int64_t) hparams.ple_head_dim * hparams.ple_n_heads, n_tokens);
            ggml_set_name(buf, ("engram_buf-" + std::to_string(il)).c_str());
            ggml_set_input(buf);
            inp41->engram_bufs.push_back(buf);
            engram_bufs.push_back(buf);
        } else {
            ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) hparams.ple_n_heads*n_tokens);
            ggml_set_name(ids, ("engram_ids-" + std::to_string(il)).c_str());
            ggml_set_input(ids);
            inp41->engram_ids.push_back(ids);

            ggml_tensor * rows = ggml_get_rows(ctx0, model.per_layer_tok_embd, ids);
            rows = ggml_reshape_2d(ctx0, rows, hparams.ple_head_dim*hparams.ple_n_heads, n_tokens);
            cb(rows, "engram_rows", il);
            ggml_build_forward_expand(gf, rows);
            engram_rows.push_back(rows);
        }
    }
    ggml_tensor * engram_keep = nullptr;
    if (hparams.ple_n_heads > 0 && ubatch.token && ubatch.embd) {
        engram_keep = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
        ggml_set_input(engram_keep);
        ggml_set_name(engram_keep, "engram_keep");
        inp41->engram_keep = engram_keep;
    }
    // i524: skip dead candidate-block selection (L20 pick_blk + L24/28/32/36 use_blk) when all blocks fit inside
    // dsv41_cand_topk_blocks * dsv41_cand_block_size (2048 * 8 = 16384 compressed rows); keep cand_pin null so no unused input.
    static const bool skip_dead_cand = [] {
        const char * v = getenv("LLAMA_DSV41_SKIP_DEAD_CAND");
        return v == nullptr || *v == '\0' || atoi(v) != 0;
    }();
    ggml_tensor * cand_pin = nullptr;
    if (hparams.dsv41_cand_src >= 0 && (!cparams.ced_encoder_only || hparams.dsv41_cand_src < 20)) {
        inp41->cand_csa = hparams.dsv4_compress_ratios[hparams.dsv41_cand_src] == 2;
        const auto & ci = inp41->cand_csa ? inp_dsv4->get_csa() : inp_dsv4->get_hca();
        const int64_t bs = hparams.dsv41_cand_block_size;
        const int64_t max_cand_comp = (int64_t) hparams.dsv41_cand_topk_blocks * bs;
        if (ci.kq_mask && (!skip_dead_cand || ci.kq_mask->ne[0] > max_cand_comp)) {
            cand_pin = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, (ci.kq_mask->ne[0] + bs - 1)/bs, ci.kq_mask->ne[1], 1, ci.kq_mask->ne[3]);
            ggml_set_input(cand_pin);
            ggml_set_name(cand_pin, "cand_pin");
            inp41->cand_pin = cand_pin;
        }
    }
    res->add_input(std::move(inp41));

    const int64_t hc = hparams.dsv4_hc_mult;
    ggml_tensor * inpL = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    // single-pass mHC: the pre-mix used to collapse the stream lags one sublayer
    ggml_tensor * pre_prev = nullptr;
    ggml_tensor * engram_dep = ggml_view_1d(ctx0, inp, 1, 0);
    std::vector<ggml_tensor *> engram_all_rows;

    // i370.1 + i432.5 + i504 (mHC-exact Multi-Layer Async CPU-GPU Expert Deferral FIFO Ring):
    // Decoupled from i492's reverted PCIE_COEXEC DDR4 contention; o_fp8_round is now OFF (CPU=42).
    // Default depth=1 (matches validated DEFER_CPU=4); LLAMA_MOE_DEFER_DEPTH=2 overlaps 2 GPU layers.
    static const int32_t defer_depth = [] {
        const char * v = getenv("LLAMA_MOE_DEFER_DEPTH");
        return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 1, 2) : 1;
    }();
    std::deque<std::pair<ggml_tensor *, ggml_tensor *>> deferred_cpu_q;

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        const int e = model.engram_index(il);
        if (e >= 0) {
            if (!engram_bufs.empty()) {
                if (model.engram_reader && model.engram_reader->slacktier_split && engram_bufs.size() > 1) {
                    const int64_t ple_dim = (int64_t) hparams.ple_head_dim * hparams.ple_n_heads;
                    ggml_tensor * mod_buf = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, ple_dim, n_tokens);
                    ggml_set_name(mod_buf, ("engram_mod_buf-" + std::to_string(il)).c_str());
                    ggml_set_input(mod_buf);
                    ggml_tensor * rows_mod = ggml_map_custom2(
                        ctx0, mod_buf, engram_dep, dsv41_engram_wait_op, 1, &model.engram_wait_args[e]);
                    cb(rows_mod, "engram_rows", il);
                    ggml_build_forward_expand(gf, rows_mod);
                    engram_dep = rows_mod;
                    inpL = build_engram(model, inpL, rows_mod, engram_keep, il);
                    cb(inpL, "engram_out", il);
                } else {
                    if (engram_all_rows.empty()) {
                        const int64_t ple_dim = (int64_t) hparams.ple_head_dim * hparams.ple_n_heads;
                        ggml_tensor * all_buf = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, ple_dim, n_tokens, (int64_t) engram_bufs.size());
                        ggml_set_name(all_buf, "engram_all_buf");
                        ggml_set_input(all_buf);
                        ggml_tensor * rows_all = ggml_map_custom2(
                            ctx0, all_buf, engram_dep, dsv41_engram_wait_all_op, 1, &model.engram_wait_args[0]);
                        cb(rows_all, "engram_rows_all", il);
                        ggml_build_forward_expand(gf, rows_all);
                        engram_all_rows.resize(engram_bufs.size(), nullptr);
                        for (size_t m = 0; m < engram_bufs.size(); ++m) {
                            engram_all_rows[m] = ggml_view_2d(ctx0, rows_all, ple_dim, n_tokens, rows_all->nb[1], m * rows_all->nb[2]);
                            cb(engram_all_rows[m], "engram_rows", il);
                        }
                        engram_dep = rows_all;
                    }
                    inpL = build_engram(model, inpL, engram_all_rows[e], engram_keep, il);
                    cb(inpL, "engram_out", il);
                }
            } else if (!engram_rows.empty()) {
                inpL = build_engram(model, inpL, engram_rows[e], engram_keep, il);
                cb(inpL, "engram_out", il);
            }
        }

        if (cparams.ced_encoder_only && il == 20 && n_layer == 40 && hparams.dsv4_compress_ratios[il] == 1) {
            // i284: Decoder L20 projects global kv_hca + hca_state directly from L19's H_19; skip L20..39 attention & MoE.
            const auto & ci         = inp_dsv4->get_hca();
            const auto * comp_ctx   = inp_dsv4->mctx->get_hca();
            const auto * comp_state = inp_dsv4->mctx->get_hca_state();
            if (hparams.dsv41_kv_src[il] == il && ci.state_pos) {
                cur = pre_prev ? build_hc_pre(inpL, pre_prev, il)
                               : ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, n_tokens, inpL->nb[2], 0));
                cb(cur, "hc_attn_pre", il);
                cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
                cb(cur, "attn_norm", il);

                const int64_t n_embd_head      = hparams.n_embd_head_k();
                const int64_t n_embd_head_rope = hparams.n_rot();
                const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
                const int64_t n_idx_embd       = hparams.indexer_head_size;
                const float   freq_scale_l     = freq_scale;
                const float   attn_factor_l    = dsv4_rope_attn_factor(freq_scale_l, ext_factor);
                const auto hca_rope = [&](ggml_tensor * t, ggml_tensor * pos, int64_t n_nope) {
                    t = ggml_rope_ext(ctx0, t, pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig,
                            hparams.dsv4_compress_rope_base, freq_scale_l, ext_factor, attn_factor_l, beta_fast, beta_slow);
                    return ggml_rope_set_offset(t, n_nope);
                };

                ggml_tensor * state_kv       = build_lora_mm(layer.attn_comp_wkv, cur);
                ggml_tensor * state_score    = ggml_fill(ctx0, state_kv, 0.0f);
                ggml_tensor * restored_kv    = comp_state->get_kv_all(ctx0, il);
                ggml_tensor * restored_score = comp_state->get_score_all(ctx0, il);
                if (ci.state_restore_src_idxs && ci.state_restore_dst_idxs) {
                    restored_kv    = comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, restored_kv,    ci.state_restore_src_idxs), ci.state_restore_dst_idxs, il);
                    restored_score = comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, restored_score, ci.state_restore_src_idxs), ci.state_restore_dst_idxs, il);
                    ggml_build_forward_expand(gf, restored_kv);
                    ggml_build_forward_expand(gf, restored_score);
                }
                if (ci.state_write_idxs) {
                    const int64_t n_blocks = ci.state_write_pos->ne[0];
                    const int64_t n_state  = comp_state->get_n_rows();
                    GGML_ASSERT(ci.state_read_idxs->ne[0] == n_blocks);
                    ggml_tensor * src_kv    = ggml_concat(ctx0, ggml_view_2d(ctx0, restored_kv,    restored_kv->ne[0],    n_state, restored_kv->nb[1],    0), state_kv,    1);
                    ggml_tensor * src_score = ggml_concat(ctx0, ggml_view_2d(ctx0, restored_score, restored_score->ne[0], n_state, restored_score->nb[1], 0), state_score, 1);
                    ggml_tensor * v = ggml_get_rows(ctx0, src_kv,    ci.state_read_idxs);
                    ggml_tensor * s = ggml_get_rows(ctx0, src_score, ci.state_read_idxs);
                    v = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, v, n_embd_head, 1, n_blocks), 1, 0, 2, 3));
                    s = ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, s, n_embd_head, 1, n_blocks), 1, 0, 2, 3));
                    ggml_tensor * comp = ggml_sum_rows(ctx0, ggml_mul(ctx0, v, ggml_soft_max(ctx0, s)));
                    comp = ggml_cont(ctx0, ggml_permute(ctx0, comp, 1, 0, 2, 3));
                    comp = build_norm(comp, layer.attn_comp_norm, nullptr, LLM_NORM_RMS, il);
                    cb(comp, "comp_latent", il);
                    ggml_tensor * ik = build_norm(build_lora_mm(layer.indexer_attn_k, comp), layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
                    ik   = hca_rope(ik,   ci.state_write_pos, n_idx_embd - n_embd_head_rope);
                    comp = hca_rope(comp, ci.state_write_pos, n_embd_head_nope);
                    ggml_tensor * row = ggml_concat(ctx0, comp, ik, 0);
                    ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, row, ci.state_write_idxs, il));
                    comp_row_of[il] = row;
                    for (int ml = il + 1; ml < n_layer; ++ml) {
                        if (inp_dsv4->mctx->get_comp_read_layer(ml) == ml && hparams.dsv41_kv_src[ml] == il) {
                            ggml_build_forward_expand(gf, comp_ctx->cpy_k(ctx0, row, ci.state_write_idxs, ml));
                        }
                    }
                }
                if (ci.state_snapshot_src_idxs && ci.state_snapshot_dst_idxs) {
                    const bool single_stream_snap = (comp_state->get_n_stream() == 1);
                    ggml_tensor * snap_base_kv    = single_stream_snap ? ggml_view_2d(ctx0, restored_kv,    restored_kv->ne[0],    comp_state->get_n_rows(), restored_kv->nb[1],    0) : restored_kv;
                    ggml_tensor * snap_base_score = single_stream_snap ? ggml_view_2d(ctx0, restored_score, restored_score->ne[0], comp_state->get_n_rows(), restored_score->nb[1], 0) : restored_score;
                    ggml_tensor * snap_kv    = ggml_concat(ctx0, snap_base_kv,    state_kv,    1);
                    ggml_tensor * snap_score = ggml_concat(ctx0, snap_base_score, state_score, 1);
                    ggml_build_forward_expand(gf, comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, snap_kv,    ci.state_snapshot_src_idxs), ci.state_snapshot_dst_idxs, il));
                    ggml_build_forward_expand(gf, comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, snap_score, ci.state_snapshot_src_idxs), ci.state_snapshot_dst_idxs, il));
                }
                if (ci.state_persist_src_idxs && ci.state_persist_dst_idxs) {
                    ggml_build_forward_expand(gf, comp_state->cpy_kv   (ctx0, ggml_get_rows(ctx0, state_kv,    ci.state_persist_src_idxs), ci.state_persist_dst_idxs, il));
                    ggml_build_forward_expand(gf, comp_state->cpy_score(ctx0, ggml_get_rows(ctx0, state_score, ci.state_persist_src_idxs), ci.state_persist_dst_idxs, il));
                }
            }
            return;
        }

        // DSpark target features: mean over the hc copies of the layer input
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = build_hc_mean(inpL);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        ggml_tensor * residual = inpL;
        const hc_mixes attn_mix = build_hc_mixes(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);
        ggml_build_forward_expand(gf, attn_mix.post);
        ggml_build_forward_expand(gf, attn_mix.comb);
        ggml_build_forward_expand(gf, attn_mix.pre);

        // the first layer's attention collapses with the identity pre-mix: copy 0
        cur = pre_prev ? build_hc_pre(inpL, pre_prev, il) : ggml_cont(ctx0, ggml_view_2d(ctx0, inpL, n_embd, n_tokens, inpL->nb[2], 0));
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention41(model, inp_dsv4, cur, inp_pos, cand_pin, il);

        inpL = build_hc_post(cur, residual, attn_mix.post, attn_mix.comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;
        const hc_mixes ffn_mix = build_hc_mixes(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        pre_prev = ffn_mix.pre;

        cur = build_hc_pre(inpL, attn_mix.pre, il);
        cb(cur, "hc_ffn_pre", il);

        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, ffn_mix.post);
        ggml_build_forward_expand(gf, ffn_mix.comb);
        ggml_build_forward_expand(gf, ffn_mix.pre);

        cur = build_norm(cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, cur);
        cb(logits, "ffn_moe_logits", il);

        // image (embedding) tokens use the vision router bias, as DeepSeek-V4
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;
        if (ubatch.embd != nullptr && layer.ffn_exp_probs_b_vl) {
            exp_probs_b = layer.ffn_exp_probs_b_vl;
        }

        // i271: Exact-Anchor CPU/GPU overlap — build ffn_shexp first and expand right after cached GPU experts in build_experts
        // so the GPU runs experts_gpu + ffn_shexp concurrently with multi-NUMA host RAM / CPU misses (all Super-Graph layers stay untouched).
        ggml_tensor * shexp_early = nullptr;
        if (moe_cache != nullptr && layer.ffn_up_shexp != nullptr && moe_cache->shexp_early(n_tokens, il)) {
            shexp_early = build_ffn(cur,
                    layer.ffn_up_shexp, nullptr,
                    layer.ffn_gate_shexp, nullptr,
                    layer.ffn_down_shexp, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(shexp_early, "ffn_shexp", il);
            moe_cache->set_early(shexp_early);
        }

        // the reference normalizes only when it routes to more than one expert
        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm && hparams.n_expert_used() > 1,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il, logits);
        cb(moe_out, "ffn_moe_out", il);

        ggml_tensor * ffn_shexp = shexp_early;
        if (ffn_shexp != nullptr) {
            moe_cache->set_early(nullptr);
        } else {
            ffn_shexp = build_ffn(cur,
                    layer.ffn_up_shexp, nullptr,
                    layer.ffn_gate_shexp, nullptr,
                    layer.ffn_down_shexp, nullptr,
                    nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(ffn_shexp, "ffn_shexp", il);
        }

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_mix.post, ffn_mix.comb, il);
        auto flush_one_deferred = [&]() {
            ggml_tensor * d_sum  = deferred_cpu_q.front().first;
            ggml_tensor * d_post = deferred_cpu_q.front().second;
            deferred_cpu_q.pop_front();
            ggml_tensor * def_rep = ggml_repeat_4d(ctx0,
                ggml_reshape_3d(ctx0, d_sum, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
            ggml_tensor * def_4s = ggml_mul(ctx0, def_rep,
                ggml_reshape_3d(ctx0, d_post, 1, hc, n_tokens));
            inpL = ggml_add(ctx0, inpL, def_4s);
        };
        // i505.1: Expand S_cpu_moe(il) BEFORE flush_one_deferred(il-1) so ggml_backend_sched
        // closes GPU split(il) [attn(il)+S_gpu_moe(il)+hc_post(il)] BEFORE def_sum(il-1) is read!
        // Previously flush_one_deferred ran before S_cpu_moe(il), merging ADD(def_sum(il-1)) into
        // next_sp and causing sync_dep=43/43 (enq=0)! Now GPU split(il) has ZERO dependency on
        // def_sum(il-1), unlocking true S_gpu_attn(il)+S_gpu_moe(il) || S_cpu_moe(il-1) overlap!
        if (moe_cache != nullptr) {
            ggml_tensor * def_sum = nullptr;
            ggml_tensor * def_w   = nullptr;
            if (moe_cache->take_deferred_cpu_info(def_sum, def_w)) {
                ggml_build_forward_expand(gf, def_sum);
                deferred_cpu_q.push_back({ def_sum, ffn_mix.post });
            }
        }
        if ((int32_t) deferred_cpu_q.size() > defer_depth) {
            flush_one_deferred();
        }
        // i504: Drain any remaining deferred CPU residuals (incl. DEFER_CPU=5 L38) before build_hc_pre()
        if (il >= n_layer - 1 || (ced_cone_taper && il == cparams.ced_max_layer)) {
            while (!deferred_cpu_q.empty()) {
                flush_one_deferred();
            }
            if (ced_cone_taper && il == cparams.ced_max_layer) {
                return;
            }
        }
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_out", il);
        if (!engram_bufs.empty() && e < 0 && il + 1 < n_layer && model.engram_index(il + 1) >= 0) {
            engram_dep = ggml_view_1d(ctx0, inpL, 1, 0);
        }
    }

    // no hc_head: collapse with the last FFN's pre-mix
    if (inp_out_ids) {
        inpL     = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens), inp_out_ids), n_embd, hc, inp_out_ids->ne[0]);
        pre_prev = ggml_get_rows(ctx0, pre_prev, inp_out_ids);
    }
    if (cparams.sink_col >= 0 && cparams.sink_col < n_embd && !cparams.ced_encoder_only && inpL->ne[2] > 0) {
        ggml_tensor * sink = ggml_view_3d(ctx0, inpL,
                1, hc, inpL->ne[2],
                inpL->nb[1], inpL->nb[2],
                (size_t) cparams.sink_col * ggml_element_size(inpL));
        sink = ggml_cont_2d(ctx0, sink, hc, inpL->ne[2]);
        if (sink->type != GGML_TYPE_F32) {
            sink = ggml_cast(ctx0, sink, GGML_TYPE_F32);
        }
        cb(sink, "result_sink", -1);
        res->t_sink = sink;
        ggml_build_forward_expand(gf, sink);
    }
    cur = build_hc_pre(inpL, pre_prev, -1);
    cb(cur, "hc_out", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}
