#include "speculative.h"

#include "chat.h"
#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <queue>
#include <random>
#include <unordered_map>
#include <cinttypes>
#if defined(__x86_64__) && defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__has_include)
#if __has_include(<linux/mempolicy.h>)
#include <linux/mempolicy.h>
#define SPEC_HAVE_LINUX_MEMPOLICY 1
#endif
#endif
#endif

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Batch #6 (i52x, 100% lossless): O(1) GPU-argmax read + AVX2 fallback skipping 1.55 MB llama_token_data alloc/sort in DSpark.
static llama_token spec_fast_greedy_sample(
        common_sampler * smpl,
        llama_context * ctx_dft,
        int32_t idx,
        bool has_backend_chain,
        int32_t n_vocab,
        bool accept_smpl = true) {
    if (has_backend_chain) {
        const llama_token gpu_id = llama_get_sampled_token_ith(ctx_dft, idx);
        if (gpu_id != LLAMA_TOKEN_NULL) {
            return gpu_id;
        }
    }
    const float * lg = llama_get_logits_ith(ctx_dft, idx);
    if (lg != nullptr && n_vocab > 0) {
        int32_t i = 0;
        float best_v = lg[0];
        int32_t best_i = 0;
#if defined(__x86_64__) && defined(__AVX2__)
        if (n_vocab >= 16) {
            __m256 v_max = _mm256_loadu_ps(lg);
            __m256i i_max = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            const __m256i v_step = _mm256_set1_epi32(8);
            __m256i v_idx = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
            for (i = 8; i + 8 <= n_vocab; i += 8) {
                const __m256 v = _mm256_loadu_ps(lg + i);
                const __m256 cmp = _mm256_cmp_ps(v, v_max, _CMP_GT_OQ);
                v_max = _mm256_blendv_ps(v_max, v, cmp);
                i_max = _mm256_blendv_epi8(i_max, v_idx, _mm256_castps_si256(cmp));
                v_idx = _mm256_add_epi32(v_idx, v_step);
            }
            alignas(32) float vals[8];
            alignas(32) int32_t idxs[8];
            _mm256_store_ps(vals, v_max);
            _mm256_store_si256((__m256i *) idxs, i_max);
            best_v = vals[0];
            best_i = idxs[0];
            for (int k = 1; k < 8; ++k) {
                if (vals[k] > best_v || (vals[k] == best_v && idxs[k] < best_i)) {
                    best_v = vals[k];
                    best_i = idxs[k];
                }
            }
        }
#endif
        for (; i < n_vocab; ++i) {
            if (lg[i] > best_v) {
                best_v = lg[i];
                best_i = i;
            }
        }
        return (llama_token) best_i;
    }
    const llama_token id = common_sampler_sample(smpl, ctx_dft, idx, true);
    if (accept_smpl) {
        common_sampler_accept(smpl, id, true);
    }
    return id;
}

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"self-draft",     COMMON_SPECULATIVE_TYPE_SELF_DRAFT}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct dsv41_sam;
struct dsv41_sam_cand {
    int32_t match_len = 0;
    bool    from_session = false;
    std::vector<llama_token> toks;
};
static bool dsv41_sam_query_branch(
        dsv41_sam * sam,
        const llama_token * tail,
        size_t tail_len,
        int32_t max_draft,
        int32_t min_match,
        const llama_vocab * vocab,
        int32_t & match_len_out,
        std::vector<llama_token> & out);
static bool common_speculative_dspark_suffix_extend(
        common_speculative_draft_params & dp,
        const llama_vocab * vocab,
        int32_t extend_cap,
        dsv41_sam * sam,
        int32_t min_match = 4,
        int32_t min_ext = 1,
        bool sync_sam = true);
static bool common_speculative_dspark_suffix_extend_enabled();

struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;
    // i509: Push calibrated per-token survival weights on SAM-skip / SAM-extend steps (fixes stale token_commit_w[])
    virtual void set_sam_commit_weights(int32_t /*n_tok*/, int32_t /*match_len*/, bool /*from_session*/) {}

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    virtual void record_verify(llama_seq_id /*seq_id*/, double /*verify_ms*/, uint16_t /*n_rows*/, uint16_t /*n_accepted*/, const float * /*slot_y*/, size_t /*n_y*/, uint16_t /*n_acc_gate*/ = UINT16_MAX) {}

    virtual void recycle_observe(llama_token /*prev_tok*/, const llama_token * /*next_topk*/, int32_t /*k*/) {}

    virtual void clear_pending_calib(llama_seq_id /*id_seq*/) {}

    virtual void set_burst_active(llama_seq_id /*seq_id*/, bool /*active*/) {}

    // i328: Pre-Pass-2 SAM rollout hook (skips Pass-2 GPU call when SAM already holds exact suffix)
    virtual void set_sam_ext(std::vector<dsv41_sam> * /*sams*/, dsv41_sam * /*session_sam*/, const llama_vocab * /*vocab_tgt*/, int32_t /*extend_cap*/, uint64_t * /*sam_extends_out*/) {}
    // i507: Pending multi-candidate SAM buffer scored by DSpark Pass-1 (eliminates blind skip_l=3 collisions)
    virtual void set_sam_cands(std::vector<std::vector<dsv41_sam_cand>> * /*cands*/) {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;
    std::vector<llama_sampler *>    backend_chains;

    std::vector<common_params_sampling> smpls_cfg;

    bool cross_vocab = false;
    std::vector<llama_tokens> dft_tokens; // per-seq tokens currently resident in ctx_dft KV cache (cross_vocab mode)
    std::vector<bool> dft_logits_valid;   // true when ctx_dft already holds logits for dft_tokens[seq_id].back()
    std::vector<llama_tokens> tgt_prev;   // per-seq target tokens already translated into s_ctx_cached
    std::vector<std::string>  s_ctx_cached;
    std::vector<bool>         mapped_chat_cached;
    struct chat_delim_map {
        std::string tgt_bos;
        std::string tgt_u_open, dft_u_open;
        std::string tgt_s_open, dft_s_open;
        std::string tgt_s2u,    dft_s2u;
        std::string dft_think_close; // auto-probed from d_u2a_no vs d_u2a_th
        std::vector<std::pair<std::string, std::string>> rules; // sorted longest-tgt-first
        bool valid = false;
    } chat_map;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }
        llama_set_draft_mode(ctx_dft, true);

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            cross_vocab = true;
            dft_tokens.resize(n_seq);
            dft_logits_valid.assign(n_seq, false);
            tgt_prev.resize(n_seq);
            s_ctx_cached.resize(n_seq);
            mapped_chat_cached.assign(n_seq, false);
            const char * cm_env = std::getenv("LLAMA_SPEC_CHAT_MAP");
            const bool allow_chat_map = !(cm_env && cm_env[0] == '0');
            if (allow_chat_map) try {
                const auto * mdl_tgt = llama_get_model(ctx_tgt);
                const auto * mdl_dft = llama_get_model(ctx_dft);
                auto tmpl_tgt = common_chat_templates_init(mdl_tgt, "");
                auto tmpl_dft = common_chat_templates_init(mdl_dft, "");
                const auto * vt = llama_model_get_vocab(mdl_tgt);
                const llama_token bos_t = llama_vocab_bos(vt);
                if (bos_t != LLAMA_TOKEN_NULL) {
                    chat_map.tgt_bos = common_token_to_piece(vt, bos_t, /*special=*/ true);
                }
                auto probe = [&](common_chat_templates * tmpls, const std::vector<common_chat_msg> & msgs, bool enable_thinking) {
                    common_chat_templates_inputs in;
                    in.messages        = msgs;
                    in.add_generation_prompt = true;
                    in.enable_thinking = enable_thinking;
                    std::string p = common_chat_templates_apply(tmpls, in).prompt.str();
                    if (!chat_map.tgt_bos.empty() && tmpls == tmpl_tgt.get() && p.rfind(chat_map.tgt_bos, 0) == 0) {
                        p.erase(0, chat_map.tgt_bos.size());
                    }
                    return p;
                };
                auto add_rule = [&](const std::string & from, const std::string & to) {
                    if (from.empty() || from == to) { return; }
                    for (const auto & kv : chat_map.rules) {
                        if (kv.first == from) { return; }
                    }
                    chat_map.rules.emplace_back(from, to);
                };
                auto lcp_str = [](const std::string & a, const std::string & b) {
                    size_t n = std::min(a.size(), b.size());
                    size_t i = 0;
                    while (i < n && a[i] == b[i]) { ++i; }
                    return a.substr(0, i);
                };
                const std::string U1 = "__U1__", A1 = "__A1__", U2 = "__U2__", S1 = "__S1__";
                auto make_msg = [](const char * role, const std::string & content) {
                    common_chat_msg m;
                    m.role = role;
                    m.content = content;
                    return m;
                };
                std::vector<common_chat_msg> m1 = { make_msg("user", U1) };
                auto t_no = probe(tmpl_tgt.get(), m1, false);
                auto t_th = probe(tmpl_tgt.get(), m1, true);
                auto d_no = probe(tmpl_dft.get(), m1, false);
                auto d_th = probe(tmpl_dft.get(), m1, true);
                const size_t pt_no = t_no.find(U1), pt_th = t_th.find(U1);
                const size_t pd_no = d_no.find(U1), pd_th = d_th.find(U1);
                if (pt_no != std::string::npos && pt_th != std::string::npos &&
                    pd_no != std::string::npos && pd_th != std::string::npos) {
                    chat_map.tgt_u_open = t_th.substr(0, pt_th);
                    chat_map.dft_u_open = d_th.substr(0, pd_th);
                    const std::string t_u2a_no = t_no.substr(pt_no + U1.size());
                    const std::string t_u2a_th = t_th.substr(pt_th + U1.size());
                    const std::string d_u2a_no = d_no.substr(pd_no + U1.size());
                    const std::string d_u2a_th = d_th.substr(pd_th + U1.size());
                    std::string t_base = lcp_str(t_u2a_no, t_u2a_th);
                    std::string d_base = lcp_str(d_u2a_no, d_u2a_th);
                    auto trim_open_tag = [](std::string & s) {
                        const size_t lt = s.rfind('<');
                        const size_t gt = s.rfind('>');
                        if (lt != std::string::npos && (gt == std::string::npos || lt > gt)) {
                            s.resize(lt);
                        }
                    };
                    trim_open_tag(t_base);
                    trim_open_tag(d_base);
                    // if target emits an open thinking tag in t_u2a_th while draft omits it in d_u2a_th
                    // and instead suppresses thinking in d_u2a_no with "<open>...<close>", carry draft's
                    // open tag into d_u2a_th and record draft's close tag (100% auto-probed).
                    std::string d_u2a_th_eff = d_u2a_th;
                    if (t_u2a_th != t_u2a_no && d_u2a_no.size() > d_u2a_th.size() &&
                        d_u2a_no.rfind(d_u2a_th, 0) == 0) {
                        const std::string d_supp = d_u2a_no.substr(d_u2a_th.size());
                        const size_t gt = d_supp.find('>');
                        if (!d_supp.empty() && d_supp[0] == '<' && gt != std::string::npos) {
                            size_t end = gt + 1;
                            if (end < d_supp.size() && d_supp[end] == '\n') { ++end; }
                            d_u2a_th_eff += d_supp.substr(0, end);
                            const size_t lt2 = d_supp.find('<', end);
                            const size_t gt2 = (lt2 != std::string::npos) ? d_supp.find('>', lt2) : std::string::npos;
                            if (lt2 != std::string::npos && gt2 != std::string::npos) {
                                chat_map.dft_think_close = d_supp.substr(lt2, gt2 - lt2 + 1);
                            }
                        }
                    }
                    if (t_u2a_no != t_base) { add_rule(t_u2a_no, d_u2a_no); }
                    if (t_u2a_th != t_base) { add_rule(t_u2a_th, d_u2a_th_eff); }
                    add_rule(t_base, d_base);
                }
                std::vector<common_chat_msg> m2 = { make_msg("user", U1), make_msg("assistant", A1), make_msg("user", U2) };
                auto t2 = probe(tmpl_tgt.get(), m2, true);
                auto d2 = probe(tmpl_dft.get(), m2, true);
                const size_t ta1 = t2.find(A1), tu2 = t2.find(U2);
                const size_t da1 = d2.find(A1), du2 = d2.find(U2);
                if (ta1 != std::string::npos && tu2 != std::string::npos && tu2 > ta1 &&
                    da1 != std::string::npos && du2 != std::string::npos && du2 > da1) {
                    add_rule(t2.substr(ta1 + A1.size(), tu2 - (ta1 + A1.size())),
                             d2.substr(da1 + A1.size(), du2 - (da1 + A1.size())));
                }
                std::vector<common_chat_msg> ms = { make_msg("system", S1), make_msg("user", U1) };
                auto ts = probe(tmpl_tgt.get(), ms, true);
                auto ds = probe(tmpl_dft.get(), ms, true);
                const size_t ts1 = ts.find(S1), tsu = ts.find(U1);
                const size_t ds1 = ds.find(S1), dsu = ds.find(U1);
                if (ts1 != std::string::npos && tsu != std::string::npos && tsu > ts1 &&
                    ds1 != std::string::npos && dsu != std::string::npos && dsu > ds1) {
                    chat_map.tgt_s_open = ts.substr(0, ts1);
                    chat_map.dft_s_open = ds.substr(0, ds1);
                    chat_map.tgt_s2u    = ts.substr(ts1 + S1.size(), tsu - (ts1 + S1.size()));
                    chat_map.dft_s2u    = ds.substr(ds1 + S1.size(), dsu - (ds1 + S1.size()));
                }
                std::sort(chat_map.rules.begin(), chat_map.rules.end(),
                          [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
                chat_map.valid = !chat_map.rules.empty();
            } catch (...) {
                chat_map.valid = false;
            }
            SPC_INF("target and draft vocabs differ: enabling model-agnostic cross-vocab UTF-8 bridge (chat_map=%s, %zu rules)\n",
                    chat_map.valid ? "on" : "off", chat_map.rules.size());
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }

        // offload draft sampling to GPU backend (greedy in cross_vocab avoids 10-kernel top_k_radix_cuda on HIP)
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, cross_vocab ? llama_sampler_init_greedy() : llama_sampler_init_top_k(10));
                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }
    }

    ~common_speculative_impl_draft_simple() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) { continue; }
            if (ctx_dft) { llama_set_sampler(ctx_dft, seq_id, nullptr); }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        if (cross_vocab) {
            dft_tokens[seq_id].clear();
            dft_logits_valid[seq_id] = false;
            tgt_prev[seq_id].clear();
            s_ctx_cached[seq_id].clear();
            mapped_chat_cached[seq_id] = false;
            if (auto * mem_dft = llama_get_memory(params.ctx_dft)) {
                llama_memory_seq_rm(mem_dft, seq_id, -1, -1);
            }
        }
    }

    bool process(const common_batch & batch_in) override {
        if (cross_vocab) {
            // cross-vocab mode syncs ctx_dft incrementally via LCP in draft()
            return true;
        }
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        // skip tokens already present in ctx_dft's KV cache from the immediately preceding draft() call
        // (avoids redundant re-eval and prevents n_tokens > 1 from thrashing ctx_dft's n_tokens == 1 CUDA graph)
        batch.clear();
        auto * mem_dft = llama_get_memory(ctx_dft);
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            if (mem_dft != nullptr && t.pos[0] <= llama_memory_seq_pos_max(mem_dft, t.seq_id)) {
                continue;
            }
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        if (cross_vocab) {
            const llama_vocab * vocab_tgt = llama_model_get_vocab(llama_get_model(params.ctx_tgt));
            const llama_vocab * vocab_dft = llama_model_get_vocab(llama_get_model(ctx_dft));
            auto * mem_dft = llama_get_memory(ctx_dft);
            const int32_t dft_n_batch = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx_dft));
            const int32_t dft_n_ctx   = (int32_t) llama_n_ctx(ctx_dft);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                auto & dp = dparams[seq_id];
                if (!dp.drafting || !dp.prompt) {
                    continue;
                }
                dp.result_q = nullptr; // greedy sample-and-match verification in target

                llama_tokens tgt_all = *dp.prompt;
                tgt_all.push_back(dp.id_last);
                const int max_k = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
                // Fast target-vocab suffix match (L >= 5 -> zero-cost draft with no BPE boundary loss)
                if (tgt_all.size() >= 8 && max_k > 0) {
                    const size_t n_inp = tgt_all.size();
                    const size_t scan_lo = n_inp > 4096 ? n_inp - 4096 : 0;
                    const int max_l = (int) std::min<size_t>(8, n_inp - 2);
                    const llama_token t0 = tgt_all[n_inp - 1], t1 = tgt_all[n_inp - 2];
                    int best_l = 0; size_t best_end = 0;
                    for (size_t end = n_inp - 1; end-- > scan_lo + 4; ) {
                        if (tgt_all[end] != t0 || tgt_all[end - 1] != t1) { continue; }
                        int l = 2;
                        while (l < max_l && end >= (size_t) l && tgt_all[end - l] == tgt_all[n_inp - 1 - l]) { ++l; }
                        if (l >= 5 && l > best_l) { best_l = l; best_end = end; if (best_l == max_l) break; }
                    }
                    if (best_l >= 5 && best_end + 1 < n_inp) {
                        const size_t copy_n = std::min<size_t>((size_t) max_k, n_inp - (best_end + 1));
                        if (copy_n >= (size_t) std::max(1, params.n_min)) {
                            dp.result->assign(tgt_all.begin() + best_end + 1, tgt_all.begin() + best_end + 1 + copy_n);
                            continue;
                        }
                    }
                }
                const size_t w_tail_sz = std::min<size_t>(4, tgt_all.size());
                llama_tokens tail_toks(tgt_all.end() - w_tail_sz, tgt_all.end());
                auto apply_rules = [&](std::string & s) -> bool {
                    bool hit = false;
                    for (const auto & kv : chat_map.rules) {
                        if (kv.first.empty() || kv.first == kv.second) { continue; }
                        size_t pos = 0;
                        while ((pos = s.find(kv.first, pos)) != std::string::npos) {
                            s.replace(pos, kv.first.size(), kv.second);
                            pos += kv.second.size();
                            hit = true;
                        }
                    }
                    return hit;
                };
                auto & tp = tgt_prev[seq_id];
                auto & sc = s_ctx_cached[seq_id];
                bool is_ext = !tp.empty() && tgt_all.size() >= tp.size() &&
                              std::equal(tp.begin(), tp.end(), tgt_all.begin());
                if (is_ext) {
                    if (tgt_all.size() > tp.size()) {
                        llama_tokens delta(tgt_all.begin() + tp.size(), tgt_all.end());
                        if (mapped_chat_cached[seq_id]) {
                            std::string d = common_detokenize(vocab_tgt, delta, /*special=*/ true);
                            apply_rules(d);
                            sc += d;
                        } else {
                            sc += common_detokenize(vocab_tgt, delta, /*special=*/ false);
                        }
                        tp = tgt_all;
                    }
                } else {
                    bool mapped_chat = false;
                    sc.clear();
                    if (chat_map.valid) {
                        std::string raw = common_detokenize(vocab_tgt, tgt_all, /*special=*/ true);
                        if (!chat_map.tgt_bos.empty() && raw.rfind(chat_map.tgt_bos, 0) == 0) {
                            raw.erase(0, chat_map.tgt_bos.size());
                        }
                        if (!chat_map.tgt_u_open.empty() && raw.rfind(chat_map.tgt_u_open, 0) == 0) {
                            raw.replace(0, chat_map.tgt_u_open.size(), chat_map.dft_u_open);
                            mapped_chat = true;
                        } else if (!chat_map.tgt_s2u.empty()) {
                            size_t p = raw.find(chat_map.tgt_s2u);
                            if (p != std::string::npos && p > 0) {
                                raw.replace(p, chat_map.tgt_s2u.size(), chat_map.dft_s2u);
                                if (!chat_map.tgt_s_open.empty() && raw.rfind(chat_map.tgt_s_open, 0) == 0) {
                                    raw.replace(0, chat_map.tgt_s_open.size(), chat_map.dft_s_open);
                                } else if (!chat_map.dft_s_open.empty()) {
                                    raw.insert(0, chat_map.dft_s_open);
                                }
                                mapped_chat = true;
                            }
                        }
                        if (apply_rules(raw)) {
                            mapped_chat = true;
                        }
                        if (mapped_chat) {
                            sc = std::move(raw);
                        }
                    }
                    if (!mapped_chat) {
                        sc = common_detokenize(vocab_tgt, tgt_all, /*special=*/ false);
                    }
                    mapped_chat_cached[seq_id] = mapped_chat;
                    tp = std::move(tgt_all);
                }
                const bool mapped_chat = mapped_chat_cached[seq_id];
                const std::string & s_ctx = sc;
                if (s_ctx.empty()) {
                    continue;
                }
                llama_tokens want = common_tokenize(vocab_dft, s_ctx, /*add_special=*/ true, /*parse_special=*/ mapped_chat);
                if (want.empty() || (int32_t) want.size() + params.n_max + 2 >= dft_n_ctx) {
                    continue;
                }

                auto & cur_dft = dft_tokens[seq_id];
                if (mem_dft) {
                    const int32_t kv_len = (int32_t) llama_memory_seq_pos_max(mem_dft, seq_id) + 1;
                    if (kv_len < (int32_t) cur_dft.size()) {
                        cur_dft.resize(std::max<int32_t>(0, kv_len));
                        dft_logits_valid[seq_id] = false;
                    }
                }
                size_t lcp = 0;
                const size_t lim = std::min(cur_dft.size(), want.size());
                while (lcp < lim && cur_dft[lcp] == want[lcp]) {
                    ++lcp;
                }
                const bool already_ready = (lcp == want.size() && cur_dft.size() == want.size() && dft_logits_valid[seq_id]);
                if (!already_ready) {
                    if (lcp == want.size()) {
                        lcp = want.size() - 1;
                    }
                    if (mem_dft) {
                        llama_memory_seq_rm(mem_dft, seq_id, (llama_pos) lcp, -1);
                    }
                    bool eval_ok = true;
                    for (size_t off = lcp; off < want.size(); off += (size_t) dft_n_batch) {
                        const size_t end = std::min(want.size(), off + (size_t) dft_n_batch);
                        batch.clear();
                        for (size_t k = off; k < end; ++k) {
                            batch.add(want[k], (llama_pos) k, seq_id, k + 1 == want.size());
                        }
                        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                            eval_ok = false;
                            break;
                        }
                    }
                    if (!eval_ok) {
                        cur_dft.clear();
                        dft_logits_valid[seq_id] = false;
                        if (mem_dft) { llama_memory_seq_rm(mem_dft, seq_id, -1, -1); }
                        continue;
                    }
                    cur_dft = want;
                    dft_logits_valid[seq_id] = true;
                }

                const bool use_gpu_greedy = (backend_chains[seq_id] != nullptr);
                auto * smpl = smpls[seq_id].get();
                if (!use_gpu_greedy) {
                    common_sampler_reset(smpl);
                }
                static const float cum_p_min = [] {
                    const char * v = std::getenv("LLAMA_SPEC_CUM_P_MIN");
                    return (v && *v) ? (float) std::atof(v) : 0.20f;
                }();
                float cum_p = 1.0f;
                llama_tokens dft_ids;
                dft_ids.reserve(max_k);
                for (int k = 0; k < max_k; ++k) {
                    llama_token id = LLAMA_TOKEN_NULL;
                    if (use_gpu_greedy) {
                        llama_token top1_id = LLAMA_TOKEN_NULL;
                        float top1_prob = 1.0f;
                        const float pre_prob = llama_get_sampled_pre_prob_ith(ctx_dft, -1, &top1_id, &top1_prob);
                        id = (top1_id != LLAMA_TOKEN_NULL) ? top1_id : llama_get_sampled_token_ith(ctx_dft, -1);
                        if (id == LLAMA_TOKEN_NULL) {
                            break;
                        }
                        if (pre_prob >= 0.0f) {
                            cum_p *= top1_prob;
                            if (k > 0 && ((params.p_min > 0.0f && top1_prob < params.p_min) ||
                                          (cum_p_min > 0.0f && cum_p < cum_p_min))) {
                                break;
                            }
                        }
                    } else {
                        common_sampler_sample(smpl, ctx_dft, -1, true);
                        const auto * cur_p = common_sampler_get_candidates(smpl, true);
                        if (!cur_p || cur_p->size == 0 || (k > 0 && cur_p->data[0].p < params.p_min)) {
                            break;
                        }
                        id = cur_p->data[0].id;
                        common_sampler_accept(smpl, id, true);
                    }
                    if (llama_vocab_is_eog(vocab_dft, id)) {
                        break;
                    }
                    if (llama_vocab_is_control(vocab_dft, id)) {
                        if (chat_map.dft_think_close.empty() ||
                            common_token_to_piece(vocab_dft, id, /*special=*/ true) != chat_map.dft_think_close) {
                            break;
                        }
                    }
                    dft_ids.push_back(id);
                    if (k + 1 < max_k) {
                        batch.clear();
                        batch.add(id, (llama_pos) cur_dft.size(), seq_id, true);
                        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                            dft_logits_valid[seq_id] = false;
                            break;
                        }
                        cur_dft.push_back(id);
                    }
                }
                if (dft_ids.empty()) {
                    continue;
                }
                const std::string s_dft = common_detokenize(vocab_dft, dft_ids, /*special=*/ true);
                if (s_dft.empty()) {
                    continue;
                }
                const std::string s_tail = common_detokenize(vocab_tgt, tail_toks, /*special=*/ true);
                llama_tokens tgt_ids;
                if (!s_tail.empty()) {
                    llama_tokens stitched = common_tokenize(vocab_tgt, s_tail + s_dft, /*add_special=*/ false, /*parse_special=*/ true);
                    if (stitched.size() > w_tail_sz &&
                        std::equal(tail_toks.begin(), tail_toks.end(), stitched.begin())) {
                        tgt_ids.assign(stitched.begin() + w_tail_sz, stitched.end());
                    }
                }
                if (tgt_ids.empty()) {
                    tgt_ids = common_tokenize(vocab_tgt, s_dft, /*add_special=*/ false, /*parse_special=*/ true);
                }
                if ((int) tgt_ids.size() > max_k) {
                    tgt_ids.resize(max_k);
                }
                if (tgt_ids.size() >= (size_t) params.n_min) {
                    *dp.result = std::move(tgt_ids);
                }
            }
            return;
        }

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

static bool common_speculative_dspark_tree_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("LLAMA_DSPARK_TREE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return enabled;
}

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;
    // i555 (ReWiND W=4096): per-seq sliding RoPE origin for ctx_dft so DSpark stays in [0, W) even at 1M ctx!
    int32_t rewind_w = [] {
        const char * v = getenv("LLAMA_DSPARK_REWIND_W");
        return (v != nullptr && *v != '\0') ? std::max(0, atoi(v)) : 4096;
    }();
    std::vector<llama_pos> rewind_origin;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
        bool    greedy_sampling = false; // Batch 8: only argmax token ID is used
        bool    need_nextn      = true;  // extract h_nextn from ctx_dft
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = opt.greedy_sampling ? 1 : 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        // i374: Always enable GPU greedy argmax on ctx_dft (native GGML_OP_ARGMAX on ROCm0, zero ARGSORT,
        // skips ~6 MB/step full-vocab F32 logits D2H copy without touching ctx_tgt!).
        rewind_origin.assign(n_seq, 0);
        backend_chains.assign(n_seq, nullptr);
        if (opt.backend_sampling && (this->params.backend_sampling || opt.greedy_sampling)) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, opt.greedy_sampling ? llama_sampler_init_greedy() : llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }
        // i395 (Survivor 4): Register DSpark extract layers with target MoE cache for exemption
        if (target_layer_ids != nullptr && target_layer_ids_n > 0) {
            llama_moe_cache_set_dspark_extract_layers(ctx_tgt, target_layer_ids, (int32_t) target_layer_ids_n);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, opt.need_nextn, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            // i555 (ReWiND W=4096): Shift DSpark origin when target pos exceeds window so RoPE stays in [0, W) at 16K..1M!
            const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
            if (rewind_w >= 512 && p_first >= 0 && (size_t) seq_id < rewind_origin.size()) {
                if (p_first < rewind_origin[seq_id] || (p_first - rewind_origin[seq_id]) >= rewind_w) {
                    rewind_origin[seq_id] = p_first;
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
            }
            const llama_pos r_orig = ((size_t) seq_id < rewind_origin.size()) ? rewind_origin[seq_id] : 0;
            // i540 (D-P0-06): Clean DSpark trajectory capture guard — trim any overlapping draft KV tail
            const llama_pos p_first_rel = std::max<llama_pos>(0, p_first - r_orig);
            const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
            if (dft_pos_max >= p_first_rel && p_first >= 0) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, p_first_rel, -1);
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   batch_row  = i_batch_beg[seq_id] + offset + i;
                        const int32_t   src_row    = batch_in.tokens[batch_row].embd_row >= 0
                            ? batch_in.tokens[batch_row].embd_row
                            : batch_row;
                        const llama_pos p          = std::max<llama_pos>(0, batch_in.tokens[batch_row].pos[0] - r_orig);
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(src_row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t batch_row = i_batch_beg[seq_id] + offset + i;
                        const int32_t src_row   = batch_in.tokens[batch_row].embd_row >= 0
                            ? batch_in.tokens[batch_row].embd_row
                            : batch_row;
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) src_row * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = std::max<llama_pos>(0, batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0] - r_orig);
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)
    size_t                    n_draft_exec = 0;

    bool  has_conf_head    = false;
    bool  two_pass_enabled = false;
    bool  tree_enabled     = false;
    bool  dspark_gate      = false;
    float two_pass_thresh  = 0.40f;

    // i544 (D-P1-13 Token Recycling, arXiv:2408.08696): <2 MB (1.25 MiB) L3-resident host adjacency matrix
    // storing top-k target verification candidates per token to graft zero-cost draft continuations into B<=8 tree.
    struct TokenRecycleMatrix {
        static constexpr size_t kBuckets = 32768;
        static constexpr int    kWidth   = 8;
        struct row_t {
            llama_token key     = LLAMA_TOKEN_NULL;
            uint16_t    hits    = 0;
            uint16_t    n_valid = 0;
            llama_token next[kWidth] = {};
        };
        std::vector<row_t> rows;
        uint64_t n_obs    = 0;
        uint64_t n_grafts = 0;
        bool     enabled  = [] {
            const char * v = getenv("LLAMA_TOKEN_RECYCLE");
            return v == nullptr || *v == '\0' || std::atoi(v) != 0;
        }();
        bool     saguaro_on = [] {
            const char * v = getenv("LLAMA_SAGUARO_TREE");
            return v == nullptr || *v == '\0' || std::atoi(v) != 0;
        }();
        struct bi_row_t {
            uint64_t    key  = 0;
            llama_token next = LLAMA_TOKEN_NULL;
            uint16_t    hits = 0;
        };
        std::vector<bi_row_t> bi_rows;
        llama_token last_prev = LLAMA_TOKEN_NULL;
        void observe_bigram(llama_token p2, llama_token p1, llama_token nxt) {
            if (!saguaro_on || p2 < 0 || p1 < 0 || nxt < 0) { return; }
            if (bi_rows.empty()) { bi_rows.resize(kBuckets); }
            const uint64_t key = (((uint64_t)(uint32_t)p2) << 32) | (uint64_t)(uint32_t)p1;
            uint64_t h = key ^ (key >> 33); h *= 0xff51afd7ed558ccdULL; h ^= (h >> 33);
            bi_row_t & r = bi_rows[(size_t)(h & (kBuckets - 1))];
            if (r.key != key || r.next != nxt) { r.key = key; r.next = nxt; r.hits = 1; }
            else if (r.hits < 65000) { r.hits++; }
        }
        bool query_bigram(llama_token p2, llama_token p1, llama_token & out_tok) const {
            if (!saguaro_on || bi_rows.empty() || p2 < 0 || p1 < 0) { return false; }
            const uint64_t key = (((uint64_t)(uint32_t)p2) << 32) | (uint64_t)(uint32_t)p1;
            uint64_t h = key ^ (key >> 33); h *= 0xff51afd7ed558ccdULL; h ^= (h >> 33);
            const bi_row_t & r = bi_rows[(size_t)(h & (kBuckets - 1))];
            if (r.key == key && r.hits >= 2 && r.next >= 0) { out_tok = r.next; return true; }
            return false;
        }

        static inline size_t bucket_of(llama_token tok) {
            uint64_t x = (uint64_t) (uint32_t) tok;
            x = (x ^ (x >> 16)) * 0x45d9f3bu;
            x = x ^ (x >> 16);
            return (size_t) (x & (kBuckets - 1));
        }

        void ensure_init() {
            if (rows.empty() && enabled) {
                rows.resize(kBuckets);
            }
        }

        void observe(llama_token prev, const llama_token * topk, int32_t k) {
            if (!enabled || prev < 0 || topk == nullptr || k <= 0) {
                return;
            }
            ensure_init();
            row_t & r = rows[bucket_of(prev)];
            const int32_t n = std::min<int32_t>(k, kWidth);
            if (r.key != prev) {
                r.key     = prev;
                r.hits    = 1;
                r.n_valid = (uint16_t) n;
                for (int32_t i = 0; i < n; ++i) { r.next[i] = topk[i]; }
            } else {
                if (r.hits < 65000) { r.hits++; }
                if (n >= 2) {
                    r.n_valid = (uint16_t) n;
                    for (int32_t i = 0; i < n; ++i) { r.next[i] = topk[i]; }
                } else {
                    // Move-to-front single accepted transition while preserving remaining recycled candidates
                    const llama_token t0 = topk[0];
                    int32_t found = -1;
                    for (int32_t i = 0; i < (int32_t) r.n_valid; ++i) {
                        if (r.next[i] == t0) { found = i; break; }
                    }
                    const int32_t shift_end = (found >= 0) ? found : std::min<int32_t>(r.n_valid, kWidth - 1);
                    for (int32_t i = shift_end; i > 0; --i) { r.next[i] = r.next[i - 1]; }
                    r.next[0] = t0;
                    if (found < 0 && r.n_valid < kWidth) { r.n_valid++; }
                }
            }
            if (n > 0 && last_prev >= 0) {
                observe_bigram(last_prev, prev, topk[0]);
            }
            last_prev = prev;
            n_obs++;
        }

        bool query_top1(llama_token prev, uint16_t min_hits, llama_token & out_tok) const {
            if (!enabled || rows.empty() || prev < 0) { return false; }
            const row_t & r = rows[bucket_of(prev)];
            if (r.key == prev && r.hits >= min_hits && r.n_valid > 0) {
                out_tok = r.next[0];
                return true;
            }
            return false;
        }

        bool contains_cand(llama_token prev, llama_token cand, uint16_t min_hits) const {
            if (!enabled || rows.empty() || prev < 0) { return false; }
            const row_t & r = rows[bucket_of(prev)];
            if (r.key != prev || r.hits < min_hits) { return false; }
            for (int32_t i = 0; i < (int32_t) r.n_valid; ++i) {
                if (r.next[i] == cand) { return true; }
            }
            return false;
        }
    } token_recycle;

    // i304: Online calibration of DSpark's already-sigmoided confidence head (dspark.cpp:403, 597)
    struct DraftCalib {
        static constexpr int kPos  = 15;
        static constexpr int kBins = 8;
        double n[kPos][kBins]  = {};
        double sy[kPos][kBins] = {};
        double sr[kPos][kBins] = {};
        long   obs             = 0;

        static double raw(float conf_prob) {
            const double v = std::isfinite(conf_prob) ? (double) conf_prob : 1e-4;
            return std::clamp(v, 1e-4, 1.0 - 1e-4);
        }

        static int bin(double r) {
            static const double e[kBins - 1] = { 0.2, 0.4, 0.6, 0.75, 0.85, 0.92, 0.97 };
            int b = 0;
            while (b < kBins - 1 && r >= e[b]) {
                ++b;
            }
            return b;
        }

        double prob(int j, float conf_prob) const {
            const double r = raw(conf_prob);
            const int    p = std::clamp(j, 0, kPos - 1);
            const int    b = bin(r);
            return std::clamp(r + (sy[p][b] - sr[p][b]) / (n[p][b] + 4.0), 0.001, 0.999);
        }

        void add(int j, float conf_prob, double y) {
            if (j < 0 || j >= kPos || !std::isfinite(y)) {
                return;
            }
            const double r = raw(conf_prob);
            const int    b = bin(r);
            n[j][b]  += 1.0;
            sy[j][b] += std::clamp(y, 0.0, 1.0);
            sr[j][b] += r;
            if (n[j][b] > 512.0) {
                n[j][b]  *= 0.5;
                sy[j][b] *= 0.5;
                sr[j][b] *= 0.5;
            }
            ++obs;
        }
    };

    // i304: Marginal E[tok]/ms verify-row price (lambda * delta_c)
    struct GateCost {
        double tok = 3.0;
        double ms  = 80.0;
        double prior_w = 1.0;
        double s0  = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;

        void add(int rows, int tokens, double pms) {
            if (!(pms > 0.0) || !std::isfinite(pms) || pms > 2000.0) {
                return;
            }
            // i350: Huber clamp (1.65x) + faster forgetting (0.94) so cold-SSD spikes don't poison warm dc slope
            pms = std::min(pms, 1.65 * ms);
            tok += (tokens - tok) / 16.0;
            ms  += (pms - ms) / 16.0;
            const double d = 0.94;
            // i470 (100% lossless Affine-Power OLS): fit step_ms = a + b * rows^0.65 (coupon-collector MoE scaling)
            const double x = std::pow((double) std::max(1, rows), 0.65);
            s0  = d * s0  + 1.0;
            sx  = d * sx  + x;
            sy  = d * sy  + pms;
            sxx = d * sxx + x * x;
            sxy = d * sxy + x * pms;
            if (pava_enabled && !lut_locked && rows >= 1 && rows <= kMaxRows) {
                ++warm_steps;
                if (warm_steps > 8) {
                    if (pms > 1.35 * c_pava[rows] && pms <= 1.50 * ms) {
                        if (++stale_high_steps >= 8) {
                            // i502: Re-anchor frozen 58.6 ms PAVA prior to live verify latency (e.g. 206-236 ms on tight_fast)
                            const double new_base = std::max(10.0, ms - floor_cum[rows]);
                            for (int m = 1; m <= kMaxRows; ++m) {
                                raw_ms[m]  = new_base + floor_cum[m];
                                row_obs[m] = 0.0;
                            }
                            raw_ms[rows]     = pms;
                            row_obs[rows]    = 1.0;
                            stale_high_steps = 0;
                            recompute_pava();
                        }
                    } else if (pms <= 1.35 * c_pava[rows]) {
                        stale_high_steps = 0;
                        const double alpha = (row_obs[rows] < 8.0) ? 0.20 : 0.08;
                        raw_ms[rows]  = (1.0 - alpha) * raw_ms[rows] + alpha * pms;
                        row_obs[rows] = std::min(64.0, row_obs[rows] + 1.0);
                        recompute_pava();
                    }
                }
            }
        }

        // i397: Shifted-PAVA Isotonic EVICT Lookup Table (1-indexed by verify rows m = K + 1, up to 16)
        static constexpr int kMaxRows = 16;
        bool   pava_enabled   = false;
        bool   lut_locked     = false;
        size_t warm_steps       = 0;
        int    stale_high_steps = 0;
        double dspark_pass_ms   = 10.5; // i470: calibrated to measured R9700+Xeon DSpark pass latency (was 3.2 ms)
        double pass_ewma_n      = 0.0;  // Batch #8: live per-pass DSpark latency EWMA count
        std::array<double, kMaxRows + 1> raw_ms{};

        void add_pass_ms(double per_pass_ms) {
            if (!(per_pass_ms >= 1.5 && per_pass_ms <= 60.0) || !std::isfinite(per_pass_ms)) {
                return;
            }
            const double clamped = (pass_ewma_n >= 4.0) ? std::min(per_pass_ms, 1.75 * dspark_pass_ms) : per_pass_ms;
            const double alpha   = (pass_ewma_n < 8.0) ? 0.25 : 0.10;
            dspark_pass_ms = std::clamp((1.0 - alpha) * dspark_pass_ms + alpha * clamped, 1.5, 60.0);
            pass_ewma_n += 1.0;
        }
        std::array<double, kMaxRows + 1> row_obs{};
        std::array<double, kMaxRows + 1> floor_cum{};
        std::array<double, kMaxRows + 1> c_pava{};

        static double min_dc_floor_val() {
            static const double v_min = [] {
                double m = 1.0;
                if (const char * v = getenv("LLAMA_DSPARK_GATE_MIN_DC"); v && *v) {
                    char * end = nullptr;
                    const double parsed = std::strtod(v, &end);
                    if (end != v && std::isfinite(parsed)) {
                        m = std::clamp(parsed, 1.0, 40.0);
                    }
                }
                return m;
            }();
            return v_min;
        }

        void init_pava(bool enable, const char * lut_path, double pass_ms_override) {
            pava_enabled = enable;
            if (pass_ms_override > 0.1 && std::isfinite(pass_ms_override)) {
                dspark_pass_ms = pass_ms_override;
            }
            const double base_step = min_dc_floor_val();
            floor_cum[0] = 0.0;
            floor_cum[1] = 0.0;
            for (int m = 2; m <= kMaxRows; ++m) {
                const double step_m = (m <= 6) ? base_step : (base_step * std::pow((double) m / 6.0, -0.30));
                floor_cum[m] = floor_cum[m - 1] + step_m;
            }
            // i504: Recalibrate stale pre-a1 58.6 ms PAVA prior to measured post-a1 target_base (140 ms, env LLAMA_DSPARK_PAVA_BASE_MS)
            static const double pava_base_ms = [] {
                double v = 140.0;
                if (const char * s = getenv("LLAMA_DSPARK_PAVA_BASE_MS"); s && *s) {
                    char * end = nullptr;
                    const double parsed = std::strtod(s, &end);
                    if (end != s && std::isfinite(parsed)) { v = std::clamp(parsed, 20.0, 500.0); }
                }
                return v;
            }();
            for (int m = 1; m <= kMaxRows; ++m) {
                raw_ms[m]  = pava_base_ms + floor_cum[m];
                c_pava[m]  = raw_ms[m];
                row_obs[m] = 0.0;
            }
            if (lut_path && *lut_path) {
                std::ifstream f(lut_path);
                std::string line;
                int loaded = 0;
                while (f.is_open() && std::getline(f, line)) {
                    if (line.empty() || line[0] == '#') continue;
                    int m = 0;
                    double v = 0.0;
                    if (std::sscanf(line.c_str(), "%d,%lf", &m, &v) == 2 &&
                        m >= 1 && m <= kMaxRows && v > 1.0 && v < 2000.0) {
                        raw_ms[m]  = v;
                        row_obs[m] = 32.0;
                        ++loaded;
                    } else if (std::sscanf(line.c_str(), "dspark_pass_ms,%lf", &v) == 1 &&
                               v > 0.1 && v < 200.0) {
                        dspark_pass_ms = v;
                    }
                }
                if (loaded >= 6) {
                    lut_locked = true;
                }
            }
            recompute_pava();
        }

        void recompute_pava() {
            struct Block { double sum_y; double w; int s; int e; };
            std::array<Block, kMaxRows> stk{};
            int top = 0;
            for (int m = 1; m <= kMaxRows; ++m) {
                const double y = raw_ms[m] - floor_cum[m];
                stk[top++] = { y, 1.0, m, m };
                while (top >= 2) {
                    Block & b2 = stk[top - 1];
                    Block & b1 = stk[top - 2];
                    if ((b1.sum_y / b1.w) > (b2.sum_y / b2.w)) {
                        b1.sum_y += b2.sum_y;
                        b1.w     += b2.w;
                        b1.e      = b2.e;
                        --top;
                    } else {
                        break;
                    }
                }
            }
            for (int b = 0; b < top; ++b) {
                const double mean_y = stk[b].sum_y / stk[b].w;
                for (int m = stk[b].s; m <= stk[b].e; ++m) {
                    c_pava[m] = mean_y + floor_cum[m];
                }
            }
        }

        int32_t select_evict_k(const DraftCalib & calib, const float * c_prob,
                               int32_t k_max, double min_thr, bool burst) const {
            // i502: Fix burst threshold inversion bug (max(min_thr*0.80, 0.20) raised cutoff 0.16->0.20 in burst!)
            // and keep non-burst DSpark within 1-pass (K<=5) so uncertain prose avoids coupon-collector SSD/CPU waste.
            // i504: Unblock non-burst Pass-2 EV check at line 3174 (select_evict_k > 5 was impossible when k_cap==5)
            // white-whale WW_SPEC_K_SOLO adapted to R9700+Xeon MMVQ_MAX_BATCH_SIZE=8 (default 7 => B<=8; env-tunable to 6)
            static const int32_t nb_k_cap = [] {
                const char * v = getenv("LLAMA_DSPARK_NONBURST_K_CAP");
                return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 1, kMaxRows - 1) : 7;
            }();
            const int32_t k_cap = burst ? (kMaxRows - 1) : std::min<int32_t>(nb_k_cap, kMaxRows - 1);
            const int32_t lim = std::clamp<int32_t>(k_max, 0, k_cap);
            const double eff_min_thr = burst ? std::max(0.05, min_thr * 0.65) : min_thr;
            int32_t best_k = 0;
            double best_rate = 1.0 / std::max(1.0, c_pava[1]);
            double sv = 1.0;
            double e_tok = 1.0;
            for (int32_t k = 1; k <= lim; ++k) {
                sv *= calib.prob(k - 1, c_prob[k - 1]);
                if (sv < eff_min_thr) {
                    break;
                }
                e_tok += sv;
                const int32_t n_passes = (k + 4) / 5;
                const double total_ms  = (double) n_passes * dspark_pass_ms + c_pava[k + 1];
                const double rate      = e_tok / std::max(1.0, total_ms);
                if (rate > best_rate) {
                    best_rate = rate;
                    best_k    = k;
                }
            }
            return best_k;
        }

        static double draft_oh_ms_val() {
            static const double v = [] {
                double res = 18.0;
                if (const char * s = getenv("LLAMA_DSPARK_DRAFT_OH_MS"); s && *s) {
                    char * end = nullptr;
                    const double parsed = std::strtod(s, &end);
                    if (end != s && std::isfinite(parsed)) { res = std::clamp(parsed, 0.0, 200.0); }
                }
                return res;
            }();
            return v;
        }
        static double dc_exp_val() {
            static const double v = [] {
                double res = -0.30;
                if (const char * s = getenv("LLAMA_DSPARK_DC_EXP"); s && *s) {
                    char * end = nullptr;
                    const double parsed = std::strtod(s, &end);
                    if (end != s && std::isfinite(parsed)) { res = std::clamp(parsed, -1.0, 0.0); }
                }
                return res;
            }();
            return v;
        }
        static double low_dc_ms_val() {
            static const double v = [] {
                double res = 10.0;
                if (const char * s = getenv("LLAMA_DSPARK_LOW_DC_MS"); s && *s) {
                    char * end = nullptr;
                    const double parsed = std::strtod(s, &end);
                    if (end != s && std::isfinite(parsed)) { res = std::clamp(parsed, 1.0, 50.0); }
                }
                return res;
            }();
            return v;
        }
        double lambda() const {
            // i375.1: Include draft+sampling overhead (default 18 ms, env LLAMA_DSPARK_DRAFT_OH_MS) in end-to-end step time
            return tok / std::max(1.0, ms + draft_oh_ms_val());
        }

        double dc() const {
            // i470: Affine-Power OLS prior: 4 pseudo-passes at 2 rows (66.2 ms), 4 at 7 rows (100.2 ms) in x = rows^0.65
            const double w   = prior_w;
            const double x2  = std::pow(2.0, 0.65);
            const double x7  = std::pow(7.0, 0.65);
            const double S   = s0  + w * 8.0;
            const double X   = sx  + w * (4.0 * x2 + 4.0 * x7);
            const double Y   = sy  + w * (4.0 * 66.2 + 4.0 * 100.2);
            const double XX  = sxx + w * (4.0 * x2 * x2 + 4.0 * x7 * x7);
            const double XY  = sxy + w * (4.0 * x2 * 66.2 + 4.0 * x7 * 100.2);
            const double den = S * XX - X * X;
            static const double min_dc_env = [] {
                double v_min = 1.0;
                if (const char * v = getenv("LLAMA_DSPARK_GATE_MIN_DC"); v && *v) {
                    char * end = nullptr;
                    const double parsed = std::strtod(v, &end);
                    if (end != v && std::isfinite(parsed)) {
                        v_min = std::clamp(parsed, 1.0, 40.0);
                    }
                }
                return v_min;
            }();
            // Slope b in ms / (rows^0.65); convert to equivalent marginal ms at rows=2..3 for callers of dc()
            const double b_pow = den > 1e-9 ? (S * XY - X * Y) / den : 17.2;
            const double b_lin = b_pow * (std::pow(3.0, 0.65) - std::pow(2.0, 0.65));
            return std::clamp(b_lin, min_dc_env, 40.0);
        }

        // i321 + i470: Exact Affine-Power OLS marginal cost b * ((pos+2)^0.65 - (pos+1)^0.65)
        double dc_at(int pos) const {
            const double base = dc();
            const double ref_step = std::pow(3.0, 0.65) - std::pow(2.0, 0.65);
            const double m_step   = std::pow((double) (pos + 2), 0.65) - std::pow((double) (pos + 1), 0.65);
            return std::max(1.0, base * (m_step / ref_step));
        }
    };

    DraftCalib                                       calib;
    GateCost                                         gate_cost;
    GateCost                                         gate_cost_fast; // i319: regime-split GateCost for fast n_rows>=5 (route_profile==1) steps
    std::vector<std::array<float, DraftCalib::kPos>> last_conf;
    std::vector<int32_t>                             last_k_dspark;
    std::vector<bool>                                burst_active;
    std::vector<dsv41_sam> *                         ext_sams        = nullptr;
    dsv41_sam *                                      ext_session_sam = nullptr;
    const llama_vocab *                              ext_vocab_tgt   = nullptr;
    int32_t                                          ext_cap         = 15;
    uint64_t *                                       ext_sam_extends = nullptr;
    std::vector<std::vector<dsv41_sam_cand>> *       ext_sam_cands   = nullptr;
    uint64_t                                         pre_p2_sam_skips = 0;
    size_t                                           gate_calls = 0;
    size_t                                           gate_verif = 0;
    uint64_t                                         gate_sum_k = 0;

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        {
            char buf[16] = {};
            has_conf_head =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (this->params.p_min > 0.0f && !has_conf_head) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        static const bool gate_env = [] {
            const char * v = getenv("LLAMA_DSPARK_GATE");
            return v != nullptr && atoi(v) != 0;
        }();
        static const bool bellman_env = [] {
            const char * v = getenv("LLAMA_DSPARK_BELLMAN");
            return v != nullptr && atoi(v) != 0;
        }();
        static const bool two_pass_env = [] {
            const char * v = getenv("LLAMA_DSPARK_2PASS");
            return v != nullptr && atoi(v) != 0;
        }();
        static const float two_pass_thresh_env = [] {
            float t = 0.40f;
            if (const char * v = getenv("LLAMA_DSPARK_2PASS_THRESH"); v && *v) {
                char * end = nullptr;
                const float parsed = std::strtof(v, &end);
                if (end != v && std::isfinite(parsed)) {
                    t = std::clamp(parsed, 0.0f, 1.0f);
                }
            }
            return t;
        }();

        const int32_t single_block_max = sample_from_anchor ? block_size : block_size - 1;
        dspark_gate      = gate_env && !has_markov_context && has_conf_head;
        bellman.enabled  = bellman_env && !dspark_gate && !has_markov_context && n_seq == 1;
        two_pass_enabled = two_pass_env && !has_markov_context && has_conf_head &&
                           sample_from_anchor && single_block_max >= 2 && single_block_max <= 5;
        tree_enabled     = common_speculative_dspark_tree_enabled() && !has_markov_context && has_conf_head &&
                           sample_from_anchor && single_block_max == 5;
        two_pass_thresh  = two_pass_thresh_env;
        burst_active.assign(n_seq, false);

        if (dspark_gate) {
            last_conf.assign(n_seq, {});
            last_k_dspark.assign(n_seq, 0);
            const char * ev_env  = getenv("LLAMA_DSPARK_EVICT_PAVA");
            const bool   ev_on   = ev_env != nullptr && atoi(ev_env) != 0;
            const char * lut_env = getenv("LLAMA_DSPARK_EVICT_LUT_PATH");
            double pass_ms = 10.5; // i502: align constructor default with measured R9700+Xeon pass latency
            if (const char * pm = getenv("LLAMA_DSPARK_PASS_MS"); pm && *pm) {
                pass_ms = std::clamp(std::atof(pm), 0.2, 50.0);
            }
            gate_cost.init_pava(ev_on, lut_env, pass_ms);
            gate_cost_fast.init_pava(ev_on, lut_env, pass_ms);
        } else if (gate_env) {
            LOG_WRN("%s: LLAMA_DSPARK_GATE=1 ignored (requires confidence head and non-RNN DSpark)\n", __func__);
        }

        // i430: Allow up to 15 tree draft nodes (B <= 16) even when two_pass is disabled
        const int32_t n_draft_max = (two_pass_enabled || tree_enabled) ? (single_block_max * 3) : single_block_max;
        if (tree_enabled && this->params.n_max == single_block_max) {
            this->params.n_max = n_draft_max;
        }
        const bool need_nextn = has_markov_context || this->params.p_min > 0.0f || dspark_gate || bellman.enabled || two_pass_enabled || tree_enabled;

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");
        if (dspark_gate || bellman.enabled || two_pass_enabled || tree_enabled) {
            LOG_INF("%s: - dspark_gate=%s, bellman=%s, two_pass=%s (thresh=%.2f), tree=%s, n_draft_max=%d\n", __func__,
                    dspark_gate ? "true" : "false",
                    bellman.enabled ? "true" : "false",
                    two_pass_enabled ? "true" : "false",
                    (double) two_pass_thresh,
                    tree_enabled ? "true" : "false",
                    n_draft_max);
        }

        // anchor-first DSpark yields a full block_size draft tokens (or +2 with bounded 2-pass)
        // the context state is read back from h_nextn at every injected row
        init({
            /* .n_draft_max      = */ n_draft_max,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
            /* .greedy_sampling  = */ true,
            /* .need_nextn       = */ need_nextn,
        });
    }

    ~common_speculative_impl_draft_dspark() override {
        static const bool sched_timers = [] {
            const char * v = getenv("GGML_SCHED_TIMERS");
            return v != nullptr && atoi(v) != 0;
        }();
        if (sched_timers && n_call_draft > 0) {
            LOG_WRN("dspark timers: dspark_draft_ms=%.2f (%zu calls, %zu exec, %.1f ms total, %zu gen_tokens)\n",
                    (double) t_draft_us * 1e-3 / (double) n_call_draft,
                    n_call_draft, n_draft_exec, (double) t_draft_us * 1e-3, n_gen_tokens);
        }
        if (dspark_gate && (gate_calls > 0 || gate_verif > 0)) {
            const double avg_k = gate_calls > 0 ? (double) gate_sum_k / (double) gate_calls : 0.0;
            const double lam   = gate_cost.lambda();
            const double dc    = gate_cost.dc();
            LOG_INF("dspark gate: avg_k=%.2f (%zu calls, %zu verifies, calib_obs=%ld), lambda=%.4f tok/ms, dc=%.2f ms, thr=%.3f, pass_ms=%.2f ms\n",
                    avg_k, gate_calls, gate_verif, calib.obs, lam, dc, lam * dc, gate_cost.dspark_pass_ms);
        }
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void set_sam_commit_weights(int32_t n_tok, int32_t match_len, bool from_session) override {
        if (n_tok <= 0) { return; }
        const int32_t nd = std::min<int32_t>(n_tok, 31);
        float sv_w[32];
        sv_w[0] = 1.0f;
        const double step_p = from_session
            ? (match_len >= 8 ? 0.84 : 0.70)
            : (match_len >= 8 ? 0.90 : (match_len >= 6 ? 0.84 : 0.74));
        double sv_acc = 1.0;
        for (int32_t k = 0; k < nd; ++k) {
            sv_acc *= step_p;
            sv_w[k + 1] = (float) std::clamp(sv_acc, 0.01, 1.0);
        }
        llama_moe_cache_set_token_commit_weights(this->params.ctx_tgt, sv_w, nd + 1);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }
        if (dspark_gate && seq_id >= 0 && (size_t) seq_id < last_k_dspark.size()) {
            last_k_dspark[seq_id] = 0;
        }
        if (seq_id >= 0 && (size_t) seq_id < burst_active.size()) {
            burst_active[seq_id] = false;
        }
        if (bellman.enabled) {
            bellman.have_pending_verify = false;
            bellman.last_draft_ms       = 0.0f;
            bellman.skip_cooldown       = 0;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    // i275: Two-Stage Bellman Renewal-Reward DSpark Controller (opt-in via LLAMA_DSPARK_BELLMAN=1)
    struct dspark_bellman_tel {
        bool    enabled               = false;
        float   ewma_step_base_ms     = 75.0f;
        float   ewma_per_extra_tok_ms = 14.0f;
        float   draft_overhead_ms     = 18.0f;
        float   last_draft_ms         = 0.0f;
        float   ewma_tok_per_ms       = 0.013f;
        float   ewma_first_conf       = 0.65f;
        int64_t last_draft_us         = 0;
        int32_t last_n_draft          = 0;
        int32_t skip_cooldown         = 0;
        bool    have_pending_verify   = false;
    } bellman;

    bool should_run_dspark_drafter() {
        if (!bellman.enabled) { return true; }
        if (bellman.skip_cooldown > 0) {
            return (--bellman.skip_cooldown == 0); // force probe on cooldown expiry
        }
        const float min_extra_ms = bellman.draft_overhead_ms + bellman.ewma_per_extra_tok_ms;
        if (bellman.ewma_first_conf <= (bellman.ewma_tok_per_ms * min_extra_ms * 0.65f)) {
            bellman.skip_cooldown = 2;
            return false;
        }
        return true;
    }

    int32_t select_optimal_dspark_verify_len(const float * c_prob, int32_t max_k) const {
        float best_surplus = 1.0f - bellman.ewma_tok_per_ms * bellman.ewma_step_base_ms;
        int32_t best_k = 0;
        float prefix_survival = 1.0f;
        float expected_tokens = 1.0f;
        const int32_t limit = std::min<int32_t>(7, max_k);
        for (int32_t k = 1; k <= limit; ++k) {
            prefix_survival *= std::clamp(c_prob[k - 1], 0.0f, 1.0f);
            expected_tokens += prefix_survival;
            const float union_extra = std::pow((float) k, 0.85f);
            const float verify_ms = bellman.ewma_step_base_ms + bellman.ewma_per_extra_tok_ms * union_extra;
            const float surplus = expected_tokens - bellman.ewma_tok_per_ms * verify_ms;
            if (surplus > best_surplus) {
                best_surplus = surplus;
                best_k = k;
            }
        }
        return best_k;
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(is_other);
        if (!bellman.enabled || !bellman.have_pending_verify) { return; }
        bellman.have_pending_verify = false;
        const int64_t now_us = ggml_time_us();
        const float step_ms = std::clamp((float) (now_us - bellman.last_draft_us) * 1e-3f, 5.0f, 2000.0f);
        const float alpha = 0.15f;
        const float tok_per_ms = (float) (n_accepted + 1) / std::max(step_ms, 1.0f);
        bellman.ewma_tok_per_ms = (1.0f - alpha) * bellman.ewma_tok_per_ms + alpha * tok_per_ms;
        const float verify_only_ms = std::max(5.0f, step_ms - bellman.last_draft_ms);
        if (bellman.last_n_draft == 0) {
            bellman.ewma_step_base_ms = 0.95f * bellman.ewma_step_base_ms + 0.05f * std::clamp(verify_only_ms, 40.0f, 300.0f);
        } else {
            const float union_n = std::pow((float) bellman.last_n_draft, 0.85f);
            const float extra = std::clamp((verify_only_ms - bellman.ewma_step_base_ms) / union_n, 2.0f, 80.0f);
            const float base_est = std::clamp(verify_only_ms - union_n * bellman.ewma_per_extra_tok_ms, 40.0f, 300.0f);
            bellman.ewma_per_extra_tok_ms = (1.0f - alpha) * bellman.ewma_per_extra_tok_ms + alpha * extra;
            bellman.ewma_step_base_ms     = 0.95f * bellman.ewma_step_base_ms + 0.05f * base_est;
        }
    }

    void record_verify(
            llama_seq_id seq_id,
            double verify_ms,
            uint16_t n_rows,
            uint16_t n_accepted,
            const float * slot_y,
            size_t n_y,
            uint16_t n_acc_gate = UINT16_MAX) override {
        // i394 + i427: Commit Tier-2 RAM LRU touches ONLY for actual accepted tokens [0..n_accepted]
        llama_moe_cache_commit_accepted(this->params.ctx_tgt, (int32_t) n_accepted);
        if (!dspark_gate) {
            return;
        }
        if (seq_id >= 0 && (size_t) seq_id < last_k_dspark.size()) {
            const size_t k_calib = std::min<size_t>({
                n_y,
                (size_t) std::max<int32_t>(0, last_k_dspark[seq_id]),
                (size_t) DraftCalib::kPos
            });
            if (slot_y != nullptr) {
                for (size_t i = 0; i < k_calib; ++i) {
                    calib.add((int) i, last_conf[seq_id][i], (double) slot_y[i]);
                }
            }
            last_k_dspark[seq_id] = 0;
        }
        const uint16_t eff_gate = (n_acc_gate != UINT16_MAX) ? n_acc_gate : n_accepted;
        if (n_rows >= 1 && verify_ms > 0.0) {
            gate_cost.add((int) n_rows, (int) eff_gate + 1, verify_ms);
            if (n_rows >= 4) {
                gate_cost_fast.add((int) n_rows, (int) eff_gate + 1, verify_ms);
            }
            gate_verif++;
        }
    }

    void clear_pending_calib(llama_seq_id id_seq) override {
        if (dspark_gate && id_seq >= 0 && (size_t) id_seq < last_k_dspark.size()) {
            last_k_dspark[id_seq] = 0;
        }
    }

    void recycle_observe(llama_token prev_tok, const llama_token * next_topk, int32_t k) override {
        token_recycle.observe(prev_tok, next_topk, k);
    }

    void set_burst_active(llama_seq_id seq_id, bool active) override {
        if (seq_id >= 0 && (size_t) seq_id < burst_active.size()) {
            burst_active[seq_id] = active;
        }
    }

    void set_sam_ext(std::vector<dsv41_sam> * sams, dsv41_sam * session_sam, const llama_vocab * vocab_tgt, int32_t extend_cap, uint64_t * sam_extends_out) override {
        ext_sams        = sams;
        ext_session_sam = session_sam;
        ext_vocab_tgt   = vocab_tgt;
        ext_cap         = extend_cap;
        ext_sam_extends = sam_extends_out;
    }

    void set_sam_cands(std::vector<std::vector<dsv41_sam_cand>> * cands) override {
        ext_sam_cands = cands;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        const int64_t now_us = ggml_time_us();
        if (bellman.enabled && bellman.have_pending_verify && bellman.last_n_draft == 0) {
            // server-context does not call accept() when n_draft == 0; close the loop here
            bellman.have_pending_verify = false;
            const float step_ms = std::clamp((float) (now_us - bellman.last_draft_us) * 1e-3f, 5.0f, 1000.0f);
            const float verify_only_ms = std::max(5.0f, step_ms - bellman.last_draft_ms);
            bellman.ewma_step_base_ms = 0.85f * bellman.ewma_step_base_ms + 0.15f * std::clamp(verify_only_ms, 40.0f, 300.0f);
            bellman.ewma_tok_per_ms   = 0.85f * bellman.ewma_tok_per_ms   + 0.15f * (1.0f / step_ms);
        }

        if (bellman.enabled && !should_run_dspark_drafter()) {
            bellman.last_draft_us = now_us;
            bellman.last_draft_ms = 0.0f;
            bellman.last_n_draft = 0;
            bellman.have_pending_verify = true;
            return;
        }
        const int64_t t_draft_start_us = now_us;
        n_draft_exec++;

        batch.clear();
        if (dspark_gate) {
            std::fill(last_k_dspark.begin(), last_k_dspark.end(), 0);
        }

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        const int32_t single_block_max = sample_from_anchor ? block_size : block_size - 1;
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<int32_t> n_draft_req_vec(n_seq, 0);
        std::vector<bool>    sampled    (n_seq,  false);
        int32_t              n_active_blocks = 0;

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const llama_pos r_orig = ((size_t) seq_id < rewind_origin.size()) ? rewind_origin[seq_id] : 0;
            const int32_t n = (int32_t) std::max<llama_pos>(0, dp.pos0 - r_orig);

            const int32_t n_draft_req = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
            const int32_t n_draft = std::min(n_draft_req, single_block_max);
            if (n_draft <= 0) {
                continue;
            }
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) n + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            n_draft_req_vec[seq_id] = n_draft_req;
            n_active_blocks++;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        const int64_t t_p1_start_us = dspark_gate ? ggml_time_us() : 0;
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (dspark_gate && ret == 0) {
            const double p1_ms = (double) (ggml_time_us() - t_p1_start_us) * 1e-3;
            gate_cost.add_pass_ms(p1_ms);
            gate_cost_fast.add_pass_ms(p1_ms);
        }
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        const llama_vocab * vocab_dft = llama_model_get_vocab(llama_get_model(ctx_dft));
        const int32_t n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const float * conf = (params.p_min > 0.0f || dspark_gate || bellman.enabled || two_pass_enabled || tree_enabled)
            ? llama_get_embeddings_nextn(ctx_dft)
            : nullptr;

        std::vector<std::array<float, DraftCalib::kPos>> seq_c_prob(n_seq);
        std::vector<bool> need_pass2(n_seq, false);
        std::vector<bool> tree_linear_mode(n_seq, false);
        std::vector<bool> gate_truncated(n_seq, false);
        bool any_pass2 = false;
        static const double min_thr_env = [] {
            double t = 0.0;
            if (const char * v = getenv("LLAMA_DSPARK_GATE_MIN_THR"); v && *v) {
                char * end = nullptr;
                const double parsed = std::strtod(v, &end);
                if (end != v && std::isfinite(parsed)) {
                    t = std::clamp(parsed, 0.0, 0.95);
                }
            }
            return t;
        }();
        static const bool no_fast_split_env = [] {
            const char * v = getenv("LLAMA_DSPARK_GATE_NO_FAST_SPLIT");
            return v != nullptr && atoi(v) != 0;
        }();
        const double g_thr = dspark_gate ? std::max(gate_cost.lambda() * gate_cost.dc(), min_thr_env) : 0.0;

        // bonus-anchor drafts read the mask positions only, like DFlash
        const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

        const auto populate_linear_tree = [](common_speculative_tree * tree, const llama_tokens & toks) {
            if (!tree) {
                return;
            }
            tree->tokens = toks;
            tree->parent.resize(toks.size());
            tree->depth.resize(toks.size());
            for (size_t k = 0; k < toks.size(); ++k) {
                tree->parent[k] = (int8_t) k;
                tree->depth[k]  = (int8_t) (k + 1);
            }
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;
            if (dp.result_tree) {
                dp.result_tree->clear();
            }

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                continue;
            }

            bool force_pass2_regime_a = false;
            const bool run_tree = tree_enabled && n_active_blocks == 1 && n_block_tokens == 5 &&
                                  conf != nullptr && dp.result_tree != nullptr &&
                                  !(dp.result_q && !dp.result_q->empty());
            if (run_tree) {
                struct tree_slot_row {
                    float       conf_main;
                    llama_token tok1;
                    float       p1;
                    llama_token tok2;
                    float       p2;
                    llama_token fork_tok[3];
                    float       fork_conf[3];
                };
                std::array<tree_slot_row, 5> rows{};
                for (int32_t i = 0; i < 5; ++i) {
                    const float * r = conf + (size_t) (beg + i) * n_embd_dec;
                    rows[i].conf_main    = std::clamp(r[0], 0.0f, 1.0f);
                    rows[i].tok1         = std::isfinite(r[1])  ? (llama_token) std::llround(r[1])  : LLAMA_TOKEN_NULL;
                    rows[i].p1           = std::clamp(r[2], 0.0f, 1.0f);
                    rows[i].tok2         = std::isfinite(r[3])  ? (llama_token) std::llround(r[3])  : LLAMA_TOKEN_NULL;
                    rows[i].p2           = std::clamp(r[4], 0.0f, 1.0f);
                    rows[i].fork_tok[0]  = std::isfinite(r[5])  ? (llama_token) std::llround(r[5])  : LLAMA_TOKEN_NULL;
                    rows[i].fork_conf[0] = std::clamp(r[6], 0.0f, 1.0f);
                    rows[i].fork_tok[1]  = std::isfinite(r[7])  ? (llama_token) std::llround(r[7])  : LLAMA_TOKEN_NULL;
                    rows[i].fork_conf[1] = std::clamp(r[8], 0.0f, 1.0f);
                    rows[i].fork_tok[2]  = std::isfinite(r[9])  ? (llama_token) std::llround(r[9])  : LLAMA_TOKEN_NULL;
                    rows[i].fork_conf[2] = std::clamp(r[10], 0.0f, 1.0f);
                }

                // i436: Calibrate main branch confidences via online DraftCalib (when warmed up) for accurate tree EV ranking
                std::array<float, 5> cal_main{};
                for (int32_t d = 0; d < 5; ++d) {
                    cal_main[d] = (dspark_gate && calib.obs >= 32)
                        ? (float) calib.prob(d, rows[d].conf_main)
                        : rows[d].conf_main;
                }
                // i437: Unified 2-Pass Depth-10 Tree-of-Blocks + Multi-Depth SAM Graft within B <= 16 (100% lossless)
                // Always build the Pass-1 multi-fork tree (main[0..4] + fork0/1/2), attach SAM up to depth 10 (0.0 ms),
                // and when main[4] survival weight >= 0.15f (and SAM didn't already extend main[4]), run Pass-2 [main[4], M, M, M, M]
                // to extend main[5..9] (depth 6..10) so the global best-first heap allocates 15 slots across depth-10 spine + forks!
                {
                    struct tree_cand {
                        int8_t      id;
                        int8_t      parent;
                        int8_t      depth;
                        int8_t      branch; // 0 = main, 1 = fork0, 2 = fork1, 3 = fork2, 4 = SAM
                        llama_token tok;
                        float       conf;
                        float       weight;
                        int8_t      children[3];
                    };

                    std::array<tree_cand, 32> nodes{};
                    for (auto & nd : nodes) {
                        nd.id = -1; nd.parent = -1; nd.tok = LLAMA_TOKEN_NULL;
                        nd.children[0] = -1; nd.children[1] = -1; nd.children[2] = -1;
                    }
                    const auto fork_ratio = [&](int32_t d) -> float {
                        return std::clamp(rows[d].p2 / std::max(1.0f - rows[d].p1, 1e-5f), 0.0f, 1.0f);
                    };

                    // main[0..4] -> ids 0..4 (i436: calibrated survival weights)
                    for (int32_t d = 0; d < 5; ++d) {
                        const int8_t nid = (int8_t) d;
                        const int8_t pid = (d == 0) ? -1 : (int8_t) (d - 1);
                        const float  pw  = (d == 0) ? 1.0f : nodes[pid].weight;
                        nodes[nid] = {
                            /* .id       = */ nid,
                            /* .parent   = */ pid,
                            /* .depth    = */ (int8_t) (d + 1),
                            /* .branch   = */ 0,
                            /* .tok      = */ rows[d].tok1,
                            /* .conf     = */ cal_main[d],
                            /* .weight   = */ pw * cal_main[d],
                            /* .children = */ { (d < 4) ? (int8_t) (d + 1) : (int8_t) -1, (d == 0) ? (int8_t) 10 : (d == 1 ? (int8_t) 14 : (int8_t) -1), (int8_t) -1 },
                        };
                    }
                    // fork0[0..4] -> ids 5..9
                    nodes[5] = { 5, -1, 1, 1, rows[0].tok2, 1.0f - cal_main[0],
                        (1.0f - cal_main[0]) * fork_ratio(0), { 6, -1, -1 } };
                    for (int32_t d = 1; d < 5; ++d) {
                        const int8_t nid = (int8_t) (5 + d);
                        const int8_t pid = (int8_t) (nid - 1);
                        const float  fc  = (dspark_gate && calib.obs >= 32) ? (float) calib.prob(d, rows[d].fork_conf[0]) : rows[d].fork_conf[0];
                        nodes[nid] = { nid, pid, (int8_t) (d + 1), 1, rows[d].fork_tok[0], fc,
                            nodes[pid].weight * fc, { (d < 4) ? (int8_t) (nid + 1) : (int8_t) -1, -1, -1 } };
                    }
                    // fork1[1..4] -> ids 10..13
                    nodes[10] = { 10, 0, 2, 2, rows[1].tok2, 1.0f - cal_main[1],
                        nodes[0].weight * (1.0f - cal_main[1]) * fork_ratio(1), { 11, -1, -1 } };
                    for (int32_t d = 2; d < 5; ++d) {
                        const int8_t nid = (int8_t) (9 + d);
                        const int8_t pid = (int8_t) (nid - 1);
                        const float  fc  = (dspark_gate && calib.obs >= 32) ? (float) calib.prob(d, rows[d].fork_conf[1]) : rows[d].fork_conf[1];
                        nodes[nid] = { nid, pid, (int8_t) (d + 1), 2, rows[d].fork_tok[1], fc,
                            nodes[pid].weight * fc, { (d < 4) ? (int8_t) (nid + 1) : (int8_t) -1, -1, -1 } };
                    }
                    // fork2[2..4] -> ids 14..16
                    nodes[14] = { 14, 1, 3, 3, rows[2].tok2, 1.0f - cal_main[2],
                        nodes[1].weight * (1.0f - cal_main[2]) * fork_ratio(2), { 15, -1, -1 } };
                    for (int32_t d = 3; d < 5; ++d) {
                        const int8_t nid = (int8_t) (12 + d);
                        const int8_t pid = (int8_t) (nid - 1);
                        const float  fc  = (dspark_gate && calib.obs >= 32) ? (float) calib.prob(d, rows[d].fork_conf[2]) : rows[d].fork_conf[2];
                        nodes[nid] = { nid, pid, (int8_t) (d + 1), 3, rows[d].fork_tok[2], fc,
                            nodes[pid].weight * fc, { (d < 4) ? (int8_t) (nid + 1) : (int8_t) -1, -1, -1 } };
                    }

                    struct heap_item {
                        float  weight;
                        int8_t depth;
                        int8_t branch;
                        int8_t id;
                        bool operator<(const heap_item & o) const {
                            if (weight != o.weight) {
                                return weight < o.weight;
                            }
                            if (depth != o.depth) {
                                return depth > o.depth;
                            }
                            return branch > o.branch;
                        }
                    };

                    const auto is_valid_tok = [&](llama_token tok) {
                        return tok >= 0 && tok < n_vocab_dft && !llama_vocab_is_eog(vocab_dft, tok);
                    };

                    // Batch #12 (100% lossless): Unified 1-Pass Hybrid Multi-Cand + Session SAM Graft (ids 17..26, 0.0 ms Pass-2)
                    // 1) Reuse anchor-aligned ext_sam_cands (per-seq + session) picking best agreement depth with main[0..4].
                    // 2) Fallback to per-seq SAM (min_match>=3, max_draft=15) then session SAM (min_match>=6, max_draft=15).
                    // 3) Merge with fork0 (nodes[5..9]) instead of discarding as dup_sib; drop disabled fork1/fork2 dup blocks.
                    int8_t sam_root_nid = -1;
                    bool sam_extended_main4 = false;
                    bool sam_from_session = false;
                    int32_t sam_match_len = 0;
                    int32_t sam_n_added = 0;
                    {
                        std::vector<llama_token> sam_branch;
                        int32_t best_m = -1;
                        if (ext_sam_cands != nullptr && seq_id >= 0 && (size_t) seq_id < ext_sam_cands->size()) {
                            for (const auto & cand : (*ext_sam_cands)[seq_id]) {
                                if (cand.toks.size() < 2) { continue; }
                                if (cand.from_session && cand.match_len < 6) { continue; }
                                if (!cand.from_session && cand.match_len < 3) { continue; }
                                int32_t cm = 0;
                                while (cm < (int32_t) cand.toks.size() && cm < 5 && cand.toks[(size_t) cm] == nodes[cm].tok) {
                                    cm++;
                                }
                                if (cm >= (int32_t) cand.toks.size()) { continue; }
                                const bool better =
                                    sam_branch.empty() ||
                                    (cm > best_m) ||
                                    (cm == best_m && !cand.from_session && sam_from_session) ||
                                    (cm == best_m && cand.from_session == sam_from_session && cand.match_len > sam_match_len) ||
                                    (cm == best_m && cand.from_session == sam_from_session && cand.match_len == sam_match_len && cand.toks.size() > sam_branch.size());
                                if (better) {
                                    best_m = cm;
                                    sam_branch = cand.toks;
                                    sam_match_len = cand.match_len;
                                    sam_from_session = cand.from_session;
                                }
                            }
                        }
                        if (sam_branch.empty() && dp.prompt != nullptr && dp.id_last != LLAMA_TOKEN_NULL && dp.prompt->size() + 1 >= 3) {
                            std::array<llama_token, 64> sam_tail;
                            const size_t p_take = std::min<size_t>(dp.prompt->size(), 63);
                            std::memcpy(sam_tail.data(), dp.prompt->data() + (dp.prompt->size() - p_take), p_take * sizeof(llama_token));
                            sam_tail[p_take] = dp.id_last;
                            const size_t tail_n = p_take + 1;
                            int32_t ml_q = 0;
                            if (ext_sams != nullptr && (size_t) seq_id < ext_sams->size() &&
                                dsv41_sam_query_branch(&(*ext_sams)[seq_id], sam_tail.data(), tail_n,
                                    /*max_draft=*/ 15, /*min_match=*/ 3, ext_vocab_tgt, ml_q, sam_branch) &&
                                !sam_branch.empty()) {
                                sam_match_len = ml_q;
                                sam_from_session = false;
                            } else if (ext_session_sam != nullptr && tail_n >= 6 &&
                                dsv41_sam_query_branch(ext_session_sam, sam_tail.data(), tail_n,
                                    /*max_draft=*/ 15, /*min_match=*/ 6, ext_vocab_tgt, ml_q, sam_branch) &&
                                !sam_branch.empty()) {
                                sam_match_len = ml_q;
                                sam_from_session = true;
                            } else {
                                sam_branch.clear();
                            }
                        }
                        if (!sam_branch.empty()) {
                            int32_t m = 0;
                            while (m < (int32_t) sam_branch.size() && m < 5 && sam_branch[(size_t) m] == nodes[m].tok) {
                                m++;
                            }
                            if (m < (int32_t) sam_branch.size() && is_valid_tok(sam_branch[(size_t) m])) {
                                int8_t attach_pid = (m == 0) ? (int8_t) -1 : (int8_t) (m - 1);
                                int32_t sam_off = m;
                                bool on_fork0 = false;
                                // Merge with fork0 (nodes[5..9]) when diverging at root onto fork0[0] instead of discarding SAM
                                if (attach_pid == -1 && sam_branch[0] == nodes[5].tok && is_valid_tok(nodes[5].tok) &&
                                    nodes[5].tok != nodes[0].tok) {
                                    nodes[5].weight = std::max(nodes[5].weight, (1.0f - cal_main[0]) * 0.72f);
                                    int32_t fk = 1;
                                    while (fk < (int32_t) sam_branch.size() && fk < 5 &&
                                           is_valid_tok(nodes[5 + fk].tok) && sam_branch[(size_t) fk] == nodes[5 + fk].tok) {
                                        nodes[5 + fk].weight = std::max(nodes[5 + fk].weight, nodes[5 + fk - 1].weight * 0.85f);
                                        fk++;
                                    }
                                    attach_pid = (int8_t) (5 + fk - 1);
                                    sam_off = fk;
                                    on_fork0 = true;
                                }
                                if (sam_off < (int32_t) sam_branch.size() && is_valid_tok(sam_branch[(size_t) sam_off])) {
                                    const bool verb_m5 = !sam_from_session && sam_match_len >= 12 && attach_pid == 4;
                                    const float w0 = verb_m5 ? 0.94f :
                                        std::clamp(((attach_pid == 4 && sam_match_len >= 5) ? 0.48f : 0.36f) +
                                                   0.10f * (float) std::max<int32_t>(0, sam_match_len - 3),
                                                   0.36f, sam_from_session ? 0.80f : 0.92f);
                                    const float decay_sam = verb_m5 ? 0.93f : 0.85f;
                                    float cur_w = (attach_pid < 0) ? ((1.0f - cal_main[0]) * w0) : (nodes[attach_pid].weight * w0);
                                    if (attach_pid == 4 && verb_m5) {
                                        cur_w = std::max(cur_w, 0.85f);
                                    }
                                    const int32_t n_add = std::min<int32_t>(10, (int32_t) sam_branch.size() - sam_off);
                                    int32_t actual = 0;
                                    for (int32_t j = 0; j < n_add; ++j) {
                                        const llama_token t_s = sam_branch[(size_t) (sam_off + j)];
                                        if (!is_valid_tok(t_s)) { break; }
                                        const int8_t nid = (int8_t) (17 + actual);
                                        const int8_t pid = (actual == 0) ? attach_pid : (int8_t) (17 + actual - 1);
                                        if (actual > 0) {
                                            nodes[17 + actual - 1].children[0] = nid;
                                            cur_w *= decay_sam;
                                        }
                                        nodes[nid] = {
                                            /* .id       = */ nid,
                                            /* .parent   = */ pid,
                                            /* .depth    = */ (int8_t) (sam_off + actual + 1),
                                            /* .branch   = */ 4,
                                            /* .tok      = */ t_s,
                                            /* .conf     = */ verb_m5 ? 0.93f : 0.85f,
                                            /* .weight   = */ cur_w,
                                            /* .children = */ { (int8_t) -1, (int8_t) -1, (int8_t) -1 },
                                        };
                                        actual++;
                                    }
                                    if (actual > 0) {
                                        sam_n_added = actual;
                                        if (attach_pid < 0) {
                                            sam_root_nid = 17;
                                        } else if (on_fork0) {
                                            nodes[attach_pid].children[1] = 17;
                                        } else {
                                            nodes[attach_pid].children[2] = 17;
                                            if (attach_pid == 4) { sam_extended_main4 = true; }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Batch #12: Pass-2 inside Tree costs +16.64 ms for <=2 depth nodes and regresses -2.3 t/s; default OFF.
                    static const bool tree_pass2_env = [] {
                        const char * v = getenv("LLAMA_DSPARK_TREE_PASS2");
                        return v != nullptr && *v != '\0' && std::atoi(v) != 0;
                    }();
                    static const float tree_p2_tail_floor = [] {
                        const char * v = getenv("LLAMA_DSPARK_P2_TAIL_FLOOR");
                        return (v != nullptr && *v != '\0') ? std::clamp((float) std::atof(v), 0.0f, 0.90f) : 0.35f;
                    }();
                    if (tree_pass2_env && two_pass_enabled && !sam_extended_main4 && nodes[4].weight >= 0.15f &&
                        cal_main[4] >= tree_p2_tail_floor &&
                        is_valid_tok(nodes[4].tok) && n_draft_req_vec[seq_id] > 5) {
                        const int32_t p2_pos0 = (int32_t) std::max<llama_pos>(0, dp.pos0 - (((size_t) seq_id < rewind_origin.size()) ? rewind_origin[seq_id] : 0)) + 5;
                        const int32_t rem_ctx = (int32_t) std::min<uint64_t>(5,
                            llama_n_ctx_seq(ctx_dft) > (uint64_t) p2_pos0 ? (llama_n_ctx_seq(ctx_dft) - (uint64_t) p2_pos0) : 0);
                        const int32_t p2_len = std::clamp<int32_t>(std::min<int32_t>(n_draft_req_vec[seq_id] - 5, rem_ctx), 0, 5);
                        if (p2_len > 0) {
                            batch.clear();
                            batch.add(nodes[4].tok, p2_pos0 + 0, seq_id, true);
                            for (int32_t j = 1; j < p2_len; ++j) {
                                batch.add(mask_token_id, p2_pos0 + j, seq_id, true);
                            }
                            llama_dspark_set_tree_pass(false);
                            const int64_t t_tp2_start_us = dspark_gate ? ggml_time_us() : 0;
                            const int ret_p2 = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                            llama_dspark_set_tree_pass(true);
                            if (dspark_gate && ret_p2 == 0) {
                                const double tp2_ms = (double) (ggml_time_us() - t_tp2_start_us) * 1e-3;
                                gate_cost.add_pass_ms(tp2_ms);
                                gate_cost_fast.add_pass_ms(tp2_ms);
                            }
                            if (ret_p2 == 0) {
                                const float * conf2 = llama_get_embeddings_nextn(ctx_dft);
                                auto * smpl_p2 = smpls[seq_id].get();
                                float pw = nodes[4].weight;
                                bool attached = false;
                                for (int32_t j = 0; j < p2_len; ++j) {
                                    const bool has_bc_t = (size_t) seq_id < backend_chains.size() && backend_chains[seq_id] != nullptr;
                                    const llama_token tok2 = spec_fast_greedy_sample(smpl_p2, ctx_dft, j, has_bc_t, n_vocab_dft, /*accept_smpl=*/false);
                                    if (!is_valid_tok(tok2)) { break; }
                                    const float raw_c2 = (conf2 != nullptr) ? std::clamp(conf2[(size_t) j * n_embd_dec], 0.0f, 1.0f) : 0.5f;
                                    const float cal_c2 = (dspark_gate && calib.obs >= 32)
                                        ? (float) calib.prob(5 + j, raw_c2)
                                        : raw_c2;
                                    pw *= cal_c2;
                                    const int8_t nid = (int8_t) (27 + j);
                                    const int8_t pid = (j == 0) ? (int8_t) 4 : (int8_t) (27 + j - 1);
                                    nodes[nid] = {
                                        /* .id       = */ nid,
                                        /* .parent   = */ pid,
                                        /* .depth    = */ (int8_t) (6 + j),
                                        /* .branch   = */ 0,
                                        /* .tok      = */ tok2,
                                        /* .conf     = */ cal_c2,
                                        /* .weight   = */ pw,
                                        /* .children = */ { (j + 1 < p2_len) ? (int8_t) (nid + 1) : (int8_t) -1, (int8_t) -1, (int8_t) -1 },
                                    };
                                    if (!attached) {
                                        nodes[4].children[0] = 27;
                                        attached = true;
                                    }
                                }
                            }
                        }
                    }

                    // i544 (D-P1-13 Token Recycling): 0.0 ms host adjacency-matrix graft into free slots nodes[27..29]
                    // when Pass-2 didn't fire and SAM didn't extend main[4], plus fork0 empirical prior reinforcement.
                    bool recycle_attached = false;
                    if (token_recycle.enabled && !token_recycle.rows.empty()) {
                        if (is_valid_tok(nodes[5].tok) && nodes[5].tok != nodes[0].tok &&
                            token_recycle.contains_cand(dp.id_last, nodes[5].tok, 2)) {
                            nodes[5].weight = std::max(nodes[5].weight, (1.0f - cal_main[0]) * 0.45f);
                        }
                        if (!sam_extended_main4 && nodes[4].children[0] < 0 && nodes[4].weight >= 0.12f &&
                            is_valid_tok(nodes[4].tok) && n_draft_req_vec[seq_id] > 5) {
                            llama_token prev_r = nodes[3].tok;
                            llama_token cur_r = nodes[4].tok;
                            float pw_r = nodes[4].weight;
                            int32_t r_added = 0;
                            for (int32_t j = 0; j < 3; ++j) {
                                llama_token nxt = LLAMA_TOKEN_NULL;
                                const bool got = token_recycle.query_bigram(prev_r, cur_r, nxt) ||
                                                 token_recycle.query_top1(cur_r, 2, nxt);
                                if (!got || !is_valid_tok(nxt) || nxt == cur_r) {
                                    break;
                                }
                                const float rc = std::max(0.25f, 0.55f - 0.10f * (float) j);
                                pw_r *= rc;
                                const int8_t nid = (int8_t) (27 + j);
                                const int8_t pid = (j == 0) ? (int8_t) 4 : (int8_t) (27 + j - 1);
                                nodes[nid] = {
                                    /* .id       = */ nid,
                                    /* .parent   = */ pid,
                                    /* .depth    = */ (int8_t) (6 + j),
                                    /* .branch   = */ 0,
                                    /* .tok      = */ nxt,
                                    /* .conf     = */ rc,
                                    /* .weight   = */ pw_r,
                                    /* .children = */ { (int8_t) -1, (int8_t) -1, (int8_t) -1 },
                                };
                                if (j == 0) {
                                    nodes[4].children[0] = nid;
                                } else {
                                    nodes[27 + j - 1].children[0] = nid;
                                }
                                prev_r = cur_r;
                                cur_r = nxt;
                                r_added++;
                            }
                            if (r_added > 0) {
                                recycle_attached = true;
                                token_recycle.n_grafts += (uint64_t) r_added;
                            }
                        }
                    }

                    // i318/i354/i422/i430/i436/i437/i447.1: Fixed-bucket B in {6, 8} depth-first expert-coherent speculative tree
                    // Cap to <= 7 draft nodes (B_real <= 8 == MMVQ_MAX_BATCH_SIZE on RDNA4 MXFP4 -> 100% HIP graph capture, 2 buckets = 164 graphs).
                    // Stay in B=6 bucket on low-confidence steps (nodes[4].weight < 0.15 and no SAM) to avoid CPU MoE inflation.
                    static const bool tree_fork0_b8 = [] {
                        const char * v = getenv("LLAMA_DSPARK_TREE_FORK0_B8");
                        return v == nullptr || *v == '\0' || std::atoi(v) != 0;
                    }();
                    static const float tree_fork0_min_w = [] {
                        const char * v = getenv("LLAMA_DSPARK_TREE_FORK0_MIN_W");
                        return (v != nullptr && *v != '\0') ? std::clamp((float) std::atof(v), 0.02f, 0.60f) : 0.04f;
                    }();
                    static const float tree_min_w_env = [] {
                        const char * v = getenv("LLAMA_DSPARK_TREE_MIN_W");
                        return (v != nullptr && *v != '\0') ? std::clamp((float) std::atof(v), 0.02f, 0.30f) : 0.04f;
                    }();
                    static const bool tree_verb_b16 = [] {
                        const char * v = getenv("LLAMA_DSPARK_TREE_VERB_B16");
                        return v == nullptr || *v == '\0' || std::atoi(v) != 0;
                    }();
                    // B=6 -> B=8 costs ~1.7 ms total (~0.85 ms/node -> break-even survival ~0.033); avoid starving fork0/main[4].
                    const float tree_min_w = tree_min_w_env;
                    const bool pass2_active = is_valid_tok(nodes[27].tok) && std::isfinite(nodes[27].weight) && nodes[27].weight >= 0.10f && !recycle_attached;
                    const bool fork0_active = tree_fork0_b8 && !pass2_active &&
                                              is_valid_tok(nodes[5].tok) && nodes[5].tok != nodes[0].tok &&
                                              std::isfinite(nodes[5].weight) && nodes[5].weight >= std::max(tree_fork0_min_w, tree_min_w) &&
                                              (params.p_min <= 0.0f || nodes[5].conf >= params.p_min);
                    // Only cross B>8 cliff when per-seq verbatim SAM (match_len>=12) agrees with ALL 5 main tokens (17+ matched tokens!).
                    const bool verb_sam_b16 = tree_verb_b16 && !sam_from_session &&
                                              sam_match_len >= 12 && sam_extended_main4 && sam_n_added >= 2 &&
                                              n_draft_req_vec[seq_id] >= 8;
                    static const bool specfit_snell_on = [] { const char * v = getenv("LLAMA_DSPARK_SPECFIT_SNELL"); return v != nullptr && *v != '\0' && std::atoi(v) != 0; }();
                    const bool no_aux_branch = (!pass2_active && !fork0_active && sam_root_nid < 0 && sam_n_added == 0);
                    const bool low_conf_b6  = no_aux_branch && (!std::isfinite(nodes[4].weight) || nodes[4].weight < 0.15f);
                    int32_t target_nodes = verb_sam_b16 ? 15 : (low_conf_b6 ? 5 : 7);
                    // i550 (SpecFit x SnellContract): Empirical coupon-collector contraction B in {3,4,6,8} on high-entropy prose
                    if (specfit_snell_on && no_aux_branch && !verb_sam_b16) {
                        const float w1 = std::isfinite(nodes[1].weight) ? nodes[1].weight : 0.0f;
                        const float w2 = std::isfinite(nodes[2].weight) ? nodes[2].weight : 0.0f;
                        if (w1 < 0.10f && w2 < 0.03f) { target_nodes = 3; }
                        else if (w2 < 0.08f)          { target_nodes = 4; }
                    }
                    const int32_t max_nodes = std::min<int32_t>(target_nodes, n_draft_req_vec[seq_id]);
                    std::priority_queue<heap_item> pq;
                    std::vector<int8_t> selected;
                    selected.reserve((size_t) std::max<int32_t>(0, max_nodes));

                    const auto push_node = [&](int8_t nid) {
                        if (nid < 0 || nid >= 32) {
                            return;
                        }
                        // i447: Suppress shallow wide forks (fork1: 10..13, fork2: 14..16) that inflate unique CPU MoE experts;
                        // gate fork0 (5..9) to high-EV steps when Pass-2 didn't fire.
                        if (nid >= 10 && nid <= 16) {
                            if (!(specfit_snell_on && nid == 10 && !pass2_active && nodes[0].weight >= 0.55f &&
                                  nodes[10].weight >= 0.14f && nodes[10].weight > nodes[4].weight)) {
                                return;
                            }
                        }
                        if (nid >= 5 && nid <= 9 && (pass2_active || nodes[5].weight < tree_fork0_min_w)) {
                            return;
                        }
                        const auto & nd = nodes[nid];
                        if (!is_valid_tok(nd.tok) || !std::isfinite(nd.weight)) {
                            return;
                        }
                        if (params.p_min > 0.0f && nd.conf < params.p_min) {
                            return;
                        }
                        if (nid != 0 && nd.weight < tree_min_w) {
                            return;
                        }
                        if (nid == 5 && nd.tok == nodes[0].tok && is_valid_tok(nodes[0].tok)) {
                            return;
                        }
                        pq.push({ nd.weight, nd.depth, nd.branch, nid });
                    };

                    if (max_nodes > 0) {
                        push_node(0); // main[0]
                        push_node(5); // fork0[0]
                        if (sam_root_nid >= 0) {
                            push_node(sam_root_nid); // SAM branch-4 root
                        }
                    }
                    while (!pq.empty() && (int32_t) selected.size() < max_nodes) {
                        const auto top = pq.top();
                        pq.pop();
                        selected.push_back(top.id);
                        for (int8_t ch : nodes[top.id].children) {
                            if (ch >= 0) {
                                push_node(ch);
                            }
                        }
                    }

                    // i550 (D-P1-08/20 AM-05 Renewal-Rate Optimal Stopping): exact E[acc](m)/(dspark+c_pava[m]) at m=6 vs m_full
                    static const bool renewal_stop_on = [] { const char * v = getenv("LLAMA_DSPARK_RENEWAL_STOP"); return v == nullptr || *v == '\0' || std::atoi(v) != 0; }();
                    if (renewal_stop_on && !verb_sam_b16 && selected.size() > 5 && selected.size() <= 7 &&
                        dspark_gate && gate_cost.pava_enabled && gate_cost.warm_steps >= 8) {
                        double e_6 = 1.0;
                        for (size_t i = 0; i < 5; ++i) { e_6 += std::clamp((double) nodes[selected[i]].weight, 0.0, 1.0); }
                        double e_full = e_6;
                        for (size_t i = 5; i < selected.size(); ++i) { e_full += std::clamp((double) nodes[selected[i]].weight, 0.0, 1.0); }
                        const int m_full = (int) selected.size() + 1;
                        const double t_6    = gate_cost.dspark_pass_ms + gate_cost.c_pava[6];
                        const double t_full = gate_cost.dspark_pass_ms + gate_cost.c_pava[m_full];
                        if (t_6 > 1.0 && t_full > 1.0 && (e_6 / t_6) > (e_full / t_full)) { selected.resize(5); }
                    }

                    std::sort(selected.begin(), selected.end(), [&](int8_t a, int8_t b) {
                        if (nodes[a].depth != nodes[b].depth) {
                            return nodes[a].depth < nodes[b].depth;
                        }
                        return nodes[a].branch < nodes[b].branch;
                    });

                    std::array<int8_t, 32> batch_idx_of_node;
                    batch_idx_of_node.fill(-1);
                    for (size_t k = 0; k < selected.size(); ++k) {
                        batch_idx_of_node[selected[k]] = (int8_t) (k + 1);
                    }

                    auto & tree = *dp.result_tree;
                    tree.clear();
                    tree.tokens.reserve(selected.size());
                    tree.parent.reserve(selected.size());
                    tree.depth.reserve(selected.size());

                    for (size_t k = 0; k < selected.size(); ++k) {
                        const auto & nd = nodes[selected[k]];
                        const int8_t p = (nd.parent < 0) ? 0 : batch_idx_of_node[nd.parent];
                        GGML_ASSERT(p >= 0 && p < (int8_t) (k + 1));
                        GGML_ASSERT(nd.depth == (p == 0 ? 1 : tree.depth[p - 1] + 1));
                        GGML_ASSERT(k == 0 || nd.depth >= tree.depth[k - 1]);
                        tree.tokens.push_back(nd.tok);
                        tree.parent.push_back(p);
                        tree.depth.push_back(nd.depth);
                    }

                    // i436 + Batch #12: Record main-chain raw confidences, SAM extend hits, and tree node count in gate telemetry
                    if (ext_sam_extends != nullptr && sam_n_added > 0) {
                        for (int8_t sid : selected) {
                            if (sid >= 17) {
                                (*ext_sam_extends)++;
                                break;
                            }
                        }
                    }
                    if (dspark_gate && (size_t) seq_id < last_conf.size()) {
                        for (int32_t d = 0; d < 5 && d < DraftCalib::kPos; ++d) {
                            last_conf[seq_id][d] = rows[d].conf_main;
                        }
                        last_k_dspark[seq_id] = 5;
                        gate_sum_k += selected.size();
                        gate_calls++;
                    }
                    if (tree.tokens.size() < (size_t) params.n_min) {
                        tree.clear();
                    }
                    result = tree.tokens;
                    continue;
                }
            }

            const bool   seq_burst           = (size_t) seq_id < burst_active.size() && burst_active[seq_id];
            const double seq_g_thr           = std::max(seq_burst ? (g_thr * 0.75) : g_thr, min_thr_env);
            const float  eff_two_pass_thresh = seq_burst ? std::min(two_pass_thresh, 0.35f) : two_pass_thresh;

            // DSpark: read from the first draft slot, truncate below the confidence threshold (or GateCost / Bellman K*)
            auto & c_prob = seq_c_prob[seq_id];
            c_prob.fill(0.0f);
            int32_t eff_block_tokens = n_block_tokens;
            const int32_t k_raw = std::max<int32_t>(0, std::min<int32_t>(single_block_max, n_block_tokens - i_draft_beg));
            if (conf != nullptr && k_raw > 0 && (dspark_gate || bellman.enabled || two_pass_enabled || force_pass2_regime_a)) {
                for (int32_t k = 0; k < k_raw; ++k) {
                    c_prob[k] = std::clamp(conf[(size_t) (beg + i_draft_beg + k) * n_embd_dec], 0.0f, 1.0f);
                }
                if (dspark_gate) {
                    for (int32_t k = 0; k < k_raw && k < DraftCalib::kPos; ++k) {
                        last_conf[seq_id][k] = c_prob[k];
                    }
                    // i321 / i350: Use fast-regime threshold unconditionally once calibrated (eliminates sv4 cliff starvation)
                    double eff_thr = seq_g_thr;
                    if (!no_fast_split_env && gate_cost_fast.s0 >= 4.0) {
                        gate_cost_fast.prior_w = 0.25;
                        const double fast_thr = std::max((gate_cost_fast.lambda() * gate_cost_fast.dc()) * (seq_burst ? 0.75 : 1.0), min_thr_env);
                        eff_thr = std::min(eff_thr, fast_thr);
                    }
                    // i341: When marginal verify cost dc <= 10ms, soften eff_thr (0.75x) so Pass-1 doesn't
                    // prematurely discard already-computed tokens 3..4 and block Pass-2 chaining.
                    if (!no_fast_split_env && gate_cost_fast.s0 >= 4.0 && gate_cost_fast.dc() <= GateCost::low_dc_ms_val()) {
                        eff_thr = std::max(eff_thr * 0.75, min_thr_env);
                    }
                    int32_t kk = 0;
                    if (gate_cost.pava_enabled) {
                        kk = gate_cost.select_evict_k(calib, c_prob.data(), k_raw, min_thr_env, seq_burst);
                    } else {
                        double sv = 1.0;
                        while (kk < k_raw && (sv *= calib.prob(kk, c_prob[kk])) >= eff_thr) {
                            ++kk;
                        }
                    }
                    eff_block_tokens = i_draft_beg + kk;
                    gate_truncated[seq_id] = (kk < k_raw);
                } else if (bellman.enabled) {
                    bellman.ewma_first_conf = 0.85f * bellman.ewma_first_conf + 0.15f * c_prob[0];
                    int32_t best_k = select_optimal_dspark_verify_len(c_prob.data(), k_raw);
                    if (best_k == 0 && c_prob[0] >= 0.50f) { best_k = 1; }
                    eff_block_tokens = i_draft_beg + best_k;
                }
            }
            for (int32_t i = i_draft_beg; i < eff_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (!dspark_gate && params.p_min > 0.0f && conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                const bool has_bc_p1 = (size_t) seq_id < backend_chains.size() && backend_chains[seq_id] != nullptr;
                const llama_token id = spec_fast_greedy_sample(smpl, ctx_dft, idx, has_bc_p1, n_vocab_dft, /*accept_smpl=*/true);

                LOG_DBG(" - seq_id %d, draft token pos %3d: %6d '%s'\n",
                        seq_id, i, id, common_token_to_piece(ctx_dft, id).c_str());

                result.push_back(id);
                if (llama_vocab_is_eog(vocab_dft, id)) {
                    break;
                }
            }

            // i507 (DSpark-Scored Multi-Candidate SAM Fusion, 100% lossless to target output):
            // First score any anchor-aligned pending SAM candidates (up to 4 per-seq + 4 session occurrences)
            // against DSpark Pass-1's predicted tokens [0..dspark_only_k-1]. Only extend on exact prefix agreement;
            // reject disagreeing short-match collisions instead of paying a wasted B=16 verify!
            const int32_t dspark_only_k = (int32_t) result.size();
            bool sam_skipped_pass2 = false;
            bool result_has_eog = false;
            for (const llama_token tk : result) {
                if (llama_vocab_is_eog(vocab_dft, tk)) { result_has_eog = true; break; }
            }
            static const bool scored_sam_on = [] {
                const char * v = getenv("LLAMA_DSPARK_SCORED_SAM");
                return v == nullptr || *v == '\0' || atoi(v) != 0;
            }();
            if (scored_sam_on && !result_has_eog && dspark_only_k >= 1 && ext_sam_cands != nullptr &&
                seq_id >= 0 && (size_t) seq_id < ext_sam_cands->size()) {
                const auto & cands = (*ext_sam_cands)[seq_id];
                const dsv41_sam_cand * best = nullptr;
                for (const auto & cand : cands) {
                    if (cand.toks.size() < (size_t) dspark_only_k + 2) { continue; }
                    if (dspark_only_k == 1 && cand.match_len < 4) { continue; }
                    bool ok = true;
                    for (int32_t j = 0; j < dspark_only_k; ++j) {
                        if (cand.toks[(size_t) j] != result[(size_t) j]) { ok = false; break; }
                    }
                    if (!ok) { continue; }
                    if (best == nullptr ||
                        (!cand.from_session && best->from_session) ||
                        (cand.from_session == best->from_session && cand.match_len > best->match_len)) {
                        best = &cand;
                    }
                }
                if (best != nullptr) {
                    int32_t cap_lim = std::min<int32_t>(ext_cap, n_draft_req_vec[seq_id]);
                    // Batch #6 (Twin break-even): K=16..24 only beats K=15 on verbatim per-seq copies (p>=0.96 -> match_len>=12).
                    if (best->from_session || best->match_len < 12 || !((size_t) seq_id < burst_active.size() && burst_active[seq_id])) {
                        cap_lim = std::min<int32_t>(cap_lim, 15);
                    } else {
                        cap_lim = std::min<int32_t>(cap_lim, 24);
                    }
                    const int32_t take = std::min<int32_t>(cap_lim, (int32_t) best->toks.size());
                    if (take >= dspark_only_k + 2) {
                        for (int32_t j = dspark_only_k; j < take; ++j) {
                            const llama_token t_ext = best->toks[(size_t) j];
                            if (t_ext == LLAMA_TOKEN_NULL || llama_vocab_is_eog(vocab_dft, t_ext)) { break; }
                            result.push_back(t_ext);
                        }
                        if ((int32_t) result.size() > dspark_only_k) {
                            if (ext_sam_extends) { (*ext_sam_extends)++; }
                            sam_skipped_pass2 = true;
                            pre_p2_sam_skips++;
                        }
                    }
                }
            }
            // i328.1: Pre-Pass-2 SAM suffix rollout (100% lossless) — tighten session_sam to min_match>=6, min_ext>=2
            if (!sam_skipped_pass2 && common_speculative_dspark_suffix_extend_enabled() && ext_sams != nullptr &&
                dspark_only_k >= 2 && !gate_truncated[seq_id] && !result_has_eog) {
                dsv41_sam * sam_ptr = (seq_id >= 0 && (size_t) seq_id < ext_sams->size()) ? &(*ext_sams)[seq_id] : nullptr;
                bool sam_ext_ok = (sam_ptr != nullptr && common_speculative_dspark_suffix_extend(dp, ext_vocab_tgt, ext_cap, sam_ptr, 5, 2));
                if (!sam_ext_ok && ext_session_sam != nullptr) {
                    const int32_t sess_min_l = scored_sam_on ? 6 : 5;
                    sam_ext_ok = common_speculative_dspark_suffix_extend(dp, ext_vocab_tgt, ext_cap, ext_session_sam, sess_min_l, 2, /*sync_sam=*/false);
                }
                if (sam_ext_ok) {
                    if (ext_sam_extends) { (*ext_sam_extends)++; }
                    sam_skipped_pass2 = true;
                    pre_p2_sam_skips++;
                }
            }

            // i310: Full-block 2-pass (and adaptive 3-pass) DSpark continuation up to B<=16 (n_draft<=15)
            if (!sam_skipped_pass2 && (two_pass_enabled || force_pass2_regime_a) && !gate_truncated[seq_id] && conf != nullptr &&
                (int32_t) result.size() == single_block_max &&
                n_draft_req_vec[seq_id] >= single_block_max + 1 &&
                (uint64_t) dp.pos0 + single_block_max + 1 < llama_n_ctx_seq(ctx_dft)) {
                bool has_eog = false;
                for (const llama_token tok : result) {
                    if (llama_vocab_is_eog(vocab_dft, tok)) {
                        has_eog = true;
                        break;
                    }
                }
                if (!has_eog) {
                    static const bool amortized_ev_on = [] {
                        const char * v = getenv("LLAMA_DSPARK_AMORTIZED_EV");
                        return v == nullptr || *v == '\0' || atoi(v) != 0;
                    }();
                    static const int32_t nb_k_cap_p2 = [] {
                        const char * v = getenv("LLAMA_DSPARK_NONBURST_K_CAP");
                        return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 1, GateCost::kMaxRows - 1) : 7;
                    }();
                    static const double b9_cliff_ms = [] {
                        double c = 28.0; // measured ubatch>8 1.435x split-amp cliff (65ms * 0.435 = 28.3ms)
                        if (const char * v = getenv("LLAMA_DSPARK_B9_CLIFF_MS"); v && *v) {
                            char * end = nullptr;
                            const double parsed = std::strtod(v, &end);
                            if (end != v && std::isfinite(parsed)) { c = std::clamp(parsed, 0.0, 80.0); }
                        }
                        return c;
                    }();
                    float prod_conf = 1.0f;
                    double sv5 = 1.0;
                    double e5  = 1.0;
                    for (int32_t k = 0; k < single_block_max; ++k) {
                        prod_conf *= c_prob[k];
                        sv5 *= calib.prob(k, c_prob[k]);
                        e5  += sv5;
                    }
                    const bool seq_burst = (size_t) seq_id < burst_active.size() && burst_active[seq_id];
                    const float p2_min_prod = seq_burst ? std::min(eff_two_pass_thresh, 0.35f) : eff_two_pass_thresh;
                    const GateCost & gc_p2_chk = (!no_fast_split_env && gate_cost_fast.s0 >= 4.0) ? gate_cost_fast : gate_cost;
                    const double p2_gc_thr = std::max((gc_p2_chk.lambda() * gc_p2_chk.dc_at(single_block_max)) * (seq_burst ? 0.80 : 1.0), min_thr_env);
                    bool by_calib = false;
                    if (gate_cost.pava_enabled && amortized_ev_on) {
                        // i508: Amortize the full Pass-2 GPU pass across all 5 parallel tokens [d_5..d_9]
                        // instead of probe6 charging 10.5 ms to 1 single marginal token (causal only!).
                        const double cur_rate = e5 / std::max(1.0, gate_cost.dspark_pass_ms + gate_cost.c_pava[single_block_max + 1]);
                        const int32_t i_prev2 = std::max<int32_t>(0, single_block_max - 2);
                        const double p_proj = std::clamp(0.5 * (calib.prob(i_prev2, c_prob[i_prev2]) + calib.prob(single_block_max - 1, c_prob[single_block_max - 1])) * 0.94, 0.25, 0.90);
                        double sv_p = sv5, e_p = e5, best_p2_rate = cur_rate;
                        const int32_t k_p2_max = seq_burst ? (GateCost::kMaxRows - 1) : std::min<int32_t>(nb_k_cap_p2, GateCost::kMaxRows - 1);
                        for (int32_t m = 1; m <= 5 && (single_block_max + m) <= k_p2_max; ++m) {
                            sv_p *= p_proj;
                            e_p  += sv_p;
                            const int32_t k_p = single_block_max + m;
                            const double cliff = (b9_cliff_ms > 0.0 && k_p + 1 > 8) ? b9_cliff_ms : 0.0;
                            const double r_p = e_p / std::max(1.0, 2.0 * gate_cost.dspark_pass_ms + gate_cost.c_pava[k_p + 1] + cliff);
                            if (r_p > best_p2_rate) { best_p2_rate = r_p; }
                        }
                        const double p_tail = calib.prob(single_block_max - 1, c_prob[single_block_max - 1]);
                        static const double p2_tail_floor = [] {
                            double f = 0.35;
                            if (const char * v = getenv("LLAMA_DSPARK_P2_TAIL_FLOOR"); v && *v) {
                                char * end = nullptr;
                                const double parsed = std::strtod(v, &end);
                                if (end != v && std::isfinite(parsed)) { f = std::clamp(parsed, 0.0, 0.95); }
                            }
                            return f;
                        }();
                        by_calib = (p_tail >= p2_tail_floor) && (best_p2_rate > cur_rate);
                    } else if (gate_cost.pava_enabled) {
                        if (c_prob[single_block_max - 1] >= 0.45f) {
                            std::array<float, 6> probe6{};
                            for (int32_t j = 0; j < single_block_max && j < 5; ++j) { probe6[j] = c_prob[j]; }
                            probe6[single_block_max] = c_prob[single_block_max - 1];
                            by_calib = (gate_cost.select_evict_k(calib, probe6.data(), single_block_max + 1, min_thr_env, seq_burst) > single_block_max);
                        }
                    } else {
                        by_calib = (calib.prob(single_block_max - 1, c_prob[single_block_max - 1]) >= 0.38) &&
                                   (sv5 >= std::max(0.20, p2_gc_thr));
                    }
                    const bool allow_p2_fallback = !gate_cost.pava_enabled || (!amortized_ev_on && seq_burst);
                    if (force_pass2_regime_a || by_calib || (allow_p2_fallback && c_prob[single_block_max - 1] >= 0.45f && prod_conf >= p2_min_prod)) {
                        need_pass2[seq_id] = true;
                        any_pass2 = true;
                    }
                }
            }

            if (!need_pass2[seq_id] && result.size() < (size_t) params.n_min) {
                result.clear();
            }
            if (!need_pass2[seq_id] && tree_linear_mode[seq_id]) {
                populate_linear_tree(dp.result_tree, result);
            }
            if (!need_pass2[seq_id] && dspark_gate) {
                last_k_dspark[seq_id] = std::min<int32_t>(dspark_only_k, DraftCalib::kPos);
                gate_sum_k += dspark_only_k;
                gate_calls++;
            }
        }

        if (any_pass2) {
            batch.clear();
            std::vector<int32_t> i_p2_beg(n_seq, -1);
            std::vector<int32_t> p2_len_vec(n_seq, 0);
            // i310: Full-block Pass-2 [d_4, M, M, M, M] at [pos0+5 .. pos0+9] predicts up to 5 tokens (d_5..d_9)
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!need_pass2[seq_id]) {
                    continue;
                }
                const auto & dp = dparams[seq_id];
                const llama_token anchor_tok = dp.result->back();
                const int32_t p2_pos0 = (int32_t) dp.pos0 + single_block_max;
                const int32_t rem_req = n_draft_req_vec[seq_id] - single_block_max;
                const int32_t rem_ctx = (int32_t) std::min<uint64_t>((uint64_t) single_block_max,
                        llama_n_ctx_seq(ctx_dft) > (uint64_t) p2_pos0 ? (llama_n_ctx_seq(ctx_dft) - (uint64_t) p2_pos0) : 0);
                const int32_t p2_len  = std::clamp<int32_t>(std::min(rem_req, rem_ctx), 1, single_block_max);
                p2_len_vec[seq_id] = p2_len;
                i_p2_beg[seq_id]   = batch.size();
                batch.add(anchor_tok, p2_pos0 + 0, seq_id, true);
                for (int32_t j = 1; j < p2_len; ++j) {
                    batch.add(mask_token_id, p2_pos0 + j, seq_id, true);
                }
            }

            // i434: Disable width-4 tree rollout during Pass-2 linear chaining
            llama_dspark_set_tree_pass(false);
            const int64_t t_p2_start_us = dspark_gate ? ggml_time_us() : 0;
            const int ret2 = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            llama_dspark_set_tree_pass(true);
            if (dspark_gate && ret2 == 0) {
                const double p2_ms = (double) (ggml_time_us() - t_p2_start_us) * 1e-3;
                gate_cost.add_pass_ms(p2_ms);
                gate_cost_fast.add_pass_ms(p2_ms);
            }
            std::vector<bool> need_pass3(n_seq, false);
            bool any_pass3 = false;
            if (ret2 != 0) {
                LOG_WRN("%s: Pass-2 llama_process returned %d (keeping Pass-1 drafts)\n", __func__, ret2);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (need_pass2[seq_id]) {
                        if (dparams[seq_id].result->size() < (size_t) params.n_min) {
                            dparams[seq_id].result->clear();
                        }
                        if (tree_linear_mode[seq_id]) {
                            populate_linear_tree(dparams[seq_id].result_tree, *dparams[seq_id].result);
                        }
                        if (dspark_gate) {
                            last_k_dspark[seq_id] = std::min<int32_t>((int32_t) dparams[seq_id].result->size(), DraftCalib::kPos);
                            gate_sum_k += dparams[seq_id].result->size();
                            gate_calls++;
                        }
                    }
                }
            } else {
                const float * conf2 = (params.p_min > 0.0f || dspark_gate || bellman.enabled)
                    ? llama_get_embeddings_nextn(ctx_dft)
                    : nullptr;
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_p2_beg[seq_id] < 0) {
                        continue;
                    }
                    auto & dp     = dparams[seq_id];
                    auto * smpl   = smpls[seq_id].get();
                    auto & result = *dp.result;
                    const int32_t beg2   = i_p2_beg[seq_id];
                    const int32_t p2_len = p2_len_vec[seq_id];

                    int32_t keep_p2 = p2_len;
                    double sv_after_p2 = 0.0;
                    const bool   seq_burst = (size_t) seq_id < burst_active.size() && burst_active[seq_id];
                    const GateCost & gc_p2 = (!no_fast_split_env && gate_cost_fast.s0 >= 4.0) ? gate_cost_fast : gate_cost;
                    const double burst_mul = (seq_burst ? 0.80 : 1.0) * ((!no_fast_split_env && gc_p2.s0 >= 4.0 && gc_p2.dc() <= 10.0) ? 0.75 : 1.0);
                    const double lam_p2    = gc_p2.lambda() * burst_mul;
                    double seq_g_thr       = std::max(lam_p2 * gc_p2.dc_at(single_block_max), min_thr_env);
                    if (dspark_gate && conf2 != nullptr) {
                        auto & c_prob = seq_c_prob[seq_id];
                        for (int32_t j = 0; j < p2_len && (single_block_max + j) < DraftCalib::kPos; ++j) {
                            c_prob[single_block_max + j]    = std::clamp(conf2[(size_t) (beg2 + j) * n_embd_dec], 0.0f, 1.0f);
                            last_conf[seq_id][single_block_max + j] = c_prob[single_block_max + j];
                        }
                        double sv = 1.0;
                        for (int32_t j = 0; j < single_block_max; ++j) {
                            sv *= calib.prob(j, c_prob[j]);
                        }
                        static const bool amortized_ev_p2 = [] {
                            const char * v = getenv("LLAMA_DSPARK_AMORTIZED_EV");
                            return v == nullptr || *v == '\0' || atoi(v) != 0;
                        }();
                        static const int32_t nb_k_cap_keep2 = [] {
                            const char * v = getenv("LLAMA_DSPARK_NONBURST_K_CAP");
                            return (v != nullptr && *v != '\0') ? std::clamp(atoi(v), 1, GateCost::kMaxRows - 1) : 7;
                        }();
                        static const double b9_cliff_p2 = [] {
                            double c = 28.0; // measured ubatch>8 1.435x split-amp cliff
                            if (const char * v = getenv("LLAMA_DSPARK_B9_CLIFF_MS"); v && *v) {
                                char * end = nullptr;
                                const double parsed = std::strtod(v, &end);
                                if (end != v && std::isfinite(parsed)) { c = std::clamp(parsed, 0.0, 80.0); }
                            }
                            return c;
                        }();
                        if (gate_cost.pava_enabled && amortized_ev_p2) {
                            // i508 + Batch #5: Direct EV maximization capped at nb_k_cap (default 7 => B<=8) when !seq_burst
                            const int32_t solo_lim = seq_burst ? (GateCost::kMaxRows - 1) : nb_k_cap_keep2;
                            const int32_t lim_p2 = std::min<int32_t>(single_block_max + p2_len, solo_lim);
                            double best_r = 1.0 / std::max(1.0, gate_cost.c_pava[1]);
                            double sv_k = 1.0, e_k = 1.0;
                            int32_t best_tot = 0;
                            for (int32_t k = 1; k <= lim_p2; ++k) {
                                sv_k *= calib.prob(k - 1, c_prob[k - 1]);
                                if (sv_k < 0.05) { break; }
                                e_k += sv_k;
                                const int32_t np = (k + 4) / 5;
                                const double cliff = (b9_cliff_p2 > 0.0 && k + 1 > 8) ? b9_cliff_p2 : 0.0;
                                const double rk = e_k / std::max(1.0, (double) np * gate_cost.dspark_pass_ms + gate_cost.c_pava[k + 1] + cliff);
                                if (rk > best_r) { best_r = rk; best_tot = k; }
                            }
                            keep_p2 = std::clamp<int32_t>(best_tot - single_block_max, 0, p2_len);
                            for (int32_t j = 0; j < keep_p2; ++j) {
                                sv *= calib.prob(single_block_max + j, c_prob[single_block_max + j]);
                            }
                        } else if (gate_cost.pava_enabled) {
                            const int32_t best_tot = gate_cost.select_evict_k(calib, c_prob.data(), single_block_max + p2_len, min_thr_env, seq_burst);
                            keep_p2 = std::clamp<int32_t>(best_tot - single_block_max, 0, p2_len);
                            for (int32_t j = 0; j < keep_p2; ++j) {
                                sv *= calib.prob(single_block_max + j, c_prob[single_block_max + j]);
                            }
                        } else {
                            keep_p2 = 0;
                            while (keep_p2 < p2_len && (single_block_max + keep_p2) < DraftCalib::kPos) {
                                const int32_t pos_k = single_block_max + keep_p2;
                                const double thr_k  = std::max(lam_p2 * gc_p2.dc_at(pos_k), min_thr_env);
                                const double next_sv = sv * calib.prob(pos_k, c_prob[pos_k]);
                                if (next_sv < thr_k) {
                                    break;
                                }
                                sv = next_sv;
                                seq_g_thr = thr_k;
                                ++keep_p2;
                            }
                        }
                        sv_after_p2 = sv;
                    } else if (bellman.enabled && conf2 != nullptr) {
                        auto & c_prob = seq_c_prob[seq_id];
                        for (int32_t j = 0; j < p2_len && (single_block_max + j) < DraftCalib::kPos; ++j) {
                            c_prob[single_block_max + j] = std::clamp(conf2[(size_t) (beg2 + j) * n_embd_dec], 0.0f, 1.0f);
                        }
                        const int32_t best_total_k = select_optimal_dspark_verify_len(c_prob.data(), single_block_max + p2_len);
                        keep_p2 = std::clamp<int32_t>(best_total_k - single_block_max, 0, p2_len);
                    }

                    bool p2_eog = false;
                    for (int32_t i = 0; i < keep_p2; ++i) {
                        const int32_t idx = beg2 + i;
                        if (!dspark_gate && params.p_min > 0.0f && conf2 && conf2[(size_t) idx * n_embd_dec] < params.p_min) {
                            break;
                        }
                        const bool has_bc_p2 = (size_t) seq_id < backend_chains.size() && backend_chains[seq_id] != nullptr;
                        const llama_token id = spec_fast_greedy_sample(smpl, ctx_dft, idx, has_bc_p2, n_vocab_dft, /*accept_smpl=*/true);
                        LOG_DBG(" - seq_id %d, draft2 token pos %3d: %6d '%s'\n",
                                seq_id, single_block_max + i, id, common_token_to_piece(ctx_dft, id).c_str());
                        result.push_back(id);
                        if (llama_vocab_is_eog(vocab_dft, id)) {
                            p2_eog = true;
                            break;
                        }
                    }

                    // i310 / i347: Adaptive Pass-3 chaining using Pass-3's concave dc_at(10) + low-dc 0.75x scale
                    const int32_t p3_pos0 = (int32_t) dp.pos0 + 2 * single_block_max;
                    double seq_p3_entry_thr = (gc_p2.lambda() * gc_p2.dc_at(2 * single_block_max)) * (seq_burst ? 0.80 : 1.0);
                    if (!no_fast_split_env && gc_p2.s0 >= 4.0 && gc_p2.dc() <= 10.0) {
                        seq_p3_entry_thr *= 0.75;
                    }
                    seq_p3_entry_thr = std::max(seq_p3_entry_thr, min_thr_env);
                    static const bool amortized_ev_p3 = [] {
                        const char * v = getenv("LLAMA_DSPARK_AMORTIZED_EV");
                        return v == nullptr || *v == '\0' || atoi(v) != 0;
                    }();
                    static const double b9_cliff_p3 = [] {
                        double c = 28.0; // measured ubatch>8 1.435x split-amp cliff
                        if (const char * v = getenv("LLAMA_DSPARK_B9_CLIFF_MS"); v && *v) {
                            char * end = nullptr;
                            const double parsed = std::strtod(v, &end);
                            if (end != v && std::isfinite(parsed)) { c = std::clamp(parsed, 0.0, 80.0); }
                        }
                        return c;
                    }();
                    bool p3_ev_ok = (!dspark_gate || sv_after_p2 >= seq_p3_entry_thr);
                    if (dspark_gate && gate_cost.pava_enabled && amortized_ev_p3 && (int32_t) result.size() == 2 * single_block_max) {
                        const int32_t k10 = 2 * single_block_max;
                        double sv10 = 1.0, e10 = 1.0;
                        for (int32_t j = 0; j < k10; ++j) { sv10 *= calib.prob(j, seq_c_prob[seq_id][j]); e10 += sv10; }
                        const double cliff10 = (b9_cliff_p3 > 0.0 && k10 + 1 > 8) ? b9_cliff_p3 : 0.0;
                        const double r10 = e10 / std::max(1.0, 2.0 * gate_cost.dspark_pass_ms + gate_cost.c_pava[k10 + 1] + cliff10);
                        const double p_proj3 = std::clamp(0.5 * (calib.prob(k10 - 2, seq_c_prob[seq_id][k10 - 2]) + calib.prob(k10 - 1, seq_c_prob[seq_id][k10 - 1])) * 0.92, 0.25, 0.88);
                        double sv_p3 = sv10, e_p3 = e10, best_p3 = r10;
                        for (int32_t m = 1; m <= 5 && (k10 + m) < GateCost::kMaxRows; ++m) {
                            sv_p3 *= p_proj3; e_p3 += sv_p3;
                            const int32_t kp = k10 + m;
                            const double clp = (b9_cliff_p3 > 0.0 && kp + 1 > 8) ? b9_cliff_p3 : 0.0;
                            const double rp = e_p3 / std::max(1.0, 3.0 * gate_cost.dspark_pass_ms + gate_cost.c_pava[kp + 1] + clp);
                            if (rp > best_p3) { best_p3 = rp; }
                        }
                        p3_ev_ok = (best_p3 > r10);
                    }
                    if (!p2_eog && keep_p2 == single_block_max &&
                        (int32_t) result.size() == 2 * single_block_max &&
                        n_draft_req_vec[seq_id] >= 2 * single_block_max + 1 &&
                        (uint64_t) p3_pos0 + 1 < llama_n_ctx_seq(ctx_dft) &&
                        p3_ev_ok) {
                        need_pass3[seq_id] = true;
                        any_pass3 = true;
                    } else {
                        if (result.size() < (size_t) params.n_min) {
                            result.clear();
                        }
                        if (tree_linear_mode[seq_id]) {
                            populate_linear_tree(dp.result_tree, result);
                        }
                        if (dspark_gate) {
                            last_k_dspark[seq_id] = std::min<int32_t>((int32_t) result.size(), DraftCalib::kPos);
                            gate_sum_k += result.size();
                            gate_calls++;
                        }
                    }
                }
            }

            if (any_pass3) {
                batch.clear();
                std::vector<int32_t> i_p3_beg(n_seq, -1);
                std::vector<int32_t> p3_len_vec(n_seq, 0);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (!need_pass3[seq_id]) {
                        continue;
                    }
                    const auto & dp = dparams[seq_id];
                    const llama_token anchor_tok = dp.result->back();
                    const int32_t p3_pos0 = (int32_t) dp.pos0 + 2 * single_block_max;
                    const int32_t rem_req = n_draft_req_vec[seq_id] - 2 * single_block_max;
                    const int32_t rem_ctx = (int32_t) std::min<uint64_t>((uint64_t) single_block_max,
                            llama_n_ctx_seq(ctx_dft) > (uint64_t) p3_pos0 ? (llama_n_ctx_seq(ctx_dft) - (uint64_t) p3_pos0) : 0);
                    const int32_t p3_len  = std::clamp<int32_t>(std::min(rem_req, rem_ctx), 1, single_block_max);
                    p3_len_vec[seq_id] = p3_len;
                    i_p3_beg[seq_id]   = batch.size();
                    batch.add(anchor_tok, p3_pos0 + 0, seq_id, true);
                    for (int32_t j = 1; j < p3_len; ++j) {
                        batch.add(mask_token_id, p3_pos0 + j, seq_id, true);
                    }
                }

                // i434: Disable width-4 tree rollout during Pass-3 linear chaining
                llama_dspark_set_tree_pass(false);
                const int64_t t_p3_start_us = dspark_gate ? ggml_time_us() : 0;
                const int ret3 = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                llama_dspark_set_tree_pass(true);
                if (dspark_gate && ret3 == 0) {
                    const double p3_ms = (double) (ggml_time_us() - t_p3_start_us) * 1e-3;
                    gate_cost.add_pass_ms(p3_ms);
                    gate_cost_fast.add_pass_ms(p3_ms);
                }
                const float * conf3 = (ret3 == 0 && (params.p_min > 0.0f || dspark_gate))
                    ? llama_get_embeddings_nextn(ctx_dft)
                    : nullptr;
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_p3_beg[seq_id] < 0) {
                        continue;
                    }
                    auto & dp     = dparams[seq_id];
                    auto * smpl   = smpls[seq_id].get();
                    auto & result = *dp.result;
                    if (ret3 == 0) {
                        const int32_t beg3   = i_p3_beg[seq_id];
                        const int32_t p3_len = p3_len_vec[seq_id];
                        int32_t keep_p3 = p3_len;
                        if (dspark_gate && conf3 != nullptr) {
                            const bool   seq_burst = (size_t) seq_id < burst_active.size() && burst_active[seq_id];
                            const GateCost & gc_p3 = (!no_fast_split_env && gate_cost_fast.s0 >= 4.0) ? gate_cost_fast : gate_cost;
                            const double lam_p3 = gc_p3.lambda() * (seq_burst ? 0.80 : 1.0) * ((!no_fast_split_env && gc_p3.s0 >= 4.0 && gc_p3.dc() <= 10.0) ? 0.75 : 1.0);
                            auto & c_prob = seq_c_prob[seq_id];
                            for (int32_t j = 0; j < p3_len && (2 * single_block_max + j) < DraftCalib::kPos; ++j) {
                                c_prob[2 * single_block_max + j] = std::clamp(conf3[(size_t) (beg3 + j) * n_embd_dec], 0.0f, 1.0f);
                                last_conf[seq_id][2 * single_block_max + j] = c_prob[2 * single_block_max + j];
                            }
                            double sv = 1.0;
                            for (int32_t j = 0; j < 2 * single_block_max; ++j) {
                                sv *= calib.prob(j, c_prob[j]);
                            }
                            static const bool amortized_ev_k3 = [] {
                                const char * v = getenv("LLAMA_DSPARK_AMORTIZED_EV");
                                return v == nullptr || *v == '\0' || atoi(v) != 0;
                            }();
                            static const double b9_cliff_k3 = [] {
                                double c = 28.0; // Batch #6 fix: match Pass-2/3 entry & Pass-2 keep 1.435x split-amp cliff
                                if (const char * v = getenv("LLAMA_DSPARK_B9_CLIFF_MS"); v && *v) {
                                    char * end = nullptr;
                                    const double parsed = std::strtod(v, &end);
                                    if (end != v && std::isfinite(parsed)) { c = std::clamp(parsed, 0.0, 80.0); }
                                }
                                return c;
                            }();
                            if (gate_cost.pava_enabled && amortized_ev_k3) {
                                const int32_t lim_p3 = std::min<int32_t>(2 * single_block_max + p3_len, GateCost::kMaxRows - 1);
                                double best_r = 1.0 / std::max(1.0, gate_cost.c_pava[1]);
                                double sv_k = 1.0, e_k = 1.0;
                                int32_t best_tot = 0;
                                for (int32_t k = 1; k <= lim_p3; ++k) {
                                    sv_k *= calib.prob(k - 1, c_prob[k - 1]);
                                    if (sv_k < 0.05) { break; }
                                    e_k += sv_k;
                                    const int32_t np = (k + 4) / 5;
                                    const double cliff = (b9_cliff_k3 > 0.0 && k + 1 > 8) ? b9_cliff_k3 : 0.0;
                                    const double rk = e_k / std::max(1.0, (double) np * gate_cost.dspark_pass_ms + gate_cost.c_pava[k + 1] + cliff);
                                    if (rk > best_r) { best_r = rk; best_tot = k; }
                                }
                                keep_p3 = std::clamp<int32_t>(best_tot - 2 * single_block_max, 0, p3_len);
                            } else if (gate_cost.pava_enabled) {
                                const int32_t best_tot = gate_cost.select_evict_k(calib, c_prob.data(), 2 * single_block_max + p3_len, min_thr_env, seq_burst);
                                keep_p3 = std::clamp<int32_t>(best_tot - 2 * single_block_max, 0, p3_len);
                            } else {
                                keep_p3 = 0;
                                while (keep_p3 < p3_len && (2 * single_block_max + keep_p3) < DraftCalib::kPos) {
                                    const int32_t pos_k = 2 * single_block_max + keep_p3;
                                    const double thr_k  = std::max(lam_p3 * gc_p3.dc_at(pos_k), min_thr_env);
                                    const double next_sv = sv * calib.prob(pos_k, c_prob[pos_k]);
                                    if (next_sv < thr_k) {
                                        break;
                                    }
                                    sv = next_sv;
                                    ++keep_p3;
                                }
                            }
                        }
                        for (int32_t i = 0; i < keep_p3; ++i) {
                            const int32_t idx = beg3 + i;
                            if (!dspark_gate && params.p_min > 0.0f && conf3 && conf3[(size_t) idx * n_embd_dec] < params.p_min) {
                                break;
                            }
                            const bool has_bc_p3 = (size_t) seq_id < backend_chains.size() && backend_chains[seq_id] != nullptr;
                            const llama_token id = spec_fast_greedy_sample(smpl, ctx_dft, idx, has_bc_p3, n_vocab_dft, /*accept_smpl=*/true);
                            result.push_back(id);
                            if (llama_vocab_is_eog(vocab_dft, id)) {
                                break;
                            }
                        }
                    }
                    if (result.size() < (size_t) params.n_min) {
                        result.clear();
                    }
                    if (tree_linear_mode[seq_id]) {
                        populate_linear_tree(dp.result_tree, result);
                    }
                    if (dspark_gate) {
                        last_k_dspark[seq_id] = std::min<int32_t>((int32_t) result.size(), DraftCalib::kPos);
                        gate_sum_k += result.size();
                        gate_calls++;
                    }
                }
            }
        }

        // i395 (Survivor 4): Push per-token calibrated survival weights sv[0..n_draft] to target MoE cache before verify
        if (n_seq == 1 && dparams[0].result != nullptr) {
            const int32_t nd = std::min<int32_t>((int32_t) dparams[0].result->size(), 15);
            float sv_w[16];
            sv_w[0] = 1.0f;
            double sv_acc = 1.0;
            const auto & c_prob0 = seq_c_prob[0];
            for (int32_t k = 0; k < nd; ++k) {
                const float cp = (k < DraftCalib::kPos) ? c_prob0[k] : 0.0f;
                sv_acc *= (cp > 0.0f) ? calib.prob(k, cp) : 0.5;
                sv_w[k + 1] = (float) std::clamp(sv_acc, 0.01, 1.0);
            }
            llama_moe_cache_set_token_commit_weights(this->params.ctx_tgt, sv_w, nd + 1);
        }

        if (bellman.enabled && i_block_beg[0] >= 0) {
            const float d_ms = std::clamp((float) (ggml_time_us() - t_draft_start_us) * 1e-3f, 1.0f, 500.0f);
            bellman.draft_overhead_ms   = 0.85f * bellman.draft_overhead_ms + 0.15f * d_ms;
            bellman.last_draft_ms       = d_ms;
            bellman.last_draft_us       = t_draft_start_us;
            bellman.last_n_draft        = (int32_t) dparams[0].result->size();
            bellman.have_pending_verify = true;
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || sample) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams immediately so recent expressions are indexed on short math/code outputs
        if (sinfo.i_last + 1 < cur_len && cur_len > n) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        float    ema_acc        = 0.25f; // conservative cold prior to cut 0-accept verify stalls
        uint32_t miss_streak    = 0;     // consecutive 0-accept verifications
        uint32_t hit_streak     = 0;     // consecutive >0-accept verifications
        uint32_t cooldown_steps = 0;     // 1-token decode steps before next cold probe
        uint32_t cooldown_len   = 4;     // backs off 4 -> 8 -> 16 on repeated 0-accept probes
        uint16_t cur_n_draft    = 3;
        uint16_t last_drafted   = 0;
        uint8_t  last_tier      = 0;     // 1=suffix_long(>=6), 2=suffix_short(4..5), 3=ngram_cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        auto & sinfo = sinfos[seq_id];
        // Merge completed request's context n-grams into in-memory session dynamic cache (capped at 64k keys)
        if (!sinfo.ngram_cache_context.empty() && sinfo.ngram_cache_dynamic.size() < 65536) {
            common_ngram_cache_merge(sinfo.ngram_cache_dynamic, sinfo.ngram_cache_context);
        }
        static const bool fast_ngram = [] { const char * v = getenv("LLAMA_SPEC_NGRAM_FAST"); return v && atoi(v) != 0; }();
        sinfo.cache_size     = 0;
        sinfo.ema_acc        = fast_ngram ? 1.0f : 0.50f;
        sinfo.miss_streak    = 0;
        sinfo.hit_streak     = 0;
        sinfo.cooldown_steps = 0;
        sinfo.cooldown_len   = fast_ngram ? 2 : 4;
        sinfo.cur_n_draft    = std::min<uint16_t>(fast_ngram ? 4 : 3, n_draft);
        sinfo.last_drafted   = 0;
        sinfo.ngram_cache_context.clear();
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        // Zero-waste confidence gate (i255/i260): when LLAMA_SPEC_CONF_SKIP_TIER3=1, skip both
        // prompt vector copy and Tier-3 ngram_cache_update (saves ~0.2 ms/step on CPU).
        static const bool skip_tier3 = [] {
            const char * v = getenv("LLAMA_SPEC_CONF_SKIP_TIER3");
            return v && *v && atoi(v) != 0;
        }();

        const size_t n_inp = prompt.size() + 1;
        auto inp_at = [&](size_t idx) -> llama_token {
            return (idx < prompt.size()) ? prompt[idx] : dparams.id_last;
        };

        // Fast recency-first longest-suffix match (L in [8..4]): bypasses cooldown and cold-start cap
        if (n_inp >= 6 && n_draft > 0) {
            const size_t scan_lo = n_inp > 4096 ? n_inp - 4096 : 0;
            const int max_l = (int) std::min<size_t>(8, n_inp - 2);
            const llama_token last_tok = inp_at(n_inp - 1);
            const llama_token prev_tok = inp_at(n_inp - 2);
            int best_l = 0;
            size_t best_end = 0;
            for (size_t end = n_inp - 1; end-- > scan_lo + 3; ) {
                if (inp_at(end) != last_tok || inp_at(end - 1) != prev_tok) {
                    continue;
                }
                int l = 2;
                while (l < max_l && end >= (size_t) l && inp_at(end - l) == inp_at(n_inp - 1 - l)) {
                    ++l;
                }
                if (l >= 4 && l > best_l) {
                    best_l = l;
                    best_end = end;
                    if (best_l == max_l) {
                        break;
                    }
                }
            }
            static const int conf_min_l = [] {
                const char * v = getenv("LLAMA_SPEC_CONF_MIN_L");
                return v && *v ? std::min(8, std::max(4, atoi(v))) : 4;
            }();
            if (best_l >= conf_min_l && best_end + 1 < n_inp) {
                const size_t tier_cap = (best_l >= 6) ? (size_t) n_draft : std::min<size_t>(n_draft, (size_t) best_l);
                const size_t copy_n = std::min<size_t>(tier_cap, n_inp - (best_end + 1));
                for (size_t k = 0; k < copy_n; ++k) {
                    result.push_back(inp_at(best_end + 1 + k));
                }
                sinfo.cooldown_steps = 0;
                sinfo.last_tier      = (best_l >= 6) ? 1 : 2;
                sinfo.last_drafted   = (uint16_t) result.size();
                return;
            }
        }

        if (skip_tier3) {
            sinfo.last_drafted = 0;
            sinfo.last_tier    = 0;
            return;
        }

        llama_tokens inp;
        inp.reserve(n_inp);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache even during cooldown so cache stays warm
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        if (sinfo.cooldown_steps > 0) {
            sinfo.cooldown_steps--;
            sinfo.last_drafted = 0;
            sinfo.last_tier    = 0;
            return;
        }

        const uint16_t eff_n_draft = std::min<uint16_t>(n_draft, std::max<uint16_t>(1, sinfo.cur_n_draft));

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, eff_n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
        sinfo.last_tier    = result.empty() ? 0 : 3;
        sinfo.last_drafted = (uint16_t) result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        auto & sinfo = sinfos[seq_id];
        if (is_other || sinfo.last_drafted == 0) {
            return;
        }
        constexpr float alpha = 0.25f;
        sinfo.ema_acc = (1.0f - alpha) * sinfo.ema_acc + alpha * (float) n_accepted;

        static const bool fast_ngram = [] { const char * v = getenv("LLAMA_SPEC_NGRAM_FAST"); return v && atoi(v) != 0; }();
        if (n_accepted > 0) {
            sinfo.miss_streak = 0;
            sinfo.hit_streak++;
            if (n_accepted >= sinfo.last_drafted) {
                sinfo.cur_n_draft = std::min<uint16_t>(sinfo.cur_n_draft + 2, n_draft);
            } else if (sinfo.ema_acc >= 1.00f || sinfo.cur_n_draft == 1) {
                sinfo.cur_n_draft = std::min<uint16_t>(sinfo.cur_n_draft + 1, n_draft);
            }
            const uint32_t min_cd = fast_ngram ? 2u : 8u;
            if (n_accepted >= 2 || sinfo.hit_streak >= 2) {
                sinfo.cooldown_len = min_cd;
            } else {
                sinfo.cooldown_len = std::max<uint32_t>(min_cd, sinfo.cooldown_len / 2);
            }
        } else {
            // Decouple suffix-match misses from ngram-cache cooldown and cur_n_draft decay
            if (sinfo.last_tier <= 2) {
                sinfo.last_drafted = 0;
                sinfo.last_tier    = 0;
                return;
            }
            sinfo.hit_streak = 0;
            sinfo.miss_streak++;
            sinfo.cur_n_draft = std::max<uint16_t>(fast_ngram ? 2 : 1, sinfo.cur_n_draft - 1);
            const uint32_t miss_limit = fast_ngram ? 4u : ((sinfo.ema_acc < 0.25f)
                ? 1u
                : (sinfo.ema_acc < 0.50f ? 2u : 3u));
            if (sinfo.miss_streak >= miss_limit) {
                sinfo.cooldown_steps = sinfo.cooldown_len;
                sinfo.cooldown_len   = std::min<uint32_t>(sinfo.cooldown_len * 2, fast_ngram ? 4u : 64u);
                sinfo.miss_streak    = 0;
                sinfo.cur_n_draft    = fast_ngram ? 2 : 1;
            }
        }
        sinfo.last_drafted = 0;
    }
};

struct common_speculative_impl_self_draft : public common_speculative_impl {
    llama_context * ctx_tgt = nullptr;
    const llama_vocab * vocab = nullptr;
    int32_t n_vocab = 0;
    llama_seq_id seq_dft = -1;
    uint16_t n_draft = 6;
    float p_min = 0.0f;

    struct seq_info {
        uint16_t cur_n_draft = 4;
        uint16_t last_drafted = 0;
        float    ema_acc = 2.0f;
    };
    std::vector<seq_info> sinfos;
    llama_batch batch = {};
    llama_sampler * dft_smpl = nullptr;

    common_speculative_impl_self_draft(const common_params_speculative & params, uint32_t n_seq, uint16_t n_draft_in)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_SELF_DRAFT, n_seq, n_draft_in)
        , ctx_tgt(params.draft.ctx_tgt)
        , n_draft(n_draft_in)
        , sinfos(n_seq) {
        if (ctx_tgt) {
            vocab   = llama_model_get_vocab(llama_get_model(ctx_tgt));
            n_vocab = llama_vocab_n_tokens(vocab);
            seq_dft = (llama_seq_id) (llama_n_seq_max(ctx_tgt) - 1);
            if (seq_dft >= (llama_seq_id) n_seq) {
                dft_smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(dft_smpl, llama_sampler_init_greedy());
                if (!llama_set_sampler(ctx_tgt, seq_dft, dft_smpl)) {
                    llama_sampler_free(dft_smpl);
                    dft_smpl = nullptr;
                }
            }
        }
        const char * vp = getenv("LLAMA_SELF_SPEC_PMIN");
        p_min = (vp && *vp) ? std::max(0.0f, std::min(1.0f, (float) atof(vp))) : 0.35f;
        for (auto & s : sinfos) {
            s.cur_n_draft = std::min<uint16_t>(4, n_draft);
        }
        batch = llama_batch_init(1, 0, 1);
    }

    ~common_speculative_impl_self_draft() override {
        if (dft_smpl) {
            if (ctx_tgt && seq_dft >= (llama_seq_id) n_seq) {
                llama_set_sampler(ctx_tgt, seq_dft, nullptr);
            }
            llama_sampler_free(dft_smpl);
            dft_smpl = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        auto & s = sinfos[seq_id];
        s.cur_n_draft  = std::min<uint16_t>(4, n_draft);
        s.last_drafted = 0;
        s.ema_acc      = 2.0f;
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        if (!ctx_tgt || !vocab || seq_dft < (llama_seq_id) n_seq) {
            return;
        }
        auto * mem = llama_get_memory(ctx_tgt);
        if (!mem) {
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            auto & sinfo = sinfos[seq_id];
            const int32_t k_max = std::min<int32_t>(sinfo.cur_n_draft, dp.n_max > 0 ? dp.n_max : n_draft);
            if (k_max <= 0) {
                continue;
            }

            dp.result->clear();
            if (dp.result_q) {
                dp.result_q->clear();
            }

            // GPU CoW fork of seq_id -> scratch seq_dft (zero CPU checkpoints, seq_id untouched)
            llama_memory_seq_rm(mem, seq_dft, -1, -1);
            llama_memory_seq_cp(mem, seq_id, seq_dft, -1, -1);
            llama_set_draft_mode(ctx_tgt, true);

            llama_token cur_tok = dp.id_last;
            llama_pos   cur_pos = dp.pos0;
            for (int32_t i = 0; i < k_max; ++i) {
                batch.n_tokens     = 1;
                batch.token[0]     = cur_tok;
                batch.pos[0]       = cur_pos;
                batch.n_seq_id[0]  = 1;
                batch.seq_id[0][0] = seq_dft;
                batch.logits[0]    = true;

                if (llama_decode(ctx_tgt, batch) != 0) {
                    break;
                }

                llama_token best_id = LLAMA_TOKEN_NULL;
                float p_approx = 1.0f;
                if (dft_smpl) {
                    best_id = llama_get_sampled_token_ith(ctx_tgt, 0);
                    if (best_id == LLAMA_TOKEN_NULL || llama_vocab_is_eog(vocab, best_id)) {
                        break;
                    }
                    if (p_min > 0.0f && i > 0) {
                        float p1 = -1.0f;
                        llama_get_sampled_pre_prob_ith(ctx_tgt, 0, nullptr, &p1);
                        if (p1 >= 0.0f) {
                            p_approx = p1;
                        }
                    }
                } else {
                    const float * logits = llama_get_logits_ith(ctx_tgt, 0);
                    if (!logits) {
                        break;
                    }
                    best_id = 0;
                    float best_val = logits[0];
                    float second_val = -1e30f;
                    for (int32_t v = 1; v < n_vocab; ++v) {
                        const float x = logits[v];
                        if (x > best_val) {
                            second_val = best_val;
                            best_val   = x;
                            best_id    = v;
                        } else if (x > second_val) {
                            second_val = x;
                        }
                    }
                    if (llama_vocab_is_eog(vocab, best_id)) {
                        break;
                    }
                    if (p_min > 0.0f) {
                        p_approx = 1.0f / (1.0f + std::exp(second_val - best_val));
                    }
                }
                if (p_min > 0.0f && i > 0 && p_approx < p_min) {
                    break;
                }
                dp.result->push_back(best_id);
                cur_tok = best_id;
                cur_pos++;
            }

            llama_set_draft_mode(ctx_tgt, false);
            llama_memory_seq_rm(mem, seq_dft, -1, -1);

            if (!dp.result->empty()) {
                sinfo.last_drafted = (uint16_t) dp.result->size();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        auto & s = sinfos[seq_id];
        if (is_other || s.last_drafted == 0) {
            return;
        }
        s.ema_acc = 0.75f * s.ema_acc + 0.25f * (float) n_accepted;
        if (n_accepted >= s.last_drafted) {
            s.cur_n_draft = std::min<uint16_t>(s.cur_n_draft + 1, n_draft);
        } else if (n_accepted * 2 < s.last_drafted && s.cur_n_draft > 1) {
            s.cur_n_draft = std::max<uint16_t>(1, s.cur_n_draft - 1);
        }
        s.last_drafted = 0;
    }
};

// i299: SAM-Decoding env controls (LLAMA_SPEC_SAM=1 default ON, 0 disables)
static bool common_speculative_sam_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("LLAMA_SPEC_SAM");
        return !v || !*v || std::atoi(v) != 0;
    }();
    return enabled;
}

static int32_t common_speculative_sam_skip_l() {
    static const int32_t skip_l = [] {
        const char * v = getenv("LLAMA_SPEC_SAM_SKIP_L");
        const int n = (v && *v) ? std::atoi(v) : 6;
        return std::clamp<int32_t>(n, 3, 64);
    }();
    return skip_l;
}

static int32_t common_speculative_sam_ndraft() {
    static const int32_t ndraft = [] {
        const char * v = getenv("LLAMA_SPEC_SAM_NDRAFT");
        const int n = (v && *v) ? std::atoi(v) : 7;
        return std::clamp<int32_t>(n, 1, 31);
    }();
    return ndraft;
}

// i309: Confidence-triggered boilerplate burst mode (LLAMA_DSPARK_BURST=0 default OFF)
static bool common_speculative_dspark_burst_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("LLAMA_DSPARK_BURST");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return enabled;
}

static int32_t common_speculative_sam_burst_skip_l() {
    static const int32_t skip_l = [] {
        const char * v = getenv("LLAMA_SPEC_SAM_BURST_SKIP_L");
        const int n = (v && *v) ? std::atoi(v) : 3;
        return std::clamp<int32_t>(n, 1, 64);
    }();
    return skip_l;
}

// i299: Incremental O(1)-amortized Suffix Automaton (SAM) over full 128K token stream.
// Stores 2 inline transitions per state with an unordered_map overflow pool for high out-degree
// states so 128K tokens (<= 262,144 states) fits comfortably under 32 MiB.
struct dsv41_sam {
    // i555 (Segmented SAM-1M): scale suffix automaton capacity to 1M tokens for 256K-1M context (allocates lazily)
    static constexpr size_t  MAX_TOKENS         = 1048576;
    static constexpr size_t  MAX_STATES         = MAX_TOKENS * 2;
    static constexpr int32_t MAX_LINK_PROP_HOPS = 128;

    struct State {
        int32_t     len          = 0;
        int32_t     link         = -1;
        int32_t     endpos       = -1;
        int32_t     prev_endpos  = -1;
        uint32_t    freq         = 0;
        llama_token k0           = LLAMA_TOKEN_NULL;
        int32_t     v0           = -1;
        llama_token k1           = LLAMA_TOKEN_NULL;
        int32_t     v1           = -1;
        int32_t     overflow_idx = -1;
        uint8_t     n_inline     = 0;
    };

    std::vector<llama_token>                              tokens;
    std::vector<State>                                    states;
    std::vector<std::unordered_map<llama_token, int32_t>> overflows;
    int32_t last        = 0;
    size_t  base_offset = 0;
    size_t  synced_len  = 0;

    void reset() {
        tokens.clear();
        states.clear();
        overflows.clear();
        states.push_back(State{});
        last        = 0;
        base_offset = 0;
        synced_len  = 0;
    }

    int32_t get_trans(int32_t s, llama_token tok) const {
        const State & st = states[s];
        if (st.n_inline >= 1 && st.k0 == tok) {
            return st.v0;
        }
        if (st.n_inline >= 2 && st.k1 == tok) {
            return st.v1;
        }
        if (st.overflow_idx >= 0) {
            const auto & ov = overflows[st.overflow_idx];
            const auto it = ov.find(tok);
            if (it != ov.end()) {
                return it->second;
            }
        }
        return -1;
    }

    void set_trans(int32_t s, llama_token tok, int32_t next_state) {
        State & st = states[s];
        if (st.n_inline >= 1 && st.k0 == tok) {
            st.v0 = next_state;
            return;
        }
        if (st.n_inline >= 2 && st.k1 == tok) {
            st.v1 = next_state;
            return;
        }
        if (st.n_inline == 0) {
            st.k0       = tok;
            st.v0       = next_state;
            st.n_inline = 1;
            return;
        }
        if (st.n_inline == 1) {
            st.k1       = tok;
            st.v1       = next_state;
            st.n_inline = 2;
            return;
        }
        if (st.overflow_idx < 0) {
            st.overflow_idx = (int32_t) overflows.size();
            overflows.emplace_back();
        }
        overflows[st.overflow_idx][tok] = next_state;
    }

    void extend(llama_token tok) {
        const int32_t pos = (int32_t) tokens.size();
        tokens.push_back(tok);

        const int32_t cur = (int32_t) states.size();
        states.push_back(State{});
        states[cur].len    = states[last].len + 1;
        states[cur].endpos = pos;
        states[cur].freq   = 1;

        int32_t p = last;
        while (p != -1 && get_trans(p, tok) < 0) {
            set_trans(p, tok, cur);
            p = states[p].link;
        }

        if (p == -1) {
            states[cur].link = 0;
        } else {
            const int32_t q = get_trans(p, tok);
            if (states[p].len + 1 == states[q].len) {
                states[cur].link = q;
            } else {
                const int32_t clone = (int32_t) states.size();
                const State clone_state = states[q];
                states.push_back(clone_state);
                states[clone].len = states[p].len + 1;
                const int32_t ov_q = states[q].overflow_idx;
                if (ov_q >= 0) {
                    auto ov_copy = overflows[ov_q];
                    states[clone].overflow_idx = (int32_t) overflows.size();
                    overflows.push_back(std::move(ov_copy));
                }
                while (p != -1 && get_trans(p, tok) == q) {
                    set_trans(p, tok, clone);
                    p = states[p].link;
                }
                states[q].link   = clone;
                states[cur].link = clone;
            }
        }

        last = cur;

        // Propagate latest occurrence & frequency up suffix links (bounded to avoid O(N^2) on periodic repeats)
        int32_t u = states[cur].link;
        for (int32_t hops = 0; u > 0 && hops < MAX_LINK_PROP_HOPS; ++hops) {
            if (states[u].endpos < pos) {
                states[u].prev_endpos = states[u].endpos;
                states[u].endpos      = pos;
            }
            states[u].freq++;
            u = states[u].link;
        }
    }

    void sync(const llama_tokens & prompt, bool verify_full = false) {
        if (states.empty()) {
            reset();
        }
        if (prompt.empty()) {
            if (synced_len != 0) {
                reset();
            }
            return;
        }

        bool prefix_ok = false;
        const size_t n_tok = tokens.size();
        if (n_tok > 0 && prompt.size() >= synced_len && synced_len == base_offset + n_tok) {
            if (verify_full) {
                prefix_ok = (std::memcmp(tokens.data(), prompt.data() + base_offset, n_tok * sizeof(llama_token)) == 0);
            } else {
                prefix_ok = true;
                const size_t tail_check = std::min<size_t>(n_tok, 4);
                for (size_t k = 1; k <= tail_check; ++k) {
                    if (prompt[synced_len - k] != tokens[n_tok - k]) {
                        prefix_ok = false;
                        break;
                    }
                }
                if (prefix_ok && n_tok > 4) {
                    for (size_t j = 0; j < 8; ++j) {
                        const size_t idx = (j * (n_tok - 1)) / 7;
                        if (prompt[base_offset + idx] != tokens[idx]) {
                            prefix_ok = false;
                            break;
                        }
                    }
                }
            }
        }

        if (prefix_ok) {
            if (prompt.size() == synced_len) {
                return;
            }
            const size_t new_tokens = prompt.size() - synced_len;
            if (n_tok + new_tokens <= MAX_TOKENS) {
                for (size_t i = synced_len; i < prompt.size(); ++i) {
                    extend(prompt[i]);
                }
                synced_len = prompt.size();
                return;
            }
        }

        reset();
        constexpr size_t KEEP_TOKENS = (MAX_TOKENS * 3) / 4;
        const size_t start = prompt.size() > MAX_TOKENS ? prompt.size() - KEEP_TOKENS : 0;
        const size_t n_idx = prompt.size() - start;
        tokens.reserve(n_idx);
        states.reserve(std::min<size_t>(n_idx * 2 + 1, MAX_STATES));
        base_offset = start;
        for (size_t i = start; i < prompt.size(); ++i) {
            extend(prompt[i]);
        }
        synced_len = prompt.size();
    }

    // i311: Append a completed sequence/span into the persistent cross-request session SAM
    void append_span(const std::vector<llama_token> & span) {
        if (span.size() < 8) {
            return;
        }
        if (states.empty()) {
            reset();
        }
        if (tokens.size() + span.size() + 1 >= MAX_TOKENS) {
            const size_t avail = MAX_TOKENS > span.size() + 2 ? (MAX_TOKENS - span.size() - 2) : 0;
            const size_t keep  = std::min(tokens.size(), std::min(avail, MAX_TOKENS / 2));
            std::vector<llama_token> tail_copy(tokens.end() - keep, tokens.end());
            reset();
            tokens.reserve(keep + span.size() + 1);
            states.reserve(std::min<size_t>((keep + span.size() + 1) * 2 + 1, MAX_STATES));
            for (llama_token t : tail_copy) {
                extend(t);
            }
        }
        extend(LLAMA_TOKEN_NULL);
        for (llama_token t : span) {
            if (tokens.size() + 1 >= MAX_TOKENS) {
                break;
            }
            extend(t);
        }
    }

    bool query(
            const llama_token * tail,
            size_t tail_len,
            int32_t max_draft,
            int32_t & match_len_out,
            std::vector<llama_token> & out,
            int32_t min_match = 3,
            const llama_vocab * vocab = nullptr) const {
        match_len_out = 0;
        out.clear();
        if (!tail || tail_len == 0 || max_draft <= 0 || tokens.size() < 2 || states.empty()) {
            return false;
        }

        int32_t v = 0;
        int32_t cur_len = 0;
        for (size_t i = 0; i < tail_len; ++i) {
            const llama_token c = tail[i];
            int32_t nxt = get_trans(v, c);
            while (v != 0 && nxt < 0) {
                v = states[v].link;
                cur_len = states[v].len;
                nxt = get_trans(v, c);
            }
            if (nxt >= 0) {
                v = nxt;
                cur_len++;
            } else {
                cur_len = 0;
            }
        }

        const int32_t n_tok = (int32_t) tokens.size();
        while (v > 0 && cur_len >= min_match) {
            int32_t ep = states[v].endpos;
            if (ep < 0 || ep + 1 >= n_tok) {
                ep = states[v].prev_endpos;
            }
            if (ep >= 0 && ep + 1 < n_tok) {
                const llama_token first_tok = tokens[(size_t) ep + 1];
                if (first_tok != LLAMA_TOKEN_NULL && (!vocab || !llama_vocab_is_eog(vocab, first_tok))) {
                    match_len_out = cur_len;
                    const int32_t avail = n_tok - (ep + 1);
                    const int32_t take  = std::min<int32_t>(max_draft, avail);
                    out.reserve((size_t) take);
                    for (int32_t k = 0; k < take; ++k) {
                        const llama_token tok = tokens[(size_t) ep + 1 + (size_t) k];
                        if (tok == LLAMA_TOKEN_NULL || (vocab && llama_vocab_is_eog(vocab, tok))) {
                            break;
                        }
                        out.push_back(tok);
                    }
                    return !out.empty();
                }
            }
            v = states[v].link;
            cur_len = (v > 0) ? states[v].len : 0;
        }
        return false;
    }

    // i507: Collect up to max_cands distinct candidate continuations (endpos, prev_endpos, shorter suffix links)
    // so DSpark Pass-1 can re-rank occurrences instead of blindly trusting only the latest endpos.
    bool query_candidates(
            const llama_token * tail,
            size_t tail_len,
            int32_t max_draft,
            int32_t min_match,
            bool from_session,
            int32_t max_cands,
            const llama_vocab * vocab,
            std::vector<dsv41_sam_cand> & out_cands) const {
        if (!tail || tail_len == 0 || max_draft <= 0 || max_cands <= 0 || tokens.size() < 2 || states.empty()) {
            return false;
        }
        int32_t v = 0;
        int32_t cur_len = 0;
        for (size_t i = 0; i < tail_len; ++i) {
            const llama_token c = tail[i];
            int32_t nxt = get_trans(v, c);
            while (v != 0 && nxt < 0) {
                v = states[v].link;
                cur_len = states[v].len;
                nxt = get_trans(v, c);
            }
            if (nxt >= 0) {
                v = nxt;
                cur_len++;
            } else {
                cur_len = 0;
            }
        }
        const size_t before = out_cands.size();
        const int32_t n_tok = (int32_t) tokens.size();
        while (v > 0 && cur_len >= min_match && (int32_t) (out_cands.size() - before) < max_cands) {
            const int32_t eps[2] = { states[v].endpos, states[v].prev_endpos };
            for (int32_t ei = 0; ei < 2 && (int32_t) (out_cands.size() - before) < max_cands; ++ei) {
                const int32_t ep = eps[ei];
                if (ep < 0 || ep + 1 >= n_tok) { continue; }
                const llama_token first_tok = tokens[(size_t) ep + 1];
                if (first_tok == LLAMA_TOKEN_NULL || (vocab && llama_vocab_is_eog(vocab, first_tok))) { continue; }
                const int32_t take = std::min<int32_t>(max_draft, n_tok - (ep + 1));
                std::vector<llama_token> toks;
                toks.reserve((size_t) take);
                for (int32_t k = 0; k < take; ++k) {
                    const llama_token tok = tokens[(size_t) ep + 1 + (size_t) k];
                    if (tok == LLAMA_TOKEN_NULL || (vocab && llama_vocab_is_eog(vocab, tok))) { break; }
                    toks.push_back(tok);
                }
                if (toks.size() < 3) { continue; }
                bool dup = false;
                for (const auto & prev : out_cands) {
                    if (prev.toks == toks) { dup = true; break; }
                }
                if (!dup) {
                    out_cands.push_back({ cur_len, from_session, std::move(toks) });
                }
            }
            v = states[v].link;
            cur_len = (v > 0) ? states[v].len : 0;
        }
        return out_cands.size() > before;
    }
};

static bool dsv41_sam_query_branch(
        dsv41_sam * sam,
        const llama_token * tail,
        size_t tail_len,
        int32_t max_draft,
        int32_t min_match,
        const llama_vocab * vocab,
        int32_t & match_len_out,
        std::vector<llama_token> & out) {
    if (sam == nullptr) {
        return false;
    }
    return sam->query(tail, tail_len, max_draft, match_len_out, out, min_match, vocab);
}

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    const llama_vocab * vocab_tgt = nullptr;

    int32_t dspark_extend_cap = 7;

    std::vector<dsv41_sam> sams;
    dsv41_sam session_sam;
    std::vector<std::vector<dsv41_sam_cand>> pending_sam_cands;
    int32_t sam_skip_l       = 6;
    int32_t sam_burst_skip_l = 3;
    int32_t sam_ndraft       = 7;
    size_t  sam_skips        = 0;
    size_t  sam_extends      = 0;

    // i309: Confidence-triggered boilerplate burst mode
    bool                dspark_burst = false;
    std::vector<float>  streak_acc_ema;
    std::vector<bool>   streak_accepted_this_step;
    size_t              burst_sam_skips = 0;
    size_t              burst_steps     = 0;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    static const uint16_t n_draft = [] {
        const char * v = getenv("LLAMA_SPEC_NGRAM_CACHE_NDRAFT");
        const int n = (v && *v) ? atoi(v) : 7;
        return (uint16_t) std::max(1, std::min(16, n));
    }();

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_SELF_DRAFT:     return "self-draft";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

// Design B2: Post-DSpark recency-first suffix extension (default 1 when draft-dspark is active, 0 disables)
static bool common_speculative_dspark_suffix_extend_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("LLAMA_DSPARK_SUFFIX_EXTEND");
        return !v || !*v || std::atoi(v) != 0;
    }();
    return enabled;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                if (common_speculative_dspark_tree_enabled()) {
                    n_max = std::max<int32_t>(7, n_max);
                }
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                int32_t dspark_n_max = std::max(0, spec->draft.n_max);
                if (common_speculative_dspark_suffix_extend_enabled() || common_speculative_dspark_tree_enabled()) {
                    dspark_n_max = std::max<int32_t>(7, dspark_n_max);
                }
                if (common_speculative_sam_enabled()) {
                    dspark_n_max = std::max<int32_t>(common_speculative_sam_ndraft(), dspark_n_max);
                }
                n_max = std::max(n_max, dspark_n_max);
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                const char * v = getenv("LLAMA_SPEC_NGRAM_CACHE_NDRAFT");
                const int32_t nd = (v && *v) ? std::max(1, std::min(16, atoi(v))) : 7;
                n_max = std::max(n_max, nd);
                break;
            }
            case COMMON_SPECULATIVE_TYPE_SELF_DRAFT: {
                const char * v = getenv("LLAMA_SELF_SPEC_NDRAFT");
                const int32_t nd = (v && *v) ? std::max(1, std::min(8, atoi(v))) : 6;
                n_max = std::max(n_max, nd);
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        int32_t impl_n_max = std::max(0, impl->n_max);
        if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
            if (common_speculative_dspark_suffix_extend_enabled() || common_speculative_dspark_tree_enabled()) {
                impl_n_max = std::max<int32_t>(spec->dspark_extend_cap, impl_n_max);
            }
            if (!spec->sams.empty()) {
                impl_n_max = std::max<int32_t>(spec->sam_ndraft, impl_n_max);
            }
        }
        n_max = std::max(n_max, impl_n_max);
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams       = params_spec.cpuparams;
            result.cpuparams_batch = params_spec.cpuparams_batch.n_threads > 0 ? params_spec.cpuparams_batch : params_spec.cpuparams;
        }
        // i544: Optional spin-poll on DSpark 3L CPU workers (LLAMA_DSPARK_POLL=1 -> 50) to cut futex wakeup latency
        const uint32_t dspark_poll = [] {
            const char * v = getenv("LLAMA_DSPARK_POLL");
            if (!v || !*v) { return 0u; }
            const int iv = atoi(v);
            return iv <= 0 ? 0u : (uint32_t) std::clamp(iv == 1 ? 50 : iv, 1, 100);
        }();
        result.cpuparams.poll       = dspark_poll;
        result.cpuparams_batch.poll = dspark_poll;
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context unless opt-in via LLAMA_DSPARK_MOE_CACHE_MIB
    const char * dspark_cache_env = getenv("LLAMA_DSPARK_MOE_CACHE_MIB");
    const size_t dspark_cache_mib = (has_draft && dspark_cache_env && *dspark_cache_env)
        ? (size_t) std::max(0, atoi(dspark_cache_env))
        : 0;
    result.moe_cache_size = dspark_cache_mib << 20;
    if (dspark_cache_mib > 0) {
        // Match llama-server --moe-cache-mib default (0.0f) unless overridden, rather than inheriting target's share
        const char * dspark_cpu_share_env = getenv("LLAMA_DSPARK_MOE_CACHE_CPU_SHARE");
        result.moe_cache_cpu_share = (dspark_cpu_share_env && *dspark_cpu_share_env)
            ? std::clamp(static_cast<float>(atof(dspark_cpu_share_env)), 0.0f, 1.0f)
            : 0.0f;
    } else {
        result.moe_cache_cpu_share = 0.0f;
    }

    // i263: When draft model offloads MoE experts to CPU (-cmoed / tensor_buft_overrides),
    // disable op_offload so sched_reserve(n_ubatch=32) does not waste ~765 MiB of GPU compute buffer
    // for CPU-resident draft experts that never offload during n=5 drafting.
    // i269: Also opt-in mlock draft CPU experts (LLAMA_DRAFT_MLOCK=1) so kswapd never evicts DSpark's 6.72 GiB weights.
    if (has_draft && !params_spec.tensor_buft_overrides.empty()) {
        result.no_op_offload = true;
        // Batch 8: Bypass ROCmHost so CPU-overridden MXFP4 experts use CPU_REPACK (mxfp4_8x8_q8_0)
        // When the opt-in draft MoE cache is enabled, disable CPU_REPACK so experts stay in standard
        // host-visible CPU memory (ggml_backend_buffer_is_host == true, raw MXFP4) for llama_moe_cache.
        result.no_host       = true;
        if (dspark_cache_mib > 0) {
            result.no_extra_bufts = true;
        }
        if (const char * v = getenv("LLAMA_DRAFT_MLOCK"); v && atoi(v) != 0) {
            result.load_mode = LLAMA_LOAD_MODE_MLOCK;
        }
    }

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    // i276: persistent threadpool for ctx_dft (declared before context so context is freed before threadpools)
    common_threadpools threadpools;
    llama_model_ptr    model;
    llama_context_ptr  context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context (optionally capped via LLAMA_DRAFT_N_CTX)
    cparams.n_ctx = llama_n_ctx(ctx_tgt);
    if (const char * v = getenv("LLAMA_DRAFT_N_CTX"); v && *v) {
        const uint32_t cap = (uint32_t) std::max(256, atoi(v));
        if (cap < cparams.n_ctx) {
            cparams.n_ctx = cap;
        }
    }

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        // i282: NUMA-interleave mlocked DSpark weights across nodes 0+1 for dual-socket DDR4 BW & +3.4 GiB Node-0 headroom
        struct scoped_numa_interleave {
            bool active = false;
            int old_mode = 0;
            unsigned long old_mask = 0;
            bool have_old = false;
            explicit scoped_numa_interleave(bool enable) {
#if defined(__linux__) && defined(SPEC_HAVE_LINUX_MEMPOLICY) && defined(__NR_set_mempolicy)
                if (enable && access("/sys/devices/system/node/node1", F_OK) == 0) {
                    const unsigned long maxnode = sizeof(old_mask) * 8;
#ifdef __NR_get_mempolicy
                    if (syscall(__NR_get_mempolicy, &old_mode, &old_mask, maxnode, nullptr, 0) == 0) {
                        have_old = true;
                    }
#endif
                    const unsigned long mask = 0x3UL;
                    if (syscall(__NR_set_mempolicy, MPOL_INTERLEAVE, &mask, sizeof(mask) * 8) == 0) {
                        active = true;
                    }
                }
#else
                (void) enable;
#endif
            }
            ~scoped_numa_interleave() {
#if defined(__linux__) && defined(SPEC_HAVE_LINUX_MEMPOLICY) && defined(__NR_set_mempolicy)
                if (active) {
                    if (have_old && old_mode != MPOL_DEFAULT && old_mode != MPOL_LOCAL) {
                        syscall(__NR_set_mempolicy, old_mode, &old_mask, sizeof(old_mask) * 8);
                    } else {
                        syscall(__NR_set_mempolicy, MPOL_DEFAULT, nullptr, 0);
                    }
                }
#endif
            }
        } numa_guard(mparams.load_mode == LLAMA_LOAD_MODE_MLOCK || mparams.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK);
        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
        pimpl->threadpools.init(ctx_dft, params);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 14);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_SELF_DRAFT, params.draft.ctx_tgt != nullptr);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_SELF_DRAFT: {
                const char * v = getenv("LLAMA_SELF_SPEC_NDRAFT");
                const uint16_t nd = (v && *v) ? (uint16_t) std::max(1, std::min(8, atoi(v))) : 6u;
                impls.push_back(std::make_unique<common_speculative_impl_self_draft>(config.params, n_seq, nd));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
            case COMMON_SPECULATIVE_TYPE_SELF_DRAFT:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    const llama_vocab * vocab_tgt = nullptr;
    if (params.draft.ctx_tgt != nullptr) {
        vocab_tgt = llama_model_get_vocab(llama_get_model(params.draft.ctx_tgt));
    } else if (params.draft.ctx_dft != nullptr) {
        vocab_tgt = llama_model_get_vocab(llama_get_model(params.draft.ctx_dft));
    }
    const bool has_dspark_impl = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        return impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
    });
    const bool has_dspark_cfg = has_dspark_impl ||
            std::find(params.types.begin(), params.types.end(),
                COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) != params.types.end();
    // Batch #6: Unblock dead-code B=24 cap when LLAMA_SPEC_SAM_NDRAFT is raised (default 7 stays safe at 15).
    const int32_t sam_nd_cap = common_speculative_sam_enabled()
            ? std::clamp<int32_t>(common_speculative_sam_ndraft(), 15, 24)
            : 15;
    const int32_t dspark_extend_cap = (has_dspark_cfg || params.draft.n_max <= 0)
            ? sam_nd_cap : std::min<int32_t>(sam_nd_cap, params.draft.n_max);

    const bool    sam_active       = common_speculative_sam_enabled() && has_dspark_impl;
    const int32_t sam_skip_l       = common_speculative_sam_skip_l();
    const int32_t sam_burst_skip_l = common_speculative_sam_burst_skip_l();
    const int32_t sam_ndraft       = common_speculative_sam_ndraft();
    const bool    dspark_burst     = common_speculative_dspark_burst_enabled() && has_dspark_impl;
    if (sam_active) {
        LOG_INF("%s: SAM-Decoding enabled (max_tokens=%zu, skip_l=%d, ndraft=%d)\n",
                __func__, dsv41_sam::MAX_TOKENS, sam_skip_l, sam_ndraft);
    }
    if (dspark_burst) {
        LOG_INF("i309 DSpark Burst Mode enabled (sam_burst_skip_l=%d)\n", sam_burst_skip_l);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams                   = */ common_speculative_draft_params_vec(n_seq),
        /* .impls                     = */ std::move(impls),
        /* .impl_last                 = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs               = */ {},
        /* .vocab_tgt                 = */ vocab_tgt,
        /* .dspark_extend_cap         = */ dspark_extend_cap,
        /* .sams                      = */ sam_active ? std::vector<dsv41_sam>(n_seq) : std::vector<dsv41_sam>{},
        /* .session_sam               = */ dsv41_sam{},
        /* .pending_sam_cands         = */ sam_active ? std::vector<std::vector<dsv41_sam_cand>>(n_seq) : std::vector<std::vector<dsv41_sam_cand>>{},
        /* .sam_skip_l                = */ sam_skip_l,
        /* .sam_burst_skip_l          = */ sam_burst_skip_l,
        /* .sam_ndraft                = */ sam_ndraft,
        /* .sam_skips                 = */ 0,
        /* .sam_extends               = */ 0,
        /* .dspark_burst              = */ dspark_burst,
        /* .streak_acc_ema            = */ std::vector<float>(n_seq, 0.0f),
        /* .streak_accepted_this_step = */ std::vector<bool>(n_seq, false),
        /* .burst_sam_skips           = */ 0,
        /* .burst_steps               = */ 0,
    });

    for (auto & impl : result->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
            impl->set_sam_ext(sam_active ? &result->sams : nullptr, sam_active ? &result->session_sam : nullptr, vocab_tgt, dspark_extend_cap, &result->sam_extends);
            impl->set_sam_cands(sam_active ? &result->pending_sam_cands : nullptr);
        }
    }

    // i472 (100% lossless Persistent Cross-Session SAM): restore saved session_sam tokens across restarts
    if (sam_active) {
        const char * dis = std::getenv("LLAMA_SAM_PERSIST");
        if (dis == nullptr || std::atoi(dis) != 0) {
            std::string spath;
            if (const char * p = std::getenv("LLAMA_SAM_CACHE_PATH"); p != nullptr && *p != '\0') {
                spath = p;
            } else if (const char * h = std::getenv("HOME"); h != nullptr && *h != '\0') {
                spath = std::string(h) + "/.cache/llama-fn/session_sam.bin";
            }
            if (!spath.empty()) {
                std::ifstream ifs(spath, std::ios::binary);
                if (ifs.is_open()) {
                    uint32_t magic = 0, ntok = 0;
                    if (ifs.read((char *) &magic, sizeof(magic)) && ifs.read((char *) &ntok, sizeof(ntok)) &&
                        magic == 0x53414D31u && ntok > 0 && ntok <= 65536u) {
                        llama_tokens saved(ntok);
                        if (ifs.read((char *) saved.data(), (std::streamsize) (ntok * sizeof(llama_token)))) {
                            result->session_sam.append_span(saved);
                            LOG_INF("i472 Persistent SAM: loaded %u tokens from %s\n", ntok, spath.c_str());
                        }
                    }
                }
            }
        }
    }

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    if (spec->dspark_burst) {
        LOG_INF("i309 DSpark Burst stats: burst_sam_skips=%zu, burst_steps=%zu\n",
                spec->burst_sam_skips, spec->burst_steps);
    }

    // i472 (100% lossless Persistent Cross-Session SAM): save session_sam tokens on shutdown
    if (!spec->session_sam.tokens.empty()) {
        const char * dis = std::getenv("LLAMA_SAM_PERSIST");
        if (dis == nullptr || std::atoi(dis) != 0) {
            std::string spath;
            if (const char * p = std::getenv("LLAMA_SAM_CACHE_PATH"); p != nullptr && *p != '\0') {
                spath = p;
            } else if (const char * h = std::getenv("HOME"); h != nullptr && *h != '\0') {
                spath = std::string(h) + "/.cache/llama-fn/session_sam.bin";
            }
            if (!spath.empty()) {
                const size_t slash = spath.find_last_of('/');
                if (slash != std::string::npos) {
                    std::error_code ec;
                    std::filesystem::create_directories(spath.substr(0, slash), ec);
                }
                const auto & toks = spec->session_sam.tokens;
                const size_t keep = std::min<size_t>(toks.size(), 65536u);
                const size_t start = toks.size() - keep;
                const uint32_t magic = 0x53414D31u;
                const uint32_t ntok = (uint32_t) keep;
                const std::string tmp = spath + ".tmp";
                std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
                if (ofs.is_open()) {
                    ofs.write((const char *) &magic, sizeof(magic));
                    ofs.write((const char *) &ntok, sizeof(ntok));
                    ofs.write((const char *) (toks.data() + start), (std::streamsize) (keep * sizeof(llama_token)));
                    ofs.close();
                    std::error_code ec;
                    std::filesystem::rename(tmp, spath, ec);
                    if (!ec) {
                        LOG_INF("i472 Persistent SAM: saved %u tokens to %s\n", ntok, spath.c_str());
                    }
                }
            }
        }
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    if (seq_id >= 0 && (size_t) seq_id < spec->sams.size()) {
        auto & sam = spec->sams[seq_id];
        // i457: Persist previous request's SAM tokens into session_sam BEFORE sync(..., true) resets sam!
        if (sam.tokens.size() >= 16 &&
            (prompt.size() < sam.synced_len ||
             (sam.base_offset < prompt.size() && prompt[sam.base_offset] != sam.tokens[0]))) {
            spec->session_sam.append_span(sam.tokens);
        }
        sam.sync(prompt, /*verify_full=*/ true);
    }
    if (seq_id >= 0 && (size_t) seq_id < spec->streak_acc_ema.size()) {
        spec->streak_acc_ema[seq_id] = 0.0f;
    }
    if (seq_id >= 0 && (size_t) seq_id < spec->streak_accepted_this_step.size()) {
        spec->streak_accepted_this_step[seq_id] = false;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

// Extend a non-empty DSpark draft (< 7 tokens) using full-128K SAM when enabled (i299),
// or fallback to the recency-first 4096-token exact suffix scan when LLAMA_SPEC_SAM=0 (i292).
static bool common_speculative_dspark_suffix_extend(
        common_speculative_draft_params & dp,
        const llama_vocab * vocab,
        int32_t extend_cap,
        dsv41_sam * sam,
        int32_t min_match,
        int32_t min_ext,
        bool sync_sam) {
    if (!dp.result || !dp.prompt) {
        return false;
    }

    auto & result = *dp.result;
    const size_t r_len = result.size();
    const int32_t max_total = (dp.n_max >= 0) ? std::min<int32_t>(extend_cap, dp.n_max) : extend_cap;
    if (r_len < 1 || (int32_t) r_len >= max_total || max_total < (int32_t) r_len + 1) {
        return false;
    }
    if (dp.result_q && !dp.result_q->empty()) {
        return false;
    }
    if (dp.id_last == LLAMA_TOKEN_NULL) {
        return false;
    }
    if (vocab) {
        if (llama_vocab_is_eog(vocab, dp.id_last)) {
            return false;
        }
        for (const llama_token tok : result) {
            if (tok == LLAMA_TOKEN_NULL || llama_vocab_is_eog(vocab, tok)) {
                return false;
            }
        }
    }

    const auto & prompt = *dp.prompt;
    const size_t p_len = prompt.size();
    if (p_len < 5) {
        return false;
    }

    const size_t n_total = p_len + 1 + r_len;
    auto seq_at = [&](size_t idx) -> llama_token {
        if (idx < p_len) {
            return prompt[idx];
        }
        return (idx == p_len) ? dp.id_last : result[idx - p_len - 1];
    };

    if (sam != nullptr) {
        if (sync_sam) {
            sam->sync(prompt);
        } else if (sam->tokens.size() < 16) {
            return false;
        }
        std::array<llama_token, 64> tail;
        const size_t tail_len = std::min<size_t>(n_total, tail.size());
        const size_t start = n_total - tail_len;
        for (size_t i = 0; i < tail_len; ++i) {
            tail[i] = seq_at(start + i);
        }

        int32_t match_len = 0;
        std::vector<llama_token> ext;
        if (sam->query(tail.data(), tail_len, max_total - (int32_t) r_len, match_len, ext, min_match, vocab) &&
                match_len >= min_match && (int32_t) ext.size() >= min_ext) {
            result.insert(result.end(), ext.begin(), ext.end());
            return true;
        }
        return false;
    }

    const size_t scan_lo = n_total > 4096 ? n_total - 4096 : 0;
    const int max_l = (int) std::min<size_t>(8, n_total - 2);

    std::array<llama_token, 8> tail;
    for (int l = 0; l < max_l; ++l) {
        tail[(size_t) l] = seq_at(n_total - 1 - (size_t) l);
    }

    int best_l = 0;
    size_t best_end = 0;
    for (size_t end = p_len - 1; end-- > scan_lo + 3; ) {
        if (prompt[end] != tail[0] || prompt[end - 1] != tail[1]) {
            continue;
        }
        int l = 2;
        while (l < max_l && end >= (size_t) l && prompt[end - l] == tail[(size_t) l]) {
            ++l;
        }
        if (l >= 4 && l > best_l) {
            best_l = l;
            best_end = end;
            if (best_l == max_l) {
                break;
            }
        }
    }

    if (best_l >= 4 && best_end + 1 < p_len) {
        const size_t n_ext = std::min<size_t>((size_t) max_total - r_len, p_len - (best_end + 1));
        const size_t r_before = result.size();
        for (size_t k = 0; k < n_ext; ++k) {
            const llama_token tok = prompt[best_end + 1 + k];
            if (tok == LLAMA_TOKEN_NULL || (vocab && llama_vocab_is_eog(vocab, tok))) {
                break;
            }
            result.push_back(tok);
        }
        return result.size() > r_before;
    }
    return false;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if ((size_t) seq_id < spec->streak_accepted_this_step.size()) {
                spec->streak_accepted_this_step[seq_id] = false;
            }

            if (dp.drafting) {
                if (dp.result_tree) {
                    dp.result_tree->clear();
                }
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    static const float burst_ema_thr = [] {
        float res = 2.8f;
        if (const char * s = getenv("LLAMA_DSPARK_BURST_EMA"); s && *s) {
            char * end = nullptr;
            const double parsed = std::strtod(s, &end);
            if (end != s && std::isfinite(parsed)) { res = std::clamp((float) parsed, 1.0f, 10.0f); }
        }
        return res;
    }();
    for (auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
                const bool burst_active = spec->dspark_burst && dparams[seq_id].drafting &&
                        (size_t) seq_id < spec->streak_acc_ema.size() &&
                        spec->streak_acc_ema[seq_id] >= burst_ema_thr;
                impl->set_burst_active(seq_id, burst_active);
                if (burst_active) {
                    spec->burst_steps++;
                }
            }
        }

        // Point A (i299): Pre-DSpark exact-continuation skip via full-128K SAM
        if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK && !spec->sams.empty()) {
            const int32_t ndraft = spec->sam_ndraft;
            std::array<llama_token, 64> tail;
            std::vector<llama_token> sam_out;

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
                auto & dp = dparams[seq_id];
                if (!dp.drafting || !dp.prompt || !dp.result) {
                    continue;
                }
                if (dp.n_max == 0 || dp.id_last == LLAMA_TOKEN_NULL) {
                    continue;
                }
                if (spec->vocab_tgt && llama_vocab_is_eog(spec->vocab_tgt, dp.id_last)) {
                    continue;
                }
                if (seq_id < 0 || (size_t) seq_id >= spec->sams.size()) {
                    continue;
                }

                const bool burst_active = spec->dspark_burst &&
                        (size_t) seq_id < spec->streak_acc_ema.size() &&
                        spec->streak_acc_ema[seq_id] >= burst_ema_thr;
                static const bool scored_sam_on = [] {
                    const char * v = getenv("LLAMA_DSPARK_SCORED_SAM");
                    return v == nullptr || *v == '\0' || atoi(v) != 0;
                }();
                static const int32_t perseq_burst_skip_l = [] {
                    const char * v = getenv("LLAMA_SPEC_SAM_SKIP_PERSEQ_BURST");
                    return (v && *v) ? std::clamp(atoi(v), 3, 12) : 5;
                }();
                static const int32_t session_skip_min_l = [] {
                    const char * v = getenv("LLAMA_SPEC_SAM_SESSION_MIN_L");
                    return (v && *v) ? std::clamp(atoi(v), 3, 16) : 7;
                }();
                const int32_t skip_l = scored_sam_on
                        ? (burst_active ? std::min(spec->sam_skip_l, perseq_burst_skip_l) : spec->sam_skip_l)
                        : (burst_active ? std::min(spec->sam_skip_l, spec->sam_burst_skip_l) : spec->sam_skip_l);
                if ((size_t) seq_id < spec->pending_sam_cands.size()) {
                    spec->pending_sam_cands[seq_id].clear();
                }

                auto & sam = spec->sams[seq_id];
                // i311: Before per-seq SAM resets on a new request/prefix mismatch, persist its tokens into session_sam
                if (sam.tokens.size() >= 16 &&
                    (dp.prompt->size() < sam.synced_len ||
                     (sam.base_offset < dp.prompt->size() && (*dp.prompt)[sam.base_offset] != sam.tokens[0]))) {
                    spec->session_sam.append_span(sam.tokens);
                }
                sam.sync(*dp.prompt);

                const auto & prompt = *dp.prompt;
                const size_t n_inp = prompt.size() + 1;
                if (n_inp < (size_t) skip_l) {
                    continue;
                }

                const size_t tail_len = std::min<size_t>(n_inp, tail.size());
                const size_t p_take   = tail_len - 1;
                const size_t p_start  = prompt.size() - p_take;
                for (size_t i = 0; i < p_take; ++i) {
                    tail[i] = prompt[p_start + i];
                }
                tail[p_take] = dp.id_last;

                int32_t max_draft = (dp.n_max > 0) ? std::min<int32_t>(ndraft, dp.n_max) : ndraft;
                // i501/i502 (100% lossless Warm-Gated SAM B=24..32): Persistent SAM loads 20k+ tokens on boot,
                // so sam_skips>=5 tripped on cold task 0. Gate B=17..32 on true post-warmup skips (default 64, burst>=16).
                static const uint64_t sam_b32_min_skips = [] {
                    const char * v = getenv("LLAMA_SPEC_SAM_B32_MIN_SKIPS");
                    return (v != nullptr && *v != '\0') ? (uint64_t) std::clamp<long long>(atoll(v), 5, 100000) : 64ULL;
                }();
                // Batch #6: Gate B=24 strictly on per-seq history >= 64 tokens (immune to persistent cold session_sam misfires)
                // and cap <= 24 (never 31) so ubatch=32 never splits. Lower block still enforces per-seq match_len>=12.
                const bool sam_b32_warm = burst_active && sam.tokens.size() >= 64 &&
                    ((spec->sam_skips >= sam_b32_min_skips && spec->burst_sam_skips >= (sam_b32_min_skips / 4)) ||
                     sam.tokens.size() >= 256);
                if (!sam_b32_warm) {
                    max_draft = std::min<int32_t>(max_draft, 15);
                } else {
                    max_draft = std::min<int32_t>(max_draft, std::min<int32_t>(24, spec->sam_ndraft));
                }
                if (max_draft < 3) {
                    continue;
                }

                int32_t match_len = 0;
                bool sam_from_session = false;
                bool sam_hit = sam.query(tail.data(), tail_len, max_draft, match_len, sam_out, skip_l, spec->vocab_tgt) &&
                        match_len >= skip_l && (int32_t) sam_out.size() >= 3;
                if (!sam_hit && spec->session_sam.tokens.size() >= 16) {
                    const int32_t sess_l = scored_sam_on ? std::max(skip_l, session_skip_min_l) : skip_l;
                    if (spec->session_sam.query(tail.data(), tail_len, max_draft, match_len, sam_out, sess_l, spec->vocab_tgt) &&
                            match_len >= sess_l && (int32_t) sam_out.size() >= 3) {
                        sam_hit = true;
                        sam_from_session = true;
                    }
                }
                // Batch #6 (Twin break-even): Gate >15-token verify strictly on per-seq match_len>=12 (<=24).
                if (sam_hit && sam_out.size() > 15) {
                    if (sam_from_session || match_len < 12) {
                        sam_out.resize(15);
                    } else if (sam_out.size() > 24) {
                        sam_out.resize(24);
                    }
                }
                // i507: If not blind-skipping, stage up to 4 per-seq + 4 session candidates for DSpark Pass-1 scoring (0 ms!)
                if (!sam_hit && scored_sam_on && (size_t) seq_id < spec->pending_sam_cands.size()) {
                    auto & cands = spec->pending_sam_cands[seq_id];
                    const int32_t cand_cap = std::min<int32_t>(max_draft, spec->dspark_extend_cap);
                    sam.query_candidates(tail.data(), tail_len, cand_cap, 3, /*from_session=*/false, 4, spec->vocab_tgt, cands);
                    if (spec->session_sam.tokens.size() >= 16) {
                        spec->session_sam.query_candidates(tail.data(), tail_len, std::min<int32_t>(cand_cap, 15), 5, /*from_session=*/true, 4, spec->vocab_tgt, cands);
                    }
                }
                if (sam_hit) {
                    *dp.result = std::move(sam_out);
                    dp.drafting = false;
                    spec->impl_last[seq_id] = impl.get();
                    impl->clear_pending_calib(seq_id);
                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += dp.result->size();
                    spec->sam_skips++;
                    if (burst_active) {
                        spec->burst_sam_skips++;
                    }
                    if (dparams.size() == 1) {
                        impl->set_sam_commit_weights((int32_t) dp.result->size(), match_len, /*from_session=*/false);
                    }

                    SPC_DBG("SAM skipped %s for seq_id=%d: match_len=%d, gen=%zu%s\n",
                            common_speculative_type_to_str(impl->type).c_str(),
                            (int) seq_id, match_len, dp.result->size(),
                            burst_active ? " [burst]" : "");
                }
            }

            bool any_drafting = false;
            for (const auto & dp : dparams) {
                if (dp.drafting) {
                    any_drafting = true;
                    break;
                }
            }
            if (!any_drafting) {
                break;
            }
        }

        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                        if (dp.result_tree && !dp.result_tree->tokens.empty() &&
                                (int) dp.result_tree->tokens.size() > dp.n_max) {
                            dp.result_tree->tokens.resize(dp.n_max);
                            dp.result_tree->parent.resize(dp.n_max);
                            dp.result_tree->depth.resize(dp.n_max);
                        }
                    }
                }

                // Point B (i299): Post-DSpark full-128K suffix-extend (with i292 4096-scan fallback when LLAMA_SPEC_SAM=0)
                const bool is_non_linear_tree = dp.result_tree && dp.result_tree->is_tree();
                if (!is_non_linear_tree &&
                        impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK &&
                        common_speculative_dspark_suffix_extend_enabled()) {
                    dsv41_sam * sam = (seq_id >= 0 && (size_t) seq_id < spec->sams.size())
                            ? &spec->sams[seq_id] : nullptr;
                    static const bool scored_sam_b = [] {
                        const char * v = getenv("LLAMA_DSPARK_SCORED_SAM");
                        return v == nullptr || *v == '\0' || atoi(v) != 0;
                    }();
                    const int32_t pb_perseq_l = scored_sam_b ? 5 : 4;
                    bool ext_ok = common_speculative_dspark_suffix_extend(dp, spec->vocab_tgt, spec->dspark_extend_cap, sam, pb_perseq_l, scored_sam_b ? 2 : 1);
                    if (!ext_ok && spec->session_sam.tokens.size() >= 16) {
                        ext_ok = common_speculative_dspark_suffix_extend(dp, spec->vocab_tgt, spec->dspark_extend_cap, &spec->session_sam, scored_sam_b ? 6 : 4, scored_sam_b ? 2 : 1, /*sync_sam=*/false);
                    }
                    if (ext_ok && sam != nullptr) {
                        spec->sam_extends++;
                    }
                    if (dp.result_tree && !dp.result_tree->tokens.empty() &&
                            dp.result_tree->tokens.size() != result.size()) {
                        dp.result_tree->tokens = result;
                        dp.result_tree->parent.resize(result.size());
                        dp.result_tree->depth.resize(result.size());
                        for (size_t k = 0; k < result.size(); ++k) {
                            dp.result_tree->parent[k] = (int8_t) k;
                            dp.result_tree->depth[k]  = (int8_t) (k + 1);
                        }
                    }
                }

                if (dparams.size() == 1 && !is_non_linear_tree &&
                        impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK && result.size() > 5) {
                    impl->set_sam_commit_weights((int32_t) result.size(), 6, /*from_session=*/false);
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                if (dp.result_tree) {
                    dp.result_tree->clear();
                }
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    if (spec->dspark_burst && seq_id >= 0 && (size_t) seq_id < spec->streak_acc_ema.size()) {
        spec->streak_acc_ema[seq_id] = 0.75f * spec->streak_acc_ema[seq_id] + 0.25f * (float) n_accepted;
        spec->streak_accepted_this_step[seq_id] = true;
    }

    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

void common_speculative_record_verify(
        struct common_speculative * spec,
        llama_seq_id id_seq,
        double verify_ms,
        uint16_t n_rows,
        uint16_t n_accepted,
        const float * slot_y,
        size_t n_y,
        uint16_t n_acc_gate) {
    if (spec == nullptr || id_seq < 0 || (size_t) id_seq >= spec->impl_last.size()) {
        return;
    }

    const uint16_t eff_gate = (n_acc_gate != UINT16_MAX) ? n_acc_gate : n_accepted;
    if (spec->dspark_burst && (size_t) id_seq < spec->streak_acc_ema.size()) {
        if (spec->streak_accepted_this_step[id_seq]) {
            spec->streak_accepted_this_step[id_seq] = false;
        } else {
            spec->streak_acc_ema[id_seq] = 0.75f * spec->streak_acc_ema[id_seq] + 0.25f * (float) eff_gate;
        }
    }

    common_speculative_impl * impl = spec->impl_last[id_seq];
    if (impl == nullptr) {
        for (auto & candidate : spec->impls) {
            if (candidate->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) {
                impl = candidate.get();
                break;
            }
        }
    }

    if (impl != nullptr) {
        impl->record_verify(id_seq, verify_ms, n_rows, n_accepted, slot_y, n_y, n_acc_gate);
    }
}

void common_speculative_clear_pending_calib(struct common_speculative * spec, llama_seq_id id_seq) {
    if (spec == nullptr || id_seq < 0) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->clear_pending_calib(id_seq);
    }
}

void common_speculative_recycle_observe(struct common_speculative * spec, llama_token prev_tok, const llama_token * next_topk, int32_t k) {
    if (spec == nullptr || prev_tok < 0 || next_topk == nullptr || k <= 0) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->recycle_observe(prev_tok, next_topk, k);
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        std::string str_sam;
        if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK && !spec->sams.empty()) {
            str_sam = string_format(", #sam_skips = %zu, #sam_extends = %zu",
                    spec->sam_skips, spec->sam_extends);
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str(),
                str_sam.c_str());
    }

    if (!spec->sams.empty() && (spec->sam_skips > 0 || spec->sam_extends > 0)) {
        SPC_INF("SAM-Decoding stats: sam_skips=%zu, sam_extends=%zu\n",
                spec->sam_skips, spec->sam_extends);
    }
    if (spec->dspark_burst && (spec->burst_sam_skips > 0 || spec->burst_steps > 0)) {
        SPC_INF("i309 DSpark Burst stats: burst_sam_skips=%zu, burst_steps=%zu\n",
                spec->burst_sam_skips, spec->burst_steps);
    }
}
