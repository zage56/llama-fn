#include "sampling.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#include <memory>
#include <random>
#include <string_view>
#include <unordered_map>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
        rng.seed(llama_sampler_get_seed(chain) ^ 0x9e3779b9u);
    }

    static void fill_logits(struct llama_context * ctx, int idx, std::vector<llama_token_data> & buf, llama_token_data_array & arr) {
        const float *       sampled_probs  = llama_get_sampled_probs_ith     (ctx, idx);
        const float *       sampled_logits = llama_get_sampled_logits_ith    (ctx, idx);
        const llama_token * sampled_ids    = llama_get_sampled_candidates_ith(ctx, idx);

        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);

        const int n_vocab = llama_vocab_n_tokens(vocab);

        if (sampled_probs) {
            const uint32_t sampled_probs_count = llama_get_sampled_probs_count_ith(ctx, idx);
            buf.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                buf[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = llama_get_sampled_logits_count_ith(ctx, idx);
            buf.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                buf[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = llama_get_logits_ith(ctx, idx);
            GGML_ASSERT(logits != nullptr);
            buf.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                buf[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        arr = { buf.data(), buf.size(), -1, false };
    }

    void set_logits(struct llama_context * ctx, int idx) {
        fill_logits(ctx, idx, cur, cur_p);
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
    }

    const bool pure_greedy_backend = params.backend_sampling && params.mirostat == 0 &&
        params.temp <= 0.0f && params.dynatemp_range == 0.0f && params.n_probs == 0 &&
        params.penalty_repeat == 1.0f && params.penalty_freq == 0.0f && params.penalty_present == 0.0f &&
        params.dry_multiplier == 0.0f && !grmr && !rbudget && samplers.empty();
    if (pure_greedy_backend) {
        samplers.push_back(llama_sampler_init_greedy());
    } else if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    if (grmr && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (rbudget && params.backend_sampling) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
    };

    return result;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    return new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
    };
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->rng        = src->rng;
    dst->t_total_us = src->t_total_us;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

static bool is_pure_greedy_chain(const struct common_sampler * gsmpl, struct llama_context * ctx, int idx) {
    return !gsmpl->rbudget && !grammar_should_apply(const_cast<struct common_sampler *>(gsmpl)) &&
           llama_get_sampled_probs_ith(ctx, idx) == nullptr &&
           llama_get_sampled_logits_ith(ctx, idx) == nullptr &&
           llama_sampler_chain_n(gsmpl->chain) == 1 &&
           std::strcmp(llama_sampler_name(llama_sampler_chain_get(gsmpl->chain, 0)), "greedy") == 0;
}

static llama_token greedy_argmax_logits(struct llama_context * ctx, int idx, float * best_val_out = nullptr) {
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (logits == nullptr) {
        return LLAMA_TOKEN_NULL;
    }
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        return LLAMA_TOKEN_NULL;
    }

    llama_token best_id = 0;
    float best_val = logits[0];
    // i260: shortlist-aware greedy scan (832 floats instead of 129,280 when LLAMA_LM_HEAD_SHORTLIST is active).
    static const int sl_req = [] {
        const char * v = getenv("LLAMA_LM_HEAD_SHORTLIST");
        return (v && *v) ? atoi(v) : 0;
    }();
    int scan_head = n_vocab;
    int scan_tail = n_vocab;
    if (sl_req > 0 && sl_req < n_vocab) {
        const int n_head = std::min(n_vocab, std::max(32, (sl_req + 31) & ~31));
        const int eos_id = llama_vocab_eos(vocab);
        const int eot_id = llama_vocab_eot(vocab);
        int min_sp = n_vocab - 320;
        if (eos_id >= 0 && eos_id < min_sp) { min_sp = eos_id; }
        if (eot_id >= 0 && eot_id < min_sp) { min_sp = eot_id; }
        const int t_start = std::max(n_head, min_sp & ~31);
        // Runtime safety check: only skip [n_head, t_start) if shortlist actually filled the gap with -INFINITY
        if (n_head < t_start && logits[n_head] == -INFINITY && logits[t_start - 1] == -INFINITY) {
            scan_head = n_head;
            scan_tail = t_start;
        }
    }
    int i = 1;
#if defined(__AVX2__)
    if (scan_head >= 16) {
        __m256 vmax = _mm256_set1_ps(std::isnan(best_val) ? -INFINITY : best_val);
        __m256i vidx = _mm256_set1_epi32(best_id);
        __m256i vcur = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i vstep = _mm256_set1_epi32(8);
        int j = 0;
        for (; j + 8 <= scan_head; j += 8) {
            const __m256 v = _mm256_loadu_ps(logits + j);
            const __m256 gt = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
            vmax = _mm256_blendv_ps(vmax, v, gt);
            vidx = _mm256_blendv_epi8(vidx, vcur, _mm256_castps_si256(gt));
            vcur = _mm256_add_epi32(vcur, vstep);
        }
        alignas(32) float vals[8];
        alignas(32) int32_t ids[8];
        _mm256_store_ps(vals, vmax);
        _mm256_store_si256((__m256i *) ids, vidx);
        for (int k = 0; k < 8; ++k) {
            if (!std::isnan(vals[k]) && (std::isnan(best_val) || vals[k] > best_val || (vals[k] == best_val && ids[k] < best_id))) {
                best_val = vals[k];
                best_id = ids[k];
            }
        }
        i = j;
    }
#endif
    for (; i < scan_head; ++i) {
        const float v = logits[i];
        if (!std::isnan(v) && (std::isnan(best_val) || v > best_val)) {
            best_val = v;
            best_id = i;
        }
    }
    for (int i = scan_tail; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isnan(v) && (std::isnan(best_val) || v > best_val)) {
            best_val = v;
            best_id = i;
        }
    }
    if (best_val_out != nullptr) {
        *best_val_out = best_val;
    }
    return best_id;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    llama_synchronize(ctx);

    // start measuring sampling time after the llama_context synchronization in order to not measure any ongoing async operations
    const auto tm = gsmpl->tm();

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // Check if a backend sampler has already sampled a token in which case we
    // return that token id directly (skip full-vocab set_logits unless n_probs > 0).
    {
        id = llama_get_sampled_token_ith(ctx, idx);

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'. Will not run any CPU samplers\n", __func__, id);

            GGML_ASSERT(!gsmpl->grmr    && "using grammar in combination with backend sampling is not supported");
            GGML_ASSERT(!gsmpl->rbudget && "using reasoning budget in combination with backend sampling is not supported");

            if (gsmpl->params.n_probs > 0 &&
                (llama_get_sampled_probs_ith(ctx, idx) != nullptr || llama_get_sampled_logits_ith(ctx, idx) != nullptr)) {
                gsmpl->set_logits(ctx, idx);
                for (size_t i = 0; i < cur_p.size; ++i) {
                    if (cur_p.data[i].id == id) {
                        cur_p.selected = i;
                        break;
                    }
                }
            }

            return id;
        }
    }

    // Fast path (i245): pure greedy chain with no grammar/rbudget/n_probs avoids constructing the full-vocab llama_token_data array.
    if (gsmpl->params.n_probs == 0 && is_pure_greedy_chain(gsmpl, ctx, idx)) {
        float best_val = 0.0f;
        const llama_token best_id = greedy_argmax_logits(ctx, idx, &best_val);
        if (best_id != LLAMA_TOKEN_NULL) {
            gsmpl->cur.resize(1);
            gsmpl->cur[0] = llama_token_data{ best_id, best_val, 1.0f };
            gsmpl->cur_p = { gsmpl->cur.data(), 1, 0, true };
            return best_id;
        }
    }

    gsmpl->set_logits(ctx, idx);

    // apply reasoning budget first
    llama_sampler_apply(rbudget, &cur_p);

    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr, &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    gsmpl->set_logits(ctx, idx);

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    llama_sampler_apply(chain, &cur_p);

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

std::vector<uint8_t> common_sampler_build_sink_ban(const struct llama_vocab * vocab) {
    if (!vocab) {
        return {};
    }

    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0) {
        return {};
    }

    std::vector<uint8_t> ban((size_t) n_vocab, 0);
    const llama_token bos = llama_vocab_bos(vocab);

    std::vector<std::string> marks;
    for (llama_token id = 0; id < n_vocab; ++id) {
        const auto attr = llama_vocab_get_attr(vocab, id);
        const bool is_normal_or_byte = (attr & (LLAMA_TOKEN_ATTR_NORMAL | LLAMA_TOKEN_ATTR_BYTE)) != 0;
        const bool is_control = (attr & LLAMA_TOKEN_ATTR_CONTROL) != 0;
        const char * txt = llama_vocab_get_text(vocab, id);
        const bool is_think = txt != nullptr &&
            (std::strcmp(txt, "<think>") == 0 || std::strcmp(txt, "</think>") == 0);

        if (!is_normal_or_byte || is_control || llama_vocab_is_eog(vocab, id) || id == bos || is_think) {
            ban[(size_t) id] = 1;
            if (txt != nullptr && std::strlen(txt) >= 3) {
                marks.emplace_back(txt);
            }
        }
    }

    std::sort(marks.begin(), marks.end());
    marks.erase(std::unique(marks.begin(), marks.end()), marks.end());

    for (llama_token id = 0; id < n_vocab; ++id) {
        if (ban[(size_t) id] != 0) {
            continue;
        }
        const char * txt = llama_vocab_get_text(vocab, id);
        if (txt == nullptr || std::strlen(txt) < 3) {
            continue;
        }
        const std::string_view sv(txt);
        for (const auto & m : marks) {
            if (sv.find(m) != std::string_view::npos) {
                ban[(size_t) id] = 2;
                break;
            }
        }
    }

    return ban;
}

static llama_token common_sampler_sample_alt_pass(
        struct common_sampler * gsmpl,
        const float * saved_logits,
        size_t n_vocab,
        const std::vector<llama_token> & excl,
        const std::vector<uint8_t> & ban,
        bool apply_grammar,
        llama_token best_raw) {
    auto is_excluded = [&](llama_token id) -> bool {
        if (id < 0 || (size_t) id >= n_vocab) {
            return true;
        }
        if ((size_t) id < ban.size() && ban[(size_t) id] != 0) {
            return true;
        }
        return std::find(excl.begin(), excl.end(), id) != excl.end();
    };

    auto & cur   = gsmpl->cur;
    auto & cur_p = gsmpl->cur_p;

    cur.resize(n_vocab);
    for (size_t i = 0; i < n_vocab; ++i) {
        const float v = saved_logits[i];
        const bool ok = !is_excluded((llama_token) i) && std::isfinite(v);
        cur[i] = llama_token_data{ (llama_token) i, ok ? v : -INFINITY, 0.0f };
    }
    cur_p = { cur.data(), cur.size(), -1, false };

    llama_sampler_apply(gsmpl->rbudget, &cur_p);
    if (apply_grammar && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(gsmpl->grmr, &cur_p);
    }

    auto find_best_finite = [&]() -> llama_token {
        llama_token best = LLAMA_TOKEN_NULL;
        float best_val = -INFINITY;
        for (size_t i = 0; i < cur_p.size; ++i) {
            const llama_token id = cur_p.data[i].id;
            const float l = cur_p.data[i].logit;
            if (!is_excluded(id) && std::isfinite(l) && (best == LLAMA_TOKEN_NULL || l > best_val)) {
                best = id;
                best_val = l;
            }
        }
        if (best != LLAMA_TOKEN_NULL) {
            return best;
        }
        return apply_grammar ? LLAMA_TOKEN_NULL : best_raw;
    };

    bool compacted = false;
    auto compact_valid = [&]() -> size_t {
        size_t write = 0;
        for (size_t i = 0; i < cur_p.size; ++i) {
            const llama_token_data & d = cur_p.data[i];
            if (!is_excluded(d.id) && std::isfinite(d.logit)) {
                cur_p.data[write++] = d;
            }
        }
        if (!compacted || write != cur_p.size) {
            cur_p.size = write;
            cur_p.selected = -1;
            if (!compacted) {
                cur_p.sorted = false;
            }
        }
        compacted = true;
        return write;
    };

    llama_token best_fallback = find_best_finite();

    const int n_chain = llama_sampler_chain_n(gsmpl->chain);
    for (int ci = 0; ci < n_chain; ++ci) {
        llama_sampler * sub = llama_sampler_chain_get(gsmpl->chain, ci);
        const char * sname = llama_sampler_name(sub);
        const bool is_id_modifier = sname != nullptr &&
            (std::strcmp(sname, "logit-bias") == 0 ||
             std::strcmp(sname, "penalties") == 0 ||
             std::strcmp(sname, "dry") == 0);

        if (is_id_modifier) {
            llama_sampler_apply(sub, &cur_p);
            for (size_t i = 0; i < cur_p.size; ++i) {
                if (is_excluded(cur_p.data[i].id) || !std::isfinite(cur_p.data[i].logit)) {
                    cur_p.data[i].logit = -INFINITY;
                }
            }
            best_fallback = find_best_finite();
        } else {
            if (compact_valid() == 0) {
                if (best_fallback == LLAMA_TOKEN_NULL) {
                    return LLAMA_TOKEN_NULL;
                }
                cur.resize(1);
                cur[0] = llama_token_data{ best_fallback, saved_logits[best_fallback], 1.0f };
                cur_p = { cur.data(), 1, 0, true };
                return best_fallback;
            }
            llama_sampler_apply(sub, &cur_p);
        }
    }

    if (!compacted && compact_valid() == 0) {
        if (best_fallback == LLAMA_TOKEN_NULL) {
            return LLAMA_TOKEN_NULL;
        }
        cur.resize(1);
        cur[0] = llama_token_data{ best_fallback, saved_logits[best_fallback], 1.0f };
        cur_p = { cur.data(), 1, 0, true };
        return best_fallback;
    }

    if (cur_p.selected >= 0 && (size_t) cur_p.selected < cur_p.size) {
        const llama_token_data & picked = cur_p.data[cur_p.selected];
        if (!is_excluded(picked.id) && std::isfinite(picked.logit)) {
            return picked.id;
        }
    }

    const llama_token fallback = find_best_finite();
    if (fallback == LLAMA_TOKEN_NULL) {
        return LLAMA_TOKEN_NULL;
    }
    cur.resize(1);
    cur[0] = llama_token_data{ fallback, saved_logits[fallback], 1.0f };
    cur_p = { cur.data(), 1, 0, true };
    return fallback;
}

llama_token common_sampler_sample_alt(
        struct common_sampler * gsmpl,
        const float * saved_logits,
        size_t n_vocab,
        const std::vector<llama_token> & excl,
        const std::vector<uint8_t> & ban) {
    if (!gsmpl || !saved_logits || n_vocab == 0) {
        return LLAMA_TOKEN_NULL;
    }

    const auto tm = gsmpl->tm();

    llama_token best_raw = LLAMA_TOKEN_NULL;
    float best_raw_val = -INFINITY;
    for (size_t i = 0; i < n_vocab; ++i) {
        if ((i < ban.size() && ban[i] != 0) ||
            std::find(excl.begin(), excl.end(), (llama_token) i) != excl.end()) {
            continue;
        }
        const float v = saved_logits[i];
        if (std::isfinite(v) && (best_raw == LLAMA_TOKEN_NULL || v > best_raw_val)) {
            best_raw = (llama_token) i;
            best_raw_val = v;
        }
    }
    if (best_raw == LLAMA_TOKEN_NULL) {
        return LLAMA_TOKEN_NULL;
    }

    const llama_token id = common_sampler_sample_alt_pass(
            gsmpl, saved_logits, n_vocab, excl, ban, /*apply_grammar=*/ false, best_raw);
    if (!grammar_should_apply(gsmpl)) {
        return id;
    }

    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };
        llama_sampler_apply(gsmpl->grmr, &single_token_data_array);
        if (single_token_data_array.data[0].logit != -INFINITY) {
            return id;
        }
    }

    return common_sampler_sample_alt_pass(
            gsmpl, saved_logits, n_vocab, excl, ban, /*apply_grammar=*/ true, best_raw);
}

static float compute_prob_of_token(
        struct common_sampler * gsmpl,
        const llama_token_data_array * cur_p,
        llama_token tok,
        bool grammar_first,
        std::vector<llama_token_data> & cand) {
    if (!cur_p || cur_p->size == 0) {
        return 0.0f;
    }

    const int32_t n_chain = llama_sampler_chain_n(gsmpl->chain);
    if (n_chain > 0 && std::strcmp(llama_sampler_name(llama_sampler_chain_get(gsmpl->chain, n_chain - 1)), "greedy") == 0) {
        return (cur_p->selected >= 0 && (size_t) cur_p->selected < cur_p->size && cur_p->data[cur_p->selected].id == tok) ? 1.0f : 0.0f;
    }

    const bool masked = !grammar_first && grammar_should_apply(gsmpl);
    if (masked) {
        cand.assign(cur_p->data, cur_p->data + cur_p->size);
        llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
        llama_sampler_apply(gsmpl->grmr, &arr);
    }

    float p_sum = 0.0f;
    float p_tok = 0.0f;
    for (size_t k = 0; k < cur_p->size; ++k) {
        const float p = (masked && cand[k].logit == -INFINITY) ? 0.0f : cur_p->data[k].p;
        if (masked) {
            p_sum += p;
        }
        if (cur_p->data[k].id == tok) {
            p_tok = p;
        }
    }

    if (masked && p_sum > 0.0f) {
        p_tok /= p_sum;
    }

    return p_tok;
}

static llama_token eval_readonly_top1(
        struct common_sampler * gsmpl,
        struct llama_context * ctx,
        int idx,
        llama_sampler_ptr & ro_chain,
        std::vector<llama_token_data> & ro_cur) {
    const llama_token id = llama_get_sampled_token_ith(ctx, idx);
    if (id != LLAMA_TOKEN_NULL) {
        return id;
    }

    if (is_pure_greedy_chain(gsmpl, ctx, idx)) {
        const llama_token best = greedy_argmax_logits(ctx, idx);
        if (best != LLAMA_TOKEN_NULL) {
            return best;
        }
    }

    if (!ro_chain) {
        ro_chain.reset(llama_sampler_clone(gsmpl->chain));
    }

    llama_token_data_array ro_cur_p{};
    common_sampler::fill_logits(ctx, idx, ro_cur, ro_cur_p);
    llama_sampler_apply(gsmpl->rbudget, &ro_cur_p);
    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(gsmpl->grmr, &ro_cur_p);
    }
    llama_sampler_apply(ro_chain.get(), &ro_cur_p);
    GGML_ASSERT(ro_cur_p.selected != -1 && "no selected token during read-only sampling");
    return ro_cur_p.data[ro_cur_p.selected].id;
}

static float eval_readonly_prob(
        struct common_sampler * gsmpl,
        struct llama_context * ctx,
        int idx,
        llama_token tok,
        bool grammar_first,
        llama_sampler_ptr & ro_chain,
        std::vector<llama_token_data> & ro_cur,
        std::vector<llama_token_data> & cand) {
    llama_token_data_array ro_cur_p{};
    if (llama_get_sampled_probs_ith(ctx, idx) != nullptr) {
        common_sampler::fill_logits(ctx, idx, ro_cur, ro_cur_p);
        return compute_prob_of_token(gsmpl, &ro_cur_p, tok, grammar_first, cand);
    }

    if (!ro_chain) {
        ro_chain.reset(llama_sampler_clone(gsmpl->chain));
    }

    common_sampler::fill_logits(ctx, idx, ro_cur, ro_cur_p);
    llama_sampler_apply(gsmpl->rbudget, &ro_cur_p);
    if (grammar_first && grammar_should_apply(gsmpl)) {
        llama_sampler_apply(gsmpl->grmr, &ro_cur_p);
    }
    llama_sampler_apply(ro_chain.get(), &ro_cur_p);

    if (!grammar_first && grammar_should_apply(gsmpl)) {
        cand.assign(ro_cur_p.data, ro_cur_p.data + ro_cur_p.size);
        llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
        llama_sampler_apply(gsmpl->grmr, &arr);

        float p_sum = 0.0f;
        float p_tok = 0.0f;
        for (size_t k = 0; k < ro_cur_p.size; ++k) {
            const float p = cand[k].logit == -INFINITY ? 0.0f : ro_cur_p.data[k].p;
            p_sum += p;
            if (ro_cur_p.data[k].id == tok) {
                p_tok = p;
            }
        }
        if (p_sum > 0.0f) {
            return p_tok / p_sum;
        }

        // Grammar masked out all candidates from the first pass: re-evaluate with grammar applied first.
        common_sampler::fill_logits(ctx, idx, ro_cur, ro_cur_p);
        llama_sampler_apply(gsmpl->rbudget, &ro_cur_p);
        llama_sampler_apply(gsmpl->grmr, &ro_cur_p);
        llama_sampler_apply(ro_chain.get(), &ro_cur_p);
        for (size_t k = 0; k < ro_cur_p.size; ++k) {
            if (ro_cur_p.data[k].id == tok) {
                return ro_cur_p.data[k].p;
            }
        }
        return 0.0f;
    }

    return compute_prob_of_token(gsmpl, &ro_cur_p, tok, grammar_first, cand);
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first, std::vector<float> * slot_y_out) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    if (slot_y_out != nullptr) {
        slot_y_out->assign(draft.size(), 0.0f);
    }

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    llama_sampler_ptr ro_chain;
    std::vector<llama_token_data> ro_cur;
    std::vector<llama_token_data> cand;

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        if (slot_y_out != nullptr) {
            if (gsmpl->params.temp <= 0.0f) {
                (*slot_y_out)[i] = (draft[i] == id) ? 1.0f : 0.0f;
            } else if (llama_get_sampled_token_ith(ctx, idxs[i]) != LLAMA_TOKEN_NULL &&
                       (gsmpl->params.n_probs == 0 || llama_get_sampled_probs_ith(ctx, idxs[i]) == nullptr)) {
                (*slot_y_out)[i] = eval_readonly_prob(gsmpl, ctx, idxs[i], draft[i], grammar_first, ro_chain, ro_cur, cand);
            } else {
                (*slot_y_out)[i] = compute_prob_of_token(gsmpl, &gsmpl->cur_p, draft[i], grammar_first, cand);
            }
        }

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (slot_y_out != nullptr && i + 1 < draft.size()) {
        for (size_t j = i + 1; j < draft.size(); ++j) {
            if (gsmpl->params.temp <= 0.0f) {
                const llama_token top1 = eval_readonly_top1(gsmpl, ctx, idxs[j], ro_chain, ro_cur);
                (*slot_y_out)[j] = (draft[j] == top1) ? 1.0f : 0.0f;
            } else {
                (*slot_y_out)[j] = eval_readonly_prob(gsmpl, ctx, idxs[j], draft[j], grammar_first, ro_chain, ro_cur, cand);
            }
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first, std::vector<float> * slot_y_out) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    if (slot_y_out != nullptr) {
        slot_y_out->assign(draft.size(), 0.0f);
    }

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    llama_sampler_ptr ro_chain;
    std::vector<llama_token_data> ro_cur;

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (slot_y_out != nullptr) {
            if (gsmpl->params.temp <= 0.0f) {
                (*slot_y_out)[i] = (draft[i] == id_tgt) ? 1.0f : 0.0f;
            } else {
                (*slot_y_out)[i] = (q_x > 0.0f) ? std::min(1.0f, p_x / q_x) : p_x;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (slot_y_out != nullptr && i + 1 < draft.size()) {
        for (size_t j = i + 1; j < draft.size(); ++j) {
            if (gsmpl->params.temp <= 0.0f) {
                const llama_token top1 = eval_readonly_top1(gsmpl, ctx, idxs[j], ro_chain, ro_cur);
                (*slot_y_out)[j] = (draft[j] == top1) ? 1.0f : 0.0f;
            } else {
                const float p_x = eval_readonly_prob(gsmpl, ctx, idxs[j], draft[j], grammar_first, ro_chain, ro_cur, cand);
                const float q_x = prob_of(draft_q[j].data(), draft_q[j].size(), draft[j]);
                (*slot_y_out)[j] = (q_x > 0.0f) ? std::min(1.0f, p_x / q_x) : p_x;
            }
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first, std::vector<float> * slot_y_out) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first, slot_y_out);
}

llama_tokens common_sampler_sample_and_accept_tree(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<int8_t> & parent, std::vector<int32_t> & won_nodes, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(parent.size() == draft.size() && "parent.size() must be draft.size()");

    llama_tokens result;
    result.reserve(idxs.size());

    won_nodes.clear();
    won_nodes.reserve(idxs.size());
    won_nodes.push_back(0);

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));

    static const bool univer_ot_on = [] { const char * v = getenv("LLAMA_DSPARK_UNIVER_OT"); return v != nullptr && *v != '\0' && std::atoi(v) != 0; }();
    int32_t cur = 0;
    while (true) {
        llama_token id = LLAMA_TOKEN_NULL;
        // i550 (UniVer Conditional OT, arXiv:2605.04543): exact sibling-set coupling for temp > 0 stochastic tree sampling
        if (univer_ot_on && gsmpl->params.temp > 0.0f && !grammar_first) {
            std::vector<size_t> sibs;
            for (size_t k = 0; k < draft.size(); ++k) {
                if (parent[k] == cur) { sibs.push_back(k); }
            }
            if (sibs.size() >= 2) {
                // Draw once from exact target distribution; if sampled token matches any sibling, accept immediately (exact marginal)
                id = common_sampler_sample(gsmpl, ctx, idxs[cur], false);
            }
        }
        if (id == LLAMA_TOKEN_NULL) {
            id = common_sampler_sample(gsmpl, ctx, idxs[cur], grammar_first);
        }

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        if (llama_vocab_is_eog(vocab, id)) {
            break;
        }

        int32_t next = -1;
        for (size_t k = 0; k < draft.size(); ++k) {
            if (parent[k] == cur && draft[k] == id) {
                next = (int32_t) (k + 1);
                break;
            }
        }
        if (next < 0) {
            break;
        }

        won_nodes.push_back(next);
        cur = next;
    }

    return result;
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
