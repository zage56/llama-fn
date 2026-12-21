// engine/include/llama-regime.h
// i409.5 (B1) + i410.5 (B5) + i414.6/7 (B7-B9):
// O(1) Vocab Structural-Risk Table & 5-Regime XML/Quote/Brace Stack Automaton.
#pragma once

#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
#include <string>
#include <string_view>
#include "llama.h"

enum VocabRiskFlag : uint16_t {
    VF_NONE          = 0x0000,
    VF_BRACE_OPEN    = 0x0001, // '{', '[', '('
    VF_BRACE_CLOSE   = 0x0002, // '}', ']', ')'
    VF_CODE_FENCE    = 0x0004, // "```"
    VF_OP_SIGN_NUM   = 0x0008, // +-*/%=!<>^&|~, digits '0'..'9', decimal '.'
    VF_THINK_OPEN    = 0x0010, // "<think>"
    VF_THINK_CLOSE   = 0x0020, // "</think>"
    VF_SAFE_WS       = 0x0040, // strictly pure whitespace / indentation runs
    VF_QUOTE         = 0x0080, // '"', '\''
    VF_XML_TAG       = 0x0100, // '<', "</", "/>", '>'
    VF_ATTR_ASSIGN   = 0x0200, // '=', "=\"", "='"
    VF_LEADING_SPACE = 0x0400, // piece starts with ' ', '\n', or '\t'
    VF_SUBUNIT_CLOSE = 0x0800, // "</g>", "</section>", "}\n", "\n##"
    VF_ARTIFACT_END  = 0x1000  // "</svg>", "</html>", closing "```", EOS
};

enum TokenRisk : uint8_t {
    RISK_SAFE     = 0, // strictly pure whitespace/indentation runs
    RISK_NORMAL   = 1, // natural-language prose words & punctuation
    RISK_CRITICAL = 2  // t==0 anchor, braces, quotes, XML tags, attr-assign, operators, digits, think/closure
};

enum SlotRegimeId : uint8_t {
    REGIME_TAG_GUARD        = 0,
    REGIME_THINK_CRUCIAL    = 1,
    REGIME_THINK_DRAFT      = 2,
    REGIME_CODE_LOGIC       = 3,
    REGIME_CODE_BOILERPLATE = 4,
    REGIME_REPAIR_AUDIT     = 5
};

struct RuntimeRegimeMod {
    SlotRegimeId regime_id        = REGIME_CODE_BOILERPLATE;
    float        bias_scale       = 1.00f;
    float        tau_mass_base    = 0.85f;
    float        mu_prose         = 0.90f;
    int32_t      k_max            = 15;
    bool         mask_think_close = false;
    bool         mask_eos         = false;
};

struct SlotRegimeState {
    bool     in_think             = false;
    bool     fence_open           = false;
    bool     in_xml_tag           = false;
    bool     in_dquote            = false;
    bool     in_squote            = false;
    bool     after_attr_eq        = false;
    bool     after_closing_quote  = false;
    bool     compositional_prompt = false;
    bool     repair_audit_turn    = false;
    bool     quarantine_sam_span  = false;
    int32_t  brace_depth          = 0;
    int32_t  paren_depth          = 0;
    int32_t  bracket_depth        = 0;
    int32_t  xml_tag_depth        = 0;
    int32_t  debias_pulse_rem     = 0;
    uint32_t op_window_bits       = 0;
    float    recent_op_density    = 0.0f;
    float    regret_ledger        = 0.0f;
    RuntimeRegimeMod active_mod;

    void reset() {
        *this = SlotRegimeState{};
    }
};

struct VocabRiskTable {
    std::vector<uint16_t>    flags;
    std::vector<std::string> pieces;
    llama_token tok_think_open  = LLAMA_TOKEN_NULL;
    llama_token tok_think_close = LLAMA_TOKEN_NULL;
    llama_token tok_eos         = LLAMA_TOKEN_NULL;

    bool built() const { return !flags.empty(); }

    void build(const llama_vocab * vocab) {
        if (!vocab) return;
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        flags.assign(n_vocab, VF_NONE);
        pieces.resize(n_vocab);

        auto find_exact = [&](const char * text) -> llama_token {
            llama_token tmp[4];
            int n = llama_tokenize(vocab, text, (int32_t) std::strlen(text), tmp, 4, false, true);
            return (n == 1) ? tmp[0] : LLAMA_TOKEN_NULL;
        };
        tok_think_open  = find_exact("<think>");
        tok_think_close = find_exact("</think>");
        tok_eos         = llama_vocab_eos(vocab);

        char buf[256];
        for (int32_t id = 0; id < n_vocab; ++id) {
            if (id == tok_eos)         { flags[id] |= VF_ARTIFACT_END; continue; }
            if (id == tok_think_open)  { flags[id] |= VF_THINK_OPEN;   continue; }
            if (id == tok_think_close) { flags[id] |= VF_THINK_CLOSE;  continue; }

            int32_t len = llama_token_to_piece(vocab, id, buf, sizeof(buf) - 1, 0, true);
            if (len <= 0) continue;
            buf[len] = '\0';
            pieces[id].assign(buf, (size_t) len);
            std::string_view sv(pieces[id]);

            if (sv[0] == ' ' || sv[0] == '\n' || sv[0] == '\t') {
                flags[id] |= VF_LEADING_SPACE;
            }
            if (sv.find("```") != std::string_view::npos) {
                flags[id] |= (VF_CODE_FENCE | VF_ARTIFACT_END);
            }
            if (sv.find("<think>")  != std::string_view::npos) flags[id] |= VF_THINK_OPEN;
            if (sv.find("</think>") != std::string_view::npos) flags[id] |= VF_THINK_CLOSE;
            if (sv.find("</g>") != std::string_view::npos ||
                sv.find("</section>") != std::string_view::npos ||
                sv.find("\n##") != std::string_view::npos ||
                sv.find("}\n") != std::string_view::npos) {
                flags[id] |= VF_SUBUNIT_CLOSE;
            }
            if (sv.find("</svg>") != std::string_view::npos ||
                sv.find("</html>") != std::string_view::npos) {
                flags[id] |= VF_ARTIFACT_END;
            }

            bool all_ws = true;
            for (size_t i = 0; i < sv.size(); ++i) {
                const unsigned char c = static_cast<unsigned char>(sv[i]);
                if (c != ' ' && c != '\n' && c != '\t' && c != '\r') all_ws = false;

                if (c == '{' || c == '[' || c == '(')      flags[id] |= VF_BRACE_OPEN;
                else if (c == '}' || c == ']' || c == ')') flags[id] |= VF_BRACE_CLOSE;
                else if (c == '"' || c == '\'')            flags[id] |= VF_QUOTE;
                else if (c == '<' || c == '>')             flags[id] |= (VF_XML_TAG | VF_OP_SIGN_NUM);
                else if (c == '=')                         flags[id] |= (VF_ATTR_ASSIGN | VF_OP_SIGN_NUM);
                else if ((c >= '0' && c <= '9') ||
                         c == '+' || c == '-' || c == '*' || c == '/' ||
                         c == '%' || c == '!' || c == '^' || c == '&' ||
                         c == '|' || c == '~' || c == '.') {
                    flags[id] |= VF_OP_SIGN_NUM;
                }
            }
            if (all_ws && (flags[id] & ~VF_LEADING_SPACE) == 0) {
                flags[id] |= VF_SAFE_WS;
            }
        }
    }

    inline TokenRisk classify_candidate(int32_t t_idx, llama_token tok, SlotRegimeId regime) const {
        if (t_idx == 0) return RISK_CRITICAL;
        if (tok < 0 || (size_t) tok >= flags.size()) return RISK_NORMAL;
        const uint16_t f = flags[tok];
        constexpr uint16_t kCriticalMask =
            VF_BRACE_OPEN | VF_BRACE_CLOSE | VF_CODE_FENCE |
            VF_OP_SIGN_NUM | VF_THINK_OPEN | VF_THINK_CLOSE |
            VF_QUOTE | VF_XML_TAG | VF_ATTR_ASSIGN | VF_ARTIFACT_END;
        if (f & kCriticalMask) return RISK_CRITICAL;
        if ((f & VF_SAFE_WS) && regime != REGIME_TAG_GUARD && regime != REGIME_REPAIR_AUDIT) {
            return RISK_SAFE;
        }
        return RISK_NORMAL;
    }
};

inline void refresh_regime_mod(SlotRegimeState & st) {
    const bool has_open_structure =
        st.fence_open || st.in_xml_tag || st.in_dquote || st.in_squote ||
        (st.xml_tag_depth > 0) || (st.brace_depth > 0) ||
        (st.paren_depth > 0) || (st.bracket_depth > 0);

    if (st.repair_audit_turn) {
        st.active_mod = { REGIME_REPAIR_AUDIT, 0.25f, 0.93f, 1.20f, 6, has_open_structure, has_open_structure };
    } else if (!st.in_think && has_open_structure && (st.in_xml_tag || st.in_dquote || st.in_squote || st.xml_tag_depth > 0)) {
        st.active_mod = { REGIME_TAG_GUARD, 0.30f, 0.92f, 1.15f, 6, true, true };
    } else if (st.in_think && st.recent_op_density >= 0.20f) {
        st.active_mod = { REGIME_THINK_CRUCIAL, 0.65f, 0.76f, 0.95f, 10, false, false };
    } else if (st.in_think) {
        st.active_mod = { REGIME_THINK_DRAFT, 1.00f, 0.72f, 0.85f, 15, false, false };
    } else if (has_open_structure && st.recent_op_density >= 0.15f) {
        st.active_mod = { REGIME_CODE_LOGIC, 0.30f, 0.90f, 1.10f, 6, false, false };
    } else {
        st.active_mod = { REGIME_CODE_BOILERPLATE, 1.00f, 0.85f, 0.90f, 15, false, false };
    }

    if (!st.in_think && st.debias_pulse_rem > 0) {
        st.active_mod.bias_scale    = 0.0f;
        st.active_mod.tau_mass_base = std::max(st.active_mod.tau_mass_base, 0.92f);
    }
}

inline void update_slot_regime(SlotRegimeState & st, const VocabRiskTable & vrt, llama_token tok) {
    const uint16_t f = (tok >= 0 && (size_t) tok < vrt.flags.size()) ? vrt.flags[tok] : (uint16_t) VF_NONE;

    if (f & VF_THINK_OPEN)       st.in_think = true;
    else if (f & VF_THINK_CLOSE) st.in_think = false;
    if (f & VF_CODE_FENCE)       st.fence_open = !st.fence_open;

    if (tok >= 0 && (size_t) tok < vrt.pieces.size()) {
        const std::string & p = vrt.pieces[tok];
        for (size_t i = 0; i < p.size(); ++i) {
            const char c = p[i];
            if (c == '"' && !st.in_squote) {
                st.after_closing_quote = st.in_dquote && st.in_xml_tag;
                st.in_dquote = !st.in_dquote;
                st.after_attr_eq = false;
            } else if (c == '\'' && !st.in_dquote) {
                st.after_closing_quote = st.in_squote && st.in_xml_tag;
                st.in_squote = !st.in_squote;
                st.after_attr_eq = false;
            } else if (!st.in_dquote && !st.in_squote) {
                if (c == '<') {
                    st.in_xml_tag = true;
                    if (i + 1 < p.size() && p[i + 1] == '/') {
                        st.xml_tag_depth = std::max(0, st.xml_tag_depth - 1);
                    } else if (i + 1 < p.size() && p[i + 1] != '!' && p[i + 1] != '?') {
                        ++st.xml_tag_depth;
                    }
                } else if (c == '>' && st.in_xml_tag) {
                    if (i > 0 && p[i - 1] == '/') {
                        st.xml_tag_depth = std::max(0, st.xml_tag_depth - 1);
                    }
                    st.in_xml_tag = false;
                    st.after_attr_eq = false;
                    st.after_closing_quote = false;
                } else if (c == '=' && st.in_xml_tag) {
                    st.after_attr_eq = true;
                    st.after_closing_quote = false;
                } else if (c != ' ' && c != '\n' && c != '\t') {
                    st.after_attr_eq = false;
                    st.after_closing_quote = false;
                }
                switch (c) {
                    case '{': ++st.brace_depth; break;
                    case '}': st.brace_depth = std::max(0, st.brace_depth - 1); break;
                    case '(': ++st.paren_depth; break;
                    case ')': st.paren_depth = std::max(0, st.paren_depth - 1); break;
                    case '[': ++st.bracket_depth; break;
                    case ']': st.bracket_depth = std::max(0, st.bracket_depth - 1); break;
                    default: break;
                }
            }
        }
    }

    if (f & VF_SUBUNIT_CLOSE) st.debias_pulse_rem = 4;
    else if (st.debias_pulse_rem > 0) --st.debias_pulse_rem;

    const uint32_t is_op = (f & VF_OP_SIGN_NUM) ? 1u : 0u;
    st.op_window_bits = (st.op_window_bits << 1) | is_op;
    st.recent_op_density = static_cast<float>(__builtin_popcount(st.op_window_bits)) / 32.0f;

    refresh_regime_mod(st);
}

inline bool is_stem_or_leading_space_pair(const VocabRiskTable & vrt, llama_token v1, llama_token v2) {
    if (v1 == v2 || v1 < 0 || v2 < 0 || (size_t) v1 >= vrt.pieces.size() || (size_t) v2 >= vrt.pieces.size()) {
        return false;
    }
    auto strip_ws = [](std::string_view s) {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\n' || s.front() == '\t')) s.remove_prefix(1);
        return s;
    };
    std::string_view s1(vrt.pieces[v1]), s2(vrt.pieces[v2]);
    std::string_view t1 = strip_ws(s1), t2 = strip_ws(s2);
    if (t1.empty() || t2.empty()) return false;
    if (t1 == t2 && s1.size() != s2.size()) return true; // " stroke" vs "stroke"
    const size_t min_len = std::min(t1.size(), t2.size());
    return (min_len >= 3 && t1.substr(0, 3) == t2.substr(0, 3)); // " want" vs " wants"
}

inline bool is_malformed_xml_attr_transition(const SlotRegimeState & st, const VocabRiskTable & vrt, llama_token cand) {
    if (!st.in_xml_tag || st.in_dquote || st.in_squote || cand < 0 || (size_t) cand >= vrt.flags.size()) return false;
    const uint16_t f = vrt.flags[cand];
    if (st.after_attr_eq && !(f & (VF_QUOTE | VF_SAFE_WS))) return true; // cx=445 unquoted
    if (st.after_closing_quote && !(f & (VF_LEADING_SPACE | VF_SAFE_WS | VF_XML_TAG))) return true; // missing space before attr
    return false;
}

inline bool detect_compositional_artifact_prompt(std::string_view text) {
    auto has_ci = [&](const char * needle) {
        const size_t nlen = std::strlen(needle);
        if (nlen == 0 || text.size() < nlen) return false;
        for (size_t i = 0; i + nlen <= text.size(); ++i) {
            bool ok = true;
            for (size_t j = 0; j < nlen; ++j) {
                char a = text[i + j];
                char b = needle[j];
                if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
                if (a != b) { ok = false; break; }
            }
            if (ok) return true;
        }
        return false;
    };
    return has_ci("svg") || has_ci("self-contained html") || has_ci("html5 canvas") ||
           has_ci("layered") || has_ci("groups") || has_ci("output only the");
}
