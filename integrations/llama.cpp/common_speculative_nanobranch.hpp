// NanoBranch speculative decoding implementation for ggml-org/llama.cpp.
// Copyright 2026 Fouzan Alam (wintercharm) — Apache License 2.0.
//
// Self-contained header so both llama.cpp's common/speculative.cpp and standalone
// unit tests (`test_llama_adapter.cpp`) can compile against the exact same class.
#pragma once

#include "nanobranch.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace nanobranch_llama {

struct params {
    std::string path;
    int32_t max_context = 262144;
    int32_t n_max       = 8;
    int32_t n_min       = 1;
    float   min_conf    = 0.60f;
    float   wake_conf   = 0.68f;
    int32_t max_cooldown = 8;
    int32_t forced_expert = -1;
    bool    verify_vocab = true;
};

struct draft_request {
    bool                 drafting = false;
    int32_t              n_max    = -1;
    int32_t              id_last  = -1;
    const std::vector<int32_t> * prompt = nullptr;
    std::vector<int32_t> * result = nullptr;
};

class speculator {
public:
    explicit speculator(const params & p, uint32_t n_seq)
        : params_(p), sinfos_(n_seq) {
        if (!params_.path.empty()) {
            bpdag_ = nb_bpdag_open_mmap(params_.path.c_str());
        }
        ctxs_.resize(n_seq, nullptr);
        for (uint32_t s = 0; s < n_seq; ++s) {
            ctxs_[s] = nb_ctx_create(params_.max_context);
            if (ctxs_[s] && bpdag_) {
                nb_ctx_set_bpdag(ctxs_[s], bpdag_, params_.forced_expert);
            }
        }
    }

    ~speculator() {
        for (nb_ctx_t * c : ctxs_) {
            nb_ctx_destroy(c);
        }
        nb_bpdag_destroy(bpdag_);
    }

    speculator(const speculator &) = delete;
    speculator & operator=(const speculator &) = delete;

    bool pack_loaded() const { return bpdag_ != nullptr; }

    bool verify_vocab(nb_vocab_lookup_fn fn, void * user_data) const {
        if (!bpdag_ || !params_.verify_vocab) return true;
        return nb_bpdag_verify_vocab(bpdag_, fn, user_data) == 1;
    }

    void begin(uint32_t seq_id, const std::vector<int32_t> & prompt) {
        if (seq_id >= ctxs_.size() || !ctxs_[seq_id]) return;
        auto & si = sinfos_[seq_id];
        si.i_last = 0;
        si.cooldown = 0;
        si.miss_streak = 0;
        si.last_draft.clear();
        nb_ctx_reset_lane(ctxs_[seq_id], /*keep_tage=*/1);
        if (!prompt.empty()) {
            nb_ctx_ingest_prompt(ctxs_[seq_id], prompt.data(), (int32_t)prompt.size(), /*warm_tage=*/1);
            si.i_last = prompt.size();
        }
    }

    void draft(std::vector<draft_request> & dparams) {
        for (size_t s = 0; s < dparams.size() && s < ctxs_.size(); ++s) {
            auto & dp = dparams[s];
            if (!dp.drafting || !dp.prompt || !dp.result || !ctxs_[s]) continue;
            auto & si = sinfos_[s];

            // Sync newly committed tokens from prompt buffer (handles partial accept bonus token)
            const auto & prompt = *dp.prompt;
            if (si.i_last < prompt.size()) {
                nb_ctx_append_tokens(
                    ctxs_[s],
                    prompt.data() + si.i_last,
                    (int32_t)(prompt.size() - si.i_last),
                    /*update_tage=*/1
                );
                si.i_last = prompt.size();
            }

            if (si.cooldown > 0) {
                if (nb_ctx_has_momentum(ctxs_[s], params_.wake_conf)) {
                    si.cooldown = 0;
                } else {
                    si.cooldown--;
                    continue; // Leaves dp.drafting = true so ngram-mod can fire if chained!
                }
            }

            int32_t rec_w = nb_ctx_recommended_max_w(ctxs_[s], (int)dparams.size(), params_.n_max);
            int32_t cap = std::min(params_.n_max, rec_w);
            if (dp.n_max > 0) cap = std::min(cap, dp.n_max);
            cap = std::min(cap, NB_MAX_DRAFT);
            if (cap < params_.n_min) continue;

            int32_t toks[NB_MAX_DRAFT];
            float   confs[NB_MAX_DRAFT];
            int32_t tiers[NB_MAX_DRAFT];
            int n = nb_ctx_predict(ctxs_[s], dp.id_last, cap, toks, confs, tiers);
            if (n <= 0 || confs[0] < params_.min_conf) continue;

            int keep = 0;
            while (keep < n && confs[keep] >= params_.min_conf) {
                keep++;
            }
            if (keep < params_.n_min) continue;

            dp.result->assign(toks, toks + keep);
            si.last_draft = *dp.result;
            si.n_gen_drafts++;
            si.n_gen_tokens += (size_t)keep;
            dp.drafting = false; // Claimed! Prevents downstream chained speculator from overwriting.
        }
    }

    void accept(uint32_t seq_id, uint16_t n_accepted, bool is_other) {
        if (seq_id >= ctxs_.size() || !ctxs_[seq_id]) return;
        auto & si = sinfos_[seq_id];
        if (is_other) return;
        if (n_accepted > 0 && !si.last_draft.empty()) {
            int32_t k = std::min<int32_t>(n_accepted, (int32_t)si.last_draft.size());
            nb_ctx_append_tokens(ctxs_[seq_id], si.last_draft.data(), k, /*update_tage=*/1);
            si.n_acc_tokens += (size_t)k;
            si.miss_streak = 0;
            si.cooldown = 0;
        } else if (!si.last_draft.empty()) {
            si.miss_streak++;
            int cd = std::min(params_.max_cooldown, 1 << std::min(si.miss_streak, 4));
            si.cooldown = cd;
        }
        si.last_draft.clear();
    }

    size_t gen_tokens(uint32_t seq_id) const { return seq_id < sinfos_.size() ? sinfos_[seq_id].n_gen_tokens : 0; }
    size_t acc_tokens(uint32_t seq_id) const { return seq_id < sinfos_.size() ? sinfos_[seq_id].n_acc_tokens : 0; }

private:
    struct seq_info {
        size_t i_last = 0;
        int    cooldown = 0;
        int    miss_streak = 0;
        size_t n_gen_drafts = 0;
        size_t n_gen_tokens = 0;
        size_t n_acc_tokens = 0;
        std::vector<int32_t> last_draft;
    };

    params                  params_;
    nb_bpdag_t *            bpdag_ = nullptr;
    std::vector<nb_ctx_t *> ctxs_;
    std::vector<seq_info>   sinfos_;
};

} // namespace nanobranch_llama
