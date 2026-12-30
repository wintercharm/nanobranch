// Reference implementation bridging common_speculative_impl in ggml-org/llama.cpp
// to NanoBranch (libnanobranch). Compile with -DLLAMA_NANOBRANCH=ON.
// Copyright 2026 Fouzan Alam (wintercharm) — Apache License 2.0.

#include "common_speculative_nanobranch.hpp"

#ifdef LLAMA_NANOBRANCH
#include "speculative.h"
#include "llama.h"

static int llama_nb_vocab_lookup(int32_t token_id, const char ** out_bytes, size_t * out_len, void * user_data) {
    const llama_vocab * vocab = static_cast<const llama_vocab *>(user_data);
    if (!vocab) return -1;
    const char * txt = llama_vocab_get_text(vocab, token_id);
    if (!txt) return -1;
    *out_bytes = txt;
    *out_len = std::strlen(txt);
    return 0;
}

struct common_speculative_impl_nanobranch : public common_speculative_impl {
    nanobranch_llama::speculator impl;

    common_speculative_impl_nanobranch(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NANOBRANCH, n_seq, params.nanobranch.n_max)
        , impl(nanobranch_llama::params{
              params.nanobranch.path,
              262144,
              params.nanobranch.n_max,
              params.nanobranch.n_min,
              params.nanobranch.min_conf,
              0.68f,
              8,
              -1,
              params.nanobranch.verify_vocab,
          }, n_seq) {}

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0) impl.begin((uint32_t)seq_id, prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        std::vector<nanobranch_llama::draft_request> reqs(dparams.size());
        for (size_t i = 0; i < dparams.size(); ++i) {
            reqs[i].drafting = dparams[i].drafting;
            reqs[i].n_max    = dparams[i].n_max;
            reqs[i].id_last  = dparams[i].id_last;
            reqs[i].prompt   = dparams[i].prompt;
            reqs[i].result   = dparams[i].result;
        }
        impl.draft(reqs);
        for (size_t i = 0; i < dparams.size(); ++i) {
            dparams[i].drafting = reqs[i].drafting;
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id >= 0) impl.accept((uint32_t)seq_id, n_accepted, is_other);
    }
};
#endif // LLAMA_NANOBRANCH
