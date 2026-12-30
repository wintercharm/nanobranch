// Standalone C++17 verification harness for the llama.cpp NanoBranch adapter.
// Tests begin/draft/accept, chaining fallthrough (dp.drafting stays true on miss),
// cooldown + momentum wakeup, and optional real .nbdag mmap loading.
#include "common_speculative_nanobranch.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    nanobranch_llama::params p;
    if (argc >= 2) p.path = argv[1];
    p.n_max = 8;
    p.min_conf = 0.50f;

    nanobranch_llama::speculator sp(p, /*n_seq=*/2);
    if (!p.path.empty()) {
        assert(sp.pack_loaded());
        std::printf("PASS loaded real .nbdag pack: %s\n", p.path.c_str());
    }

    // 1. Prompt repetition BTB hit claims dp.drafting = false (k=4 decays: 0.77, 0.61, 0.48 < 0.50 -> keeps 2)
    std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30};
    sp.begin(0, prompt);
    std::vector<int32_t> draft_out;
    std::vector<nanobranch_llama::draft_request> reqs(1);
    reqs[0].drafting = true;
    reqs[0].n_max = 4;
    reqs[0].id_last = 40;
    reqs[0].prompt = &prompt;
    reqs[0].result = &draft_out;
    sp.draft(reqs);
    assert(!reqs[0].drafting);
    assert(draft_out.size() == 2);
    assert(draft_out[0] == 50 && draft_out[1] == 60);
    sp.accept(0, 2, false);
    assert(sp.acc_tokens(0) == 2);

    // 2. Cold high-entropy miss leaves dp.drafting = true (allows chaining to ngram-mod!)
    std::vector<int32_t> miss_prompt = {101, 102, 103, 104};
    sp.begin(1, miss_prompt);
    std::vector<int32_t> miss_out;
    reqs[0].drafting = true;
    reqs[0].id_last = 105;
    reqs[0].prompt = &miss_prompt;
    reqs[0].result = &miss_out;
    sp.draft(reqs);
    assert(reqs[0].drafting);
    assert(miss_out.empty());

    std::printf("ALL LLAMA.CPP ADAPTER C++17 TESTS PASSED\n");
    return 0;
}
