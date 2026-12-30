/*
 * NanoBranch C99 core unit tests (no Python, no GPU).
 */
#include "nanobranch.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NB_CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

static uint64_t make_key(uint32_t pt, uint32_t a, uint32_t b, uint32_t c) {
    return ((uint64_t)(pt & 0xFu) << 60)
         | (((uint64_t)(a & 0xFFFFFu)) << 40)
         | (((uint64_t)(b & 0xFFFFFu)) << 20)
         | ((uint64_t)(c & 0xFFFFFu));
}

static uint32_t hash_key(uint64_t key_tag, uint32_t mask) {
    uint32_t out = 0;
    nb_bpdag_hash_batch(&key_tag, 1, mask, &out);
    return out;
}

static size_t align64(size_t n) { return (n + 63u) & ~(size_t)63u; }

static const char *mock_vocab_strs[] = {
    " ", "for", "i", "in", "range", "(", ")", "\n", "    ", "x", "return", "None"
};

static int mock_lookup(int32_t tid, const char **out_bytes, size_t *out_len, void *user_data) {
    (void)user_data;
    if (tid < 0 || tid >= 12) return -1;
    *out_bytes = mock_vocab_strs[tid];
    *out_len = strlen(mock_vocab_strs[tid]);
    return 0;
}

static int mock_lookup_bad(int32_t tid, const char **out_bytes, size_t *out_len, void *user_data) {
    (void)user_data;
    if (tid == 1) {
        *out_bytes = "WRONG";
        *out_len = 5;
        return 0;
    }
    return mock_lookup(tid, out_bytes, out_len, NULL);
}

static void test_dawg(void) {
    /* Minimal DAWG encoding two tokens: "a" (id=10) and "ab" (id=20), plus special id=99 */
    uint32_t edge_start[4] = {0, 1, 2, 2};
    uint8_t is_term[3] = {0, 1, 1};
    uint8_t edge_sym[2] = {'a', 'b'};
    uint32_t edge_dst[2] = {1, 2};
    uint32_t edge_rd[2] = {0, 1};
    int32_t rank_to_tid[2] = {10, 20};
    int32_t special_ids[1] = {99};

    nb_dawg_t *d = nb_dawg_create(
        3, 2, 2, 1, 0, 0,
        edge_start, is_term, NULL, edge_sym, edge_dst, edge_rd, rank_to_tid, special_ids, NULL, NULL
    );
    NB_CHECK(d != NULL);

    uint8_t p1[1] = {'a'};
    uint8_t p2[2] = {'a', 'b'};
    uint8_t p3[2] = {'a', 'c'};
    NB_CHECK(nb_dawg_lookup_prims(d, p1, 1) == 10);
    NB_CHECK(nb_dawg_lookup_prims(d, p2, 2) == 20);
    NB_CHECK(nb_dawg_lookup_prims(d, p3, 2) == -1);

    float logits[3 * 257];
    memset(logits, 0, sizeof(logits));
    logits[0 * 257 + 'a'] = 8.0f;
    logits[1 * 257 + 'b'] = 8.0f;
    logits[2 * 257 + 256] = 8.0f; /* special 99 */
    int32_t toks[4] = {0};
    float confs[4] = {0};
    int n = nb_dawg_decode_logits(d, logits, 3, 257, 0, toks, confs, 4);
    NB_CHECK(n == 2);
    NB_CHECK(toks[0] == 20 && toks[1] == 99);
    NB_CHECK(confs[0] > 0.5f && confs[1] > 0.5f);
    nb_dawg_destroy(d);
    printf("PASS test_dawg\n");
}

static uint8_t *build_synthetic_nbd1(size_t *out_size, int corrupt_sentinel) {
    const int32_t V = 16;
    const uint32_t set_bits = 6;
    const uint32_t num_sets = 1u << set_bits;
    const uint32_t num_nodes = 3;
    const uint32_t num_edges = 4;
    const uint32_t num_junc = 1;

    size_t off_meta = sizeof(nb_hdr_t);
    size_t off_sent = off_meta + sizeof(nb_tables_meta_t);
    size_t off_tok = off_sent + NB_NUM_SENTINELS * sizeof(nb_vocab_sentinel_t);
    size_t off_port = align64(off_tok + (size_t)V * sizeof(nb_tok_meta_t));
    size_t off_nodes = align64(off_port + (size_t)num_sets * NB_WAYS * sizeof(nb_portal_slot_t));
    size_t off_edges = align64(off_nodes + (size_t)num_nodes * sizeof(nb_node_t));
    size_t off_pipes = align64(off_edges + (size_t)num_edges * sizeof(nb_edge_t));
    size_t total = off_pipes + (size_t)num_junc * NB_NUM_PIPES * sizeof(nb_pipe_entry_t);

    uint8_t *buf = (uint8_t *)calloc(1, total);
    NB_CHECK(buf != NULL);

    nb_hdr_t *hdr = (nb_hdr_t *)buf;
    hdr->magic = NB_MAGIC_NBD1;
    hdr->version = NB_VERSION_NBD1;
    hdr->vocab_size = V;
    hdr->think_open_id = -1;
    hdr->think_close_id = -1;
    hdr->portal_set_bits = set_bits;
    hdr->num_nodes = num_nodes;
    hdr->num_edges = num_edges;
    hdr->num_junc_pipes = num_junc;

    nb_tables_meta_t *meta = (nb_tables_meta_t *)(buf + off_meta);
    meta->delim_close_toks[1] = 6; /* ')' */
    meta->expert_max_w_1l[0] = 8;
    meta->expert_max_w_ml[0] = 4;

    nb_vocab_sentinel_t *sents = (nb_vocab_sentinel_t *)(buf + off_sent);
    for (int i = 0; i < NB_NUM_SENTINELS; i++) {
        if (i < 12) {
            sents[i].token_id = i;
            sents[i].byte_len = (uint32_t)strlen(mock_vocab_strs[i]);
            sents[i].utf8_fnv64 = nb_fnv1a_64(mock_vocab_strs[i], sents[i].byte_len);
            if (corrupt_sentinel && i == 3) sents[i].utf8_fnv64 ^= 1ULL;
        } else {
            sents[i].token_id = -1;
        }
    }

    nb_tok_meta_t *tm = (nb_tok_meta_t *)(buf + off_tok);
    tm[1].cat_id = 12; /* for */
    tm[2].cat_id = 15; /* IDENT_SNAKE */
    tm[2].struct_flags = NB_F_IDENT;
    tm[3].cat_id = 12; /* in */
    tm[5].struct_flags = NB_F_OPEN;
    tm[5].delim_pair = 1;
    tm[6].struct_flags = NB_F_CLOSE;
    tm[6].delim_pair = 1;
    tm[7].struct_flags = NB_F_NEWLINE;
    tm[8].struct_flags = NB_F_INDENT;
    tm[9].cat_id = 15; /* x (IDENT_SNAKE) */
    tm[9].struct_flags = NB_F_IDENT;
    for (int i = 0; i < V; i++) tm[i].expert_lo[0] = 16; /* CODE_PY */

    /* Hybrid portal: P_HYB_MID(for=1, cat=IDENT_SNAKE(15), in=3) -> node 0 */
    nb_portal_slot_t *portals = (nb_portal_slot_t *)(buf + off_port);
    uint64_t kt = make_key(NB_PT_HYB_MID, 1, 15, 3);
    uint32_t sidx = hash_key(kt, num_sets - 1u);
    portals[sidx * NB_WAYS].key_tag = kt;
    portals[sidx * NB_WAYS].dag_node = 0;
    portals[sidx * NB_WAYS].expert_mask = (1u << 0) | (1u << 12);
    portals[sidx * NB_WAYS].base_conf_q8 = 230; /* ~0.90 */

    /* Node 0 (piped junction): edge0="range"(4)->node 1, edge1="None"(11)->stop */
    nb_node_t *nodes = (nb_node_t *)(buf + off_nodes);
    nodes[0].edge_start = 0; nodes[0].out_deg = 2; nodes[0].pipe_idx = 0;
    nodes[1].edge_start = 2; nodes[1].out_deg = 1; nodes[1].pipe_idx = 0xFFFFu;
    nodes[2].edge_start = 3; nodes[2].out_deg = 1; nodes[2].pipe_idx = 0xFFFFu;

    nb_edge_t *edges = (nb_edge_t *)(buf + off_edges);
    edges[0].tok_or_op = (220u << 24) | 4u;            edges[0].dst_node = 1;
    edges[1].tok_or_op = (180u << 24) | 11u;           edges[1].dst_node = 0xFFFFFFFFu;
    edges[2].tok_or_op = (230u << 24) | NB_OP_INDENT;  edges[2].dst_node = 2;
    edges[3].tok_or_op = (225u << 24) | NB_OP_CLOSE;   edges[3].dst_node = 0xFFFFFFFFu;

    nb_pipe_entry_t *pipes = (nb_pipe_entry_t *)(buf + off_pipes);
    for (int p = 0; p < NB_NUM_PIPES; p++) {
        pipes[p].edge_rank0 = 0;
        pipes[p].conf0_q8 = 230;
        pipes[p].edge_rank1 = 1;
        pipes[p].conf1_q8 = 180;
    }

    *out_size = total;
    return buf;
}

static void test_nbd1_mmap_sentinels_hybrid_and_tree(void) {
    size_t sz = 0;
    uint8_t *buf = build_synthetic_nbd1(&sz, 0);
    const char *tmp_path = "/tmp/test_nanobranch_synth.nbdag";
    FILE *fp = fopen(tmp_path, "wb");
    NB_CHECK(fp != NULL);
    NB_CHECK(fwrite(buf, 1, sz, fp) == sz);
    fclose(fp);
    free(buf);

    nb_bpdag_t *bd = nb_bpdag_open_mmap(tmp_path);
    NB_CHECK(bd != NULL);
    int32_t info[6] = {0};
    nb_bpdag_info(bd, info);
    NB_CHECK(info[0] == 16 && info[2] == 3 && info[3] == 4 && info[4] == 1);

    /* Sentinel check passes on matching vocab, fails on mismatched vocab */
    NB_CHECK(nb_bpdag_verify_vocab(bd, mock_lookup, NULL) == 1);
    NB_CHECK(nb_bpdag_verify_vocab(bd, mock_lookup_bad, NULL) == 0);

    nb_ctx_t *ctx = nb_ctx_create(4096);
    NB_CHECK(ctx != NULL);
    nb_ctx_set_bpdag(ctx, bd, -1);

    /* Seed history with open '(', newline, indent (8), then unseen var `x` (9): "for x in" */
    int32_t prompt[] = {5, 7, 8, 1, 9};
    nb_ctx_ingest_prompt(ctx, prompt, 5, 1);

    /* Extra token `in` (3) triggers P_HYB_MID -> [range(4), OP_INDENT->8, OP_CLOSE->6] */
    int32_t out_t[8] = {0};
    float out_c[8] = {0};
    int32_t out_tier[8] = {0};
    int n = nb_ctx_predict(ctx, 3, 6, out_t, out_c, out_tier);
    NB_CHECK(n == 3);
    NB_CHECK(out_t[0] == 4 && out_t[1] == 8 && out_t[2] == 6);
    NB_CHECK(out_tier[0] == 0);

    nb_stats_t st;
    nb_ctx_get_stats(ctx, &st);
    NB_CHECK(st.bpdag_hits == 1);
    NB_CHECK(st.bpdag_ptype_hits[NB_PT_HYB_MID] == 1);

    /* Momentum wakeup sees BP-DAG hit after committing `in` (3) */
    int32_t tok_in = 3;
    nb_ctx_append_tokens(ctx, &tok_in, 1, 1);
    NB_CHECK(nb_ctx_has_momentum(ctx, 0.70f) == 1);

    /* 2-branch tree prediction emits primary chain + secondary branch `None` (11) with parent_idx=-1 */
    nb_tree_node_t tnodes[16];
    int nt = nb_ctx_predict_tree(ctx, -1, 16, 0.50f, tnodes);
    NB_CHECK(nt == 4);
    NB_CHECK(tnodes[0].token_id == 4 && tnodes[0].parent_idx == -1);
    NB_CHECK(tnodes[1].token_id == 8 && tnodes[1].parent_idx == 0);
    NB_CHECK(tnodes[2].token_id == 6 && tnodes[2].parent_idx == 1);
    NB_CHECK(tnodes[3].token_id == 11 && tnodes[3].parent_idx == -1);

    /* Verify corrupted sentinel file fails verify_vocab */
    size_t sz_bad = 0;
    uint8_t *bad_buf = build_synthetic_nbd1(&sz_bad, 1);
    nb_bpdag_t *bd_bad = nb_bpdag_create_mem(bad_buf, sz_bad);
    free(bad_buf);
    NB_CHECK(bd_bad != NULL);
    NB_CHECK(nb_bpdag_verify_vocab(bd_bad, mock_lookup, NULL) == 0);

    nb_bpdag_destroy(bd_bad);
    nb_ctx_destroy(ctx);
    nb_bpdag_destroy(bd);
    remove(tmp_path);
    printf("PASS test_nbd1_mmap_sentinels_hybrid_and_tree\n");
}

static void test_btb_and_tage(void) {
    nb_ctx_t *ctx = nb_ctx_create(4096);
    NB_CHECK(ctx != NULL);
    int32_t p[] = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40};
    nb_ctx_ingest_prompt(ctx, p, 12, 1);
    int32_t toks[8] = {0};
    float confs[8] = {0};
    int32_t tiers[8] = {0};
    int n = nb_ctx_predict(ctx, -1, 4, toks, confs, tiers);
    NB_CHECK(n >= 4);
    NB_CHECK(toks[0] == 50 && toks[1] == 60 && toks[2] == 70 && toks[3] == 80);
    NB_CHECK(tiers[0] == 0 && confs[0] > 0.70f);
    NB_CHECK(nb_ctx_has_momentum(ctx, 0.70f) == 1);
    nb_ctx_destroy(ctx);
    printf("PASS test_btb_and_tage\n");
}

int main(void) {
    test_dawg();
    test_nbd1_mmap_sentinels_hybrid_and_tree();
    test_btb_and_tage();
    printf("ALL NANOBRANCH C99 TESTS PASSED\n");
    return 0;
}
