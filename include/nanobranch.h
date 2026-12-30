/*
 * NanoBranch — Zero-DRAM Token-Primitive Branch Predictor (libnanobranch)
 * Copyright 2026 Fouzan Alam (wintercharm)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 */

#ifndef NANOBRANCH_H
#define NANOBRANCH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants & Binary Format Identifiers (BPD1 v1 / NBD1 v2)
 * ============================================================================ */

#define NB_THEMED_E        12
#define NB_NUM_EXPERTS     14   /* 0..11 themed, 12=SHARED_STRUCT, 13=SHARED_LANG */
#define NB_NUM_CATS        32
#define NB_NUM_PIPES       16
#define NB_WAYS            4
#define NB_MAX_DRAFT       16
#define NB_NUM_SENTINELS   16

#define NB_MAGIC_BPD1      0x42504431u  /* "BPD1" (legacy v1, no sentinels) */
#define NB_MAGIC_NBD1      0x4E424431u  /* "NBD1" (v2, 256B sentinel table) */
#define NB_VERSION_BPD1    1u
#define NB_VERSION_NBD1    2u

#define NB_KEY_MASK        0x0FFFFFFFFFFFFFFFULL
#define NB_OP_BASE         0xFF0000u
#define NB_OP_INDENT       0xFF0001u
#define NB_OP_CLOSE        0xFF0002u
#define NB_OP_IDENT        0xFF0003u

/* Structural flags (nb_tok_meta_t.struct_flags) */
#define NB_F_NEWLINE       0x01u
#define NB_F_INDENT        0x02u
#define NB_F_OPEN          0x04u
#define NB_F_CLOSE         0x08u
#define NB_F_IDENT         0x10u
#define NB_F_FENCE         0x20u
#define NB_F_MDPIPE        0x40u
#define NB_F_LATEX         0x80u

/* Portal types (top 4 bits of nb_portal_slot_t.key_tag) */
#define NB_PT_LEX3         1u
#define NB_PT_HYB_MID      2u
#define NB_PT_HYB_LEFT     3u
#define NB_PT_HYB_RGHT     4u
#define NB_PT_LEX2         5u
#define NB_PT_CAT3         6u

/* ============================================================================
 * Binary Container Structs (Little-Endian, 64-byte section alignment)
 * ============================================================================ */

typedef struct {
    uint32_t magic;            /* NB_MAGIC_BPD1 or NB_MAGIC_NBD1 */
    uint32_t version;          /* 1 (BPD1) or 2 (NBD1) */
    int32_t  vocab_size;
    int32_t  think_open_id;
    int32_t  think_close_id;
    uint32_t portal_set_bits;  /* num_sets = 1u << portal_set_bits (6..18) */
    uint32_t num_nodes;
    uint32_t num_edges;
    uint32_t num_junc_pipes;
    uint32_t flags;
    uint32_t reserved[6];
} nb_hdr_t;                    /* 64 bytes */

typedef struct {
    uint8_t  pipe_lut[NB_NUM_EXPERTS][NB_NUM_CATS]; /* 448 B */
    uint8_t  expert_max_w_1l[16];                   /*  16 B */
    uint8_t  expert_max_w_ml[16];                   /*  16 B */
    uint8_t  expert_min_conf_q8[16];                /*  16 B */
    int32_t  delim_close_toks[8];                   /*  32 B */
    int32_t  fence_lang_toks[16];                   /*  64 B */
    uint8_t  fence_lang_expert[16];                 /*  16 B */
    uint8_t  pad[32];                               /*  32 B */
} nb_tables_meta_t;            /* 640 bytes */

typedef struct {
    int32_t  token_id;         /* -1 if unused slot */
    uint32_t byte_len;         /* length of canonical UTF-8 / raw bytes */
    uint64_t utf8_fnv64;       /* FNV-1a 64-bit hash of token raw bytes */
} nb_vocab_sentinel_t;         /* 16 bytes (16 entries = 256 bytes) */

typedef struct {
    uint8_t  cat_id;                 /* 0..31 deterministic category */
    uint8_t  struct_flags;           /* NB_F_* */
    int8_t   expert_lo[NB_THEMED_E]; /* Q4.4 log-odds for 12 themed experts */
    uint8_t  delim_pair;             /* 1..7 delimiter pair id (0 = none) */
    uint8_t  _pad;
} nb_tok_meta_t;               /* 16 bytes */

typedef struct {
    uint64_t key_tag;          /* bits 0..59: 60-bit key; bits 60..63: portal_type */
    uint32_t dag_node;         /* target shared node in Macro-DAG */
    uint16_t expert_mask;      /* 14-bit bitmask of validating experts */
    uint8_t  base_conf_q8;     /* calibrated step-1 confidence (0..255) */
    uint8_t  pipe_override;    /* 0 = pipe_lut[e][cat]; 1..15 = explicit pipe */
} nb_portal_slot_t;            /* 16 bytes (4 ways = 64B cache line) */

typedef struct {
    uint32_t edge_start;
    uint16_t out_deg;
    uint16_t pipe_idx;         /* 0xFFFF = default order; else row in pipe_table */
} nb_node_t;                   /* 8 bytes */

typedef struct {
    uint32_t tok_or_op;        /* bits 0..23: token_id or NB_OP_*; bits 24..31: conf_q8 */
    uint32_t dst_node;         /* next shared node (0xFFFFFFFFu = stop) */
} nb_edge_t;                   /* 8 bytes */

typedef struct {
    uint8_t  edge_rank0;       /* top-1 outgoing edge index (0xFF = none) */
    uint8_t  conf0_q8;         /* conditional survival prob top-1 */
    uint8_t  edge_rank1;       /* top-2 outgoing edge index (0xFF = none; 2-branch tree) */
    uint8_t  conf1_q8;         /* conditional survival prob top-2 */
} nb_pipe_entry_t;             /* 4 bytes */

typedef struct {
    int32_t  token_id;
    int32_t  parent_idx;       /* -1 = child of confirmed t0; else index in out_nodes */
    float    conf;             /* cumulative survival probability from t0 */
    uint8_t  tier;             /* 0 = BTB/BP-DAG, 1 = TAGE */
    uint8_t  _pad[3];
} nb_tree_node_t;              /* 16 bytes */

typedef struct {
    uint64_t bpdag_lookups;
    uint64_t bpdag_hits;
    uint64_t bpdag_ptype_hits[7];
    uint64_t bpdag_expert_hits[NB_NUM_EXPERTS];
} nb_stats_t;

typedef struct {
    int32_t  in_think;
    int32_t  expert_primary;
    int32_t  expert_secondary;
    int32_t  fence_expert;
    int32_t  active_mask;
    int32_t  pipe_id;
    float    probs[NB_THEMED_E];
} nb_router_state_t;

/* Opaque handles */
typedef struct nb_dawg nb_dawg_t;
typedef struct nb_bpdag nb_bpdag_t;
typedef struct nb_ctx nb_ctx_t;

/* Host vocabulary lookup callback for nb_bpdag_verify_vocab().
 * Return >= 0 on success setting *out_bytes and *out_len; return < 0 if token_id is missing. */
typedef int (*nb_vocab_lookup_fn)(
    int32_t token_id,
    const char **out_bytes,
    size_t *out_len,
    void *user_data
);

/* ============================================================================
 * Hashing Utility
 * ============================================================================ */

uint64_t nb_fnv1a_64(const void *data, size_t len);

/* ============================================================================
 * Plane 1: Full-Vocab Minimized Canonical BPE DAWG
 * ============================================================================ */

nb_dawg_t *nb_dawg_create(
    uint32_t num_nodes,
    uint32_t num_edges,
    uint32_t num_terminals,
    uint32_t num_specials,
    uint32_t num_junc_pipes,
    uint32_t num_pipes,
    const uint32_t *edge_start,
    const uint8_t  *is_terminal,
    const uint16_t *node_junc_id,
    const uint8_t  *edge_sym,
    const uint32_t *edge_dst,
    const uint32_t *edge_rank_delta,
    const int32_t  *rank_to_tid,
    const int32_t  *special_ids,
    const uint8_t  *junc_top_sym,
    const int8_t   *junc_boost_q5
);

void nb_dawg_destroy(nb_dawg_t *d);

int32_t nb_dawg_lookup_prims(const nb_dawg_t *d, const uint8_t *prims, int len);

int nb_dawg_decode_logits(
    const nb_dawg_t *d,
    const float *logits,
    int n_steps,
    int n_prims,
    int pipe_id,
    int32_t *out_tokens,
    float *out_confs,
    int max_tokens
);

/* ============================================================================
 * Plane 2: Workflow-Adaptive Category-Piped BP-DAG (NBD1 / BPD1)
 * ============================================================================ */

void nb_bpdag_hash_batch(
    const uint64_t *key_tags,
    int32_t n,
    uint32_t set_mask,
    uint32_t *out_sets
);

nb_bpdag_t *nb_bpdag_open_mmap(const char *path);
nb_bpdag_t *nb_bpdag_create_mem(const void *buf, size_t size);
void nb_bpdag_destroy(nb_bpdag_t *bd);

/* Fills out_info6: [vocab_size, portal_set_bits, num_nodes, num_edges, num_junc_pipes, think_open_id] */
void nb_bpdag_info(const nb_bpdag_t *bd, int32_t *out_info6);

/* Returns 1 if all non-empty NBD1 sentinels match (or if BPD1 v1 has no sentinels), 0 on mismatch. */
int nb_bpdag_verify_vocab(
    const nb_bpdag_t *bd,
    nb_vocab_lookup_fn lookup_fn,
    void *user_data
);

/* ============================================================================
 * Per-Lane Predictor Context (Tier-0a 2-Way BTB + Tier-0b BP-DAG + Tier-1 TAGE)
 * ============================================================================ */

nb_ctx_t *nb_ctx_create(int32_t max_context);
void nb_ctx_destroy(nb_ctx_t *ctx);
void nb_ctx_reset_lane(nb_ctx_t *ctx, int keep_tage);
void nb_ctx_set_bpdag(nb_ctx_t *ctx, const nb_bpdag_t *bd, int32_t forced_expert);

void nb_ctx_get_router(const nb_ctx_t *ctx, nb_router_state_t *out_state);
void nb_ctx_get_stats(const nb_ctx_t *ctx, nb_stats_t *out_stats);
int nb_ctx_recommended_max_w(const nb_ctx_t *ctx, int n_lanes, int fallback_max_w);

void nb_ctx_ingest_prompt(nb_ctx_t *ctx, const int32_t *tokens, int32_t n_tokens, int warm_tage);
void nb_ctx_append_tokens(nb_ctx_t *ctx, const int32_t *tokens, int32_t n_tokens, int update_tage);
int nb_ctx_has_momentum(const nb_ctx_t *ctx, float min_conf);

/* Linear chain prediction: returns 0..max_w drafted tokens following history (+ optional extra_tok >= 0). */
int nb_ctx_predict(
    nb_ctx_t *ctx,
    int32_t extra_tok,
    int max_w,
    int32_t *out_tokens,
    float *out_confs,
    int32_t *out_tiers
);

/* 2-branch tree prediction using BP-DAG piped junctions (edge_rank0 + edge_rank1).
 * Returns 0..max_nodes nodes; parent_idx == -1 denotes a child of confirmed token t0. */
int nb_ctx_predict_tree(
    nb_ctx_t *ctx,
    int32_t extra_tok,
    int max_nodes,
    float min_conf,
    nb_tree_node_t *out_nodes
);

#ifdef __cplusplus
}
#endif

#endif /* NANOBRANCH_H */
