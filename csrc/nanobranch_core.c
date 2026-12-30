/*
 * NanoBranch — Portable Zero-DRAM C99 Core (libnanobranch)
 * Copyright 2026 Fouzan Alam (wintercharm)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Components (resident in CPU L1/L2 SRAM; 0 GPU VRAM, 0 GPU DRAM BW):
 *   1. Plane 1: Full-Vocab Minimized Canonical BPE DAWG (O(1) path-rank bijection).
 *   2. Plane 2: 12+2-Expert Workflow-Adaptive Category-Piped BP-DAG (NBD1 v2 / BPD1 v1 mmap)
 *      with 16-entry vocab alignment sentinels, 32 token categories, 6 portal types,
 *      orthogonal 16-bit structural FSM, and dynamic RISC opcodes (OP_INDENT/CLOSE/IDENT).
 *   3. Tier-0a: 2-Way Set-Associative Rolling Context Suffix BTB (k in {16,10,6,4,3}).
 *   4. Tier-1: 8-Table Geometric-History TAGE (L in {1,2,3,5,8,13,21,25}, 4.00 MiB).
 */

#include "nanobranch.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__ARM_FEATURE_CRC32) || defined(__aarch64__)
#include <arm_acle.h>
#define NB_HAVE_ARM_CRC32 1
#elif defined(__SSE4_2__)
#include <nmmintrin.h>
#define NB_HAVE_SSE42_CRC32 1
#endif

/* C99-compatible compile-time size assertions */
#define NB_STATIC_ASSERT(cond, name) typedef char nb_sa_##name[(cond) ? 1 : -1]
NB_STATIC_ASSERT(sizeof(nb_hdr_t) == 64, hdr_64);
NB_STATIC_ASSERT(sizeof(nb_tables_meta_t) == 640, meta_640);
NB_STATIC_ASSERT(sizeof(nb_vocab_sentinel_t) == 16, sentinel_16);
NB_STATIC_ASSERT(sizeof(nb_tok_meta_t) == 16, tok_meta_16);
NB_STATIC_ASSERT(sizeof(nb_portal_slot_t) == 16, portal_16);
NB_STATIC_ASSERT(sizeof(nb_node_t) == 8, node_8);
NB_STATIC_ASSERT(sizeof(nb_edge_t) == 8, edge_8);
NB_STATIC_ASSERT(sizeof(nb_pipe_entry_t) == 4, pipe_4);
NB_STATIC_ASSERT(sizeof(nb_tree_node_t) == 16, tree_node_16);

/* ============================================================================
 * Hashing Helpers (Hardware CRC32C + FNV-1a 64-bit)
 * ============================================================================ */

static inline uint32_t nb_crc32c_u32(uint32_t crc, uint32_t v) {
#if defined(NB_HAVE_ARM_CRC32)
    return __crc32cw(crc, v);
#elif defined(NB_HAVE_SSE42_CRC32)
    return _mm_crc32_u32(crc, v);
#else
    uint32_t x = crc ^ v;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
#endif
}

static inline uint32_t nb_hash_seq(const int32_t *seq, int len, uint32_t seed) {
    uint32_t h = seed;
    for (int i = 0; i < len; i++) {
        h = nb_crc32c_u32(h, (uint32_t)seq[i]);
    }
    return h;
}

static inline uint32_t nb_bpdag_hash_key(uint64_t key_tag) {
    uint32_t lo = (uint32_t)(key_tag & 0xFFFFFFFFu);
    uint32_t hi = (uint32_t)(key_tag >> 32);
    uint32_t h = nb_crc32c_u32(0x9E3779B9u, lo);
    return nb_crc32c_u32(h, hi);
}

uint64_t nb_fnv1a_64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x00000100000001B3ULL;
    }
    return h;
}

/* ============================================================================
 * 1. Plane 1: Full-Vocab Minimized Canonical BPE DAWG
 * ============================================================================ */

struct nb_dawg {
    uint32_t num_nodes;
    uint32_t num_edges;
    uint32_t num_terminals;
    uint32_t num_specials;
    uint32_t num_junc_pipes;
    uint32_t num_pipes;
    uint32_t *edge_start;
    uint8_t  *is_terminal;
    uint16_t *node_junc_id;
    uint8_t  *edge_sym;
    uint32_t *edge_dst;
    uint32_t *edge_rank_delta;
    int32_t  *rank_to_tid;
    int32_t  *special_ids;
    uint8_t  *junc_top_sym;
    int8_t   *junc_boost_q5;
};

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
) {
    if (!edge_start) return NULL;
    nb_dawg_t *d = (nb_dawg_t *)calloc(1, sizeof(nb_dawg_t));
    if (!d) return NULL;
    d->num_nodes = num_nodes;
    d->num_edges = num_edges;
    d->num_terminals = num_terminals;
    d->num_specials = num_specials;
    d->num_junc_pipes = num_junc_pipes;
    d->num_pipes = num_pipes;

    d->edge_start = (uint32_t *)malloc((size_t)(num_nodes + 1) * sizeof(uint32_t));
    d->is_terminal = (uint8_t *)malloc((size_t)(num_nodes > 0 ? num_nodes : 1));
    d->node_junc_id = (uint16_t *)malloc((size_t)(num_nodes > 0 ? num_nodes : 1) * sizeof(uint16_t));
    d->edge_sym = (uint8_t *)malloc((size_t)(num_edges > 0 ? num_edges : 1));
    d->edge_dst = (uint32_t *)malloc((size_t)(num_edges > 0 ? num_edges : 1) * sizeof(uint32_t));
    d->edge_rank_delta = (uint32_t *)malloc((size_t)(num_edges > 0 ? num_edges : 1) * sizeof(uint32_t));
    d->rank_to_tid = (int32_t *)malloc((size_t)(num_terminals > 0 ? num_terminals : 1) * sizeof(int32_t));
    d->special_ids = (int32_t *)malloc((size_t)(num_specials > 0 ? num_specials : 1) * sizeof(int32_t));
    if (!d->edge_start || !d->is_terminal || !d->node_junc_id || !d->edge_sym ||
        !d->edge_dst || !d->edge_rank_delta || !d->rank_to_tid || !d->special_ids) {
        goto fail;
    }
    memcpy(d->edge_start, edge_start, (size_t)(num_nodes + 1) * sizeof(uint32_t));
    if (num_nodes > 0) {
        memcpy(d->is_terminal, is_terminal, (size_t)num_nodes);
        if (node_junc_id) memcpy(d->node_junc_id, node_junc_id, (size_t)num_nodes * sizeof(uint16_t));
        else memset(d->node_junc_id, 0xFF, (size_t)num_nodes * sizeof(uint16_t));
    }
    if (num_edges > 0) {
        memcpy(d->edge_sym, edge_sym, (size_t)num_edges);
        memcpy(d->edge_dst, edge_dst, (size_t)num_edges * sizeof(uint32_t));
        memcpy(d->edge_rank_delta, edge_rank_delta, (size_t)num_edges * sizeof(uint32_t));
    }
    if (num_terminals > 0 && rank_to_tid) {
        memcpy(d->rank_to_tid, rank_to_tid, (size_t)num_terminals * sizeof(int32_t));
    }
    if (num_specials > 0 && special_ids) {
        memcpy(d->special_ids, special_ids, (size_t)num_specials * sizeof(int32_t));
    }
    if (num_junc_pipes > 0 && num_pipes > 0 && junc_top_sym && junc_boost_q5) {
        size_t jsz = (size_t)num_junc_pipes * (size_t)num_pipes * 4u;
        d->junc_top_sym = (uint8_t *)malloc(jsz);
        d->junc_boost_q5 = (int8_t *)malloc(jsz);
        if (!d->junc_top_sym || !d->junc_boost_q5) goto fail;
        memcpy(d->junc_top_sym, junc_top_sym, jsz);
        memcpy(d->junc_boost_q5, junc_boost_q5, jsz);
    }
    return d;
fail:
    nb_dawg_destroy(d);
    return NULL;
}

void nb_dawg_destroy(nb_dawg_t *d) {
    if (!d) return;
    free(d->edge_start);
    free(d->is_terminal);
    free(d->node_junc_id);
    free(d->edge_sym);
    free(d->edge_dst);
    free(d->edge_rank_delta);
    free(d->rank_to_tid);
    free(d->special_ids);
    free(d->junc_top_sym);
    free(d->junc_boost_q5);
    free(d);
}

int32_t nb_dawg_lookup_prims(const nb_dawg_t *d, const uint8_t *prims, int len) {
    if (!d || !prims || len <= 0 || d->num_nodes == 0) return -1;
    uint32_t node = 0;
    uint32_t rank = 0;
    for (int i = 0; i < len; i++) {
        uint8_t sym = prims[i];
        uint32_t lo = d->edge_start[node];
        uint32_t hi = d->edge_start[node + 1];
        int found = 0;
        if (hi - lo <= 16) {
            for (uint32_t e = lo; e < hi; e++) {
                uint8_t s = d->edge_sym[e];
                if (s == sym) {
                    rank += d->edge_rank_delta[e];
                    node = d->edge_dst[e];
                    found = 1;
                    break;
                }
                if (s > sym) return -1;
            }
        } else {
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                uint8_t s = d->edge_sym[mid];
                if (s == sym) {
                    rank += d->edge_rank_delta[mid];
                    node = d->edge_dst[mid];
                    found = 1;
                    break;
                }
                if (s < sym) lo = mid + 1;
                else hi = mid;
            }
        }
        if (!found || node >= d->num_nodes) return -1;
    }
    if (d->is_terminal[node] && rank < d->num_terminals) {
        return d->rank_to_tid[rank];
    }
    return -1;
}

int nb_dawg_decode_logits(
    const nb_dawg_t *d,
    const float *logits,
    int n_steps,
    int n_prims,
    int pipe_id,
    int32_t *out_tokens,
    float *out_confs,
    int max_tokens
) {
    if (!d || !logits || !out_tokens || !out_confs || n_steps <= 0 || max_tokens <= 0 || d->num_nodes == 0) {
        return 0;
    }
    int emitted = 0;
    int step = 0;
    while (step < n_steps && emitted < max_tokens) {
        uint32_t node = 0;
        uint32_t rank = 0;
        int32_t last_valid_tok = -1;
        int last_valid_step = step;
        float tok_prob_acc = 1.0f;
        float last_valid_conf = 0.0f;
        int consumed_special = 0;

        while (step < n_steps) {
            const float *row = logits + (size_t)step * (size_t)n_prims;
            uint32_t lo = d->edge_start[node];
            uint32_t hi = d->edge_start[node + 1];

            const uint8_t *psym = NULL;
            const int8_t *pboost = NULL;
            if (d->junc_top_sym && pipe_id >= 0 && (uint32_t)pipe_id < d->num_pipes) {
                uint16_t jid = d->node_junc_id[node];
                if (jid != 0xFFFFu && (uint32_t)jid < d->num_junc_pipes) {
                    size_t off = ((size_t)jid * (size_t)d->num_pipes + (size_t)pipe_id) * 4u;
                    psym = d->junc_top_sym + off;
                    pboost = d->junc_boost_q5 + off;
                }
            }

            float best_val = -1e30f;
            int best_sym = -1;
            uint32_t best_dst = 0;
            uint32_t best_rdelta = 0;

            for (uint32_t e = lo; e < hi; e++) {
                uint8_t sym = d->edge_sym[e];
                if ((int)sym < n_prims) {
                    float v = row[sym];
                    if (psym) {
                        for (int k = 0; k < 4; k++) {
                            if (psym[k] == sym) {
                                float b = (float)pboost[k] * (1.0f / 32.0f);
                                if (b < -0.4f) b = -0.4f;
                                if (b > 1.4f) b = 1.4f;
                                v += b;
                                break;
                            }
                        }
                    }
                    if (v > best_val) {
                        best_val = v;
                        best_sym = (int)sym;
                        best_dst = d->edge_dst[e];
                        best_rdelta = d->edge_rank_delta[e];
                    }
                }
            }
            if (node == 0) {
                for (uint32_t sp = 0; sp < d->num_specials; sp++) {
                    int p = 256 + (int)sp;
                    if (p < n_prims) {
                        float v = row[p];
                        if (v > best_val) {
                            best_val = v;
                            best_sym = p;
                        }
                    }
                }
            }
            if (best_sym < 0) break;

            if (node != 0 && last_valid_tok >= 0) {
                float global_max = -1e30f;
                int global_arg = 0;
                for (int p = 0; p < n_prims; p++) {
                    if (row[p] > global_max) {
                        global_max = row[p];
                        global_arg = p;
                    }
                }
                if (global_arg != best_sym) break;
            }

            float sum_exp = 0.0f;
            float base_v = row[best_sym];
            for (int p = 0; p < n_prims; p++) {
                float diff = row[p] - base_v;
                if (diff > -20.0f) sum_exp += expf(diff);
            }
            float prob = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            tok_prob_acc *= prob;

            if (best_sym >= 256) {
                out_tokens[emitted] = d->special_ids[best_sym - 256];
                out_confs[emitted] = tok_prob_acc;
                emitted++;
                step++;
                consumed_special = 1;
                break;
            }

            rank += best_rdelta;
            node = best_dst;
            step++;
            if (node >= d->num_nodes) break;
            if (d->is_terminal[node] && rank < d->num_terminals) {
                last_valid_tok = d->rank_to_tid[rank];
                last_valid_step = step;
                last_valid_conf = tok_prob_acc;
            }
            if (d->edge_start[node] == d->edge_start[node + 1]) break;
        }

        if (!consumed_special) {
            if (last_valid_tok >= 0) {
                out_tokens[emitted] = last_valid_tok;
                out_confs[emitted] = last_valid_conf;
                emitted++;
                step = last_valid_step;
            } else {
                break;
            }
        }
    }
    return emitted;
}

/* ============================================================================
 * 2. Plane 2: Workflow-Adaptive Category-Piped BP-DAG (NBD1 v2 / BPD1 v1)
 * ============================================================================ */

struct nb_bpdag {
    int32_t  vocab_size;
    int32_t  think_open_id;
    int32_t  think_close_id;
    uint32_t portal_set_bits;
    uint32_t portal_num_sets;
    uint32_t portal_set_mask;
    uint32_t num_nodes;
    uint32_t num_edges;
    uint32_t num_junc_pipes;
    uint32_t flags;
    uint32_t version;
    int      has_sentinels;
    int      is_mmap;
    void    *mmap_base;
    size_t   mmap_size;
#ifdef _WIN32
    HANDLE   win_file;
    HANDLE   win_map;
#endif
    void    *owned_buf;
    nb_tables_meta_t meta;
    nb_vocab_sentinel_t sentinels[NB_NUM_SENTINELS];
    const nb_tok_meta_t    *tok_meta;
    const nb_portal_slot_t *portals;
    const nb_node_t        *nodes;
    const nb_edge_t        *edges;
    const nb_pipe_entry_t  *pipe_table;
};

void nb_bpdag_hash_batch(const uint64_t *key_tags, int32_t n, uint32_t set_mask, uint32_t *out_sets) {
    if (!key_tags || !out_sets || n <= 0) return;
    for (int32_t i = 0; i < n; i++) {
        out_sets[i] = nb_bpdag_hash_key(key_tags[i]) & set_mask;
    }
}

static inline size_t nb_align64(size_t n) {
    return (n + 63u) & ~(size_t)63u;
}

static int nb_bpdag_bind_buffer(nb_bpdag_t *bd, const void *base, size_t size) {
    if (size < sizeof(nb_hdr_t) + sizeof(nb_tables_meta_t)) return 0;
    const nb_hdr_t *hdr = (const nb_hdr_t *)base;
    int is_nbd1 = (hdr->magic == NB_MAGIC_NBD1 && hdr->version == NB_VERSION_NBD1);
    int is_bpd1 = (hdr->magic == NB_MAGIC_BPD1 && hdr->version == NB_VERSION_BPD1);
    if (!is_nbd1 && !is_bpd1) return 0;
    if (hdr->vocab_size <= 0 || hdr->portal_set_bits < 6u || hdr->portal_set_bits > 18u) return 0;

    uint32_t num_sets = 1u << hdr->portal_set_bits;
    size_t off_tok = sizeof(nb_hdr_t) + sizeof(nb_tables_meta_t);
    size_t sent_bytes = is_nbd1 ? (NB_NUM_SENTINELS * sizeof(nb_vocab_sentinel_t)) : 0u;
    if (size < off_tok + sent_bytes) return 0;
    off_tok += sent_bytes;

    size_t off_port = nb_align64(off_tok + (size_t)hdr->vocab_size * sizeof(nb_tok_meta_t));
    size_t off_nodes = nb_align64(off_port + (size_t)num_sets * NB_WAYS * sizeof(nb_portal_slot_t));
    size_t off_edges = nb_align64(off_nodes + (size_t)hdr->num_nodes * sizeof(nb_node_t));
    size_t off_pipes = nb_align64(off_edges + (size_t)hdr->num_edges * sizeof(nb_edge_t));
    size_t end_sz = off_pipes + (size_t)hdr->num_junc_pipes * NB_NUM_PIPES * sizeof(nb_pipe_entry_t);
    if (end_sz > size) return 0;

    const uint8_t *b = (const uint8_t *)base;
    bd->vocab_size = hdr->vocab_size;
    bd->think_open_id = hdr->think_open_id;
    bd->think_close_id = hdr->think_close_id;
    bd->portal_set_bits = hdr->portal_set_bits;
    bd->portal_num_sets = num_sets;
    bd->portal_set_mask = num_sets - 1u;
    bd->num_nodes = hdr->num_nodes;
    bd->num_edges = hdr->num_edges;
    bd->num_junc_pipes = hdr->num_junc_pipes;
    bd->flags = hdr->flags;
    bd->version = hdr->version;
    memcpy(&bd->meta, b + sizeof(nb_hdr_t), sizeof(nb_tables_meta_t));
    if (is_nbd1) {
        bd->has_sentinels = 1;
        memcpy(bd->sentinels, b + sizeof(nb_hdr_t) + sizeof(nb_tables_meta_t), sent_bytes);
    } else {
        bd->has_sentinels = 0;
        for (int i = 0; i < NB_NUM_SENTINELS; i++) {
            bd->sentinels[i].token_id = -1;
            bd->sentinels[i].byte_len = 0;
            bd->sentinels[i].utf8_fnv64 = 0;
        }
    }
    bd->tok_meta = (const nb_tok_meta_t *)(b + off_tok);
    bd->portals = (const nb_portal_slot_t *)(b + off_port);
    bd->nodes = (hdr->num_nodes > 0) ? (const nb_node_t *)(b + off_nodes) : NULL;
    bd->edges = (hdr->num_edges > 0) ? (const nb_edge_t *)(b + off_edges) : NULL;
    bd->pipe_table = (hdr->num_junc_pipes > 0) ? (const nb_pipe_entry_t *)(b + off_pipes) : NULL;
    return 1;
}

nb_bpdag_t *nb_bpdag_open_mmap(const char *path) {
    if (!path) return NULL;
#ifdef _WIN32
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER fsz;
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart < (LONGLONG)(sizeof(nb_hdr_t) + sizeof(nb_tables_meta_t))) {
        CloseHandle(hf);
        return NULL;
    }
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) { CloseHandle(hf); return NULL; }
    void *base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!base) { CloseHandle(hm); CloseHandle(hf); return NULL; }
    nb_bpdag_t *bd = (nb_bpdag_t *)calloc(1, sizeof(nb_bpdag_t));
    if (!bd || !nb_bpdag_bind_buffer(bd, base, (size_t)fsz.QuadPart)) {
        free(bd);
        UnmapViewOfFile(base);
        CloseHandle(hm);
        CloseHandle(hf);
        return NULL;
    }
    bd->is_mmap = 1;
    bd->mmap_base = base;
    bd->mmap_size = (size_t)fsz.QuadPart;
    bd->win_file = hf;
    bd->win_map = hm;
    return bd;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)(sizeof(nb_hdr_t) + sizeof(nb_tables_meta_t))) {
        close(fd);
        return NULL;
    }
    size_t fsize = (size_t)st.st_size;
    void *base = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return NULL;
    nb_bpdag_t *bd = (nb_bpdag_t *)calloc(1, sizeof(nb_bpdag_t));
    if (!bd || !nb_bpdag_bind_buffer(bd, base, fsize)) {
        free(bd);
        munmap(base, fsize);
        return NULL;
    }
    bd->is_mmap = 1;
    bd->mmap_base = base;
    bd->mmap_size = fsize;
    return bd;
#endif
}

nb_bpdag_t *nb_bpdag_create_mem(const void *buf, size_t size) {
    if (!buf || size < sizeof(nb_hdr_t) + sizeof(nb_tables_meta_t)) return NULL;
    nb_bpdag_t *bd = (nb_bpdag_t *)calloc(1, sizeof(nb_bpdag_t));
    if (!bd) return NULL;
    bd->owned_buf = malloc(size);
    if (!bd->owned_buf) { free(bd); return NULL; }
    memcpy(bd->owned_buf, buf, size);
    if (!nb_bpdag_bind_buffer(bd, bd->owned_buf, size)) {
        free(bd->owned_buf);
        free(bd);
        return NULL;
    }
    bd->is_mmap = 0;
    return bd;
}

void nb_bpdag_destroy(nb_bpdag_t *bd) {
    if (!bd) return;
#ifdef _WIN32
    if (bd->is_mmap) {
        if (bd->mmap_base) UnmapViewOfFile(bd->mmap_base);
        if (bd->win_map) CloseHandle(bd->win_map);
        if (bd->win_file) CloseHandle(bd->win_file);
    }
#else
    if (bd->is_mmap && bd->mmap_base) {
        munmap(bd->mmap_base, bd->mmap_size);
    }
#endif
    free(bd->owned_buf);
    free(bd);
}

void nb_bpdag_info(const nb_bpdag_t *bd, int32_t *out_info6) {
    if (!out_info6) return;
    if (!bd) { memset(out_info6, 0, 6 * sizeof(int32_t)); return; }
    out_info6[0] = bd->vocab_size;
    out_info6[1] = (int32_t)bd->portal_set_bits;
    out_info6[2] = (int32_t)bd->num_nodes;
    out_info6[3] = (int32_t)bd->num_edges;
    out_info6[4] = (int32_t)bd->num_junc_pipes;
    out_info6[5] = bd->think_open_id;
}

int nb_bpdag_verify_vocab(const nb_bpdag_t *bd, nb_vocab_lookup_fn lookup_fn, void *user_data) {
    if (!bd || !lookup_fn) return 0;
    if (!bd->has_sentinels) return 1; /* legacy BPD1 v1 carries no sentinels */
    for (int i = 0; i < NB_NUM_SENTINELS; i++) {
        const nb_vocab_sentinel_t *s = &bd->sentinels[i];
        if (s->token_id < 0) continue;
        const char *bytes = NULL;
        size_t len = 0;
        if (lookup_fn(s->token_id, &bytes, &len, user_data) < 0) return 0;
        if (len != (size_t)s->byte_len) return 0;
        if (len > 0 && !bytes) return 0;
        if (nb_fnv1a_64(bytes ? bytes : "", len) != s->utf8_fnv64) return 0;
    }
    return 1;
}

/* ============================================================================
 * 3. BP-DAG Structural FSM, Router & Multi-Portal Probe
 * ============================================================================ */

typedef struct {
    float    scores[NB_THEMED_E];
    uint16_t struct_mode;     /* bit0:think bit1:fence bit2:prev_nl bit3:await_lang bit4:md_tbl bit5:latex */
    int8_t   fence_expert;
    uint8_t  delim_sp;
    int32_t  delim_stack[16];
    int32_t  cur_indent_tok;
    int32_t  recent_ident_tok;
} nb_lane_state_t;

static inline void nb_lane_reset(nb_lane_state_t *st) {
    memset(st, 0, sizeof(*st));
    st->fence_expert = -1;
    st->cur_indent_tok = -1;
    st->recent_ident_tok = -1;
}

static inline void nb_router_step(const nb_bpdag_t *bd, nb_lane_state_t *st, int32_t tid) {
    if (!bd || !st) return;
    if (bd->think_open_id >= 0 && tid == bd->think_open_id) {
        st->struct_mode |= 0x01u;
        return;
    }
    if (bd->think_close_id >= 0 && tid == bd->think_close_id) {
        st->struct_mode &= (uint16_t)~0x01u;
        return;
    }
    if (tid < 0 || tid >= bd->vocab_size) return;

    const nb_tok_meta_t *tm = &bd->tok_meta[tid];
    uint8_t fl = tm->struct_flags;

    if (fl & NB_F_FENCE) {
        if (st->struct_mode & 0x02u) {
            st->struct_mode &= (uint16_t)~(0x02u | 0x08u);
            st->fence_expert = -1;
        } else {
            st->struct_mode |= (0x02u | 0x08u);
            st->fence_expert = -1;
        }
    } else if (st->struct_mode & 0x08u) {
        st->struct_mode &= (uint16_t)~0x08u;
        for (int i = 0; i < 16; i++) {
            int32_t ft = bd->meta.fence_lang_toks[i];
            if (ft >= 0 && tid == ft) {
                st->fence_expert = (int8_t)bd->meta.fence_lang_expert[i];
                break;
            }
        }
    }

    if ((st->struct_mode & 0x04u) && (fl & NB_F_INDENT)) {
        st->cur_indent_tok = tid;
    }
    if (fl & NB_F_NEWLINE) {
        st->struct_mode |= 0x04u;
        if (!(fl & NB_F_MDPIPE)) st->struct_mode &= (uint16_t)~0x10u;
    } else {
        st->struct_mode &= (uint16_t)~0x04u;
    }

    if ((fl & NB_F_OPEN) && tm->delim_pair > 0 && tm->delim_pair < 8) {
        int32_t ctok = bd->meta.delim_close_toks[tm->delim_pair];
        if (ctok >= 0) {
            if (st->delim_sp < 16) st->delim_stack[st->delim_sp++] = ctok;
            else {
                memmove(st->delim_stack, st->delim_stack + 1, 15 * sizeof(int32_t));
                st->delim_stack[15] = ctok;
            }
        }
    } else if ((fl & NB_F_CLOSE) && st->delim_sp > 0) {
        if (st->delim_stack[st->delim_sp - 1] == tid) st->delim_sp--;
    }

    if (fl & NB_F_IDENT) st->recent_ident_tok = tid;
    if (fl & NB_F_MDPIPE) st->struct_mode |= 0x10u;
    if (fl & NB_F_LATEX) st->struct_mode ^= 0x20u;

    float inst[NB_THEMED_E];
    float mn = 1e9f, mx = -1e9f;
    for (int e = 0; e < NB_THEMED_E; e++) {
        float v = (float)tm->expert_lo[e] * (1.0f / 16.0f);
        inst[e] = v;
        if (e != 8) {
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
    }
    float spread = mx - mn;
    float decay = (spread >= 2.8f) ? 0.42f : ((spread < 0.9f) ? 0.91f : 0.78f);
    float alpha = 1.0f - decay;
    for (int e = 0; e < NB_THEMED_E; e++) {
        if (e == 8) continue;
        st->scores[e] = decay * st->scores[e] + alpha * inst[e];
    }
}

static inline void nb_router_active(
    const nb_lane_state_t *st,
    int32_t forced_expert,
    int *out_e1,
    int *out_e2,
    uint16_t *out_mask,
    float out_probs[NB_THEMED_E]
) {
    float mx = -1e30f;
    for (int e = 0; e < NB_THEMED_E; e++) {
        if (e == 8) continue;
        if (st->scores[e] > mx) mx = st->scores[e];
    }
    float sum = 0.0f;
    float tmp[NB_THEMED_E];
    for (int e = 0; e < NB_THEMED_E; e++) {
        if (e == 8) { tmp[e] = 0.0f; continue; }
        float ex = expf(st->scores[e] - mx);
        tmp[e] = ex;
        sum += ex;
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / 11.0f);
    int e1 = 9, e2 = 9;
    float p1 = -1.0f, p2 = -1.0f;
    for (int e = 0; e < NB_THEMED_E; e++) {
        float p = tmp[e] * inv;
        if (out_probs) out_probs[e] = p;
        if (e == 8) continue;
        if (p > p1) { p2 = p1; e2 = e1; p1 = p; e1 = e; }
        else if (p > p2) { p2 = p; e2 = e; }
    }

    uint16_t mask = (uint16_t)((1u << 12) | (1u << 13));
    if (forced_expert >= 0 && forced_expert < NB_NUM_EXPERTS) {
        e1 = forced_expert;
        mask |= (uint16_t)(1u << forced_expert);
        if (out_e1) *out_e1 = e1;
        if (out_e2) *out_e2 = e2;
        if (out_mask) *out_mask = mask;
        return;
    }
    if (st->fence_expert >= 0 && st->fence_expert < NB_THEMED_E) {
        e2 = e1;
        e1 = (int)st->fence_expert;
        mask |= (uint16_t)(1u << e1);
    } else {
        mask |= (uint16_t)(1u << e1);
        if (e2 != e1 && p2 >= 0.16f) mask |= (uint16_t)(1u << e2);
    }
    if (st->struct_mode & 0x01u) mask |= (uint16_t)(1u << 8);
    if (out_e1) *out_e1 = e1;
    if (out_e2) *out_e2 = e2;
    if (out_mask) *out_mask = mask;
}

static inline uint64_t nb_make_key(uint32_t ptype, uint32_t a, uint32_t b, uint32_t c) {
    return ((uint64_t)(ptype & 0xFu) << 60)
         | (((uint64_t)(a & 0xFFFFFu)) << 40)
         | (((uint64_t)(b & 0xFFFFFu)) << 20)
         | ((uint64_t)(c & 0xFFFFFu));
}

static inline int32_t nb_resolve_op(const nb_bpdag_t *bd, const nb_lane_state_t *st, uint32_t raw_tok) {
    if (raw_tok == NB_OP_INDENT) return st->cur_indent_tok;
    if (raw_tok == NB_OP_CLOSE) return (st->delim_sp > 0) ? st->delim_stack[st->delim_sp - 1] : -1;
    if (raw_tok == NB_OP_IDENT) return st->recent_ident_tok;
    if (raw_tok < (uint32_t)bd->vocab_size) return (int32_t)raw_tok;
    return -1;
}

static inline const nb_portal_slot_t *nb_probe_one_key(
    const nb_bpdag_t *bd,
    uint64_t key_tag,
    uint16_t active_mask,
    int e1,
    int e2,
    uint8_t in_think,
    float *out_scale,
    int *out_matched_e
) {
    uint32_t set_idx = nb_bpdag_hash_key(key_tag) & bd->portal_set_mask;
    const nb_portal_slot_t *base = bd->portals + ((size_t)set_idx * NB_WAYS);
    const nb_portal_slot_t *best = NULL;
    float best_sc = -1.0f;
    float best_scale = 1.0f;
    int best_e = 12;

    for (int w = 0; w < NB_WAYS; w++) {
        uint64_t kt = base[w].key_tag;
        if (kt == 0) break;
        if (kt != key_tag) continue;
        uint16_t hitm = base[w].expert_mask & active_mask;
        if (!hitm) continue;
        float scale = 0.91f;
        int me = (hitm & (1u << 12)) ? 12 : 13;
        if (e1 >= 0 && e1 < NB_NUM_EXPERTS && (hitm & (1u << e1))) { scale = 1.00f; me = e1; }
        else if (in_think && (hitm & (1u << 8))) { scale = 0.96f; me = 8; }
        else if (e2 >= 0 && e2 < NB_NUM_EXPERTS && (hitm & (1u << e2))) { scale = 0.95f; me = e2; }
        float sc = scale * ((float)base[w].base_conf_q8 * (1.0f / 255.0f));
        if (sc > best_sc) {
            best_sc = sc;
            best = &base[w];
            best_scale = scale;
            best_e = me;
        }
    }
    if (best) {
        if (out_scale) *out_scale = best_scale;
        if (out_matched_e) *out_matched_e = best_e;
    }
    return best;
}

static inline int nb_probe_portal(
    const nb_bpdag_t *bd,
    const nb_lane_state_t *st,
    int32_t forced_expert,
    const int32_t *window_end,
    int avail_len,
    const nb_portal_slot_t **out_slot,
    float *out_entry_scale,
    int *out_matched_e,
    int *out_ptype,
    int *out_e1
) {
    if (!bd || !bd->nodes || avail_len < 2) return 0;
    int32_t t0 = window_end[-1];
    int32_t t1 = window_end[-2];
    int32_t t2 = (avail_len >= 3) ? window_end[-3] : -1;
    if ((uint32_t)t0 >= (uint32_t)bd->vocab_size || (uint32_t)t1 >= (uint32_t)bd->vocab_size) return 0;

    int e1 = 9, e2 = 9;
    uint16_t active_mask = 0;
    nb_router_active(st, forced_expert, &e1, &e2, &active_mask, NULL);
    uint8_t in_th = (uint8_t)(st->struct_mode & 0x01u);

    uint32_t c0 = (uint32_t)bd->tok_meta[t0].cat_id;
    uint32_t c1 = (uint32_t)bd->tok_meta[t1].cat_id;
    uint32_t c2 = (t2 >= 0 && t2 < bd->vocab_size) ? (uint32_t)bd->tok_meta[t2].cat_id : 31u;

    uint64_t keys[6];
    int ptypes[6];
    float spec_bonus[6];
    int nk = 0;

    if (t2 >= 0 && (uint32_t)t2 < (uint32_t)bd->vocab_size) {
        keys[nk] = nb_make_key(NB_PT_LEX3, (uint32_t)t2, (uint32_t)t1, (uint32_t)t0);
        ptypes[nk] = NB_PT_LEX3; spec_bonus[nk] = 1.00f; nk++;
        keys[nk] = nb_make_key(NB_PT_HYB_MID, (uint32_t)t2, c1, (uint32_t)t0);
        ptypes[nk] = NB_PT_HYB_MID; spec_bonus[nk] = 0.97f; nk++;
        keys[nk] = nb_make_key(NB_PT_HYB_LEFT, c2, (uint32_t)t1, (uint32_t)t0);
        ptypes[nk] = NB_PT_HYB_LEFT; spec_bonus[nk] = 0.97f; nk++;
        keys[nk] = nb_make_key(NB_PT_HYB_RGHT, (uint32_t)t2, (uint32_t)t1, c0);
        ptypes[nk] = NB_PT_HYB_RGHT; spec_bonus[nk] = 0.96f; nk++;
    }
    keys[nk] = nb_make_key(NB_PT_LEX2, 0u, (uint32_t)t1, (uint32_t)t0);
    ptypes[nk] = NB_PT_LEX2; spec_bonus[nk] = 0.95f; nk++;
    if (t2 >= 0) {
        uint32_t sm = (uint32_t)(st->struct_mode & 0x33u);
        keys[nk] = nb_make_key(NB_PT_CAT3, sm, (c2 << 5) | c1, c0);
        ptypes[nk] = NB_PT_CAT3; spec_bonus[nk] = 0.92f; nk++;
    }

    const nb_portal_slot_t *best_s = NULL;
    float best_val = -1.0f;
    float best_sc = 1.0f;
    int best_me = e1;
    int best_pt = 0;

    for (int i = 0; i < nk; i++) {
        float sc = 1.0f;
        int me = e1;
        const nb_portal_slot_t *s = nb_probe_one_key(bd, keys[i], active_mask, e1, e2, in_th, &sc, &me);
        if (!s) continue;
        float c1_est = ((float)s->base_conf_q8 * (1.0f / 255.0f)) * sc;
        float val = c1_est * spec_bonus[i];
        if (val > best_val) {
            best_val = val;
            best_s = s;
            best_sc = sc;
            best_me = me;
            best_pt = ptypes[i];
        }
        if (ptypes[i] == NB_PT_LEX3 && sc >= 0.99f && c1_est >= 0.68f) break;
    }
    if (!best_s) return 0;
    if (out_slot) *out_slot = best_s;
    if (out_entry_scale) *out_entry_scale = best_sc;
    if (out_matched_e) *out_matched_e = best_me;
    if (out_ptype) *out_ptype = best_pt;
    if (out_e1) *out_e1 = e1;
    return 1;
}

static inline int nb_walk_from_portal(
    const nb_bpdag_t *bd,
    const nb_portal_slot_t *ps,
    float entry_scale,
    int matched_e,
    nb_lane_state_t *st_mut,
    int32_t last_tok,
    int max_steps,
    int32_t *out_toks,
    float *out_confs
) {
    if (!bd || !ps || !bd->nodes || !bd->edges || max_steps <= 0) return 0;
    uint32_t u = ps->dag_node;
    if (u >= bd->num_nodes) return 0;
    int emitted = 0;
    int32_t cur_tok = last_tok;
    int e_pipe = (matched_e >= 0 && matched_e < NB_NUM_EXPERTS) ? matched_e : 12;

    while (emitted < max_steps && u < bd->num_nodes) {
        nb_node_t nd = bd->nodes[u];
        if (nd.out_deg == 0 || nd.edge_start >= bd->num_edges) break;
        uint32_t cur_cat = (cur_tok >= 0 && cur_tok < bd->vocab_size) ? (uint32_t)bd->tok_meta[cur_tok].cat_id : 0u;
        uint8_t pipe_id = (emitted == 0 && ps->pipe_override > 0)
                        ? (uint8_t)(ps->pipe_override & 0x0Fu)
                        : bd->meta.pipe_lut[e_pipe][cur_cat & 31u];
        uint32_t chosen_rel = 0;
        float edge_conf = -1.0f;
        if (bd->pipe_table && nd.pipe_idx != 0xFFFFu && nd.pipe_idx < bd->num_junc_pipes) {
            nb_pipe_entry_t pe = bd->pipe_table[(size_t)nd.pipe_idx * NB_NUM_PIPES + (pipe_id & 15u)];
            if (pe.edge_rank0 < nd.out_deg && pe.conf0_q8 > 0) {
                chosen_rel = (uint32_t)pe.edge_rank0;
                edge_conf = (float)pe.conf0_q8 * (1.0f / 255.0f);
            }
        }
        uint32_t e_idx = nd.edge_start + chosen_rel;
        if (e_idx >= bd->num_edges) break;
        nb_edge_t ed = bd->edges[e_idx];
        if (edge_conf < 0.0f) edge_conf = (float)(ed.tok_or_op >> 24) * (1.0f / 255.0f);
        int32_t dt = nb_resolve_op(bd, st_mut, ed.tok_or_op & 0xFFFFFFu);
        if (dt < 0 || dt >= bd->vocab_size) break;

        float conf = (emitted == 0)
                   ? ((float)ps->base_conf_q8 * (1.0f / 255.0f) * entry_scale)
                   : edge_conf;
        if (conf > 0.99f) conf = 0.99f;
        if (conf < 0.05f) break;

        out_toks[emitted] = dt;
        out_confs[emitted] = conf;
        emitted++;
        cur_tok = dt;
        nb_router_step(bd, st_mut, dt);
        if (ed.dst_node == 0xFFFFFFFFu) break;
        u = ed.dst_node;
    }
    return emitted;
}

/* ============================================================================
 * 4. Tier-0a 2-Way Suffix BTB + Tier-1 8-Table Geometric TAGE
 * ============================================================================ */

#define NB_BTB_NUM_K   5
#define NB_BTB_WAYS    2
#define NB_BTB_HT_BITS 16
#define NB_BTB_HT_SIZE (1u << NB_BTB_HT_BITS)
#define NB_BTB_HT_MASK (NB_BTB_HT_SIZE - 1u)

#define NB_TAGE_NUM_TABLES 8
#define NB_TAGE_TBL_BITS   16
#define NB_TAGE_TBL_SIZE   (1u << NB_TAGE_TBL_BITS)
#define NB_TAGE_TBL_MASK   (NB_TAGE_TBL_SIZE - 1u)

static const int NB_BTB_KS[NB_BTB_NUM_K] = {16, 10, 6, 4, 3};
static const float NB_BTB_BASE_CONF[NB_BTB_NUM_K] = {0.95f, 0.91f, 0.85f, 0.77f, 0.64f};
static const float NB_BTB_STEP_DECAY[NB_BTB_NUM_K] = {0.965f, 0.925f, 0.860f, 0.790f, 0.700f};
static const int NB_TAGE_LENS[NB_TAGE_NUM_TABLES] = {1, 2, 3, 5, 8, 13, 21, 25};

typedef struct {
    uint16_t tag;
    uint8_t  conf;
    uint8_t  u;
    int32_t  target;
} nb_tage_entry_t;

struct nb_ctx {
    int32_t *hist;
    int32_t  hist_cap;
    int32_t  hist_len;
    int32_t *btb_pos[NB_BTB_NUM_K];
    uint16_t *btb_tag[NB_BTB_NUM_K];
    nb_tage_entry_t *tage[NB_TAGE_NUM_TABLES];
    const nb_bpdag_t *bpdag;
    nb_lane_state_t   bpdag_st;
    int32_t           bpdag_forced_expert;
    uint64_t bpdag_lookups;
    uint64_t bpdag_hits;
    uint64_t bpdag_ptype_hits[7];
    uint64_t bpdag_expert_hits[NB_NUM_EXPERTS];
};

static void nb_sync_bpdag_from_hist(nb_ctx_t *ctx) {
    nb_lane_reset(&ctx->bpdag_st);
    const nb_bpdag_t *bd = ctx->bpdag;
    if (!bd || ctx->hist_len <= 0) return;
    int32_t start_r = (ctx->hist_len > 128) ? (ctx->hist_len - 128) : 0;
    if (bd->think_open_id >= 0 || bd->think_close_id >= 0) {
        for (int32_t p = 0; p < start_r; p++) {
            int32_t t = ctx->hist[p];
            if (bd->think_open_id >= 0 && t == bd->think_open_id) ctx->bpdag_st.struct_mode |= 0x01u;
            else if (bd->think_close_id >= 0 && t == bd->think_close_id) ctx->bpdag_st.struct_mode &= (uint16_t)~0x01u;
        }
    }
    for (int32_t p = start_r; p < ctx->hist_len; p++) {
        nb_router_step(bd, &ctx->bpdag_st, ctx->hist[p]);
    }
}

nb_ctx_t *nb_ctx_create(int32_t max_context) {
    if (max_context < 4096) max_context = 4096;
    nb_ctx_t *ctx = (nb_ctx_t *)calloc(1, sizeof(nb_ctx_t));
    if (!ctx) return NULL;
    ctx->bpdag_forced_expert = -1;
    nb_lane_reset(&ctx->bpdag_st);
    ctx->hist_cap = max_context;
    ctx->hist = (int32_t *)malloc((size_t)max_context * sizeof(int32_t));
    if (!ctx->hist) { free(ctx); return NULL; }
    for (int i = 0; i < NB_BTB_NUM_K; i++) {
        ctx->btb_pos[i] = (int32_t *)malloc((size_t)NB_BTB_HT_SIZE * NB_BTB_WAYS * sizeof(int32_t));
        ctx->btb_tag[i] = (uint16_t *)calloc((size_t)NB_BTB_HT_SIZE * NB_BTB_WAYS, sizeof(uint16_t));
        if (!ctx->btb_pos[i] || !ctx->btb_tag[i]) goto fail;
        memset(ctx->btb_pos[i], 0xFF, (size_t)NB_BTB_HT_SIZE * NB_BTB_WAYS * sizeof(int32_t));
    }
    for (int i = 0; i < NB_TAGE_NUM_TABLES; i++) {
        ctx->tage[i] = (nb_tage_entry_t *)calloc(NB_TAGE_TBL_SIZE, sizeof(nb_tage_entry_t));
        if (!ctx->tage[i]) goto fail;
    }
    return ctx;
fail:
    nb_ctx_destroy(ctx);
    return NULL;
}

void nb_ctx_destroy(nb_ctx_t *ctx) {
    if (!ctx) return;
    for (int i = 0; i < NB_BTB_NUM_K; i++) { free(ctx->btb_pos[i]); free(ctx->btb_tag[i]); }
    for (int i = 0; i < NB_TAGE_NUM_TABLES; i++) free(ctx->tage[i]);
    free(ctx->hist);
    free(ctx);
}

void nb_ctx_reset_lane(nb_ctx_t *ctx, int keep_tage) {
    if (!ctx) return;
    ctx->hist_len = 0;
    nb_lane_reset(&ctx->bpdag_st);
    for (int i = 0; i < NB_BTB_NUM_K; i++) {
        memset(ctx->btb_pos[i], 0xFF, (size_t)NB_BTB_HT_SIZE * NB_BTB_WAYS * sizeof(int32_t));
        memset(ctx->btb_tag[i], 0, (size_t)NB_BTB_HT_SIZE * NB_BTB_WAYS * sizeof(uint16_t));
    }
    if (!keep_tage) {
        for (int i = 0; i < NB_TAGE_NUM_TABLES; i++) {
            memset(ctx->tage[i], 0, NB_TAGE_TBL_SIZE * sizeof(nb_tage_entry_t));
        }
    }
}

void nb_ctx_set_bpdag(nb_ctx_t *ctx, const nb_bpdag_t *bd, int32_t forced_expert) {
    if (!ctx) return;
    ctx->bpdag = bd;
    ctx->bpdag_forced_expert = forced_expert;
    nb_sync_bpdag_from_hist(ctx);
}

void nb_ctx_get_router(const nb_ctx_t *ctx, nb_router_state_t *out_state) {
    if (!out_state) return;
    memset(out_state, 0, sizeof(*out_state));
    if (!ctx || !ctx->bpdag) return;
    int e1 = 9, e2 = 9;
    uint16_t am = 0;
    nb_router_active(&ctx->bpdag_st, ctx->bpdag_forced_expert, &e1, &e2, &am, out_state->probs);
    out_state->in_think = (int32_t)(ctx->bpdag_st.struct_mode & 0x01u);
    out_state->expert_primary = e1;
    out_state->expert_secondary = e2;
    out_state->fence_expert = (int32_t)ctx->bpdag_st.fence_expert;
    out_state->active_mask = (int32_t)am;
    if (ctx->hist_len > 0) {
        int32_t lt = ctx->hist[ctx->hist_len - 1];
        uint32_t cat = (lt >= 0 && lt < ctx->bpdag->vocab_size) ? ctx->bpdag->tok_meta[lt].cat_id : 0u;
        int ep = (e1 >= 0 && e1 < NB_NUM_EXPERTS) ? e1 : 12;
        out_state->pipe_id = (int32_t)ctx->bpdag->meta.pipe_lut[ep][cat & 31u];
    }
}

void nb_ctx_get_stats(const nb_ctx_t *ctx, nb_stats_t *out_stats) {
    if (!out_stats) return;
    if (!ctx) { memset(out_stats, 0, sizeof(*out_stats)); return; }
    out_stats->bpdag_lookups = ctx->bpdag_lookups;
    out_stats->bpdag_hits = ctx->bpdag_hits;
    memcpy(out_stats->bpdag_ptype_hits, ctx->bpdag_ptype_hits, sizeof(ctx->bpdag_ptype_hits));
    memcpy(out_stats->bpdag_expert_hits, ctx->bpdag_expert_hits, sizeof(ctx->bpdag_expert_hits));
}

int nb_ctx_recommended_max_w(const nb_ctx_t *ctx, int n_lanes, int fallback_max_w) {
    if (!ctx || !ctx->bpdag) return fallback_max_w;
    int e1 = 9, e2 = 9;
    uint16_t am = 0;
    nb_router_active(&ctx->bpdag_st, ctx->bpdag_forced_expert, &e1, &e2, &am, NULL);
    int idx = (e1 >= 0 && e1 < 16) ? e1 : 9;
    int w = (n_lanes <= 1) ? (int)ctx->bpdag->meta.expert_max_w_1l[idx]
                           : (int)ctx->bpdag->meta.expert_max_w_ml[idx];
    if (w <= 0) return fallback_max_w;
    return (w > NB_MAX_DRAFT) ? NB_MAX_DRAFT : w;
}

static inline void nb_index_btb(nb_ctx_t *ctx, int32_t end_pos) {
    for (int ki = 0; ki < NB_BTB_NUM_K; ki++) {
        int k = NB_BTB_KS[ki];
        if (end_pos >= k) {
            uint32_t h = nb_hash_seq(ctx->hist + (end_pos - k), k, 0x12345678u + (uint32_t)ki * 0x9E3779B9u);
            uint32_t base = (h & NB_BTB_HT_MASK) * NB_BTB_WAYS;
            uint16_t tag = (uint16_t)((h >> 16) ^ 0xA55Au);
            if (tag == 0) tag = 1;
            int32_t *pos_arr = ctx->btb_pos[ki];
            uint16_t *tag_arr = ctx->btb_tag[ki];
            if (tag_arr[base] == 0 || tag_arr[base] == tag) {
                pos_arr[base] = end_pos;
                tag_arr[base] = tag;
            } else if (tag_arr[base + 1] == 0 || tag_arr[base + 1] == tag) {
                pos_arr[base + 1] = end_pos;
                tag_arr[base + 1] = tag;
            } else {
                uint32_t victim = (pos_arr[base] <= pos_arr[base + 1]) ? base : (base + 1);
                pos_arr[victim] = end_pos;
                tag_arr[victim] = tag;
            }
        }
    }
}

static inline void nb_update_tage(nb_ctx_t *ctx, const int32_t *prefix_end, int avail_len, int32_t actual_tok) {
    int provider = -1;
    int provider_hit = 0;
    for (int ti = NB_TAGE_NUM_TABLES - 1; ti >= 0; ti--) {
        int L = NB_TAGE_LENS[ti];
        if (avail_len < L) continue;
        uint32_t h = nb_hash_seq(prefix_end - L, L, 0x517CC1B7u + (uint32_t)ti * 0x85EBCA6Bu);
        uint32_t slot = h & NB_TAGE_TBL_MASK;
        uint16_t tag = (uint16_t)((h >> 16) ^ 0x5AA5u);
        if (tag == 0) tag = 1;
        nb_tage_entry_t *e = &ctx->tage[ti][slot];
        if (e->tag == tag && e->conf > 0) {
            if (provider < 0) {
                provider = ti;
                provider_hit = (e->target == actual_tok);
            }
            if (e->target == actual_tok) {
                if (e->conf < 7) e->conf++;
                if (e->u < 3) e->u++;
            } else if (e->conf > 1) {
                e->conf--;
            } else {
                e->target = actual_tok;
                e->conf = 2;
                e->u = 0;
            }
        }
    }
    if (!provider_hit) {
        int start_t = (provider >= 0 && provider + 1 < NB_TAGE_NUM_TABLES) ? (provider + 1) : 0;
        for (int ti = start_t; ti < NB_TAGE_NUM_TABLES && ti < start_t + 3; ti++) {
            int L = NB_TAGE_LENS[ti];
            if (avail_len < L) continue;
            uint32_t h = nb_hash_seq(prefix_end - L, L, 0x517CC1B7u + (uint32_t)ti * 0x85EBCA6Bu);
            uint32_t slot = h & NB_TAGE_TBL_MASK;
            uint16_t tag = (uint16_t)((h >> 16) ^ 0x5AA5u);
            if (tag == 0) tag = 1;
            nb_tage_entry_t *e = &ctx->tage[ti][slot];
            if (e->tag == 0 || e->u == 0 || e->conf <= 1) {
                e->tag = tag;
                e->target = actual_tok;
                e->conf = 2;
                e->u = 0;
                break;
            } else {
                e->u--;
            }
        }
    }
}

void nb_ctx_ingest_prompt(nb_ctx_t *ctx, const int32_t *tokens, int32_t n_tokens, int warm_tage) {
    if (!ctx || !tokens || n_tokens <= 0) return;
    int32_t start = 0;
    if (n_tokens > ctx->hist_cap) {
        start = n_tokens - ctx->hist_cap;
        n_tokens = ctx->hist_cap;
    }
    memcpy(ctx->hist, tokens + start, (size_t)n_tokens * sizeof(int32_t));
    ctx->hist_len = n_tokens;
    for (int32_t pos = 3; pos < n_tokens; pos++) nb_index_btb(ctx, pos);
    if (warm_tage) {
        int32_t w0 = (n_tokens > 8192) ? (n_tokens - 8192) : 1;
        for (int32_t pos = w0; pos < n_tokens; pos++) {
            nb_update_tage(ctx, ctx->hist + pos, pos, ctx->hist[pos]);
        }
    }
    if (ctx->bpdag) nb_sync_bpdag_from_hist(ctx);
}

void nb_ctx_append_tokens(nb_ctx_t *ctx, const int32_t *tokens, int32_t n_tokens, int update_tage) {
    if (!ctx || !tokens || n_tokens <= 0) return;
    for (int32_t i = 0; i < n_tokens; i++) {
        int32_t tok = tokens[i];
        if (update_tage && ctx->hist_len >= 1) {
            nb_update_tage(ctx, ctx->hist + ctx->hist_len, ctx->hist_len, tok);
        }
        if (ctx->hist_len >= ctx->hist_cap) {
            int32_t drop = ctx->hist_cap / 2;
            memmove(ctx->hist, ctx->hist + drop, (size_t)(ctx->hist_cap - drop) * sizeof(int32_t));
            ctx->hist_len -= drop;
            for (int ki = 0; ki < NB_BTB_NUM_K; ki++) {
                memset(ctx->btb_pos[ki], 0xFF, (size_t)NB_BTB_HT_SIZE * NB_BTB_WAYS * sizeof(int32_t));
                memset(ctx->btb_tag[ki], 0, (size_t)NB_BTB_HT_SIZE * NB_BTB_WAYS * sizeof(uint16_t));
            }
            for (int32_t p = 3; p < ctx->hist_len; p++) nb_index_btb(ctx, p);
        }
        int32_t pos = ctx->hist_len;
        ctx->hist[pos] = tok;
        ctx->hist_len = pos + 1;
        if (pos >= 3) nb_index_btb(ctx, pos);
        if (ctx->bpdag) nb_router_step(ctx->bpdag, &ctx->bpdag_st, tok);
    }
}

static inline int nb_probe_btb_one(
    const nb_ctx_t *ctx, const int32_t *window_end, int avail_len,
    int32_t *out_pos, float *out_conf, int *out_ki
) {
    for (int ki = 0; ki < NB_BTB_NUM_K; ki++) {
        int k = NB_BTB_KS[ki];
        if (avail_len < k) continue;
        uint32_t h = nb_hash_seq(window_end - k, k, 0x12345678u + (uint32_t)ki * 0x9E3779B9u);
        uint32_t base = (h & NB_BTB_HT_MASK) * NB_BTB_WAYS;
        uint16_t tag = (uint16_t)((h >> 16) ^ 0xA55Au);
        if (tag == 0) tag = 1;
        int32_t best_pos = -1;
        for (int w = 0; w < NB_BTB_WAYS; w++) {
            uint32_t idx = base + (uint32_t)w;
            if (ctx->btb_tag[ki][idx] != tag) continue;
            int32_t pos = ctx->btb_pos[ki][idx];
            if (pos >= k && pos < ctx->hist_len && pos > best_pos) {
                if (memcmp(ctx->hist + (pos - k), window_end - k, (size_t)k * sizeof(int32_t)) == 0) {
                    best_pos = pos;
                }
            }
        }
        if (best_pos >= 0) {
            *out_pos = best_pos;
            *out_conf = NB_BTB_BASE_CONF[ki];
            if (out_ki) *out_ki = ki;
            return 1;
        }
    }
    return 0;
}

static inline int nb_probe_tage_one(
    const nb_ctx_t *ctx, const int32_t *window_end, int avail_len,
    int32_t *out_tok, float *out_conf
) {
    for (int ti = NB_TAGE_NUM_TABLES - 1; ti >= 0; ti--) {
        int L = NB_TAGE_LENS[ti];
        if (avail_len < L) continue;
        uint32_t h = nb_hash_seq(window_end - L, L, 0x517CC1B7u + (uint32_t)ti * 0x85EBCA6Bu);
        uint32_t slot = h & NB_TAGE_TBL_MASK;
        uint16_t tag = (uint16_t)((h >> 16) ^ 0x5AA5u);
        if (tag == 0) tag = 1;
        const nb_tage_entry_t *e = &ctx->tage[ti][slot];
        if (e->tag == tag && e->conf >= 2) {
            *out_tok = e->target;
            float c = 0.25f + 0.10f * (float)e->conf;
            if (L >= 5) c += 0.05f;
            if (c > 0.94f) c = 0.94f;
            *out_conf = c;
            return 1;
        }
    }
    return 0;
}

int nb_ctx_has_momentum(const nb_ctx_t *ctx, float min_conf) {
    if (!ctx || ctx->hist_len <= 0) return 0;
    const int32_t *wend = ctx->hist + ctx->hist_len;
    int32_t mpos = -1;
    float mc = 0.0f;
    if (nb_probe_btb_one(ctx, wend, ctx->hist_len, &mpos, &mc, NULL) && mc >= min_conf) {
        return 1;
    }
    for (int ti = NB_TAGE_NUM_TABLES - 1; ti >= 2; ti--) {
        int L = NB_TAGE_LENS[ti];
        if (ctx->hist_len < L) continue;
        uint32_t h = nb_hash_seq(wend - L, L, 0x517CC1B7u + (uint32_t)ti * 0x85EBCA6Bu);
        uint32_t slot = h & NB_TAGE_TBL_MASK;
        uint16_t tag = (uint16_t)((h >> 16) ^ 0x5AA5u);
        if (tag == 0) tag = 1;
        const nb_tage_entry_t *e = &ctx->tage[ti][slot];
        if (e->tag == tag && e->conf >= 3) {
            float c = 0.28f + 0.10f * (float)e->conf;
            if (c > 0.94f) c = 0.94f;
            if (c >= min_conf) return 1;
        }
    }
    if (ctx->bpdag && ctx->hist_len >= 2) {
        const nb_portal_slot_t *bs = NULL;
        float bscale = 1.0f;
        int bme = 0, bpt = 0, be1 = 0;
        if (nb_probe_portal(ctx->bpdag, &ctx->bpdag_st, ctx->bpdag_forced_expert, wend, ctx->hist_len,
                            &bs, &bscale, &bme, &bpt, &be1)) {
            nb_lane_state_t tmp_st = ctx->bpdag_st;
            int32_t tmp_t[4];
            float tmp_c[4];
            int wl = nb_walk_from_portal(ctx->bpdag, bs, bscale, bme, &tmp_st, wend[-1], 3, tmp_t, tmp_c);
            if (wl > 0 && tmp_c[0] >= min_conf && (wl >= 2 || tmp_c[0] >= 0.72f)) return 1;
        }
    }
    return 0;
}

int nb_ctx_predict(
    nb_ctx_t *ctx,
    int32_t extra_tok,
    int max_w,
    int32_t *out_tokens,
    float *out_confs,
    int32_t *out_tiers
) {
    if (!ctx || !out_tokens || !out_confs || !out_tiers || max_w <= 0) return 0;
    if (max_w > NB_MAX_DRAFT) max_w = NB_MAX_DRAFT;

    int32_t win[64];
    int base_n = ctx->hist_len < 28 ? ctx->hist_len : 28;
    if (base_n > 0) memcpy(win, ctx->hist + (ctx->hist_len - base_n), (size_t)base_n * sizeof(int32_t));
    int wlen = base_n;
    nb_lane_state_t local_bd;
    if (ctx->bpdag) local_bd = ctx->bpdag_st;
    if (extra_tok >= 0) {
        win[wlen++] = extra_tok;
        if (ctx->bpdag) nb_router_step(ctx->bpdag, &local_bd, extra_tok);
    }
    if (wlen <= 0) return 0;

    int emitted = 0;
    int phrase_hops = 0;
    int32_t match_pos = -1;
    float base_conf = 0.0f;
    int match_ki = NB_BTB_NUM_K - 1;
    int btb_hit = nb_probe_btb_one(ctx, win + wlen, wlen, &match_pos, &base_conf, &match_ki);

    int use_bpdag_first = 0;
    const nb_portal_slot_t *bd_slot = NULL;
    float bd_scale = 1.0f;
    int bd_me = 0, bd_pt = 0, bd_e1 = 0;
    int32_t bd_toks[NB_MAX_DRAFT];
    float bd_confs[NB_MAX_DRAFT];
    int bd_len = 0;
    nb_lane_state_t bd_after;

    if (ctx->bpdag && wlen >= 2 && (!btb_hit || match_ki == (NB_BTB_NUM_K - 1))) {
        ctx->bpdag_lookups++;
        if (nb_probe_portal(ctx->bpdag, &local_bd, ctx->bpdag_forced_expert, win + wlen, wlen,
                            &bd_slot, &bd_scale, &bd_me, &bd_pt, &bd_e1)) {
            bd_after = local_bd;
            bd_len = nb_walk_from_portal(ctx->bpdag, bd_slot, bd_scale, bd_me, &bd_after,
                                         win[wlen - 1], max_w, bd_toks, bd_confs);
            if (bd_len > 0 && (!btb_hit || (bd_confs[0] > 0.68f && bd_len >= 2))) {
                use_bpdag_first = 1;
            }
        }
    }

    if (use_bpdag_first && bd_len > 0) {
        ctx->bpdag_hits++;
        if (bd_pt >= 0 && bd_pt < 7) ctx->bpdag_ptype_hits[bd_pt]++;
        if (bd_me >= 0 && bd_me < NB_NUM_EXPERTS) ctx->bpdag_expert_hits[bd_me]++;
        local_bd = bd_after;
        for (int j = 0; j < bd_len && emitted < max_w; j++) {
            out_tokens[emitted] = bd_toks[j];
            out_confs[emitted] = bd_confs[j];
            out_tiers[emitted] = 0;
            win[wlen++] = bd_toks[j];
            emitted++;
        }
        phrase_hops = 1;
        if (emitted >= max_w) return emitted;
    } else if (btb_hit) {
        float step_decay = NB_BTB_STEP_DECAY[match_ki];
        float c = base_conf;
        for (int j = 0; j < max_w && (match_pos + j) < ctx->hist_len; j++) {
            int32_t dt = ctx->hist[match_pos + j];
            out_tokens[emitted] = dt;
            out_confs[emitted] = c;
            out_tiers[emitted] = 0;
            win[wlen++] = dt;
            if (ctx->bpdag) nb_router_step(ctx->bpdag, &local_bd, dt);
            emitted++;
            c *= step_decay;
        }
        if (emitted >= max_w) return emitted;
    }

    while (emitted < max_w) {
        int32_t mpos = -1;
        float mc = 0.0f;
        if (nb_probe_btb_one(ctx, win + wlen, wlen, &mpos, &mc, NULL)) {
            int32_t dt = ctx->hist[mpos];
            out_tokens[emitted] = dt;
            out_confs[emitted] = mc * 0.92f;
            out_tiers[emitted] = 0;
            win[wlen++] = dt;
            if (ctx->bpdag) nb_router_step(ctx->bpdag, &local_bd, dt);
            emitted++;
            continue;
        }
        if (ctx->bpdag && phrase_hops < 2 && wlen >= 2 &&
            (emitted == 0 || out_confs[emitted - 1] >= 0.62f)) {
            const nb_portal_slot_t *hs = NULL;
            float hsc = 1.0f;
            int hme = 0, hpt = 0, he1 = 0;
            if (nb_probe_portal(ctx->bpdag, &local_bd, ctx->bpdag_forced_expert, win + wlen, wlen,
                                &hs, &hsc, &hme, &hpt, &he1)) {
                nb_lane_state_t h_after = local_bd;
                int32_t ht[NB_MAX_DRAFT];
                float hc[NB_MAX_DRAFT];
                float hop_disc = (emitted > 0) ? 0.90f : 1.0f;
                int hl = nb_walk_from_portal(ctx->bpdag, hs, hsc * hop_disc, hme, &h_after,
                                             win[wlen - 1], max_w - emitted, ht, hc);
                if (hl > 0 && hc[0] >= 0.50f) {
                    ctx->bpdag_hits++;
                    if (hpt >= 0 && hpt < 7) ctx->bpdag_ptype_hits[hpt]++;
                    if (hme >= 0 && hme < NB_NUM_EXPERTS) ctx->bpdag_expert_hits[hme]++;
                    local_bd = h_after;
                    for (int j = 0; j < hl && emitted < max_w; j++) {
                        out_tokens[emitted] = ht[j];
                        out_confs[emitted] = hc[j];
                        out_tiers[emitted] = 0;
                        win[wlen++] = ht[j];
                        emitted++;
                    }
                    phrase_hops++;
                    continue;
                }
            }
        }
        int32_t tt = -1;
        float tc = 0.0f;
        if (nb_probe_tage_one(ctx, win + wlen, wlen, &tt, &tc)) {
            out_tokens[emitted] = tt;
            out_confs[emitted] = tc;
            out_tiers[emitted] = 1;
            win[wlen++] = tt;
            if (ctx->bpdag) nb_router_step(ctx->bpdag, &local_bd, tt);
            emitted++;
            continue;
        }
        break;
    }
    return emitted;
}

int nb_ctx_predict_tree(
    nb_ctx_t *ctx,
    int32_t extra_tok,
    int max_nodes,
    float min_conf,
    nb_tree_node_t *out_nodes
) {
    if (!ctx || !out_nodes || max_nodes <= 0) return 0;

    int32_t win[64];
    int base_n = ctx->hist_len < 28 ? ctx->hist_len : 28;
    if (base_n > 0) memcpy(win, ctx->hist + (ctx->hist_len - base_n), (size_t)base_n * sizeof(int32_t));
    int wlen = base_n;
    nb_lane_state_t local_bd;
    if (ctx->bpdag) local_bd = ctx->bpdag_st;
    if (extra_tok >= 0) {
        win[wlen++] = extra_tok;
        if (ctx->bpdag) nb_router_step(ctx->bpdag, &local_bd, extra_tok);
    }

    int32_t chain_toks[NB_MAX_DRAFT];
    float chain_confs[NB_MAX_DRAFT];
    int32_t chain_tiers[NB_MAX_DRAFT];
    int chain_cap = max_nodes < NB_MAX_DRAFT ? max_nodes : NB_MAX_DRAFT;
    int n_chain = nb_ctx_predict(ctx, extra_tok, chain_cap, chain_toks, chain_confs, chain_tiers);

    int count = 0;
    float cum = 1.0f;
    for (int i = 0; i < n_chain && count < max_nodes; i++) {
        cum *= chain_confs[i];
        if (i > 0 && cum < min_conf) break;
        out_nodes[count].token_id = chain_toks[i];
        out_nodes[count].parent_idx = (i == 0) ? -1 : (i - 1);
        out_nodes[count].conf = cum;
        out_nodes[count].tier = (uint8_t)chain_tiers[i];
        out_nodes[count]._pad[0] = 0;
        out_nodes[count]._pad[1] = 0;
        out_nodes[count]._pad[2] = 0;
        count++;
    }

    /* Append secondary branch children from BP-DAG piped junctions (edge_rank1 != 0xFF) */
    if (ctx->bpdag && ctx->bpdag->pipe_table && ctx->bpdag->nodes && ctx->bpdag->edges &&
        count < max_nodes && wlen >= 2) {
        const nb_bpdag_t *bd = ctx->bpdag;
        const nb_portal_slot_t *bs = NULL;
        float bscale = 1.0f;
        int bme = 0, bpt = 0, be1 = 0;
        if (nb_probe_portal(bd, &local_bd, ctx->bpdag_forced_expert, win + wlen, wlen,
                            &bs, &bscale, &bme, &bpt, &be1)) {
            uint32_t u = bs->dag_node;
            int32_t cur_tok = win[wlen - 1];
            int e_pipe = (bme >= 0 && bme < NB_NUM_EXPERTS) ? bme : 12;
            int primary_len = count;
            float parent_cum = 1.0f;
            for (int step = 0; step < primary_len && u < bd->num_nodes && count < max_nodes; step++) {
                nb_node_t nd = bd->nodes[u];
                if (nd.out_deg == 0 || nd.edge_start >= bd->num_edges) break;
                uint32_t cur_cat = (cur_tok >= 0 && cur_tok < bd->vocab_size) ? (uint32_t)bd->tok_meta[cur_tok].cat_id : 0u;
                uint8_t pipe_id = (step == 0 && bs->pipe_override > 0)
                                ? (uint8_t)(bs->pipe_override & 0x0Fu)
                                : bd->meta.pipe_lut[e_pipe][cur_cat & 31u];
                uint32_t r0 = 0;
                if (nd.pipe_idx != 0xFFFFu && nd.pipe_idx < bd->num_junc_pipes) {
                    nb_pipe_entry_t pe = bd->pipe_table[(size_t)nd.pipe_idx * NB_NUM_PIPES + (pipe_id & 15u)];
                    if (pe.edge_rank0 < nd.out_deg) r0 = (uint32_t)pe.edge_rank0;
                    if (pe.edge_rank1 != 0xFFu && pe.edge_rank1 < nd.out_deg &&
                        pe.edge_rank1 != r0 && pe.conf1_q8 > 0) {
                        nb_edge_t ed1 = bd->edges[nd.edge_start + pe.edge_rank1];
                        int32_t alt_tok = nb_resolve_op(bd, &local_bd, ed1.tok_or_op & 0xFFFFFFu);
                        float alt_conf = parent_cum * ((float)pe.conf1_q8 * (1.0f / 255.0f));
                        int32_t par = (step == 0) ? -1 : (step - 1);
                        if (alt_tok >= 0 && alt_tok < bd->vocab_size && alt_conf >= min_conf &&
                            alt_tok != out_nodes[step].token_id) {
                            out_nodes[count].token_id = alt_tok;
                            out_nodes[count].parent_idx = par;
                            out_nodes[count].conf = alt_conf;
                            out_nodes[count].tier = 0;
                            out_nodes[count]._pad[0] = 0;
                            out_nodes[count]._pad[1] = 0;
                            out_nodes[count]._pad[2] = 0;
                            count++;
                        }
                    }
                }
                nb_edge_t ed0 = bd->edges[nd.edge_start + r0];
                int32_t next_tok = nb_resolve_op(bd, &local_bd, ed0.tok_or_op & 0xFFFFFFu);
                if (next_tok < 0 || next_tok >= bd->vocab_size) break;
                if (next_tok != out_nodes[step].token_id) break;
                parent_cum = out_nodes[step].conf;
                cur_tok = next_tok;
                nb_router_step(bd, &local_bd, next_tok);
                if (ed0.dst_node == 0xFFFFFFFFu) break;
                u = ed0.dst_node;
            }
        }
    }
    return count;
}
