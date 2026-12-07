/*
 * ngram_drafter.h — Online Ukkonen/Blumer Suffix Automaton (SAM) Co-Drafter & Workspace Seeder
 *
 * Implements a mathematically complete O(1)-amortized Online Suffix Automaton over 32-bit
 * token IDs (<= 2N-1 states, <= 3N-4 edges by Blumer et al. 1985, < 10 MiB host RAM, +0 B GPU GTT):
 *   - O(1) open-addressed transition lookup + per-state adjacency list for exact state cloning
 *   - Arbitrary-length Maximal Exact Match (2..65535 tokens) with zero 64-hop collision cap
 *   - Branch-entropy occurrence tracking (`sam_occ` + `sam_alt_pos`) for unique 2-gram symbol
 *     drafting and O(1) multi-branch tree grafting (`ik2_ngram_lookup_branches`)
 *   - Workspace/file corpus pre-seeding (`ik2_ngram_seed_tokens`) with sentinel boundary isolation
 */

#ifndef NGRAM_DRAFTER_H
#define NGRAM_DRAFTER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IK2_NGRAM_MAX_HIST   65536u
#define IK2_NGRAM_SAM_STATES (2u * IK2_NGRAM_MAX_HIST + 8u)
#define IK2_NGRAM_MAX_EDGES  (3u * IK2_NGRAM_MAX_HIST + 64u)
#define IK2_NGRAM_TRANS_CAP  524288u /* 1 << 19 (< 40% load factor for 196K max SAM edges!) */
#define IK2_NGRAM_TRANS_MASK (IK2_NGRAM_TRANS_CAP - 1u)
#define IK2_NGRAM_TABLE_SIZE 131072u
#define IK2_NGRAM_TABLE_MASK (IK2_NGRAM_TABLE_SIZE - 1u)
#define IK2_NGRAM_MAX_BACK   256u
#define IK2_NGRAM_CF_BUCKETS 3u      /* 0: <8, 1: 8..23, 2: >=24 */
#define IK2_NGRAM_SENTINEL   0xFFFFFFFEu

typedef struct {
    uint32_t *tokens;        /* [IK2_NGRAM_MAX_HIST] full token stream */
    /* Online Suffix Automaton state tables */
    uint32_t *sam_len;       /* [IK2_NGRAM_SAM_STATES] max substring length in equivalence class */
    int32_t  *sam_link;      /* [IK2_NGRAM_SAM_STATES] suffix link */
    int32_t  *sam_first_pos; /* [IK2_NGRAM_SAM_STATES] canonical first endpos */
    int32_t  *sam_ready_pos; /* [IK2_NGRAM_SAM_STATES] most recent endpos with valid next token */
    int32_t  *sam_alt_pos;   /* [IK2_NGRAM_SAM_STATES] 2nd distinct-continuation endpos for tree grafting */
    uint16_t *sam_occ;       /* [IK2_NGRAM_SAM_STATES] saturating occurrence count */
    int32_t  *sam_edge_head; /* [IK2_NGRAM_SAM_STATES] head of outgoing token list for exact SAM cloning */
    uint32_t *edge_tok;      /* [IK2_NGRAM_MAX_EDGES] outgoing transition token_id */
    int32_t  *edge_next;     /* [IK2_NGRAM_MAX_EDGES] next outgoing edge index */
    uint32_t  num_edges;

    /* Generation-tagged open-addressed transition hash table (O(1) lookup + O(1) reset!) */
    uint64_t *trans_key;     /* [IK2_NGRAM_TRANS_CAP] ((uint64_t)state << 32) | tok */
    int32_t  *trans_val;     /* [IK2_NGRAM_TRANS_CAP] target state */
    uint16_t *trans_gen;     /* [IK2_NGRAM_TRANS_CAP] active generation tag */
    uint16_t  cur_gen;
    uint32_t  sam_sz;
    int32_t   sam_last;

    uint32_t  len;
    int32_t   cur_q;         /* O(1) verbatim continuation cursor (-1 if inactive) */
    int32_t   cur_q_next;    /* pending cursor committed post-verify */
    /* 3-bucket counterfactual EMA expected accepted tokens (<8, 8..23, >=24) */
    float     cf_ema_acc[IK2_NGRAM_CF_BUCKETS];
    uint32_t  cf_samples[IK2_NGRAM_CF_BUCKETS];
} ik2_ngram_index_t;

int      ik2_ngram_init(ik2_ngram_index_t *idx);
void     ik2_ngram_free(ik2_ngram_index_t *idx);
void     ik2_ngram_reset(ik2_ngram_index_t *idx);
void     ik2_ngram_append(ik2_ngram_index_t *idx, uint32_t token_id);
void     ik2_ngram_seed_tokens(ik2_ngram_index_t *idx, const uint32_t *tokens, uint32_t n_tokens);
size_t   ik2_ngram_normalize_crlf(char *buf, size_t len);
uint32_t ik2_ngram_bucket(uint32_t match_len);
void     ik2_ngram_update_cf(ik2_ngram_index_t *idx, uint32_t bucket, uint32_t accepted);
float    ik2_ngram_expected_acc(const ik2_ngram_index_t *idx, uint32_t bucket);

uint32_t ik2_ngram_lookup_cf(ik2_ngram_index_t *idx, uint32_t cur_tok,
                             uint32_t max_draft, uint32_t *out_draft,
                             uint32_t *match_len_out, uint32_t *bucket_out);
void     ik2_ngram_commit_cf(ik2_ngram_index_t *idx, int used_ngram, uint32_t n_acc);
uint32_t ik2_ngram_lookup(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                          uint32_t max_draft, uint32_t *out_draft,
                          uint32_t *match_n_out);

typedef struct {
    uint32_t tokens[32];
    uint32_t len;
    uint32_t match_len;
} ik2_ngram_branch_t;

uint32_t ik2_ngram_lookup_branches(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                                   uint32_t max_draft, uint32_t max_branches,
                                   ik2_ngram_branch_t *out_branches);

#ifdef __cplusplus
}
#endif

#endif /* NGRAM_DRAFTER_H */
