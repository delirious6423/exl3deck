/*
 * ngram_drafter.h — Zero-Cost 32K Prompt-Lookup 3-Gram / 5-Gram Hash Index Drafter
 *
 * Indexes all prompt + generated history tokens (up to 64K tokens) in O(1) time
 * and < 2 MiB RAM. Lookups try exact 5-gram match first, then 3-gram match
 * (preferring the most recent occurrence in context), drafting up to M-1
 * continuation tokens in < 0.05 ms CPU.
 */

#ifndef NGRAM_DRAFTER_H
#define NGRAM_DRAFTER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IK2_NGRAM_MAX_HIST   65536u
#define IK2_NGRAM_TABLE_SIZE 131072u /* 1 << 17 */
#define IK2_NGRAM_TABLE_MASK (IK2_NGRAM_TABLE_SIZE - 1u)
#define IK2_NGRAM_MAX_BACK   256u
#define IK2_NGRAM_CF_BUCKETS 3u      /* 0: <8, 1: 8..23, 2: >=24 */

typedef struct {
    uint32_t *tokens;  /* [IK2_NGRAM_MAX_HIST] */
    int32_t  *head12;  /* [IK2_NGRAM_TABLE_SIZE] 12-gram hash chain */
    int32_t  *prev12;  /* [IK2_NGRAM_MAX_HIST] */
    int32_t  *head5;   /* [IK2_NGRAM_TABLE_SIZE] 5-gram hash chain */
    int32_t  *prev5;   /* [IK2_NGRAM_MAX_HIST] */
    int32_t  *head3;   /* [IK2_NGRAM_TABLE_SIZE] 3-gram hash chain */
    int32_t  *prev3;   /* [IK2_NGRAM_MAX_HIST] */
    uint32_t  len;
    int32_t   cur_q;   /* continuation cursor into tokens[] (-1 if inactive) */
    int32_t   cur_q_next; /* pending cursor from the last lookup, committed post-verify */
    /* 3-bucket counterfactual EMA expected accepted tokens (<8, 8..23, >=24) */
    float     cf_ema_acc[IK2_NGRAM_CF_BUCKETS];
    uint32_t  cf_samples[IK2_NGRAM_CF_BUCKETS];
} ik2_ngram_index_t;

int      ik2_ngram_init(ik2_ngram_index_t *idx);
void     ik2_ngram_free(ik2_ngram_index_t *idx);
void     ik2_ngram_reset(ik2_ngram_index_t *idx);
void     ik2_ngram_append(ik2_ngram_index_t *idx, uint32_t token_id);
size_t   ik2_ngram_normalize_crlf(char *buf, size_t len);
uint32_t ik2_ngram_bucket(uint32_t match_len);
void     ik2_ngram_update_cf(ik2_ngram_index_t *idx, uint32_t bucket, uint32_t accepted);
float    ik2_ngram_expected_acc(const ik2_ngram_index_t *idx, uint32_t bucket);

/*
 * Lookup continuation tokens following [..., tokens[len-2], tokens[len-1], cur_tok].
 * Checks cur_q continuation cursor first, then 12-gram chain, then 3-gram chain,
 * extending backward up to 256 tokens to pick the longest match.
 */
uint32_t ik2_ngram_lookup_cf(ik2_ngram_index_t *idx, uint32_t cur_tok,
                             uint32_t max_draft, uint32_t *out_draft,
                             uint32_t *match_len_out, uint32_t *bucket_out);
void     ik2_ngram_commit_cf(ik2_ngram_index_t *idx, int used_ngram, uint32_t n_acc);
uint32_t ik2_ngram_lookup(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                          uint32_t max_draft, uint32_t *out_draft,
                          uint32_t *match_n_out);

/* Multi-branch lookup for hybrid n-gram + DFlash2 grafted tree (returns 0..max_branches) */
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
