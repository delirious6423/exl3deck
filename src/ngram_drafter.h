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

typedef struct {
    uint32_t *tokens; /* [IK2_NGRAM_MAX_HIST] */
    int32_t  *head5;  /* [IK2_NGRAM_TABLE_SIZE] */
    int32_t  *prev5;  /* [IK2_NGRAM_MAX_HIST] */
    int32_t  *head3;  /* [IK2_NGRAM_TABLE_SIZE] */
    int32_t  *prev3;  /* [IK2_NGRAM_MAX_HIST] */
    uint32_t  len;
} ik2_ngram_index_t;

int      ik2_ngram_init(ik2_ngram_index_t *idx);
void     ik2_ngram_free(ik2_ngram_index_t *idx);
void     ik2_ngram_reset(ik2_ngram_index_t *idx);
void     ik2_ngram_append(ik2_ngram_index_t *idx, uint32_t token_id);

/*
 * Lookup continuation tokens following [..., tokens[len-2], tokens[len-1], cur_tok].
 * Tries exact 5-gram first, then exact 3-gram (most recent match in context).
 * Writes up to max_draft tokens into out_draft and returns the count written (0 if no match).
 * If match_n_out != NULL, writes 5, 3, or 0.
 */
uint32_t ik2_ngram_lookup(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                          uint32_t max_draft, uint32_t *out_draft,
                          uint32_t *match_n_out);

#ifdef __cplusplus
}
#endif

#endif /* NGRAM_DRAFTER_H */
