/*
 * bpe_tokenizer.h — Zero-dependency C11 Hugging Face tokenizer.json BPE codec
 * Target: thinkingmachines/Inkling-2-Mini (PreTrainedTokenizerFast, <|endoftext|>)
 */

#ifndef BPE_TOKENIZER_H
#define BPE_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char    *text;
    uint32_t id;
} bpe_vocab_entry_t;

typedef struct {
    uint32_t a;
    uint32_t b;
    uint32_t merged_id;
    uint32_t rank;
} bpe_merge_t;

typedef struct {
    char             **id_to_str;     /* indexed by token id [0..vocab_size-1] */
    uint32_t           vocab_size;
    uint32_t           eos_id;
    uint32_t           bos_id;
    /* Open-addressing hash table: token string -> id */
    bpe_vocab_entry_t *str_to_id;
    size_t             hash_cap;
    /* Open-addressing hash table: (a << 32 | b) -> merge rule */
    bpe_merge_t       *merge_table;
    size_t             merge_cap;
    size_t             num_merges;
    /* Added / special tokens matched verbatim before BPE splitting */
    bpe_vocab_entry_t *special_tokens;
    size_t             num_special;
    size_t             cap_special;
    bool               byte_level;    /* true for GPT-2 / Qwen / Llama ByteLevel BPE */
} bpe_tokenizer_t;

int      bpe_load_json(bpe_tokenizer_t *tok, const char *tokenizer_json_path);
void     bpe_free(bpe_tokenizer_t *tok);

/* Encode UTF-8 string into token IDs; returns number of tokens written (or <0 on error) */
int      bpe_encode(const bpe_tokenizer_t *tok, const char *text,
                    uint32_t *out_ids, size_t max_out);

/* Decode a single token ID into UTF-8 bytes; returns byte count written */
size_t   bpe_decode_token(const bpe_tokenizer_t *tok, uint32_t id,
                          char *out_buf, size_t out_cap);

/* Lookup exact token string -> id (returns UINT32_MAX if absent) */
uint32_t bpe_lookup_id(const bpe_tokenizer_t *tok, const char *s, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* BPE_TOKENIZER_H */
