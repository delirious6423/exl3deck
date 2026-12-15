/*
 * bpe_tokenizer.h — High-Throughput Zero-Dependency C11 Hugging Face tokenizer.json BPE Codec
 * Target: thinkingmachines/Inkling-2-Mini (PreTrainedTokenizerFast, 201,088 vocab)
 *
 * Optimizations:
 *   - Contiguous string & pre-decoded raw-byte arenas (eliminates 400K+ heap malloc/free calls
 *     and turns bpe_decode_token() into an O(1) memcpy without per-token UTF-8 decoding)
 *   - 256-entry special-token first-byte filter & sorted buckets (skips 128x strlen+memcmp on 99%+ bytes)
 *   - Precomputed byte_tok_id[256] lookup table (eliminates per-byte UTF-8 + hash table probes)
 *   - O(L log L) intrusive doubly-linked list + binary min-heap BPE merger (replaces O(L^2) memmove)
 *   - 4,096-slot direct-mapped pre-token word memoization cache (O(1) hit on >92% of code/prose words)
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
    uint32_t len;
} bpe_vocab_entry_t;

typedef struct {
    uint32_t a;
    uint32_t b;
    uint32_t merged_id;
    uint32_t rank;
} bpe_merge_t;

typedef struct {
    char             **id_to_str;      /* indexed by token id [0..vocab_size-1] (points into str_arena) */
    uint16_t          *id_to_len;      /* exact byte length of id_to_str[id] */
    char             **id_to_raw;      /* pre-decoded UTF-8/ByteLevel output bytes [0..vocab_size-1] */
    uint16_t          *id_to_raw_len;  /* pre-decoded byte length for O(1) bpe_decode_token */
    char              *str_arena;      /* contiguous arena for all vocab strings */
    size_t             arena_used;
    size_t             arena_cap;
    char              *raw_arena;      /* contiguous arena for pre-decoded ByteLevel bytes */
    size_t             raw_used;
    size_t             raw_cap;

    uint32_t           vocab_size;
    uint32_t           id_cap;
    uint32_t           eos_id;
    uint32_t           bos_id;
    uint32_t           byte_tok_id[256]; /* O(1) single-byte token lookup */

    /* Open-addressing hash table: token string -> id */
    bpe_vocab_entry_t *str_to_id;
    size_t             hash_cap;
    /* Open-addressing hash table: (a << 32 | b) -> merge rule */
    bpe_merge_t       *merge_table;
    size_t             merge_cap;
    size_t             num_merges;

    /* Added / special tokens with 256-entry first-byte index */
    bpe_vocab_entry_t *special_tokens;
    size_t             num_special;
    size_t             cap_special;
    uint8_t            special_first_mask[256];
    uint32_t           special_bucket_off[257];
    uint32_t          *special_sorted_idx;
    uint32_t          *byte_pair_tok;
    uint32_t          *byte_pair_rank;     /* [65536] O(1) 2-byte pair merge rank (UINT32_MAX if unmerged) */
    int16_t            special_single_ch; /* >=0 when all special tokens share 1 first byte (enables SIMD memchr) */
    uint64_t           instance_uid;      /* unique monotonic load ID preventing _Thread_local ABA memo hits */

    void              *mmap_base;
    size_t             mmap_size;
    bool               byte_level;
    bool               is_tiktoken;     /* true when loaded from .tiktoken base64-rank vocab */
} bpe_tokenizer_t;

int      bpe_load_json(bpe_tokenizer_t *tok, const char *tokenizer_json_path);
int      bpe_load_tiktoken(bpe_tokenizer_t *tok, const char *tiktoken_path,
                           const char *const *special_strs, const uint32_t *special_ids,
                           size_t num_specials);
int      bpe_load_auto(bpe_tokenizer_t *tok, const char *path_or_dir);
int      bpe_save_compiled(const bpe_tokenizer_t *tok, const char *bin_path,
                           uint64_t src_size, int64_t mtime_sec, int64_t mtime_nsec, uint64_t sample_hash);
int      bpe_load_compiled(bpe_tokenizer_t *tok, const char *bin_path,
                           uint64_t exp_size, int64_t exp_mtime_sec, int64_t exp_mtime_nsec, uint64_t exp_sample_hash);
void     bpe_free(bpe_tokenizer_t *tok);

int      bpe_encode(const bpe_tokenizer_t *tok, const char *text,
                    uint32_t *out_ids, size_t max_out);

size_t   bpe_decode_token(const bpe_tokenizer_t *tok, uint32_t id,
                          char *out_buf, size_t out_cap);

size_t   bpe_decode_batch(const bpe_tokenizer_t *tok, const uint32_t *ids,
                          size_t n_ids, char *out_buf, size_t out_cap);

uint32_t bpe_lookup_id(const bpe_tokenizer_t *tok, const char *s, size_t len);

#ifdef __cplusplus
}
#endif

#endif /* BPE_TOKENIZER_H */
