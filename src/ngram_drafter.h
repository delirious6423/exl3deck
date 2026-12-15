/*
 * ngram_drafter.h — Generalized Online Suffix Automaton (SAM) M=64 Prefix-Trie
 * Speculative Drafter & Dynamic Van Gogh (gfx1033) Multi-Horizon Controller
 *
 * Target: exl3deck (Bare-Metal RDNA 2 / gfx1033 Inference Engine on Steam Deck OLED)
 * Standard: C11 (-O2 -Wall -Wextra -std=c11)
 */

#ifndef NGRAM_DRAFTER_H
#define NGRAM_DRAFTER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* History & Generalized Suffix Automaton capacity constants */
#define IK2_NGRAM_MAX_HIST       65536u
#define IK2_NGRAM_SENTINEL       0xFFFFFFFEu
#define IK2_NGRAM_CF_BUCKETS     3u          /* 0: <8, 1: 8..23, 2: >=24 */

/* SAM state & transition bounds for N = 65536 tokens:
 *   Max states <= 2*N + 8 = 131080
 *   Max edges  <= 3*N + 8 = 196616
 *   Open-addressed generation-tagged hash table = 524288 (load factor <= 0.375) */
#define IK2_SAM_MAX_STATES       (2u * IK2_NGRAM_MAX_HIST + 8u)
#define IK2_SAM_MAX_EDGES        (3u * IK2_NGRAM_MAX_HIST + 8u)
#define IK2_SAM_HT_SIZE          524288u
#define IK2_SAM_HT_MASK          (IK2_SAM_HT_SIZE - 1u)
#define IK2_SAM_HT_MAX_LOAD      ((IK2_SAM_HT_SIZE * 3u) / 4u)

/* GPU 64-bit tree_mask (s[76:77]) speculative prefix-trie limits */
#define IK2_SAM_TREE_MAX_NODES   64u
#define IK2_SAM_TREE_MAX_LEAVES  4u

typedef struct {
    uint64_t key;   /* ((uint64_t)state << 32) | (uint64_t)tok */
    uint32_t gen;   /* active iff gen == idx->ht_gen */
    int32_t  dst;   /* destination SAM state (1 .. sam_sz-1) */
} ik2_sam_ht_slot_t;

typedef struct {
    uint32_t *tokens;           /* [IK2_NGRAM_MAX_HIST] token stream + sentinels */
    uint32_t  len;              /* number of tokens/sentinels currently in tokens[] */

    /* Online Ukkonen/Blumer Generalized Suffix Automaton state arrays */
    uint32_t *sam_len;          /* [IK2_SAM_MAX_STATES] max substring length in state u */
    int32_t  *sam_link;         /* [IK2_SAM_MAX_STATES] suffix link (-1 for root 0) */
    int32_t  *sam_first_pos;    /* [IK2_SAM_MAX_STATES] earliest endpos in tokens[] */
    int32_t  *sam_ready_pos;    /* [IK2_SAM_MAX_STATES] latest endpos p with non-sentinel tokens[p+1] */
    int32_t  *sam_alt_pos;      /* [IK2_SAM_MAX_STATES] 2nd latest endpos with distinct non-sentinel next tok */
    uint16_t *sam_occ;          /* [IK2_SAM_MAX_STATES] saturating ready occurrence count */

    /* Per-state outgoing label linked list (used for O(outdeg) state cloning) */
    int32_t  *sam_edge_head;    /* [IK2_SAM_MAX_STATES] head edge index (-1 if none) */
    uint32_t *edge_tok;         /* [IK2_SAM_MAX_EDGES]  transition token ID */
    int32_t  *edge_next;        /* [IK2_SAM_MAX_EDGES]  next edge index in state's list */

    /* Generation-tagged open-addressed transition hash table: (state, tok) -> dst */
    ik2_sam_ht_slot_t *ht;      /* [IK2_SAM_HT_SIZE] */
    uint32_t  ht_gen;           /* current generation tag (>= 1; O(1) reset) */
    uint32_t  ht_count;         /* active entries in ht[] (capped at IK2_SAM_HT_MAX_LOAD) */

    uint32_t  sam_sz;           /* allocated SAM states (1 .. IK2_SAM_MAX_STATES) */
    uint32_t  edge_sz;          /* allocated SAM edges  (0 .. IK2_SAM_MAX_EDGES) */
    int32_t   sam_last;         /* active SAM state for current segment (0 after sentinel) */
    int32_t   pending_last;     /* state whose endpos (len-1) awaits next token (-1 if sentinel/empty) */
    uint32_t  unary_run_len;    /* consecutive identical non-sentinel token count */

    /* Backward-compatible continuation cursor & 3-bucket counterfactual EMA stats */
    int32_t   cur_q;
    float     cf_ema_acc[IK2_NGRAM_CF_BUCKETS];
    uint32_t  cf_samples[IK2_NGRAM_CF_BUCKETS];
} ik2_ngram_index_t;

typedef struct {
    uint32_t num_nodes;                         /* 1..64 (node 0 is root = cur_tok) */
    uint32_t tokens[IK2_SAM_TREE_MAX_NODES];    /* token ID at each tree node */
    int32_t  parent[IK2_SAM_TREE_MAX_NODES];    /* -1 for root 0, else 0..i-1 */
    uint32_t depth[IK2_SAM_TREE_MAX_NODES];     /* 0 for root 0, depth[parent[i]] + 1 */
    uint64_t anc_mask[IK2_SAM_TREE_MAX_NODES];  /* bit j set iff node j is ancestor-or-self of node i */
    uint32_t root_match_len;                    /* initial SAM match length at root */
    uint8_t  root_has_alt;                      /* 1 iff root state has >=2 divergent next tokens */
    uint8_t  _pad[3];
} ik2_sam_tree_t;

/* Lifecycle & ingestion API */
int      ik2_ngram_init(ik2_ngram_index_t *idx);
void     ik2_ngram_free(ik2_ngram_index_t *idx);
void     ik2_ngram_reset(ik2_ngram_index_t *idx);
void     ik2_ngram_append(ik2_ngram_index_t *idx, uint32_t token_id);
void     ik2_ngram_append_sentinel(ik2_ngram_index_t *idx);
void     ik2_ngram_seed_span(ik2_ngram_index_t *idx, const uint32_t *toks, size_t n_toks);
size_t   ik2_ngram_normalize_crlf(char *buf, size_t len);

/* P1 Shadow-SAM JSON-string escape/unescape transforms (unlocks SAM lock-on inside JSON tool args!) */
size_t   ik2_ngram_json_escape_text(const char *src, size_t src_len, char *dst, size_t dst_cap);
size_t   ik2_ngram_json_unescape_text(const char *src, size_t src_len, char *dst, size_t dst_cap);

/* Direct O(1) generation-tagged SAM transition & root cursor lock-on helpers (-1 if absent) */
int32_t  sam_get_trans(const ik2_ngram_index_t *idx, int32_t state, uint32_t tok);
int32_t  ik2_ngram_query_root_state(const ik2_ngram_index_t *idx, uint32_t cur_tok, uint32_t *ml_out);

/* Counterfactual bucket scoring (drop-in compatible with inkling2_cli.c) */
uint32_t ik2_ngram_bucket(uint32_t match_len);
void     ik2_ngram_update_cf(ik2_ngram_index_t *idx, uint32_t bucket, uint32_t accepted);
float    ik2_ngram_expected_acc(const ik2_ngram_index_t *idx, uint32_t bucket);

/* Linear SAM draft lookup (Round-1 compatible API; pure read-only on cur_q) */
uint32_t ik2_ngram_lookup_cf(ik2_ngram_index_t *idx, uint32_t cur_tok,
                             uint32_t max_draft, uint32_t *out_draft,
                             uint32_t *match_len_out, uint32_t *bucket_out);
uint32_t ik2_ngram_lookup(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                          uint32_t max_draft, uint32_t *out_draft,
                          uint32_t *match_n_out);

/*
 * M=64 Hierarchical SAM Speculative Prefix-Trie Drafter.
 *
 * Walks the SAM state machine along up to 4 active frontier leaves in
 * Expected-Value priority order up to max_nodes (<= 64).
 * Returns the number of drafted speculative nodes (out_tree->num_nodes - 1).
 */
uint32_t ik2_ngram_draft_tree(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                              uint32_t max_nodes, ik2_sam_tree_t *out_tree);
uint32_t ik2_ngram_draft_tree_ex(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                                 uint32_t max_nodes, uint32_t max_leaves,
                                 ik2_sam_tree_t *out_tree);

/* Count active leaf branches in a drafted prefix trie (0 if num_nodes <= 1, else 1..63) */
uint32_t ik2_sam_tree_count_leaves(const ik2_sam_tree_t *tree);

/*
 * Populate a 65-element cost table (indexed by M in 0..64) with calibrated
 * Steam Deck OLED (Van Gogh / gfx1033) 48-visit verify latencies:
 *   M=1: 66.45 ms, M=8: 146.2 ms, M=16: 199.4 ms, M=32: 268.0 ms, M=64: 388.0 ms.
 */
void     ik2_init_vangogh_cost_ms(float out_cost_ms[IK2_SAM_TREE_MAX_NODES + 1u]);

/* Analytical expected accepted tokens (1 + E[draft_accepted]) for horizon M */
float    ik2_estimate_accepted_tokens(uint32_t M,
                                      uint32_t root_match_len,
                                      uint32_t num_tree_branches,
                                      float target_top1_prob);

/*
 * Optimal Dynamic Tree-Budget Policy for Van Gogh (gfx1033).
 *
 * Picks M_target in {1, 8, 16, 32, 64} maximizing E[accepted_tokens] / E[wall_ms].
 * If calibrated_vangogh_cost_ms is NULL, uses calibrated gfx1033 defaults.
 */
uint32_t ik2_choose_tree_budget(uint32_t root_match_len,
                                uint32_t num_tree_branches,
                                float target_top1_prob,
                                const float *calibrated_vangogh_cost_ms);


/* Round-1 Compatibility Helpers */
void     ik2_ngram_seed_tokens(ik2_ngram_index_t *idx, const uint32_t *tokens, uint32_t n_tokens);
void     ik2_ngram_commit_cf(ik2_ngram_index_t *idx, int used_ngram, uint32_t n_acc);

typedef struct {
    uint32_t tokens[32];
    uint32_t len;
    uint32_t match_len;
} ik2_ngram_branch_t;

uint32_t ik2_ngram_lookup_branches(const ik2_ngram_index_t *idx, uint32_t cur_tok,
                                   uint32_t max_draft, uint32_t max_branches,
                                   ik2_ngram_branch_t *out_branches);

/* ============================================================================
 * Wave-3: IK2SAM01 Pre-Indexed Binary SAM Snapshot & Leaf-Anchored SAM+DFlash2
 * ============================================================================ */
#define IK2_SAM_SNAP_MAGIC   "IK2SAM01"
#define IK2_SAM_SNAP_VERSION 1u

typedef struct {
    uint32_t anchor_step;    /* 1..in_draft_k where SAM match locked (0 if no relay) */
    uint32_t anchor_ml;      /* SAM match length at anchor_step */
    uint32_t repaired_slots; /* low-confidence draft slots repaired in-place by SAM */
    uint32_t extended_slots; /* new tail continuation slots appended past in_draft_k */
    float    est_extra_acc;  /* analytical expected extra accepted tokens from extension */
} ik2_sam_relay_info_t;

/* Compute a fast 64-bit fingerprint over seed_path metadata + head/tail bytes + vocab_fp */
int      ik2_ngram_file_fingerprint(const char *seed_path, uint64_t vocab_fp, uint64_t *fp_out);

/* Save / Load MAC-authenticated IK2SAM01 binary SAM snapshot (pre-commit verified) */
int      ik2_ngram_save_snapshot(const ik2_ngram_index_t *idx, const char *snap_path,
                                 uint64_t source_fingerprint);
int      ik2_ngram_load_snapshot(ik2_ngram_index_t *idx, const char *snap_path,
                                 uint64_t expected_source_fp);

/*
 * Leaf-Anchored Hybrid SAM + DFlash2 Linear Tail-Relay:
 *   Walks the SAM state machine across [cur_tok, draft_toks_io[0..in_draft_k-1]].
 *   Whenever the drafted suffix locks onto an unambiguous >=4-token (or >=8-token)
 *   historical trajectory (and passes empirical counterfactual gating):
 *     1. Optionally repairs downstream low-confidence DFlash2 slots (<0.88) in-place, and
 *     2. Appends exact linear SAM continuation tokens up to max_draft_k (stopping at
 *        sentinels/EOF or divergent short-context branch points).
 *   Returns the updated draft length (in_draft_k .. max_draft_k).
 */
uint32_t ik2_ngram_relay_linear_chain(const ik2_ngram_index_t *idx,
                                      uint32_t cur_tok,
                                      uint32_t *draft_toks_io,
                                      float    *draft_probs_io,
                                      uint32_t  in_draft_k,
                                      uint32_t  max_draft_k,
                                      bool      allow_repair,
                                      ik2_sam_relay_info_t *info_out);

/* Multi-token path branch lookup for grafting SAM continuations onto deep DFlash2 tree leaves */
uint32_t ik2_ngram_lookup_branches_seq(const ik2_ngram_index_t *idx,
                                       const uint32_t *path_toks, uint32_t path_len,
                                       uint32_t max_draft, uint32_t max_branches,
                                       ik2_ngram_branch_t *out_branches);

#ifdef __cplusplus
}
#endif

#endif /* NGRAM_DRAFTER_H */
