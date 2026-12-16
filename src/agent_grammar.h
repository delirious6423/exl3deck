/*
 * agent_grammar.h — Bare-Metal Zero-Dependency Pushdown JSON-Schema & Tool-Call
 * Automaton, Schema-Forced Speculative Co-Drafter, and Streaming Stop Matcher
 *
 * Target: exl3deck (grant-ai/Inkling-2-Mini-EXL3 on Steam Deck OLED / gfx1033)
 * Standard: Pure C11 (-O2 -Wall -Wextra -Werror -std=c11, zero external libs)
 *
 * Capabilities:
 *   1. RFC-8259 JSON Object & JSON-Schema / OpenAI `tools` Pushdown Automaton:
 *      - Supports object (properties, required, additionalProperties), array
 *        (items, minItems, maxItems), string (enum, maxLength, strict UTF-8),
 *        integer, number, boolean, null, and dependent OpenAI tool dispatch
 *        (`{"name": "<fn>", "arguments": <fn_schema>}`, `<tool_call>` envelopes,
 *        multi-call `{"tool_calls": [...]}`, and `tool_choice: "auto"`).
 *   2. Pre-Indexed 256-Bucket First-Byte Token Index + Safe-String Bitset:
 *      - O(1) (<50 ns) validation of GPU `logits_topk_stats_m` top-1/top-16
 *        candidates (zero 804 KiB USWC logit buffer scan on >98% of steps).
 *      - Bucketed valid-first-byte fallback mask (~18 us across V=201,088).
 *   3. Schema-Forced Speculative Co-Drafter:
 *      - Priority-0 entropy-0 multi-token schema burst drafting (BPE-boundary-safe).
 *      - DFlash2 `df2_selector_top16` candidate filtering + linear chain tail
 *        splicing across required JSON keys/enums (100% target verify parity).
 *   4. Multi-Pattern Streaming Stop-Sequence Matcher (`ik2_stop_stream_t`):
 *      - Up to 8 arbitrary UTF-8 stop strings with exact partial-prefix holdback
 *        and mid-token / mid-speculative-tree truncation.
 */

#ifndef IK2_AGENT_GRAMMAR_H
#define IK2_AGENT_GRAMMAR_H

#include "bpe_tokenizer.h"
#include "inkling2_forward.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Multi-Pattern Streaming Stop-Sequence Matcher
 * ============================================================================ */

#define IK2_MAX_STOP_SEQS     8u
#define IK2_MAX_STOP_LEN     64u
#define IK2_STOP_HOLD_CAP   512u

typedef struct {
    uint32_t count;
    char     seqs[IK2_MAX_STOP_SEQS][IK2_MAX_STOP_LEN];
    uint16_t lens[IK2_MAX_STOP_SEQS];
    uint16_t max_len;
} ik2_stop_set_t;

typedef struct {
    const ik2_stop_set_t *set;
    char                  hold[IK2_STOP_HOLD_CAP];
    size_t                hold_len;
    bool                  triggered;
    int                   matched_idx;
} ik2_stop_stream_t;

void     ik2_stop_set_init(ik2_stop_set_t *set);
int      ik2_stop_set_add(ik2_stop_set_t *set, const char *seq, size_t len);
uint64_t ik2_stop_set_hash(const ik2_stop_set_t *set);

void     ik2_stop_stream_init(ik2_stop_stream_t *st, const ik2_stop_set_t *set);

/*
 * Feed newly decoded token bytes into the streaming stop matcher.
 * Writes safe non-stop prefix bytes into `emit_buf` (`*emit_len_out`), holds back
 * any suffix that is a proper prefix of a stop sequence, and sets `st->triggered`
 * immediately upon full match (truncating the stop sequence and any trailing bytes).
 * Returns true iff a stop sequence was matched on this push.
 */
bool     ik2_stop_stream_push(ik2_stop_stream_t *st,
                              const char *piece, size_t piece_len,
                              char *emit_buf, size_t emit_cap,
                              size_t *emit_len_out);

/* Flush any held-back partial prefix bytes at normal EOS / max_tokens end */
size_t   ik2_stop_stream_flush(ik2_stop_stream_t *st,
                               char *emit_buf, size_t emit_cap);

/* ============================================================================
 * 2. Pushdown JSON-Schema & OpenAI Tool-Call Automaton
 * ============================================================================ */

#define IK2_SCHEMA_ARENA_BYTES 65536u
#define IK2_SCHEMA_MAX_NODES    512u
#define IK2_SCHEMA_MAX_PROPS     32u
#define IK2_SCHEMA_MAX_ENUMS     32u
#define IK2_SCHEMA_MAX_TOOLS    128u
#define IK2_SCHEMA_MAX_BRANCHES  16u
#define IK2_SCHEMA_KEY_CAP       64u
#define IK2_SCHEMA_ENUM_CAP      96u
#define IK2_GRAMMAR_MAX_DEPTH    14u
#define IK2_FORCED_SPAN_MAX      64u
#define IK2_FORCED_SPAN_DP4A_MIN 12u

typedef enum {
    IK2_GRAMMAR_NONE        = 0,
    IK2_GRAMMAR_JSON_OBJECT = 1,
    IK2_GRAMMAR_SCHEMA      = 2
} ik2_grammar_mode_t;

typedef enum {
    IK2_TOOL_CHOICE_AUTO     = 0, /* Natural prose OR valid tool call */
    IK2_TOOL_CHOICE_REQUIRED = 1, /* Must emit valid tool call */
    IK2_TOOL_CHOICE_NONE     = 2, /* Plain text only */
    IK2_TOOL_CHOICE_SPECIFIC = 3  /* Must emit named tool */
} ik2_tool_choice_t;

typedef enum {
    IK2_TOOL_ENV_PURE_JSON   = 0, /* {"name": "...", "arguments": {...}} */
    IK2_TOOL_ENV_XML_TAG     = 1, /* <tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call> */
    IK2_TOOL_ENV_MULTI_JSON  = 2, /* {"tool_calls": [{"name": "...", "arguments": {...}}, ...]} */
    IK2_TOOL_ENV_INKLING2    = 3  /* <fn><|content_invoke_tool_json|>{"name":"<fn>","args":{...}}<|end_message|> */
} ik2_tool_envelope_t;

typedef enum {
    IK2_WS_STYLE_AUTO    = 0, /* Allows compact or spaced; learns from first ':' / ',' */
    IK2_WS_STYLE_COMPACT = 1, /* Prefers ":" and "," in co-drafter */
    IK2_WS_STYLE_SPACED  = 2  /* Prefers ": " and ", " in co-drafter */
} ik2_ws_style_t;

typedef enum {
    IK2_SCH_ANY           = 0,
    IK2_SCH_OBJECT        = 1,
    IK2_SCH_ARRAY         = 2,
    IK2_SCH_STRING        = 3,
    IK2_SCH_INTEGER       = 4,
    IK2_SCH_NUMBER        = 5,
    IK2_SCH_BOOLEAN       = 6,
    IK2_SCH_NULL          = 7,
    IK2_SCH_TOOL_DISPATCH = 8,
    IK2_SCH_MULTI_WRAP    = 9,
    IK2_SCH_UNION         = 10
} ik2_schema_type_t;

typedef struct {
    uint32_t name_off;          /* Arena offset to NUL-terminated JSON-escaped wire key */
    uint16_t name_len;
    uint16_t child_node;
    uint8_t  required;
    uint8_t  pad[3];
    uint32_t orig_name_off;     /* Arena offset to original schema key (U21 compact wire) */
    uint16_t orig_name_len;
    uint16_t pad2;
} ik2_schema_prop_t;

typedef struct {
    uint32_t val_off;           /* Arena offset to NUL-terminated literal bytes */
    uint16_t len;
    uint8_t  is_raw_json;       /* 0 = quoted JSON string inner bytes, 1 = raw JSON literal (num/bool/null) */
    uint8_t  pad;
} ik2_schema_enum_t;

typedef struct {
    uint32_t name_off;          /* Arena offset to NUL-terminated JSON-escaped function name */
    uint16_t name_len;
    uint16_t params_node;       /* Schema node for "arguments" object */
} ik2_schema_tool_t;

typedef struct {
    uint8_t  type;              /* ik2_schema_type_t */
    uint8_t  nullable;          /* True when union type allows "null" */
    uint8_t  additional_props;  /* OBJECT: allow unknown keys */
    uint8_t  flags;             /* bit0=has_raw_enum, bit1=has_str_enum */
    /* OBJECT (or UNION: n_props = n_branches, props_off -> uint16_t[n_branches]) */
    uint16_t n_props;
    uint16_t item_node;         /* ARRAY item node */
    uint32_t props_off;         /* Arena offset to ik2_schema_prop_t[n_props] or uint16_t[n_branches] */
    uint32_t req_mask;          /* bit i set iff props[i].required */
    /* ARRAY */
    uint16_t min_items;
    uint16_t max_items;
    /* STRING / RAW ENUM */
    uint16_t n_enums;
    uint16_t max_str_len;
    uint32_t enums_off;         /* Arena offset to ik2_schema_enum_t[n_enums] */
} ik2_schema_node_t;

/* Compact POD stack frame (16 bytes) -> entire PDA state is ~248 bytes (value-copyable!) */
typedef struct {
    uint16_t schema_node;
    uint8_t  phase;
    uint8_t  prop_cursor;   /* Next allowed property index in canonical object order */
    uint32_t cand_mask;     /* Bitmask of matching properties / enums / tools */
    uint32_t seen_mask;     /* Bitmask of emitted properties (for arbitrary-key fallback) */
    uint16_t match_pos;     /* Byte cursor inside key/enum/literal or array item count */
    uint16_t str_len;       /* Current string length or selected tool index */
} ik2_gframe_t;

typedef struct {
    uint8_t      mode;          /* ik2_grammar_mode_t */
    uint8_t      free_text;     /* 1 when tool_choice=auto committed to plain natural prose */
    uint8_t      root_done;     /* 1 once root JSON / tool envelope closed */
    uint8_t      ws_run;        /* Consecutive structural whitespace count (capped <= 5) */
    uint8_t      utf8_rem;      /* Expected UTF-8 continuation bytes inside string (0..3) */
    uint8_t      utf8_constraint;/* 0=any cont, 1=0xA0..0xBF, 2=0x80..0x9F, 3=0x90..0xBF, 4=0x80..0x8F */
    uint8_t      env_phase;     /* 0=prefix, 1=json_body, 2=suffix, 3=done, 10..14=Inkling-2 native */
    uint8_t      env_pos;       /* Byte offset in envelope prefix/suffix */
    int8_t       sp;            /* Stack pointer: -1 when empty, 0..IK2_GRAMMAR_MAX_DEPTH-1 */
    uint8_t      end_msg_done;  /* 1 once <|end_message|> closed root JSON/text/tool message */
    uint8_t      n_calls_done;  /* Count of completed tool calls in turn (0..16) */
    uint8_t      head_tool_idx; /* Tool index matched by Inkling-2 <fn_name> header (0xFF if unset) */
    uint8_t      saw_free_text; /* 1 once <|content_text|> opened (prevents infinite text loops) */
    uint8_t      has_text_byte; /* 1 once >=1 non-empty byte emitted inside <|content_text|> */
    ik2_gframe_t stack[IK2_GRAMMAR_MAX_DEPTH];
} ik2_grammar_state_t;

_Static_assert(sizeof(ik2_grammar_state_t) <= 248u, "ik2_grammar_state_t must stay <= 248 B for stack-cloned forced spans");

typedef struct {
    ik2_grammar_mode_t  mode;
    bool                is_tool_grammar;
    ik2_tool_choice_t   tool_choice;
    ik2_tool_envelope_t envelope;
    ik2_ws_style_t      ws_style;
    bool                allow_ink2_end_msg; /* True ONLY when prompt uses IK2_CHAT_FMT_INKLING2 / IK2_TOOL_ENV_INKLING2 */
    uint8_t             max_tools_per_turn; /* U19: 0 = default 16; caps multi-tool calls per turn */
    bool                compact_tool_wire;  /* U21: true when schema keys are bijectively aliased to k0..kN */

    /* U18: Single 64 KiB pre-allocated dynamic AST arena (nodes, props, enums, tools, strings) */
    uint8_t            *arena;
    uint32_t            arena_used;
    uint32_t            arena_cap;

    uint16_t            num_nodes;
    uint16_t            root_node;
    ik2_schema_node_t  *nodes;              /* Points inside `arena` [IK2_SCHEMA_MAX_NODES] */

    uint16_t            num_tools;
    int16_t             forced_tool_idx;
    ik2_schema_tool_t  *tools;              /* Points inside `arena` [IK2_SCHEMA_MAX_TOOLS] */
    uint16_t           *tool_sorted;        /* Points inside `arena` [IK2_SCHEMA_MAX_TOOLS], sorted by name */

    char                env_prefix[32];
    uint8_t             env_prefix_len;
    char                env_suffix[32];
    uint8_t             env_suffix_len;

    uint64_t            schema_hash;

    /* Pre-indexed Vocabulary Acceleration Tables (bound to active BPE + shortlist) */
    const bpe_tokenizer_t *tok;
    const uint32_t        *shortlist_ids;
    uint32_t               shortlist_sz;
    bool                   use_shortlist;
    uint32_t               eff_vocab;
    uint32_t               eos_col;             /* Column index of tok->eos_id (UINT32_MAX if unmapped) */
    uint32_t               tok_msg_model_id;    /* <|message_model|> token ID (UINT32_MAX if absent) */
    uint32_t               tok_content_text_id; /* <|content_text|> token ID */
    uint32_t               tok_end_msg_id;      /* <|end_message|> token ID */
    uint32_t               tok_invoke_json_id;  /* <|content_invoke_tool_json|> token ID */
    uint32_t               col_msg_model;       /* Active logit column of <|message_model|> */
    uint32_t               col_content_text;    /* Active logit column of <|content_text|> */
    uint32_t               col_end_msg;         /* Active logit column of <|end_message|> */
    uint32_t               col_invoke_json;     /* Active logit column of <|content_invoke_tool_json|> */

    uint32_t               bucket_off[257]; /* 256 first-byte buckets into bucket_cols[] */
    uint32_t              *bucket_cols;     /* [eff_vocab] columns grouped by raw[0] */
    uint32_t              *empty_cols;      /* Columns with raw_len == 0 (e.g. special/EOS) */
    uint32_t               num_empty_cols;
    uint64_t              *safe_str_bits;   /* [eff_vocab / 64 + 1] 1 iff pure safe UTF-8 JSON string bytes */
    uint8_t               *safe_str_cp_len; /* [eff_vocab] exact Unicode codepoint count for safe_str_bits cols */
    const uint32_t        *aux_shortlist_ids; /* Optional static 32K shortlist even when !use_shortlist */
    uint32_t               aux_shortlist_sz;
    uint64_t              *in_shortlist_bits; /* [vocab_size / 64 + 1] 1 iff tok_id in aux_shortlist_ids */
} ik2_grammar_t;

/* Inline 64 KiB Arena Accessors (zero bounds overhead on hot PDA paths) */
static inline const ik2_schema_prop_t *ik2_grammar_props(const ik2_grammar_t *g, const ik2_schema_node_t *n) {
    return (g && g->arena && n && n->props_off) ? (const ik2_schema_prop_t *)(g->arena + n->props_off) : NULL;
}
static inline const ik2_schema_enum_t *ik2_grammar_enums(const ik2_grammar_t *g, const ik2_schema_node_t *n) {
    return (g && g->arena && n && n->enums_off) ? (const ik2_schema_enum_t *)(g->arena + n->enums_off) : NULL;
}
static inline const uint16_t *ik2_grammar_union_branches(const ik2_grammar_t *g, const ik2_schema_node_t *n) {
    return (g && g->arena && n && n->props_off) ? (const uint16_t *)(g->arena + n->props_off) : NULL;
}
static inline const char *ik2_grammar_str(const ik2_grammar_t *g, uint32_t off) {
    return (g && g->arena && off) ? (const char *)(g->arena + off) : "";
}
static inline const char *ik2_grammar_prop_name(const ik2_grammar_t *g, const ik2_schema_prop_t *pr) {
    return (g && g->arena && pr && pr->name_off) ? (const char *)(g->arena + pr->name_off) : "";
}
static inline const char *ik2_grammar_prop_orig_name(const ik2_grammar_t *g, const ik2_schema_prop_t *pr) {
    return (g && g->arena && pr && pr->orig_name_off) ? (const char *)(g->arena + pr->orig_name_off) : ik2_grammar_prop_name(g, pr);
}
static inline const char *ik2_grammar_enum_val(const ik2_grammar_t *g, const ik2_schema_enum_t *en) {
    return (g && g->arena && en && en->val_off) ? (const char *)(g->arena + en->val_off) : "";
}
static inline const char *ik2_grammar_tool_name(const ik2_grammar_t *g, const ik2_schema_tool_t *tl) {
    return (g && g->arena && tl && tl->name_off) ? (const char *)(g->arena + tl->name_off) : "";
}

/* Initialization & Compilation */
void     ik2_grammar_init_none(ik2_grammar_t *g);
int      ik2_grammar_init_json_object(ik2_grammar_t *g);
int      ik2_grammar_init_json_schema(ik2_grammar_t *g,
                                      const char *schema_json, size_t len,
                                      char *err_buf, size_t err_cap);
int      ik2_grammar_init_openai_tools(ik2_grammar_t *g,
                                       const char *tools_json, size_t len,
                                       ik2_tool_choice_t choice,
                                       const char *specific_tool_name,
                                       ik2_tool_envelope_t env,
                                       char *err_buf, size_t err_cap);
int      ik2_grammar_bind_vocab(ik2_grammar_t *g,
                                const bpe_tokenizer_t *tok,
                                const uint32_t *shortlist_ids,
                                uint32_t shortlist_sz,
                                bool use_shortlist);
void     ik2_grammar_free(ik2_grammar_t *g);

/* U19: Configure per-turn multi-tool call cap (0 = default 16) */
void     ik2_grammar_set_max_tools_per_turn(ik2_grammar_t *g, uint8_t max_tools);

/* U21: Bijective schema-indexed compact tool wire aliasing (k0..kN <-> original keys) */
int      ik2_grammar_enable_compact_tool_wire(ik2_grammar_t *g);
int      ik2_grammar_dealias_tool_args(const ik2_grammar_t *g,
                                       const char *tool_name,
                                       const char *wire_args_json, size_t wire_len,
                                       char *out_buf, size_t out_cap,
                                       size_t *out_len);
int      ik2_grammar_alias_tools_json(const ik2_grammar_t *g,
                                      const char *tools_json, size_t tools_len,
                                      char *out_buf, size_t out_cap,
                                      size_t *out_len);

/* State Machine Operations */
void     ik2_grammar_reset_state(const ik2_grammar_t *g, ik2_grammar_state_t *st);
uint64_t ik2_grammar_fingerprint(const ik2_grammar_t *g);
bool     ik2_grammar_is_active(const ik2_grammar_t *g);
bool     ik2_grammar_is_complete(const ik2_grammar_t *g, const ik2_grammar_state_t *st);

bool     ik2_grammar_advance_byte(const ik2_grammar_t *g,
                                  ik2_grammar_state_t *st,
                                  uint8_t byte);
bool     ik2_grammar_advance_bytes(const ik2_grammar_t *g,
                                   ik2_grammar_state_t *st,
                                   const char *bytes, size_t len);
bool     ik2_grammar_accepts_token(const ik2_grammar_t *g,
                                   const ik2_grammar_state_t *st,
                                   uint32_t tok_id,
                                   ik2_grammar_state_t *next_st_out);
bool     ik2_grammar_accepts_col(const ik2_grammar_t *g,
                                 const ik2_grammar_state_t *st,
                                 uint32_t col,
                                 ik2_grammar_state_t *next_st_out);
void     ik2_grammar_observe_token(ik2_grammar_t *g,
                                   const ik2_grammar_state_t *prev_st,
                                   uint32_t tok_id,
                                   ik2_grammar_state_t *st_io);

/* Fast Constrained Sampling & Masking */
uint32_t ik2_grammar_argmax_fast(const ik2_grammar_t *g,
                                 const ik2_grammar_state_t *st,
                                 const float *logits_row,
                                 uint32_t eff_vocab,
                                 const ik2_logits_stats_t *gpu_st,
                                 bool has_penalties);

/* Masks schema-illegal columns to -1e30f; returns count of surviving valid columns */
uint32_t ik2_grammar_mask_logits(const ik2_grammar_t *g,
                                 const ik2_grammar_state_t *st,
                                 float *logits_rw,
                                 uint32_t eff_vocab);

/* Pillar 2A Lossless Dynamic Grammar-Shortlist Fast Path:
 *   - `ik2_grammar_is_closed_state`: O(1) gate identifying structural/key/enum/tool/number/bool/control states.
 *   - `ik2_grammar_extract_legal_ids`: extracts exact sorted ascending list of ALL legal token IDs when <= max_ids.
 *   - `ik2_grammar_all_legal_in_shortlist`: verifies 100% of legal tokens lie inside static 32K aux_shortlist_ids.
 *   - `ik2_grammar_argmax_subset` / `ik2_grammar_mask_subset`: exact argmax/masking over a dynamic shortlist row. */
bool     ik2_grammar_is_closed_state(const ik2_grammar_t *g,
                                     const ik2_grammar_state_t *st);
bool     ik2_grammar_all_legal_in_shortlist(const ik2_grammar_t *g,
                                            const ik2_grammar_state_t *st);
bool     ik2_grammar_extract_legal_ids(const ik2_grammar_t *g,
                                       const ik2_grammar_state_t *st,
                                       uint32_t *out_ids,
                                       uint32_t max_ids,
                                       uint32_t *out_count);
uint32_t ik2_grammar_argmax_subset(const ik2_grammar_t *g,
                                   const ik2_grammar_state_t *st,
                                   const float *logits_row,
                                   const uint32_t *subset_ids,
                                   uint32_t subset_valid,
                                   uint32_t subset_stride,
                                   const ik2_logits_stats_t *gpu_st,
                                   bool has_penalties);
uint32_t ik2_grammar_mask_subset(const ik2_grammar_t *g,
                                 const ik2_grammar_state_t *st,
                                 float *logits_rw,
                                 const uint32_t *subset_ids,
                                 uint32_t subset_valid,
                                 uint32_t subset_stride);

/* ============================================================================
 * 3. Schema-Forced Speculative Co-Drafter & DFlash2 Candidate Filter
 * ============================================================================ */

/*
 * Priority-0 Entropy-0 Schema Burst Drafter:
 *   When the pushdown automaton forces a deterministic multi-byte structural
 *   prefix from `st` (e.g. `{"name": "calendar_create_event", "arguments": {"title":`
 *   or `", "action_items": [{"owner":`), encodes the BPE-boundary-safe token span
 *   directly in <3 us without launching a DFlash2 GPU draft pass!
 *   Returns number of forced tokens written to `out_tok_ids` (0 if open choice).
 */
uint32_t ik2_grammar_draft_forced(const ik2_grammar_t *g,
                                  const ik2_grammar_state_t *st,
                                  uint32_t max_draft,
                                  uint32_t *out_tok_ids);

/*
 * U20 Bulk-dp4a Forced-Grammar Span Drafter:
 *   Rolls deterministic entropy-0 structural/key/const/enum/envelope tokens up to
 *   `max_tokens` (<= 64) on a 248 B stack clone of `st`. Returns exact count of
 *   certified BPE-boundary-safe tokens written to `out_tok_ids`, and optionally
 *   outputs the post-span PDA state `end_st_out` and completion flag `hits_complete_out`.
 */
uint32_t ik2_grammar_draft_forced_span(const ik2_grammar_t *g,
                                       const ik2_grammar_state_t *st,
                                       uint32_t max_tokens,
                                       uint32_t *out_tok_ids,
                                       ik2_grammar_state_t *end_st_out,
                                       bool *hits_complete_out);

/*
 * Filters DFlash2's top-16 candidate tokens against `st` so DFlash2 never drafts
 * a schema-illegal token into a chain or speculative tree. If none of the 16
 * candidates is legal, substitutes the highest-logit legal token from `raw_logits_row`.
 */
void     ik2_grammar_filter_top16(const ik2_grammar_t *g,
                                  const ik2_grammar_state_t *st,
                                  uint32_t cand_toks[16],
                                  float    cand_scores[16],
                                  float    cand_lps[16],
                                  const float *raw_logits_row,
                                  uint32_t df_scan_vocab,
                                  const uint32_t *df_shortlist_ids,
                                  uint32_t df_shortlist_sz,
                                  bool     df_use_shortlist);

/*
 * Linear Chain Schema Validator & Tail Splicer:
 *   Walks DFlash2's proposed linear chain `[draft_toks_io[0 .. in_draft_k-1]]` from
 *   `after_cur_st` (state AFTER accepting `cur_tok`):
 *     1. Truncates/replaces any schema-illegal token with deterministic forced tokens.
 *     2. Whenever the chain reaches a deterministic schema transition (e.g. closing `"`
 *        of a field value), appends forced tokens (e.g. `", "next_field":`) up to `max_draft_k`!
 *   Returns updated linear chain length `out_k` (0 .. max_draft_k).
 */
uint32_t ik2_grammar_splice_linear_chain(const ik2_grammar_t *g,
                                         const ik2_grammar_state_t *after_cur_st,
                                         uint32_t *draft_toks_io,
                                         float    *draft_probs_io,
                                         uint32_t  in_draft_k,
                                         uint32_t  max_draft_k,
                                         uint32_t *spliced_extra_out);

#ifdef __cplusplus
}
#endif

#endif /* IK2_AGENT_GRAMMAR_H */
