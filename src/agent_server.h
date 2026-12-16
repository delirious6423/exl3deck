/*
 * agent_server.h — Persistent In-VRAM Multi-Turn Agent Daemon, 8-Slot LCP
 * Turn-Boundary State Ring, OpenAI Chat/Tool Formatter, & HTTP/SSE/JSONL Server
 *
 * Target: exl3deck (grant-ai/Inkling-2-Mini-EXL3 on Steam Deck OLED / gfx1033)
 * Standard: Pure C11 (-O2 -Wall -Wextra -Werror -std=c11, zero external libs)
 */

#ifndef IK2_AGENT_SERVER_H
#define IK2_AGENT_SERVER_H

#include "agent_grammar.h"
#include "bpe_tokenizer.h"
#include "inkling2_engine.h"
#include "prefix_cache.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. 8-Slot In-VRAM Multi-Turn LCP Checkpoint Ring (`0.002 ms` Live Hit)
 * ============================================================================ */

#define IK2_TURN_RING_SLOTS     8u
#define IK2_TURN_RING_PIN_SLOTS 2u

typedef enum {
    IK2_RING_MISS            = 0, /* Cold start: 0 matching prefix tokens */
    IK2_RING_HIT_LIVE_EXACT  = 1, /* Live GPU BOs already match LCP (`0 B` copied!) */
    IK2_RING_HIT_CHECKPOINT  = 2  /* Restored sconv4 + wrapped SWA/DFlash2 from RAM slot */
} ik2_ring_hit_mode_t;

typedef struct {
    bool      in_use;
    bool      pinned;        /* Protected base System+Tools slot (up to IK2_TURN_RING_PIN_SLOTS) */
    uint32_t  n_tokens;
    uint32_t  dflash_ctx_len;
    uint64_t  last_used_tick;
    uint32_t *tokens;        /* [max_ctx] committed token IDs */
    uint8_t  *sconv_slab;    /* [sconv_bytes] 48x4 3-tap FP32 sconv4 snapshot (3.83 MB) */
    uint8_t  *swa_ring_bak;  /* Optional SWA ring backup when n_tokens > 0 (for rewind safety) */
    size_t    swa_bak_bytes;
    uint8_t  *df_ring_bak;   /* Optional DFlash2 ring backup */
    size_t    df_bak_bytes;
} ik2_turn_slot_t;

typedef struct {
    bool            initialized;
    uint32_t        max_ctx;
    uint64_t        model_fp;
    uint64_t        tick;

    /* Live committed GPU state tracker */
    uint32_t       *live_tokens;      /* [max_ctx] exact tokens currently committed in GPU BOs */
    uint32_t        live_n_tokens;
    uint32_t        live_dflash_ctx;
    uint32_t        high_water_tokens; /* Max seq_pos written to GPU BOs since full zero */
    bool            live_dirty;        /* True when decode ran fewer loop_passes than prefill (`--turbo`) */

    size_t          sconv_bytes;
    size_t          swa_total_bytes;
    size_t          df_total_bytes;
    bool            save_ring_backups; /* True when RAM headroom allows SWA+DF2 rewind snapshots */

    /* Telemetry counters */
    uint64_t        hits_live;
    uint64_t        hits_slot;
    uint64_t        misses;
    uint64_t        saved_prefill_tokens;

    ik2_turn_slot_t slots[IK2_TURN_RING_SLOTS];
} ik2_turn_ring_t;

int      ik2_turn_ring_init(ik2_turn_ring_t *ring,
                            uint32_t max_ctx,
                            const ik2_prefix_binding_t *bind,
                            bool enable_swa_rewind_backups);
void     ik2_turn_ring_free(ik2_turn_ring_t *ring);
void     ik2_turn_ring_invalidate_live(ik2_turn_ring_t *ring);

/* Record physical high-water mark `[0 .. max_seq_written)` touched by GPU verify/prefill */
void     ik2_turn_ring_note_touch(ik2_turn_ring_t *ring, uint32_t max_seq_written);

/* Mark live GPU sconv4/KV tail dirty (forces Case-2 checkpoint restore on next turn when loop_passes != prefill_passes) */
void     ik2_turn_ring_mark_live_dirty(ik2_turn_ring_t *ring);

/* Record appended tokens `[old_live .. old_live + n_added)` committed to live GPU BOs */
void     ik2_turn_ring_record_live_append(ik2_turn_ring_t *ring,
                                          const uint32_t *added_tokens,
                                          uint32_t n_added,
                                          uint32_t dflash_ctx_len);

/* Snapshot current live GPU state (`sconv4` + SWA/DF2 rings) into an LRU turn-boundary slot */
int      ik2_turn_ring_save_checkpoint(ik2_turn_ring_t *ring,
                                       const ik2_prefix_binding_t *bind);
int      ik2_turn_ring_save_checkpoint_ex(ik2_turn_ring_t *ring,
                                          const ik2_prefix_binding_t *bind,
                                          bool pin);

/*
 * Match `prompt_tokens[0 .. max_restore_tokens)` against live GPU state & saved
 * turn-boundary checkpoints. Restores the longest valid checkpoint if needed and
 * returns the restored prefix length (`0 .. max_restore_tokens`).
 */
uint32_t ik2_turn_ring_match_and_restore(ik2_turn_ring_t *ring,
                                         const uint32_t *prompt_tokens,
                                         uint32_t max_restore_tokens,
                                         const ik2_prefix_binding_t *bind,
                                         ik2_ring_hit_mode_t *mode_out,
                                         double *restore_ms_out);

/* ============================================================================
 * 2. Agent Chat/Tool Request, Streaming Callback & Structured Tool-Call Parser
 * ============================================================================ */

typedef enum {
    IK2_CHAT_FMT_AUTO      = 0,
    IK2_CHAT_FMT_CHATML    = 1, /* <|im_start|>role\n...<|im_end|> */
    IK2_CHAT_FMT_LLAMA3    = 2, /* <|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|> */
    IK2_CHAT_FMT_ROLE_TAGS = 3, /* <|system|>\n...<|user|>\n...<|assistant|>\n */
    IK2_CHAT_FMT_RAW_QA    = 4, /* Plain System/User/Assistant sections */
    IK2_CHAT_FMT_INKLING2  = 5  /* Native Inkling-2-Mini (<|message_*|><|content_*|>...<|end_message|>) */
} ik2_chat_format_t;

typedef bool (*ik2_stream_token_cb_t)(const char *utf8_piece, size_t len, void *user_ctx);

#define IK2_MAX_REQ_IMAGES 8u

typedef struct {
    const char           *prompt;             /* Formatted prompt ready for BPE encoding */
    size_t                prompt_len;
    uint32_t              max_tokens;
    float                 temperature;
    float                 top_p;
    float                 rep_penalty;
    float                 freq_penalty;
    float                 pres_penalty;
    float                 reasoning_effort;   /* [0.0 .. 0.99] Inkling-2 thinking effort (default 0.0) */
    ik2_chat_format_t     chat_fmt;           /* Active wire framing (controls <|end_message|> on response_format) */
    uint32_t              seed;

    /* Grammar / Schema / Tool constraints */
    ik2_grammar_mode_t    grammar_mode;
    const char           *json_schema_str;
    size_t                json_schema_len;
    const char           *tools_json_str;
    size_t                tools_json_len;
    ik2_tool_choice_t     tool_choice;
    char                  specific_tool[64];
    ik2_tool_envelope_t   tool_envelope;
    uint8_t               max_tools_per_turn;  /* U19: 0 = default 16 */
    bool                  promote_turn0_tools; /* U19: promote AUTO->REQUIRED on Turn-0 (no prior tool msgs) */
    bool                  compact_tool_wire;   /* U21: bijective schema-indexed compact key aliasing */
    bool                  stream_include_usage;     /* U25: stream_options.include_usage */
    bool                  stream_include_usage_set; /* U25: explicit stream_options.include_usage present */

    /* U26: Mid-stream speculative read-only tool overlap (`"x_readonly": true`) */
    char                  readonly_tools[32][64];
    uint32_t              num_readonly_tools;

    /* Stop sequences */
    ik2_stop_set_t        stops;

    /* P3 Multimodal image_url attachments (heap-allocated URI/path strings; free via ik2_agent_request_free_images) */
    char                 *image_urls[IK2_MAX_REQ_IMAGES];
    uint32_t              num_images;

    /* Optional token streaming callback (for SSE `stream: true`) */
    ik2_stream_token_cb_t stream_cb;
    void                 *stream_ctx;
} ik2_agent_request_t;

void ik2_agent_request_free_images(ik2_agent_request_t *req);

typedef struct {
    char     id[128];
    char     name[64];
    char    *arguments_json; /* Heap-allocated compact JSON string */
} ik2_parsed_tool_call_t;

typedef struct {
    char                  *text;              /* Heap-allocated final text (stop-truncated) */
    size_t                 text_len;
    uint32_t               prompt_tokens;
    uint32_t               cached_tokens;     /* Tokens skipped via Turn-Ring or Prefix-Cache */
    uint32_t               generated_tokens;
    uint32_t               grammar_forced_tokens;
    uint32_t               sam_accepted_tokens;
    uint32_t               spec_cycles;
    uint32_t               spec_drafted;
    uint32_t               spec_accepted;
    double                 prefill_ms;
    double                 ttft_ms;
    double                 decode_ms;
    double                 decode_tps;
    double                 total_ms;
    bool                   stopped_by_seq;
    bool                   hit_eos;
    bool                   logits_sane;
    ik2_ring_hit_mode_t    ring_mode;

    /* Parsed structured tool calls (if output contained tool invocation(s)) */
    uint32_t               num_tool_calls;
    ik2_parsed_tool_call_t tool_calls[16];
    uint32_t               early_readonly_dispatches; /* U26: read-only tool calls dispatched mid-SSE */
    uint8_t                memo2_tier;                /* U28: 0=miss, 1=Tier-1 skeleton, 2=Tier-2 L5-tap */
} ik2_agent_response_t;

typedef int (*ik2_agent_infer_fn)(const ik2_agent_request_t *req,
                                  ik2_agent_response_t *resp_out,
                                  void *engine_ctx);

void              ik2_agent_response_free(ik2_agent_response_t *resp);
ik2_chat_format_t ik2_agent_detect_chat_format(const bpe_tokenizer_t *tok);

/*
 * Parse an OpenAI `/v1/chat/completions` JSON request body into `ik2_agent_request_t`,
 * formatting `messages` + `tools` into a deterministic prefix-stable prompt (`*prompt_buf_out`)
 * and extracting `tools` / `response_format` / `stop` / sampling parameters.
 */
int      ik2_agent_parse_openai_request(const char *body, size_t body_len,
                                        ik2_chat_format_t chat_fmt,
                                        ik2_agent_request_t *req_out,
                                        char **prompt_buf_out,
                                        char **schema_buf_out,
                                        char **tools_buf_out,
                                        bool *want_stream_out,
                                        char *err_buf, size_t err_cap);

/* Extract structured tool call(s) from model output (`<|content_invoke_tool_json|>`, `<tool_call>`, `{"name":...}`, or `{"tool_calls":[...]}`) */
uint32_t ik2_agent_extract_tool_calls(const char *output_text, size_t len,
                                      uint32_t expected_num_tools,
                                      ik2_parsed_tool_call_t out_calls[16]);

/* Parse `reasoning_effort` level name ("none"|"minimal"|"low"|"medium"|"high"|"xhigh"|"max") or float [0.0..0.99] */
int      ik2_agent_parse_reasoning_effort(const char *val_str, float *effort_out);

/* Filter Inkling-2 framing pieces (<|content_thinking|>...<|end_message|>, <|content_text|>) during streaming decode */
bool     ik2_agent_filter_framing_piece(const char *piece, size_t plen,
                                        const ik2_stop_set_t *stops,
                                        bool *in_thinking_io,
                                        bool *stream_only_out);

/* Clean raw tool-invocation suffixes / framing tags from final response text after tool extraction */
void     ik2_agent_clean_response_text(ik2_agent_response_t *resp);

/* ============================================================================
 * 3. Persistent HTTP/1.1 (`/v1/chat/completions` + SSE) & JSONL Stdio Daemons
 * ============================================================================ */

typedef struct {
    const char           *bind_host;     /* Default "127.0.0.1" */
    uint16_t              port;          /* e.g. 8080 (0 = auto-ephemeral, written to bound_port_out) */
    const char           *model_name;    /* Default "grant-ai/Inkling-2-Mini-EXL3" */
    ik2_chat_format_t     chat_fmt;
    float                 default_reasoning_effort; /* CLI `--reasoning-effort` default when omitted in JSON */
    uint8_t               default_max_tools_per_turn;  /* U19: CLI `--max-tools-per-turn` default */
    bool                  default_promote_turn0_tools; /* U19: CLI `--promote-turn0-tools` default */
    bool                  default_compact_tool_wire;   /* U21: CLI `--compact-tool-wire` default */
    const ik2_turn_ring_t *turn_ring;    /* Optional pointer for /health telemetry */
    uint32_t              max_requests;  /* 0 = unlimited daemon; >0 exits cleanly after N requests */
    uint16_t             *bound_port_out;/* Optional output for ephemeral port tests */
    uint32_t              header_timeout_ms; /* U25: Slowloris header timeout (0 = default 3000 ms) */
    uint32_t              body_timeout_ms;   /* U25: Slowloris body idle timeout (0 = default 10000 ms) */
    uint32_t              max_conns;         /* U25: Max concurrent non-blocking HTTP conns (0 = 16) */
} ik2_http_server_cfg_t;

/* ============================================================================
 * 4. Stage 6 (U27): 1-Turn Dependency-Ordered `$ref` Multi-Tool DAG Batching
 * ============================================================================ */

#define IK2_DAG_MAX_NODES 32u

typedef struct {
    char     id[32];
    char     tool[64];
    char    *args_json;      /* Heap-allocated raw JSON arguments object */
    bool     readonly;
    uint32_t deps_mask;      /* Bitmask of upstream node indices referenced via `$<id>` */
    uint32_t level;          /* Topological wave level (0 = root, 1+ = dependent) */
} ik2_tool_dag_node_t;

typedef struct {
    uint32_t            num_nodes;
    uint32_t            num_waves;
    uint32_t            topo_order[IK2_DAG_MAX_NODES];
    ik2_tool_dag_node_t nodes[IK2_DAG_MAX_NODES];
} ik2_tool_dag_t;

typedef int (*ik2_dag_exec_fn)(const ik2_tool_dag_node_t *node,
                               const char *resolved_args_json,
                               char **result_json_out,
                               void *user_ctx);

typedef struct {
    uint32_t executed;
    uint32_t succeeded;
    uint32_t failed;
    uint32_t skipped;
    uint32_t waves_run;
    double   total_ms;
    int      node_rc[IK2_DAG_MAX_NODES];
    char    *node_results[IK2_DAG_MAX_NODES];
} ik2_dag_exec_result_t;

void ik2_tool_dag_free(ik2_tool_dag_t *dag);
void ik2_dag_exec_result_free(ik2_dag_exec_result_t *res);

/* Parse `{"dag":[{"id":"s0","tool":"...","args":{...}}, ...]}` with `$ref` dependency graph & topo sort */
int  ik2_tool_dag_parse(const char *json, size_t len,
                        ik2_tool_dag_t *dag_out,
                        char *err_buf, size_t err_cap);

/* Resolve `$s0`, `$s0.field`, `$s0.arr[0].k` references in `dag->nodes[node_idx].args_json` */
int  ik2_tool_dag_resolve_args(const ik2_tool_dag_t *dag,
                               uint32_t node_idx,
                               const char *const *node_results_json,
                               char **resolved_out);

/* Execute a validated DAG in topological wave order, resolving `$ref`s between waves */
int  ik2_tool_dag_execute(const ik2_tool_dag_t *dag,
                          ik2_dag_exec_fn exec_cb,
                          void *user_ctx,
                          ik2_dag_exec_result_t *res_out);

int      ik2_agent_http_serve(const ik2_http_server_cfg_t *cfg,
                              ik2_agent_infer_fn infer_cb,
                              void *engine_ctx);

int      ik2_agent_jsonl_serve(ik2_chat_format_t chat_fmt,
                               float default_reasoning_effort,
                               const char *model_name,
                               ik2_agent_infer_fn infer_cb,
                               void *engine_ctx);

/*
 * Deterministic CPU Mock Inference Backend (`--serve-mock`):
 *   Executes the real BPE tokenizer, `ik2_grammar_t` schema automaton,
 *   `ik2_stop_stream_t` holdback matcher, and `ik2_turn_ring_t` multi-turn LCP
 *   ring on deterministic synthetic logits so full end-to-end agent tool-calling,
 *   SSE streaming, and call summarization pipelines can be tested without `/dev/dri`.
 */
typedef struct {
    const bpe_tokenizer_t *tok;
    ik2_turn_ring_t       *turn_ring;
    ik2_prefix_binding_t  *dummy_bind;
} ik2_mock_engine_t;

int      ik2_agent_mock_infer(const ik2_agent_request_t *req,
                              ik2_agent_response_t *resp_out,
                              void *engine_ctx);

#ifdef __cplusplus
}
#endif

#endif /* IK2_AGENT_SERVER_H */
