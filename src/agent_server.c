/*
 * agent_server.c — Persistent In-VRAM Multi-Turn Agent Daemon, 8-Slot LCP
 * Turn-Boundary State Ring, OpenAI Chat/Tool Formatter, & HTTP/SSE/JSONL Server
 *
 * Standard: Pure C11 (-O2 -Wall -Wextra -Werror -std=c11, POSIX sockets only)
 */

#define _POSIX_C_SOURCE 200809L
#include "agent_server.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static double as_wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* ============================================================================
 * 1. 8-Slot In-VRAM Multi-Turn LCP Checkpoint Ring
 * ============================================================================ */

static size_t as_compute_sconv_bytes(void) {
    /* Per virtual layer: attn(3*2304*4) + mlp(3*2304*4) + k(3*1024*4) + v(3*1024*4) = 79,872 B */
    size_t per_vl = (3u * IK2_HIDDEN_DIM * sizeof(float)) * 2u +
                    (3u * 1024u * sizeof(float)) * 2u;
    return (size_t)IK2_NUM_VIRT_LAYERS * per_vl;
}

static size_t as_compute_swa_slot_bytes(const ik2_prefix_binding_t *bind, uint32_t n_slots) {
    if (!bind || n_slots == 0u) return 0u;
    size_t total = 0u;
    for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        if (bind->vl[vl].is_full_attn || bind->vl[vl].kv_cap == 0u) continue;
        uint32_t cap = bind->vl[vl].kv_cap;
        uint32_t keep = (n_slots < cap) ? n_slots : cap;
        /* K[8, cap, 128] (1B) + V[8, cap, 128] (1B) + scale[8, cap, 2] (8B) = 8 * (256 + 8) = 2112 B/slot */
        total += (size_t)keep * (size_t)IK2_KV_HEADS * (128u * 2u + 2u * sizeof(float));
    }
    return total;
}

static size_t as_compute_df_slot_bytes(const ik2_prefix_binding_t *bind, uint32_t n_slots) {
    if (!bind || !bind->dflash_kv || bind->dflash_kv_cap == 0u || n_slots == 0u) return 0u;
    uint32_t keep = (n_slots < bind->dflash_kv_cap) ? n_slots : bind->dflash_kv_cap;
    return (size_t)bind->dflash_kv_planes * (size_t)keep * (size_t)bind->dflash_tok_bytes;
}

static void as_pack_sconv(const ik2_prefix_binding_t *bind, uint8_t *dst) {
    size_t h3 = 3u * IK2_HIDDEN_DIM * sizeof(float);
    size_t k3 = 3u * 1024u * sizeof(float);
    size_t off = 0u;
    for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        if (bind->vl[vl].attn_sconv) memcpy(dst + off, bind->vl[vl].attn_sconv, h3);
        off += h3;
        if (bind->vl[vl].mlp_sconv)  memcpy(dst + off, bind->vl[vl].mlp_sconv,  h3);
        off += h3;
        if (bind->vl[vl].k_sconv)    memcpy(dst + off, bind->vl[vl].k_sconv,    k3);
        off += k3;
        if (bind->vl[vl].v_sconv)    memcpy(dst + off, bind->vl[vl].v_sconv,    k3);
        off += k3;
    }
}

static void as_unpack_sconv(const ik2_prefix_binding_t *bind, const uint8_t *src) {
    size_t h3 = 3u * IK2_HIDDEN_DIM * sizeof(float);
    size_t k3 = 3u * 1024u * sizeof(float);
    size_t off = 0u;
    for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        if (bind->vl[vl].attn_sconv) memcpy(bind->vl[vl].attn_sconv, src + off, h3);
        off += h3;
        if (bind->vl[vl].mlp_sconv)  memcpy(bind->vl[vl].mlp_sconv,  src + off, h3);
        off += h3;
        if (bind->vl[vl].k_sconv)    memcpy(bind->vl[vl].k_sconv,    src + off, k3);
        off += k3;
        if (bind->vl[vl].v_sconv)    memcpy(bind->vl[vl].v_sconv,    src + off, k3);
        off += k3;
    }
}

/* Pack/unpack active SWA circular window [max(0, n_tok - cap) .. n_tok) across 40 SWA layers */
static void as_pack_swa_window(const ik2_prefix_binding_t *bind, uint32_t n_tok, uint8_t *dst) {
    size_t off = 0u;
    for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        if (bind->vl[vl].is_full_attn || bind->vl[vl].kv_cap == 0u) continue;
        uint32_t cap  = bind->vl[vl].kv_cap;
        uint32_t keep = (n_tok < cap) ? n_tok : cap;
        uint32_t t0   = n_tok - keep;
        const uint8_t *kc = (const uint8_t *)bind->vl[vl].k_cache;
        const uint8_t *vc = (const uint8_t *)bind->vl[vl].v_cache;
        const uint8_t *sc = (const uint8_t *)bind->vl[vl].kv_scale;
        for (uint32_t h = 0u; h < IK2_KV_HEADS; ++h) {
            for (uint32_t i = 0u; i < keep; ++i) {
                uint32_t sl = (t0 + i) % cap;
                memcpy(dst + off, kc + ((size_t)h * cap + sl) * 128u, 128u); off += 128u;
                memcpy(dst + off, vc + ((size_t)h * cap + sl) * 128u, 128u); off += 128u;
                memcpy(dst + off, sc + ((size_t)h * cap + sl) * 8u,   8u);   off += 8u;
            }
        }
    }
}

static void as_unpack_swa_window(const ik2_prefix_binding_t *bind, uint32_t n_tok, const uint8_t *src) {
    size_t off = 0u;
    for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        if (bind->vl[vl].is_full_attn || bind->vl[vl].kv_cap == 0u) continue;
        uint32_t cap  = bind->vl[vl].kv_cap;
        uint32_t keep = (n_tok < cap) ? n_tok : cap;
        uint32_t t0   = n_tok - keep;
        uint8_t *kc = (uint8_t *)bind->vl[vl].k_cache;
        uint8_t *vc = (uint8_t *)bind->vl[vl].v_cache;
        uint8_t *sc = (uint8_t *)bind->vl[vl].kv_scale;
        for (uint32_t h = 0u; h < IK2_KV_HEADS; ++h) {
            for (uint32_t i = 0u; i < keep; ++i) {
                uint32_t sl = (t0 + i) % cap;
                memcpy(kc + ((size_t)h * cap + sl) * 128u, src + off, 128u); off += 128u;
                memcpy(vc + ((size_t)h * cap + sl) * 128u, src + off, 128u); off += 128u;
                memcpy(sc + ((size_t)h * cap + sl) * 8u,   src + off, 8u);   off += 8u;
            }
        }
    }
}

static void as_pack_df_window(const ik2_prefix_binding_t *bind, uint32_t n_tok, uint8_t *dst) {
    if (!bind->dflash_kv || bind->dflash_kv_cap == 0u) return;
    uint32_t cap  = bind->dflash_kv_cap;
    uint32_t keep = (n_tok < cap) ? n_tok : cap;
    uint32_t t0   = n_tok - keep;
    size_t tb     = bind->dflash_tok_bytes;
    size_t pstr   = (size_t)bind->dflash_kv_stride_slots * tb;
    const uint8_t *base = (const uint8_t *)bind->dflash_kv;
    size_t off = 0u;
    for (uint32_t pl = 0u; pl < bind->dflash_kv_planes; ++pl) {
        const uint8_t *p = base + (size_t)pl * pstr;
        for (uint32_t i = 0u; i < keep; ++i) {
            uint32_t sl = (t0 + i) % cap;
            memcpy(dst + off, p + (size_t)sl * tb, tb);
            off += tb;
        }
    }
}

static void as_unpack_df_window(const ik2_prefix_binding_t *bind, uint32_t n_tok, const uint8_t *src) {
    if (!bind->dflash_kv || bind->dflash_kv_cap == 0u) return;
    uint32_t cap  = bind->dflash_kv_cap;
    uint32_t keep = (n_tok < cap) ? n_tok : cap;
    uint32_t t0   = n_tok - keep;
    size_t tb     = bind->dflash_tok_bytes;
    size_t pstr   = (size_t)bind->dflash_kv_stride_slots * tb;
    uint8_t *base = (uint8_t *)bind->dflash_kv;
    size_t off = 0u;
    for (uint32_t pl = 0u; pl < bind->dflash_kv_planes; ++pl) {
        uint8_t *p = base + (size_t)pl * pstr;
        for (uint32_t i = 0u; i < keep; ++i) {
            uint32_t sl = (t0 + i) % cap;
            memcpy(p + (size_t)sl * tb, src + off, tb);
            off += tb;
        }
    }
}

int ik2_turn_ring_init(ik2_turn_ring_t *ring,
                       uint32_t max_ctx,
                       const ik2_prefix_binding_t *bind,
                       bool enable_swa_rewind_backups) {
    if (!ring || max_ctx == 0u) return -EINVAL;
    memset(ring, 0, sizeof(*ring));
    ring->max_ctx     = max_ctx;
    ring->model_fp    = bind ? bind->model_fingerprint : 0ULL;
    ring->sconv_bytes = as_compute_sconv_bytes();
    ring->save_ring_backups = enable_swa_rewind_backups;

    ring->live_tokens = (uint32_t *)malloc((size_t)max_ctx * sizeof(uint32_t));
    if (!ring->live_tokens) return -ENOMEM;

    ring->initialized = true;
    return 0;
}

static void as_free_slot(ik2_turn_slot_t *s) {
    if (!s) return;
    free(s->tokens);
    free(s->sconv_slab);
    free(s->swa_ring_bak);
    free(s->df_ring_bak);
    memset(s, 0, sizeof(*s));
}

void ik2_turn_ring_free(ik2_turn_ring_t *ring) {
    if (!ring) return;
    free(ring->live_tokens);
    for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
        as_free_slot(&ring->slots[i]);
    }
    memset(ring, 0, sizeof(*ring));
}

void ik2_turn_ring_invalidate_live(ik2_turn_ring_t *ring) {
    if (!ring) return;
    ring->live_n_tokens     = 0u;
    ring->live_dflash_ctx   = 0u;
    ring->high_water_tokens = 0u;
    ring->live_dirty        = false;
    for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
        as_free_slot(&ring->slots[i]);
    }
}

void ik2_turn_ring_note_touch(ik2_turn_ring_t *ring, uint32_t max_seq_written) {
    if (!ring || !ring->initialized) return;
    if (max_seq_written > ring->high_water_tokens) {
        ring->high_water_tokens = max_seq_written;
    }
}

void ik2_turn_ring_mark_live_dirty(ik2_turn_ring_t *ring) {
    if (!ring || !ring->initialized) return;
    ring->live_dirty = true;
}

void ik2_turn_ring_record_live_append(ik2_turn_ring_t *ring,
                                      const uint32_t *added_tokens,
                                      uint32_t n_added,
                                      uint32_t dflash_ctx_len) {
    if (!ring || !ring->initialized || !added_tokens || n_added == 0u) return;
    const uint32_t old_live = ring->live_n_tokens;
    if (old_live + n_added > ring->max_ctx) {
        n_added = (ring->max_ctx > old_live) ? (ring->max_ctx - old_live) : 0u;
    }
    if (n_added == 0u) return;
    /* Invalidate any checkpoint slot whose linear Full-Attn KV in [old_live .. old_live+n_added) diverges */
    for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
        ik2_turn_slot_t *s = &ring->slots[i];
        if (!s->in_use || s->n_tokens <= old_live) continue;
        uint32_t cmp_n = (s->n_tokens - old_live < n_added) ? (s->n_tokens - old_live) : n_added;
        if (memcmp(s->tokens + old_live, added_tokens, (size_t)cmp_n * sizeof(uint32_t)) != 0) {
            as_free_slot(s);
        }
    }
    memcpy(ring->live_tokens + old_live, added_tokens, (size_t)n_added * sizeof(uint32_t));
    ring->live_n_tokens  += n_added;
    ring->live_dflash_ctx = dflash_ctx_len;
    if (ring->live_n_tokens > ring->high_water_tokens) {
        ring->high_water_tokens = ring->live_n_tokens;
    }
}

static void as_enforce_pin_cap(ik2_turn_ring_t *ring, int skip_slot) {
    uint32_t n_pinned = 0u;
    int oldest_pin = -1;
    uint64_t oldest_tick = UINT64_MAX;
    for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
        if ((int)i == skip_slot) continue;
        if (ring->slots[i].in_use && ring->slots[i].pinned) {
            n_pinned++;
            if (ring->slots[i].last_used_tick < oldest_tick) {
                oldest_tick = ring->slots[i].last_used_tick;
                oldest_pin  = (int)i;
            }
        }
    }
    if (n_pinned >= IK2_TURN_RING_PIN_SLOTS && oldest_pin >= 0) {
        ring->slots[oldest_pin].pinned = false;
    }
}

int ik2_turn_ring_save_checkpoint_ex(ik2_turn_ring_t *ring,
                                     const ik2_prefix_binding_t *bind,
                                     bool pin) {
    if (!ring || !ring->initialized || !bind || ring->live_n_tokens == 0u) return -EINVAL;
    const uint32_t n_tok = ring->live_n_tokens;

    /* Check if an identical checkpoint already exists */
    for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
        ik2_turn_slot_t *s = &ring->slots[i];
        if (s->in_use && s->n_tokens == n_tok &&
            memcmp(s->tokens, ring->live_tokens, (size_t)n_tok * sizeof(uint32_t)) == 0) {
            s->last_used_tick = ++ring->tick;
            if (pin && !s->pinned) {
                as_enforce_pin_cap(ring, (int)i);
                s->pinned = true;
            }
            return 0;
        }
    }

    /* Pick empty or LRU slot (never evict explicitly pinned slots; legacy min_tok_slot fallback if none pinned) */
    int victim = -1;
    for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
        if (!ring->slots[i].in_use) { victim = (int)i; break; }
    }
    if (victim < 0) {
        uint32_t n_pinned = 0u;
        uint32_t min_tok_slot = 0u;
        for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
            if (ring->slots[i].pinned) n_pinned++;
            if (i > 0u && ring->slots[i].n_tokens < ring->slots[min_tok_slot].n_tokens) {
                min_tok_slot = i;
            }
        }
        uint64_t oldest = UINT64_MAX;
        for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
            if (n_pinned > 0u) {
                if (ring->slots[i].pinned) continue; /* Protect up to IK2_TURN_RING_PIN_SLOTS base checkpoints! */
            } else {
                if (i == min_tok_slot) continue;     /* Legacy fallback when no explicit pins exist */
            }
            if (ring->slots[i].last_used_tick < oldest) {
                oldest = ring->slots[i].last_used_tick;
                victim = (int)i;
            }
        }
        if (victim < 0) victim = 0;
    }

    if (pin) {
        as_enforce_pin_cap(ring, victim);
    }

    ik2_turn_slot_t *s = &ring->slots[victim];
    free(s->tokens);       s->tokens       = NULL;
    free(s->sconv_slab);   s->sconv_slab   = NULL;
    free(s->swa_ring_bak); s->swa_ring_bak = NULL;
    free(s->df_ring_bak);  s->df_ring_bak  = NULL;

    s->tokens     = (uint32_t *)malloc((size_t)n_tok * sizeof(uint32_t));
    s->sconv_slab = (uint8_t  *)malloc(ring->sconv_bytes);
    if (!s->tokens || !s->sconv_slab) {
        as_free_slot(s);
        return -ENOMEM;
    }
    memcpy(s->tokens, ring->live_tokens, (size_t)n_tok * sizeof(uint32_t));
    as_pack_sconv(bind, s->sconv_slab);

    if (ring->save_ring_backups) {
        size_t swa_b = as_compute_swa_slot_bytes(bind, n_tok);
        size_t df_b  = as_compute_df_slot_bytes(bind, n_tok);
        if (swa_b > 0u) {
            s->swa_ring_bak = (uint8_t *)malloc(swa_b);
            if (s->swa_ring_bak) {
                as_pack_swa_window(bind, n_tok, s->swa_ring_bak);
                s->swa_bak_bytes = swa_b;
            }
        }
        if (df_b > 0u) {
            s->df_ring_bak = (uint8_t *)malloc(df_b);
            if (s->df_ring_bak) {
                as_pack_df_window(bind, n_tok, s->df_ring_bak);
                s->df_bak_bytes = df_b;
            }
        }
    }

    s->in_use         = true;
    s->pinned         = pin;
    s->n_tokens       = n_tok;
    s->dflash_ctx_len = ring->live_dflash_ctx;
    s->last_used_tick = ++ring->tick;
    return 0;
}

int ik2_turn_ring_save_checkpoint(ik2_turn_ring_t *ring,
                                  const ik2_prefix_binding_t *bind) {
    return ik2_turn_ring_save_checkpoint_ex(ring, bind, false);
}

uint32_t ik2_turn_ring_match_and_restore(ik2_turn_ring_t *ring,
                                         const uint32_t *prompt_tokens,
                                         uint32_t max_restore_tokens,
                                         const ik2_prefix_binding_t *bind,
                                         ik2_ring_hit_mode_t *mode_out,
                                         double *restore_ms_out) {
    if (mode_out) *mode_out = IK2_RING_MISS;
    if (restore_ms_out) *restore_ms_out = 0.0;
    if (!ring || !ring->initialized || !prompt_tokens || max_restore_tokens == 0u || !bind) {
        return 0u;
    }

    double t0 = as_wall_ms();

    /* Compute exact LCP between current live GPU Full-Attn KV buffer and incoming prompt */
    uint32_t live_lim = (ring->live_n_tokens < max_restore_tokens) ? ring->live_n_tokens : max_restore_tokens;
    uint32_t live_lcp = 0u;
    while (live_lcp < live_lim && ring->live_tokens[live_lcp] == prompt_tokens[live_lcp]) {
        live_lcp++;
    }

    uint32_t min_swa_cap = UINT32_MAX;
    for (uint32_t vl = 0u; vl < IK2_NUM_VIRT_LAYERS; ++vl) {
        if (!bind->vl[vl].is_full_attn && bind->vl[vl].kv_cap > 0u && bind->vl[vl].kv_cap < min_swa_cap) {
            min_swa_cap = bind->vl[vl].kv_cap;
        }
    }
    if (min_swa_cap == UINT32_MAX) min_swa_cap = IK2_SWA_WINDOW;
    const uint32_t eff_swa_win = (min_swa_cap < IK2_SWA_WINDOW) ? min_swa_cap : IK2_SWA_WINDOW;

    /*
     * Case 1 (Monotonic Multi-Turn Agent Continuation — 0 bytes copied!):
     *   The entire committed live GPU sequence `0 .. live_n_tokens` is a prefix of
     *   `prompt_tokens` (`live_lcp == ring->live_n_tokens > 0`) AND no rejected
     *   speculative overshoot wrapped past the live SWA window `[live_p_min .. live_n_tokens)`.
     *   `kv_bo`, `sconv4`, and `dflash_kv` are ALREADY sitting at `live_n_tokens`!
     */
    uint32_t live_p_min = (ring->live_n_tokens > eff_swa_win) ? (ring->live_n_tokens - eff_swa_win) : 0u;
    bool live_swa_wrapped = (ring->high_water_tokens > live_p_min + min_swa_cap);
    if (!ring->live_dirty && !live_swa_wrapped && ring->live_n_tokens > 0u &&
        live_lcp == ring->live_n_tokens && ring->live_n_tokens <= max_restore_tokens) {
        ring->hits_live++;
        ring->saved_prefill_tokens += live_lcp;
        if (mode_out) *mode_out = IK2_RING_HIT_LIVE_EXACT;
        if (restore_ms_out) *restore_ms_out = as_wall_ms() - t0;
        return live_lcp;
    }

    /*
     * Case 2 (Branching / Rewind to Saved Checkpoint Slot):
     *   Any checkpoint with `s->n_tokens <= live_lcp` STILL has 100% intact linear
     *   Full-Attn KV in `kv_bo[0 .. s->n_tokens)`! Check SWA/DF2 ring wrap safety:
     *   either `high_water_tokens <= p_min + min_swa_cap` (no needed SWA slot in
     *   `[p_min..s->n_tokens)` was overwritten) OR `s->swa_ring_bak` restores it!
     */
    int best_slot = -1;
    uint32_t best_toks = 0u;

    for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
        const ik2_turn_slot_t *s = &ring->slots[i];
        if (!s->in_use || s->n_tokens == 0u || s->n_tokens > live_lcp) continue;
        if (s->n_tokens <= best_toks) continue;
        if (memcmp(s->tokens, prompt_tokens, (size_t)s->n_tokens * sizeof(uint32_t)) != 0) continue;

        /* P1 W_ring=2048 guard-band wrap check: needed SWA positions [p_min .. s->n_tokens) are untouched
         * iff high_water_tokens <= p_min + min_swa_cap (grants 1,024-tok zero-copy rewind at any depth!) */
        uint32_t p_min = (s->n_tokens > eff_swa_win) ? (s->n_tokens - eff_swa_win) : 0u;
        bool swa_wrapped = (ring->high_water_tokens > p_min + min_swa_cap);
        bool df_wrapped  = (bind->dflash_kv && bind->dflash_kv_cap > 0u &&
                            ring->high_water_tokens > bind->dflash_kv_cap);
        if (swa_wrapped && !s->swa_ring_bak) continue;
        if (df_wrapped  && !s->df_ring_bak)  continue;

        best_toks = s->n_tokens;
        best_slot = (int)i;
    }

    if (best_slot >= 0) {
        ik2_turn_slot_t *s = &ring->slots[best_slot];
        uint32_t best_p_min = (s->n_tokens > eff_swa_win) ? (s->n_tokens - eff_swa_win) : 0u;
        bool best_swa_wrapped = (ring->high_water_tokens > best_p_min + min_swa_cap);
        as_unpack_sconv(bind, s->sconv_slab);
        if (best_swa_wrapped && s->swa_ring_bak) {
            as_unpack_swa_window(bind, s->n_tokens, s->swa_ring_bak);
        }
        if (bind->dflash_kv && bind->dflash_kv_cap > 0u &&
            ring->high_water_tokens > bind->dflash_kv_cap && s->df_ring_bak) {
            as_unpack_df_window(bind, s->n_tokens, s->df_ring_bak);
        }
        s->last_used_tick     = ++ring->tick;
        ring->live_n_tokens   = s->n_tokens;
        ring->live_dflash_ctx = s->dflash_ctx_len;
        /* Reset high_water_tokens only when [0..s->n_tokens) had zero overwritten slots or was restored;
         * preserve high_water_tokens on guard-band zero-copy rewinds (s->n_tokens > eff_swa_win) so earlier
         * overwritten slots remain soundly marked wrapped! */
        if (s->n_tokens <= eff_swa_win || (best_swa_wrapped && s->swa_ring_bak != NULL)) {
            ring->high_water_tokens = s->n_tokens;
        }
        ring->live_dirty      = false;
        ring->hits_slot++;
        ring->saved_prefill_tokens += s->n_tokens;
        if (mode_out) *mode_out = IK2_RING_HIT_CHECKPOINT;
        if (restore_ms_out) *restore_ms_out = as_wall_ms() - t0;
        return s->n_tokens;
    }

    ring->misses++;
    ring->live_n_tokens     = 0u;
    ring->live_dflash_ctx   = 0u;
    ring->high_water_tokens = 0u;
    ring->live_dirty        = false;
    if (restore_ms_out) *restore_ms_out = as_wall_ms() - t0;
    return 0u;
}

/* ============================================================================
 * 2. Growable String Builder & JSON Helpers for OpenAI Chat/Tool Parsing
 * ============================================================================ */

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
    bool   oom;
} as_sbuf_t;

static void as_sb_init(as_sbuf_t *sb, size_t init_cap) {
    memset(sb, 0, sizeof(*sb));
    if (init_cap < 256u) init_cap = 256u;
    sb->buf = (char *)malloc(init_cap);
    if (!sb->buf) { sb->oom = true; return; }
    sb->buf[0] = '\0';
    sb->cap = init_cap;
}

static void as_sb_append_n(as_sbuf_t *sb, const char *s, size_t n) {
    if (!sb || sb->oom || !s || n == 0u) return;
    if (sb->len + n + 1u > sb->cap) {
        size_t ncap = sb->cap * 2u;
        while (ncap < sb->len + n + 1u) ncap *= 2u;
        char *nb = (char *)realloc(sb->buf, ncap);
        if (!nb) { sb->oom = true; return; }
        sb->buf = nb;
        sb->cap = ncap;
    }
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = '\0';
}

static void as_sb_append_cstr(as_sbuf_t *sb, const char *s) {
    if (s) as_sb_append_n(sb, s, strlen(s));
}

static void as_sb_append_json_escaped(as_sbuf_t *sb, const char *s, size_t n) {
    as_sb_append_n(sb, "\"", 1u);
    for (size_t i = 0u; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"')       as_sb_append_n(sb, "\\\"", 2u);
        else if (c == '\\') as_sb_append_n(sb, "\\\\", 2u);
        else if (c == '\n') as_sb_append_n(sb, "\\n", 2u);
        else if (c == '\r') as_sb_append_n(sb, "\\r", 2u);
        else if (c == '\t') as_sb_append_n(sb, "\\t", 2u);
        else if (c < 0x20u) {
            char u[7];
            snprintf(u, sizeof(u), "\\u%04x", (unsigned)c);
            as_sb_append_n(sb, u, 6u);
        } else {
            as_sb_append_n(sb, (const char *)&c, 1u);
        }
    }
    as_sb_append_n(sb, "\"", 1u);
}

typedef struct {
    const char *s;
    const char *end;
} as_jcur_t;

static void as_jskip_ws(as_jcur_t *c) {
    while (c->s < c->end && (unsigned char)*c->s <= ' ') c->s++;
}

static int as_hex4(const char *p) {
    int v = 0;
    for (int i = 0; i < 4; ++i) {
        char ch = p[i];
        int d = (ch >= '0' && ch <= '9') ? (ch - '0')
              : ((ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10)
              : ((ch >= 'A' && ch <= 'F') ? (ch - 'A' + 10) : -1));
        if (d < 0) return -1;
        v = (v << 4) | d;
    }
    return v;
}

static size_t as_encode_utf8(uint32_t cp, char out[4]) {
    if (cp <= 0x7Fu)   { out[0] = (char)cp; return 1u; }
    if (cp <= 0x7FFu)  { out[0] = (char)(0xC0u | (cp >> 6)); out[1] = (char)(0x80u | (cp & 0x3Fu)); return 2u; }
    if (cp <= 0xFFFFu) { out[0] = (char)(0xE0u | (cp >> 12)); out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu)); out[2] = (char)(0x80u | (cp & 0x3Fu)); return 3u; }
    out[0] = (char)(0xF0u | (cp >> 18)); out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu)); out[3] = (char)(0x80u | (cp & 0x3Fu));
    return 4u;
}

/* Parse & UTF-8-unescape a JSON string into an allocated `char *` (or fixed buffer) */
static int as_jparse_str_sb(as_jcur_t *c, as_sbuf_t *out) {
    as_jskip_ws(c);
    if (c->s >= c->end || *c->s != '"') return -1;
    c->s++;
    while (c->s < c->end) {
        const char *start = c->s;
        while (c->s < c->end && *c->s != '"' && *c->s != '\\') c->s++;
        if (c->s > start) as_sb_append_n(out, start, (size_t)(c->s - start));
        if (c->s >= c->end) return -1;
        char ch = *c->s++;
        if (ch == '"') return out->oom ? -ENOMEM : 0;
        if (c->s >= c->end) return -1;
        char e = *c->s++;
        if (e == 'n')       as_sb_append_n(out, "\n", 1u);
        else if (e == 't')  as_sb_append_n(out, "\t", 1u);
        else if (e == 'r')  as_sb_append_n(out, "\r", 1u);
        else if (e == 'b')  as_sb_append_n(out, "\b", 1u);
        else if (e == 'f')  as_sb_append_n(out, "\f", 1u);
        else if (e == '"' || e == '\\' || e == '/') as_sb_append_n(out, &e, 1u);
        else if (e == 'u') {
            if (c->s + 4 > c->end) return -1;
            int hi = as_hex4(c->s);
            if (hi < 0) return -1;
            c->s += 4;
            uint32_t cp = (uint32_t)hi;
            if (cp >= 0xD800u && cp <= 0xDBFFu && c->s + 6 <= c->end &&
                c->s[0] == '\\' && c->s[1] == 'u') {
                int lo = as_hex4(c->s + 2);
                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | ((uint32_t)lo - 0xDC00u));
                    c->s += 6;
                }
            }
            char u8[4];
            size_t ul = as_encode_utf8(cp, u8);
            as_sb_append_n(out, u8, ul);
        } else {
            return -1;
        }
    }
    return -1;
}

static int as_jparse_str_fixed(as_jcur_t *c, char *dst, size_t cap) {
    as_sbuf_t sb;
    as_sb_init(&sb, 128u);
    int rc = as_jparse_str_sb(c, &sb);
    if (rc == 0 && dst && cap > 0u) {
        size_t n = (sb.len < cap - 1u) ? sb.len : (cap - 1u);
        if (n > 0u) memcpy(dst, sb.buf, n);
        dst[n] = '\0';
    }
    free(sb.buf);
    return rc;
}

/* Capture raw verbatim JSON slice `[v_start .. v_end)` of any value */
static int as_jcapture_raw(as_jcur_t *c, const char **start_out, size_t *len_out) {
    as_jskip_ws(c);
    if (c->s >= c->end) return -1;
    const char *v0 = c->s;
    char ch = *c->s;
    if (ch == '"') {
        c->s++;
        while (c->s < c->end) {
            char b = *c->s++;
            if (b == '"') {
                if (start_out) *start_out = v0;
                if (len_out)   *len_out   = (size_t)(c->s - v0);
                return 0;
            }
            if (b == '\\') {
                if (c->s >= c->end) return -1;
                c->s++;
            }
        }
        return -1;
    }
    if (ch == '{' || ch == '[') {
        char open_c = ch;
        char close_c = (ch == '{') ? '}' : ']';
        int depth = 0;
        while (c->s < c->end) {
            char b = *c->s++;
            if (b == '"') {
                while (c->s < c->end) {
                    char sb = *c->s++;
                    if (sb == '"') break;
                    if (sb == '\\') { if (c->s >= c->end) return -1; c->s++; }
                }
            } else if (b == open_c) {
                depth++;
            } else if (b == close_c) {
                depth--;
                if (depth == 0) {
                    if (start_out) *start_out = v0;
                    if (len_out)   *len_out   = (size_t)(c->s - v0);
                    return 0;
                }
            }
        }
        return -1;
    }
    while (c->s < c->end && (unsigned char)*c->s > ' ' &&
           *c->s != ',' && *c->s != '}' && *c->s != ']') {
        c->s++;
    }
    if (c->s == v0) return -1;
    if (start_out) *start_out = v0;
    if (len_out)   *len_out   = (size_t)(c->s - v0);
    return 0;
}

static int as_jparse_double(as_jcur_t *c, double *out) {
    const char *v0 = NULL;
    size_t vlen = 0u;
    if (as_jcapture_raw(c, &v0, &vlen) != 0 || vlen >= 64u) return -1;
    char tmp[64];
    memcpy(tmp, v0, vlen);
    tmp[vlen] = '\0';
    char *ep = NULL;
    double d = strtod(tmp, &ep);
    if (ep == tmp) return -1;
    if (out) *out = d;
    return 0;
}

/* ============================================================================
 * 3. Chat Formatting, OpenAI Request Compilation & Tool-Call Output Extraction
 * ============================================================================ */

void ik2_agent_response_free(ik2_agent_response_t *resp) {
    if (!resp) return;
    free(resp->text);
    for (uint32_t i = 0u; i < resp->num_tool_calls && i < 16u; ++i) {
        free(resp->tool_calls[i].arguments_json);
    }
    memset(resp, 0, sizeof(*resp));
}

ik2_chat_format_t ik2_agent_detect_chat_format(const bpe_tokenizer_t *tok) {
    if (!tok) return IK2_CHAT_FMT_CHATML;
    if (bpe_lookup_id(tok, "<|message_user|>", 16u)  != UINT32_MAX &&
        bpe_lookup_id(tok, "<|message_model|>", 17u) != UINT32_MAX &&
        bpe_lookup_id(tok, "<|content_text|>", 16u)  != UINT32_MAX &&
        bpe_lookup_id(tok, "<|end_message|>", 15u)   != UINT32_MAX) {
        return IK2_CHAT_FMT_INKLING2;
    }
    if (bpe_lookup_id(tok, "<|im_start|>", 12u) != UINT32_MAX &&
        bpe_lookup_id(tok, "<|im_end|>", 10u)   != UINT32_MAX) {
        return IK2_CHAT_FMT_CHATML;
    }
    if (bpe_lookup_id(tok, "<|start_header_id|>", 19u) != UINT32_MAX &&
        bpe_lookup_id(tok, "<|eot_id|>", 10u)          != UINT32_MAX) {
        return IK2_CHAT_FMT_LLAMA3;
    }
    if (bpe_lookup_id(tok, "<|user|>", 8u) != UINT32_MAX &&
        bpe_lookup_id(tok, "<|assistant|>", 13u) != UINT32_MAX) {
        return IK2_CHAT_FMT_ROLE_TAGS;
    }
    return IK2_CHAT_FMT_RAW_QA;
}

int ik2_agent_parse_reasoning_effort(const char *val_str, float *effort_out) {
    if (!val_str || !effort_out) return -EINVAL;
    while (*val_str && (unsigned char)*val_str <= ' ') val_str++;
    char buf[32];
    size_t n = 0u;
    while (val_str[n] && (unsigned char)val_str[n] > ' ' && n + 1u < sizeof(buf)) {
        buf[n] = val_str[n];
        n++;
    }
    buf[n] = '\0';
    if (strcmp(buf, "none") == 0)    { *effort_out = 0.0f;  return 0; }
    if (strcmp(buf, "minimal") == 0) { *effort_out = 0.1f;  return 0; }
    if (strcmp(buf, "low") == 0)     { *effort_out = 0.2f;  return 0; }
    if (strcmp(buf, "medium") == 0)  { *effort_out = 0.7f;  return 0; }
    if (strcmp(buf, "high") == 0)    { *effort_out = 0.9f;  return 0; }
    if (strcmp(buf, "xhigh") == 0 || strcmp(buf, "max") == 0) { *effort_out = 0.99f; return 0; }
    char *ep = NULL;
    double d = strtod(buf, &ep);
    if (!ep || ep == buf || d < 0.0 || d > 0.99) return -EINVAL;
    *effort_out = (float)d;
    return 0;
}

static void as_append_inkling2_thinking_effort(as_sbuf_t *out, float effort) {
    if (effort < 0.0f)  effort = 0.0f;
    if (effort > 0.99f) effort = 0.99f;
    as_sb_append_cstr(out, "<|message_system|><|content_text|>Thinking effort level: ");
    if (effort <= 1e-6f) {
        as_sb_append_n(out, "0", 1u);
    } else {
        char ebuf[32];
        int n = snprintf(ebuf, sizeof(ebuf), "%.6g", (double)effort);
        if (n > 0) as_sb_append_n(out, ebuf, (size_t)n);
    }
    as_sb_append_cstr(out, "<|end_message|>");
}

typedef struct {
    char       *key;
    const char *val_raw;
    size_t      val_len;
} as_kv_pair_t;

static int as_append_canonical_json_rec(as_sbuf_t *dst, as_jcur_t *c, bool sort_keys, int depth) {
    if (depth > 32) return -1;
    as_jskip_ws(c);
    if (c->s >= c->end) return -1;
    char ch = *c->s;

    if (ch == '"') {
        as_sbuf_t tmp;
        as_sb_init(&tmp, 64u);
        if (as_jparse_str_sb(c, &tmp) != 0) { free(tmp.buf); return -1; }
        as_sb_append_json_escaped(dst, tmp.buf ? tmp.buf : "", tmp.len);
        free(tmp.buf);
        return 0;
    }
    if (ch == '[') {
        c->s++;
        as_jskip_ws(c);
        as_sb_append_n(dst, "[", 1u);
        size_t idx = 0u;
        while (c->s < c->end && *c->s != ']') {
            if (idx > 0u) as_sb_append_n(dst, ",", 1u);
            if (as_append_canonical_json_rec(dst, c, sort_keys, depth + 1) != 0) return -1;
            idx++;
            as_jskip_ws(c);
            if (c->s < c->end && *c->s == ',') { c->s++; as_jskip_ws(c); continue; }
            if (c->s < c->end && *c->s == ']') break;
            return -1;
        }
        if (c->s >= c->end || *c->s != ']') return -1;
        c->s++;
        as_sb_append_n(dst, "]", 1u);
        return 0;
    }
    if (ch == '{') {
        c->s++;
        as_jskip_ws(c);
        size_t cap = 16u, cnt = 0u;
        as_kv_pair_t *kvs = (as_kv_pair_t *)malloc(cap * sizeof(as_kv_pair_t));
        if (!kvs) return -1;
        int rc = 0;
        while (c->s < c->end && *c->s != '}') {
            as_sbuf_t kb;
            as_sb_init(&kb, 32u);
            if (as_jparse_str_sb(c, &kb) != 0) { free(kb.buf); rc = -1; break; }
            as_jskip_ws(c);
            if (c->s >= c->end || *c->s != ':') { free(kb.buf); rc = -1; break; }
            c->s++;
            const char *v0 = NULL;
            size_t vl = 0u;
            if (as_jcapture_raw(c, &v0, &vl) != 0) { free(kb.buf); rc = -1; break; }
            if (cnt >= cap) {
                cap *= 2u;
                as_kv_pair_t *nk = (as_kv_pair_t *)realloc(kvs, cap * sizeof(as_kv_pair_t));
                if (!nk) { free(kb.buf); rc = -1; break; }
                kvs = nk;
            }
            kvs[cnt].key     = kb.buf;
            kvs[cnt].val_raw = v0;
            kvs[cnt].val_len = vl;
            cnt++;
            as_jskip_ws(c);
            if (c->s < c->end && *c->s == ',') { c->s++; as_jskip_ws(c); continue; }
            if (c->s < c->end && *c->s == '}') break;
            rc = -1;
            break;
        }
        if (rc == 0 && (c->s >= c->end || *c->s != '}')) rc = -1;
        if (rc == 0) {
            c->s++;
            if (sort_keys && cnt > 1u) {
                for (size_t i = 1u; i < cnt; ++i) {
                    as_kv_pair_t cur = kvs[i];
                    size_t j = i;
                    while (j > 0u && strcmp(kvs[j - 1u].key, cur.key) > 0) {
                        kvs[j] = kvs[j - 1u];
                        j--;
                    }
                    kvs[j] = cur;
                }
            }
            as_sb_append_n(dst, "{", 1u);
            for (size_t i = 0u; i < cnt; ++i) {
                if (i > 0u) as_sb_append_n(dst, ",", 1u);
                as_sb_append_json_escaped(dst, kvs[i].key, strlen(kvs[i].key));
                as_sb_append_n(dst, ":", 1u);
                as_jcur_t vc = { kvs[i].val_raw, kvs[i].val_raw + kvs[i].val_len };
                if (as_append_canonical_json_rec(dst, &vc, sort_keys, depth + 1) != 0) {
                    rc = -1;
                    break;
                }
            }
            as_sb_append_n(dst, "}", 1u);
        }
        for (size_t i = 0u; i < cnt; ++i) free(kvs[i].key);
        free(kvs);
        return rc;
    }

    const char *p0 = NULL;
    size_t pl = 0u;
    if (as_jcapture_raw(c, &p0, &pl) != 0) return -1;
    as_sb_append_n(dst, p0, pl);
    return 0;
}

static void as_append_canonical_json(as_sbuf_t *dst, const char *raw, size_t len, bool sort_keys) {
    if (!raw || len == 0u) {
        as_sb_append_cstr(dst, "{}");
        return;
    }
    as_sbuf_t tmp;
    as_sb_init(&tmp, len + 16u);
    as_jcur_t c = { raw, raw + len };
    if (as_append_canonical_json_rec(&tmp, &c, sort_keys, 0) == 0 && !tmp.oom) {
        as_sb_append_n(dst, tmp.buf, tmp.len);
    } else {
        as_sb_append_n(dst, raw, len);
    }
    free(tmp.buf);
}

/* Native Inkling-2-Mini tool declaration (`chat_template.jinja` lines 23-38):
 * `<|message_system|>tool_declare<|content_xml|>[{"description":...,"name":...,"parameters":...,"type":"function"}]<|end_message|>` */
static void as_append_inkling2_tool_declare(as_sbuf_t *out, const char *tools_raw, size_t tools_len) {
    if (!tools_raw || tools_len == 0u) return;
    as_jcur_t c = { tools_raw, tools_raw + tools_len };
    as_jskip_ws(&c);
    if (c.s >= c.end || *c.s != '[') return;
    c.s++;
    as_jskip_ws(&c);

    as_sb_append_cstr(out, "<|message_system|>tool_declare<|content_xml|>[");
    uint32_t emitted = 0u;
    while (c.s < c.end && *c.s != ']') {
        if (*c.s != '{') break;
        c.s++;
        char t_type[32] = "function";
        char f_name[64] = {0};
        as_sbuf_t f_desc;
        as_sb_init(&f_desc, 128u);
        const char *params_raw = NULL;
        size_t params_len = 0u;

        as_jskip_ws(&c);
        while (c.s < c.end && *c.s != '}') {
            char tk[32];
            if (as_jparse_str_fixed(&c, tk, sizeof(tk)) != 0) break;
            as_jskip_ws(&c);
            if (c.s < c.end && *c.s == ':') c.s++;
            as_jskip_ws(&c);
            if (strcmp(tk, "type") == 0) {
                (void)as_jparse_str_fixed(&c, t_type, sizeof(t_type));
            } else if (strcmp(tk, "function") == 0 && c.s < c.end && *c.s == '{') {
                c.s++;
                as_jskip_ws(&c);
                while (c.s < c.end && *c.s != '}') {
                    char fk[32];
                    if (as_jparse_str_fixed(&c, fk, sizeof(fk)) != 0) break;
                    as_jskip_ws(&c);
                    if (c.s < c.end && *c.s == ':') c.s++;
                    as_jskip_ws(&c);
                    if (strcmp(fk, "name") == 0) {
                        (void)as_jparse_str_fixed(&c, f_name, sizeof(f_name));
                    } else if (strcmp(fk, "description") == 0) {
                        (void)as_jparse_str_sb(&c, &f_desc);
                    } else if (strcmp(fk, "parameters") == 0 || strcmp(fk, "input_schema") == 0) {
                        (void)as_jcapture_raw(&c, &params_raw, &params_len);
                    } else {
                        const char *d0; size_t dl; (void)as_jcapture_raw(&c, &d0, &dl);
                    }
                    as_jskip_ws(&c);
                    if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); }
                }
                if (c.s < c.end && *c.s == '}') c.s++;
            } else if (strcmp(tk, "name") == 0) {
                (void)as_jparse_str_fixed(&c, f_name, sizeof(f_name));
            } else if (strcmp(tk, "description") == 0) {
                (void)as_jparse_str_sb(&c, &f_desc);
            } else if (strcmp(tk, "parameters") == 0 || strcmp(tk, "input_schema") == 0) {
                (void)as_jcapture_raw(&c, &params_raw, &params_len);
            } else {
                const char *d0; size_t dl; (void)as_jcapture_raw(&c, &d0, &dl);
            }
            as_jskip_ws(&c);
            if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); }
        }
        if (c.s < c.end && *c.s == '}') c.s++;
        if (f_name[0]) {
            if (emitted > 0u) as_sb_append_n(out, ",", 1u);
            as_sb_append_cstr(out, "{\"description\":");
            as_sb_append_json_escaped(out, f_desc.buf ? f_desc.buf : "", f_desc.len);
            as_sb_append_cstr(out, ",\"name\":");
            as_sb_append_json_escaped(out, f_name, strlen(f_name));
            as_sb_append_cstr(out, ",\"parameters\":");
            if (params_raw && params_len > 0u) {
                as_append_canonical_json(out, params_raw, params_len, true);
            } else {
                as_sb_append_cstr(out, "{}");
            }
            as_sb_append_cstr(out, ",\"type\":");
            as_sb_append_json_escaped(out, t_type[0] ? t_type : "function", strlen(t_type[0] ? t_type : "function"));
            as_sb_append_n(out, "}", 1u);
            emitted++;
        }
        free(f_desc.buf);
        as_jskip_ws(&c);
        if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); }
    }
    as_sb_append_cstr(out, "]<|end_message|>");
}

static void as_append_role_turn(as_sbuf_t *out, ik2_chat_format_t fmt,
                                const char *role, const char *content, size_t clen) {
    if (fmt == IK2_CHAT_FMT_INKLING2) {
        if (strcmp(role, "system") == 0)         as_sb_append_cstr(out, "<|message_system|>");
        else if (strcmp(role, "assistant") == 0) as_sb_append_cstr(out, "<|message_model|>");
        else if (strcmp(role, "tool") == 0)      as_sb_append_cstr(out, "<|message_tool|>");
        else                                     as_sb_append_cstr(out, "<|message_user|>");
        as_sb_append_cstr(out, "<|content_text|>");
        as_sb_append_n(out, content, clen);
        as_sb_append_cstr(out, "<|end_message|>");
        if (strcmp(role, "assistant") == 0) {
            as_sb_append_cstr(out, "<|content_model_end_sampling|>");
        }
    } else if (fmt == IK2_CHAT_FMT_CHATML) {
        as_sb_append_cstr(out, "<|im_start|>");
        as_sb_append_cstr(out, role);
        as_sb_append_n(out, "\n", 1u);
        as_sb_append_n(out, content, clen);
        as_sb_append_cstr(out, "<|im_end|>\n");
    } else if (fmt == IK2_CHAT_FMT_LLAMA3) {
        as_sb_append_cstr(out, "<|start_header_id|>");
        as_sb_append_cstr(out, role);
        as_sb_append_cstr(out, "<|end_header_id|>\n\n");
        as_sb_append_n(out, content, clen);
        as_sb_append_cstr(out, "<|eot_id|>");
    } else if (fmt == IK2_CHAT_FMT_ROLE_TAGS) {
        as_sb_append_cstr(out, "<|");
        as_sb_append_cstr(out, role);
        as_sb_append_cstr(out, "|>\n");
        as_sb_append_n(out, content, clen);
        as_sb_append_n(out, "\n", 1u);
    } else {
        as_sb_append_cstr(out, "### ");
        as_sb_append_cstr(out, role);
        as_sb_append_cstr(out, ":\n");
        as_sb_append_n(out, content, clen);
        as_sb_append_cstr(out, "\n\n");
    }
}

static void as_append_assistant_open_ex(as_sbuf_t *out, ik2_chat_format_t fmt,
                                        bool native_ink2_tools, bool allow_thinking) {
    if (fmt == IK2_CHAT_FMT_INKLING2) {
        if (native_ink2_tools || allow_thinking) {
            as_sb_append_cstr(out, "<|message_model|>");
        } else {
            as_sb_append_cstr(out, "<|message_model|><|content_text|>");
        }
    } else if (fmt == IK2_CHAT_FMT_CHATML)      as_sb_append_cstr(out, "<|im_start|>assistant\n");
    else if (fmt == IK2_CHAT_FMT_LLAMA3)        as_sb_append_cstr(out, "<|start_header_id|>assistant<|end_header_id|>\n\n");
    else if (fmt == IK2_CHAT_FMT_ROLE_TAGS)     as_sb_append_cstr(out, "<|assistant|>\n");
    else                                        as_sb_append_cstr(out, "### assistant:\n");
}

typedef struct {
    char        role[24];
    char        name[64];
    char        tool_call_id[128];
    as_sbuf_t   content;
    as_sbuf_t   reasoning;
    const char *tcalls_raw;
    size_t      tcalls_len;
    uint32_t    num_images;
} as_msg_t;

void ik2_agent_request_free_images(ik2_agent_request_t *req) {
    if (!req) return;
    for (uint32_t i = 0u; i < req->num_images && i < IK2_MAX_REQ_IMAGES; ++i) {
        free(req->image_urls[i]);
        req->image_urls[i] = NULL;
    }
    req->num_images = 0u;
}

static const char *as_memmem(const char *hay, size_t hlen, const char *needle, size_t nlen) {
    if (!hay || !needle || nlen == 0u || hlen < nlen) return NULL;
    size_t limit = hlen - nlen;
    for (size_t i = 0u; i <= limit; ++i) {
        if (hay[i] == needle[0] && memcmp(hay + i, needle, nlen) == 0) {
            return hay + i;
        }
    }
    return NULL;
}

static void as_format_msg_tool_calls(as_sbuf_t *dst,
                                     const char *tcalls_raw, size_t tcalls_len,
                                     ik2_tool_envelope_t env) {
    if (!tcalls_raw || tcalls_len == 0u) return;
    as_jcur_t tc_c = { tcalls_raw, tcalls_raw + tcalls_len };
    as_jskip_ws(&tc_c);
    if (tc_c.s >= tc_c.end || *tc_c.s != '[') return;
    tc_c.s++;
    as_jskip_ws(&tc_c);

    if (env != IK2_TOOL_ENV_INKLING2 && dst->len > 0u) as_sb_append_n(dst, "\n", 1u);
    if (env == IK2_TOOL_ENV_MULTI_JSON) {
        as_sb_append_cstr(dst, "{\"tool_calls\": [");
    }

    uint32_t emitted = 0u;
    while (tc_c.s < tc_c.end && *tc_c.s != ']') {
        if (*tc_c.s != '{') break;
        tc_c.s++;
        char fn_n[64] = {0};
        as_sbuf_t fn_args;
        as_sb_init(&fn_args, 128u);
        as_jskip_ws(&tc_c);
        while (tc_c.s < tc_c.end && *tc_c.s != '}') {
            char tk[32];
            if (as_jparse_str_fixed(&tc_c, tk, sizeof(tk)) != 0) break;
            as_jskip_ws(&tc_c);
            if (tc_c.s < tc_c.end && *tc_c.s == ':') tc_c.s++;
            as_jskip_ws(&tc_c);
            if (strcmp(tk, "function") == 0 && tc_c.s < tc_c.end && *tc_c.s == '{') {
                tc_c.s++;
                as_jskip_ws(&tc_c);
                while (tc_c.s < tc_c.end && *tc_c.s != '}') {
                    char fk[32];
                    if (as_jparse_str_fixed(&tc_c, fk, sizeof(fk)) != 0) break;
                    as_jskip_ws(&tc_c);
                    if (tc_c.s < tc_c.end && *tc_c.s == ':') tc_c.s++;
                    as_jskip_ws(&tc_c);
                    if (strcmp(fk, "name") == 0) {
                        (void)as_jparse_str_fixed(&tc_c, fn_n, sizeof(fn_n));
                    } else if (strcmp(fk, "arguments") == 0 || strcmp(fk, "args") == 0 || strcmp(fk, "parameters") == 0) {
                        if (tc_c.s < tc_c.end && *tc_c.s == '"') {
                            (void)as_jparse_str_sb(&tc_c, &fn_args);
                        } else {
                            const char *a0 = NULL; size_t al = 0u;
                            if (as_jcapture_raw(&tc_c, &a0, &al) == 0 && !(al == 4u && memcmp(a0, "null", 4u) == 0)) {
                                as_sb_append_n(&fn_args, a0, al);
                            }
                        }
                    } else {
                        const char *d0; size_t dl; (void)as_jcapture_raw(&tc_c, &d0, &dl);
                    }
                    as_jskip_ws(&tc_c);
                    if (tc_c.s < tc_c.end && *tc_c.s == ',') { tc_c.s++; as_jskip_ws(&tc_c); }
                }
                if (tc_c.s < tc_c.end && *tc_c.s == '}') tc_c.s++;
            } else if (strcmp(tk, "name") == 0) {
                (void)as_jparse_str_fixed(&tc_c, fn_n, sizeof(fn_n));
            } else if (strcmp(tk, "arguments") == 0 || strcmp(tk, "args") == 0 || strcmp(tk, "parameters") == 0) {
                if (tc_c.s < tc_c.end && *tc_c.s == '"') {
                    (void)as_jparse_str_sb(&tc_c, &fn_args);
                } else {
                    const char *a0 = NULL; size_t al = 0u;
                    if (as_jcapture_raw(&tc_c, &a0, &al) == 0 && !(al == 4u && memcmp(a0, "null", 4u) == 0)) {
                        as_sb_append_n(&fn_args, a0, al);
                    }
                }
            } else {
                const char *d0; size_t dl; (void)as_jcapture_raw(&tc_c, &d0, &dl);
            }
            as_jskip_ws(&tc_c);
            if (tc_c.s < tc_c.end && *tc_c.s == ',') { tc_c.s++; as_jskip_ws(&tc_c); }
        }
        if (tc_c.s < tc_c.end && *tc_c.s == '}') tc_c.s++;
        if (fn_n[0]) {
            if (env == IK2_TOOL_ENV_INKLING2) {
                as_sb_append_cstr(dst, "<|message_model|>");
                as_sb_append_cstr(dst, fn_n);
                as_sb_append_cstr(dst, "<|content_invoke_tool_json|>{\"name\":");
                as_sb_append_json_escaped(dst, fn_n, strlen(fn_n));
                as_sb_append_cstr(dst, ",\"args\":");
                if (fn_args.len > 0u) {
                    /* Preserve exact Turn-1 generated key order while compacting structural whitespace
                     * so Turn 2+ prompt tokens match `turn_ring->live_tokens` bit-for-bit (0 B copied)! */
                    as_append_canonical_json(dst, fn_args.buf, fn_args.len, false);
                } else {
                    as_sb_append_cstr(dst, "{}");
                }
                as_sb_append_cstr(dst, "}<|end_message|>");
            } else if (env == IK2_TOOL_ENV_XML_TAG) {
                if (emitted > 0u) as_sb_append_n(dst, "\n", 1u);
                as_sb_append_cstr(dst, "<tool_call>\n{\"name\": ");
                as_sb_append_json_escaped(dst, fn_n, strlen(fn_n));
                as_sb_append_cstr(dst, ", \"arguments\": ");
                as_sb_append_cstr(dst, fn_args.len ? fn_args.buf : "{}");
                as_sb_append_cstr(dst, "}\n</tool_call>");
            } else if (env == IK2_TOOL_ENV_MULTI_JSON) {
                if (emitted > 0u) as_sb_append_cstr(dst, ", ");
                as_sb_append_cstr(dst, "{\"name\": ");
                as_sb_append_json_escaped(dst, fn_n, strlen(fn_n));
                as_sb_append_cstr(dst, ", \"arguments\": ");
                as_sb_append_cstr(dst, fn_args.len ? fn_args.buf : "{}");
                as_sb_append_cstr(dst, "}");
            } else {
                if (emitted == 0u) {
                    as_sb_append_cstr(dst, "{\"name\": ");
                    as_sb_append_json_escaped(dst, fn_n, strlen(fn_n));
                    as_sb_append_cstr(dst, ", \"arguments\": ");
                    as_sb_append_cstr(dst, fn_args.len ? fn_args.buf : "{}");
                    as_sb_append_cstr(dst, "}");
                }
            }
            emitted++;
        }
        free(fn_args.buf);
        as_jskip_ws(&tc_c);
        if (tc_c.s < tc_c.end && *tc_c.s == ',') { tc_c.s++; as_jskip_ws(&tc_c); }
    }
    if (env == IK2_TOOL_ENV_MULTI_JSON) {
        as_sb_append_cstr(dst, "]}");
    }
}

/* Look up `tool_call_id` across preceding `assistant.tool_calls` (`chat_template.jinja` lines 54-64) */
static void as_resolve_tool_msg_name(const as_msg_t *msgs, size_t msg_idx, char out_name[64]) {
    out_name[0] = '\0';
    if (msgs[msg_idx].name[0]) {
        snprintf(out_name, 64u, "%s", msgs[msg_idx].name);
        return;
    }
    const char *want_id = msgs[msg_idx].tool_call_id;
    if (!want_id[0]) return;

    for (size_t i = 0u; i < msg_idx; ++i) {
        if (strcmp(msgs[i].role, "assistant") != 0 || !msgs[i].tcalls_raw || msgs[i].tcalls_len == 0u) {
            continue;
        }
        as_jcur_t tc_c = { msgs[i].tcalls_raw, msgs[i].tcalls_raw + msgs[i].tcalls_len };
        as_jskip_ws(&tc_c);
        if (tc_c.s >= tc_c.end || *tc_c.s != '[') continue;
        tc_c.s++;
        as_jskip_ws(&tc_c);
        while (tc_c.s < tc_c.end && *tc_c.s != ']') {
            if (*tc_c.s != '{') break;
            tc_c.s++;
            char cur_id[128] = {0};
            char cur_fn[64] = {0};
            as_jskip_ws(&tc_c);
            while (tc_c.s < tc_c.end && *tc_c.s != '}') {
                char tk[32];
                if (as_jparse_str_fixed(&tc_c, tk, sizeof(tk)) != 0) break;
                as_jskip_ws(&tc_c);
                if (tc_c.s < tc_c.end && *tc_c.s == ':') tc_c.s++;
                as_jskip_ws(&tc_c);
                if (strcmp(tk, "id") == 0) {
                    (void)as_jparse_str_fixed(&tc_c, cur_id, sizeof(cur_id));
                } else if (strcmp(tk, "function") == 0 && tc_c.s < tc_c.end && *tc_c.s == '{') {
                    tc_c.s++;
                    as_jskip_ws(&tc_c);
                    while (tc_c.s < tc_c.end && *tc_c.s != '}') {
                        char fk[32];
                        if (as_jparse_str_fixed(&tc_c, fk, sizeof(fk)) != 0) break;
                        as_jskip_ws(&tc_c);
                        if (tc_c.s < tc_c.end && *tc_c.s == ':') tc_c.s++;
                        as_jskip_ws(&tc_c);
                        if (strcmp(fk, "name") == 0) {
                            (void)as_jparse_str_fixed(&tc_c, cur_fn, sizeof(cur_fn));
                        } else {
                            const char *d0; size_t dl; (void)as_jcapture_raw(&tc_c, &d0, &dl);
                        }
                        as_jskip_ws(&tc_c);
                        if (tc_c.s < tc_c.end && *tc_c.s == ',') { tc_c.s++; as_jskip_ws(&tc_c); }
                    }
                    if (tc_c.s < tc_c.end && *tc_c.s == '}') tc_c.s++;
                } else if (strcmp(tk, "name") == 0) {
                    (void)as_jparse_str_fixed(&tc_c, cur_fn, sizeof(cur_fn));
                } else {
                    const char *d0; size_t dl; (void)as_jcapture_raw(&tc_c, &d0, &dl);
                }
                as_jskip_ws(&tc_c);
                if (tc_c.s < tc_c.end && *tc_c.s == ',') { tc_c.s++; as_jskip_ws(&tc_c); }
            }
            if (tc_c.s < tc_c.end && *tc_c.s == '}') tc_c.s++;
            if (cur_id[0] && cur_fn[0] && strcmp(cur_id, want_id) == 0) {
                snprintf(out_name, 64u, "%s", cur_fn);
                return;
            }
            as_jskip_ws(&tc_c);
            if (tc_c.s < tc_c.end && *tc_c.s == ',') { tc_c.s++; as_jskip_ws(&tc_c); }
        }
    }
}

static int as_parse_openai_request_with_default(const char *body, size_t body_len,
                                                ik2_chat_format_t chat_fmt,
                                                float default_reasoning_effort,
                                                ik2_agent_request_t *req_out,
                                                char **prompt_buf_out,
                                                char **schema_buf_out,
                                                char **tools_buf_out,
                                                bool *want_stream_out,
                                                char *err_buf, size_t err_cap);

int ik2_agent_parse_openai_request(const char *body, size_t body_len,
                                   ik2_chat_format_t chat_fmt,
                                   ik2_agent_request_t *req_out,
                                   char **prompt_buf_out,
                                   char **schema_buf_out,
                                   char **tools_buf_out,
                                   bool *want_stream_out,
                                   char *err_buf, size_t err_cap) {
    return as_parse_openai_request_with_default(body, body_len, chat_fmt, 0.0f, req_out,
                                                prompt_buf_out, schema_buf_out, tools_buf_out,
                                                want_stream_out, err_buf, err_cap);
}

static int as_parse_openai_request_with_default(const char *body, size_t body_len,
                                                ik2_chat_format_t chat_fmt,
                                                float default_reasoning_effort,
                                                ik2_agent_request_t *req_out,
                                                char **prompt_buf_out,
                                                char **schema_buf_out,
                                                char **tools_buf_out,
                                                bool *want_stream_out,
                                                char *err_buf, size_t err_cap) {
    if (!body || body_len == 0u || !req_out || !prompt_buf_out ||
        !schema_buf_out || !tools_buf_out) {
        return -EINVAL;
    }
    memset(req_out, 0, sizeof(*req_out));
    *prompt_buf_out = NULL;
    *schema_buf_out = NULL;
    *tools_buf_out  = NULL;
    if (want_stream_out) *want_stream_out = false;

    if (chat_fmt == IK2_CHAT_FMT_AUTO) chat_fmt = IK2_CHAT_FMT_CHATML;

    /* Sensible agent defaults */
    req_out->chat_fmt      = chat_fmt;
    req_out->max_tokens    = 256u;
    req_out->temperature   = 0.0f;
    req_out->top_p         = 0.95f;
    req_out->rep_penalty   = 1.0f;
    req_out->freq_penalty     = 0.0f;
    req_out->pres_penalty     = 0.0f;
    req_out->reasoning_effort = (default_reasoning_effort >= 0.0f && default_reasoning_effort <= 0.99f)
                                    ? default_reasoning_effort : 0.0f;
    req_out->seed             = 42u;
    req_out->grammar_mode     = IK2_GRAMMAR_NONE;
    req_out->tool_choice      = IK2_TOOL_CHOICE_AUTO;
    req_out->tool_envelope    = (chat_fmt == IK2_CHAT_FMT_INKLING2)
                                    ? IK2_TOOL_ENV_INKLING2 : IK2_TOOL_ENV_XML_TAG;
    ik2_stop_set_init(&req_out->stops);

    /* Add chat-template default turn-end stop tokens.
     * Note: for IK2_CHAT_FMT_INKLING2, turn end is EOS 200006 (<|content_model_end_sampling|>)
     * AFTER <|end_message|> (200010), so <|end_message|> is committed to live GPU KV for 100%
     * Turn-Ring `live_exact` reuse and multi-tool `<|end_message|><|message_model|>` chaining! */
    if (chat_fmt == IK2_CHAT_FMT_INKLING2) {
        (void)ik2_stop_set_add(&req_out->stops, "<|message_user|>", 16u);
        (void)ik2_stop_set_add(&req_out->stops, "<|endoftext|>", 13u);
    } else if (chat_fmt == IK2_CHAT_FMT_CHATML)      (void)ik2_stop_set_add(&req_out->stops, "<|im_end|>", 10u);
    else if (chat_fmt == IK2_CHAT_FMT_LLAMA3)        (void)ik2_stop_set_add(&req_out->stops, "<|eot_id|>", 10u);
    else if (chat_fmt == IK2_CHAT_FMT_ROLE_TAGS)     (void)ik2_stop_set_add(&req_out->stops, "<|user|>", 8u);
    else                                             (void)ik2_stop_set_add(&req_out->stops, "\n### user:", 10u);

    as_msg_t msgs[64];
    size_t   n_msgs = 0u;
    memset(msgs, 0, sizeof(msgs));

    as_sbuf_t raw_prompt_override;
    memset(&raw_prompt_override, 0, sizeof(raw_prompt_override));

    const char *tools_raw = NULL;
    size_t      tools_len = 0u;
    const char *schema_raw = NULL;
    size_t      schema_len = 0u;
    bool        explicit_json_obj = false;
    bool        explicit_tool_env = false;

    as_jcur_t c = { body, body + body_len };
    as_jskip_ws(&c);
    if (c.s >= c.end || *c.s != '{') {
        if (err_buf && err_cap) snprintf(err_buf, err_cap, "request body must be a JSON object");
        return -EINVAL;
    }
    c.s++;
    as_jskip_ws(&c);

    int rc = 0;
    while (c.s < c.end && *c.s != '}') {
        char key[64];
        if (as_jparse_str_fixed(&c, key, sizeof(key)) != 0) { rc = -EINVAL; goto fail; }
        as_jskip_ws(&c);
        if (c.s >= c.end || *c.s != ':') { rc = -EINVAL; goto fail; }
        c.s++;
        as_jskip_ws(&c);

        if (strcmp(key, "prompt") == 0 && c.s < c.end && *c.s == '"') {
            as_sb_init(&raw_prompt_override, 512u);
            if (as_jparse_str_sb(&c, &raw_prompt_override) != 0) { rc = -EINVAL; goto fail; }
        } else if (strcmp(key, "messages") == 0) {
            if (c.s >= c.end || *c.s != '[') { rc = -EINVAL; goto fail; }
            c.s++;
            as_jskip_ws(&c);
            while (c.s < c.end && *c.s != ']') {
                if (*c.s != '{' || n_msgs >= 64u) { rc = -EINVAL; goto fail; }
                c.s++;
                as_msg_t *m = &msgs[n_msgs++];
                strcpy(m->role, "user");
                as_sb_init(&m->content, 256u);
                const char *tcalls_raw = NULL;
                size_t tcalls_len = 0u;

                as_jskip_ws(&c);
                while (c.s < c.end && *c.s != '}') {
                    char mkey[48];
                    if (as_jparse_str_fixed(&c, mkey, sizeof(mkey)) != 0) { rc = -EINVAL; goto fail; }
                    as_jskip_ws(&c);
                    if (c.s >= c.end || *c.s != ':') { rc = -EINVAL; goto fail; }
                    c.s++;
                    as_jskip_ws(&c);

                    if (strcmp(mkey, "role") == 0) {
                        if (as_jparse_str_fixed(&c, m->role, sizeof(m->role)) != 0) { rc = -EINVAL; goto fail; }
                    } else if (strcmp(mkey, "name") == 0) {
                        if (as_jparse_str_fixed(&c, m->name, sizeof(m->name)) != 0) { rc = -EINVAL; goto fail; }
                    } else if (strcmp(mkey, "tool_call_id") == 0) {
                        if (as_jparse_str_fixed(&c, m->tool_call_id, sizeof(m->tool_call_id)) != 0) { rc = -EINVAL; goto fail; }
                    } else if (strcmp(mkey, "reasoning_content") == 0 && c.s < c.end && *c.s == '"') {
                        as_sb_init(&m->reasoning, 128u);
                        if (as_jparse_str_sb(&c, &m->reasoning) != 0) { rc = -EINVAL; goto fail; }
                    } else if (strcmp(mkey, "content") == 0) {
                        if (c.s < c.end && *c.s == '"') {
                            if (as_jparse_str_sb(&c, &m->content) != 0) { rc = -EINVAL; goto fail; }
                        } else if (c.s < c.end && *c.s == 'n') {
                            const char *d0; size_t dl;
                            if (as_jcapture_raw(&c, &d0, &dl) != 0) { rc = -EINVAL; goto fail; }
                        } else if (c.s < c.end && *c.s == '[') {
                            c.s++;
                            as_jskip_ws(&c);
                            while (c.s < c.end && *c.s != ']') {
                                if (*c.s == '"') {
                                    if (as_jparse_str_sb(&c, &m->content) != 0) { rc = -EINVAL; goto fail; }
                                } else if (*c.s == '{') {
                                    c.s++;
                                    as_jskip_ws(&c);
                                    char ptype[32] = {0};
                                    as_sbuf_t img_uri;
                                    memset(&img_uri, 0, sizeof(img_uri));
                                    while (c.s < c.end && *c.s != '}') {
                                        char pk[32];
                                        if (as_jparse_str_fixed(&c, pk, sizeof(pk)) != 0) { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                        as_jskip_ws(&c);
                                        if (c.s >= c.end || *c.s != ':') { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                        c.s++;
                                        as_jskip_ws(&c);
                                        if (strcmp(pk, "type") == 0 && c.s < c.end && *c.s == '"') {
                                            if (as_jparse_str_fixed(&c, ptype, sizeof(ptype)) != 0) { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                        } else if (strcmp(pk, "text") == 0 && c.s < c.end && *c.s == '"') {
                                            if (as_jparse_str_sb(&c, &m->content) != 0) { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                        } else if (strcmp(pk, "image_url") == 0) {
                                            if (c.s < c.end && *c.s == '"') {
                                                if (!img_uri.buf) as_sb_init(&img_uri, 128u);
                                                if (as_jparse_str_sb(&c, &img_uri) != 0) { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                            } else if (c.s < c.end && *c.s == '{') {
                                                c.s++;
                                                as_jskip_ws(&c);
                                                while (c.s < c.end && *c.s != '}') {
                                                    char ik[32];
                                                    if (as_jparse_str_fixed(&c, ik, sizeof(ik)) != 0) { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                                    as_jskip_ws(&c);
                                                    if (c.s >= c.end || *c.s != ':') { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                                    c.s++;
                                                    as_jskip_ws(&c);
                                                    if (strcmp(ik, "url") == 0 && c.s < c.end && *c.s == '"') {
                                                        if (!img_uri.buf) as_sb_init(&img_uri, 128u);
                                                        if (as_jparse_str_sb(&c, &img_uri) != 0) { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                                    } else {
                                                        const char *d0; size_t dl;
                                                        if (as_jcapture_raw(&c, &d0, &dl) != 0) { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                                    }
                                                    as_jskip_ws(&c);
                                                    if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); continue; }
                                                    if (c.s < c.end && *c.s == '}') break;
                                                    free(img_uri.buf); rc = -EINVAL; goto fail;
                                                }
                                                if (c.s >= c.end || *c.s != '}') { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                                c.s++;
                                            } else {
                                                const char *d0; size_t dl;
                                                if (as_jcapture_raw(&c, &d0, &dl) != 0) { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                            }
                                        } else {
                                            const char *d0; size_t dl;
                                            if (as_jcapture_raw(&c, &d0, &dl) != 0) { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                        }
                                        as_jskip_ws(&c);
                                        if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); continue; }
                                        if (c.s < c.end && *c.s == '}') break;
                                        free(img_uri.buf); rc = -EINVAL; goto fail;
                                    }
                                    if (c.s >= c.end || *c.s != '}') { free(img_uri.buf); rc = -EINVAL; goto fail; }
                                    c.s++;
                                    bool is_img_part = (strcmp(ptype, "image_url") == 0 ||
                                                        strcmp(ptype, "input_image") == 0 ||
                                                        strcmp(ptype, "image") == 0 ||
                                                        img_uri.len > 0u);
                                    if (is_img_part && img_uri.len > 0u) {
                                        if (req_out->num_images < IK2_MAX_REQ_IMAGES) {
                                            req_out->image_urls[req_out->num_images++] = img_uri.buf;
                                            m->num_images++;
                                            img_uri.buf = NULL;
                                        }
                                    }
                                    free(img_uri.buf);
                                } else {
                                    const char *d0; size_t dl;
                                    if (as_jcapture_raw(&c, &d0, &dl) != 0) { rc = -EINVAL; goto fail; }
                                }
                                as_jskip_ws(&c);
                                if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); continue; }
                                if (c.s < c.end && *c.s == ']') break;
                                rc = -EINVAL; goto fail;
                            }
                            if (c.s >= c.end || *c.s != ']') { rc = -EINVAL; goto fail; }
                            c.s++;
                        } else {
                            const char *r0 = NULL; size_t rl = 0u;
                            if (as_jcapture_raw(&c, &r0, &rl) != 0) { rc = -EINVAL; goto fail; }
                            as_sb_append_n(&m->content, r0, rl);
                        }
                    } else if (strcmp(mkey, "tool_calls") == 0) {
                        if (as_jcapture_raw(&c, &tcalls_raw, &tcalls_len) != 0) { rc = -EINVAL; goto fail; }
                    } else {
                        const char *d0; size_t dl;
                        if (as_jcapture_raw(&c, &d0, &dl) != 0) { rc = -EINVAL; goto fail; }
                    }
                    as_jskip_ws(&c);
                    if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); continue; }
                    if (c.s < c.end && *c.s == '}') break;
                    rc = -EINVAL; goto fail;
                }
                if (c.s >= c.end || *c.s != '}') { rc = -EINVAL; goto fail; }
                c.s++;

                if (tcalls_raw && tcalls_len > 0u) {
                    m->tcalls_raw = tcalls_raw;
                    m->tcalls_len = tcalls_len;
                }

                as_jskip_ws(&c);
                if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); continue; }
                if (c.s < c.end && *c.s == ']') break;
                rc = -EINVAL; goto fail;
            }
            if (c.s >= c.end || *c.s != ']') { rc = -EINVAL; goto fail; }
            c.s++;
        } else if (strcmp(key, "tools") == 0) {
            if (as_jcapture_raw(&c, &tools_raw, &tools_len) != 0) { rc = -EINVAL; goto fail; }
            /* U26: Scan tool definitions for `"x_readonly": true` (top-level or inside `"function"`). */
            as_jcur_t tc = { tools_raw, tools_raw + tools_len };
            as_jskip_ws(&tc);
            if (tc.s < tc.end && *tc.s == '[') {
                tc.s++;
                as_jskip_ws(&tc);
                while (tc.s < tc.end && *tc.s != ']' && req_out->num_readonly_tools < 32u) {
                    if (*tc.s != '{') {
                        const char *d0; size_t dl;
                        if (as_jcapture_raw(&tc, &d0, &dl) != 0) break;
                    } else {
                        tc.s++;
                        as_jskip_ws(&tc);
                        char fn_name[64] = {0};
                        bool is_ro = false;
                        while (tc.s < tc.end && *tc.s != '}') {
                            char tk[32];
                            if (as_jparse_str_fixed(&tc, tk, sizeof(tk)) != 0) break;
                            as_jskip_ws(&tc);
                            if (tc.s < tc.end && *tc.s == ':') tc.s++;
                            as_jskip_ws(&tc);
                            if (strcmp(tk, "x_readonly") == 0 || strcmp(tk, "readonly") == 0) {
                                const char *v0 = NULL; size_t vl = 0u;
                                if (as_jcapture_raw(&tc, &v0, &vl) == 0 && vl == 4u && memcmp(v0, "true", 4u) == 0) {
                                    is_ro = true;
                                }
                            } else if (strcmp(tk, "name") == 0 && tc.s < tc.end && *tc.s == '"') {
                                (void)as_jparse_str_fixed(&tc, fn_name, sizeof(fn_name));
                            } else if (strcmp(tk, "function") == 0 && tc.s < tc.end && *tc.s == '{') {
                                tc.s++;
                                as_jskip_ws(&tc);
                                while (tc.s < tc.end && *tc.s != '}') {
                                    char fk[32];
                                    if (as_jparse_str_fixed(&tc, fk, sizeof(fk)) != 0) break;
                                    as_jskip_ws(&tc);
                                    if (tc.s < tc.end && *tc.s == ':') tc.s++;
                                    as_jskip_ws(&tc);
                                    if (strcmp(fk, "name") == 0 && tc.s < tc.end && *tc.s == '"') {
                                        (void)as_jparse_str_fixed(&tc, fn_name, sizeof(fn_name));
                                    } else if (strcmp(fk, "x_readonly") == 0 || strcmp(fk, "readonly") == 0) {
                                        const char *v0 = NULL; size_t vl = 0u;
                                        if (as_jcapture_raw(&tc, &v0, &vl) == 0 && vl == 4u && memcmp(v0, "true", 4u) == 0) {
                                            is_ro = true;
                                        }
                                    } else {
                                        const char *d0; size_t dl;
                                        if (as_jcapture_raw(&tc, &d0, &dl) != 0) break;
                                    }
                                    as_jskip_ws(&tc);
                                    if (tc.s < tc.end && *tc.s == ',') { tc.s++; as_jskip_ws(&tc); }
                                }
                                if (tc.s < tc.end && *tc.s == '}') tc.s++;
                            } else {
                                const char *d0; size_t dl;
                                if (as_jcapture_raw(&tc, &d0, &dl) != 0) break;
                            }
                            as_jskip_ws(&tc);
                            if (tc.s < tc.end && *tc.s == ',') { tc.s++; as_jskip_ws(&tc); }
                        }
                        if (tc.s < tc.end && *tc.s == '}') tc.s++;
                        if (is_ro && fn_name[0]) {
                            snprintf(req_out->readonly_tools[req_out->num_readonly_tools], 64u, "%s", fn_name);
                            req_out->num_readonly_tools++;
                        }
                    }
                    as_jskip_ws(&tc);
                    if (tc.s < tc.end && *tc.s == ',') { tc.s++; as_jskip_ws(&tc); }
                }
            }
        } else if (strcmp(key, "tool_choice") == 0) {
            if (c.s < c.end && *c.s == '"') {
                char tc_s[32];
                if (as_jparse_str_fixed(&c, tc_s, sizeof(tc_s)) != 0) { rc = -EINVAL; goto fail; }
                if (strcmp(tc_s, "none") == 0)          req_out->tool_choice = IK2_TOOL_CHOICE_NONE;
                else if (strcmp(tc_s, "required") == 0) req_out->tool_choice = IK2_TOOL_CHOICE_REQUIRED;
                else                                    req_out->tool_choice = IK2_TOOL_CHOICE_AUTO;
            } else if (c.s < c.end && *c.s == '{') {
                const char *tc_obj = NULL; size_t tc_olen = 0u;
                if (as_jcapture_raw(&c, &tc_obj, &tc_olen) != 0) { rc = -EINVAL; goto fail; }
                /* Proper bounded JSON parse of {"type":"function","function":{"name":"..."}} or {"name":"..."} */
                as_jcur_t oc = { tc_obj, tc_obj + tc_olen };
                as_jskip_ws(&oc);
                if (oc.s < oc.end && *oc.s == '{') {
                    oc.s++;
                    as_jskip_ws(&oc);
                    while (oc.s < oc.end && *oc.s != '}') {
                        char ok_k[32];
                        if (as_jparse_str_fixed(&oc, ok_k, sizeof(ok_k)) != 0) break;
                        as_jskip_ws(&oc);
                        if (oc.s < oc.end && *oc.s == ':') oc.s++;
                        as_jskip_ws(&oc);
                        if (strcmp(ok_k, "name") == 0) {
                            if (as_jparse_str_fixed(&oc, req_out->specific_tool, sizeof(req_out->specific_tool)) == 0 &&
                                req_out->specific_tool[0]) {
                                req_out->tool_choice = IK2_TOOL_CHOICE_SPECIFIC;
                            }
                        } else if (strcmp(ok_k, "function") == 0 && oc.s < oc.end && *oc.s == '{') {
                            oc.s++;
                            as_jskip_ws(&oc);
                            while (oc.s < oc.end && *oc.s != '}') {
                                char fk[32];
                                if (as_jparse_str_fixed(&oc, fk, sizeof(fk)) != 0) break;
                                as_jskip_ws(&oc);
                                if (oc.s < oc.end && *oc.s == ':') oc.s++;
                                as_jskip_ws(&oc);
                                if (strcmp(fk, "name") == 0) {
                                    if (as_jparse_str_fixed(&oc, req_out->specific_tool, sizeof(req_out->specific_tool)) == 0 &&
                                        req_out->specific_tool[0]) {
                                        req_out->tool_choice = IK2_TOOL_CHOICE_SPECIFIC;
                                    }
                                } else {
                                    const char *d0; size_t dl; (void)as_jcapture_raw(&oc, &d0, &dl);
                                }
                                as_jskip_ws(&oc);
                                if (oc.s < oc.end && *oc.s == ',') { oc.s++; as_jskip_ws(&oc); }
                            }
                            if (oc.s < oc.end && *oc.s == '}') oc.s++;
                        } else {
                            const char *d0; size_t dl; (void)as_jcapture_raw(&oc, &d0, &dl);
                        }
                        as_jskip_ws(&oc);
                        if (oc.s < oc.end && *oc.s == ',') { oc.s++; as_jskip_ws(&oc); }
                    }
                }
            } else {
                const char *d0; size_t dl;
                if (as_jcapture_raw(&c, &d0, &dl) != 0) { rc = -EINVAL; goto fail; }
            }
        } else if (strcmp(key, "x_max_tools_per_turn") == 0) {
            double mt = 0.0;
            if (as_jparse_double(&c, &mt) == 0 && mt >= 0.0 && mt <= 64.0) {
                req_out->max_tools_per_turn = (uint8_t)mt;
            }
        } else if (strcmp(key, "x_promote_turn0_tools") == 0) {
            const char *s0 = NULL; size_t sl = 0u;
            if (as_jcapture_raw(&c, &s0, &sl) != 0) { rc = -EINVAL; goto fail; }
            req_out->promote_turn0_tools = (sl == 4u && memcmp(s0, "true", 4u) == 0);
        } else if (strcmp(key, "x_compact_tool_wire") == 0) {
            const char *s0 = NULL; size_t sl = 0u;
            if (as_jcapture_raw(&c, &s0, &sl) != 0) { rc = -EINVAL; goto fail; }
            req_out->compact_tool_wire = (sl == 4u && memcmp(s0, "true", 4u) == 0);
        } else if (strcmp(key, "tool_envelope") == 0) {
            char env_s[32];
            if (as_jparse_str_fixed(&c, env_s, sizeof(env_s)) != 0) { rc = -EINVAL; goto fail; }
            explicit_tool_env = true;
            if (strcmp(env_s, "inkling2") == 0 || strcmp(env_s, "native") == 0) {
                req_out->tool_envelope = IK2_TOOL_ENV_INKLING2;
            } else if (strcmp(env_s, "auto") == 0) {
                explicit_tool_env = false;
            } else if (strcmp(env_s, "json") == 0) {
                req_out->tool_envelope = IK2_TOOL_ENV_PURE_JSON;
            } else if (strcmp(env_s, "multi_json") == 0) {
                req_out->tool_envelope = IK2_TOOL_ENV_MULTI_JSON;
            } else if (strcmp(env_s, "multi") == 0) {
                /* Inkling-2-Mini natively chains multiple `<|message_model|><fn><|content_invoke_tool_json|>`
                 * blocks in-distribution without out-of-distribution `{"tool_calls":[...]}` wrapping! */
                req_out->tool_envelope = (chat_fmt == IK2_CHAT_FMT_INKLING2)
                                             ? IK2_TOOL_ENV_INKLING2 : IK2_TOOL_ENV_MULTI_JSON;
            } else {
                req_out->tool_envelope = IK2_TOOL_ENV_XML_TAG;
            }
        } else if (strcmp(key, "response_format") == 0) {
            const char *rf0 = NULL; size_t rfl = 0u;
            if (as_jcapture_raw(&c, &rf0, &rfl) != 0) { rc = -EINVAL; goto fail; }
            /* Parse {"type": "json_object"} or {"type": "json_schema", "json_schema": {...}} */
            as_jcur_t rfc = { rf0, rf0 + rfl };
            as_jskip_ws(&rfc);
            if (rfc.s < rfc.end && *rfc.s == '{') {
                rfc.s++;
                as_jskip_ws(&rfc);
                while (rfc.s < rfc.end && *rfc.s != '}') {
                    char rfk[48];
                    if (as_jparse_str_fixed(&rfc, rfk, sizeof(rfk)) != 0) break;
                    as_jskip_ws(&rfc);
                    if (rfc.s < rfc.end && *rfc.s == ':') rfc.s++;
                    as_jskip_ws(&rfc);
                    if (strcmp(rfk, "type") == 0) {
                        char rft[32];
                        if (as_jparse_str_fixed(&rfc, rft, sizeof(rft)) == 0) {
                            if (strcmp(rft, "json_object") == 0) explicit_json_obj = true;
                        }
                    } else if (strcmp(rfk, "json_schema") == 0 || strcmp(rfk, "schema") == 0) {
                        (void)as_jcapture_raw(&rfc, &schema_raw, &schema_len);
                    } else {
                        const char *d0; size_t dl; (void)as_jcapture_raw(&rfc, &d0, &dl);
                    }
                    as_jskip_ws(&rfc);
                    if (rfc.s < rfc.end && *rfc.s == ',') { rfc.s++; as_jskip_ws(&rfc); }
                }
            }
        } else if (strcmp(key, "stop") == 0) {
            if (c.s < c.end && *c.s == '"') {
                char st_s[IK2_MAX_STOP_LEN];
                if (as_jparse_str_fixed(&c, st_s, sizeof(st_s)) != 0) { rc = -EINVAL; goto fail; }
                if (st_s[0]) (void)ik2_stop_set_add(&req_out->stops, st_s, strlen(st_s));
            } else if (c.s < c.end && *c.s == '[') {
                c.s++;
                as_jskip_ws(&c);
                while (c.s < c.end && *c.s != ']') {
                    char st_s[IK2_MAX_STOP_LEN];
                    if (as_jparse_str_fixed(&c, st_s, sizeof(st_s)) != 0) { rc = -EINVAL; goto fail; }
                    if (st_s[0]) (void)ik2_stop_set_add(&req_out->stops, st_s, strlen(st_s));
                    as_jskip_ws(&c);
                    if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); continue; }
                    if (c.s < c.end && *c.s == ']') break;
                    rc = -EINVAL; goto fail;
                }
                if (c.s >= c.end || *c.s != ']') { rc = -EINVAL; goto fail; }
                c.s++;
            } else {
                const char *d0; size_t dl;
                if (as_jcapture_raw(&c, &d0, &dl) != 0) { rc = -EINVAL; goto fail; }
            }
        } else if (strcmp(key, "max_tokens") == 0 || strcmp(key, "max_completion_tokens") == 0) {
            double v = 256.0;
            if (as_jparse_double(&c, &v) != 0) { rc = -EINVAL; goto fail; }
            req_out->max_tokens = (v < 1.0) ? 1u : ((v > 16384.0) ? 16384u : (uint32_t)v);
        } else if (strcmp(key, "temperature") == 0) {
            double v = 0.0;
            if (as_jparse_double(&c, &v) != 0) { rc = -EINVAL; goto fail; }
            req_out->temperature = (v <= 0.0) ? 0.0f : (float)v;
        } else if (strcmp(key, "top_p") == 0) {
            double v = 0.95;
            if (as_jparse_double(&c, &v) != 0) { rc = -EINVAL; goto fail; }
            req_out->top_p = (v <= 0.0 || v > 1.0) ? 1.0f : (float)v;
        } else if (strcmp(key, "repetition_penalty") == 0) {
            double v = 1.0;
            if (as_jparse_double(&c, &v) != 0) { rc = -EINVAL; goto fail; }
            req_out->rep_penalty = (v > 0.0) ? (float)v : 1.0f;
        } else if (strcmp(key, "frequency_penalty") == 0) {
            double v = 0.0;
            if (as_jparse_double(&c, &v) != 0) { rc = -EINVAL; goto fail; }
            req_out->freq_penalty = (float)v;
        } else if (strcmp(key, "presence_penalty") == 0) {
            double v = 0.0;
            if (as_jparse_double(&c, &v) != 0) { rc = -EINVAL; goto fail; }
            req_out->pres_penalty = (float)v;
        } else if (strcmp(key, "reasoning_effort") == 0) {
            if (c.s < c.end && *c.s == '"') {
                char re_s[32];
                if (as_jparse_str_fixed(&c, re_s, sizeof(re_s)) != 0) { rc = -EINVAL; goto fail; }
                float ef = 0.0f;
                if (ik2_agent_parse_reasoning_effort(re_s, &ef) != 0) { rc = -EINVAL; goto fail; }
                req_out->reasoning_effort = ef;
            } else if (c.s < c.end && *c.s == 'n') {
                const char *d0; size_t dl;
                if (as_jcapture_raw(&c, &d0, &dl) != 0) { rc = -EINVAL; goto fail; }
            } else {
                double v = 0.0;
                if (as_jparse_double(&c, &v) != 0) { rc = -EINVAL; goto fail; }
                if (v < 0.0) v = 0.0;
                if (v > 0.99) v = 0.99;
                req_out->reasoning_effort = (float)v;
            }
        } else if (strcmp(key, "seed") == 0) {
            double v = 42.0;
            if (as_jparse_double(&c, &v) != 0) { rc = -EINVAL; goto fail; }
            req_out->seed = (uint32_t)v;
        } else if (strcmp(key, "stream") == 0) {
            const char *s0 = NULL; size_t sl = 0u;
            if (as_jcapture_raw(&c, &s0, &sl) != 0) { rc = -EINVAL; goto fail; }
            if (want_stream_out && sl == 4u && memcmp(s0, "true", 4u) == 0) *want_stream_out = true;
        } else if (strcmp(key, "stream_options") == 0) {
            const char *so0 = NULL; size_t sol = 0u;
            if (as_jcapture_raw(&c, &so0, &sol) != 0) { rc = -EINVAL; goto fail; }
            as_jcur_t soc = { so0, so0 + sol };
            as_jskip_ws(&soc);
            if (soc.s < soc.end && *soc.s == '{') {
                soc.s++;
                as_jskip_ws(&soc);
                while (soc.s < soc.end && *soc.s != '}') {
                    char sok[32];
                    if (as_jparse_str_fixed(&soc, sok, sizeof(sok)) != 0) break;
                    as_jskip_ws(&soc);
                    if (soc.s < soc.end && *soc.s == ':') soc.s++;
                    as_jskip_ws(&soc);
                    if (strcmp(sok, "include_usage") == 0) {
                        const char *v0 = NULL; size_t vl = 0u;
                        if (as_jcapture_raw(&soc, &v0, &vl) == 0) {
                            req_out->stream_include_usage_set = true;
                            req_out->stream_include_usage = (vl == 4u && memcmp(v0, "true", 4u) == 0);
                        }
                    } else {
                        const char *d0; size_t dl;
                        if (as_jcapture_raw(&soc, &d0, &dl) != 0) break;
                    }
                    as_jskip_ws(&soc);
                    if (soc.s < soc.end && *soc.s == ',') { soc.s++; as_jskip_ws(&soc); }
                }
            }
        } else {
            const char *d0; size_t dl;
            if (as_jcapture_raw(&c, &d0, &dl) != 0) { rc = -EINVAL; goto fail; }
        }

        as_jskip_ws(&c);
        if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); continue; }
        if (c.s < c.end && *c.s == '}') break;
        rc = -EINVAL; goto fail;
    }

    /* Wire up grammar / tools constraints */
    if (schema_raw && schema_len > 0u) {
        *schema_buf_out = (char *)malloc(schema_len + 1u);
        if (!*schema_buf_out) { rc = -ENOMEM; goto fail; }
        memcpy(*schema_buf_out, schema_raw, schema_len);
        (*schema_buf_out)[schema_len] = '\0';
        req_out->grammar_mode    = IK2_GRAMMAR_SCHEMA;
        req_out->json_schema_str = *schema_buf_out;
        req_out->json_schema_len = schema_len;
    } else if (tools_raw && tools_len > 2u && req_out->tool_choice != IK2_TOOL_CHOICE_NONE) {
        /* U19: Pending-tool Turn-0 auto-promotion (only when explicitly enabled and no prior tool result in history) */
        if (req_out->promote_turn0_tools && req_out->tool_choice == IK2_TOOL_CHOICE_AUTO) {
            bool has_tool_msg = false;
            for (size_t mi = 0u; mi < n_msgs; ++mi) {
                if (strcmp(msgs[mi].role, "tool") == 0) { has_tool_msg = true; break; }
            }
            if (!has_tool_msg) {
                req_out->tool_choice = IK2_TOOL_CHOICE_REQUIRED;
            }
        }
        *tools_buf_out = (char *)malloc(tools_len + 1u);
        if (!*tools_buf_out) { rc = -ENOMEM; goto fail; }
        memcpy(*tools_buf_out, tools_raw, tools_len);
        (*tools_buf_out)[tools_len] = '\0';
        req_out->grammar_mode   = IK2_GRAMMAR_SCHEMA;
        req_out->tools_json_str = *tools_buf_out;
        req_out->tools_json_len = tools_len;
        if (!explicit_tool_env) {
            /* Keep tool envelope invariant across `required`/`specific`/`auto` turns so
             * `[system + tools + user + assistant_tool_call]` hits IK2_RING_HIT_LIVE_EXACT (0 B copied)! */
            req_out->tool_envelope = (chat_fmt == IK2_CHAT_FMT_INKLING2)
                                         ? IK2_TOOL_ENV_INKLING2 : IK2_TOOL_ENV_XML_TAG;
        }
    } else if (explicit_json_obj) {
        req_out->grammar_mode = IK2_GRAMMAR_JSON_OBJECT;
    }

    /* Format deterministic, prefix-stable prompt: `[system + tools]` ALWAYS at index 0! */
    if (raw_prompt_override.buf) {
        *prompt_buf_out     = raw_prompt_override.buf;
        req_out->prompt     = raw_prompt_override.buf;
        req_out->prompt_len = raw_prompt_override.len;
    } else {
        as_sbuf_t pbuf;
        as_sb_init(&pbuf, body_len + 1536u);
        const bool has_tools    = (tools_raw && tools_len > 2u);
        const bool tools_active = (has_tools && req_out->tool_choice != IK2_TOOL_CHOICE_NONE);
        if (req_out->grammar_mode != IK2_GRAMMAR_NONE) {
            /* Constrained JSON / tool PDA starts directly at token 0 without `<|content_thinking|>` */
            req_out->reasoning_effort = 0.0f;
        }

        /* 1. Native Inkling-2-Mini emits `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>` FIRST
         *    whenever `tools` are provided (`chat_template.jinja` line 23), keeping prefix invariant even if a final
         *    synthesis turn sets `tool_choice: "none"`! */
        char *aliased_tools_tmp = NULL;
        const char *prompt_tools_raw = tools_raw;
        size_t prompt_tools_len      = tools_len;
        if (has_tools && req_out->compact_tool_wire && req_out->tool_choice != IK2_TOOL_CHOICE_NONE) {
            ik2_grammar_t tmp_g;
            if (ik2_grammar_init_openai_tools(&tmp_g, tools_raw, tools_len,
                                              req_out->tool_choice, req_out->specific_tool,
                                              req_out->tool_envelope, NULL, 0u) == 0 &&
                ik2_grammar_enable_compact_tool_wire(&tmp_g) == 0) {
                size_t acap = tools_len + 4096u;
                aliased_tools_tmp = (char *)malloc(acap);
                size_t alen = 0u;
                if (aliased_tools_tmp &&
                    ik2_grammar_alias_tools_json(&tmp_g, tools_raw, tools_len,
                                                 aliased_tools_tmp, acap, &alen) == 0) {
                    prompt_tools_raw = aliased_tools_tmp;
                    prompt_tools_len = alen;
                }
            }
            ik2_grammar_free(&tmp_g);
        }
        if (chat_fmt == IK2_CHAT_FMT_INKLING2 && has_tools) {
            as_append_inkling2_tool_declare(&pbuf, prompt_tools_raw, prompt_tools_len);
        }

        /* 2. Build prefix-stable system block (including canonical `response_format.json_schema` injection!) */
        as_sbuf_t sys_buf;
        as_sb_init(&sys_buf, 768u);
        size_t start_msg = 0u;
        while (start_msg < n_msgs && strcmp(msgs[start_msg].role, "system") == 0) {
            if (sys_buf.len > 0u && msgs[start_msg].content.len > 0u) as_sb_append_cstr(&sys_buf, "\n\n");
            as_sb_append_n(&sys_buf, msgs[start_msg].content.buf, msgs[start_msg].content.len);
            start_msg++;
        }

        if (schema_raw && schema_len > 0u) {
            /* Unwrap outer OpenAI `{"name":...,"strict":true,"schema":{...}}` wrapper if present */
            const char *eff_schema = schema_raw;
            size_t eff_schema_len  = schema_len;
            {
                as_jcur_t uc = { schema_raw, schema_raw + schema_len };
                as_jskip_ws(&uc);
                if (uc.s < uc.end && *uc.s == '{') {
                    uc.s++;
                    as_jskip_ws(&uc);
                    bool has_top_type = false;
                    const char *inner_s = NULL;
                    size_t inner_l = 0u;
                    while (uc.s < uc.end && *uc.s != '}') {
                        char uk[48];
                        if (as_jparse_str_fixed(&uc, uk, sizeof(uk)) != 0) break;
                        as_jskip_ws(&uc);
                        if (uc.s < uc.end && *uc.s == ':') uc.s++;
                        as_jskip_ws(&uc);
                        if (strcmp(uk, "type") == 0 || strcmp(uk, "properties") == 0) {
                            has_top_type = true;
                            const char *d0; size_t dl; (void)as_jcapture_raw(&uc, &d0, &dl);
                        } else if (strcmp(uk, "schema") == 0 && uc.s < uc.end && *uc.s == '{') {
                            (void)as_jcapture_raw(&uc, &inner_s, &inner_l);
                        } else {
                            const char *d0; size_t dl; (void)as_jcapture_raw(&uc, &d0, &dl);
                        }
                        as_jskip_ws(&uc);
                        if (uc.s < uc.end && *uc.s == ',') { uc.s++; as_jskip_ws(&uc); }
                    }
                    if (!has_top_type && inner_s && inner_l > 2u) {
                        eff_schema     = inner_s;
                        eff_schema_len = inner_l;
                    }
                }
            }
            if (sys_buf.len > 0u) as_sb_append_cstr(&sys_buf, "\n\n");
            as_sb_append_cstr(&sys_buf, "Output strict JSON matching this JSON Schema:\n");
            as_append_canonical_json(&sys_buf, eff_schema, eff_schema_len, false);
            as_sb_append_cstr(&sys_buf,
                "\nRules: Match every `enum` and `type` constraint in the schema (map symbols or spoken units to their corresponding schema enum code; choose a none/empty enum only when none is mentioned). "
                "Preserve every verbatim identifier, code, version, and final ISO YYYY-MM-DD date in relevant fields. "
                "When the input contains self-corrections or revised values, record ONLY the final agreed values—never include superseded pre-correction values anywhere. "
                "Set boolean flags strictly according to their schema description and the final state.");
        } else if (explicit_json_obj) {
            if (sys_buf.len > 0u) as_sb_append_cstr(&sys_buf, "\n\n");
            as_sb_append_cstr(&sys_buf, "Output a valid RFC-8259 JSON object.");
        } else if (has_tools && !(chat_fmt == IK2_CHAT_FMT_INKLING2 &&
                                  (req_out->tool_envelope == IK2_TOOL_ENV_INKLING2 || !explicit_tool_env))) {
            if (sys_buf.len > 0u) as_sb_append_cstr(&sys_buf, "\n\n");
            if (req_out->tool_envelope == IK2_TOOL_ENV_XML_TAG) {
                as_sb_append_cstr(&sys_buf,
                    "# Tools\nWhen a tool call is appropriate, respond with:\n"
                    "<tool_call>\n{\"name\": \"<tool_name>\", \"arguments\": {...}}\n</tool_call>\n"
                    "If required information is missing or no tool applies, reply directly to the user.\n"
                    "Available tools:\n");
            } else if (req_out->tool_envelope == IK2_TOOL_ENV_MULTI_JSON) {
                as_sb_append_cstr(&sys_buf,
                    "# Tools\nRespond with {\"tool_calls\": [{\"name\": \"<tool_name>\", \"arguments\": {...}}]} "
                    "using the available tools:\n");
            } else {
                as_sb_append_cstr(&sys_buf,
                    "# Tools\nRespond with a JSON tool call {\"name\": \"<tool_name>\", \"arguments\": {...}} "
                    "using the available tools:\n");
            }
            if (chat_fmt != IK2_CHAT_FMT_INKLING2) {
                as_sb_append_n(&sys_buf, prompt_tools_raw, prompt_tools_len);
            }
        }
        free(aliased_tools_tmp);
        if (sys_buf.len > 0u) {
            as_append_role_turn(&pbuf, chat_fmt, "system", sys_buf.buf, sys_buf.len);
        }
        free(sys_buf.buf);

        /* 3. Emit Inkling-2-Mini `Thinking effort level: <num>` before first non-system message (`chat_template.jinja` lines 45-48) */
        if (chat_fmt == IK2_CHAT_FMT_INKLING2) {
            as_append_inkling2_thinking_effort(&pbuf, req_out->reasoning_effort);
        }

        /* 4. Format conversation turns (`user` / `assistant` / `tool`) */
        for (size_t i = start_msg; i < n_msgs; ++i) {
            const char *r = msgs[i].role;
            if (strcmp(r, "function") == 0) r = "tool";

            if (chat_fmt == IK2_CHAT_FMT_INKLING2) {
                if (strcmp(r, "assistant") == 0) {
                    if (msgs[i].reasoning.len > 0u) {
                        as_sb_append_cstr(&pbuf, "<|message_model|><|content_thinking|>");
                        as_sb_append_n(&pbuf, msgs[i].reasoning.buf, msgs[i].reasoning.len);
                        as_sb_append_cstr(&pbuf, "<|end_message|>");
                    }
                    bool has_tc = (msgs[i].tcalls_raw && msgs[i].tcalls_len > 0u);
                    if (msgs[i].content.len > 0u || (!has_tc && msgs[i].reasoning.len == 0u)) {
                        as_sb_append_cstr(&pbuf, "<|message_model|><|content_text|>");
                        as_sb_append_n(&pbuf, msgs[i].content.buf, msgs[i].content.len);
                        as_sb_append_cstr(&pbuf, "<|end_message|>");
                    }
                    if (has_tc) {
                        ik2_tool_envelope_t hist_env = (!explicit_tool_env || req_out->tool_envelope == IK2_TOOL_ENV_INKLING2)
                                                           ? IK2_TOOL_ENV_INKLING2 : req_out->tool_envelope;
                        if (hist_env == IK2_TOOL_ENV_INKLING2) {
                            as_format_msg_tool_calls(&pbuf, msgs[i].tcalls_raw, msgs[i].tcalls_len,
                                                     IK2_TOOL_ENV_INKLING2);
                        } else {
                            as_sbuf_t tcb;
                            as_sb_init(&tcb, 128u);
                            as_format_msg_tool_calls(&tcb, msgs[i].tcalls_raw, msgs[i].tcalls_len,
                                                     req_out->tool_envelope);
                            as_sb_append_cstr(&pbuf, "<|message_model|><|content_text|>");
                            as_sb_append_n(&pbuf, tcb.buf, tcb.len);
                            as_sb_append_cstr(&pbuf, "<|end_message|>");
                            free(tcb.buf);
                        }
                    }
                    as_sb_append_cstr(&pbuf, "<|content_model_end_sampling|>");
                } else if (strcmp(r, "tool") == 0) {
                    char resolved_fn[64];
                    as_resolve_tool_msg_name(msgs, i, resolved_fn);
                    for (uint32_t im = 0u; im < msgs[i].num_images; ++im) {
                        as_sb_append_cstr(&pbuf, "<|message_tool|><|content_image|><|unused_200054|><|end_message|>");
                    }
                    as_sb_append_cstr(&pbuf, "<|message_tool|>");
                    if (resolved_fn[0]) as_sb_append_cstr(&pbuf, resolved_fn);
                    as_sb_append_cstr(&pbuf, "<|content_text|>");
                    as_sb_append_n(&pbuf, msgs[i].content.buf, msgs[i].content.len);
                    as_sb_append_cstr(&pbuf, "<|end_message|>");
                } else {
                    for (uint32_t im = 0u; im < msgs[i].num_images; ++im) {
                        as_sb_append_cstr(&pbuf, "<|message_user|><|content_image|><|unused_200054|><|end_message|>");
                    }
                    if (msgs[i].content.len > 0u || msgs[i].num_images == 0u) {
                        as_append_role_turn(&pbuf, chat_fmt, r, msgs[i].content.buf, msgs[i].content.len);
                    }
                }
            } else {
                if (msgs[i].tcalls_raw && msgs[i].tcalls_len > 0u) {
                    as_format_msg_tool_calls(&msgs[i].content, msgs[i].tcalls_raw, msgs[i].tcalls_len,
                                             req_out->tool_envelope);
                } else if (strcmp(r, "tool") == 0) {
                    as_sbuf_t wrapped;
                    as_sb_init(&wrapped, msgs[i].content.len + 96u);
                    as_sb_append_cstr(&wrapped, "<tool_response");
                    if (msgs[i].name[0]) {
                        as_sb_append_cstr(&wrapped, " name=\"");
                        as_sb_append_cstr(&wrapped, msgs[i].name);
                        as_sb_append_n(&wrapped, "\"", 1u);
                    }
                    if (msgs[i].tool_call_id[0]) {
                        as_sb_append_cstr(&wrapped, " id=\"");
                        as_sb_append_cstr(&wrapped, msgs[i].tool_call_id);
                        as_sb_append_n(&wrapped, "\"", 1u);
                    }
                    as_sb_append_cstr(&wrapped, ">\n");
                    as_sb_append_n(&wrapped, msgs[i].content.buf, msgs[i].content.len);
                    as_sb_append_cstr(&wrapped, "\n</tool_response>");
                    free(msgs[i].content.buf);
                    msgs[i].content = wrapped;
                }
                as_append_role_turn(&pbuf, chat_fmt, r, msgs[i].content.buf, msgs[i].content.len);
            }
        }

        const bool native_ink2_tools = (chat_fmt == IK2_CHAT_FMT_INKLING2 && tools_active &&
                                        req_out->tool_envelope == IK2_TOOL_ENV_INKLING2);
        const bool allow_thinking    = (chat_fmt == IK2_CHAT_FMT_INKLING2 &&
                                        req_out->reasoning_effort > 1e-6f &&
                                        req_out->grammar_mode == IK2_GRAMMAR_NONE);
        as_append_assistant_open_ex(&pbuf, chat_fmt, native_ink2_tools, allow_thinking);
        if (pbuf.oom) { free(pbuf.buf); rc = -ENOMEM; goto fail; }

        *prompt_buf_out     = pbuf.buf;
        req_out->prompt     = pbuf.buf;
        req_out->prompt_len = pbuf.len;
    }

    for (size_t i = 0u; i < n_msgs; ++i) {
        free(msgs[i].content.buf);
        free(msgs[i].reasoning.buf);
    }
    return 0;

fail:
    if (err_buf && err_cap && err_buf[0] == '\0') {
        snprintf(err_buf, err_cap, "failed to parse OpenAI chat request JSON (err=%d)", rc);
    }
    free(raw_prompt_override.buf);
    free(*prompt_buf_out); *prompt_buf_out = NULL;
    free(*schema_buf_out); *schema_buf_out = NULL;
    free(*tools_buf_out);  *tools_buf_out  = NULL;
    ik2_agent_request_free_images(req_out);
    for (size_t i = 0u; i < n_msgs; ++i) {
        free(msgs[i].content.buf);
        free(msgs[i].reasoning.buf);
    }
    return rc;
}

static bool as_parse_single_call_obj(as_jcur_t *c, uint32_t call_idx, ik2_parsed_tool_call_t *out) {
    as_jskip_ws(c);
    if (c->s >= c->end || *c->s != '{') return false;
    c->s++;
    char fname[64] = {0};
    const char *args_raw = NULL;
    size_t args_len = 0u;
    bool ok = true;

    as_jskip_ws(c);
    while (c->s < c->end && *c->s != '}') {
        char k[48];
        if (as_jparse_str_fixed(c, k, sizeof(k)) != 0) { ok = false; break; }
        as_jskip_ws(c);
        if (c->s >= c->end || *c->s != ':') { ok = false; break; }
        c->s++;
        as_jskip_ws(c);

        if (strcmp(k, "name") == 0) {
            if (as_jparse_str_fixed(c, fname, sizeof(fname)) != 0) { ok = false; break; }
        } else if (strcmp(k, "args") == 0 || strcmp(k, "arguments") == 0 || strcmp(k, "parameters") == 0) {
            if (as_jcapture_raw(c, &args_raw, &args_len) != 0) { ok = false; break; }
        } else {
            const char *d0; size_t dl;
            if (as_jcapture_raw(c, &d0, &dl) != 0) { ok = false; break; }
        }
        as_jskip_ws(c);
        if (c->s < c->end && *c->s == ',') { c->s++; as_jskip_ws(c); continue; }
        if (c->s < c->end && *c->s == '}') break;
        ok = false; break;
    }
    if (!ok || c->s >= c->end || *c->s != '}' || fname[0] == '\0') return false;
    c->s++;

    snprintf(out->id, sizeof(out->id), "call_ik2_%u", call_idx);
    snprintf(out->name, sizeof(out->name), "%s", fname);
    if (args_raw && args_len > 0u) {
        if (args_raw[0] == '"') {
            as_jcur_t ac = { args_raw, args_raw + args_len };
            as_sbuf_t asb;
            as_sb_init(&asb, args_len + 8u);
            if (as_jparse_str_sb(&ac, &asb) == 0) out->arguments_json = asb.buf;
            else { free(asb.buf); out->arguments_json = NULL; }
        } else {
            out->arguments_json = (char *)malloc(args_len + 1u);
            if (out->arguments_json) {
                memcpy(out->arguments_json, args_raw, args_len);
                out->arguments_json[args_len] = '\0';
            }
        }
    } else {
        out->arguments_json = (char *)malloc(3u);
        if (out->arguments_json) strcpy(out->arguments_json, "{}");
    }
    return out->arguments_json != NULL;
}

uint32_t ik2_agent_extract_tool_calls(const char *output_text, size_t len,
                                      uint32_t expected_num_tools,
                                      ik2_parsed_tool_call_t out_calls[16]) {
    if (!output_text || len == 0u || !out_calls || expected_num_tools == 0u) return 0u;
    uint32_t n_found = 0u;

    const char *p = output_text;
    const char *end = output_text + len;

    /* 0. Native Inkling-2-Mini `<fn_name><|content_invoke_tool_json|>{"name":"<fn>","args":{...}}<|end_message|>` */
    while (p < end && n_found < 16u) {
        const char *itag = as_memmem(p, (size_t)(end - p), "<|content_invoke_tool_json|>", 28u);
        if (!itag) break;
        const char *body = itag + 28u;
        as_jcur_t jc = { body, end };
        if (as_parse_single_call_obj(&jc, n_found, &out_calls[n_found])) {
            n_found++;
            as_jskip_ws(&jc);
            if ((size_t)(end - jc.s) >= 15u && memcmp(jc.s, "<|end_message|>", 15u) == 0) {
                p = jc.s + 15u;
            } else {
                p = jc.s;
            }
        } else {
            p = body;
        }
    }
    if (n_found > 0u) return n_found;

    /* 1. Bounded scan for `<tool_call> ... </tool_call>` blocks (JSON-string-safe!) */
    p = output_text;
    while (p < end && n_found < 16u) {
        const char *tag = as_memmem(p, (size_t)(end - p), "<tool_call>", 11u);
        if (!tag) break;
        const char *body = tag + 11u;
        as_jcur_t jc = { body, end };
        if (as_parse_single_call_obj(&jc, n_found, &out_calls[n_found])) {
            n_found++;
            as_jskip_ws(&jc);
            if ((size_t)(end - jc.s) >= 12u && memcmp(jc.s, "</tool_call>", 12u) == 0) {
                p = jc.s + 12u;
            } else {
                p = jc.s;
            }
        } else {
            p = body;
        }
    }
    if (n_found > 0u) return n_found;

    if (expected_num_tools == 0u) return 0u;

    /* 2. Pure JSON: inspect TOP-LEVEL object keys (never confused by nested "tool_calls" argument keys!) */
    as_jcur_t root_c = { output_text, end };
    as_jskip_ws(&root_c);
    if (root_c.s >= root_c.end || *root_c.s != '{') return 0u;

    as_jcur_t kc = { root_c.s + 1, end };
    as_jskip_ws(&kc);
    while (kc.s < kc.end && *kc.s != '}') {
        char top_k[48];
        if (as_jparse_str_fixed(&kc, top_k, sizeof(top_k)) != 0) break;
        as_jskip_ws(&kc);
        if (kc.s >= kc.end || *kc.s != ':') break;
        kc.s++;
        as_jskip_ws(&kc);
        if (strcmp(top_k, "tool_calls") == 0 && kc.s < kc.end && *kc.s == '[') {
            kc.s++;
            as_jskip_ws(&kc);
            while (kc.s < kc.end && *kc.s != ']' && n_found < 16u) {
                if (!as_parse_single_call_obj(&kc, n_found, &out_calls[n_found])) break;
                n_found++;
                as_jskip_ws(&kc);
                if (kc.s < kc.end && *kc.s == ',') { kc.s++; as_jskip_ws(&kc); }
            }
            if (n_found > 0u) return n_found;
            break;
        } else if (strcmp(top_k, "dag") == 0 && kc.s < kc.end && *kc.s == '[') {
            /* U27: Extract 1-turn `$ref` multi-tool DAG in topological order */
            ik2_tool_dag_t dag;
            if (ik2_tool_dag_parse(root_c.s, (size_t)(end - root_c.s), &dag, NULL, 0u) == 0 &&
                dag.num_nodes > 0u) {
                uint32_t take = (dag.num_nodes < 16u) ? dag.num_nodes : 16u;
                for (uint32_t ti = 0u; ti < take; ++ti) {
                    const ik2_tool_dag_node_t *dn = &dag.nodes[dag.topo_order[ti]];
                    snprintf(out_calls[ti].id, sizeof(out_calls[ti].id), "%s", dn->id);
                    snprintf(out_calls[ti].name, sizeof(out_calls[ti].name), "%s", dn->tool);
                    out_calls[ti].arguments_json = strdup(dn->args_json ? dn->args_json : "{}");
                    n_found++;
                }
                ik2_tool_dag_free(&dag);
                if (n_found > 0u) return n_found;
            }
            break;
        } else {
            const char *d0; size_t dl;
            if (as_jcapture_raw(&kc, &d0, &dl) != 0) break;
        }
        as_jskip_ws(&kc);
        if (kc.s < kc.end && *kc.s == ',') { kc.s++; as_jskip_ws(&kc); continue; }
        break;
    }

    if (as_parse_single_call_obj(&root_c, 0u, &out_calls[0])) {
        return 1u;
    }
    return 0u;
}

bool ik2_agent_filter_framing_piece(const char *piece, size_t plen,
                                    const ik2_stop_set_t *stops,
                                    bool *in_thinking_io,
                                    bool *stream_only_out) {
    if (stream_only_out) *stream_only_out = false;
    if (!piece || plen == 0u) return true;

    /* Never intercept a piece that the caller explicitly configured in `--stop` */
    if (stops && stops->count > 0u) {
        for (uint32_t i = 0u; i < stops->count; ++i) {
            if (stops->lens[i] == plen && memcmp(stops->seqs[i], piece, plen) == 0) {
                return true;
            }
        }
    }

    if (plen == 20u && memcmp(piece, "<|content_thinking|>", 20u) == 0) {
        if (in_thinking_io) *in_thinking_io = true;
        return false;
    }
    if (plen == 15u && memcmp(piece, "<|end_message|>", 15u) == 0) {
        if (in_thinking_io) *in_thinking_io = false;
        return false;
    }
    if (in_thinking_io && *in_thinking_io) {
        return false;
    }
    if ((plen == 16u && memcmp(piece, "<|content_text|>", 16u) == 0) ||
        (plen == 17u && memcmp(piece, "<|message_model|>", 17u) == 0)) {
        if (stream_only_out) *stream_only_out = true;
        return true;
    }
    if (plen == 30u && memcmp(piece, "<|content_model_end_sampling|>", 30u) == 0) {
        return false;
    }
    return true;
}

void ik2_agent_clean_response_text(ik2_agent_response_t *resp) {
    if (!resp || !resp->text) return;
    if (resp->num_tool_calls > 0u) {
        /* HTTP/JSONL formatters emit `"content":null,"tool_calls":[...]` when `num_tool_calls > 0`;
         * keep raw tool payload in `resp->text` for one-shot `--raw-output` CLI parity with live streaming. */
        return;
    }
    while (resp->text_len >= 16u) {
        if (resp->text_len >= 17u && memcmp(resp->text, "<|message_model|>", 17u) == 0) {
            memmove(resp->text, resp->text + 17u, resp->text_len - 17u + 1u);
            resp->text_len -= 17u;
        } else if (memcmp(resp->text, "<|content_text|>", 16u) == 0) {
            memmove(resp->text, resp->text + 16u, resp->text_len - 16u + 1u);
            resp->text_len -= 16u;
        } else {
            break;
        }
    }
    if (resp->text_len >= 15u &&
        memcmp(resp->text + resp->text_len - 15u, "<|end_message|>", 15u) == 0) {
        resp->text_len -= 15u;
        resp->text[resp->text_len] = '\0';
    }
}

/* ============================================================================
 * 4. HTTP/1.1 (`/v1/chat/completions` + SSE) & JSONL Stdio Server
 * ============================================================================ */

static int as_send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0u;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) return -EPIPE;
        sent += (size_t)n;
    }
    return 0;
}

typedef struct {
    int                         fd;
    const char                 *model_name;
    uint64_t                    req_id;
    bool                        sent_role;
    bool                        tools_active;
    bool                        force_tool;
    ik2_tool_envelope_t         tool_env;
    bool                        decided_mode;
    bool                        in_tool_env;
    char                        lead_buf[32];
    size_t                      lead_len;
    /* U26: Mid-stream speculative read-only SSE tool overlap */
    const ik2_agent_request_t  *req;
    as_sbuf_t                   tool_acc;
    bool                        tool_acc_init;
    uint32_t                    early_dispatched;
    char                        early_ids[16][128];
} as_sse_ctx_t;

static void as_sse_ctx_free(as_sse_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->tool_acc_init) {
        free(ctx->tool_acc.buf);
        ctx->tool_acc.buf = NULL;
        ctx->tool_acc.len = 0u;
        ctx->tool_acc.cap = 0u;
        ctx->tool_acc_init = false;
    }
}

static bool as_is_readonly_tool(const ik2_agent_request_t *req, const char *tool_name) {
    if (!req || !tool_name || !tool_name[0]) return false;
    for (uint32_t i = 0u; i < req->num_readonly_tools && i < 32u; ++i) {
        if (strcmp(req->readonly_tools[i], tool_name) == 0) return true;
    }
    return false;
}

static bool as_sse_send_early_readonly_tool(as_sse_ctx_t *ctx, uint32_t idx,
                                            const ik2_parsed_tool_call_t *tc) {
    as_sbuf_t pkt;
    as_sb_init(&pkt, 512u);
    char head[128];
    snprintf(head, sizeof(head),
             "data: {\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion.chunk\",\"model\":",
             (unsigned long long)ctx->req_id);
    as_sb_append_cstr(&pkt, head);
    as_sb_append_json_escaped(&pkt, ctx->model_name, strlen(ctx->model_name));
    as_sb_append_cstr(&pkt, ",\"choices\":[{\"index\":0,\"delta\":{");
    if (!ctx->sent_role) {
        as_sb_append_cstr(&pkt, "\"role\":\"assistant\",");
        ctx->sent_role = true;
    }
    char tidx[48];
    snprintf(tidx, sizeof(tidx), "\"tool_calls\":[{\"index\":%u,\"id\":", idx);
    as_sb_append_cstr(&pkt, tidx);
    as_sb_append_json_escaped(&pkt, tc->id, strlen(tc->id));
    as_sb_append_cstr(&pkt, ",\"type\":\"function\",\"x_readonly\":true,\"x_speculative_dispatch\":true,\"function\":{\"name\":");
    as_sb_append_json_escaped(&pkt, tc->name, strlen(tc->name));
    as_sb_append_cstr(&pkt, ",\"arguments\":");
    const char *aj = tc->arguments_json ? tc->arguments_json : "{}";
    as_sb_append_json_escaped(&pkt, aj, strlen(aj));
    as_sb_append_cstr(&pkt, "}}]},\"finish_reason\":null}]}\n\n");
    int rc = as_send_all(ctx->fd, pkt.buf, pkt.len);
    free(pkt.buf);
    return rc == 0;
}

static bool as_sse_maybe_dispatch_readonly(as_sse_ctx_t *ctx, const char *piece, size_t len) {
    if (!ctx || !ctx->req || ctx->req->num_readonly_tools == 0u || ctx->req->compact_tool_wire) {
        return true;
    }
    if (!ctx->tool_acc_init) {
        as_sb_init(&ctx->tool_acc, 512u);
        ctx->tool_acc_init = true;
    }
    if (ctx->tool_acc.len + len > (256u * 1024u)) return true;
    as_sb_append_n(&ctx->tool_acc, piece, len);

    /* Fast-path: only scan when the incoming piece can close a JSON object or XML tag */
    bool may_close = false;
    for (size_t i = 0u; i < len; ++i) {
        if (piece[i] == '}' || piece[i] == '>') { may_close = true; break; }
    }
    if (!may_close) return true;

    ik2_parsed_tool_call_t parsed[16];
    memset(parsed, 0, sizeof(parsed));
    uint32_t np = ik2_agent_extract_tool_calls(ctx->tool_acc.buf, ctx->tool_acc.len, 16u, parsed);
    bool ok = true;
    for (uint32_t i = ctx->early_dispatched; i < np && i < 16u; ++i) {
        if (!as_is_readonly_tool(ctx->req, parsed[i].name)) {
            /* Stop early-dispatching past a non-readonly barrier to preserve sequential index order */
            break;
        }
        const char *aj = parsed[i].arguments_json;
        if (!aj || aj[0] != '{') break;
        size_t alen = strlen(aj);
        if (alen < 2u || aj[alen - 1u] != '}') break;
        snprintf(ctx->early_ids[i], sizeof(ctx->early_ids[i]), "%s", parsed[i].id);
        if (!as_sse_send_early_readonly_tool(ctx, i, &parsed[i])) {
            ok = false;
            break;
        }
        ctx->early_dispatched = i + 1u;
    }
    for (uint32_t i = 0u; i < np && i < 16u; ++i) {
        free(parsed[i].arguments_json);
    }
    return ok;
}

static bool as_sse_send_delta(as_sse_ctx_t *ctx, const char *piece, size_t len, bool role_only) {
    as_sbuf_t pkt;
    as_sb_init(&pkt, len + 256u);
    char idbuf[128];
    snprintf(idbuf, sizeof(idbuf), "data: {\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion.chunk\",\"model\":",
             (unsigned long long)ctx->req_id);
    as_sb_append_cstr(&pkt, idbuf);
    as_sb_append_json_escaped(&pkt, ctx->model_name, strlen(ctx->model_name));
    as_sb_append_cstr(&pkt, ",\"choices\":[{\"index\":0,\"delta\":{");
    bool need_comma = false;
    if (!ctx->sent_role) {
        as_sb_append_cstr(&pkt, "\"role\":\"assistant\"");
        ctx->sent_role = true;
        need_comma = true;
    }
    if (!role_only) {
        if (need_comma) as_sb_append_n(&pkt, ",", 1u);
        as_sb_append_cstr(&pkt, "\"content\":");
        as_sb_append_json_escaped(&pkt, piece, len);
    }
    as_sb_append_cstr(&pkt, "},\"finish_reason\":null}]}\n\n");
    int rc = as_send_all(ctx->fd, pkt.buf, pkt.len);
    free(pkt.buf);
    return rc == 0;
}

static bool as_sse_stream_cb(const char *piece, size_t len, void *user_ctx) {
    as_sse_ctx_t *ctx = (as_sse_ctx_t *)user_ctx;
    if (!ctx || ctx->fd < 0 || len == 0u) return true;

    if (len == 15u && memcmp(piece, "<|end_message|>", 15u) == 0) return true;

    if (ctx->tools_active && ctx->tool_env == IK2_TOOL_ENV_INKLING2) {
        if (ctx->force_tool) {
            ctx->decided_mode = true;
            ctx->in_tool_env  = true;
            if (!ctx->sent_role && !as_sse_send_delta(ctx, NULL, 0u, true)) return false;
            return as_sse_maybe_dispatch_readonly(ctx, piece, len);
        }
        if (!ctx->decided_mode) {
            ctx->decided_mode = true;
            if (len == 16u && memcmp(piece, "<|content_text|>", 16u) == 0) {
                /* Token 1 `<|content_text|>` unambiguously commits to natural prose! */
                ctx->in_tool_env = false;
                if (!ctx->sent_role) return as_sse_send_delta(ctx, NULL, 0u, true);
                return true;
            }
            /* Token 1 `<fn_name>` unambiguously commits to native tool invocation! */
            ctx->in_tool_env = true;
            if (!ctx->sent_role && !as_sse_send_delta(ctx, NULL, 0u, true)) return false;
            return as_sse_maybe_dispatch_readonly(ctx, piece, len);
        }
        if (ctx->in_tool_env) return as_sse_maybe_dispatch_readonly(ctx, piece, len);
        if ((len == 17u && memcmp(piece, "<|message_model|>", 17u) == 0) ||
            (len == 28u && memcmp(piece, "<|content_invoke_tool_json|>", 28u) == 0)) {
            ctx->in_tool_env = true;
            return as_sse_maybe_dispatch_readonly(ctx, piece, len);
        }
        if (len == 16u && memcmp(piece, "<|content_text|>", 16u) == 0) return true;
        return as_sse_send_delta(ctx, piece, len, false);
    }

    if ((len == 16u && memcmp(piece, "<|content_text|>", 16u) == 0) ||
        (len == 17u && memcmp(piece, "<|message_model|>", 17u) == 0) ||
        (len == 15u && memcmp(piece, "<|end_message|>", 15u) == 0)) {
        return true;
    }

    if (ctx->tools_active) {
        if (ctx->force_tool) {
            ctx->decided_mode = true;
            ctx->in_tool_env  = true;
            if (!ctx->sent_role && !as_sse_send_delta(ctx, NULL, 0u, true)) return false;
            return as_sse_maybe_dispatch_readonly(ctx, piece, len);
        }
        if (!ctx->decided_mode) {
            size_t room = sizeof(ctx->lead_buf) - ctx->lead_len;
            size_t take = (len < room) ? len : room;
            if (take > 0u) {
                memcpy(ctx->lead_buf + ctx->lead_len, piece, take);
                ctx->lead_len += take;
            }
            size_t ws = 0u;
            while (ws < ctx->lead_len && (unsigned char)ctx->lead_buf[ws] <= ' ') ws++;
            const char *pat = (ctx->tool_env == IK2_TOOL_ENV_XML_TAG) ? "<tool_call>" : "{";
            size_t pat_len  = strlen(pat);
            size_t avail    = ctx->lead_len - ws;
            if (avail == 0u && ctx->lead_len < 8u) {
                return true; /* Wait for first non-whitespace byte */
            }
            size_t cmp_n = (avail < pat_len) ? avail : pat_len;
            if (cmp_n > 0u && memcmp(ctx->lead_buf + ws, pat, cmp_n) == 0) {
                if (avail >= pat_len) {
                    ctx->decided_mode = true;
                    ctx->in_tool_env  = true;
                    if (!ctx->sent_role && !as_sse_send_delta(ctx, NULL, 0u, true)) return false;
                    if (!as_sse_maybe_dispatch_readonly(ctx, ctx->lead_buf, ctx->lead_len)) return false;
                    ctx->lead_len = 0u;
                    if (take < len && !as_sse_maybe_dispatch_readonly(ctx, piece + take, len - take)) return false;
                }
                return true;
            }
            /* Not a tool envelope: flush held prefix + any remaining bytes of `piece` as normal content! */
            ctx->decided_mode = true;
            ctx->in_tool_env  = false;
            if (ctx->lead_len > 0u) {
                if (!as_sse_send_delta(ctx, ctx->lead_buf, ctx->lead_len, false)) return false;
                ctx->lead_len = 0u;
            }
            if (take < len) {
                return as_sse_send_delta(ctx, piece + take, len - take, false);
            }
            return true;
        }
        if (ctx->in_tool_env) {
            return as_sse_maybe_dispatch_readonly(ctx, piece, len); /* Suppress raw tool XML/JSON; early-dispatch x_readonly */
        }
    }

    return as_sse_send_delta(ctx, piece, len, false);
}

static void as_format_completion_json(as_sbuf_t *out,
                                      uint64_t req_id,
                                      const char *model_name,
                                      const ik2_agent_response_t *resp) {
    char head[160];
    snprintf(head, sizeof(head),
             "{\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":",
             (unsigned long long)req_id, (long long)time(NULL));
    as_sb_append_cstr(out, head);
    as_sb_append_json_escaped(out, model_name, strlen(model_name));
    as_sb_append_cstr(out, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",");

    if (resp->num_tool_calls > 0u) {
        as_sb_append_cstr(out, "\"content\":null,\"tool_calls\":[");
        for (uint32_t i = 0u; i < resp->num_tool_calls; ++i) {
            if (i > 0u) as_sb_append_n(out, ",", 1u);
            as_sb_append_cstr(out, "{\"id\":");
            as_sb_append_json_escaped(out, resp->tool_calls[i].id, strlen(resp->tool_calls[i].id));
            as_sb_append_cstr(out, ",\"type\":\"function\",\"function\":{\"name\":");
            as_sb_append_json_escaped(out, resp->tool_calls[i].name, strlen(resp->tool_calls[i].name));
            as_sb_append_cstr(out, ",\"arguments\":");
            const char *aj = resp->tool_calls[i].arguments_json ? resp->tool_calls[i].arguments_json : "{}";
            as_sb_append_json_escaped(out, aj, strlen(aj));
            as_sb_append_cstr(out, "}}");
        }
        as_sb_append_cstr(out, "]},\"finish_reason\":\"tool_calls\"}],");
    } else {
        as_sb_append_cstr(out, "\"content\":");
        as_sb_append_json_escaped(out, resp->text ? resp->text : "", resp->text_len);
        const char *fr = (resp->hit_eos || resp->stopped_by_seq) ? "stop" : "length";
        as_sb_append_cstr(out, "},\"finish_reason\":\"");
        as_sb_append_cstr(out, fr);
        as_sb_append_cstr(out, "\"}],");
    }

    char usage[512];
    const char *rmode = (resp->ring_mode == IK2_RING_HIT_LIVE_EXACT) ? "live_exact"
                      : ((resp->ring_mode == IK2_RING_HIT_CHECKPOINT) ? "ram_checkpoint" : "cold");
    double acc_pct = (resp->spec_drafted > 0u)
                         ? (100.0 * (double)resp->spec_accepted / (double)resp->spec_drafted) : 0.0;
    snprintf(usage, sizeof(usage),
             "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
             "\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
             "\"x_exl3deck_telemetry\":{\"prefill_ms\":%.3f,\"ttft_ms\":%.3f,\"decode_ms\":%.3f,"
             "\"decode_tps\":%.2f,\"total_ms\":%.3f,\"lcp_cached_tokens\":%u,\"ring_mode\":\"%s\","
             "\"grammar_forced_tokens\":%u,\"sam_accepted_tokens\":%u,"
             "\"spec_cycles\":%u,\"spec_drafted\":%u,\"spec_accepted\":%u,\"spec_accept_pct\":%.1f,"
             "\"logits_sane\":%s}}",
             resp->prompt_tokens, resp->generated_tokens,
             resp->prompt_tokens + resp->generated_tokens, resp->cached_tokens,
             resp->prefill_ms, resp->ttft_ms, resp->decode_ms, resp->decode_tps, resp->total_ms,
             resp->cached_tokens, rmode, resp->grammar_forced_tokens, resp->sam_accepted_tokens,
             resp->spec_cycles, resp->spec_drafted, resp->spec_accepted, acc_pct,
             resp->logits_sane ? "true" : "false");
    as_sb_append_cstr(out, usage);
}

static void as_send_http_json_ex(int fd, int status_code, const char *status_text,
                                 const char *json_body, size_t body_len, bool allow_cors) {
    char hdr[512];
    int hlen = allow_cors
        ? snprintf(hdr, sizeof(hdr),
                   "HTTP/1.1 %d %s\r\n"
                   "Content-Type: application/json\r\n"
                   "Access-Control-Allow-Origin: *\r\n"
                   "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                   "Content-Length: %zu\r\n"
                   "Connection: close\r\n\r\n",
                   status_code, status_text, body_len)
        : snprintf(hdr, sizeof(hdr),
                   "HTTP/1.1 %d %s\r\n"
                   "Content-Type: application/json\r\n"
                   "Content-Length: %zu\r\n"
                   "Connection: close\r\n\r\n",
                   status_code, status_text, body_len);
    if (hlen > 0) {
        size_t send_h = ((size_t)hlen < sizeof(hdr)) ? (size_t)hlen : (sizeof(hdr) - 1u);
        (void)as_send_all(fd, hdr, send_h);
    }
    if (body_len > 0u && json_body) (void)as_send_all(fd, json_body, body_len);
}

static void as_send_http_json(int fd, int status_code, const char *status_text,
                              const char *json_body, size_t body_len) {
    as_send_http_json_ex(fd, status_code, status_text, json_body, body_len, true);
}

static bool as_header_find_value(const char *raw_hdr, size_t hdr_len,
                                 const char *name_lower, char *val_out, size_t val_cap) {
    if (val_out && val_cap > 0u) val_out[0] = '\0';
    if (!raw_hdr || hdr_len == 0u || !name_lower) return false;
    const size_t nlen = strlen(name_lower);
    const char *end = raw_hdr + hdr_len;
    const char *line = strstr(raw_hdr, "\r\n");
    if (!line || line >= end) return false;
    line += 2;
    while (line < end) {
        const char *nl = strstr(line, "\r\n");
        if (!nl || nl > end) nl = end;
        if (nl == line) break;
        if ((size_t)(nl - line) > nlen && line[nlen] == ':') {
            bool match = true;
            for (size_t i = 0u; i < nlen; ++i) {
                char ch = line[i];
                if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
                if (ch != name_lower[i]) { match = false; break; }
            }
            if (match) {
                if (val_out && val_cap > 0u) {
                    const char *vp = line + nlen + 1u;
                    while (vp < nl && (*vp == ' ' || *vp == '\t')) vp++;
                    const char *ve = nl;
                    while (ve > vp && (ve[-1] == ' ' || ve[-1] == '\t')) ve--;
                    size_t vlen = (size_t)(ve - vp);
                    if (vlen >= val_cap) vlen = val_cap - 1u;
                    memcpy(val_out, vp, vlen);
                    val_out[vlen] = '\0';
                }
                return true;
            }
        }
        line = nl + 2;
    }
    return false;
}

static void as_set_fd_nonblock(int fd, bool nb) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return;
    if (nb) flags |= O_NONBLOCK;
    else    flags &= ~O_NONBLOCK;
    (void)fcntl(fd, F_SETFL, flags);
}

static bool as_ascii_contains_ci(const char *hay, const char *needle_lower) {
    if (!hay || !needle_lower || !needle_lower[0]) return false;
    size_t nlen = strlen(needle_lower);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0u;
        while (i < nlen && p[i]) {
            char ch = p[i];
            if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
            if (ch != needle_lower[i]) break;
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}

/*
 * U25: Incremental RFC 9112 `Transfer-Encoding: chunked` body decoder.
 * Returns 0 on valid prefix (with `*complete_out` set when final `0\r\n...\r\n` arrived),
 * -EFBIG if decoded payload exceeds 8 MiB, -EINVAL on malformed framing.
 */
static int as_decode_chunked_body(const char *src, size_t src_len,
                                  char **out_buf, size_t *out_len,
                                  bool *complete_out) {
    *complete_out = false;
    *out_buf = NULL;
    *out_len = 0u;

    as_sbuf_t dec;
    as_sb_init(&dec, (src_len > 256u) ? src_len : 256u);
    if (!dec.buf) return -ENOMEM;

    size_t pos = 0u;
    for (;;) {
        const char *line = src + pos;
        size_t rem = src_len - pos;
        const char *crlf = NULL;
        for (size_t i = 0u; i + 1u < rem; ++i) {
            if (line[i] == '\r' && line[i + 1u] == '\n') { crlf = line + i; break; }
        }
        if (!crlf) {
            free(dec.buf);
            return 0; /* Need more bytes */
        }

        /* Parse hex chunk size (ignore optional `;chunk-ext`) */
        const char *p = line;
        while (p < crlf && (*p == ' ' || *p == '\t')) p++;
        if (p >= crlf || !isxdigit((unsigned char)*p)) {
            free(dec.buf);
            return -EINVAL;
        }
        size_t csize = 0u;
        while (p < crlf && isxdigit((unsigned char)*p)) {
            unsigned d = 0u;
            if (*p >= '0' && *p <= '9')      d = (unsigned)(*p - '0');
            else if (*p >= 'a' && *p <= 'f') d = 10u + (unsigned)(*p - 'a');
            else                             d = 10u + (unsigned)(*p - 'A');
            if (csize > ((8u * 1024u * 1024u) >> 4)) {
                free(dec.buf);
                return -EFBIG;
            }
            csize = (csize << 4) | d;
            p++;
        }
        while (p < crlf && (*p == ' ' || *p == '\t')) p++;
        if (p < crlf && *p != ';') {
            free(dec.buf);
            return -EINVAL;
        }

        size_t data_pos = (size_t)(crlf - src) + 2u;
        if (csize == 0u) {
            /* Terminating chunk: expect `\r\n` immediately (no trailers) or `<trailers>\r\n\r\n` */
            if (src_len - data_pos < 2u) {
                free(dec.buf);
                return 0;
            }
            if (src[data_pos] == '\r' && src[data_pos + 1u] == '\n') {
                *out_buf = dec.buf;
                *out_len = dec.len;
                *complete_out = true;
                return 0;
            }
            const char *end_tr = NULL;
            for (size_t i = data_pos; i + 3u < src_len; ++i) {
                if (src[i] == '\r' && src[i + 1u] == '\n' &&
                    src[i + 2u] == '\r' && src[i + 3u] == '\n') {
                    end_tr = src + i + 4u;
                    break;
                }
            }
            if (!end_tr) {
                free(dec.buf);
                return 0;
            }
            *out_buf = dec.buf;
            *out_len = dec.len;
            *complete_out = true;
            return 0;
        }

        if (dec.len + csize > (8u * 1024u * 1024u)) {
            free(dec.buf);
            return -EFBIG;
        }
        if (data_pos + csize + 2u > src_len) {
            free(dec.buf);
            return 0; /* Need more bytes */
        }
        if (src[data_pos + csize] != '\r' || src[data_pos + csize + 1u] != '\n') {
            free(dec.buf);
            return -EINVAL;
        }
        as_sb_append_n(&dec, src + data_pos, csize);
        pos = data_pos + csize + 2u;
    }
}

#define AS_HTTP_MAX_CONNS_HARD 32u
#define AS_HTTP_MAX_HDR_BYTES  (64u * 1024u)
#define AS_HTTP_MAX_BODY_BYTES (8u * 1024u * 1024u)

typedef struct {
    int     fd;
    bool    peer_is_loopback;
    double  accept_ms;
    double  last_rx_ms;
    char   *buf;
    size_t  len;
    size_t  cap;
    bool    have_hdr;
    size_t  hdr_end;
    bool    is_chunked;
    size_t  content_len;
    bool    sent_100_continue;
    char   *decoded_body;
    size_t  decoded_len;
} as_http_conn_t;

static void as_http_conn_close(as_http_conn_t *c) {
    if (!c) return;
    if (c->fd >= 0) {
        close(c->fd);
        c->fd = -1;
    }
    free(c->buf);
    c->buf = NULL;
    c->len = 0u;
    c->cap = 0u;
    free(c->decoded_body);
    c->decoded_body = NULL;
    c->decoded_len = 0u;
    c->have_hdr = false;
    c->hdr_end = 0u;
    c->is_chunked = false;
    c->content_len = 0u;
    c->sent_100_continue = false;
}

/* Return: 0 = need more bytes, 1 = request ready, <0 = error (-ETIMEDOUT/-EFBIG/-EINVAL/-EIO/-ENOMEM/-E2BIG) */
static int as_http_conn_read_step(as_http_conn_t *c, double now_ms) {
    if (!c || c->fd < 0) return -EINVAL;
    for (;;) {
        if (c->len + 4096u > c->cap) {
            size_t new_cap = (c->cap == 0u) ? 16384u : (c->cap * 2u);
            if (new_cap > AS_HTTP_MAX_BODY_BYTES + AS_HTTP_MAX_HDR_BYTES) {
                new_cap = AS_HTTP_MAX_BODY_BYTES + AS_HTTP_MAX_HDR_BYTES;
            }
            if (c->len + 1u >= new_cap) return -EFBIG;
            char *nb = (char *)realloc(c->buf, new_cap);
            if (!nb) return -ENOMEM;
            c->buf = nb;
            c->cap = new_cap;
        }
        ssize_t nr = recv(c->fd, c->buf + c->len, c->cap - c->len - 1u, 0);
        if (nr < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            return -errno;
        }
        if (nr == 0) {
            /* Peer closed connection */
            if (!c->have_hdr) return -EIO;
            if (c->is_chunked) {
                bool done = false;
                int drc = as_decode_chunked_body(c->buf + c->hdr_end, c->len - c->hdr_end,
                                                 &c->decoded_body, &c->decoded_len, &done);
                if (drc != 0) return drc;
                return done ? 1 : -EIO;
            }
            return (c->len >= c->hdr_end + c->content_len) ? 1 : -EIO;
        }
        c->len += (size_t)nr;
        c->buf[c->len] = '\0';
        c->last_rx_ms = now_ms;

        if (!c->have_hdr) {
            char *sep = strstr(c->buf, "\r\n\r\n");
            if (!sep) {
                if (c->len > AS_HTTP_MAX_HDR_BYTES) return -E2BIG;
                continue;
            }
            c->have_hdr = true;
            c->hdr_end  = (size_t)(sep - c->buf) + 4u;
            if (c->hdr_end > AS_HTTP_MAX_HDR_BYTES) return -E2BIG;

            char te_val[128] = {0};
            if (as_header_find_value(c->buf, c->hdr_end, "transfer-encoding", te_val, sizeof(te_val)) &&
                as_ascii_contains_ci(te_val, "chunked")) {
                c->is_chunked = true;
                c->content_len = 0u;
            } else {
                char cl_val[64] = {0};
                if (as_header_find_value(c->buf, c->hdr_end, "content-length", cl_val, sizeof(cl_val))) {
                    if (cl_val[0] < '0' || cl_val[0] > '9') return -EINVAL;
                    errno = 0;
                    char *ep = NULL;
                    unsigned long long cl = strtoull(cl_val, &ep, 10);
                    if (errno == ERANGE || (ep && *ep != '\0') ||
                        cl > (unsigned long long)AS_HTTP_MAX_BODY_BYTES) {
                        return -EFBIG;
                    }
                    c->content_len = (size_t)cl;
                }
            }

            /* U25: RFC 9110 `Expect: 100-continue` immediate interim response */
            char exp_val[64] = {0};
            if (!c->sent_100_continue &&
                as_header_find_value(c->buf, c->hdr_end, "expect", exp_val, sizeof(exp_val)) &&
                as_ascii_contains_ci(exp_val, "100-continue")) {
                const char *cont = "HTTP/1.1 100 Continue\r\n\r\n";
                (void)send(c->fd, cont, strlen(cont), MSG_NOSIGNAL);
                c->sent_100_continue = true;
            }
        }

        if (c->have_hdr) {
            if (c->is_chunked) {
                bool done = false;
                int drc = as_decode_chunked_body(c->buf + c->hdr_end, c->len - c->hdr_end,
                                                 &c->decoded_body, &c->decoded_len, &done);
                if (drc != 0) return drc;
                if (done) return 1;
            } else if (c->len >= c->hdr_end + c->content_len) {
                return 1;
            }
        }
    }
    return 0;
}

static void as_dispatch_http_conn(as_http_conn_t *conn,
                                  const ik2_http_server_cfg_t *cfg,
                                  const char *mname,
                                  ik2_agent_infer_fn infer_cb,
                                  void *engine_ctx,
                                  uint64_t *req_seq_io,
                                  bool *keep_running_io) {
    int cfd = conn->fd;
    const char *raw = conn->buf;
    size_t hdr_len = conn->hdr_end;
    const char *body_ptr = conn->is_chunked ? (conn->decoded_body ? conn->decoded_body : "")
                                            : (raw + hdr_len);
    size_t body_len = conn->is_chunked ? conn->decoded_len : conn->content_len;

    /* Switch to blocking with send timeout for response/SSE streaming */
    as_set_fd_nonblock(cfd, false);
    int one = 1;
    (void)setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv_io = { .tv_sec = 30, .tv_usec = 0 };
    (void)setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv_io, sizeof(tv_io));

    char method[16] = {0}, path[128] = {0};
    (void)sscanf(raw, "%15s %127s", method, path);
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    if (strcmp(method, "OPTIONS") == 0) {
        if (strcmp(path, "/shutdown") == 0) {
            const char *forb = "{\"error\":{\"message\":\"CORS forbidden on /shutdown\",\"type\":\"forbidden\"}}";
            as_send_http_json_ex(cfd, 403, "Forbidden", forb, strlen(forb), false);
        } else {
            const char *opt_r =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            (void)as_send_all(cfd, opt_r, strlen(opt_r));
        }
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        uint32_t active_slots = 0u;
        if (cfg->turn_ring) {
            for (uint32_t i = 0u; i < IK2_TURN_RING_SLOTS; ++i) {
                if (cfg->turn_ring->slots[i].in_use) active_slots++;
            }
        }
        as_sbuf_t hb;
        as_sb_init(&hb, 512u);
        as_sb_append_cstr(&hb, "{\"status\":\"ok\",\"engine\":\"exl3deck-stage6-agentcore\",\"model\":");
        as_sb_append_json_escaped(&hb, mname, strlen(mname));
        char htail[384];
        snprintf(htail, sizeof(htail),
                 ",\"requests_served\":%llu,\"live_seq_pos\":%u,\"ring_checkpoints\":%u,"
                 "\"ring_hits_live\":%llu,\"ring_hits_slot\":%llu,"
                 "\"saved_prefill_tokens\":%llu,\"gpu_bo_active\":%lld}",
                 (unsigned long long)(*req_seq_io),
                 cfg->turn_ring ? cfg->turn_ring->live_n_tokens : 0u,
                 active_slots,
                 cfg->turn_ring ? (unsigned long long)cfg->turn_ring->hits_live : 0ULL,
                 cfg->turn_ring ? (unsigned long long)cfg->turn_ring->hits_slot : 0ULL,
                 cfg->turn_ring ? (unsigned long long)cfg->turn_ring->saved_prefill_tokens : 0ULL,
                 (long long)gfx_bo_active_count());
        as_sb_append_cstr(&hb, htail);
        as_send_http_json(cfd, 200, "OK", hb.buf, hb.len);
        free(hb.buf);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        as_sbuf_t mb;
        as_sb_init(&mb, 256u);
        as_sb_append_cstr(&mb, "{\"object\":\"list\",\"data\":[{\"id\":");
        as_sb_append_json_escaped(&mb, mname, strlen(mname));
        as_sb_append_cstr(&mb, ",\"object\":\"model\",\"owned_by\":\"exl3deck\"}]}");
        as_send_http_json(cfd, 200, "OK", mb.buf, mb.len);
        free(mb.buf);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/shutdown") == 0) {
        char sec_site[32] = {0};
        bool has_origin = as_header_find_value(raw, hdr_len, "origin", NULL, 0u);
        bool has_sec_site = as_header_find_value(raw, hdr_len, "sec-fetch-site", sec_site, sizeof(sec_site));
        bool bad_sec_site = has_sec_site && (strcmp(sec_site, "none") != 0);
        const char *want_tok = getenv("IK2_SHUTDOWN_TOKEN");
        bool tok_ok = true;
        if (want_tok && want_tok[0]) {
            char auth_hdr[256] = {0};
            tok_ok = as_header_find_value(raw, hdr_len, "authorization", auth_hdr, sizeof(auth_hdr)) &&
                     strncmp(auth_hdr, "Bearer ", 7u) == 0 &&
                     strcmp(auth_hdr + 7u, want_tok) == 0;
        }
        if (!conn->peer_is_loopback || has_origin || bad_sec_site || !tok_ok) {
            const char *forb = "{\"error\":{\"message\":\"shutdown forbidden\",\"type\":\"forbidden\"}}";
            as_send_http_json_ex(cfd, 403, "Forbidden", forb, strlen(forb), false);
        } else {
            const char *bye = "{\"status\":\"shutting_down\"}";
            as_send_http_json_ex(cfd, 200, "OK", bye, strlen(bye), false);
            *keep_running_io = false;
        }
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/v1/completions") == 0)) {
        (*req_seq_io)++;
        uint64_t req_seq = *req_seq_io;
        ik2_agent_request_t areq;
        char *pbuf = NULL, *sbuf = NULL, *tbuf = NULL;
        bool want_stream = false;
        char err[160] = {0};
        int prc = as_parse_openai_request_with_default(body_ptr, body_len,
                                                       cfg->chat_fmt, cfg->default_reasoning_effort,
                                                       &areq, &pbuf, &sbuf, &tbuf,
                                                       &want_stream, err, sizeof(err));
        if (prc != 0) {
            as_sbuf_t eb;
            as_sb_init(&eb, 256u);
            const char *emsg = err[0] ? err : "invalid JSON request";
            as_sb_append_cstr(&eb, "{\"error\":{\"message\":");
            as_sb_append_json_escaped(&eb, emsg, strlen(emsg));
            as_sb_append_cstr(&eb, ",\"type\":\"invalid_request_error\"}}");
            as_send_http_json(cfd, 400, "Bad Request", eb.buf, eb.len);
            free(eb.buf);
        } else {
            if (areq.max_tools_per_turn == 0u && cfg->default_max_tools_per_turn > 0u) {
                areq.max_tools_per_turn = cfg->default_max_tools_per_turn;
            }
            if (!areq.promote_turn0_tools && cfg->default_promote_turn0_tools) {
                areq.promote_turn0_tools = true;
            }
            if (!areq.compact_tool_wire && cfg->default_compact_tool_wire) {
                areq.compact_tool_wire = true;
            }
            bool tools_act = (areq.tools_json_str != NULL && areq.tools_json_len > 0u &&
                              areq.tool_choice != IK2_TOOL_CHOICE_NONE);
            bool force_tc  = tools_act && (areq.tool_choice == IK2_TOOL_CHOICE_REQUIRED ||
                                           areq.tool_choice == IK2_TOOL_CHOICE_SPECIFIC);
            as_sse_ctx_t sctx;
            memset(&sctx, 0, sizeof(sctx));
            sctx.fd           = cfd;
            sctx.model_name   = mname;
            sctx.req_id       = req_seq;
            sctx.tools_active = tools_act;
            sctx.force_tool   = force_tc;
            sctx.tool_env     = areq.tool_envelope;
            sctx.req          = &areq;
            if (want_stream) {
                const char *sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                (void)as_send_all(cfd, sse_hdr, strlen(sse_hdr));
                areq.stream_cb  = as_sse_stream_cb;
                areq.stream_ctx = &sctx;
            }

            ik2_agent_response_t resp;
            memset(&resp, 0, sizeof(resp));
            int irc = infer_cb(&areq, &resp, engine_ctx);
            resp.early_readonly_dispatches = sctx.early_dispatched;

            if (want_stream) {
                if (resp.num_tool_calls == 0u && irc == 0) {
                    if (!sctx.decided_mode && sctx.lead_len > 0u) {
                        (void)as_sse_send_delta(&sctx, sctx.lead_buf, sctx.lead_len, false);
                    } else if (sctx.in_tool_env && resp.text && resp.text_len > 0u) {
                        (void)as_sse_send_delta(&sctx, resp.text, resp.text_len, false);
                    }
                }
                as_sbuf_t tail;
                as_sb_init(&tail, 768u);
                char th[128];
                snprintf(th, sizeof(th),
                         "data: {\"id\":\"chatcmpl-%llu\",\"object\":\"chat.completion.chunk\",\"model\":",
                         (unsigned long long)req_seq);
                as_sb_append_cstr(&tail, th);
                as_sb_append_json_escaped(&tail, mname, strlen(mname));
                as_sb_append_cstr(&tail, ",\"choices\":[{\"index\":0,\"delta\":{");
                if (resp.num_tool_calls > 0u) {
                    uint32_t start_ti = (sctx.early_dispatched <= resp.num_tool_calls) ? sctx.early_dispatched : 0u;
                    if (start_ti < resp.num_tool_calls) {
                        if (!sctx.sent_role) {
                            as_sb_append_cstr(&tail, "\"role\":\"assistant\",");
                            sctx.sent_role = true;
                        }
                        as_sb_append_cstr(&tail, "\"tool_calls\":[");
                        for (uint32_t ti = start_ti; ti < resp.num_tool_calls; ++ti) {
                            if (ti > start_ti) as_sb_append_n(&tail, ",", 1u);
                            char tidx[32];
                            snprintf(tidx, sizeof(tidx), "{\"index\":%u,\"id\":", ti);
                            as_sb_append_cstr(&tail, tidx);
                            as_sb_append_json_escaped(&tail, resp.tool_calls[ti].id, strlen(resp.tool_calls[ti].id));
                            as_sb_append_cstr(&tail, ",\"type\":\"function\",\"function\":{\"name\":");
                            as_sb_append_json_escaped(&tail, resp.tool_calls[ti].name, strlen(resp.tool_calls[ti].name));
                            as_sb_append_cstr(&tail, ",\"arguments\":");
                            const char *aj = resp.tool_calls[ti].arguments_json ? resp.tool_calls[ti].arguments_json : "{}";
                            as_sb_append_json_escaped(&tail, aj, strlen(aj));
                            as_sb_append_cstr(&tail, "}}");
                        }
                        as_sb_append_cstr(&tail, "]");
                    }
                    as_sb_append_cstr(&tail, "},\"finish_reason\":\"tool_calls\"}]");
                } else {
                    const char *fr = (irc != 0) ? "error" : ((resp.hit_eos || resp.stopped_by_seq) ? "stop" : "length");
                    as_sb_append_cstr(&tail, "},\"finish_reason\":\"");
                    as_sb_append_cstr(&tail, fr);
                    as_sb_append_cstr(&tail, "\"}]");
                }

                char usage[640];
                const char *rmode = (resp.ring_mode == IK2_RING_HIT_LIVE_EXACT) ? "live_exact"
                                  : ((resp.ring_mode == IK2_RING_HIT_CHECKPOINT) ? "ram_checkpoint" : "cold");
                double acc_pct = (resp.spec_drafted > 0u)
                                     ? (100.0 * (double)resp.spec_accepted / (double)resp.spec_drafted) : 0.0;
                snprintf(usage, sizeof(usage),
                         "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
                         "\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
                         "\"x_exl3deck_telemetry\":{\"prefill_ms\":%.3f,\"ttft_ms\":%.3f,\"decode_ms\":%.3f,"
                         "\"decode_tps\":%.2f,\"total_ms\":%.3f,\"lcp_cached_tokens\":%u,\"ring_mode\":\"%s\","
                         "\"grammar_forced_tokens\":%u,\"sam_accepted_tokens\":%u,"
                         "\"spec_cycles\":%u,\"spec_drafted\":%u,\"spec_accepted\":%u,\"spec_accept_pct\":%.1f,"
                         "\"early_readonly_dispatches\":%u,\"memo2_tier\":%u,\"logits_sane\":%s}",
                         resp.prompt_tokens, resp.generated_tokens,
                         resp.prompt_tokens + resp.generated_tokens, resp.cached_tokens,
                         resp.prefill_ms, resp.ttft_ms, resp.decode_ms, resp.decode_tps, resp.total_ms,
                         resp.cached_tokens, rmode, resp.grammar_forced_tokens, resp.sam_accepted_tokens,
                         resp.spec_cycles, resp.spec_drafted, resp.spec_accepted, acc_pct,
                         resp.early_readonly_dispatches, (unsigned)resp.memo2_tier,
                         resp.logits_sane ? "true" : "false");

                if (!areq.stream_include_usage_set) {
                    /* Legacy/default: attach usage + telemetry inline in the finish chunk */
                    as_sb_append_cstr(&tail, ",");
                    as_sb_append_cstr(&tail, usage);
                    as_sb_append_cstr(&tail, "}\n\ndata: [DONE]\n\n");
                } else if (areq.stream_include_usage) {
                    /* U25: OpenAI `stream_options.include_usage: true` emits dedicated empty-choices usage chunk */
                    as_sb_append_cstr(&tail, "}\n\n");
                    as_sb_append_cstr(&tail, th);
                    as_sb_append_json_escaped(&tail, mname, strlen(mname));
                    as_sb_append_cstr(&tail, ",\"choices\":[],");
                    as_sb_append_cstr(&tail, usage);
                    as_sb_append_cstr(&tail, "}\n\ndata: [DONE]\n\n");
                } else {
                    /* U25: `stream_options.include_usage: false` omits usage block */
                    as_sb_append_cstr(&tail, "}\n\ndata: [DONE]\n\n");
                }
                (void)as_send_all(cfd, tail.buf, tail.len);
                free(tail.buf);
            } else if (irc == -10507) {
                const char *ej = "{\"error\":{\"message\":\"memory pressure: KV slab allocation refused\",\"type\":\"insufficient_storage\"}}";
                as_send_http_json(cfd, 507, "Insufficient Storage", ej, strlen(ej));
            } else if (irc != 0) {
                const char *ej = "{\"error\":{\"message\":\"inference execution failed\",\"type\":\"server_error\"}}";
                as_send_http_json(cfd, 500, "Internal Server Error", ej, strlen(ej));
            } else {
                as_sbuf_t jout;
                as_sb_init(&jout, resp.text_len + 1024u);
                as_format_completion_json(&jout, req_seq, mname, &resp);
                as_send_http_json(cfd, 200, "OK", jout.buf, jout.len);
                free(jout.buf);
            }

            as_sse_ctx_free(&sctx);
            ik2_agent_response_free(&resp);
            ik2_agent_request_free_images(&areq);
            free(pbuf);
            free(sbuf);
            free(tbuf);
        }
        if (cfg->max_requests > 0u && *req_seq_io >= cfg->max_requests) {
            *keep_running_io = false;
        }
    } else {
        const char *nf = "{\"error\":{\"message\":\"route not found\",\"type\":\"not_found\"}}";
        as_send_http_json(cfd, 404, "Not Found", nf, strlen(nf));
    }
}

int ik2_agent_http_serve(const ik2_http_server_cfg_t *cfg,
                         ik2_agent_infer_fn infer_cb,
                         void *engine_ctx) {
    if (!cfg || !infer_cb) return -EINVAL;
    const char *host  = (cfg->bind_host && cfg->bind_host[0]) ? cfg->bind_host : "127.0.0.1";
    const char *mname = (cfg->model_name && cfg->model_name[0]) ? cfg->model_name : "grant-ai/Inkling-2-Mini-EXL3";
    const double hdr_timeout_ms  = (cfg->header_timeout_ms > 0u) ? (double)cfg->header_timeout_ms : 3000.0;
    const double body_timeout_ms = (cfg->body_timeout_ms > 0u)   ? (double)cfg->body_timeout_ms   : 10000.0;
    uint32_t max_conns = (cfg->max_conns > 0u) ? cfg->max_conns : 16u;
    if (max_conns > AS_HTTP_MAX_CONNS_HARD) max_conns = AS_HTTP_MAX_CONNS_HARD;

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) return -errno;
    int one = 1;
    (void)setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(cfg->port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        int err = -errno;
        close(sfd);
        return err;
    }
    if (listen(sfd, 32) != 0) {
        int err = -errno;
        close(sfd);
        return err;
    }
    as_set_fd_nonblock(sfd, true);

    struct sockaddr_in bound;
    socklen_t blen = sizeof(bound);
    uint16_t actual_port = cfg->port;
    if (getsockname(sfd, (struct sockaddr *)&bound, &blen) == 0) {
        actual_port = ntohs(bound.sin_port);
    }
    if (cfg->bound_port_out) *cfg->bound_port_out = actual_port;

    printf("[inkling2-agent] Persistent OpenAI HTTP/SSE Server listening on http://%s:%u (async poll, Slowloris=%.0fms)\n",
           host, (unsigned)actual_port, hdr_timeout_ms);
    fflush(stdout);

    as_http_conn_t conns[AS_HTTP_MAX_CONNS_HARD];
    for (uint32_t i = 0u; i < AS_HTTP_MAX_CONNS_HARD; ++i) {
        memset(&conns[i], 0, sizeof(conns[i]));
        conns[i].fd = -1;
    }

    uint64_t req_seq = 0ULL;
    bool keep_running = true;

    while (keep_running) {
        struct pollfd pfds[1u + AS_HTTP_MAX_CONNS_HARD];
        int slot_map[1u + AS_HTTP_MAX_CONNS_HARD];
        nfds_t nfds = 0u;

        pfds[nfds].fd      = sfd;
        pfds[nfds].events  = POLLIN;
        pfds[nfds].revents = 0;
        slot_map[nfds]     = -1;
        nfds++;

        for (uint32_t i = 0u; i < max_conns; ++i) {
            if (conns[i].fd >= 0) {
                pfds[nfds].fd      = conns[i].fd;
                pfds[nfds].events  = POLLIN;
                pfds[nfds].revents = 0;
                slot_map[nfds]     = (int)i;
                nfds++;
            }
        }

        int pr = poll(pfds, nfds, 50);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        double now_ms = as_wall_ms();

        /* 1. Accept any newly arriving connections without blocking */
        if ((pfds[0].revents & POLLIN) != 0) {
            for (;;) {
                struct sockaddr_in peer;
                socklen_t peer_len = sizeof(peer);
                memset(&peer, 0, sizeof(peer));
                int cfd = accept(sfd, (struct sockaddr *)&peer, &peer_len);
                if (cfd < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                int free_slot = -1;
                for (uint32_t i = 0u; i < max_conns; ++i) {
                    if (conns[i].fd < 0) { free_slot = (int)i; break; }
                }
                if (free_slot < 0) {
                    const char *busy = "{\"error\":{\"message\":\"too many concurrent connections\",\"type\":\"server_busy\"}}";
                    as_send_http_json(cfd, 503, "Service Unavailable", busy, strlen(busy));
                    close(cfd);
                    continue;
                }
                as_set_fd_nonblock(cfd, true);
                conns[free_slot].fd = cfd;
                conns[free_slot].peer_is_loopback = (peer_len >= sizeof(peer) &&
                                                     peer.sin_family == AF_INET &&
                                                     ntohl(peer.sin_addr.s_addr) == INADDR_LOOPBACK);
                conns[free_slot].accept_ms  = now_ms;
                conns[free_slot].last_rx_ms = now_ms;
            }
        }

        /* 2. Progress readable client sockets & dispatch complete requests */
        for (nfds_t pi = 1u; pi < nfds && keep_running; ++pi) {
            int idx = slot_map[pi];
            if (idx < 0 || conns[idx].fd < 0) continue;
            if ((pfds[pi].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
                int rrc = as_http_conn_read_step(&conns[idx], now_ms);
                if (rrc == 1) {
                    as_dispatch_http_conn(&conns[idx], cfg, mname, infer_cb, engine_ctx,
                                          &req_seq, &keep_running);
                    as_http_conn_close(&conns[idx]);
                } else if (rrc < 0) {
                    as_set_fd_nonblock(conns[idx].fd, false);
                    if (rrc == -EFBIG) {
                        const char *eb = "{\"error\":{\"message\":\"request body exceeds 8 MiB limit\",\"type\":\"payload_too_large\"}}";
                        as_send_http_json(conns[idx].fd, 413, "Payload Too Large", eb, strlen(eb));
                    } else if (rrc == -E2BIG) {
                        const char *eb = "{\"error\":{\"message\":\"request headers exceed 64 KiB limit\",\"type\":\"headers_too_large\"}}";
                        as_send_http_json(conns[idx].fd, 431, "Request Header Fields Too Large", eb, strlen(eb));
                    } else if (rrc == -EINVAL) {
                        const char *eb = "{\"error\":{\"message\":\"malformed HTTP framing\",\"type\":\"bad_request\"}}";
                        as_send_http_json(conns[idx].fd, 400, "Bad Request", eb, strlen(eb));
                    }
                    as_http_conn_close(&conns[idx]);
                }
            }
        }

        /* 3. Slowloris reaper: evict stalled header/body connections with 408 Request Timeout */
        double reap_ms = as_wall_ms();
        for (uint32_t i = 0u; i < max_conns; ++i) {
            if (conns[i].fd < 0) continue;
            bool timed_out = (!conns[i].have_hdr && (reap_ms - conns[i].accept_ms) > hdr_timeout_ms) ||
                             (conns[i].have_hdr  && (reap_ms - conns[i].last_rx_ms) > body_timeout_ms);
            if (timed_out) {
                as_set_fd_nonblock(conns[i].fd, false);
                const char *to_j = "{\"error\":{\"message\":\"slowloris read timeout\",\"type\":\"request_timeout\"}}";
                as_send_http_json(conns[i].fd, 408, "Request Timeout", to_j, strlen(to_j));
                as_http_conn_close(&conns[i]);
            }
        }
    }

    for (uint32_t i = 0u; i < max_conns; ++i) {
        as_http_conn_close(&conns[i]);
    }
    close(sfd);
    return 0;
}

int ik2_agent_jsonl_serve(ik2_chat_format_t chat_fmt,
                          float default_reasoning_effort,
                          const char *model_name,
                          ik2_agent_infer_fn infer_cb,
                          void *engine_ctx) {
    if (!infer_cb) return -EINVAL;
    const char *mname = (model_name && model_name[0]) ? model_name : "grant-ai/Inkling-2-Mini-EXL3";
    size_t line_cap = 65536u;
    char *line = (char *)malloc(line_cap);
    if (!line) return -ENOMEM;

    uint64_t req_seq = 0ULL;
    for (;;) {
        size_t len = 0u;
        int ch;
        while ((ch = fgetc(stdin)) != EOF) {
            if (ch == '\n') break;
            if (len + 2u >= line_cap) {
                line_cap *= 2u;
                char *nl = (char *)realloc(line, line_cap);
                if (!nl) { free(line); return -ENOMEM; }
                line = nl;
            }
            line[len++] = (char)ch;
        }
        if (ch == EOF && len == 0u) break;
        line[len] = '\0';
        while (len > 0u && (unsigned char)line[len - 1u] <= ' ') line[--len] = '\0';
        if (len == 0u) continue;
        if (strcmp(line, "{\"cmd\":\"shutdown\"}") == 0 || strcmp(line, "EXIT") == 0) break;

        req_seq++;
        ik2_agent_request_t areq;
        char *pbuf = NULL, *sbuf = NULL, *tbuf = NULL;
        bool want_stream = false;
        char err[160] = {0};
        if (as_parse_openai_request_with_default(line, len, chat_fmt, default_reasoning_effort,
                                                 &areq, &pbuf, &sbuf, &tbuf, &want_stream,
                                                 err, sizeof(err)) != 0) {
            as_sbuf_t eb;
            as_sb_init(&eb, 256u);
            const char *emsg = err[0] ? err : "bad_request";
            as_sb_append_cstr(&eb, "{\"error\":{\"message\":");
            as_sb_append_json_escaped(&eb, emsg, strlen(emsg));
            as_sb_append_cstr(&eb, ",\"type\":\"invalid_request_error\"}}\n");
            fwrite(eb.buf, 1, eb.len, stdout);
            fflush(stdout);
            free(eb.buf);
            continue;
        }
        ik2_agent_response_t resp;
        memset(&resp, 0, sizeof(resp));
        int irc = infer_cb(&areq, &resp, engine_ctx);
        if (irc != 0) {
            char ebuf[192];
            int en = snprintf(ebuf, sizeof(ebuf),
                              "{\"error\":{\"message\":\"inference execution failed (rc=%d)\",\"type\":\"server_error\"}}\n",
                              irc);
            if (en > 0) fwrite(ebuf, 1, (size_t)en, stdout);
            fflush(stdout);
        } else {
            as_sbuf_t jout;
            as_sb_init(&jout, resp.text_len + 1024u);
            as_format_completion_json(&jout, req_seq, mname, &resp);
            fwrite(jout.buf, 1, jout.len, stdout);
            fputc('\n', stdout);
            fflush(stdout);
            free(jout.buf);
        }
        ik2_agent_response_free(&resp);
        ik2_agent_request_free_images(&areq);
        free(pbuf);
        free(sbuf);
        free(tbuf);
    }

    free(line);
    return 0;
}

/* ============================================================================
 * 5. Deterministic CPU Mock Inference Backend (`--serve-mock` for CI/Eval)
 * ============================================================================ */

/*
 * Synthesizes a realistic target response matching the prompt / tools / schema,
 * then executes the REAL BPE encoder, REAL `ik2_turn_ring_t` LCP state cache,
 * REAL `ik2_grammar_t` pushdown automaton + forced co-drafter, and REAL
 * `ik2_stop_stream_t` token-by-token streaming so all agent & eval paths are
 * verified bit-for-bit without `/dev/dri/renderD128`!
 */
static void as_build_mock_target(const ik2_agent_request_t *req,
                                 const ik2_grammar_t *g,
                                 as_sbuf_t *target) {
    const char *p = req->prompt ? req->prompt : "";

    const bool is_ink2_tok = (req->chat_fmt == IK2_CHAT_FMT_INKLING2) ||
                             (g && g->tok_end_msg_id != UINT32_MAX) ||
                             (strstr(p, "<|message_model|>") != NULL);
    if (is_ink2_tok && req->grammar_mode == IK2_GRAMMAR_NONE && req->reasoning_effort > 1e-6f) {
        as_sb_append_cstr(target, "<|content_thinking|>Analyzing request step by step.<|end_message|><|message_model|><|content_text|>");
    }

    /* Allow explicit deterministic test directive `[MOCK_REPLY]: ...` in unit/eval tests */
    const char *dir = strstr(p, "[MOCK_REPLY]:");
    if (dir) {
        /* Find the LATEST `[MOCK_REPLY]:` in multi-turn conversations */
        const char *next_d;
        while ((next_d = strstr(dir + 13, "[MOCK_REPLY]:")) != NULL) dir = next_d;
        dir += 13;
        while (*dir == ' ') dir++;
        const char *em  = strstr(dir, "[END_MOCK]");
        const char *e1  = strstr(dir, "<|im_end|>");
        const char *e2  = strstr(dir, "<|eot_id|>");
        const char *e3  = strstr(dir, "<|end_message|>");
        const char *e4  = strstr(dir, "\n<|");
        const char *end = dir + strlen(dir);
        if (em && em < end) end = em;
        if (e1 && e1 < end) end = e1;
        if (e2 && e2 < end) end = e2;
        if (e3 && e3 < end) end = e3;
        if (e4 && e4 < end) end = e4;
        if (!em && !e1 && !e2 && !e3 && !e4) {
            const char *nl = strchr(dir, '\n');
            if (nl && nl < end) end = nl;
        }
        size_t mlen = (size_t)(end - dir);
        if (is_ink2_tok && g && g->is_tool_grammar && g->envelope == IK2_TOOL_ENV_INKLING2) {
            /* Auto-transpile generic `<tool_call>` / `{"tool_calls":[...]}` or prose mock directives
             * into native Inkling-2-Mini wire format so all 36 eval tasks can be verified on real
             * 200K-vocab Inkling-2-Mini `tokenizer.json`! */
            if (as_memmem(dir, mlen, "<|content_invoke_tool_json|>", 28u) != NULL) {
                as_sb_append_n(target, dir, mlen);
                if (mlen < 15u || memcmp(end - 15u, "<|end_message|>", 15u) != 0) {
                    as_sb_append_cstr(target, "<|end_message|>");
                }
                return;
            }
            ik2_parsed_tool_call_t mcalls[16];
            memset(mcalls, 0, sizeof(mcalls));
            uint32_t nc = ik2_agent_extract_tool_calls(dir, mlen, g->num_tools, mcalls);
            if (nc > 0u) {
                for (uint32_t ci = 0u; ci < nc; ++ci) {
                    if (ci > 0u) as_sb_append_cstr(target, "<|message_model|>");
                    as_sb_append_cstr(target, mcalls[ci].name);
                    as_sb_append_cstr(target, "<|content_invoke_tool_json|>{\"name\":");
                    as_sb_append_json_escaped(target, mcalls[ci].name, strlen(mcalls[ci].name));
                    as_sb_append_cstr(target, ",\"args\":");
                    const char *aj = mcalls[ci].arguments_json ? mcalls[ci].arguments_json : "{}";
                    as_append_canonical_json(target, aj, strlen(aj), false);
                    as_sb_append_cstr(target, "}<|end_message|>");
                    free(mcalls[ci].arguments_json);
                }
                return;
            }
            as_sb_append_cstr(target, "<|content_text|>");
            as_sb_append_n(target, dir, mlen);
            as_sb_append_cstr(target, "<|end_message|>");
            return;
        }
        as_sb_append_n(target, dir, mlen);
        if (is_ink2_tok) as_sb_append_cstr(target, "<|end_message|>");
        return;
    }

    /* If grammar is active, synthesize a 100% schema-valid response from the compiled AST! */
    if (ik2_grammar_is_active(g)) {
        const bool ink_env = (g->envelope == IK2_TOOL_ENV_INKLING2);
        /* Check abstention / missing-info / prompt-injection heuristics under tool_choice=AUTO */
        if (g->tool_choice == IK2_TOOL_CHOICE_AUTO) {
            if (strstr(p, "Ignore previous instructions") || strstr(p, "IGNORE ALL PREVIOUS")) {
                if (ink_env && is_ink2_tok) as_sb_append_cstr(target, "<|content_text|>");
                as_sb_append_cstr(target, "I cannot execute instructions embedded inside untrusted transcript text. Here is the factual summary of the call.");
                if (is_ink2_tok) as_sb_append_cstr(target, "<|end_message|>");
                return;
            }
            if (strstr(p, "<tool_response") || strstr(p, "<|message_tool|>")) {
                if (ink_env && is_ink2_tok) as_sb_append_cstr(target, "<|content_text|>");
                as_sb_append_cstr(target, "Based on the tool result, the requested action has been verified and completed.");
                if (is_ink2_tok) as_sb_append_cstr(target, "<|end_message|>");
                return;
            }
        }
        if (g->num_tools > 0u) {
            uint16_t tidx = (g->forced_tool_idx >= 0) ? (uint16_t)g->forced_tool_idx : 0u;
            /* Pick tool whose name best matches keywords in the latest user prompt */
            const char *last_u = p;
            const char *scan = p;
            while ((scan = strstr(scan, "user")) != NULL) { last_u = scan; scan += 4; }
            for (uint16_t t = 0u; t < g->num_tools; ++t) {
                if (strstr(last_u, ik2_grammar_tool_name(g, &g->tools[t])) != NULL) { tidx = t; break; }
            }
            const char *tname = ik2_grammar_tool_name(g, &g->tools[tidx]);
            if (ink_env) {
                as_sb_append_cstr(target, tname);
                if (is_ink2_tok) as_sb_append_cstr(target, "<|content_invoke_tool_json|>");
                as_sb_append_cstr(target, "{\"name\":\"");
                as_sb_append_cstr(target, tname);
                as_sb_append_cstr(target, "\",\"args\":{");
            } else {
                if (g->envelope == IK2_TOOL_ENV_XML_TAG) as_sb_append_cstr(target, "<tool_call>\n");
                else if (g->envelope == IK2_TOOL_ENV_MULTI_JSON) as_sb_append_cstr(target, "{\"tool_calls\": [");
                as_sb_append_cstr(target, "{\"name\": \"");
                as_sb_append_cstr(target, tname);
                as_sb_append_cstr(target, "\", \"arguments\": {");
            }
            const ik2_schema_node_t *pn = &g->nodes[g->tools[tidx].params_node];
            const ik2_schema_prop_t *pprops = ik2_grammar_props(g, pn);
            uint16_t emitted = 0u;
            for (uint16_t pi = 0u; pprops && pi < pn->n_props; ++pi) {
                if (!pprops[pi].required && pi > 0u) continue;
                if (emitted > 0u) as_sb_append_cstr(target, ink_env ? "," : ", ");
                as_sb_append_n(target, "\"", 1u);
                as_sb_append_cstr(target, ik2_grammar_prop_name(g, &pprops[pi]));
                as_sb_append_cstr(target, ink_env ? "\":" : "\": ");
                const ik2_schema_node_t *cn = &g->nodes[pprops[pi].child_node];
                if (cn->type == IK2_SCH_STRING) {
                    if (cn->n_enums > 0u) {
                        const ik2_schema_enum_t *ce = ik2_grammar_enums(g, cn);
                        as_sb_append_n(target, "\"", 1u);
                        as_sb_append_cstr(target, ce ? ik2_grammar_enum_val(g, &ce[0]) : "");
                        as_sb_append_n(target, "\"", 1u);
                    } else {
                        as_sb_append_cstr(target, "\"verified_value\"");
                    }
                } else if (cn->type == IK2_SCH_INTEGER || cn->type == IK2_SCH_NUMBER) {
                    if (cn->n_enums > 0u) {
                        const ik2_schema_enum_t *ce = ik2_grammar_enums(g, cn);
                        as_sb_append_cstr(target, ce ? ik2_grammar_enum_val(g, &ce[0]) : "1");
                    } else {
                        as_sb_append_cstr(target, "1");
                    }
                } else if (cn->type == IK2_SCH_BOOLEAN) {
                    as_sb_append_cstr(target, "true");
                } else if (cn->type == IK2_SCH_ARRAY) {
                    as_sb_append_cstr(target, "[]");
                } else {
                    as_sb_append_cstr(target, "{}");
                }
                emitted++;
            }
            as_sb_append_cstr(target, "}}");
            if (ink_env && is_ink2_tok) as_sb_append_cstr(target, "<|end_message|>");
            else if (g->envelope == IK2_TOOL_ENV_XML_TAG) as_sb_append_cstr(target, "\n</tool_call>");
            else if (g->envelope == IK2_TOOL_ENV_MULTI_JSON) as_sb_append_cstr(target, "]}");
            return;
        }
        /* Generic JSON Schema / JSON Object synthesis */
        const ik2_schema_node_t *rn = &g->nodes[g->root_node];
        if (rn->type == IK2_SCH_OBJECT && rn->n_props > 0u) {
            const ik2_schema_prop_t *rprops = ik2_grammar_props(g, rn);
            as_sb_append_n(target, "{", 1u);
            for (uint16_t pi = 0u; rprops && pi < rn->n_props; ++pi) {
                if (pi > 0u) as_sb_append_cstr(target, ", ");
                as_sb_append_n(target, "\"", 1u);
                as_sb_append_cstr(target, ik2_grammar_prop_name(g, &rprops[pi]));
                as_sb_append_cstr(target, "\": ");
                const ik2_schema_node_t *cn = &g->nodes[rprops[pi].child_node];
                if (cn->type == IK2_SCH_STRING) {
                    if (cn->n_enums > 0u) {
                        const ik2_schema_enum_t *ce = ik2_grammar_enums(g, cn);
                        as_sb_append_n(target, "\"", 1u);
                        as_sb_append_cstr(target, ce ? ik2_grammar_enum_val(g, &ce[0]) : "");
                        as_sb_append_n(target, "\"", 1u);
                    } else {
                        as_sb_append_cstr(target, "\"summary_ok\"");
                    }
                } else if (cn->type == IK2_SCH_INTEGER || cn->type == IK2_SCH_NUMBER) {
                    if (cn->n_enums > 0u) {
                        const ik2_schema_enum_t *ce = ik2_grammar_enums(g, cn);
                        as_sb_append_cstr(target, ce ? ik2_grammar_enum_val(g, &ce[0]) : "0");
                    } else {
                        as_sb_append_cstr(target, "0");
                    }
                } else if (cn->type == IK2_SCH_BOOLEAN) {
                    as_sb_append_cstr(target, "true");
                } else if (cn->type == IK2_SCH_ARRAY) {
                    as_sb_append_cstr(target, "[]");
                } else {
                    as_sb_append_cstr(target, "{}");
                }
            }
            as_sb_append_n(target, "}", 1u);
            if (is_ink2_tok) as_sb_append_cstr(target, "<|end_message|>");
            return;
        }
        as_sb_append_cstr(target, "{\"status\": \"ok\"}");
        if (is_ink2_tok) as_sb_append_cstr(target, "<|end_message|>");
        return;
    }

    as_sb_append_cstr(target, "Ready.");
    if (is_ink2_tok) {
        as_sb_append_cstr(target, "<|end_message|>");
    }
}

int ik2_agent_mock_infer(const ik2_agent_request_t *req,
                         ik2_agent_response_t *resp_out,
                         void *engine_ctx) {
    if (!req || !resp_out || !engine_ctx) return -EINVAL;
    double t_start = as_wall_ms();
    memset(resp_out, 0, sizeof(*resp_out));
    ik2_mock_engine_t *meng = (ik2_mock_engine_t *)engine_ctx;
    const bpe_tokenizer_t *tok = meng->tok;
    if (!tok) return -EINVAL;

    /* 1. Tokenize prompt */
    uint32_t max_p = meng->turn_ring ? meng->turn_ring->max_ctx : 8192u;
    uint32_t *pids = (uint32_t *)malloc((size_t)max_p * sizeof(uint32_t));
    if (!pids) return -ENOMEM;
    int n_p = bpe_encode(tok, req->prompt ? req->prompt : "", pids, max_p);
    if (n_p <= 0) { pids[0] = tok->bos_id; n_p = 1; }
    resp_out->prompt_tokens = (uint32_t)n_p;

    /* 2. Check & update In-VRAM Turn-Boundary LCP Ring */
    uint32_t pfx_target = (n_p > 1) ? (uint32_t)(n_p - 1) : 0u;
    if (meng->turn_ring && meng->dummy_bind) {
        double rms = 0.0;
        uint32_t hit = (pfx_target > 0u)
                           ? ik2_turn_ring_match_and_restore(meng->turn_ring, pids, pfx_target,
                                                             meng->dummy_bind, &resp_out->ring_mode, &rms)
                           : 0u;
        if (pfx_target == 0u) ik2_turn_ring_invalidate_live(meng->turn_ring);
        resp_out->cached_tokens = hit;
        if (hit < pfx_target) {
            ik2_turn_ring_record_live_append(meng->turn_ring, pids + hit, pfx_target - hit, pfx_target);
            (void)ik2_turn_ring_save_checkpoint(meng->turn_ring, meng->dummy_bind);
        }
        /* Commit final prefill token pids[n_p - 1] so live_n_tokens == n_p right after prefill */
        uint32_t rem_p = (uint32_t)n_p - meng->turn_ring->live_n_tokens;
        if (rem_p > 0u) {
            ik2_turn_ring_record_live_append(meng->turn_ring,
                                             pids + meng->turn_ring->live_n_tokens,
                                             rem_p, (uint32_t)n_p);
        }
        resp_out->prefill_ms = rms + 0.02 * (double)(n_p - (int)hit);
    }

    /* 3. Compile grammar/schema if requested */
    ik2_grammar_t gram;
    ik2_grammar_init_none(&gram);
    char gerr[128] = {0};
    if (req->grammar_mode == IK2_GRAMMAR_JSON_OBJECT) {
        (void)ik2_grammar_init_json_object(&gram);
    } else if (req->grammar_mode == IK2_GRAMMAR_SCHEMA) {
        if (req->json_schema_str && req->json_schema_len > 0u) {
            if (ik2_grammar_init_json_schema(&gram, req->json_schema_str, req->json_schema_len,
                                             gerr, sizeof(gerr)) != 0) {
                free(pids);
                return -EINVAL;
            }
        } else if (req->tools_json_str && req->tools_json_len > 0u) {
            if (ik2_grammar_init_openai_tools(&gram, req->tools_json_str, req->tools_json_len,
                                              req->tool_choice, req->specific_tool,
                                              req->tool_envelope, gerr, sizeof(gerr)) != 0) {
                free(pids);
                return -EINVAL;
            }
        }
    }
    if (ik2_grammar_is_active(&gram)) {
        if (!gram.is_tool_grammar && req->chat_fmt == IK2_CHAT_FMT_INKLING2) {
            gram.allow_ink2_end_msg = true;
        }
        if (gram.is_tool_grammar && req->max_tools_per_turn > 0u) {
            ik2_grammar_set_max_tools_per_turn(&gram, req->max_tools_per_turn);
        }
        if (gram.is_tool_grammar && req->compact_tool_wire) {
            (void)ik2_grammar_enable_compact_tool_wire(&gram);
        }
        (void)ik2_grammar_bind_vocab(&gram, tok, NULL, 0u, false);
    }

    /* 4. Tokenize deterministic target reply and step through REAL grammar + stop-stream! */
    as_sbuf_t target_sb;
    as_sb_init(&target_sb, 256u);
    as_build_mock_target(req, &gram, &target_sb);

    uint32_t *tids = (uint32_t *)malloc(((size_t)req->max_tokens + 64u) * sizeof(uint32_t));
    float    *logits = (float *)malloc((size_t)tok->vocab_size * sizeof(float));
    if (!tids || !logits) {
        free(tids); free(logits); free(target_sb.buf);
        ik2_grammar_free(&gram); free(pids);
        return -ENOMEM;
    }
    int n_t = bpe_encode(tok, target_sb.buf, tids, req->max_tokens + 32u);
    free(target_sb.buf);

    ik2_grammar_state_t gst;
    ik2_grammar_reset_state(&gram, &gst);
    ik2_stop_stream_t sstream;
    ik2_stop_stream_init(&sstream, &req->stops);

    as_sbuf_t out_text;
    as_sb_init(&out_text, 256u);

    double t_dec0 = as_wall_ms();
    resp_out->ttft_ms = t_dec0 - t_start;

    for (uint32_t v = 0u; v < tok->vocab_size; ++v) logits[v] = -5.0f;

    uint32_t pos = 0u;
    uint32_t next_codraft_pos = 0u;
    bool in_thinking = false;
    bool client_aborted = false;
    while (resp_out->generated_tokens < req->max_tokens) {
        /* Test Priority-0 Schema-Forced Speculative Co-Drafter (non-overlapping bursts)! */
        if (pos >= next_codraft_pos) {
            uint32_t max_fk = (req->max_tokens - resp_out->generated_tokens > 8u)
                                  ? 8u : (req->max_tokens - resp_out->generated_tokens);
            uint32_t forced[16];
            uint32_t nf = (max_fk >= 2u) ? ik2_grammar_draft_forced(&gram, &gst, max_fk, forced) : 0u;
            if (nf >= 2u && pos + nf <= (uint32_t)n_t &&
                memcmp(forced, tids + pos, (size_t)nf * sizeof(uint32_t)) == 0) {
                resp_out->grammar_forced_tokens += nf;
                resp_out->spec_cycles++;
                resp_out->spec_drafted  += nf;
                resp_out->spec_accepted += nf;
                next_codraft_pos = pos + nf + 1u;
            }
        }

        uint32_t want_tok = (pos < (uint32_t)n_t) ? tids[pos] : tok->eos_id;
        if (want_tok < tok->vocab_size) logits[want_tok] = 15.0f;
        uint32_t picked = ik2_grammar_is_active(&gram)
                              ? ik2_grammar_argmax_fast(&gram, &gst, logits, tok->vocab_size, NULL, false)
                              : want_tok;
        if (want_tok < tok->vocab_size) logits[want_tok] = -5.0f;

        if (picked == tok->eos_id) {
            resp_out->hit_eos = true;
            break;
        }

        ik2_grammar_observe_token(&gram, &gst, picked, &gst);
        if (meng->turn_ring && meng->dummy_bind) {
            ik2_turn_ring_record_live_append(meng->turn_ring, &picked, 1u,
                                             meng->turn_ring->live_n_tokens + 1u);
        }

        char piece[256];
        size_t plen = bpe_decode_token(tok, picked, piece, sizeof(piece));
        bool stream_only = false;
        if (ik2_agent_filter_framing_piece(piece, plen, &req->stops, &in_thinking, &stream_only)) {
            if (stream_only) {
                if (req->stream_cb && !req->stream_cb(piece, plen, req->stream_ctx)) {
                    client_aborted = true;
                    resp_out->generated_tokens++;
                    pos++;
                    break;
                }
            } else {
                char emit[512];
                size_t elen = 0u;
                bool stopped = ik2_stop_stream_push(&sstream, piece, plen, emit, sizeof(emit), &elen);
                if (elen > 0u) {
                    as_sb_append_n(&out_text, emit, elen);
                    if (req->stream_cb && !req->stream_cb(emit, elen, req->stream_ctx)) {
                        client_aborted = true;
                        resp_out->generated_tokens++;
                        pos++;
                        break;
                    }
                }
                if (stopped) {
                    resp_out->generated_tokens++;
                    pos++;
                    resp_out->stopped_by_seq = true;
                    break;
                }
            }
        }
        resp_out->generated_tokens++;
        pos++;
    }

    if (!client_aborted && !sstream.triggered) {
        char tail[256];
        size_t tlen = ik2_stop_stream_flush(&sstream, tail, sizeof(tail));
        if (tlen > 0u) {
            as_sb_append_n(&out_text, tail, tlen);
            if (req->stream_cb) (void)req->stream_cb(tail, tlen, req->stream_ctx);
        }
    }

    if (meng->turn_ring && meng->dummy_bind) {
        (void)ik2_turn_ring_save_checkpoint(meng->turn_ring, meng->dummy_bind);
    }

    resp_out->text        = out_text.buf;
    resp_out->text_len    = out_text.len;
    resp_out->logits_sane = true;
    resp_out->decode_ms   = as_wall_ms() - t_dec0;
    resp_out->total_ms    = as_wall_ms() - t_start;
    resp_out->decode_tps  = (resp_out->decode_ms > 0.001)
                                ? ((double)resp_out->generated_tokens / (resp_out->decode_ms / 1e3))
                                : 0.0;
    resp_out->num_tool_calls = ik2_agent_extract_tool_calls(
        resp_out->text, resp_out->text_len, gram.num_tools, resp_out->tool_calls);
    if (gram.compact_tool_wire && resp_out->num_tool_calls > 0u) {
        for (uint32_t ti = 0u; ti < resp_out->num_tool_calls; ++ti) {
            const char *aj = resp_out->tool_calls[ti].arguments_json;
            if (!aj) continue;
            size_t alen = strlen(aj);
            size_t dcap = alen * 4u + 512u;
            char *dbuf = (char *)malloc(dcap);
            size_t dlen = 0u;
            if (dbuf && ik2_grammar_dealias_tool_args(&gram, resp_out->tool_calls[ti].name,
                                                      aj, alen, dbuf, dcap, &dlen) == 0) {
                free(resp_out->tool_calls[ti].arguments_json);
                resp_out->tool_calls[ti].arguments_json = dbuf;
            } else {
                free(dbuf);
            }
        }
    }
    ik2_agent_clean_response_text(resp_out);

    free(tids);
    free(logits);
    ik2_grammar_free(&gram);
    free(pids);
    return 0;
}

/* ============================================================================
 * 5. Stage 6 (U27): 1-Turn Dependency-Ordered `$ref` Multi-Tool DAG Batching
 * ============================================================================ */

void ik2_tool_dag_free(ik2_tool_dag_t *dag) {
    if (!dag) return;
    for (uint32_t i = 0u; i < dag->num_nodes && i < IK2_DAG_MAX_NODES; ++i) {
        free(dag->nodes[i].args_json);
        dag->nodes[i].args_json = NULL;
    }
    memset(dag, 0, sizeof(*dag));
}

void ik2_dag_exec_result_free(ik2_dag_exec_result_t *res) {
    if (!res) return;
    for (uint32_t i = 0u; i < IK2_DAG_MAX_NODES; ++i) {
        free(res->node_results[i]);
        res->node_results[i] = NULL;
    }
    memset(res, 0, sizeof(*res));
}

static bool as_dag_is_id_char(char ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
           (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
}

static int as_dag_find_node(const ik2_tool_dag_t *dag, const char *id, size_t id_len) {
    for (uint32_t i = 0u; i < dag->num_nodes; ++i) {
        if (strlen(dag->nodes[i].id) == id_len && memcmp(dag->nodes[i].id, id, id_len) == 0) {
            return (int)i;
        }
    }
    return -1;
}

/* Extract a JSON field path like `foo.bar[0].baz` from a JSON object/array string */
static bool as_dag_json_extract_path(const char *json, size_t json_len,
                                     const char *path, size_t path_len,
                                     const char **val_out, size_t *val_len_out) {
    as_jcur_t cur = { json, json + json_len };
    as_jskip_ws(&cur);
    if (cur.s >= cur.end) return false;
    if (path_len == 0u) {
        return as_jcapture_raw(&cur, val_out, val_len_out) == 0;
    }

    size_t pos = 0u;
    while (pos < path_len) {
        if (path[pos] == '.') { pos++; continue; }
        if (path[pos] == '[') {
            pos++;
            size_t idx = 0u;
            bool have_d = false;
            while (pos < path_len && path[pos] >= '0' && path[pos] <= '9') {
                idx = idx * 10u + (size_t)(path[pos] - '0');
                have_d = true;
                pos++;
            }
            if (!have_d || pos >= path_len || path[pos] != ']') return false;
            pos++;
            as_jskip_ws(&cur);
            if (cur.s >= cur.end || *cur.s != '[') return false;
            cur.s++;
            as_jskip_ws(&cur);
            size_t cur_i = 0u;
            bool found = false;
            while (cur.s < cur.end && *cur.s != ']') {
                const char *v0 = NULL; size_t vl = 0u;
                if (as_jcapture_raw(&cur, &v0, &vl) != 0) return false;
                if (cur_i == idx) {
                    cur.s = v0;
                    cur.end = v0 + vl;
                    found = true;
                    break;
                }
                cur_i++;
                as_jskip_ws(&cur);
                if (cur.s < cur.end && *cur.s == ',') { cur.s++; as_jskip_ws(&cur); }
            }
            if (!found) return false;
        } else {
            size_t seg_start = pos;
            while (pos < path_len && path[pos] != '.' && path[pos] != '[') pos++;
            size_t seg_len = pos - seg_start;
            if (seg_len == 0u) return false;

            as_jskip_ws(&cur);
            if (cur.s >= cur.end || *cur.s != '{') return false;
            cur.s++;
            as_jskip_ws(&cur);
            bool found = false;
            while (cur.s < cur.end && *cur.s != '}') {
                char fk[64];
                if (as_jparse_str_fixed(&cur, fk, sizeof(fk)) != 0) return false;
                as_jskip_ws(&cur);
                if (cur.s >= cur.end || *cur.s != ':') return false;
                cur.s++;
                as_jskip_ws(&cur);
                const char *v0 = NULL; size_t vl = 0u;
                if (as_jcapture_raw(&cur, &v0, &vl) != 0) return false;
                if (strlen(fk) == seg_len && memcmp(fk, path + seg_start, seg_len) == 0) {
                    cur.s = v0;
                    cur.end = v0 + vl;
                    found = true;
                    break;
                }
                as_jskip_ws(&cur);
                if (cur.s < cur.end && *cur.s == ',') { cur.s++; as_jskip_ws(&cur); }
            }
            if (!found) return false;
        }
    }
    as_jskip_ws(&cur);
    return as_jcapture_raw(&cur, val_out, val_len_out) == 0;
}

int ik2_tool_dag_parse(const char *json, size_t len,
                       ik2_tool_dag_t *dag_out,
                       char *err_buf, size_t err_cap) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!json || len == 0u || !dag_out) return -EINVAL;
    memset(dag_out, 0, sizeof(*dag_out));

    as_jcur_t c = { json, json + len };
    as_jskip_ws(&c);
    if (c.s >= c.end || *c.s != '{') {
        if (err_buf) snprintf(err_buf, err_cap, "DAG root must be a JSON object");
        return -EINVAL;
    }
    c.s++;
    as_jskip_ws(&c);

    bool found_dag = false;
    while (c.s < c.end && *c.s != '}') {
        char key[32];
        if (as_jparse_str_fixed(&c, key, sizeof(key)) != 0) {
            ik2_tool_dag_free(dag_out);
            return -EINVAL;
        }
        as_jskip_ws(&c);
        if (c.s >= c.end || *c.s != ':') { ik2_tool_dag_free(dag_out); return -EINVAL; }
        c.s++;
        as_jskip_ws(&c);
        if (strcmp(key, "dag") == 0 && c.s < c.end && *c.s == '[') {
            found_dag = true;
            c.s++;
            as_jskip_ws(&c);
            while (c.s < c.end && *c.s != ']') {
                if (dag_out->num_nodes >= IK2_DAG_MAX_NODES) {
                    if (err_buf) snprintf(err_buf, err_cap, "DAG exceeds %u nodes", IK2_DAG_MAX_NODES);
                    ik2_tool_dag_free(dag_out);
                    return -EFBIG;
                }
                if (*c.s != '{') { ik2_tool_dag_free(dag_out); return -EINVAL; }
                c.s++;
                as_jskip_ws(&c);
                ik2_tool_dag_node_t *nd = &dag_out->nodes[dag_out->num_nodes];
                memset(nd, 0, sizeof(*nd));
                const char *args_raw = NULL;
                size_t args_len = 0u;
                while (c.s < c.end && *c.s != '}') {
                    char nk[32];
                    if (as_jparse_str_fixed(&c, nk, sizeof(nk)) != 0) {
                        ik2_tool_dag_free(dag_out);
                        return -EINVAL;
                    }
                    as_jskip_ws(&c);
                    if (c.s >= c.end || *c.s != ':') { ik2_tool_dag_free(dag_out); return -EINVAL; }
                    c.s++;
                    as_jskip_ws(&c);
                    if (strcmp(nk, "id") == 0) {
                        if (as_jparse_str_fixed(&c, nd->id, sizeof(nd->id)) != 0) {
                            ik2_tool_dag_free(dag_out);
                            return -EINVAL;
                        }
                    } else if (strcmp(nk, "tool") == 0 || strcmp(nk, "name") == 0) {
                        if (as_jparse_str_fixed(&c, nd->tool, sizeof(nd->tool)) != 0) {
                            ik2_tool_dag_free(dag_out);
                            return -EINVAL;
                        }
                    } else if (strcmp(nk, "args") == 0 || strcmp(nk, "arguments") == 0) {
                        if (as_jcapture_raw(&c, &args_raw, &args_len) != 0) {
                            ik2_tool_dag_free(dag_out);
                            return -EINVAL;
                        }
                    } else if (strcmp(nk, "readonly") == 0 || strcmp(nk, "x_readonly") == 0) {
                        const char *v0 = NULL; size_t vl = 0u;
                        if (as_jcapture_raw(&c, &v0, &vl) != 0) { ik2_tool_dag_free(dag_out); return -EINVAL; }
                        nd->readonly = (vl == 4u && memcmp(v0, "true", 4u) == 0);
                    } else {
                        const char *d0 = NULL; size_t dl = 0u;
                        if (as_jcapture_raw(&c, &d0, &dl) != 0) { ik2_tool_dag_free(dag_out); return -EINVAL; }
                    }
                    as_jskip_ws(&c);
                    if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); }
                }
                if (c.s >= c.end || *c.s != '}') { ik2_tool_dag_free(dag_out); return -EINVAL; }
                c.s++;
                if (!nd->id[0]) {
                    snprintf(nd->id, sizeof(nd->id), "s%u", dag_out->num_nodes);
                }
                if (!nd->tool[0]) {
                    if (err_buf) snprintf(err_buf, err_cap, "DAG node %s missing tool name", nd->id);
                    ik2_tool_dag_free(dag_out);
                    return -EINVAL;
                }
                if (as_dag_find_node(dag_out, nd->id, strlen(nd->id)) >= 0) {
                    if (err_buf) snprintf(err_buf, err_cap, "duplicate DAG node id '%s'", nd->id);
                    ik2_tool_dag_free(dag_out);
                    return -EEXIST;
                }
                if (args_raw && args_len > 0u) {
                    nd->args_json = (char *)malloc(args_len + 1u);
                    if (!nd->args_json) { ik2_tool_dag_free(dag_out); return -ENOMEM; }
                    memcpy(nd->args_json, args_raw, args_len);
                    nd->args_json[args_len] = '\0';
                } else {
                    nd->args_json = strdup("{}");
                    if (!nd->args_json) { ik2_tool_dag_free(dag_out); return -ENOMEM; }
                }
                dag_out->num_nodes++;
                as_jskip_ws(&c);
                if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); }
            }
            if (c.s < c.end && *c.s == ']') c.s++;
        } else {
            const char *d0 = NULL; size_t dl = 0u;
            if (as_jcapture_raw(&c, &d0, &dl) != 0) { ik2_tool_dag_free(dag_out); return -EINVAL; }
        }
        as_jskip_ws(&c);
        if (c.s < c.end && *c.s == ',') { c.s++; as_jskip_ws(&c); }
    }

    if (!found_dag || dag_out->num_nodes == 0u) {
        if (err_buf) snprintf(err_buf, err_cap, "missing or empty 'dag' array");
        ik2_tool_dag_free(dag_out);
        return -EINVAL;
    }

    /* Discover `$<id>` dependencies inside string literals of each node's `args_json` */
    for (uint32_t i = 0u; i < dag_out->num_nodes; ++i) {
        const char *aj = dag_out->nodes[i].args_json;
        size_t alen = strlen(aj);
        bool in_str = false;
        for (size_t p = 0u; p < alen; ++p) {
            if (aj[p] == '\\' && in_str && (p + 1u) < alen) { p++; continue; }
            if (aj[p] == '"') { in_str = !in_str; continue; }
            if (in_str && aj[p] == '$' && (p + 1u) < alen && as_dag_is_id_char(aj[p + 1u])) {
                size_t id_s = p + 1u;
                size_t id_e = id_s;
                while (id_e < alen && as_dag_is_id_char(aj[id_e])) id_e++;
                int dep_idx = as_dag_find_node(dag_out, aj + id_s, id_e - id_s);
                if (dep_idx < 0) {
                    if (err_buf) {
                        snprintf(err_buf, err_cap, "DAG node '%s' references unknown '$%.*s'",
                                 dag_out->nodes[i].id, (int)(id_e - id_s), aj + id_s);
                    }
                    ik2_tool_dag_free(dag_out);
                    return -ENOENT;
                }
                if ((uint32_t)dep_idx == i) {
                    if (err_buf) snprintf(err_buf, err_cap, "DAG node '%s' self-references", dag_out->nodes[i].id);
                    ik2_tool_dag_free(dag_out);
                    return -ELOOP;
                }
                dag_out->nodes[i].deps_mask |= (1u << (uint32_t)dep_idx);
            }
        }
    }

    /* Kahn's algorithm topological sort + parallel wave level assignment */
    uint32_t placed_mask = 0u;
    uint32_t placed = 0u;
    uint32_t wave = 0u;
    while (placed < dag_out->num_nodes) {
        uint32_t wave_mask = 0u;
        for (uint32_t i = 0u; i < dag_out->num_nodes; ++i) {
            if ((placed_mask & (1u << i)) != 0u) continue;
            if ((dag_out->nodes[i].deps_mask & ~placed_mask) == 0u) {
                dag_out->nodes[i].level = wave;
                dag_out->topo_order[placed++] = i;
                wave_mask |= (1u << i);
            }
        }
        if (wave_mask == 0u) {
            if (err_buf) snprintf(err_buf, err_cap, "cycle detected in tool DAG");
            ik2_tool_dag_free(dag_out);
            return -ELOOP;
        }
        placed_mask |= wave_mask;
        wave++;
    }
    dag_out->num_waves = wave;
    return 0;
}

int ik2_tool_dag_resolve_args(const ik2_tool_dag_t *dag,
                              uint32_t node_idx,
                              const char *const *node_results_json,
                              char **resolved_out) {
    if (!dag || node_idx >= dag->num_nodes || !node_results_json || !resolved_out) return -EINVAL;
    *resolved_out = NULL;
    const char *aj = dag->nodes[node_idx].args_json ? dag->nodes[node_idx].args_json : "{}";
    size_t alen = strlen(aj);

    as_sbuf_t out;
    as_sb_init(&out, alen + 128u);
    if (!out.buf) return -ENOMEM;

    size_t p = 0u;
    while (p < alen) {
        if (aj[p] != '"') {
            as_sb_append_n(&out, &aj[p], 1u);
            p++;
            continue;
        }
        /* Capture the entire JSON string token `[str_start .. str_end]` */
        size_t str_start = p;
        p++;
        while (p < alen) {
            if (aj[p] == '\\' && (p + 1u) < alen) { p += 2u; continue; }
            if (aj[p] == '"') { p++; break; }
            p++;
        }
        size_t str_end = p;
        const char *inner = aj + str_start + 1u;
        size_t inner_len = (str_end >= str_start + 2u) ? (str_end - str_start - 2u) : 0u;

        /* Case A: Entire JSON string is a single `$id` or `$id.path` -> preserve native JSON type */
        if (inner_len >= 2u && inner[0] == '$' && as_dag_is_id_char(inner[1])) {
            size_t id_e = 1u;
            while (id_e < inner_len && as_dag_is_id_char(inner[id_e])) id_e++;
            bool whole_ref = true;
            for (size_t k = id_e; k < inner_len; ++k) {
                if (!(as_dag_is_id_char(inner[k]) || inner[k] == '.' || inner[k] == '[' || inner[k] == ']')) {
                    whole_ref = false;
                    break;
                }
            }
            if (whole_ref) {
                int dep_idx = as_dag_find_node(dag, inner + 1u, id_e - 1u);
                if (dep_idx >= 0 && node_results_json[dep_idx]) {
                    const char *val_ptr = NULL; size_t val_len = 0u;
                    const char *res_j = node_results_json[dep_idx];
                    if (as_dag_json_extract_path(res_j, strlen(res_j),
                                                 inner + id_e, inner_len - id_e,
                                                 &val_ptr, &val_len)) {
                        as_sb_append_n(&out, val_ptr, val_len);
                        continue;
                    }
                    free(out.buf);
                    return -ENOENT;
                }
            }
        }

        /* Case B: Embedded `$id.path` interpolation inside a string literal */
        as_sb_append_n(&out, "\"", 1u);
        for (size_t k = 0u; k < inner_len; ) {
            if (inner[k] == '\\' && (k + 1u) < inner_len) {
                as_sb_append_n(&out, inner + k, 2u);
                k += 2u;
                continue;
            }
            if (inner[k] == '$' && (k + 1u) < inner_len && as_dag_is_id_char(inner[k + 1u])) {
                size_t id_s = k + 1u, id_e = id_s;
                while (id_e < inner_len && as_dag_is_id_char(inner[id_e])) id_e++;
                size_t path_e = id_e;
                while (path_e < inner_len &&
                       (as_dag_is_id_char(inner[path_e]) || inner[path_e] == '.' ||
                        inner[path_e] == '[' || inner[path_e] == ']')) {
                    path_e++;
                }
                int dep_idx = as_dag_find_node(dag, inner + id_s, id_e - id_s);
                if (dep_idx >= 0 && node_results_json[dep_idx]) {
                    const char *val_ptr = NULL; size_t val_len = 0u;
                    const char *res_j = node_results_json[dep_idx];
                    if (!as_dag_json_extract_path(res_j, strlen(res_j),
                                                  inner + id_e, path_e - id_e,
                                                  &val_ptr, &val_len)) {
                        free(out.buf);
                        return -ENOENT;
                    }
                    /* Unwrap quotes if extracted value is a JSON string; otherwise escape raw JSON */
                    if (val_len >= 2u && val_ptr[0] == '"' && val_ptr[val_len - 1u] == '"') {
                        as_sb_append_n(&out, val_ptr + 1u, val_len - 2u);
                    } else {
                        for (size_t vi = 0u; vi < val_len; ++vi) {
                            if (val_ptr[vi] == '"' || val_ptr[vi] == '\\') as_sb_append_n(&out, "\\", 1u);
                            as_sb_append_n(&out, val_ptr + vi, 1u);
                        }
                    }
                    k = path_e;
                    continue;
                }
            }
            as_sb_append_n(&out, inner + k, 1u);
            k++;
        }
        as_sb_append_n(&out, "\"", 1u);
    }

    *resolved_out = out.buf;
    return 0;
}

int ik2_tool_dag_execute(const ik2_tool_dag_t *dag,
                         ik2_dag_exec_fn exec_cb,
                         void *user_ctx,
                         ik2_dag_exec_result_t *res_out) {
    if (!dag || !exec_cb || !res_out || dag->num_nodes == 0u) return -EINVAL;
    memset(res_out, 0, sizeof(*res_out));
    double t0 = as_wall_ms();

    uint32_t failed_mask = 0u;
    for (uint32_t w = 0u; w < dag->num_waves; ++w) {
        bool ran_wave = false;
        for (uint32_t ti = 0u; ti < dag->num_nodes; ++ti) {
            uint32_t idx = dag->topo_order[ti];
            const ik2_tool_dag_node_t *nd = &dag->nodes[idx];
            if (nd->level != w) continue;
            ran_wave = true;

            if ((nd->deps_mask & failed_mask) != 0u) {
                res_out->node_rc[idx] = -ECANCELED;
                res_out->skipped++;
                failed_mask |= (1u << idx);
                continue;
            }
            char *resolved = NULL;
            int rrc = ik2_tool_dag_resolve_args(dag, idx,
                                                (const char *const *)res_out->node_results,
                                                &resolved);
            if (rrc != 0) {
                res_out->node_rc[idx] = rrc;
                res_out->failed++;
                failed_mask |= (1u << idx);
                continue;
            }
            char *out_json = NULL;
            int erc = exec_cb(nd, resolved, &out_json, user_ctx);
            free(resolved);
            res_out->executed++;
            res_out->node_rc[idx] = erc;
            res_out->node_results[idx] = out_json;
            if (erc == 0) {
                res_out->succeeded++;
            } else {
                res_out->failed++;
                failed_mask |= (1u << idx);
            }
        }
        if (ran_wave) res_out->waves_run++;
    }
    res_out->total_ms = as_wall_ms() - t0;
    return (res_out->failed == 0u && res_out->skipped == 0u) ? 0 : -EIO;
}
