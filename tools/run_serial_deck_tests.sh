#!/usr/bin/env bash
# tools/run_serial_deck_tests.sh — 100% Serial, OOM-Proof Steam Deck OLED Verification Harness
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${MODEL_DIR:-/home/deck/models/Inkling-2-Mini-EXL3}"
LOCK_FILE="/tmp/exl3deck_gpu.lock"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/eval/logs/serial_audit}"
mkdir -p "$LOG_DIR"

read_mem_avail_mib() {
    awk '/^MemAvailable:/ { printf "%d\n", int($2 / 1024) }' /proc/meminfo
}

read_gtt_used_mib() {
    local b=0
    for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
        [ -r "$f" ] && b=$(cat "$f") && break
    done
    echo $(( b / 1048576 ))
}

assert_zero_gpu_procs() {
    if pgrep -x "inkling2_cli" >/dev/null 2>&1 || pgrep -f "python3.*exl3deck_serve\.py" >/dev/null 2>&1; then
        echo "[FATAL] Stray inkling2_cli or exl3deck_serve.py detected! Aborting to prevent OOM." >&2
        pgrep -a -x "inkling2_cli" >&2 || true
        exit 1
    fi
}

wait_for_gtt_drain() {
    local stage_name="$1"
    assert_zero_gpu_procs
    sync
    sleep 2.5
    local avail gtt
    avail="$(read_mem_avail_mib)"
    gtt="$(read_gtt_used_mib)"
    echo "[MEM-GATE] After ${stage_name}: MemAvailable=${avail} MiB | GTT_Used=${gtt} MiB"
    if (( gtt > 2048 )); then
        echo "[MEM-GATE] Waiting extra 4s for amdgpu TTM delayed BO release..."
        sleep 4.0
        avail="$(read_mem_avail_mib)"
        gtt="$(read_gtt_used_mib)"
        echo "[MEM-GATE] Re-check MemAvailable=${avail} MiB | GTT_Used=${gtt} MiB"
        if (( gtt > 2048 )); then
            echo "[FATAL] GTT did not drain (${gtt} MiB > 2048 MiB). Stopping safely!" >&2
            exit 1
        fi
    fi
}

assert_zero_gpu_procs
echo "[INIT] MemAvailable=$(read_mem_avail_mib) MiB | GTT_Used=$(read_gtt_used_mib) MiB"

echo "=== [STAGE 1/5] Dry-Run 12 GiB Unified Memory Plan ==="
flock -xn "$LOCK_FILE" "$REPO_ROOT/src/inkling2_cli" --model-dir "$MODEL_DIR" --dry-run --max-ctx 65536 --dflash2 1 --vision 1 \
    | tee "$LOG_DIR/s1_dryrun.log"
wait_for_gtt_drain "Stage-1-DryRun"

PROMPT="Explain RDNA 2 Wave32 LDS bank conflicts and GFX10 GL2 slc cache policy."

echo "=== [STAGE 2/5] Serial A/B: Baseline (REGCACHE=0, FUSED_SCONV_KV=0) ==="
IK2_ATTN_RES_REGCACHE=0 IK2_FUSED_SCONV_KV=0 \
flock -xn "$LOCK_FILE" "$REPO_ROOT/src/inkling2_cli" \
    --model-dir "$MODEL_DIR" --kernel-dir "$REPO_ROOT/src" \
    --max-ctx 4096 --dflash2 0 --allow-swap 1 \
    --prompt "$PROMPT" --max-tokens 64 --temp 0 --loop-passes 3 --gpu-priority low --profile-pm4 \
    > "$LOG_DIR/s2_base.out" 2> "$LOG_DIR/s2_base.err"
wait_for_gtt_drain "Stage-2-Baseline"

echo "=== [STAGE 3/5] Serial A/B: Wave-5.5 AttnRes v2 (REGCACHE=1, FUSED_SCONV_KV=0) ==="
IK2_ATTN_RES_REGCACHE=1 IK2_FUSED_SCONV_KV=0 \
flock -xn "$LOCK_FILE" "$REPO_ROOT/src/inkling2_cli" \
    --model-dir "$MODEL_DIR" --kernel-dir "$REPO_ROOT/src" \
    --max-ctx 4096 --dflash2 0 --allow-swap 1 \
    --prompt "$PROMPT" --max-tokens 64 --temp 0 --loop-passes 3 --gpu-priority low --profile-pm4 \
    > "$LOG_DIR/s3_regcache.out" 2> "$LOG_DIR/s3_regcache.err"
wait_for_gtt_drain "Stage-3-RegCache"

echo "=== [STAGE 4/5] Serial A/B: Wave-5.5 Full Fusion (REGCACHE=1, FUSED_SCONV_KV=1) ==="
IK2_ATTN_RES_REGCACHE=1 IK2_FUSED_SCONV_KV=1 \
flock -xn "$LOCK_FILE" "$REPO_ROOT/src/inkling2_cli" \
    --model-dir "$MODEL_DIR" --kernel-dir "$REPO_ROOT/src" \
    --max-ctx 4096 --dflash2 0 --allow-swap 1 \
    --prompt "$PROMPT" --max-tokens 64 --temp 0 --loop-passes 3 --gpu-priority low --profile-pm4 \
    > "$LOG_DIR/s4_fused.out" 2> "$LOG_DIR/s4_fused.err"
wait_for_gtt_drain "Stage-4-Fused"

echo "=== [STAGE 5/5] Serial Speculative --fast & --turbo Check ==="
IK2_ATTN_RES_REGCACHE=1 IK2_FUSED_SCONV_KV=1 \
flock -xn "$LOCK_FILE" "$REPO_ROOT/src/inkling2_cli" \
    --model-dir "$MODEL_DIR" --kernel-dir "$REPO_ROOT/src" \
    --max-ctx 4096 --fast --allow-swap 1 \
    --prompt "$PROMPT" --max-tokens 96 --temp 0 --gpu-priority low \
    > "$LOG_DIR/s5_fast.out" 2> "$LOG_DIR/s5_fast.err"
wait_for_gtt_drain "Stage-5-Fast"

echo "=== ALL 5 SERIAL STEAM DECK OLED HARDWARE STAGES COMPLETE ==="
