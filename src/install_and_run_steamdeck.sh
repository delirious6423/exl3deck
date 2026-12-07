#!/usr/bin/env bash
# install_and_run_steamdeck.sh — Turnkey SteamOS / Arch bring-up script for exl3deck
# Target: Steam Deck (RDNA 2 / gfx1033) + grant-ai/Inkling-2-Mini-EXL3

set -euo pipefail

MODEL_DIR="${INKLING2_MODEL_DIR:-${HOME}/models/Inkling-2-Mini-EXL3}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== [1/5] Checking SteamOS / Linux toolchain ==="
for tool in make gcc llvm-mc ld.lld llvm-objcopy llvm-objdump pkg-config python3; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "Missing tool: $tool"
        echo "Tip on SteamOS (without unlocking rootfs): run inside an Arch Distrobox:"
        echo "  distrobox create --name dev-gfx1033 --image archlinux:latest --additional-flags '--device=/dev/dri'"
        echo "  distrobox enter dev-gfx1033 -- sudo pacman -Syu --needed make llvm lld gcc libdrm pkgconf python-numpy"
        exit 1
    fi
done
if ! python3 -c "import numpy" >/dev/null 2>&1; then
    echo "Missing Python package: numpy (install python-numpy)"
    exit 1
fi

echo "=== [2/5] Building gfx1033 kernels & C11 host tools ==="
cd "$SCRIPT_DIR"
make clean && make all
make verify-kernels

echo "=== [3/5] Running CPU numerical, safetensors, tokenizer & E2E verification ==="
make test-cpu
./inkling2_cli --dry-run --max-ctx 65536 --dflash2 1 --vision 1

echo "=== [4/5] Running Phase 0 LPDDR5 slc bandwidth & EXL3 GEMV checks on gfx1033 ==="
RENDER_NODE="$(ls /dev/dri/renderD* 2>/dev/null | head -n 1 || true)"
if [ -n "$RENDER_NODE" ] && [ -r "$RENDER_NODE" ] && [ -w "$RENDER_NODE" ]; then
    ./pm4_bench bw bw_slc_bench.bin 256 16
    ./pm4_bench gemv exl3_mcg_gemv.bin test_k3_2304x1152.bin
else
    echo "No accessible /dev/dri/renderD* node (check 'render' group); skipping live GPU benchmark."
fi

echo "=== [5/5] Downloading grant-ai/Inkling-2-Mini-EXL3 (10.08 GB) ==="
if [ ! -f "$MODEL_DIR/tokenizer.json" ]; then
    if command -v hf >/dev/null 2>&1; then
        hf download grant-ai/Inkling-2-Mini-EXL3 --local-dir "$MODEL_DIR"
    elif command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download grant-ai/Inkling-2-Mini-EXL3 --local-dir "$MODEL_DIR"
    else
        echo "Install huggingface_hub (e.g. 'python3 -m venv ~/.venv && ~/.venv/bin/pip install -U huggingface_hub') to download $MODEL_DIR"
    fi
else
    echo "Checkpoint already present at $MODEL_DIR"
fi

echo "=== Bring-up complete ==="
