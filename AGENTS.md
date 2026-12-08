# AGENTS.md — `exl3deck` Autonomous Agent & `agy` (Google Antigravity) Runbook

## 1. Mission & Non-Negotiable Architecture Rules
- **Target Hardware**: Valve Steam Deck OLED (AMD Van Gogh APU, RDNA 2 `gfx1033`, 8 CUs / 16 SIMD32s, Wave32, 64 KiB LDS/CU, ~1 MiB L2, 16 GiB LPDDR5-6400 unified RAM with 12 GiB GTT ceiling; `79.78–82.19 GB/s` sustained `slc` bandwidth; `3.171 TFLOPS` theoretical / `3.149 TFLOPS` measured `v_pk_fma_f16`).
- **Target Model**: `grant-ai/Inkling-2-Mini-EXL3` (`10.08 GB` / `9.39 GiB` static; 26.4B total / 3.4B active / 5.4B effective across 24 physical layers / 48 virtual looped visits: entry `L0–5`, `3×` core `L6–17`, exit `L18–23`; 128 routed SwiGLU experts top-8, `hidden=2304`, `inter=1152`, `2.67 bpw` `mcg` EXL3; `5:1` SWA@1024 / Full-Attn, `24Q/8KV`, `head_dim=128`, 4-tap `sconv4`, rank-64 cross-pass gates; NVFP4 `DFlash2` r4 5-layer drafter + 32K shortlist).
- **Zero-Dependency Mandate**: Pure C11 (`-O2 -Wall -Wextra -Werror -std=c11`) + raw `gfx1033` assembly (`llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1033` + `ld.lld`) submitted directly to `/dev/dri/renderD128` via `libdrm_amdgpu` PM4 packets. **NEVER** introduce Vulkan, SPIR-V, ROCm/HIP, Mesa compute shaders, `llama.cpp`, or GGUF.
- **Hard Kernel Gates (`python3 verify_kernels.py`)**:
  - `0` scratch/VGPR spills (`SCRATCH_EN=0` everywhere).
  - Decode/aux kernels `<= 64` VGPRs (`>= 16` Wave32/SIMD occupancy); roof/ultra/pk16 GEMM kernels `<= 128` VGPRs.
  - `<= 106` SGPRs (`sgpr_count + 2*(VCC_USED) <= 106` on GFX10).
  - `0` 32-bank LDS bank conflicts.
  - Every `s_waitcnt vmcnt(N)` software pipeline **MUST** pass `python3 sim_wave32_gfx1033.py` (`0xBAD0BEEF` delayed-VMEM poison queue) with `0-ULP` parity.
- **Memory Ceiling**: Total resident memory (`./inkling2_cli --dry-run --max-ctx 65536 --dflash2 1 --vision 1`) must remain `<= 10.72 GiB` (leaving `>= 1.28 GiB` OS/DRM headroom inside 12 GiB GTT), and exit check `gfx_bo_active_count()` must report `0` leaked BOs.

## 2. Mandatory Verification Sequence Before & After Any Code Change
Run from `src/` (on SteamOS/Arch ensure `llvm`, `lld`, `gcc`, `libdrm`, `pkgconf`, `python-numpy` are installed):
```bash
cd src
make clean
make -j4 CFLAGS="-O2 -Wall -Wextra -Werror -std=c11 $(pkg-config --cflags libdrm libdrm_amdgpu)" all verify-kernels test-cpu
python3 sim_wave32_gfx1033.py
```
If you have access to `/dev/dri/renderD128` on the Steam Deck OLED, also run:
```bash
make test-gpu
./inkling2_cli --kernel-dir . --test-spec-kernels
```
And run sanitizer checks on any C runtime modification:
```bash
gcc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror -std=c11 \
  bpe_tokenizer.c checkpoint_loader.c safetensors_loader.c inkling2_engine.c \
  inkling2_forward.c ngram_drafter.c prefix_cache.c test_e2e_runtime.c -o test_e2e_asan -lm -pthread
./test_e2e_asan test_tokenizer.json . && rm -f test_e2e_asan
```

## 3. Confirmed Hardware Dead Ends (DO NOT REPEAT)
1. **No Persistent 8-CU Megakernel / `/dev/kfd` AQL Queue**: Van Gogh lacks `/dev/kfd` HSA queues by default on SteamOS, and global spin-barriers across 8 CUs risk GFX ring TDR timeouts (`amdgpu.lockup_timeout`). Keep 1-submit Single-IB / Retained-Tree-IB PM4 execution on MEC.
2. **No 128 KiB L2 MCG Lookup Table**: Van Gogh L2 is only ~1 MiB shared; a 128 KiB LUT thrashes EXL3 trellis tile locality and loses to the 3-instruction ALU MCG unpack (`0x00010410 * idx`) + 1 KiB LDS Gaussian LUT.
3. **No Dynamic Mid-Sequence `loop_passes` Early Exit**: Dropping from 3 to 2 core passes mid-generation desynchronizes the 48-visit `sconv4` and KV caches on future tokens. Keep `loop_passes` fixed per decode phase (`3` lossless default, `2` opt-in `--turbo`).
4. **No Untested `PKT3_DISPATCH_INDIRECT` + `SET_BASE` on Van Gogh Compute Ring**: Use verified `PKT3_COND_EXEC` (`0x22`) over 64B-aligned `GL2_WB`-flushed condition dwords instead.

## 4. Detailed Findings & Next Wave-4 Pickup Roadmap
Read `HANDOVER_Wave3_Kilofold_SteamDeck_OLED_AGY.md` in the repository root for the full file-by-file Wave-3 architecture, exact baseline-vs-Wave-3 A/B benchmark numbers, Steam Deck OLED live silicon validation commands, and prioritized Wave-4 engineering tasks.
