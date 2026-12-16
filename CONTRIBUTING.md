# Contributing to `exl3deck`

`exl3deck` is a zero-dependency C11 + bare-metal RDNA 2 (`gfx1033`) EXL3 inference engine for Steam Deck OLED, licensed under the [Apache License 2.0](LICENSE). Read [AGENTS.md](AGENTS.md) before modifying C11 runtime or `.s` assembly files.

## Build Environment (SteamOS Arch Distrobox)
```bash
distrobox create --name dev-gfx1033 --image archlinux:latest --additional-flags '--device=/dev/dri'
distrobox enter dev-gfx1033 -- sudo pacman -Syu --needed make llvm lld gcc libdrm pkgconf python-numpy
```

## Required Verification Before Opening a PR
On 16 GiB Steam Deck OLED, always build with `make -j1` and run **one GPU process at a time** (waiting for `GTT_Used <= 2048 MiB` between GPU runs, and never writing logs/caches to `/tmp`):
```bash
cd src && make clean
make -j1 CFLAGS="-O2 -Wall -Wextra -Werror -std=c11 $(pkg-config --cflags libdrm libdrm_amdgpu)" all verify-kernels test-cpu
python3 sim_wave32_gfx1033.py && python3 test_wave5_sim.py
cd .. && python3 tools/test_compaction_and_serve.py
```
For C11 modifications, also pass the `make -j1` ASan + UBSan + LSan suite documented in [AGENTS.md](AGENTS.md) §2.

## `gfx1033` Kernel & Runtime Rules
1. **Hard ISA Gates (`verify_kernels.py`)**: Wave32 only; `0` scratch spills (`scratch_*` / `flat_*` forbidden); no RDNA 3+ ops (`v_wmma*`, `global_load_tr*`, `ds_load_tr*`, `v_dot4_f32_fp8*`); decode/aux `<= 64` VGPRs, roof/GEMM/`dp4a`/FA `<= 128` VGPRs, `<= 106` effective SGPRs; `0` 32-bank LDS conflicts; 256-byte symbol alignment.
2. **Cache & Memory Discipline**: Tag streaming weight loads `slc` (never `dlc`; keep DFlash2/activations GL2-cached); keep 64K `--dry-run` `<= 10.72 GiB` and `gfx_bo_active_count() == 0`.
3. **Opt-In Approximate Paths**: Any non-exact optimization must default **OFF** and pass `eval/agent_eval_suite.py` `Q-Delta` gates before preset promotion.
