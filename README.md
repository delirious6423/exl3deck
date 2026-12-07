# exl3deck

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Work_in_Progress-yellow.svg)](#current-status--performance)

> **Work in Progress:** `exl3deck` is under active development. APIs, CLI flags, kernel layouts, and model support are still evolving, and **current performance is not final** — active optimization of prefill, speculative decoding, and memory bandwidth is ongoing.

Bare-metal AMD RDNA 2 (`gfx1033` / Steam Deck) **EXL3 inference engine** written in C11 and hand-tuned RDNA 2 Wave32 assembly (`llvm-mc -mcpu=gfx1033`), dispatched directly to the mainline Linux `amdgpu` DRM driver via `libdrm_amdgpu` PM4 packets — with **zero Vulkan, zero SPIR-V, zero Mesa/RADV, and zero ROCm**.

**Goal:** Build a universal, bare-metal EXL3 runtime for Steam Deck's 12 GiB unified LPDDR5 budget.  
**Current Reference Model:** [Inkling 2 Mini (EXL3)](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) (`inkling2_loop`, 26.4B total / 5.4B effective active across 3 loop passes / 48 virtual layers).

---

## Current Status & Performance

> **Note:** `exl3deck` is a **work in progress** and **performance is not final**. Numbers below are live baseline measurements on a **Steam Deck OLED** (`gfx1033`, 8 CUs, 12 GiB GTT, 100%-GTT Single-IB, full 201K vocab unless noted) running `grant-ai/Inkling-2-Mini-EXL3` (48 virtual layers).

| Workload / Mode | Measured Throughput | Notes |
| :--- | :--- | :--- |
| **LPDDR5 `slc` Bandwidth (`pm4_bench bw`)** | **79.78 GB/s** | 256 MB × 16 iters non-temporal streaming read |
| **2K Chunked Prefill (`eval_niah.py`, lossless)** | **~115.5 tok/s** | 2,179 tokens in 18.86 s; exact 2K NIAH recall **PASS** (`logits_sane=YES`) |
| **Plain `M=1` Lossless Decode (short / 2K ctx)** | **15.05 / 14.68 tok/s** | 9.15 GiB resident; exact greedy baseline |
| **Lossless Speculative Decode (`--spec-decode 1 --spec-adaptive 1`)** | **12.65 tok/s** *(prose)* | 9.51 GiB resident; exact `M=1` token parity; throughput is prompt-dependent (2.06 tok/cycle on open prose, higher on structured/code/RAG prompts) |
| **`--fast` Preset (opt-in)** | **26.21 tok/s** | In-place LUT3 MoE + NVFP4 dense + 2-pass prefill + adaptive spec (3.20 tok/cycle, `+0 B` RAM) |
| **`--turbo` Preset (opt-in)** | **30.92 tok/s** | In-place LUT2/3 MoE + NVFP4 dense + 2-pass loop + top-p 0.85 + adaptive spec + `spec-eps 0.25` (`+0 B` RAM) |
| **Batched `M=8` Verify/Prefill Slice (`--bench-prefill` @ 2K)** | **54.70 tok/s** | 146.24 ms / 8 tok (560.0 GFLOPs/s, 48 virtual layers) |

---

## Supported Architectures & Roadmap

Most of the engine is already **model-agnostic** (`amdgpu_pm4`, EXL3 `mcg` trellis GEMV/GEMM kernels, `128×128` Block-FP8 & NVFP4 kernels, GQA/SWA Flash-Attention, RMSNorm/RoPE/SwiGLU, safetensors loader, BPE tokenizer, and speculative decoding infrastructure).

| Status | Architecture / Feature | Notes |
| :--- | :--- | :--- |
| **Supported** | `inkling2_loop` (Inkling 2 Mini EXL3) | Full 48-virtual-layer looped MoE, 5:1 SWA/full attention, relative-position bias, 4-tap short-conv, DFlash2 r4 drafter, `--fast` / `--turbo` presets |
| **Planned** | Standard Dense Transformers (Llama, Qwen, Mistral, Gemma) | Reuse existing EXL3 `mcg` + FP8/BF16 + GQA Flash-Attention + RoPE kernels via a generic config-driven forward graph |
| **Planned** | Standard MoE Transformers (Qwen-MoE, Mixtral, DeepSeek-style) | Reuse grouped top-`k` MoE routing + EXL3 `K=2..4` trellis GEMV/GEMM |
| **Planned** | Additional EXL3 Codebooks & Bitrates (`K=1..8`) | Generalize beyond `K=2, 3, 4` `mcg` single-codebook checkpoints |
| **Planned** | OpenAI-Compatible Local Server | Lightweight HTTP/SSE server frontend on top of the C11 runtime |

---

## Highlights

- **Zero-Abstraction GPU Stack:** Direct `libdrm_amdgpu` PM4 Type-3 compute submission (`src/amdgpu_pm4.c`) to `/dev/dri/renderD*` with static pinned BOs and batched command buffers.
- **12 GiB Unified Memory Fit:** Keeps all active text + drafter weights resident under 12 GiB (2.67 bpw `mcg` EXL3 routed experts, `128×128` Block-FP8 dense/unembed linears, EXL3-K4 embeddings, and NVFP4-4/6 DFlash2 r4 drafter), alongside the FP8 KV cache (5:1 sliding-window 1,024 / full attention), 4-tap short-conv ring buffers, and compute scratch.
- **Hand-Tuned `gfx1033` Assembly Kernels (16 `.s` modules):**
  - Non-temporal `slc` streaming loads for EXL3 experts to protect Van Gogh's ~1 MB L2 cache.
  - In-register 16-point / 128-point Walsh-Hadamard transforms (`ds_swizzle_b32`, `v_permlane16_b32`) with zero LDS bank conflicts.
  - Compute-roof `v_dot2_f32_f16` and `v_pk_fma_f16` tiled GEMMs (`M=1` up to `M=512` prefill) and cooperative Flash-Attention with learned relative-position bias and attention sinks.
  - Zero scratch spills and strict VGPR/SGPR/LDS static auditing via `src/verify_kernels.py`.
- **Advanced Speculative Decoding:** Bundled QAT **DFlash2 r4** NVFP4 drafter, hybrid n-gram grafting, confidence-guided adaptive draft width, `M≤64` tree verification (`tree64`), and 2-step chained drafting.
- **Lossless Default + Opt-In Speed Presets:** Default execution is bit-exact against reference decoders. Opt-in `--fast` and `--turbo` presets unlock in-place LUT3/LUT2 MoE repacking (`+0 B` RAM), in-place FP8→NVFP4 dense repacking (`+0 B` RAM), loop-pass tuning, and top-p expert pruning.

---

## Hardware & Software Prerequisites

- **Hardware:** Steam Deck OLED (AMD Van Gogh APU, RDNA 2 `gfx1033`, 8 CUs, 16 GB LPDDR5-6400 unified memory).
- **OS / Driver:** SteamOS or Linux with mainline `amdgpu` kernel driver and read/write access to `/dev/dri/renderD*` (`render` group).
- **Toolchain:** `make`, `gcc`, `llvm-mc`, `ld.lld`, `llvm-objcopy`, `llvm-objdump`, `pkg-config`, `libdrm` (`libdrm_amdgpu`), `python3`, `numpy`.

### 1. SteamOS Toolchain Setup (Arch Distrobox)

On SteamOS, you do not need to unlock the read-only root filesystem to build. Use an Arch Linux Distrobox with `/dev/dri` passthrough:

```bash
distrobox create --name dev-gfx1033 --image archlinux:latest --additional-flags '--device=/dev/dri'
distrobox enter dev-gfx1033 -- sudo pacman -Syu --needed make llvm lld gcc libdrm pkgconf python-numpy
```

### 2. SteamOS 12 GiB GTT Limit (Optional, Recommended for Full-Residency 32K–64K Context)

Stock SteamOS caps `amdgpu` GTT allocations at 8 GiB. To unlock 12 GiB (or 10 GiB) GTT for full-residency execution without swap:

```bash
# Inspect current GTT limit
./setup_steamos_gtt_12gb.sh verify

# Apply 12 GiB GTT limit (persists across SteamOS atomic updates) and reboot
sudo ./setup_steamos_gtt_12gb.sh apply 12
sudo reboot

# Revert to stock SteamOS defaults at any time
sudo ./setup_steamos_gtt_12gb.sh revert
```

> **Note:** `setup_steamos_gtt_12gb.sh apply` temporarily disables `steamos-readonly` to add a GRUB drop-in and a systemd sync service, then re-enables `steamos-readonly`. Review [SECURITY.md](SECURITY.md) and the script before running it.

---

## Quick Start

### 1. Build & Run CPU Verification

```bash
cd src
make all
make verify-kernels
make test-cpu
```

Or run the turnkey Steam Deck bring-up script (builds, verifies CPU + GPU bandwidth, and downloads the checkpoint):

```bash
./src/install_and_run_steamdeck.sh
```

### 2. Download the Checkpoint

Download [grant-ai/Inkling-2-Mini-EXL3](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) (~10.08 GB):

```bash
hf download grant-ai/Inkling-2-Mini-EXL3 --local-dir ~/models/Inkling-2-Mini-EXL3
```

### 3. Run Inference

```bash
cd src

# Dry-run 12 GiB unified memory plan (no GPU required)
./inkling2_cli --dry-run --max-ctx 65536 --dflash2 1 --vision 1

# Standard lossless decode (M=1)
./inkling2_cli \
  --model-dir ~/models/Inkling-2-Mini-EXL3 \
  --kernel-dir . \
  --prompt "Explain how a Walsh-Hadamard transform works in 3 sentences." \
  --max-tokens 128

# Lossless DFlash2 speculative decoding with adaptive tree verification
./inkling2_cli \
  --model-dir ~/models/Inkling-2-Mini-EXL3 \
  --kernel-dir . \
  --spec-decode 1 --spec-adaptive 1 \
  --prompt "Write a C11 ring buffer implementation." \
  --max-tokens 256

# Opt-in high-speed presets (--fast or --turbo)
./inkling2_cli --model-dir ~/models/Inkling-2-Mini-EXL3 --kernel-dir . --fast --prompt "Hello!" --max-tokens 128
./inkling2_cli --model-dir ~/models/Inkling-2-Mini-EXL3 --kernel-dir . --turbo --prompt "Hello!" --max-tokens 128
```

---

## CLI Reference (`inkling2_cli`)

### Core Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-h`, `--help` | — | Print usage summary and exit |
| `--model-dir <path>` | `.` | Path to `Inkling-2-Mini-EXL3` checkpoint directory |
| `--kernel-dir <path>` | `.` | Directory containing compiled `.elf` / `.bin` kernels |
| `--prompt <text>` | `"Hello"` | Inline prompt string |
| `--prompt-file <path>` | — | Read prompt from a text file |
| `--max-ctx <N>` | `2048` | Maximum context length for KV cache allocation |
| `--ctx-len <N>` | `0` | Override max context length after benchmark presets |
| `--max-tokens <N>` | `8` | Maximum number of tokens to generate |
| `--max-layers <N>` | `48` | Limit number of virtual layers executed |
| `--temp <float>` | `0.0` | Sampling temperature (`0.0` = greedy argmax) |
| `--shortlist <0\|1>` | `0` | Restrict LM head (`unembed`) to the bundled 32K vocabulary shortlist |
| `--dflash2 <0\|1>` | `0` | Load bundled QAT DFlash2 r4 speculative drafter |
| `--vision <0\|1>` | `0` | Include vision encoder budget in `--dry-run` memory plan (vision inference path not yet wired) |
| `--dry-run` | off | Print 12 GiB unified memory plan and exit without touching the GPU |

### Speculative Decoding Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--spec-decode <0\|1>` | `0` | Enable DFlash2 speculative decoding |
| `--spec-m <N>` | `8` | Draft verification batch size `M` |
| `--spec-tree <0\|1>` | `0` | Enable tree-structured draft verification (`M≤64` via `tree64`) |
| `--spec-adaptive <0\|1>` | `0` | Confidence-guided adaptive draft width |
| `--spec-chain <0\|1>` | `0` | 2-step chained DFlash2 tree drafting |
| `--ngram-m <2..64>` | `32` | Hybrid grafted n-gram draft length |
| `--d2-draft <0\|1>` | `0` | Toggle D2 requantized drafter path |
| `--draft-shortlist <0\|1>` | `1` | Toggle 32K shortlist for drafter head |
| `--spec-eps <float>` | `0.0` | Opt-in relaxed speculative acceptance threshold (`0.0` = exact) |

### Opt-In Speed Presets & Tuning (All Default OFF)

| Flag | Description |
| :--- | :--- |
| `--fast` | High-quality speed preset: `--fast-moe-lut 1 --fast-dense-nvfp4 1 --prefill-passes 2 --spec-decode 1 --spec-adaptive 1` |
| `--turbo` | Max-speed preset: `--fast-moe-lut 2 --fast-dense-nvfp4 1 --prefill-passes 2 --loop-passes 2 --expert-top-p 0.85 --spec-decode 1 --spec-adaptive 1 --spec-eps 0.25` |
| `--fast-moe-lut <0\|1\|2>` | In-place MoE repacking (`+0 B` RAM): `1` = 3.0-bpw 2D Pair-LUT (`K=3`), `2` = also 2.0-bpw 4D LUT2 (`K=2`) |
| `--fast-dense-nvfp4 <0\|1>` | In-place FP8 → Block-16 NVFP4 repacking for dense QKVG+O (`+0 B` RAM, −43.8% dense bandwidth) |
| `--prefill-passes <1..3>` | Number of looped core passes during prefill (default `3`) |
| `--loop-passes <1..3>` | Number of looped core passes during decode (default `3`) |
| `--loop-exit-eps <float>` | Early-exit threshold for looped passes (default `0.0` = disabled) |
| `--expert-top-p <float>` | Nucleus top-p expert pruning threshold (default `0.0` = all top-8) |
| `--turbo-topk <2..8>` | Override active routed expert count `k` (default `8`) |

### Benchmarks, Memory & Profiling

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--bench-2k` / `--bench-32k` | off | Run 2K / 32K context decode benchmark |
| `--bench-spec-32k` | off | Run 32K speculative decode benchmark |
| `--bench-prefill` | off | Run prefill throughput benchmark |
| `--profile-pm4` | off | Print per-kernel PM4 GPU timing attribution |
| `--hybrid-resident <0\|1>` | `1` | Keep dense weights in pinned GTT |
| `--userptr <0\|1>` | `0` | Use AMDGPU userptr mapping |
| `--allow-swap <0\|1>` | `0` | Allow startup when free RAM requires swap |
| `--ecache-mb <N>` | `0` | Expert cache budget in MiB (`0` = auto) |
| `--debug-df2` | off | Print verbose DFlash2 speculative diagnostics |
| `--test-spec-kernels` | off | Run built-in GPU speculative kernel self-test |

---

## Testing, Kernel Auditing & Evaluation

```bash
cd src

# 1. Static ISA, zero-spill, register-cap & 32-bank LDS audit
make verify-kernels

# 2. CPU reference math, safetensors loader, BPE tokenizer & E2E runtime tests
make test-cpu

# 3. Live GPU microbenchmarks (LPDDR5 slc bandwidth, EXL3/FP8/NVFP4 GEMV, FA, peak TFLOPS)
make test-gpu

# 4. Needle-in-a-Haystack (NIAH) recall & greedy M=1 vs spec-decode parity eval
python3 eval_niah.py --dry-run
python3 eval_niah.py --model-dir ~/models/Inkling-2-Mini-EXL3 --contexts 2048,8192,32768 --depths 0.1,0.5,0.9 --compare-spec
```

---

## Repository Structure

```text
.
├── LICENSE                        # Apache License, Version 2.0
├── NOTICE                         # Attribution & third-party model notices
├── README.md                      # Project overview, quick start, CLI reference
├── SPEC.md                        # Full technical architecture & roofline specification
├── CONTRIBUTING.md                # Build, kernel audit & contribution guidelines
├── CODE_OF_CONDUCT.md             # Contributor Covenant 2.1
├── SECURITY.md                    # Security policy & privileged script notes
├── setup_steamos_gtt_12gb.sh      # SteamOS 12 GiB GTT/TTM GRUB + systemd helper
├── docs/
│   └── KERNELS.md                 # Inventory of all 16 gfx1033 assembly modules
└── src/
    ├── Makefile                   # Build, verify-kernels, test-cpu, test-gpu targets
    ├── README.md                  # Developer guide for src/
    ├── install_and_run_steamdeck.sh # Turnkey Steam Deck bring-up script
    ├── amdgpu_pm4.{c,h}           # Bare-metal libdrm_amdgpu PM4 submission layer
    ├── inkling2_cli.c             # Main inference CLI, memory planner & spec loop
    ├── inkling2_engine.{c,h}      # Unified 12 GiB memory planner & engine config
    ├── inkling2_forward.{c,h}     # 48-virtual-layer forward pass & DFlash2 PM4 emitters
    ├── checkpoint_loader.{c,h}    # Multi-shard checkpoint & DFlash2 weight mapper
    ├── safetensors_loader.{c,h}   # Zero-copy safetensors header & tensor reader
    ├── bpe_tokenizer.{c,h}        # Standalone C11 BPE tokenizer
    ├── ngram_drafter.{c,h}        # Hybrid n-gram speculative drafter
    ├── bench_main.c               # Phase 0–3 PM4 kernel microbenchmark harness
    ├── test_loader.c              # Safetensors loader unit test
    ├── test_e2e_runtime.c         # CPU end-to-end runtime unit test
    ├── *.s                        # 16 hand-written gfx1033 RDNA 2 assembly modules
    ├── ref_*.py                   # Float64 CPU reference decoders & test generators
    ├── verify_kernels.py          # Static ISA, register & 32-bank LDS auditor
    ├── eval_niah.py               # 2K–32K NIAH & spec-decode parity harness
    └── test_code_rag_prompt.txt   # Sample code-RAG prompt fixture
```

---

## Further Documentation

- **[Technical Specification (`SPEC.md`)](SPEC.md)** — Hardware envelope, `inkling2_loop` 24-layer / 48-virtual-pass topology, 12 GiB memory budget, PM4 dispatch design, and roofline model.
- **[Kernel Reference (`docs/KERNELS.md`)](docs/KERNELS.md)** — Breakdown of all 16 `gfx1033` assembly modules, kernel families, register/LDS caps, and audit gates.
- **[Contributing (`CONTRIBUTING.md`)](CONTRIBUTING.md)** — Distrobox setup, assembly rules, and PR checklist.

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

> Model weights (e.g., `grant-ai/Inkling-2-Mini-EXL3` and `thinkingmachines/Inkling-2-Mini`) are not included in this repository and remain subject to their respective upstream licenses.
