# exl3deck

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Work_in_Progress-yellow.svg)](#current-status--performance)

> **Work in Progress:** `exl3deck` is under active development. APIs, CLI flags, kernel layouts, and model support are still evolving, and **current performance is not final** — active optimization of prefill, speculative decoding, and memory bandwidth is ongoing.

Bare-metal AMD RDNA 2 (`gfx1033` / Steam Deck) **EXL3 inference engine** written in C11 and hand-tuned RDNA 2 Wave32 assembly (`llvm-mc -mcpu=gfx1033`), dispatched directly to the mainline Linux `amdgpu` DRM driver via `libdrm_amdgpu` PM4 packets — with **zero Vulkan, zero SPIR-V, zero Mesa/RADV, and zero ROCm**.

**Goal:** Build a universal, bare-metal EXL3 runtime for Steam Deck's 12 GiB unified LPDDR5 budget.  
**Current Reference Model:** [Inkling 2 Mini (EXL3)](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) (`inkling2_loop`, 26.4B total / 5.4B effective active across 3 loop passes / 48 virtual layers).

---

## Current Status & Performance

> **Note:** `exl3deck` is under active optimization. All numbers below are **real, sequentially verified silicon measurements** on a **Steam Deck OLED** (`gfx1033`, 8 CUs, 16 GiB LPDDR5 / 12 GiB GTT cap, 100%-GTT Single-IB, full 201K vocab) running `grant-ai/Inkling-2-Mini-EXL3` (48 virtual layers, `main` after P0–P3 PRs #4–#7).

| Workload / Mode | Measured Throughput | Notes |
| :--- | :--- | :--- |
| **LPDDR5 `slc` Bandwidth (`pm4_bench bw`)** | **79.78 GB/s** *(67.6 GB/s desktop)* | 256 MB × 16–32 iters non-temporal streaming read |
| **Plain `M=1` Lossless Decode (`--bench-2k`, 3-pass)** | **15.63–16.37 tok/s** *(16.55 w/ shortlist)* | Exact FP8 + exact EXL3 + 201K unembed (`Aux+Norm+Rtr` cut `6.97 → 2.53–3.89 ms`; 32K Pillar 2A shortlist cuts Unembed `6.90 → 1.40 ms`) |
| **Plain `M=1` Fast / Turbo (`--bench-2k`, 100%-GTT)** | **20.41–21.87 tok/s** (`--fast` + `IK2LH01`) / **25.62 tok/s** (`--turbo`) | `--turbo + IK2LH01` hits **`72.02 GB/s` (`90.0%` LPDDR5 BW!)** pure M=1; `--fast-dense-nvfp4` startup repack `115–123 ms` |
| **DFlash2 r4 5-Layer Draft & 32K Long-Context Spec** | **5.05 ms draft** / **33.46 tok/s @ 32K** *(85% acc)* | `-41.3%` draft latency (`8.60 → 5.05 ms`) via `v_perm_b32` + 3-desc QKV; P2 Sparse GPUVM KV fits 32K 100%-GTT (`66 MiB` live of `528 MiB` VA) |
| **Live 5-Turn Agent Sweep (`--agent-jsonl`, 4K ctx)** | **19.66 tok/s** (`lossless`) / **22.42 tok/s** (`--fast`) / **35.00 tok/s** (`--turbo`, **48.21** peak) | **`0.0000` Q-Delta** on `--fast` (`100%` entity recall & numeric grounding); **`144.8 ms`** multi-turn follow-up TTFT (`99.8%` Turn-2+ LCP `live-exact` hit) |
| **Bilingual `zh-TW` JSON Call Summary (`IK2LH01` + 49K `IK2DV01`)** | **18.21 tok/s** (`+34.8%` vs lossless `13.51`) | 14,420 pinned CJK draft tokens raise draft accept `33.6% → 39.5%` with **zero numeric/entity hallucination** |
| **Real 1K Prefill (`996` tok, 48 vlayers)** | **123.5 tok/s** (`lossless`) / **134.4 tok/s** (`--turbo`) | TDR-proof async sub-IB slicing + LPT reverse Q-tiles + reverse K-tiles/deferred sink |
| **On-Demand 23-Layer NVFP4 ViT (`dense-00002.safetensors`)** | **64.8 ms** (`80×80`) / **112.4 ms** (`160×160`) / **304.5 ms** (`320×320`, 64 tok) | `170.0 MiB` on-demand slab, `5` TDR-safe sub-IB submits, `nans=0`, `0` leaked BOs (native `640×640` = `3.37 s`, 256 tok) |

---

## Supported Architectures & Roadmap

Most of the engine is already **model-agnostic** (`amdgpu_pm4`, EXL3 `mcg` trellis GEMV/GEMM kernels, `128×128` Block-FP8 & NVFP4 kernels, GQA/SWA Flash-Attention, RMSNorm/RoPE/SwiGLU, safetensors loader, BPE tokenizer, pushdown JSON/tool grammar engine, and speculative decoding infrastructure).

| Status | Architecture / Feature | Notes |
| :--- | :--- | :--- |
| **Supported** | `inkling2_loop` (Inkling 2 Mini EXL3 + 23-Layer NVFP4 ViT) | Full 48-virtual-layer looped MoE, 5:1 SWA@2048/full sparse-GPUVM attention, calibrated `IK2LH01` NVFP4 & bilingual 49K `IK2DV01` sidecars, offline stock-8GB `K=3→K=2` cold-expert repacker, and on-demand 23-layer NVFP4 ViT encoder |
| **Supported** | OpenAI-Compatible Local Server & AgentCore | Hardened C11 HTTP/1.1 + SSE daemon (`--serve`, `image_url` multipart parsing, `/shutdown` auth, disconnect cancel), `--agent-jsonl` pipe, `PIN_SLOTS=2` 8-slot in-VRAM LCP turn ring, pushdown JSON-Schema + Pillar 2A dynamic shortlist co-drafter, plus zero-dep Python LSM sawtooth compaction proxy (`tools/exl3deck_serve.py`) |
| **ISA + Loaders Ready** | Qwen4-MoE & Mainline `mul1` EXL3 (`K=2..8`) | Runtime `model_arch_t` (`config.json` + safetensors `__metadata__`), zero-dep `.tiktoken` loader, zero-LUT `exl3_mul1_ops.s` (`K=2..8`), `qsa_sparse_flash_attn_f16`, `mtp.*` head discovery, and `MADV_RANDOM` async-prefetch BF16 NVMe SSD Engram LRU loader (generic non-looped forward graph planned next) |

---

## Highlights

- **Zero-Abstraction GPU Stack:** Direct `libdrm_amdgpu` PM4 Type-3 compute submission (`src/amdgpu_pm4.c`) to `/dev/dri/renderD*` with refcounted shared-ELF executable BOs (`16` BOs total), Retained-IB replay, AMDGPU compute context priority (`--gpu-priority low` default), and non-blocking async sub-IB prefill pacing (`--layers-per-submit`).
- **12 GiB Unified Memory Fit:** Keeps all active text + drafter weights resident under `10.72 GiB` even at 64K context + DFlash2 + Vision budget (2.67 bpw `mcg` EXL3 routed experts, `128×128` Block-FP8 dense/unembed linears, EXL3-K4 embeddings, and NVFP4-4/6 DFlash2 r4 drafter), alongside the FP8 KV cache (5:1 sliding-window 1,024 / full attention), 4-tap short-conv ring buffers, and compute scratch.
- **Hand-Tuned `gfx1033` Assembly Kernels (19 `.s` modules, `147/147` CLI kernels / 167 ELF symbols audited):**
  - Pure-VALU DPP16 `row_xmask` reductions & WHT128 butterflies (`-2,700+ lgkmcnt(0)` stalls/tok), `v_perm_b32` 0-LDS NVFP4/D2 register-LUT unpack, tiled `M>=32` NVFP4 prefill (`1.93×`), dual-plane INT8 `dp4a` `64×128×64` prefill GEMMs (`72 B` conflict-free stride), GPU sparse CSR penalties, zero-LUT `mul1` EXL3 (`K=2..8`), Qwen4 QSA sparse Flash-Attention, 3.125-bpe Hadamard-Lloyd-Max aged KV, and 23-layer NVFP4 ViT ops.
  - Non-temporal `slc` streaming loads across EXL3 experts, FP8 weights, and NVFP4 (`nvfp4_gemv.s`) weights/scales to protect Van Gogh's ~1 MB L2 cache while keeping activations pinned.
  - Zero scratch spills, strict VGPR/SGPR/ABI and **fatal disassembled-ELF 32-bank LDS auditing** (`src/verify_kernels.py`), and delayed-VMEM + delayed-LGKM Wave32 cycle-accurate simulation (`src/sim_wave32_gfx1033.py`, `src/test_wave5_sim.py`).
- **Local AI AgentCore & Structured Co-Drafting (`--serve` / `--agent-jsonl`):**
  - Persistent C11 OpenAI HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/shutdown`) with an 8-slot in-VRAM Longest-Common-Prefix (LCP) turn ring for near-instant multi-turn tool loops.
  - Pure-C11 pushdown JSON-Schema & OpenAI `tools` grammar automaton (supporting both native Inkling-2 tool framing and XML/JSON envelopes) that splices forced structural tokens directly into speculative draft chains at `0 ms` neural cost.
  - Zero-dependency Python companion tools (`tools/exl3deck_compaction.py`, `tools/exl3deck_serve.py`) providing LSM sawtooth KV prefix compaction, SSE prefill heartbeats, and ephemeral utility-prompt isolation.
- **Advanced Speculative Decoding & Prefix Caching:** Bundled QAT **DFlash2 r4** NVFP4 drafter, Suffix Automaton (SAM) co-drafter with `IK2SAM01` binary snapshots, `IK2PFX03` incremental delta disk prefix cache, `M≤64` tree verification (`tree64`), and parallel 8-lane Wave32 DPP `spec_conf_gate_cond`.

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

### 3. Run OpenAI-Compatible Server (For Chat UIs & Agent Harnesses)

Launch one resident server instance (keeps weights pinned in unified RAM + 8-slot in-VRAM KV turn ring active across multi-turn conversations) and point OpenCode, Cline, Continue, Aider, Open WebUI, or any OpenAI SDK client at `http://127.0.0.1:8080/v1`:

```bash
cd /path/to/exl3deck

# Recommended all-rounder: ~23.3 tok/s prose, ~31.8 tok/s tool-calling, smooth desktop UI
./src/inkling2_cli \
  --model-dir ~/models/Inkling-2-Mini-EXL3 \
  --kernel-dir ./src \
  --serve 127.0.0.1:8080 \
  --fast --fast-dense-nvfp4 1 --rep-penalty 1.05 \
  --layers-per-submit 8 --gpu-priority low
```

- **Endpoints:** `POST /v1/chat/completions` (SSE streaming & non-streaming, OpenAI `tools`, `tool_choice`, `response_format`, `reasoning_effort`), `POST /v1/completions`, `GET /v1/models`, `GET /health`, `POST /shutdown`.
- **Optional Python Proxy (SSE prefill heartbeats + LSM sawtooth compaction + ephemeral auto-title isolation):**
  ```bash
  python3 tools/exl3deck_serve.py \
    --cli ./src/inkling2_cli \
    --model-dir ~/models/Inkling-2-Mini-EXL3 \
    --persistent-daemon --layers-per-submit 8 --gpu-priority low \
    --host 127.0.0.1 --port 8080
  ```

### 4. Run One-Shot CLI Inference

```bash
cd src

# Dry-run 12 GiB unified memory plan (no GPU required)
./inkling2_cli --dry-run --max-ctx 65536 --dflash2 1 --vision 1

# Standard lossless decode (M=1, ~16.3 tok/s; add --spec-decode 1 --spec-adaptive 1 for ~22.3 tok/s lossless tools)
./inkling2_cli \
  --model-dir ~/models/Inkling-2-Mini-EXL3 \
  --kernel-dir . \
  --prompt "Explain how a Walsh-Hadamard transform works in 3 sentences." \
  --max-tokens 128

# Recommended high-speed 3-pass (~23.3 tok/s prose, ~31.8 tok/s structured tools)
./inkling2_cli \
  --model-dir ~/models/Inkling-2-Mini-EXL3 \
  --kernel-dir . \
  --fast --fast-dense-nvfp4 1 --rep-penalty 1.05 \
  --prompt "Explain how a Walsh-Hadamard transform works in 3 sentences." \
  --max-tokens 128

# Max-speed non-breaking 2-pass decode (~34.7–35.0 tok/s, -256 MiB VRAM, keeps 3-pass prefill)
./inkling2_cli \
  --model-dir ~/models/Inkling-2-Mini-EXL3 \
  --kernel-dir . \
  --turbo \
  --prompt "Explain how a Walsh-Hadamard transform works in 3 sentences." \
  --max-tokens 128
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

### AgentCore Server, Structured Grammar & Scheduling Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--serve <[host:]port>` | off | Run persistent OpenAI-compatible HTTP/1.1 + SSE server with 8-slot in-VRAM LCP turn ring |
| `--agent-jsonl` | off | Run persistent stdin/stdout JSONL agent daemon (one resident GPU process) |
| `--chat-format <auto\|inkling2\|chatml\|raw>` | `auto` | Prompt chat/tool template (`auto` selects native Inkling-2 framing when supported by tokenizer) |
| `--json-object` | off | Constrain output to a valid RFC-8259 JSON object via pushdown grammar + forced co-drafting |
| `--json-schema <path\|json>` | — | Constrain output to a JSON Schema (supports OpenAI `response_format.json_schema` & nullable unions) |
| `--tools <path\|json>` | — | Enable dependent OpenAI function-calling schema grammar |
| `--tool-choice <auto\|required\|none\|name>` | `auto` | Control tool invocation policy when `--tools` is active |
| `--stop <str>` | — | Add UTF-8 streaming stop sequence (repeatable up to 8 sequences) |
| `--rep-penalty <float>` | `1.0` | Windowed (256-token) repetition penalty (`1.05–1.08` recommended for fast presets) |
| `--freq-penalty` / `--pres-penalty` | `0.0` | Windowed frequency and presence penalties |
| `--prefix-cache <dir>` | — | Enable `IK2PFX03` incremental delta disk KV prefix cache |
| `--gpu-priority <very_low\|low\|normal\|high>` | `low` | AMDGPU compute context priority via `amdgpu_cs_ctx_create2` (protects SteamOS compositor) |
| `--layers-per-submit <N>` | `0` | Split long `M≥16` prefills into non-blocking async sub-IB slices of `N` virtual layers (`8` recommended; keeps `M≤8` spec verify on Retained-Tree-IB) |

### Opt-In Speed Presets & Tuning (All Default OFF)

| Flag | Description |
| :--- | :--- |
| `--fast` | High-quality speed preset: `--fast-moe-lut 1 --spec-decode 1 --spec-adaptive 1` (combine with `--fast-dense-nvfp4 1 --rep-penalty 1.05` for `~23.3 tok/s` prose / `~31.8 tok/s` tools) |
| `--turbo` | Max-speed non-breaking 2-pass decode preset (`--dflash2 0 --fast-moe-lut 2 --fast-dense-nvfp4 1 --prefill-passes 3 --loop-passes 2 --expert-top-p 0.88 --rep-penalty 1.08`, `~34.7–35.0 tok/s`, `-256 MiB` VRAM) |
| `--fast-moe-lut <0\|1\|2>` | In-place MoE repacking (`+0 B` RAM): `1` = 3.0-bpw 2D Pair-LUT (`K=3`), `2` = also 2.0-bpw 4D LUT2 (`K=2`) |
| `--fast-dense-nvfp4 <0\|1>` | In-place FP8 → Block-16 NVFP4 repacking for dense QKVG+O, 24 Wr matrices, and 201K LM head (`+0 B` RAM, −43.8% dense & unembed bandwidth) |
| `--prefill-passes <1..3>` | Number of looped core passes during prefill (default `3`; keep `3` for quality stability) |
| `--loop-passes <1..3>` | Number of looped core passes during decode (default `3`; `2` doubles decode speed with `--dflash2 0`) |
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

> **Steam Deck 16 GiB / 12 GiB GTT Rule:** Run builds (`make -j1`) and live GPU tests **strictly sequentially** (one GPU process at a time) so the 10.7 GiB resident model never triggers an OOM.

```bash
# 1. Static ISA, zero-spill, register-cap & 32-bank LDS audit (140/140 CLI kernels)
make -C src -j1 verify-kernels

# 2. Delayed-VMEM Wave32 ISA simulator verification (Wave-3, Wave-5.5/6 & Wave-7 kernels)
python3 src/sim_wave32_gfx1033.py
python3 src/test_wave5_sim.py

# 3. CPU reference math, safetensors loader, BPE tokenizer, AgentCore & E2E runtime tests
make -C src -j1 test-cpu

# 4. Zero-dep LSM sawtooth compaction, HTTP/SSE proxy & 36-task agent eval selftests
python3 tools/test_compaction_and_serve.py
python3 eval/agent_eval_suite.py --selftest

# 5. Strictly sequential live Steam Deck OLED hardware gate (memory-drain guarded)
./tools/run_serial_deck_tests.sh ~/models/Inkling-2-Mini-EXL3

# 6. Needle-in-a-Haystack (NIAH) recall & greedy M=1 vs spec-decode parity eval
python3 src/eval_niah.py --dry-run
python3 src/eval_niah.py --model-dir ~/models/Inkling-2-Mini-EXL3 --contexts 2048,8192,32768 --depths 0.1,0.5,0.9 --compare-spec
```

---

## Repository Structure

```text
.
├── LICENSE                        # Apache License, Version 2.0
├── NOTICE                         # Attribution & third-party model notices
├── CHANGELOG.md                   # Release & wave-by-wave engineering changelog
├── README.md                      # Project overview, quick start, CLI reference
├── SPEC.md                        # Full technical architecture & roofline specification
├── AGENTS.md                      # Hardware invariants & engineering guardrails
├── CONTRIBUTING.md                # Build, kernel audit & contribution guidelines
├── CODE_OF_CONDUCT.md             # Contributor Covenant 2.1
├── SECURITY.md                    # Security policy & privileged script notes
├── setup_steamos_gtt_12gb.sh      # SteamOS 12 GiB GTT/TTM GRUB + systemd helper
├── docs/
│   ├── KERNELS.md                 # Inventory of all 16 gfx1033 assembly modules (140 CLI kernels)
│   └── PLAN_WAVE7_LOSSLESS_ROOFLINE.md # Wave-7 roofline audit, 5-pillar plan & live silicon report
├── eval/
│   ├── agent_eval_suite.py        # 36-task / 50-turn bilingual Agent & Call-Summary Q-Delta eval
│   └── datasets/                  # Realistic tool-calling, safety & ASR call-summary fixtures
├── tools/
│   ├── exl3deck_compaction.py     # Sticky & LSM sawtooth KV prefix compaction + pressure hysteresis
│   ├── exl3deck_serve.py          # Zero-dep OpenAI HTTP/SSE proxy (heartbeats, utility isolation)
│   ├── test_compaction_and_serve.py # Offline unit & HTTP/SSE integration tests
│   └── run_serial_deck_tests.sh   # Memory-guarded sequential Steam Deck OLED test runner
└── src/
    ├── Makefile                   # Build, verify-kernels, test-cpu, test-gpu targets
    ├── README.md                  # Developer guide for src/
    ├── install_and_run_steamdeck.sh # Turnkey Steam Deck bring-up script
    ├── amdgpu_pm4.{c,h}           # Bare-metal libdrm_amdgpu PM4 submission, priority & async slices
    ├── agent_grammar.{c,h}        # Pushdown JSON-Schema & OpenAI tool automaton + co-drafter
    ├── agent_server.{c,h}         # Persistent HTTP/SSE server, JSONL daemon & 8-slot LCP turn ring
    ├── prefix_cache.{c,h}         # IK2PFX03 incremental delta KV prefix cache & IK2MEMO1 ledger
    ├── inkling2_cli.c             # Main inference CLI, memory planner, --serve & spec loop
    ├── inkling2_engine.{c,h}      # Unified 12 GiB memory planner, radix sampler & penalty ring
    ├── inkling2_forward.{c,h}     # 48-virtual-layer forward pass, Retained-IB & DFlash2 emitters
    ├── checkpoint_loader.{c,h}    # Multi-shard checkpoint & DFlash2 weight mapper
    ├── safetensors_loader.{c,h}   # Zero-copy safetensors header & Wyhash64 tensor reader
    ├── bpe_tokenizer.{c,h}        # Standalone C11 BPE tokenizer & IK2BPE02 mmap sidecar
    ├── ngram_drafter.{c,h}        # Suffix Automaton (SAM) co-drafter & IK2SAM01 binary snapshot
    ├── bench_main.c               # Phase 0–3 PM4 kernel microbenchmark harness
    ├── test_loader.c              # Safetensors loader unit test
    ├── test_e2e_runtime.c         # CPU end-to-end runtime & Wave-5.5/6 unit test
    ├── test_deck_hw_regressions.c # Hardware regression & SAM/speculative tests
    ├── test_agent_workloads.c     # Wave-4 AgentCore grammar, ring & HTTP/SSE tests
    ├── *.s                        # 16 hand-written gfx1033 RDNA 2 assembly modules
    ├── sim_wave32_gfx1033.py      # Delayed-VMEM Wave32 ISA cycle simulator
    ├── test_wave5_sim.py          # Wave-5.5/6 & Wave-7 kernel simulator accuracy & speedup suite
    ├── ref_*.py                   # Float64 CPU reference decoders & test generators
    ├── verify_kernels.py          # Static ISA, register & 32-bank LDS auditor
    ├── eval_niah.py               # 2K–32K NIAH & spec-decode parity harness
    └── test_code_rag_prompt.txt   # Sample code-RAG prompt fixture
```

---

## Further Documentation

- **[Changelog (`CHANGELOG.md`)](CHANGELOG.md)** — Wave-by-wave engineering summary and real Steam Deck OLED benchmark history.
- **[Wave-7 Engineering Plan & Live Report (`docs/PLAN_WAVE7_LOSSLESS_ROOFLINE.md`)](docs/PLAN_WAVE7_LOSSLESS_ROOFLINE.md)** — Ground-truth PM4 roofline audit, EXL3 VALU & `lm_head` findings, 5-pillar optimization plan, and live sequential Steam Deck OLED results.
- **[Technical Specification (`SPEC.md`)](SPEC.md)** — Hardware envelope, `inkling2_loop` 24-layer / 48-virtual-pass topology, 12 GiB memory budget, PM4 dispatch design, and roofline model.
- **[Kernel Reference (`docs/KERNELS.md`)](docs/KERNELS.md)** — Breakdown of all 16 `gfx1033` assembly modules (`140/140` CLI kernels), kernel families, register/LDS caps, and audit gates.
- **[Contributing (`CONTRIBUTING.md`)](CONTRIBUTING.md)** — Distrobox setup, assembly rules, and PR checklist.

---

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

> Model weights (e.g., `grant-ai/Inkling-2-Mini-EXL3` and `thinkingmachines/Inkling-2-Mini`) are not included in this repository and remain subject to their respective upstream licenses.
