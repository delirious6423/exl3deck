# exl3deck

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active_Optimization-yellow.svg)](#verified-steam-deck-oled-performance)

Bare-metal AMD RDNA 2 (`gfx1033` / Valve Steam Deck OLED) **EXL3 inference & local AI agent engine** written in pure C11 and hand-tuned Wave32 assembly (`llvm-mc -mcpu=gfx1033`), submitted directly to `/dev/dri/renderD*` via `libdrm_amdgpu` PM4 packets — **zero Vulkan, zero SPIR-V, zero Mesa/RADV, and zero ROCm**.

- **Reference Model:** [grant-ai/Inkling-2-Mini-EXL3](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) (`10.08 GB` / `9.39 GiB` static; 26.4B total / 5.4B effective active across 24 physical layers / **48 virtual looped visits** + NVFP4 `DFlash2` r4 drafter + 23-layer NVFP4 ViT).
- **Memory Fit:** `10.72 GiB <= 12 GiB` unified GTT resident at `65,536` context (`dflash2=1, vision=1`), `0` register spills, `0` leaked BOs.

---

## Verified Steam Deck OLED Performance (`gfx1033`, 8 CUs, 100%-GTT Single-IB)

| Workload / Mode | Measured Throughput | Notes |
| :--- | :--- | :--- |
| **LPDDR5 `slc` Bandwidth (`pm4_bench bw`)** | **`79.78 GB/s`** | Non-temporal streaming read ceiling |
| **Plain `M=1` Lossless Decode (3-pass)** | **`15.63–16.55 tok/s`** | Exact FP8 + exact EXL3 + 201K/32K unembed |
| **Plain `M=1` Fast / Turbo (`IK2LH01`)** | **`21.87 tok/s`** (`--fast`) / **`25.62 tok/s`** (`--turbo`) | `--turbo` reaches **`72.02 GB/s` (`90.0%` BW)** pure `M=1` |
| **DFlash2 r4 Draft & 32K Long-Context Spec** | **`5.05 ms` draft** / **`33.46 tok/s` @ 32K** | `85%` accept; sparse GPUVM KV `66 MiB` live of `528 MiB` VA |
| **Live 5-Turn Agent Sweep (`--agent-jsonl`, 4K)** | **`19.66`** (`lossless`) / **`22.42`** (`--fast`) / **`35.00 tok/s`** (`--turbo`, `48.2` pk) | `--fast`: **`0.0000` Q-Delta**, **`144.8 ms`** Turn-2+ TTFT (`99.8%` `live-exact`) |
| **Live `--serve` OpenAI Tool Call (`set_gpu_tdp`)** | **`22.31`** (`lossless`) / **`31.81 tok/s`** (`--fast`) | `100%` valid JSON, `75.4%` spec accept, `0` BO leaks |
| **Bilingual `zh-TW` JSON (`IK2LH01` + 49K `IK2DV01`)** | **`18.21 tok/s`** (`+34.8%` vs `13.51` lossless) | `14,420` pinned CJK draft tokens, `0` numeric hallucination |
| **996-Tok 3-Pass Prefill (`--prefill-dp4a 1`)** | **`159.6 tok/s`** (`6,239.4 ms`) | Direct-INT8 `v_dot4_i32_i8` (`1.94–2.05 TOPS`, `+26.8%` vs `pk16max`) |
| **On-Demand 23-Layer NVFP4 ViT (`--test-vision`)** | **`64.8 ms`** (`80²`) / **`112.4 ms`** (`160²`) / **`304.5 ms`** (`320²`) | `170 MiB` on-demand slab, `5` TDR-safe sub-IBs (`640²` = `3.37 s`) |

---

## Architecture Highlights

- **Direct PM4 & UMA Memory Tiering (`src/amdgpu_pm4.c`):** Refcounted shared-ELF `.text` BOs (`16` BOs), Retained-IB / Retained-Tree-IB / Retained-DFlash2-IB slot-patched replay, `HOT_VRAM`/`WARM_VRAM` UMA tiering (preserving Gamescope headroom), sparse `SlabTokens=1024` GPUVM KV (`AMDGPU_VA_OP_MAP`), `--gpu-priority low`, and TDR-safe `--layers-per-submit` async slicing.
- **19 `gfx1033` Assembly Modules (`149/149` CLI Kernels Audited):** Pure-VALU DPP16 `row_xmask` reductions/WHT128, `v_perm_b32` 0-LDS NVFP4/D2 unpack, `64×128×64` direct-INT8 `dp4a` prefill GEMMs, `3.125-bpe` aged KV kernels, GPU sparse CSR penalties, zero-LUT `mul1` EXL3 + Qwen4 QSA ISA scaffolding, and 23-layer NVFP4 ViT kernels — verified by `verify_kernels.py` and cycle-accurate `sim_wave32_gfx1033.py`.
- **Wave-4 AgentCore Server & Co-Drafter (`src/agent_server.c`, `src/agent_grammar.c`):** Persistent OpenAI HTTP/1.1 + SSE server (`--serve`, multipart `image_url`, disconnect cancel, `/shutdown` auth) & `--agent-jsonl` pipe, `PIN_SLOTS=2` 8-slot in-VRAM LCP Turn Ring, pushdown JSON-Schema & native Inkling-2/OpenAI tool automaton (`0 ms` forced structural co-drafting + Pillar 2A dynamic shortlist), `IK2PFX03` delta disk prefix cache, `IK2SAM01` Suffix Automaton, and stdlib Python LSM sawtooth compaction proxy (`tools/exl3deck_serve.py`).

---

## Setup & Quick Start

### 1. SteamOS Toolchain & Optional 12 GiB GTT Limit
```bash
# Arch Distrobox toolchain (no rootfs unlock needed to build)
distrobox create --name dev-gfx1033 --image archlinux:latest --additional-flags '--device=/dev/dri'
distrobox enter dev-gfx1033 -- sudo pacman -Syu --needed make llvm lld gcc libdrm pkgconf python-numpy

# Optional: raise stock 8 GiB SteamOS GTT cap to 12 GiB for full 32K–64K residency (review SECURITY.md first)
./setup_steamos_gtt_12gb.sh verify
sudo ./setup_steamos_gtt_12gb.sh apply 12 && sudo reboot
```

### 2. Build, Verify & Download Model (`make -j1` on 16 GiB Steam Deck)
```bash
cd src && make -j1 all verify-kernels test-cpu
hf download grant-ai/Inkling-2-Mini-EXL3 --local-dir ~/models/Inkling-2-Mini-EXL3
```

### 3. Persistent OpenAI Server (`--serve`) & Python Compaction Proxy
```bash
# Resident C11 OpenAI HTTP/SSE daemon (127.0.0.1:8080/v1)
./src/inkling2_cli --model-dir ~/models/Inkling-2-Mini-EXL3 --kernel-dir ./src \
  --serve 127.0.0.1:8080 --fast --fast-dense-nvfp4 1 --rep-penalty 1.05 \
  --layers-per-submit 8 --gpu-priority low

# Optional Python proxy (SSE prefill heartbeats + LSM sawtooth compaction + utility isolation)
python3 tools/exl3deck_serve.py --cli ./src/inkling2_cli \
  --model-dir ~/models/Inkling-2-Mini-EXL3 --persistent-daemon \
  --layers-per-submit 8 --gpu-priority low --host 127.0.0.1 --port 8080
```

### 4. One-Shot CLI Examples
```bash
# 64K memory plan check (no GPU required)
./src/inkling2_cli --dry-run --max-ctx 65536 --dflash2 1 --vision 1

# High-speed 3-pass (--fast) or 2-pass decode / 3-pass prefill (--turbo)
./src/inkling2_cli --model-dir ~/models/Inkling-2-Mini-EXL3 --kernel-dir ./src \
  --fast --fast-dense-nvfp4 1 --rep-penalty 1.05 \
  --prompt "Explain Walsh-Hadamard quantization in 3 sentences." --max-tokens 128
```

---

## CLI Reference (`inkling2_cli`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model-dir <path>` / `--kernel-dir <path>` | `.` | Checkpoint and compiled `.elf`/`.bin` directory |
| `--prompt <str>` / `--prompt-file <path>` | `"Hello"` | Prompt text or input file |
| `--max-ctx <N>` / `--ctx-len <N>` | `2048` / `0` | KV cache max context (and post-preset override) |
| `--max-tokens <N>` / `--max-layers <N>` | `8` / `48` | Generation limit and virtual-layer cap |
| `--temp <f>` / `--rep-penalty <f>` | `0.0` / `1.0` | Temperature (`0`=greedy) and 256-tok repetition penalty (`--freq-penalty`, `--pres-penalty` also supported) |
| `--shortlist <0\|1>` / `--dflash2 <0\|1>` | `0` / `0` | 32K LM-head shortlist and bundled DFlash2 r4 drafter |
| `--vision <0\|1>` / `--test-vision <ppm>` | `0` / — | Dry-run ViT memory budget / live 23-layer NVFP4 ViT smoke test |
| `--spec-decode <0\|1>` / `--spec-m <N>` | `0` / `8` | Enable speculative decoding and verify batch size `M` |
| `--spec-tree <0\|1>` / `--spec-adaptive <0\|1>` | `0` / `0` | `tree64` verification and confidence-guided adaptive `M` |
| `--spec-chain <0\|1>` / `--ngram-m <2..64>` | `0` / `32` | 2-step chained DFlash2 and SAM co-drafter length (`--ngram-seed <path>`) |
| `--d2-draft <0\|1>` / `--spec-eps <f>` | `0` / `0.0` | D2 2.5-bpw draft head and relaxed spec threshold (`0`=exact) |
| `--serve <[host:]port>` / `--agent-jsonl` | off | Persistent OpenAI HTTP/SSE server or stdin/stdout JSONL daemon |
| `--chat-format <auto\|inkling2\|chatml\|raw>` | `auto` | Chat/tool template (`auto` uses native Inkling-2 framing) |
| `--json-object` / `--json-schema <json\|@f>` | off / — | Pushdown RFC-8259 JSON / JSON-Schema constraint + forced co-drafting |
| `--tools <json\|@f>` / `--tool-choice <pol>` | — / `auto` | Dependent OpenAI tool-calling grammar (`auto\|required\|none\|<fn>`) |
| `--stop <str>` / `--raw-output` | — / off | Streaming UTF-8 stop sequence (up to 8) / suppress CLI banners |
| `--prefix-cache <dir>` / `--memo-cache <0\|1>` | — / `0` | `IK2PFX03` incremental delta KV cache & `IK2MEMO1` greedy ledger |
| `--gpu-priority <prio>` / `--layers-per-submit <N>` | `low` / `0` | AMDGPU context priority and async prefill sub-IB slicing (`8` recommended) |
| `--fast` | off | 3-pass speed preset (`--fast-moe-lut 1 --spec-decode 1 --spec-adaptive 1`) |
| `--turbo` | off | 2-pass decode / 3-pass prefill preset (`--fast-moe-lut 2 --fast-dense-nvfp4 1 --expert-top-p 0.88 --rep-penalty 1.08`) |
| `--fast-moe-lut <0\|1\|2>` / `--fast-dense-nvfp4 <0\|1>` | `0` / `0` | In-place `+0 B` LUT3/LUT2 MoE & Block-16 NVFP4 dense/Wr/unembed repack (`--nvfp4-calib <path>`) |
| `--prefill-dp4a <0\|1>` | `0` | Direct-INT8 `v_dot4_i32_i8` dense & MoE `64×128×64` prefill GEMMs |
| `--prefill-passes <1..3>` / `--loop-passes <1..3>` | `3` / `3` | Looped core passes in prefill (keep `3`) and decode |
| `--expert-top-p <f>` / `--turbo-topk <2..8>` | `0.0` / `8` | Router nucleus pruning and active expert count override |
| `--hybrid-resident <0\|1>` / `--ecache-mb <N>` | `1` / `0` | Full GTT residency vs bounded GTT expert cache (`--userptr`, `--allow-swap`) |
| `--bench-2k`, `--bench-32k`, `--bench-spec-32k`, `--bench-prefill` | off | Built-in silicon throughput benchmarks (`--profile-pm4`, `--test-spec-kernels`, `--dry-run`) |

---

## Verification & Documentation

> **Steam Deck 16 GiB Rule:** Always build with `make -j1` and run live GPU workloads **strictly sequentially** (one `inkling2_cli` process at a time; never write logs/caches to `/tmp`).

```bash
make -C src -j1 all verify-kernels test-cpu
python3 src/sim_wave32_gfx1033.py && python3 src/test_wave5_sim.py
python3 tools/test_compaction_and_serve.py && python3 eval/agent_eval_suite.py --selftest
./tools/run_serial_deck_tests.sh
```

- **[AGENTS.md](AGENTS.md)** — Hardware invariants, Zero-OOM rules, and mandatory verification runbook.
- **[docs/PLAN_INKLING2_3PASS_KILOFOLD.md](docs/PLAN_INKLING2_3PASS_KILOFOLD.md)** — Active consolidated spec & 6-stage `1,000×` optimization roadmap (`U01`–`U28`).
- **[docs/KERNELS.md](docs/KERNELS.md)** — Reference for all 19 `gfx1033` assembly modules (`149/149` CLI kernels).
- **[CHANGELOG.md](CHANGELOG.md)** — Release history and verified Steam Deck OLED benchmarks.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** & **[SECURITY.md](SECURITY.md)** — Contribution rules and security policy.

Licensed under the [Apache License, Version 2.0](LICENSE) (see [NOTICE](NOTICE)). Model weights remain subject to their upstream licenses.
