# Technical Specification: Bare-Metal `gfx1033` Assembly Inference Engine (`exl3deck` / Inkling 2 Mini)

> **Historical Design Spec Note:** This document is the original Phase 0–4 architectural specification written for `exl3deck`'s initial reference model (`inkling2_loop` / Inkling 2 Mini EXL3). Some details have evolved in the current implementation:
> - **Submission path:** Uses static/retained `libdrm_amdgpu` PM4 command buffers (the optional `/dev/kfd` AQL path and persistent 8-CU megakernel described below are not implemented).
> - **Register & prefill scaling:** Decode/aux kernels stay ≤ 64 VGPRs/wave, while compute-roof GEMM/Flash-Attention kernels allow up to **128 VGPRs/wave** (`src/verify_kernels.py`) and prefill scales up to **`M=512`** (`src/inkling2_pk16_max.s`).
> - **Vision encoder:** The NVFP4 vision tower is currently accounted for in `--dry-run` memory planning only; end-to-end multimodal image input is planned.
> - See [README.md](README.md) and [docs/KERNELS.md](docs/KERNELS.md) for current capabilities and the universal EXL3 roadmap.

**Target Device:** Steam Deck OLED (AMD Van Gogh APU, RDNA 2 / `gfx1033`)  
**Memory Envelope:** 12 GB usable unified LPDDR5 (out of 16 GB system total)  
**Target Checkpoint:** [grant-ai/Inkling-2-Mini-EXL3](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3) (based on [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini))  
**Execution Stack:** Raw RDNA 2 ISA (`llvm-mc -mcpu=gfx1033`) submitted directly via `libdrm_amdgpu` PM4 packets (or `/dev/kfd` AQL queues), bypassing Vulkan, SPIR-V, and Mesa/RADV.

---

## 1. Objectives & Design Constraints

1. **Full-Stack Residency Under 12 GB Unified RAM:** Keep the language model, vision encoder, speculative drafter, KV cache, and compute scratch buffers resident within a 12 GB unified memory budget on SteamOS without swap thrashing.
2. **Zero-Abstraction GPU Execution:** Eliminate Vulkan/SPIR-V/RADV shader compilation, descriptor overhead, and host launch latency by emitting hand-scheduled `gfx1033` ISA directly to the mainline `amdgpu` kernel driver.
3. **Cache-Aware Looped-MoE Bandwidth Efficiency:** Protect Van Gogh's small (~1 MB) L2 cache from streaming expert weight eviction via explicit `slc` (non-temporal) load hints, and amortize Inkling 2 Mini's 3× looped weight reads using batched speculative verification via the bundled DFlash2 drafter.
4. **Bit-Exact Verification:** Match the reference dequantization and forward pass within defined FP16/FP32 numerical tolerances before enabling persistent megakernel scheduling.

---

## 2. Target Hardware Envelope (Steam Deck OLED / `gfx1033`)

| Parameter | Specification | Engineering Implication |
| :--- | :--- | :--- |
| GPU Architecture | AMD RDNA 2 (Van Gogh, `gfx1033`) | Wave32 native; no RDNA 3 `v_wmma` instructions |
| Compute Units | 8 CUs (512 SPs) @ up to 1.6 GHz | ~1.6 TFLOPS FP32 / ~3.2 TFLOPS FP16 peak |
| Native Math / Shuffle | `v_dot2_f32_f16`, `v_pk_fma_f16`, `ds_swizzle_b32`, `v_permlane16_b32` | Strong FP16 dot-product + zero-LDS-conflict 16-point WHT |
| Memory Subsystem | 16 GB LPDDR5-6400 unified (12 GB inference budget) | ~102 GB/s peak, ~75–85 GB/s sustained practical bandwidth |
| FP16 Ridge Point | ~38–42 FLOPs/byte (at ~80 GB/s) | `M=1` decode at 2.67 bpw has >30 FLOPs/byte spare VALU headroom for on-the-fly trellis decode |
| L2 Cache | ~1 MB shared | Streaming experts will thrash L2 unless tagged `slc` |
| OS / Kernel Driver | SteamOS (mainline `amdgpu` DRM driver) | Direct PM4 submission via `libdrm_amdgpu` works without a custom kernel driver |

---

## 3. Model Architecture & Checkpoint Breakdown

### 3.1 Base Architecture (`inkling2_loop`)
- **Total / Active Parameters:** 26.4B total; 3.4B active per pass; **5.4B effective active** across the 3 looped passes.
- **Layer Topology:** 24 physical layers—entry layers `0–5` (1 pass), looped core layers `6–17` (3 passes with shared weights and cross-pass residual/rank-64 message gates), exit layers `18–23` (1 pass) = **48 layer evaluations per token**.
- **MoE Routing:** 128 routed SwiGLU experts per layer, top-8 active per token (normalized and scaled by 8); hidden dimension `2304`, expert intermediate dimension `1152`.
- **Hybrid Attention & Short-Convs:** Each 6-layer block contains 5 sliding-window attention layers (1,024-token window) and 1 full-attention layer (up to 1M context). 24 query heads, 8 KV heads, learned relative position logits, learned attention sink, output gate, and 4-tap dynamic key/value convolutions on full-attention layers. Each of the 3 loop passes maintains its own KV and convolution state.

### 3.2 Target Checkpoint ([grant-ai/Inkling-2-Mini-EXL3](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3))
Quality reference: **0.0520** 6-domain Mean KLD, **93.42% Top-1 / 99.52% Top-5** vs. official checkpoint.

| Component | Format / Details | Footprint |
| :--- | :--- | :--- |
| Routed Experts (24 layers) | 2.67 bpw effective (`mcg` single-codebook EXL3: 5,888 `K=3` incl. all 12 non-looped `down_proj` + looped L07–17; 3,328 `K=2`; 24/24 shared `suh` scales) | 8.14 GB |
| Dense, Unembed & Embeddings | 145 `128×128` Block-FP8 dense/unembed linears + EXL3-K4 `mcg` embeddings | 1.42 GB |
| Vision Encoder | 140 NVFP4-4/6 ViT image tower linears | 0.18 GB |
| Speculative Drafter | Bundled QAT DFlash2 r4 (NVFP4-4/6) + 32K vocabulary shortlist | 0.30 GB |
| Tokenizer & Config | Metadata / tokenizer files | 0.04 GB |
| **Total Static Weights** | **All-in multimodal + drafter checkpoint** | **10.08 GB (9.39 GiB)** |

---

## 4. 12 GB Unified Memory Budget

Because Steam Deck OLED shares one physical LPDDR5 pool across CPU, SteamOS, and GPU, every buffer counts against the 12 GiB ceiling.

| Allocation | Target Budget | Notes |
| :--- | :--- | :--- |
| Static Weights (all-in) | 9.39 GiB | Mapped read-only in GPU-accessible unified BOs |
| KV Cache (FP8 / Q8_0) | 1.20–1.60 GiB | 5:1 sliding-window (1,024 cap) vs. full-attention ratio keeps KV compact across 48 virtual passes; supports 32K–64K context |
| Short-Conv + Loop State | ~0.10 GiB | Per-pass 4-tap conv ring buffers + cross-pass residual stacks |
| Activation & GEMM Scratch | ~0.35 GiB | Double-buffered `M=8..32` prefill/verify tiles + router buffers + DFlash2 draft buffers |
| **Total Resident Peak** | **~11.04–11.44 GiB** | **Leaves ~0.56–0.96 GiB safety margin under 12 GiB** |

*Policy:* Allocate all runtime buffers upfront as static pinned BOs at engine startup (zero per-token allocations or page faults).

---

## 5. Host-to-GPU Submission Layer (Zero Vulkan / Zero Mesa)

### 5.1 Assembly & Binary Pipeline
- Author compute kernels in `.s` assembly targeting `gfx1033` (Wave32 mode, `amdhsa` ABI).
- Assemble offline or at startup with `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1033 -filetype=obj` + `ld.lld` to emit raw `.text` ISA bytes and kernel descriptors (VGPR count, SGPR count, LDS byte size, scratch size).
- Upload kernel binaries into an executable `AMDGPU_GEM_DOMAIN_GTT` / `VRAM` buffer object.

### 5.2 Command Submission Paths
- **Primary Path (`libdrm_amdgpu` PM4):** Build static PM4 Type-3 compute packets (`PKT3_SET_SH_REG` for `COMPUTE_PGM_LO/HI`, `COMPUTE_PGM_RSRC1/2`, `COMPUTE_USER_DATA_0..N`, `COMPUTE_NUM_THREAD_X/Y/Z`, followed by `PKT3_DISPATCH_DIRECT` and `PKT3_ACQUIRE_MEM` barriers) and submit via `DRM_IOCTL_AMDGPU_CS`. Works out of the box on stock SteamOS kernels.
- **Optional Low-Latency Path (`/dev/kfd` AQL):** If KFD is exposed for `gfx1033`, allocate a user-mode AQL ring buffer and submit 64-byte AQL dispatch packets via userspace MMIO doorbell writes for sub-microsecond launch latency.
- **Persistent 8-CU Megakernel (Phase 3+):** To eliminate Inkling 2 Mini's ~3,500–5,000 per-token kernel launches (48 virtual layers × attention, short-conv, cross-pass gates, router, top-8 experts), dispatch a single persistent grid across all 8 CUs coordinated via a lightweight global work-queue and inter-CU barrier flags until token logits are produced.

---

## 6. Core `gfx1033` ISA Kernel Specifications

### 6.1 Kernel Family 1: EXL3 `mcg` Trellis GEMV / Small-Batch GEMM (`K=2`, `K=3`, `K=4`)
Because `grant-ai/Inkling-2-Mini-EXL3` uses a **single codebook (`mcg`)** and **shared `suh` rotation scales across all 24 layers**, only `K=2` and `K=3` expert kernels (plus `K=4` embedding lookup) are required.

- **Cache Policy (`slc`):** All streaming expert weight fetches MUST use `global_load_dwordx4 ... slc` (non-temporal, bypass L2). Activations, routing tables, KV cache, and `suh` scales use standard cached loads to stay pinned in the ~1 MB L2.
- **Scalar Pipe Offloading (`SALU`/`SMEM`):** Keep expert base pointers, tile strides, `suh` rotation scale pointers, and `mcg` multiplier constants in SGPRs fetched via `s_load_dwordx4` to avoid VALU contention.
- **Trellis Decode (`mcg`):** Execute the 32-bit multiply-congruential step (`v_mul_lo_u32`) and bit-extraction (`v_bfe_u32` / shifts) inside the `s_waitcnt vmcnt(N)` latency shadow of the next double-buffered `global_load_dwordx4`.
- **In-Register 16-Point Walsh-Hadamard Transform:** Implement the 4-stage WHT butterfly across Wave32 half-waves (lanes `0–15` and `16–31`) using `ds_swizzle_b32` (XOR masks 1, 2, 4, 8) and `v_permlane16_b32`—zero LDS traffic, zero bank conflicts.
- **Accumulation:** Pack decoded weights into `f16vec2` and accumulate into FP32 via `v_dot2_f32_f16` (or `v_pk_fma_f16` where precision permits).
- **Occupancy Target:** Cap kernel register usage at **≤ 64 VGPRs/wave** (hard ceiling 96 VGPRs) to sustain 4–8+ active waves per SIMD for LPDDR5 latency hiding.
- **Small-Batch GEMM (`M=4..8` Verify / `M=16..32` Prefill):** Dequantize each 16×16 EXL3 weight tile once into LDS (32 KB/CU available) and reuse it across all `M` tokens in the tile, amortizing `mcg` decode cost by `M×`.

### 6.2 Kernel Family 2: `128×128` Block-FP8 Dense & Unembed Linears
- Covers all 145 dense attention projections (`Q/K/V/O`, gates) and the final LM head (`unembed`).
- Unpack FP8 E4M3/E5M2 bytes to FP16 via register bit-ops or small LDS/register LUT, apply the per-`128×128` block scale in SGPRs, and accumulate with `v_dot2_f32_f16`.
- For the LM head (`unembed`), optionally restrict speculative verification to the bundled **32K vocabulary shortlist** when drafting.

### 6.3 Kernel Family 3: NVFP4-4/6 (Vision Encoder & DFlash2 r4 Drafter)
- **DFlash2 r4 Drafter (0.30 GB):** Runs every decode step to generate `r=4..8` candidate tokens in parallel. Its weights are small enough to benefit heavily from L2 residency (do **not** tag `slc` on DFlash2 weights).
- **Vision Encoder (0.18 GB):** Runs on-demand during image prefill; uses the same NVFP4-4/6 unpack-to-FP16 + per-group scale kernel as DFlash2.

### 6.4 Kernel Family 4: Looped-Transformer & Attention Primitives
- **Fused Flash-Attention (`gfx1033`):** Online softmax over FP8/Q8_0 KV cache with fused learned relative-position bias (avoiding materializing a multi-GB dense bias mask), learned attention sink, output gate, and 1,024-token sliding-window masking on 5 of every 6 layers.
- **Fused Short-Conv & Residual:** Fuse the 4-tap dynamic key/value short-convolution with residual add/scale.
- **Cross-Pass Loop Controller:** Fuse the rank-64 cross-pass message gates (passes 2 and 3 attending over the two prior residual blocks) and top-8/128 MoE router + weight normalization into minimal dispatch stages.

---

## 7. Performance Envelope & Roofline Model

| Regime | Dominant Bottleneck | Weight Traffic / Step | Theoretical Ceiling (`gfx1033` @ ~80 GB/s) |
| :--- | :--- | :--- | :--- |
| Plain Decode (`M=1`) | LPDDR5 bandwidth | ~1.8–2.1 GB/token (5.4B eff. active × ~0.334 B + dense/KV) | **~35–42 tok/s** hard ceiling |
| Speculative Decode (`DFlash2 r4`, `M=4..8` verify) | Bandwidth + FP16 VALU | ~1.9–2.2 GB/verify step (amortized over accepted tokens) | **~70–130+ effective tok/s** (acceptance-dependent) |
| Long-Context Prefill (`M=16..32` tiles) | FP16 VALU (no WMMA, ~3.2 TFLOPS) | Amortized via LDS tile reuse | Compute-bound (~250–450 tok/s depending on context length) |

---

## 8. Phased Bring-Up & Verification Plan

1. **Phase 0 — Bare-Metal Dispatch Harness:** Verify `llvm-mc -mcpu=gfx1033` → `libdrm_amdgpu` PM4 (and probe `/dev/kfd` availability on SteamOS) with a minimal vector-add and `global_load_dwordx4 slc` bandwidth microbenchmark confirming ≥ 75 GB/s sustained read on Steam Deck OLED.
2. **Phase 1 — EXL3 `mcg` + WHT Kernel Verification:** Implement `K=2`, `K=3`, and `K=4` `mcg` decode + `ds_swizzle_b32` 16-point WHT kernels. Validate bit-exactness / ULP error against a CPU float64 reference decoder on real tensors extracted from `grant-ai/Inkling-2-Mini-EXL3`.
3. **Phase 2 — Block-FP8, NVFP4 & Looped Primitives:** Implement `128×128` Block-FP8 GEMV/GEMM, NVFP4-4/6 decode, fused relative-bias Flash-Attention, 4-tap short-conv, and rank-64 cross-pass gates. Validate single-layer and full 3-pass looped core outputs against reference logits.
4. **Phase 3 — End-to-End `M=1` Engine & Persistent Dispatch:** Wire the full 24-layer (48-visit) forward pass into a static PM4 ring / persistent 8-CU megakernel. Profile L2 hit rate (`slc` on vs. off), VGPR occupancy, and sustained `M=1` tok/s within the 12 GiB cap.
5. **Phase 4 — DFlash2 Speculative Decoding & Vision:** Enable `M=4..8` LDS-tiled EXL3 verification for the bundled DFlash2 r4 drafter and wire the NVFP4-4/6 vision encoder for multimodal prompts.
