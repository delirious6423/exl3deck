# Makefile — Bare-metal gfx1033 EXL3 assembly inference engine (Steam Deck OLED)
#
# SteamOS / Arch Linux prerequisites:
#   sudo pacman -S llvm lld gcc libdrm pkgconf python-numpy

CC      ?= gcc
CFLAGS  ?= -O2 -Wall -Wextra -std=c11 $(shell pkg-config --cflags libdrm libdrm_amdgpu 2>/dev/null)
LDFLAGS ?= $(shell pkg-config --libs libdrm libdrm_amdgpu 2>/dev/null || echo "-ldrm -ldrm_amdgpu") -lm -pthread

LLVM_MC ?= llvm-mc
LD_LLD  ?= ld.lld
OBJCOPY ?= llvm-objcopy
MCPU    ?= gfx1033

KERNELS := bw_slc_bench.bin exl3_mcg_gemv.bin block_fp8_gemv.bin nvfp4_gemv.bin \
           inkling2_loop_ops.bin flash_attn_swa_gqa.bin inkling2_decode_ops.bin \
           inkling2_spec_ops.bin inkling2_tiled_ops.bin inkling2_roof_ops.bin \
           peak_tflops_bench.bin inkling2_ultra_ops.bin inkling2_pk16_ops.bin \
           inkling2_pk16_max.bin inkling2_aux_ops.bin inkling2_fused_ops.bin \
           inkling2_dp4a_ops.bin exl3_mul1_ops.bin inkling2_vision_ops.bin
ELFS    := $(KERNELS:.bin=.elf)

.PRECIOUS: %.elf
.PHONY: all kernels verify-kernels test-cpu test-gpu clean

all: pm4_bench test_loader test_e2e_runtime test_deck_hw_regressions test_agent_workloads inkling2_cli kernels $(ELFS)

pm4_bench: amdgpu_pm4.c bench_main.c amdgpu_pm4.h
	$(CC) $(CFLAGS) amdgpu_pm4.c bench_main.c -o $@ $(LDFLAGS)

test_loader: safetensors_loader.c test_loader.c safetensors_loader.h
	$(CC) $(CFLAGS) safetensors_loader.c test_loader.c -o $@

test_e2e_runtime: bpe_tokenizer.c bpe_tokenizer.h model_arch.c model_arch.h checkpoint_loader.c checkpoint_loader.h safetensors_loader.c safetensors_loader.h inkling2_engine.c inkling2_engine.h inkling2_forward.c inkling2_forward.h ngram_drafter.c ngram_drafter.h prefix_cache.c prefix_cache.h test_e2e_runtime.c
	$(CC) $(CFLAGS) bpe_tokenizer.c model_arch.c checkpoint_loader.c safetensors_loader.c inkling2_engine.c inkling2_forward.c ngram_drafter.c prefix_cache.c test_e2e_runtime.c -o $@ -lm -pthread

test_deck_hw_regressions: ngram_drafter.c ngram_drafter.h test_deck_hw_regressions.c
	$(CC) $(CFLAGS) ngram_drafter.c test_deck_hw_regressions.c -o $@ -lm

test_agent_workloads: amdgpu_pm4.c amdgpu_pm4.h agent_grammar.c agent_grammar.h agent_server.c agent_server.h bpe_tokenizer.c bpe_tokenizer.h model_arch.c model_arch.h engram_loader.c engram_loader.h inkling2_vision.c inkling2_vision.h inkling2_engine.c inkling2_engine.h safetensors_loader.c safetensors_loader.h ngram_drafter.c ngram_drafter.h prefix_cache.c prefix_cache.h test_agent_workloads.c
	$(CC) $(CFLAGS) amdgpu_pm4.c agent_grammar.c agent_server.c bpe_tokenizer.c model_arch.c engram_loader.c inkling2_vision.c inkling2_engine.c safetensors_loader.c ngram_drafter.c prefix_cache.c test_agent_workloads.c -o $@ $(LDFLAGS)

inkling2_cli: amdgpu_pm4.c amdgpu_pm4.h agent_grammar.c agent_grammar.h agent_server.c agent_server.h bpe_tokenizer.c bpe_tokenizer.h model_arch.c model_arch.h checkpoint_loader.c checkpoint_loader.h engram_loader.c engram_loader.h inkling2_vision.c inkling2_vision.h safetensors_loader.c safetensors_loader.h inkling2_engine.c inkling2_engine.h inkling2_forward.c inkling2_forward.h ngram_drafter.c ngram_drafter.h prefix_cache.c prefix_cache.h inkling2_cli.c
	$(CC) $(CFLAGS) amdgpu_pm4.c agent_grammar.c agent_server.c bpe_tokenizer.c model_arch.c checkpoint_loader.c engram_loader.c inkling2_vision.c safetensors_loader.c inkling2_engine.c inkling2_forward.c ngram_drafter.c prefix_cache.c inkling2_cli.c -o $@ $(LDFLAGS)

kernels: $(KERNELS)

verify-kernels: $(ELFS)
	python3 verify_kernels.py

%.o: %.s
	$(LLVM_MC) -triple=amdgcn-amd-amdhsa -mcpu=$(MCPU) -filetype=obj $< -o $@

%.elf: %.o
	$(LD_LLD) -shared $< -o $@

%.bin: %.elf
	$(OBJCOPY) -O binary --only-section=.text $< $@

test-cpu: test_loader test_e2e_runtime test_deck_hw_regressions test_agent_workloads inkling2_cli
	python3 ref_exl3_mcg.py --test
	python3 ref_exl3_mcg.py --emit test_k2_2304x1152.bin --K 2304 --N 1152 --k-bits 2
	python3 ref_exl3_mcg.py --emit test_k3_2304x1152.bin --K 2304 --N 1152 --k-bits 3
	python3 ref_phase2.py --test
	python3 ref_phase2.py --emit-st test_shard.safetensors
	python3 ref_phase2.py --emit-fp8 test_fp8_2304x3072.bin
	python3 ref_phase2.py --emit-nvfp4 test_nvfp4_2304x1152.bin
	./test_loader test_shard.safetensors
	python3 ref_loop_ops.py
	python3 ref_milestone3.py --test --emit-attn test_attn_swa64.bin --seq 128 --swa 64
	python3 -c 'import json; open("test_tokenizer.json","w").write(json.dumps({"model":{"vocab":{"h":0,"e":1,"l":2,"o":3," ":4,"w":5,"r":6,"d":7,"he":8,"ll":9,"lo":10,"hel":11,"hello":12,"wo":13,"wor":14,"world":15},"merges":["h e","l l","he l","hel l","hell o","w o","wo r","wor l","worl d"]}}))'
	./test_e2e_runtime test_tokenizer.json .
	./test_deck_hw_regressions
	./test_agent_workloads
	./inkling2_cli --dry-run --max-ctx 65536 --dflash2 1 --vision 1
	python3 ../eval/agent_eval_suite.py --selftest

test-gpu: all test-cpu
	./pm4_bench bw bw_slc_bench.bin 256 16
	./pm4_bench gemv exl3_mcg_gemv.bin test_k2_2304x1152.bin
	./pm4_bench gemv exl3_mcg_gemv.bin test_k3_2304x1152.bin
	./pm4_bench fp8 block_fp8_gemv.bin test_fp8_2304x3072.bin
	./pm4_bench nvfp4 nvfp4_gemv.bin test_nvfp4_2304x1152.bin
	./pm4_bench attn flash_attn_swa_gqa.elf test_attn_swa64.bin
	./pm4_bench loopops inkling2_loop_ops.elf flash_attn_swa_gqa.elf
	./pm4_bench decodeops inkling2_decode_ops.elf
	./pm4_bench peak peak_tflops_bench.elf 512
	./inkling2_cli --model-dir . --kernel-dir . --prompt "hello world"

clean:
	rm -rf pm4_bench test_loader test_e2e_runtime test_deck_hw_regressions test_agent_workloads inkling2_cli *.o *.elf *.bin test_*.bin test_shard.safetensors test_tokenizer.json test_pfx_*_tmp __pycache__
