# LayerStream Flagship Recipes & Cross-Repo Optimizations

All recipes below bake in the empirical lessons from `mlx-stq-trainer` (`DeepSeek-V4.1-Flash-1017`), `loopedqwen-next` (`Qwen3.8-Flash-Next`), and `loopedqwen` (`Qwen3.8-27B` & `Qwen4-35B-A3B`).

---

## 1. Flagship Recipes for `64 GB` and `128 GB` Hardware

### A. `DeepSeek-V4.1-Flash-1214` / `1017` (`552B` MoE, `40` Layers, `STQ 2.7 bpw` or `1.75 bpw`) on a `128 GB` Mac or `96–141 GB` GPU
- **Looped-Depth Open-Channel Recipe (`L24..35` Core, `L36..37` Coda, `L38..39` Frozen Readout Guard):**
```bash
uv run layerstream train \
  --model beamster/DeepSeek-V4.1-Flash-1214-Sushi-STQ-2.7bpw \
  --data /path/to/verified_traces.jsonl \
  --output runs/dsv41-1214-loop-128g \
  --objective looped_sft \
  --quant-mode stq_270 \
  --boundary-layer 20 \
  --loop-core-span 24-35 \
  --freeze-readout-layers 2 \
  --lora-rank 16 \
  --lr 2.0e-4 \
  --anchor-dropout 0.35 \
  --prog-margin-w 1.0 \
  --pass-tokens 24576 \
  --cache-dtype bf16 \
  --steps 300 \
  --eval-engine sushi \
  --detach
```
- **Recommended `mlx-stq-trainer` `128 GB` Apple Silicon Fastpath Env:**
  `EXL3_TRAIN_CACHE_GB=24 EXL3_STEM_CACHE_GB=4 EXL3_KEEP_ATTN_SIDE=1 EXL3_QUERY_CHUNK=64 EXL3_FAST_SPEC_BATCH=1 EXL3_METAL_XRAY_FAST=1` (`1.494×` layer ABBA speedup, `-27.75 GB` lower peak GPU memory; add `EXL3_SKIP_VAL=1` when offloading async `val` + `Sushi` generation scorecards to a second `128 GB` Mac over pinned IPv4 10GbE).

### B. `DeepSeek-V4.1-Flash-1017` (`552B` MoE) on a `64 GB` Machine
- Uses **GSQ-RCO (`2.1–2.25 bpw` non-uniform mixed precision)** or **`STQ-1.75bpw`** + boundary `K=32` (`8` suffix layers resident = `~31 GB` active) OR two-tier suffix pinning (`--pin-suffix-layers 6`):
```bash
uv run layerstream train \
  --model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --data /path/to/sft_data.jsonl \
  --output runs/dsv41-sft-64g \
  --target-memory-gb 64 \
  --quant-mode gsq_rco \
  --rco-bpw 2.20 \
  --boundary-layer 32 \
  --cache-dtype fp8 \
  --purge-prefix-shards \
  --steps 150 \
  --detach
```

### C. `Qwen4-35B-A3B` Pure Zero-LoRA Recurrence Bridge (`~24 MB` Adapter)
- Reproduces the Qwen4-35B Phase-A pure recurrence bridge (`--lora-rank 0`, frozen `L36..39` readout):
```bash
uv run layerstream train \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --data /path/to/qwen4_traces.jsonl \
  --output runs/qwen4-zero-lora-bridge \
  --objective looped_sft \
  --boundary-layer 12 \
  --loop-core-span 12-27 \
  --freeze-readout-layers 4 \
  --lora-rank 0 \
  --lr 1.0e-4 \
  --anchor-dropout 0.20 \
  --prog-margin-w 0.5 \
  --steps 120 \
  --detach
```

### D. `Qwen3.8-Flash-Next` (`180B` MoE) Readout-Protected Suffix / Continual Merge
- Uses `--per-doc-ce sqrt` (`SFT-v2.1` document weighting) and freezes `L40..47`:
```bash
uv run layerstream train \
  --model Qwen/Qwen3.8-Flash-Next-FP8 \
  --data /path/to/direct_and_think.jsonl \
  --output runs/qwen38-next-v2 \
  --objective looped_sft \
  --boundary-layer 16 \
  --loop-core-span 16-31 \
  --freeze-readout-layers 8 \
  --per-doc-ce sqrt \
  --cache-dtype fp8 \
  --steps 100 \
  --detach
```

---

## 2. Built-In Speed, Memory & Numerical Safeguards

1. **Detached Per-Chunk Leaf Head + Pre-Backward Reference Eviction (`15–25%` Lower Peak VRAM)**:
   Computes Pass-0 (`d=1`) and Pass-`T-1` reference NLL & `(bfloat16, int32)` Top-K logits inside `no_grad` and immediately frees `h_d1` / `h_prev` before Pass-`T` autograd; skips pure-prompt chunks and frees head scratch before coda/core backward.
2. **`final_states_multi` + `stock_t1_cache` (`2–4×` Faster Multi-Depth Validation)**:
   Caches Stock `T=1` validation NLL once at Step 0 across the entire run and shares the adapted pass chain `p = 1..max(T)-1` across `T=2, 3` while isolating `anchor_only` (`state_gain_t2`).
3. **Fused BF16 Tensor-Core `lora_addmm` + Dual-Projection Concatenation (`4×` Fewer Eval/Decode Kernels)**:
   Pre-folds `B * (alpha / r)` into `BF16` during eval/decode and exports `fused_pairs_bf16.safetensors` alongside standard HF `peft/`, `mlx_adapter/`, and `sushi_adapter/`.
4. **Decoupled Prime-Offset RNG + Independent `sup`/`ret` Token-Budget Scheduler**:
   Eliminates `--seed 0` dropout correlation, prevents retention draws from starving supervised epoch coverage, and caps micro-batch tokens (`--pass-tokens 24576`).
5. **Hardened `FULL_DECODE_ONLY` CUDA-Graph `vLLM` & Offline Grader**:
   Emits valid single-quoted `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'` with `unset PYTORCH_CUDA_ALLOC_CONF` and fail-closed TP rank bind checks (`TP in {1, 2, 4, 8}`).
