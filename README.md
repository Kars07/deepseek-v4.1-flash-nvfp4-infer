# DeepSeek-V4.1-Flash NVFP4 Inference, Shrunk-Q FlashMLA & Aligned RL on Blackwell (4× B200)

End-to-end Blackwell SM100 (`sm_100a`) NVFP4 kernel optimization, shrunk NVFP4-$Q$ Multi-Head Latent Attention (FlashMLA), 4× NVIDIA B200 production rollout benchmarks on `nvidia/DeepSeek-V4.1-Flash-NVFP4` (552B MoE + 196B Engram), and aligned per-token NVFP4 GRPO reinforcement learning experiments.

## Architecture Overview

![Blackwell SM100 NVFP4 End-to-End Architecture Diagram](results/figures/06_architecture_pipeline_diagram.png)

## Headline Results (NVIDIA B200 / 4× B200)

### 1. NVFP4 Linear Peak Memory & SM100 CUTLASS EVT Progression
- **Peak memory on `(2048, 2048) → 8192` (`bfloat16`):**
  - `high precision` backward: **`-89.3%` fwd / `-84.7%` e2e** (`313.76 MB → 48.00 MB`) vs `default`
  - `dequantized` backward: **`-88.6%` fwd / `-78.6%` e2e** (`313.76 MB → 67.29 MB`) vs `default`, with **`0.999997`** gradient cosine vs true quantized forward under heavy-tailed outliers
- **SM100 kernel optimization:** Single-pass fused BF16 quantizer with Blackwell hardware PTX `cvt.rn.satfinite.e2m1x2.f32` (`142 µs → 11.3 µs`, **12.6×** faster) + CUTLASS SM100 EVT epilogue achieves **`1.23×–1.60×` faster than cuBLAS BF16** (up to **2,123.7 TFLOP/s**) across DeepSeek-V4.1-Flash MoE shapes (`5120 → 2304`, `2304 → 5120`).

![NVFP4 Linear Memory and SM100 Speedup](results/figures/01_nvfp4_linear_memory_and_speed.png)

### 2. Shrinking $Q$ to NVFP4 on DeepSeek-V4.1-Flash MLA (`head_dim=512, rope=64`)
- **KV cache footprint:** `1152 B/tok (BF16) → 420 B/tok` (**2.74×** hybrid BF16-RoPE) / `332 B/tok` (**3.47×** all-NVFP4).
- **Accuracy:** Shrinking $Q$ to NVFP4 with shared orthogonal **RHT-128 + BF16 RoPE guard** (`nvfp4_qk_rht_bf16rope`) achieves **lower softmax KL (`0.0090–0.0091`) and higher Top-1 (`89.6–92.1%`)** than keeping $Q$ in BF16 without RHT (`0.0092–0.0107`).
- **Speed & VRAM:** CUTLASS SM100 EVT MLA scores hit **`1.09×–1.68×` vs BF16** (`706.7 TFLOP/s` at 32k decode); L2-Tiled SM100 FlashMLA (`O = softmax(scores) @ c_KV` + exact inverse RHT $H \cdot D$) hits **`1.19×–1.38×` end-to-end** while cutting peak attention VRAM **`5.4×–21.6×`** (`1280 MB → 59.2 MB`).

![Shrinking Q to NVFP4 on DeepSeek-V4.1-Flash MLA](results/figures/02_nvfp4_q_mla_flashmla.png)

![Shrunk NVFP4-Q x NVFP4-K FlashMLA Dataflow](results/figures/08_shrunk_q_flashmla_diagram.png)

### 3. Aligned Per-Token NVFP4 MoE RL (High-Precision vs Dequantized Backward)
- **Zero train/infer mismatch:** Aligning both per-token activation scales (`rowwise=True`) and per-row weight scales (`rowwise_weight=True`) between rollout and training yields exact **`KL = 0.000000`** across mismatched microbatch sizes, keeping both NVFP4 variants (`0.695` / `0.685`) tracking BF16 (`0.701`) with zero grad spikes (`max 4.66 / 4.75` vs `4.62`).
- **Mismatch ablation:** Mismatched weight scaling spikes KL to `0.0686`, causes a **+65% gradient-norm spike (`7.62`)**, and degrades reward to `0.646`.
- **RL latency:** Single-pass SM100 PTX quantization yields **`2.45×` faster training** (`42.33 ms → 17.26 / 17.59 ms`) and **`27.6×` faster policy weight sync** across 48 experts (`21.06 ms → 0.76 ms`).

![Per-Token NVFP4 High-Precision vs Dequantized Backward Recipes](results/figures/07_nvfp4_backward_recipes_diagram.png)

![NVFP4 RL Reward, Grad Norm, and KL Mismatch](results/figures/03_rl_reward_gradnorm_kl.png)

![NVFP4 RL Train Time and Policy Sync Breakdown](results/figures/04_rl_train_and_sync_time.png)

### 4. 4× NVIDIA B200 Production Rollouts & vLLM Max-Optimized Baseline (`nvidia/DeepSeek-V4.1-Flash-NVFP4`)
- Served full 429 GB checkpoint (552B MoE + 196B CPU-offloaded Engram) via **vLLM v0.31.0 + FlashInfer** (`TP=4/EP=4`, MNNVL AllReduce, `140 SMs` TRT-LLM NVFP4 MoE + `8 SMs` overlap) with lossless MXFP4 E2M1x2 → FP8 E4M3FN Engram unpacking and `safetensors_load_strategy="prefetch"` (`437s → 39–67s`).
- **Phase 2 (`FLASHINFER_MLA_SPARSE_DSV41` + `fp8` KV, batch=32 GRPO):** **`2.52–2.93s/step`**, up to **`1,967 gen tok/s`**, **`0.884` mean reward**, **`87.9%` pass@1**, **`100.0%` pass@8**, and **`75.63 GiB/GPU`** (`3.25M` KV tokens).
- **Phase 2B — vLLM Max-Optimized Baseline (`FLASHMLA_SPARSE_DSV41` + `nvfp4_ds_mla` KV + `FULL_AND_PIECEWISE` + `async_scheduling` + `enable_prefix_caching`):**
  - **Saturated sweep:** **`110.8 tok/s/req`** (`3,546.5` decode / `5,565.6` total tok/s, **`97.7%` SM util**) at warmed `batch=32`, scaling to **`13,899.5` decode tok/s (`21,813.0` total tok/s, `54.3 tok/s/req`, `93.6%` SM util, `775W` avg)** at `batch=256`.
  - **1:1 GRPO rollouts:** **`0.9317` mean reward**, **`92.97%` pass@1**, **`100.0%` pass@8**, fastest step **`2.32s`** (zero accuracy loss from SM100 `nvfp4_ds_mla` KV cache).

![4x B200 DeepSeek-V4.1-Flash-NVFP4 Rollout & NVML Telemetry](results/figures/05_4xb200_deepseek_v41_rollout_telemetry.png)

![4x B200 vLLM Max-Optimized Baseline Saturation & NVFP4-KV GRPO Comparison](results/figures/09_vllm_maxopt_saturation.png)

## Repository Layout

```text
.
├── Fidel-nvfp4-kernels/          # Custom Blackwell SM100 NVFP4 kernels (PTX e2m1x2, CUTLASS EVT, L2 FlashMLA)
│   └── src/fidel_nvfp4/
│       ├── attention.py          # Shrunk NVFP4-Q MLA, RHT-128 + BF16 RoPE guard, L2-Tiled FlashMLA
│       ├── runtime.py            # StaticNVFP4Linear (EVT), per-token/per-row aligned linear & backward modes
│       └── csrc/cuda/            # nvfp4_quant_gemm.cu, cutlass_nvfp4_evt.cu, flashmla_nvfp4.cu, ...
├── modal_infra/
│   ├── modal_setup.py            # Modal Cloud 1× / 4× B200 apps, image recipes & persistent model cache
│   └── telemetry.py              # Multi-GPU NVMLMonitor, peak memory harness & roofline utilities
├── benchmarks/
│   ├── bench_nvfp4_linear_memory.py
│   ├── bench_nvfp4_q_mla.py
│   ├── bench_evt_flashmla.py
│   ├── bench_vllm_rollout_4xb200.py
│   ├── bench_vllm_maxopt_4xb200.py
│   └── bench_rl_variants_4xb200.py
├── plotting/
│   └── generate_blog_figures.py  # Reproduces all 6 figures from results/*.json
└── results/
    ├── phase1_b200_v1_baseline.json
    ├── phase1_b200_v2_optimized.json
    ├── phase1_evt_flashmla_b200.json
    ├── phase2_vllm_4xb200_fp8.json
    ├── phase2b_vllm_maxopt_4xb200.json
    ├── phase3_rl_variants.json
    └── figures/                  # Generated 220-DPI blog figures & draw.io-style diagrams (01–09)
```

## Reproducing Figures & Benchmarks

```bash
# Regenerate all 6 figures locally from saved B200 JSON results
python plotting/generate_blog_figures.py

# Run Modal B200 benchmarks (requires Modal CLI authenticated)
modal run modal_infra/modal_setup.py --phase phase1
modal run modal_infra/modal_setup.py --phase evt
modal run modal_infra/modal_setup.py --phase phase2
modal run modal_infra/modal_setup.py --phase phase3
```

## Attribution
`Fidel-nvfp4-kernels/` builds upon [4E-AI/Fidel-nvfp4-kernels](https://github.com/4E-AI/Fidel-nvfp4-kernels) (see [`Fidel-nvfp4-kernels/LICENSE`](Fidel-nvfp4-kernels/LICENSE) and [`Fidel-nvfp4-kernels/NOTICE`](Fidel-nvfp4-kernels/NOTICE)).
