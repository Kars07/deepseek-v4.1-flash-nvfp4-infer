"""Generate publication-ready blog graphs and architecture diagrams from B200 results.

Reads:
  - results/phase1_b200_v1_baseline.json
  - results/phase1_b200_v2_optimized.json
  - results/phase1_evt_flashmla_b200.json
  - results/phase2_vllm_4xb200_fp8.json
  - results/phase3_rl_variants.json

Writes crisp 220-DPI PNGs to results/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Clean editorial blog palette (matching the uploaded blog screenshots)
PALETTE = {
    "bf16": "#e15759",        # crisp coral red (BF16 baseline)
    "hp": "#8cd17d",          # fresh green (NVFP4 high-precision)
    "hp_dark": "#59a14f",     # deep green
    "deq": "#2a9d8f",         # teal (NVFP4 dequantized)
    "mismatch": "#f28e2b",    # amber orange (weight-scale mismatch)
    "tensor": "#4e79a7",      # steel blue (tensorwise)
    "evt": "#1d3557",         # deep navy (SM100 CUTLASS EVT)
    "flash": "#6a4c93",       # rich violet (L2-Tiled FlashMLA)
    "muted": "#6c757d",       # neutral gray
    "grid": "#e9ecef",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#ced4da",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#dee2e6",
            "legend.fontsize": 8.8,
        }
    )


def ema(values: List[float], alpha: float = 0.22) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def load_json(name: str) -> dict:
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def fig01_linear_memory_and_speed(v1: dict, v2: dict, evt: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=220)

    # Panel A: Blog shape (2048, 2048) -> 8192 memory breakdown
    ax = axes[0]
    rows = v2["linear"]["blog_shape"]["rows"]
    labels = ["default\n(NVFP4 bwd)", "high precision\n(BF16 bwd)", "dequantized\n(Dequant bwd)", "bf16_cublas\n(Reference)"]
    fwd = [r["fwd_alloc"] for r in rows]
    bwd = [r["bwd_alloc"] for r in rows]
    e2e = [r["e2e_alloc"] for r in rows]

    x = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x - w, fwd, width=w, label="fwd_alloc (MB)", color=PALETTE["tensor"])
    b2 = ax.bar(x, bwd, width=w, label="bwd_alloc (MB)", color=PALETTE["deq"])
    b3 = ax.bar(x + w, e2e, width=w, label="e2e_alloc (MB)", color=PALETTE["evt"])

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.annotate("-84.7% e2e", xy=(1 + w, 48), xytext=(1 + w, 125),
                arrowprops=dict(arrowstyle="->", color=PALETTE["hp_dark"], lw=1.2),
                ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["hp_dark"])
    ax.annotate("-78.6% e2e", xy=(2 + w, 67.3), xytext=(2 + w, 145),
                arrowprops=dict(arrowstyle="->", color=PALETTE["deq"], lw=1.2),
                ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["deq"])

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Peak Allocated Memory (MB)")
    ax.set_ylim(0, 360)
    ax.set_title("A. NVFP4 Linear Peak Memory — (2048, 2048) → 8192 (B200)")
    ax.legend(loc="upper right")

    # Panel B: StaticNVFP4Linear progression vs cuBLAS BF16 across shapes
    ax = axes[1]
    evt_rows = evt["linear_evt"]
    v1_map = {r["label"]: r for r in v1["linear"]["inference_fastpath"]}
    v2_map = {r["label"]: r for r in v2["linear"]["inference_fastpath"]}

    shape_labels = ["Blog\n2048→8192", "DSV4.1 Up\n2048×5120→2304", "DSV4.1 Up\n4096×5120→2304", "DSV4.1 Down\n2048×2304→5120", "DSV4.1 Down\n4096×2304→5120"]
    bf16_tf = [round((2 * int(r["shape"].split("(")[1].split(",")[0]) * int(r["shape"].split(",")[1].split(")")[0]) * int(r["shape"].split("->")[1]) / (r["bf16_ms"] * 1e-3)) / 1e12, 1) for r in evt_rows]
    v1_tf = [v1_map[r["label"]]["static_nvfp4_tflops"] for r in evt_rows]
    v2_tf = [v2_map[r["label"]]["static_nvfp4_tflops"] for r in evt_rows]
    evt_tf = [r["evt_tflops"] for r in evt_rows]
    speedups = [r["evt_vs_bf16"] for r in evt_rows]

    x2 = np.arange(len(evt_rows))
    w2 = 0.2
    ax.bar(x2 - 1.5 * w2, bf16_tf, width=w2, label="cuBLAS BF16", color=PALETTE["bf16"])
    ax.bar(x2 - 0.5 * w2, v1_tf, width=w2, label="v1 BF16 Quant", color="#adb5bd")
    ax.bar(x2 + 0.5 * w2, v2_tf, width=w2, label="v2 SM100 PTX e2m1x2", color=PALETTE["deq"])
    b_evt = ax.bar(x2 + 1.5 * w2, evt_tf, width=w2, label="v3 CUTLASS SM100 EVT", color=PALETTE["evt"])

    for bar, sp in zip(b_evt, speedups):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 35, f"{sp:.2f}×", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=PALETTE["evt"])

    ax.set_xticks(x2)
    ax.set_xticklabels(shape_labels, fontsize=8.5)
    ax.set_ylabel("Achieved Throughput (TFLOP/s)")
    ax.set_ylim(0, 2450)
    ax.set_title("B. StaticNVFP4Linear Optimization Progression vs cuBLAS BF16")
    ax.legend(loc="upper left", ncol=2)

    fig.suptitle("Fidel-NVFP4 Linear Memory & Blackwell SM100 Optimization Progression (NVIDIA B200)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "01_nvfp4_linear_memory_and_speed.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig02_nvfp4_q_mla_flashmla(v2: dict, evt: dict) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)

    # Panel A: MLA Scores speedup vs BF16 (v2 Post-Op vs CUTLASS SM100 EVT)
    ax = axes[0]
    srows = evt["mla_scores_evt"]
    labels = ["Decode\nbs16, 8k", "Decode\nbs64, 8k", "Decode\nbs64, 32k", "Prefill\n128t, 16k"]
    x = np.arange(len(labels))
    w = 0.26
    sp_v2 = [r["bf16_ms"] / r["v2_postop_ms"] for r in srows]
    sp_evt = [r["evt_vs_bf16"] for r in srows]

    ax.axhline(1.0, color=PALETTE["bf16"], linestyle="--", lw=1.3, label="BF16 Baseline (1.00×)")
    b1 = ax.bar(x - w / 2, sp_v2, width=w, label="v2 Fused Post-Op (6.68 TB/s)", color=PALETTE["deq"])
    b2 = ax.bar(x + w / 2, sp_evt, width=w, label="v3 CUTLASS SM100 EVT", color=PALETTE["evt"])
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}×", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=PALETTE["evt"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Speedup vs BF16 Attention Logits")
    ax.set_ylim(0, 1.95)
    ax.set_title("A. Shrunk NVFP4-Q × NVFP4-K MLA Speedup")
    ax.legend(loc="upper left")

    # Panel B: Full End-to-End MLA Attention (O = softmax(scores) @ c_KV) Speed & Peak VRAM
    ax = axes[1]
    full_cases = evt["mla_full_attention"][1:]  # bs64_8k, bs64_32k, prefill_128t_16k
    flabels = ["Decode\nbs64, 8k", "Decode\nbs64, 32k", "Prefill\n128t, 16k"]
    bf16_vram = [c["modes"][0]["peak_alloc_mb"] for c in full_cases]
    flash_vram = [c["modes"][2]["peak_alloc_mb"] for c in full_cases]
    flash_sp = [c["modes"][2]["speedup_vs_bf16"] for c in full_cases]

    xf = np.arange(len(flabels))
    wf = 0.28
    b_bf = ax.bar(xf - wf / 2 - 0.02, bf16_vram, width=wf, label="BF16 Unfused Peak VRAM", color=PALETTE["bf16"])
    b_fl = ax.bar(xf + wf / 2 + 0.02, flash_vram, width=wf, label="L2-Tiled FlashMLA EVT VRAM", color=PALETTE["flash"])

    for bar, bv in zip(b_bf, bf16_vram):
        ax.text(bar.get_x() + bar.get_width() / 2, bv + 22, f"{bv:.0f} MB",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PALETTE["bf16"])

    for bar, sp, bv, fv in zip(b_fl, flash_sp, bf16_vram, flash_vram):
        ratio = bv / fv
        ax.text(bar.get_x() + bar.get_width() / 2 + 0.06, fv + 28,
                f"{fv:.0f} MB\n({ratio:.1f}× less)\n{sp:.2f}× speed",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["flash"])

    ax.set_xticks(xf)
    ax.set_xticklabels(flabels)
    ax.set_xlim(-0.5, 2.68)
    ax.set_ylabel("Peak Attention VRAM (MB)")
    ax.set_ylim(0, 1580)
    ax.set_title("B. Full End-to-End FlashMLA (KV=420 B/tok)")
    ax.legend(loc="upper left")

    # Panel C: Accuracy — Softmax KL across Q/K quantization ablations (prefill 8192x16384 & decode 32k)
    ax = axes[2]
    # Grab decode_bs64_ctx32k and prefill_128tok_ctx16k from v2 MLA benchmark
    c_dec = next(c for c in v2["mla_q_nvfp4"]["cases"] if c["label"] == "decode_bs64_ctx32k")
    c_pre = next(c for c in v2["mla_q_nvfp4"]["cases"] if c["label"] == "prefill_128tok_ctx16k")
    mode_order = ["nvfp4_kv_only", "nvfp4_qk_naive", "nvfp4_qk_rht_bf16rope", "nvfp4_qk_rht_allfp4"]
    mode_names = ["BF16 Q ×\nNVFP4 K", "Naive NVFP4 Q\n× NVFP4 K", "RHT-128 NVFP4 Q\n+ BF16 RoPE ★", "RHT-128 NVFP4 Q\n+ NVFP4 RoPE"]
    kl_dec = [next(m["softmax_kl_mean"] for m in c_dec["modes"] if m["mode"] == k) for k in mode_order]
    kl_pre = [next(m["softmax_kl_mean"] for m in c_pre["modes"] if m["mode"] == k) for k in mode_order]

    xm = np.arange(len(mode_order))
    wm = 0.34
    ax.bar(xm - wm / 2, kl_dec, width=wm, label="Decode bs64, 32k", color=PALETTE["tensor"])
    b_p = ax.bar(xm + wm / 2, kl_pre, width=wm, label="Prefill 128t, 16k", color=PALETTE["hp_dark"])
    for i, (kd, kp) in enumerate(zip(kl_dec, kl_pre)):
        ax.text(xm[i], max(kd, kp) + 0.0007, f"{kp:.4f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold" if i == 2 else "normal",
                color=PALETTE["hp_dark"] if i == 2 else "#343a40")

    ax.set_xticks(xm)
    ax.set_xticklabels(mode_names, fontsize=8.3)
    ax.set_ylabel("Mean Attention Softmax KL (↓ lower is better)")
    ax.set_ylim(0, 0.0245)
    ax.set_title("C. Shrinking Q Accuracy (RHT Beats BF16-Q!)")
    ax.legend(loc="upper left")

    fig.suptitle("Shrinking Q to NVFP4 on DeepSeek-V4.1-Flash MLA (head_dim=512, rope=64, B200)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "02_nvfp4_q_mla_flashmla.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig03_rl_reward_gradnorm_kl(p3: dict) -> Path:
    variants = p3["variants"]
    steps = np.arange(1, len(variants["bf16_train_bf16_infer"]["rewards"]) + 1)

    fig = plt.figure(figsize=(15.2, 9.4), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], hspace=0.35, wspace=0.28)
    ax_rew = fig.add_subplot(gs[0, :])
    ax_gn = fig.add_subplot(gs[1, 0])
    ax_kl = fig.add_subplot(gs[1, 1])

    series = [
        ("bf16_train_bf16_infer", "bf16_train_bf16_infer", PALETTE["bf16"], 2.0, "-"),
        ("nvfp4_high_precision_aligned", "nvfp4_high_precision (aligned)", PALETTE["hp_dark"], 2.0, "-"),
        ("nvfp4_dequantized_aligned", "nvfp4_dequantized (aligned)", PALETTE["deq"], 2.0, "-"),
        ("nvfp4_high_precision_wscale_mismatch", "nvfp4_high_precision (weight-scale mismatch)", PALETTE["mismatch"], 1.9, "--"),
        ("nvfp4_high_precision_tensorwise", "nvfp4_high_precision (tensorwise act)", PALETTE["tensor"], 1.6, ":"),
    ]

    # Top: Reward vs Rollout Step
    for key, label, color, lw, ls in series:
        y = np.array(variants[key]["rewards"])
        ax_rew.plot(steps, y, color=color, alpha=0.22, lw=1.0)
        ax_rew.plot(steps, ema(y, 0.25), color=color, lw=lw, ls=ls, label=f"{label}  (end={variants[key]['reward_end_5']:.3f})")
    ax_rew.set_xlabel("Rollout Step")
    ax_rew.set_ylabel("Verifiable GRPO Reward")
    ax_rew.set_ylim(0.30, 0.78)
    ax_rew.set_title("A. Reward Tracking: Aligned NVFP4 Variants Track BF16; Weight-Scale Mismatch Degrades Reward")
    ax_rew.legend(loc="upper left", ncol=2)

    # Bottom-Left: Grad Norm vs Train Step (highlighting the 7.63 spike!)
    for key, label, color, lw, ls in series[:4]:
        y = np.array(variants[key]["grad_norms"])
        ax_gn.plot(steps, y, color=color, lw=1.35 if "mismatch" in key else 1.15,
                   alpha=0.95 if "mismatch" in key else 0.78, ls=ls,
                   label=f"{label} (max={variants[key]['grad_norm_max']:.2f})")
    m_gn = np.array(variants["nvfp4_high_precision_wscale_mismatch"]["grad_norms"])
    spike_step = int(np.argmax(m_gn)) + 1
    spike_val = float(m_gn.max())
    ax_gn.annotate(f"Scale-mismatch spike!\nstep {spike_step}: {spike_val:.2f} (+65%)",
                   xy=(spike_step, spike_val), xytext=(max(spike_step - 26, 8), spike_val - 0.8),
                   arrowprops=dict(arrowstyle="->", color=PALETTE["mismatch"], lw=1.4),
                   fontsize=8.5, fontweight="bold", color="#c85a00",
                   bbox=dict(boxstyle="round,pad=0.3", fc="#fff3e6", ec=PALETTE["mismatch"]))
    ax_gn.set_xlabel("Train Step")
    ax_gn.set_ylabel("Gradient Norm")
    ax_gn.set_ylim(2.4, 8.2)
    ax_gn.set_title("B. Grad Norm Spikes: Mismatched vs Aligned NVFP4")
    ax_gn.legend(loc="lower right", fontsize=8.0)

    # Bottom-Right: Rollout-vs-Train KL Mismatch
    for key, label, color, lw, ls in series:
        y = np.array(variants[key]["kl_mismatches"])
        ax_kl.plot(steps, y, color=color, lw=lw, ls=ls,
                   label=f"{label} (mean={variants[key]['kl_mismatch_mean']:.4f})")
    ax_kl.annotate("Aligned per-token + per-row:\nKL = 0.000000 (exact!)",
                   xy=(42, 0.001), xytext=(15, 0.026),
                   arrowprops=dict(arrowstyle="->", color=PALETTE["hp_dark"], lw=1.3),
                   fontsize=8.3, fontweight="bold", color=PALETTE["hp_dark"],
                   bbox=dict(boxstyle="round,pad=0.3", fc="#edf7ed", ec=PALETTE["hp_dark"]))
    ax_kl.set_xlabel("Rollout Step")
    ax_kl.set_ylabel("Rollout-vs-Train KL Divergence")
    ax_kl.set_ylim(-0.004, 0.112)
    ax_kl.set_title("C. Rollout-vs-Train Logprob KL Mismatch")
    ax_kl.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("Per-Token NVFP4 MoE RL Training Stability — DeepSeek-V4.1-Flash MoE Geometry (5120 → 2304, top-6, B200)",
                 fontsize=13.5, fontweight="bold", y=0.98)
    out = FIG_DIR / "03_rl_reward_gradnorm_kl.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig04_rl_train_and_sync_time(p3: dict) -> Path:
    variants = p3["variants"]
    steps = np.arange(1, len(variants["bf16_train_bf16_infer"]["train_ms"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=220)

    # Panel A: Train Time vs Rollout Step (steady-state steps 3-80, excluding step 1-2 CUDA warmup)
    ax = axes[0]
    plot_specs = [
        ("bf16_train_bf16_infer", "bf16_train_bf16_infer", PALETTE["bf16"]),
        ("nvfp4_high_precision_aligned", "nvfp4_high_precision (SM100 PTX)", PALETTE["hp_dark"]),
        ("nvfp4_dequantized_aligned", "nvfp4_dequantized (SM100 PTX)", PALETTE["deq"]),
        ("nvfp4_high_precision_tensorwise", "nvfp4_high_precision (tensorwise unopt)", PALETTE["tensor"]),
    ]
    ss_steps = steps[2:]
    for key, label, color in plot_specs:
        y = np.array(variants[key]["train_ms"])[2:]
        ax.plot(ss_steps, y, color=color, alpha=0.22, lw=0.9)
        ax.plot(ss_steps, ema(y, 0.2), color=color, lw=2.0, label=f"{label}  (med={variants[key]['median_train_ms']:.2f} ms)")
    ax.set_xlabel("Rollout Step (steady-state steps 3–80)")
    ax.set_ylabel("Train Step Time (ms)")
    ax.set_ylim(10, 54)
    ax.set_title("A. Train Time per Step (2.45× Speedup via SM100 PTX Quantizer)")
    ax.legend(loc="upper right")

    # Panel B: Policy Weight Sync (48 experts) + Rollout Step Latency Comparison
    ax = axes[1]
    keys = ["bf16_train_bf16_infer", "nvfp4_high_precision_aligned", "nvfp4_dequantized_aligned", "nvfp4_high_precision_tensorwise"]
    names = ["BF16\nBaseline", "NVFP4 High-Prec\n(Aligned PTX)", "NVFP4 Dequant\n(Aligned PTX)", "NVFP4\nTensorwise"]
    sync_vals = [variants[k]["median_sync_ms"] for k in keys]
    roll_vals = [variants[k]["median_rollout_ms"] for k in keys]
    train_vals = [variants[k]["median_train_ms"] for k in keys]

    x = np.arange(len(keys))
    w = 0.52
    ax.bar(x, sync_vals, width=w, label="Policy Weight Sync (48 experts)", color=PALETTE["mismatch"])
    ax.bar(x, roll_vals, width=w, bottom=sync_vals, label="Rollout Inference (MoE)", color=PALETTE["deq"])
    ax.bar(x, train_vals, width=w, bottom=np.array(sync_vals) + np.array(roll_vals), label="Policy Train (Fwd + Bwd + AdamW)", color=PALETTE["evt"])

    for i, (s, r, t) in enumerate(zip(sync_vals, roll_vals, train_vals)):
        tot = s + r + t
        ax.text(i, tot + 1.2, f"Total: {tot:.1f} ms\n(sync {s:.2f} ms)", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    ax.annotate("27.6× faster\nweight sync!", xy=(1, 0.8), xytext=(1.5, 42),
                arrowprops=dict(arrowstyle="->", color="#c85a00", lw=1.3),
                ha="center", fontsize=8.5, fontweight="bold", color="#c85a00",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff3e6", ec=PALETTE["mismatch"]))

    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Median Step Latency Breakdown (ms)")
    ax.set_ylim(0, 88)
    ax.set_title("B. End-to-End RL Step Latency Breakdown (Sync + Rollout + Train)")
    ax.legend(loc="upper left")

    fig.suptitle("NVFP4 RL Training & Policy Sync Performance on NVIDIA B200", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "04_rl_train_and_sync_time.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig05_4xb200_rollout_telemetry(p2: dict) -> Path:
    steps_data = p2["steps"]
    s_idx = np.array([r["rollout_step"] for r in steps_data])
    r_time = np.array([r["rollout_time_s"] for r in steps_data])
    gen_tps = np.array([r["agg_gen_tok_per_s"] for r in steps_data])
    rewards = np.array([r["reward_mean"] for r in steps_data])
    pass1 = np.array([r["pass_at_1"] for r in steps_data])
    pass8 = np.array([r["pass_at_8"] for r in steps_data])

    fig = plt.figure(figsize=(15.6, 9.2), dpi=220)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.34)
    ax_tp = fig.add_subplot(gs[0, 0])
    ax_rw = fig.add_subplot(gs[0, 1])
    ax_nv = fig.add_subplot(gs[1, :])

    # Top-Left: Rollout Time (s) & Aggregate Decode tok/s
    bars = ax_tp.bar(s_idx, gen_tps, width=0.55, color=PALETTE["evt"], alpha=0.88, label="Aggregate Decode tok/s")
    ax_tp.set_xlabel("GRPO Rollout Step (32 completions / step)")
    ax_tp.set_ylabel("Aggregate Generation Throughput (tok/s)", color=PALETTE["evt"])
    ax_tp.set_xticks(s_idx)
    ax_tp.set_ylim(0, 2380)
    for bar, tps in zip(bars, gen_tps):
        ax_tp.text(bar.get_x() + bar.get_width() / 2, tps + 40, f"{tps:.0f}", ha="center", va="bottom",
                   fontsize=8.2, fontweight="bold", color=PALETTE["evt"])

    ax_t2 = ax_tp.twinx()
    ax_t2.spines["top"].set_visible(False)
    ax_t2.plot(s_idx, r_time, color=PALETTE["bf16"], marker="o", lw=2.2, label="Rollout Time (s)")
    ax_t2.set_ylabel("Rollout Time per Step (s)", color=PALETTE["bf16"])
    ax_t2.set_ylim(0, 15.5)
    ax_t2.grid(False)
    ax_tp.set_title("A. 4× B200 Rollout Time & Decode Throughput")
    lines1, labels1 = ax_tp.get_legend_handles_labels()
    lines2, labels2 = ax_t2.get_legend_handles_labels()
    ax_tp.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    # Top-Right: Verifiable Reward across 8 steps
    ax_rw.plot(s_idx, pass8, color=PALETTE["hp_dark"], marker="s", lw=2.0, ls="--", label="Pass@8 (100.0% all steps)")
    ax_rw.plot(s_idx, rewards, color=PALETTE["deq"], marker="o", lw=2.4, label=f"Mean Verifiable Reward (avg={p2['overall_reward_mean']:.3f})")
    ax_rw.plot(s_idx, pass1, color=PALETTE["tensor"], marker="^", lw=1.7, ls=":", label=f"Pass@1 Exact Match (avg={p2['overall_pass_at_1']*100:.1f}%)")
    ax_rw.fill_between(s_idx, pass1, rewards, color=PALETTE["deq"], alpha=0.10)
    ax_rw.set_xticks(s_idx)
    ax_rw.set_ylim(0.65, 1.06)
    ax_rw.set_xlabel("GRPO Rollout Step")
    ax_rw.set_ylabel("Verifiable Math/Algorithmic Reward")
    ax_rw.set_title("B. Verifiable Reward (Lossless MXFP4→FP8 Engram)")
    ax_rw.legend(loc="lower right")

    # Bottom: 4x B200 NVML Utilization Dashboard
    per_gpu = p2["rollout_nvml"]["per_gpu"]
    gpus = ["gpu_0", "gpu_1", "gpu_2", "gpu_3"]
    gpu_labels = [f"B200 #{i}\n(158.7/179.1 GiB\n1965 MHz)" for i in range(4)]
    sm_avg = [per_gpu[g]["gpu_util_mean_pct"] for g in gpus]
    sm_max = [per_gpu[g]["gpu_util_max_pct"] for g in gpus]
    mem_avg = [per_gpu[g]["mem_ctrl_util_mean_pct"] for g in gpus]
    mem_max = [per_gpu[g]["mem_ctrl_util_max_pct"] for g in gpus]

    xg = np.arange(4)
    wg = 0.18
    b_sma = ax_nv.bar(xg - 1.5 * wg, sm_avg, width=wg, label="SM Util Avg (%)", color=PALETTE["evt"])
    b_smx = ax_nv.bar(xg - 0.5 * wg, sm_max, width=wg, label="SM Util Peak (%)", color="#457b9d")
    b_ma = ax_nv.bar(xg + 0.5 * wg, mem_avg, width=wg, label="MemCtrl Avg (%)", color=PALETTE["deq"])
    b_mx = ax_nv.bar(xg + 1.5 * wg, mem_max, width=wg, label="MemCtrl Peak (%)", color=PALETTE["hp"])

    for bar in b_sma:
        ax_nv.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 4.0, f"{bar.get_height():.1f}%",
                   ha="center", va="top", fontsize=8.3, fontweight="bold", color="white")
    for bar in b_ma:
        ax_nv.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.6, f"{bar.get_height():.1f}%",
                   ha="center", va="bottom", fontsize=8.2, color="#1b6b62", fontweight="bold")

    ax_p = ax_nv.twinx()
    ax_p.spines["top"].set_visible(False)
    ax_p.grid(False)
    pwr_vals = [per_gpu[g]["power_mean_w"] for g in gpus]
    pwr_max = [per_gpu[g]["power_max_w"] for g in gpus]
    ax_p.plot(xg, pwr_vals, color=PALETTE["mismatch"], marker="D", lw=2.1, label="Power Avg (W)")
    ax_p.plot(xg, pwr_max, color=PALETTE["bf16"], marker="v", lw=1.7, ls="--", label="Power Peak (W)")
    ax_p.set_ylabel("Board Power (W)", color=PALETTE["bf16"])
    ax_p.set_ylim(0, 860)

    ax_nv.set_xticks(xg)
    ax_nv.set_xticklabels(gpu_labels)
    ax_nv.set_ylabel("GPU Hardware Utilization (%)")
    ax_nv.set_ylim(0, 126)
    ax_nv.set_title("C. 4× B200 NVML Telemetry During Rollouts (TP=4/EP=4 MNNVL, 75.6 GiB/GPU = 3.25M KV Tokens Free)")
    l1, lb1 = ax_nv.get_legend_handles_labels()
    l2, lb2 = ax_p.get_legend_handles_labels()
    ax_nv.legend(l1 + l2, lb1 + lb2, loc="upper right", ncol=3, fontsize=8.2)

    fig.suptitle("4× NVIDIA B200 Production Rollout — nvidia/DeepSeek-V4.1-Flash-NVFP4 (552B MoE + 196B Engram, vLLM v0.31.0 + FlashInfer)",
                 fontsize=13.2, fontweight="bold", y=0.98)
    out = FIG_DIR / "05_4xb200_deepseek_v41_rollout_telemetry.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig06_architecture_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(16.0, 8.8), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f8f9fa", ec="#1d3557", title_color="#1d3557", lw=1.6):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.1",
                                      facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 1.7, title, ha="center", va="top", fontsize=10.1,
                fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h - 4.3, body, ha="center", va="top", fontsize=8.5,
                color="#212529", linespacing=1.36, zorder=3)

    def arrow(x1, y1, x2, y2, label="", color="#343a40", style="-|>", lx=None, ly=None):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle=f"{style},head_width=0.36,head_length=0.6", color=color, lw=1.7),
            zorder=4,
        )
        if label:
            mx = (x1 + x2) / 2 if lx is None else lx
            my = (y1 + y2) / 2 if ly is None else ly
            ax.text(
                mx, my, label, ha="center", va="center", fontsize=8.0, fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=0.7, alpha=0.96),
                zorder=5,
            )

    # Header
    ax.text(50, 60.2, "Blackwell SM100 NVFP4 Stack for DeepSeek-V4.1-Flash Rollout, Shrunk-Q FlashMLA & Aligned RL",
            ha="center", va="center", fontsize=13.8, fontweight="bold", color="#1d3557")

    # Left column (x=1.5..31.5, w=30) ordered cleanly by RL data flow:
    # 1) Top-Left: Host CPU RAM Engram Offload
    box(1.5, 44.0, 30.0, 12.8,
        "Host CPU RAM (384 GiB) — Engram Offload",
        "• 196B Conditional N-Gram Memory (layers 1 & 14)\n"
        "• Lossless E2M1x2 (MXFP4) → FP8 E4M3FN unpack\n"
        "• Preserves exact block-32 UE8M0 scales\n"
        "• Prefetch 9P loader: 437s → 39–67s (7× faster)",
        fc="#fff8eb", ec="#f28e2b", title_color="#b85d00")

    # 2) Middle-Left: 4x B200 Rollout Engine
    box(1.5, 18.0, 30.0, 19.5,
        "4× B200 vLLM v0.31.0 + FlashInfer Rollout",
        "• Model: nvidia/DeepSeek-V4.1-Flash-NVFP4 (429 GB)\n"
        "• 40 layers × 384 NVFP4 experts (5120 → 2304, top-6)\n"
        "• TRT-LLM Fused MoE: 140 SMs MoE + 8 SMs overlap\n"
        "• TP=4 / EP=4 with MNNVL FlashInfer AllReduce\n"
        "• 75.1 GiB weights + 75.6 GiB KV (3.25M tok) / GPU\n"
        "• Steady-state: 2.52–2.93s/step, 1,967 tok/s, 100% pass@8",
        fc="#eef4fb", ec="#1d3557", title_color="#1d3557")

    # 3) Bottom-Left: Verifiable RL Environment & GRPO Scorer
    box(1.5, 1.8, 30.0, 9.8,
        "Verifiable RL Environment & GRPO Scorer",
        "• Group rollouts (G=8) + exact boxed-answer grader\n"
        "• Mean Reward: 0.884 | Pass@1: 87.9% | Pass@8: 100%",
        fc="#edf7ed", ec="#59a14f", title_color="#2d6a4f")

    # Right column (x=40.5..98.5, w=58.0) — generous 9-unit horizontal channel x=31.5..40.5
    # Top-Right: Fidel-nvfp4 Custom SM100 Kernels + Shrunk-Q FlashMLA
    box(40.5, 34.5, 58.0, 22.3,
        "Fidel-NVFP4 Custom Blackwell SM100 Kernels (Linear + Shrunk-Q FlashMLA)",
        "1) Single-Pass Fused Quantizer (quantize_fast_bf16_row_kernel): 1 HBM read, warp row-amax,\n"
        "   PTX cvt.rn.satfinite.e2m1x2.f32, direct CUTLASS blocked scales → 142 µs → 11.3 µs (12.6×)\n"
        "2) CUTLASS SM100 EVT Epilogue (cutlass_nvfp4_evt.cu): fuses ga[m]·gb[n]·acc + scale·C_rope\n"
        "   → StaticNVFP4Linear: 1.23×–1.60× faster than cuBLAS BF16 (up to 2,124 TFLOP/s)\n"
        "3) Shrunk NVFP4-Q × NVFP4-K MLA + L2-Tiled FlashMLA (head_dim=512, rope=64):\n"
        "   Fused RHT-128+PTX Q → CUTLASS EVT (1.68×) → L2 Online Softmax → P@c_KV → Exact iRHT\n"
        "   → 1.38× faster e2e, 11×–21.6× less VRAM, 2.74× smaller KV (420 B/tok), lower KL than BF16-Q",
        fc="#f3f0fa", ec="#6a4c93", title_color="#4a2c7a")

    # Bottom-Right: Aligned Per-Token / Per-Row RL Policy Training (generous 7.0-unit gap y=27.5..34.5)
    box(40.5, 1.8, 58.0, 25.5,
        "Aligned Per-Token NVFP4 RL Policy Update (Zero Train/Infer Mismatch)",
        "Contract: Identical per-token activation scale (rowwise=True) AND per-row weight scale (rowwise_w=True)\n"
        "          across Rollout & Training → Rollout-vs-Train KL = 0.000000 (vs 0.0686 & +65% grad spike)\n\n"
        "  • Variant 1 — High-Precision Backward (BF16 dX, dW):   -89% fwd / -85% e2e mem vs default | 17.26 ms\n"
        "  • Variant 2 — Dequantized Backward (Dequant→BF16):     -89% fwd / -79% e2e mem | cos=0.999997 vs qtrue\n"
        "  • Policy Weight Sync (48 MoE experts): 21.07 ms → 0.76 ms (27.6× faster via SM100 PTX fast quantizer)\n"
        "  • Reward & Stability: Both aligned variants track BF16 closely (0.695 / 0.685 vs 0.701), zero spikes",
        fc="#edf7f6", ec="#2a9d8f", title_color="#1b6b62")

    # Clean vertical arrows in Left Column (6.5-unit & 6.4-unit vertical gaps)
    arrow(16.5, 43.3, 16.5, 38.2, "UVA Lookup", "#b85d00", style="<|-|>")
    arrow(16.5, 17.3, 16.5, 12.3, "Trajectories + Logprobs", "#2d6a4f")

    # Clean horizontal arrows across the wide x=32..40 center channel (zero crossings!)
    arrow(39.8, 36.2, 32.2, 36.2, "SM100\nKernels", "#6a4c93")
    arrow(39.8, 22.8, 32.2, 22.8, "Weight Sync\n(0.76 ms)", "#b85d00")
    arrow(32.2, 6.7, 39.8, 6.7, "GRPO\nAdvantages", "#2a9d8f")

    # Clean vertical arrow in Right Column (7.2-unit vertical gap y=27.3..34.5)
    arrow(69.5, 33.8, 69.5, 28.0, "SM100 PTX + EVT", "#4a2c7a")

    out = FIG_DIR / "06_architecture_pipeline_diagram.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    v1 = load_json("phase1_b200_v1_baseline.json")
    v2 = load_json("phase1_b200_v2_optimized.json")
    evt = load_json("phase1_evt_flashmla_b200.json")
    p2 = load_json("phase2_vllm_4xb200_fp8.json")
    p3 = load_json("phase3_rl_variants.json")

    outputs = [
        fig01_linear_memory_and_speed(v1, v2, evt),
        fig02_nvfp4_q_mla_flashmla(v2, evt),
        fig03_rl_reward_gradnorm_kl(p3),
        fig04_rl_train_and_sync_time(p3),
        fig05_4xb200_rollout_telemetry(p2),
        fig06_architecture_diagram(),
    ]
    for p in outputs:
        print(f"Generated: {p}", flush=True)


if __name__ == "__main__":
    main()
