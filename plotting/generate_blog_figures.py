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


# Draw.io-style clean technical diagram palette (matching LMSYS / systems blog aesthetic)
DRAWIO = {
    "gray":   {"fc": "#f5f5f5", "ec": "#666666", "tc": "#222222"},
    "green":  {"fc": "#d5e8d4", "ec": "#82b366", "tc": "#1b3a1a"},
    "yellow": {"fc": "#fff2cc", "ec": "#d6b656", "tc": "#2b2100"},
    "orange": {"fc": "#ffe6cc", "ec": "#d79b00", "tc": "#2b1a00"},
}


def drawio_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    style: str = "gray",
    title_fs: float = 11.5,
    sub_fs: float = 8.6,
) -> None:
    st = DRAWIO[style]
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=1.2",
        facecolor=st["fc"],
        edgecolor=st["ec"],
        linewidth=1.55,
        zorder=3,
    )
    ax.add_patch(rect)
    cx = x + w / 2.0
    if subtitle:
        lines = subtitle.count("\n") + 1
        title_y = y + h * (0.68 if lines == 1 else 0.75)
        sub_y = y + h * (0.31 if lines == 1 else 0.34)
        ax.text(cx, title_y, title, ha="center", va="center", fontsize=title_fs,
                fontweight="medium", color=st["tc"], zorder=4)
        ax.text(cx, sub_y, subtitle, ha="center", va="center", fontsize=sub_fs,
                color=st["tc"], linespacing=1.32, zorder=4)
    else:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center", fontsize=title_fs,
                fontweight="medium", color=st["tc"], zorder=4)


def drawio_wire(
    ax,
    pts: List[tuple[float, float]],
    dashed: bool = False,
    arrow_end: bool = True,
    arrow_start: bool = False,
    lw: float = 1.45,
    color: str = "#111111",
    label: str = "",
    lx: float = 0.0,
    ly: float = 0.0,
    ha: str = "center",
    va: str = "bottom",
    fs: float = 8.4,
) -> None:
    ls = (0, (4.2, 3.2)) if dashed else "-"
    # Draw polyline segments cleanly up to the final arrow segment
    if len(pts) > 2:
        xs = [p[0] for p in pts[:-1]]
        ys = [p[1] for p in pts[:-1]]
        ax.plot(xs, ys, color=color, lw=lw, linestyle=ls, solid_capstyle="butt", zorder=2)
    # Final segment with crisp arrowhead
    p_prev, p_last = pts[-2], pts[-1]
    if arrow_end:
        ax.annotate(
            "",
            xy=p_last,
            xytext=p_prev,
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.34,head_length=0.58",
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=4,
        )
    else:
        ax.plot([p_prev[0], p_last[0]], [p_prev[1], p_last[1]], color=color, lw=lw, linestyle=ls, zorder=2)

    if arrow_start:
        p0, p1 = pts[0], pts[1]
        # Draw short arrowhead at start pointing from p1 -> p0
        ax.annotate(
            "",
            xy=p0,
            xytext=p1,
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.34,head_length=0.58",
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=4,
        )

    if label:
        ax.text(lx, ly, label, ha=ha, va=va, fontsize=fs, color="#111111",
                linespacing=1.18, zorder=5)


def fig06_architecture_diagram() -> Path:
    """End-to-end architecture overview in clean orthogonal draw.io dataflow style."""
    fig, ax = plt.subplots(figsize=(14.8, 7.6), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    ax.text(
        50, 53.8,
        "End-to-End Blackwell SM100 NVFP4 Stack — DeepSeek-V4.1-Flash Rollout, Shrunk-Q FlashMLA & Aligned RL",
        ha="center", va="center", fontsize=12.6, fontweight="bold", color="#1a1a1a",
    )

    # 3x3 orthogonal grid:
    # Cols: Left [3..24] (w=21), Mid [35..63] (w=28), Right [75..97] (w=22)
    # Rows: Top [40..49.5] (h=9.5), Mid [22..31.5] (h=9.5), Bot [3.5..13] (h=9.5)

    # Top Row
    drawio_box(ax, 3, 40.0, 21, 9.5, "CPU Engram Offload",
               "196B N-gram (layers 1, 14)\nMXFP4 → FP8 lossless", style="orange", title_fs=10.8, sub_fs=8.2)
    drawio_box(ax, 35, 40.0, 28, 9.5, "4× B200 Rollout Engine",
               "vLLM v0.31 + FlashInfer (TP4/EP4)\nTRT-LLM NVFP4 MoE · 1,967 tok/s", style="yellow", title_fs=11.0, sub_fs=8.2)
    drawio_box(ax, 75, 40.0, 22, 9.5, "GRPO Verifier",
               "32 rollouts/step (G=8)\nReward 0.884 · 100% pass@8", style="gray", title_fs=10.8, sub_fs=8.2)

    # Middle Row
    drawio_box(ax, 3, 22.0, 21, 9.5, "NVFP4 Weights",
               "row-scaled, 1×16 block\nPTX e2m1x2 (0.76 ms sync)", style="green", title_fs=10.8, sub_fs=8.2)
    drawio_box(ax, 35, 22.0, 28, 9.5, "Shrunk-Q FlashMLA",
               "RHT-128 NVFP4 Q×K + BF16 RoPE\n420 B/tok · 1.38× · 21.6× less VRAM", style="green", title_fs=10.8, sub_fs=8.2)
    drawio_box(ax, 75, 22.0, 22, 9.5, "Aligned NVFP4 Fprop",
               "SM100 CUTLASS EVT (FP32 acc)\nrow-scaled act + weight", style="yellow", title_fs=10.8, sub_fs=8.2)

    # Bottom Row
    drawio_box(ax, 3, 3.5, 21, 9.5, "Optimizer States",
               "FP32 master weight\nBF16 copy (AdamW)", style="orange", title_fs=10.8, sub_fs=8.2)
    drawio_box(ax, 35, 3.5, 28, 9.5, "Backward (HP / Dequant)",
               "BF16 tensor core, FP32 acc\n-85% / -79% peak e2e mem", style="yellow", title_fs=10.8, sub_fs=8.2)
    drawio_box(ax, 75, 3.5, 22, 9.5, "BF16 Gradients",
               "zero grad spikes\nrollout-vs-train KL = 0.0000", style="gray", title_fs=10.8, sub_fs=8.2)

    # Orthogonal wires (zero crossings!)
    # 1. CPU Engram <-> 4x B200 Rollout
    drawio_wire(ax, [(24, 44.8), (35, 44.8)], dashed=True, arrow_end=True, arrow_start=True,
                label="UVA lookup", lx=29.5, ly=45.6)

    # 2. 4x B200 Rollout <-> Shrunk-Q FlashMLA
    drawio_wire(ax, [(49, 40.0), (49, 31.5)], dashed=False, arrow_end=True, arrow_start=True,
                label="KV (420 B/tok)", lx=50.0, ly=35.8, ha="left", va="center")

    # 3. 4x B200 Rollout -> GRPO Verifier
    drawio_wire(ax, [(63, 44.8), (75, 44.8)], dashed=False, arrow_end=True,
                label="trajectories", lx=69.0, ly=45.6)

    # 4. GRPO Verifier -> Aligned NVFP4 Fprop
    drawio_wire(ax, [(86, 40.0), (86, 31.5)], dashed=False, arrow_end=True,
                label="logprobs +\nadvantages", lx=87.0, ly=35.8, ha="left", va="center")

    # 5. Aligned NVFP4 Fprop -> BF16 Gradients
    drawio_wire(ax, [(86, 22.0), (86, 13.0)], dashed=False, arrow_end=True,
                label="GRPO loss", lx=87.0, ly=17.5, ha="left", va="center")

    # 6. BF16 Gradients -> Backward (HP / Dequant)
    drawio_wire(ax, [(75, 8.2), (63, 8.2)], dashed=False, arrow_end=True,
                label="keep BF16", lx=69.0, ly=9.0)

    # 7. Backward -> Optimizer States (Wgrad)
    drawio_wire(ax, [(35, 6.2), (24, 6.2)], dashed=False, arrow_end=True,
                label="Wgrad", lx=29.5, ly=4.2, va="top")

    # 8. Optimizer States -> Backward (keep BF16 / dequant weight)
    drawio_wire(ax, [(24, 10.6), (35, 10.6)], dashed=True, arrow_end=True,
                label="BF16 / dequant", lx=29.5, ly=11.3)

    # 9. Optimizer States -> NVFP4 Weights (quantize)
    drawio_wire(ax, [(13.5, 13.0), (13.5, 22.0)], dashed=False, arrow_end=True,
                label="PTX quantize\n(0.76 ms)", lx=14.4, ly=17.5, ha="left", va="center")

    # 10. NVFP4 Weights -> 4x B200 Rollout (weight sync, dashed elbow)
    drawio_wire(ax, [(24, 28.8), (29.5, 28.8), (29.5, 42.2), (35, 42.2)], dashed=True, arrow_end=True,
                label="to rollout", lx=29.0, ly=35.5, ha="right", va="center")

    # 11. NVFP4 Weights -> Aligned NVFP4 Fprop (shared per-row weight contract, horizontal corridor y=17.5)
    drawio_wire(ax, [(24, 24.5), (29.5, 24.5), (29.5, 17.5), (69.5, 17.5), (69.5, 26.8), (75, 26.8)],
                dashed=True, arrow_end=True,
                label="shared NVFP4 weights (identical per-row scale → KL = 0)", lx=49.5, ly=18.2)

    out = FIG_DIR / "06_architecture_pipeline_diagram.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig07_backward_recipes_diagram() -> Path:
    """Side-by-side draw.io diagrams for High-Precision vs Dequantized NVFP4 RL recipes."""
    fig, axes = plt.subplots(1, 2, figsize=(17.2, 6.5), dpi=220)

    def draw_recipe(ax, mode: str) -> None:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 56)
        ax.axis("off")

        is_hp = mode == "hp"
        title = (
            "A. Per-Token NVFP4 + High-Precision Backward (-84.7% e2e mem)"
            if is_hp
            else "B. Per-Token NVFP4 + Dequantized Backward (-78.6% e2e mem, cos=0.999997)"
        )
        ax.text(50, 54.0, title, ha="center", va="center", fontsize=10.6, fontweight="bold", color="#1a1a1a")

        # Nodes matching reference topology
        drawio_box(ax, 2.5, 28.5, 17, 7.2, "BF16 activation", "", style="gray", title_fs=9.5)
        drawio_box(ax, 2.5, 14.5, 17, 7.2, "BF16 weight", "", style="gray", title_fs=9.5)

        drawio_box(ax, 26.5, 34.5, 20.5, 8.2, "NVFP4 activation", "row-scaled, 1×16 block", style="green", title_fs=9.5, sub_fs=7.6)
        drawio_box(ax, 26.5, 21.8, 20.5, 8.5, "Fprop", "SM100 EVT, FP32 acc\nrow-scaled epilogue", style="yellow", title_fs=9.5, sub_fs=7.5)
        drawio_box(ax, 26.5, 8.5, 20.5, 8.2, "NVFP4 weight", "row-scaled, 1×16 block", style="green", title_fs=9.5, sub_fs=7.6)

        drawio_box(ax, 53.5, 42.5, 21, 8.2, "Wgrad", "BF16 tensor core, FP32 acc", style="yellow", title_fs=9.5, sub_fs=7.6)
        drawio_box(ax, 53.5, 21.8, 21, 8.5, "Optimizer states", "FP32 master weight", style="orange", title_fs=9.5, sub_fs=7.8)
        drawio_box(ax, 53.5, 2.2, 21, 8.2, "Dgrad", "BF16 tensor core, FP32 acc", style="yellow", title_fs=9.5, sub_fs=7.6)

        drawio_box(ax, 79.5, 13.0, 18, 7.2, "BF16 gradient", "", style="gray", title_fs=9.5)

        # Common forward wires
        drawio_wire(ax, [(11.0, 35.7), (11.0, 38.6), (26.5, 38.6)], label="quantize", lx=18.8, ly=39.3, fs=7.8)
        drawio_wire(ax, [(36.75, 34.5), (36.75, 30.3)])
        drawio_wire(ax, [(26.5, 25.5), (11.0, 25.5), (11.0, 28.5)], dashed=True,
                    label="to next layer", lx=18.8, ly=26.1, fs=7.5)
        drawio_wire(ax, [(11.0, 14.5), (11.0, 12.6), (26.5, 12.6)], label="quantize", lx=18.8, ly=10.3, va="top", fs=7.8)
        drawio_wire(ax, [(36.75, 16.7), (36.75, 21.8)])
        drawio_wire(ax, [(47.0, 12.6), (59.5, 12.6)], dashed=True,
                    label="to rollout", lx=53.2, ly=13.3, fs=7.6)

        # Wgrad -> Optimizer states -> BF16 weight
        drawio_wire(ax, [(64.0, 42.5), (64.0, 30.3)])
        drawio_wire(ax, [(64.0, 21.8), (64.0, 18.2), (19.5, 18.2)], dashed=True)

        # BF16 gradient -> Wgrad & Dgrad
        drawio_wire(ax, [(88.5, 20.2), (88.5, 46.6), (74.5, 46.6)], label="keep BF16", lx=81.5, ly=47.3, fs=7.8)
        drawio_wire(ax, [(88.5, 13.0), (88.5, 6.3), (74.5, 6.3)], label="keep BF16", lx=81.5, ly=7.0, fs=7.8)
        drawio_wire(ax, [(64.0, 10.4), (64.0, 16.6), (79.5, 16.6)], dashed=True,
                    label="to prev layer", lx=71.8, ly=17.2, fs=7.5)

        if is_hp:
            drawio_wire(ax, [(11.0, 38.6), (11.0, 46.6), (53.5, 46.6)], label="keep BF16", lx=24.0, ly=47.3, fs=7.8)
            drawio_wire(ax, [(11.0, 12.6), (11.0, 6.3), (53.5, 6.3)], label="keep BF16", lx=24.0, ly=7.0, fs=7.8)
        else:
            drawio_wire(ax, [(36.75, 42.7), (36.75, 46.6), (53.5, 46.6)], label="dequantize", lx=45.2, ly=47.3, fs=7.8)
            drawio_wire(ax, [(36.75, 8.5), (36.75, 6.3), (53.5, 6.3)], label="dequantize", lx=45.2, ly=7.0, fs=7.8)

    draw_recipe(axes[0], "hp")
    draw_recipe(axes[1], "deq")
    fig.tight_layout(w_pad=1.5)
    out = FIG_DIR / "07_nvfp4_backward_recipes_diagram.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig08_shrunk_q_flashmla_diagram() -> Path:
    """Clean orthogonal draw.io diagram for Shrunk NVFP4-Q x NVFP4-K L2-Tiled FlashMLA (zero crossings)."""
    fig, ax = plt.subplots(figsize=(14.8, 5.6), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    ax.text(
        50, 39.8,
        "Shrunk NVFP4-Q × NVFP4-K FlashMLA Dataflow (DeepSeek-V4.1-Flash: head_dim=512, qk_rope=64)",
        ha="center", va="center", fontsize=12.2, fontweight="bold", color="#1a1a1a",
    )

    # Col 1: BF16 inputs (ordered top->bottom for zero wire crossings: RoPE, Q_nope, c_KV)
    drawio_box(ax, 2, 27.0, 15, 7.2, "BF16 Q/K_rope", "dim = 64 (guard)", style="gray", title_fs=9.8, sub_fs=7.8)
    drawio_box(ax, 2, 15.0, 15, 7.2, "BF16 Q_nope", "dim = 512", style="gray", title_fs=9.8, sub_fs=7.8)
    drawio_box(ax, 2, 3.0, 15, 7.2, "BF16 c_KV", "latent dim = 512", style="gray", title_fs=9.8, sub_fs=7.8)

    # Col 2: BF16 RoPE GEMM + NVFP4 rotated Q & K
    drawio_box(ax, 26, 27.0, 18, 7.2, "RoPE GEMM", "BF16 C_rope (FP32)", style="yellow", title_fs=9.8, sub_fs=7.8)
    drawio_box(ax, 26, 15.0, 18, 7.2, "NVFP4 Q_rot", "RHT-128, 1×16 row", style="green", title_fs=9.8, sub_fs=7.8)
    drawio_box(ax, 26, 3.0, 18, 7.2, "NVFP4 K_rot", "KV cache (420 B/tok)", style="green", title_fs=9.8, sub_fs=7.8)

    # Col 3: CUTLASS SM100 EVT + Online Softmax
    drawio_box(ax, 53, 20.5, 20, 9.2, "CUTLASS SM100 EVT",
               "ga[m]·gb[n]·acc + s·C_rope\n1.68× BF16 (707 TFLOP/s)", style="yellow", title_fs=9.8, sub_fs=7.6)
    drawio_box(ax, 53, 3.0, 20, 8.8, "L2 Online Softmax",
               "tiled P @ c_KV (no S matrix)\n5.4×–21.6× less VRAM", style="yellow", title_fs=9.8, sub_fs=7.6)

    # Col 4: Inverse RHT & Output
    drawio_box(ax, 81, 20.5, 17.5, 8.8, "Exact iRHT", "H · D orthogonal\n(preserves inner prod)", style="orange", title_fs=9.8, sub_fs=7.6)
    drawio_box(ax, 81, 3.0, 17.5, 8.8, "BF16 Output O", "1.38× end-to-end\nKL 0.0091 (< BF16-Q!)", style="gray", title_fs=9.8, sub_fs=7.6)

    # Orthogonal wires (zero crossings!)
    drawio_wire(ax, [(17, 30.6), (26, 30.6)], label="keep BF16", lx=21.5, ly=31.3, fs=7.8)
    drawio_wire(ax, [(17, 18.6), (26, 18.6)], label="RHT+PTX", lx=21.5, ly=19.3, fs=7.8)
    drawio_wire(ax, [(17, 6.6), (26, 6.6)], label="RHT+PTX", lx=21.5, ly=7.3, fs=7.8)

    # RoPE GEMM -> EVT (fused epilogue add)
    drawio_wire(ax, [(44, 30.6), (48.5, 30.6), (48.5, 27.6), (53, 27.6)], dashed=True,
                label="fuse C_rope", lx=48.5, ly=31.3, fs=7.7)
    # Q_rot -> EVT
    drawio_wire(ax, [(44, 18.6), (47.5, 18.6), (47.5, 24.8), (53, 24.8)])
    # K_rot -> EVT (upper branch) and L2 Online Softmax (straight lower branch)
    drawio_wire(ax, [(44, 7.6), (49.5, 7.6), (49.5, 22.0), (53, 22.0)],
                label="K_rot", lx=50.2, ly=15.0, ha="left", va="center", fs=7.6)
    drawio_wire(ax, [(44, 5.4), (53, 5.4)], dashed=True,
                label="V tile", lx=48.5, ly=4.5, va="top", fs=7.6)

    # EVT -> L2 Online Softmax
    drawio_wire(ax, [(63, 20.5), (63, 11.8)], label="tile logits", lx=64.0, ly=16.2, ha="left", va="center", fs=7.8)

    # L2 Online Softmax -> Exact iRHT -> BF16 Output O
    drawio_wire(ax, [(73, 7.4), (77, 7.4), (77, 24.9), (81, 24.9)], label="O_rot", lx=76.2, ly=16.2, ha="right", va="center", fs=7.8)
    drawio_wire(ax, [(89.75, 20.5), (89.75, 11.8)], label="invert", lx=90.7, ly=16.2, ha="left", va="center", fs=7.8)

    out = FIG_DIR / "08_shrunk_q_flashmla_diagram.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def fig09_vllm_maxopt_saturation(p2: dict, p2b: dict) -> Path:
    """4x B200 vLLM Max-Opt (FLASHMLA_SPARSE_DSV41 + nvfp4_ds_mla) saturation sweep & 1:1 GRPO comparison."""
    sweep = p2b["concurrency_sweep"]
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.4), dpi=220)

    # Panel A: Concurrency sweep (32 -> 256) throughput & SM util
    ax = axes[0]
    labels = [f"Batch {s['concurrency']}" for s in sweep]
    out_tps = [s["output_tok_per_s"] for s in sweep]
    tot_tps = [s["total_tok_per_s"] for s in sweep]
    sm_avg = [s["sm_util_avg_pct"] for s in sweep]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, out_tps, width=w, label="Decode Output tok/s", color=PALETTE["evt"])
    b2 = ax.bar(x + w / 2, tot_tps, width=w, label="Total (Prompt+Gen) tok/s", color=PALETTE["deq"])

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 350, f"{h:,.0f}", ha="center", va="bottom",
                fontsize=8.1, fontweight="bold", color=PALETTE["evt"])
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 350, f"{h:,.0f}", ha="center", va="bottom",
                fontsize=8.0, color="#1b6b62", fontweight="bold")

    ax_sm = ax.twinx()
    ax_sm.spines["top"].set_visible(False)
    ax_sm.grid(False)
    ax_sm.plot(x, sm_avg, color=PALETTE["mismatch"], marker="o", lw=2.3, label="4-GPU Avg SM Util (%)")
    ax_sm.set_ylabel("4× B200 Avg SM Utilization (%)", color="#b85d00")
    ax_sm.set_ylim(0, 122)

    ax.annotate("Triton JIT compile\nstall on unseen shapes", xy=(1.45, 4800), xytext=(1.45, 13800),
                arrowprops=dict(arrowstyle="->", color=PALETTE["muted"], lw=1.2),
                ha="center", fontsize=8.0, color="#495057",
                bbox=dict(boxstyle="round,pad=0.28", fc="#f8f9fa", ec="#adb5bd"))

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Aggregate Throughput (tok/s)")
    ax.set_ylim(0, 25500)
    ax.set_title("A. Saturated Concurrency Sweep (nvfp4_ds_mla + FULL CUDA Graphs)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_sm.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.2)

    # Panel B: 1:1 GRPO Comparison (Phase 2 FP8 FlashInfer vs Phase 2B NVFP4-KV FlashMLA)
    ax2 = axes[1]
    g2 = p2
    g2b = p2b["grpo_suite"]
    metrics = ["Mean Reward\n(×100)", "Pass@1\n(%)", "Pass@8\n(%)", "Fastest Step\nSpeed (10/s)"]
    fp8_vals = [g2["overall_reward_mean"] * 100, g2["overall_pass_at_1"] * 100, 100.0, 10.0 / min(s["rollout_time_s"] for s in g2["steps"]) * 10]
    nv4_vals = [g2b["overall_reward_mean"] * 100, g2b["overall_pass_at_1"] * 100, g2b["overall_pass_at_8"] * 100, 10.0 / min(s["rollout_time_s"] for s in g2b["steps"]) * 10]
    fp8_txt = [f"{g2['overall_reward_mean']:.3f}", f"{g2['overall_pass_at_1']*100:.1f}%", "100%", f"{min(s['rollout_time_s'] for s in g2['steps']):.2f}s"]
    nv4_txt = [f"{g2b['overall_reward_mean']:.3f}", f"{g2b['overall_pass_at_1']*100:.1f}%", "100%", f"{min(s['rollout_time_s'] for s in g2b['steps']):.2f}s"]

    x2 = np.arange(len(metrics))
    w2 = 0.34
    bf = ax2.bar(x2 - w2 / 2, fp8_vals, width=w2, label="Phase 2: FLASHINFER_MLA (fp8 KV)", color=PALETTE["tensor"])
    bn = ax2.bar(x2 + w2 / 2, nv4_vals, width=w2, label="Phase 2B: FLASHMLA (nvfp4_ds_mla KV)", color=PALETTE["hp_dark"])
    for bar, txt in zip(bf, fp8_txt):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["tensor"])
    for bar, txt in zip(bn, nv4_txt):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PALETTE["hp_dark"])

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Mean Reward", "Pass@1 Exact", "Pass@8 (All 8)", "Fastest Step\n(higher = faster)"])
    ax2.set_ylabel("Score (%) / Relative Speed")
    ax2.set_ylim(0, 118)
    ax2.set_title("B. 1:1 GRPO Comparison — FP8 KV vs. SM100 NVFP4-KV FlashMLA")
    ax2.legend(loc="lower right", fontsize=8.4)

    fig.suptitle("4× B200 vLLM v0.31.0 Most-Optimized Baseline — FLASHMLA_SPARSE_DSV41 + nvfp4_ds_mla (13.9k Decode / 21.8k Total tok/s)",
                 fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "09_vllm_maxopt_saturation.png"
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
    p2b = load_json("phase2b_vllm_maxopt_4xb200.json")
    p3 = load_json("phase3_rl_variants.json")

    outputs = [
        fig01_linear_memory_and_speed(v1, v2, evt),
        fig02_nvfp4_q_mla_flashmla(v2, evt),
        fig03_rl_reward_gradnorm_kl(p3),
        fig04_rl_train_and_sync_time(p3),
        fig05_4xb200_rollout_telemetry(p2),
        fig06_architecture_diagram(),
        fig07_backward_recipes_diagram(),
        fig08_shrunk_q_flashmla_diagram(),
        fig09_vllm_maxopt_saturation(p2, p2b),
    ]
    for p in outputs:
        print(f"Generated: {p}", flush=True)


if __name__ == "__main__":
    main()
