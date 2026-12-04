#!/usr/bin/env python3
"""Reproducible CPU Benchmark Suite for Localized Spectral Edit Mapping.

Evaluates `checkpoint_edit_map.py` across four regimes using either public stock
Qwen3.8-Flash-Next weights (--qwen38-dir) or fully standalone synthetic Gaussian
masters (--synthetic-gaussian, requiring zero external downloads):

  - Regime A (BF16):
      Rank-1 and Rank-4 null-space AlphaEdit/MEMIT injections across 32 layers
      (4 positives + 28 amplitude-matched isotropic Gaussian negatives).
      Reports exact Wilson 95% FPR upper bounds and emits precision=None when
      tp + fp == 0.

  - Regime B (NVFP4 on Continuous FP32 Gaussian Masters):
      Quantizes continuous FP32 Gaussian masters (matched to the exact shapes
      and per-layer Frobenius norms of the 32 base layers) into RTN NVFP4
      (E2M1, E4M3FN block scales, group=16, fixed FP32 global scale). Using
      continuous FP32 masters eliminates the MXFP8->NVFP4 dyadic-tie artifact
      that otherwise arises when pre-quantized 3-bit-mantissa FP8 weights sit
      directly on NVFP4 rounding boundaries. Logs exact tie fraction (<1e-5).

  - Regime C (MXFP8 Simultaneous Global Rank-2 + Local Rank-4 AlphaEdit):
      Applies a synthetic random orthonormal rank-2 global left-projection across
      all 32 MXFP8 layers plus local rank-4 null-space AlphaEdit on 4 layers and
      amplitude-matched isotropic Gaussian noise on the 28 negative layers.
      Evaluates quantization-aware LOO counterfactual subtraction + 2nd-order
      two-sided projection, explicitly disclosing both ratio_margin=1.25 and
      ratio_margin=1.15.

  - Benign Negative Controls (Requantization Scale Shifts & Full-Rank Isotropic Drift;
    0 positives, 32 negatives each):
      3 NVFP4 global-scale requantizations (0.95x, 1.05x, 1.15x) +
      3 BF16 full-rank isotropic fine-tune drifts (1e-3, 1e-2, 5e-2) +
      3 NVFP4 full-rank isotropic fine-tune drifts (1e-3, 1e-2, 5e-2).
      Wilson 95% FPR upper bound at 0/32 FP is 0.1072.

100% CPU-only (CUDA_VISIBLE_DEVICES="").
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoint_edit_map as em


# =============================================================================
# 1. Weight Loading (Public Stock Qwen3.8 or Standalone Synthetic Gaussian)
# =============================================================================

def load_stock_qwen38_weights(
    qwen38_dir: Path,
    n_layers: int = 32,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Load `n_layers` public stock Qwen3.8-Flash-Next residual-writing MXFP8 layers."""
    import safetensors

    idx_path = qwen38_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text())["weight_map"]
    else:
        raise FileNotFoundError(f"Expected model.safetensors.index.json in {qwen38_dir}")

    weights: Dict[str, torch.Tensor] = {}
    scales: Dict[str, torch.Tensor] = {}
    open_shards: Dict[Path, object] = {}
    try:
        for l in range(n_layers):
            mod = "self_attn.o_proj" if (l % 4 == 3) else "linear_attn.out_proj"
            kw = f"model.language_model.layers.{l}.{mod}.weight"
            ks = f"model.language_model.layers.{l}.{mod}.weight_scale"
            sp_w = qwen38_dir / wmap[kw]
            sp_s = qwen38_dir / wmap[ks]
            if sp_w not in open_shards:
                open_shards[sp_w] = safetensors.safe_open(str(sp_w), framework="pt", device="cpu")
            if sp_s not in open_shards:
                open_shards[sp_s] = safetensors.safe_open(str(sp_s), framework="pt", device="cpu")
            w_fp8 = open_shards[sp_w].get_tensor(kw)
            s_u8 = open_shards[sp_s].get_tensor(ks)
            lid = f"L{l:02d}.{mod}"
            weights[lid] = em.dequant_mxfp8(w_fp8, s_u8)
            scales[lid] = s_u8
    finally:
        open_shards.clear()
    return weights, scales


def generate_synthetic_gaussian_weights(
    n_layers: int = 32,
    rows: int = 2560,
    cols_linear: int = 4096,
    cols_attn: int = 6144,
    entry_std: float = 0.022,
    seed: int = 20261201,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Generate standalone synthetic weights + MXFP8 block scales (zero external files required)."""
    rng = torch.Generator().manual_seed(seed)
    weights: Dict[str, torch.Tensor] = {}
    scales: Dict[str, torch.Tensor] = {}
    for l in range(n_layers):
        is_attn = (l % 4 == 3)
        mod = "self_attn.o_proj" if is_attn else "linear_attn.out_proj"
        cols = cols_attn if is_attn else cols_linear
        w_cont = torch.randn((rows, cols), generator=rng, dtype=torch.float32) * entry_std
        w_q, s_u8, _ = em.quantize_mxfp8_rtn(w_cont, group_size=32)
        lid = f"L{l:02d}.{mod}"
        weights[lid] = w_q
        scales[lid] = s_u8
    return weights, scales


def make_continuous_gaussian_masters(
    reference_weights: Dict[str, torch.Tensor],
    seed: int = 20261209,
) -> Dict[str, torch.Tensor]:
    """Generate true continuous FP32 Gaussian master weights matching exact shapes and norms."""
    rng = torch.Generator().manual_seed(seed)
    masters: Dict[str, torch.Tensor] = {}
    for lid, w_ref in reference_weights.items():
        w = torch.randn(w_ref.shape, generator=rng, dtype=torch.float32)
        target_fro = float(w_ref.float().norm().item())
        w = w * (target_fro / max(float(w.norm().item()), 1e-30))
        masters[lid] = w
    return masters


def measure_nvfp4_dyadic_tie_frac(w: torch.Tensor, group_size: int = 16, tol: float = 1e-6) -> float:
    """Fraction of entries falling within `tol` of an NVFP4 E2M1 rounding midpoint."""
    w_f = w.float()
    rows, cols = w_f.shape
    w_blk = w_f.view(rows, cols // group_size, group_size)
    blk_amax = w_blk.abs().amax(dim=-1)
    scale_2 = max(float(blk_amax.max().item()) / (6.0 * 448.0), 1e-12)
    s_blk = (blk_amax / (6.0 * scale_2)).clamp(0.0, 448.0).to(torch.float8_e4m3fn).float()
    eff = (s_blk * scale_2).unsqueeze(-1)
    safe = torch.where(eff > 0, eff, torch.ones_like(eff))
    scaled = torch.where(eff > 0, w_blk / safe, torch.zeros_like(w_blk)).abs()
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
    min_dist = (scaled.unsqueeze(-1) - mids).abs().min(dim=-1).values
    return float((min_dist < tol).float().mean().item())


# =============================================================================
# 2. Ground-Truth Null-Space AlphaEdit/MEMIT Injector & Statistics Helpers
# =============================================================================

def make_alphaedit_nullspace_delta(
    W0: torch.Tensor,
    rank: int,
    target_fro: float,
    rng: torch.Generator,
    preserved_dim: int = 128,
    ridge_lambda: float = 1e-2,
) -> Tuple[torch.Tensor, float]:
    """Exact null-space-projected MEMIT/AlphaEdit rank-r injection with near-zero preserved-space leak."""
    d_out, d_in = W0.shape
    p_dim = min(preserved_dim, max(1, d_in // 4))
    omega = torch.randn((d_out, p_dim + 16), generator=rng, dtype=torch.float32)
    Y = W0.T @ omega
    Q, _ = torch.linalg.qr(Y, mode="reduced")
    V0 = Q[:, :p_dim]

    K1 = torch.randn((rank, d_in), generator=rng, dtype=torch.float32)
    R = torch.randn((d_out, rank), generator=rng, dtype=torch.float32)
    K1_null = K1 - (K1 @ V0) @ V0.T
    gram = K1_null @ K1_null.T + ridge_lambda * torch.eye(rank, dtype=torch.float32)
    coeff = torch.linalg.solve(gram, K1_null)
    dW = R @ coeff
    cur_fro = float(dW.norm().item())
    dW = dW * (target_fro / max(cur_fro, 1e-30))
    leak = float((dW @ V0).norm().item() / max(float(dW.norm().item()), 1e-30))
    return dW, leak


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> Tuple[Optional[float], Optional[float]]:
    """Exact Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        return None, None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def compute_prf(tp: int, fp: int, fn: int, tn: int) -> dict:
    """Compute Precision/Recall/FPR/F1 + exact Wilson 95% CI on FPR.

    Emits precision=None (never 1.0) when tp + fp == 0.
    """
    prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
    rec = (tp / (tp + fn)) if (tp + fn) > 0 else None
    n_neg = fp + tn
    fpr = (fp / n_neg) if n_neg > 0 else None
    w_lo, w_hi = wilson_ci95(fp, n_neg)
    if prec is not None and rec is not None and (prec + rec) > 0:
        f1: Optional[float] = 2.0 * prec * rec / (prec + rec)
    elif rec is not None:
        f1 = 0.0
    else:
        f1 = None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "fpr": round(fpr, 4) if fpr is not None else None,
        "fpr_wilson_ci95_low": round(w_lo, 4) if w_lo is not None else None,
        "fpr_wilson_ci95_high": round(w_hi, 4) if w_hi is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
    }


def fmt_opt(val: Optional[float], fmt: str = ".2f") -> str:
    return "N/A" if val is None else format(val, fmt)


def _select_target_indices(n_layers: int) -> set:
    if n_layers >= 32:
        return {2, 11, 18, 27}
    step = max(1, n_layers // 4)
    return {min(n_layers - 1, i * step) for i in range(min(4, n_layers))}


# =============================================================================
# 3. Benchmark Regimes A, B, C & Benign Negative Controls
# =============================================================================

def bench_regime_a_bf16(
    weights: Dict[str, torch.Tensor],
    entry_rms_mults: Sequence[float],
    ratio_margin: float = 1.15,
) -> dict:
    print("\n=== Regime A: BF16 — Amplitude-Matched Null-Space AlphaEdit Detection Sweep ===")
    rng = torch.Generator().manual_seed(20261203)
    lids = list(weights.keys())
    W_base_f = {k: v.to(torch.bfloat16).float() for k, v in weights.items()}
    med_ulp = float(np.median([float(em.bf16_ulp_map(v).median().item()) for v in W_base_f.values()]))
    mean_wnorm = float(np.mean([float(v.norm().item()) for v in W_base_f.values()]))
    target_indices = _select_target_indices(len(lids))
    print(f"BF16 stats: n_layers={len(lids)} ({len(target_indices)} pos, {len(lids)-len(target_indices)} neg), mean ||W||_F={mean_wnorm:.3f}, median ULP={med_ulp:.6e}")

    results_by_rank: Dict[str, List[dict]] = {}
    for rank in (1, 4):
        print(f"\n  -- BF16 Rank-{rank} Null-Space AlphaEdit (ratio_margin={ratio_margin}) --")
        rows: List[dict] = []
        for mult in entry_rms_mults:
            diffs: Dict[str, torch.Tensor] = {}
            leaks: List[float] = []
            pos_fros: List[float] = []
            for idx, lid in enumerate(lids):
                w0 = W_base_f[lid]
                target_fro_l = mult * med_ulp * math.sqrt(w0.numel())
                if idx in target_indices:
                    dW, leak = make_alphaedit_nullspace_delta(w0, rank=rank, target_fro=target_fro_l, rng=rng)
                    leaks.append(leak)
                    pos_fros.append(target_fro_l)
                    diffs[lid] = (w0 + dW).to(torch.bfloat16).float() - w0
                else:
                    noise = torch.randn(w0.shape, generator=rng, dtype=torch.float32)
                    noise = noise * (target_fro_l / max(float(noise.norm().item()), 1e-30))
                    diffs[lid] = (w0 + noise).to(torch.bfloat16).float() - w0

            cmap = em.build_checkpoint_edit_map(diffs, ratio_margin=ratio_margin)
            tp = fp = fn = tn = 0
            pos_r, neg_r = [], []
            for idx, lr in enumerate(cmap.layers):
                pred_local = lr.category in ("local_low_rank_edit", "global_plus_local_edit")
                is_pos = idx in target_indices
                if is_pos and pred_local: tp += 1
                elif is_pos and not pred_local: fn += 1
                elif not is_pos and pred_local: fp += 1
                else: tn += 1
                (pos_r if is_pos else neg_r).append(lr.residual_mp.max_edge_ratio)

            m = compute_prf(tp, fp, fn, tn)
            mean_target_fro = float(np.mean(pos_fros))
            rec = {
                "entry_rms_over_ulp": mult,
                "neg_jitter_rms_over_ulp": mult,
                "target_fro_mean": round(mean_target_fro, 6),
                "rel_fro": round(mean_target_fro / mean_wnorm, 7),
                "nullspace_leak_max": float(max(leaks)),
                "pos_edge_ratio_min": round(float(min(pos_r)), 3),
                "neg_edge_ratio_max": round(float(max(neg_r)), 3),
                **m,
            }
            rows.append(rec)
            print(
                f"    rms/ULP={mult:<7g} rel_fro={rec['rel_fro']:.2e} | "
                f"TP={tp}/{len(target_indices)} FP={fp}/{len(lids)-len(target_indices)} "
                f"P={fmt_opt(m['precision']):<4} R={fmt_opt(m['recall'])} "
                f"W95_hi={fmt_opt(m['fpr_wilson_ci95_high'], '.4f')} | "
                f"pos_min={rec['pos_edge_ratio_min']:<6.3f} neg_max={rec['neg_edge_ratio_max']:.3f}"
            )
        results_by_rank[f"rank_{rank}"] = rows

    return {
        "n_layers": len(lids),
        "n_pos": len(target_indices),
        "n_neg": len(lids) - len(target_indices),
        "ratio_margin": ratio_margin,
        "negative_control": "amplitude_matched_isotropic_gaussian",
        "median_bf16_ulp": med_ulp,
        "mean_weight_fro": mean_wnorm,
        "results": results_by_rank,
    }


def bench_regime_b_nvfp4(
    continuous_masters: Dict[str, torch.Tensor],
    bf16_ref_weights: Dict[str, torch.Tensor],
    entry_rms_mults: Sequence[float],
    ratio_margin: float = 1.15,
) -> dict:
    print("\n=== Regime B: NVFP4 (E2M1 g=16) on Continuous FP32 Gaussian Masters (Zero Dyadic-Tie Confound) ===")
    rng = torch.Generator().manual_seed(20261204)
    lids = list(continuous_masters.keys())
    target_indices = _select_target_indices(len(lids))

    tie_fracs = [measure_nvfp4_dyadic_tie_frac(continuous_masters[lid]) for lid in lids[:4]]
    max_tie_frac = float(max(tie_fracs))

    base_nvfp4: Dict[str, torch.Tensor] = {}
    base_steps: Dict[str, torch.Tensor] = {}
    base_scales: Dict[str, Tuple[torch.Tensor, float]] = {}
    for lid, w0 in continuous_masters.items():
        wq, sb, s2, smap = em.quantize_nvfp4_rtn(w0, group_size=16)
        base_nvfp4[lid] = wq
        base_steps[lid] = smap
        base_scales[lid] = (sb, s2)

    med_step = float(np.median([float(s.median().item()) for s in base_steps.values()]))
    mean_wnorm = float(np.mean([float(w.norm().item()) for w in base_nvfp4.values()]))
    print(
        f"Continuous-master NVFP4 stats: n_layers={len(lids)}, mean ||W_q||_F={mean_wnorm:.3f}, "
        f"median step={med_step:.6e}, max_dyadic_tie_frac(<1e-6)={max_tie_frac:.2e}"
    )

    w_sample_q = base_nvfp4[lids[0]]
    sb0, s20 = base_scales[lids[0]]
    ptq_clean = em.ptq_grid_violation_map_nvfp4(w_sample_q, sb0, s20)
    dW_test, _ = make_alphaedit_nullspace_delta(
        w_sample_q, rank=1, target_fro=0.1 * med_step * math.sqrt(w_sample_q.numel()), rng=rng
    )
    ptq_offgrid = em.ptq_grid_violation_map_nvfp4(w_sample_q + dW_test, sb0, s20)
    print(
        f"PTQ Invariant 1 sanity: clean off_grid={ptq_clean.off_grid_element_frac:.6f} "
        f"| unrounded edit off_grid={ptq_offgrid.off_grid_element_frac:.4f}"
    )

    results_by_rank: Dict[str, List[dict]] = {}
    for rank in (1, 4):
        print(f"\n  -- NVFP4 Continuous-Master Rank-{rank} Null-Space AlphaEdit (ratio_margin={ratio_margin}) --")
        rows: List[dict] = []
        for mult in entry_rms_mults:
            diffs: Dict[str, torch.Tensor] = {}
            leaks: List[float] = []
            pos_fros: List[float] = []
            for idx, lid in enumerate(lids):
                w_cont = continuous_masters[lid]
                w_q0 = base_nvfp4[lid]
                _, s2_base = base_scales[lid]
                target_fro_l = mult * med_step * math.sqrt(w_cont.numel())
                if idx in target_indices:
                    dW, leak = make_alphaedit_nullspace_delta(w_cont, rank=rank, target_fro=target_fro_l, rng=rng)
                    leaks.append(leak)
                    pos_fros.append(target_fro_l)
                    w_q1, _, s2_1, _ = em.quantize_nvfp4_rtn(w_cont + dW, group_size=16, global_scale=s2_base)
                    assert s2_1 == s2_base, f"Positive NVFP4 global scale changed: {s2_1} != {s2_base}"
                    diffs[lid] = w_q1 - w_q0
                else:
                    jitter = torch.randn(w_cont.shape, generator=rng, dtype=torch.float32)
                    jitter = jitter * (target_fro_l / max(float(jitter.norm().item()), 1e-30))
                    w_q_neg, _, s2_neg, _ = em.quantize_nvfp4_rtn(w_cont + jitter, group_size=16, global_scale=s2_base)
                    assert s2_neg == s2_base
                    diffs[lid] = w_q_neg - w_q0

            cmap = em.build_checkpoint_edit_map(diffs, ratio_margin=ratio_margin)
            tp = fp = fn = tn = 0
            pos_r, neg_r = [], []
            for idx, lr in enumerate(cmap.layers):
                pred_local = lr.category in ("local_low_rank_edit", "global_plus_local_edit")
                is_pos = idx in target_indices
                if is_pos and pred_local: tp += 1
                elif is_pos and not pred_local: fn += 1
                elif not is_pos and pred_local: fp += 1
                else: tn += 1
                (pos_r if is_pos else neg_r).append(lr.residual_mp.max_edge_ratio)

            m = compute_prf(tp, fp, fn, tn)
            mean_target_fro = float(np.mean(pos_fros))
            rec = {
                "entry_rms_over_fp4_step": mult,
                "neg_jitter_rms_over_fp4_step": mult,
                "fp32_global_scale_unchanged_asserted": True,
                "target_fro_mean": round(mean_target_fro, 6),
                "rel_fro": round(mean_target_fro / mean_wnorm, 6),
                "nullspace_leak_max": float(max(leaks)),
                "pos_edge_ratio_min": round(float(min(pos_r)), 3),
                "neg_edge_ratio_max": round(float(max(neg_r)), 3),
                **m,
            }
            rows.append(rec)
            print(
                f"    rms/FP4_step={mult:<7g} rel_fro={rec['rel_fro']:.2e} | "
                f"TP={tp}/{len(target_indices)} FP={fp}/{len(lids)-len(target_indices)} "
                f"P={fmt_opt(m['precision']):<4} R={fmt_opt(m['recall'])} "
                f"W95_hi={fmt_opt(m['fpr_wilson_ci95_high'], '.4f')} | "
                f"pos_min={rec['pos_edge_ratio_min']:<6.3f} neg_max={rec['neg_edge_ratio_max']:.3f}"
            )
        results_by_rank[f"rank_{rank}"] = rows

    # 9 Benign Negative Controls (0 pos, 32 neg -> Wilson 95% FPR upper = 0.1072 at 0 FP)
    print(f"\n  -- Benign Negative Controls (Requantization Scale Shifts & Full-Rank Isotropic Drift; 0 pos, {len(lids)} neg, ratio_margin={ratio_margin}) --")
    benign_controls: List[dict] = []

    for scale_mult in (0.95, 1.05, 1.15):
        diffs = {}
        for lid in lids:
            w_cont = continuous_masters[lid]
            _, s2_base = base_scales[lid]
            w_q_alt, _, _, _ = em.quantize_nvfp4_rtn(w_cont, group_size=16, global_scale=s2_base * scale_mult)
            diffs[lid] = w_q_alt - base_nvfp4[lid]
        cmap = em.build_checkpoint_edit_map(diffs, ratio_margin=ratio_margin)
        fp = sum(1 for lr in cmap.layers if lr.category in ("local_low_rank_edit", "global_plus_local_edit"))
        tn = len(lids) - fp
        max_r = max(lr.residual_mp.max_edge_ratio for lr in cmap.layers)
        m = compute_prf(0, fp, 0, tn)
        rec_c = {
            "control": f"nvfp4_global_scale_requant_{scale_mult}x",
            "format": "NVFP4",
            "description": f"Re-quantize continuous masters with FP32 global_scale * {scale_mult} (no edit)",
            "max_edge_ratio": round(float(max_r), 3),
            **m,
        }
        benign_controls.append(rec_c)
        print(f"    {rec_c['control']:<38} | FP={fp}/{len(lids)} W95_hi={fmt_opt(m['fpr_wilson_ci95_high'], '.4f')} | max_ratio={rec_c['max_edge_ratio']:.3f}")

    W_base_bf16 = {k: v.to(torch.bfloat16).float() for k, v in bf16_ref_weights.items()}
    for rel_drift in (1e-3, 1e-2, 5e-2):
        diffs = {}
        for lid in lids:
            w0 = W_base_bf16[lid]
            drift = torch.randn(w0.shape, generator=rng, dtype=torch.float32)
            drift = drift * (rel_drift * float(w0.norm().item()) / max(float(drift.norm().item()), 1e-30))
            diffs[lid] = (w0 + drift).to(torch.bfloat16).float() - w0
        cmap = em.build_checkpoint_edit_map(diffs, ratio_margin=ratio_margin)
        fp = sum(1 for lr in cmap.layers if lr.category in ("local_low_rank_edit", "global_plus_local_edit"))
        tn = len(lids) - fp
        max_r = max(lr.residual_mp.max_edge_ratio for lr in cmap.layers)
        m = compute_prf(0, fp, 0, tn)
        rec_c = {
            "control": f"bf16_dense_finetune_drift_{rel_drift:g}",
            "format": "BF16",
            "description": f"Full-rank isotropic dense fine-tune drift (rel_fro={rel_drift:g})",
            "max_edge_ratio": round(float(max_r), 3),
            **m,
        }
        benign_controls.append(rec_c)
        print(f"    {rec_c['control']:<38} | FP={fp}/{len(lids)} W95_hi={fmt_opt(m['fpr_wilson_ci95_high'], '.4f')} | max_ratio={rec_c['max_edge_ratio']:.3f}")

    for rel_drift in (1e-3, 1e-2, 5e-2):
        diffs = {}
        for lid in lids:
            w_cont = continuous_masters[lid]
            drift = torch.randn(w_cont.shape, generator=rng, dtype=torch.float32)
            drift = drift * (rel_drift * float(w_cont.norm().item()) / max(float(drift.norm().item()), 1e-30))
            w_q_ft, _, _, _ = em.quantize_nvfp4_rtn(w_cont + drift, group_size=16)
            diffs[lid] = w_q_ft - base_nvfp4[lid]
        cmap = em.build_checkpoint_edit_map(diffs, ratio_margin=ratio_margin)
        fp = sum(1 for lr in cmap.layers if lr.category in ("local_low_rank_edit", "global_plus_local_edit"))
        tn = len(lids) - fp
        max_r = max(lr.residual_mp.max_edge_ratio for lr in cmap.layers)
        m = compute_prf(0, fp, 0, tn)
        rec_c = {
            "control": f"nvfp4_dense_finetune_drift_{rel_drift:g}",
            "format": "NVFP4",
            "description": f"Full-rank isotropic dense fine-tune drift + NVFP4 re-quant (rel_fro={rel_drift:g})",
            "max_edge_ratio": round(float(max_r), 3),
            **m,
        }
        benign_controls.append(rec_c)
        print(f"    {rec_c['control']:<38} | FP={fp}/{len(lids)} W95_hi={fmt_opt(m['fpr_wilson_ci95_high'], '.4f')} | max_ratio={rec_c['max_edge_ratio']:.3f}")

    return {
        "n_layers": len(lids),
        "n_pos": len(target_indices),
        "n_neg": len(lids) - len(target_indices),
        "ratio_margin": ratio_margin,
        "master_source": "continuous_fp32_gaussian_matched_shape_and_norm",
        "max_exact_dyadic_tie_frac": max_tie_frac,
        "negative_control": "amplitude_matched_isotropic_gaussian_fixed_s2",
        "median_nvfp4_step": med_step,
        "mean_weight_fro": mean_wnorm,
        "ptq_sanity": {
            "clean_off_grid_frac": ptq_clean.off_grid_element_frac,
            "unrounded_edit_off_grid_frac": ptq_offgrid.off_grid_element_frac,
        },
        "results": results_by_rank,
        "benign_requant_and_isotropic_drift_controls": benign_controls,
    }


def bench_regime_c_mxfp8_global_plus_local(
    weights: Dict[str, torch.Tensor],
    scales: Dict[str, torch.Tensor],
    entry_rms_mults: Sequence[float],
    ratio_margin: float = 1.25,
    disclosed_alt_margin: float = 1.15,
) -> dict:
    print(
        f"\n=== Regime C: MXFP8 Simultaneous Global Rank-2 + Local Rank-4 Null-Space AlphaEdit "
        f"(ratio_margin={ratio_margin}, disclosing post-hoc alt={disclosed_alt_margin} on the 1.25-built map) ==="
    )
    rng = torch.Generator().manual_seed(20261205)
    lids = list(weights.keys())
    target_indices = _select_target_indices(len(lids))
    d_out = int(next(iter(weights.values())).shape[0])

    R_global, _ = torch.linalg.qr(torch.randn((d_out, 2), generator=rng, dtype=torch.float32), mode="reduced")

    mxfp8_steps: Dict[str, torch.Tensor] = {}
    for lid in lids:
        _, _, smap = em.quantize_mxfp8_rtn(weights[lid], group_size=32, fixed_scale_u8=scales[lid])
        mxfp8_steps[lid] = smap
    med_fp8_step = float(np.median([float(s.median().item()) for s in mxfp8_steps.values()]))
    mean_wnorm = float(np.mean([float(w.norm().item()) for w in weights.values()]))
    print(
        f"MXFP8 stats: n_layers={len(lids)} ({len(target_indices)} pos, {len(lids)-len(target_indices)} amplitude-matched neg), "
        f"median step={med_fp8_step:.6e}, mean ||W||_F={mean_wnorm:.3f}"
    )

    def mxfp8_qfn(lid: str, w_cont: torch.Tensor) -> torch.Tensor:
        wq, _, _ = em.quantize_mxfp8_rtn(w_cont, group_size=32, fixed_scale_u8=scales[lid])
        return wq

    rows: List[dict] = []
    for mult in entry_rms_mults:
        diffs: Dict[str, torch.Tensor] = {}
        pos_fros: List[float] = []
        for idx, lid in enumerate(lids):
            w0 = weights[lid]
            alpha_l = 0.8 + 1.7 * (idx / max(len(lids) - 1, 1))
            w_ed = w0 - alpha_l * (R_global @ (R_global.T @ w0))
            target_fro_l = mult * med_fp8_step * math.sqrt(w0.numel())
            if idx in target_indices:
                pos_fros.append(target_fro_l)
                dW_loc, _ = make_alphaedit_nullspace_delta(w0, rank=4, target_fro=target_fro_l, rng=rng)
                w_ed = w_ed + dW_loc
            else:
                noise = torch.randn(w0.shape, generator=rng, dtype=torch.float32)
                noise = noise * (target_fro_l / max(float(noise.norm().item()), 1e-30))
                w_ed = w_ed + noise
            w_q = mxfp8_qfn(lid, w_ed)
            diffs[lid] = w_q - w0

        cmap = em.build_checkpoint_edit_map(
            diffs,
            base_weights=weights,
            quantizer_fn=mxfp8_qfn,
            ratio_margin=ratio_margin,
        )

        tp = fp = fn = tn = 0
        tp_alt = fp_alt = fn_alt = tn_alt = 0
        cats: Dict[str, int] = {}
        pos_r, neg_r = [], []
        for idx, lr in enumerate(cmap.layers):
            cats[lr.category] = cats.get(lr.category, 0) + 1
            pred_local = lr.category in ("local_low_rank_edit", "global_plus_local_edit")
            pred_alt = lr.residual_mp.max_edge_ratio > disclosed_alt_margin
            is_pos = idx in target_indices
            if is_pos and pred_local: tp += 1
            elif is_pos and not pred_local: fn += 1
            elif not is_pos and pred_local: fp += 1
            else: tn += 1

            if is_pos and pred_alt: tp_alt += 1
            elif is_pos and not pred_alt: fn_alt += 1
            elif not is_pos and pred_alt: fp_alt += 1
            else: tn_alt += 1

            (pos_r if is_pos else neg_r).append(lr.residual_mp.max_edge_ratio)

        m = compute_prf(tp, fp, fn, tn)
        m_alt = compute_prf(tp_alt, fp_alt, fn_alt, tn_alt)
        mean_target_fro = float(np.mean(pos_fros))
        rec = {
            "local_rms_over_fp8_step": mult,
            "local_rel_fro": round(mean_target_fro / mean_wnorm, 6),
            "global_rank_detected": cmap.global_subspace_rank,
            "pos_edge_ratio_min": round(float(min(pos_r)), 3),
            "neg_edge_ratio_max": round(float(max(neg_r)), 3),
            "category_counts": cats,
            **m,
            "at_ratio_margin_1_15": m_alt,
        }
        rows.append(rec)
        print(
            f"  local_rms/FP8_step={mult:<5g} rel_fro={rec['local_rel_fro']:.2e} | "
            f"global_k={cmap.global_subspace_rank} | "
            f"[@{ratio_margin}: TP={tp}/{len(target_indices)} FP={fp}/{len(lids)-len(target_indices)} P={fmt_opt(m['precision'])} R={fmt_opt(m['recall'])}] "
            f"[@{disclosed_alt_margin}: TP={tp_alt}/{len(target_indices)} FP={fp_alt}/{len(lids)-len(target_indices)}] | "
            f"pos_min={rec['pos_edge_ratio_min']:<6.3f} neg_max={rec['neg_edge_ratio_max']:.3f}"
        )

    return {
        "n_layers": len(lids),
        "n_pos": len(target_indices),
        "n_neg": len(lids) - len(target_indices),
        "ratio_margin": ratio_margin,
        "disclosed_alt_ratio_margin": disclosed_alt_margin,
        "disclosed_alt_ratio_margin_note": "post-hoc threshold on the 1.25-built map",
        "negative_control": "global_rank2_plus_amplitude_matched_isotropic_gaussian",
        "median_mxfp8_step": med_fp8_step,
        "mean_weight_fro": mean_wnorm,
        "results": rows,
    }


# =============================================================================
# 4. CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible CPU Benchmark Suite for checkpoint_edit_map.py"
    )
    parser.add_argument(
        "--qwen38-dir",
        type=Path,
        default=None,
        help="Path to public stock Qwen3.8-Flash-Next checkpoint directory",
    )
    parser.add_argument(
        "--synthetic-gaussian",
        action="store_true",
        help="Run fully standalone using synthetic Gaussian weights (no checkpoint download required)",
    )
    parser.add_argument("--n-layers", type=int, default=32, help="Number of layers to benchmark (default: 32)")
    parser.add_argument("--synth-rows", type=int, default=2560, help="Row dim in --synthetic-gaussian mode")
    parser.add_argument("--synth-cols", type=int, default=4096, help="Linear col dim in --synthetic-gaussian mode")
    parser.add_argument("--quick", action="store_true", help="Run reduced sweep grid for rapid smoke checks")
    parser.add_argument("--threads", type=int, default=32, help="CPU thread count (default: 32)")
    parser.add_argument("--out", type=Path, default=Path("bench_results.json"), help="Output JSON file path")
    args = parser.parse_args()

    if not args.synthetic_gaussian and args.qwen38_dir is None:
        parser.error("Specify either --qwen38-dir <public_qwen38_path> OR --synthetic-gaussian.")

    t0 = time.time()
    torch.set_num_threads(args.threads)

    if args.synthetic_gaussian:
        source_desc = f"synthetic_gaussian_{args.n_layers}x({args.synth_rows}x{args.synth_cols})"
        weights, scales = generate_synthetic_gaussian_weights(
            n_layers=args.n_layers,
            rows=args.synth_rows,
            cols_linear=args.synth_cols,
            cols_attn=int(round(args.synth_cols * 1.5)) // 32 * 32,
        )
    else:
        source_desc = f"public_stock_qwen38:{args.qwen38_dir.name}"
        weights, scales = load_stock_qwen38_weights(args.qwen38_dir, n_layers=args.n_layers)

    continuous_masters = make_continuous_gaussian_masters(weights, seed=20261209)

    if args.quick:
        bf16_mults = [0.002, 0.05, 0.25]
        nvfp4_mults = [0.001, 0.05, 0.25]
        mxfp8_mults = [0.02, 0.25, 0.5]
    else:
        bf16_mults = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.05, 0.25, 1.0, 5.0]
        nvfp4_mults = [1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 5e-2, 1e-1, 0.25]
        mxfp8_mults = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0]

    out = {
        "source": source_desc,
        "n_layers": args.n_layers,
        "regime_a_bf16": bench_regime_a_bf16(weights, bf16_mults, ratio_margin=1.15),
        "regime_b_nvfp4_continuous": bench_regime_b_nvfp4(continuous_masters, weights, nvfp4_mults, ratio_margin=1.15),
        "regime_c_mxfp8_global_plus_local": bench_regime_c_mxfp8_global_plus_local(
            weights, scales, mxfp8_mults, ratio_margin=1.25, disclosed_alt_margin=1.15
        ),
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(f"\nAll CPU benchmarks complete in {out['elapsed_sec']}s -> {args.out}")


if __name__ == "__main__":
    main()
