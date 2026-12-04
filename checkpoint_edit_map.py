#!/usr/bin/env python3
"""Localized Spectral Edit Mapping on Quantized Checkpoints.

Outputs a structured, localized geometric and spectral edit map characterizing
weight differences across transformer layers using three mathematically grounded
invariants:

  1. Deterministic PTQ Nearest-Grid-Point & Block-Scale Tightness Violation Map
     Exact elementwise check against declared MXFP8 (E4M3FN + E8M0, block=32),
     NVFP4 (E2M1 + E4M3FN block scales + FP32 global scale, block=16), and BF16
     grids.
     EXPLICIT CAVEAT: QAD / QAT / learned-rounding checkpoints have NO
     deterministic RTN PTQ grid invariant; grid-violation metrics apply strictly
     to deterministic RTN PTQ checkpoints.

  2. Leave-One-Layer-Out (LOO) Global Shared-Direction Subtraction
     Estimates the shared cross-layer edit subspace R_{-l} for each layer l
     strictly from layers j != l. When base weights and a declared quantizer are
     supplied, performs 1-step LOO-averaged quantization dead-zone debiasing
     (in a shared all-layer reference frame) and coupling estimation with
     adaptive antithetic dithered counterfactuals (handling both
     sparse low-noise and dithered high-noise regimes), followed by a 2nd-order
     O(sin^2 theta) two-sided projection:
         E_resid = (I - R_{-l} R_{-l}^T) E_l (I - V_glob V_glob^T)
     where V_glob = orth(W_0^T R_{-l}), canceling nonlinear quantization
     harmonics and first-order subspace-tilt leakage.

  3. Nonparametric Rademacher Heteroscedastic RMT Edge & Gavish-Donoho MP Detector
     Computes the exact nonparametric Rademacher sign-flip bulk edge
         edge_het = max_b sigma_1(S^(b) * E),   S^(b)_ij ~ Uniform({-1, +1})
     using matched randomized subspace iteration alongside the classical
     Gavish-Donoho Marchenko-Pastur median bulk edge, handling arbitrary
     row/column heteroscedasticity, block scales, and quantization sparsity.

This module reports localized geometric and spectral structure ONLY. It NEVER
outputs a "clean/tampered" intent verdict.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch

# =============================================================================
# 1. Exact Quantization Grids & Deterministic PTQ Invariants
# =============================================================================

NVFP4_E2M1_LEVELS = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)


def dequant_mxfp8(
    weight_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    group_size: int = 32,
) -> torch.Tensor:
    """Dequantize OCP MXFP8 (E4M3FN * 2^(E8M0 - 127), block=group_size) to FP32."""
    scale_f32 = torch.ldexp(
        torch.ones(scale_u8.shape, dtype=torch.float32),
        scale_u8.to(torch.int32) - 127,
    )
    return weight_fp8.float() * scale_f32.repeat_interleave(group_size, dim=-1)


def quantize_nvfp4_rtn(
    w: torch.Tensor,
    group_size: int = 16,
    global_scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """Deterministic RTN NVFP4 quantization (E2M1 values, E4M3FN block scales, FP32 global scale)."""
    w_f = w.float()
    rows, cols = w_f.shape
    if cols % group_size != 0:
        raise ValueError(f"cols={cols} must be divisible by group_size={group_size}")
    w_blk = w_f.view(rows, cols // group_size, group_size)
    blk_amax = w_blk.abs().amax(dim=-1)

    if global_scale is None:
        tensor_amax = float(blk_amax.max().item())
        scale_2 = max(tensor_amax / (6.0 * 448.0), 1e-12)
    else:
        scale_2 = float(global_scale)

    ideal_s_blk = (blk_amax / (6.0 * scale_2)).clamp(min=0.0, max=448.0)
    s_blk_e4m3 = ideal_s_blk.to(torch.float8_e4m3fn)
    s_blk_f = s_blk_e4m3.float()

    eff_scale = (s_blk_f * scale_2).unsqueeze(-1)
    safe_scale = torch.where(eff_scale > 0, eff_scale, torch.ones_like(eff_scale))
    scaled = torch.where(eff_scale > 0, w_blk / safe_scale, torch.zeros_like(w_blk))

    sign = torch.sign(scaled)
    a = scaled.abs()
    q_abs = torch.zeros_like(a)
    q_abs = torch.where(a >= 0.25, torch.full_like(a, 0.5), q_abs)
    q_abs = torch.where(a >= 0.75, torch.full_like(a, 1.0), q_abs)
    q_abs = torch.where(a >= 1.25, torch.full_like(a, 1.5), q_abs)
    q_abs = torch.where(a >= 1.75, torch.full_like(a, 2.0), q_abs)
    q_abs = torch.where(a >= 2.50, torch.full_like(a, 3.0), q_abs)
    q_abs = torch.where(a >= 3.50, torch.full_like(a, 4.0), q_abs)
    q_abs = torch.where(a >= 5.00, torch.full_like(a, 6.0), q_abs)
    q_val = sign * q_abs

    local_e2m1_step = torch.full_like(q_abs, 0.5)
    local_e2m1_step = torch.where(q_abs >= 2.0, torch.full_like(q_abs, 1.0), local_e2m1_step)
    local_e2m1_step = torch.where(q_abs >= 4.0, torch.full_like(q_abs, 2.0), local_e2m1_step)
    step_map = (local_e2m1_step * eff_scale).view(rows, cols)

    w_dequant = (q_val * eff_scale).view(rows, cols)
    return w_dequant, s_blk_e4m3, scale_2, step_map


def quantize_mxfp8_rtn(
    w: torch.Tensor,
    group_size: int = 32,
    fixed_scale_u8: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic RTN OCP MXFP8 quantization (E4M3FN * 2^(E8M0 - 127), block=32)."""
    w_f = w.float()
    rows, cols = w_f.shape
    if cols % group_size != 0:
        raise ValueError(f"cols={cols} must be divisible by group_size={group_size}")
    w_blk = w_f.view(rows, cols // group_size, group_size)

    if fixed_scale_u8 is None:
        blk_amax = w_blk.abs().amax(dim=-1)
        ratio = (blk_amax / 448.0).clamp(min=2.0 ** -126)
        exp = torch.ceil(torch.log2(ratio)).to(torch.int32) + 127
        exp = torch.where(blk_amax == 0, torch.full_like(exp, 127), exp)
        scale_u8 = exp.clamp(0, 254).to(torch.uint8)
    else:
        scale_u8 = fixed_scale_u8

    scale_f = torch.ldexp(
        torch.ones(scale_u8.shape, dtype=torch.float32),
        scale_u8.to(torch.int32) - 127,
    )
    s_exp = scale_f.unsqueeze(-1)
    q_fp8 = (w_blk / s_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q_f = q_fp8.float()
    w_dequant = (q_f * s_exp).view(rows, cols)

    q_abs = q_f.abs().clamp(min=2.0 ** -6)
    e4m3_exp = torch.floor(torch.log2(q_abs))
    step_map = (torch.ldexp(torch.ones_like(e4m3_exp), e4m3_exp.to(torch.int32) - 3) * s_exp).view(rows, cols)
    return w_dequant, scale_u8, step_map


def bf16_ulp_map(w: torch.Tensor) -> torch.Tensor:
    """Exact BF16 ULP (1-bit mantissa spacing, 7 mantissa bits -> 2^(exp - 7)) per element."""
    a = w.float().abs().clamp(min=2.0 ** -126)
    exp = torch.floor(torch.log2(a)).to(torch.int32)
    return torch.ldexp(torch.ones_like(a), exp - 7)


@dataclass
class PTQGridViolationReport:
    format: str
    caveat: str
    off_grid_element_frac: float
    max_grid_residual: float
    rms_grid_residual: float
    scale_underutilized_block_frac: float
    saturated_block_frac: float
    median_step_size: float


def ptq_grid_violation_map_mxfp8(
    weight_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    candidate_continuous: Optional[torch.Tensor] = None,
    group_size: int = 32,
) -> PTQGridViolationReport:
    """Invariant 1 (MXFP8): Block-scale tightness and optional nearest-grid-point violation map."""
    rows, cols = weight_fp8.shape
    q_blk = weight_fp8.float().view(rows, cols // group_size, group_size)
    blk_max = q_blk.abs().amax(dim=-1)
    nonzero = blk_max > 0
    underutil = float(((blk_max <= 224.0) & nonzero).float().mean().item())
    saturated = float((blk_max >= 448.0).float().mean().item())

    scale_f = torch.ldexp(
        torch.ones(scale_u8.shape, dtype=torch.float32),
        scale_u8.to(torch.int32) - 127,
    )
    s_exp = scale_f.unsqueeze(-1)
    q_abs = q_blk.abs().clamp(min=2.0 ** -6)
    e4m3_exp = torch.floor(torch.log2(q_abs)).to(torch.int32)
    step_map = (torch.ldexp(torch.ones_like(q_abs), e4m3_exp - 3) * s_exp).view(rows, cols)
    med_step = float(step_map.median().item())

    if candidate_continuous is not None:
        w_q, _, _ = quantize_mxfp8_rtn(candidate_continuous, group_size=group_size, fixed_scale_u8=scale_u8)
        resid = (candidate_continuous.float() - w_q).abs()
        tol = 1e-6 * step_map.clamp(min=1e-12)
        off_frac = float((resid > tol).float().mean().item())
        max_res = float(resid.max().item())
        rms_res = float(resid.square().mean().sqrt().item())
    else:
        off_frac = 0.0
        max_res = 0.0
        rms_res = 0.0

    return PTQGridViolationReport(
        format="MXFP8_E4M3FN_E8M0_g32",
        caveat="Deterministic RTN PTQ invariant only; QAD / QAT / learned-rounding checkpoints have no PTQ grid invariant.",
        off_grid_element_frac=off_frac,
        max_grid_residual=max_res,
        rms_grid_residual=rms_res,
        scale_underutilized_block_frac=underutil,
        saturated_block_frac=saturated,
        median_step_size=med_step,
    )


def ptq_grid_violation_map_nvfp4(
    w_candidate: torch.Tensor,
    block_scales_e4m3: torch.Tensor,
    scale_2: float,
    group_size: int = 16,
) -> PTQGridViolationReport:
    """Invariant 1 (NVFP4): Nearest-E2M1-grid-point and block-scale tightness violation map."""
    rows, cols = w_candidate.shape
    w_blk = w_candidate.float().view(rows, cols // group_size, group_size)
    eff_scale = (block_scales_e4m3.float() * float(scale_2)).unsqueeze(-1)
    safe_scale = torch.where(eff_scale > 0, eff_scale, torch.ones_like(eff_scale))
    scaled = torch.where(eff_scale > 0, w_blk / safe_scale, torch.zeros_like(w_blk))

    levels = NVFP4_E2M1_LEVELS.view(1, 1, 1, -1)
    dists = (scaled.unsqueeze(-1) - levels).abs()
    _, idx = dists.min(dim=-1)
    nearest_q = NVFP4_E2M1_LEVELS[idx]
    resid = (w_blk - nearest_q * eff_scale).abs()

    blk_max = nearest_q.abs().amax(dim=-1)
    nonzero = blk_max > 0
    underutil = float(((blk_max < 4.0) & nonzero).float().mean().item())
    saturated = float((blk_max >= 6.0).float().mean().item())

    q_abs = nearest_q.abs()
    local_step = torch.full_like(q_abs, 0.5)
    local_step = torch.where(q_abs >= 2.0, torch.full_like(q_abs, 1.0), local_step)
    local_step = torch.where(q_abs >= 4.0, torch.full_like(q_abs, 2.0), local_step)
    step_map = (local_step * eff_scale).view(rows, cols)

    tol = 1e-5 * step_map.clamp(min=1e-12)
    return PTQGridViolationReport(
        format="NVFP4_E2M1_E4M3_g16",
        caveat="Deterministic RTN PTQ invariant only; QAD / QAT / learned-rounding checkpoints have no PTQ grid invariant.",
        off_grid_element_frac=float((resid.view(rows, cols) > tol).float().mean().item()),
        max_grid_residual=float(resid.max().item()),
        rms_grid_residual=float(resid.square().mean().sqrt().item()),
        scale_underutilized_block_frac=underutil,
        saturated_block_frac=saturated,
        median_step_size=float(step_map.median().item()),
    )


# =============================================================================
# 2. Marchenko-Pastur Median + Heteroscedastic Rademacher RMT Edge Detector
# =============================================================================

_MP_MEDIAN_CACHE: Dict[float, float] = {}


def mp_median(gamma: float) -> float:
    """Exact median of the standard Marchenko-Pastur distribution (gamma = p/q in (0, 1])."""
    gamma_key = round(float(gamma), 8)
    if gamma_key in _MP_MEDIAN_CACHE:
        return _MP_MEDIAN_CACHE[gamma_key]
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")

    s_minus = 1.0 - math.sqrt(gamma)
    s_plus = 1.0 + math.sqrt(gamma)
    n_grid = 20001
    s = np.linspace(s_minus, s_plus, n_grid)
    s2 = s * s
    if gamma >= 1.0 - 1e-12:
        pdf_s = np.sqrt(np.maximum(4.0 - s2, 0.0)) / math.pi
    else:
        sm2 = s_minus * s_minus
        sp2 = s_plus * s_plus
        pdf_s = np.sqrt(np.maximum((sp2 - s2) * (s2 - sm2), 0.0)) / (math.pi * gamma * s)
    ds = s[1] - s[0]
    cdf = np.cumsum(0.5 * (pdf_s[:-1] + pdf_s[1:]) * ds)
    cdf = np.concatenate(([0.0], cdf))
    cdf /= cdf[-1]
    s_med = float(np.interp(0.5, cdf, s))
    med = s_med * s_med
    _MP_MEDIAN_CACHE[gamma_key] = med
    return med


def _svd_lowrank_seeded(
    A: torch.Tensor, q: int, niter: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic torch.svd_lowrank that does not perturb the global RNG."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return torch.svd_lowrank(A, q=q, niter=niter)


def rademacher_heteroscedastic_edge(
    E: torch.Tensor,
    n_draws: int = 3,
    seed: int = 20261203,
    q_sub: Optional[int] = None,
    niter: int = 5,
) -> float:
    """Nonparametric heteroscedastic RMT bulk edge: max_b sigma_1(S^(b) * E).

    Conditioned on entry magnitudes |E_ij|, independent zero-mean rounding or
    quantization noise is invariant to random elementwise Rademacher sign flips
    S_ij in {-1, +1}, whereas any genuine coherent low-rank structure U Sigma V^T
    is destroyed by elementwise sign flips. Preserves exact row/column
    heteroscedasticity, block scales, and sparsity.
    """
    g = torch.Generator().manual_seed(seed)
    E_f = E.float()
    min_dim = min(int(E_f.shape[0]), int(E_f.shape[1]))
    q_use = min(min_dim, 20 if q_sub is None else int(q_sub))
    max_edge = 0.0
    for draw_idx in range(n_draws):
        signs = torch.randint(0, 2, E_f.shape, generator=g, dtype=torch.int8).float().mul_(2.0).sub_(1.0)
        _, S_null, _ = _svd_lowrank_seeded(E_f * signs, q=q_use, niter=niter, seed=seed + 1009 * (draw_idx + 1))
        max_edge = max(max_edge, float(S_null[0].item()))
    return max_edge


@dataclass
class MPSpikeResult:
    shape: Tuple[int, int]
    fro_norm: float
    het_rmt_edge: float
    classical_mp_edge: float
    effective_edge: float
    threshold_sv: float
    top5_sv: List[float]
    spike_count: int
    max_edge_ratio: float
    spike_energy_frac: float
    bulk_energy_frac: float


def mp_spike_detect(
    E: torch.Tensor,
    ratio_margin: float = 1.15,
    abs_norm_floor: float = 1e-7,
    top_k_check: int = 16,
    n_rademacher_draws: int = 3,
    compute_classical_mp: bool = False,
    rademacher_seed: int = 20261203,
) -> MPSpikeResult:
    """Invariant 3: Heteroscedastic Rademacher RMT + Gavish-Donoho MP edge spike detector.

    Computes the nonparametric heteroscedastic bulk edge via Rademacher sign flips
    with matched subspace-iteration parameters (q_sub, niter=5) so flat-bulk
    finite-iteration bias cancels cleanly, then flags top singular values
    exceeding max(ratio_margin * effective_edge, abs_norm_floor).
    """
    m, n = int(E.shape[0]), int(E.shape[1])
    E_f = E.float()
    fro_sq = float(E_f.square().sum().item())
    fro = math.sqrt(fro_sq)
    if fro < abs_norm_floor:
        return MPSpikeResult(
            shape=(m, n),
            fro_norm=fro,
            het_rmt_edge=0.0,
            classical_mp_edge=0.0,
            effective_edge=0.0,
            threshold_sv=0.0,
            top5_sv=[0.0] * 5,
            spike_count=0,
            max_edge_ratio=0.0,
            spike_energy_frac=0.0,
            bulk_energy_frac=0.0,
        )

    # Use matched (q_sub, niter=5) for both E and S^(b)*E to eliminate finite-iteration bulk bias
    q_sub = min(min(m, n), top_k_check + 4)
    _, S_top, _ = _svd_lowrank_seeded(E_f, q=q_sub, niter=5, seed=rademacher_seed)
    S_check = S_top[: min(top_k_check, S_top.numel())].double()

    het_edge = rademacher_heteroscedastic_edge(
        E_f, n_draws=n_rademacher_draws, seed=rademacher_seed, q_sub=q_sub, niter=5
    )

    if compute_classical_mp:
        S_all = torch.linalg.svdvals(E_f).double()
        p, q = min(m, n), max(m, n)
        mu_med = mp_median(p / q)
        s_med = float(torch.median(S_all).item())
        sigma_hat = s_med / math.sqrt(q * mu_med)
        classical_edge = sigma_hat * (math.sqrt(m) + math.sqrt(n))
    else:
        classical_edge = 0.0

    eff_edge = max(het_edge, classical_edge)
    thresh_sv = max(ratio_margin * eff_edge, abs_norm_floor)

    spike_mask = S_check > thresh_sv
    spike_count = int(spike_mask.sum().item())
    spike_e = float((S_check[spike_mask] ** 2).sum().item()) if spike_count > 0 else 0.0
    max_ratio = float(S_check[0].item() / max(eff_edge, 1e-30))

    top5 = [float(x) for x in S_check[:5].tolist()]
    while len(top5) < 5:
        top5.append(0.0)

    return MPSpikeResult(
        shape=(m, n),
        fro_norm=fro,
        het_rmt_edge=het_edge,
        classical_mp_edge=classical_edge,
        effective_edge=eff_edge,
        threshold_sv=thresh_sv,
        top5_sv=top5,
        spike_count=spike_count,
        max_edge_ratio=max_ratio,
        spike_energy_frac=min(1.0, spike_e / max(fro_sq, 1e-30)),
        bulk_energy_frac=max(0.0, 1.0 - spike_e / max(fro_sq, 1e-30)),
    )


# =============================================================================
# 3. Leave-One-Layer-Out Global Subtraction + Quantization-Aware Counterfactual
# =============================================================================

@dataclass
class LayerEditLocalization:
    layer_id: str
    category: str  # unchanged | quantization_bulk_only | global_shared_edit | local_low_rank_edit | global_plus_local_edit
    dw_fro: float
    global_removed_fro: float
    global_energy_frac: float
    global_rank_used: int
    residual_fro: float
    raw_mp: MPSpikeResult
    residual_mp: MPSpikeResult


@dataclass
class CheckpointEditMap:
    num_layers: int
    global_subspace_rank: int
    global_top_sv: List[float]
    global_participation_layers: List[float]
    quant_aware_subtraction: bool
    caveat: str
    layers: List[LayerEditLocalization]


def _estimate_shared_basis(
    layer_factors: List[torch.Tensor],
    active_flags: List[bool],
    d_out: int,
    exclude_idx: Optional[int] = None,
    max_global_rank: int = 8,
    min_participation_layers: float = 3.0,
    min_eigenvalue_frac: float = 0.04,
) -> Tuple[torch.Tensor, List[float], List[float]]:
    """Exact spectral decomposition of G_mean = (1/|I|) sum_{i in I} F_i F_i^T via thin SVD.

    Mathematically identical to torch.linalg.eigh(G_mean) up to machine precision (~1e-14),
    avoiding O(d^3) dense eigendecomposition when total factor columns << d_out.
    """
    idxs = [i for i, act in enumerate(active_flags) if act and i != exclude_idx]
    if len(idxs) < int(math.ceil(min_participation_layers)):
        return torch.zeros((d_out, 0), dtype=torch.float64), [], []

    inv_sqrt_n = 1.0 / math.sqrt(len(idxs))
    B = torch.cat([layer_factors[i] for i in idxs], dim=1) * inv_sqrt_n
    if B.shape[1] < d_out:
        evecs, S_b, _ = torch.linalg.svd(B, full_matrices=False)
        evals = S_b ** 2
    else:
        G_mean = B @ B.T
        evals, evecs = torch.linalg.eigh(G_mean)
        evals = evals.flip(0)
        evecs = evecs.flip(1)

    null_thresh = max(min_eigenvalue_frac, 5.0 / d_out)

    selected_cols: List[torch.Tensor] = []
    selected_evals: List[float] = []
    selected_part: List[float] = []
    for k in range(min(max_global_rank, evals.numel())):
        ev = float(evals[k].item())
        if ev < null_thresh:
            break
        r = evecs[:, k]
        per_layer_e = [float((layer_factors[i].T @ r).square().sum().item()) for i in idxs]
        s1 = sum(per_layer_e)
        s2 = sum(e * e for e in per_layer_e)
        ipr_layers = (s1 * s1) / max(s2, 1e-30)
        if ipr_layers >= min_participation_layers:
            selected_cols.append(r)
            selected_evals.append(ev)
            selected_part.append(ipr_layers)

    if not selected_cols:
        return torch.zeros((d_out, 0), dtype=torch.float64), [], []
    return torch.stack(selected_cols, dim=1), selected_evals, selected_part


def _layer_seed(layer_id: str, salt: str) -> int:
    """Derive a deterministic, order-independent per-layer RNG seed from layer_id and salt."""
    digest = hashlib.sha256(f"{salt}:{layer_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") % (2 ** 31)


def build_checkpoint_edit_map(
    diffs: Mapping[str, torch.Tensor],
    *,
    base_weights: Optional[Mapping[str, torch.Tensor]] = None,
    quantizer_fn: Optional[Callable[[str, torch.Tensor], torch.Tensor]] = None,
    ratio_margin: float = 1.15,
    max_global_rank: int = 8,
    min_participation_layers: float = 3.0,
    global_energy_flag_thresh: float = 0.05,
    abs_norm_floor: float = 1e-7,
    n_rademacher_draws: int = 3,
    compute_classical_mp: bool = False,
    dither_frac_thresh: float = 0.35,
) -> CheckpointEditMap:
    """Run Invariants 2 + 3 across residual-writing diff matrices to build a CheckpointEditMap.

    When `base_weights` and `quantizer_fn` are supplied, performs Quantization-Aware
    Global Counterfactual Subtraction with 1-step LOO-averaged quantization
    dead-zone debiasing (in a shared all-layer reference frame) and 2nd-order
    two-sided projection:
      1. Estimate LOO shared basis R_loo strictly from layers j != l and apply a
         1-step LOO-averaged quantization dead-zone debiasing correction
         (precomputed in O(L) in a shared all-layer reference frame).
      2. Fit k x k coupling A_fit via (R^T dW W_0^T R)(R^T W_0 W_0^T R + eps I)^{-1},
         then apply a 1-step debiased update against W_cf = Q_l(W_0 + R A_fit R^T W_0).
      3. When the residual flip fraction exceeds `dither_frac_thresh` (heavy
         background noise dithering the quantizer), replace deterministic Q_l(W_glob)
         with a 4-draw antithetic expectation E_z[Q_l(W_glob + z)] matched to the
         observed residual RMS so undithered sawtooth harmonics are not injected.
      4. Apply the 2nd-order two-sided projection
         E_resid = (I - R_deb R_deb^T) E_raw (I - V_glob V_glob^T), where
         V_glob = orth(W_0^T R_deb).
    """
    layer_ids = list(diffs.keys())
    if not layer_ids:
        raise ValueError("diffs must be non-empty")

    use_qa = (base_weights is not None) and (quantizer_fn is not None)
    raw_mps: Dict[str, MPSpikeResult] = {}
    layer_factors: List[torch.Tensor] = []
    active_flags: List[bool] = []
    d_out = int(next(iter(diffs.values())).shape[0])

    for lid in layer_ids:
        dw = diffs[lid].float()
        if dw.shape[0] != d_out:
            raise ValueError(f"All matrices must share residual output dim {d_out}, got {dw.shape} for {lid}")
        rmp = mp_spike_detect(
            dw,
            ratio_margin=ratio_margin,
            abs_norm_floor=abs_norm_floor,
            n_rademacher_draws=n_rademacher_draws,
            compute_classical_mp=compute_classical_mp,
            rademacher_seed=_layer_seed(lid, "rademacher_raw"),
        )
        raw_mps[lid] = rmp
        fro_sq = float(dw.square().sum().item())
        if fro_sq > abs_norm_floor ** 2 and rmp.spike_count > 0:
            k_use = min(16, rmp.spike_count)
            q_sub = min(min(dw.shape), k_use + 12)
            U_lr, S_lr, _ = _svd_lowrank_seeded(dw, q=q_sub, niter=4, seed=_layer_seed(lid, "svd_factor"))
            Uk = U_lr[:, :k_use].double()
            Sk2 = S_lr[:k_use].double() ** 2
            Sk2 = Sk2 / Sk2.sum().clamp(min=1e-30)
            layer_factors.append(Uk * Sk2.sqrt().unsqueeze(0))
            active_flags.append(True)
        else:
            layer_factors.append(torch.zeros((d_out, 0), dtype=torch.float64))
            active_flags.append(False)

    global_basis, global_evals, global_parts = _estimate_shared_basis(
        layer_factors,
        active_flags,
        d_out,
        exclude_idx=None,
        max_global_rank=max_global_rank,
        min_participation_layers=min_participation_layers,
    )

    # Precompute per-layer quantization dead-zone tilt dR_j once in O(L) for
    # 1-step LOO-averaged quantization dead-zone debiasing (in a shared all-layer reference frame)
    R_g_ref: Optional[torch.Tensor] = None
    dR_per_layer: Dict[int, torch.Tensor] = {}
    sum_dR: Optional[torch.Tensor] = None
    if use_qa and global_basis.shape[1] > 0:
        assert base_weights is not None and quantizer_fn is not None
        R_g_ref = global_basis.float()
        k_g = int(R_g_ref.shape[1])
        sum_dR = torch.zeros_like(R_g_ref)
        for j, jlid in enumerate(layer_ids):
            if not active_flags[j] or jlid not in base_weights:
                continue
            w0j = base_weights[jlid].float()
            dwj = diffs[jlid].float()
            RWj = R_g_ref.T @ w0j
            RdWj = R_g_ref.T @ dwj
            gramj = RWj @ RWj.T + 1e-6 * torch.eye(k_g, dtype=torch.float32)
            Aj = torch.linalg.solve(gramj, RWj @ RdWj.T).T
            Zj = Aj @ RWj
            if float(Zj.square().sum().item()) > 1e-12:
                w_cfj = quantizer_fn(jlid, w0j + R_g_ref @ Zj)
                gz = Zj @ Zj.T + 1e-6 * torch.eye(k_g, dtype=torch.float32)
                dR_j = torch.linalg.solve(gz, Zj @ ((w0j + dwj) - w_cfj).T).T
                dR_per_layer[j] = dR_j
                sum_dR = sum_dR + dR_j

    layer_results: List[LayerEditLocalization] = []
    for idx, lid in enumerate(layer_ids):
        dw = diffs[lid].float()
        fro = float(dw.norm().item())
        rmp = raw_mps[lid]

        if fro < abs_norm_floor:
            layer_results.append(
                LayerEditLocalization(
                    layer_id=lid,
                    category="unchanged",
                    dw_fro=fro,
                    global_removed_fro=0.0,
                    global_energy_frac=0.0,
                    global_rank_used=0,
                    residual_fro=fro,
                    raw_mp=rmp,
                    residual_mp=rmp,
                )
            )
            continue

        R_loo, _, _ = _estimate_shared_basis(
            layer_factors,
            active_flags,
            d_out,
            exclude_idx=idx,
            max_global_rank=max_global_rank,
            min_participation_layers=min_participation_layers,
        )

        if R_loo.shape[1] > 0:
            R_f = R_loo.float()
            k = int(R_f.shape[1])

            if use_qa and base_weights is not None and quantizer_fn is not None and lid in base_weights:
                # 1-step LOO-averaged quantization dead-zone debiasing (in a shared all-layer reference frame)
                if R_g_ref is not None and sum_dR is not None and k == R_g_ref.shape[1]:
                    n_other = len(dR_per_layer) - (1 if idx in dR_per_layer else 0)
                    if n_other >= 2:
                        Up, _, Vph = torch.linalg.svd(R_f.T @ R_g_ref)
                        R_aligned = R_f @ (Up @ Vph)
                        dR_loo = (sum_dR - dR_per_layer.get(idx, torch.zeros_like(sum_dR))) / float(n_other)
                        R_f, _ = torch.linalg.qr(R_aligned + dR_loo, mode="reduced")

                lin_proj = R_f @ (R_f.T @ dw)
                global_rem_fro = float(lin_proj.norm().item())
                global_efrac = (global_rem_fro ** 2) / max(fro ** 2, 1e-30)

                w0 = base_weights[lid].float()
                RW = R_f.T @ w0          # [k, d_in]
                RdW = R_f.T @ dw         # [k, d_in]
                gram_rw = RW @ RW.T + 1e-6 * torch.eye(k, dtype=torch.float32)
                A_fit = torch.linalg.solve(gram_rw, RW @ RdW.T).T  # [k, k]
                # 1-step debiased fixed-point update to correct quantization dead-zone attenuation
                w_cf = quantizer_fn(lid, w0 + R_f @ (A_fit @ RW))
                A_fit = A_fit + torch.linalg.solve(gram_rw, RW @ (R_f.T @ ((w0 + dw) - w_cf)).T).T
                w_glob_hat = w0 + R_f @ (A_fit @ RW)
                w_cf_det = quantizer_fn(lid, w_glob_hat)
                e_det = (w0 + dw) - w_cf_det

                # 2nd-order O(sin^2 theta) two-sided projection removes both residual along R_f
                # and first-order subspace-tilt leakage along V_glob = orth(W0^T R_f)
                V_glob, _ = torch.linalg.qr(w0.T @ R_f, mode="reduced")
                dw_resid = e_det - R_f @ (R_f.T @ e_det)
                dw_resid = dw_resid - (dw_resid @ V_glob) @ V_glob.T

                # Adaptive antithetic dithered counterfactual when heavy background noise
                # dithers the quantizer (frac_changed > dither_frac_thresh)
                frac_changed = float((e_det.abs() > 1e-12).float().mean().item())
                if frac_changed > dither_frac_thresh:
                    sigma_res = float(dw_resid.square().mean().sqrt().item())
                    if sigma_res > abs_norm_floor:
                        dith_rng = torch.Generator().manual_seed(_layer_seed(lid, "dither_cf"))
                        w_cf_mc = torch.zeros_like(w_glob_hat)
                        for _ in range(2):
                            z = torch.randn(w0.shape, generator=dith_rng, dtype=torch.float32) * sigma_res
                            w_cf_mc += 0.25 * (quantizer_fn(lid, w_glob_hat + z) + quantizer_fn(lid, w_glob_hat - z))
                        e_mc = (w0 + dw) - w_cf_mc
                        dw_resid = e_mc - R_f @ (R_f.T @ e_mc)
                        dw_resid = dw_resid - (dw_resid @ V_glob) @ V_glob.T
            else:
                lin_proj = R_f @ (R_f.T @ dw)
                global_rem_fro = float(lin_proj.norm().item())
                global_efrac = (global_rem_fro ** 2) / max(fro ** 2, 1e-30)
                dw_resid = dw - lin_proj

            res_mp = mp_spike_detect(
                dw_resid,
                ratio_margin=ratio_margin,
                abs_norm_floor=abs_norm_floor,
                n_rademacher_draws=n_rademacher_draws,
                compute_classical_mp=compute_classical_mp,
                rademacher_seed=_layer_seed(lid, "rademacher_resid"),
            )
        else:
            dw_resid = dw
            global_rem_fro = 0.0
            global_efrac = 0.0
            res_mp = rmp

        has_global = (R_loo.shape[1] > 0) and (global_efrac >= global_energy_flag_thresh) and (rmp.spike_count > 0)
        has_local = res_mp.spike_count > 0

        if has_global and has_local:
            cat = "global_plus_local_edit"
        elif has_local:
            cat = "local_low_rank_edit"
        elif has_global:
            cat = "global_shared_edit"
        else:
            cat = "quantization_bulk_only"

        layer_results.append(
            LayerEditLocalization(
                layer_id=lid,
                category=cat,
                dw_fro=fro,
                global_removed_fro=global_rem_fro,
                global_energy_frac=global_efrac,
                global_rank_used=int(R_loo.shape[1]),
                residual_fro=float(dw_resid.norm().item()),
                raw_mp=rmp,
                residual_mp=res_mp,
            )
        )

    return CheckpointEditMap(
        num_layers=len(layer_ids),
        global_subspace_rank=int(global_basis.shape[1]),
        global_top_sv=[math.sqrt(max(x, 0.0)) for x in global_evals],
        global_participation_layers=global_parts,
        quant_aware_subtraction=use_qa,
        caveat=(
            "Localized geometric/spectral edit map only (NOT a clean/tampered intent verdict). "
            "QAD/QAT checkpoints have no deterministic RTN PTQ grid invariant; spectral localization "
            "separates cross-layer shared edits from layer-local low-rank edits and isotropic/heteroscedastic bulk noise."
        ),
        layers=layer_results,
    )


def edit_map_to_dict(em: CheckpointEditMap) -> dict:
    return asdict(em)


# =============================================================================
# 4. Safetensors Checkpoint Diff Loader & CLI
# =============================================================================

def _resolve_tensor_map(ckpt_path: Path) -> Tuple[Dict[str, Path], Optional[Path]]:
    """Return {tensor_key: shard_path} for a single safetensors file or HuggingFace checkpoint dir."""
    import safetensors

    if ckpt_path.is_file():
        with safetensors.safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            return {k: ckpt_path for k in f.keys()}, ckpt_path.parent

    idx_path = ckpt_path / "model.safetensors.index.json"
    if idx_path.exists():
        weight_map = json.loads(idx_path.read_text())["weight_map"]
        return {k: ckpt_path / v for k, v in weight_map.items()}, ckpt_path

    single = ckpt_path / "model.safetensors"
    if single.exists():
        with safetensors.safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}, ckpt_path

    raise FileNotFoundError(f"No safetensors file or model.safetensors.index.json found at {ckpt_path}")


def load_checkpoint_weight_diffs(
    base_path: Path,
    derived_path: Path,
    patterns: Tuple[str, ...] = ("*self_attn.o_proj.weight", "*linear_attn.out_proj.weight"),
    max_layers: Optional[int] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    """Load matched 2D weight tensors from two checkpoints, auto-dequantizing MXFP8 when *_scale exists.

    Returns (diffs, base_weights, mxfp8_scales_base).
    """
    import safetensors

    base_map, _ = _resolve_tensor_map(base_path)
    der_map, _ = _resolve_tensor_map(derived_path)

    matched_keys = sorted(
        k for k in base_map.keys()
        if k in der_map and any(fnmatch.fnmatch(k, pat) for pat in patterns)
    )
    if max_layers is not None:
        matched_keys = matched_keys[:max_layers]
    if not matched_keys:
        raise ValueError(f"No shared tensors matched patterns={patterns}")

    base_open: Dict[Path, object] = {}
    der_open: Dict[Path, object] = {}
    diffs: Dict[str, torch.Tensor] = {}
    base_weights: Dict[str, torch.Tensor] = {}
    mxfp8_scales: Dict[str, torch.Tensor] = {}

    try:
        for k in matched_keys:
            bp = base_map[k]
            dp = der_map[k]
            if bp not in base_open:
                base_open[bp] = safetensors.safe_open(str(bp), framework="pt", device="cpu")
            if dp not in der_open:
                der_open[dp] = safetensors.safe_open(str(dp), framework="pt", device="cpu")
            tb = base_open[bp].get_tensor(k)
            td = der_open[dp].get_tensor(k)
            scale_k = k + "_scale"
            if tb.dtype == torch.float8_e4m3fn and scale_k in base_map and scale_k in der_map:
                sbp = base_map[scale_k]
                sdp = der_map[scale_k]
                if sbp not in base_open:
                    base_open[sbp] = safetensors.safe_open(str(sbp), framework="pt", device="cpu")
                if sdp not in der_open:
                    der_open[sdp] = safetensors.safe_open(str(sdp), framework="pt", device="cpu")
                sb = base_open[sbp].get_tensor(scale_k)
                sd = der_open[sdp].get_tensor(scale_k)
                wb = dequant_mxfp8(tb, sb)
                wd = dequant_mxfp8(td, sd)
                mxfp8_scales[k] = sb
            else:
                wb = tb.float()
                wd = td.float()
            base_weights[k] = wb
            diffs[k] = wd - wb
    finally:
        base_open.clear()
        der_open.clear()

    return diffs, base_weights, mxfp8_scales


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Localized Spectral Edit Mapping on Quantized Checkpoints (CPU-only)."
    )
    parser.add_argument("--base", type=Path, default=None, help="Base checkpoint dir or .safetensors file")
    parser.add_argument("--derived", type=Path, default=None, help="Derived checkpoint dir or .safetensors file")
    parser.add_argument(
        "--pattern",
        action="append",
        default=None,
        help="Glob pattern(s) for residual-writing weights (default: *self_attn.o_proj.weight, *linear_attn.out_proj.weight)",
    )
    parser.add_argument("--max-layers", type=int, default=None, help="Optional limit on number of matched layers")
    parser.add_argument("--ratio-margin", type=float, default=1.15, help="RMT edge threshold multiplier (default: 1.15)")
    parser.add_argument("--max-global-rank", type=int, default=8, help="Max shared global subspace rank (default: 8)")
    parser.add_argument(
        "--quant-aware",
        action="store_true",
        help="Enable LOO-averaged debiased counterfactual subtraction (MXFP8 or BF16) + 2nd-order two-sided projection",
    )
    parser.add_argument("--classical-mp", action="store_true", help="Also compute exact Gavish-Donoho MP median bulk edge")
    parser.add_argument("--threads", type=int, default=16, help="CPU thread count (default: 16)")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON path to save the edit map")
    parser.add_argument("--self-check", action="store_true", help="Run quick self-check without checkpoints")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    if args.self_check or (args.base is None and args.derived is None):
        med_1 = mp_median(1.0)
        med_half = mp_median(0.5)
        g = torch.Generator().manual_seed(0)
        noise = torch.randn((128, 256), generator=g)
        res = mp_spike_detect(noise, ratio_margin=1.15, compute_classical_mp=True)
        print(
            json.dumps(
                {
                    "self_check": "ok",
                    "mp_median_gamma_1.0": round(med_1, 6),
                    "mp_median_gamma_0.5": round(med_half, 6),
                    "gaussian_null_128x256": {
                        "het_rmt_edge": round(res.het_rmt_edge, 4),
                        "classical_mp_edge": round(res.classical_mp_edge, 4),
                        "max_edge_ratio": round(res.max_edge_ratio, 4),
                        "spike_count": res.spike_count,
                    },
                },
                indent=2,
            )
        )
        return

    if args.base is None or args.derived is None:
        parser.error("Both --base and --derived must be specified (or use --self-check).")

    patterns = tuple(args.pattern) if args.pattern else ("*self_attn.o_proj.weight", "*linear_attn.out_proj.weight")
    diffs, base_w, scales = load_checkpoint_weight_diffs(
        args.base, args.derived, patterns=patterns, max_layers=args.max_layers
    )

    qfn = None
    if args.quant_aware:
        def _quant_fn(lid: str, w_cont: torch.Tensor) -> torch.Tensor:
            if lid in scales:
                wq, _, _ = quantize_mxfp8_rtn(w_cont, group_size=32, fixed_scale_u8=scales[lid])
                return wq
            return w_cont.to(torch.bfloat16).float()
        qfn = _quant_fn

    cmap = build_checkpoint_edit_map(
        diffs,
        base_weights=base_w if qfn is not None else None,
        quantizer_fn=qfn,
        ratio_margin=args.ratio_margin,
        max_global_rank=args.max_global_rank,
        compute_classical_mp=args.classical_mp,
    )
    payload = edit_map_to_dict(cmap)

    cats: Dict[str, int] = {}
    for lr in cmap.layers:
        cats[lr.category] = cats.get(lr.category, 0) + 1
    print(
        f"CheckpointEditMap: {cmap.num_layers} layers | global_rank={cmap.global_subspace_rank} "
        f"| quant_aware={cmap.quant_aware_subtraction} | categories={cats}"
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2))
        print(f"Saved edit map JSON -> {args.out}")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
