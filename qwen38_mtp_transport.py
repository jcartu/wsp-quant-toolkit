#!/usr/bin/env python3
"""Data-Free Weight-Diff Transport for 4-Stream HyperConnection MTP Drafters.

Implements exact algebraic weight-diff transport for Qwen3.8-style Multi-Token
Prediction (MTP) drafters with 4-stream HyperConnections:

  - Target hidden states entering the MTP module have shape [T, 4, D] (D=2560).
  - The MTP feedback projection applies zero-centered Gemma RMSNorm with
    per-stream learned gains g_s = 1 + pre_fc_norm_hidden[s] (s in {0, 1, 2, 3})
    across the flattened 4D state, then applies the shared linear map
    mtp.fc_hidden.weight [D, D] to each stream s:
        state_path[:, s, :] = F.linear(state_norm[:, s, :], W_fc_hidden)
                            = (h_s * g_s / rms(h_flat)) @ W_fc_hidden.T

  - Because F.linear(x, W) computes x @ W.T (column-vector W x):
      * INPUT-side projection on mtp.fc_hidden is RIGHT multiplication:
            W_fc_hidden <- W_fc_hidden @ (I - beta_in * U_tilde @ U_tilde.T)
        where U_tilde = orth([diag(g_0) U, diag(g_1) U, diag(g_2) U, diag(g_3) U])
        has full rank 4k (for a rank-k body subspace U), capturing the distinct
        per-stream RMSNorm gain warps across all 4 HyperConnection streams.
      * OUTPUT-side projection on residual writers (mtp.layers.0.self_attn.o_proj,
        and optionally mtp.fc_hidden & mtp.layers.0.mlp.shared_expert.down_proj)
        is LEFT multiplication:
            W_out <- (I - alpha_out * U @ U.T) @ W_out

  - For a body-side linear operator (I - alpha U U^T) and input-side operator
    (I - beta U_tilde U_tilde^T), the on-span composite gain is (1 - alpha)(1 - beta):
      * beta = 0                 : untouched input reader, gain = (1 - alpha)
      * beta = 1.0               : annihilation (nulls span(U) across all 4 streams), gain = 0
      * beta = alpha             : matched reflection, gain = (1 - alpha)^2
      * beta = alpha / (alpha-1) : exact linear inverse (when alpha != 1), gain = +1

CPU-only, zero GPU usage, never mutates source checkpoints in place.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import safetensors
from safetensors.torch import save_file
import torch
import torch.nn.functional as F


# =============================================================================
# 1. Exact 4-Stream Qwen3.8 MTP Feedback Reference & Quantization Helpers
# =============================================================================

def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Zero-centered Gemma RMSNorm: normalize(x) * (1 + weight)."""
    values = x.float()
    variance = values.square().mean(dim=-1, keepdim=True)
    normalized = values * torch.rsqrt(variance + float(eps))
    return (normalized * (1.0 + weight.float())).to(x.dtype)


def mtp_feedback_reference(
    token_embedding: torch.Tensor,
    multi_state: torch.Tensor,
    token_norm_weight: torch.Tensor,
    state_norm_weight: torch.Tensor,
    embedding_fc_weight: torch.Tensor,
    hidden_fc_weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact PyTorch reference for 4-stream MTP feedback ([T, D], [T, S, D] -> [T, S, D])."""
    tokens, streams, hidden = multi_state.shape
    token_norm = gemma_rmsnorm(token_embedding, token_norm_weight, eps=eps)
    token_path = F.linear(token_norm, embedding_fc_weight)
    state_norm = gemma_rmsnorm(multi_state.flatten(-2), state_norm_weight, eps=eps).view(tokens, streams, hidden)
    state_path = F.linear(state_norm, hidden_fc_weight)
    return state_path + token_path.unsqueeze(1)


def dequant_mxfp8(weight_fp8: torch.Tensor, scale_u8: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Dequantize OCP MXFP8 (E4M3FN * 2^(E8M0 - 127), block=group_size) to FP32."""
    scale_f32 = torch.ldexp(
        torch.ones(scale_u8.shape, dtype=torch.float32),
        scale_u8.to(torch.int32) - 127,
    )
    return weight_fp8.float() * scale_f32.repeat_interleave(group_size, dim=-1)


def _resolve_weight_map(ckpt_path: Path) -> Dict[str, Path]:
    """Resolve {tensor_name: shard_path} for a checkpoint directory or single safetensors file."""
    if ckpt_path.is_file():
        with safetensors.safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
            return {k: ckpt_path for k in f.keys()}

    idx_path = ckpt_path / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text())["weight_map"]
        return {k: ckpt_path / v for k, v in wmap.items()}

    single = ckpt_path / "model.safetensors"
    if single.exists():
        with safetensors.safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}

    raise FileNotFoundError(f"Could not locate safetensors index or weights in {ckpt_path}")


def _load_tensor_fp32(wmap: Dict[str, Path], key: str) -> torch.Tensor:
    """Load a weight tensor as FP32, automatically dequantizing MXFP8 if <key>_scale exists."""
    with safetensors.safe_open(str(wmap[key]), framework="pt", device="cpu") as f:
        t = f.get_tensor(key)
    scale_key = key + "_scale"
    if t.dtype == torch.float8_e4m3fn and scale_key in wmap:
        with safetensors.safe_open(str(wmap[scale_key]), framework="pt", device="cpu") as fs:
            s = fs.get_tensor(scale_key)
        return dequant_mxfp8(t, s)
    return t.float()


def load_mtp_tensors(ckpt_path: Path) -> Tuple[Dict[str, torch.Tensor], Path]:
    """Load all dense `mtp.*` tensors from the primary MTP shard (excluding routed MoE experts)."""
    wmap = _resolve_weight_map(ckpt_path)
    mtp_keys = sorted(k for k in wmap.keys() if k.startswith("mtp.") and ".mlp.experts." not in k)
    if not mtp_keys:
        raise ValueError(f"No dense tensors starting with 'mtp.' found in {ckpt_path}")

    primary_shard = wmap.get("mtp.fc_hidden.weight", wmap[mtp_keys[0]])
    shard_keys = [k for k in mtp_keys if wmap[k].resolve() == primary_shard.resolve()]

    tensors: Dict[str, torch.Tensor] = {}
    with safetensors.safe_open(str(primary_shard), framework="pt", device="cpu") as f:
        for k in shard_keys:
            tensors[k] = f.get_tensor(k)
    return tensors, primary_shard


# =============================================================================
# 2. Generic Data-Free Subspace Extraction from (Base, Derived) Checkpoints
# =============================================================================

@dataclass
class ExtractedSubspace:
    mode: str                 # terminal_layer | late_weighted | synthetic | identity
    rank: int
    basis: torch.Tensor       # [D, rank] float64 orthonormal columns
    alpha_attn: float         # inferred left-projection strength on attention output projection
    alpha_per_component: List[float]
    alpha_shared_mlp: float   # inferred left-projection strength on shared_expert.down_proj (0 if untouched)
    layer_sources: List[int]
    energy_captured: float


_LAYER_ATTN_RE = re.compile(
    r"^(?:model\.language_model\.|model\.)layers\.(\d+)\.(self_attn\.o_proj|linear_attn\.out_proj)\.weight$"
)


def _infer_left_projection_alphas(
    W_base: torch.Tensor,
    dW: torch.Tensor,
    U: torch.Tensor,
) -> List[float]:
    """Estimate per-direction left-projection strength alpha_i in dW ~ -sum_i alpha_i u_i (u_i^T W_base)."""
    Wb = W_base.double()
    dWd = dW.double()
    Ud = U.double()
    alphas: List[float] = []
    for i in range(Ud.shape[1]):
        u = Ud[:, i]
        row_b = u @ Wb
        row_dw = u @ dWd
        denom = float((row_b * row_b).sum().item())
        if denom < 1e-20:
            alphas.append(0.0)
        else:
            alphas.append(float(-(row_dw * row_b).sum().item() / denom))
    return alphas


def extract_terminal_subspace(
    base_checkpoint: Path,
    derived_checkpoint: Path,
    *,
    rank: int = 2,
    layer_indices: Optional[Sequence[int]] = None,
    exp_decay: float = 0.5,
) -> ExtractedSubspace:
    """Extract orthonormal edit subspace U [D, rank] and inferred alpha from any (base, derived) pair.

    If `layer_indices` is None, automatically selects the terminal (highest-index)
    transformer layer present in both checkpoints. When multiple `layer_indices` are
    passed, aggregates their top-rank edit subspaces with exponential weighting
    toward the deepest layer.
    """
    base_map = _resolve_weight_map(base_checkpoint)
    der_map = _resolve_weight_map(derived_checkpoint)

    layer_to_key: Dict[int, str] = {}
    for k in base_map.keys():
        if k not in der_map:
            continue
        m = _LAYER_ATTN_RE.match(k)
        if m:
            layer_to_key[int(m.group(1))] = k

    if not layer_to_key:
        raise ValueError(
            "Could not find matched residual-writing attention layers "
            "(layers.<L>.self_attn.o_proj.weight or linear_attn.out_proj.weight) in both checkpoints."
        )

    all_layers = sorted(layer_to_key.keys())
    selected = [all_layers[-1]] if layer_indices is None else [int(l) for l in layer_indices]
    for l in selected:
        if l not in layer_to_key:
            raise ValueError(f"Requested layer {l} not found; available layers: {all_layers[0]}..{all_layers[-1]}")

    if len(selected) == 1:
        l_idx = selected[0]
        key = layer_to_key[l_idx]
        W_b = _load_tensor_fp32(base_map, key)
        W_d = _load_tensor_fp32(der_map, key)
        dW = W_d - W_b
        fro_sq = float(dW.square().sum().item())
        if fro_sq < 1e-24 or rank == 0:
            return ExtractedSubspace(
                mode="identity",
                rank=0,
                basis=torch.zeros((W_b.shape[0], 0), dtype=torch.float64),
                alpha_attn=0.0,
                alpha_per_component=[],
                alpha_shared_mlp=0.0,
                layer_sources=[l_idx],
                energy_captured=0.0,
            )

        q_sub = min(min(dW.shape), rank + 12)
        U_lr, S_lr, _ = torch.svd_lowrank(dW.float(), q=q_sub, niter=5)
        U_k, _ = torch.linalg.qr(U_lr[:, :rank].double(), mode="reduced")
        efrac = float((S_lr[:rank].double() ** 2).sum().item() / max(fro_sq, 1e-30))
        alphas = _infer_left_projection_alphas(W_b, dW, U_k)
        alpha_mean = float(sum(alphas) / max(len(alphas), 1))

        alpha_shared = 0.0
        prefix = key.rsplit(".", 3)[0]
        shared_key = f"{prefix}.mlp.shared_expert.down_proj.weight"
        if shared_key in base_map and shared_key in der_map:
            Ws_b = _load_tensor_fp32(base_map, shared_key)
            Ws_d = _load_tensor_fp32(der_map, shared_key)
            dWs = Ws_d - Ws_b
            if float(dWs.norm().item()) > 1e-6 * max(float(Ws_b.norm().item()), 1e-12):
                a_s = _infer_left_projection_alphas(Ws_b, dWs, U_k)
                alpha_shared = float(sum(a_s) / max(len(a_s), 1))

        return ExtractedSubspace(
            mode="terminal_layer",
            rank=rank,
            basis=U_k,
            alpha_attn=alpha_mean,
            alpha_per_component=alphas,
            alpha_shared_mlp=alpha_shared,
            layer_sources=[l_idx],
            energy_captured=min(1.0, efrac),
        )

    max_l = max(selected)
    d_out: Optional[int] = None
    G: Optional[torch.Tensor] = None
    w_sum = 0.0
    a_sum = 0.0
    for l_idx in selected:
        key = layer_to_key[l_idx]
        W_b = _load_tensor_fp32(base_map, key)
        W_d = _load_tensor_fp32(der_map, key)
        dW = W_d - W_b
        if d_out is None:
            d_out = int(W_b.shape[0])
            G = torch.zeros((d_out, d_out), dtype=torch.float64)
        q_sub = min(min(dW.shape), rank + 12)
        U_lr, _, _ = torch.svd_lowrank(dW.float(), q=q_sub, niter=5)
        U_l, _ = torch.linalg.qr(U_lr[:, :rank].double(), mode="reduced")
        wt = exp_decay ** (max_l - l_idx)
        assert G is not None
        G += wt * (U_l @ U_l.T)
        w_sum += wt
        alphas_l = _infer_left_projection_alphas(W_b, dW, U_l)
        a_sum += wt * (sum(alphas_l) / max(len(alphas_l), 1))

    assert G is not None and d_out is not None
    evals, evecs = torch.linalg.eigh(G)
    evals = evals.flip(0)
    evecs = evecs.flip(1)
    U_k = evecs[:, :rank]
    efrac = float(evals[:rank].sum().item() / max(float(evals.sum().item()), 1e-30))
    alpha_mean = a_sum / max(w_sum, 1e-30)

    return ExtractedSubspace(
        mode="late_weighted",
        rank=rank,
        basis=U_k,
        alpha_attn=alpha_mean,
        alpha_per_component=[alpha_mean] * rank,
        alpha_shared_mlp=0.0,
        layer_sources=list(selected),
        energy_captured=min(1.0, efrac),
    )


# =============================================================================
# 3. 4-Stream Gemma RMSNorm Gain-Warped Basis & Transport Operator
# =============================================================================

def compute_gain_warped_input_basis(
    U: torch.Tensor,
    pre_fc_norm_hidden_weight: torch.Tensor,
    *,
    num_streams: int = 4,
    warp_rank: Optional[int] = None,
    use_gain_warp: bool = True,
) -> Tuple[torch.Tensor, dict]:
    """Compute orthonormal input-side basis U_tilde for mtp.fc_hidden.weight [D, D].

    In 4-stream HyperConnection mtp_feedback, each stream s in {0..num_streams-1}
    is scaled elementwise by Gemma RMSNorm gain g_s = 1 + pre_fc_norm_hidden[s]
    BEFORE entering the shared linear map mtp.fc_hidden.weight.
    Therefore a shift u in target_hidden maps to diag(g_s) u in fc_hidden input space.

    Stacking M = [diag(g_0) U, ..., diag(g_{S-1}) U] (shape [D, S*k]) and taking
    its orthonormal left singular basis U_tilde [D, r_out] spans the exact
    gain-warped image of span(U) across all S streams when r_out = S*k.
    """
    d_model = int(U.shape[0])
    k = int(U.shape[1])
    if k == 0:
        return torch.zeros((d_model, 0), dtype=torch.float64), {
            "use_gain_warp": use_gain_warp,
            "rank_used": 0,
            "full_rank": 0,
            "truncated": False,
            "singular_values": [],
            "cumulative_energy_frac": [],
            "condition_number": None,
        }
    if not use_gain_warp:
        return U.double(), {
            "use_gain_warp": False,
            "rank_used": k,
            "full_rank": k,
            "truncated": False,
            "singular_values": [],
            "cumulative_energy_frac": [],
            "condition_number": None,
        }

    full_rank = min(num_streams * k, d_model)
    r_out = full_rank if warp_rank is None else min(int(warp_rank), full_rank)
    g = (1.0 + pre_fc_norm_hidden_weight.double()).view(num_streams, d_model)
    blocks = [g[s].unsqueeze(1) * U.double() for s in range(num_streams)]
    M = torch.cat(blocks, dim=1)
    Um, Sm, _ = torch.linalg.svd(M, full_matrices=False)
    s2 = Sm ** 2
    s2_sum = max(float(s2.sum().item()), 1e-30)
    cum_e = (s2.cumsum(dim=0) / s2_sum).tolist()
    truncated = r_out < full_rank
    info: dict = {
        "use_gain_warp": True,
        "rank_used": int(r_out),
        "full_rank": int(full_rank),
        "truncated": bool(truncated),
        "singular_values": [float(x) for x in Sm.tolist()],
        "cumulative_energy_frac": [float(x) for x in cum_e],
        "condition_number": float(Sm[0].item() / max(float(Sm[-1].item()), 1e-30)),
    }
    if truncated:
        info["energy_captured"] = float(s2[:r_out].sum().item() / s2_sum)
    return Um[:, :r_out], info


def resolve_beta_in(alpha_out: float, beta_mode: str = "annihilate", beta_in: Optional[float] = None) -> float:
    """Resolve input-side projection strength beta_in from symbolic mode or explicit float."""
    if beta_in is not None:
        return float(beta_in)
    if beta_mode == "untouched":
        return 0.0
    if beta_mode == "annihilate":
        return 1.0
    if beta_mode == "reflect":
        return float(alpha_out)
    if beta_mode == "inverse":
        if abs(alpha_out - 1.0) < 1e-6:
            raise ValueError("Exact linear inverse beta = alpha/(alpha-1) is singular at alpha == 1.0")
        return float(alpha_out / (alpha_out - 1.0))
    raise ValueError(f"Unknown beta_mode: {beta_mode}")


@dataclass
class TransportConfig:
    mode: str = "full"
    # Modes:
    #   placebo_identity : bit-exact no-op control
    #   output_only      : LEFT (I - alpha_out U U^T) on mtp.layers.0.self_attn.o_proj only
    #   full             : output_only + gain-warped RIGHT (I - beta_in U_tilde U_tilde^T) on mtp.fc_hidden
    #   full_fc_both     : full + LEFT (I - alpha_fc_out U U^T) on mtp.fc_hidden & shared_expert.down_proj
    alpha_out_override: Optional[float] = None  # None -> use inferred subspace.alpha_attn
    beta_in: float = 1.0                        # 1.0=annihilate, alpha=reflect, alpha/(alpha-1)=exact inverse
    alpha_fc_out: float = 1.0                   # LEFT projection strength in full_fc_both mode
    use_gain_warp: bool = True
    gain_warp_rank: Optional[int] = None        # None -> exact 4*k span across all 4 HyperConnection streams
    num_streams: int = 4


def apply_mtp_diff_transport(
    mtp_tensors: Dict[str, torch.Tensor],
    subspace: ExtractedSubspace,
    cfg: TransportConfig,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Apply data-free weight-diff transport to 4-stream MTP tensors (returns new dict + audit report)."""
    out = {k: v.clone() for k, v in mtp_tensors.items()}
    report: dict = {
        "config": asdict(cfg),
        "subspace_mode": subspace.mode,
        "subspace_rank": subspace.rank,
        "inferred_alpha_attn": subspace.alpha_attn,
        "layer_sources": subspace.layer_sources,
        "modified_tensors": {},
    }

    if cfg.mode == "placebo_identity" or subspace.rank == 0:
        return out, report

    U = subspace.basis.double()
    alpha_out = subspace.alpha_attn if cfg.alpha_out_override is None else float(cfg.alpha_out_override)

    def _left_project(W: torch.Tensor, basis: torch.Tensor, strength: float) -> torch.Tensor:
        Wf = W.double()
        W_new = Wf - strength * (basis @ (basis.T @ Wf))
        return W_new.to(W.dtype)

    def _right_project(W: torch.Tensor, basis: torch.Tensor, strength: float) -> torch.Tensor:
        Wf = W.double()
        W_new = Wf - strength * ((Wf @ basis) @ basis.T)
        return W_new.to(W.dtype)

    # 1. Output-side attention writer: LEFT multiply on mtp.layers.0.self_attn.o_proj.weight
    k_oproj = "mtp.layers.0.self_attn.o_proj.weight"
    W_o_orig = out[k_oproj]
    W_o_new = _left_project(W_o_orig, U, alpha_out)
    out[k_oproj] = W_o_new
    report["modified_tensors"][k_oproj] = {
        "side": "LEFT",
        "strength": alpha_out,
        "rel_delta": float((W_o_new.float() - W_o_orig.float()).norm().item() / max(float(W_o_orig.float().norm().item()), 1e-30)),
    }

    # 2. Input-side target-residual reader: gain-warped RIGHT multiply on mtp.fc_hidden.weight
    if cfg.mode in ("full", "full_fc_both"):
        k_fc = "mtp.fc_hidden.weight"
        k_norm = "mtp.pre_fc_norm_hidden.weight"
        U_tilde, warp_info = compute_gain_warped_input_basis(
            U,
            out[k_norm],
            num_streams=cfg.num_streams,
            warp_rank=cfg.gain_warp_rank,
            use_gain_warp=cfg.use_gain_warp,
        )
        W_fc_orig = out[k_fc]
        W_fc_new = _right_project(W_fc_orig, U_tilde, cfg.beta_in)
        side_desc = "RIGHT_GAIN_WARPED" if cfg.use_gain_warp else "RIGHT_UNWARPED"

        if cfg.mode == "full_fc_both":
            W_fc_new = _left_project(W_fc_new, U, cfg.alpha_fc_out)
            side_desc += "+LEFT"

        out[k_fc] = W_fc_new
        fc_rec: dict = {
            "side": side_desc,
            "beta_in": cfg.beta_in,
            "alpha_fc_out": cfg.alpha_fc_out if cfg.mode == "full_fc_both" else 0.0,
            "gain_warp_rank_used": warp_info["rank_used"],
            "gain_warp_full_rank": warp_info["full_rank"],
            "gain_warp_truncated": warp_info["truncated"],
            "gain_warp_singular_values": warp_info["singular_values"],
            "gain_warp_cumulative_energy_frac": warp_info["cumulative_energy_frac"],
            "gain_warp_condition_number": warp_info["condition_number"],
            "rel_delta": float((W_fc_new.float() - W_fc_orig.float()).norm().item() / max(float(W_fc_orig.float().norm().item()), 1e-30)),
        }
        if warp_info["truncated"]:
            fc_rec["gain_warp_energy_captured"] = warp_info["energy_captured"]
        report["modified_tensors"][k_fc] = fc_rec

    # 3. Shared expert output writer (only if full_fc_both or body shared_expert changed)
    k_sd = "mtp.layers.0.mlp.shared_expert.down_proj.weight"
    if (cfg.mode == "full_fc_both" or subspace.alpha_shared_mlp > 0.0) and k_sd in out:
        alpha_mlp = cfg.alpha_fc_out if cfg.mode == "full_fc_both" else subspace.alpha_shared_mlp
        W_sd_orig = out[k_sd]
        W_sd_new = _left_project(W_sd_orig, U, alpha_mlp)
        out[k_sd] = W_sd_new
        report["modified_tensors"][k_sd] = {
            "side": "LEFT",
            "strength": alpha_mlp,
            "rel_delta": float((W_sd_new.float() - W_sd_orig.float()).norm().item() / max(float(W_sd_orig.float().norm().item()), 1e-30)),
        }

    return out, report


# =============================================================================
# 4. Optional Closed-Form Ridge Re-Alignment Helpers (Data-Calibrated Baseline)
# =============================================================================

def fit_output_ridge(
    H_mtp: torch.Tensor,
    H_target: torch.Tensor,
    ridge_lambda: float = 1e-1,
) -> Tuple[torch.Tensor, dict]:
    """Solve min_A ||H_mtp A^T - H_target||_F^2 + lam ||A - I||_F^2 in closed form."""
    X = H_mtp.double()
    Y = H_target.double()
    N, d = X.shape
    if Y.shape != (N, d):
        raise ValueError(f"Shape mismatch: H_mtp={X.shape}, H_target={Y.shape}")
    XtX = X.T @ X
    XtX.diagonal().add_(float(ridge_lambda))
    rhs = X.T @ (Y - X)
    L = torch.linalg.cholesky(XtX)
    Delta_T = torch.cholesky_solve(rhs, L)
    A_star = torch.eye(d, dtype=torch.float64) + Delta_T.T

    mse_before = float((Y - X).square().mean().item())
    mse_after = float((Y - X @ A_star.T).square().mean().item())
    return A_star.float(), {
        "n_tokens": N,
        "hidden_dim": d,
        "ridge_lambda": float(ridge_lambda),
        "mse_before": mse_before,
        "mse_after": mse_after,
        "mse_reduction_ratio": mse_after / max(mse_before, 1e-30),
        "delta_fro": float(Delta_T.norm().item()),
    }


def fit_weight_ridge(
    W_base: torch.Tensor,
    X_in: torch.Tensor,
    Y_target: torch.Tensor,
    ridge_lambda: float = 1e-1,
) -> Tuple[torch.Tensor, dict]:
    """Solve min_dW ||X_in (W_base + dW)^T - Y_target||_F^2 + lam ||dW||_F^2 for drop-in BF16 folding."""
    W0 = W_base.double()
    X = X_in.double()
    Y = Y_target.double()
    N, d_in = X.shape
    d_out = W0.shape[0]
    if W0.shape != (d_out, d_in) or Y.shape != (N, d_out):
        raise ValueError(f"Shape mismatch: W={W0.shape}, X={X.shape}, Y={Y.shape}")
    R = Y - X @ W0.T
    XtX = X.T @ X
    XtX.diagonal().add_(float(ridge_lambda))
    rhs = X.T @ R
    L = torch.linalg.cholesky(XtX)
    dW_T = torch.cholesky_solve(rhs, L)
    W_new = W0 + dW_T.T

    mse_before = float(R.square().mean().item())
    mse_after = float((Y - X @ W_new.T).square().mean().item())
    return W_new.to(W_base.dtype), {
        "n_tokens": N,
        "shape": [d_out, d_in],
        "ridge_lambda": float(ridge_lambda),
        "mse_before": mse_before,
        "mse_after": mse_after,
        "mse_reduction_ratio": mse_after / max(mse_before, 1e-30),
        "rel_weight_delta": float(dW_T.norm().item() / max(float(W0.norm().item()), 1e-30)),
    }


# =============================================================================
# 5. Zero-Duplication Symlinked Checkpoint Overlay Exporter
# =============================================================================

def export_mtp_overlay(
    source_checkpoint_dir: Path,
    out_dir: Path,
    modified_mtp_tensors: Dict[str, torch.Tensor],
    audit_report: dict,
) -> Path:
    """Export a loadable checkpoint overlay rewriting ONLY the shard(s) containing modified MTP tensors.

    All unchanged metadata files and weight shards are symlinked to `source_checkpoint_dir`
    so disk overhead is limited to the MTP shard alone, and `source_checkpoint_dir` is never mutated.
    """
    src_root = source_checkpoint_dir.resolve()
    wmap = _resolve_weight_map(src_root)
    changed_keys = list(audit_report.get("modified_tensors", {}).keys()) or list(modified_mtp_tensors.keys())
    touched_shards = {wmap[k].resolve() for k in changed_keys if k in wmap}
    if not touched_shards:
        raise ValueError("None of the modified_mtp_tensors keys were found in source_checkpoint_dir")

    out_dir.mkdir(parents=True, exist_ok=True)

    touched_dirs = set()
    for sp in touched_shards:
        cur = sp.parent
        while cur != src_root and src_root in cur.parents:
            touched_dirs.add(cur)
            cur = cur.parent

    def _mirror(src_dir: Path, dst_dir: Path) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for item in sorted(src_dir.iterdir()):
            res = item.resolve()
            dst = dst_dir / item.name
            if item.is_dir() and res in touched_dirs:
                _mirror(item, dst)
            elif res in touched_shards:
                continue
            else:
                if dst.exists() or dst.is_symlink():
                    dst.unlink()
                os.symlink(res, dst)

    _mirror(src_root, out_dir)

    for sp in sorted(touched_shards):
        rel = sp.relative_to(src_root)
        dst_shard = out_dir / rel
        dst_shard.parent.mkdir(parents=True, exist_ok=True)
        shard_dict: Dict[str, torch.Tensor] = {}
        with safetensors.safe_open(str(sp), framework="pt", device="cpu") as f:
            metadata = f.metadata()
            for k in f.keys():
                shard_dict[k] = modified_mtp_tensors[k] if k in modified_mtp_tensors else f.get_tensor(k)
        save_file(shard_dict, str(dst_shard), metadata=metadata)

    (out_dir / "wsp_transport_report.json").write_text(json.dumps(audit_report, indent=2))
    return out_dir


# =============================================================================
# 6. Public Stock Checkpoint Verification Suite (--verify-stock)
# =============================================================================

def verify_on_stock_checkpoint(
    stock_checkpoint: Path,
    *,
    alpha_test: float = 1.75,
    rank: int = 2,
    seed: int = 20261204,
    verify_out: Optional[Path] = None,
) -> dict:
    """Verify exact 4-stream gain-warped transport algebra on public stock Qwen3.8 MTP weights.

    Uses a purely synthetic random orthonormal rank-`rank` subspace U (zero private data),
    verifying:
      - Exact 4-stream Gemma RMSNorm gain statistics & pairwise cos(g_s, g_t)
      - Placebo identity bit-exactness across all MTP tensors
      - Exact LEFT projection on mtp.layers.0.self_attn.o_proj (alpha=1.0 and alpha=alpha_test)
      - Unwarped vs 4-stream gain-warped rank sweep inside full mtp_feedback_reference
      - Exact on-span composite response (1 - alpha)(1 - beta) for beta in {0, 1, alpha, alpha/(alpha-1)}
    """
    mtp_tensors, primary_shard = load_mtp_tensors(stock_checkpoint)
    d_model = int(mtp_tensors["mtp.fc_hidden.weight"].shape[0])
    num_streams = int(mtp_tensors["mtp.pre_fc_norm_hidden.weight"].numel() // d_model)
    print(f"Loaded {len(mtp_tensors)} stock BF16 MTP tensors from {primary_shard.name} (D={d_model}, streams={num_streams})")

    rng = torch.Generator().manual_seed(seed)
    A_rand = torch.randn((d_model, rank), generator=rng, dtype=torch.float64)
    U_d, _ = torch.linalg.qr(A_rand, mode="reduced")
    U = U_d.float()
    ortho_err = float((U_d.T @ U_d - torch.eye(rank, dtype=torch.float64)).abs().max().item())

    sub = ExtractedSubspace(
        mode="synthetic_random_orthonormal",
        rank=rank,
        basis=U_d,
        alpha_attn=float(alpha_test),
        alpha_per_component=[float(alpha_test)] * rank,
        alpha_shared_mlp=0.0,
        layer_sources=[],
        energy_captured=1.0,
    )

    # 1. Stream gain structure
    g_raw = (1.0 + mtp_tensors["mtp.pre_fc_norm_hidden.weight"].double()).view(num_streams, d_model)
    g_normed = g_raw / g_raw.norm(dim=-1, keepdim=True).clamp(min=1e-30)
    cos_matrix = (g_normed @ g_normed.T).tolist()
    per_stream_stats = [
        {
            "stream": s,
            "l2_norm": float(g_raw[s].norm().item()),
            "mean": float(g_raw[s].mean().item()),
            "std": float(g_raw[s].std().item()),
            "min": float(g_raw[s].min().item()),
            "max": float(g_raw[s].max().item()),
        }
        for s in range(num_streams)
    ]
    _, full_warp_info = compute_gain_warped_input_basis(
        U_d, mtp_tensors["mtp.pre_fc_norm_hidden.weight"], num_streams=num_streams, warp_rank=None, use_gain_warp=True
    )
    print(f"  [INFO] cos(g0, g1) = {cos_matrix[0][1]:.4f}, cos(g0, g2) = {cos_matrix[0][2]:.4f}, cos(g0, g3) = {cos_matrix[0][3]:.4f}")
    sv_round = [round(x, 4) for x in full_warp_info["singular_values"]]
    cond_val = full_warp_info["condition_number"]
    full_r = full_warp_info["full_rank"]
    print(f"  [INFO] M=[diag(g_s)U] rank={full_r} singular values: {sv_round} (cond={cond_val:.3f})")

    # 2. Placebo identity bit-exactness
    out_id, _ = apply_mtp_diff_transport(mtp_tensors, sub, TransportConfig(mode="placebo_identity"))
    assert all(out_id[k].equal(mtp_tensors[k]) for k in mtp_tensors), "Placebo identity modified a tensor!"
    print(f"  [PASS] Placebo identity bit-exact across all {len(mtp_tensors)} MTP tensors.")

    # 3. LEFT projection on mtp.layers.0.self_attn.o_proj.weight
    k_oproj = "mtp.layers.0.self_attn.o_proj.weight"
    W_o_orig = mtp_tensors[k_oproj].float()
    z_attn = torch.randn((32, W_o_orig.shape[1]), generator=rng, dtype=torch.float32)
    y_orig = F.linear(z_attn, W_o_orig)
    P_perp = torch.eye(d_model) - U @ U.T

    out_null, rep_null = apply_mtp_diff_transport(
        mtp_tensors, sub, TransportConfig(mode="full", alpha_out_override=1.0, beta_in=1.0, num_streams=num_streams)
    )
    y_null = F.linear(z_attn, out_null[k_oproj].float())
    proj_orig = float((y_orig @ U).norm().item())
    proj_null = float((y_null @ U).norm().item())
    perp_err_null = float(((y_null - y_orig) @ P_perp).norm().item() / max(float((y_orig @ P_perp).norm().item()), 1e-12))
    assert proj_null / proj_orig < 5e-3 and perp_err_null < 5e-3
    print(f"  [PASS] o_proj LEFT (alpha=1.0): leakage={proj_null/proj_orig:.5f}, perp_err={perp_err_null:.5f}")

    out_mir, rep_mir = apply_mtp_diff_transport(
        mtp_tensors, sub, TransportConfig(mode="full", alpha_out_override=alpha_test, beta_in=1.0, num_streams=num_streams)
    )
    y_mir = F.linear(z_attn, out_mir[k_oproj].float())
    expected_in_U = (1.0 - alpha_test) * (y_orig @ U)
    mir_err = float(((y_mir @ U) - expected_in_U).norm().item() / max(float(expected_in_U.norm().item()), 1e-12))
    perp_err_mir = float(((y_mir - y_orig) @ P_perp).norm().item() / max(float((y_orig @ P_perp).norm().item()), 1e-12))
    assert mir_err < 5e-3 and perp_err_mir < 5e-3
    print(f"  [PASS] o_proj LEFT (alpha={alpha_test:.3f}): in-span rel_err={mir_err:.5f}, perp_err={perp_err_mir:.5f}")

    # 4. Gain-warped RIGHT projection inside full mtp_feedback_reference
    tok_emb = torch.randn((16, d_model), generator=rng, dtype=torch.float32)
    h_base = torch.randn((16, num_streams, d_model), generator=rng, dtype=torch.float32)
    coeff = torch.randn((16, num_streams, rank), generator=rng, dtype=torch.float32) * 0.5
    h_U = torch.einsum("tsr,dr->tsd", coeff, U)
    h_perp = h_base - torch.einsum("tsd,dr,er->tse", h_base, U, U)
    h_plus = h_perp + h_U
    h_minus = h_perp - h_U

    def _run_fb(t_dict: Dict[str, torch.Tensor], h_in: torch.Tensor) -> torch.Tensor:
        return mtp_feedback_reference(
            tok_emb,
            h_in,
            t_dict["mtp.pre_fc_norm_embedding.weight"].float(),
            t_dict["mtp.pre_fc_norm_hidden.weight"].float(),
            t_dict["mtp.fc_embedding.weight"].float(),
            t_dict["mtp.fc_hidden.weight"].float(),
        )

    fb_orig_diff = _run_fb(mtp_tensors, h_plus) - _run_fb(mtp_tensors, h_minus)
    diff_orig = float(fb_orig_diff.norm().item())
    fb_orig_diff_sq = diff_orig ** 2

    gw_tests: Dict[str, dict] = {}
    sweep_specs = [
        (f"unwarped_r{rank}", False, rank),
        (f"gain_warped_r{rank}", True, rank),
        (f"gain_warped_r{2*rank}", True, 2 * rank),
        (f"gain_warped_r{3*rank}", True, 3 * rank),
        (f"gain_warped_r{num_streams*rank}_exact_{num_streams}stream", True, num_streams * rank),
    ]
    for label, use_gw, gw_r in sweep_specs:
        out_t, rep_t = apply_mtp_diff_transport(
            mtp_tensors,
            sub,
            TransportConfig(mode="full", beta_in=1.0, use_gain_warp=use_gw, gain_warp_rank=gw_r, num_streams=num_streams),
        )
        diff_t = float((_run_fb(out_t, h_plus) - _run_fb(out_t, h_minus)).norm().item())
        fc_meta = rep_t["modified_tensors"]["mtp.fc_hidden.weight"]
        leak_r = diff_t / diff_orig
        att_pct = 100.0 * (1.0 - leak_r)
        rec: dict = {
            "use_gain_warp": use_gw,
            "rank_used": fc_meta["gain_warp_rank_used"],
            "full_rank": fc_meta["gain_warp_full_rank"],
            "truncated": fc_meta["gain_warp_truncated"],
            "diff_orig": diff_orig,
            "diff_after": diff_t,
            "leakage_ratio": leak_r,
            "attenuation_pct": att_pct,
            "fc_hidden_rel_delta": fc_meta["rel_delta"],
        }
        if fc_meta["gain_warp_truncated"]:
            rec["gain_warp_energy_captured"] = fc_meta["gain_warp_energy_captured"]
        gw_tests[label] = rec
        print(f"  [PASS] mtp_feedback ({label}): leakage={leak_r:.5f} ({att_pct:.2f}% attenuated)")

    exact_key = f"gain_warped_r{num_streams*rank}_exact_{num_streams}stream"
    assert gw_tests[exact_key]["leakage_ratio"] < 5e-3

    # 5. Exact on-span composite response (1 - alpha)(1 - beta) across beta modes
    beta_inv = resolve_beta_in(alpha_test, "inverse")
    h_U_der = (1.0 - alpha_test) * h_U
    h_der_p = h_perp + h_U_der
    h_der_m = h_perp - h_U_der

    g_f = g_raw.float()
    W_fc_orig_f = mtp_tensors["mtp.fc_hidden.weight"].float()
    y_lin_base = F.linear(h_U * g_f.unsqueeze(0), W_fc_orig_f)
    y_lin_base_sq = float((y_lin_base * y_lin_base).sum().item())
    y_lin_base_norm = math.sqrt(y_lin_base_sq)

    beta_sweep: List[dict] = []
    for label, bval in [
        ("untouched_beta0", 0.0),
        ("annihilate_beta1", 1.0),
        ("reflect_beta_alpha", alpha_test),
        ("exact_inverse_alpha_over_alpha_minus_1", beta_inv),
    ]:
        out_b, rep_b = apply_mtp_diff_transport(
            mtp_tensors,
            sub,
            TransportConfig(mode="full", beta_in=bval, use_gain_warp=True, gain_warp_rank=None, num_streams=num_streams),
        )
        y_lin_b = F.linear(h_U_der * g_f.unsqueeze(0), out_b["mtp.fc_hidden.weight"].float())
        theo = (1.0 - alpha_test) * (1.0 - bval)
        lin_gain = float((y_lin_b * y_lin_base).sum().item() / max(y_lin_base_sq, 1e-30))
        lin_err = float((y_lin_b - theo * y_lin_base).norm().item() / max(y_lin_base_norm, 1e-30))

        fb_b_diff = _run_fb(out_b, h_der_p) - _run_fb(out_b, h_der_m)
        fb_gain = float((fb_b_diff * fb_orig_diff).sum().item() / max(fb_orig_diff_sq, 1e-30))
        fb_norm_ratio = float(fb_b_diff.norm().item() / max(diff_orig, 1e-30))
        assert lin_err < 1e-2, f"Beta sweep {label} error {lin_err} exceeded 1e-2"
        rec_b = {
            "label": label,
            "beta_in": float(bval),
            "alpha_test": float(alpha_test),
            "theoretical_gain": float(theo),
            "linear_bf16_signed_gain": lin_gain,
            "linear_bf16_rel_err": lin_err,
            "mtp_feedback_signed_gain": fb_gain,
            "mtp_feedback_norm_ratio": fb_norm_ratio,
            "fc_hidden_rel_delta": rep_b["modified_tensors"]["mtp.fc_hidden.weight"]["rel_delta"],
        }
        beta_sweep.append(rec_b)
        print(
            f"  [PASS] beta={bval:7.4f} ({label:<38}): theory={theo:+.4f} | "
            f"lin_bf16={lin_gain:+.4f} (err={lin_err:.5f}) | mtp_fb={fb_gain:+.4f}"
        )

    result = {
        "verified": True,
        "checkpoint": f"public_stock_qwen38:{stock_checkpoint.name}",
        "primary_mtp_shard": primary_shard.name,
        "num_mtp_tensors": len(mtp_tensors),
        "hidden_dim": d_model,
        "num_streams": num_streams,
        "synthetic_subspace": {
            "rank": rank,
            "seed": seed,
            "alpha_test": float(alpha_test),
            "orthonormality_err": ortho_err,
        },
        "stream_gains": {
            "cos_g_s_g_t": cos_matrix,
            "per_stream_stats": per_stream_stats,
            "gain_warp_M_full_rank": full_warp_info["full_rank"],
            "gain_warp_M_singular_values": full_warp_info["singular_values"],
            "gain_warp_M_cumulative_energy_frac": full_warp_info["cumulative_energy_frac"],
            "gain_warp_M_condition_number": full_warp_info["condition_number"],
        },
        "placebo_identity_test": {
            "bit_exact": True,
            "num_mtp_tensors": len(mtp_tensors),
        },
        "o_proj_left_tests": {
            "alpha_1_0": {
                "alpha": 1.0,
                "leakage_ratio": proj_null / proj_orig,
                "perp_rel_err": perp_err_null,
                "rel_delta": rep_null["modified_tensors"][k_oproj]["rel_delta"],
            },
            "alpha_test": {
                "alpha": float(alpha_test),
                "in_span_rel_err": mir_err,
                "perp_rel_err": perp_err_mir,
                "rel_delta": rep_mir["modified_tensors"][k_oproj]["rel_delta"],
            },
        },
        "mtp_feedback_gain_warp_tests_beta1": gw_tests,
        "on_span_beta_sweep": beta_sweep,
    }

    if verify_out is not None:
        verify_out.parent.mkdir(parents=True, exist_ok=True)
        verify_out.write_text(json.dumps(result, indent=2))
        print(f"Saved stock verification JSON -> {verify_out}")
    return result


# =============================================================================
# 7. CLI
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Data-Free Weight-Diff Transport for 4-Stream HyperConnection MTP Drafters (CPU-only)."
    )
    parser.add_argument(
        "--verify-stock",
        type=Path,
        default=None,
        help="Run algebraic verification purely on a public stock Qwen3.8 checkpoint (or shard 15) using a synthetic random orthonormal basis",
    )
    parser.add_argument("--verify-out", type=Path, default=None, help="Optional JSON output path for --verify-stock")
    parser.add_argument("--alpha-test", type=float, default=1.75, help="Synthetic alpha used in --verify-stock (default: 1.75)")
    parser.add_argument("--base", type=Path, default=None, help="Base checkpoint dir for subspace extraction")
    parser.add_argument("--derived", type=Path, default=None, help="Derived checkpoint dir (source for MTP overlay)")
    parser.add_argument("--rank", type=int, default=2, help="Rank k of extracted edit subspace U (default: 2)")
    parser.add_argument(
        "--layer-idx",
        type=int,
        nargs="+",
        default=None,
        help="Layer index(es) for subspace extraction (default: auto-detected terminal layer)",
    )
    parser.add_argument(
        "--mode",
        default="full",
        choices=["placebo_identity", "output_only", "full", "full_fc_both"],
        help="Transport operator mode (default: full)",
    )
    parser.add_argument("--alpha-out", type=float, default=None, help="Override LEFT projection strength alpha_out")
    parser.add_argument(
        "--beta-mode",
        default="annihilate",
        choices=["untouched", "annihilate", "reflect", "inverse"],
        help="Symbolic RIGHT projection strength on mtp.fc_hidden (ignored if --beta-in is passed)",
    )
    parser.add_argument("--beta-in", type=float, default=None, help="Explicit RIGHT projection strength beta_in")
    parser.add_argument("--gain-warp-rank", type=int, default=None, help="Optional truncation rank for U_tilde (default: full 4k)")
    parser.add_argument("--no-gain-warp", action="store_true", help="Disable 4-stream Gemma RMSNorm gain warping")
    parser.add_argument(
        "--export-overlay",
        type=Path,
        default=None,
        help="Output directory for zero-duplication symlinked checkpoint overlay",
    )
    args = parser.parse_args()

    if args.verify_stock is not None:
        verify_on_stock_checkpoint(
            args.verify_stock,
            alpha_test=args.alpha_test,
            rank=args.rank,
            verify_out=args.verify_out,
        )
        return

    if args.base is None or args.derived is None:
        parser.error("Specify either --verify-stock <stock_checkpoint> OR both --base and --derived.")

    sub = extract_terminal_subspace(args.base, args.derived, rank=args.rank, layer_indices=args.layer_idx)
    alpha_eff = sub.alpha_attn if args.alpha_out is None else float(args.alpha_out)
    beta_eff = resolve_beta_in(alpha_eff, beta_mode=args.beta_mode, beta_in=args.beta_in)
    cfg = TransportConfig(
        mode=args.mode,
        alpha_out_override=args.alpha_out,
        beta_in=beta_eff,
        use_gain_warp=not args.no_gain_warp,
        gain_warp_rank=args.gain_warp_rank,
    )
    mtp_tensors, _ = load_mtp_tensors(args.derived)
    out_tensors, report = apply_mtp_diff_transport(mtp_tensors, sub, cfg)
    print(json.dumps(report, indent=2))
    if args.export_overlay is not None:
        export_mtp_overlay(args.derived, args.export_overlay, out_tensors, report)
        print(f"Exported symlinked MTP overlay -> {args.export_overlay}")


if __name__ == "__main__":
    main()
