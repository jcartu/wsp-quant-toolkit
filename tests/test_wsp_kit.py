#!/usr/bin/env python3
"""Unit & integration test suite for the WSP Open-Source Toolkit (CPU-only)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest
import safetensors
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

KIT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KIT_DIR))

import bench_synthetic_edit_map as bench
import checkpoint_edit_map as em
import qwen38_mtp_transport as mtp


# =============================================================================
# 1. Invariant 1: Deterministic PTQ Grids & Violation Maps
# =============================================================================

def test_bf16_ulp_map_exact():
    w = torch.tensor([1.0, 0.5, 2.0, -4.0], dtype=torch.float32)
    ulp = em.bf16_ulp_map(w)
    expected = torch.tensor([2.0 ** -7, 2.0 ** -8, 2.0 ** -6, 2.0 ** -5], dtype=torch.float32)
    assert torch.allclose(ulp, expected, rtol=0, atol=0)


def test_ptq_mxfp8_grid_invariant():
    g = torch.Generator().manual_seed(11)
    w = torch.randn((64, 128), generator=g) * 0.05
    wq, su8, smap = em.quantize_mxfp8_rtn(w, group_size=32)
    # Reconstruct raw fp8 tensor for invariant report
    scale_f = torch.ldexp(torch.ones(su8.shape), su8.to(torch.int32) - 127)
    w_fp8 = (wq / scale_f.repeat_interleave(32, dim=-1)).to(torch.float8_e4m3fn)

    rep_clean = em.ptq_grid_violation_map_mxfp8(w_fp8, su8, candidate_continuous=wq)
    assert rep_clean.off_grid_element_frac == 0.0
    assert "QAD" in rep_clean.caveat

    perturbed = wq + 0.35 * smap * torch.randn(wq.shape, generator=g)
    rep_dirty = em.ptq_grid_violation_map_mxfp8(w_fp8, su8, candidate_continuous=perturbed)
    assert rep_dirty.off_grid_element_frac > 0.5


def test_ptq_nvfp4_grid_invariant():
    g = torch.Generator().manual_seed(12)
    w = torch.randn((64, 128), generator=g) * 0.05
    wq, sb, s2, smap = em.quantize_nvfp4_rtn(w, group_size=16)
    rep_clean = em.ptq_grid_violation_map_nvfp4(wq, sb, s2, group_size=16)
    assert rep_clean.off_grid_element_frac == 0.0
    assert "QAD" in rep_clean.caveat

    rep_dirty = em.ptq_grid_violation_map_nvfp4(wq + 0.2 * smap, sb, s2, group_size=16)
    assert rep_dirty.off_grid_element_frac > 0.9


# =============================================================================
# 2. Invariant 3: Rademacher Heteroscedastic RMT Edge & Gavish-Donoho MP
# =============================================================================

def test_mp_median_properties():
    m1 = em.mp_median(1.0)
    m05 = em.mp_median(0.5)
    assert abs(m1 - 0.652776) < 1e-4
    assert m05 > m1
    with pytest.raises(ValueError):
        em.mp_median(0.0)
    with pytest.raises(ValueError):
        em.mp_median(1.5)


def test_rademacher_handles_strong_heteroscedasticity():
    g = torch.Generator().manual_seed(101)
    # 10x row-wise heteroscedasticity + 5x col-wise heteroscedasticity -> classical isotropic MP fails,
    # Rademacher sign-flip edge stays calibrated with 0 false spikes!
    row_scales = torch.exp(torch.linspace(-1.5, 1.5, 192)).unsqueeze(1)
    col_scales = torch.exp(torch.linspace(-1.0, 1.0, 256)).unsqueeze(0)
    E_noise = torch.randn((192, 256), generator=g) * row_scales * col_scales

    res_null = em.mp_spike_detect(E_noise, ratio_margin=1.15, compute_classical_mp=True)
    assert res_null.spike_count == 0
    assert res_null.max_edge_ratio < 1.15
    assert res_null.het_rmt_edge > res_null.classical_mp_edge

    # Now add a coherent rank-2 signal
    U, _ = torch.linalg.qr(torch.randn((192, 2), generator=g), mode="reduced")
    V, _ = torch.linalg.qr(torch.randn((256, 2), generator=g), mode="reduced")
    E_spiked = E_noise + 2.5 * res_null.het_rmt_edge * (U @ V.T)
    res_spike = em.mp_spike_detect(E_spiked, ratio_margin=1.15)
    assert res_spike.spike_count == 2
    assert res_spike.max_edge_ratio > 2.0


# =============================================================================
# 3. Invariant 2: LOO Quantization-Aware Global Subtraction + Local Isolation
# =============================================================================

def test_loo_quant_aware_global_plus_local_separation():
    g = torch.Generator().manual_seed(202)
    d_out, d_in, n_layers = 192, 256, 12
    R_glob, _ = torch.linalg.qr(torch.randn((d_out, 2), generator=g), mode="reduced")

    base_w, scales, diffs = {}, {}, {}
    target_set = {3, 8}
    for l in range(n_layers):
        lid = f"L{l:02d}"
        w0, su8, smap = em.quantize_mxfp8_rtn(torch.randn((d_out, d_in), generator=g) * 0.04, group_size=32)
        base_w[lid] = w0
        scales[lid] = su8
        alpha_l = 0.9 + 1.2 * (l / (n_layers - 1))
        w_ed = w0 - alpha_l * (R_glob @ (R_glob.T @ w0))
        target_fro = 0.6 * float(smap.median().item()) * math.sqrt(d_out * d_in)
        if l in target_set:
            dW_loc, _ = bench.make_alphaedit_nullspace_delta(w0, rank=2, target_fro=target_fro, rng=g, preserved_dim=16)
            w_ed = w_ed + dW_loc
        else:
            noise = torch.randn((d_out, d_in), generator=g)
            noise = noise * (target_fro / float(noise.norm().item()))
            w_ed = w_ed + noise
        wq, _, _ = em.quantize_mxfp8_rtn(w_ed, group_size=32, fixed_scale_u8=su8)
        diffs[lid] = wq - w0

    def qfn(lid: str, w_cont: torch.Tensor) -> torch.Tensor:
        wq, _, _ = em.quantize_mxfp8_rtn(w_cont, group_size=32, fixed_scale_u8=scales[lid])
        return wq

    cmap = em.build_checkpoint_edit_map(diffs, base_weights=base_w, quantizer_fn=qfn, ratio_margin=1.20)
    assert cmap.global_subspace_rank == 2
    assert cmap.quant_aware_subtraction is True
    assert "NOT a clean/tampered" in cmap.caveat

    for l, lr in enumerate(cmap.layers):
        if l in target_set:
            assert lr.category == "global_plus_local_edit", f"Missed local edit at {lr.layer_id}: {lr.category}"
        else:
            assert lr.category == "global_shared_edit", f"False local alarm at {lr.layer_id}: {lr.category}"


# =============================================================================
# 4. 4-Stream Gain-Warped MTP Diff Transport
# =============================================================================

def _make_synthetic_mtp_tensors(d_model: int = 128, num_streams: int = 4, seed: int = 77) -> dict:
    g = torch.Generator().manual_seed(seed)
    # Create intentionally distinct per-stream Gemma RMSNorm weights (mirroring cos(g0, g1) ~ 0.72)
    g0 = torch.randn((d_model,), generator=g) * 0.15
    g1 = -0.65 + torch.randn((d_model,), generator=g) * 0.35
    g2 = -0.20 + torch.randn((d_model,), generator=g) * 0.15
    g3 = -0.30 + torch.randn((d_model,), generator=g) * 0.15
    pre_fc_norm_hidden = torch.cat([g0, g1, g2, g3], dim=0).to(torch.bfloat16)
    return {
        "mtp.pre_fc_norm_embedding.weight": (torch.randn((d_model,), generator=g) * 0.1).to(torch.bfloat16),
        "mtp.pre_fc_norm_hidden.weight": pre_fc_norm_hidden,
        "mtp.fc_embedding.weight": (torch.randn((d_model, d_model), generator=g) * 0.05).to(torch.bfloat16),
        "mtp.fc_hidden.weight": (torch.randn((d_model, d_model), generator=g) * 0.05).to(torch.bfloat16),
        "mtp.layers.0.self_attn.o_proj.weight": (torch.randn((d_model, d_model * 2), generator=g) * 0.05).to(torch.bfloat16),
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": (torch.randn((d_model, d_model // 2), generator=g) * 0.05).to(torch.bfloat16),
    }


def test_mtp_4stream_gain_warp_cancellation_and_beta_response():
    d_model, num_streams, rank = 128, 4, 2
    alpha_test = 1.75
    mtp_tensors = _make_synthetic_mtp_tensors(d_model=d_model, num_streams=num_streams, seed=77)
    rng = torch.Generator().manual_seed(88)
    U_d, _ = torch.linalg.qr(torch.randn((d_model, rank), generator=rng, dtype=torch.float64), mode="reduced")
    U = U_d.float()
    sub = mtp.ExtractedSubspace(
        mode="synthetic",
        rank=rank,
        basis=U_d,
        alpha_attn=alpha_test,
        alpha_per_component=[alpha_test] * rank,
        alpha_shared_mlp=0.0,
        layer_sources=[],
        energy_captured=1.0,
    )

    # Placebo identity bit-exact
    out_id, _ = mtp.apply_mtp_diff_transport(mtp_tensors, sub, mtp.TransportConfig(mode="placebo_identity"))
    assert all(out_id[k].equal(mtp_tensors[k]) for k in mtp_tensors)

    # Probe activations strictly decomposed into h_perp +- h_U
    tok_emb = torch.randn((8, d_model), generator=rng)
    h_base = torch.randn((8, num_streams, d_model), generator=rng)
    coeff = torch.randn((8, num_streams, rank), generator=rng) * 0.5
    h_U = torch.einsum("tsr,dr->tsd", coeff, U)
    h_perp = h_base - torch.einsum("tsd,dr,er->tse", h_base, U, U)
    h_p, h_m = h_perp + h_U, h_perp - h_U

    def run_fb(td: dict, h_in: torch.Tensor) -> torch.Tensor:
        return mtp.mtp_feedback_reference(
            tok_emb, h_in,
            td["mtp.pre_fc_norm_embedding.weight"].float(),
            td["mtp.pre_fc_norm_hidden.weight"].float(),
            td["mtp.fc_embedding.weight"].float(),
            td["mtp.fc_hidden.weight"].float(),
        )

    fb_orig = run_fb(mtp_tensors, h_p) - run_fb(mtp_tensors, h_m)
    diff_orig = float(fb_orig.norm().item())

    # Unwarped rank-2 leaks significantly; exact 4-stream rank-8 annihilates to BF16 floor
    out_unw, _ = mtp.apply_mtp_diff_transport(
        mtp_tensors, sub, mtp.TransportConfig(mode="full", beta_in=1.0, use_gain_warp=False, num_streams=num_streams)
    )
    out_gw, _ = mtp.apply_mtp_diff_transport(
        mtp_tensors, sub, mtp.TransportConfig(mode="full", beta_in=1.0, use_gain_warp=True, gain_warp_rank=None, num_streams=num_streams)
    )
    leak_unw = float((run_fb(out_unw, h_p) - run_fb(out_unw, h_m)).norm().item()) / diff_orig
    leak_gw = float((run_fb(out_gw, h_p) - run_fb(out_gw, h_m)).norm().item()) / diff_orig
    assert leak_unw > 0.10, f"Expected noticeable unwarped leakage, got {leak_unw}"
    assert leak_gw < 5e-3, f"Expected exact 4-stream gain warp to cancel below 5e-3, got {leak_gw}"

    # Verify (1 - alpha)(1 - beta) exact response across beta in {0, 1, alpha, alpha/(alpha-1)}
    h_U_der = (1.0 - alpha_test) * h_U
    g_f = (1.0 + mtp_tensors["mtp.pre_fc_norm_hidden.weight"].float()).view(num_streams, d_model)
    y_base = F.linear(h_U * g_f.unsqueeze(0), mtp_tensors["mtp.fc_hidden.weight"].float())
    y_base_norm = float(y_base.norm().item())

    for mode_name in ("untouched", "annihilate", "reflect", "inverse"):
        bval = mtp.resolve_beta_in(alpha_test, mode_name)
        out_b, _ = mtp.apply_mtp_diff_transport(
            mtp_tensors, sub, mtp.TransportConfig(mode="full", beta_in=bval, use_gain_warp=True, num_streams=num_streams)
        )
        y_b = F.linear(h_U_der * g_f.unsqueeze(0), out_b["mtp.fc_hidden.weight"].float())
        theo = (1.0 - alpha_test) * (1.0 - bval)
        rel_err = float((y_b - theo * y_base).norm().item()) / y_base_norm
        assert rel_err < 1e-2, f"Mode {mode_name} (beta={bval}) failed (1-a)(1-b) check: err={rel_err}"

    with pytest.raises(ValueError):
        mtp.resolve_beta_in(1.0, "inverse")


def test_generic_checkpoint_extraction_and_symlink_overlay(tmp_path: Path):
    d_model = 64
    rng = torch.Generator().manual_seed(303)
    base_dir = tmp_path / "base_ckpt"
    der_dir = tmp_path / "der_ckpt"
    out_dir = tmp_path / "overlay_ckpt"
    for d in (base_dir / "tensors", der_dir / "tensors"):
        d.mkdir(parents=True)

    # Create 2-shard synthetic checkpoint (body shard 1 + MTP shard 2)
    U_true, _ = torch.linalg.qr(torch.randn((d_model, 2), generator=rng, dtype=torch.float64), mode="reduced")
    W_l3_base = (torch.randn((d_model, d_model * 2), generator=rng) * 0.05).to(torch.bfloat16)
    alpha_true = 1.4
    W_l3_der = (W_l3_base.double() - alpha_true * (U_true @ (U_true.T @ W_l3_base.double()))).to(torch.bfloat16)

    mtp_t = _make_synthetic_mtp_tensors(d_model=d_model, num_streams=4, seed=99)
    body_key = "model.language_model.layers.3.self_attn.o_proj.weight"

    save_file({body_key: W_l3_base}, str(base_dir / "tensors" / "model-00001.safetensors"))
    save_file(mtp_t, str(base_dir / "tensors" / "model-00002.safetensors"))
    save_file({body_key: W_l3_der}, str(der_dir / "tensors" / "model-00001.safetensors"))
    save_file(mtp_t, str(der_dir / "tensors" / "model-00002.safetensors"))

    wmap = {body_key: "tensors/model-00001.safetensors"}
    for k in mtp_t:
        wmap[k] = "tensors/model-00002.safetensors"
    idx_json = json.dumps({"metadata": {}, "weight_map": wmap})
    for d in (base_dir, der_dir):
        (d / "model.safetensors.index.json").write_text(idx_json)
        (d / "config.json").write_text(json.dumps({"hidden_size": d_model}))

    sub = mtp.extract_terminal_subspace(base_dir, der_dir, rank=2)
    assert sub.layer_sources == [3]
    assert abs(sub.alpha_attn - alpha_true) < 0.05
    # Principal angles between extracted basis and true basis should be ~0
    sv = torch.linalg.svdvals(sub.basis.T @ U_true)
    assert float(sv.min().item()) > 0.995

    out_t, rep = mtp.apply_mtp_diff_transport(mtp_t, sub, mtp.TransportConfig(mode="full", beta_in=1.0))
    mtp.export_mtp_overlay(der_dir, out_dir, out_t, rep)

    assert (out_dir / "config.json").is_symlink()
    assert (out_dir / "tensors" / "model-00001.safetensors").is_symlink()
    assert not (out_dir / "tensors" / "model-00002.safetensors").is_symlink()
    assert (out_dir / "wsp_transport_report.json").exists()


# =============================================================================
# 5. Benchmark Metrics & CLI Smoke Paths
# =============================================================================

def test_prf_and_wilson_ci():
    m_empty = bench.compute_prf(tp=0, fp=0, fn=4, tn=28)
    assert m_empty["precision"] is None
    assert m_empty["recall"] == 0.0
    assert m_empty["fpr"] == 0.0
    assert abs(m_empty["fpr_wilson_ci95_high"] - 0.1206) < 1e-3

    m_benign = bench.compute_prf(tp=0, fp=0, fn=0, tn=32)
    assert m_benign["precision"] is None
    assert m_benign["recall"] is None
    assert abs(m_benign["fpr_wilson_ci95_high"] - 0.1072) < 1e-3


def test_cli_smoke_paths(tmp_path: Path):
    r1 = subprocess.run(
        [sys.executable, str(KIT_DIR / "checkpoint_edit_map.py"), "--self-check"],
        capture_output=True,
        text=True,
        check=True,
    )
    d1 = json.loads(r1.stdout)
    assert d1["self_check"] == "ok"
    assert d1["gaussian_null_128x256"]["spike_count"] == 0

    out_json = tmp_path / "quick_bench.json"
    subprocess.run(
        [
            sys.executable,
            str(KIT_DIR / "bench_synthetic_edit_map.py"),
            "--synthetic-gaussian",
            "--n-layers", "8",
            "--synth-rows", "128",
            "--synth-cols", "256",
            "--quick",
            "--threads", "4",
            "--out", str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    d2 = json.loads(out_json.read_text())
    assert d2["regime_b_nvfp4_continuous"]["max_exact_dyadic_tie_frac"] < 1e-3
    assert len(d2["regime_b_nvfp4_continuous"]["benign_requant_and_isotropic_drift_controls"]) == 9


def test_cli_quant_aware_on_bf16_checkpoint(tmp_path: Path):
    g = torch.Generator().manual_seed(404)
    d_out, d_in, n_layers = 128, 192, 8
    R_glob, _ = torch.linalg.qr(torch.randn((d_out, 2), generator=g), mode="reduced")
    base_tensors, der_tensors = {}, {}
    for l in range(n_layers):
        k = f"model.layers.{l}.self_attn.o_proj.weight"
        w0 = (torch.randn((d_out, d_in), generator=g) * 0.05).to(torch.bfloat16)
        w_ed = w0.float() - 1.2 * (R_glob @ (R_glob.T @ w0.float()))
        if l == 3:
            dW_loc, _ = bench.make_alphaedit_nullspace_delta(w0.float(), rank=2, target_fro=0.25, rng=g, preserved_dim=16)
            w_ed = w_ed + dW_loc
        base_tensors[k] = w0
        der_tensors[k] = w_ed.to(torch.bfloat16)

    base_st = tmp_path / "base.safetensors"
    der_st = tmp_path / "der.safetensors"
    out_json = tmp_path / "bf16_qa_map.json"
    save_file(base_tensors, str(base_st))
    save_file(der_tensors, str(der_st))

    subprocess.run(
        [
            sys.executable,
            str(KIT_DIR / "checkpoint_edit_map.py"),
            "--base", str(base_st),
            "--derived", str(der_st),
            "--quant-aware",
            "--ratio-margin", "1.15",
            "--threads", "4",
            "--out", str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(out_json.read_text())
    assert res["quant_aware_subtraction"] is True
    assert res["global_subspace_rank"] == 2
    by_id = {row["layer_id"]: row["category"] for row in res["layers"]}
    assert by_id["model.layers.3.self_attn.o_proj.weight"] == "global_plus_local_edit"
    for l in range(n_layers):
        if l != 3:
            assert by_id[f"model.layers.{l}.self_attn.o_proj.weight"] == "global_shared_edit"


def test_per_layer_seeding_is_order_independent():
    g = torch.Generator().manual_seed(505)
    diffs = {f"L{i:02d}": torch.randn((96, 128), generator=g) for i in range(6)}
    rev_diffs = {k: diffs[k] for k in reversed(list(diffs.keys()))}
    m1 = em.build_checkpoint_edit_map(diffs, ratio_margin=1.15)
    m2 = em.build_checkpoint_edit_map(rev_diffs, ratio_margin=1.15)
    r1 = {lr.layer_id: lr.raw_mp.het_rmt_edge for lr in m1.layers}
    r2 = {lr.layer_id: lr.raw_mp.het_rmt_edge for lr in m2.layers}
    assert r1 == r2
    # Distinct layer IDs should receive distinct deterministic seeds
    assert em._layer_seed("L00", "rademacher_raw") != em._layer_seed("L01", "rademacher_raw")
