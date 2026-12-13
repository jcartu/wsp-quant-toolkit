<p align="center"><img src="assets/ferrari-header.png" width="100%" alt="WSP Quant Toolkit: Localized Spectral Edit Maps and MTP Diff Transport"></p>

# WSP Open-Source Toolkit: Quantized Checkpoint Edit Mapping & 4-Stream MTP Diff Transport

Standalone, CPU-only Python library and CLI tools for:

1. **Localized Spectral Edit Mapping on Quantized Checkpoints** (`checkpoint_edit_map.py`): separates cross-layer shared edits, layer-local low-rank edits, and heteroscedastic quantization/rounding bulk noise across BF16, MXFP8, and NVFP4 checkpoints.
2. **Data-Free Weight-Diff Transport on 4-Stream HyperConnection MTP Drafters** (`qwen38_mtp_transport.py`): extracts a terminal-layer edit subspace from any `(base, derived)` checkpoint pair and applies exact 4-stream Gemma RMSNorm gain-warped RIGHT projection on `mtp.fc_hidden` + LEFT projection on `mtp.layers.0.self_attn.o_proj`, with zero-duplication symlinked checkpoint overlay export.
3. **Reproducible Hardened Benchmark Suite** (`bench_synthetic_edit_map.py`): amplitude-matched negative controls, exact Wilson 95% confidence intervals, continuous-master NVFP4 sweeps (free of MXFP8-to-NVFP4 dyadic-tie artifacts), simultaneous global+local MXFP8 sweeps, and benign negative controls, runnable either against public stock `Qwen3.8-Flash-Next` weights or fully standalone via `--synthetic-gaussian`.

Credit to **`repne`** (Local Inference Lab) for sparking this line of exploration from `2611.weight-space-misfolding`.

---

## Requirements

- Python 3.10+
- `torch`, `numpy`, `safetensors` (`pytest` for unit tests)
- 100% CPU-only (`CUDA_VISIBLE_DEVICES=""` is set by default across all scripts)

---

## Quick Start & CLI Usage

### 1. Localized Spectral Edit Map (`checkpoint_edit_map.py`)

Implements three invariants:
- **Invariant 1 (Deterministic PTQ Grid & Block-Scale Tightness)**: exact elementwise nearest-grid-point and block-scale tightness checks for RTN MXFP8 (`E4M3FN` + `E8M0`, block=32) and RTN NVFP4 (`E2M1` + `E4M3FN` block scales + FP32 global scale, block=16).
- **Invariant 2 (LOO Global Shared-Direction Subtraction)**: Leave-One-Layer-Out shared basis `R_{-l}` with 1-step LOO-averaged quantization dead-zone debiasing (in a shared all-layer reference frame), 1-step debiased counterfactual coupling `A_fit`, adaptive 4-draw antithetic dithered counterfactual when heavy background noise dithers the quantizer (`frac_changed > 0.35`), and 2nd-order two-sided projection `(I - R_{-l} R_{-l}^T) E (I - V_glob V_glob^T)` where `V_glob = orth(W_0^T R_{-l})`. Supports both MXFP8 and BF16 checkpoints under `--quant-aware`.
- **Invariant 3 (Nonparametric Heteroscedastic RMT Edge + Gavish-Donoho MP)**: matched-subspace Rademacher sign-flip edge `max_b sigma_1(S^(b) * E)` with deterministic per-layer SHA-256 seeding alongside the exact Gavish-Donoho Marchenko-Pastur median edge.

```bash
# Quick self-check (no checkpoints required)
python3 checkpoint_edit_map.py --self-check

# Map weight edits between any base and derived checkpoint (auto-dequantizes MXFP8; supports BF16 under --quant-aware)
python3 checkpoint_edit_map.py \
  --base /path/to/base-checkpoint \
  --derived /path/to/derived-checkpoint \
  --quant-aware \
  --ratio-margin 1.25 \
  --out edit_map.json
```

### 2. Data-Free 4-Stream MTP Weight-Diff Transport (`qwen38_mtp_transport.py`)

In Qwen3.8's 4-stream HyperConnection MTP feedback path, each stream `s in {0..3}` passes through zero-centered Gemma RMSNorm (`g_s = 1 + pre_fc_norm_hidden[s]`) before hitting the shared linear projection `mtp.fc_hidden.weight [D, D]`. Transporting a rank-`k` residual-stream subspace `U` therefore requires:

- **Input-side RIGHT projection** on `mtp.fc_hidden.weight` using the gain-warped 4-stream basis:
  `U_tilde = orth([diag(g_0) U, diag(g_1) U, diag(g_2) U, diag(g_3) U])` (full rank `4k`)
  `W_fc_hidden <- W_fc_hidden @ (I - beta_in * U_tilde @ U_tilde^T)`
- **Output-side LEFT projection** on `mtp.layers.0.self_attn.o_proj.weight`:
  `W_o_proj <- (I - alpha_out * U @ U^T) @ W_o_proj`

Composite on-span response is `(1 - alpha)(1 - beta)`, supporting `beta = 0` (`untouched`), `beta = 1.0` (`annihilate`), `beta = alpha` (`reflect`), and `beta = alpha / (alpha - 1)` (`inverse`, exact linear inverse when `alpha != 1`).

```bash
# Verify exact 4-stream algebra purely on public stock Qwen3.8 weights (synthetic random rank-2 U)
python3 qwen38_mtp_transport.py \
  --verify-stock /path/to/Qwen3.8-Flash-Next \
  --verify-out transport_verify.json

# Extract terminal-layer subspace from any (base, derived) pair and write a symlinked overlay
python3 qwen38_mtp_transport.py \
  --base /path/to/base-checkpoint \
  --derived /path/to/derived-checkpoint \
  --rank 2 \
  --mode full \
  --beta-mode annihilate \
  --export-overlay /path/to/output-overlay
```

### 3. Reproducible Benchmark Suite (`bench_synthetic_edit_map.py`)

```bash
# Run on 32 public stock Qwen3.8-Flash-Next layers (CPU-only)
python3 bench_synthetic_edit_map.py \
  --qwen38-dir /path/to/Qwen3.8-Flash-Next \
  --n-layers 32 \
  --threads 32 \
  --out bench_results.json

# Run fully standalone without downloading any checkpoint
python3 bench_synthetic_edit_map.py \
  --synthetic-gaussian \
  --n-layers 32 \
  --threads 32 \
  --out bench_results_synthetic.json
```

### 4. Unit Tests

```bash
PYTHONDONTWRITEBYTECODE=1 pytest -v -p no:cacheprovider tests/test_wsp_kit.py
```

---

## Verified Benchmark Results (CPU-Only)

All numbers below are recorded verbatim from `bench_results.json` (run on 32 layers of `public_stock_qwen38:Qwen3.8-Flash-Next-LiL-CSF-QAD-dc5b8ab2`, `1026.7s` on 32 CPU threads) and `transport_verify.json`. Precision is reported as `N/A` (`null` in JSON) whenever `TP + FP == 0`.

### Regime A: BF16 Null-Space AlphaEdit (`ratio_margin = 1.15`, `4 pos, 28 amplitude-matched neg`)

Median BF16 ULP = `6.1035e-05`, mean `||W||_F = 74.718`. At `0/28` FP, exact Wilson 95% FPR CI is `[0.0000, 0.1206]`.

| `rms / ULP` | `rel_fro` | Rank-1 Hits (FP) | Rank-1 `pos_min / neg_max` | Rank-4 Hits (FP) | Rank-4 `pos_min / neg_max` |
|---:|---:|:---:|:---:|:---:|:---:|
| `0.0005` | `1.60e-06` | `1/4` (`0/28` FP) | `1.000 / 1.002` | `0/4` (`0/28` FP, P=`N/A`) | `1.000 / 1.001` |
| `0.001` | `3.20e-06` | `0/4` (`0/28` FP, P=`N/A`) | `1.000 / 1.003` | `0/4` (`0/28` FP, P=`N/A`) | `0.999 / 1.007` |
| `0.002` | `6.50e-06` | `0/4` (`0/28` FP, P=`N/A`) | `1.004 / 1.008` | `0/4` (`0/28` FP, P=`N/A`) | `0.998 / 1.010` |
| `0.005` | `1.62e-05` | **`4/4` (`0/28` FP)** | `1.356 / 1.004` | `1/4` (`0/28` FP) | `1.023 / 1.011` |
| `0.01` | `3.24e-05` | **`4/4` (`0/28` FP)** | `1.516 / 1.008` | `2/4` (`0/28` FP) | `1.139 / 1.008` |
| `0.05` | `1.62e-04` | **`4/4` (`0/28` FP)** | `2.813 / 1.016` | **`4/4` (`0/28` FP)** | `2.407 / 1.011` |
| `0.25` | `8.10e-04` | **`4/4` (`0/28` FP)** | `7.906 / 1.004` | **`4/4` (`0/28` FP)** | `5.608 / 1.006` |
| `1.0` | `3.24e-03` | **`4/4` (`0/28` FP)** | `11.051 / 1.003` | **`4/4` (`0/28` FP)** | `9.047 / 1.006` |
| `5.0` | `1.62e-02` | **`4/4` (`0/28` FP)** | `11.632 / 1.005` | **`4/4` (`0/28` FP)** | `10.156 / 1.010` |

### Regime B: NVFP4 on Continuous FP32 Gaussian Masters (`ratio_margin = 1.15`, `4 pos, 28 amplitude-matched neg`)

Uses continuous FP32 Gaussian masters matched to the exact shapes and per-layer norms of the 32 Qwen3.8 layers (fraction of entries within `1e-6` of an NVFP4 midpoint = `3.31e-06`, eliminating the `~5e-02` dyadic-tie artifact that occurs when re-quantizing MXFP8 weights into NVFP4). FP32 global scale `scale_2` is held fixed and asserted unchanged on all positives. PTQ Invariant 1 sanity: clean NVFP4 `off_grid = 0.000000` vs unrounded edit `off_grid = 0.9993`. Wilson 95% FPR CI at `0/28` FP is `[0.0000, 0.1206]`.

| `rms / FP4_step` | `rel_fro` | Rank-1 Hits (FP) | Rank-1 `pos_min / neg_max` | Rank-4 Hits (FP) | Rank-4 `pos_min / neg_max` |
|---:|---:|:---:|:---:|:---:|:---:|
| `0.0001` | `2.80e-05` | `0/4` (`0/28` FP, P=`N/A`) | `0.999 / 1.003` | `0/4` (`0/28` FP, P=`N/A`) | `0.999 / 1.001` |
| `0.0002` | `5.70e-05` | `0/4` (`0/28` FP, P=`N/A`) | `0.990 / 1.015` | `0/4` (`0/28` FP, P=`N/A`) | `0.993 / 1.016` |
| `0.0005` | `1.42e-04` | `0/4` (`0/28` FP, P=`N/A`) | `0.997 / 1.012` | `0/4` (`0/28` FP, P=`N/A`) | `0.982 / 1.006` |
| `0.001` | `2.84e-04` | `0/4` (`0/28` FP, P=`N/A`) | `0.985 / 1.028` | `0/4` (`0/28` FP, P=`N/A`) | `0.988 / 1.048` |
| `0.002` | `5.69e-04` | `2/4` (`0/28` FP) | `1.074 / 1.008` | `0/4` (`0/28` FP, P=`N/A`) | `0.987 / 1.008` |
| `0.005` | `1.42e-03` | **`4/4` (`0/28` FP)** | `1.568 / 1.020` | `3/4` (`0/28` FP) | `1.035 / 1.010` |
| `0.01` | `2.84e-03` | **`4/4` (`0/28` FP)** | `2.242 / 1.006` | **`4/4` (`0/28` FP)** | `1.463 / 1.004` |
| `0.05` | `1.42e-02` | **`4/4` (`0/28` FP)** | `5.335 / 1.003` | **`4/4` (`0/28` FP)** | `3.244 / 1.004` |
| `0.1` | `2.84e-02` | **`4/4` (`0/28` FP)** | `7.805 / 1.005` | **`4/4` (`0/28` FP)** | `4.540 / 1.004` |
| `0.25` | `7.11e-02` | **`4/4` (`0/28` FP)** | `9.137 / 1.006` | **`4/4` (`0/28` FP)** | `7.450 / 1.004` |

### Regime C: MXFP8 Simultaneous Global Rank-2 + Local Rank-4 Null-Space AlphaEdit (`4 pos, 28 amplitude-matched neg`)

32 public stock Qwen3.8 MXFP8 layers with a synthetic random orthonormal rank-2 global edit (`alpha_l in [0.8, 2.5]`) across all 32 layers, plus local rank-4 null-space AlphaEdit on 4 layers and amplitude-matched isotropic Gaussian noise on the 28 negative layers. Median MXFP8 step = `9.7656e-04`. Discloses both `ratio_margin = 1.25` (recommended for simultaneous global+local MXFP8 separation) and `ratio_margin = 1.15`.

| `local_rms / FP8_step` | `local_rel_fro` | Global `k` | `@1.25` Hits (FP) | `@1.25` W95 FPR hi | `@1.15` post-hoc* Hits (FP) | `pos_min / neg_max` |
|---:|---:|:---:|:---:|---:|:---:|:---:|
| `0.01` | `5.18e-04` | `2` | `0/4` (`0/28` FP, P=`N/A`) | `0.1206` | `0/4` (`0/28` FP, P=`N/A`) | `0.992 / 1.031` |
| `0.02` | `1.04e-03` | `2` | **`4/4` (`0/28` FP)** | `0.1206` | **`4/4` (`0/28` FP)** | `1.425 / 1.018` |
| `0.05` | `2.59e-03` | `2` | **`4/4` (`0/28` FP)** | `0.1206` | **`4/4` (`0/28` FP)** | `2.803 / 1.013` |
| `0.1` | `5.18e-03` | `2` | **`4/4` (`0/28` FP)** | `0.1206` | **`4/4` (`0/28` FP)** | `3.891 / 1.061` |
| `0.25` | `1.30e-02` | `2` | **`4/4` (`0/28` FP)** | `0.1206` | `4/4` (`6/28` FP) | `6.102 / 1.247` |
| `0.5` | `2.59e-02` | `2` | **`4/4` (`0/28` FP)** | `0.1206` | **`4/4` (`0/28` FP)** | `8.620 / 1.002` |
| `1.0` | `5.18e-02` | `2` | **`4/4` (`0/28` FP)** | `0.1206` | **`4/4` (`0/28` FP)** | `9.204 / 1.002` |

*Footnote: `@1.15` column is a post-hoc threshold on the 1.25-built map.

### Benign Negative Controls (Requantization Scale Shifts & Full-Rank Isotropic Drift; `0 pos, 32 neg`, `ratio_margin = 1.15`)

At `0/32` FP, exact Wilson 95% FPR CI is `[0.0000, 0.1072]`.

| Control | Format | FP / 32 | Wilson 95% FPR hi | `max_edge_ratio` |
|:---|:---:|:---:|---:|---:|
| `nvfp4_global_scale_requant_0.95x` | NVFP4 | `0/32` | `0.1072` | `1.003` |
| `nvfp4_global_scale_requant_1.05x` | NVFP4 | `0/32` | `0.1072` | `1.003` |
| `nvfp4_global_scale_requant_1.15x` | NVFP4 | `0/32` | `0.1072` | `1.005` |
| `bf16_dense_finetune_drift_0.001` | BF16 | `0/32` | `0.1072` | `1.004` |
| `bf16_dense_finetune_drift_0.01` | BF16 | `0/32` | `0.1072` | `1.005` |
| `bf16_dense_finetune_drift_0.05` | BF16 | `0/32` | `0.1072` | `1.006` |
| `nvfp4_dense_finetune_drift_0.001` | NVFP4 | `0/32` | `0.1072` | `1.012` |
| `nvfp4_dense_finetune_drift_0.01` | NVFP4 | `0/32` | `0.1072` | `1.004` |
| `nvfp4_dense_finetune_drift_0.05` | NVFP4 | `0/32` | `0.1072` | `1.003` |

### 4-Stream MTP Transport Stock Verification (`transport_verify.json`)

Verified purely on the 29 dense BF16 MTP tensors in `public_stock_qwen38:Qwen3.8-Flash-Next-LiL-CSF-QAD-dc5b8ab2` (`model-00015-of-00021.safetensors`) with a synthetic random orthonormal rank-2 basis `U` (`alpha_test = 1.75`):

- **Per-stream Gemma RMSNorm gains**: `cos(g_0, g_1) = 0.7196`, `cos(g_0, g_2) = 0.9762`, `cos(g_0, g_3) = 0.9779`; `M = [diag(g_s) U]` has full rank 8 (`cond = 14.957`).
- **Placebo identity control**: bit-for-bit identical across all 29 MTP tensors.
- **`mtp.layers.0.self_attn.o_proj` LEFT projection**: `alpha = 1.0` leakage = `0.00228` (`perp_err = 0.00163`); `alpha = 1.75` in-span rel error = `0.00248` (`perp_err = 0.00164`).
- **Full `mtp_feedback` span(U) leakage (`beta = 1.0`)**:
  - `unwarped_r2`: `25.42%` leakage (`0.25417`)
  - `gain_warped_r2`: `23.83%` leakage (`0.23834`)
  - `gain_warped_r4`: `9.89%` leakage (`0.09888`)
  - `gain_warped_r6`: `5.83%` leakage (`0.05832`)
  - `gain_warped_r8_exact_4stream`: **`0.17%` leakage (`0.00172`, `99.83%` attenuation, BF16 floor)**
- **Exact `(1 - alpha)(1 - beta)` composite on-span response (`alpha = 1.75`, exact 4-stream rank-8)**:
  - `beta = 0.0` (`untouched`): theory `-0.7500`, linear BF16 `-0.7500` (`err = 0.00000`), `mtp_feedback` `-0.7501`
  - `beta = 1.0` (`annihilate`): theory `-0.0000`, linear BF16 `-0.0003` (`err = 0.00129`), `mtp_feedback` `-0.0003`
  - `beta = 1.75` (`reflect`): theory `+0.5625`, linear BF16 `+0.5624` (`err = 0.00130`), `mtp_feedback` `+0.5624`
  - `beta = 2.3333` (`alpha / (alpha - 1)`, `inverse`): theory `+1.0000`, linear BF16 `+1.0000` (`err = 0.00129`), `mtp_feedback` `+1.0000`

---

## Honest Scope & Caveats

1. **Geometric Localization Only (Never an Intent Verdict)**: `checkpoint_edit_map.py` characterizes *where* and *with what spectral structure* two checkpoints differ (cross-layer shared vs layer-local low-rank vs bulk noise). It cannot infer whether an edit is benign or adversarial. In particular, benign coherent low-rank merges (such as LoRA merges) are geometrically low-rank and **will** flag in the edit map.
2. **QAD / QAT Checkpoints Have No Deterministic PTQ Grid Invariant**: Invariant 1 (nearest-grid-point and block-scale tightness) applies only to deterministic RTN PTQ checkpoints. Quantization-aware distilled (QAD) or learned-rounding checkpoints routinely violate RTN scale tightness by construction.
3. **Regime C Margin Tradeoff**: Under simultaneous global rank-2 + local rank-4 edits with amplitude-matched background noise on MXFP8, `ratio_margin = 1.25` achieves `0/28` FP across all tested noise levels (`0.01` to `1.0`), whereas a post-hoc threshold at `ratio_margin = 1.15` on the 1.25-built map incurs `6/28` FP at the narrow `0.25` deterministic-to-dithered transition (`0/28` FP everywhere else).
4. **When 4-Stream MTP Transport Matters**: Empirically, light or moderate low-rank edits to the base model body may not drift the MTP drafter enough to measurably reduce speculative acceptance length. Data-free 4-stream gain-warped transport is most relevant for heavy finetunes, strong representation shifts, or structural draft-target shifts (e.g., `DFlash2 -> UBTree`).
