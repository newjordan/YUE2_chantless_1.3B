![YUE2_chantless_1.3B — Pure-Instrumental Music Model](figures/hero_banner.jpg)

# YUE2_chantless_1.3B — Chantless Compression, Musicality & Audio-Isolation Research Dump

**Target Architecture:** YuE2-3B (`3.585B` AR+NAR params, full `184,704` untied vocab in original 16-bit BF16 + `0.494 GiB` upstream Oobleck Audio VAE = **`7.257 GiB` / `7.792 GB` all-in**)  
**Target Runtime:** Stock `audiocpp_cli` (GGML SYCL / Metal / CPU, zero runtime patches)  
**Flagship Release:** **`YUE2_chantless_1.3B`** (internal build `V6.8-Body-Modulate-Brush`) — **`1.289 GiB` AR+NAR (`5.25×` smaller, `-80.9%`) / `1.536 GiB` all-in (`4.72×` smaller, `-78.8%`)**, unpruned `6144` `Q4_K`/`IQ3_S`, zero 2-bit layers, `3.49 dB` Paired-6 MR-STFT (`0.9980` CLAP A2A), `8/12` Free + `7/9` Jazz Rule-of-Three modulation, `0.306 / 0.318` Brush-vs-Tap CLAP, `3/3` Sax, `12/12` ABC (`0` runaways), `8/9` Jazz Gate 10, `2.4×` SYCL speed.

---

## 1. Motivation, Honest Accounting & Why We Ship `V6.8` (`1.3B`) First

The **original upstream full 16-bit (`BF16`) [`m-a-p/YuE2-3B`](https://huggingface.co/m-a-p/YuE2-3B) weights** weigh **`6.763 GiB` (`7.261 GB`)** (`model.safetensors`, full `184,704` untied vocabulary) plus **`0.494 GiB` (`0.531 GB`)** for the upstream [`m-a-p/YuE2-Vae`](https://huggingface.co/m-a-p/YuE2-Vae) (**`7.257 GiB` / `7.792 GB` all-in**).

Our research explored two compression and capability-extraction regimes inspired by TokenBender's [**Chantless**](https://github.com/DeusExperiments/chantless) framework on top of the YuE2-3B `specvocab` + `audiocpp_cli` stack:
1. **Unpruned 3/4-bit Studio Regime (`YUE2_chantless_1.3B` / `V6.8`, `1.289 GiB` AR+NAR / `1.536 GiB` all-in):**
   - `5.25×` smaller AR+NAR (`4.72×` all-in) than original 16-bit weights.
   - Keeps **100% of the `6144`-wide AR & NAR MLPs**, **ALL 28 AR attention layers in `Q4_K`**, and **ALL 28 NAR layers in `IQ3_S`** — **zero 2-bit quantization and zero `IQ3_XXS` anywhere**.
   - Adds `+0 B` surgical `L12..27` **Body-Modulate-Brush** training (`v6_8_body_modulate_brush.py`) on top of `4,414` locked S2 vocal-ablation zero rows, delivering real musical phrasing, harmonic evolution (`8/12 + 7/9` Gate 11), silky brushed drums (`0.306 / 0.318`), and studio-grade `3.49 dB` MR-STFT (`0.997` Hi-BandCorr) with zero warbles or sub-bass whoomps.
2. **Experimental Sub-1 GiB Compression Regime (`V17f` `0.98G`, `V20c` `0.88G`, `V19b` `0.73G`):**
   - Pushed compression all the way to **`9.27×` AR+NAR / `7.43×` all-in** (`V19b`: `0.729 GiB` AR+NAR / `0.977 GiB` true sub-1 GiB all-in!) using Sequential Block-256 Cholesky GPTQ, Coupled Ridge-Heal NAR pruning (`6144 -> 3328 / 3840`), and 2-round on-policy RK2 distillation.
   - **Direct human ear-checks revealed the exact ceiling of 2-bit compression:** `V19b` kept `V6.8`'s warm phrasing (`guitar01 CE 7.96`) but its `IQ2_XXS` `NAR-3328` produced audible sub-bass whoomps (`78%` `<120 Hz` mud on `09_miles`), while `V20c` (`V17f` AR + `NAR-3840`) eliminated warbles and passed `15/15` tails / `9/12` 4-stem / `9/9` Jazz G10, **but fell back to an earlier, loopier AR (`audio_3x_sim = 0.85–0.92`, `1/12` G11)**.

**Conclusion:** Human ears always win over synthetic scoreboards. We are releasing **`YUE2_chantless_1.3B` (`V6.8`)** first because it delivers the actual musical quality we want people to hear, while documenting the entire sub-1 GiB compression suite so TokenBender and other researchers have every mechanism and receipt.

---

## 2. How `YUE2_chantless_1.3B` (`V6.8`) Is Built (`scripts/training/`)

1. **Zero-2-Bit, Unpruned `6144` Base Architecture (`V6.2` → `V6.5c` → `V6.6` → `V6.8`):**
   - `AR-6144` (`0.708 GiB`): All 28 `self_attn` projections `Q4_K`; `mlp` `Q4_K` on `L0, L1, L27` and `IQ3_S` on `L2–L26`; `4,414` vocal-associated MLP rows in `L20–L27` (`gate_proj` + `up_proj`) zeroed and locked bit-exact.
   - `NAR-6144` (`0.581 GiB`): All 28 `nar_self_attn` and unpruned `6144`-wide `nar_mlp` layers in `IQ3_S` (`3.49 dB` Paired-6 MR-STFT, `0.9980` CLAP A2A, `0.997` high-band correlation).
   - **60-Second Tail & EOS Lock (`V6.5b`/`V6.5c`/`V6.6`):** Fixed truncation-induced ABC copy loops and calibrated post-200 NAR positional embeddings so 58-second tracks run cleanly to completion (`12/12` ABC, `0` runaways, `8/9` Jazz Gate 10).
2. **`+0 B` Surgical `L12..27` Body-Modulate-Brush Training (`v6_8_body_modulate_brush.py`):**
   - Optimizes only `L12..27` AR MLP scales while keeping `L0..11`, all `4,414` S2 zero rows, opening tone, and NAR weights locked (`+0 bytes`).
   - Combines three verified musical objectives:
     - **Rule-of-Three Anti-Loop Modulation (`modulate_abc_rule_of_3.py`):** Penalizes exact 3× phrase/bar copies and rewards natural harmonic movement at phrase boundaries (`1/12 -> 8/12` Free-12, `5/9 -> 7/9` Jazz-9 G11 PASS).
     - **Brushed Drum vs. Harsh Tap Contrast (`v6_8_brush_segments.py`):** Uses segmented drum-texture windows to shift percussion from stiff electronic taps toward brushed jazz snares and rides (`0.306 / 0.318` Brush-vs-Tap CLAP; `guitar01` harsh taps cut `3×` to `0.039`).
     - **Detector-Filtered Clean Vocabulary Guard:** Strictly masks all `6,929` vocal-bleed-associated semantic codes during positive updates.

---

## 3. Sub-1 GiB Compression Findings (`V17f`, `V19b`, `V20`, `V20c` — Archived Experiments)

All experimental sub-1 GiB builders are archived in `scripts/training/` with full receipts in `receipts/`:
- **Sequential Block-256 Full-Covariance Cholesky GPTQ (`v19b_gptq_plato_sub1g.py`):** Invokes native `libggml-base.so` (`ggml_quantize_chunk`) per 256-column superblock with exact Schur-complement error propagation across sequential quantized layers (`-64.4%` `IQ2_XXS` quantization MSE before polish).
- **Coupled Ridge-Heal NAR Pruning (`6144 -> 3328 / 3840 / 4608`):** Solves closed-form damped Ridge on surviving `down_proj` weights before GPTQ to absorb dropped neurons' residual energy.
- **2-Round On-Policy Student-Trajectory RK2 Velocity Polish (`v20c_v17f_ar_nar3840_088g.py`):** Collects student-ODE states at RK2 steps `{4, 8, 12, 15}`, labels them with the full `Q8_0` 6144-wide teacher, and optimizes `+0 B` superblock scales/norms/pos with temporal-diff loss (`0.1385 -> 0.0857` open ODE16 MSE, `0.0300 -> 0.0114` tail low-pass).
- **Forensic Vocal-Margin Autopsy (`V20` Rejected at `1/12` 4-Stem):** Proved that `V20`'s `NAR-4608` had `-59 dB` clean stems on paired-6, while unguarded AR logit distillation against a borderline teacher with unfiltered `v5_sax` data dropped AR's zero-shot vocal margin to `-0.294` (triggering late-track vocal bleed after `t = 20s`).
- **Why Sub-1 GiB Didn't Beat `V6.8` by Ear Yet:** Keeping `V6.8`'s musical soul at `< 0.90 GiB` requires pairing `V6.8`-style AR with a zero-`IQ2_XXS` `NAR-5120` (avoiding both `V19b`'s `IQ2_XXS` sub-bass whoomps and `V20c`'s stiffer `V17f` AR) — a clean next target once we finish releasing `YUE2_chantless_1.3B`.

---

## 4. Supporting Research Data Points: AR→NAR KV Geometry & Anti-Sinks (`PK-EXP1` – `PK-EXP4`)

As an extra supporting diagnostic during compression calibration (`scripts/probes/`), we measured three useful geometric properties of YuE2-3B:
- **Inverted Attention Anti-Sinks (`PK-EXP1`):** Layer-0 Value exhibits a `3.35×` Token-0 sink (`K = 2.51×`), while Layers 1–27 exhibit **inverted anti-sinks (`0.06×–0.21×` body RMS)**. Splitting Token 0 during closed-form calibration cuts frozen-NAR ODE16 MSE by **`-41.1%`** (`0.04814 -> 0.02835`).
- **Zero-Byte NAR Value Gauge (`PK-EXP4`):** Absorbing per-KV-head alignment $M_h$ into $W_o' = W_o M^\top$, $W_v' = M^{-\top} W_v$ aligns student AR values at `+0 B` / `+0 FLOPs` when gated by held-out ODE16 verification.
- **Rigid Procrustes Preserves the Chantless Manifold (`PK-EXP3`):** Swapping Base prompt hidden states into a frozen Chantless AR via **Rigid Orthogonal Procrustes** (calibrated on 52 non-sax tracks) achieved **`9/9` sax tracking** and `+0.35 PQ` (`7.85 -> 8.20`), whereas **Flexible Ridge** broke the instrumental subspace and reverted the frozen model to garbled chanting (`1/3` sax, `CE 6.77`).

---

## 5. Runtime Note (Stock `audiocpp_cli` VAE Constraint)

We verified in `oobleck_audio_vae_runtime.cpp` that stock `audiocpp_cli` unconditionally loads both the encoder and decoder tensors of `yue2-vae-f16.gguf` (`252.93 MiB`) at exact F16 shapes. Rather than shipping a broken or non-standard VAE, `YUE2_chantless_1.3B` keeps the untouched stock `yue2-vae-f16.gguf` and reports both AR+NAR (`1.289 GiB`) and true all-in (`1.536 GiB`) sizes transparently.
