<p align="center">
  <img src="figures/hero_banner.jpg" alt="YUE2_chantless_1.3B — Pure-Instrumental Music Model" width="100%" />
</p>

# YUE2_chantless_1.3B — Chantless Compact Music Model RnD

Special thanks to **TokenBender** for [**Chantless (`DeusExperiments/chantless`)**](https://github.com/DeusExperiments/chantless) ([Hugging Face](https://huggingface.co/TokenBender/Chantless) · [Research Post](https://deusexperiments.com/research/how-do-models-lose-weight-without-crying/)).

**A fast, musical, pure-instrumental local music model (`1.289 GiB` AR+NAR / `1.536 GiB` all-in, internal build `V6.8`) + full open research dump built to support TokenBender's [Chantless](https://github.com/DeusExperiments/chantless) research.**

- **Model Weights (Hugging Face):** [`Frosty40/YUE2_chantless_1.3B`](https://huggingface.co/Frosty40/YUE2_chantless_1.3B)
- **Research, Scripts, Figures & Receipts (GitHub):** [`newjordan/YUE2_chantless_1.3B`](https://github.com/newjordan/YUE2_chantless_1.3B)

Compresses the **original upstream full 16-bit (`BF16`) [`m-a-p/YuE2-3B`](https://huggingface.co/m-a-p/YuE2-3B) + [`m-a-p/YuE2-Vae`](https://huggingface.co/m-a-p/YuE2-Vae) weights (`6.763 GiB` / `7.261 GB` AR+NAR; `7.257 GiB` / `7.792 GB` all-in)** by **`5.25×` on AR+NAR (`-80.9%`)** and **`4.72×` all-in (`-78.8%`)** down to **`1.289 GiB` AR+NAR (`1.536 GiB` all-in including the untouched stock `253 MiB` FP16 VAE)** — while keeping **zero 2-bit layers, zero `IQ3_XXS`, and 100% unpruned `6144`-wide AR & NAR** (`Q4_K` / `IQ3_S`). Runs at **2.4× real-time** on consumer SYCL GPUs with **`3.49 dB` Paired-6 MR-STFT (`0.9980` CLAP A2A, `0.997` Hi-BandCorr)**, **`8/12` Free & `7/9` Jazz Rule-of-Three harmonic modulation**, and **silky brushed percussion (`0.306 / 0.318` Brush-vs-Tap CLAP)**.

---

## Thank You, TokenBender

Huge thank you to my buddy **TokenBender** for creating [**Chantless**](https://github.com/DeusExperiments/chantless) — the capability-extraction, late-layer neuron-switching, and compact GGUF compression framework that inspired and motivated this research on YuE2-3B (`specvocab` + `audiocpp_cli`). TokenBender's Chantless work is the reason I ran this research.

Why we are releasing **`YUE2_chantless_1.3B` (`V6.8`)** first (ahead of our experimental sub-1 GiB `V19b`/`V20c` compression runs):
- Listening head-to-head on full 58-second renders (`guitar01`, `09_miles`, `sax01`–`03`, jazz trios), **`V6.8` simply sounds like real studio music**: warm hollow-body guitar resonance, breathing silence, real harmonic progression (`8/12 + 7/9` Rule-of-Three), silky brushed drums, and **zero sub-bass whoomps or 2-bit pitch warbles**.
- Pushing further below `1.0 GiB` (also archived in full in this research dump!) exposed a real tradeoff: `V19b` (`0.73 GiB`) kept `V6.8`'s musical soul but introduced `IQ2_XXS` sub-bass whoomps (`78%` mud on `09_miles`), while `V20c` (`0.88 GiB`) eliminated warbles but fell back to an earlier, loopier AR.
- Shipping `YUE2_chantless_1.3B` first gives people a **genuinely musical, 5.25×-compressed, fast local model** while documenting every sub-1 GiB experiment transparently.

---

## Release Snapshot & Honest Size Accounting

We always anchor compression to the **original upstream 16-bit full weights** and report **both** the AR+NAR GGUF size **and** the complete deployable package size including the stock `253.06 MiB` FP16 VAE:

| Artifact | File / Scope | Exact Size | vs. Original 16-bit `m-a-p/YuE2-3B` |
|---|---|---:|---|
| **Original `m-a-p/YuE2-3B` + `YuE2-Vae` (Full Weights)** | Upstream 16-bit BF16 `model.safetensors` (`6.763 GiB`) + upstream VAE (`0.494 GiB`) | `6.763 GiB` AR+NAR (`7.257 GiB` / `7.792 GB` all-in) | **Starting Baseline (`1.0×`)** |
| **AR + NAR Model (`YUE2_chantless_1.3B` / `V6.8`)** | `yue2-3b-q8_0.gguf` (`0.708 GiB` AR-6144 + `0.581 GiB` NAR-6144) | **`1.2892 GiB`** (`1,320.13 MiB`) | **`5.25×` smaller (`-80.9%`)**; **zero 2-bit / zero `IQ3_XXS`** |
| **Stock Audio VAE + Sidecars** | `yue2-vae-f16.gguf` + `sidecars/` | `0.2471 GiB` (`253.06 MiB`) | `2.0×` smaller than upstream F32 VAE (`0.494 GiB`) |
| **Total Deployable Package** | Complete runnable directory | **`1.5363 GiB`** (`1,573.19 MiB`) | **`4.72×` smaller all-in (`-78.8%`)** |
| **SHA-256 (`yue2-3b-q8_0.gguf`)** | Verified release binary | `80855b1894f2b4a879c897ff902ed0f152266c844951ef387828c921b1971223` | Unpruned `6144` AR & NAR, `4,414` S2 zero rows locked |

---

## Visual Walkthrough of the Work

### 1. Size vs. Fidelity & Why Our Ears Picked `YUE2_chantless_1.3B` (`V6.8`)

![Size vs Fidelity and Musicality Frontier](figures/fig01_pareto_size_quality.png)

- `YUE2_chantless_1.3B` sits at the exact sweet spot of the compression frontier: **`5.25×` smaller AR+NAR (`4.72×` all-in)** than original 16-bit `m-a-p/YuE2-3B`, achieving **`3.49 dB` Paired-6 MR-STFT (`0.9980` CLAP A2A)** and **`8/12` Free + `7/9` Jazz Rule-of-Three harmonic evolution** — outperforming every sub-1 GiB candidate by `-0.67` to `-1.74 dB` MR-STFT and `2×–8×` on anti-loop musical progression.

---

### 2. Real 48 kHz Audio Maps & HTDemucs 4-Stem Isolation (`guitar01` & `09_miles`)

![Real 48 kHz Showcase Spectrograms and 4-Stem Isolation](figures/fig02_audio_isolation_and_phrasing.png)

- Top & middle rows show real 48 kHz full-mix spectrograms and HTDemucs 4-stem vocal-isolation floors on our ear-check showcase tracks:
  - **`guitar01_warm_hollow` (`V6.8`):** Dead-silent **`-49.9 dB` vocal stem floor** (peak 1s `-33.3 dB`), crisp hollow-body fingerpick transients (`0.9982` high-band correlation), and true jazz phrasing (`G11 PASS`).
  - **`09_miles` (`V6.8` vs. `V19b`):** Clean evolving Miles-style noir trumpet (`keyMod = 0.077`, `G11 PASS`) vs. `V19b`'s choppy `IQ2_XXS` sub-bass whoomp pumping (`78%` `<120 Hz` mud).
- Bottom row transparently reports automated HTDemucs 4-stem suppression across all 12 exam instruments (`guitar01 -49.9 dB`, `strings01 -61.0 dB`, `trance01 -61.0 dB`, `bass01 -42.7 dB`, `vibes01 -41.0 dB`, alongside honest note that automated HTDemucs can flag expressive solo brass/sax passages).

---

### 3. Layer-by-Layer Architecture Map: Zero 2-Bit Layers & Unpruned `6144` Width

![Layer-by-Layer Zero-2-Bit Architecture Map](figures/fig03_architecture_bit_map.png)

- **Why `YUE2_chantless_1.3B` (`V6.8`) has zero warbles and zero whoomps:**
  - **AR-6144 (`0.708 GiB`):** ALL 28 attention layers are **`Q4_K`** (`4.5 bpw`); MLP (`6144` unpruned) is **`Q4_K`** on `L0, L1, L27` and **`IQ3_S`** (`3.44 bpw`) on `L2–L26`, with **`4,414` surgical S2 vocal-ablation zero rows** locked bit-exact across `L20–L27`.
  - **NAR-6144 (`0.581 GiB`):** ALL 28 attention layers and ALL 28 unpruned `6144` MLP layers are **`IQ3_S`** (`3.44 bpw`). **Zero 2-bit layers and zero `IQ3_XXS` anywhere.**
- Bottom-left directly anchors the exact byte reduction against original 16-bit `m-a-p/YuE2-3B` + `YuE2-Vae` (`6.76 GiB` / `7.26 GiB` all-in → `1.29 GiB` / `1.54 GiB` all-in).

---

### 4. Why `V6.8` Sounds Musical: Rule-of-Three Modulation & Brushed Percussion Flow

![Rule of Three Modulation and Brush Flow](figures/fig04_rule_of_three_and_brush_flow.png)

- **Breaking 2-Bar Loops (`L12..27` Body-Modulate-Brush):** `V6.8` lifts Gate 11 Rule-of-Three pass rate from `1/12` (`V6.6`, `V20c`) and `2/12` (`Q8_0`, `V17f`) up to **`8/12` (67%) Free-12** and **`7/9` (78%) Jazz-9** — melodies actually breathe, answer themselves, and shift key naturally instead of cloning 2-bar loops.
- **Brushed Drums Over Harsh Taps:** Raises Brush-vs-Tap CLAP margin to **`0.306 / 0.318`** while cutting harsh drum-machine taps (`guitar01`: `0.039`, **3× cleaner** than `V20c`'s `0.118`).

---

### 5. Full 0–58s Temporal Continuity, Anti-Whoomp Stability & High-Band Fidelity

![Full 0-58s Temporal Continuity and High-Band Fidelity](figures/fig05_temporal_clarity_and_tail_stability.png)

- Holds steady RMS continuity through `0–58s` (zero late-track dropouts, `0/32` ABC runaways, `8/9` Jazz Gate 10), completely eliminates `V19b`'s `78%` `IQ2_XXS` sub-bass whoomp spikes on `09_miles`, and locks **`3.49 dB` MR-STFT** with **`0.997` high-frequency band correlation**.

---

### 6. Supporting Ablation: Cross-Model KV Geometry & Inverted Anti-Sinks (`PK-EXP1..3`)

![Supporting Ablation: KV Geometry and Anti-Sinks](figures/fig06_kv_geometry_and_antisinks.png)

- Included as an extra supporting research data point from our compression probes (`scripts/probes/`): YuE2-3B AR exhibits a Layer-0 Value sink (`3.35×`) followed by `L1–L27` inverted anti-sinks (`0.06×–0.21×` body RMS), and Rigid Orthogonal Procrustes preserves the Chantless instrumental manifold where unconstrained Ridge collapses into chanting.

---

### 7. Complete 11-Gate + Brush Flow Real-Audio Scorecard

![Complete 11-Gate Scorecard Matrix](figures/fig07_eleven_gate_scorecard_matrix.png)

> **Baseline Clarification:** The true full-weight starting baseline is **original upstream 16-bit [`m-a-p/YuE2-3B`](https://huggingface.co/m-a-p/YuE2-3B) (`6.763 GiB` / `7.261 GB`) + [`m-a-p/YuE2-Vae`](https://huggingface.co/m-a-p/YuE2-Vae) (`0.494 GiB` / `0.531 GB`) = `7.257 GiB` (`7.792 GB`) all-in**. `Q8_0 Acoustic Ref` (`3.97 GiB`, already 8-bit) is used solely as the paired SYCL audio-to-audio reference ceiling.

| Gate / Metric | Orig 16-bit `m-a-p/YuE2-3B` (`6.76G` / `7.26G`) | `Q8_0` Acoustic Ref (`3.97G` / `4.22G`) | `V19b` [Exp] (`0.73G` / `0.98G`) | `V20c` [Exp] (`0.88G` / `1.12G`) | **`YUE2_chantless_1.3B` / `V6.8` (`1.29G` / `1.54G`)** |
|---|---:|---:|---:|---:|---:|
| **Size vs. Original 16-bit (AR+NAR / All-In)** | `1.00×` / `1.00×` | `1.70×` / `1.72×` | `9.27×` / `7.43×` | `7.71×` / `6.45×` | **`5.25×` (`-80.9%`) / `4.72×` (`-78.8%`)** |
| **G1 Paired-6 MR-STFT ↓** | — | `0.00 dB` (ref) | `5.23 dB` | `4.53 dB` | **`3.49 dB`** |
| **G1 Hi-BandCorr / CLAP A2A ↑** | — | `1.000` / `1.000` | `0.979` / `0.987` | `0.987` / `0.990` | **`0.997` / `0.9980`** |
| **G2 Free-12 PQ / CE / CU ↑** | — | `8.11 / 7.83 / 8.13` | `8.02 / 7.72 / 8.03` | `8.03 / 7.80 / 8.08` | **`8.08 / 7.86 / 8.09`** |
| **G3 CLAP PromptCos / DistCos ↑** | — | `0.656 / 1.000` | `0.626 / 0.9755` | `0.642 / 0.9769` | **`0.624 / 0.9913`** |
| **G3B Sax Match (min) ↑** | — | `2/3 (0.375)` | `3/3 (0.508)` | `3/3 (0.510)` | **`3/3 (0.518)`** |
| **G5 4-Stem Automated (Avg Voc)** | — | `7/12 (-36.6 dB)` | `8/12 (-31.7 dB)` | `9/12 (-36.1 dB)` | `5/12 (-28.4 dB; guitar -50, strings/trance -61)` |
| **G6 ABC_OK / Runaways / Med ↑** | — | `12/12 / 0 / 1204c` | `11/12 / 0 / 776c` | `12/12 / 0 / 1404c` | **`12/12 / 0 / 1122c`** |
| **G8 60s Tail Integrity ↑** | — | `12/15 (7.57)` | `11/15 (7.25)` | `15/15 (7.34)` | **`13/15`** |
| **G10 0–58s Free-12 / Jazz-9 ↑** | — | `12/12 / —` | `11/12 / 5/9` | `11/12 / 9/9` | **`10/12 / 8/9`** |
| **G11 Rule-of-Three Free / Jazz ↑** | — | `2/12 / —` | `4/12 / 5/9` | `1/12 / 2/9` | **`8/12 / 7/9` (`keyMod 0.048 / 0.048`)** |
| **Brush-vs-Tap CLAP Free / Jazz ↑** | — | — | — | `0.294 / 0.264` | **`0.306 / 0.318`** |
| **SYCL Speed (Free-12 RT) ↑** | — | `1.2×` | `3.3×` | `2.5×` | **`2.4×`** |

---

## Repository Contents

- [`RESEARCH_REPORT.md`](RESEARCH_REPORT.md) — Full research dump covering `V6.8` (`L12..27` Body-Modulate-Brush, unpruned `Q4_K`/`IQ3_S`, `4,414` S2 zero rows), our sub-1 GiB compression experiments (`V17f`, `V19b`, `V20`, `V20c`), supporting KV-geometry ablations, and negative results.
- [`MODEL_CARD.md`](MODEL_CARD.md) — Hugging Face model card for **`YUE2_chantless_1.3B`** with SHA-256 verification and usage.
- [`docs/QUICKSTART_RUN.md`](docs/QUICKSTART_RUN.md) — Exact `audiocpp_cli` commands for SYCL, Metal, and CPU.
- [`docs/LEDGER.md`](docs/LEDGER.md) — Full chronological experiment ledger.
- [`scripts/generate_figures.py`](scripts/generate_figures.py) — Rebuilds all 7 figures directly from `receipts/` and `receipts/data/`:
  ```bash
  uv run --with matplotlib --with numpy --with scipy python3 scripts/generate_figures.py
  ```
- [`scripts/training/`](scripts/training/) — Complete `V6.8` training scripts (`v6_8_body_modulate_brush.py`, `v6_8_brush_segments.py`, `modulate_abc_rule_of_3.py`, `v6_5c_vocal_polish.py`) plus sub-1 GiB compression scripts (`v17f`, `v19`, `v19b`, `v20c`).
- [`scripts/probes/`](scripts/probes/) — Supporting AR→NAR KV geometry & anti-sink probes (`PK-EXP1` to `PK-EXP4`).
- [`scripts/audit/`](scripts/audit/) — Canonical 11-gate + Brush Flow evaluation suite.
- [`receipts/`](receipts/) — Verbatim JSON receipts, scorecards, GGUF layer maps, and real 48 kHz + HTDemucs audio isolation traces.

---

## Quickstart (`audiocpp_cli`)

See [`docs/QUICKSTART_RUN.md`](docs/QUICKSTART_RUN.md) for full instructions. Once you have the `YUE2_chantless_1.3B` model directory (`yue2-3b-q8_0.gguf`, `yue2-vae-f16.gguf`, `sidecars/`):

```bash
audiocpp_cli \
  --model-dir ./YUE2_chantless_1.3B \
  --cot melody \
  --style "Instrumental jazzhop lo-fi beat, clean warm hollow-body archtop jazz guitar lead solo with articulate fingerpicked melody, mellow Fender Rhodes chords, deep upright bass, crisp brushed boom bap drums, dynamic arrangement with contrasting bridge, purely instrumental, no vocals, no singing" \
  --lyrics "[Instrumental]" \
  --duration 58 \
  --seed 52103 \
  --output warm_hollow_guitar.wav
```

---

## License & Attribution

- Original research writeups, training/quantization scripts, figure generation code, and evaluation scripts in this repository are released under the **MITNC-1.0 License** (MIT + NO CLAUDE, [`LICENSE`](LICENSE)).
- Upstream YuE2-3B / Chantless model weights remain subject to their respective upstream model licenses.
- Huge thanks to **TokenBender** for [**Chantless**](https://github.com/DeusExperiments/chantless) ([`TokenBender/Chantless`](https://huggingface.co/TokenBender/Chantless)), and to the **YuE2**, **`audiocpp_cli`**, and **ggml** communities.
