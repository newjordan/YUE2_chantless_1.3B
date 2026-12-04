---
license: apache-2.0
tags:
  - music-generation
  - audio
  - gguf
  - yue2
  - chantless
  - instrumental
  - jazz
  - lofi
  - quantization
pipeline_tag: text-to-audio
---

# YUE2_chantless_1.3B — Chantless Compact Music Model RnD

Special thanks to **TokenBender** for [**Chantless (`DeusExperiments/chantless`)**](https://github.com/DeusExperiments/chantless) ([Hugging Face](https://huggingface.co/TokenBender/Chantless) · [Research Post](https://deusexperiments.com/research/how-do-models-lose-weight-without-crying/)).

![YUE2_chantless_1.3B — Pure-Instrumental Music Model](figures/hero_banner.jpg)

A studio-grade, musical, pure-instrumental 48 kHz music generation model (`1.29 GiB` AR+NAR / `1.54 GiB` All-In; internal build **`V6.8-Body-Modulate-Brush`**) built on **YuE2-3B** (`specvocab` + native `audiocpp_cli`) and inspired by **TokenBender's [Chantless](https://github.com/DeusExperiments/chantless)** framework.

## Listen to Model Output (58s Full Renders · 48 kHz Stereo)

Direct unedited outputs from this exact `1.29 GiB` (`1.54 GiB` all-in) GGUF checkpoint rendered locally on `audiocpp_cli` (~24s generation time per 58s track):

**1. Warm Hollow-Body Guitar (`guitar01_warm_hollow` · V6.8)** — `-49.9 dB` 4-stem vocal floor, `keyMod 0.103`, Gate 11 PASS ([direct MP3](https://huggingface.co/Frosty40/YUE2_chantless_1.3B/resolve/main/samples/guitar_v68.mp3))

<audio controls src="https://huggingface.co/Frosty40/YUE2_chantless_1.3B/resolve/main/samples/guitar_v68.mp3"></audio>

**2. Miles Noir Trumpet (`jazz03_miles_silent_noir` · V6.8)** — breathing space, `keyMod 0.077`, Gate 10 & 11 PASS, zero sub-bass whoomps ([direct MP3](https://huggingface.co/Frosty40/YUE2_chantless_1.3B/resolve/main/samples/miles_v68.mp3))

<audio controls src="https://huggingface.co/Frosty40/YUE2_chantless_1.3B/resolve/main/samples/miles_v68.mp3"></audio>

## Quick Facts & Honest Size Accounting

- **Companion GitHub Research Dump (code, audio isolation maps, 11-gate audit suite, all 7 figures & verbatim receipts):** [`newjordan/YUE2_chantless_1.3B`](https://github.com/newjordan/YUE2_chantless_1.3B)
- **Original Upstream [`m-a-p/YuE2-3B`](https://huggingface.co/m-a-p/YuE2-3B) + [`m-a-p/YuE2-Vae`](https://huggingface.co/m-a-p/YuE2-Vae) (Full 16-bit Weights):** `6.763 GiB` (`7.261 GB`) AR+NAR + `0.494 GiB` (`0.531 GB`) upstream VAE = **`7.257 GiB` (`7.792 GB`) all-in**
- **AR + NAR GGUF (`yue2-3b-q8_0.gguf`):** **`1.2892 GiB`** (`1,320.13 MiB` / `1,384,256,000 B`) — **`5.25×` smaller (`-80.9%`)** than original 16-bit `m-a-p/YuE2-3B`
- **Stock FP16 VAE + sidecars:** `0.2471 GiB` (`253.06 MiB`, `2.0×` smaller than upstream F32 VAE `0.494 GiB`)
- **Total Deployable Package (All-In):** **`1.5363 GiB`** (`1,573.19 MiB` / `1.6496 GB`) — **`4.72×` smaller all-in (`-78.8%`)** than original 16-bit `m-a-p/YuE2-3B` + `YuE2-Vae`
- **Quantization:** **Zero 2-bit layers and zero `IQ3_XXS` anywhere** — unpruned `6144`-wide AR (`Q4_K` all 28 attn, `Q4_K`/`IQ3_S` MLP) + unpruned `6144`-wide NAR (`IQ3_S` all 28 attn & MLP)
- **Speed:** `~2.4×` real-time on Intel Arc Pro B70 SYCL (58s 48 kHz stereo track in ~24 seconds)
- **SHA-256 (`yue2-3b-q8_0.gguf`):** `80855b1894f2b4a879c897ff902ed0f152266c844951ef387828c921b1971223`

## Credits & Acknowledgements

Huge thank you to my buddy **TokenBender** for creating [**Chantless**](https://github.com/DeusExperiments/chantless) ([`TokenBender/Chantless`](https://huggingface.co/TokenBender/Chantless)) — the capability-extraction, late-layer neuron-switching, and compact GGUF compression framework that inspired this work on YuE2-3B (`specvocab` + `audiocpp_cli`). This model and its companion open research dump ([`newjordan/YUE2_chantless_1.3B`](https://github.com/newjordan/YUE2_chantless_1.3B)) are shared to support TokenBender's Chantless research and give people a genuinely musical, compact, fast local music generator.

## Why `YUE2_chantless_1.3B` (`V6.8`) Is Our Flagship Release

1. **Zero 2-Bit Warbles or Sub-Bass Whoomps (`3.49 dB` MR-STFT, `0.9980` CLAP A2A, `0.997` Hi-BandCorr):**
   - Keeping unpruned `6144` width and `Q4_K` / `IQ3_S` precision across all 56 AR+NAR layers preserves real hollow-body guitar resonance, warm felt piano, breathy sax/trumpet, and clean 60-second tails without 2-bit artifacts.
2. **Real Musical Progression & Harmonic Modulation (`L12..27` Body-Modulate-Brush):**
   - Breaks the 2-bar repetition trap: **`8/12` Free-12** and **`7/9` Jazz-9** pass Gate 11 Rule-of-Three modulation (vs. `2/12` on `Q8_0` and `1/12` on pre-`V6.8` models), with natural in-key `keyMod = 0.048`.
3. **Silky Brushed Percussion (`0.306 / 0.318` Brush-vs-Tap CLAP):**
   - Trained with brushed-drum vs. harsh-tap contrast so drums sit naturally inside the musical pocket instead of clacking mechanically.
4. **`4,414` Surgical S2 Vocal-Ablation Zero Rows Locked in `L20–L27`:**
   - Clean pure-instrumental floor (`guitar01 -49.9 dB`, `strings01 -61.0 dB`, `trance01 -61.0 dB`, `bass01 -42.7 dB`, `vibes01 -41.0 dB`).

## Verified 11-Gate Benchmarks (48 kHz Stereo SYCL Renders)

![Size vs Fidelity and Musicality Frontier](figures/fig01_pareto_size_quality.png)

![Real 48 kHz Audio Maps and 4-Stem Isolation](figures/fig02_audio_isolation_and_phrasing.png)

![Zero-2-Bit Unpruned 6144 Architecture Map](figures/fig03_architecture_bit_map.png)

![Rule of Three Modulation and Brush Flow](figures/fig04_rule_of_three_and_brush_flow.png)

![Complete 11-Gate Scorecard Matrix](figures/fig07_eleven_gate_scorecard_matrix.png)

| Metric | Orig 16-bit `m-a-p/YuE2-3B` (`6.76G` / `7.26G`) | `Q8_0` Acoustic Ref (`3.97G`) | **`YUE2_chantless_1.3B` (`1.29G` / `1.54G`)** |
|---|---:|---:|---:|
| **Size vs. Original 16-bit (AR+NAR / All-In)** | `1.00×` / `1.00×` | `1.70×` / `1.72×` | **`5.25×` (`-80.9%`) / `4.72×` (`-78.8%`)** |
| **G1 Paired-6 MR-STFT ↓** | — | `0.00 dB` (ref) | **`3.49 dB`** |
| **G1 Hi-BandCorr / CLAP A2A ↑** | — | `1.000 / 1.000` | **`0.997 / 0.9980`** |
| **G2 Free-12 AudioBox PQ / CE / CU ↑** | — | `8.11 / 7.83 / 8.13` | **`8.08 / 7.86 / 8.09`** |
| **G3 CLAP PromptCos / DistCos ↑** | — | `0.656 / 1.000` | **`0.624 / 0.9913`** |
| **G3B Sax Tracking (min) ↑** | — | `2/3 (0.375)` | **`3/3 (0.518)`** |
| **G6 ABC Stability / Runaways ↑** | — | `12/12 / 0` | **`12/12 / 0 (med 1122c)`** |
| **G8 60s Tail Integrity ↑** | — | `12/15` | **`13/15`** |
| **G10 0–58s Free-12 / Jazz-9 ↑** | — | `12/12 / —` | **`10/12 / 8/9`** |
| **G11 Rule-of-Three Free / Jazz ↑** | — | `2/12 / —` | **`8/12 / 7/9` (`keyMod 0.048`)** |
| **Brush-vs-Tap CLAP Free / Jazz ↑** | — | — | **`0.306 / 0.318`** |

## Files in Model Bundle

```text
YUE2_chantless_1.3B/
├── yue2-3b-q8_0.gguf                # 1,384,256,000 B (1.2892 GiB) — AR-6144 + NAR-6144 (Q4_K / IQ3_S)
├── yue2-vae-f16.gguf                #   265,218,656 B (252.93 MiB) — Stock F16 Oobleck VAE
└── sidecars/
    ├── yue2-model-config.json       # Unpruned intermediate_size = 6144
    ├── yue2-qwen.tiktoken
    └── spec_vocab_map.json
```

## Known Limitations

- Designed for **purely instrumental** jazz, lo-fi, chamber, ambient, and electronic music (`--cot melody`, `--lyrics "[Instrumental]"`).
- Requires the stock `253 MiB` FP16 VAE alongside the `1.289 GiB` AR+NAR GGUF when running stock `audiocpp_cli`.
- Automated HTDemucs 4-stem scoring flags expressive solo sax/brass harmonics on a few tracks (`5/12` automated pass); if you need strict automated 4-stem gating over musicality, see the sub-1 GiB experimental comparisons in our companion GitHub research dump.
