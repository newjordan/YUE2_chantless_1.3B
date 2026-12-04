# Quickstart: Running `YUE2_chantless_1.3B` Locally (`1.29 GiB` AR+NAR / `1.54 GiB` All-In)

`YUE2_chantless_1.3B` (internal build `V6.8`) runs on **stock `audiocpp_cli`** (Intel SYCL, Apple Metal, or CPU) with zero custom C++ changes.

## 1. Required Model Directory Layout

Download the `YUE2_chantless_1.3B` model bundle so your folder looks like:

```text
YUE2_chantless_1.3B/
├── yue2-3b-q8_0.gguf                # 1,384,256,000 B (1.2892 GiB) — AR-6144 + NAR-6144 (Q4_K / IQ3_S)
├── yue2-vae-f16.gguf                #   265,218,656 B (252.93 MiB) — Stock F16 Oobleck VAE
└── sidecars/
    ├── yue2-model-config.json       # Unpruned 6144 width
    ├── yue2-qwen.tiktoken
    └── spec_vocab_map.json
```

Verify the model checksum before running:

```bash
sha256sum YUE2_chantless_1.3B/yue2-3b-q8_0.gguf
# Expected:
# 80855b1894f2b4a879c897ff902ed0f152266c844951ef387828c921b1971223
```

## 2. Generate a 58-Second Pure-Instrumental Track (48 kHz Stereo WAV)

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

### Recommended Prompting Tips
- Always pass `--cot melody` and `--lyrics "[Instrumental]"`.
- End your `--style` string with `purely instrumental, no vocals, no singing`.
- Expected runtime on Intel Arc Pro B70 SYCL: **~24 seconds** for a full **58-second** 48 kHz stereo track (`~2.4×` real-time).

## 3. Regenerating All 7 Research Figures

```bash
uv run --with matplotlib --with numpy --with scipy python3 scripts/generate_figures.py
```
