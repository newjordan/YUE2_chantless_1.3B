"""Score full-mix brush texture and drum/harmony coupling with deterministic windows.

The flow proxy correlates changes in percussive energy with changes in harmonic
chroma across adjacent two-second windows. Sign is retained. Use paired tracks.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from audit_rule_of_3 import audit_track
from scipy.ndimage import median_filter
from scipy.signal import resample_poly, stft
from transformers import ClapModel, ClapProcessor

PROMPTS = [
    "warm brushed jazz snare and feathery cymbal sweeps",
    "dry repetitive tap-tap drumstick rim clicks and stiff hi-hat ticks",
]


def metrics(wav, clap, proc, text):
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    z = resample_poly(y, 24000, sr)
    freq, _, spec = stft(z, 24000, nperseg=1024, noverlap=784)
    mag = np.abs(spec)
    harmonic = median_filter(mag, size=(1, 25))
    drum = median_filter(mag, size=(19, 1))
    mask = drum**2 / (drum**2 + harmonic**2 + 1e-15)
    percussive = mag * mask
    select = (freq >= 2000) & (freq <= 10000)
    hi = percussive[select]
    envelope = np.linalg.norm(hi, axis=0)
    active = envelope > max(1e-8, np.quantile(envelope, 0.9) * 0.015)
    sustain = float(np.quantile(envelope, 0.5) / (np.quantile(envelope, 0.95) + 1e-10))
    shimmer = np.exp(np.log(hi + 1e-10).mean(0)) / (hi.mean(0) + 1e-10)
    tick = np.linalg.norm(percussive[(freq >= 2000) & (freq <= 8000)], axis=0)
    spikiness = 20 * np.log10((np.quantile(tick, 0.99) + 1e-10) / (np.sqrt(np.mean(tick**2)) + 1e-10))
    pick = (freq >= 220) & (freq <= 3520)
    pcs = np.rint(69 + 12 * np.log2(freq[pick] / 440)).astype(int) % 12
    chroma = np.stack([(mag * (1 - mask))[pick][pcs == i].sum(0) for i in range(12)])
    n = len(envelope) // 200
    chords = chroma[:, : 200 * n].reshape(12, n, 200).mean(-1)
    chords /= np.maximum(np.linalg.norm(chords, axis=0), 1e-9)
    change = 1 - (chords[:, 1:] * chords[:, :-1]).sum(0)
    energy = np.linalg.norm(percussive, axis=0)[: 200 * n].reshape(n, 200)
    fills = np.log(energy.mean(1) + 1e-9)
    dynamics = np.abs(np.diff(fills))
    flow = np.corrcoef(change, dynamics)[0, 1] if min(change.std(), dynamics.std()) > 1e-9 else 0.0
    wave48 = y if sr == 48000 else resample_poly(y, 48000, sr)
    width = min(480000, len(wave48))
    starts = np.linspace(0, len(wave48) - width, 3, dtype=int)
    inputs = proc(
        audio=[wave48[i : i + width] for i in starts], sampling_rate=48000, return_tensors="pt"
    )
    emb = torch.nn.functional.normalize(clap.audio_projection(clap.audio_model(**inputs).pooler_output))
    sims = (torch.nn.functional.normalize(emb.mean(0), dim=0) @ text.T).tolist()
    return {
        "brush_sustain": sustain,
        "brush_shimmer": float(shimmer[active].mean()) if active.any() else 0.0,
        "tap_crest_db": float(spikiness),
        "drum_flow": float(flow),
        "sec_evol": float(change.mean()),
        "brush_clap": sims[0],
        "tap_clap": sims[1],
        "clap_margin": sims[0] - sims[1],
    }


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path, help="JSON object mapping unique IDs to WAV paths")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = "laion/clap-htsat-unfused"
    clap = ClapModel.from_pretrained(model, local_files_only=True).eval()
    proc = ClapProcessor.from_pretrained(model, local_files_only=True)
    inputs = proc(text=PROMPTS, return_tensors="pt", padding=True)
    text = torch.nn.functional.normalize(clap.text_projection(clap.text_model(**inputs).pooler_output))
    out = {}
    for name, path in json.loads(args.manifest.read_text()).items():
        wav = Path(path).expanduser()
        abc = wav.parent / (wav.stem + "_art") / "score.abc"
        out[name] = {**audit_track(wav, abc), **metrics(wav, clap, proc, text)}
        if len(out) % 10 == 0:
            print(len(out), name, flush=True)
    with args.output.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
