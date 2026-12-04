"""Score the neighborhood of a measured harmonic turn in the verified training harvest."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from audit_brush_flow import PROMPTS, ClapModel, ClapProcessor, metrics


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    for name in ("manifest", "turns", "wav_root", "output"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = "laion/clap-htsat-unfused"
    clap = ClapModel.from_pretrained(model, local_files_only=True).eval()
    proc = ClapProcessor.from_pretrained(model, local_files_only=True)
    tokens = proc(text=PROMPTS, return_tensors="pt", padding=True)
    prompts = torch.nn.functional.normalize(
        clap.text_projection(clap.text_model(**tokens).pooler_output)
    )
    manifest = json.loads(args.manifest.read_text())
    turns = json.loads(args.turns.read_text())
    scores = []
    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "turn.wav"
        for track, windows in sorted(turns.items()):
            if not windows or manifest[track]["bleed"]:
                continue
            path = args.wav_root / manifest[track]["wav"]
            with sf.SoundFile(path) as f:
                for start, end in windows[:2]:
                    # Twelve seconds give the flow correlation five adjacent changes.
                    mid = (start + end) / 50
                    first = max(0, min(round((mid - 6) * f.samplerate), len(f) - 12 * f.samplerate))
                    f.seek(first)
                    y = f.read(12 * f.samplerate, dtype="float32")
                    if len(y) < 8 * f.samplerate:
                        continue
                    sf.write(clip, y, f.samplerate, subtype="FLOAT")
                    row = metrics(clip, clap, proc, prompts)
                    assert np.isfinite(list(row.values())).all()
                    scores.append(
                        dict(
                            track=track,
                            start=start,
                            end=end,
                            window_s=[first / f.samplerate, (first + len(y)) / f.samplerate],
                            **row,
                        )
                    )
    with args.output.open("x") as f:
        json.dump(scores, f, allow_nan=False)
    print(len(scores), "transition windows", flush=True)


if __name__ == "__main__":
    main()
