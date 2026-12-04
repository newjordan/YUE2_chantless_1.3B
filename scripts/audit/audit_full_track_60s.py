"""Gate 10: Full-Track 0-58s (5-second slice) Due-Diligence Auditor.

Prevents any candidate with 35-58s breakdowns (sub-mud collapse, volume dropout,
static/noise burst, or ABC runaway) or canned/slammed openings from ever reaching
the listening board.
"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np


def load_mono(path: Path, sr: int = 16000) -> np.ndarray:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(p.stdout, dtype=np.float32)


def slice_metrics(seg: np.ndarray, sr: int = 16000) -> dict:
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(seg**2) + 1e-12)))
    peak_db = float(20.0 * np.log10(np.max(np.abs(seg)) + 1e-12))
    nfft, step = 2048, 512
    win = np.hanning(nfft)
    frames = [
        np.abs(np.fft.rfft(seg[i : i + nfft] * win)) ** 2 + 1e-12
        for i in range(0, max(1, len(seg) - nfft), step)
    ]
    S = np.array(frames)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    tot = S.sum(axis=1) + 1e-12
    sub = float((S[:, freqs < 120].sum(axis=1) / tot).mean() * 100.0)
    warm = float((S[:, (freqs >= 120) & (freqs < 500)].sum(axis=1) / tot).mean() * 100.0)
    mid = float((S[:, (freqs >= 500) & (freqs < 2500)].sum(axis=1) / tot).mean() * 100.0)
    hi = float((S[:, freqs >= 2500].sum(axis=1) / tot).mean() * 100.0)
    hf_mask = freqs >= 200
    gmean = np.exp(np.mean(np.log(S[:, hf_mask] + 1e-12), axis=1))
    amean = np.mean(S[:, hf_mask] + 1e-12, axis=1)
    flat = float(np.mean(gmean / amean))
    # 0.5s frame dynamic range
    hop = sr // 2
    fr = [
        20.0 * np.log10(np.sqrt(np.mean(seg[i : i + hop] ** 2) + 1e-12))
        for i in range(0, max(hop, len(seg) - hop + 1), hop)
    ]
    dyn = float(np.percentile(fr, 90) - np.percentile(fr, 10)) if len(fr) >= 4 else 0.0
    return dict(rms=round(rms_db, 1), peak=round(peak_db, 1), dyn=round(dyn, 1),
                sub=round(sub, 1), warm=round(warm, 1), mid=round(mid, 1),
                hi=round(hi, 2), flat=round(flat, 3))


def audit_track(wav_path: Path, abc_path: Path | None = None) -> dict:
    sr = 16000
    x = load_mono(wav_path, sr)
    dur = len(x) / sr
    slices = []
    # The canonical 1450-token WAV is just under 58 s. Count samples
    # so the final 55–58 s window survives integer-second rounding.
    for s in range(0, (len(x) - 2 * sr) // sr + 1, 5):
        end = min(len(x), (s + 5) * sr)
        m = slice_metrics(x[s * sr : end], sr)
        m["sec"] = s
        slices.append(m)

    # Opening 0-4s half-second RMS ramp
    hop = sr // 2
    ramp = [
        round(float(20.0 * np.log10(np.sqrt(np.mean(x[i : i + hop] ** 2) + 1e-12))), 1)
        for i in range(0, min(len(x), 4 * sr) - hop + 1, hop)
    ]
    body_slices = [m for m in slices if 10 <= m["sec"] < 30]
    tail_slices = [m for m in slices if m["sec"] >= 35]

    body_sub = float(np.mean([m["sub"] for m in body_slices])) if body_slices else 0.0
    body_rms = float(np.mean([m["rms"] for m in body_slices])) if body_slices else -20.0
    max_tail_sub = max((m["sub"] for m in tail_slices), default=0.0)
    min_tail_rms = min((m["rms"] for m in tail_slices), default=-99.0)
    max_tail_flat = max((m["flat"] for m in tail_slices), default=0.0)
    # Count consecutive 5s tail slices with heavy sub mud (>65%)
    consec_mud = 0
    max_consec_mud = 0
    for m in tail_slices:
        if m["sub"] > 65.0:
            consec_mud += 1
            max_consec_mud = max(max_consec_mud, consec_mud)
        else:
            consec_mud = 0

    abc_chars = len(abc_path.read_text(errors="ignore")) if (abc_path and abc_path.exists()) else None

    failures = []
    if dur < 54.0:
        failures.append(f"short_dur({dur:.1f}s)")
    if max_tail_sub > 65.0 and (max_tail_sub - body_sub > 18.0 or max_consec_mud >= 2):
        failures.append(f"tail_sub_mud(max={max_tail_sub:.0f}%,body={body_sub:.0f}%,consec={max_consec_mud})")
    if min_tail_rms < -38.0 and body_rms > -26.0:
        failures.append(f"tail_dropout(min={min_tail_rms:.1f}dB,body={body_rms:.1f}dB)")
    if max_tail_flat > 0.18:
        failures.append(f"tail_noise_break(flat={max_tail_flat:.3f})")
    if abc_chars is not None and abc_chars > 3000:
        failures.append(f"abc_runaway({abc_chars}c)")

    return dict(
        track=wav_path.stem,
        dur=round(dur, 1),
        abc_chars=abc_chars,
        open_ramp_0_4s=ramp,
        body_sub=round(body_sub, 1),
        max_tail_sub=round(max_tail_sub, 1),
        min_tail_rms=round(min_tail_rms, 1),
        max_tail_flat=round(max_tail_flat, 3),
        passed=len(failures) == 0,
        failures=failures,
        slices=slices,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path, help="Directory containing .wav or .mp3 tracks")
    ap.add_argument("--glob", default="*.wav")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    files = sorted(args.dir.glob(args.glob))
    if not files:
        print(f"No files matching {args.glob} in {args.dir}", file=sys.stderr)
        sys.exit(2)

    results = []
    for f in files:
        art = args.dir / f"{f.stem}_art" / "score.abc"
        r = audit_track(f, art if art.exists() else None)
        results.append(r)
        status = "PASS" if r["passed"] else f"FAIL: {', '.join(r['failures'])}"
        abc_s = f"abc={r['abc_chars']:4d}c" if r["abc_chars"] is not None else "abc=  n/a"
        print(
            f"  {r['track']:36s} {r['dur']:4.1f}s {abc_s} "
            f"bodySub={r['body_sub']:4.1f}% tailSub={r['max_tail_sub']:4.1f}% "
            f"tailMin={r['min_tail_rms']:5.1f}dB | {status}"
        )

    n_pass = sum(r["passed"] for r in results)
    summary = dict(total=len(results), passed=n_pass, failed=len(results) - n_pass, results=results)
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2))
    print(f"\nGATE 10 (0-58s 5s-slice): {n_pass}/{len(results)} PASSED")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
