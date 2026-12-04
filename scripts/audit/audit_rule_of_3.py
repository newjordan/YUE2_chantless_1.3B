"""Gate 11: Rule-of-Three Lead Modulation Auditor (ABC + Audio Lead Chroma).

Enforces Jordan's composition rule:
  "don't let anything in the lead repeat 3 times, on the 3rd time always modulate."

Checks every track across both symbolic lead notation (V: Ins ABC) and actual
rendered 48 kHz audio (220-3520 Hz lead-register 12-bin chromagram):
  1. ABC Lead 3x Repeat Check: flags any 1-bar, 2-bar, or 4-bar non-rest melodic
     phrase (exact or pitch-contour) repeated 3 consecutive times in V: Ins.
  2. Audio Lead-Chroma 3x Repeat Check: flags any 3 consecutive phrase windows
     [t, t+L), [t+L, t+2L), [t+2L, t+3L) for L in 2.0s..8.0s whose pairwise
     minimum chroma cosine similarity >= 0.83 (lead repeating 3x without modulating).
  3. Harmonic Modulation Check: measures chroma distribution shift across song
     thirds (key_mod = 1 - min cosine between thirds) and per-phrase 3rd-pass
     modulation lift (when two consecutive phrases match >= 0.78, how much the
     3rd phrase modulates away from them!).
"""
from __future__ import annotations
import argparse, json, re, sys, wave
from pathlib import Path
import numpy as np


def load_mono_wav(path: Path, sr: int = 16000) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        ch, sw, r, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype=np.int16 if sw == 2 else np.int32).astype(np.float32) / (
        32768.0 if sw == 2 else 2147483648.0
    )
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if r == 48000 and sr == 16000:
        x = x[: (len(x) // 3) * 3].reshape(-1, 3).mean(axis=1)
    elif r != sr:
        idx = np.linspace(0, len(x) - 1, int(len(x) * sr / r))
        x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    return x


def check_abc_rule_of_3(abc_path: Path | None) -> dict:
    if not abc_path or not abc_path.exists():
        return dict(abc_bars=0, abc_3x_count=0, abc_3x_hits=[])
    txt = abc_path.read_text(errors="ignore")
    ins_bars = []
    in_ins = False
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("V: Ins"):
            in_ins = True
            continue
        elif s.startswith("V:") or s.startswith("%"):
            in_ins = False
            continue
        if in_ins and "|" in s:
            for b in s.split("|"):
                b = b.strip()
                if b and b not in ("Z4", "Z", "z16", "z8", "z4"):
                    ins_bars.append(b)

    # Extract pitch-only contour (exclude single-note holds like B,16- with < 2 pitch events)
    pb = ["".join(re.findall(r"[_^=]*[A-Ga-g][,\x27]*", b)) for b in ins_bars]
    hits = []
    for span in (1, 2, 4):
        for i in range(len(pb) - 3 * span + 1):
            a = pb[i : i + span]
            b = pb[i + span : i + 2 * span]
            c = pb[i + 2 * span : i + 3 * span]
            n_notes = sum(len(re.findall(r"[A-Ga-g]", x)) for x in a)
            if n_notes >= (2 if span == 1 else 4) and a == b == c:
                hits.append(dict(span=span, bar=i, motif="|".join(a)[:48]))
                break
    return dict(abc_bars=len(ins_bars), abc_3x_count=len(hits), abc_3x_hits=hits)


def lead_chroma_frames(x: np.ndarray, sr: int = 16000, hop_s: float = 0.25) -> np.ndarray:
    nfft = 4096
    hop = int(sr * hop_s)
    win = np.hanning(nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    mask = (freqs >= 220.0) & (freqs <= 3520.0)
    f_use = freqs[mask]
    midi = np.round(69 + 12 * np.log2(f_use / 440.0)).astype(int) % 12
    frames = []
    for i in range(0, max(1, len(x) - nfft), hop):
        mag = np.abs(np.fft.rfft(x[i : i + nfft] * win))[mask]
        ch = np.bincount(midi, weights=mag, minlength=12).astype(np.float32)
        ch = ch / (np.linalg.norm(ch) + 1e-8)
        frames.append(ch)
    return np.array(frames)


def audit_track(wav_path: Path, abc_path: Path | None = None) -> dict:
    x = load_mono_wav(wav_path)
    C = lead_chroma_frames(x)
    best_3x = (0.0, 0.0, 0.0)
    mod3_deltas = []

    for L in range(8, 33):  # 2.0s to 8.0s phrases
        if len(C) < 3 * L:
            continue
        for t in range(0, len(C) - 3 * L, 2):
            p1 = C[t : t + L].reshape(-1)
            p2 = C[t + L : t + 2 * L].reshape(-1)
            p3 = C[t + 2 * L : t + 3 * L].reshape(-1)
            n1 = np.linalg.norm(p1) + 1e-8
            n2 = np.linalg.norm(p2) + 1e-8
            n3 = np.linalg.norm(p3) + 1e-8
            s12 = float(np.dot(p1, p2) / (n1 * n2))
            s23 = float(np.dot(p2, p3) / (n2 * n3))
            s13 = float(np.dot(p1, p3) / (n1 * n3))
            sc = min(s12, s23, s13)
            if sc > best_3x[0]:
                best_3x = (sc, L * 0.25, t * 0.25)
            # Whenever phrases 1 & 2 repeat (s12 >= 0.78), record how much phrase 3 modulates away!
            if s12 >= 0.78:
                mod3_deltas.append(s12 - max(s23, s13))

    T = len(C)
    k1 = C[: T // 3].mean(0)
    k2 = C[T // 3 : 2 * T // 3].mean(0)
    k3 = C[2 * T // 3 :].mean(0)
    k1 /= np.linalg.norm(k1) + 1e-8
    k2 /= np.linalg.norm(k2) + 1e-8
    k3 /= np.linalg.norm(k3) + 1e-8
    key_mod = 1.0 - min(float(np.dot(k1, k2)), float(np.dot(k2, k3)), float(np.dot(k1, k3)))

    abc_r = check_abc_rule_of_3(abc_path)
    failures = []
    if abc_r["abc_3x_count"] > 0:
        failures.append(f"abc_3x_repeat({abc_r['abc_3x_count']})")
    if best_3x[0] >= 0.83:
        failures.append(f"audio_3x_repeat(sim={best_3x[0]:.3f},per={best_3x[1]:.2f}s@{best_3x[2]:.1f}s)")
    if key_mod < 0.025:
        failures.append(f"flat_harmony(key_mod={key_mod:.3f})")

    return dict(
        track=wav_path.stem,
        abc_bars=abc_r["abc_bars"],
        abc_3x_count=abc_r["abc_3x_count"],
        abc_3x_hits=abc_r["abc_3x_hits"],
        audio_max3x_sim=round(best_3x[0], 4),
        audio_max3x_per_s=round(best_3x[1], 2),
        audio_max3x_start_s=round(best_3x[2], 1),
        mod3_lift=round(float(np.mean(mod3_deltas)), 4) if mod3_deltas else None,
        key_mod=round(key_mod, 4),
        passed=len(failures) == 0,
        failures=failures,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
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
        st = "PASS" if r["passed"] else "FAIL: " + ", ".join(r["failures"])
        m3 = f"{r['mod3_lift']:+.3f}" if r["mod3_lift"] is not None else "  n/a "
        print(
            f"  {r['track']:36s} abc3x={r['abc_3x_count']} aud3x={r['audio_max3x_sim']:.3f}({r['audio_max3x_per_s']:4.2f}s) "
            f"mod3={m3} keyMod={r['key_mod']:.3f} | {st}"
        )

    n_pass = sum(r["passed"] for r in results)
    summary = dict(
        total=len(results),
        passed=n_pass,
        failed=len(results) - n_pass,
        mean_audio_max3x=round(float(np.mean([r["audio_max3x_sim"] for r in results])), 4),
        mean_key_mod=round(float(np.mean([r["key_mod"] for r in results])), 4),
        abc_3x_tracks=sum(1 for r in results if r["abc_3x_count"] > 0),
        results=results,
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\nGATE 11 (Rule-of-Three Modulation): {n_pass}/{len(results)} PASSED | "
        f"abc3x_tracks={summary['abc_3x_tracks']} mean_aud3x={summary['mean_audio_max3x']:.3f} "
        f"mean_keyMod={summary['mean_key_mod']:.3f}"
    )
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()
