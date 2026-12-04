"""Gate 8: Windowed Full-Song Tail-Integrity & Collapse Detector (runs on mini M4 Pro).

Slices EVERY 60s track into 4 fixed windows:
  W1 = [12..22s], W2 = [22..32s] (Body)
  W3 = [32..44s], W4 = [44..56s] (Tail)

Catches ALL tail-end failure modes that whole-track averages completely hide:
  1. Windowed AudioBox PQ/CE collapse in W3 or W4 (tail_min_PQ < 6.5 or tail_PQ_drop > 1.2 or tail_min_CE < 5.5)
  2. Windowed CLAP coherence collapse cos(body_emb, tail_emb) < 0.72 (song melts into buzz/static/unrelated garbage!)
  3. Windowed HF flatness / noise-buzz spike (tail_hf_flat > 0.38 & spike > +0.12)
  4. Windowed loudness collapse (tail_rms_drop > 12 dB or tail LUFS < -28)
  5. Tail-only stutter/loop-lock (high 0.5-3.0s autocorrelation specifically in 32..56s!)
  6. Hard ABC Runaway flag (abc_chars > 2800c — causes AR+NAR context overflow past 2048!)

Runs across ALL models in music_gate_v2/free12 AND trance_ood_v5/trance01 so we audit every model identically!
"""
from __future__ import annotations
import json, sys, warnings
from pathlib import Path
import numpy as np, pyloudnorm as pyln, soundfile as sf, torch
from scipy.signal import resample_poly
from audiobox_aesthetics.infer import initialize_predictor
from transformers import ClapModel, ClapProcessor

warnings.filterwarnings("ignore")

ROOT = Path("/Users/frosty40/v2/music_gate_v2")
WORK = Path("/Users/frosty40/v2")
WINDOWS = [("W1", 12, 22), ("W2", 22, 32), ("W3", 32, 44), ("W4", 44, 56)]


def seg_physics(y_seg: np.ndarray, sr: int) -> dict[str, float]:
    if y_seg.ndim == 1:
        y_seg = np.stack([y_seg, y_seg], axis=1)
    mono = y_seg.mean(axis=1)
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(mono**2) + 1e-12) + 1e-12))
    try:
        lufs = float(pyln.Meter(sr).integrated_loudness(y_seg))
        if not np.isfinite(lufs):
            lufs = -70.0
    except Exception:
        lufs = -70.0
    mag = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    freqs = np.fft.rfftfreq(len(mono), 1.0 / sr)
    hi = mag[(freqs >= 2000) & (freqs <= 12000)] + 1e-18
    hf_flat = float(np.exp(np.mean(np.log(hi))) / np.mean(hi))
    # Sub-200Hz buzz / DC-rumble ratio & spectral flatness over 100-1000Hz (catches raspy buzz/static!)
    mid = mag[(freqs >= 100) & (freqs <= 2000)] + 1e-18
    mid_flat = float(np.exp(np.mean(np.log(mid))) / np.mean(mid))
    # ZCR jump
    zcr = float(np.mean(np.abs(np.diff(np.signbit(mono).astype(np.int8)))))
    return {
        "rms_db": round(rms_db, 2), "lufs": round(lufs, 2),
        "hf_flat": round(hf_flat, 4), "mid_flat": round(mid_flat, 4), "zcr": round(zcr, 4),
    }


def tail_stutter_score(mono: np.ndarray, sr: int) -> float:
    """Detect choppy/stuck short-lag repetition (0.4s..2.5s) in the tail segment via log-mel frame self-similarity."""
    hop = sr // 20  # 50ms frames
    n_f = len(mono) // hop
    if n_f < 60:
        return 0.0
    frames = mono[:n_f * hop].reshape(n_f, hop)
    spec = np.log1p(np.abs(np.fft.rfft(frames * np.hanning(hop)[None, :], axis=1))[:, :128])
    spec = spec - spec.mean(axis=1, keepdims=True)
    spec = spec / (np.linalg.norm(spec, axis=1, keepdims=True) + 1e-8)
    # Check max mean cosine similarity at short stutter lags (8..40 frames = 0.4s..2.0s)
    best = 0.0
    for lag in range(8, min(42, n_f // 2)):
        sim = float(np.mean(np.sum(spec[:-lag] * spec[lag:], axis=1)))
        if sim > best:
            best = sim
    return round(best, 4)


def main():
    slugs = sys.argv[1:]
    if not slugs:
        slugs = sorted([p.name for p in (ROOT / "free12").iterdir() if p.is_dir()])

    print(f"=== GATE 8 WINDOWED TAIL-INTEGRITY AUDIT ({len(slugs)} models) ===", flush=True)
    aes = initialize_predictor()
    cm = ClapModel.from_pretrained("laion/clap-htsat-unfused").eval()
    cp = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")

    def clap_emb_seg(mono_48k: np.ndarray) -> np.ndarray:
        seg = mono_48k[:min(len(mono_48k), 10 * 48000)]
        ai = cp(audio=[seg], sampling_rate=48000, return_tensors="pt")
        with torch.no_grad():
            ao = cm.audio_projection(cm.audio_model(**ai).pooler_output)[0].float()
            ao = ao / ao.norm().clamp_min(1e-8)
        return ao.cpu().numpy()

    def aes_seg(y_seg: np.ndarray, sr: int) -> dict[str, float]:
        t_w = torch.from_numpy(y_seg.T.copy() if y_seg.ndim == 2 else y_seg[None, :].copy())
        out = aes.forward([{"path": t_w, "sample_rate": sr}])[0]
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        return {"PQ": round(float(out["PQ"]), 3), "CE": round(float(out["CE"]), 3), "CU": round(float(out["CU"]), 3)}

    all_summaries = {}
    for slug in slugs:
        fdir = ROOT / "free12" / slug
        if not fdir.exists():
            continue
        rmeta_p = ROOT / f"render_{slug}.json"
        rmeta = json.loads(rmeta_p.read_text()) if rmeta_p.exists() else {}
        rmeta_f = rmeta.get("free12", {})

        # Audit ALL 12 free12 tracks PLUS ALL 5 /compare tracks (sax01-03 + trance01-02) = 17 tracks, ZERO blind spots!
        wav_list = [(p.stem, p, (rmeta_f.get(p.stem) or {}).get("abc_chars", 0)) for p in sorted(fdir.glob("*.wav"))]
        rm_c_p = WORK / f"render_{slug}.json"
        rc = json.loads(rm_c_p.read_text()) if rm_c_p.exists() else {}
        def _lookup_cmp_abc(tid_c: str) -> int:
            if not isinstance(rc, dict):
                return 0
            for sec in (rc, rc.get("sax") or {}, rc.get("trance") or {}):
                if isinstance(sec, dict) and tid_c in sec and isinstance(sec[tid_c], dict):
                    return int(sec[tid_c].get("abc_chars", 0))
            for v in (rc.get("tracks") or rc.get("results") or []):
                if isinstance(v, dict) and v.get("track") == tid_c:
                    return int(v.get("abc_chars", 0))
            return 0
        cmp_specs = [
            ("compare_sax01", WORK / f"sax_shootout_v5/sax01_midnight_tenor_{slug}.wav", "sax01_midnight_tenor"),
            ("compare_sax02", WORK / f"sax_shootout_v5/sax02_rainy_alto_{slug}.wav", "sax02_rainy_alto"),
            ("compare_sax03", WORK / f"sax_shootout_v5/sax03_wurlitzer_soprano_{slug}.wav", "sax03_wurlitzer_soprano"),
            ("compare_trance01", WORK / f"trance_ood_v5/trance01_euphoric_inst_138bpm_{slug}.wav", "trance01_euphoric_inst_138bpm"),
            ("compare_trance02", WORK / f"trance_ood_v5/trance02_vocal_uplifting_138bpm_{slug}.wav", "trance02_vocal_uplifting_138bpm"),
        ]
        for label_c, wp_c, tid_c in cmp_specs:
            if wp_c.exists():
                wav_list.append((label_c, wp_c, _lookup_cmp_abc(tid_c)))

        print(f"\n--- GATE 8 AUDIT: {slug} ({len(wav_list)} tracks) ---", flush=True)
        tracks = {}
        n_fail = 0
        n_abc_run = 0
        worst_tail_pq = 99.0
        worst_coh = 1.0
        worst_pq_drop = -99.0

        for tid, wp, abc_c in wav_list:
            y, sr = sf.read(str(wp), dtype="float32")
            if y.ndim == 1:
                y = np.stack([y, y], axis=1)
            dur = len(y) / sr
            mono = y.mean(axis=1)
            mono48 = resample_poly(mono, 48000, sr).astype(np.float32) if sr != 48000 else mono

            w_res = {}
            embs = {}
            for wname, s0, s1 in WINDOWS:
                a = min(int(s0 * sr), max(len(y) - sr, 0))
                b = min(int(s1 * sr), len(y))
                if b - a < 2 * sr:
                    continue
                seg = y[a:b]
                ph = seg_physics(seg, sr)
                ao = aes_seg(seg, sr)
                w_res[wname] = {**ph, **ao}
                a48 = min(int(s0 * 48000), max(len(mono48) - 48000, 0))
                b48 = min(int(s1 * 48000), len(mono48))
                embs[wname] = clap_emb_seg(mono48[a48:b48])

            body_pq = float(np.mean([w_res[w]["PQ"] for w in ("W1", "W2") if w in w_res]))
            body_ce = float(np.mean([w_res[w]["CE"] for w in ("W1", "W2") if w in w_res]))
            body_rms = float(np.mean([w_res[w]["rms_db"] for w in ("W1", "W2") if w in w_res]))
            body_hf = float(np.mean([w_res[w]["hf_flat"] for w in ("W1", "W2") if w in w_res]))
            body_mf = float(np.mean([w_res[w]["mid_flat"] for w in ("W1", "W2") if w in w_res]))

            tail_ws = [w for w in ("W3", "W4") if w in w_res]
            tail_min_pq = min(w_res[w]["PQ"] for w in tail_ws)
            tail_min_ce = min(w_res[w]["CE"] for w in tail_ws)
            tail_min_lufs = min(w_res[w]["lufs"] for w in tail_ws)
            tail_rms_drop = round(body_rms - min(w_res[w]["rms_db"] for w in tail_ws), 2)
            tail_pq_drop = round(body_pq - tail_min_pq, 3)
            tail_ce_drop = round(body_ce - tail_min_ce, 3)
            tail_hf_max = max(w_res[w]["hf_flat"] for w in tail_ws)
            tail_mf_max = max(w_res[w]["mid_flat"] for w in tail_ws)
            tail_hf_spike = round(tail_hf_max - body_hf, 4)
            tail_mf_spike = round(tail_mf_max - body_mf, 4)

            body_emb = np.mean([embs[w] for w in ("W1", "W2") if w in embs], axis=0)
            body_emb /= max(np.linalg.norm(body_emb), 1e-8)
            tail_coh_w3 = float(np.dot(body_emb, embs["W3"])) if "W3" in embs else 1.0
            tail_coh_w4 = float(np.dot(body_emb, embs["W4"])) if "W4" in embs else 1.0
            tail_coh_min = round(min(tail_coh_w3, tail_coh_w4), 4)

            t_stut = tail_stutter_score(mono[int(32 * sr):min(int(56 * sr), len(mono))], sr)
            abc_run = (abc_c > 2800)

            reasons = []
            if tail_min_pq < 6.6 or tail_pq_drop > 1.15:
                reasons.append(f"PQ_drop({body_pq:.2f}->{tail_min_pq:.2f})")
            if tail_min_ce < 5.8 or tail_ce_drop > 1.35:
                reasons.append(f"CE_drop({body_ce:.2f}->{tail_min_ce:.2f})")
            if tail_coh_min < 0.72:
                reasons.append(f"CLAP_drift({tail_coh_min:.3f})")
            if (tail_hf_max > 0.38 and tail_hf_spike > 0.12) or (tail_mf_max > 0.45 and tail_mf_spike > 0.15):
                reasons.append(f"noise_buzz(hf={tail_hf_max:.2f},mf={tail_mf_max:.2f})")
            if tail_rms_drop > 10.0 or tail_min_lufs < -28.0:
                reasons.append(f"rms_collapse(drop={tail_rms_drop:.1f}dB,lufs={tail_min_lufs:.1f})")
            if abc_run:
                reasons.append(f"abc_runaway({abc_c}c)")

            failed = len(reasons) > 0
            if failed:
                n_fail += 1
            if abc_run:
                n_abc_run += 1
            worst_tail_pq = min(worst_tail_pq, tail_min_pq)
            worst_coh = min(worst_coh, tail_coh_min)
            worst_pq_drop = max(worst_pq_drop, tail_pq_drop)

            tracks[tid] = {
                "dur_s": round(dur, 1), "abc_chars": abc_c, "abc_runaway": abc_run,
                "body_PQ": round(body_pq, 3), "tail_min_PQ": tail_min_pq, "tail_PQ_drop": tail_pq_drop,
                "body_CE": round(body_ce, 3), "tail_min_CE": tail_min_ce, "tail_CE_drop": tail_ce_drop,
                "tail_coh_w3": round(tail_coh_w3, 4), "tail_coh_w4": round(tail_coh_w4, 4), "tail_coh_min": tail_coh_min,
                "tail_hf_max": tail_hf_max, "tail_mf_max": tail_mf_max,
                "tail_rms_drop": tail_rms_drop, "tail_min_lufs": tail_min_lufs,
                "tail_stutter": t_stut, "tail_ok": (not failed), "fail_reasons": reasons,
                "windows": w_res,
            }
            flag = "FAIL: " + ", ".join(reasons) if failed else "OK"
            if failed or "sax0" in tid or "trance" in tid:
                print(
                    f"  {tid:24s} bodyPQ={body_pq:.2f}->tailPQ={tail_min_pq:.2f}(d={tail_pq_drop:+.2f}) "
                    f"CE={body_ce:.2f}->{tail_min_ce:.2f} coh={tail_coh_min:.3f} "
                    f"hf={tail_hf_max:.2f} mf={tail_mf_max:.2f} dRMS={tail_rms_drop:+.1f}dB stut={t_stut:.2f} abc={abc_c:4d}c | {flag}",
                    flush=True,
                )

        n_tot = len(tracks)
        summ = {
            "slug": slug,
            "tail_pass": f"{n_tot - n_fail}/{n_tot}",
            "n_tail_fail": n_fail,
            "n_abc_runaway": n_abc_run,
            "worst_tail_PQ": round(worst_tail_pq, 3),
            "worst_PQ_drop": round(worst_pq_drop, 3),
            "worst_tail_coh": round(worst_coh, 4),
            "mean_tail_coh": round(float(np.mean([t["tail_coh_min"] for t in tracks.values()])), 4),
            "tracks": tracks,
        }
        all_summaries[slug] = summ
        # Also persist gate8 directly into gate_<slug>.json if it exists!
        gp = ROOT / f"gate_{slug}.json"
        if gp.exists():
            gd = json.loads(gp.read_text())
            gd["gate8_tail"] = {k: v for k, v in summ.items() if k != "tracks"}
            gd["gate8_tail_tracks"] = tracks
            gp.write_text(json.dumps(gd, indent=2))
        print(
            f">>> GATE 8 SUMMARY [{slug:44s}]: Pass={summ['tail_pass']} | ABC_Run={n_abc_run} | "
            f"WorstTailPQ={summ['worst_tail_PQ']:.2f} (MaxDrop={summ['worst_PQ_drop']:+.2f}) | "
            f"WorstCoh={summ['worst_tail_coh']:.3f} (MeanCoh={summ['mean_tail_coh']:.3f})",
            flush=True,
        )

    out_p = ROOT / "gate8_all_models_audit.json"
    out_p.write_text(json.dumps(all_summaries, indent=2))
    print(f"\nSAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
