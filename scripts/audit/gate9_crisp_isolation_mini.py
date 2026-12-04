"""Gate 9: Windowed Crisp-Isolation & Anti-Drone Tail Audit (runs on mini M4 Pro).

Directly measures Jordan's exact ear-check criteria across W1 (10-22s), W2 (22-34s),
W3 (34-46s), and W4 (46-58s) on ALL 12 free12 + 4 instrumental /compare tracks + Paired-6:
  1. Low-Mid Mud Ratio (180-550 Hz energy share) in W4 & W1->W4 mud growth
  2. Ambient Drone Floor (P25/P90 of 150-800 Hz envelope) in W4 — lower = cleaner silence/troughs!
  3. Dynamic Isolation Contrast (P90/P20 RMS dB) — higher = sharper separated hits vs continuous wash!
  4. Crisp Presence (2.5-12 kHz) & Top-End Air (6-18 kHz) retention into W4!
  5. Positive Log-Spectral Flux (transient/onset attack crispness) in W4!
  6. Paired-6 Trough-Leak (dB excess floor during Base Q8_0's quietest 20% non-trigger frames!)
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf

WORK = Path("/Users/frosty40/v2")
MG = WORK / "music_gate_v2"
WINS = [("W1", 10, 22), ("W2", 22, 34), ("W3", 34, 46), ("W4", 46, 58)]
PAIRED_TIDS = [
    "sax01_midnight_tenor", "sax02_rainy_alto", "piano01_cafe_felt",
    "guitar01_warm_hollow", "trumpet01_muted_noir", "strings01_nujabes_cello",
]


def seg_isolation(seg: np.ndarray, sr: int) -> dict[str, float]:
    mono = seg.mean(axis=1) if seg.ndim == 2 else seg
    hop = 512; nfft = 2048
    nf = (len(mono) - nfft) // hop
    if nf < 10:
        return {"mud": 0.0, "hi": 0.0, "air": 0.0, "dyn_db": 0.0, "drone": 0.0, "flux": 0.0, "stereo": 0.0}
    idx = np.arange(nfft)[None, :] + np.arange(nf)[:, None] * hop
    spec = np.abs(np.fft.rfft(mono[idx] * np.hanning(nfft)[None, :], axis=1)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    tot = spec.sum(axis=1) + 1e-12
    mud = float((spec[:, (freqs >= 180) & (freqs <= 550)].sum(axis=1) / tot).mean())
    hi  = float((spec[:, (freqs >= 2500) & (freqs <= 12000)].sum(axis=1) / tot).mean())
    air = float((spec[:, (freqs >= 6000) & (freqs <= 18000)].sum(axis=1) / tot).mean())
    frms = np.sqrt(np.mean(mono[idx] ** 2, axis=1) + 1e-12)
    dyn_db = float(20.0 * np.log10((np.percentile(frms, 90) + 1e-9) / (np.percentile(frms, 20) + 1e-9)))
    mud_env = np.sqrt(spec[:, (freqs >= 150) & (freqs <= 800)].sum(axis=1) + 1e-12)
    drone = float(np.percentile(mud_env, 25) / (np.percentile(mud_env, 90) + 1e-9))
    ls = np.log1p(np.sqrt(spec))
    flux = float(np.maximum(np.diff(ls, axis=0), 0.0).mean())
    st = 0.0
    if seg.ndim == 2:
        c = np.corrcoef(seg[:, 0], seg[:, 1])[0, 1]
        if np.isfinite(c):
            st = float(1.0 - abs(c))
    return {"mud": mud, "hi": hi, "air": air, "dyn_db": dyn_db, "drone": drone, "flux": flux, "stereo": st}


def paired_trough_audit(slug: str) -> dict[str, float]:
    leaks, dmuds, dhis, dfluxs = [], [], [], []
    for tid in PAIRED_TIDS:
        pb = MG / "paired6/base_q8_0" / f"{tid}.wav"
        ps = MG / "paired6" / slug / f"{tid}.wav"
        if not pb.exists() or not ps.exists():
            continue
        yb, sr = sf.read(str(pb), dtype="float32")
        ys, _  = sf.read(str(ps), dtype="float32")
        n = min(len(yb), len(ys))
        mb = yb[:n].mean(axis=1) if yb.ndim == 2 else yb[:n]
        ms = ys[:n].mean(axis=1) if ys.ndim == 2 else ys[:n]
        hop = 512; nfft = 2048; nf = (n - nfft) // hop
        idx = np.arange(nfft)[None, :] + np.arange(nf)[:, None] * hop
        rb = np.sqrt(np.mean(mb[idx] ** 2, axis=1) + 1e-12)
        rs = np.sqrt(np.mean(ms[idx] ** 2, axis=1) + 1e-12)
        q = rb <= np.percentile(rb, 20)
        leaks.append(float(20.0 * np.log10((rs[q].mean() + 1e-9) / (rb[q].mean() + 1e-9))))
        sb = np.abs(np.fft.rfft(mb[idx] * np.hanning(nfft)[None, :], axis=1))
        ss = np.abs(np.fft.rfft(ms[idx] * np.hanning(nfft)[None, :], axis=1))
        freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
        mm = (freqs >= 150) & (freqs <= 600)
        mh = (freqs >= 2500) & (freqs <= 12000)
        dmuds.append(float((ss[:, mm].mean() - sb[:, mm].mean()) / (sb[:, mm].mean() + 1e-9)))
        dhis.append(float((ss[:, mh].mean() - sb[:, mh].mean()) / (sb[:, mh].mean() + 1e-9)))
        fb = np.maximum(np.diff(np.log1p(sb), axis=0), 0.0).mean()
        fs = np.maximum(np.diff(np.log1p(ss), axis=0), 0.0).mean()
        dfluxs.append(float((fs - fb) / (fb + 1e-9)))
    if not leaks:
        return {}
    return {
        "trough_leak_db": round(float(np.mean(leaks)), 3),
        "dMud_pct": round(float(np.mean(dmuds) * 100.0), 2),
        "dHi_pct": round(float(np.mean(dhis) * 100.0), 2),
        "dFlux_pct": round(float(np.mean(dfluxs) * 100.0), 2),
    }


def main():
    slugs = sys.argv[1:] or ["base_q8_0", "v6_2_pure_lofi_s2", "v17c_plato_ironclad_0981g_final"]
    print(f"=== GATE 9 CRISP-ISOLATION & ANTI-DRONE AUDIT ({len(slugs)} models) ===", flush=True)
    out = {}
    for slug in slugs:
        fdir = MG / "free12" / slug
        wavs = [(p.stem, p) for p in sorted(fdir.glob("*.wav"))] if fdir.exists() else []
        for lbl, rel in [
            ("cmp_sax01", f"sax_shootout_v5/sax01_midnight_tenor_{slug}.wav"),
            ("cmp_sax02", f"sax_shootout_v5/sax02_rainy_alto_{slug}.wav"),
            ("cmp_sax03", f"sax_shootout_v5/sax03_velvet_soprano_{slug}.wav"),
            ("cmp_tr01",  f"trance_ood_v5/trance01_euphoric_inst_138bpm_{slug}.wav"),
        ]:
            p = WORK / rel
            if p.exists():
                wavs.append((lbl, p))

        agg_all = {w[0]: [] for w in WINS}
        agg_cmp = {w[0]: [] for w in WINS}
        for tid, wp in wavs:
            y, sr = sf.read(str(wp), dtype="float32")
            for wn, s0, s1 in WINS:
                a, b = min(int(s0 * sr), max(len(y) - sr, 0)), min(int(s1 * sr), len(y))
                r = seg_isolation(y[a:b], sr)
                agg_all[wn].append(r)
                if tid.startswith("cmp_"):
                    agg_cmp[wn].append(r)

        def _summ(bag):
            res = {}
            for wn in ("W1", "W2", "W3", "W4"):
                rs = bag[wn]
                if not rs: continue
                res[wn] = {k: round(float(np.mean([x[k] for x in rs])), 4) for k in rs[0]}
            return res

        s_all = _summ(agg_all); s_cmp = _summ(agg_cmp)
        pt = paired_trough_audit(slug)
        out[slug] = {"all_tracks": s_all, "compare_4inst": s_cmp, "paired6_isolation": pt}
        w4a = s_all.get("W4", {}); w4c = s_cmp.get("W4", {})
        print(
            f"  {slug:38s} | ALL-W4: mud={w4a.get('mud',0)*100:4.1f}% drone={w4a.get('drone',0):.3f} dyn={w4a.get('dyn_db',0):4.1f}dB hi={w4a.get('hi',0)*100:4.2f}% air={w4a.get('air',0)*100:4.2f}% flux={w4a.get('flux',0):.4f} "
            f"| CMP-W4: mud={w4c.get('mud',0)*100:4.1f}% drone={w4c.get('drone',0):.3f} air={w4c.get('air',0)*100:4.2f}% "
            f"| P6: leak={pt.get('trough_leak_db',0):+.2f}dB dMud={pt.get('dMud_pct',0):+.1f}% dHi={pt.get('dHi_pct',0):+.1f}%",
            flush=True,
        )
        gp = MG / f"gate_{slug}.json"
        if gp.exists():
            gd = json.loads(gp.read_text())
            gd["gate9_crisp_isolation"] = out[slug]
            gp.write_text(json.dumps(gd, indent=2))
    (MG / "gate9_crisp_isolation_audit.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
