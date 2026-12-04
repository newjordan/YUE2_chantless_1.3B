"""PK-EXP2 (RQ3): Multi-Layer Platonic KV Synthesis — Shallow / Tiny Donor AR -> ALL 28 Layers of Frozen Base Q8_0 NAR!

Tests whether a 4-layer Multi-Layer Ridge Plato's Key (with Token-0 Attention Sink separation)
can synthesize ALL 28 layers of frozen Base Q8_0 NAR's exact (K_pre[0..27], V[0..27]) from:
  - Shallow prefix Donor ARs: L_donor in {8, 12, 14, 16, 28} (vs 1-layer ablation!)
  - Ultra-compact Student AR: e.g. v11_halfgig_pure_lofi_0498g_s2micro_reheal (~250 MiB AR!)
  - Truncated-SVD Low-Rank Pareto Sweep: rank r in {64, 128, 256, 512, Full} + Joint Shared-Basis Factor!

Evaluates EVERY point on:
  1. Held-out 16-track per-layer K/V R^2 & Cosine (across all 28 layers!)
  2. TRUE 16-Step RK2 ODE E2E_z0 MSE, Cosine, HF, stdR through FROZEN Base Q8_0 NAR (ZERO NAR retraining!)
  3. Exact byte-budget accounting (Donor AR + Plato's Key + Q4_K NAR total GiB!).

Usage (on sparky):
  ./.venv/bin/python /path/to/exp2_multilayer_kv_synthesis.py \
      --out /tmp/pk_exp2_multilayer.json
"""
from __future__ import annotations
import argparse, gc, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
YUE2_ROOT = Path.home() / "exl3_yue2"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(YUE2_ROOT))

from plato_math import eval_linear_fit, low_rank_truncate
from exp1_platonic_kv_probe import (
    eval_ode16_with_kv, k_pre_to_rope_k, run_rk2_16_fn, v_flat_to_heads, z0_metrics,
)
from yue2_torch import (
    K_CODEC_OFFSET, Yue2ARStudentTorch, Yue2NARStudentTorch,
    _apply_rope_neox, _rms_norm, load_proxy_probes,
)
from pure_lofi_builder import SPEC_EOD, build_exact_spec_vocab_7168
from stage2_torch import load_ar_any_vocab


@torch.no_grad()
def extract_ar_hiddens_and_kv(ar_mod, tokens_1d: list[int], device: str, max_layers: int = 28):
    """Returns per-layer post-block residual hidden states h[0..max_layers-1] AND (k_pre, k_post, v_flat)."""
    tg = torch.tensor([tokens_1d], dtype=torch.long, device=device)
    x = ar_mod.embed_tokens[tg]
    h_outs, k_pres, k_posts, v_flats = [], [], [], []
    for il in range(max_layers):
        l = ar_mod.layers[il]; B, L, _ = x.shape
        h_in = _rms_norm(x, l.input_ln, 1e-6)
        q_pre = F.linear(h_in, l.q_proj)
        k_pre = F.linear(h_in, l.k_proj)
        v_flat = F.linear(h_in, l.v_proj)
        q = _apply_rope_neox(_rms_norm(q_pre.view(B, L, 16, 128), l.q_norm, 1e-6).transpose(1, 2), 0)
        k = _apply_rope_neox(_rms_norm(k_pre.view(B, L, 8, 128), l.k_norm, 1e-6).transpose(1, 2), 0)
        v = v_flat.view(B, L, 8, 128).transpose(1, 2)
        ao = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True)
        h = x + F.linear(ao.transpose(1, 2).reshape(B, L, -1), l.o_proj)
        m_in = _rms_norm(h, l.post_ln, 1e-6)
        x = h + F.linear(F.silu(F.linear(m_in, l.gate_proj)) * F.linear(m_in, l.up_proj), l.down_proj)
        h_outs.append(x[0].cpu())
        k_pres.append(k_pre[0].cpu())
        k_posts.append(k.cpu())
        v_flats.append(v_flat[0].cpu())
    return h_outs, k_pres, k_posts, v_flats


def build_multilayer_feat(h_list: list[torch.Tensor], tap_layers: list[int], device: str, tap_rms: list[float] | None = None) -> torch.Tensor:
    """Concatenate normalized hidden states from tap_layers + constant bias 1.0 -> (L, 2048*K + 1) float32."""
    parts = []
    for idx, il in enumerate(tap_layers):
        h = h_list[il].to(device=device, dtype=torch.float32)
        sc = tap_rms[idx] if tap_rms is not None else 1.0
        parts.append(h / max(sc, 1e-6))
    ones = torch.ones((parts[0].shape[0], 1), device=device, dtype=torch.float32)
    return torch.cat(parts + [ones], dim=-1)


def tap_schedule(n_layers: int, n_taps: int = 4) -> list[int]:
    if n_taps == 1:
        return [n_layers - 1]
    return sorted(list({int(round((k + 1) * (n_layers - 1) / n_taps)) for k in range(n_taps)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cal", type=int, default=80, help="Calibration tracks for closed-form Multi-Layer Ridge")
    ap.add_argument("--n-val-kv", type=int, default=16, help="Held-out tracks for KV R^2/Cos")
    ap.add_argument("--sink-skip", type=int, default=2)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--halfgig-dir", type=str, default="out_models/v11_halfgig_pure_lofi_0498g_s2micro_reheal")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = "cuda"
    base_dir = YUE2_ROOT / "base_model"
    base_gguf = base_dir / "yue2-3b-q8_0.gguf"
    tik_path = base_dir / "sidecars/yue2-qwen.tiktoken"

    print(f"=== PK-EXP2 (RQ3): Multi-Layer Platonic KV Synthesis | n_cal={args.n_cal} lam={args.lam} ===", flush=True)

    ar_t = Yue2ARStudentTorch.from_gguf(base_gguf, device=device, dtype=torch.bfloat16)
    ar_task_val, ar_gen_val, _ = load_proxy_probes(
        YUE2_ROOT / "proxy/proxy_manifest.json", YUE2_ROOT / "proxy/nar_snaps.npz",
        YUE2_ROOT / "proxy/semantics", tik_path, ar_t, device=device,
    )
    nar_t = Yue2NARStudentTorch.from_gguf(base_gguf, device=device, dtype=torch.bfloat16)
    t_knorms = [ar_t.layers[il].k_norm.data.clone() for il in range(28)]

    # 8 held-out ODE16 tracks
    ode_tracks = []; seen = set()
    for idx_v, it in enumerate(ar_task_val + ar_gen_val):
        tid = it.get("id") or it.get("task") or f"val_{idx_v}"
        if tid in seen: continue
        seen.add(tid)
        t_o = it["ar_tokens"].tolist() if isinstance(it["ar_tokens"], torch.Tensor) else list(it["ar_tokens"])
        if isinstance(t_o[0], list): t_o = t_o[0]
        sems = [int(x) - K_CODEC_OFFSET for x in t_o if int(x) >= K_CODEC_OFFSET]
        if len(sems) < 160: continue
        sems = sems[:200]
        first_sem = next(i for i, x in enumerate(t_o) if int(x) >= K_CODEC_OFFSET)
        ar_pref = t_o[:first_sem] + [K_CODEC_OFFSET + s for s in sems]
        h_t, kp_t, k_t, vf_t = extract_ar_hiddens_and_kv(ar_t, ar_pref, device, 28)
        vs_t = [v_flat_to_heads(v) for v in vf_t]
        g = torch.Generator(device=device).manual_seed(77700 + len(ode_tracks))
        z1 = torch.randn((1, len(sems), 64), generator=g, device=device, dtype=torch.float32)
        ks_g = [k.to(device) for k in k_t]; vs_g = [v.to(device) for v in vs_t]
        z0_t = run_rk2_16_fn(lambda st, rt: nar_t.velocity(ks_g, vs_g, st, rt), z1)
        ode_tracks.append({
            "id": tid, "ar_pref": ar_pref, "z1": z1.cpu(), "z0_t": z0_t.cpu(),
            "h_t": h_t, "k_pre_t": kp_t, "v_flat_t": vf_t,
        })
        if len(ode_tracks) >= 8: break

    # Disjoint cal / val_kv splits from 229-track corpus
    nar_recs = torch.load(YUE2_ROOT / "_v13_nar_teacher_mega_coupled.pt", map_location="cpu", weights_only=True)
    val_recs = nar_recs[-args.n_val_kv:]
    pool_cal = nar_recs[:-args.n_val_kv]
    step_c = max(len(pool_cal) // args.n_cal, 1)
    cal_recs = [pool_cal[i] for i in range(0, len(pool_cal), step_c)][:args.n_cal]
    del nar_recs, pool_cal; gc.collect()

    # Precompute Teacher KV on val_recs once (16 tracks -> tiny RAM)
    val_teacher = []
    for rec in val_recs:
        seq_t = [int(x) for x in rec["ar_prefix"]]
        h_t, kp_t, _, vf_t = extract_ar_hiddens_and_kv(ar_t, seq_t, device, 28)
        val_teacher.append({"seq": seq_t, "h_t": h_t, "k_pre_t": kp_t, "v_flat_t": vf_t})

    # Define Donor Arms:
    #   (name, donor_kind, max_layers, tap_layers, est_donor_ar_mib)
    #   Note: Base 28L Q8_0 AR ~ 1800 MiB; IQ3_XXS AR-6144 28L ~ 505 MiB (~18.0 MiB/layer)
    #   Half-Gig v11 AR (~250 MiB total across 28L, ~9 MiB/layer!)
    arms = [
        ("donor_28L_1tap_L27_ablation", "base_prefix", 28, [27], 505.0),
        ("donor_28L_4tap_oracle",       "base_prefix", 28, [6, 13, 20, 27], 505.0),
        ("donor_16L_4tap",              "base_prefix", 16, [3, 7, 11, 15], 288.0),
        ("donor_14L_4tap_halfdepth",    "base_prefix", 14, [3, 6, 9, 13], 252.0),
        ("donor_12L_4tap",              "base_prefix", 12, [2, 5, 8, 11], 216.0),
        ("donor_08L_4tap_ultratiny",    "base_prefix", 8,  [1, 3, 5, 7],  144.0),
        ("donor_halfgig_28L_4tap",      "halfgig",     28, [6, 13, 20, 27], 250.0),
        ("donor_halfgig_14L_4tap",      "halfgig",     14, [3, 6, 9, 13], 135.0),
    ]

    # Prepare Half-Gig student AR if present
    hg_dir = YUE2_ROOT / args.halfgig_dir
    ar_hg = None; remap_hg = None
    if (hg_dir / "yue2-3b-q8_0.gguf").exists():
        _, orig_to_new, _ = build_exact_spec_vocab_7168(
            tik_path, YUE2_ROOT / "v4_search_data", YUE2_ROOT / "v5_sax_search_harvest",
            YUE2_ROOT / "proxy/proxy_manifest.json", Path("/tmp/abc_all"),
        )
        sp_fb = orig_to_new.get(220, 0)
        remap_hg = lambda seq: [orig_to_new.get(int(x), sp_fb) for x in seq]
        ar_hg = load_ar_any_vocab(hg_dir / "yue2-3b-q8_0.gguf", SPEC_EOD + 209, device=device)
        for tr in ode_tracks:
            h_hg, _, _, _ = extract_ar_hiddens_and_kv(ar_hg, remap_hg(tr["ar_pref"]), device, 28)
            tr["h_hg"] = h_hg
        for vt in val_teacher:
            h_hg, _, _, _ = extract_ar_hiddens_and_kv(ar_hg, remap_hg(vt["seq"]), device, 28)
            vt["h_hg"] = h_hg
        print(f"Loaded Half-Gig donor AR ({hg_dir.name}) cleanly!", flush=True)
    else:
        arms = [a for a in arms if a[1] != "halfgig"]

    # Pre-cache tap RMS scales per layer on first 16 cal tracks so multi-layer concat is isotropic!
    print("Computing per-layer body RMS scales for isotropic multi-layer concat...", flush=True)
    rms_base = np.zeros(28, dtype=np.float64)
    rms_hg = np.zeros(28, dtype=np.float64)
    for rec in cal_recs[:16]:
        seq_t = [int(x) for x in rec["ar_prefix"]]
        h_t, _, _, _ = extract_ar_hiddens_and_kv(ar_t, seq_t, device, 28)
        for il in range(28):
            rms_base[il] += float(h_t[il][args.sink_skip:].float().pow(2).mean().sqrt().item()) / 16.0
        if ar_hg is not None:
            h_hg, _, _, _ = extract_ar_hiddens_and_kv(ar_hg, remap_hg(seq_t), device, 28)
            for il in range(28):
                rms_hg[il] += float(h_hg[il][args.sink_skip:].float().pow(2).mean().sqrt().item()) / 16.0

    results = {}

    for arm_name, d_kind, max_l, taps, est_ar_mib in arms:
        t_a = time.perf_counter()
        dx = 2048 * len(taps) + 1
        rms_vec = [float(rms_base[il] if d_kind == "base_prefix" else rms_hg[il]) for il in taps]
        print(f"\n=== ARM: {arm_name} | taps={taps} (dx={dx}) | est_AR={est_ar_mib:.0f} MiB ===", flush=True)

        # Accumulate ONE shared X^T X (dx x dx) in float64 AND 28 x (X^T Y_K, X^T Y_V) (dx x 1024) in float32->64!
        # Separate body (pos >= sink_skip) and sink (pos < sink_skip) Gram matrices!
        xtx_b = torch.zeros((dx, dx), dtype=torch.float64, device=device)
        xtx_s = torch.zeros((dx, dx), dtype=torch.float64, device=device)
        xty_kb = [torch.zeros((dx, 1024), dtype=torch.float32, device="cpu") for _ in range(28)]
        xty_vb = [torch.zeros((dx, 1024), dtype=torch.float32, device="cpu") for _ in range(28)]
        xty_ks = [torch.zeros((dx, 1024), dtype=torch.float32, device="cpu") for _ in range(28)]
        xty_vs = [torch.zeros((dx, 1024), dtype=torch.float32, device="cpu") for _ in range(28)]
        ss = args.sink_skip

        for idx_c, rec in enumerate(cal_recs):
            seq_t = [int(x) for x in rec["ar_prefix"]]
            h_t, kp_t, _, vf_t = extract_ar_hiddens_and_kv(ar_t, seq_t, device, 28)
            if d_kind == "base_prefix":
                h_d = h_t
            else:
                h_d, _, _, _ = extract_ar_hiddens_and_kv(ar_hg, remap_hg(seq_t), device, max_l)
            X = build_multilayer_feat(h_d, taps, device, rms_vec)  # (L, dx)
            Xb = X[ss:].double(); Xs = X[:ss].double()
            xtx_b.addmm_(Xb.T, Xb)
            xtx_s.addmm_(Xs.T, Xs)
            Xb32 = X[ss:]; Xs32 = X[:ss]
            for il in range(28):
                yk = kp_t[il].to(device=device, dtype=torch.float32)
                yv = vf_t[il].to(device=device, dtype=torch.float32)
                xty_kb[il].add_((Xb32.T @ yk[ss:]).cpu())
                xty_vb[il].add_((Xb32.T @ yv[ss:]).cpu())
                xty_ks[il].add_((Xs32.T @ yk[:ss]).cpu())
                xty_vs[il].add_((Xs32.T @ yv[:ss]).cpu())

        # Solve Cholesky ONCE for body and ONCE for sink!
        tr_b = float(torch.trace(xtx_b).item()) / max(dx, 1)
        A_b = xtx_b.clone(); A_b.diagonal().add_(args.lam * max(tr_b, 1e-8))
        L_b = torch.linalg.cholesky(A_b)

        tr_s = float(torch.trace(xtx_s).item()) / max(dx, 1)
        A_s = xtx_s.clone(); A_s.diagonal().add_(max(args.lam, 0.1) * max(tr_s, 1e-8))
        L_s = torch.linalg.cholesky(A_s)

        W_kb, W_vb, W_ks, W_vs = [], [], [], []
        for il in range(28):
            W_kb.append(torch.cholesky_solve(xty_kb[il].to(device=device, dtype=torch.float64), L_b).float())
            W_vb.append(torch.cholesky_solve(xty_vb[il].to(device=device, dtype=torch.float64), L_b).float())
            W_ks.append(torch.cholesky_solve(xty_ks[il].to(device=device, dtype=torch.float64), L_s).float())
            W_vs.append(torch.cholesky_solve(xty_vs[il].to(device=device, dtype=torch.float64), L_s).float())
        del xtx_b, xtx_s, A_b, A_s, L_b, L_s, xty_kb, xty_vb, xty_ks, xty_vs
        gc.collect(); torch.cuda.empty_cache()

        # Evaluate Full-Rank + Truncated-SVD Low-Rank Pareto Sweep (ranks: Full, 256, 128, 64)
        ranks_to_test = [0, 256, 128, 64] if ("14L" in arm_name or "16L" in arm_name or "halfgig" in arm_name or "oracle" in arm_name) else [0, 128]
        arm_res = {"taps": taps, "dx": dx, "est_ar_mib": est_ar_mib, "ranks": {}}

        for rk in ranks_to_test:
            # Factorize linear weights (keep bias row exact!)
            Wk_use, Wv_use = [], []
            for il in range(28):
                if rk == 0:
                    Wk_use.append(W_kb[il]); Wv_use.append(W_vb[il])
                else:
                    _, _, wk_lin = low_rank_truncate(W_kb[il][:-1, :], rk)
                    _, _, wv_lin = low_rank_truncate(W_vb[il][:-1, :], rk)
                    Wk_use.append(torch.cat([wk_lin, W_kb[il][-1:, :]], dim=0))
                    Wv_use.append(torch.cat([wv_lin, W_vb[il][-1:, :]], dim=0))

            # Byte budget of Plato's Keys (FP16 and Q4_0 ~ 4.5 bpw!)
            n_params_lin = (28 * 2 * (dx - 1) * 1024) if rk == 0 else (28 * 2 * ((dx - 1) + 1024) * rk)
            key_mib_fp16 = n_params_lin * 2.0 / (1024**2)
            key_mib_q4   = n_params_lin * 0.5625 / (1024**2)

            # Eval held-out KV R^2 & Cos across all 28 layers (and split early L0..13 vs deep L14..27!)
            kr2, kc, vr2, vc = [], [], [], []
            for il in range(28):
                ypk, ytk, ypv, ytv = [], [], [], []
                for vt in val_teacher:
                    hd = vt["h_t"] if d_kind == "base_prefix" else vt["h_hg"]
                    Xv = build_multilayer_feat(hd, taps, device, rms_vec)[ss:]
                    ypk.append(Xv @ Wk_use[il]); ytk.append(vt["k_pre_t"][il][ss:].to(device=device, dtype=torch.float32))
                    ypv.append(Xv @ Wv_use[il]); ytv.append(vt["v_flat_t"][il][ss:].to(device=device, dtype=torch.float32))
                ek = eval_linear_fit(torch.cat(ypk, 0), torch.cat(ytk, 0))
                ev = eval_linear_fit(torch.cat(ypv, 0), torch.cat(ytv, 0))
                kr2.append(ek["r2"]); kc.append(ek["cos"]); vr2.append(ev["r2"]); vc.append(ev["cos"])

            # TRUE 16-Step RK2 ODE through FROZEN Base Q8_0 NAR!
            def _synth_kv(tr):
                hd = tr["h_t"] if d_kind == "base_prefix" else tr["h_hg"]
                X = build_multilayer_feat(hd, taps, device, rms_vec)
                ks_o, vs_o = [], []
                for il in range(28):
                    pk = X @ Wk_use[il]; pv = X @ Wv_use[il]
                    pk[:ss] = X[:ss] @ W_ks[il]; pv[:ss] = X[:ss] @ W_vs[il]
                    ks_o.append(k_pre_to_rope_k(pk.to(torch.bfloat16), t_knorms[il]))
                    vs_o.append(v_flat_to_heads(pv.to(torch.bfloat16)))
                return ks_o, vs_o

            ode = eval_ode16_with_kv(nar_t, ode_tracks, _synth_kv, device)
            rkey = "full" if rk == 0 else f"r{rk}"
            est_tot_gib_q4nar = (est_ar_mib + key_mib_q4 + 695.0) / 1024.0  # Unpruned Q4_K NAR ~ 695 MiB!
            arm_res["ranks"][rkey] = {
                "rank": rk,
                "key_mib_fp16": round(key_mib_fp16, 1),
                "key_mib_q4": round(key_mib_q4, 1),
                "est_total_gib_with_q4k_nar": round(est_tot_gib_q4nar, 3),
                "K_r2_all": round(float(np.mean(kr2)), 4), "V_r2_all": round(float(np.mean(vr2)), 4),
                "V_r2_L0_13": round(float(np.mean(vr2[:14])), 4), "V_r2_L14_27": round(float(np.mean(vr2[14:])), 4),
                "K_cos_all": round(float(np.mean(kc)), 4), "V_cos_all": round(float(np.mean(vc)), 4),
                "ode16": ode,
            }
            print(
                f"  [{rkey:4s} | Key={key_mib_q4:5.1f}M Q4 ({key_mib_fp16:5.1f}M FP16) | EstTot={est_tot_gib_q4nar:.3f}G] "
                f"K_R2={np.mean(kr2):.4f} V_R2={np.mean(vr2):.4f} (L0-13:{np.mean(vr2[:14]):.3f} L14-27:{np.mean(vr2[14:]):.3f}) | "
                f"ODE16 E2E_z0={ode['mse']:.5f} cos={ode['cos']:.5f} HF={ode['hf']:.5f} stdR={ode['stdR']:.3f}",
                flush=True,
            )
            del Wk_use, Wv_use

        results[arm_name] = arm_res
        del W_kb, W_vb, W_ks, W_vs; gc.collect(); torch.cuda.empty_cache()
        print(f"  Arm done in {time.perf_counter()-t_a:.1f}s", flush=True)

    out_obj = {
        "n_cal": len(cal_recs), "n_val_kv": len(val_teacher), "sink_skip": args.sink_skip, "lam": args.lam,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "arms": results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\nSAVED PK-EXP2 receipt -> {args.out} ({time.perf_counter()-t0:.1f}s)!", flush=True)


if __name__ == "__main__":
    main()
