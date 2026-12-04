"""PK-EXP1 (RQ1 + RQ2): YuE2 Attention Sink Audit, Cross-Quantization Platonic KV Maps, & +0 B Weight-Fused Alignment.

Zero gradient descent. Closed-form float64 exact solvers tested on TRUE 16-Step RK2 ODE E2E_z0
through FROZEN Base Q8_0 NAR (plus full AR_task, AR_gen, ABC KL verification for +0 B fusion).

Usage (on sparky):
  ./.venv/bin/python /path/to/exp1_platonic_kv_probe.py \
      --student out_models/v15_unpruned_master_0979g_final \
      --out /tmp/pk_exp1_v15.json
"""
from __future__ import annotations
import argparse, gc, json, math, sys, time
from pathlib import Path
import gguf, numpy as np, torch, torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
YUE2_ROOT = Path.home() / "exl3_yue2"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(YUE2_ROOT))

from plato_math import StreamingLinearStats, eval_linear_fit
from yue2_torch import (
    K_CODEC_OFFSET, Yue2ARStudentTorch, Yue2NARStudentTorch,
    _apply_rope_neox, _rms_norm, ar_teacher_cache, eval_ar_kl,
    load_proxy_probes, logit_clamped, read_tensor_f32,
)
from pure_lofi_builder import ORIG_EOD, SPEC_EOD, build_exact_spec_vocab_7168
from stage2_torch import load_ar_any_vocab

N_TEXT_SPEC = SPEC_EOD + 209


@torch.no_grad()
def run_rk2_16_fn(vel_fn, z1: torch.Tensor) -> torch.Tensor:
    z = z1.clone()
    for si in range(16):
        t_hi = 1.0 - si / 16.0
        t_lo = 1.0 - (si + 1) / 16.0
        t_mid = 0.5 * (t_hi + t_lo)
        dt = t_hi - t_lo
        v1 = vel_fn(z, logit_clamped(t_hi))
        vm = vel_fn(z - 0.5 * dt * v1, logit_clamped(t_mid))
        z = z - dt * vm
    return z


@torch.no_grad()
def z0_metrics(zs: torch.Tensor, zt: torch.Tensor) -> dict[str, float]:
    zs = zs.float(); zt = zt.float()
    dzs = zs[:, 1:, :] - zs[:, :-1, :]; dzt = zt[:, 1:, :] - zt[:, :-1, :]
    return {
        "mse": float(F.mse_loss(zs, zt).item()),
        "cos": float(F.cosine_similarity(zs.reshape(-1, 64), zt.reshape(-1, 64), dim=-1).mean().item()),
        "hf": float(F.mse_loss(dzs, dzt).item()),
        "stdR": float((zs.std() / zt.std().clamp_min(1e-6)).item()),
        "hfR": float((dzs.std() / dzt.std().clamp_min(1e-6)).item()),
    }


@torch.no_grad()
def extract_ar_full_states(ar_mod, tokens_1d: list[int], device: str):
    """Returns per-layer (h_in, k_pre, k_post, v_flat) on CPU bf16 for exact Platonic analysis."""
    tg = torch.tensor([tokens_1d], dtype=torch.long, device=device)
    x = ar_mod.embed_tokens[tg]
    h_ins, k_pres, k_posts, v_flats = [], [], [], []
    for il in range(28):
        l = ar_mod.layers[il]; B, L, _ = x.shape
        h_in = _rms_norm(x, l.input_ln, 1e-6)
        q_pre = F.linear(h_in, l.q_proj)
        k_pre = F.linear(h_in, l.k_proj)
        v_flat = F.linear(h_in, l.v_proj)
        q = _apply_rope_neox(_rms_norm(q_pre.view(B, L, 16, 128), l.q_norm, 1e-6).transpose(1, 2), 0)
        k = _apply_rope_neox(_rms_norm(k_pre.view(B, L, 8, 128), l.k_norm, 1e-6).transpose(1, 2), 0)
        v = v_flat.view(B, L, 8, 128).transpose(1, 2)
        h_ins.append(h_in[0].cpu())
        k_pres.append(k_pre[0].cpu())
        k_posts.append(k.cpu())
        v_flats.append(v_flat[0].cpu())
        ao = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True)
        h = x + F.linear(ao.transpose(1, 2).reshape(B, L, -1), l.o_proj)
        m_in = _rms_norm(h, l.post_ln, 1e-6)
        x = h + F.linear(F.silu(F.linear(m_in, l.gate_proj)) * F.linear(m_in, l.up_proj), l.down_proj)
    return h_ins, k_pres, k_posts, v_flats


def k_pre_to_rope_k(k_pre_2d: torch.Tensor, k_norm_w: torch.Tensor) -> torch.Tensor:
    """(L, 1024) -> (1, 8, L, 128) post-qk_norm + RoPE."""
    L = k_pre_2d.shape[0]
    kn = _rms_norm(k_pre_2d.view(1, L, 8, 128), k_norm_w.to(k_pre_2d.dtype), 1e-6).transpose(1, 2)
    return _apply_rope_neox(kn, 0)


def v_flat_to_heads(v_flat_2d: torch.Tensor) -> torch.Tensor:
    """(L, 1024) -> (1, 8, L, 128)."""
    L = v_flat_2d.shape[0]
    return v_flat_2d.view(1, L, 8, 128).transpose(1, 2).contiguous()


@torch.no_grad()
def eval_ode16_with_kv(nar_t, ode_tracks, kv_fn, device: str) -> dict[str, float]:
    """Run exact 16-step RK2 ODE through frozen Base Q8_0 NAR using kv_fn(tr) -> (ks, vs)."""
    ms = []
    for tr in ode_tracks:
        ks, vs = kv_fn(tr)
        ks_g = [k.to(device=device, dtype=torch.bfloat16) for k in ks]
        vs_g = [v.to(device=device, dtype=torch.bfloat16) for v in vs]
        z1 = tr["z1"].to(device); z0_t = tr["z0_t"].to(device)
        z0_s = run_rk2_16_fn(lambda st, rt: nar_t.velocity(ks_g, vs_g, st, rt), z1)
        ms.append(z0_metrics(z0_s, z0_t))
    return {k: round(float(np.mean([m[k] for m in ms])), 5) for k in ("mse", "cos", "hf", "stdR", "hfR")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", type=str, required=True, help="Relative to ~/exl3_yue2 or absolute path to student model dir")
    ap.add_argument("--n-cal", type=int, default=64, help="Number of calibration tracks from _v13_nar_teacher_mega_coupled.pt")
    ap.add_argument("--n-val-kv", type=int, default=16, help="Held-out tracks for KV R^2 / Cosine")
    ap.add_argument("--sink-skip", type=int, default=2, help="Number of leading tokens masked during sink-filtered fit (Token 0..sink_skip-1)")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = "cuda"
    base_dir = YUE2_ROOT / "base_model"
    base_gguf = base_dir / "yue2-3b-q8_0.gguf"
    stu_dir = Path(args.student) if Path(args.student).is_absolute() else (YUE2_ROOT / args.student)
    stu_gguf = stu_dir / "yue2-3b-q8_0.gguf"
    assert stu_gguf.exists(), f"Missing {stu_gguf}"

    cfg = json.loads((stu_dir / "sidecars/yue2-model-config.json").read_text())
    is_spec_vocab = (int(cfg.get("vocab_size", 184704)) != 184704)
    tik_path = base_dir / "sidecars/yue2-qwen.tiktoken"

    if is_spec_vocab:
        kept_text_orig, orig_to_new, _ = build_exact_spec_vocab_7168(
            tik_path, YUE2_ROOT / "v4_search_data", YUE2_ROOT / "v5_sax_search_harvest",
            YUE2_ROOT / "proxy/proxy_manifest.json", Path("/tmp/abc_all"),
        )
        spec_music_end = SPEC_EOD + 209
        sp_fb = orig_to_new.get(220, 0)
        remap_seq = lambda seq: [orig_to_new.get(int(x), sp_fb) for x in seq]
    else:
        spec_music_end = ORIG_EOD + 209
        remap_seq = lambda seq: [int(x) for x in seq]

    print(f"=== PK-EXP1 (RQ1+RQ2) | Student: {stu_dir.name} | spec_vocab={is_spec_vocab} | n_cal={args.n_cal} ===", flush=True)

    # 1. Load Teacher AR + Student AR + proxy probes + 8 held-out ODE16 tracks
    ar_t = Yue2ARStudentTorch.from_gguf(base_gguf, device=device, dtype=torch.bfloat16)
    ar_task_val, ar_gen_val, _ = load_proxy_probes(
        YUE2_ROOT / "proxy/proxy_manifest.json", YUE2_ROOT / "proxy/nar_snaps.npz",
        YUE2_ROOT / "proxy/semantics", tik_path, ar_t, device=device,
    )
    vp_t, vlp_t = ar_teacher_cache(ar_t, ar_task_val)
    vp_g, vlp_g = ar_teacher_cache(ar_t, ar_gen_val)
    vp_t_c = [x.cpu() for x in vp_t]; vlp_t_c = [x.cpu() for x in vlp_t]
    vp_g_c = [x.cpu() for x in vp_g]; vlp_g_c = [x.cpu() for x in vlp_g]
    del vp_t, vlp_t, vp_g, vlp_g

    nar_t = Yue2NARStudentTorch.from_gguf(base_gguf, device=device, dtype=torch.bfloat16)
    t_knorms = [ar_t.layers[il].k_norm.data.clone() for il in range(28)]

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
        _, kpt, kt, vt_f = extract_ar_full_states(ar_t, ar_pref, device)
        vs_t = [v_flat_to_heads(v) for v in vt_f]
        g = torch.Generator(device=device).manual_seed(77700 + len(ode_tracks))
        z1 = torch.randn((1, len(sems), 64), generator=g, device=device, dtype=torch.float32)
        ks_g = [k.to(device) for k in kt]; vs_g = [v.to(device) for v in vs_t]
        z0_t = run_rk2_16_fn(lambda st, rt: nar_t.velocity(ks_g, vs_g, st, rt), z1)
        ode_tracks.append({
            "id": tid, "ar_pref": ar_pref, "z1": z1.cpu(), "z0_t": z0_t.cpu(),
            "k_pre_t": kpt, "k_post_t": kt, "v_flat_t": vt_f,
        })
        if len(ode_tracks) >= 8: break

    # Load Student AR
    ar_s = load_ar_any_vocab(stu_gguf, spec_music_end, device=device) if is_spec_vocab else Yue2ARStudentTorch.from_gguf(stu_gguf, device=device, dtype=torch.bfloat16)
    s_knorms = [ar_s.layers[il].k_norm.data.clone() for il in range(28)]

    for tr in ode_tracks:
        hi_s, kp_s, k_s, vf_s = extract_ar_full_states(ar_s, remap_seq(tr["ar_pref"]), device)
        tr["h_in_s"] = hi_s; tr["k_pre_s"] = kp_s; tr["k_post_s"] = k_s; tr["v_flat_s"] = vf_s

    # Calibration + held-out KV tracks from the 229-track coupled corpus (strict disjoint split!)
    nar_recs = torch.load(YUE2_ROOT / "_v13_nar_teacher_mega_coupled.pt", map_location="cpu", weights_only=True)
    # Deterministic disjoint split: last n_val_kv for KV val, evenly sampled n_cal from earlier tracks
    val_recs = nar_recs[-args.n_val_kv:]
    pool_cal = nar_recs[:-args.n_val_kv]
    step_c = max(len(pool_cal) // args.n_cal, 1)
    cal_recs = [pool_cal[i] for i in range(0, len(pool_cal), step_c)][:args.n_cal]
    del nar_recs, pool_cal; gc.collect()

    # =========================================================================
    # PART A: ATTENTION SINK AUDIT + STREAMING SUFFICIENT STATS (RQ1 + RQ2)
    # =========================================================================
    print(f"\n--- PART A: Attention Sink Profile & Streaming Stats ({len(cal_recs)} cal tracks) ---", flush=True)
    # Stats for V (1024->1024) and K_pre (1024->1024), both ALL tokens and SINK-FILTERED (pos >= sink_skip)
    st_v_all = [StreamingLinearStats(1024, 1024, device=device) for _ in range(28)]
    st_v_flt = [StreamingLinearStats(1024, 1024, device=device) for _ in range(28)]
    st_k_all = [StreamingLinearStats(1024, 1024, device=device) for _ in range(28)]
    st_k_flt = [StreamingLinearStats(1024, 1024, device=device) for _ in range(28)]
    # Separate Sink-only stats (pos 0..sink_skip-1) for hybrid sink-aware mapping!
    st_v_snk = [StreamingLinearStats(1024, 1024, device=device) for _ in range(28)]
    st_k_snk = [StreamingLinearStats(1024, 1024, device=device) for _ in range(28)]
    # Weight-space RQ2 stats: h_in_s (2048) -> V_t (1024) and K_pre_t (1024)
    st_wv_flt = [StreamingLinearStats(2048, 1024, device=device) for _ in range(28)]
    st_wk_flt = [StreamingLinearStats(2048, 1024, device=device) for _ in range(28)]

    sink_rms_h = np.zeros((28, 6), dtype=np.float64)   # pos 0, 1, 2, 3, body_med, max_pos_ratio
    sink_rms_v = np.zeros((28, 6), dtype=np.float64)
    sink_rms_k = np.zeros((28, 6), dtype=np.float64)
    n_sink_cnt = 0

    for idx_c, rec in enumerate(cal_recs):
        seq_t = [int(x) for x in rec["ar_prefix"]]
        seq_s = remap_seq(seq_t)
        hi_t, kp_t, _, vf_t = extract_ar_full_states(ar_t, seq_t, device)
        hi_s, kp_s, _, vf_s = extract_ar_full_states(ar_s, seq_s, device)
        ss = args.sink_skip
        for il in range(28):
            vt_g = vf_t[il].to(device); vs_g = vf_s[il].to(device)
            kt_g = kp_t[il].to(device); ks_g = kp_s[il].to(device)
            his_g = hi_s[il].to(device)

            st_v_all[il].update(vs_g, vt_g)
            st_k_all[il].update(ks_g, kt_g)
            st_v_flt[il].update(vs_g[ss:], vt_g[ss:])
            st_k_flt[il].update(ks_g[ss:], kt_g[ss:])
            st_v_snk[il].update(vs_g[:ss], vt_g[:ss])
            st_k_snk[il].update(ks_g[:ss], kt_g[:ss])
            st_wv_flt[il].update(his_g[ss:], vt_g[ss:])
            st_wk_flt[il].update(his_g[ss:], kt_g[ss:])

            if idx_c < 24:
                rh = hi_t[il].float().norm(dim=-1).numpy() / math.sqrt(2048)
                rv = vf_t[il].float().norm(dim=-1).numpy() / math.sqrt(1024)
                rk = kp_t[il].float().norm(dim=-1).numpy() / math.sqrt(1024)
                for arr, acc in ((rh, sink_rms_h), (rv, sink_rms_v), (rk, sink_rms_k)):
                    bmed = float(np.median(arr[4:])) + 1e-12
                    acc[il, 0] += float(arr[0])
                    acc[il, 1] += float(arr[1])
                    acc[il, 2] += float(arr[2])
                    acc[il, 3] += float(arr[3])
                    acc[il, 4] += bmed
                    acc[il, 5] += float(arr[0] / bmed)
        if idx_c < 24:
            n_sink_cnt += 1
        if (idx_c + 1) % 16 == 0 or (idx_c + 1) == len(cal_recs):
            print(f"  [CAL PASS] {idx_c+1}/{len(cal_recs)} ({time.perf_counter()-t0:.1f}s | body tokens/layer={st_v_flt[0].n})", flush=True)

    sink_rms_h /= max(n_sink_cnt, 1); sink_rms_v /= max(n_sink_cnt, 1); sink_rms_k /= max(n_sink_cnt, 1)
    print("\n  [ATTENTION SINK AUDIT — Teacher Base Q8_0 (pos0 / body_median RMS ratio)]:", flush=True)
    sink_summary = []
    for il in range(28):
        row = {
            "layer": il,
            "h_pos0": round(float(sink_rms_h[il, 0]), 3), "h_body": round(float(sink_rms_h[il, 4]), 3), "h_ratio": round(float(sink_rms_h[il, 5]), 2),
            "k_pos0": round(float(sink_rms_k[il, 0]), 3), "k_body": round(float(sink_rms_k[il, 4]), 3), "k_ratio": round(float(sink_rms_k[il, 5]), 2),
            "v_pos0": round(float(sink_rms_v[il, 0]), 3), "v_body": round(float(sink_rms_v[il, 4]), 3), "v_ratio": round(float(sink_rms_v[il, 5]), 2),
        }
        sink_summary.append(row)
        if il in (0, 1, 7, 13, 19, 25, 27):
            print(f"    L{il:02d}: H pos0/body={row['h_ratio']:5.2f}x ({row['h_pos0']:.2f}/{row['h_body']:.2f}) | K pos0/body={row['k_ratio']:5.2f}x | V pos0/body={row['v_ratio']:5.2f}x", flush=True)

    # Pre-extract held-out KV val tracks
    val_kv_data = []
    for rec in val_recs:
        seq_t = [int(x) for x in rec["ar_prefix"]]
        _, kp_t, _, vf_t = extract_ar_full_states(ar_t, seq_t, device)
        hi_s, kp_s, _, vf_s = extract_ar_full_states(ar_s, remap_seq(seq_t), device)
        val_kv_data.append({"k_pre_t": kp_t, "v_flat_t": vf_t, "h_in_s": hi_s, "k_pre_s": kp_s, "v_flat_s": vf_s})

    @torch.no_grad()
    def eval_kv_maps(map_k_list, map_v_list, use_hi_in=False, split_sink=False, map_k_snk=None, map_v_snk=None):
        """Evaluate held-out KV R^2/Cos (16 tracks) AND true 16-step RK2 ODE E2E_z0 (8 tracks, frozen Base Q8_0 NAR)."""
        ss = args.sink_skip
        k_r2s, k_coss, v_r2s, v_coss = [], [], [], []
        for il in range(28):
            mk = map_k_list[il]; mv = map_v_list[il]
            yp_k, yt_k, yp_v, yt_v = [], [], [], []
            for d in val_kv_data:
                xk = (d["h_in_s"][il] if use_hi_in else d["k_pre_s"][il]).to(device=device, dtype=torch.float32)
                xv = (d["h_in_s"][il] if use_hi_in else d["v_flat_s"][il]).to(device=device, dtype=torch.float32)
                pk = xk if mk is None else (xk @ mk)
                pv = xv if mv is None else (xv @ mv)
                if split_sink and map_k_snk is not None:
                    pk[:ss] = xk[:ss] @ map_k_snk[il]
                    pv[:ss] = xv[:ss] @ map_v_snk[il]
                yp_k.append(pk[ss:]); yt_k.append(d["k_pre_t"][il][ss:].to(device=device, dtype=torch.float32))
                yp_v.append(pv[ss:]); yt_v.append(d["v_flat_t"][il][ss:].to(device=device, dtype=torch.float32))
            ek = eval_linear_fit(torch.cat(yp_k, 0), torch.cat(yt_k, 0))
            ev = eval_linear_fit(torch.cat(yp_v, 0), torch.cat(yt_v, 0))
            k_r2s.append(ek["r2"]); k_coss.append(ek["cos"])
            v_r2s.append(ev["r2"]); v_coss.append(ev["cos"])

        def _kv_fn(tr):
            ks_out, vs_out = [], []
            for il in range(28):
                mk = map_k_list[il]; mv = map_v_list[il]
                xk = (tr["h_in_s"][il] if use_hi_in else tr["k_pre_s"][il]).to(device=device, dtype=torch.float32)
                xv = (tr["h_in_s"][il] if use_hi_in else tr["v_flat_s"][il]).to(device=device, dtype=torch.float32)
                pk = xk if mk is None else (xk @ mk)
                pv = xv if mv is None else (xv @ mv)
                if split_sink and map_k_snk is not None:
                    pk[:ss] = xk[:ss] @ map_k_snk[il]
                    pv[:ss] = xv[:ss] @ map_v_snk[il]
                elif mk is not None and not use_hi_in:
                    # keep pos 0..ss-1 uncorrupted if requested only on body? No, test exact global apply vs split_sink!
                    pass
                kn = t_knorms[il] if mk is not None else s_knorms[il]
                ks_out.append(k_pre_to_rope_k(pk.to(torch.bfloat16), kn))
                vs_out.append(v_flat_to_heads(pv.to(torch.bfloat16)))
            return ks_out, vs_out

        ode = eval_ode16_with_kv(nar_t, ode_tracks, _kv_fn, device)
        return {
            "K_r2": round(float(np.mean(k_r2s)), 5), "K_cos": round(float(np.mean(k_coss)), 5),
            "V_r2": round(float(np.mean(v_r2s)), 5), "V_cos": round(float(np.mean(v_coss)), 5),
            "ode16": ode,
        }

    # =========================================================================
    # PART B: 7-WAY CLOSED-FORM PLATONIC KV MAP ABLATION (ZERO GRADIENT DESCENT!)
    # =========================================================================
    print("\n--- PART B: Closed-Form Cross-Quantization Platonic KV Ablation (Frozen Base Q8_0 NAR) ---", flush=True)
    ablation = {}

    # 0) Oracle Teacher KV (sanity check = 0.00000!)
    oracle_ode = eval_ode16_with_kv(nar_t, ode_tracks, lambda tr: (tr["k_post_t"], [v_flat_to_heads(v) for v in tr["v_flat_t"]]), device)
    ablation["0_oracle_teacher_kv"] = {"K_r2": 1.0, "K_cos": 1.0, "V_r2": 1.0, "V_cos": 1.0, "ode16": oracle_ode}
    print(f"  [0_oracle_teacher_kv      ] ODE16 E2E_z0={oracle_ode['mse']:.5f} cos={oracle_ode['cos']:.5f}", flush=True)

    # 1) Raw Student KV (baseline)
    r_raw = eval_kv_maps([None]*28, [None]*28)
    ablation["1_raw_student_kv"] = r_raw
    print(f"  [1_raw_student_kv         ] K_R2={r_raw['K_r2']:.4f} V_R2={r_raw['V_r2']:.4f} | ODE16 E2E_z0={r_raw['ode16']['mse']:.5f} cos={r_raw['ode16']['cos']:.5f} stdR={r_raw['ode16']['stdR']:.3f}", flush=True)

    # 2) Global Orthogonal Procrustes + Scale (NO sink filter)
    mk_p_all, mv_p_all = [], []
    for il in range(28):
        Rk, sk = st_k_all[il].solve_procrustes(); Rv, sv = st_v_all[il].solve_procrustes()
        mk_p_all.append(sk * Rk); mv_p_all.append(sv * Rv)
    r_p_all = eval_kv_maps(mk_p_all, mv_p_all)
    ablation["2_procrustes_global_nosink"] = r_p_all
    print(f"  [2_procrustes_nosink      ] K_R2={r_p_all['K_r2']:.4f} V_R2={r_p_all['V_r2']:.4f} | ODE16 E2E_z0={r_p_all['ode16']['mse']:.5f} cos={r_p_all['ode16']['cos']:.5f} stdR={r_p_all['ode16']['stdR']:.3f}", flush=True)

    # 3) Global Orthogonal Procrustes + Scale (SINK-FILTERED)
    mk_p_flt, mv_p_flt, mk_snk_id, mv_snk_id = [], [], [], []
    for il in range(28):
        Rk, sk = st_k_flt[il].solve_procrustes(); Rv, sv = st_v_flt[il].solve_procrustes()
        mk_p_flt.append(sk * Rk); mv_p_flt.append(sv * Rv)
        mk_snk_id.append(st_k_snk[il].solve_ridge(lam_rel=1e-1))
        mv_snk_id.append(st_v_snk[il].solve_ridge(lam_rel=1e-1))
    r_p_flt = eval_kv_maps(mk_p_flt, mv_p_flt)
    ablation["3_procrustes_global_sinkfilt"] = r_p_flt
    print(f"  [3_procrustes_sinkfilt    ] K_R2={r_p_flt['K_r2']:.4f} V_R2={r_p_flt['V_r2']:.4f} | ODE16 E2E_z0={r_p_flt['ode16']['mse']:.5f} cos={r_p_flt['ode16']['cos']:.5f} stdR={r_p_flt['ode16']['stdR']:.3f}", flush=True)

    # 4) Per-Head GQA Orthogonal Procrustes + Scale (SINK-FILTERED)
    mk_ph, mv_ph = [], []
    for il in range(28):
        mk_ph.append(st_k_flt[il].solve_per_head_procrustes(8)[0])
        mv_ph.append(st_v_flt[il].solve_per_head_procrustes(8)[0])
    r_ph = eval_kv_maps(mk_ph, mv_ph)
    ablation["4_procrustes_perhead_sinkfilt"] = r_ph
    print(f"  [4_procrustes_perhead     ] K_R2={r_ph['K_r2']:.4f} V_R2={r_ph['V_r2']:.4f} | ODE16 E2E_z0={r_ph['ode16']['mse']:.5f} cos={r_ph['ode16']['cos']:.5f} stdR={r_ph['ode16']['stdR']:.3f}", flush=True)

    # 5) Closed-Form Ridge (NO sink filter vs SINK-FILTERED + split sink)
    for lam in (1e-3, 1e-2, 1e-1):
        mk_r = [st_k_flt[il].solve_ridge(lam_rel=lam) for il in range(28)]
        mv_r = [st_v_flt[il].solve_ridge(lam_rel=lam) for il in range(28)]
        rr = eval_kv_maps(mk_r, mv_r)
        ablation[f"5_ridge_sinkfilt_lam{lam}"] = rr
        print(f"  [5_ridge_sinkfilt lam={lam:<5}] K_R2={rr['K_r2']:.4f} V_R2={rr['V_r2']:.4f} | ODE16 E2E_z0={rr['ode16']['mse']:.5f} cos={rr['ode16']['cos']:.5f} stdR={rr['ode16']['stdR']:.3f}", flush=True)
        if lam == 1e-2:
            rr_sp = eval_kv_maps(mk_r, mv_r, split_sink=True, map_k_snk=mk_snk_id, map_v_snk=mv_snk_id)
            ablation["5b_ridge_splitsink_lam0.01"] = rr_sp
            print(f"  [5b_ridge_splitsink 0.01  ] K_R2={rr_sp['K_r2']:.4f} V_R2={rr_sp['V_r2']:.4f} | ODE16 E2E_z0={rr_sp['ode16']['mse']:.5f} cos={rr_sp['ode16']['cos']:.5f} stdR={rr_sp['ode16']['stdR']:.3f}", flush=True)

    # 6) Direct h_in -> (K_pre_t, V_t) Weight-Space Ridge (+0 B upper bound before re-forwarding AR!)
    for lam in (1e-2, 1e-1, 1.0):
        mk_w = [st_wk_flt[il].solve_weight_anchored_ridge(ar_s.layers[il].k_proj.data, lam_rel=lam).T for il in range(28)]
        mv_w = [st_wv_flt[il].solve_weight_anchored_ridge(ar_s.layers[il].v_proj.data, lam_rel=lam).T for il in range(28)]
        rw = eval_kv_maps(mk_w, mv_w, use_hi_in=True)
        ablation[f"6_weight_anchored_kv_only_lam{lam}"] = rw
        print(f"  [6_w_anchored_kv lam={lam:<4} ] K_R2={rw['K_r2']:.4f} V_R2={rw['V_r2']:.4f} | ODE16 E2E_z0={rw['ode16']['mse']:.5f} cos={rw['ode16']['cos']:.5f} stdR={rw['ode16']['stdR']:.3f}", flush=True)

    # =========================================================================
    # PART C (RQ2): TRUE +0 BYTE SEQUENTIAL WEIGHT-FUSED PLATO'S KEY IN AR!
    # Tests replacing AR's actual W_k, W_v in-place (evaluating BOTH AR KL & NAR ODE16!)
    # =========================================================================
    print("\n--- PART C (RQ2): True +0 B Sequential Weight-Fused Plato's Key (AR KL + ODE16 E2E!) ---", flush=True)
    def _remap_val(items):
        out = []
        for it in items:
            t_o = it["ar_tokens"].tolist() if isinstance(it["ar_tokens"], torch.Tensor) else list(it["ar_tokens"])
            if isinstance(t_o[0], list): t_o = t_o[0]
            out.append({**it, "ar_tokens": remap_seq(t_o)})
        return out

    val_t_r = _remap_val(ar_task_val); val_g_r = _remap_val(ar_gen_val)
    vp_t_g = [x.to(device) for x in vp_t_c]; vlp_t_g = [x.to(device) for x in vlp_t_c]
    vp_g_g = [x.to(device) for x in vp_g_c]; vlp_g_g = [x.to(device) for x in vlp_g_c]

    base_ar_kt = eval_ar_kl(ar_s, val_t_r, vp_t_g, vlp_t_g)
    base_ar_kg = eval_ar_kl(ar_s, val_g_r, vp_g_g, vlp_g_g)
    print(f"  [RAW STUDENT AR ] AR_task={base_ar_kt:.5f} AR_gen={base_ar_kg:.5f} | ODE16 E2E_z0={r_raw['ode16']['mse']:.5f}", flush=True)

    orig_wk = [ar_s.layers[il].k_proj.data.clone() for il in range(28)]
    orig_wv = [ar_s.layers[il].v_proj.data.clone() for il in range(28)]

    rq2_results = {"raw_student": {"ar_task": round(base_ar_kt, 5), "ar_gen": round(base_ar_kg, 5), "ode16": r_raw["ode16"]}}
    for lam in (0.05, 0.2, 1.0):
        for mode in ("V_only", "K_and_V"):
            # Restore original student weights, then apply closed-form weight-anchored Plato's Key!
            for il in range(28):
                ar_s.layers[il].k_proj.data.copy_(orig_wk[il])
                ar_s.layers[il].v_proj.data.copy_(orig_wv[il])
                wv_star = st_wv_flt[il].solve_weight_anchored_ridge(orig_wv[il], lam_rel=lam)
                ar_s.layers[il].v_proj.data.copy_(wv_star.to(torch.bfloat16))
                if mode == "K_and_V":
                    wk_star = st_wk_flt[il].solve_weight_anchored_ridge(orig_wk[il], lam_rel=lam)
                    ar_s.layers[il].k_proj.data.copy_(wk_star.to(torch.bfloat16))
            kt_f = eval_ar_kl(ar_s, val_t_r, vp_t_g, vlp_t_g)
            kg_f = eval_ar_kl(ar_s, val_g_r, vp_g_g, vlp_g_g)
            # Re-extract REAL student KV with the fused weights!
            def _real_fused_kv(tr):
                _, _, k_post, v_fl = extract_ar_full_states(ar_s, remap_seq(tr["ar_pref"]), device)
                return k_post, [v_flat_to_heads(v) for v in v_fl]
            ode_f = eval_ode16_with_kv(nar_t, ode_tracks, _real_fused_kv, device)
            tag = f"fused_{mode}_lam{lam}"
            rq2_results[tag] = {"ar_task": round(kt_f, 5), "ar_gen": round(kg_f, 5), "ode16": ode_f}
            print(f"  [{tag:22s}] AR_task={kt_f:.5f} ({kt_f-base_ar_kt:+.5f}) AR_gen={kg_f:.5f} ({kg_f-base_ar_kg:+.5f}) | ODE16 E2E_z0={ode_f['mse']:.5f} ({ode_f['mse']-r_raw['ode16']['mse']:+.5f}) cos={ode_f['cos']:.5f}", flush=True)

    out_obj = {
        "student": stu_dir.name,
        "n_cal": len(cal_recs),
        "n_val_kv": len(val_kv_data),
        "sink_skip": args.sink_skip,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "part_a_sink_audit": sink_summary,
        "part_b_kv_ablation": ablation,
        "part_c_rq2_0byte_fusion": rq2_results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\nSAVED PK-EXP1 receipt -> {args.out} ({time.perf_counter()-t0:.1f}s)!", flush=True)


if __name__ == "__main__":
    main()
