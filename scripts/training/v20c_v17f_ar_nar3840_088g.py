"""Chantless V20c-V17fAR-NAR3840-088G (0.8780 GiB AR+NAR = V19b + 0.1486 GiB | 1.1251 GiB w/ FP16 VAE).

ONLY confirmed, empirically proven fixes targeting broken warbles & rapid off-key tonal shifts:
  1. ZERO IQ2_XXS AND ZERO IQ2_XS ANYWHERE IN THE ENTIRE 3B MODEL!
  2. 100% BYTE-EXACT V17f AR-6144 (0.5426 GiB):
     - Proven 11-gate AR: G5 4-stem 10/12 (-38.3 dB), G3B Sax 3/3 (0.522), G8 15/15 (WorstTailPQ 7.47),
       G6 ABC_OK 12/12 (0 runaways, med 1417c), G10 Free-12 11/12, rock-solid in-key harmony (zero wild
       off-key tonal shifts!).
     - Precision: AR attn L0=Q4_K, L27=IQ3_S, L1..26=IQ3_XXS | AR mlp L0..3,20..27=IQ3_XXS, L4..19=IQ2_S.
  3. Fresh NAR-3840 (0.3354 GiB, ZERO IQ2_XXS, ZERO IQ2_XS!) distilled directly from V6.8 Q8_0 NAR (3.49 dB)
     onto V17f's EXACT reloaded AR K/Vs:
     - Precision: NAR attn L0=Q4_K, {1,19..27}=IQ3_XXS, rest=IQ2_S | NAR mlp L0,1,26,27=IQ3_XXS, L2..25=IQ2_S.
     - Confirmed Theorem 1B Value Gauge (with strict zero-regression ODE16 gate).
     - Confirmed Sequential Layer-by-Layer Coupled Ridge-Heal (6144 -> 3840) + Block-256 Cholesky GPTQ.
     - Confirmed V17f On-Policy Student-Trajectory RK2 Velocity Polish (420 steps, h60 + v5_sax,
       with BEST-checkpoint selection on ODE16 open+mid+tail+hf_dt -> eliminates ODE warble drift!).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import v19_chantless_v68_sub1g as v19
import v19b_gptq_plato_sub1g as v19b

V20C_NAR_WIDTH = 3840
V20C_NAR_ATTN_HI = {1, 19, 20, 21, 22, 23, 24, 25, 26, 27}
V20C_NAR_MLP_HI = {0, 1, 26, 27}


def v20c_nar_qname(il: int, proj: str) -> str:
    if proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if il == 0:
            return "Q4_K"
        if il in V20C_NAR_ATTN_HI:
            return "IQ3_XXS"
        return "IQ2_S"
    if il in V20C_NAR_MLP_HI:
        return "IQ3_XXS"
    return "IQ2_S"


v19.nar_qname = v20c_nar_qname
v19.NAR_WIDTH = V20C_NAR_WIDTH
v19b.NAR_WIDTH = V20C_NAR_WIDTH


def polish_nar_onpolicy_best(
    gguf_path: Path,
    teacher_gguf: Path,
    qer: v19.GgmlQuant,
    nar_train: list[dict[str, Any]],
    nar_val: list[dict[str, Any]],
    steps: int = 420,
    device: str = "cuda",
):
    """Confirmed V17f on-policy student-trajectory + teacher-snapshot NAR polish (+0 B) with BEST-checkpoint tracking."""
    print(f"\n=== STAGE 2B: NAR-{V20C_NAR_WIDTH} +0 B On-Policy Scale/Norm/Pos Polish ({steps} steps, BEST-ckpt) ===", flush=True)
    nar2 = v19.NARModel(gguf_path, device=device, dtype=torch.bfloat16)
    PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    NORMS = ("input_ln", "pre_mlp_ln", "q_norm", "k_norm")
    scales = {
        (il, pn): nn.Parameter(torch.ones((nar2.layers[il][pn].shape[0], nar2.layers[il][pn].shape[1] // 256), device=device))
        for il in range(28) for pn in PROJS
    }
    norms2 = {
        (il, nnm): nn.Parameter(nar2.layers[il][nnm].detach().float().clone())
        for il in range(28) for nnm in NORMS
    }
    v2l_w = nn.Parameter(nar2.vae2llm_w.detach().float().clone())
    v2l_b = nn.Parameter(nar2.vae2llm_b.detach().float().clone())
    l2v_w = nn.Parameter(nar2.llm2vae_w.detach().float().clone())
    l2v_b = nn.Parameter(nar2.llm2vae_b.detach().float().clone())
    pt2 = nn.Parameter(nar2.pos[202:].detach().float().clone())

    opt2 = torch.optim.AdamW([
        {"params": list(scales.values()), "lr": 2.2e-3},
        {"params": list(norms2.values()) + [v2l_w, v2l_b, l2v_w, l2v_b, pt2], "lr": 1.1e-3},
    ], betas=(0.9, 0.95), eps=1e-6)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps, eta_min=1e-4)

    def vel_s(ar_kv_gpu, state_f32, raw_t):
        frames = state_f32.shape[1]; nar_len = frames + 2; ar_len = ar_kv_gpu[0][0].shape[2]
        zpad = torch.zeros((1, 1, 64), device=device, dtype=torch.bfloat16)
        padded = torch.cat([zpad, state_f32.to(torch.bfloat16), zpad], dim=1)
        tf = v19.timestep_features(v19.shifted_t_value(raw_t, 1.0), 256, device).to(torch.bfloat16)
        th = F.linear(F.silu(F.linear(tf, nar2.time0_w, nar2.time0_b)), nar2.time2_w, nar2.time2_b)[None, None, :]
        pos_full = torch.cat([nar2.pos[:202], pt2.to(torch.bfloat16)], dim=0)
        x = F.linear(padded, v2l_w.to(torch.bfloat16), v2l_b.to(torch.bfloat16)) + th + pos_full[:nar_len][None, :, :]
        for il in range(28):
            l = nar2.layers[il]; ak, av = ar_kv_gpu[il]
            def blk(x_, il=il, l=l, ak=ak, av=av):
                h = v19.rms_norm(x_, norms2[(il, "input_ln")])
                q = v19.apply_rope_neox(v19.rms_norm(F.linear(h, v19.scale_w(l["q_proj"], scales[(il, "q_proj")])).view(1, nar_len, 16, 128), norms2[(il, "q_norm")]).transpose(1, 2), offset=ar_len)
                kn = v19.apply_rope_neox(v19.rms_norm(F.linear(h, v19.scale_w(l["k_proj"], scales[(il, "k_proj")])).view(1, nar_len, 8, 128), norms2[(il, "k_norm")]).transpose(1, 2), offset=ar_len)
                vn = F.linear(h, v19.scale_w(l["v_proj"], scales[(il, "v_proj")])).view(1, nar_len, 8, 128).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, torch.cat([ak.to(q.dtype), kn], dim=2), torch.cat([av.to(q.dtype), vn], dim=2), is_causal=False, enable_gqa=True)
                x2 = x_ + F.linear(out.transpose(1, 2).contiguous().view(1, nar_len, 2048), v19.scale_w(l["o_proj"], scales[(il, "o_proj")]))
                h2 = v19.rms_norm(x2, norms2[(il, "pre_mlp_ln")])
                act = F.silu(F.linear(h2, v19.scale_w(l["gate_proj"], scales[(il, "gate_proj")]))) * F.linear(h2, v19.scale_w(l["up_proj"], scales[(il, "up_proj")]))
                return x2 + F.linear(act, v19.scale_w(l["down_proj"], scales[(il, "down_proj")]))
            x = checkpoint(blk, x, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else blk(x)
        return F.linear(v19.rms_norm(x, nar2.norm), l2v_w.to(torch.bfloat16), l2v_b.to(torch.bfloat16))[:, 1:1 + frames, :].float()

    @torch.no_grad()
    def eval_ode():
        open_m, mid_m, tail_m, tail_lp, hf_m = [], [], [], [], []
        for tr in nar_val:
            kv_gpu = [(k.to(device), v.to(device)) for k, v in tr["s_kv"]]
            rng_l = np.random.default_rng(int(tr["seed"]))
            state = torch.from_numpy(rng_l.standard_normal((1, tr["n_frames"], 64)).astype(np.float32)).to(device)
            dt = 1.0 / 16.0
            for s in range(16):
                t = 1.0 - s * dt
                v1 = vel_s(kv_gpu, state, v19.logit_clamped(t))
                v2 = vel_s(kv_gpu, state - v1 * (dt * 0.5), v19.logit_clamped(t - dt * 0.5))
                state = state - v2 * dt
            z_s, z_t = state[0].float().cpu(), tr["z0_teacher"]
            open_m.append(F.mse_loss(z_s[:200], z_t[:200]).item())
            mid_m.append(F.mse_loss(z_s[500:1000], z_t[500:1000]).item())
            tail_m.append(F.mse_loss(z_s[1000:], z_t[1000:]).item())
            hf_m.append(F.mse_loss(z_s[1:] - z_s[:-1], z_t[1:] - z_t[:-1]).item())
            zs_lp = F.avg_pool1d(z_s[1000:].T[None], 15, stride=1, padding=7)
            zt_lp = F.avg_pool1d(z_t[1000:].T[None], 15, stride=1, padding=7)
            tail_lp.append(F.mse_loss(zs_lp, zt_lp).item())
        return {
            "open_0_8": round(float(np.mean(open_m)), 5), "mid_20_40": round(float(np.mean(mid_m)), 5),
            "tail_40_60": round(float(np.mean(tail_m)), 5), "tail_lp": round(float(np.mean(tail_lp)), 5),
            "hf_dt": round(float(np.mean(hf_m)), 5),
        }

    def snapshot_params():
        return {
            "scales": {k: v.detach().cpu().numpy().copy() for k, v in scales.items()},
            "norms2": {k: v.detach().cpu().numpy().copy() for k, v in norms2.items()},
            "v2l_w": v2l_w.detach().cpu().numpy().copy(),
            "v2l_b": v2l_b.detach().cpu().numpy().copy(),
            "l2v_w": l2v_w.detach().cpu().numpy().copy(),
            "l2v_b": l2v_b.detach().cpu().numpy().copy(),
            "pt2": pt2.detach().cpu().numpy().copy(),
        }

    def score_m(m: dict[str, float]) -> float:
        return m["open_0_8"] + m["mid_20_40"] + m["tail_40_60"] + 0.30 * m["hf_dt"]

    @torch.no_grad()
    def collect_onpolicy(n_tracks: int = 14):
        snaps = []
        nar_t = v19.NARModel(teacher_gguf, device=device, dtype=torch.bfloat16)
        for idx, tr in enumerate(nar_train[:n_tracks]):
            kv_s = [(k.to(device), v.to(device)) for k, v in tr["s_kv"]]
            kv_t = [(k.to(device), v.to(device)) for k, v in tr["t_kv"]]
            rng_l = np.random.default_rng(int(tr["seed"]))
            state = torch.from_numpy(rng_l.standard_normal((1, tr["n_frames"], 64)).astype(np.float32)).to(device)
            dt = 1.0 / 16.0
            for s in range(16):
                t = 1.0 - s * dt
                rt = v19.logit_clamped(t)
                v1 = vel_s(kv_s, state, rt)
                if s in (4, 8, 12, 15):
                    vt_onp = nar_t.velocity(kv_t, state, rt)
                    snaps.append((idx, rt, state.half().cpu(), vt_onp.half().cpu()))
                v2 = vel_s(kv_s, state - v1 * (dt * 0.5), v19.logit_clamped(t - dt * 0.5))
                state = state - v2 * dt
        del nar_t; gc.collect(); torch.cuda.empty_cache()
        return snaps

    print("  Collecting Round-1 on-policy student-ODE states labeled by V6.8 Q8_0 teacher...", flush=True)
    onpolicy_snaps = collect_onpolicy(14)
    print(f"  Collected {len(onpolicy_snaps)} on-policy snapshots", flush=True)

    m0 = eval_ode()
    print(f"  [NAR GPTQ Step   0] {m0}", flush=True)
    best_sc = score_m(m0)
    best_m = dict(m0)
    best_step = 0
    best_snap = snapshot_params()

    rng = random.Random(2026203)
    t1 = time.perf_counter()
    for step in range(1, steps + 1):
        # Round-2 refresh of on-policy states halfway through (confirmed V17f multi-round on-policy!)
        if step == 211:
            print("  Collecting Round-2 refreshed on-policy student-ODE states...", flush=True)
            onpolicy_snaps = collect_onpolicy(14)

        if onpolicy_snaps and (step % 2 == 0):
            tr_idx, rt1, st_h, vt_h = onpolicy_snaps[rng.randrange(len(onpolicy_snaps))]
            tr = nar_train[tr_idx]
        else:
            tr = nar_train[rng.randrange(len(nar_train))]
            _, rt1, st_h, vt_h = tr["snaps"][rng.randrange(len(tr["snaps"]))]
        kv_gpu = [(k.to(device), v.to(device)) for k, v in tr["s_kv"]]
        st, vt = st_h.to(device=device, dtype=torch.float32), vt_h.to(device=device, dtype=torch.float32)
        opt2.zero_grad(set_to_none=True)
        vs = vel_s(kv_gpu, st, rt1)
        err = (vs - vt).pow(2).mean(dim=-1)
        w = torch.ones_like(err); w[:, :200] = 1.4
        if err.shape[1] > 1000:
            w[:, 1000:] = 1.4
        loss_v = (err * w).sum() / w.sum()
        loss_dt = F.mse_loss(vs[:, 1:] - vs[:, :-1], vt[:, 1:] - vt[:, :-1])
        loss_reg = sum((s - 1.0).pow(2).mean() for s in scales.values()) / len(scales)
        loss = loss_v + 0.30 * loss_dt + 0.012 * loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(scales.values()) + list(norms2.values()) + [v2l_w, v2l_b, l2v_w, l2v_b, pt2], 1.0)
        opt2.step(); sched2.step()
        with torch.no_grad():
            for s in scales.values():
                s.clamp_(0.4, 2.2)

        if step % 60 == 0 or step == steps:
            mc = eval_ode()
            sc = score_m(mc)
            mk = ""
            if sc < best_sc:
                best_sc = sc; best_m = dict(mc); best_step = step; best_snap = snapshot_params()
                mk = " *BEST*"
            print(f"  [NAR Polish {step:3d}/{steps}] loss={loss.item():.5f} | {mc}{mk} ({time.perf_counter()-t1:.1f}s)", flush=True)

    print(f"  Selecting BEST NAR checkpoint from step {best_step}: {best_m}", flush=True)
    sp = {}
    dp = {
        "model_weights/vae2llm.weight": best_snap["v2l_w"],
        "model_weights/vae2llm.bias": best_snap["v2l_b"],
        "model_weights/llm2vae.weight": best_snap["l2v_w"],
        "model_weights/llm2vae.bias": best_snap["l2v_b"],
        "model_weights/latent_pos_embed.pe": np.concatenate([nar2.pos[:202].float().cpu().numpy(), best_snap["pt2"]], axis=0),
    }
    for il in range(28):
        p = f"model_weights/model.layers.{il}"
        for pn in PROJS:
            grp = "nar_self_attn" if pn in PROJS[:4] else "nar_mlp"
            sp[f"{p}.{grp}.{pn}.weight"] = best_snap["scales"][(il, pn)]
        for nnm, suf in [("input_ln", "nar_input_layernorm.weight"), ("pre_mlp_ln", "nar_pre_mlp_layernorm.weight"),
                         ("q_norm", "nar_self_attn.q_norm.weight"), ("k_norm", "nar_self_attn.k_norm.weight")]:
            dp[f"{p}.{suf}"] = best_snap["norms2"][(il, nnm)]
    v19.patch_gguf_inplace(gguf_path, sp, dp, {}, qer=qer)

    del nar2, scales, norms2, opt2, onpolicy_snaps, best_snap; gc.collect(); torch.cuda.empty_cache()
    nar_chk = v19.NARModel(gguf_path, device=device, dtype=torch.bfloat16)
    open_m, mid_m, tail_m, tail_lp, hf_m = [], [], [], [], []
    with torch.no_grad():
        for tr in nar_val:
            kv_gpu = [(k.to(device), v.to(device)) for k, v in tr["s_kv"]]
            z_s, _ = nar_chk.solve_ode_rk2(kv_gpu, tr["n_frames"], tr["seed"], ode_steps=16, record_steps=())
            z_t = tr["z0_teacher"]
            open_m.append(F.mse_loss(z_s[:200], z_t[:200]).item())
            mid_m.append(F.mse_loss(z_s[500:1000], z_t[500:1000]).item())
            tail_m.append(F.mse_loss(z_s[1000:], z_t[1000:]).item())
            hf_m.append(F.mse_loss(z_s[1:] - z_s[:-1], z_t[1:] - z_t[:-1]).item())
            zs_lp = F.avg_pool1d(z_s[1000:].T[None], 15, stride=1, padding=7)
            zt_lp = F.avg_pool1d(z_t[1000:].T[None], 15, stride=1, padding=7)
            tail_lp.append(F.mse_loss(zs_lp, zt_lp).item())
    reloaded = {
        "open_0_8": round(float(np.mean(open_m)), 5), "mid_20_40": round(float(np.mean(mid_m)), 5),
        "tail_40_60": round(float(np.mean(tail_m)), 5), "tail_lp": round(float(np.mean(tail_lp)), 5),
        "hf_dt": round(float(np.mean(hf_m)), 5), "best_step": best_step,
    }
    print(f"  [NAR RELOADED FROM GGUF] {reloaded}", flush=True)
    del nar_chk; gc.collect(); torch.cuda.empty_cache()
    return m0, reloaded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "chantless_sub1g")
    ap.add_argument("--slug", default="v20c_v17far_nar3840_088g")
    ap.add_argument("--steps", type=int, default=420)
    ap.add_argument("--ggml-lib", default="/home/frosty40/llama.cpp-bolt/build/bin/libggml-base.so")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = "cuda"
    teacher_dir = args.work_dir / "models/v6_8_teacher"
    teacher_gguf = teacher_dir / "yue2-3b-q8_0.gguf"
    v17f_dir = args.work_dir / "models/v17f_ref"
    v17f_gguf = v17f_dir / "yue2-3b-q8_0.gguf"

    out_dir = args.work_dir / "out_models" / args.slug
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    c = torch.load(args.work_dir / "v19_stage0_cache.pt", map_location="cpu", weights_only=False)
    nar_train, nar_val = c["nar_train"], c["nar_val"]
    sax_nar_tracks = torch.load(args.work_dir / "v19b_sax_nar_cache.pt", map_location="cpu", weights_only=False)
    nar_train_all = nar_train + sax_nar_tracks
    print(f"Loaded NAR caches: nar_train={len(nar_train_all)} nar_val={len(nar_val)}", flush=True)

    # Extract EXACT V17f AR K/Vs (100% untouched V17f AR!) + V6.8 Teacher K/Vs (for on-policy labeling)
    print("\nExtracting V17f AR K/Vs + V6.8 Teacher K/Vs & fitting Theorem 1B Value Gauge...", flush=True)
    ar_s = v19.ARModel(v17f_gguf, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for tr in nar_train_all + nar_val:
            ids = torch.tensor(tr["nar_prefix"], device=device, dtype=torch.long)[None, :]
            _, kv_all, _ = ar_s.forward_full(ids, want_kv_all=True)
            tr["s_kv"] = [(k.cpu(), v.cpu()) for k, v in kv_all]
    del ar_s; gc.collect(); torch.cuda.empty_cache()

    ar_t = v19.ARModel(teacher_gguf, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for tr in nar_train_all[:14]:
            ids = torch.tensor(tr["nar_prefix"], device=device, dtype=torch.long)[None, :]
            _, kv_all, _ = ar_t.forward_full(ids, want_kv_all=True)
            tr["t_kv"] = [(k.cpu(), v.cpu()) for k, v in kv_all]
    del ar_t; gc.collect(); torch.cuda.empty_cache()

    gauges = v19b.fit_theorem1b_gauge(teacher_gguf, v17f_gguf, [tr["nar_prefix"] for tr in nar_train_all], device=device)

    qer = v19.GgmlQuant(args.ggml_lib)
    nar_qbufs, nar_qenums = v19b.sequential_gptq_nar(
        teacher_gguf, v17f_gguf, qer, nar_train_all, nar_val, gauges, device=device
    )

    # Assemble final GGUF:
    #   - AR + shared norm/embed/lm_head: 100% BYTE-EXACT from V17f!
    #   - NAR weights: freshly Ridge-Healed + Cholesky-GPTQ'd NAR-3840 (ZERO IQ2_XXS, ZERO IQ2_XS!)
    #   - NAR dense norms/proj/pos: initialized from V6.8 teacher (matching the Ridge-Healed NAR-3840!), then polished!
    r_v17 = gguf.GGUFReader(str(v17f_gguf))
    r_tea = gguf.GGUFReader(str(teacher_gguf))
    tmap_tea = {t.name: t for t in r_tea.tensors}
    dst_gguf = out_dir / "yue2-3b-q8_0.gguf"
    w2 = gguf.GGUFWriter(str(dst_gguf), arch="yue2")
    for kv in r_v17.fields.values():
        if kv.name in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"):
            continue
        try:
            val = kv.contents()
            if isinstance(val, str):
                w2.add_string(kv.name, val)
            elif isinstance(val, int):
                w2.add_uint32(kv.name, val)
            elif isinstance(val, float):
                w2.add_float32(kv.name, val)
        except Exception:
            pass

    for t in r_v17.tensors:
        if t.name in nar_qbufs:
            w2.add_tensor(t.name, nar_qbufs[t.name], raw_dtype=nar_qenums[t.name])
        elif ("nar_" in t.name or "vae2llm" in t.name or "llm2vae" in t.name or "time_embed" in t.name or "latent_pos" in t.name):
            # Take matching NAR norms / vae2llm / llm2vae / time_embed / latent_pos from V6.8 Q8_0 teacher!
            tt = tmap_tea[t.name]
            w2.add_tensor(t.name, tt.data, raw_dtype=tt.tensor_type)
        else:
            # 100% BYTE-EXACT V17f AR + embed + lm_head + model.norm!
            w2.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w2.write_header_to_file(); w2.write_kv_data_to_file(); w2.write_tensors_to_file(); w2.close()

    # Copy V17f sidecars & FP16 VAE, updating ONLY nar_intermediate_size = 3840!
    shutil.copytree(v17f_dir / "sidecars", out_dir / "sidecars")
    cfg_p = out_dir / "sidecars/yue2-model-config.json"
    cfg = json.loads(cfg_p.read_text())
    cfg["nar_intermediate_size"] = V20C_NAR_WIDTH
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n")
    shutil.copyfile(v17f_dir / "yue2-vae-f16.gguf", out_dir / "yue2-vae-f16.gguf")

    sz = dst_gguf.stat().st_size
    vae_sz = (out_dir / "yue2-vae-f16.gguf").stat().st_size
    sc_sz = sum(f.stat().st_size for f in (out_dir / "sidecars").rglob("*") if f.is_file())
    tot_sz = sz + vae_sz + sc_sz
    print(f"\n  PACKED GGUF : {sz:,} B ({sz/1024**2:.2f} MiB = {sz/1024**3:.4f} GiB | +{(sz-783179776)/1024**3:.4f} GiB vs V19b)", flush=True)
    print(f"  VAE + SIDEC : {vae_sz+sc_sz:,} B ({(vae_sz+sc_sz)/1024**2:.2f} MiB)", flush=True)
    print(f"  TOTAL ALL-IN: {tot_sz:,} B ({tot_sz/1024**2:.2f} MiB = {tot_sz/1024**3:.4f} GiB / {tot_sz/1e9:.4f} GB)", flush=True)
    assert sz <= 945_000_000, f"Exceeded +0.15 GiB budget! {sz} bytes"

    # Stage 2B: Multi-Round On-Policy Student-Trajectory NAR-3840 Polish with BEST-checkpoint selection!
    nar_m0, nar_reloaded = polish_nar_onpolicy_best(
        dst_gguf, teacher_gguf, qer, nar_train_all, nar_val, steps=args.steps, device=device
    )

    # Verify ZERO IQ2_XXS and ZERO IQ2_XS anywhere in final GGUF!
    r_chk = gguf.GGUFReader(str(dst_gguf))
    bad_types = [t.name for t in r_chk.tensors if t.tensor_type.name in ("IQ2_XXS", "IQ2_XS")]
    assert not bad_types, f"Found banned ultra-low-bit tensors: {bad_types[:5]}"

    receipt = {
        "slug": args.slug,
        "ar_source": "v17f_astra_supreme_0981g_final (100% byte-exact)",
        "nar_teacher": "v6_8_body_modulate_brush (Q8_0 6144-wide NAR)",
        "method": "100% Byte-Exact V17f AR (0.5426 GiB, ZERO IQ2_XXS/IQ2_XS) + Theorem 1B Gauge + Sequential Coupled Ridge-Heal NAR-3840 + Cholesky GPTQ (ZERO IQ2_XXS/IQ2_XS) + 2-Round On-Policy RK2 Polish",
        "ar_intermediate_size": 6144,
        "nar_intermediate_size": V20C_NAR_WIDTH,
        "size_bytes": dst_gguf.stat().st_size,
        "size_gib": round(dst_gguf.stat().st_size / 1024**3, 5),
        "delta_vs_v19b_gib": round((dst_gguf.stat().st_size - 783179776) / 1024**3, 5),
        "vae_bytes": vae_sz,
        "sidecars_bytes": sc_sz,
        "total_all_in_bytes": dst_gguf.stat().st_size + vae_sz + sc_sz,
        "total_all_in_gib": round((dst_gguf.stat().st_size + vae_sz + sc_sz) / 1024**3, 5),
        "sha256": v19.sha256_file(dst_gguf),
        "nar_gptq_init": nar_m0,
        "nar_reloaded": nar_reloaded,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("\n=== V20c-V17fAR-NAR3840-088G COMPLETE ===", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
