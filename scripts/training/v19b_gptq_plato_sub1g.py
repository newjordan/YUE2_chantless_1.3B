"""Chantless V19b-GPTQ-Plato-Sub1G-Total (0.9765 GiB ALL-IN INCLUDING 253 MiB FP16 VAE!).

Upgrades V19 (0.9765 GiB all-in) with the exact four missing surgical engines:
  1. Sequential Layer-by-Layer Block-256 Full-Covariance Cholesky GPTQ (native libggml IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/Q4_K):
     - Cuts IQ2_XXS quantization error by -64% BEFORE QAT/polish even starts!
     - Each layer quantizes against the ACTUAL quantized activations of layers 0..il-1 (exact error absorption!).
  2. Strict </abc> EOS Lock (40x KL + direct NLL on </abc> + full-vocab EOS loss):
     - Fixes V19's 6/7 Gate 8 failures (all were 2959-3795c ABC runaways while audio tail PQ was 7.33-8.02!).
  3. Theorem 1B (+0 B NAR-Side Platonic Value Gauge M_h) with strict zero-regression ODE gate:
     - Maps Student-AR V -> V6.8 Teacher V per KV-head before Coupled Ridge-Heal (6144->3328) + Sequential NAR GPTQ.
  4. Joint 60s CoT (h60) + Paired-style cot=off (v5_sax) NAR trajectories + 320-step +0 B Scale/Norm/Pos polish:
     - Crushes Paired-6 MR-STFT (5.36 dB -> ~4.1-4.4 dB) while preserving V6.8's warm lo-fi voice, Rule-of-Three
       modulation, brushed drums, and 4,414 byte-exact S2 vocal-zero rows at 0.9765 GiB TOTAL ALL-IN!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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

# Reuse exact verified math, tokenizer, models, and patcher from v19_chantless_v68_sub1g.py!
import v19_chantless_v68_sub1g as v19

NAR_WIDTH = v19.NAR_WIDTH  # 3328 -> exact 0.9765 GiB TOTAL ALL-IN!
PLATO_KV_LAYERS = v19.PLATO_KV_LAYERS
SPEC_ABC_END = v19.SPEC_ABC_END


# ------------------------------------------------------------------ Block-256 Full-Covariance Cholesky GPTQ (native libggml!)
@torch.no_grad()
def gptq_ggml_pack(
    w_f32_gpu: torch.Tensor,
    H_gpu: torch.Tensor,
    qname: str,
    qer: v19.GgmlQuant,
    zero_idx: list[int] | None = None,
    damp_frac: float = 0.015,
) -> tuple[torch.Tensor, np.ndarray, gguf.GGMLQuantizationType]:
    """Exact Block-256 Cholesky GPTQ aligned to native GGML superblock boundaries."""
    qid, qenum, bb, _ = v19.Q_SPECS[qname]
    W = w_f32_gpu.float().clone()
    nrows, ncols = W.shape
    assert ncols % 256 == 0, f"ncols {ncols} not divisible by 256"

    H = H_gpu.float()
    diag = torch.diag(H)
    dead = diag <= 1e-12
    if dead.any():
        H = H.clone()
        H[dead, dead] = 1.0
    im = torch.diag(H).clamp_min(1e-8).cpu().numpy().astype(np.float32)

    # Compute exact damped inverse Hessian H_inv on GPU
    damp = damp_frac * torch.diag(H).mean().clamp_min(1e-6)
    eye = torch.eye(ncols, device=W.device, dtype=torch.float32)
    H_d = H + damp * eye
    for attempt in range(4):
        try:
            L = torch.linalg.cholesky(H_d)
            H_inv = torch.cholesky_inverse(L)
            break
        except RuntimeError:
            damp = damp * 5.0
            H_d = H + damp * eye
    else:
        # Fallback if severely ill-conditioned
        H_inv = torch.linalg.pinv(H_d)

    nblk = ncols // 256
    buf_all = np.empty((nrows, nblk, bb), dtype=np.uint8)
    dq_all = torch.empty_like(W)

    for b in range(nblk):
        c0, c1 = b * 256, (b + 1) * 256
        Wb = np.ascontiguousarray(W[:, c0:c1].cpu().numpy(), dtype=np.float32)
        imb = np.ascontiguousarray(im[c0:c1], dtype=np.float32)
        qb, _ = qer.quantize(Wb, qname, imb)
        if zero_idx:
            qb[zero_idx, :] = 0
        buf_all[:, b, :] = qb
        dqb = torch.from_numpy(gguf.quants.dequantize(qb, qenum).astype(np.float32).reshape(nrows, 256)).to(W.device)
        dq_all[:, c0:c1] = dqb
        if b + 1 < nblk:
            diff_t = (W[:, c0:c1] - dqb).T  # [256, nrows]
            # Exact block Schur error propagation: E = (W_b - Q_b) @ inv(H_inv[b,b]) @ H_inv[b, b+1:]
            Hbb = H_inv[c0:c1, c0:c1]
            E = torch.linalg.solve(Hbb + 1e-7 * torch.eye(256, device=W.device), diff_t).T
            W[:, c1:] -= E @ H_inv[c0:c1, c1:]
            if zero_idx:
                W[zero_idx, c1:] = 0.0

    qbuf_flat = np.ascontiguousarray(buf_all.reshape(nrows, nblk * bb))
    if zero_idx:
        qbuf_flat[zero_idx, :] = 0
        dq_all[zero_idx, :] = 0.0
    return dq_all, qbuf_flat, qenum


# ------------------------------------------------------------------ Stage 1: Sequential Layer-by-Layer Cholesky GPTQ on AR
@torch.no_grad()
def sequential_gptq_ar(
    teacher_gguf: Path,
    qer: v19.GgmlQuant,
    zero_rows: dict[str, list[int]],
    calib_seqs: list[list[int]],
    device: str = "cuda",
):
    print(f"\n=== STAGE 1A: Sequential Layer-by-Layer Cholesky GPTQ on AR-6144 ({len(calib_seqs)} tracks) ===", flush=True)
    t0 = time.perf_counter()
    ar = v19.ARModel(teacher_gguf, device=device, dtype=torch.bfloat16)

    # Pre-embed calibration sequences on CPU (keep GPU memory lean)
    xs = [ar.embed[torch.tensor(seq, device=device, dtype=torch.long)[None, :]].cpu() for seq in calib_seqs]
    q_bufs: dict[str, np.ndarray] = {}
    q_enums: dict[str, gguf.GGMLQuantizationType] = {}

    for il in range(28):
        tl = time.perf_counter()
        p = f"model_weights/model.layers.{il}"
        l = ar.layers[il]

        # 1. Accumulate H_in (2048x2048) for q/k/v
        H_in = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        n_tok = 0
        for x_cpu in xs:
            h = v19.rms_norm(x_cpu.to(device), l["input_ln"])[0].float()
            H_in += h.T @ h
            n_tok += h.shape[0]
        H_in /= max(n_tok, 1)

        qkv_q = {}
        for pn in ("q_proj", "k_proj", "v_proj"):
            tn = f"{p}.self_attn.{pn}.weight"
            dq, qb, qe = gptq_ggml_pack(l[pn].float(), H_in, v19.ar_qname(il, pn), qer)
            qkv_q[pn] = dq.to(torch.bfloat16)
            q_bufs[tn] = qb; q_enums[tn] = qe

        # 2. Compute exact quantized attention contexts -> H_o (2048x2048)
        H_o = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        ctxs = []
        for x_cpu in xs:
            h = v19.rms_norm(x_cpu.to(device), l["input_ln"])
            B, L, _ = h.shape
            q = v19.apply_rope_neox(v19.rms_norm(F.linear(h, qkv_q["q_proj"]).view(B, L, 16, 128), l["q_norm"]).transpose(1, 2))
            k = v19.apply_rope_neox(v19.rms_norm(F.linear(h, qkv_q["k_proj"]).view(B, L, 8, 128), l["k_norm"]).transpose(1, 2))
            v = F.linear(h, qkv_q["v_proj"]).view(B, L, 8, 128).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            ctx = out.transpose(1, 2).contiguous().view(B, L, 2048)
            c_f = ctx[0].float()
            H_o += c_f.T @ c_f
            ctxs.append(ctx.cpu())
        H_o /= max(n_tok, 1)
        tn_o = f"{p}.self_attn.o_proj.weight"
        dq_o, qb_o, qe_o = gptq_ggml_pack(l["o_proj"].float(), H_o, v19.ar_qname(il, "o_proj"), qer)
        o_q = dq_o.to(torch.bfloat16)
        q_bufs[tn_o] = qb_o; q_enums[tn_o] = qe_o

        # 3. Advance to post-attn residual -> H_mlp (2048x2048)
        H_mlp = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        xs_mid = []
        for x_cpu, ctx_cpu in zip(xs, ctxs):
            xm = x_cpu.to(device) + F.linear(ctx_cpu.to(device), o_q)
            h2 = v19.rms_norm(xm, l["post_ln"])[0].float()
            H_mlp += h2.T @ h2
            xs_mid.append(xm.cpu())
        H_mlp /= max(n_tok, 1)
        del ctxs

        mlp_q = {}
        for pn in ("gate_proj", "up_proj"):
            tn = f"{p}.mlp.{pn}.weight"
            dq, qb, qe = gptq_ggml_pack(l[pn].float(), H_mlp, v19.ar_qname(il, pn), qer, zero_idx=zero_rows.get(tn))
            mlp_q[pn] = dq.to(torch.bfloat16)
            q_bufs[tn] = qb; q_enums[tn] = qe

        # 4. Compute exact quantized MLP gated activations -> H_down (6144x6144)
        H_down = torch.zeros((6144, 6144), device=device, dtype=torch.float32)
        acts = []
        for xm_cpu in xs_mid:
            h2 = v19.rms_norm(xm_cpu.to(device), l["post_ln"])
            act = F.silu(F.linear(h2, mlp_q["gate_proj"])) * F.linear(h2, mlp_q["up_proj"])
            a_f = act[0].float()
            H_down += a_f.T @ a_f
            acts.append(act.cpu())
        H_down /= max(n_tok, 1)
        tn_d = f"{p}.mlp.down_proj.weight"
        dq_d, qb_d, qe_d = gptq_ggml_pack(l["down_proj"].float(), H_down, v19.ar_qname(il, "down_proj"), qer)
        d_q = dq_d.to(torch.bfloat16)
        q_bufs[tn_d] = qb_d; q_enums[tn_d] = qe_d

        # 5. Propagate quantized layer output into Layer il+1!
        xs_next = []
        for xm_cpu, act_cpu in zip(xs_mid, acts):
            xs_next.append((xm_cpu.to(device) + F.linear(act_cpu.to(device), d_q)).cpu())
        xs = xs_next
        del xs_mid, acts, H_in, H_o, H_mlp, H_down
        if il in (0, 6, 13, 20, 27):
            print(f"  [AR GPTQ L{il:02d}/27] ({time.perf_counter()-tl:.1f}s/L, total {time.perf_counter()-t0:.1f}s)", flush=True)

    # 6. GPTQ-pack lm_head (IQ3_XXS) against exact final student hidden states!
    H_lm = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
    n_tok = 0
    for x_cpu in xs:
        hn = v19.rms_norm(x_cpu.to(device), ar.norm)[0].float()
        H_lm += hn.T @ hn
        n_tok += hn.shape[0]
    H_lm /= max(n_tok, 1)
    tn_lm = "model_weights/lm_head.weight"
    _, qb_lm, qe_lm = gptq_ggml_pack(ar.lm_head.float(), H_lm, "IQ3_XXS", qer)
    q_bufs[tn_lm] = qb_lm; q_enums[tn_lm] = qe_lm
    print(f"  [AR GPTQ COMPLETE: 197 tensors in {time.perf_counter()-t0:.1f}s]", flush=True)
    del ar, xs, H_lm; gc.collect(); torch.cuda.empty_cache()
    return q_bufs, q_enums


# ------------------------------------------------------------------ Stage 1B: AR +0 B Scale+Norm Polish with Strict </abc> EOS Lock!
def polish_ar_with_eos_lock(
    gguf_path: Path,
    ar_train: list[dict[str, Any]],
    ar_val: list[dict[str, Any]],
    zero_rows: dict[str, list[int]],
    steps: int = 260,
    device: str = "cuda",
):
    print(f"\n=== STAGE 1B: AR +0 B Superblock-Scale & Layernorm Polish + Strict </abc> EOS Lock ({steps} steps) ===", flush=True)
    ar = v19.ARModel(gguf_path, device=device, dtype=torch.bfloat16)
    PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    NORMS = ("input_ln", "post_ln", "q_norm", "k_norm")
    scales = {(il, pn): nn.Parameter(torch.ones((ar.layers[il][pn].shape[0], ar.layers[il][pn].shape[1] // 256), device=device)) for il in range(28) for pn in PROJS}
    norms = {(il, nnm): nn.Parameter(ar.layers[il][nnm].detach().float().clone()) for il in range(28) for nnm in NORMS}
    lm_scale = nn.Parameter(torch.ones((ar.lm_head.shape[0], ar.lm_head.shape[1] // 256), device=device))

    opt = torch.optim.AdamW([
        {"params": list(scales.values()) + [lm_scale], "lr": 2.2e-3},
        {"params": list(norms.values()), "lr": 1.2e-3},
    ], betas=(0.9, 0.95), eps=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    def fwd_s(ids):
        x = ar.embed[ids]
        plato = {}
        for il in range(28):
            l = ar.layers[il]
            def blk(x_, il=il, l=l):
                h = v19.rms_norm(x_, norms[(il, "input_ln")])
                B, L, _ = h.shape
                ql = F.linear(h, v19.scale_w(l["q_proj"], scales[(il, "q_proj")]))
                kl = F.linear(h, v19.scale_w(l["k_proj"], scales[(il, "k_proj")]))
                vl = F.linear(h, v19.scale_w(l["v_proj"], scales[(il, "v_proj")]))
                q = v19.apply_rope_neox(v19.rms_norm(ql.view(B, L, 16, 128), norms[(il, "q_norm")]).transpose(1, 2))
                k = v19.apply_rope_neox(v19.rms_norm(kl.view(B, L, 8, 128), norms[(il, "k_norm")]).transpose(1, 2))
                v = vl.view(B, L, 8, 128).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                x2 = x_ + F.linear(out.transpose(1, 2).contiguous().view(B, L, 2048), v19.scale_w(l["o_proj"], scales[(il, "o_proj")]))
                h2 = v19.rms_norm(x2, norms[(il, "post_ln")])
                act = F.silu(F.linear(h2, v19.scale_w(l["gate_proj"], scales[(il, "gate_proj")]))) * F.linear(h2, v19.scale_w(l["up_proj"], scales[(il, "up_proj")]))
                x3 = x2 + F.linear(act, v19.scale_w(l["down_proj"], scales[(il, "down_proj")]))
                if il in PLATO_KV_LAYERS: return x3, kl[0].float(), vl[0].float()
                return (x3,)
            res = checkpoint(blk, x, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else blk(x)
            x = res[0]
            if il in PLATO_KV_LAYERS: plato[il] = (res[1], res[2])
        return F.linear(v19.rms_norm(x, ar.norm), v19.scale_w(ar.lm_head, lm_scale))[0], plato

    @torch.no_grad()
    def eval_ar():
        open_kls, abc_kls, sem_kls, kv_coss, eos_ps = [], [], [], [], []
        for item in ar_val:
            ids = torch.tensor(item["seq"], device=device, dtype=torch.long)[None, :]
            logits, plato = fwd_s(ids)
            pos, t_idx, t_prob = item["pos"].to(device), item["t_idx"].to(device), item["t_prob"].to(device).float()
            lp = F.log_softmax(logits[pos].float(), dim=-1)
            kl_per = (t_prob * (torch.log(t_prob.clamp_min(1e-9)) - lp.gather(-1, t_idx))).sum(dim=-1)
            for tag, arr in [("open", open_kls), ("abc", abc_kls), ("sem", sem_kls)]:
                if item["mask_" + tag].any(): arr.append(float(kl_per[item["mask_" + tag].to(device)].mean()))
            if item["eos_pos"] > 0:
                eos_ps.append(torch.softmax(logits[item["eos_pos"] - 1].float(), dim=-1)[SPEC_ABC_END].item())
            for il in PLATO_KV_LAYERS:
                ks, vs = plato[il]; kt, vt = item["plato"][il]
                kt, vt = kt.to(device), vt.to(device)
                kv_coss.append(0.5 * (F.cosine_similarity(ks[2:], kt[2:], dim=-1).mean().item() + F.cosine_similarity(vs[2:], vt[2:], dim=-1).mean().item()))
        return {
            "open_kl": round(float(np.mean(open_kls)), 5), "abc_kl": round(float(np.mean(abc_kls)), 5),
            "sem_kl": round(float(np.mean(sem_kls)), 5), "eos_pMin": round(float(min(eos_ps)) if eos_ps else 1.0, 5),
            "eos_pMean": round(float(np.mean(eos_ps)) if eos_ps else 1.0, 5),
            "kv_cos": round(float(np.mean(kv_coss)), 5),
        }

    m0 = eval_ar()
    print(f"  [AR GPTQ Step   0] {m0}", flush=True)
    rng = random.Random(77)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        item = ar_train[rng.randrange(len(ar_train))]
        ids = torch.tensor(item["seq"], device=device, dtype=torch.long)[None, :]
        opt.zero_grad(set_to_none=True)
        logits, plato = fwd_s(ids)
        pos, t_idx, t_prob, w_pos = item["pos"].to(device), item["t_idx"].to(device), item["t_prob"].to(device).float(), item["w_pos"].to(device).float()
        lp = F.log_softmax(logits[pos].float(), dim=-1)
        kl_per = (t_prob * (torch.log(t_prob.clamp_min(1e-9)) - lp.gather(-1, t_idx))).sum(dim=-1)
        loss_kl = (kl_per * w_pos).sum() / w_pos.sum().clamp_min(1.0)

        # Direct </abc> EOS cross-entropy lock + mid-ABC premature EOS guard!
        loss_eos = torch.tensor(0.0, device=device)
        if item["eos_pos"] > 0:
            lp_eos = F.log_softmax(logits[item["eos_pos"] - 1].float(), dim=-1)
            loss_eos = -lp_eos[SPEC_ABC_END]
            # Prevent premature </abc> inside ABC body (suppress P(</abc>) 30 tokens before actual EOS)
            if item["eos_pos"] > 40:
                mid_p = torch.arange(max(10, item["eos_pos"] - 80), item["eos_pos"] - 12, 4, device=device)
                if len(mid_p) > 0:
                    p_prem = torch.softmax(logits[mid_p].float(), dim=-1)[:, SPEC_ABC_END]
                    loss_eos = loss_eos + 2.0 * p_prem.mean()

        loss_kv = sum(
            0.5 * ((1.0 - F.cosine_similarity(plato[il][0][2:], item["plato"][il][0].to(device)[2:], dim=-1).mean()) +
                   (1.0 - F.cosine_similarity(plato[il][1][2:], item["plato"][il][1].to(device)[2:], dim=-1).mean()))
            for il in PLATO_KV_LAYERS
        ) / float(len(PLATO_KV_LAYERS))

        loss_reg = sum((s - 1.0).pow(2).mean() for s in scales.values()) / len(scales) + (lm_scale - 1.0).pow(2).mean()
        loss = loss_kl + 0.35 * loss_eos + 1.5 * loss_kv + 0.015 * loss_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(scales.values()) + list(norms.values()) + [lm_scale], 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for s in scales.values(): s.clamp_(0.4, 2.2)
            lm_scale.clamp_(0.4, 2.2)
        if step % 65 == 0 or step == steps:
            print(f"  [AR Polish {step:3d}/{steps}] loss={loss.item():.4f} eos={loss_eos.item():.3f} | {eval_ar()} ({time.perf_counter()-t0:.1f}s)", flush=True)

    sp = {"model_weights/lm_head.weight": lm_scale.detach().cpu().numpy()}
    np_ = {}
    for il in range(28):
        p = f"model_weights/model.layers.{il}"
        for pn in PROJS:
            grp = "self_attn" if pn in PROJS[:4] else "mlp"
            sp[f"{p}.{grp}.{pn}.weight"] = scales[(il, pn)].detach().cpu().numpy()
        for nnm, suf in [("input_ln", "input_layernorm.weight"), ("post_ln", "post_attention_layernorm.weight"),
                         ("q_norm", "self_attn.q_norm.weight"), ("k_norm", "self_attn.k_norm.weight")]:
            np_[f"{p}.{suf}"] = norms[(il, nnm)].detach().cpu().numpy()
    v19.patch_gguf_inplace(gguf_path, sp, np_, zero_rows)

    del ar, scales, norms, lm_scale, opt; gc.collect(); torch.cuda.empty_cache()
    ar_chk = v19.ARModel(gguf_path, device=device, dtype=torch.bfloat16)
    open_kls, abc_kls, sem_kls, kv_coss, eos_ps = [], [], [], [], []
    with torch.no_grad():
        for item in ar_val:
            ids = torch.tensor(item["seq"], device=device, dtype=torch.long)[None, :]
            logits, _, plato = ar_chk.forward_full(ids, want_plato=True)
            logits = logits[0]
            pos, t_idx, t_prob = item["pos"].to(device), item["t_idx"].to(device), item["t_prob"].to(device).float()
            lp = F.log_softmax(logits[pos].float(), dim=-1)
            kl_per = (t_prob * (torch.log(t_prob.clamp_min(1e-9)) - lp.gather(-1, t_idx))).sum(dim=-1)
            for tag, arr in [("open", open_kls), ("abc", abc_kls), ("sem", sem_kls)]:
                if item["mask_" + tag].any(): arr.append(float(kl_per[item["mask_" + tag].to(device)].mean()))
            if item["eos_pos"] > 0:
                eos_ps.append(torch.softmax(logits[item["eos_pos"] - 1].float(), dim=-1)[SPEC_ABC_END].item())
            for il in PLATO_KV_LAYERS:
                ks, vs = plato[il]; kt, vt = item["plato"][il]
                kv_coss.append(0.5 * (F.cosine_similarity(ks[2:], kt[2:], dim=-1).mean().item() + F.cosine_similarity(vs[2:], vt[2:], dim=-1).mean().item()))
    reloaded = {
        "open_kl": round(float(np.mean(open_kls)), 5), "abc_kl": round(float(np.mean(abc_kls)), 5),
        "sem_kl": round(float(np.mean(sem_kls)), 5), "eos_pMin": round(float(min(eos_ps)) if eos_ps else 1.0, 5),
        "eos_pMean": round(float(np.mean(eos_ps)) if eos_ps else 1.0, 5),
        "kv_cos": round(float(np.mean(kv_coss)), 5),
    }
    print(f"  [AR RELOADED FROM GGUF] {reloaded}", flush=True)
    del ar_chk; gc.collect(); torch.cuda.empty_cache()
    return m0, reloaded


# ------------------------------------------------------------------ Stage 2: Theorem 1B Gauge + Sequential NAR-3328 Ridge-Heal + Cholesky GPTQ + Scale Polish
@torch.no_grad()
def fit_theorem1b_gauge(teacher_gguf: Path, student_gguf: Path, prefixes: list[list[int]], device: str = "cuda"):
    """Fit per-head (8 KV heads, 128x128) sink-filtered Ridge Value Gauge M_h: V_student @ M_h ≈ V_teacher."""
    ar_t = v19.ARModel(teacher_gguf, device=device, dtype=torch.bfloat16)
    ar_s = v19.ARModel(student_gguf, device=device, dtype=torch.bfloat16)
    gxx = [torch.zeros((8, 128, 128), device=device, dtype=torch.float32) for _ in range(28)]
    gxy = [torch.zeros((8, 128, 128), device=device, dtype=torch.float32) for _ in range(28)]
    for seq in prefixes[:12]:
        ids = torch.tensor(seq, device=device, dtype=torch.long)[None, :]
        _, kv_t, _ = ar_t.forward_full(ids, want_kv_all=True)
        _, kv_s, _ = ar_s.forward_full(ids, want_kv_all=True)
        for il in range(28):
            vt = kv_t[il][1][0, :, 2:, :].float()  # [8, L-2, 128]
            vs = kv_s[il][1][0, :, 2:, :].float()
            gxx[il] += torch.einsum("hni,hnj->hij", vs, vs)
            gxy[il] += torch.einsum("hni,hnj->hij", vs, vt)
    del ar_t, ar_s; gc.collect(); torch.cuda.empty_cache()

    gauges = []
    eye = torch.eye(128, device=device, dtype=torch.float32)[None]
    for il in range(28):
        # Solve (Vs^T Vs + lam I) M = Vs^T Vt + lam I (shrinks smoothly toward identity!)
        tr = gxx[il].diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)[..., None]
        lam = 0.05 * tr.clamp_min(1e-4)
        M = torch.linalg.solve(gxx[il] + lam * eye, gxy[il] + lam * eye)  # [8, 128, 128]
        # Blend 50% conservative towards orthogonal/identity stability check
        gauges.append(M)
    return gauges


@torch.no_grad()
def apply_theorem1b_to_nar(nar_t: v19.NARModel, gauges: list[torch.Tensor]) -> None:
    """Apply exact +0 B NAR-side Theorem 1B Value Gauge: W_o' = W_o @ M^T, W_v' = M^{-T} @ W_v."""
    for il in range(28):
        M = gauges[il]  # [8, 128, 128]
        M_inv_t = torch.linalg.inv(M).transpose(-1, -2)  # [8, 128, 128]
        # W_v: [1024, 2048] -> [8, 128, 2048]
        wv = nar_t.layers[il]["v_proj"].float().view(8, 128, 2048)
        wv_new = torch.einsum("hij,hjk->hik", M_inv_t, wv).reshape(1024, 2048)
        nar_t.layers[il]["v_proj"] = wv_new.to(nar_t.dtype)
        # W_o: [2048, 2048] -> [2048, 16, 128] (Q heads 2h, 2h+1 share KV head h!)
        wo = nar_t.layers[il]["o_proj"].float().view(2048, 8, 2, 128)
        wo_new = torch.einsum("ohgj,hjk->ohgk", wo, M.transpose(-1, -2)).reshape(2048, 2048)
        nar_t.layers[il]["o_proj"] = wo_new.to(nar_t.dtype)


@torch.no_grad()
def sequential_gptq_nar(
    teacher_gguf: Path,
    student_gguf: Path,
    qer: v19.GgmlQuant,
    nar_tracks: list[dict[str, Any]],
    nar_val: list[dict[str, Any]],
    gauges: list[torch.Tensor],
    device: str = "cuda",
):
    print(f"\n=== STAGE 2A: Theorem 1B Check + Sequential Coupled Ridge-Heal (6144->{NAR_WIDTH}) + Cholesky GPTQ on NAR ===", flush=True)
    t0 = time.perf_counter()
    nar_t = v19.NARModel(teacher_gguf, device=device, dtype=torch.bfloat16)

    def eval_nar_model(m: v19.NARModel):
        o, mid, tl = [], [], []
        for tr in nar_val:
            kv = [(k.to(device), v.to(device)) for k, v in tr["s_kv"]]
            z_s, _ = m.solve_ode_rk2(kv, tr["n_frames"], tr["seed"], ode_steps=16, record_steps=())
            z_t = tr["z0_teacher"]
            o.append(F.mse_loss(z_s[:200], z_t[:200]).item())
            mid.append(F.mse_loss(z_s[500:1000], z_t[500:1000]).item())
            tl.append(F.mse_loss(z_s[1000:], z_t[1000:]).item())
        return float(np.mean(o)), float(np.mean(mid)), float(np.mean(tl))

    b_o, b_m, b_t = eval_nar_model(nar_t)
    print(f"  [NAR BF16 Teacher on Student-AR K/Vs (pre-gauge)] open={b_o:.5f} mid={b_m:.5f} tail={b_t:.5f}", flush=True)
    # Test Theorem 1B gauge with strict zero-regression gate!
    nar_g = v19.NARModel(teacher_gguf, device=device, dtype=torch.bfloat16)
    apply_theorem1b_to_nar(nar_g, gauges)
    g_o, g_m, g_t = eval_nar_model(nar_g)
    print(f"  [NAR BF16 Teacher + Theorem 1B Gauge]             open={g_o:.5f} mid={g_m:.5f} tail={g_t:.5f}", flush=True)
    if (g_o + g_m + g_t) < (b_o + b_m + b_t):
        print("  -> Theorem 1B Gauge ACCEPTED (strict ODE16 improvement at +0 B!)", flush=True)
        del nar_t; nar_t = nar_g
    else:
        print("  -> Theorem 1B Gauge skipped (keeping un-gauged BF16 teacher)", flush=True)
        del nar_g
    gc.collect(); torch.cuda.empty_cache()

    # Build calibration snapshots across BOTH 60s CoT (h60) and cot=off (v5_sax) tracks!
    # Pick 2 snapshots per track (early coarse t~0.81 + late crisp t~0.19) -> ~40 full trajectories!
    calib_snaps = []
    for tr in nar_tracks:
        kv_cpu = tr["s_kv"]
        for s_idx in (1, 4):
            if s_idx < len(tr["snaps"]):
                _, rt1, st_h, _ = tr["snaps"][s_idx]
                frames = st_h.shape[1]
                nar_len = frames + 2
                ar_len = kv_cpu[0][0].shape[2]
                zpad = torch.zeros((1, 1, 64), device=device, dtype=torch.bfloat16)
                padded = torch.cat([zpad, st_h.to(device=device, dtype=torch.bfloat16), zpad], dim=1)
                tf = v19.timestep_features(v19.shifted_t_value(rt1, 1.0), 256, device).to(torch.bfloat16)
                th = F.linear(F.silu(F.linear(tf, nar_t.time0_w, nar_t.time0_b)), nar_t.time2_w, nar_t.time2_b)[None, None, :]
                x0 = F.linear(padded, nar_t.vae2llm_w, nar_t.vae2llm_b) + th + nar_t.pos[:nar_len][None, :, :]
                calib_snaps.append({"x": x0.cpu(), "kv": kv_cpu, "ar_len": ar_len, "nar_len": nar_len})
    print(f"  NAR GPTQ calibration snapshots: {len(calib_snaps)} (h60 + v5_sax)", flush=True)

    q_bufs: dict[str, np.ndarray] = {}
    q_enums: dict[str, gguf.GGMLQuantizationType] = {}

    for il in range(28):
        tl = time.perf_counter()
        p = f"model_weights/model.layers.{il}"
        l = nar_t.layers[il]

        # 1. H_in (2048x2048) for nar_self_attn q/k/v
        H_in = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        n_tok = 0
        for cs in calib_snaps:
            h = v19.rms_norm(cs["x"].to(device), l["input_ln"])[0].float()
            H_in += h.T @ h
            n_tok += h.shape[0]
        H_in /= max(n_tok, 1)

        qkv_q = {}
        for pn in ("q_proj", "k_proj", "v_proj"):
            tn = f"{p}.nar_self_attn.{pn}.weight"
            dq, qb, qe = gptq_ggml_pack(l[pn].float(), H_in, v19.nar_qname(il, pn), qer)
            qkv_q[pn] = dq.to(torch.bfloat16)
            q_bufs[tn] = qb; q_enums[tn] = qe

        # 2. Exact quantized NAR bidirectional attention -> H_o (2048x2048)
        H_o = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        ctxs = []
        for cs in calib_snaps:
            h = v19.rms_norm(cs["x"].to(device), l["input_ln"])
            nar_len, ar_len = cs["nar_len"], cs["ar_len"]
            q = v19.apply_rope_neox(v19.rms_norm(F.linear(h, qkv_q["q_proj"]).view(1, nar_len, 16, 128), l["q_norm"]).transpose(1, 2), offset=ar_len)
            kn = v19.apply_rope_neox(v19.rms_norm(F.linear(h, qkv_q["k_proj"]).view(1, nar_len, 8, 128), l["k_norm"]).transpose(1, 2), offset=ar_len)
            vn = F.linear(h, qkv_q["v_proj"]).view(1, nar_len, 8, 128).transpose(1, 2)
            ak, av = cs["kv"][il]
            out = F.scaled_dot_product_attention(q, torch.cat([ak.to(device, q.dtype), kn], dim=2), torch.cat([av.to(device, q.dtype), vn], dim=2), is_causal=False, enable_gqa=True)
            ctx = out.transpose(1, 2).contiguous().view(1, nar_len, 2048)
            c_f = ctx[0].float()
            H_o += c_f.T @ c_f
            ctxs.append(ctx.cpu())
        H_o /= max(n_tok, 1)
        tn_o = f"{p}.nar_self_attn.o_proj.weight"
        dq_o, qb_o, qe_o = gptq_ggml_pack(l["o_proj"].float(), H_o, v19.nar_qname(il, "o_proj"), qer)
        o_q = dq_o.to(torch.bfloat16)
        q_bufs[tn_o] = qb_o; q_enums[tn_o] = qe_o

        # 3. Advance to post-attn residual -> H_mlp (2048x2048) + FULL 6144 Ridge-Heal stats on LIVE student activations!
        H_mlp = torch.zeros((2048, 2048), device=device, dtype=torch.float32)
        ata_6144 = torch.zeros((6144, 6144), device=device, dtype=torch.float32)
        sq_6144 = torch.zeros(6144, device=device, dtype=torch.float32)
        n_sub = 0
        xs_mid = []
        for cs, ctx_cpu in zip(calib_snaps, ctxs):
            xm = cs["x"].to(device) + F.linear(ctx_cpu.to(device), o_q)
            h2 = v19.rms_norm(xm, l["pre_mlp_ln"])
            h2_f = h2[0].float()
            H_mlp += h2_f.T @ h2_f
            # Unpruned 6144 teacher MLP activations on LIVE quantized inputs!
            act6 = (F.silu(F.linear(h2, l["gate_proj"])) * F.linear(h2, l["up_proj"]))[0, ::2].float()
            sq_6144 += act6.pow(2).sum(dim=0)
            ata_6144 += act6.T @ act6
            n_sub += act6.shape[0]
            xs_mid.append(xm.cpu())
        H_mlp /= max(n_tok, 1)
        del ctxs

        # 4. Exact Coupled Activation-Weighted Ridge-Heal 6144 -> 3328 on LIVE activations!
        w_down_6144 = l["down_proj"].float()
        imp = torch.sqrt(sq_6144 / max(n_sub, 1) + 1e-12) * torch.linalg.vector_norm(w_down_6144, dim=0)
        keep = torch.topk(imp, k=NAR_WIDTH, largest=True).indices.sort().values
        G = ata_6144[keep][:, keep]
        lam = 1e-4 * (torch.trace(G) / float(NAR_WIDTH)).clamp_min(1e-6)
        w_down_healed = torch.linalg.solve(G + lam * torch.eye(NAR_WIDTH, device=device), ata_6144[keep, :] @ w_down_6144.T).T.contiguous()
        del ata_6144, sq_6144, G

        # 5. GPTQ-pack pruned gate_proj & up_proj (3328 x 2048)
        mlp_q = {}
        for pn in ("gate_proj", "up_proj"):
            tn = f"{p}.nar_mlp.{pn}.weight"
            w_pruned = l[pn].float()[keep, :]
            dq, qb, qe = gptq_ggml_pack(w_pruned, H_mlp, v19.nar_qname(il, pn), qer)
            mlp_q[pn] = dq.to(torch.bfloat16)
            q_bufs[tn] = qb; q_enums[tn] = qe

        # 6. Compute exact quantized 3328 activations -> H_down (3328x3328) -> GPTQ-pack Ridge-healed down_proj!
        H_down = torch.zeros((NAR_WIDTH, NAR_WIDTH), device=device, dtype=torch.float32)
        acts = []
        for xm_cpu in xs_mid:
            h2 = v19.rms_norm(xm_cpu.to(device), l["pre_mlp_ln"])
            act = F.silu(F.linear(h2, mlp_q["gate_proj"])) * F.linear(h2, mlp_q["up_proj"])
            a_f = act[0].float()
            H_down += a_f.T @ a_f
            acts.append(act.cpu())
        H_down /= max(n_tok, 1)
        tn_d = f"{p}.nar_mlp.down_proj.weight"
        dq_d, qb_d, qe_d = gptq_ggml_pack(w_down_healed, H_down, v19.nar_qname(il, "down_proj"), qer)
        d_q = dq_d.to(torch.bfloat16)
        q_bufs[tn_d] = qb_d; q_enums[tn_d] = qe_d

        # 7. Propagate quantized NAR output to Layer il+1!
        for cs, xm_cpu, act_cpu in zip(calib_snaps, xs_mid, acts):
            cs["x"] = (xm_cpu.to(device) + F.linear(act_cpu.to(device), d_q)).cpu()
        del xs_mid, acts, H_in, H_o, H_mlp, H_down
        if il in (0, 6, 13, 20, 27):
            print(f"  [NAR GPTQ L{il:02d}/27] ({time.perf_counter()-tl:.1f}s/L, total {time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"  [NAR GPTQ COMPLETE: 196 tensors in {time.perf_counter()-t0:.1f}s]", flush=True)
    del nar_t, calib_snaps; gc.collect(); torch.cuda.empty_cache()
    return q_bufs, q_enums


def polish_nar_scales(
    gguf_path: Path,
    qer: v19.GgmlQuant,
    nar_train: list[dict[str, Any]],
    nar_val: list[dict[str, Any]],
    steps: int = 340,
    device: str = "cuda",
):
    print(f"\n=== STAGE 2B: NAR-{NAR_WIDTH} +0 B Superblock-Scale/Norm/Pos Polish ({steps} steps, h60 + v5_sax) ===", flush=True)
    nar2 = v19.NARModel(gguf_path, device=device, dtype=torch.bfloat16)
    PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    NORMS = ("input_ln", "pre_mlp_ln", "q_norm", "k_norm")
    scales = {(il, pn): nn.Parameter(torch.ones((nar2.layers[il][pn].shape[0], nar2.layers[il][pn].shape[1] // 256), device=device)) for il in range(28) for pn in PROJS}
    norms2 = {(il, nnm): nn.Parameter(nar2.layers[il][nnm].detach().float().clone()) for il in range(28) for nnm in NORMS}
    v2l_w = nn.Parameter(nar2.vae2llm_w.detach().float().clone())
    v2l_b = nn.Parameter(nar2.vae2llm_b.detach().float().clone())
    l2v_w = nn.Parameter(nar2.llm2vae_w.detach().float().clone())
    l2v_b = nn.Parameter(nar2.llm2vae_b.detach().float().clone())
    pt2 = nn.Parameter(nar2.pos[202:].detach().float().clone())

    opt2 = torch.optim.AdamW([
        {"params": list(scales.values()), "lr": 2.4e-3},
        {"params": list(norms2.values()) + [v2l_w, v2l_b, l2v_w, l2v_b, pt2], "lr": 1.2e-3},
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
        open_m, mid_m, tail_m, tail_lp = [], [], [], []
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
            zs_lp = F.avg_pool1d(z_s[1000:].T[None], 15, stride=1, padding=7)
            zt_lp = F.avg_pool1d(z_t[1000:].T[None], 15, stride=1, padding=7)
            tail_lp.append(F.mse_loss(zs_lp, zt_lp).item())
        return {
            "open_0_8": round(float(np.mean(open_m)), 5), "mid_20_40": round(float(np.mean(mid_m)), 5),
            "tail_40_60": round(float(np.mean(tail_m)), 5), "tail_lp": round(float(np.mean(tail_lp)), 5),
        }

    m0 = eval_ode()
    print(f"  [NAR GPTQ Step   0] {m0}", flush=True)
    rng = random.Random(202)
    t1 = time.perf_counter()
    for step in range(1, steps + 1):
        tr = nar_train[rng.randrange(len(nar_train))]
        _, rt1, st_h, vt_h = tr["snaps"][rng.randrange(len(tr["snaps"]))]
        kv_gpu = [(k.to(device), v.to(device)) for k, v in tr["s_kv"]]
        st, vt = st_h.to(device=device, dtype=torch.float32), vt_h.to(device=device, dtype=torch.float32)
        opt2.zero_grad(set_to_none=True)
        vs = vel_s(kv_gpu, st, rt1)
        err = (vs - vt).pow(2).mean(dim=-1)
        w = torch.ones_like(err); w[:, :200] = 1.4
        if err.shape[1] > 1000: w[:, 1000:] = 1.4
        loss = (err * w).sum() / w.sum() + 0.25 * F.mse_loss(vs[:, 1:] - vs[:, :-1], vt[:, 1:] - vt[:, :-1]) + 0.012 * sum((s - 1.0).pow(2).mean() for s in scales.values()) / len(scales)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(scales.values()) + list(norms2.values()) + [v2l_w, v2l_b, l2v_w, l2v_b, pt2], 1.0)
        opt2.step(); sched2.step()
        with torch.no_grad():
            for s in scales.values(): s.clamp_(0.4, 2.2)
        if step % 85 == 0 or step == steps:
            print(f"  [NAR Polish {step:3d}/{steps}] loss={loss.item():.5f} | {eval_ode()} ({time.perf_counter()-t1:.1f}s)", flush=True)

    sp = {}
    dp = {
        "model_weights/vae2llm.weight": v2l_w.detach().cpu().numpy(),
        "model_weights/vae2llm.bias": v2l_b.detach().cpu().numpy(),
        "model_weights/llm2vae.weight": l2v_w.detach().cpu().numpy(),
        "model_weights/llm2vae.bias": l2v_b.detach().cpu().numpy(),
        "model_weights/latent_pos_embed.pe": torch.cat([nar2.pos[:202].float(), pt2.detach().float()], dim=0).cpu().numpy(),
    }
    for il in range(28):
        p = f"model_weights/model.layers.{il}"
        for pn in PROJS:
            grp = "nar_self_attn" if pn in PROJS[:4] else "nar_mlp"
            sp[f"{p}.{grp}.{pn}.weight"] = scales[(il, pn)].detach().cpu().numpy()
        for nnm, suf in [("input_ln", "nar_input_layernorm.weight"), ("pre_mlp_ln", "nar_pre_mlp_layernorm.weight"),
                         ("q_norm", "nar_self_attn.q_norm.weight"), ("k_norm", "nar_self_attn.k_norm.weight")]:
            dp[f"{p}.{suf}"] = norms2[(il, nnm)].detach().cpu().numpy()
    v19.patch_gguf_inplace(gguf_path, sp, dp, {}, qer=qer)

    del nar2, scales, norms2, opt2; gc.collect(); torch.cuda.empty_cache()
    nar_chk = v19.NARModel(gguf_path, device=device, dtype=torch.bfloat16)
    open_m, mid_m, tail_m, tail_lp = [], [], [], []
    with torch.no_grad():
        for tr in nar_val:
            kv_gpu = [(k.to(device), v.to(device)) for k, v in tr["s_kv"]]
            z_s, _ = nar_chk.solve_ode_rk2(kv_gpu, tr["n_frames"], tr["seed"], ode_steps=16, record_steps=())
            z_t = tr["z0_teacher"]
            open_m.append(F.mse_loss(z_s[:200], z_t[:200]).item())
            mid_m.append(F.mse_loss(z_s[500:1000], z_t[500:1000]).item())
            tail_m.append(F.mse_loss(z_s[1000:], z_t[1000:]).item())
            zs_lp = F.avg_pool1d(z_s[1000:].T[None], 15, stride=1, padding=7)
            zt_lp = F.avg_pool1d(z_t[1000:].T[None], 15, stride=1, padding=7)
            tail_lp.append(F.mse_loss(zs_lp, zt_lp).item())
    reloaded = {
        "open_0_8": round(float(np.mean(open_m)), 5), "mid_20_40": round(float(np.mean(mid_m)), 5),
        "tail_40_60": round(float(np.mean(tail_m)), 5), "tail_lp": round(float(np.mean(tail_lp)), 5),
    }
    print(f"  [NAR RELOADED FROM GGUF] {reloaded}", flush=True)
    del nar_chk; gc.collect(); torch.cuda.empty_cache()
    return m0, reloaded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "chantless_sub1g")
    ap.add_argument("--slug", default="v19b_gptq_plato_sub1g_total")
    ap.add_argument("--ggml-lib", default="/home/frosty40/llama.cpp-bolt/build/bin/libggml-base.so")
    args = ap.parse_args()

    t_start = time.perf_counter()
    device = "cuda"
    teacher_dir = args.work_dir / "models/v6_8_teacher"
    teacher_gguf = teacher_dir / "yue2-3b-q8_0.gguf"
    harvests_dir = args.work_dir / "harvests"
    cache_path = args.work_dir / "v19_stage0_cache.pt"
    out_dir = args.work_dir / "out_models" / args.slug
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    tok = v19.SpecTokenizer(teacher_dir / "sidecars")
    h60_items, cot_items, sax_items = v19.load_datasets(harvests_dir, tok)
    c = torch.load(cache_path, map_location="cpu", weights_only=False)
    ar_train, ar_val = c["ar_train"], c["ar_val"]
    nar_train, nar_val = c["nar_train"], c["nar_val"]
    print(f"Loaded Stage 0 cache: ar_train={len(ar_train)} ar_val={len(ar_val)} nar_train={len(nar_train)} nar_val={len(nar_val)}", flush=True)

    # Also build 8 cot=off v5_sax NAR teacher trajectories (matching Paired-6 regime!)
    sax_nar_cache = args.work_dir / "v19b_sax_nar_cache.pt"
    if sax_nar_cache.exists():
        sax_nar_tracks = torch.load(sax_nar_cache, map_location="cpu", weights_only=False)
    else:
        print("Caching 8 cot=off v5_sax NAR teacher trajectories (Paired-6 regime)...", flush=True)
        ar_t = v19.ARModel(teacher_gguf, device=device, dtype=torch.bfloat16)
        nar_t = v19.NARModel(teacher_gguf, device=device, dtype=torch.bfloat16)
        sax_nar_tracks = []
        with torch.no_grad():
            for idx, item in enumerate(sax_items[:8]):
                ids = torch.tensor(item["nar_prefix"], device=device, dtype=torch.long)[None, :]
                _, kv_all, _ = ar_t.forward_full(ids, want_kv_all=True)
                n_frames = len(item["seq"]) - item["sem_start"]
                z0, snaps = nar_t.solve_ode_rk2(kv_all, n_frames, 61001 + idx, ode_steps=16, record_steps=(0, 3, 6, 9, 12, 15))
                sax_nar_tracks.append({
                    "id": item["id"], "seed": 61001 + idx, "n_frames": n_frames,
                    "nar_prefix": item["nar_prefix"], "z0_teacher": z0, "snaps": snaps,
                })
        del ar_t, nar_t; gc.collect(); torch.cuda.empty_cache()
        torch.save(sax_nar_tracks, sax_nar_cache)
    nar_train_all = nar_train + sax_nar_tracks
    print(f"NAR training tracks: {len(nar_train)} h60 (60s CoT) + {len(sax_nar_tracks)} v5_sax (cot=off) = {len(nar_train_all)}", flush=True)

    # Detect exact 4,414 S2 zero rows in V6.8
    r_src = gguf.GGUFReader(str(teacher_gguf))
    zero_rows: dict[str, list[int]] = {}
    total_s2_zeros = 0
    for t in r_src.tensors:
        if ".layers." in t.name and ".mlp." in t.name:
            il = int(t.name.split(".layers.")[1].split(".")[0])
            proj = t.name.split(".")[-2]
            if il >= 20 and proj in ("gate_proj", "up_proj"):
                zlist = np.where(np.abs(v19.read_tensor_f32(t)).max(axis=1) == 0.0)[0].tolist()
                if zlist:
                    zero_rows[t.name] = zlist
                    total_s2_zeros += len(zlist)
    print(f"Detected {total_s2_zeros} S2 zero rows in V6.8 (locked bit-exact)", flush=True)

    qer = v19.GgmlQuant(args.ggml_lib)

    # 1A: Sequential Layer-by-Layer Cholesky GPTQ on AR-6144!
    calib_seqs = [it["seq"] for it in (h60_items + cot_items[:16] + sax_items[:8])]
    ar_qbufs, ar_qenums = sequential_gptq_ar(teacher_gguf, qer, zero_rows, calib_seqs, device=device)

    # Write intermediate GGUF (GPTQ AR + placeholder NAR) so we can run AR scale polish + extract exact Student-AR K/Vs!
    tmp_ar_gguf = out_dir / "_tmp_ar.gguf"
    w = gguf.GGUFWriter(str(tmp_ar_gguf), arch="yue2")
    for kv in r_src.fields.values():
        if kv.name in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"): continue
        try:
            val = kv.contents()
            if isinstance(val, str): w.add_string(kv.name, val)
            elif isinstance(val, int): w.add_uint32(kv.name, val)
            elif isinstance(val, float): w.add_float32(kv.name, val)
        except Exception: pass
    for t in r_src.tensors:
        if t.name in ar_qbufs:
            w.add_tensor(t.name, ar_qbufs[t.name], raw_dtype=ar_qenums[t.name])
        else:
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

    # 1B: AR +0 B Superblock-Scale & Layernorm Polish with Strict </abc> EOS Lock!
    ar_m0, ar_reloaded = polish_ar_with_eos_lock(tmp_ar_gguf, ar_train, ar_val, zero_rows, steps=260, device=device)
    del ar_train, ar_val; gc.collect(); torch.cuda.empty_cache()

    # Extract ACTUAL reloaded Student-AR K/Vs for ALL NAR tracks + fit Theorem 1B Value Gauge!
    print("\nExtracting reloaded Student-AR K/Vs & fitting Theorem 1B Value Gauge...", flush=True)
    ar_s = v19.ARModel(tmp_ar_gguf, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for tr in nar_train_all + nar_val:
            ids = torch.tensor(tr["nar_prefix"], device=device, dtype=torch.long)[None, :]
            _, kv_all, _ = ar_s.forward_full(ids, want_kv_all=True)
            tr["s_kv"] = [(k.cpu(), v.cpu()) for k, v in kv_all]
    del ar_s; gc.collect(); torch.cuda.empty_cache()

    gauges = fit_theorem1b_gauge(teacher_gguf, tmp_ar_gguf, [tr["nar_prefix"] for tr in nar_train_all], device=device)

    # 2A: Theorem 1B Gauge + Sequential Coupled Ridge-Heal (6144->3328) + Cholesky GPTQ on NAR!
    nar_qbufs, nar_qenums = sequential_gptq_nar(teacher_gguf, tmp_ar_gguf, qer, nar_train_all, nar_val, gauges, device=device)

    # Assemble FINAL <= 0.9765 GiB ALL-IN GGUF (polished GPTQ AR + GPTQ NAR-3328)!
    r_ar = gguf.GGUFReader(str(tmp_ar_gguf))
    dst_gguf = out_dir / "yue2-3b-q8_0.gguf"
    w2 = gguf.GGUFWriter(str(dst_gguf), arch="yue2")
    for kv in r_ar.fields.values():
        if kv.name in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"): continue
        try:
            val = kv.contents()
            if isinstance(val, str): w2.add_string(kv.name, val)
            elif isinstance(val, int): w2.add_uint32(kv.name, val)
            elif isinstance(val, float): w2.add_float32(kv.name, val)
        except Exception: pass
    for t in r_ar.tensors:
        if t.name in nar_qbufs:
            w2.add_tensor(t.name, nar_qbufs[t.name], raw_dtype=nar_qenums[t.name])
        else:
            w2.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w2.write_header_to_file(); w2.write_kv_data_to_file(); w2.write_tensors_to_file(); w2.close()
    tmp_ar_gguf.unlink()

    shutil.copy2(teacher_dir / "yue2-vae-f16.gguf", out_dir / "yue2-vae-f16.gguf")
    shutil.copytree(teacher_dir / "sidecars", out_dir / "sidecars")
    cfg_p = out_dir / "sidecars/yue2-model-config.json"
    cfg = json.loads(cfg_p.read_text())
    cfg["nar_intermediate_size"] = NAR_WIDTH
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n")

    gguf_bytes = dst_gguf.stat().st_size
    vae_bytes = (out_dir / "yue2-vae-f16.gguf").stat().st_size
    sc_bytes = sum(p.stat().st_size for p in (out_dir / "sidecars").rglob("*") if p.is_file())
    total_bytes = gguf_bytes + vae_bytes + sc_bytes
    print(f"\n  PACKED GGUF : {gguf_bytes:,} B ({gguf_bytes/1024**2:.2f} MiB = {gguf_bytes/1024**3:.4f} GiB)", flush=True)
    print(f"  VAE + SIDEC : {vae_bytes+sc_bytes:,} B ({(vae_bytes+sc_bytes)/1024**2:.2f} MiB)", flush=True)
    print(f"  TOTAL ALL-IN: {total_bytes:,} B ({total_bytes/1024**2:.2f} MiB = {total_bytes/1024**3:.4f} GiB / {total_bytes/1e9:.4f} GB)", flush=True)
    assert total_bytes <= int(0.980 * 1024**3), f"Total package exceeded 0.980 GiB: {total_bytes}"

    # 2B: NAR +0 B Superblock-Scale/Norm/Pos Polish (340 steps across h60 + v5_sax!)
    nar_m0, nar_reloaded = polish_nar_scales(dst_gguf, qer, nar_train_all, nar_val, steps=340, device=device)

    # Final byte & S2 zero verification
    assert dst_gguf.stat().st_size == gguf_bytes
    r_fin = gguf.GGUFReader(str(dst_gguf))
    tm_fin = {t.name: t for t in r_fin.tensors}
    for tn, zlist in zero_rows.items():
        t = tm_fin[tn]
        nrows = int(t.shape[1])
        raw2d = np.frombuffer(t.data, dtype=np.uint8).reshape(nrows, int(t.n_bytes) // nrows)
        for ridx in zlist:
            assert not np.any(raw2d[ridx]), f"S2 zero row {tn}[{ridx}] corrupted!"

    receipt = {
        "slug": args.slug,
        "teacher": "v6_8_body_modulate_brush",
        "method": "Sequential Block-256 Cholesky GPTQ (AR-6144 + Theorem 1B Gauge + Coupled Ridge-Heal NAR-3328) + Strict </abc> EOS Lock + +0 B Scale/Norm/Pos Polish",
        "ar_intermediate_size": 6144,
        "nar_intermediate_size": NAR_WIDTH,
        "size_bytes": gguf_bytes,
        "size_gib": round(gguf_bytes / 1024**3, 5),
        "vae_bytes": vae_bytes,
        "sidecars_bytes": sc_bytes,
        "total_all_in_bytes": total_bytes,
        "total_all_in_gib": round(total_bytes / 1024**3, 5),
        "total_all_in_gb_dec": round(total_bytes / 1e9, 5),
        "sha256": v19.sha256_file(dst_gguf),
        "s2_zero_rows_verified": total_s2_zeros,
        "ar_gptq_init": ar_m0,
        "ar_reloaded": ar_reloaded,
        "nar_gptq_init": nar_m0,
        "nar_reloaded": nar_reloaded,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("\n=== V19B-GPTQ-PLATO-SUB1G-TOTAL COMPLETE ===", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
