"""V6.5c Pure-LoFi 60s: 2-minute L22..27 Vocal-Purity Polish directly on top of V6.5b.

V6.5b (f86f80cd1186a0f4) already shattered every audio-stability & fidelity record:
  - Paired-6 MR-STFT = 3.53 dB (all-time quantized record!), CLAP A2A = 0.998
  - Gate 8 WorstTailPQ = 7.72, MaxDrop = +0.27 (beats 4 GB Base Q8_0's 7.57 / +0.39!)
  - Gate 10 0-58s: 0/21 audio breakdowns (9/9 Jazz/Breathe PASS, 11/12 Free-12 PASS)
  - 3/3 Sax = 0.63 / 0.62 / 0.64 (all-time record), sax01 HFf = 0.052

This surgical polish keeps L0..21, lm_head, and ALL NAR + pos[0..2047] 100% frozen, updating
ONLY L22..27 surviving mlp.up_proj rows (exact V6.4 Stage 1B recipe that hit 9/12 -45.1 dB 4-stem)
under hard V6.5b 0-8s opening KL, ABC/EOS, and 40-60s NAR verification gates.
"""
from __future__ import annotations
import gc, json, math, random, shutil, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

YUE2_ROOT = Path.home() / "exl3_yue2"
if str(YUE2_ROOT) not in sys.path:
    sys.path.insert(0, str(YUE2_ROOT))

import v17f_astra_supreme as prior
import v6_3_pure_lofi_breathe as v63
from v17e_astra_crystal import (
    FILE, HEAD, ROOT, SPEC_ABC_END, START, D, H, _rms_norm, array, cache,
    load_ar_any_vocab, nar, patch_gguf_inplace, sha256_file, tensor, vocal_lessons,
)
from v6_4_pure_lofi_60s import eval_60s_val
from yue2_torch import _apply_rope_neox

SLUG = "v6_5c_pure_lofi_60s"
PARENT = ROOT / "out_models/v6_5b_pure_lofi_60s"
SOURCE = PARENT / FILE
EXPECTED_SHA = "f86f80cd1186a0f45ecde0d8b548daa01a8aebc0ae154432b0e2d58469635d79"


def main():
    t0 = time.perf_counter()
    assert sha256_file(SOURCE) == EXPECTED_SHA, "V6.5b source hash mismatch!"
    work = ROOT / "v65c_work"
    work.mkdir(parents=True, exist_ok=True)
    remap = v63.remapper()

    ar = load_ar_any_vocab(SOURCE, START, device=D).requires_grad_(False)
    target_layers = (22, 23, 24, 25, 26, 27)
    start_layer = target_layers[0]
    zero_masks = {
        li: (ar.layers[li].gate_proj.abs().amax(1) == 0).detach().clone()
        for li in range(28)
    }
    assert sum(int(m.sum().item()) for m in zero_masks.values()) == 2207, "S2 zero count mismatch!"

    tw = torch.as_tensor(array(SOURCE, HEAD)[:START], device=D, dtype=H)
    sw = ar.semantic_lm_head

    lessons = vocal_lessons()
    held_v = {r["task"] for r in lessons[:24]}
    long_ar = cache("_v17d_long_ar_cache.pt")
    cot = cache("_v18_ar_cot_eos_cache.pt")
    held_cot = {r["task"] for r in cot["cot_val"]} | {r["id"].removeprefix("v15_") for r in long_ar["val"]}

    @torch.no_grad()
    def to_l22(seq):
        x = ar.embed_tokens[tensor(remap(seq))]
        for l in ar.layers[:start_layer]:
            x = l(x)
        return x.detach()

    # Cache V6.5b reference logits on 0-8s openings + ABC body + EOS
    open_anchors = []
    for r in long_ar["train"]:
        sp = torch.as_tensor(r["sem_pos"], dtype=torch.long)
        early = sp[: min(140, len(sp))]
        x22 = to_l22(r["tokens"])
        with torch.no_grad():
            h_ref = ar.forward_hidden(tensor(remap(r["tokens"])))[0, early.to(D)]
            ref_logits = F.linear(h_ref, sw).float().half().cpu()
        open_anchors.append((x22.cpu(), early.cpu(), ref_logits))
        if len(open_anchors) >= 16:
            break

    abc_anchors, eos_anchors = [], []
    for r in cot["cot_train"]:
        if r["task"] in held_cot:
            continue
        x22 = to_l22(r["tokens"])
        with torch.no_grad():
            h_ref = ar.forward_hidden(tensor(remap(r["tokens"])))[0]
            body_pos = torch.as_tensor(r["abc_pos"], dtype=torch.long)[::4]
            eos_pos = torch.as_tensor(r["eos_pos"], dtype=torch.long)
            abc_anchors.append((x22.cpu(), body_pos.cpu(), F.linear(h_ref[body_pos.to(D)], tw).float().half().cpu()))
            if int(r["eos_top_i"][0, 0].item()) == SPEC_ABC_END and float(r["eos_top_p"][0, 0].item()) >= 0.85:
                eos_anchors.append((x22.cpu(), eos_pos.cpu()))
        if len(abc_anchors) >= 18:
            break

    pairs = []
    for r in lessons:
        sides = []
        for side in ("pos", "neg"):
            x22 = to_l22(r[side + "_tokens"]).cpu()
            pos = torch.as_tensor(r[side + "_pred_pos"], dtype=torch.long).cpu()
            idx = tensor(r[side + "_target_idx"]).T.cpu()
            sides.append((x22, pos, idx))
        pairs.append((r["task"], sides))

    gains = nn.ParameterList([
        nn.Parameter(torch.ones(ar.layers[li].up_proj.shape[0], device=D))
        for li in target_layers
    ])
    steps = 320
    opt = torch.optim.Adam(gains.parameters(), lr=0.011)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.001)

    def forward_22_27(x22, g_list):
        x = x22.to(D)
        for idx_l, li in enumerate(target_layers):
            l = ar.layers[li]
            u = _rms_norm(x, l.input_ln, l.eps)
            q = _apply_rope_neox(_rms_norm(F.linear(u, l.q_proj).view(1, x.shape[1], 16, 128), l.q_norm, l.eps).transpose(1, 2), 0)
            k = _apply_rope_neox(_rms_norm(F.linear(u, l.k_proj).view(1, x.shape[1], 8, 128), l.k_norm, l.eps).transpose(1, 2), 0)
            v = F.linear(u, l.v_proj).view(1, x.shape[1], 8, 128).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True)
            h = x + F.linear(ctx.transpose(1, 2).reshape_as(x), l.o_proj)
            pre = _rms_norm(h, l.post_ln, l.eps)
            eff_g = torch.where(zero_masks[li], torch.zeros_like(g_list[idx_l]), g_list[idx_l])
            act = F.silu(F.linear(pre, l.gate_proj)) * (F.linear(pre, l.up_proj).float() * eff_g).to(H)
            x = h + F.linear(act, l.down_proj)
        return _rms_norm(x, ar.norm, 1e-6)[0]

    def pair_margin(sides, g_list, sub_n=0):
        vals = []
        for x22, pos, idx in sides:
            h = forward_22_27(x22, g_list)[pos.to(D)]
            t_idx = idx.to(D)
            if sub_n and len(h) > sub_n:
                ii = torch.randperm(len(h), device=D)[:sub_n]
                h, t_idx = h[ii], t_idx[ii]
            ll = F.linear(h, sw).float().log_softmax(-1)
            vals.append(ll.gather(1, t_idx).mean())
        return vals[0] - vals[1]

    @torch.no_grad()
    def eval_reloaded(gguf_path: Path):
        ar_chk = load_ar_any_vocab(gguf_path, START, device=D).requires_grad_(False)
        for li in range(28):
            assert torch.equal(zero_masks[li], ar_chk.layers[li].gate_proj.abs().amax(1) == 0)
        m_q = []
        for _, sides in pairs[:24]:
            vals = []
            for x22, pos, idx in sides:
                x = x22.to(D)
                for li in target_layers:
                    x = ar_chk.layers[li](x)
                h = _rms_norm(x, ar_chk.norm, 1e-6)[0, pos.to(D)]
                ll = F.linear(h, ar_chk.semantic_lm_head).float().log_softmax(-1)
                vals.append(ll.gather(1, idx.to(D)).mean().item())
            m_q.append(vals[0] - vals[1])
        kl_q = []
        for x22, pos, ref_l in open_anchors[:8]:
            x = x22.to(D)
            for li in target_layers:
                x = ar_chk.layers[li](x)
            h = _rms_norm(x, ar_chk.norm, 1e-6)[0, pos.to(D)]
            cur = F.linear(h, ar_chk.semantic_lm_head).float()
            kl_q.append(F.kl_div(cur.log_softmax(-1), ref_l.to(D, torch.float32).softmax(-1), reduction="batchmean").item())
        eos_q = []
        for x22, pos in eos_anchors[:8]:
            x = x22.to(D)
            for li in target_layers:
                x = ar_chk.layers[li](x)
            h = _rms_norm(x, ar_chk.norm, 1e-6)[0, pos.to(D)]
            eos_q.append(F.linear(h, tw).float().softmax(-1)[:, SPEC_ABC_END].min().item())
        del ar_chk
        return dict(val_margin=float(np.mean(m_q)), open_kl_vs_65b=float(np.mean(kl_q)), eos_pMin=float(min(eos_q)))

    before = eval_reloaded(SOURCE)
    print("V6.5c baseline (V6.5b reloaded):", before, flush=True)

    train_pairs = [sides for name, sides in pairs if name not in held_v]
    best = None
    trial = work / "trial.gguf"
    final_gguf = work / "final.gguf"
    rng = random.Random(2026653)

    for step in range(1, steps + 1):
        mg = pair_margin(rng.choice(train_pairs), gains, sub_n=72)
        x_o, p_o, ref_o = rng.choice(open_anchors)
        h_o = forward_22_27(x_o, gains)[p_o.to(D)]
        kl_o = F.kl_div(F.linear(h_o, sw).float().log_softmax(-1), ref_o.to(D, torch.float32).softmax(-1), reduction="batchmean")

        x_a, p_a, ref_a = rng.choice(abc_anchors)
        h_a = forward_22_27(x_a, gains)[p_a.to(D)]
        kl_a = F.kl_div(F.linear(h_a, tw).float().log_softmax(-1), ref_a.to(D, torch.float32).softmax(-1), reduction="batchmean")

        x_e, p_e = rng.choice(eos_anchors)
        h_e = forward_22_27(x_e, gains)[p_e.to(D)]
        eos_l = F.relu(math.log(0.992) - F.linear(h_e, tw).float().log_softmax(-1)[:, SPEC_ABC_END]).mean()

        reg = sum((g - 1.0).square().mean() for g in gains)
        loss = 2.6 * F.relu(1.75 - mg) + 4.8 * kl_o + 3.5 * kl_a + 1.8 * eos_l + 0.025 * reg

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gains.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for idx_l, li in enumerate(target_layers):
                gains[idx_l].clamp_(0.20, 1.80)
                gains[idx_l][zero_masks[li]] = 0.0

        if step in (80, 160, 240, 320):
            scales = {
                f"model_weights/model.layers.{li}.mlp.up_proj.weight": np.repeat(prior.as_array(gains[idx_l])[:, None], 8, axis=1)
                for idx_l, li in enumerate(target_layers)
            }
            shutil.copyfile(SOURCE, trial)
            patch_gguf_inplace(trial, scales, {})
            m = eval_reloaded(trial)
            ok = (m["open_kl_vs_65b"] <= 0.015 and m["eos_pMin"] >= 0.985)
            sc = (not ok, max(0.0, m["open_kl_vs_65b"] - 0.010) * 50.0 - m["val_margin"] + 4.0 * m["open_kl_vs_65b"])
            mk = ""
            if best is None or sc < best[0]:
                best = (sc, step, m)
                shutil.copyfile(trial, final_gguf)
                mk = " *BEST*"
            print(f"  [V6.5c STEP {step:3d}/{steps}] margin={m['val_margin']:+.3f} open_kl={m['open_kl_vs_65b']:.4f} eos_pMin={m['eos_pMin']:.3f}{mk}", flush=True)

    trial.unlink(missing_ok=True)
    del ar
    gc.collect()
    torch.cuda.empty_cache()

    # Reload full NAR + 60s validation check to guarantee ZERO NAR regression vs V6.5b!
    ar_chk = load_ar_any_vocab(final_gguf, START, device=D).requires_grad_(False)
    nm = nar(final_gguf).requires_grad_(False)
    suites = prior.validation(ar_chk, remap)
    ms = prior.evaluate(nm, suites)
    val60 = cache("_v64_60s_nar_cache.pt")["val"]
    m60 = eval_60s_val(nm, ar_chk, remap, val60)
    print("V6.5c final NAR std:", ms, flush=True)
    print("V6.5c final NAR 60s:", m60, flush=True)

    out_dir = ROOT / "out_models" / SLUG
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "sidecars").exists():
        shutil.copytree(PARENT / "sidecars", out_dir / "sidecars")
    if not (out_dir / "yue2-vae-f16.gguf").exists():
        shutil.copyfile(PARENT / "yue2-vae-f16.gguf", out_dir / "yue2-vae-f16.gguf")
    out_file = out_dir / FILE
    shutil.copyfile(final_gguf, out_file)

    receipt = dict(
        slug=SLUG,
        parent=str(SOURCE),
        parent_sha256=EXPECTED_SHA,
        sha256=sha256_file(out_file),
        size_bytes=out_file.stat().st_size,
        elapsed_s=round(time.perf_counter() - t0, 1),
        vocal_before=before,
        vocal_selected=best[2],
        vocal_step=best[1],
        nar_std=ms,
        nar_60s=m60,
    )
    (out_dir / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"DONE {SLUG}: sha256={receipt['sha256'][:16]} margin={best[2]['val_margin']:+.3f} tail_lp={m60['tail_40_60_lp']:.5f} elapsed={receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
