"""Train a fixed-size GGUF directly from V17d and measure serialized RK2 endpoints."""

import argparse
import gc
import json
import math
import random
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from v17e_astra_crystal import (
    BASE,
    BIAS,
    FILE,
    HEAD,
    K_CODEC_OFFSET,
    ORIG_EOD,
    PARENT,
    ROOT,
    SPEC_ABC_END,
    SPEC_EOD,
    START,
    TIK,
    WEIGHT,
    D,
    H,
    Yue2ARStudentTorch,
    _rms_norm,
    _topk_kl,
    array,
    cache,
    eval_kv,
    load_ar_any_vocab,
    load_proxy_probes,
    logit_clamped,
    long_xray_metrics,
    mean,
    nar,
    patch_gguf_inplace,
    sha256_file,
    solve_ode,
    tensor,
    vocal_lessons,
    z0_metrics,
)

SLUG = "v17f_astra_supreme_0981g_final"
PARENT_SHA = "ca3932439674fa654c9a8b043452505b54cb07fbfcb4deca85e5e710aeeda211"
POS = "model_weights/latent_pos_embed.pe"


def remapper():
    ids = json.loads((PARENT / "sidecars/spec_vocab_map.json").read_text())[
        "kept_orig_text_ids"
    ]
    mapping = {old: new for new, old in enumerate(ids)}
    mapping.update({ORIG_EOD + i: SPEC_EOD + i for i in range(210 + 32768)})
    return lambda seq: [
        mapping.get(v, mapping[220]) for v in torch.as_tensor(seq).flatten().tolist()
    ]


def as_array(x):
    return x.detach().float().cpu().numpy()


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def fit_ar(path, remap, attempt):
    ar = load_ar_any_vocab(path, START, device=D)
    rows = [(layer.gate_proj.abs().amax(1) == 0).cpu() for layer in ar.layers[16:]]
    assert sum(x.sum().item() for x in rows) == 398
    lessons = vocal_lessons()
    denied = {
        i
        for r in lessons
        if "vocal_bleed" in r["failed_detectors"]
        for i in r["neg_target_idx"]
    }
    # Restrict semantic KL support to observed codes in detector-clean training takes.
    scored = json.loads(
        (ROOT / "v5_sax_search_harvest/harvest_scored.json").read_text()
    )
    clean = {
        r["task"]
        for r in scored
        if r["success"]
        and not r["detectors"]["vocal_bleed"]
        and r["metrics"]["peak1s_voc_db"] <= -24
    }
    long = cache("_v17d_long_ar_cache.pt")
    held = {r["id"].removeprefix("v15_") for r in long["val"]}
    cot = cache("_v18_ar_cot_eos_cache.pt")
    held.update(r["task"] for r in cot["cot_val"])
    sax, abc, eos, margins = [], [], [], []
    base = torch.from_numpy(array(path, HEAD)).to(D, H)

    def hidden(seq):
        return ar.forward_hidden(tensor(remap(seq)))[0].detach()

    def packet(h, r, k):
        return (
            h[r[k + "_pos"]],
            r[k + "_top_p"].cuda().float(),
            r[k + "_top_i"].cuda().long(),
        )

    clean_ids = []
    for r in long["train"]:
        task = r["id"].removeprefix("v5_").removesuffix("_art")
        if r["source"] == "v5_850" and task in clean:
            clean_ids.append(task)
            sax.append(packet(hidden(r["tokens"]), r, "sem"))
    allowed = {
        1 + int(code)
        for task in clean_ids
        for code in json.loads(
            (ROOT / f"v5_sax_search_harvest/{task}_art/semantic.json").read_text()
        )
    } - denied
    mask = torch.zeros(32769, dtype=torch.bool, device=D)
    mask[list(allowed)] = True
    for r in cot["cot_train"] + cot["cot_val"]:
        if r["task"] in held and r["task"] not in {v["task"] for v in cot["cot_val"]}:
            continue
        h = hidden(r["tokens"])
        dest = "val" if r["task"] in held else "train"
        abc.append((dest, packet(h, r, "abc")))
        eos.append((dest, packet(h, r, "eos")))
    for r in cache("_v15_ar_cot_melody_cache.pt")["cot_train"]:
        if "tenor_sax" in r["task"] and r["task"] not in held:
            h, p, i = packet(hidden(r["tokens"]), r, "abc")
            # Discard the artificial EOS following the V15 420-token truncation.
            abc.append(("train", (h[:-2], p[:-2], i[:-2])))
    for r in lessons:
        margins.append(
            [
                (
                    hidden(r[k + "_tokens"])[r[k + "_pred_pos"]],
                    tensor(r[k + "_target_idx"]).T,
                )
                for k in ("pos", "neg")
            ]
        )
    del ar
    norm_key = "model_weights/model.norm.weight"
    norm0 = array(PARENT / FILE, norm_key)
    channel = torch.nn.Parameter(torch.ones(2048, device=D))
    text_gain = torch.nn.Parameter(torch.ones(1, 8, device=D))
    sem_gain = torch.nn.Parameter(torch.ones(32769, 1, device=D))
    eos_gain = torch.nn.Parameter(torch.ones(8, device=D))
    opt = torch.optim.Adam(
        [
            {"params": [channel, text_gain], "lr": 0.0008 if attempt == 1 else 0.0},
            {"params": [sem_gain], "lr": 0.0012},
            {"params": [eos_gain], "lr": 0.003},
        ]
    )

    def weights():
        tg = torch.cat(
            (
                text_gain.expand(SPEC_ABC_END, -1),
                eos_gain[None],
                text_gain.expand(START - SPEC_ABC_END - 1, -1),
            )
        )
        tw = (
            (base[:START].view(-1, 8, 256).float() * tg[:, :, None])
            .reshape(-1, 2048)
            .to(H)
        )
        return tw, (base[START : START + 32769].float() * sem_gain).to(H)

    def margin(w, pair, sub=False):
        ll = []
        for h, i in pair:
            if sub:
                idx = torch.randperm(len(h), device=D)[:96]
                h, i = h[idx], i[idx]
            ll.append(F.linear(h, w).float().log_softmax(-1).gather(1, i).mean())
        return ll[0] - ll[1]

    def measure(tw, sw):
        return {
            "margin": float(
                np.mean([margin(sw, pair).item() for pair in margins[:24]])
            ),
            "abc_kl": float(
                np.mean(
                    [
                        _topk_kl(F.linear(h, tw).float(), p, i).item()
                        for tag, (h, p, i) in abc
                        if tag == "val"
                    ]
                )
            ),
            "pMin": min(
                F.linear(h, tw).float().softmax(-1)[0, SPEC_ABC_END].item()
                for tag, (h, p, i) in eos
                if tag == "val"
            ),
        }

    best_score = math.inf
    best = None
    before = measure(base[:START], base[START : START + 32769])
    print("AR baseline", before, flush=True)
    atrain = [r for k, r in abc if k == "train"]
    etrain = [r for k, r in eos if k == "train"]
    for step in range(1, 401):
        tw, sw = weights()
        h, p, i = random.choice(sax)
        # Condition both distributions on the same vetted, top-k codec support.
        idx = torch.randperm(len(h), device=D)[:96]
        h, p, i = h[idx], p[idx], i[idx]
        keep = mask[i]
        use = keep.any(1)
        pr = (p * keep)[use]
        pr = pr / pr.sum(1, keepdim=True)
        lg = (
            F.linear(h[use], sw).float().gather(1, i[use]).masked_fill(~keep[use], -1e4)
        )
        loss = F.kl_div(lg.log_softmax(-1), pr, reduction="batchmean")
        h, p, i = random.choice(atrain)
        loss += _topk_kl(F.linear((h * channel).to(H), tw).float(), p, i)
        if attempt == 2:
            # Keep EOS scores at ordinary ABC positions close to V17d.
            old = F.linear(h, base[SPEC_ABC_END : SPEC_ABC_END + 1]).float()
            new = F.linear(h, tw[SPEC_ABC_END : SPEC_ABC_END + 1]).float()
            loss += 0.006 * F.mse_loss(new, old)
        h, _, _ = random.choice(etrain)
        loss += (
            0.65
            * F.relu(
                math.log(0.97 if attempt == 1 else 0.93)
                - F.linear(h, tw).float().log_softmax(-1)[:, SPEC_ABC_END]
            ).mean()
        )
        # Use the second half for fitting and the historical first 24 for measurement.
        mg = margin(sw, random.choice(margins[24:] or margins), True)
        loss += 0.8 * F.relu((1.75 if attempt == 1 else 1.6) - mg)
        loss += (
            0.12 * (sem_gain - 1).square().mean()
            + 0.5 * (text_gain - 1).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (80, 160, 260, 400):
            gains = np.ones((len(base), 8), np.float32)
            gains[:START] = as_array(text_gain)
            gains[SPEC_ABC_END] = as_array(eos_gain)
            gains[START : START + 32769] = as_array(sem_gain)
            shutil.copyfile(PARENT / FILE, path)
            patch_gguf_inplace(
                path, {HEAD: gains}, {norm_key: norm0 * as_array(channel)}
            )
            w = torch.from_numpy(array(path, HEAD)).to(D, H)
            effective = (
                w.float() * torch.as_tensor(array(path, norm_key) / norm0, device=D)
            ).to(H)
            m = measure(effective[:START], effective[START : START + 32769])
            print("AR reload", step, m, flush=True)
            score = (
                max(0, 1.35 - m["margin"])
                + max(0, 0.75 - m["pMin"])
                + 8 * max(0, m["abc_kl"] - 0.022)
                + 1e-3 * float(np.mean((gains - 1) ** 2))
            )
            if attempt == 2:
                score += 0.2 * float(np.sqrt(np.mean((gains - 1) ** 2)))
            if score < best_score:
                best_score, best = score, (gains, m, step, as_array(channel).copy())
    shutil.copyfile(PARENT / FILE, path)
    patch_gguf_inplace(path, {HEAD: best[0]}, {norm_key: norm0 * best[3]})
    ar = load_ar_any_vocab(path, START, device=D)
    assert all(
        torch.equal(mask, (layer.gate_proj.abs().amax(1) == 0).cpu())
        for mask, layer in zip(rows, ar.layers[16:])
    )
    return {
        "before": before,
        "selected": best[1],
        "step": best[2],
        "s2_zero_rows": 398,
        "semantic_training_tracks": clean_ids,
        "semantic_allowed_codes": len(allowed),
        "excluded_negative_codes": len(denied),
    }


@torch.no_grad()
def verify_ar(path, remap):
    from v17e_astra_crystal import vocal_margin

    parent = load_ar_any_vocab(PARENT / FILE, START, device=D)

    def masks(model, name):
        return [
            (getattr(layer, name).abs().amax(1) == 0).cpu()
            for layer in model.layers[16:]
        ]

    expected = {name: masks(parent, name) for name in ("gate_proj", "up_proj")}
    del parent
    ar = load_ar_any_vocab(path, START, device=D)
    for name, mask in expected.items():
        assert sum(int(x.sum()) for x in mask) == 398
        assert all(torch.equal(a, b) for a, b in zip(mask, masks(ar, name)))
    tw = torch.from_numpy(array(path, HEAD)[:START]).to(D, H)
    probs, kl = [], []
    for r in cache("_v18_ar_cot_eos_cache.pt")["cot_val"]:
        h = ar.forward_hidden(tensor(remap(r["tokens"])))[0]
        probs.append(
            F.linear(h[r["eos_pos"]], tw).float().softmax(-1)[0, SPEC_ABC_END].item()
        )
        kl.append(
            _topk_kl(
                F.linear(h[r["abc_pos"]], tw).float(),
                r["abc_top_p"].cuda().float(),
                r["abc_top_i"].cuda().long(),
            ).item()
        )
    return {
        "pMin": min(probs),
        "abc_kl": float(np.mean(kl)),
        "margin": vocal_margin(ar, remap, vocal_lessons()),
        "matching_gate_rows": 398,
        "matching_up_rows": 398,
    }


@torch.no_grad()
def validation(ar, remap):
    ta = Yue2ARStudentTorch.from_gguf(BASE, device=D, dtype=H)
    tn = nar(BASE)
    items = load_proxy_probes(
        ROOT / "proxy/proxy_manifest.json",
        ROOT / "proxy/nar_snaps.npz",
        ROOT / "proxy/semantics",
        TIK,
        ta,
        device=D,
    )[:2]
    short, tkv, long = [], [], []
    seen = set()
    for j, it in enumerate(items[0] + items[1]):
        key = it.get("id") or it.get("task") or f"val_{j}"
        if key in seen:
            continue
        seen.add(key)
        toks = torch.as_tensor(it["ar_tokens"]).flatten().tolist()
        sem = [i for i in toks if i >= K_CODEC_OFFSET][:200]
        if len(sem) < 160:
            continue
        pref = toks[: toks.index(sem[0])] + sem
        z = torch.randn(
            1,
            len(sem),
            64,
            device=D,
            generator=torch.Generator(device=D).manual_seed(77700 + len(short)),
        )
        kv = eval_kv(ta, pref)
        target = solve_ode(tn, kv, z)
        tkv.append((kv, z, target))
        short.append((eval_kv(ar, remap(pref)), z, target))
        if len(short) == 8:
            break
    for r in cache("_v17d_long_nar_cache.pt")["val"]:
        long.append(
            (eval_kv(ar, remap(r["ar_prefix"])), r["z1"].cuda(), r["z0"].cuda().float())
        )
    return {"short": short, "tkv": tkv, "long": long}


@torch.no_grad()
def evaluate(model, suites):
    result = {}
    for name, records in suites.items():
        metric = long_xray_metrics if name == "long" else z0_metrics
        result[name] = mean(
            [metric(solve_ode(model, kv, z), y) for kv, z, y in records]
        )
    return result


class NarFit(torch.nn.Module):
    """A prefix-value gain per GQA head folds into inverse V and forward O scales."""

    def __init__(self, model, path):
        super().__init__()
        self.model = model
        self.readout_compensation = (
            torch.from_numpy(array(PARENT / FILE, "model_weights/model.norm.weight"))
            .to(D, H)
            .float()
            / model.final_norm.float()
        ).detach()
        model.final_norm.data = torch.from_numpy(
            array(PARENT / FILE, "model_weights/model.norm.weight")
        ).to(D, H)
        self.gauge = torch.nn.Parameter(torch.ones(28, 8, device=D))
        self.ffn = torch.nn.Parameter(torch.ones(28, 22, device=D))
        self.pos = torch.nn.Parameter(torch.zeros(7, 2048, device=D))
        self.pos0 = torch.from_numpy(array(path, POS)).cuda()
        self.readout = torch.nn.Parameter(model.llm2vae_w.float().clone())
        self.bias = torch.nn.Parameter(model.llm2vae_b.float().clone())

    def offset(self, n):
        knots = torch.tensor([201, 300, 420, 560, 700, 852, 1024, 1536, 2047], device=D)
        x = torch.arange(n, device=D)
        hi = torch.searchsorted(knots, x).clamp(1, len(knots) - 1)
        lo = hi - 1
        t = ((x - knots[lo]) / (knots[hi] - knots[lo])).clamp(0, 1)
        table = F.pad(self.pos, (0, 0, 1, 1))
        return torch.lerp(table[lo], table[hi], t[:, None])

    def forward(self, kv, z, rt):
        from yue2_torch import _apply_rope_neox

        m = self.model
        h = m.embed_nar_input(z, rt) + self.offset(z.shape[1] + 2).to(H)
        n = h.shape[1]
        for j, (l, k, v) in enumerate(zip(m.layers, *kv)):
            pre = _rms_norm(h, l.input_ln, 1e-6)

            def heads(w, count, pre=pre):
                return F.linear(pre, w).view(1, n, count, 128)

            def rope(w, count, norm, offset=k.shape[2]):
                return _apply_rope_neox(
                    _rms_norm(heads(w, count), norm, 1e-6).transpose(1, 2), offset
                )

            q = rope(l.q_proj, 16, l.q_norm)
            keys = torch.cat((k, rope(l.k_proj, 8, l.k_norm)), dim=2)
            vals = torch.cat(
                (
                    v * self.gauge[j].to(H)[None, :, None, None],
                    heads(l.v_proj, 8).transpose(1, 2),
                ),
                dim=2,
            )
            a = F.scaled_dot_product_attention(
                q, keys.repeat_interleave(2, 1), vals.repeat_interleave(2, 1)
            )
            h = h + F.linear(a.transpose(1, 2).reshape(1, n, 2048), l.o_proj)
            u = _rms_norm(h, l.pre_mlp_ln, 1e-6)
            act = F.silu(F.linear(u, l.gate_proj)) * F.linear(u, l.up_proj)
            act = act * self.ffn[j].repeat_interleave(256).to(H)
            out = F.linear(act, l.down_proj)
            if hasattr(self, "row_gain"):
                out = (out.float() * self.row_gain[j]).to(H)
            h = h + out
        return F.linear(
            _rms_norm(h, m.final_norm, 1e-6)[:, 1:-1],
            self.readout.to(H),
            self.bias.to(H),
        ).float()

    def save(self, source, path):
        scales = {}
        for j in range(28):
            stem = f"model_weights/model.layers.{j}."
            g = as_array(self.gauge[j])
            scales[stem + "nar_self_attn.v_proj.weight"] = np.tile(
                np.repeat(1 / g, 128)[:, None], (1, 8)
            )
            scales[stem + "nar_self_attn.o_proj.weight"] = np.tile(g, (2048, 1))
            scales[stem + "nar_mlp.down_proj.weight"] = np.tile(
                as_array(self.ffn[j]), (2048, 1)
            )
            if hasattr(self, "row_gain"):
                scales[stem + "nar_mlp.down_proj.weight"] *= as_array(self.row_gain[j])[
                    :, None
                ]
        shutil.copyfile(source, path)
        patch_gguf_inplace(
            path,
            scales,
            {
                WEIGHT: as_array(self.readout * self.readout_compensation),
                BIAS: as_array(self.bias),
                POS: as_array(self.pos0 + self.offset(len(self.pos0))),
            },
        )


def objective(pred, target):
    diff = pred.diff(dim=1)
    dt = target.diff(dim=1)
    late = (pred - target)[:, pred.shape[1] // 2 :]
    hf = diff.std() / dt.std()
    sr = pred.std() / target.std()
    return (
        F.mse_loss(pred, target)
        + 0.38 * F.mse_loss(diff, dt)
        + 1.2 * F.avg_pool1d(late.transpose(1, 2), 9, 1).square().mean()
        + 2.0 * (hf - 1.005).square()
        + 1.5 * (sr - 1.003).square()
    )


def nar_score(m):
    s, t, l = m["short"], m["tkv"], m["long"]
    ratios = [
        s["mse"] / 0.085,
        t["mse"] / 0.075,
        l["comp"] / 0.255,
        l["late_lp"] / 0.0145,
    ]
    return (
        sum(ratios) / 4
        + sum(max(0, x - 1) for x in ratios) / 2
        + 6
        * (
            max(0, 0.995 - s["hfR"], s["hfR"] - 1.015)
            + max(0, 0.995 - s["stdR"], s["stdR"] - 1.010)
        )
    )


def fit_nar(source, path, remap, attempt):
    ar = load_ar_any_vocab(source, START, device=D)
    suites = validation(ar, remap)
    model = nar(source)
    before = evaluate(nar(PARENT / FILE), suites)
    print("NAR parent reload", before, flush=True)
    fit = NarFit(model, source)
    opt = torch.optim.Adam(
        [
            {"params": [fit.gauge, fit.ffn], "lr": 0.0018},
            {"params": [fit.pos], "lr": 0.0025},
            {"params": [fit.readout, fit.bias], "lr": 0.00009},
        ]
    )
    pack = cache("_v17d_long_nar_cache.pt")
    long = pack["train"]
    short = [
        r
        for r in cache("_v13_nar_teacher_mega_coupled.pt")
        if r["task"].startswith("v13_")
    ]
    clean_names = set(
        json.loads((source.parent / "ar.json").read_text())["semantic_training_tracks"]
    )
    tkv_train = [
        r for r in cache("_v10_nar_teacher_sax_ext.pt") if r["task"] in clean_names
    ]
    assert tkv_train
    best, selected = math.inf, None
    trials = []
    pilot = path.with_suffix(".trial")
    # Store a rolling midpoint and endpoint from an exact 16-step student solve.
    # Match the endpoint using a sampled midpoint velocity as a first-order integral
    # approximation. Renew trajectories after every serialized validation.
    for cycle in range(3):
        if cycle:
            for group in opt.param_groups:
                group["lr"] *= 0.68
        examples = []
        keys = {}
        for records, is_long in ((short, False), (long, True)):
            for idx in random.sample(range(len(records)), min(12, len(records))):
                r = records[idx]
                pref = r["ar_prefix"]
                kv = eval_kv(ar, remap(pref))
                target = r["z0"].cuda().float()
                z = (
                    torch.randn(
                        target.shape,
                        device=D,
                        generator=torch.Generator(device=D).manual_seed(99000 + idx),
                    )
                    if is_long
                    else r["snaps"][0][2].cuda().float()
                )
                snaps = []
                with torch.no_grad():
                    for j in range(16):
                        t = 1 - j / 16
                        v = fit(kv, z, logit_clamped(t))
                        mid = z - v / 32
                        rt = logit_clamped(t - 1 / 32)
                        vel = fit(kv, mid, rt)
                        snaps.append((mid.cpu(), rt, vel.cpu()))
                        z = z - vel / 16
                name = r.get("id", r.get("task"))
                keys[name] = pref
                examples.append((name, snaps, z.cpu(), target.cpu(), r["snaps"]))
        print("Training trajectories ready", cycle + 1, flush=True)
        for step in range(96):
            name, snaps, pred, target, teacher_snaps = random.choice(
                examples[(step % 2) * 12 : (step % 2 + 1) * 12]
            )
            kv = eval_kv(ar, remap(keys[name]))
            state, rt, old = random.choice(snaps)
            estimate = pred.cuda() + old.cuda() - fit(kv, state.cuda(), rt)
            loss = objective(estimate, target.cuda())
            loss.backward()
            # Teacher velocities regularize the local vector field away from the sampled midpoint.
            _, rt, state, vt = random.choice(teacher_snaps)
            (
                0.35 * F.mse_loss(fit(kv, state.cuda().float(), rt), vt.cuda().float())
            ).backward()
            if step % 4 == 0:
                rec = random.choice(tkv_train)
                _, rt, state, vt = random.choice(rec["snaps"])
                kv_teacher = tuple(
                    [t.to(D, H) for t in rec[k]] for k in ("ar_keys", "ar_values")
                )
                (
                    0.3
                    * F.mse_loss(
                        fit(kv_teacher, state.cuda().float(), rt), vt.cuda().float()
                    )
                ).backward()
            torch.nn.utils.clip_grad_norm_(fit.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        fit.save(source, pilot)
        m = evaluate(nar(pilot), suites)
        trials.append(m)
        print("NAR serialized", cycle + 1, m, flush=True)
        score = nar_score(m)
        if score < best:
            best, selected = score, m
            shutil.copyfile(pilot, path)
    pilot.unlink()
    return {"before": before, "selected": selected, "trials": trials}


def fit_on_policy(source, path, remap):
    """Distill Base on the current student's midpoint states, then refit its Q8 readout."""
    from v17e_astra_crystal import features

    ar = load_ar_any_vocab(source, START, device=D)
    suites = validation(ar, remap)
    ta = Yue2ARStudentTorch.from_gguf(BASE, device=D, dtype=H)
    teacher = nar(BASE)
    long = cache("_v17d_long_nar_cache.pt")["train"]
    short = [
        r
        for r in cache("_v13_nar_teacher_mega_coupled.pt")
        if r["task"].startswith("v13_")
    ]
    pilot = path.with_suffix(".trial")
    before = evaluate(nar(source), suites)
    shutil.copyfile(source, path)
    selected, best = before, nar_score(before)
    trials = []

    def consider(label):
        nonlocal best, selected
        m = evaluate(nar(pilot), suites)
        score = nar_score(m)
        trials.append({"stage": label, **m})
        print("Focused reload", label, m, flush=True)
        if score < best:
            shutil.copyfile(pilot, path)
            selected, best = m, score

    # Teacher and student use the same latent state at every sampled time. This
    # avoids interpreting an entire RK2 endpoint error as one midpoint correction.
    for cycle in range(2):
        anchor = path.with_suffix(".anchor")
        shutil.copyfile(path, anchor)
        model = nar(anchor)
        records = []
        gram = torch.zeros(2049, 2049, device=D)
        rhs = torch.zeros(2049, 64, device=D)

        def accumulate(x, y, weight, gram=gram, rhs=rhs):
            gram.addmm_(x.T, x, alpha=weight / len(x))
            rhs.addmm_(x.T, y, alpha=weight / len(x))

        for rows, is_long in ((short, False), (long, True)):
            count = min(len(rows), 32)
            for idx in random.sample(range(len(rows)), count):
                r = rows[idx]
                pref = r["ar_prefix"]
                tk = eval_kv(ta, pref)
                sk = eval_kv(ar, remap(pref))
                target = r["z0"].cuda().float()
                gen = torch.Generator(device=D).manual_seed(99000 + idx)
                z = (
                    torch.randn(target.shape, device=D, generator=gen)
                    if is_long
                    else r["snaps"][0][2].cuda().float()
                )
                feat_sum = 0
                with torch.no_grad():
                    for j in range(16):
                        t = 1 - j / 16
                        rt = logit_clamped(t - 1 / 32)
                        mid = z - model.velocity(*sk, z, logit_clamped(t)) / 32
                        h = features(model, sk, mid, rt)
                        vs = F.linear(h, model.llm2vae_w, model.llm2vae_b).float()
                        x = F.pad(h[0].float(), (0, 1), value=1)
                        feat_sum = feat_sum + x / 16
                        if j % 3 == cycle or j == 15:
                            vt = teacher.velocity(*tk, mid, rt)
                            records.append(
                                (pref, mid.half().cpu(), rt, vt.half().cpu())
                            )
                            accumulate(x, (vt - vs)[0], 0.24)
                        z = z - vs / 16
                    y = (z - target)[0]
                    accumulate(feat_sum, y, 0.5)
                    accumulate(feat_sum.diff(dim=0), y.diff(dim=0), 0.25)
                    if is_long:
                        cut = len(y) // 2
                        accumulate(
                            F.avg_pool1d(feat_sum[cut:].T[None], 9, 1)[0].T,
                            F.avg_pool1d(y[cut:].T[None], 9, 1)[0].T,
                            0.5,
                        )
            print(
                "On-policy teacher targets",
                cycle + 1,
                is_long,
                len(records),
                flush=True,
            )
        gram.diagonal().add_(0.7 * 64)
        delta = torch.linalg.solve(gram, rhs).T
        w0 = array(anchor, WEIGHT)
        b0 = array(anchor, BIAS)
        for scale in (0.35, 0.72, 1.0):
            shutil.copyfile(anchor, pilot)
            patch_gguf_inplace(
                pilot,
                {},
                {
                    WEIGHT: w0 + scale * as_array(delta[:, :-1]),
                    BIAS: b0 + scale * as_array(delta[:, -1]),
                },
            )
            consider(f"cycle {cycle + 1} readout {scale}")
        # Retain the selected readout and fit attention, FFN and position at a
        # lower learning rate. Apply the gradients to velocities at student states.
        shutil.copyfile(path, anchor)
        fit = NarFit(nar(anchor), anchor)
        opt = torch.optim.Adam(
            [
                {"params": [fit.ffn, fit.gauge], "lr": 0.00045},
                {"params": [fit.pos], "lr": 0.00035},
            ]
        )
        for step in range(192):
            pref, mid, rt, vt = random.choice(records)
            sk = eval_kv(ar, remap(pref))
            pred = fit(sk, mid.cuda().float(), rt)
            y = vt.cuda().float()
            late = (pred - y)[:, pred.shape[1] // 2 :]
            loss = (
                F.mse_loss(pred, y)
                + 0.25 * F.mse_loss(pred.diff(dim=1), y.diff(dim=1))
                + 0.5 * F.avg_pool1d(late.transpose(1, 2), 9, 1).square().mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in (63, 191):
                fit.save(anchor, pilot)
                consider(f"cycle {cycle + 1} attention/FFN/position {step + 1}")
        del fit, model, opt, records
        gc.collect()
        torch.cuda.empty_cache()
    pilot.unlink()
    anchor.unlink()
    return {"before": before, "selected": selected, "trials": trials}


def refine_joint(path, remap, history):
    """Fit FFN output-channel scales on matched, open 200-frame prefixes and long tails."""
    ar = load_ar_any_vocab(path, START, device=D)
    suites = validation(ar, remap)
    ta = Yue2ARStudentTorch.from_gguf(BASE, device=D, dtype=H)
    tn = nar(BASE)
    model = nar(path)
    base = path.with_suffix(".joint-base")
    trial = path.with_suffix(".joint-trial")
    shutil.copyfile(path, base)
    fit = NarFit(model, path)
    fit.row_gain = torch.nn.Parameter(torch.ones(28, 2048, device=D))
    fit.gauge.requires_grad_(True)
    # Store token prefixes, not the much larger full attention caches.
    pools = [[], [], []]
    train_long = cache("_v17d_long_nar_cache.pt")["train"]
    source_short = [
        r
        for r in cache("_v13_nar_teacher_mega_coupled.pt")
        if r["task"].startswith("v13_")
    ]
    rows = train_long + random.sample(source_short, 32)
    for j, r in enumerate(rows):
        raw = list(r["ar_prefix"])
        first = next(i for i, x in enumerate(raw) if x >= K_CODEC_OFFSET)
        pref = raw[:first] + [x for x in raw[first:] if x >= K_CODEC_OFFSET][:200]
        tk = eval_kv(ta, pref)
        sk = eval_kv(ar, remap(pref))
        z = torch.randn(
            1,
            200,
            64,
            device=D,
            generator=torch.Generator(device=D).manual_seed(182000 + j),
        )
        yt = solve_ode(tn, tk, z)
        samples = [(0, pref, sk, z, yt)]
        if j % 2 == 0:
            samples.append((1, pref, tk, z, yt))
        if j < len(train_long):
            nz = torch.randn(
                r["z0"].shape,
                device=D,
                generator=torch.Generator(device=D).manual_seed(99000 + j),
            )
            samples.append(
                (2, raw, eval_kv(ar, remap(raw)), nz, r["z0"].cuda().float())
            )
        with torch.no_grad():
            for pool, prefix, kv, state, y in samples:
                snaps = []
                for i in range(16):
                    t = 1 - i / 16
                    mid = state - model.velocity(*kv, state, logit_clamped(t)) / 32
                    rt = logit_clamped(t - 1 / 32)
                    v = model.velocity(*kv, mid, rt)
                    state = state - v / 16
                    if i in (1, 5, 9, 13):
                        snaps.append((mid.half().cpu(), rt, v.half().cpu()))
                pools[pool].append((prefix, snaps, state.cpu(), y.cpu()))
    del tn
    opt = torch.optim.Adam(
        [
            {"params": [fit.row_gain, fit.gauge], "lr": 0.0009},
            {"params": [fit.pos], "lr": 0.0007},
        ]
    )
    best = nar_score(history["selected"])
    for step in range(1, 241):
        opt.zero_grad()
        for pool in (step % 2, 2):
            prefix, snaps, endpoint, target = random.choice(pools[pool])
            x, rt, v = random.choice(snaps)
            kv = eval_kv(ta, prefix) if pool == 1 else eval_kv(ar, remap(prefix))
            dv = fit(kv, x.cuda().float(), rt) - v.cuda().float()
            pred = endpoint.cuda() - dv
            loss = objective(pred, target.cuda()) + 1.8 * dv.square().mean()
            (0.5 * loss).backward()
        torch.nn.utils.clip_grad_norm_([fit.row_gain, fit.gauge, fit.pos], 1.0)
        opt.step()
        if step % 60 == 0:
            fit.save(base, trial)
            m = evaluate(nar(trial), suites)
            history["trials"].append({"stage": f"endpoint row gains {step}", **m})
            print("Joint endpoint reload", step, m, flush=True)
            if nar_score(m) < best:
                best = nar_score(m)
                history["selected"] = m
                shutil.copyfile(trial, path)
    base.unlink()
    trial.unlink()
    return history


def finish_second(bundle, remap, history):
    """Apply the semantic-only margin adjustment and verify the second bundle."""
    torch.manual_seed(17163)
    random.seed(17163)
    path = bundle / FILE
    ar = load_ar_any_vocab(path, START, device=D)
    lessons = vocal_lessons()
    # One tied semantic scale preserves within-position token rankings. Fit it on
    # paired recorded logits, and select the smallest gain that meets the margin.
    scores = []
    for row in lessons[24:]:
        pair = []
        for part in ("pos", "neg"):
            h = ar.forward_hidden(tensor(remap(row[part + "_tokens"])))[
                0, row[part + "_pred_pos"]
            ]
            logits = ar.semantic_logits(h).detach().half()
            pair.append((logits, tensor(row[part + "_target_idx"]).T))
        scores.append(pair)
    gain = torch.nn.Parameter(torch.ones((), device=D))
    opt = torch.optim.Adam([gain], lr=0.0003)
    for _ in range(32):
        pair = random.choice(scores)
        p, n = [
            (lg.float() * gain).log_softmax(-1).gather(1, idx).mean()
            for lg, idx in pair
        ]
        loss = F.relu(1.6 - p + n) + 2 * (gain - 1).square()
        opt.zero_grad()
        loss.backward()
        opt.step()
    gains = np.ones((array(path, HEAD).shape[0], 8), np.float32)
    gains[START : START + 32769] = as_array(gain)
    patch_gguf_inplace(path, {HEAD: gains}, {})
    history["semantic_temperature_gain"] = float(gain.detach())
    del ar, scores, lessons
    history["nar"] = refine_joint(path, remap, history["nar"])
    history["ar"]["reload"] = verify_ar(path, remap)
    history["sha256"] = sha256_file(path)
    dump(bundle / "build_receipt.json", history)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, choices=(1, 2), default=1)
    parser.add_argument("--resume-ar", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(17160 + args.attempt)
    random.seed(17160 + args.attempt)
    torch.set_num_threads(4)
    assert sha256_file(PARENT / FILE) == PARENT_SHA
    work = Path(f"/tmp/v17f-astra-{args.attempt}")
    work.mkdir(exist_ok=True)
    source = work / FILE
    done = work / "bundle"
    if done.exists():
        raise FileExistsError(done)
    remap = remapper()
    if not args.resume_ar:
        shutil.copyfile(PARENT / FILE, source)
        dump(work / "ar.json", fit_ar(source, remap, args.attempt))
    ar = json.loads((work / "ar.json").read_text())
    gc.collect()
    torch.cuda.empty_cache()
    path = work / "candidate.gguf"
    random.seed(17160 + args.attempt)
    torch.manual_seed(17160 + args.attempt)
    history = (
        fit_nar(source, path, remap, args.attempt)
        if args.attempt == 1
        else fit_on_policy(source, path, remap)
    )
    ar["reload"] = verify_ar(path, remap)
    size = path.stat().st_size
    assert size == source.stat().st_size and size / 2**30 <= 0.985
    stage = work / "publishing"
    shutil.copytree(
        PARENT, stage, ignore=shutil.ignore_patterns(FILE, "build_receipt.json")
    )
    path.rename(stage / FILE)
    receipt = {
        "model_id": SLUG,
        "attempt": args.attempt,
        "parent_sha256": PARENT_SHA,
        "sha256": sha256_file(stage / FILE),
        "gguf_bytes": size,
        "gguf_gib": size / 2**30,
        "ar": ar,
        "nar": history,
        "training_device": torch.cuda.get_device_name(),
    }
    if args.attempt == 2:
        receipt = finish_second(stage, remap, receipt)
    dump(stage / "build_receipt.json", receipt)
    stage.rename(done)
    print("Packaged", done, receipt["sha256"], flush=True)


if __name__ == "__main__":
    main()
