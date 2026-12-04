"""Fit AR L12–27 on sparky and verify the serialized GGUF before private export.

The global final norm is shared with the NAR. Only AR-specific tensors may
change. Prefix cache keys are complete token sequences, including the prompt.
"""

import argparse
import hashlib
import json
import random
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F
import v6_7_rule_of_3_modulate as old
from pure_lofi_builder import _scale_w
from torch.utils.checkpoint import checkpoint
from v17_plato_master import PLATO_KV_LAYERS, _ar_layer_fwd, _plato_kv_loss

v = old.v
SLUG = "v6_8_body_modulate_brush"
LAYERS = range(12, 28)
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
NORM = {
    "input_ln": "input_layernorm",
    "post_ln": "post_attention_layernorm",
    "q_norm": "self_attn.q_norm",
    "k_norm": "self_attn.k_norm",
}
TAPS = set(PLATO_KV_LAYERS).intersection(LAYERS)
assert TAPS == {14, 21, 27}


class Body:
    def __init__(self, ar):
        self.ar = ar
        self.prefix_cache = {}
        self.scale = {}
        self.norm = {}
        for i in LAYERS:
            layer = ar.layers[i]
            for name in PROJ:
                rows, cols = getattr(layer, name).shape
                self.scale[i, name] = torch.nn.Parameter(torch.ones(rows, cols // 256, device=v.D))
            for name in NORM:
                self.norm[i, name] = torch.nn.Parameter(getattr(layer, name).detach().float().clone())

    @torch.no_grad()
    def prefix(self, seq):
        key = tuple(seq)
        if key not in self.prefix_cache:
            x = self.ar.embed_tokens[v.tensor(seq)]
            for layer in self.ar.layers[:12]:
                x = layer(x)
            self.prefix_cache[key] = x.cpu()
        return self.prefix_cache[key].to(v.D)

    def forward(self, seq, model=None, kvpos=None):
        x = self.prefix(seq)
        taps = {}
        ar = self.ar if model is None else model
        for i in LAYERS:
            layer = ar.layers[i]

            # Recompute the scaled weights inside the checkpoint. Retaining
            # all 16 layers' scaled weights defeats activation checkpointing.
            def block(x, i=i, layer=layer):
                if model is None:
                    norm = [self.norm[i, n] for n in NORM]
                    weights = [_scale_w(getattr(layer, n), self.scale[i, n]) for n in PROJ]
                else:
                    norm = [getattr(layer, n) for n in NORM]
                    weights = [getattr(layer, n) for n in PROJ]
                if kvpos is not None and i in TAPS:
                    h = v._rms_norm(x[0, kvpos], norm[0].to(x.dtype), 1e-6)
                    kv = tuple(F.linear(h, w).float() for w in weights[1:3])
                else:
                    kv = ()
                return (_ar_layer_fwd(i, x, *norm, *weights), *kv)

            if model is None and torch.is_grad_enabled():
                x, *kv = checkpoint(block, x, use_reentrant=False, preserve_rng_state=False)
            else:
                x, *kv = block(x)
            if kv:
                taps[i] = tuple(kv)
        return v._rms_norm(x, ar.norm, 1e-6)[0], taps

    def export(self, path, strength):
        arr = v.prior.as_array
        scales, norms = {}, {}
        for i in LAYERS:
            prefix = f"model_weights/model.layers.{i}."
            for name in PROJ:
                group = "self_attn" if name in PROJ[:4] else "mlp"
                scales[prefix + group + "." + name + ".weight"] = 1 + strength * (
                    arr(self.scale[i, name]) - 1
                )
            for name, dest in NORM.items():
                orig = arr(getattr(self.ar.layers[i], name))
                norms[prefix + dest + ".weight"] = orig + strength * (arr(self.norm[i, name]) - orig)
        shutil.copyfile(old.PARENT, path)
        v.patch_gguf_inplace(path, scales, norms)
        return set(scales) | set(norms)


def abc_pairs(records, tokenizer, rng, remap, modes_per_start):
    pairs = []
    for track, row in records.items():
        if not row.get("abc"):
            continue
        txt = (v.ROOT / row["abc"]).read_text()
        if len(txt) > 3200:
            continue
        key, header, bars, valid = old.phrases(txt)
        prompt = tokenizer.encode_prompt(row["style"], lyrics=row["lyrics"], cot="melody")
        encode = lambda s: tokenizer.enc.encode(s, disallowed_special=())
        for span in (1, 2, 4):
            eligible = [
                j
                for j in range(len(bars) - span + 1)
                if all(valid[j : j + span])
                and sum(p is not None for b in bars[j : j + span] for p, _, _ in old.events(b, key))
                >= 2
            ]
            if not eligible:
                continue
            starts = {j for j in eligible if bars[j : j + span] == bars[j + span : j + 2 * span]}
            starts.add(rng.choice(eligible))
            for j in sorted(starts):
                a = bars[j : j + span]
                # Keep a real lead-in aligned on a four-bar voice-group boundary.
                lead = header + "% verse\n" + old.voice_group(bars[: j - j % 4])
                for mode in rng.sample(old.MODES, modes_per_start):
                    b = old.transpose(a, key, mode)
                    if a == b:
                        continue
                    arms = []
                    for third in (b, a):
                        text = lead + old.voice_group(a + a + third)
                        matches = list(re.finditer(r"(?m)^V: Ins\n([^\n]+)", text[len(lead) :]))
                        ranges = [
                            (len(lead) + m.start(1) + bar.start(), len(lead) + m.start(1) + bar.end())
                            for m in matches
                            for bar in re.finditer(r"[^|]+", m[1])
                        ]
                        # Split before the third statement identically on both branches.
                        start, end = ranges[2 * span][0], ranges[-1][1]
                        before = prompt + encode(text[:start])
                        body = encode(text[start:end])
                        ends = np.cumsum(
                            [len(tokenizer.enc.decode_single_token_bytes(t)) for t in body]
                        )
                        pitched = set()
                        for s, e in ranges[2 * span :]:
                            for note in old.NOTE.finditer(text[s:e]):
                                if note[2] != "z":
                                    pitched.update(
                                        range(s - start + note.start(), s - start + note.start(4))
                                    )
                        positions = [
                            len(before) + i
                            for i, (s, e) in enumerate(zip([0, *ends[:-1]], ends))
                            if any(c in pitched for c in range(s, e))
                        ]
                        ids = remap(before + body)
                        arms.append(
                            (ids[:-1], torch.tensor(positions) - 1, torch.tensor(ids)[positions])
                        )
                    if all(len(side[1]) for side in arms):
                        assert arms[0][0][: len(before)] == arms[1][0][: len(before)]
                        pairs.append((track, str(mode), tuple(a), arms))
    return pairs


def audio_data(rows, rng, tokenizer, remap, segments, denied):
    minute = v.cache("_v64_60s_nar_cache.pt")["train"]
    prefixes = {r["id"]: r["ar_prefix"] for r in minute}
    for r in v.cache("_v17d_long_ar_cache.pt")["train"]:
        key = re.sub(r"^(v4_|v5_|v15_)", "", r["id"]).removesuffix("_art")
        prefixes.setdefault(key, r["tokens"].flatten().tolist())
    audio = {}
    repeats = []
    for key in old.read(old.INPUTS / "train-scores.json"):
        row = rows[key]
        codes = old.read(v.ROOT / row["sem"])
        assert (
            hashlib.sha256(json.dumps(codes, separators=(",", ":")).encode()).hexdigest()
            == row["token_digest"]
        )
        codes = [v.K_CODEC_OFFSET + t for t in codes[:1450]]
        pref = tokenizer.encode_prompt(row["style"], lyrics=row["lyrics"], cot="off")
        if key in prefixes:
            raw = list(prefixes[key])
            cut = next(i for i, t in enumerate(raw) if t >= v.K_CODEC_OFFSET)
            k = min(len(raw) - cut, len(codes))
            assert raw[cut : cut + k] == codes[:k]
            pref = raw[:cut]
        ids = remap(pref + codes)
        cut = len(pref)
        audio[key] = (ids, cut)
        if len(codes) < 300 or row["bleed"]:
            continue
        for length in rng.sample(range(48, min(180, (len(codes) - 1) // 3) + 1), 3):
            start = rng.randint(max(0, 200 - 2 * length), len(codes) - 3 * length)
            a = ids[cut + start : cut + start + length]
            b = ids[cut + start + 2 * length : cut + start + 3 * length]
            prefix = ids[: cut + start] + a + a
            assert prefix[-2 * length : -length] == prefix[-length:]
            different = [j for j in range(length) if a[j] != b[j] and b[j] - v.START not in denied]
            if different:
                p = torch.tensor(different)
                repeats.append(
                    [
                        (prefix + third[:-1], len(prefix) - 1 + p, torch.tensor(third)[p] - v.START)
                        for third in (b, a)
                    ]
                )
    ranked = np.array([[r["clap_margin"], r["drum_flow"], -r["tap_crest_db"]] for r in segments])
    med = np.median(ranked, axis=0)

    def examples(mask, positive):
        out = []
        for row in (r for r, keep in zip(segments, mask) if keep):
            ids, cut = audio[row["track"]]
            pos = [
                p
                for p in range(cut + max(200, row["start"]), min(len(ids), cut + row["end"]))
                if not positive or ids[p] - v.START not in denied
            ]
            if pos:
                p = torch.tensor(pos)
                out.append((ids[: pos[-1]], p - 1, torch.tensor(ids)[p] - v.START))
        return out

    high = examples((ranked > med).all(1), True)
    low = examples((ranked < med).all(1), False)
    assert high and low and repeats
    return (
        repeats,
        high,
        low,
        {
            "segments": len(segments),
            "high": len(high),
            "low": len(low),
            "medians": med.tolist(),
            "repeat_pairs": len(repeats),
            "full_length_tracks": sum(len(ids) - cut == 1450 for ids, cut in audio.values()),
        },
    )


def logp(body, side, head, model=None):
    seq, pos, y = side
    h, _ = body.forward(seq, model)
    lp = F.linear(h[pos], head).float().log_softmax(-1)
    return lp.gather(1, y.to(v.D)[:, None]).flatten()


@torch.no_grad()
def guards(body, remap):
    north = v.load_ar_any_vocab(v.NORTH, v.START, device=v.D).requires_grad_(False)
    result = {}
    cot = v.cache("_v18_ar_cot_eos_cache.pt")
    long = v.cache("_v17d_long_ar_cache.pt")
    for split in ("train", "val"):
        opens, abcs = [], []
        for r in long[split]:
            raw = r["tokens"].flatten()
            pos = (raw >= v.K_CODEC_OFFSET).nonzero().flatten()[:200] - 1
            if len(pos) == 200:
                seq = remap(raw[: pos[-1] + 1])
                opens.append((seq, pos, north.forward_hidden(v.tensor(seq))[0, pos].cpu()))
        for r in cot["cot_" + split]:
            p = torch.cat([r["abc_pos"][::3], r["eos_pos"]])
            seq = remap(r["tokens"].flatten()[: int(p.max()) + 1])
            h, _ = body.forward(seq, body.ar)
            true = int(r["eos_top_i"][0, 0]) == v.SPEC_ABC_END and float(r["eos_top_p"][0, 0]) >= 0.9
            abcs.append((seq, p, h[p].cpu(), true))
        result[split] = opens, abcs
    # Cache long-horizon reference K/V independently of the NAR validation suite.
    kv = []
    for r in v.cache("_v64_60s_nar_cache.pt")["train"]:
        seq = remap(r["ar_prefix"])
        p = torch.linspace(2, len(seq) - 1, 96).long()
        _, taps = body.forward(seq, body.ar, p)
        kv.append((seq, p, {i: tuple(x.cpu() for x in pair) for i, pair in taps.items()}))
    return result, kv


@torch.no_grad()
def decoder_guards(ar, path, remap):
    nar = v.nar(path).requires_grad_(False)
    short = v.prior.validation(ar, remap)["short"]
    mse = np.mean([(v.solve_ode(nar, kv, z) - y).square().mean().item() for kv, z, y in short])
    val = [
        (v.eval_kv(ar, remap(r["ar_prefix"])), r["z1"].to(v.D).float(), r["z0"].to(v.D).float())
        for r in v.cache("_v64_60s_nar_cache.pt")["val"]
    ]
    return float(mse), v.minute_metrics(nar, val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempt", type=int, choices=(1, 2), required=True)
    args = ap.parse_args()
    slug = SLUG + ("_a2" if args.attempt == 2 else "")
    out = old.PARENT.parent.parent / slug
    if out.exists():
        raise FileExistsError(out)
    assert v.sha256_file(old.PARENT) == old.PARENT_SHA and v.sha256_file(v.NORTH) == v.NORTH_SHA
    assert v.check_bytes(old.PARENT) == 2207
    seed = 6800 + args.attempt
    torch.manual_seed(seed)
    rng = random.Random(seed)
    remap = v.v63.remapper()
    tokenizer = old.Yue2TokenizerV2(old.TIK)
    rows = old.read(old.INPUTS / "manifest.json")
    excluded = set(old.read(old.INPUTS / "held-styles.json"))
    assert all(r["style"].strip().casefold() not in excluded for r in rows.values())
    pairs = abc_pairs(rows, tokenizer, rng, remap, 3)
    held_ids = {r["task"] for r in v.cache("_v18_ar_cot_eos_cache.pt")["cot_val"]}
    assert held_ids.isdisjoint(rows)
    harvest = v.ROOT / "v15_cot_melody_harvest"
    held = {
        r["task"]: {**r, "abc": str(harvest / r["abc_file"])}
        for r in old.read(harvest / "harvest_manifest.json")
        if r["task"] in held_ids
    }
    seen = {p[2] for p in pairs}
    held_pairs = [
        p for p in abc_pairs(held, tokenizer, random.Random(6800), remap, 2) if p[2] not in seen
    ]
    # Deterministic, track-stratified subset after excluding every training motif.
    held_pairs = [
        p
        for k in sorted(held)
        for p in random.Random(6800).sample(
            [r for r in held_pairs if r[0] == k], min(12, sum(r[0] == k for r in held_pairs))
        )
    ]
    assert len(pairs) > 851 and held_pairs
    lessons = v.vocal_lessons()
    denied = {
        int(t) for r in lessons if "vocal_bleed" in r["failed_detectors"] for t in r["neg_target_idx"]
    }
    assert len(denied) == 6929
    segfile = v.ROOT / "v68_inputs/segments.json"
    repeats, high, low, stats = audio_data(rows, rng, tokenizer, remap, old.read(segfile), denied)
    held_tasks = {r["task"] for r in lessons[:24]}
    vocals = {"train": [], "val": []}
    for row in lessons:
        split = "val" if row["task"] in held_tasks else "train"
        sides = []
        for side in ("pos", "neg"):
            p, y = (torch.tensor(row[side + k]) for k in ("_pred_pos", "_target_idx"))
            if split == "train":
                mask = torch.tensor([(int(t) in denied) == (side == "neg") for t in y])
                p, y = p[mask], y[mask]
            sides.append((remap(row[side + "_tokens"]), p, y))
        if all(len(s[1]) for s in sides):
            vocals[split].append(sides)
    print("inputs", len(pairs), len(held_pairs), stats, flush=True)
    ar = v.load_ar_any_vocab(old.PARENT, v.START, device=v.D).requires_grad_(False)
    body = Body(ar)
    full = torch.as_tensor(v.array(old.PARENT, v.HEAD), device=v.D, dtype=v.H)
    north_head = torch.as_tensor(v.array(v.NORTH, v.HEAD), device=v.D, dtype=v.H)
    text, sem = full[: v.START], ar.semantic_lm_head
    anchor, kvs = guards(body, remap)

    def anchor_logits(record, model, opening, sample=False):
        seq, p, h = record[:3]
        if sample and opening:
            ix = torch.randperm(len(p))[:48]
            p, h = p[ix], h[ix]
        cur, _ = body.forward(seq, model)
        return F.linear(cur[p], full if opening else text), F.linear(
            h.to(v.D), north_head if opening else text
        )

    @torch.no_grad()
    def measure(model):
        opens, abcs = anchor["val"]
        opening = [v.kl(*anchor_logits(r, model, True)).item() for r in opens]
        eos, body_kl = [], []
        for r in abcs:
            cur, ref = anchor_logits(r, model, False)
            body_kl.append(v.kl(cur[:-1], ref[:-1]).item())
            eos.append(cur[-1].float().softmax(-1)[v.SPEC_ABC_END].item())

        def margin(pair, head):
            return (
                logp(body, pair[0], head, model).mean() - logp(body, pair[1], head, model).mean()
            ).item()

        return {
            "open_kl": float(np.mean(opening)),
            "open_kl_per_track": opening,
            "abc_body_kl": float(np.mean(body_kl)),
            "abc_eos_all": eos,
            "abc_eos_pMin": min(p for p, r in zip(eos, abcs) if r[3]),
            "abc_3rd_mod_margin": float(np.mean([margin(p[3], text) for p in held_pairs])),
            "vocal_margin": float(np.mean([margin(p, sem) for p in vocals["val"]])),
        }

    before = measure(ar)
    print("parent", before, flush=True)
    focused = args.attempt == 2
    opt = torch.optim.Adam(
        [
            {"params": list(body.scale.values()), "lr": 0.0020},
            {"params": list(body.norm.values()), "lr": 0.00065},
        ]
    )
    steps = 256 if args.attempt == 1 else 384
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00012)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        kind = step % 8
        if focused and step % 16 == 14:
            kind = 5  # Additional training on an audited brush/harmony transition.
        if kind in (0, 2, 4, 6):
            pair = rng.choice(pairs)[3]
            pos, neg = [logp(body, s, text) for s in pair]
            loss = 0.5 * F.softplus(0.5 - pos.mean() + neg.mean()) - 0.18 * pos.mean()
            loss -= 0.45 * torch.log1p(-neg.exp().clamp(max=0.99999)).mean()
            # Distill A1 and A2 on the same lead prefix to preserve copy-on-two.
            seq, p, _ = pair[0]
            common = next(
                (i for i, (a, b) in enumerate(zip(seq, pair[1][0])) if a != b), int(p.min()) + 1
            )
            # Compare the two next-token logits at their first pitched divergence.
            if (
                focused
                and common < min(len(seq), len(pair[1][0]))
                and all((s[1] == common - 1).any() for s in pair)
            ):
                h, _ = body.forward(seq[:common])
                choices = [s[0][common] for s in pair]
                lp = F.linear(h[-1], text[choices]).float()
                loss += 0.7 * F.softplus(0.7 - lp[0] + lp[1])
            sub = torch.arange(max(0, common - 64), common - 1, 3)
            if len(sub):
                h, _ = body.forward(seq[:common], ar)
                cur, _ = body.forward(seq[:common])
                loss += 6 * v.kl(cur[sub] @ text.T, h[sub] @ text.T)
        elif kind in (1, 5):
            pair = rng.choice(repeats) if kind == 1 else (rng.choice(high), rng.choice(low))
            with torch.no_grad():
                ref = [logp(body, s, sem, ar).mean() for s in pair]
            pos, neg = [logp(body, s, sem) for s in pair]
            loss = F.softplus(0.4 - (pos.mean() - ref[0]) + (neg.mean() - ref[1])) - 0.15 * pos.mean()
            if focused:
                seq, where, _ = pair[0]
                # Guard the preceding semantic history, including the first
                # two copies, against a generic preference for different codes.
                boundary = int(where.min())
                sub = torch.arange(max(0, boundary - 96), boundary, 4)
                teacher, _ = body.forward(seq[:boundary], ar)
                student, _ = body.forward(seq[:boundary])
                loss += 10 * v.kl(student[sub] @ sem.T, teacher[sub] @ sem.T)
                if kind == 5:
                    loss -= 0.55 * pos.mean()
            if kind == 1:
                loss -= 0.5 * torch.log1p(-neg.exp().clamp(max=0.99999)).mean()
        elif kind == 3:
            pos, neg = [logp(body, s, sem).mean() for s in rng.choice(vocals["train"])]
            loss = F.softplus(2 - pos + neg)
        else:
            seq, p, ref = rng.choice(kvs)
            _, kv = body.forward(seq, kvpos=p)
            loss = 50 * _plato_kv_loss(kv, ref, v.D)
        loss.backward()
        opening = step % 2 == 0
        r = rng.choice(anchor["train"][0 if opening else 1])
        cur, ref = anchor_logits(r, None, opening, True)
        guard_loss = (65 if opening else 28) * v.kl(cur, ref)
        if not opening:
            guard_loss += 12 * v.kl(cur[-1:], ref[-1:])
            if r[3]:
                guard_loss -= 0.65 * cur[-1].float().log_softmax(-1)[v.SPEC_ABC_END]
        guard_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(body.scale.values()) + list(body.norm.values()), 1.5, error_if_nonfinite=True
        )
        opt.step()
        schedule.step()
        if (step + 1) % 32 == 0:
            print("step", step + 1, "loss", loss.item(), "guard", guard_loss.item(), flush=True)
    del opt
    trials = []
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".v68-") as tmp:
        stage = Path(tmp) / slug
        stage.mkdir()
        path = stage / v.FILE
        for strength in (1.0, 0.65, 0.4, 0.25, 0.15, 0.08):
            allowed = body.export(path, strength)
            current = v.load_ar_any_vocab(path, v.START, device=v.D).requires_grad_(False)
            result = measure(current)
            result.update(strength=strength)
            trials.append(result)
            print("reload", result, flush=True)
            if (
                result["open_kl"] <= 0.015
                and result["abc_body_kl"] <= 0.015
                and result["abc_eos_pMin"] >= 0.98
            ):
                short, minute = decoder_guards(current, path, remap)
                result.update(short_200=short, minute=minute)
                print("decoder", short, minute, flush=True)
                if short <= 0.0525 and minute["tail_40_60_lp"] <= 0.007:
                    break
            del current
            v.collect()
        else:
            raise RuntimeError(f"No reload passed opening and decoder locks: {trials}")
        zeros = v.check_bytes(path)
        parent, child = [gguf.GGUFReader(str(p)) for p in (old.PARENT, path)]
        changed = []
        for a, b in zip(parent.tensors, child.tensors, strict=True):
            assert a.name == b.name
            if not np.array_equal(a.data, b.data):
                assert a.name in allowed, a.name
                changed.append(a.name)
        assert all(
            any(f".{i}." in n and f".{proj}.weight" in n for n in changed)
            for i in LAYERS
            for proj in PROJ
        )
        rec = {
            "slug": slug,
            "attempt": args.attempt,
            "seed": seed,
            "steps": steps,
            "status": "private_candidate",
            "sha256": v.sha256_file(path),
            "parent_sha256": old.PARENT_SHA,
            "size_bytes": path.stat().st_size,
            "changed_tensors": changed,
            "shared_final_norm_frozen": True,
            "s2_zero_rows": zeros,
            "pos_0_201_exact": True,
            "denied_codes": len(denied),
            "parent": before,
            "reload": result,
            "trials": trials,
            "abc_pairs": len(pairs),
            "abc_held_pairs": len(held_pairs),
            "held_tracks": sorted({p[0] for p in held_pairs}),
            "modes": dict(Counter(p[1] for p in pairs)),
            "brush": stats,
            "segments_sha256": v.sha256_file(segfile),
        }
        for file in ("sidecars", "yue2-vae-f16.gguf"):
            source = old.PARENT.parent / file
            (shutil.copytree if source.is_dir() else shutil.copyfile)(source, stage / file)
        v.write_json(stage / "build_receipt.json", rec)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
        print("export", out, rec["sha256"], flush=True)


if __name__ == "__main__":
    main()
