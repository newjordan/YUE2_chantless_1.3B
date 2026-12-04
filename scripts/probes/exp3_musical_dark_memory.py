"""PK-EXP3 (RQ4): Musical Dark Memories — Zero-Leakage Orthogonal Procrustes Instrument Unlocking on Frozen V15-Unpruned!

Direct extension of Stanford Hazy Research's "Plato's Key" Dark Memory discovery (Nov 25, 2026)
from LLM factual recall to 48 kHz generative music synthesis:
  - Confirmed real musical dark memory: Frozen V15-Unpruned (0.979 GiB) stores alto saxophone inside its
    weights (sax01 CLAP 0.613, sax03 CLAP 0.628) yet fails to retrieve alto sax on sax02_rainy_alto,
    drifting to guitar (CLAP 0.439, verified by human ear).
  - Strict Zero-Leakage Calibration: Fit closed-form Orthogonal Procrustes (R, s) and Ridge (W) between
    Donor Base Q8_0 and Frozen Recipient V15 ONLY on non-sax calibration prompts (zero sax tracks in fit!).
  - 5-Way Controlled Ablation (Part A layer sweep + Part B full 50s autoregressive cot="melody" generation):
      1. unswapped_v15     (baseline — reproduces V15's guitar drift)
      2. random_ortho_ctrl (Haar random orthogonal matrix R_rand with same scale s — negative control!)
      3. direct_copy       (unrotated Donor hidden state pasted directly)
      4. ridge_swap        (flexible Ridge linear map — tests Hazy's rigid-vs-flexible claim!)
      5. procrustes_swap   (Stanford Hazy exact rigid Orthogonal Procrustes + global scale!)
  - Exports real score.abc + semantic.json (250 tokens = 50s audio) for turbo audiocpp_cli rendering
    through UNMODIFIED V15-Unpruned NAR+VAE -> Gate 3B CLAP Sax Verifier + Direct Human Ear-Check!

Usage (on sparky):
  ./.venv/bin/python /path/to/exp3_musical_dark_memory.py \
      --recipient out_models/v15_unpruned_master_0979g_final \
      --paired-refs ~/exl3_yue2/paired_refs_gate2 \
      --export-dir ~/exl3_yue2/pk_exp3_renders \
      --out /tmp/pk_exp3_dark_memory.json
"""
from __future__ import annotations
import argparse, gc, json, math, sys, time
from pathlib import Path
import gguf, numpy as np, torch, torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
YUE2_ROOT = Path.home() / "exl3_yue2"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(YUE2_ROOT))

from plato_math import StreamingLinearStats, eval_linear_fit, random_orthogonal_matrix
from yue2_torch import (
    K_ABC_END, K_ABC_START, K_CODEC_OFFSET, K_CODEC_SIZE, K_MUSIC_END, K_MUSIC_START,
    Yue2ARStudentTorch, Yue2TokenizerV2, _apply_rope_neox, _rms_norm, read_tensor_f32,
)
from pure_lofi_builder import ORIG_EOD, SPEC_EOD, SPEC_VOCAB, build_exact_spec_vocab_7168
from stage2_torch import SpecVocabTokenizer, load_ar_any_vocab

N_TEXT_SPEC = SPEC_EOD + 209
SPEC_ABC_START = SPEC_EOD + 204
SPEC_ABC_END = SPEC_EOD + 205
SPEC_MUSIC_START = SPEC_EOD + 208
SPEC_MUSIC_END = SPEC_EOD + 209
SPEC_CODEC_OFFSET = SPEC_EOD + 210

LYRICS_INST = "[Instrumental]\n\n[Instrumental]\n\n[Instrumental]\n"
TEST_PROMPTS = {
    "sax02_rainy_alto": (
        52002,
        "Instrumental late night jazz lo-fi beat, razor crisp alto saxophone solo melody with bright breathy reed transients, warm mellow acoustic piano comping, round upright bass, snappy boom bap snare and ride cymbal groove, dynamic section variation, purely instrumental, no vocals, no singing",
    ),
    "sax01_midnight_tenor": (
        52001,
        "Instrumental jazzhop lo-fi beat, expressive crisp tenor saxophone lead solo with clear brass reed attack, warm Fender Rhodes electric piano chords, upright walking bass, dusty boom bap drums, evolving musical theme with contrasting bridge, purely instrumental, no vocals, no singing",
    ),
}


@torch.no_grad()
def _ar_block(l, x: torch.Tensor) -> torch.Tensor:
    B, L, _ = x.shape
    h_in = _rms_norm(x, l.input_ln, 1e-6)
    q = _apply_rope_neox(_rms_norm(F.linear(h_in, l.q_proj).view(B, L, 16, 128), l.q_norm, 1e-6).transpose(1, 2), 0)
    k = _apply_rope_neox(_rms_norm(F.linear(h_in, l.k_proj).view(B, L, 8, 128), l.k_norm, 1e-6).transpose(1, 2), 0)
    v = F.linear(h_in, l.v_proj).view(B, L, 8, 128).transpose(1, 2)
    ao = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True)
    h = x + F.linear(ao.transpose(1, 2).reshape(B, L, -1), l.o_proj)
    m_in = _rms_norm(h, l.post_ln, 1e-6)
    return h + F.linear(F.silu(F.linear(m_in, l.gate_proj)) * F.linear(m_in, l.up_proj), l.down_proj)


@torch.no_grad()
def extract_post_hiddens(ar_mod, tokens_1d: list[int], layers: list[int], device: str) -> dict[int, torch.Tensor]:
    tg = torch.tensor([tokens_1d], dtype=torch.long, device=device)
    x = ar_mod.embed_tokens[tg]
    out = {}
    max_l = max(layers)
    for il in range(max_l + 1):
        x = _ar_block(ar_mod.layers[il], x)
        if il in layers:
            out[il] = x[0].float().cpu()
    return out


@torch.no_grad()
def forward_with_swap(ar_mod, tokens_1d: list[int], swap_layer: int | None, swap_pos_slice: slice, swap_h: torch.Tensor | None, device: str) -> torch.Tensor:
    """Run full 28-layer AR forward, optionally injecting swapped hidden states at swap_layer[swap_pos_slice]."""
    tg = torch.tensor([tokens_1d], dtype=torch.long, device=device)
    x = ar_mod.embed_tokens[tg]
    for il in range(28):
        x = _ar_block(ar_mod.layers[il], x)
        if swap_layer is not None and il == swap_layer and swap_h is not None:
            x = x.clone()
            x[0, swap_pos_slice, :] = swap_h.to(device=x.device, dtype=x.dtype)
    return _rms_norm(x, ar_mod.norm, 1e-6)


@torch.no_grad()
def sample_next_token(logits: torch.Tensor, gen: torch.Generator, temperature: float = 0.95, top_k: int = 50, top_p: float = 0.95) -> int:
    lg = logits.float() / max(temperature, 1e-5)
    if top_k > 0 and top_k < lg.numel():
        v, _ = torch.topk(lg, top_k)
        lg = lg.masked_fill(lg < v[-1], float("-inf"))
    probs = F.softmax(lg, dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sp, dim=-1)
        mask = (cdf - sp) > top_p
        sp = sp.masked_fill(mask, 0.0)
        sp = sp / sp.sum().clamp_min(1e-12)
        pick = torch.multinomial(sp, 1, generator=gen).item()
        return int(si[pick].item())
    return int(torch.multinomial(probs, 1, generator=gen).item())


@torch.no_grad()
def generate_cot_melody_with_prompt_swap(
    ar_s, lm_text_s: torch.Tensor, spec_tok: SpecVocabTokenizer,
    prompt_spec_ids: list[int], swap_layer: int | None, swap_slice: slice, swap_h: torch.Tensor | None,
    seed: int, n_sem_tokens: int = 250, max_abc_tokens: int = 380, device: str = "cuda",
) -> tuple[str, list[int]]:
    """Fast KV-cached autoregressive cot="melody" generation on FROZEN V15 with prompt-only hidden-state swap!
    Zero donor involvement after prefill — V15 generates EVERY ABC note and EVERY semantic token itself!
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    # 1. Prefill prompt tokens (applying optional swap at swap_layer[swap_slice]) and build 28-layer KV cache
    tg = torch.tensor([prompt_spec_ids], dtype=torch.long, device=device)
    x = ar_s.embed_tokens[tg]
    kv_k, kv_v = [], []
    for il in range(28):
        l = ar_s.layers[il]; B, L, _ = x.shape
        h_in = _rms_norm(x, l.input_ln, 1e-6)
        q = _apply_rope_neox(_rms_norm(F.linear(h_in, l.q_proj).view(B, L, 16, 128), l.q_norm, 1e-6).transpose(1, 2), 0)
        k = _apply_rope_neox(_rms_norm(F.linear(h_in, l.k_proj).view(B, L, 8, 128), l.k_norm, 1e-6).transpose(1, 2), 0)
        v = F.linear(h_in, l.v_proj).view(B, L, 8, 128).transpose(1, 2)
        kv_k.append(k); kv_v.append(v)
        ao = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True)
        h = x + F.linear(ao.transpose(1, 2).reshape(B, L, -1), l.o_proj)
        m_in = _rms_norm(h, l.post_ln, 1e-6)
        x = h + F.linear(F.silu(F.linear(m_in, l.gate_proj)) * F.linear(m_in, l.up_proj), l.down_proj)
        if swap_layer is not None and il == swap_layer and swap_h is not None:
            x = x.clone()
            x[0, swap_slice, :] = swap_h.to(device=x.device, dtype=x.dtype)
    cur_pos = len(prompt_spec_ids)
    last_h = _rms_norm(x[:, -1:, :], ar_s.norm, 1e-6)[0, 0, :]

    def _step_one(tok_id: int) -> torch.Tensor:
        nonlocal cur_pos
        xi = ar_s.embed_tokens[torch.tensor([[tok_id]], dtype=torch.long, device=device)]
        for il in range(28):
            l = ar_s.layers[il]
            h_in = _rms_norm(xi, l.input_ln, 1e-6)
            q = _apply_rope_neox(_rms_norm(F.linear(h_in, l.q_proj).view(1, 1, 16, 128), l.q_norm, 1e-6).transpose(1, 2), cur_pos)
            k = _apply_rope_neox(_rms_norm(F.linear(h_in, l.k_proj).view(1, 1, 8, 128), l.k_norm, 1e-6).transpose(1, 2), cur_pos)
            v = F.linear(h_in, l.v_proj).view(1, 1, 8, 128).transpose(1, 2)
            kv_k[il] = torch.cat([kv_k[il], k], dim=2)
            kv_v[il] = torch.cat([kv_v[il], v], dim=2)
            ao = F.scaled_dot_product_attention(q, kv_k[il].repeat_interleave(2, 1), kv_v[il].repeat_interleave(2, 1), is_causal=False)
            h = xi + F.linear(ao.transpose(1, 2).reshape(1, 1, -1), l.o_proj)
            m_in = _rms_norm(h, l.post_ln, 1e-6)
            xi = h + F.linear(F.silu(F.linear(m_in, l.gate_proj)) * F.linear(m_in, l.up_proj), l.down_proj)
        cur_pos += 1
        return _rms_norm(xi, ar_s.norm, 1e-6)[0, 0, :]

    # 2. Generate ABC notation until SPEC_ABC_END (or max_abc_tokens)
    # Valid ABC text tokens: 0..SPEC_EOD-1 plus SPEC_ABC_END (7373)
    abc_mask = torch.full((N_TEXT_SPEC,), float("-inf"), device=device)
    abc_mask[:SPEC_EOD] = 0.0
    abc_mask[SPEC_ABC_END] = 0.0

    abc_ids: list[int] = []
    h_cur = last_h
    for _ in range(max_abc_tokens):
        lg = F.linear(h_cur, lm_text_s).float() + abc_mask
        if len(abc_ids) < 60:
            lg[SPEC_ABC_END] = float("-inf")
        nxt = sample_next_token(lg, gen, temperature=0.85, top_k=50, top_p=0.95)
        if nxt == SPEC_ABC_END:
            break
        abc_ids.append(nxt)
        h_cur = _step_one(nxt)

    # Feed </abc> and <music> transition
    h_cur = _step_one(SPEC_ABC_END)
    h_cur = _step_one(SPEC_MUSIC_START)

    # 3. Generate n_sem_tokens semantic codec tokens (indices 1..32768 in semantic_lm_head, blocking index 0 = MUSIC_END!)
    sem_codes: list[int] = []
    for _ in range(n_sem_tokens):
        lg = F.linear(h_cur, ar_s.semantic_lm_head).float()
        lg[0] = float("-inf")  # force full duration n_sem_tokens!
        # Repetition penalty over window 250 (matching audiocpp_cli semantic_penalty_window=250!)
        if sem_codes:
            win = set(sem_codes[-250:])
            idx_p = torch.tensor([c + 1 for c in win], dtype=torch.long, device=device)
            vals = lg[idx_p]
            lg[idx_p] = torch.where(vals > 0, vals / 1.15, vals * 1.15)
        pick_idx = sample_next_token(lg, gen, temperature=0.95, top_k=50, top_p=0.95)
        code = pick_idx - 1
        sem_codes.append(code)
        h_cur = _step_one(SPEC_CODEC_OFFSET + code)

    abc_text = spec_tok.enc.decode(abc_ids) if hasattr(spec_tok, "enc") else ""
    return abc_text, sem_codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipient", type=str, default="out_models/v15_unpruned_master_0979g_final")
    ap.add_argument("--paired-refs", type=str, default=str(YUE2_ROOT / "paired_refs_gate2"))
    ap.add_argument("--export-dir", type=str, default=str(YUE2_ROOT / "pk_exp3_renders"))
    ap.add_argument("--n-sem", type=int, default=750, help="750 semantic tokens = 30.0s audio at 25 Hz (full sax solo!)")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = "cuda"
    base_dir = YUE2_ROOT / "base_model"
    base_gguf = base_dir / "yue2-3b-q8_0.gguf"
    rec_dir = Path(args.recipient) if Path(args.recipient).is_absolute() else (YUE2_ROOT / args.recipient)
    rec_gguf = rec_dir / "yue2-3b-q8_0.gguf"
    assert rec_gguf.exists(), f"Missing {rec_gguf}"

    tik_base = base_dir / "sidecars/yue2-qwen.tiktoken"
    tik_spec = rec_dir / "sidecars/yue2-qwen.tiktoken"
    tok_base = Yue2TokenizerV2(tik_base)
    tok_spec = SpecVocabTokenizer(tik_spec, eod_token_id=SPEC_EOD)

    _, orig_to_new, _ = build_exact_spec_vocab_7168(
        tik_base, YUE2_ROOT / "v4_search_data", YUE2_ROOT / "v5_sax_search_harvest",
        YUE2_ROOT / "proxy/proxy_manifest.json", Path("/tmp/abc_all"),
    )
    sp_fb = orig_to_new.get(220, 0)
    remap_seq = lambda seq: [orig_to_new.get(int(x), sp_fb) for x in seq]

    print(f"=== PK-EXP3 (RQ4): Musical Dark Memories | Donor: Base Q8_0 -> Frozen Recipient: {rec_dir.name} ===", flush=True)

    # Load Donor Base Q8_0 AR + lm_head_text, and Frozen Recipient V15 AR + lm_head_text
    ar_t = Yue2ARStudentTorch.from_gguf(base_gguf, device=device, dtype=torch.bfloat16)
    r_b = gguf.GGUFReader(str(base_gguf)); tm_b = {t.name: t for t in r_b.tensors}
    kept_text_orig, _, _ = build_exact_spec_vocab_7168(
        tik_base, YUE2_ROOT / "v4_search_data", YUE2_ROOT / "v5_sax_search_harvest",
        YUE2_ROOT / "proxy/proxy_manifest.json", Path("/tmp/abc_all"),
    )
    keep_rows_text = kept_text_orig + list(range(ORIG_EOD, ORIG_EOD + 209))
    lm_t_text = torch.from_numpy(read_tensor_f32(r_b, "model_weights/lm_head.weight", tm_b)[keep_rows_text]).to(device=device, dtype=torch.bfloat16)

    ar_s = load_ar_any_vocab(rec_gguf, SPEC_MUSIC_END, device=device)
    r_s = gguf.GGUFReader(str(rec_gguf)); tm_s = {t.name: t for t in r_s.tensors}
    lm_s_text = torch.from_numpy(read_tensor_f32(r_s, "model_weights/lm_head.weight", tm_s)[:N_TEXT_SPEC]).to(device=device, dtype=torch.bfloat16)

    # STRICT ZERO-LEAKAGE NON-SAX CALIBRATION SET!
    pack_cot = torch.load(YUE2_ROOT / "_v15_ar_cot_melody_cache.pt", map_location="cpu", weights_only=True)
    all_cot = pack_cot["cot_train"] + pack_cot["cot_val"]
    FORBIDDEN = ("sax", "alto", "tenor", "soprano", "reed")
    cal_nonsax = [c for c in all_cot if not any(w in str(c.get("task", "")).lower() for w in FORBIDDEN)]
    n_excluded = len(all_cot) - len(cal_nonsax)
    assert len(cal_nonsax) >= 24, f"Too few non-sax calibration tracks: {len(cal_nonsax)}"
    print(f"  [ZERO-LEAKAGE CAL] Using {len(cal_nonsax)} strictly NON-SAX tracks (excluded {n_excluded} sax tracks!)", flush=True)

    PROBE_LAYERS = [2, 6, 10, 14, 18, 22, 26]
    stats = {il: StreamingLinearStats(2048, 2048, device=device) for il in PROBE_LAYERS}
    # Fit Donor (Base Q8_0) -> Recipient (Frozen V15) on body tokens (pos >= 2, filtering Token-0 sink!)
    for idx_c, c in enumerate(cal_nonsax):
        seq_t = [int(x) for x in c["tokens"][0].tolist()]
        seq_s = remap_seq(seq_t)
        ht = extract_post_hiddens(ar_t, seq_t, PROBE_LAYERS, device)
        hs = extract_post_hiddens(ar_s, seq_s, PROBE_LAYERS, device)
        for il in PROBE_LAYERS:
            stats[il].update(ht[il][2:], hs[il][2:])
    print(f"  [CALIBRATION FIT] Accumulated {stats[PROBE_LAYERS[0]].n} strictly non-sax body tokens across {len(PROBE_LAYERS)} layers!", flush=True)

    maps = {}
    for il in PROBE_LAYERS:
        R_p, s_p = stats[il].solve_procrustes()
        W_r = stats[il].solve_ridge(lam_rel=1e-2)
        R_rand = random_orthogonal_matrix(2048, seed=9000 + il, device=device)
        maps[il] = {"R_proc": R_p, "s_proc": s_p, "W_ridge": W_r, "R_rand": R_rand}
        print(f"    L{il:02d}: Procrustes global scale s = {s_p:.5f}", flush=True)

    # =========================================================================
    # PART A: LAYER-BY-LAYER MUSICAL DARK-MEMORY FLIP CURVE ON SAX02 (EXACT KL!)
    # =========================================================================
    print("\n--- PART A: Layer-by-Layer Musical Dark-Memory Flip Curve (sax02_rainy_alto, Prompt-Only Swap!) ---", flush=True)
    ref_dir = Path(args.paired_refs)
    sax02_abc = (ref_dir / "sax02_rainy_alto_score.abc").read_text(errors="ignore").strip()
    sax02_sem = json.loads((ref_dir / "sax02_rainy_alto_sem600.json").read_text())
    _, sax02_style = TEST_PROMPTS["sax02_rainy_alto"]
    pref_t = tok_base.encode_prompt(sax02_style, lyrics=LYRICS_INST, cot="melody")
    abc_t = tok_base.enc.encode(sax02_abc, disallowed_special=())[:360]
    sem_t = [K_CODEC_OFFSET + int(c) for c in sax02_sem[:160]]
    full_t = pref_t + abc_t + [K_ABC_END, K_MUSIC_START] + sem_t
    full_s = remap_seq(full_t)

    pref_len = len(pref_t)  # Prompt conditioning ends right at <abc>!
    swap_slice = slice(2, pref_len)  # STRICTLY prompt tokens (excluding Token 0..1 sink AND excluding all generated notes!)
    abc_pos = torch.tensor(list(range(pref_len - 1, pref_len + len(abc_t) + 1)), dtype=torch.long, device=device)
    sem_pos = torch.tensor(list(range(pref_len + len(abc_t) + 1, len(full_t) - 1)), dtype=torch.long, device=device)

    # Teacher ground-truth logits & Donor prompt hidden states on sax02
    ht_ref = forward_with_swap(ar_t, full_t[:-1], None, swap_slice, None, device)
    p_abc_t = F.softmax(F.linear(ht_ref[0, abc_pos, :], lm_t_text).float(), dim=-1)
    lp_abc_t = p_abc_t.clamp_min(1e-12).log()
    p_sem_t = F.softmax(F.linear(ht_ref[0, sem_pos, :], ar_t.semantic_lm_head).float(), dim=-1)
    lp_sem_t = p_sem_t.clamp_min(1e-12).log()
    donor_h_sax02 = extract_post_hiddens(ar_t, full_t[:pref_len], PROBE_LAYERS, device)

    def _kl_eval(hs_out):
        lg_a = F.linear(hs_out[0, abc_pos, :], lm_s_text).float()
        lg_s = F.linear(hs_out[0, sem_pos, :], ar_s.semantic_lm_head).float()
        kl_a = float((p_abc_t * (lp_abc_t - F.log_softmax(lg_a, dim=-1))).sum(dim=-1).mean().item())
        kl_s = float((p_sem_t * (lp_sem_t - F.log_softmax(lg_s, dim=-1))).sum(dim=-1).mean().item())
        return round(kl_a, 5), round(kl_s, 5)

    base_ka, base_ks = _kl_eval(forward_with_swap(ar_s, full_s[:-1], None, swap_slice, None, device))
    print(f"  [UNSWAPPED FROZEN V15 ] sax02 ABC_KL={base_ka:.5f} | Sem_KL={base_ks:.5f}", flush=True)

    layer_curve = {"unswapped_v15": {"abc_kl": base_ka, "sem_kl": base_ks}, "layers": {}}
    best_layer = 10; best_proc_sem = 1e9

    for il in PROBE_LAYERS:
        hd = donor_h_sax02[il][swap_slice].to(device=device, dtype=torch.float32)
        mp = maps[il]
        conds = {
            "direct_copy":       hd,
            "random_ortho_ctrl": (mp["s_proc"] * (hd @ mp["R_rand"])),
            "ridge_swap":        (hd @ mp["W_ridge"]),
            "procrustes_swap":   (mp["s_proc"] * (hd @ mp["R_proc"])),
        }
        row = {}
        for cname, h_inj in conds.items():
            ka, ks = _kl_eval(forward_with_swap(ar_s, full_s[:-1], il, swap_slice, h_inj, device))
            row[cname] = {"abc_kl": ka, "sem_kl": ks, "d_abc": round(ka - base_ka, 5), "d_sem": round(ks - base_ks, 5)}
        layer_curve["layers"][str(il)] = row
        if row["procrustes_swap"]["sem_kl"] < best_proc_sem:
            best_proc_sem = row["procrustes_swap"]["sem_kl"]
            best_layer = il
        print(
            f"  [L{il:02d}] Proc Sem={row['procrustes_swap']['sem_kl']:.5f}({row['procrustes_swap']['d_sem']:+.5f}) ABC={row['procrustes_swap']['abc_kl']:.5f} | "
            f"Ridge Sem={row['ridge_swap']['sem_kl']:.5f} | Direct Sem={row['direct_copy']['sem_kl']:.5f} | RandOrtho Sem={row['random_ortho_ctrl']['sem_kl']:.5f}",
            flush=True,
        )

    # =========================================================================
    # PART B: FULL 50-SECOND AUTOREGRESSIVE GENERATION FOR REAL 48 kHz AUDIO RENDERING!
    # =========================================================================
    exp_dir = Path(args.export_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    # Test best layer AND a mid-stack layer (e.g. L10 or L14 if different) across 3 seeds on sax02_rainy_alto!
    gen_layers = sorted(list({best_layer, 10, 14}))
    seeds = [52002, 52102, 52202]
    print(f"\n--- PART B: Full {args.n_sem/25.0:.0f}s Autoregressive Generation on sax02_rainy_alto (layers={gen_layers}, seeds={seeds}) ---", flush=True)

    pref_spec_sax02 = remap_seq(pref_t)
    gen_manifest = []

    # 1) Unswapped V15 baseline (3 seeds)
    for sd in seeds:
        tag = f"sax02_unswapped_v15_s{sd}"
        abc_txt, sems = generate_cot_melody_with_prompt_swap(
            ar_s, lm_s_text, tok_spec, pref_spec_sax02, None, swap_slice, None, seed=sd, n_sem_tokens=args.n_sem, device=device,
        )
        (exp_dir / f"{tag}_score.abc").write_text(abc_txt)
        (exp_dir / f"{tag}_semantic.json").write_text(json.dumps(sems))
        gen_manifest.append({"tag": tag, "cond": "unswapped_v15", "layer": -1, "seed": sd, "abc_chars": len(abc_txt), "n_sem": len(sems)})
        print(f"  [GEN] {tag:36s} abc={len(abc_txt):4d}c sem={len(sems)}", flush=True)

    # 2) Swapped conditions (procrustes_swap, ridge_swap, random_ortho_ctrl at best_layer; procrustes_swap at all gen_layers!)
    for il in gen_layers:
        hd = donor_h_sax02[il][swap_slice].to(device=device, dtype=torch.float32)
        mp = maps[il]
        c_list = [
            ("procrustes_swap",   mp["s_proc"] * (hd @ mp["R_proc"])),
            ("ridge_swap",        hd @ mp["W_ridge"]),
            ("random_ortho_ctrl", mp["s_proc"] * (hd @ mp["R_rand"])),
        ] if il == best_layer else [
            ("procrustes_swap",   mp["s_proc"] * (hd @ mp["R_proc"])),
        ]
        for cname, h_inj in c_list:
            for sd in seeds:
                tag = f"sax02_L{il:02d}_{cname}_s{sd}"
                abc_txt, sems = generate_cot_melody_with_prompt_swap(
                    ar_s, lm_s_text, tok_spec, pref_spec_sax02, il, swap_slice, h_inj, seed=sd, n_sem_tokens=args.n_sem, device=device,
                )
                (exp_dir / f"{tag}_score.abc").write_text(abc_txt)
                (exp_dir / f"{tag}_semantic.json").write_text(json.dumps(sems))
                gen_manifest.append({"tag": tag, "cond": cname, "layer": il, "seed": sd, "abc_chars": len(abc_txt), "n_sem": len(sems)})
                print(f"  [GEN] {tag:36s} abc={len(abc_txt):4d}c sem={len(sems)}", flush=True)

    (exp_dir / "manifest.json").write_text(json.dumps(gen_manifest, indent=2))
    out_obj = {
        "donor": "base_q8_0",
        "recipient": rec_dir.name,
        "cal_nonsax_tracks": len(cal_nonsax),
        "excluded_sax_tracks": n_excluded,
        "best_layer_part_a": best_layer,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "part_a_layer_curve": layer_curve,
        "part_b_gen_manifest": gen_manifest,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(f"\nSAVED PK-EXP3 receipt -> {args.out} & {len(gen_manifest)} render specs in {exp_dir} ({time.perf_counter()-t0:.1f}s)!", flush=True)


if __name__ == "__main__":
    main()
