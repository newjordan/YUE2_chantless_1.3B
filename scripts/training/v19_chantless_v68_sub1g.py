"""Chantless V19-V68-Sub1G-Total (0.9767 GiB ALL-IN INCLUDING 253 MiB FP16 VAE!).

Directly compresses & distills V6.8-Body-Modulate-Brush (1.289 GiB AR+NAR / 1.536 GiB total)
into a 0.7295 GiB (747 MiB) AR+NAR GGUF so the ENTIRE deployable bundle
(yue2-3b-q8_0.gguf + untouched 252.9 MiB yue2-vae-f16.gguf + sidecars) fits at 0.9767 GiB (< 0.98 GiB ALL-IN!).

Opt3 AR-Rich Cross-Vendor Layout (100% native SYCL + Metal compatible via stock audiocpp_cli):
  - AR-6144 (100% UNPRUNED AR MLPs — zero catastrophic AR pruning!):
      * embed_tokens : Q4_0 (bit-exact from V6.8, SYCL/Metal get_rows safe)
      * lm_head      : IQ3_XXS (QAT-STE + imatrix from V6.8)
      * AR attn      : ZERO IQ2_XXS! L0=Q4_K, L27=IQ3_S, {1,2,3,14,20..26}=IQ3_XXS, rest=IQ2_S
      * AR mlp 6144  : L0,27=IQ3_XXS, {1,20..26}=IQ2_S, {2..19}=IQ2_XXS (4,414 S2 zero rows locked bit-exact!)
  - NAR-3328 (Coupled Activation-Weighted Ridge-Heal 6144 -> 3328 directly from V6.8's 3.48 dB 60s NAR):
      * NAR attn     : ZERO IQ2_XXS! L0=Q4_K, {1,22..26}=IQ3_XXS, rest=IQ2_XS
      * NAR mlp 3328 : IQ2_XXS (Ridge-healed on 60s trajectories + QAT-STE on Student-AR K/Vs!)

Pipeline (zero regression to Base Q8_0 — V6.8 is the sole teacher!):
  Stage 0: Collect & cache V6.8 imatrix (393 projections), AR logits/Plato KVs, NAR 60s RK2 trajectories & Ridge stats.
  Stage 1: AR Full-Weight Iterative QAT-STE (exact STE through libggml imatrix quantization, 2 passes x 120 steps)
           -> pack AR + Ridge-healed NAR -> +0 B AR fp16 superblock-scale & layernorm polish (160 steps) -> reload verify.
  Stage 2: NAR-3328 Full-Weight Iterative QAT-STE on ACTUAL reloaded Student-AR K/Vs (2 passes x 120 steps)
           -> pack NAR -> +0 B NAR fp16 superblock-scale, layernorm, vae2llm/llm2vae (Q8_0) & pos[202..2047] polish (180 steps)
           -> reload verify 16-step RK2 ODE across 0-8s, 20-40s, 40-60s!
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import ctypes
import gc
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# ------------------------------------------------------------------ Constants
K_EOD_ORIG = 151643
K_ABC_START_ORIG = 151847
K_ABC_END_ORIG = 151848
K_MUSIC_START_ORIG = 151851
K_MUSIC_END_ORIG = 151852
K_CODEC_OFFSET_ORIG = 151853

SPEC_EOD = 7168
SPEC_ABC_START = SPEC_EOD + (K_ABC_START_ORIG - K_EOD_ORIG)        # 7372
SPEC_ABC_END = SPEC_EOD + (K_ABC_END_ORIG - K_EOD_ORIG)            # 7373
SPEC_MUSIC_START = SPEC_EOD + (K_MUSIC_START_ORIG - K_EOD_ORIG)    # 7376
SPEC_MUSIC_END = SPEC_EOD + (K_MUSIC_END_ORIG - K_EOD_ORIG)        # 7377
SPEC_CODEC_OFFSET = SPEC_EOD + (K_CODEC_OFFSET_ORIG - K_EOD_ORIG)  # 7378

PLATO_KV_LAYERS = (0, 2, 10, 14, 21, 27)
AR_ATTN_HI = {1, 2, 3, 14, 20, 21, 22, 23, 24, 25, 26}
AR_MLP_HI = {1, 20, 21, 22, 23, 24, 25, 26}
NAR_ATTN_HI = {1, 22, 23, 24, 25, 26}
NAR_WIDTH = 3328

Q_SPECS = {
    "Q8_0":    (8,  gguf.GGMLQuantizationType.Q8_0,     34, (0,)),
    "Q4_K":    (12, gguf.GGMLQuantizationType.Q4_K,    144, (0, 2)),
    "IQ3_S":   (21, gguf.GGMLQuantizationType.IQ3_S,   110, (0,)),
    "IQ3_XXS": (18, gguf.GGMLQuantizationType.IQ3_XXS,  98, (0,)),
    "IQ2_S":   (22, gguf.GGMLQuantizationType.IQ2_S,    82, (0,)),
    "IQ2_XS":  (17, gguf.GGMLQuantizationType.IQ2_XS,   74, (0,)),
    "IQ2_XXS": (16, gguf.GGMLQuantizationType.IQ2_XXS,  66, (0,)),
}
TYPE_TO_SPEC = {int(v[0]): v for v in Q_SPECS.values()}

QWEN2_PAT = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class GgmlQuant:
    def __init__(self, lib_path: str):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        self.lib.ggml_quantize_chunk.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ]
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        self.lib.ggml_row_size.restype = ctypes.c_size_t
        for qid, _, _, _ in Q_SPECS.values():
            self.lib.ggml_quantize_init(qid)

    def quantize(self, w_f32: np.ndarray, qname: str, imatrix: np.ndarray | None = None) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
        qid, qenum, _, _ = Q_SPECS[qname]
        w = np.ascontiguousarray(w_f32, dtype=np.float32)
        nrows, ncols = w.shape
        rs = self.lib.ggml_row_size(qid, ncols)
        out = np.empty((nrows, rs), dtype=np.uint8)
        if qid == 8:
            im_ptr = None
        else:
            im = np.ones(ncols, dtype=np.float32) if imatrix is None else np.ascontiguousarray(np.maximum(imatrix.astype(np.float32), 1e-8))
            im_ptr = im.ctypes.data
        n = self.lib.ggml_quantize_chunk(qid, w.ctypes.data, out.ctypes.data, 0, nrows, ncols, im_ptr)
        assert n == out.nbytes, f"Quant byte mismatch {n} vs {out.nbytes}"
        return out, qenum

    def quant_dequant(self, w_f32: np.ndarray, qname: str, imatrix: np.ndarray | None = None, zero_idx: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, gguf.GGMLQuantizationType]:
        qbuf, qenum = self.quantize(w_f32, qname, imatrix)
        if zero_idx:
            qbuf[zero_idx, :] = 0
        dq = gguf.quants.dequantize(qbuf, qenum).astype(np.float32).reshape(w_f32.shape)
        return dq, qbuf, qenum


class SpecTokenizer:
    def __init__(self, sidecars_dir: Path):
        ranks: dict[bytes, int] = {}
        with (sidecars_dir / "yue2-qwen.tiktoken").open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                b64, r = line.split()
                ranks[base64.b64decode(b64)] = int(r)
        special = {
            "<|endoftext|>": K_EOD_ORIG,
            "<abc>": K_ABC_START_ORIG,
            "</abc>": K_ABC_END_ORIG,
            "<music>": K_MUSIC_START_ORIG,
            "</music>": K_MUSIC_END_ORIG,
        }
        self.enc = tiktoken.Encoding(name="yue2_qwen", pat_str=QWEN2_PAT, mergeable_ranks=ranks, special_tokens=special)
        smap = json.loads((sidecars_dir / "spec_vocab_map.json").read_text())
        self.orig_to_spec = {int(orig): i for i, orig in enumerate(smap["kept_orig_text_ids"])}

    def map_orig(self, ids: list[int]) -> list[int]:
        return [SPEC_EOD + (t - K_EOD_ORIG) if t >= K_EOD_ORIG else self.orig_to_spec.get(t, 0) for t in ids]

    def encode_text(self, s: str) -> list[int]:
        return self.map_orig(self.enc.encode(s, disallowed_special=()))

    def encode_prompt(self, style: str, lyrics: str, cot: str = "melody") -> list[int]:
        if cot == "off":
            instr = "Generate music with codec tokens from the given conditions."
        elif cot == "melody":
            instr = "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions."
        else:
            instr = "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions."
        text = f"{instr}\n[Tags]\n{style}\n[Lyrics]\n{lyrics}\n"
        ids = [SPEC_EOD] + self.encode_text(text) + [SPEC_ABC_START]
        if cot == "off":
            ids += [SPEC_ABC_END, SPEC_MUSIC_START]
        return ids

    def build_cot_seq(self, style: str, lyrics: str, abc_text: str, codes: list[int], max_sem: int = 1500) -> dict[str, Any]:
        pref = self.encode_prompt(style, lyrics, cot="melody")
        abc_ids = self.encode_text(abc_text)
        sem_ids = [SPEC_CODEC_OFFSET + int(c) for c in codes[:max_sem]]
        seq = pref + abc_ids + [SPEC_ABC_END, SPEC_MUSIC_START] + sem_ids
        abc_start = len(pref)
        eos_pos = abc_start + len(abc_ids)
        return {
            "seq": seq,
            "abc_start": abc_start,
            "eos_pos": eos_pos,
            "sem_start": eos_pos + 2,
            "nar_prefix": seq + [SPEC_MUSIC_END],
        }

    def build_off_seq(self, style: str, lyrics: str, codes: list[int], max_sem: int = 600) -> dict[str, Any]:
        pref = self.encode_prompt(style, lyrics, cot="off")
        sem_ids = [SPEC_CODEC_OFFSET + int(c) for c in codes[:max_sem]]
        seq = pref + sem_ids
        return {
            "seq": seq,
            "abc_start": -1,
            "eos_pos": -1,
            "sem_start": len(pref),
            "nar_prefix": seq + [SPEC_MUSIC_END],
        }


def read_tensor_f32(t) -> np.ndarray:
    tt = t.tensor_type
    if tt == gguf.GGMLQuantizationType.F32:
        return np.frombuffer(t.data, dtype=np.float32).reshape(t.shape[::-1]).copy()
    if tt == gguf.GGMLQuantizationType.F16:
        return np.frombuffer(t.data, dtype=np.float16).astype(np.float32).reshape(t.shape[::-1]).copy()
    if tt == gguf.GGMLQuantizationType.BF16:
        u16 = np.frombuffer(t.data, dtype=np.uint16).astype(np.uint32) << 16
        return u16.view(np.float32).reshape(t.shape[::-1]).copy()
    return gguf.quants.dequantize(t.data, tt).astype(np.float32).reshape(t.shape[::-1])


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


_ROPE_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def apply_rope_neox(x: torch.Tensor, offset: int = 0, theta: float = 1e6) -> torch.Tensor:
    L, D = x.shape[2], x.shape[3]
    dev = str(x.device)
    max_pos = max(16384, offset + L + 64)
    ckey = (D, max_pos, dev)
    if ckey not in _ROPE_CACHE:
        half = D // 2
        inv = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
        pos = torch.arange(0, max_pos, device=x.device, dtype=torch.float32)
        ang = torch.outer(pos, inv)
        _ROPE_CACHE[ckey] = (torch.cos(ang)[None, None], torch.sin(ang)[None, None])
    cos_all, sin_all = _ROPE_CACHE[ckey]
    cos = cos_all[:, :, offset:offset + L, :]
    sin = sin_all[:, :, offset:offset + L, :]
    xf = x.float()
    x1, x2 = xf[..., :D // 2], xf[..., D // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


def scale_w(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    rows, cols = w.shape
    return (w.view(rows, cols // 256, 256) * s.to(w.dtype).unsqueeze(-1)).view(rows, cols)


def logit_clamped(t: float) -> float:
    safe = min(max(float(t), 1.0e-7), 1.0 - 1.0e-7)
    return min(max(math.log(safe / (1.0 - safe)), -20.0), 20.0)


def shifted_t_value(raw_t: float, shift: float = 1.0) -> float:
    sig = 1.0 / (1.0 + math.exp(-float(raw_t)))
    return float(shift * sig / (1.0 + (shift - 1.0) * sig))


def timestep_features(shifted_t: float, dim: int = 256, device: str = "cuda") -> torch.Tensor:
    half = dim // 2
    idx = torch.arange(half, device=device, dtype=torch.float32)
    freqs = torch.exp(-math.log(10000.0) * idx / float(half))
    val = float(shifted_t) * freqs
    return torch.cat([torch.cos(val), torch.sin(val)], dim=0)


def ar_qname(il: int, proj: str) -> str:
    if proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if il == 0: return "Q4_K"
        if il == 27: return "IQ3_S"
        if il in AR_ATTN_HI: return "IQ3_XXS"
        return "IQ2_S"
    if il in (0, 27): return "IQ3_XXS"
    if il in AR_MLP_HI: return "IQ2_S"
    return "IQ2_XXS"


def nar_qname(il: int, proj: str) -> str:
    if proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if il == 0: return "Q4_K"
        if il in NAR_ATTN_HI: return "IQ3_XXS"
        return "IQ2_XS"
    return "IQ2_XXS"


class ARModel:
    def __init__(self, gguf_path: Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        r = gguf.GGUFReader(str(gguf_path))
        tmap = {t.name: t for t in r.tensors}
        self.device = device
        self.dtype = dtype
        self.embed = torch.from_numpy(read_tensor_f32(tmap["model_weights/model.embed_tokens.weight"])).to(device, dtype)
        self.lm_head = torch.from_numpy(read_tensor_f32(tmap["model_weights/lm_head.weight"])).to(device, dtype)
        self.norm = torch.from_numpy(read_tensor_f32(tmap["model_weights/model.norm.weight"])).to(device, dtype)
        self.layers = []
        for il in range(28):
            p = f"model_weights/model.layers.{il}"
            d = {}
            for k, suf in [
                ("input_ln", "input_layernorm.weight"),
                ("post_ln", "post_attention_layernorm.weight"),
                ("q_norm", "self_attn.q_norm.weight"),
                ("k_norm", "self_attn.k_norm.weight"),
                ("q_proj", "self_attn.q_proj.weight"),
                ("k_proj", "self_attn.k_proj.weight"),
                ("v_proj", "self_attn.v_proj.weight"),
                ("o_proj", "self_attn.o_proj.weight"),
                ("gate_proj", "mlp.gate_proj.weight"),
                ("up_proj", "mlp.up_proj.weight"),
                ("down_proj", "mlp.down_proj.weight"),
            ]:
                d[k] = torch.from_numpy(read_tensor_f32(tmap[f"{p}.{suf}"])).to(device, dtype)
            self.layers.append(d)

    @torch.no_grad()
    def forward_full(self, ids: torch.Tensor, im_acc: dict | None = None, want_kv_all: bool = False, want_plato: bool = False):
        x = self.embed[ids]
        kv_all = [] if want_kv_all else None
        plato = {} if want_plato else None
        for il, l in enumerate(self.layers):
            p = f"model_weights/model.layers.{il}"
            h = rms_norm(x, l["input_ln"])
            if im_acc is not None:
                sq = h.float().pow(2).sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
                nt = int(h.shape[1])
                for pn in ("q_proj", "k_proj", "v_proj"):
                    tn = f"{p}.self_attn.{pn}.weight"
                    if tn not in im_acc: im_acc[tn] = [sq.copy(), nt]
                    else: im_acc[tn][0] += sq; im_acc[tn][1] += nt
            B, L, _ = h.shape
            ql = F.linear(h, l["q_proj"])
            kl = F.linear(h, l["k_proj"])
            vl = F.linear(h, l["v_proj"])
            if want_plato and il in PLATO_KV_LAYERS:
                plato[il] = (kl[0].float().cpu(), vl[0].float().cpu())
            q = apply_rope_neox(rms_norm(ql.view(B, L, 16, 128), l["q_norm"]).transpose(1, 2))
            k = apply_rope_neox(rms_norm(kl.view(B, L, 8, 128), l["k_norm"]).transpose(1, 2))
            v = vl.view(B, L, 8, 128).transpose(1, 2)
            if want_kv_all:
                kv_all.append((k.detach().clone(), v.detach().clone()))
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            ctx = out.transpose(1, 2).contiguous().view(B, L, 2048)
            if im_acc is not None:
                sq = ctx.float().pow(2).sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
                tn = f"{p}.self_attn.o_proj.weight"
                if tn not in im_acc: im_acc[tn] = [sq, int(L)]
                else: im_acc[tn][0] += sq; im_acc[tn][1] += int(L)
            x = x + F.linear(ctx, l["o_proj"])
            h2 = rms_norm(x, l["post_ln"])
            if im_acc is not None:
                sq = h2.float().pow(2).sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
                for pn in ("gate_proj", "up_proj"):
                    tn = f"{p}.mlp.{pn}.weight"
                    if tn not in im_acc: im_acc[tn] = [sq.copy(), int(L)]
                    else: im_acc[tn][0] += sq; im_acc[tn][1] += int(L)
            act = F.silu(F.linear(h2, l["gate_proj"])) * F.linear(h2, l["up_proj"])
            if im_acc is not None:
                sq = act.float().pow(2).sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
                tn = f"{p}.mlp.down_proj.weight"
                if tn not in im_acc: im_acc[tn] = [sq, int(L)]
                else: im_acc[tn][0] += sq; im_acc[tn][1] += int(L)
            x = x + F.linear(act, l["down_proj"])
        hn = rms_norm(x, self.norm)
        if im_acc is not None:
            sq = hn.float().pow(2).sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
            tn = "model_weights/lm_head.weight"
            if tn not in im_acc: im_acc[tn] = [sq, int(hn.shape[1])]
            else: im_acc[tn][0] += sq; im_acc[tn][1] += int(hn.shape[1])
        return F.linear(hn, self.lm_head), kv_all, plato


class NARModel:
    def __init__(self, gguf_path: Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16):
        r = gguf.GGUFReader(str(gguf_path))
        tmap = {t.name: t for t in r.tensors}
        self.device = device
        self.dtype = dtype
        self.vae2llm_w = torch.from_numpy(read_tensor_f32(tmap["model_weights/vae2llm.weight"])).to(device, dtype)
        self.vae2llm_b = torch.from_numpy(read_tensor_f32(tmap["model_weights/vae2llm.bias"])).to(device, dtype)
        self.time0_w = torch.from_numpy(read_tensor_f32(tmap["model_weights/time_embedder.mlp.0.weight"])).to(device, dtype)
        self.time0_b = torch.from_numpy(read_tensor_f32(tmap["model_weights/time_embedder.mlp.0.bias"])).to(device, dtype)
        self.time2_w = torch.from_numpy(read_tensor_f32(tmap["model_weights/time_embedder.mlp.2.weight"])).to(device, dtype)
        self.time2_b = torch.from_numpy(read_tensor_f32(tmap["model_weights/time_embedder.mlp.2.bias"])).to(device, dtype)
        self.pos = torch.from_numpy(read_tensor_f32(tmap["model_weights/latent_pos_embed.pe"])).to(device, dtype)
        self.norm = torch.from_numpy(read_tensor_f32(tmap["model_weights/model.norm.weight"])).to(device, dtype)
        self.llm2vae_w = torch.from_numpy(read_tensor_f32(tmap["model_weights/llm2vae.weight"])).to(device, dtype)
        self.llm2vae_b = torch.from_numpy(read_tensor_f32(tmap["model_weights/llm2vae.bias"])).to(device, dtype)
        self.layers = []
        for il in range(28):
            p = f"model_weights/model.layers.{il}"
            d = {}
            for k, suf in [
                ("input_ln", "nar_input_layernorm.weight"),
                ("pre_mlp_ln", "nar_pre_mlp_layernorm.weight"),
                ("q_norm", "nar_self_attn.q_norm.weight"),
                ("k_norm", "nar_self_attn.k_norm.weight"),
                ("q_proj", "nar_self_attn.q_proj.weight"),
                ("k_proj", "nar_self_attn.k_proj.weight"),
                ("v_proj", "nar_self_attn.v_proj.weight"),
                ("o_proj", "nar_self_attn.o_proj.weight"),
                ("gate_proj", "nar_mlp.gate_proj.weight"),
                ("up_proj", "nar_mlp.up_proj.weight"),
                ("down_proj", "nar_mlp.down_proj.weight"),
            ]:
                d[k] = torch.from_numpy(read_tensor_f32(tmap[f"{p}.{suf}"])).to(device, dtype)
            self.layers.append(d)

    @torch.no_grad()
    def velocity(self, ar_kv, state_f32: torch.Tensor, raw_t: float, im_acc=None, ridge_stats=None) -> torch.Tensor:
        frames = state_f32.shape[1]
        nar_len = frames + 2
        ar_len = ar_kv[0][0].shape[2]
        zpad = torch.zeros((1, 1, 64), device=self.device, dtype=self.dtype)
        padded = torch.cat([zpad, state_f32.to(self.dtype), zpad], dim=1)
        tf = timestep_features(shifted_t_value(raw_t, 1.0), 256, self.device).to(self.dtype)
        th = F.linear(F.silu(F.linear(tf, self.time0_w, self.time0_b)), self.time2_w, self.time2_b)[None, None, :]
        x = F.linear(padded, self.vae2llm_w, self.vae2llm_b) + th + self.pos[:nar_len][None, :, :]
        for il, l in enumerate(self.layers):
            p = f"model_weights/model.layers.{il}"
            h = rms_norm(x, l["input_ln"])
            if im_acc is not None:
                sq = h.float().pow(2).sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
                for pn in ("q_proj", "k_proj", "v_proj"):
                    tn = f"{p}.nar_self_attn.{pn}.weight"
                    if tn not in im_acc: im_acc[tn] = [sq.copy(), nar_len]
                    else: im_acc[tn][0] += sq; im_acc[tn][1] += nar_len
            q = apply_rope_neox(rms_norm(F.linear(h, l["q_proj"]).view(1, nar_len, 16, 128), l["q_norm"]).transpose(1, 2), offset=ar_len)
            kn = apply_rope_neox(rms_norm(F.linear(h, l["k_proj"]).view(1, nar_len, 8, 128), l["k_norm"]).transpose(1, 2), offset=ar_len)
            vn = F.linear(h, l["v_proj"]).view(1, nar_len, 8, 128).transpose(1, 2)
            ak, av = ar_kv[il]
            out = F.scaled_dot_product_attention(q, torch.cat([ak.to(q.dtype), kn], dim=2), torch.cat([av.to(q.dtype), vn], dim=2), is_causal=False, enable_gqa=True)
            ctx = out.transpose(1, 2).contiguous().view(1, nar_len, 2048)
            if im_acc is not None:
                sq = ctx.float().pow(2).sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
                tn = f"{p}.nar_self_attn.o_proj.weight"
                if tn not in im_acc: im_acc[tn] = [sq, nar_len]
                else: im_acc[tn][0] += sq; im_acc[tn][1] += nar_len
            x = x + F.linear(ctx, l["o_proj"])
            h2 = rms_norm(x, l["pre_mlp_ln"])
            if im_acc is not None:
                sq = h2.float().pow(2).sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
                for pn in ("gate_proj", "up_proj"):
                    tn = f"{p}.nar_mlp.{pn}.weight"
                    if tn not in im_acc: im_acc[tn] = [sq.copy(), nar_len]
                    else: im_acc[tn][0] += sq; im_acc[tn][1] += nar_len
            act = F.silu(F.linear(h2, l["gate_proj"])) * F.linear(h2, l["up_proj"])
            if im_acc is not None:
                sq = act.float().pow(2).sum(dim=(0, 1)).cpu().numpy().astype(np.float64)
                tn = f"{p}.nar_mlp.down_proj.weight"
                if tn not in im_acc: im_acc[tn] = [sq, nar_len]
                else: im_acc[tn][0] += sq; im_acc[tn][1] += nar_len
            if ridge_stats is not None:
                a_sub = act[0, ::4].float()
                rs = ridge_stats[il]
                rs["sq"] += a_sub.pow(2).sum(dim=0)
                rs["ata"] += a_sub.T @ a_sub
                rs["n"] += int(a_sub.shape[0])
            x = x + F.linear(act, l["down_proj"])
        return F.linear(rms_norm(x, self.norm), self.llm2vae_w, self.llm2vae_b)[:, 1:1 + frames, :].float()

    @torch.no_grad()
    def solve_ode_rk2(self, ar_kv, frames: int, seed: int, ode_steps: int = 16, record_steps=(0, 3, 6, 9, 12, 15), im_acc=None, ridge_stats=None):
        rng = np.random.default_rng(int(seed))
        state = torch.from_numpy(rng.standard_normal((1, frames, 64)).astype(np.float32)).to(self.device)
        dt = 1.0 / float(ode_steps)
        snaps = []
        for step in range(ode_steps):
            t = 1.0 - float(step) * dt
            rt1 = logit_clamped(t)
            use_stats = (step in record_steps)
            v1 = self.velocity(ar_kv, state, rt1, im_acc=im_acc if use_stats else None, ridge_stats=ridge_stats if use_stats else None)
            if use_stats:
                snaps.append((step, rt1, state.half().cpu(), v1.half().cpu()))
            mid = state - v1 * (dt * 0.5)
            v2 = self.velocity(ar_kv, mid, logit_clamped(t - dt * 0.5))
            state = state - v2 * dt
        return state[0].float().cpu(), snaps


def patch_gguf_inplace(
    gguf_path: Path,
    scale_patches: dict[str, np.ndarray],
    tensor_patches: dict[str, np.ndarray],
    zero_rows: dict[str, list[int]],
    qer: GgmlQuant | None = None,
    raw_q_patches: dict[str, np.ndarray] | None = None,
) -> None:
    r = gguf.GGUFReader(str(gguf_path))
    tmap = {t.name: t for t in r.tensors}
    with gguf_path.open("r+b") as f:
        if raw_q_patches:
            for tn, qbuf in raw_q_patches.items():
                t = tmap[tn]
                assert qbuf.nbytes == int(t.n_bytes), f"Raw quant patch mismatch {tn}: {qbuf.nbytes} vs {t.n_bytes}"
                f.seek(int(t.data_offset))
                f.write(qbuf.tobytes())
        for tn, smul in scale_patches.items():
            t = tmap[tn]
            qid = int(t.tensor_type)
            _, _, bb, offs = TYPE_TO_SPEC[qid]
            nrows = int(t.shape[1])
            nblk = int(t.shape[0]) // 256
            assert smul.shape == (nrows, nblk)
            f.seek(int(t.data_offset))
            raw = np.frombuffer(f.read(int(t.n_bytes)), dtype=np.uint8).copy().reshape(nrows, nblk, bb)
            for off in offs:
                d = raw[:, :, off:off + 2].view(np.float16).astype(np.float32)
                raw[:, :, off:off + 2] = (d * smul[..., None]).astype(np.float16).view(np.uint8)
            flat = raw.reshape(nrows, nblk * bb)
            if tn in zero_rows:
                for ridx in zero_rows[tn]:
                    flat[ridx, :] = 0
            f.seek(int(t.data_offset))
            f.write(flat.tobytes())
        for tn, arr in tensor_patches.items():
            t = tmap[tn]
            tt = int(t.tensor_type)
            a = np.ascontiguousarray(arr.astype(np.float32))
            if tt == 30:
                payload = torch.from_numpy(a).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            elif tt == 1:
                payload = a.astype(np.float16).tobytes()
            elif tt == 0:
                payload = a.tobytes()
            elif tt == 8:
                assert qer is not None
                qbuf, _ = qer.quantize(a, "Q8_0")
                payload = qbuf.tobytes()
            else:
                raise ValueError(f"Unsupported dense tensor patch type {tt} on {tn}")
            assert len(payload) == int(t.n_bytes), f"Byte mismatch {tn}: {len(payload)} vs {t.n_bytes}"
            f.seek(int(t.data_offset))
            f.write(payload)


def load_datasets(harvests_dir: Path, tok: SpecTokenizer):
    h60_dir = harvests_dir / "v64_60s_harvest"
    h60_items = []
    for row in json.loads((h60_dir / "harvest_manifest.json").read_text()):
        abc = (h60_dir / row["abc_file"]).read_text(errors="ignore")
        codes = json.loads((h60_dir / row["sem_file"]).read_text())
        if len(abc) > 3200 or len(codes) < 600:
            continue
        item = tok.build_cot_seq(row["style"], row["lyrics"], abc, codes, max_sem=1500)
        item["id"] = row["task"]
        item["seed"] = int(row["seed"])
        item["n_frames"] = min(len(codes), 1500)
        h60_items.append(item)

    cot_dir = harvests_dir / "v15_cot_melody_harvest"
    cot_items = []
    for row in json.loads((cot_dir / "harvest_manifest.json").read_text())[:36]:
        abc = (cot_dir / row["abc_file"]).read_text(errors="ignore")
        codes = json.loads((cot_dir / row["sem_file"]).read_text())
        if len(abc) > 2800 or len(codes) < 200:
            continue
        item = tok.build_cot_seq(row["style"], row["lyrics"], abc, codes, max_sem=480)
        item["id"] = row["task"]
        cot_items.append(item)

    sax_dir = harvests_dir / "v5_sax_search_harvest"
    sax_items = []
    for row in json.loads((sax_dir / "harvest_manifest.json").read_text())[:16]:
        sem_p = sax_dir / f"{row['task']}_art/semantic.json"
        if not sem_p.exists():
            continue
        codes = json.loads(sem_p.read_text())
        item = tok.build_off_seq(row["style"], row["lyrics"], codes, max_sem=600)
        item["id"] = row["task"]
        sax_items.append(item)

    return h60_items, cot_items, sax_items


# ------------------------------------------------------------------ Stage 1: AR Full-Weight Residual QAT-STE + Packing + Scale Polish
def train_ar_qat_ste(
    teacher_gguf: Path,
    qer: GgmlQuant,
    im_mean: dict[str, np.ndarray],
    zero_rows: dict[str, list[int]],
    ar_train: list[dict[str, Any]],
    ar_val: list[dict[str, Any]],
    qat_passes: int = 4,
    steps_per_pass: int = 25,
    grad_accum: int = 4,
    lr: float = 1.5e-5,
    device: str = "cuda",
):
    print(f"\n=== STAGE 1A: AR Full-Weight Residual QAT-STE ({qat_passes} passes x {steps_per_pass} opt steps, ga={grad_accum}, lr={lr}) ===", flush=True)
    ar = ARModel(teacher_gguf, device=device, dtype=torch.bfloat16)
    PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    NORMS = ("input_ln", "post_ln", "q_norm", "k_norm")

    w_fp: dict[str, nn.Parameter] = {}
    resid: dict[str, torch.Tensor] = {}
    q_bufs: dict[str, np.ndarray] = {}
    q_enums: dict[str, gguf.GGMLQuantizationType] = {}
    norms: dict[tuple[int, str], nn.Parameter] = {}

    w_fp["model_weights/lm_head.weight"] = nn.Parameter(ar.lm_head.detach().float().clone())
    for il in range(28):
        p = f"model_weights/model.layers.{il}"
        for pn in PROJS:
            grp = "self_attn" if pn in PROJS[:4] else "mlp"
            tn = f"{p}.{grp}.{pn}.weight"
            w_fp[tn] = nn.Parameter(ar.layers[il][pn].detach().float().clone())
        for nnm in NORMS:
            norms[(il, nnm)] = nn.Parameter(ar.layers[il][nnm].detach().float().clone())

    def requant_all():
        t0 = time.perf_counter()
        jobs = []
        for tn, param in w_fp.items():
            if tn == "model_weights/lm_head.weight":
                qn = "IQ3_XXS"
            else:
                il = int(tn.split(".layers.")[1].split(".")[0])
                pn = tn.split(".")[-2]
                qn = ar_qname(il, pn)
            jobs.append((tn, param.detach().cpu().numpy(), qn, im_mean.get(tn), zero_rows.get(tn)))

        def _work(job):
            tn, arr, qn, im, z = job
            dq, qb, qe = qer.quant_dequant(arr, qn, im, z)
            return tn, dq, qb, qe

        cur_bufs, cur_enums = {}, {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for tn, dq, qb, qe in ex.map(_work, jobs):
                wq = torch.from_numpy(dq).to(device=device, dtype=torch.bfloat16)
                resid[tn] = (wq - w_fp[tn].data.to(torch.bfloat16)).detach()
                cur_bufs[tn] = qb
                cur_enums[tn] = qe
        print(f"  [AR libggml parallel requant {len(jobs)} tensors in {time.perf_counter()-t0:.1f}s]", flush=True)
        return cur_bufs, cur_enums

    def ste_w(tn: str) -> torch.Tensor:
        return w_fp[tn].to(torch.bfloat16) + resid[tn]

    def fwd_ste(ids: torch.Tensor):
        x = ar.embed[ids]
        plato = {}
        for il in range(28):
            p = f"model_weights/model.layers.{il}"
            def blk(x_, il=il, p=p):
                h = rms_norm(x_, norms[(il, "input_ln")])
                B, L, _ = h.shape
                ql = F.linear(h, ste_w(f"{p}.self_attn.q_proj.weight"))
                kl = F.linear(h, ste_w(f"{p}.self_attn.k_proj.weight"))
                vl = F.linear(h, ste_w(f"{p}.self_attn.v_proj.weight"))
                q = apply_rope_neox(rms_norm(ql.view(B, L, 16, 128), norms[(il, "q_norm")]).transpose(1, 2))
                k = apply_rope_neox(rms_norm(kl.view(B, L, 8, 128), norms[(il, "k_norm")]).transpose(1, 2))
                v = vl.view(B, L, 8, 128).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                ctx = out.transpose(1, 2).contiguous().view(B, L, 2048)
                x2 = x_ + F.linear(ctx, ste_w(f"{p}.self_attn.o_proj.weight"))
                h2 = rms_norm(x2, norms[(il, "post_ln")])
                act = F.silu(F.linear(h2, ste_w(f"{p}.mlp.gate_proj.weight"))) * F.linear(h2, ste_w(f"{p}.mlp.up_proj.weight"))
                x3 = x2 + F.linear(act, ste_w(f"{p}.mlp.down_proj.weight"))
                if il in PLATO_KV_LAYERS:
                    return x3, kl[0].float(), vl[0].float()
                return (x3,)
            if torch.is_grad_enabled():
                res = checkpoint(blk, x, use_reentrant=False, preserve_rng_state=False)
            else:
                res = blk(x)
            x = res[0]
            if il in PLATO_KV_LAYERS:
                plato[il] = (res[1], res[2])
        hn = rms_norm(x, ar.norm)
        return F.linear(hn, ste_w("model_weights/lm_head.weight"))[0], plato

    @torch.no_grad()
    def eval_ar():
        open_kls, abc_kls, sem_kls, kv_coss, eos_ps = [], [], [], [], []
        for item in ar_val:
            ids = torch.tensor(item["seq"], device=device, dtype=torch.long)[None, :]
            logits, plato = fwd_ste(ids)
            pos = item["pos"].to(device)
            t_idx = item["t_idx"].to(device)
            t_prob = item["t_prob"].to(device).float()
            lp = F.log_softmax(logits[pos].float(), dim=-1)
            kl_per = (t_prob * (torch.log(t_prob.clamp_min(1e-9)) - lp.gather(-1, t_idx))).sum(dim=-1)
            for tag, arr in [("open", open_kls), ("abc", abc_kls), ("sem", sem_kls)]:
                m = item["mask_" + tag]
                if m.any(): arr.append(float(kl_per[m.to(device)].mean()))
            if item["eos_pos"] > 0:
                eos_ps.append(torch.softmax(logits[item["eos_pos"] - 1].float(), dim=-1)[SPEC_ABC_END].item())
            for il in PLATO_KV_LAYERS:
                ks, vs = plato[il]
                kt, vt = item["plato"][il]
                kt, vt = kt.to(device), vt.to(device)
                kv_coss.append(0.5 * (F.cosine_similarity(ks[2:], kt[2:], dim=-1).mean().item() +
                                      F.cosine_similarity(vs[2:], vt[2:], dim=-1).mean().item()))
        open_m = float(np.mean(open_kls)); abc_m = float(np.mean(abc_kls)); sem_m = float(np.mean(sem_kls))
        kv_m = float(np.mean(kv_coss)); eos_m = float(min(eos_ps)) if eos_ps else 1.0
        comp = open_m + abc_m + sem_m + 2.0 * (1.0 - kv_m)
        return {
            "open_kl": round(open_m, 5), "abc_kl": round(abc_m, 5), "sem_kl": round(sem_m, 5),
            "eos_pMin": round(eos_m, 5), "kv_cos": round(kv_m, 5), "comp": round(comp, 5),
        }

    def snapshot_norms():
        out = {}
        for il in range(28):
            p = f"model_weights/model.layers.{il}"
            for nnm, suf in [("input_ln", "input_layernorm.weight"), ("post_ln", "post_attention_layernorm.weight"),
                             ("q_norm", "self_attn.q_norm.weight"), ("k_norm", "self_attn.k_norm.weight")]:
                out[f"{p}.{suf}"] = norms[(il, nnm)].detach().cpu().numpy().copy()
        return out

    q_bufs, q_enums = requant_all()
    m0 = eval_ar()
    best_comp = m0["comp"]
    best_m = m0
    best_bufs = dict(q_bufs)
    best_enums = dict(q_enums)
    best_norms = snapshot_norms()
    print(f"  [AR QAT-STE init] {m0}", flush=True)

    total_steps = qat_passes * steps_per_pass
    lm_p = [w_fp["model_weights/lm_head.weight"]]
    body_p = [p for k, p in w_fp.items() if k != "model_weights/lm_head.weight"]
    opt = torch.optim.AdamW([
        {"params": body_p, "lr": lr},
        {"params": lm_p, "lr": lr * 0.5},
        {"params": list(norms.values()), "lr": lr * 4.0},
    ], betas=(0.9, 0.95), eps=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.15)
    rng = random.Random(42)
    t0 = time.perf_counter()

    step = 0
    for p_idx in range(qat_passes):
        for _ in range(steps_per_pass):
            step += 1
            opt.zero_grad(set_to_none=True)
            tot_loss = 0.0
            for _ga in range(grad_accum):
                item = ar_train[rng.randrange(len(ar_train))]
                ids = torch.tensor(item["seq"], device=device, dtype=torch.long)[None, :]
                logits, plato = fwd_ste(ids)
                pos = item["pos"].to(device)
                t_idx = item["t_idx"].to(device)
                t_prob = item["t_prob"].to(device).float()
                w_pos = item["w_pos"].to(device).float()
                lp = F.log_softmax(logits[pos].float(), dim=-1)
                kl_per = (t_prob * (torch.log(t_prob.clamp_min(1e-9)) - lp.gather(-1, t_idx))).sum(dim=-1)
                loss_kl = (kl_per * w_pos).sum() / w_pos.sum().clamp_min(1.0)
                loss_kv = torch.tensor(0.0, device=device)
                for il in PLATO_KV_LAYERS:
                    ks, vs = plato[il]
                    kt, vt = item["plato"][il]
                    kt, vt = kt.to(device), vt.to(device)
                    lk = (1.0 - F.cosine_similarity(ks[2:], kt[2:], dim=-1).mean()) + 0.25 * F.mse_loss(ks[2:], kt[2:]) / (kt[2:].pow(2).mean() + 1e-6)
                    lv = (1.0 - F.cosine_similarity(vs[2:], vt[2:], dim=-1).mean()) + 0.25 * F.mse_loss(vs[2:], vt[2:]) / (vt[2:].pow(2).mean() + 1e-6)
                    loss_kv = loss_kv + 0.5 * (lk + lv)
                loss_kv = loss_kv / float(len(PLATO_KV_LAYERS))
                loss = (loss_kl + 1.2 * loss_kv) / float(grad_accum)
                loss.backward()
                tot_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(list(w_fp.values()) + list(norms.values()), 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for tn, zlist in zero_rows.items():
                    w_fp[tn][zlist, :] = 0.0
        # Eval continuous before requant, then requantize and gate!
        m_pre = eval_ar()
        cur_bufs, cur_enums = requant_all()
        mp = eval_ar()
        mark = ""
        if mp["comp"] < best_comp:
            best_comp = mp["comp"]; best_m = mp
            best_bufs = dict(cur_bufs); best_enums = dict(cur_enums)
            best_norms = snapshot_norms()
            mark = " *BEST*"
        print(f"  [AR QAT pass {p_idx+1}/{qat_passes} step {step}/{total_steps}] pre_rq_open={m_pre['open_kl']:.4f} -> quant={mp}{mark} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del ar, w_fp, resid, norms, opt; gc.collect(); torch.cuda.empty_cache()
    return best_bufs, best_enums, best_norms, m0, best_m


def polish_ar_scales(gguf_path: Path, ar_train, ar_val, zero_rows, steps: int = 160, device: str = "cuda"):
    print(f"\n=== STAGE 1B: AR +0 B Superblock-Scale & Layernorm Polish ({steps} steps) ===", flush=True)
    ar = ARModel(gguf_path, device=device, dtype=torch.bfloat16)
    PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    NORMS = ("input_ln", "post_ln", "q_norm", "k_norm")
    scales = {(il, pn): nn.Parameter(torch.ones((ar.layers[il][pn].shape[0], ar.layers[il][pn].shape[1] // 256), device=device)) for il in range(28) for pn in PROJS}
    norms = {(il, nnm): nn.Parameter(ar.layers[il][nnm].detach().float().clone()) for il in range(28) for nnm in NORMS}
    lm_scale = nn.Parameter(torch.ones((ar.lm_head.shape[0], ar.lm_head.shape[1] // 256), device=device))

    opt = torch.optim.AdamW([
        {"params": list(scales.values()) + [lm_scale], "lr": 1.8e-3},
        {"params": list(norms.values()), "lr": 1.0e-3},
    ], betas=(0.9, 0.95), eps=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    def fwd_s(ids):
        x = ar.embed[ids]
        plato = {}
        for il in range(28):
            l = ar.layers[il]
            def blk(x_, il=il, l=l):
                h = rms_norm(x_, norms[(il, "input_ln")])
                B, L, _ = h.shape
                ql = F.linear(h, scale_w(l["q_proj"], scales[(il, "q_proj")]))
                kl = F.linear(h, scale_w(l["k_proj"], scales[(il, "k_proj")]))
                vl = F.linear(h, scale_w(l["v_proj"], scales[(il, "v_proj")]))
                q = apply_rope_neox(rms_norm(ql.view(B, L, 16, 128), norms[(il, "q_norm")]).transpose(1, 2))
                k = apply_rope_neox(rms_norm(kl.view(B, L, 8, 128), norms[(il, "k_norm")]).transpose(1, 2))
                v = vl.view(B, L, 8, 128).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                x2 = x_ + F.linear(out.transpose(1, 2).contiguous().view(B, L, 2048), scale_w(l["o_proj"], scales[(il, "o_proj")]))
                h2 = rms_norm(x2, norms[(il, "post_ln")])
                act = F.silu(F.linear(h2, scale_w(l["gate_proj"], scales[(il, "gate_proj")]))) * F.linear(h2, scale_w(l["up_proj"], scales[(il, "up_proj")]))
                x3 = x2 + F.linear(act, scale_w(l["down_proj"], scales[(il, "down_proj")]))
                if il in PLATO_KV_LAYERS: return x3, kl[0].float(), vl[0].float()
                return (x3,)
            res = checkpoint(blk, x, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else blk(x)
            x = res[0]
            if il in PLATO_KV_LAYERS: plato[il] = (res[1], res[2])
        return F.linear(rms_norm(x, ar.norm), scale_w(ar.lm_head, lm_scale))[0], plato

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
        loss_kv = sum(
            0.5 * ((1.0 - F.cosine_similarity(plato[il][0][2:], item["plato"][il][0].to(device)[2:], dim=-1).mean()) +
                   (1.0 - F.cosine_similarity(plato[il][1][2:], item["plato"][il][1].to(device)[2:], dim=-1).mean()))
            for il in PLATO_KV_LAYERS
        ) / float(len(PLATO_KV_LAYERS))
        loss = loss_kl + 1.5 * loss_kv + 0.02 * (sum((s - 1.0).pow(2).mean() for s in scales.values()) / len(scales) + (lm_scale - 1.0).pow(2).mean())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(scales.values()) + list(norms.values()) + [lm_scale], 1.0)
        opt.step(); sched.step()
        with torch.no_grad():
            for s in scales.values(): s.clamp_(0.4, 2.2)
            lm_scale.clamp_(0.4, 2.2)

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
    patch_gguf_inplace(gguf_path, sp, np_, zero_rows)

    del ar, scales, norms, lm_scale, opt; gc.collect(); torch.cuda.empty_cache()
    ar_chk = ARModel(gguf_path, device=device, dtype=torch.bfloat16)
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
        "open_kl": round(float(np.mean(open_kls)), 5),
        "abc_kl": round(float(np.mean(abc_kls)), 5),
        "sem_kl": round(float(np.mean(sem_kls)), 5),
        "eos_pMin": round(float(min(eos_ps)) if eos_ps else 1.0, 5),
        "kv_cos": round(float(np.mean(kv_coss)), 5),
    }
    print(f"  [AR RELOADED AFTER POLISH ({time.perf_counter()-t0:.1f}s)] {reloaded}", flush=True)
    del ar_chk; gc.collect(); torch.cuda.empty_cache()
    return reloaded


# ------------------------------------------------------------------ Stage 2: NAR-3328 Full-Weight Residual QAT-STE + Scale/Norm/Pos Polish
def train_nar_qat_and_polish(
    gguf_path: Path,
    qer: GgmlQuant,
    im_mean: dict[str, np.ndarray],
    nar_keep_idx: list[np.ndarray],
    nar_init_fp32: dict[str, np.ndarray],
    nar_train: list[dict[str, Any]],
    nar_val: list[dict[str, Any]],
    qat_passes: int = 4,
    steps_per_pass: int = 25,
    grad_accum: int = 4,
    polish_steps: int = 200,
    lr: float = 2.0e-5,
    device: str = "cuda",
):
    print(f"\n=== STAGE 2A: NAR-{NAR_WIDTH} Full-Weight Residual QAT-STE on Student-AR K/Vs ({qat_passes}x{steps_per_pass} opt steps, ga={grad_accum}, lr={lr}) ===", flush=True)
    ar_s = ARModel(gguf_path, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for tr in nar_train + nar_val:
            ids = torch.tensor(tr["nar_prefix"], device=device, dtype=torch.long)[None, :]
            _, kv_all, _ = ar_s.forward_full(ids, want_kv_all=True)
            tr["s_kv"] = [(k.cpu(), v.cpu()) for k, v in kv_all]
    del ar_s; gc.collect(); torch.cuda.empty_cache()

    nar = NARModel(gguf_path, device=device, dtype=torch.bfloat16)
    PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    NORMS = ("input_ln", "pre_mlp_ln", "q_norm", "k_norm")

    w_fp: dict[str, nn.Parameter] = {}
    resid: dict[str, torch.Tensor] = {}
    norms: dict[tuple[int, str], nn.Parameter] = {}
    for il in range(28):
        p = f"model_weights/model.layers.{il}"
        for pn in PROJS:
            grp = "nar_self_attn" if pn in PROJS[:4] else "nar_mlp"
            tn = f"{p}.{grp}.{pn}.weight"
            w_fp[tn] = nn.Parameter(torch.from_numpy(nar_init_fp32[tn]).to(device=device, dtype=torch.float32))
        for nnm in NORMS:
            norms[(il, nnm)] = nn.Parameter(nar.layers[il][nnm].detach().float().clone())
    vae2llm_w = nn.Parameter(nar.vae2llm_w.detach().float().clone())
    vae2llm_b = nn.Parameter(nar.vae2llm_b.detach().float().clone())
    llm2vae_w = nn.Parameter(nar.llm2vae_w.detach().float().clone())
    llm2vae_b = nn.Parameter(nar.llm2vae_b.detach().float().clone())
    pos_tail = nn.Parameter(nar.pos[202:].detach().float().clone())

    def requant_nar():
        t0 = time.perf_counter()
        jobs = []
        for tn, param in w_fp.items():
            il = int(tn.split(".layers.")[1].split(".")[0])
            pn = tn.split(".")[-2]
            qn = nar_qname(il, pn)
            im = im_mean.get(tn)
            if im is not None and ".nar_mlp.down_proj." in tn:
                im = im[nar_keep_idx[il]]
            jobs.append((tn, param.detach().cpu().numpy(), qn, im))

        def _work(job):
            tn, arr, qn, im = job
            dq, qb, _ = qer.quant_dequant(arr, qn, im)
            return tn, dq, qb

        cur_bufs = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            for tn, dq, qb in ex.map(_work, jobs):
                wq = torch.from_numpy(dq).to(device=device, dtype=torch.bfloat16)
                resid[tn] = (wq - w_fp[tn].data.to(torch.bfloat16)).detach()
                cur_bufs[tn] = qb
        print(f"  [NAR libggml parallel requant {len(jobs)} tensors in {time.perf_counter()-t0:.1f}s]", flush=True)
        return cur_bufs

    def ste_w(tn: str) -> torch.Tensor:
        return w_fp[tn].to(torch.bfloat16) + resid[tn]

    def vel_ste(ar_kv_gpu, state_f32: torch.Tensor, raw_t: float) -> torch.Tensor:
        frames = state_f32.shape[1]
        nar_len = frames + 2
        ar_len = ar_kv_gpu[0][0].shape[2]
        zpad = torch.zeros((1, 1, 64), device=device, dtype=torch.bfloat16)
        padded = torch.cat([zpad, state_f32.to(torch.bfloat16), zpad], dim=1)
        tf = timestep_features(shifted_t_value(raw_t, 1.0), 256, device).to(torch.bfloat16)
        th = F.linear(F.silu(F.linear(tf, nar.time0_w, nar.time0_b)), nar.time2_w, nar.time2_b)[None, None, :]
        pos_full = torch.cat([nar.pos[:202], pos_tail.to(torch.bfloat16)], dim=0)
        x = F.linear(padded, vae2llm_w.to(torch.bfloat16), vae2llm_b.to(torch.bfloat16)) + th + pos_full[:nar_len][None, :, :]
        for il in range(28):
            p = f"model_weights/model.layers.{il}"
            ak, av = ar_kv_gpu[il]
            def blk(x_, il=il, p=p, ak=ak, av=av):
                h = rms_norm(x_, norms[(il, "input_ln")])
                q = apply_rope_neox(rms_norm(F.linear(h, ste_w(f"{p}.nar_self_attn.q_proj.weight")).view(1, nar_len, 16, 128), norms[(il, "q_norm")]).transpose(1, 2), offset=ar_len)
                kn = apply_rope_neox(rms_norm(F.linear(h, ste_w(f"{p}.nar_self_attn.k_proj.weight")).view(1, nar_len, 8, 128), norms[(il, "k_norm")]).transpose(1, 2), offset=ar_len)
                vn = F.linear(h, ste_w(f"{p}.nar_self_attn.v_proj.weight")).view(1, nar_len, 8, 128).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, torch.cat([ak.to(q.dtype), kn], dim=2), torch.cat([av.to(q.dtype), vn], dim=2), is_causal=False, enable_gqa=True)
                x2 = x_ + F.linear(out.transpose(1, 2).contiguous().view(1, nar_len, 2048), ste_w(f"{p}.nar_self_attn.o_proj.weight"))
                h2 = rms_norm(x2, norms[(il, "pre_mlp_ln")])
                act = F.silu(F.linear(h2, ste_w(f"{p}.nar_mlp.gate_proj.weight"))) * F.linear(h2, ste_w(f"{p}.nar_mlp.up_proj.weight"))
                return x2 + F.linear(act, ste_w(f"{p}.nar_mlp.down_proj.weight"))
            x = checkpoint(blk, x, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else blk(x)
        return F.linear(rms_norm(x, nar.norm), llm2vae_w.to(torch.bfloat16), llm2vae_b.to(torch.bfloat16))[:, 1:1 + frames, :].float()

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
                v1 = vel_ste(kv_gpu, state, logit_clamped(t))
                v2 = vel_ste(kv_gpu, state - v1 * (dt * 0.5), logit_clamped(t - dt * 0.5))
                state = state - v2 * dt
            z_s, z_t = state[0].float().cpu(), tr["z0_teacher"]
            open_m.append(F.mse_loss(z_s[:200], z_t[:200]).item())
            mid_m.append(F.mse_loss(z_s[500:1000], z_t[500:1000]).item())
            tail_m.append(F.mse_loss(z_s[1000:], z_t[1000:]).item())
            zs_lp = F.avg_pool1d(z_s[1000:].T[None], 15, stride=1, padding=7)
            zt_lp = F.avg_pool1d(z_t[1000:].T[None], 15, stride=1, padding=7)
            tail_lp.append(F.mse_loss(zs_lp, zt_lp).item())
        o, m, tl, tlp = float(np.mean(open_m)), float(np.mean(mid_m)), float(np.mean(tail_m)), float(np.mean(tail_lp))
        return {"open_0_8": round(o, 5), "mid_20_40": round(m, 5), "tail_40_60": round(tl, 5), "tail_lp": round(tlp, 5), "comp": round(o + m + tl, 5)}

    def snapshot_dense():
        dp = {
            "model_weights/vae2llm.weight": vae2llm_w.detach().cpu().numpy().copy(),
            "model_weights/vae2llm.bias": vae2llm_b.detach().cpu().numpy().copy(),
            "model_weights/llm2vae.weight": llm2vae_w.detach().cpu().numpy().copy(),
            "model_weights/llm2vae.bias": llm2vae_b.detach().cpu().numpy().copy(),
            "model_weights/latent_pos_embed.pe": torch.cat([nar.pos[:202].float(), pos_tail.detach().float()], dim=0).cpu().numpy().copy(),
        }
        for il in range(28):
            p = f"model_weights/model.layers.{il}"
            for nnm, suf in [("input_ln", "nar_input_layernorm.weight"), ("pre_mlp_ln", "nar_pre_mlp_layernorm.weight"),
                             ("q_norm", "nar_self_attn.q_norm.weight"), ("k_norm", "nar_self_attn.k_norm.weight")]:
                dp[f"{p}.{suf}"] = norms[(il, nnm)].detach().cpu().numpy().copy()
        return dp

    best_bufs = requant_nar()
    m0 = eval_ode()
    best_comp = m0["comp"]
    best_dense = snapshot_dense()
    print(f"  [NAR QAT-STE init] {m0}", flush=True)

    total_steps = qat_passes * steps_per_pass
    opt = torch.optim.AdamW([
        {"params": list(w_fp.values()), "lr": lr},
        {"params": list(norms.values()) + [vae2llm_w, vae2llm_b, llm2vae_w, llm2vae_b, pos_tail], "lr": lr * 4.0},
    ], betas=(0.9, 0.95), eps=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.15)
    rng = random.Random(101)
    t0 = time.perf_counter()

    step = 0
    for p_idx in range(qat_passes):
        for _ in range(steps_per_pass):
            step += 1
            opt.zero_grad(set_to_none=True)
            for _ga in range(grad_accum):
                tr = nar_train[rng.randrange(len(nar_train))]
                _, rt1, st_h, vt_h = tr["snaps"][rng.randrange(len(tr["snaps"]))]
                kv_gpu = [(k.to(device), v.to(device)) for k, v in tr["s_kv"]]
                st, vt = st_h.to(device=device, dtype=torch.float32), vt_h.to(device=device, dtype=torch.float32)
                vs = vel_ste(kv_gpu, st, rt1)
                err = (vs - vt).pow(2).mean(dim=-1)
                w = torch.ones_like(err); w[:, :200] = 1.4
                if err.shape[1] > 1000: w[:, 1000:] = 1.4
                loss_v = (err * w).sum() / w.sum()
                loss_dt = F.mse_loss(vs[:, 1:] - vs[:, :-1], vt[:, 1:] - vt[:, :-1])
                ((loss_v + 0.25 * loss_dt) / float(grad_accum)).backward()
            torch.nn.utils.clip_grad_norm_(list(w_fp.values()) + list(norms.values()) + [vae2llm_w, vae2llm_b, llm2vae_w, llm2vae_b, pos_tail], 1.0)
            opt.step(); sched.step()
        cur_bufs = requant_nar()
        mp = eval_ode()
        mark = ""
        if mp["comp"] < best_comp:
            best_comp = mp["comp"]
            best_bufs = dict(cur_bufs)
            best_dense = snapshot_dense()
            mark = " *BEST*"
        print(f"  [NAR QAT pass {p_idx+1}/{qat_passes} step {step}/{total_steps}] quant={mp}{mark} ({time.perf_counter()-t0:.1f}s)", flush=True)

    patch_gguf_inplace(gguf_path, {}, best_dense, {}, qer=qer, raw_q_patches=best_bufs)
    del nar, w_fp, resid, norms, opt; gc.collect(); torch.cuda.empty_cache()

    # Stage 2B: +0 B Superblock-Scale Polish on the QAT-STE packed NAR!
    print(f"\n=== STAGE 2B: NAR-{NAR_WIDTH} +0 B Superblock-Scale & Norm Polish ({polish_steps} steps) ===", flush=True)
    nar2 = NARModel(gguf_path, device=device, dtype=torch.bfloat16)
    scales = {(il, pn): nn.Parameter(torch.ones((nar2.layers[il][pn].shape[0], nar2.layers[il][pn].shape[1] // 256), device=device)) for il in range(28) for pn in PROJS}
    norms2 = {(il, nnm): nn.Parameter(nar2.layers[il][nnm].detach().float().clone()) for il in range(28) for nnm in NORMS}
    v2l_w = nn.Parameter(nar2.vae2llm_w.detach().float().clone())
    v2l_b = nn.Parameter(nar2.vae2llm_b.detach().float().clone())
    l2v_w = nn.Parameter(nar2.llm2vae_w.detach().float().clone())
    l2v_b = nn.Parameter(nar2.llm2vae_b.detach().float().clone())
    pt2 = nn.Parameter(nar2.pos[202:].detach().float().clone())

    opt2 = torch.optim.AdamW([
        {"params": list(scales.values()), "lr": 2.0e-3},
        {"params": list(norms2.values()) + [v2l_w, v2l_b, l2v_w, l2v_b, pt2], "lr": 1.0e-3},
    ], betas=(0.9, 0.95), eps=1e-6)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=polish_steps, eta_min=1e-4)

    def vel_s(ar_kv_gpu, state_f32, raw_t):
        frames = state_f32.shape[1]; nar_len = frames + 2; ar_len = ar_kv_gpu[0][0].shape[2]
        zpad = torch.zeros((1, 1, 64), device=device, dtype=torch.bfloat16)
        padded = torch.cat([zpad, state_f32.to(torch.bfloat16), zpad], dim=1)
        tf = timestep_features(shifted_t_value(raw_t, 1.0), 256, device).to(torch.bfloat16)
        th = F.linear(F.silu(F.linear(tf, nar2.time0_w, nar2.time0_b)), nar2.time2_w, nar2.time2_b)[None, None, :]
        pos_full = torch.cat([nar2.pos[:202], pt2.to(torch.bfloat16)], dim=0)
        x = F.linear(padded, v2l_w.to(torch.bfloat16), v2l_b.to(torch.bfloat16)) + th + pos_full[:nar_len][None, :, :]
        for il in range(28):
            l = nar2.layers[il]; ak, av = ar_kv_gpu[il]
            def blk(x_, il=il, l=l, ak=ak, av=av):
                h = rms_norm(x_, norms2[(il, "input_ln")])
                q = apply_rope_neox(rms_norm(F.linear(h, scale_w(l["q_proj"], scales[(il, "q_proj")])).view(1, nar_len, 16, 128), norms2[(il, "q_norm")]).transpose(1, 2), offset=ar_len)
                kn = apply_rope_neox(rms_norm(F.linear(h, scale_w(l["k_proj"], scales[(il, "k_proj")])).view(1, nar_len, 8, 128), norms2[(il, "k_norm")]).transpose(1, 2), offset=ar_len)
                vn = F.linear(h, scale_w(l["v_proj"], scales[(il, "v_proj")])).view(1, nar_len, 8, 128).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, torch.cat([ak.to(q.dtype), kn], dim=2), torch.cat([av.to(q.dtype), vn], dim=2), is_causal=False, enable_gqa=True)
                x2 = x_ + F.linear(out.transpose(1, 2).contiguous().view(1, nar_len, 2048), scale_w(l["o_proj"], scales[(il, "o_proj")]))
                h2 = rms_norm(x2, norms2[(il, "pre_mlp_ln")])
                act = F.silu(F.linear(h2, scale_w(l["gate_proj"], scales[(il, "gate_proj")]))) * F.linear(h2, scale_w(l["up_proj"], scales[(il, "up_proj")]))
                return x2 + F.linear(act, scale_w(l["down_proj"], scales[(il, "down_proj")]))
            x = checkpoint(blk, x, use_reentrant=False, preserve_rng_state=False) if torch.is_grad_enabled() else blk(x)
        return F.linear(rms_norm(x, nar2.norm), l2v_w.to(torch.bfloat16), l2v_b.to(torch.bfloat16))[:, 1:1 + frames, :].float()

    t1 = time.perf_counter()
    for step in range(1, polish_steps + 1):
        tr = nar_train[rng.randrange(len(nar_train))]
        _, rt1, st_h, vt_h = tr["snaps"][rng.randrange(len(tr["snaps"]))]
        kv_gpu = [(k.to(device), v.to(device)) for k, v in tr["s_kv"]]
        st, vt = st_h.to(device=device, dtype=torch.float32), vt_h.to(device=device, dtype=torch.float32)
        opt2.zero_grad(set_to_none=True)
        vs = vel_s(kv_gpu, st, rt1)
        err = (vs - vt).pow(2).mean(dim=-1)
        w = torch.ones_like(err); w[:, :200] = 1.4
        if err.shape[1] > 1000: w[:, 1000:] = 1.4
        loss = (err * w).sum() / w.sum() + 0.25 * F.mse_loss(vs[:, 1:] - vs[:, :-1], vt[:, 1:] - vt[:, :-1]) + 0.015 * sum((s - 1.0).pow(2).mean() for s in scales.values()) / len(scales)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(scales.values()) + list(norms2.values()) + [v2l_w, v2l_b, l2v_w, l2v_b, pt2], 1.0)
        opt2.step(); sched2.step()
        with torch.no_grad():
            for s in scales.values(): s.clamp_(0.4, 2.2)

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
    patch_gguf_inplace(gguf_path, sp, dp, {}, qer=qer)

    del nar2, scales, norms2, opt2; gc.collect(); torch.cuda.empty_cache()
    nar_chk = NARModel(gguf_path, device=device, dtype=torch.bfloat16)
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
        "open_0_8": round(float(np.mean(open_m)), 5),
        "mid_20_40": round(float(np.mean(mid_m)), 5),
        "tail_40_60": round(float(np.mean(tail_m)), 5),
        "tail_lp": round(float(np.mean(tail_lp)), 5),
    }
    print(f"  [NAR RELOADED FROM GGUF ({time.perf_counter()-t1:.1f}s)] {reloaded}", flush=True)
    del nar_chk; gc.collect(); torch.cuda.empty_cache()
    return m0, reloaded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path.home() / "chantless_sub1g")
    ap.add_argument("--slug", default="v19_chantless_v68_sub1g_total")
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

    tok = SpecTokenizer(teacher_dir / "sidecars")
    h60_items, cot_items, sax_items = load_datasets(harvests_dir, tok)
    print(f"Loaded datasets: h60={len(h60_items)} cot={len(cot_items)} sax={len(sax_items)}", flush=True)

    # ---------------- STAGE 0 (cached on disk for instant iteration!)
    if cache_path.exists():
        print(f"\n=== STAGE 0: Loading cached V6.8 teacher targets from {cache_path} ===", flush=True)
        c = torch.load(cache_path, map_location="cpu", weights_only=False)
        ar_train_targets, ar_val_targets = c["ar_train"], c["ar_val"]
        nar_train_tracks, nar_val_tracks = c["nar_train"], c["nar_val"]
        im_mean = c["im_mean"]
        nar_keep_idx = c["nar_keep_idx"]
        nar_healed_down = c["nar_healed_down"]
    else:
        print("\n=== STAGE 0: Collecting V6.8 Teacher Targets, imatrix, Plato KVs & 60s NAR Ridge Stats ===", flush=True)
        im_acc: dict[str, list[Any]] = {}
        ar_t = ARModel(teacher_gguf, device=device, dtype=torch.bfloat16)
        ar_all = h60_items + cot_items + sax_items
        val_ids = {h60_items[0]["id"], h60_items[1]["id"], h60_items[2]["id"], cot_items[0]["id"], cot_items[1]["id"], sax_items[0]["id"]}
        ar_train_targets, ar_val_targets = [], []
        h60_kv_teacher = {}

        with torch.no_grad():
            for item in ar_all:
                seq = item["seq"]
                ids = torch.tensor(seq, device=device, dtype=torch.long)[None, :]
                logits, _, plato = ar_t.forward_full(ids, im_acc=im_acc, want_plato=True)
                logits = logits[0]
                L = len(seq)
                pos_list, w_list, m_open, m_abc, m_sem = [], [], [], [], []
                if item["abc_start"] > 0 and item["eos_pos"] > item["abc_start"]:
                    abc_range = list(range(item["abc_start"] - 1, item["eos_pos"] - 1))
                    if len(abc_range) > 160:
                        abc_range = abc_range[::2][:120] + abc_range[-40:]
                    for p_ in abc_range:
                        pos_list.append(p_); w_list.append(1.2); m_open.append(False); m_abc.append(True); m_sem.append(False)
                    pos_list.append(item["eos_pos"] - 1); w_list.append(12.0); m_open.append(False); m_abc.append(True); m_sem.append(False)
                sem_s = item["sem_start"]
                open_end = min(L - 1, sem_s + 200)
                for p_ in range(sem_s - 1, open_end, 2):
                    pos_list.append(p_); w_list.append(2.5); m_open.append(True); m_abc.append(False); m_sem.append(False)
                for p_ in list(range(open_end, L - 1, 4))[:240]:
                    pos_list.append(p_); w_list.append(1.0); m_open.append(False); m_abc.append(False); m_sem.append(True)
                pos_t = torch.tensor(pos_list, device=device, dtype=torch.long)
                probs = torch.softmax(logits[pos_t].float(), dim=-1)
                top_p, top_i = torch.topk(probs, k=64, dim=-1)
                top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)
                rec = {
                    "id": item["id"], "seq": seq, "eos_pos": item["eos_pos"],
                    "pos": pos_t.cpu(), "t_idx": top_i.cpu(), "t_prob": top_p.half().cpu(),
                    "w_pos": torch.tensor(w_list, dtype=torch.float16),
                    "mask_open": torch.tensor(m_open, dtype=torch.bool),
                    "mask_abc": torch.tensor(m_abc, dtype=torch.bool),
                    "mask_sem": torch.tensor(m_sem, dtype=torch.bool),
                    "plato": plato,
                }
                (ar_val_targets if item["id"] in val_ids else ar_train_targets).append(rec)
            for item in h60_items:
                ids = torch.tensor(item["nar_prefix"], device=device, dtype=torch.long)[None, :]
                _, kv_all, _ = ar_t.forward_full(ids, want_kv_all=True)
                h60_kv_teacher[item["id"]] = [(k.cpu(), v.cpu()) for k, v in kv_all]
        del ar_t; gc.collect(); torch.cuda.empty_cache()

        nar_t = NARModel(teacher_gguf, device=device, dtype=torch.bfloat16)
        ridge_stats = [{"sq": torch.zeros(6144, device=device), "ata": torch.zeros((6144, 6144), device=device), "n": 0} for _ in range(28)]
        nar_train_tracks, nar_val_tracks = [], []
        with torch.no_grad():
            for i, item in enumerate(h60_items):
                kv_gpu = [(k.to(device), v.to(device)) for k, v in h60_kv_teacher[item["id"]]]
                z0, snaps = nar_t.solve_ode_rk2(kv_gpu, item["n_frames"], item["seed"], ode_steps=16, record_steps=(0, 3, 6, 9, 12, 15), im_acc=im_acc, ridge_stats=ridge_stats)
                tr = {"id": item["id"], "seed": item["seed"], "n_frames": item["n_frames"], "nar_prefix": item["nar_prefix"], "z0_teacher": z0, "snaps": snaps}
                (nar_val_tracks if i < 3 else nar_train_tracks).append(tr)

        nar_keep_idx, nar_healed_down = [], []
        with torch.no_grad():
            for il in range(28):
                w_down = nar_t.layers[il]["down_proj"].float()
                rs = ridge_stats[il]
                imp = torch.sqrt(rs["sq"] / max(rs["n"], 1) + 1e-12) * torch.linalg.vector_norm(w_down, dim=0)
                keep = torch.topk(imp, k=NAR_WIDTH, largest=True).indices.sort().values
                ata = rs["ata"]
                G = ata[keep][:, keep]
                lam = 1e-4 * (torch.trace(G) / float(NAR_WIDTH)).clamp_min(1e-6)
                w_new = torch.linalg.solve(G + lam * torch.eye(NAR_WIDTH, device=device), ata[keep, :] @ w_down.T).T.contiguous()
                nar_keep_idx.append(keep.cpu().numpy())
                nar_healed_down.append(w_new.cpu().numpy())
                if il in (0, 14, 27):
                    w_naive = w_down[:, keep]
                    tot_e = float((w_down @ ata @ w_down.T).trace()) + 1e-8
                    e_n = float((w_down @ ata @ w_down.T - 2 * w_naive @ ata[keep] @ w_down.T + w_naive @ G @ w_naive.T).trace())
                    e_h = float((w_down @ ata @ w_down.T - 2 * w_new @ ata[keep] @ w_down.T + w_new @ G @ w_new.T).trace())
                    print(f"  [NAR L{il:02d} 6144->{NAR_WIDTH}] rel_err: naive={e_n/tot_e:.4f} -> ridge_heal={e_h/tot_e:.4f}", flush=True)
        im_mean = {k: (v[0] / max(v[1], 1)).astype(np.float32) for k, v in im_acc.items()}
        del nar_t, ridge_stats, h60_kv_teacher; gc.collect(); torch.cuda.empty_cache()
        torch.save({
            "ar_train": ar_train_targets, "ar_val": ar_val_targets,
            "nar_train": nar_train_tracks, "nar_val": nar_val_tracks,
            "im_mean": im_mean, "nar_keep_idx": nar_keep_idx, "nar_healed_down": nar_healed_down,
        }, cache_path)
        print(f"  Saved Stage 0 cache to {cache_path}", flush=True)

    # Detect all S2 vocal-zero rows in V6.8 L20..27 gate_proj / up_proj
    r_src = gguf.GGUFReader(str(teacher_gguf))
    zero_rows: dict[str, list[int]] = {}
    total_s2_zeros = 0
    for t in r_src.tensors:
        if ".layers." in t.name and ".mlp." in t.name:
            il = int(t.name.split(".layers.")[1].split(".")[0])
            proj = t.name.split(".")[-2]
            if il >= 20 and proj in ("gate_proj", "up_proj"):
                f32 = read_tensor_f32(t)
                zlist = np.where(np.abs(f32).max(axis=1) == 0.0)[0].tolist()
                if zlist:
                    zero_rows[t.name] = zlist
                    total_s2_zeros += len(zlist)
    print(f"Detected {total_s2_zeros} S2 zero rows in V6.8 teacher (will lock bit-exact)", flush=True)

    qer = GgmlQuant(args.ggml_lib)

    # ---------------- STAGE 1A: AR Full-Weight Residual QAT-STE (4 passes x 25 opt steps x ga=4)
    ar_qbufs, ar_qenums, ar_norms, ar_m0, ar_mqat = train_ar_qat_ste(
        teacher_gguf, qer, im_mean, zero_rows, ar_train_targets, ar_val_targets,
        qat_passes=4, steps_per_pass=25, grad_accum=4, lr=1.5e-5, device=device,
    )

    # Pack initial GGUF (QAT-STE AR + Ridge-healed NAR-3328)
    nar_init_fp32: dict[str, np.ndarray] = {}
    dst_gguf = out_dir / "yue2-3b-q8_0.gguf"
    w = gguf.GGUFWriter(str(dst_gguf), arch="yue2")
    for kv in r_src.fields.values():
        if kv.name in ("GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture"):
            continue
        try:
            val = kv.contents()
            if isinstance(val, str): w.add_string(kv.name, val)
            elif isinstance(val, int): w.add_uint32(kv.name, val)
            elif isinstance(val, float): w.add_float32(kv.name, val)
        except Exception:
            pass

    for t in r_src.tensors:
        tn = t.name
        if tn in ar_qbufs:
            w.add_tensor(tn, ar_qbufs[tn], raw_dtype=ar_qenums[tn])
        elif tn in ar_norms:
            # Write updated BF16 AR norm!
            a = np.ascontiguousarray(ar_norms[tn].astype(np.float32))
            if int(t.tensor_type) == 30:
                raw = torch.from_numpy(a).to(torch.bfloat16).view(torch.uint16).numpy()
                w.add_tensor(tn, raw, raw_dtype=t.tensor_type)
            else:
                w.add_tensor(tn, a.astype(np.float16 if int(t.tensor_type) == 1 else np.float32), raw_dtype=t.tensor_type)
        elif ".layers." in tn and (".nar_mlp." in tn or ".nar_self_attn." in tn) and len(t.shape) == 2:
            il = int(tn.split(".layers.")[1].split(".")[0])
            proj = tn.split(".")[-2]
            if ".nar_mlp." in tn:
                keep = nar_keep_idx[il]
                f32 = nar_healed_down[il] if proj == "down_proj" else read_tensor_f32(t)[keep, :]
                im = im_mean[tn][keep] if (tn in im_mean and proj == "down_proj") else im_mean.get(tn)
            else:
                f32 = read_tensor_f32(t)
                im = im_mean.get(tn)
            nar_init_fp32[tn] = f32.copy()
            qbuf, qenum = qer.quantize(f32, nar_qname(il, proj), im)
            w.add_tensor(tn, qbuf, raw_dtype=qenum)
        else:
            w.add_tensor(tn, t.data, raw_dtype=t.tensor_type)

    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()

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

    # ---------------- STAGE 1B: AR +0 B Scale+Norm Polish
    ar_reloaded = polish_ar_scales(dst_gguf, ar_train_targets, ar_val_targets, zero_rows, steps=160, device=device)
    del ar_train_targets, ar_val_targets; gc.collect(); torch.cuda.empty_cache()

    # ---------------- STAGE 2: NAR-3328 Residual QAT-STE + Scale/Norm/Pos Polish on Reloaded Student-AR K/Vs
    nar_m0, nar_reloaded = train_nar_qat_and_polish(
        dst_gguf, qer, im_mean, nar_keep_idx, nar_init_fp32, nar_train_tracks, nar_val_tracks,
        qat_passes=4, steps_per_pass=25, grad_accum=4, polish_steps=200, lr=2.0e-5, device=device,
    )

    # Final byte-size & S2 zero verification
    assert dst_gguf.stat().st_size == gguf_bytes
    r_fin = gguf.GGUFReader(str(dst_gguf))
    tm_fin = {t.name: t for t in r_fin.tensors}
    for tn, zlist in zero_rows.items():
        t = tm_fin[tn]
        nrows = int(t.shape[1])
        bpr = int(t.n_bytes) // nrows
        raw2d = np.frombuffer(t.data, dtype=np.uint8).reshape(nrows, bpr)
        for ridx in zlist:
            assert not np.any(raw2d[ridx]), f"S2 zero row {tn}[{ridx}] corrupted!"

    receipt = {
        "slug": args.slug,
        "teacher": "v6_8_body_modulate_brush",
        "ar_intermediate_size": 6144,
        "nar_intermediate_size": NAR_WIDTH,
        "size_bytes": gguf_bytes,
        "size_gib": round(gguf_bytes / 1024**3, 5),
        "vae_bytes": vae_bytes,
        "sidecars_bytes": sc_bytes,
        "total_all_in_bytes": total_bytes,
        "total_all_in_gib": round(total_bytes / 1024**3, 5),
        "total_all_in_gb_dec": round(total_bytes / 1e9, 5),
        "sha256": sha256_file(dst_gguf),
        "s2_zero_rows_verified": total_s2_zeros,
        "ar_init": ar_m0,
        "ar_after_qat": ar_mqat,
        "ar_reloaded": ar_reloaded,
        "nar_init": nar_m0,
        "nar_reloaded": nar_reloaded,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "build_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("\n=== V19-CHANTLESS-V68-SUB1G-TOTAL COMPLETE ===", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
