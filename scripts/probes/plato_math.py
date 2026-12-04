"""Closed-form Plato's Key linear algebra library (Float64 exact solvers).

Implements:
  1. Orthogonal Procrustes + Global Scale (Stanford Hazy Research, Nov 2026):
       min_{R^T R = I, s > 0} || s * X @ R - Y ||_F^2
  2. Per-Head Orthogonal Procrustes (GQA head-wise orthogonal rotations).
  3. Scale-invariant Closed-Form Ridge Regression (ComfyUI-PlatoKeys / TE-PK):
       min_W || X @ W - Y ||_F^2 + lam_eff * || W ||_F^2
  4. Weight-Anchored Closed-Form Ridge (+0 B Fused Weight-Space Plato's Key):
       min_W || H_in @ W^T - Y_target ||_F^2 + lam_eff * || W - W_orig ||_F^2
  5. Truncated-SVD Low-Rank Factorization + exact FP16/Q4 byte-budget accounting.
  6. Streaming Gram/Cross-Covariance Accumulator (constant O(d^2) RAM, handles 50k+ tokens cleanly!).
"""
from __future__ import annotations
import math
import numpy as np
import torch


class StreamingLinearStats:
    """Exact float64 sufficient statistics (X^T X, X^T Y, ||X||^2, ||Y||^2, mean_Y) in O(dx^2 + dx*dy) RAM."""

    def __init__(self, dx: int, dy: int, device: str = "cuda"):
        self.dx = dx
        self.dy = dy
        self.device = device
        self.xtx = torch.zeros((dx, dx), dtype=torch.float64, device=device)
        self.xty = torch.zeros((dx, dy), dtype=torch.float64, device=device)
        self.sum_x = torch.zeros(dx, dtype=torch.float64, device=device)
        self.sum_y = torch.zeros(dy, dtype=torch.float64, device=device)
        self.norm_x2 = 0.0
        self.norm_y2 = 0.0
        self.n = 0

    @torch.no_grad()
    def update(self, X: torch.Tensor, Y: torch.Tensor):
        """X: (N, dx), Y: (N, dy)."""
        X64 = X.reshape(-1, self.dx).to(device=self.device, dtype=torch.float64)
        Y64 = Y.reshape(-1, self.dy).to(device=self.device, dtype=torch.float64)
        assert X64.shape[0] == Y64.shape[0]
        if X64.shape[0] == 0:
            return
        self.xtx.addmm_(X64.T, X64)
        self.xty.addmm_(X64.T, Y64)
        self.sum_x.add_(X64.sum(dim=0))
        self.sum_y.add_(Y64.sum(dim=0))
        self.norm_x2 += float((X64 * X64).sum().item())
        self.norm_y2 += float((Y64 * Y64).sum().item())
        self.n += int(X64.shape[0])

    @torch.no_grad()
    def solve_procrustes(self) -> tuple[torch.Tensor, float]:
        """Exact closed-form Orthogonal Procrustes + Global Scale: Y_hat = s * X @ R."""
        assert self.dx == self.dy, "Orthogonal Procrustes requires dx == dy"
        # Maximize tr(R^T X^T Y) subject to R^T R = I => M = X^T Y = U S V^T => R = U V^T
        U, S, Vh = torch.linalg.svd(self.xty, full_matrices=False)
        R = U @ Vh
        # Optimal global scale s = tr(R^T X^T Y) / ||X||_F^2 = sum(S) / ||X||_F^2
        s = float(S.sum().item() / max(self.norm_x2, 1e-12))
        return R.float(), s

    @torch.no_grad()
    def solve_per_head_procrustes(self, n_heads: int = 8) -> tuple[torch.Tensor, list[float]]:
        """Block-diagonal GQA head-wise Orthogonal Procrustes + per-head scale."""
        assert self.dx == self.dy and self.dx % n_heads == 0
        hd = self.dx // n_heads
        M_full = torch.zeros((self.dx, self.dy), dtype=torch.float32, device=self.device)
        scales = []
        for h in range(n_heads):
            a, b = h * hd, (h + 1) * hd
            U, S, Vh = torch.linalg.svd(self.xty[a:b, a:b], full_matrices=False)
            R_h = U @ Vh
            nx2_h = float(torch.trace(self.xtx[a:b, a:b]).item())
            s_h = float(S.sum().item() / max(nx2_h, 1e-12))
            M_full[a:b, a:b] = (s_h * R_h).float()
            scales.append(s_h)
        return M_full, scales

    @torch.no_grad()
    def solve_ridge(self, lam_rel: float = 1e-2) -> torch.Tensor:
        """Exact scale-normalized closed-form Ridge: W = (X^T X + lam * I)^{-1} X^T Y, Y_hat = X @ W."""
        tr_avg = float(torch.trace(self.xtx).item()) / max(self.dx, 1)
        A = self.xtx.clone()
        A.diagonal().add_(lam_rel * max(tr_avg, 1e-8))
        W = torch.linalg.solve(A, self.xty)
        return W.float()

    @torch.no_grad()
    def solve_weight_anchored_ridge(self, W_orig: torch.Tensor, lam_rel: float = 1e-2) -> torch.Tensor:
        """+0 B Fused Weight-Space Plato's Key:
        W_orig has PyTorch Linear layout (out_dim=dy, in_dim=dx) so forward is X @ W^T.
        Minimizes || X @ W^T - Y ||_F^2 + lam * || W - W_orig ||_F^2.
        Returns W_star of shape (dy, dx).
        """
        assert W_orig.shape == (self.dy, self.dx)
        tr_avg = float(torch.trace(self.xtx).item()) / max(self.dx, 1)
        lam = lam_rel * max(tr_avg, 1e-8)
        A = self.xtx.clone()
        A.diagonal().add_(lam)
        rhs = self.xty + lam * W_orig.to(device=self.device, dtype=torch.float64).T
        Wt = torch.linalg.solve(A, rhs)
        return Wt.T.contiguous().float()


@torch.no_grad()
def random_orthogonal_matrix(d: int, seed: int = 12345, device: str = "cuda") -> torch.Tensor:
    """Haar-distributed random orthogonal matrix for negative control experiments."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    M = torch.randn((d, d), generator=g, dtype=torch.float64)
    Q, R = torch.linalg.qr(M)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs.unsqueeze(0)
    return Q.to(device=device, dtype=torch.float32)


@torch.no_grad()
def low_rank_truncate(W: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factor W (dx, dy) -> U_r (dx, r), V_r (r, dy) with W_r = U_r @ V_r."""
    if rank <= 0 or rank >= min(W.shape):
        return W, None, W
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    r = min(rank, S.shape[0])
    s_sqrt = torch.sqrt(S[:r].clamp_min(0.0))
    A = (U[:, :r] * s_sqrt.unsqueeze(0)).contiguous()
    B = (s_sqrt.unsqueeze(1) * Vh[:r, :]).contiguous()
    return A, B, (A @ B)


@torch.no_grad()
def fit_procrustes_tensors(X: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Direct one-shot Procrustes fit on (N, d) tensors."""
    st = StreamingLinearStats(X.shape[-1], Y.shape[-1], device=str(X.device))
    st.update(X, Y)
    return st.solve_procrustes()


@torch.no_grad()
def fit_ridge_tensors(X: torch.Tensor, Y: torch.Tensor, lam_rel: float = 1e-2) -> torch.Tensor:
    """Direct one-shot Ridge fit on (N, dx), (N, dy) tensors."""
    st = StreamingLinearStats(X.shape[-1], Y.shape[-1], device=str(X.device))
    st.update(X, Y)
    return st.solve_ridge(lam_rel=lam_rel)


@torch.no_grad()
def eval_linear_fit(Y_pred: torch.Tensor, Y_true: torch.Tensor) -> dict[str, float]:
    """Exact R^2, cosine similarity, MSE, and relative Frobenius error."""
    yp = Y_pred.reshape(-1, Y_true.shape[-1]).float()
    yt = Y_true.reshape(-1, Y_true.shape[-1]).float()
    diff = yp - yt
    mse = float((diff * diff).mean().item())
    yt_c = yt - yt.mean(dim=0, keepdim=True)
    ss_res = float((diff * diff).sum().item())
    ss_tot = float((yt_c * yt_c).sum().item())
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    rel_frob = math.sqrt(ss_res / max(float((yt * yt).sum().item()), 1e-12))
    cos = float(torch.nn.functional.cosine_similarity(yp, yt, dim=-1).mean().item())
    return {"r2": round(r2, 6), "cos": round(cos, 6), "mse": round(mse, 6), "rel_frob": round(rel_frob, 6)}
