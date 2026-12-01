"""GPU k-means clustering, inverted list layout, and Haar orthogonal rotations."""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F


def gpu_kmeans(
    X: torch.Tensor,
    nlist: int,
    n_iter: int = 22,
    sample_max: int = 160000,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked GPU Lloyd's k-means returning centroids [K, D] and assignments [N]."""
    N, _ = X.shape
    if nlist <= 0 or nlist > N:
        raise ValueError(f"nlist ({nlist}) must be in [1, N ({N})].")

    g = torch.Generator(device=X.device)
    g.manual_seed(seed)
    Xs = X[torch.randperm(N, generator=g, device=X.device)[:sample_max]] if N > sample_max else X
    C = Xs[torch.randperm(Xs.shape[0], generator=g, device=X.device)[:nlist]].clone()
    x_sq_s = (Xs * Xs).sum(dim=-1, keepdim=True)

    for _ in range(n_iter):
        c_sq = (C * C).sum(dim=-1)
        assign = torch.empty(Xs.shape[0], dtype=torch.int64, device=X.device)
        for s in range(0, Xs.shape[0], 32768):
            e = min(Xs.shape[0], s + 32768)
            d2 = x_sq_s[s:e] + c_sq.unsqueeze(0) - 2.0 * (Xs[s:e] @ C.T)
            assign[s:e] = d2.argmin(dim=-1)

        new_C = torch.zeros_like(C)
        cnt = torch.zeros(nlist, dtype=torch.float32, device=X.device)
        new_C.index_add_(0, assign, Xs)
        cnt.index_add_(0, assign, torch.ones(Xs.shape[0], device=X.device))
        mask = cnt > 0
        C[mask] = new_C[mask] / cnt[mask].unsqueeze(-1)
        if (~mask).any():
            n_empty = int((~mask).sum().item())
            C[~mask] = Xs[torch.randperm(Xs.shape[0], generator=g, device=X.device)[:n_empty]]

    c_sq = (C * C).sum(dim=-1)
    full_assign = torch.empty(N, dtype=torch.int64, device=X.device)
    for s in range(0, N, 65536):
        e = min(N, s + 65536)
        xb = X[s:e]
        d2 = (xb * xb).sum(dim=-1, keepdim=True) + c_sq.unsqueeze(0) - 2.0 * (xb @ C.T)
        full_assign[s:e] = d2.argmin(dim=-1)
    return C, full_assign


def random_orthogonal(dim: int, device: torch.device, seed: int = 101) -> torch.Tensor:
    """Draws a Haar-distributed orthogonal matrix in O(dim) on GPU."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    G = torch.randn((dim, dim), generator=g, device=device, dtype=torch.float32)
    Q, R = torch.linalg.qr(G)
    diag_sign = torch.sign(torch.diag(R))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    return (Q * diag_sign.unsqueeze(0)).contiguous()


class IVFPartition:
    """Contiguous GPU Inverted-File (IVF) partition with precomputed norms and radial axes."""

    def __init__(
        self,
        X: torch.Tensor,
        nlist: int,
        metric: str = "l2",
        n_iter: int = 22,
        seed: int = 42,
    ):
        if X.ndim != 2:
            raise ValueError(f"Expected 2D tensor [N, D], got shape {tuple(X.shape)}.")
        if X.shape[1] < 8:
            raise ValueError(f"Vector dimension D ({X.shape[1]}) must be >= 8.")

        metric_norm = metric.lower().strip()
        if metric_norm not in ("l2", "euclidean", "angular", "cosine"):
            raise ValueError(f"Unsupported metric '{metric}'. Choose 'l2' or 'angular'.")

        device = X.device if X.is_cuda else torch.device("cuda:0")
        X = X.to(device=device, dtype=torch.float32)
        self.metric = metric_norm
        self.normalize_queries = metric_norm in ("angular", "cosine")
        if self.normalize_queries:
            X = F.normalize(X, p=2, dim=-1, eps=1e-12)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        self.N, self.D = X.shape
        self.K = int(nlist)
        self.device = device

        self.C, assign = gpu_kmeans(X, nlist=self.K, n_iter=n_iter, seed=seed)
        sort_order = torch.argsort(assign)
        self.sorted_ids = sort_order.to(torch.int32).contiguous()
        self.orig_to_cell = assign.to(torch.int32).contiguous()
        self.assign_sorted = assign[sort_order]
        self.X_sorted = X[sort_order].contiguous()

        base_d2 = torch.empty(self.N, dtype=torch.float32, device=device)
        for ns in range(0, self.N, 65536):
            ne = min(self.N, ns + 65536)
            rc = self.X_sorted[ns:ne] - self.C[self.assign_sorted[ns:ne]]
            base_d2[ns:ne] = (rc * rc).sum(dim=-1)
        self.base_d2 = base_d2.contiguous()
        self.base_norm = self.base_d2.clamp(min=1e-12).sqrt().contiguous()

        counts = torch.bincount(self.assign_sorted, minlength=self.K)
        self.offsets = torch.zeros(self.K + 1, dtype=torch.int64, device=device)
        self.offsets[1:] = torch.cumsum(counts, dim=0)

        self.c_sq = (self.C * self.C).sum(dim=-1).contiguous()
        self.c_norm = self.c_sq.clamp(min=1e-12).sqrt().contiguous()
        self.V_rad = (self.C / self.c_norm.unsqueeze(-1)).contiguous()

        torch.cuda.synchronize(device)
        self.kmeans_time_s = time.perf_counter() - t0

    def get_R(self, s: int, e: int) -> torch.Tensor:
        """Returns raw residuals x - c_k for sorted slice [s:e]."""
        return self.X_sorted[s:e] - self.C[self.assign_sorted[s:e]]

    def get_R_idx(self, idx: torch.Tensor) -> torch.Tensor:
        """Returns raw residuals x - c_k for arbitrary sorted-array indices."""
        return self.X_sorted[idx] - self.C[self.assign_sorted[idx]]

    def route_spherical(self, queries: torch.Tensor, nprobe: int):
        """Standard isotropic L2 centroid routing."""
        k_probe = min(int(nprobe), self.K)
        q_sq = (queries * queries).sum(dim=-1, keepdim=True)
        d2_qc = (q_sq + self.c_sq.unsqueeze(0) - 2.0 * (queries @ self.C.T)).clamp_(min=0.0)
        vals, cells = torch.topk(d2_qc, k=k_probe, dim=-1, largest=False)
        return cells.to(torch.int32).contiguous(), vals.contiguous(), q_sq.squeeze(-1).contiguous()
