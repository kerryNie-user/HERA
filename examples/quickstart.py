"""Minimal end-to-end GPU quickstart and HDF5 benchmark example for HERA."""

from __future__ import annotations

import argparse
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hera import HERAIndex, IVFPartition


@torch.inference_mode()
def exact_l2_topk(base: torch.Tensor, queries: torch.Tensor, topk: int = 10):
    """Computes exact FP32 squared-L2 ground-truth top-k on GPU."""
    N = base.shape[0]
    Q = queries.shape[0]
    gt_idx = torch.empty((Q, topk), dtype=torch.int64, device=base.device)
    gt_d2 = torch.empty((Q, topk), dtype=torch.float32, device=base.device)
    base_sq = (base * base).sum(dim=-1)

    for qs in range(0, Q, 500):
        qe = min(Q, qs + 500)
        qb = queries[qs:qe]
        qbsq = (qb * qb).sum(dim=-1, keepdim=True)
        best_d = torch.full((qe - qs, topk), 1e30, dtype=torch.float32, device=base.device)
        best_i = torch.zeros((qe - qs, topk), dtype=torch.int64, device=base.device)
        for ns in range(0, N, 250000):
            ne = min(N, ns + 250000)
            d2 = (qbsq + base_sq[ns:ne].unsqueeze(0) - 2.0 * (qb @ base[ns:ne].T)).clamp_(min=0.0)
            vd, vi = torch.topk(d2, k=topk, dim=-1, largest=False)
            vi = vi + ns
            cat_d = torch.cat([best_d, vd], dim=1)
            cat_i = torch.cat([best_i, vi], dim=1)
            best_d, ord_k = torch.topk(cat_d, k=topk, dim=-1, largest=False)
            best_i = torch.gather(cat_i, 1, ord_k)
        gt_d2[qs:qe] = best_d
        gt_idx[qs:qe] = best_i
    return gt_idx, gt_d2


def generate_synthetic_workload(
    n_base: int = 100000,
    n_queries: int = 2000,
    dim: int = 512,
    device: torch.device = torch.device("cuda:0"),
):
    """Generates an anisotropic clustered manifold with an OOD radial/spectral query shift."""
    g = torch.Generator(device=device)
    g.manual_seed(42)

    n_clusters = 256
    centers = F.normalize(torch.randn((n_clusters, dim), generator=g, device=device), dim=-1) * 4.0
    spectrum = torch.pow(torch.arange(1, dim + 1, device=device, dtype=torch.float32), -0.85)
    assign = torch.randint(0, n_clusters, (n_base,), generator=g, device=device)
    base = centers[assign] + torch.randn((n_base, dim), generator=g, device=device) * spectrum

    q_assign = torch.randint(0, n_clusters, (n_queries,), generator=g, device=device)
    radial_shift = 0.65 * F.normalize(centers[q_assign], dim=-1)
    ood_noise = torch.randn((n_queries, dim), generator=g, device=device) * (0.7 * spectrum + 0.15)
    queries = centers[q_assign] + radial_shift + ood_noise
    return base.contiguous(), queries.contiguous(), "l2"


def load_hdf5_workload(hdf5_path: str, device: torch.device):
    """Loads an ann-benchmarks style HDF5 file with 'train' and 'test' splits."""
    import h5py

    with h5py.File(hdf5_path, "r") as f:
        metric = f.attrs.get("distance", "l2")
        if isinstance(metric, bytes):
            metric = metric.decode("utf-8")
        base_np = f["train"][:].astype(np.float32)
        queries_np = f["test"][:].astype(np.float32)

    base = torch.from_numpy(base_np).to(device)
    queries = torch.from_numpy(queries_np).to(device)
    if metric.lower() in ("angular", "cosine"):
        base = F.normalize(base, p=2, dim=-1, eps=1e-12)
        queries = F.normalize(queries, p=2, dim=-1, eps=1e-12)
    return base.contiguous(), queries.contiguous(), metric


def compute_recall_at_k(pred_idx: torch.Tensor, gt_idx: torch.Tensor, k: int) -> float:
    p = pred_idx[:, :k].long().unsqueeze(2)
    g = gt_idx[:, :k].long().unsqueeze(1)
    hits = (p == g).any(dim=2).float().sum(dim=1) / float(k)
    return float(hits.mean().item())


def main():
    parser = argparse.ArgumentParser(description="HERA GPU-Native ANNS Quickstart")
    parser.add_argument("--hdf5", type=str, default=None, help="Optional ann-benchmarks HDF5 dataset path")
    parser.add_argument("--bpd", type=str, default="1,2,4", help="Comma-separated bit budgets in {1,2,4}")
    parser.add_argument("--nprobe", type=int, default=32, help="Number of IVF clusters to probe")
    parser.add_argument("--topk", type=int, default=10, help="Top-k neighbors to retrieve")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    if args.hdf5:
        base, queries, metric = load_hdf5_workload(args.hdf5, device)
        label = os.path.basename(args.hdf5)
    else:
        base, queries, metric = generate_synthetic_workload(device=device)
        label = "Synthetic-OOD-512D"

    N, D = base.shape
    Q = queries.shape[0]
    nlist = 1024 if N >= 200000 else max(16, min(256, N // 64))
    print(f"[Dataset] {label} | N={N:,}, Q={Q:,}, D={D}, metric={metric}, nlist={nlist}")

    gt_idx, _ = exact_l2_topk(base, queries, topk=max(10, args.topk))
    part = IVFPartition(base, nlist=nlist, metric=metric, seed=42)

    for bpd in [int(x.strip()) for x in args.bpd.split(",") if x.strip()]:
        index = HERAIndex(part, bpd=bpd)
        mem = index.memory_info()

        # Warmup and timed batch execution
        index.search(queries[: min(256, Q)], nprobe=args.nprobe, topk=args.topk)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        reps = 5
        for _ in range(reps):
            res = index.search(queries, nprobe=args.nprobe, topk=args.topk, return_details=True)
        torch.cuda.synchronize(device)
        qps = (Q * reps) / max(1e-9, time.perf_counter() - t0)

        r1 = compute_recall_at_k(res.indices, gt_idx, k=1)
        rk = compute_recall_at_k(res.indices, gt_idx, k=args.topk)
        print(
            f"  HERA-{bpd}b ({mem['compression_vs_fp32']:.0f}x) | cfg=[{mem['config']}] | "
            f"R@1={r1:.4f} R@{args.topk}={rk:.4f} | QPS={qps:,.0f} | "
            f"Eff-bpd={res.eff_bpd:.2f} (Pruned={res.prune_pct:.1f}%)"
        )


if __name__ == "__main__":
    main()
