"""HERA: Hybrid Ellipsoid-Routed and Adaptive Spectral Bit-Plane Quantization Index."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
import torch
import torch.nn.functional as F

from ._ext import load_hera_cuda
from .partition import IVFPartition, random_orthogonal
from .quantizer import (
    SpectralHaarConfig,
    encode_band_bitplanes32,
    pack_int8_x4,
    select_hybrid_budget,
)


@dataclass
class SearchOutput:
    """Detailed GPU search output including Pass-2 bit-plane cascade telemetry."""

    indices: torch.Tensor
    distances: torch.Tensor
    stats: torch.Tensor
    top_cells: torch.Tensor
    prune_pct: float
    eff_bpd: float


class HERAIndex:
    """
    Unified GPU-Native HERA Index combining four co-designed pillars:
      1. HERA-Route:   Unit-sphere BBP-shrunk ellipsoid coarse routing via FP16 Tensor-Core GEMM.
      2. HERA-Radial:  Zero-bit algebraic radial control-variate extraction along centroid axes.
      3. HERA-Quant:   Closed-form OOD-aware hybrid spectral-Haar quantizer (INT8x4 spikes + Head + Tail).
      4. HERA-Cascade: Two-pass sub-Gaussian certified bit-plane pruning with exact int64 centering.
    """

    def __init__(
        self,
        partition: IVFPartition,
        bpd: int = 2,
        enable_routing: bool = True,
        enable_radial: bool = True,
        enable_local_spikes: bool = True,
        enable_spectral_bands: bool = True,
        enable_cascade: bool = True,
        tau_route: float = 0.28,
        beta_guard: float = 0.18,
        eta_ood: float = 0.18,
        nu_max: float = 3.5,
        z_cert: float = 2.90,
        seed: int = 101,
    ):
        if bpd not in (1, 2, 4):
            raise ValueError(f"bpd ({bpd}) must be one of {{1, 2, 4}}.")

        load_hera_cuda()
        torch.cuda.synchronize(partition.device)
        t0 = time.perf_counter()

        self.part = partition
        self.N, self.D, self.K = partition.N, partition.D, partition.K
        self.B_target = int(bpd)
        self.device = partition.device

        self.enable_routing = bool(enable_routing)
        self.enable_radial = bool(enable_radial)
        self.enable_local_spikes = bool(enable_local_spikes)
        self.enable_spectral_bands = bool(enable_spectral_bands)
        self.enable_cascade = bool(enable_cascade)

        self.tau_route = float(tau_route)
        self.beta_guard = float(beta_guard)
        self.eta_ood = float(eta_ood)
        self.nu_max = float(nu_max)
        self.z_cert = float(z_cert)

        self.W_base = (self.D + 31) // 32
        self.byte_budget = 4 * self.W_base * self.B_target

        # Pillar 2: Radial projection extraction along unit centroid axes v_k = c_k / ||c_k||_2
        if self.enable_radial:
            rad_x = torch.empty(self.N, dtype=torch.float32, device=self.device)
            for ns in range(0, self.N, 65536):
                ne = min(self.N, ns + 65536)
                vk = partition.V_rad[partition.assign_sorted[ns:ne]]
                rx = partition.get_R(ns, ne)
                rad_x[ns:ne] = (rx * vk).sum(dim=-1)
            self.radial_proj_x = rad_x.contiguous()
        else:
            self.radial_proj_x = torch.zeros(self.N, dtype=torch.float32, device=self.device)

        def get_R_tan_slice(s: int, e: int) -> torch.Tensor:
            rx = partition.get_R(s, e)
            if self.enable_radial:
                vk = partition.V_rad[partition.assign_sorted[s:e]]
                rx = rx - self.radial_proj_x[s:e].unsqueeze(-1) * vk
            return rx

        # Pillar 1 & 3a: Per-cluster unit-sphere PCA and BBP eigenvalue shrinkage
        max_loc_r = min(32, max(4, (self.D // 16) * 4))
        self.r_route = min(16, max_loc_r)
        W_cells = torch.zeros((self.K, self.D, max_loc_r), dtype=torch.float32, device=self.device)
        bbp_excess = torch.zeros((self.K, max_loc_r), dtype=torch.float32, device=self.device)
        tau_cell = torch.zeros(self.K, dtype=torch.float32, device=self.device)

        bbp_oos_eigs_sum = torch.zeros(max_loc_r, dtype=torch.float64, device=self.device)
        loc_tot_sum = 0.0
        loc_n_sum = 0
        offsets_cpu = partition.offsets.cpu().numpy()

        if self.enable_routing or self.enable_local_spikes:
            med_radii = torch.zeros(self.K, dtype=torch.float32, device=self.device)
            for k_id in range(self.K):
                s_i, e_i = int(offsets_cpu[k_id]), int(offsets_cpu[k_id + 1])
                if e_i > s_i:
                    med_radii[k_id] = partition.base_norm[s_i:e_i].median()
            valid_meds = med_radii[med_radii > 1e-8]
            global_med_rho = float(valid_meds.median().item()) if valid_meds.numel() > 0 else 1.0

            for k_id in range(self.K):
                s_i, e_i = int(offsets_cpu[k_id]), int(offsets_cpu[k_id + 1])
                nk = e_i - s_i
                if nk <= 0:
                    continue
                rho_k = float(med_radii[k_id].item())
                if nk <= max_loc_r + 4 or rho_k < 1e-6:
                    tau_cell[k_id] = 0.0
                    continue

                Rk = get_R_tan_slice(s_i, e_i)
                tot_v = float((Rk * Rk).sum().item() / nk)
                Rk_dir = F.normalize(Rk, dim=-1)

                if nk < self.D:
                    Gram = (Rk_dir @ Rk_dir.T) / nk
                    ev, ug = torch.linalg.eigh(Gram)
                    ev_top = ev[-max_loc_r:].flip(0).clamp(min=1e-10)
                    ug_top = ug[:, -max_loc_r:].flip(1)
                    Vk = F.normalize(Rk_dir.T @ ug_top, dim=0)
                else:
                    Cov = (Rk_dir.T @ Rk_dir) / nk
                    ev, va = torch.linalg.eigh(Cov)
                    ev_top = ev[-max_loc_r:].flip(0).clamp(min=1e-10)
                    Vk = va[:, -max_loc_r:].flip(1)

                if self.enable_radial:
                    vk = partition.V_rad[k_id]
                    Vk = Vk - vk.unsqueeze(-1) * (vk.unsqueeze(0) @ Vk)
                    Vk, _ = torch.linalg.qr(Vk)

                sig2_dir = max(1e-10, (1.0 - float(ev_top.sum().item())) / max(1, self.D - max_loc_r))
                gamma = float(self.D) / float(nk)
                mp_edge = sig2_dir * ((1.0 + math.sqrt(gamma)) ** 2)
                above = ev_top > mp_edge * 1.05
                disc = ((ev_top + sig2_dir * (1.0 - gamma)) ** 2 - 4.0 * sig2_dir * ev_top).clamp(min=0.0).sqrt()
                ell = 0.5 * (ev_top + sig2_dir * (1.0 - gamma) + disc) - sig2_dir
                ell = torch.where(above, ell.clamp(min=1e-10), torch.zeros_like(ell))
                rg = gamma * ((sig2_dir / ell.clamp(min=1e-8)) ** 2)
                rho2 = torch.where(
                    above & (rg < 1.0),
                    (1.0 - rg) / (1.0 + gamma * (sig2_dir / ell.clamp(min=1e-8))),
                    torch.zeros_like(ell),
                )
                deb_dir = (rho2 * ell).clamp(min=0.0)
                tilde_rho = 0.0 if (rho_k > 1.35 * global_med_rho) else min(rho_k, global_med_rho)

                W_cells[k_id] = Vk
                bbp_excess[k_id] = (tilde_rho ** 2) * deb_dir
                tau_cell[k_id] = self.tau_route * math.sqrt(2.0 * math.log(max(2.0, float(nk))))

                sig2_var = tot_v * sig2_dir
                deb_ex_var = tot_v * deb_dir
                bbp_oos_eigs_sum += (sig2_var + deb_ex_var).double() * nk
                loc_tot_sum += tot_v * nk
                loc_n_sum += nk

        # Pooled tangential covariance spectrum on sample
        g_rng = torch.Generator(device=self.device)
        g_rng.manual_seed(seed)
        s_n = min(self.N, 65536)
        s_idx = torch.randperm(self.N, generator=g_rng, device=self.device)[:s_n]
        R_sub = partition.get_R_idx(s_idx)
        if self.enable_radial:
            vk_sub = partition.V_rad[partition.assign_sorted[s_idx]]
            R_sub = R_sub - self.radial_proj_x[s_idx].unsqueeze(-1) * vk_sub
        g_evals, _ = torch.linalg.eigh((R_sub.T @ R_sub) / s_n)
        g_evals = g_evals.flip(0).clamp(min=1e-10)

        # Pillar 3b: Closed-form OOD-aware iso-byte budget selection
        mean_loc_eigs = (
            (bbp_oos_eigs_sum / max(1, loc_n_sum)).float()
            if loc_n_sum > 0
            else torch.zeros(max_loc_r, device=self.device)
        )
        mean_loc_tot = (loc_tot_sum / max(1, loc_n_sum)) if loc_n_sum > 0 else float(g_evals.sum().item())

        self.quant_cfg: SpectralHaarConfig = select_hybrid_budget(
            D=self.D,
            B_target=self.B_target,
            g_evals=g_evals,
            mean_loc_eigs=mean_loc_eigs,
            mean_loc_tot=mean_loc_tot,
            max_loc_r=max_loc_r,
            enable_local_spikes=self.enable_local_spikes,
            enable_spectral_bands=self.enable_spectral_bands,
            eta_ood=self.eta_ood,
            nu_max=self.nu_max,
        )
        self.r_spike = self.quant_cfg.r_spike
        self.W_H = self.quant_cfg.W_H
        self.B_H = self.quant_cfg.B_H
        self.W_T = self.quant_cfg.W_T
        self.B_T = self.quant_cfg.B_T
        self.D_H_amb = self.quant_cfg.D_H_amb
        self.D_H_code = self.quant_cfg.D_H_code
        self.D_T_amb = self.quant_cfg.D_T_amb
        self.D_T_code = self.quant_cfg.D_T_code

        # Shared FP16 Tensor-Core projection matrix for coarse routing and local spikes
        max_proj_r = max(self.r_route if self.enable_routing else 0, self.r_spike)
        self.max_proj_r = max_proj_r
        if max_proj_r > 0:
            W_proj = W_cells[:, :, :max_proj_r].contiguous()
            self.W_proj_flat_fp16 = W_proj.permute(1, 0, 2).reshape(self.D, self.K * max_proj_r).half().contiguous()
            self.b_proj = torch.bmm(partition.C.unsqueeze(1), W_proj).squeeze(1).contiguous()
        else:
            self.W_proj_flat_fp16 = torch.empty(0, dtype=torch.float16, device=self.device)
            self.b_proj = torch.empty(0, dtype=torch.float32, device=self.device)

        self.bbp_route = bbp_excess[:, :self.r_route].contiguous()
        self.tau_cell = tau_cell.contiguous()

        # Encode INT8x4 local spikes in compact chunks
        if self.r_spike > 0:
            W_sp = W_cells[:, :, :self.r_spike].contiguous()
            z_x = torch.empty((self.N, self.r_spike), dtype=torch.float32, device=self.device)
            for ns in range(0, self.N, 4096):
                ne = min(self.N, ns + 4096)
                Wb = W_sp[partition.assign_sorted[ns:ne]]
                rb = get_R_tan_slice(ns, ne)
                z_x[ns:ne] = torch.bmm(rb.unsqueeze(1), Wb).squeeze(1)
            z_amax = z_x.abs().amax(dim=-1).clamp(min=1e-8)
            self.spike_scale_x = (z_amax / 127.0).contiguous()
            z_i8 = torch.round(z_x / self.spike_scale_x.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8)
            self.spike_i8x4 = pack_int8_x4(z_i8)
            del z_x
        else:
            W_sp = None
            self.spike_i8x4 = torch.empty(0, dtype=torch.int32, device=self.device)
            self.spike_scale_x = torch.empty(0, dtype=torch.float32, device=self.device)

        def get_R_rem_slice(s: int, e: int) -> torch.Tensor:
            rb = get_R_tan_slice(s, e)
            if self.r_spike > 0:
                for cs in range(0, e - s, 4096):
                    ce = min(e - s, cs + 4096)
                    Wb = W_sp[partition.assign_sorted[s + cs : s + ce]]
                    rc_sub = rb[cs:ce]
                    zb = torch.bmm(rc_sub.unsqueeze(1), Wb).squeeze(1)
                    rb[cs:ce] = rc_sub - torch.bmm(zb.unsqueeze(1), Wb.transpose(1, 2)).squeeze(1)
            return rb

        def encode_projected_chunks(proj_mat: torch.Tensor, d_code: int, b_bits: int):
            norms = torch.empty(self.N, dtype=torch.float32, device=self.device)
            msb_l, ref_l, al_l, sc_l = [], [], [], []
            for ns in range(0, self.N, 65536):
                ne = min(self.N, ns + 65536)
                rc = get_R_rem_slice(ns, ne) @ proj_mat
                nm = rc.norm(dim=-1).clamp(min=1e-8)
                norms[ns:ne] = nm
                ms, rf, al, sc = encode_band_bitplanes32(rc / nm.unsqueeze(-1), d_code, b_bits)
                msb_l.append(ms)
                if b_bits > 1:
                    ref_l.append(rf)
                    sc_l.append(sc)
                al_l.append(al)
            msb_all = torch.cat(msb_l, dim=0).contiguous()
            ref_all = (
                torch.cat(ref_l, dim=0).contiguous()
                if b_bits > 1
                else torch.empty(0, dtype=torch.int32, device=self.device)
            )
            al_all = torch.cat(al_l, dim=0).contiguous()
            sc_all = (
                torch.cat(sc_l, dim=0).contiguous()
                if b_bits > 1
                else torch.empty(0, dtype=torch.float32, device=self.device)
            )
            return norms.contiguous(), msb_all, ref_all, al_all, sc_all

        # Level-2 global spectral-Haar rotation and split MSB / Refinement bit-plane packing
        if self.W_H > 0:
            s_n2 = min(s_n, 8192)
            R_rem_sub = R_sub[:s_n2]
            if self.r_spike > 0:
                Wb_sub = W_sp[partition.assign_sorted[s_idx[:s_n2]]]
                zb_sub = torch.bmm(R_rem_sub.unsqueeze(1), Wb_sub).squeeze(1)
                R_rem_sub = R_rem_sub - torch.bmm(zb_sub.unsqueeze(1), Wb_sub.transpose(1, 2)).squeeze(1)
            _, evecs2 = torch.linalg.eigh((R_rem_sub.T @ R_rem_sub) / s_n2)
            U_eig = evecs2.flip(1).contiguous()
            U_H = U_eig[:, : self.D_H_amb].contiguous()
            U_T = U_eig[:, self.D_H_amb :].contiguous()
            P_H = random_orthogonal(self.D_H_amb, self.device, seed=seed + 11)
            P_T = random_orthogonal(self.D_T_amb, self.device, seed=seed + 22)
            self.M_H = (U_H @ P_H).contiguous()
            self.M_T = (U_T @ P_T[:, : self.D_T_code] * math.sqrt(float(self.D_T_amb) / float(self.D_T_code))).contiguous()
            self.M_all = torch.cat([self.M_H, self.M_T], dim=1).contiguous()

            self.head_norm_x, self.head_msb, self.head_ref, self.head_alpha1, self.head_scaleB = encode_projected_chunks(
                self.M_H, self.D_H_code, self.B_H
            )
            M_T_full = (U_T @ P_T).contiguous()
            self.tail_norm_x, self.tail_msb, self.tail_ref, self.tail_alpha1, self.tail_scaleB = encode_projected_chunks(
                M_T_full, self.D_T_code, self.B_T
            )
            del M_T_full
        else:
            P_T = random_orthogonal(self.D, self.device, seed=seed + 22)
            self.M_H = None
            self.M_T = (P_T[:, : self.D_T_code] * math.sqrt(float(self.D) / float(self.D_T_code))).contiguous()
            self.M_all = self.M_T

            self.head_msb = torch.empty(0, dtype=torch.int32, device=self.device)
            self.head_ref = torch.empty(0, dtype=torch.int32, device=self.device)
            self.head_norm_x = torch.empty(0, dtype=torch.float32, device=self.device)
            self.head_alpha1 = torch.empty(0, dtype=torch.float32, device=self.device)
            self.head_scaleB = torch.empty(0, dtype=torch.float32, device=self.device)

            self.tail_norm_x, self.tail_msb, self.tail_ref, self.tail_alpha1, self.tail_scaleB = encode_projected_chunks(
                P_T, self.D_T_code, self.B_T
            )
        del R_sub

        self.D_tot_code = self.D_H_code + self.D_T_code
        self.Mc = (partition.C @ self.M_all).contiguous()
        self.Mv = (partition.V_rad @ self.M_all).contiguous()
        if self.r_spike > 0:
            self.MW_sp_fp16 = torch.einsum("kdr,dc->krc", W_sp, self.M_all).half().contiguous()
        else:
            self.MW_sp_fp16 = torch.empty(0, dtype=torch.float16, device=self.device)

        torch.cuda.synchronize(self.device)
        self.build_time_s = partition.kmeans_time_s + (time.perf_counter() - t0)

    @classmethod
    def from_vectors(
        cls,
        X: torch.Tensor,
        nlist: int | None = None,
        bpd: int = 2,
        metric: str = "l2",
        kmeans_seed: int = 42,
        **kwargs,
    ) -> "HERAIndex":
        """Convenience constructor that partitions X via GPU k-means and builds HERAIndex."""
        N = X.shape[0]
        if nlist is None:
            nlist = 1024 if N >= 200000 else max(16, min(256, N // 64))
        part = IVFPartition(X, nlist=nlist, metric=metric, seed=kmeans_seed)
        return cls(part, bpd=bpd, **kwargs)

    def memory_info(self) -> dict:
        """Returns code byte budget, Pass-1/Pass-2 bit widths, and total GPU HBM index size."""
        code_bytes = self.quant_cfg.code_bytes
        coarse_pass1_bits = self.r_spike * 8 + 32 * self.W_H + 32 * self.W_T
        ref_pass2_bits = 32 * self.W_H * max(0, self.B_H - 1) + 32 * self.W_T * max(0, self.B_T - 1)
        meta_scalars = 8 + (4 if self.W_H > 0 else 0) + (2 if self.r_spike > 0 else 0)
        tot_mb = (
            self.N * (code_bytes + meta_scalars)
            + self.K * self.D * 4
            + (self.K * self.D * self.max_proj_r * 2)
        ) / (1024.0 ** 2)
        return {
            "code_bytes_per_vec": code_bytes,
            "code_bpd": round(code_bytes * 8.0 / self.D, 3),
            "pass1_bpd": round(coarse_pass1_bits / float(self.D), 3),
            "pass2_bpd": round(ref_pass2_bits / float(self.D), 3),
            "total_index_mb": round(tot_mb, 2),
            "compression_vs_fp32": round((self.N * self.D * 4.0) / max(1.0, float(self.N * code_bytes)), 2),
            "config": self.quant_cfg.summary(),
        }

    @torch.inference_mode()
    def search(
        self,
        queries: torch.Tensor,
        nprobe: int = 32,
        topk: int = 10,
        return_details: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | SearchOutput:
        """
        Executes online GPU search for a batch of queries [Q, D].
        Returns (indices [Q, topk], squared_distances [Q, topk]), or SearchOutput when return_details=True.
        """
        if queries.ndim != 2 or queries.shape[1] != self.D:
            raise ValueError(f"Expected queries of shape [Q, {self.D}], got {tuple(queries.shape)}.")
        if topk < 1 or topk > 100:
            raise ValueError(f"topk ({topk}) must be in [1, 100].")

        ext = load_hera_cuda()
        queries = queries.to(device=self.device, dtype=torch.float32)
        if self.part.normalize_queries:
            queries = F.normalize(queries, p=2, dim=-1, eps=1e-12)
        queries = queries.contiguous()

        k_probe = min(int(nprobe), self.K)
        q_sq_2d = (queries * queries).sum(dim=-1, keepdim=True)
        q_sq_1d = q_sq_2d.squeeze(-1).contiguous()
        d2_qc = (q_sq_2d + self.part.c_sq.unsqueeze(0) - 2.0 * (queries @ self.part.C.T)).clamp_(min=0.0)

        if self.max_proj_r > 0:
            raw_proj_fp16 = (queries.half() @ self.W_proj_flat_fp16).contiguous()
        else:
            raw_proj_fp16 = self.W_proj_flat_fp16

        if self.enable_routing and self.max_proj_r > 0:
            score_cells = ext.hera_ellipsoid_score(
                d2_qc,
                raw_proj_fp16,
                self.b_proj,
                self.bbp_route,
                self.tau_cell,
                self.max_proj_r,
                self.r_route,
                self.beta_guard,
            )
            _, top_cells_i64 = torch.topk(score_cells, k=k_probe, dim=-1, largest=False)
            q_d2_sel = torch.gather(d2_qc, 1, top_cells_i64).contiguous()
        else:
            vals, top_cells_i64 = torch.topk(d2_qc, k=k_probe, dim=-1, largest=False)
            q_d2_sel = vals.contiguous()

        top_cells = top_cells_i64.to(torch.int32).contiguous()
        qM = (queries @ self.M_all).contiguous()

        (
            q_rad_sel,
            q_spike_i8x4,
            q_spike_scale,
            qh_planes,
            qh_sc,
            qh_mn,
            qh_su,
            qh_nm,
            qt_planes,
            qt_sc,
            qt_mn,
            qt_su,
            qt_nm,
        ) = ext.hera_prepare_queries(
            top_cells,
            q_sq_1d,
            q_d2_sel,
            self.part.c_sq,
            self.part.c_norm,
            qM,
            self.Mc,
            self.Mv,
            raw_proj_fp16,
            self.b_proj,
            self.MW_sp_fp16,
            self.K,
            self.max_proj_r,
            self.r_spike,
            self.D_H_code,
            self.W_H,
            self.D_T_code,
            self.W_T,
            self.enable_radial,
        )

        out_idx, out_d2, out_stats = ext.hera_search(
            top_cells,
            self.part.offsets,
            self.part.sorted_ids,
            self.spike_i8x4,
            self.spike_scale_x,
            self.radial_proj_x,
            self.part.base_d2,
            self.head_msb,
            self.head_ref,
            self.head_norm_x,
            self.head_alpha1,
            self.head_scaleB,
            self.tail_msb,
            self.tail_ref,
            self.tail_norm_x,
            self.tail_alpha1,
            self.tail_scaleB,
            q_d2_sel,
            q_rad_sel,
            q_spike_i8x4,
            q_spike_scale,
            qh_planes,
            qh_sc,
            qh_mn,
            qh_su,
            qh_nm,
            qt_planes,
            qt_sc,
            qt_mn,
            qt_su,
            qt_nm,
            self.D_H_code,
            self.D_H_amb,
            self.B_H,
            self.D_T_code,
            self.D_T_amb,
            self.B_T,
            topk,
            self.enable_cascade,
            float(self.z_cert),
        )

        if not return_details:
            return out_idx, out_d2

        mem = self.memory_info()
        tot_sc = int(out_stats[:, 0].sum().item())
        tot_rf = int(out_stats[:, 1].sum().item())
        has_ref = mem["pass2_bpd"] > 0
        ref_frac = (tot_rf / max(1, tot_sc)) if has_ref else 0.0
        prune_pct = (100.0 * (1.0 - ref_frac)) if has_ref else 0.0
        eff_bpd = mem["pass1_bpd"] + ref_frac * mem["pass2_bpd"]
        return SearchOutput(
            indices=out_idx,
            distances=out_d2,
            stats=out_stats,
            top_cells=top_cells,
            prune_pct=round(prune_pct, 2),
            eff_bpd=round(eff_bpd, 3),
        )
