"""Closed-form OOD-aware spectral-Haar budget optimizer and multi-bit bit-plane encoder."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from ._ext import load_hera_cuda

KAPPA_BY_BITS = {
    1: 0.5708,
    2: 0.1320,
    3: 0.0345,
    4: 0.0095,
}


@dataclass(frozen=True)
class SpectralHaarConfig:
    """Offline-selected iso-byte hybrid quantization layout."""

    r_spike: int
    W_H: int
    B_H: int
    W_T: int
    B_T: int
    D_H_amb: int
    D_H_code: int
    D_T_amb: int
    D_T_code: int

    @property
    def code_bytes(self) -> int:
        return self.r_spike + 4 * self.W_H * self.B_H + 4 * self.W_T * self.B_T

    def summary(self) -> str:
        return (
            f"r={self.r_spike}, H={self.D_H_code}@{self.B_H}b, "
            f"T={self.D_T_code}/{self.D_T_amb}@{self.B_T}b"
        )


def pack_int8_x4(mat_i8: torch.Tensor) -> torch.Tensor:
    """Packs contiguous int8 [N, r_spike] (r_spike % 4 == 0) into int32 [N, r_spike // 4] for __dp4a."""
    if mat_i8.dtype != torch.int8 or mat_i8.shape[1] % 4 != 0:
        raise ValueError("mat_i8 must have dtype int8 and width divisible by 4.")
    return mat_i8.contiguous().view(torch.int32)


def encode_band_bitplanes32(
    U_full: torch.Tensor,
    D_code: int,
    B: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Encodes the first D_code coordinates of unit-norm Haar-rotated vectors U_full [N, D_amb]
    at B in {1, 2, 3, 4} bits into 32-bit uint32 MSB and Refinement bit-planes.
    """
    ext = load_hera_cuda()
    N, D_amb = U_full.shape
    Ub = U_full[:, :D_code].contiguous()
    alpha_full = ((U_full.abs().sum(dim=-1)) / math.sqrt(D_amb)).clamp(min=1e-4).contiguous()

    if B == 1:
        q_int = (Ub >= 0).to(torch.uint8)
        msb, ref = ext.pack_base_bitplanes32(q_int, 1)
        scale_Bb = torch.empty(0, dtype=torch.float32, device=U_full.device)
        return msb, ref, alpha_full, scale_Bb

    half_levels = (1 << (B - 1)) - 0.5
    s_grid = torch.linspace(0.20, 1.65, steps=16, device=U_full.device) * math.sqrt(D_amb) * half_levels
    best_al = torch.full((N,), -1.0, device=U_full.device)
    best_scale = torch.ones((N,), dtype=torch.float32, device=U_full.device)
    best_q = torch.zeros((N, D_code), dtype=torch.uint8, device=U_full.device)
    ratio_sqrt = math.sqrt(float(D_code) / float(D_amb))
    max_mag = (1 << (B - 1)) - 1
    mid_code = 1 << (B - 1)

    chunk = 65536
    for ns in range(0, N, chunk):
        ne = min(N, ns + chunk)
        uf = U_full[ns:ne]
        b_al = best_al[ns:ne]
        b_sc = best_scale[ns:ne]
        b_qi = best_q[ns:ne]
        for s_val in s_grid:
            mag = torch.floor(uf.abs() * s_val).clamp_(0, max_mag)
            q_code_full = torch.where(uf >= 0, mid_code + mag, mid_code - 1 - mag)
            centered = q_code_full - half_levels
            norm_c = centered.norm(dim=-1).clamp_(min=1e-8)
            al = (centered * uf).sum(dim=-1) / norm_c
            better = al > b_al
            if better.any():
                b_al = torch.where(better, al, b_al)
                b_sc = torch.where(better, 1.0 / (ratio_sqrt * norm_c * al.clamp(min=1e-4)), b_sc)
                b_qi = torch.where(better.unsqueeze(-1), q_code_full[:, :D_code].to(torch.uint8), b_qi)
        best_al[ns:ne] = b_al
        best_scale[ns:ne] = b_sc
        best_q[ns:ne] = b_qi

    msb, ref = ext.pack_base_bitplanes32(best_q.contiguous(), B)
    return msb, ref, alpha_full, best_scale.contiguous()


def select_hybrid_budget(
    D: int,
    B_target: int,
    g_evals: torch.Tensor,
    mean_loc_eigs: torch.Tensor,
    mean_loc_tot: float,
    max_loc_r: int,
    enable_local_spikes: bool = True,
    enable_spectral_bands: bool = True,
    eta_ood: float = 0.18,
    nu_max: float = 3.5,
) -> SpectralHaarConfig:
    """
    Closed-form OOD-aware iso-byte budget optimizer over:
      r_spike + 4 * W_H * B_H + 4 * W_T * B_T <= 4 * ceil(D / 32) * B_target,  W_T >= 1.
    """
    W_base = (D + 31) // 32
    byte_budget = 4 * W_base * B_target
    glob_tot = float(g_evals.sum().item())

    cand_r_list = [0]
    if enable_local_spikes:
        for rc in (4, 8, 12, 16, 24, 32):
            if rc <= max_loc_r and rc <= byte_budget // 3:
                cand_r_list.append(rc)

    best_cfg = (0, 0, B_target, W_base, B_target)
    best_obj = 1e30

    for r_loc in cand_r_list:
        rem_bytes = byte_budget - r_loc
        if rem_bytes < 4 or rem_bytes % 4 != 0:
            continue
        rem_word_bits = rem_bytes // 4

        loc_frac = float(mean_loc_eigs[:r_loc].sum().item()) / max(1e-12, mean_loc_tot) if r_loc > 0 else 0.0
        rem_energy_scale = max(0.05, 1.0 - loc_frac)
        loc_err = loc_frac * (0.0002 / max(1, r_loc))

        # Family A: Single-band unbiased Haar representation (W_H = 0)
        single_bt_cands = [B_target] + ([3] if (B_target == 4 and r_loc > 0) else [])
        for bt_s in single_bt_cands:
            if rem_word_bits % bt_s != 0:
                continue
            W_T = min(W_base, rem_word_bits // bt_s)
            D_T_code = min(D, 32 * W_T)
            if D_T_code >= max(32, D // 3):
                rat_T = float(D) / float(D_T_code)
                v_T = (rat_T * (1.0 + KAPPA_BY_BITS[bt_s]) - 1.0) / max(1, D - 1)
                obj = loc_err + rem_energy_scale * v_T
                thresh = 1.0 if (r_loc == 0 and bt_s == B_target) else 0.985
                if obj < best_obj * thresh:
                    best_obj = obj
                    best_cfg = (r_loc, 0, bt_s, W_T, bt_s)

        # Family B: Two-band Spectral Head + Mandatory Unbiased Haar Tail (W_T >= 1)
        if enable_spectral_bands and W_base >= 3:
            if B_target == 1:
                bh_bt_pairs = [(4, 1), (3, 1), (2, 1)]
            elif B_target == 2:
                bh_bt_pairs = [(4, 1), (3, 1), (4, 2), (3, 2)]
            else:
                bh_bt_pairs = [(4, 3), (4, 2), (3, 2)]

            for B_H, B_T in bh_bt_pairs:
                for W_H in range(1, W_base):
                    D_H = 32 * W_H
                    if D_H >= D - 32:
                        break
                    D_T_amb = D - D_H
                    rem_for_tail = rem_word_bits - W_H * B_H
                    if rem_for_tail <= 0 or rem_for_tail % B_T != 0:
                        continue
                    W_T = min((D_T_amb + 31) // 32, rem_for_tail // B_T)
                    D_T_code = min(D_T_amb, 32 * W_T)
                    if D_T_code < 32 or (float(D_T_amb) / float(D_T_code)) > nu_max:
                        continue

                    raw_h_frac = float(g_evals[:D_H].sum().item()) / max(1e-12, glob_tot)
                    p_H_base = max(float(D_H) / D, (raw_h_frac - 0.65 * loc_frac) / max(0.1, 1.0 - 0.65 * loc_frac))
                    p_H_base = min(0.96, p_H_base)
                    p_T_base = 1.0 - p_H_base

                    q_H = (1.0 - eta_ood) * p_H_base + eta_ood * (float(D_H) / D)
                    q_T = 1.0 - q_H

                    v_H = KAPPA_BY_BITS[B_H] / max(1, D_H - 1)
                    rat_T = float(D_T_amb) / float(D_T_code)
                    v_T = (rat_T * (1.0 + KAPPA_BY_BITS[B_T]) - 1.0) / max(1, D_T_amb - 1)

                    exact_two_band_var = loc_err + rem_energy_scale * (p_H_base * q_H * v_H + p_T_base * q_T * v_T)
                    if exact_two_band_var < best_obj * 0.985:
                        best_obj = exact_two_band_var
                        best_cfg = (r_loc, W_H, B_H, W_T, B_T)

    r_spike, W_H, B_H, W_T, B_T = best_cfg
    D_H_amb = 32 * W_H
    D_H_code = D_H_amb
    D_T_amb = D - D_H_amb
    D_T_code = min(D_T_amb, 32 * W_T)
    return SpectralHaarConfig(
        r_spike=r_spike,
        W_H=W_H,
        B_H=B_H,
        W_T=W_T,
        B_T=B_T,
        D_H_amb=D_H_amb,
        D_H_code=D_H_code,
        D_T_amb=D_T_amb,
        D_T_code=D_T_code,
    )
