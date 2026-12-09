#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Directed-pair (donor H -> acceptor O) feature extractor for HB classification.

For each instantaneous MD frame (`snap_*.gro`) and its corresponding Inherent Structure
(`quench_steep_*.gro`, plus optional `quench_sd0_*.gro`), extracts every directed
hydrogen-bond candidate (donor molecule i, donor proton h in {1, 2}, acceptor molecule j != i)
within `oo_cutoff` (default 0.50 nm).

Feature groups:
  - Level 1 / 2 (core 2-body directed geometry & pair energy):
      r_OO, r_HO, theta_OOH (deg), theta_OHO (deg), E_pair (kJ/mol)
  - Level 3 (complete 2-body 9 interatomic distances, ordered canonically for donor i, proton h -> acceptor j):
      r_OO, r_Hd_Oa (= r_HO), r_Hother_Oa, r_Od_Ha_min, r_Od_Ha_max,
      r_Hd_Ha_min, r_Hd_Ha_max, r_Hother_Ha_min, r_Hother_Ha_max
      (invariant under swapping acceptor's two equivalent hydrogens!)
  - Level 4 (many-body & competition environment features):
      r_HO_2nd_for_H      : 2nd-closest acceptor O to the same donor proton (i, h)
      dr_HO_2nd_minus_1st : r_HO_2nd_for_H - r_HO (competition gap for this proton; negative if j isn't even closest!)
      is_closest_O_for_H  : 1 if j is the nearest O to (i, h), else 0
      r_HO_best_for_H     : shortest O distance to (i, h) across all other molecules
      r_HO_other_best_to_Oa : shortest intermolecular H->O_a distance from any molecule k != i
      r_HO_2nd_to_Oa      : 2nd shortest intermolecular H->O_a distance from k != i
      r_HO_3rd_to_Oa      : 3rd shortest intermolecular H->O_a distance from k != i
      n_O_within_035_d    : local O coordination (<0.35 nm) around donor O_i
      n_O_within_035_a    : local O coordination (<0.35 nm) around acceptor O_j
      n_O_within_045_d    : local O density (<0.45 nm) around donor O_i
      n_O_within_045_a    : local O density (<0.45 nm) around acceptor O_j
      cn_d2_1..cn_d2_6    : 6 smallest common-neighbor d_ik^2 + d_jk^2 (k != i, j)
  - Ground-truth IS targets:
      r_HO_IS             : intermolecular distance H(i,h) -> O(j) in the quenched IS
      r_OO_IS             : O_i -> O_j distance in the quenched IS
      hb_IS_0245          : 1 if r_HO_IS < 0.245 nm else 0
      hb_IS_0235          : 1 if r_HO_IS < 0.235 nm else 0
      hb_IS_0255          : 1 if r_HO_IS < 0.255 nm else 0
      hb_IS_sd0_0245      : -1 if unavailable, else 0/1 from quench_sd0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

# TIP4P/Ice force-field constants
SIGMA_OO = 0.31668
EPSILON_OO = 0.88211
Q_H = 0.5897
Q_M = -1.1794
F_ELEC = 138.935457520287
CHARGES = np.array([Q_H, Q_H, Q_M], dtype=np.float64)
Q_PROD = CHARGES[:, None] * CHARGES[None, :]


def read_gro(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    n_atoms = int(lines[1].strip())
    n_mol = n_atoms // 4
    coords = np.empty((n_atoms, 3), dtype=np.float64)
    for idx in range(n_atoms):
        line = lines[2 + idx]
        coords[idx, 0] = float(line[20:28])
        coords[idx, 1] = float(line[28:36])
        coords[idx, 2] = float(line[36:44])
    box = np.array([float(x) for x in lines[2 + n_atoms].split()[:3]], dtype=np.float64)
    return coords.reshape(n_mol, 4, 3), box


def unwrap_molecules(coords: np.ndarray, box: np.ndarray) -> np.ndarray:
    out = coords.copy()
    o_pos = out[:, 0:1, :]
    delta = out[:, 1:, :] - o_pos
    delta -= box[None, None, :] * np.round(delta / box[None, None, :])
    out[:, 1:, :] = o_pos + delta
    return out


def compute_is_r_ho(coords: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return r_OO_IS (N, N) and r_HO_IS (N, 2, N) for all directed (i, h -> j)."""
    coords = unwrap_molecules(coords, box)
    o_pos = coords[:, 0, :]
    oh1 = coords[:, 1, :] - o_pos
    oh2 = coords[:, 2, :] - o_pos
    d_oo = o_pos[None, :, :] - o_pos[:, None, :]
    d_oo -= box[None, None, :] * np.round(d_oo / box[None, None, :])
    r_oo = np.linalg.norm(d_oo, axis=-1)
    r_h1o = np.linalg.norm(d_oo - oh1[:, None, :], axis=-1)
    r_h2o = np.linalg.norm(d_oo - oh2[:, None, :], axis=-1)
    np.fill_diagonal(r_oo, np.inf)
    np.fill_diagonal(r_h1o, np.inf)
    np.fill_diagonal(r_h2o, np.inf)
    r_ho = np.stack([r_h1o, r_h2o], axis=1)  # (N, 2, N)
    return r_oo, r_ho


def extract_frame_df(
    snap_path: Path,
    is_path: Path,
    sd0_path: Path | None,
    state_name: str,
    frame_id: int,
    oo_cutoff: float = 0.50,
) -> pd.DataFrame:
    coords, box = read_gro(snap_path)
    coords = unwrap_molecules(coords, box)
    n_mol = coords.shape[0]

    o_pos = coords[:, 0, :]
    oh = coords[:, 1:3, :] - o_pos[:, None, :]  # (N, 2, 3)

    # All O-O minimum image vectors: d_oo[i, j] = O_j - O_i
    d_oo = o_pos[None, :, :] - o_pos[:, None, :]
    d_oo -= box[None, None, :] * np.round(d_oo / box[None, None, :])
    r_oo = np.linalg.norm(d_oo, axis=-1)
    np.fill_diagonal(r_oo, np.inf)
    r_oo2 = r_oo ** 2

    # All intermolecular H->O distances: r_ho[i, h, j] = |O_j - H_{i,h}|
    vec_ho = d_oo[:, None, :, :] - oh[:, :, None, :]  # (N, 2, N, 3)
    r_ho = np.linalg.norm(vec_ho, axis=-1)            # (N, 2, N)
    diag = np.arange(n_mol)
    r_ho[diag, :, diag] = np.inf

    # Precompute for each proton (i, h): sorted top-2 nearest O distances and indices
    top2_idx = np.argpartition(r_ho, 2, axis=2)[:, :, :2]  # (N, 2, 2)
    top2_val = np.take_along_axis(r_ho, top2_idx, axis=2)
    order = np.argsort(top2_val, axis=2)
    best_o_idx = np.take_along_axis(top2_idx, order[:, :, 0:1], axis=2)[:, :, 0]   # (N, 2)
    best_o_dist = np.take_along_axis(top2_val, order[:, :, 0:1], axis=2)[:, :, 0]  # (N, 2)
    second_o_dist = np.take_along_axis(top2_val, order[:, :, 1:2], axis=2)[:, :, 0]  # (N, 2)

    # Precompute for each acceptor O_j: sorted incoming H distances from all molecules (with molecule id)
    # Reshape r_ho as (2N, N): row = 2*i + h, col = j
    r_ho_flat = r_ho.reshape(2 * n_mol, n_mol)
    # Top 6 incoming protons per acceptor O_j (enough to exclude donor i's 2 protons and get top 3 others)
    inc_idx = np.argpartition(r_ho_flat, 6, axis=0)[:6, :]  # (6, N)
    inc_val = np.take_along_axis(r_ho_flat, inc_idx, axis=0)
    inc_ord = np.argsort(inc_val, axis=0)
    inc_idx = np.take_along_axis(inc_idx, inc_ord, axis=0)  # (6, N)
    inc_val = np.take_along_axis(inc_val, inc_ord, axis=0)  # (6, N)
    inc_mol = inc_idx // 2  # (6, N)

    # Local oxygen coordination counts
    n_o_035 = (r_oo < 0.35).sum(axis=1)  # (N,)
    n_o_045 = (r_oo < 0.45).sum(axis=1)  # (N,)

    # Ground truth IS distances
    is_coords, is_box = read_gro(is_path)
    r_oo_is, r_ho_is = compute_is_r_ho(is_coords, is_box)

    if sd0_path is not None and sd0_path.exists():
        sd0_coords, sd0_box = read_gro(sd0_path)
        _, r_ho_sd0 = compute_is_r_ho(sd0_coords, sd0_box)
    else:
        r_ho_sd0 = None

    # Candidate ordered molecule pairs (i, j) with r_OO < oo_cutoff
    pair_i, pair_j = np.where(r_oo < oo_cutoff)
    n_pairs = len(pair_i)

    # Compute exact TIP4P/Ice E_pair(i, j) and full 9 interatomic distances for all (pair_i, pair_j)
    shift = (o_pos[pair_i] + d_oo[pair_i, pair_j]) - o_pos[pair_j]  # (P, 3)
    sites_i = coords[pair_i, 1:4, :]                  # (P, 3, 3): H1, H2, M
    sites_j = coords[pair_j, 1:4, :] + shift[:, None, :]
    diff_sites = sites_i[:, :, None, :] - sites_j[:, None, :, :]  # (P, 3, 3, 3)
    dist_sites = np.linalg.norm(diff_sites, axis=-1)              # (P, 3, 3)
    e_coul = F_ELEC * np.sum(Q_PROD[None, :, :] / dist_sites, axis=(1, 2))
    rij = r_oo[pair_i, pair_j]
    sr6 = (SIGMA_OO / rij) ** 6
    e_lj = 4.0 * EPSILON_OO * (sr6 * sr6 - sr6)
    e_pair = e_lj + e_coul  # (P,)

    # H_i - H_j distances are dist_sites[:, :2, :2] -> (P, 2, 2)
    r_hh = dist_sites[:, :2, :2]

    # Common-neighbor d_ik^2 + d_jk^2 (top 6 smallest for k != i, j)
    # Vectorized in chunks to keep memory modest
    cn_d2 = np.empty((n_pairs, 6), dtype=np.float64)
    chunk = 2048
    for start in range(0, n_pairs, chunk):
        end = min(start + chunk, n_pairs)
        ci = pair_i[start:end]
        cj = pair_j[start:end]
        s2 = r_oo2[ci, :] + r_oo2[cj, :]  # (C, N); k==i or k==j already inf!
        part6 = np.partition(s2, 6, axis=1)[:, :6]
        cn_d2[start:end] = np.sort(part6, axis=1)

    # Build directed candidate rows for h in {0, 1} (so 2 * n_pairs rows)
    rows_list = []
    # Precompute acceptor O_j -> donor H_{j,*} distances (i.e. O_d - H_a)
    # Note: |O_i - H_{j,h}| = r_ho[j, h, i]!
    r_od_ha0 = r_ho[pair_j, 0, pair_i]
    r_od_ha1 = r_ho[pair_j, 1, pair_i]
    r_od_ha_min = np.minimum(r_od_ha0, r_od_ha1)
    r_od_ha_max = np.maximum(r_od_ha0, r_od_ha1)

    # Competing incoming protons to acceptor O_j excluding donor molecule i
    other_inc = np.empty((n_pairs, 3), dtype=np.float64)
    for p_idx in range(n_pairs):
        di = pair_i[p_idx]
        aj = pair_j[p_idx]
        vals = inc_val[:, aj]
        mols = inc_mol[:, aj]
        mask = mols != di
        other_inc[p_idx] = vals[mask][:3]

    d_oo_pairs = d_oo[pair_i, pair_j]  # (P, 3)

    for h in (0, 1):
        h_other = 1 - h
        oh_vec = oh[pair_i, h, :]  # (P, 3)
        ho_vec = vec_ho[pair_i, h, pair_j, :]  # O_j - H_{i,h}
        r_ho_val = r_ho[pair_i, h, pair_j]
        r_hother_oa = r_ho[pair_i, h_other, pair_j]

        # Angles:
        # theta_OOH = angle(H - O_d - O_a) = angle(oh_vec, d_oo_pairs)
        oh_norm = np.linalg.norm(oh_vec, axis=-1)
        cos_ooh = np.sum(oh_vec * d_oo_pairs, axis=-1) / (oh_norm * rij)
        theta_ooh = np.degrees(np.arccos(np.clip(cos_ooh, -1.0, 1.0)))

        # theta_OHO = angle(O_d - H ... O_a) = angle(-oh_vec, ho_vec) (180 deg = perfectly linear)
        cos_oho = np.sum((-oh_vec) * ho_vec, axis=-1) / (oh_norm * r_ho_val)
        theta_oho = np.degrees(np.arccos(np.clip(cos_oho, -1.0, 1.0)))

        # Canonical H-H distances for this proton h and sibling h_other
        r_hd_ha_min = np.minimum(r_hh[:, h, 0], r_hh[:, h, 1])
        r_hd_ha_max = np.maximum(r_hh[:, h, 0], r_hh[:, h, 1])
        r_hother_ha_min = np.minimum(r_hh[:, h_other, 0], r_hh[:, h_other, 1])
        r_hother_ha_max = np.maximum(r_hh[:, h_other, 0], r_hh[:, h_other, 1])

        # Proton-level competition features
        is_best = (best_o_idx[pair_i, h] == pair_j).astype(np.int8)
        r_best_h = best_o_dist[pair_i, h]
        r_2nd_h = second_o_dist[pair_i, h]
        # Distance to the closest OTHER acceptor O (excluding j) for this proton:
        # If j is the closest O, it's r_2nd_h; otherwise it's r_best_h!
        r_other_O_for_H = np.where(is_best == 1, r_2nd_h, r_best_h)
        dr_comp_H = r_other_O_for_H - r_ho_val  # >0 means j beats all other Os; <0 means another O is closer!

        # IS ground truth
        r_ho_is_val = r_ho_is[pair_i, h, pair_j]
        r_oo_is_val = r_oo_is[pair_i, pair_j]
        if r_ho_sd0 is not None:
            hb_sd0 = (r_ho_sd0[pair_i, h, pair_j] < 0.245).astype(np.int8)
        else:
            hb_sd0 = np.full(n_pairs, -1, dtype=np.int8)

        df_h = pd.DataFrame({
            "state": state_name,
            "frame": np.int16(frame_id),
            "donor": pair_i.astype(np.int32),
            "proton": np.int8(h),
            "acceptor": pair_j.astype(np.int32),
            # Core 2-body (L1/L2)
            "r_OO": rij.astype(np.float32),
            "r_HO": r_ho_val.astype(np.float32),
            "theta_OOH": theta_ooh.astype(np.float32),
            "theta_OHO": theta_oho.astype(np.float32),
            "E_pair": e_pair.astype(np.float32),
            # Remaining canonical 2-body 9 distances (L3)
            "r_Hother_Oa": r_hother_oa.astype(np.float32),
            "r_Od_Ha_min": r_od_ha_min.astype(np.float32),
            "r_Od_Ha_max": r_od_ha_max.astype(np.float32),
            "r_Hd_Ha_min": r_hd_ha_min.astype(np.float32),
            "r_Hd_Ha_max": r_hd_ha_max.astype(np.float32),
            "r_Hother_Ha_min": r_hother_ha_min.astype(np.float32),
            "r_Hother_Ha_max": r_hother_ha_max.astype(np.float32),
            # Many-body / competition features (L4)
            "is_closest_O_for_H": is_best,
            "r_other_O_for_H": r_other_O_for_H.astype(np.float32),
            "dr_comp_H": dr_comp_H.astype(np.float32),
            "r_comp_H1_to_Oa": other_inc[:, 0].astype(np.float32),
            "r_comp_H2_to_Oa": other_inc[:, 1].astype(np.float32),
            "r_comp_H3_to_Oa": other_inc[:, 2].astype(np.float32),
            "n_O_035_d": n_o_035[pair_i].astype(np.int16),
            "n_O_035_a": n_o_035[pair_j].astype(np.int16),
            "n_O_045_d": n_o_045[pair_i].astype(np.int16),
            "n_O_045_a": n_o_045[pair_j].astype(np.int16),
            "cn_d2_1": cn_d2[:, 0].astype(np.float32),
            "cn_d2_2": cn_d2[:, 1].astype(np.float32),
            "cn_d2_3": cn_d2[:, 2].astype(np.float32),
            "cn_d2_4": cn_d2[:, 3].astype(np.float32),
            "cn_d2_5": cn_d2[:, 4].astype(np.float32),
            "cn_d2_6": cn_d2[:, 5].astype(np.float32),
            # Targets (IS)
            "r_HO_IS": r_ho_is_val.astype(np.float32),
            "r_OO_IS": r_oo_is_val.astype(np.float32),
            "hb_IS_0245": (r_ho_is_val < 0.245).astype(np.int8),
            "hb_IS_0235": (r_ho_is_val < 0.235).astype(np.int8),
            "hb_IS_0255": (r_ho_is_val < 0.255).astype(np.int8),
            "hb_IS_sd0_0245": hb_sd0,
        })
        rows_list.append(df_h)

    return pd.concat(rows_list, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=Path, default=Path("pilot_basis/runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("pipeline/datasets"))
    parser.add_argument("--oo-cutoff", type=float, default=0.50)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for state_dir in sorted(args.runs_dir.iterdir()):
        if not state_dir.is_dir() or state_dir.name.startswith("_"):
            continue
        snaps = sorted(state_dir.glob("snap_*.gro"))
        if not snaps:
            continue
        dfs = []
        for snap in snaps:
            tag = snap.stem.split("_")[1]
            is_path = state_dir / f"quench_steep_{tag}.gro"
            if not is_path.exists():
                continue
            sd0_path = state_dir / f"quench_sd0_{tag}.gro"
            dfs.append(extract_frame_df(snap, is_path, sd0_path if sd0_path.exists() else None, state_dir.name, int(tag), oo_cutoff=args.oo_cutoff))
        if not dfs:
            continue
        full = pd.concat(dfs, ignore_index=True)
        out_path = args.out_dir / f"{state_dir.name}.pkl.gz"
        full.to_pickle(out_path, compression="gzip")
        n_hb = int(full["hb_IS_0245"].sum())
        print(f"[EXTRACTED] {state_dir.name:20s}: {len(dfs):2d} frames, {len(full):7d} directed candidates, {n_hb:5d} IS HBs -> {out_path.name}", flush=True)


if __name__ == "__main__":
    main()
