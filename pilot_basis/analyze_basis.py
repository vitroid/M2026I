#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Analyze Inherent Structure (IS) hydrogen-bond discretization metrics across (T, P) and phases."""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

# TIP4P/Ice parameters
SIGMA_OO = 0.31668          # nm
EPSILON_OO = 0.88211        # kJ/mol
Q_H = 0.5897                # e
Q_M = -1.1794               # e
F_ELEC = 138.935457520287   # kJ * nm / (mol * e^2)


def read_gro(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a GROMACS .gro file of 4-site water (OW, HW1, HW2, MW per molecule).

    Returns:
        coords: (N_mol, 4, 3) float64 array in nm [OW, HW1, HW2, MW]
        box: (3,) float64 array of orthorhombic box lengths in nm
    """
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    n_atoms = int(lines[1].strip())
    if n_atoms % 4 != 0:
        raise ValueError(f"Expected 4-site water (atoms % 4 == 0), got {n_atoms} in {path}")
    n_mol = n_atoms // 4
    coords = np.empty((n_atoms, 3), dtype=np.float64)
    for idx in range(n_atoms):
        line = lines[2 + idx]
        coords[idx, 0] = float(line[20:28])
        coords[idx, 1] = float(line[28:36])
        coords[idx, 2] = float(line[36:44])
    box_vals = [float(x) for x in lines[2 + n_atoms].split()]
    box = np.array(box_vals[:3], dtype=np.float64)
    return coords.reshape(n_mol, 4, 3), box


def unwrap_molecules(coords: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Ensure HW1, HW2, MW of each molecule are in the same periodic image as OW."""
    out = coords.copy()
    o_pos = out[:, 0:1, :]
    delta = out[:, 1:, :] - o_pos
    delta -= box[None, None, :] * np.round(delta / box[None, None, :])
    out[:, 1:, :] = o_pos + delta
    return out


def analyze_frame(
    coords: np.ndarray,
    box: np.ndarray,
    oo_cutoff: float = 0.55,
    r_cuts: tuple[float, ...] = (0.22, 0.23, 0.24, 0.245, 0.25, 0.26, 0.27),
) -> dict:
    """Compute geometric, energetic, and coordination metrics for a single IS frame."""
    coords = unwrap_molecules(coords, box)
    n_mol = coords.shape[0]
    vol = float(np.prod(box))
    rho_o = n_mol / vol  # molecules / nm^3
    # Mass density in g/cm^3: M_H2O = 18.01528 g/mol, N_A = 6.02214076e23
    density_gcm3 = (n_mol * 18.01528) / (6.02214076e23 * vol * 1e-21)

    o_pos = coords[:, 0, :]    # (N, 3)
    h1_pos = coords[:, 1, :]   # (N, 3)
    h2_pos = coords[:, 2, :]   # (N, 3)
    m_pos = coords[:, 3, :]    # (N, 3)

    # All O-O minimum image vectors: d_oo[i, j] = O_j - O_i
    d_oo = o_pos[None, :, :] - o_pos[:, None, :]
    d_oo -= box[None, None, :] * np.round(d_oo / box[None, None, :])
    r_oo = np.linalg.norm(d_oo, axis=-1)  # (N, N)
    np.fill_diagonal(r_oo, np.inf)

    # All intermolecular H -> O distances:
    # For each donor molecule i, protons h in {1, 2}, acceptor molecule j != i
    # Shift acceptor O_j to nearest image of donor O_i using d_oo[i, j]
    # Vector H_{i,h} -> O_j = (O_i + d_oo[i, j]) - H_{i,h} = d_oo[i, j] - (H_{i,h} - O_i)
    oh1 = h1_pos - o_pos  # (N, 3)
    oh2 = h2_pos - o_pos  # (N, 3)

    vec_h1o = d_oo - oh1[:, None, :]  # (N, N, 3)
    vec_h2o = d_oo - oh2[:, None, :]  # (N, N, 3)
    r_h1o = np.linalg.norm(vec_h1o, axis=-1)  # (N, N)
    r_h2o = np.linalg.norm(vec_h2o, axis=-1)  # (N, N)
    np.fill_diagonal(r_h1o, np.inf)
    np.fill_diagonal(r_h2o, np.inf)

    # Stack both protons per molecule -> (2N, N)
    r_ho_all = np.vstack([r_h1o, r_h2o])

    # Sort distances for each proton to get r1 (nearest O) and r2 (2nd nearest O)
    part = np.partition(r_ho_all, 2, axis=1)
    first_two = np.sort(part[:, :2], axis=1)
    r1 = first_two[:, 0]
    r2 = first_two[:, 1]

    # Collect all intermolecular r_HO < 0.45 nm for g_OH(r)
    r_ho_flat = r_ho_all[r_ho_all < 0.45]

    # Compute angles for nearest acceptor of each proton
    idx1_h1 = np.argmin(r_h1o, axis=1)
    idx1_h2 = np.argmin(r_h2o, axis=1)
    rows = np.arange(n_mol)

    def _angles(oh_vec: np.ndarray, d_oo_sel: np.ndarray) -> np.ndarray:
        oh_norm = np.linalg.norm(oh_vec, axis=-1)
        oo_norm = np.linalg.norm(d_oo_sel, axis=-1)
        cos_a = np.sum(oh_vec * d_oo_sel, axis=-1) / (oh_norm * oo_norm)
        return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

    theta1 = np.concatenate([
        _angles(oh1, d_oo[rows, idx1_h1]),
        _angles(oh2, d_oo[rows, idx1_h2]),
    ])

    # Pair interaction energy E_pair for all undirected pairs (i < j) with r_OO < oo_cutoff
    ii, jj = np.where(np.triu(r_oo < oo_cutoff, k=1))
    # Relative shift of molecule j to nearest image of molecule i
    shift = (o_pos[ii] + d_oo[ii, jj]) - o_pos[jj]  # (P, 3)

    # Sites of i: [H1, H2, M], charges [Q_H, Q_H, Q_M]
    # Sites of j shifted: coords[jj, 1:4] + shift[:, None, :]
    sites_i = coords[ii, 1:4, :]                  # (P, 3, 3)
    sites_j = coords[jj, 1:4, :] + shift[:, None, :]  # (P, 3, 3)
    charges = np.array([Q_H, Q_H, Q_M], dtype=np.float64)
    q_prod = charges[:, None] * charges[None, :]  # (3, 3)

    diff_sites = sites_i[:, :, None, :] - sites_j[:, None, :, :]  # (P, 3, 3, 3)
    dist_sites = np.linalg.norm(diff_sites, axis=-1)              # (P, 3, 3)
    e_coul = F_ELEC * np.sum(q_prod[None, :, :] / dist_sites, axis=(1, 2))

    rij = r_oo[ii, jj]
    sr6 = (SIGMA_OO / rij) ** 6
    e_lj = 4.0 * EPSILON_OO * (sr6 * sr6 - sr6)
    e_pair = e_lj + e_coul

    # Coordination / threshold sensitivity
    # For each cutoff r_cut, count directed HBs per molecule (donor, acceptor, total, bifurcated protons)
    cut_stats = {}
    for rc in r_cuts:
        hb1 = r_h1o < rc  # (N, N)
        hb2 = r_h2o < rc  # (N, N)
        hb_dir = hb1 | hb2  # directed i -> j
        n_don_p1 = hb1.sum(axis=1)
        n_don_p2 = hb2.sum(axis=1)
        n_don = n_don_p1 + n_don_p2  # number of accepted bonds donated by molecule i
        # Also distinct acceptor molecules per donor
        n_don_mol = hb_dir.sum(axis=1)
        n_acc_mol = hb_dir.sum(axis=0)
        n_tot = n_don_mol + n_acc_mol
        bifurcated_protons = int(((n_don_p1 >= 2).sum() + (n_don_p2 >= 2).sum()))
        dangling_protons = int(((n_don_p1 == 0).sum() + (n_don_p2 == 0).sum()))
        cut_stats[f"{rc:.3f}"] = {
            "mean_hb_per_mol": float(n_tot.mean()),
            "mean_don_per_mol": float(n_don_mol.mean()),
            "frac_bifurcated_protons": float(bifurcated_protons / (2 * n_mol)),
            "frac_dangling_protons": float(dangling_protons / (2 * n_mol)),
            "frac_don_eq2": float((n_don_mol == 2).mean()),
            "frac_acc_eq2": float((n_acc_mol == 2).mean()),
            "frac_ice_rule": float(((n_don_mol == 2) & (n_acc_mol == 2)).mean()),
            "coord_hist": {str(k): float((n_tot == k).mean()) for k in range(0, 9)},
        }

    return {
        "n_mol": n_mol,
        "volume": vol,
        "rho_o": rho_o,
        "density_gcm3": density_gcm3,
        "r1": r1,
        "r2": r2,
        "theta1": theta1,
        "r_ho_flat": r_ho_flat,
        "e_pair": e_pair,
        "cut_stats": cut_stats,
        "hb_mask_0245": (r_h1o < 0.245) | (r_h2o < 0.245),
    }


def compute_goh(r_ho_list: list[np.ndarray], n_mol_list: list[int], rho_o_list: list[float], r_max: float = 0.45, dr: float = 0.002):
    """Compute intermolecular g_OH(r) averaged over frames."""
    edges = np.arange(0.0, r_max + dr * 0.5, dr)
    centers = 0.5 * (edges[:-1] + edges[1:])
    counts = np.zeros(len(centers), dtype=np.float64)
    denom = 0.0
    shell_vol = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    for r_flat, n_mol, rho_o in zip(r_ho_list, n_mol_list, rho_o_list):
        c, _ = np.histogram(r_flat, bins=edges)
        counts += c
        # Number of protons = 2 * n_mol; expected O in shell per proton = rho_o * shell_vol
        denom += (2 * n_mol) * rho_o
    g = counts / (denom * shell_vol)
    return centers, g


def summarize_state_dir(state_dir: Path, pattern: str = "quench_*.gro") -> dict | None:
    files = sorted(state_dir.glob(pattern))
    if not files:
        return None
    r1_all, r2_all, th1_all, e_all, r_ho_list, n_mol_list, rho_list, dens_list = [], [], [], [], [], [], [], []
    cut_accum: dict[str, list[dict]] = {}

    for f in files:
        coords, box = read_gro(f)
        res = analyze_frame(coords, box)
        r1_all.append(res["r1"])
        r2_all.append(res["r2"])
        th1_all.append(res["theta1"])
        e_all.append(res["e_pair"])
        r_ho_list.append(res["r_ho_flat"])
        n_mol_list.append(res["n_mol"])
        rho_list.append(res["rho_o"])
        dens_list.append(res["density_gcm3"])
        for rc, st in res["cut_stats"].items():
            cut_accum.setdefault(rc, []).append(st)

    r1 = np.concatenate(r1_all)
    r2 = np.concatenate(r2_all)
    th1 = np.concatenate(th1_all)
    e_pair = np.concatenate(e_all)

    r_grid, g_oh = compute_goh(r_ho_list, n_mol_list, rho_list, r_max=0.45, dr=0.002)

    # First peak (0.14 - 0.21 nm) and first minimum / valley (0.20 - 0.29 nm)
    pk_mask = (r_grid >= 0.14) & (r_grid <= 0.21)
    pk_idx = np.argmax(g_oh[pk_mask])
    r_peak1 = float(r_grid[pk_mask][pk_idx])
    g_peak1 = float(g_oh[pk_mask][pk_idx])

    val_mask = (r_grid >= max(r_peak1 + 0.015, 0.20)) & (r_grid <= 0.285)
    val_idx = np.argmin(g_oh[val_mask])
    r_val = float(r_grid[val_mask][val_idx])
    g_val = float(g_oh[val_mask][val_idx])

    # Pair energy histogram (-35 to +15 kJ/mol, bin 0.5 kJ/mol)
    e_edges = np.arange(-35.0, 15.5, 0.5)
    e_centers = 0.5 * (e_edges[:-1] + e_edges[1:])
    e_hist, _ = np.histogram(e_pair, bins=e_edges, density=True)
    e_pk_mask = (e_centers >= -30.0) & (e_centers <= -15.0)
    e_val_mask = (e_centers >= -16.0) & (e_centers <= -6.0)
    e_peak = float(e_hist[e_pk_mask].max())
    e_valley = float(e_hist[e_val_mask].min())
    e_val_pos = float(e_centers[e_val_mask][np.argmin(e_hist[e_val_mask])])

    # Aggregate cut stats
    cut_summary = {}
    for rc, items in cut_accum.items():
        agg = {}
        for k in items[0]:
            if k == "coord_hist":
                agg[k] = {ck: float(np.mean([it[k][ck] for it in items])) for ck in items[0][k]}
            else:
                agg[k] = float(np.mean([it[k] for it in items]))
        cut_summary[rc] = agg

    # Sensitivity slope of <n_HB> across 0.230 -> 0.260 nm
    n_023 = cut_summary["0.230"]["mean_hb_per_mol"]
    n_026 = cut_summary["0.260"]["mean_hb_per_mol"]
    slope_nhb = (n_026 - n_023) / 0.030  # bonds per nm

    return {
        "n_frames": len(files),
        "n_mol": n_mol_list[0],
        "density_gcm3": float(np.mean(dens_list)),
        "r_peak1": r_peak1,
        "g_peak1": g_peak1,
        "r_val": r_val,
        "g_val": g_val,
        "valley_ratio_goh": float(g_val / g_peak1) if g_peak1 > 0 else np.nan,
        "e_val_pos": e_val_pos,
        "e_peak": e_peak,
        "e_valley": e_valley,
        "valley_ratio_epair": float(e_valley / e_peak) if e_peak > 0 else np.nan,
        "frac_r1_gap_022_027": float(np.mean((r1 >= 0.22) & (r1 <= 0.27))),
        "frac_r1_gt_0245": float(np.mean(r1 > 0.245)),
        "frac_bifurcated_r2_lt_027": float(np.mean(r2 < 0.27)),
        "frac_bifurcated_diff_lt_004": float(np.mean((r2 - r1) < 0.04)),
        "nhb_0245": cut_summary["0.245"]["mean_hb_per_mol"],
        "nhb_slope_023_026": float(slope_nhb),
        "frac_ice_rule_0245": cut_summary["0.245"]["frac_ice_rule"],
        "frac_coord5plus_0245": sum(
            cut_summary["0.245"]["coord_hist"][str(k)] for k in range(5, 9)
        ),
        "cut_summary": cut_summary,
        # Arrays for plotting (not serialized to json)
        "_r_grid": r_grid,
        "_g_oh": g_oh,
        "_e_centers": e_centers,
        "_e_hist": e_hist,
        "_r1": r1,
        "_r2": r2,
        "_theta1": th1,
    }


def compare_quench_methods(dir_a: Path, dir_b: Path, pattern_a: str, pattern_b: str) -> dict:
    """Compare two quench methods frame-by-frame (e.g., steep vs cg)."""
    files_a = sorted(dir_a.glob(pattern_a))
    files_b = sorted(dir_b.glob(pattern_b))
    n = min(len(files_a), len(files_b))
    rmsd_list, max_dr_list, agree_list, delta_nhb_list = [], [], [], []
    for fa, fb in zip(files_a[:n], files_b[:n]):
        ca, boxa = read_gro(fa)
        cb, boxb = read_gro(fb)
        # Minimum image displacement of all atoms
        diff = cb - ca
        diff -= boxa[None, None, :] * np.round(diff / boxa[None, None, :])
        dr = np.linalg.norm(diff, axis=-1)
        rmsd_list.append(float(np.sqrt(np.mean(dr ** 2))))
        max_dr_list.append(float(np.max(dr)))

        ra = analyze_frame(ca, boxa)
        rb = analyze_frame(cb, boxb)
        ma = ra["hb_mask_0245"]
        mb = rb["hb_mask_0245"]
        # Agreement over union of HBs
        union = (ma | mb).sum()
        inter = (ma & mb).sum()
        jaccard = float(inter / union) if union > 0 else 1.0
        disagree = int((ma ^ mb).sum())
        n_hb_a = int(ma.sum())
        agree_list.append(1.0 - disagree / max(n_hb_a, 1))
        delta_nhb_list.append(abs(ra["cut_stats"]["0.245"]["mean_hb_per_mol"] - rb["cut_stats"]["0.245"]["mean_hb_per_mol"]))

    return {
        "n_frames": n,
        "mean_atom_rmsd_nm": float(np.mean(rmsd_list)),
        "max_atom_disp_nm": float(np.max(max_dr_list)),
        "hb_label_agreement_0245": float(np.mean(agree_list)),
        "mean_abs_delta_nhb_0245": float(np.mean(delta_nhb_list)),
    }


def make_plots(results: dict[str, dict], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # Order liquid 300K, liquid 250K, and crystals nicely
    liq300 = [(k, v) for k, v in results.items() if k.startswith("liq_300K_")]
    liq300.sort(key=lambda kv: int(kv[0].split("_")[2].replace("bar", "")))
    liq250 = [(k, v) for k, v in results.items() if k.startswith("liq_250K_")]
    liq250.sort(key=lambda kv: int(kv[0].split("_")[2].replace("bar", "")))
    crystals = [(k, v) for k, v in results.items() if k.startswith("ice")]

    # --- Figure 1: g_OH(r) and P(E_pair) for 300K liquids + crystal controls ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    cmap = plt.cm.viridis(np.linspace(0.05, 0.92, max(len(liq300), 1)))

    ax = axes[0]
    for color, (label, d) in zip(cmap, liq300):
        p_str = label.split("_")[2]
        ax.plot(d["_r_grid"], d["_g_oh"], lw=1.8, color=color, label=f"Liquid 300K {p_str} ({d['density_gcm3']:.2f} g/cm³)")
    cryst_styles = {"ice1h": ("#d62728", "--"), "ice6": ("#e377c2", "-."), "ice7": ("#111111", ":")}
    for label, d in crystals:
        ckey = label.split("_")[0]
        col, ls = cryst_styles.get(ckey, ("gray", "--"))
        ax.plot(d["_r_grid"], d["_g_oh"], lw=1.8, color=col, ls=ls, label=f"{label} ({d['density_gcm3']:.2f} g/cm³)")
    ax.set_xlim(0.14, 0.36)
    ax.set_ylim(0, None)
    ax.axvspan(0.22, 0.27, color="orange", alpha=0.10, label="Gap zone [0.22, 0.27 nm]")
    ax.set_xlabel(r"Intermolecular $r_{\mathrm{HO}}$ (nm)", fontsize=11)
    ax.set_ylabel(r"IS $g_{\mathrm{OH}}(r)$", fontsize=11)
    ax.set_title("IS Intermolecular O–H RDF (Valley Filling Check)", fontsize=12)
    ax.legend(fontsize=8, frameon=True, loc="upper right")
    ax.grid(alpha=0.25)

    # Inset zooming into the valley [0.20, 0.29 nm]
    ax_in = ax.inset_axes([0.45, 0.30, 0.50, 0.32])
    for color, (label, d) in zip(cmap, liq300):
        ax_in.plot(d["_r_grid"], d["_g_oh"], lw=1.5, color=color)
    for label, d in crystals:
        ckey = label.split("_")[0]
        col, ls = cryst_styles.get(ckey, ("gray", "--"))
        ax_in.plot(d["_r_grid"], d["_g_oh"], lw=1.5, color=col, ls=ls)
    ax_in.set_xlim(0.20, 0.29)
    ax_in.set_ylim(0, 0.8)
    ax_in.set_title("Valley zoom", fontsize=8)
    ax_in.tick_params(labelsize=7)
    ax_in.grid(alpha=0.25)

    ax = axes[1]
    for color, (label, d) in zip(cmap, liq300):
        p_str = label.split("_")[2]
        ax.plot(d["_e_centers"], d["_e_hist"], lw=1.8, color=color, label=f"Liquid 300K {p_str}")
    for label, d in crystals:
        ckey = label.split("_")[0]
        col, ls = cryst_styles.get(ckey, ("gray", "--"))
        ax.plot(d["_e_centers"], d["_e_hist"], lw=1.8, color=col, ls=ls, label=label)
    ax.set_xlim(-32, 10)
    ax.set_xlabel(r"IS Pair Interaction Energy $E_{\mathrm{pair}}$ (kJ/mol)", fontsize=11)
    ax.set_ylabel("Probability Density", fontsize=11)
    ax.set_title("IS Pair Energy Distribution ($r_{\\mathrm{OO}} < 0.55$ nm)", fontsize=12)
    ax.legend(fontsize=8, frameon=True, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_goh_epair.png", dpi=160)
    plt.close(fig)

    # --- Figure 2: (r1, r2) 2D density panels (proton nearest vs 2nd nearest O) ---
    panel_keys = [k for k, _ in liq300] + [k for k, _ in crystals]
    ncols = 3
    nrows = int(np.ceil(len(panel_keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.8 * nrows), dpi=150, sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, k in zip(axes, panel_keys):
        d = results[k]
        h = ax.hist2d(
            d["_r1"], d["_r2"],
            bins=[np.linspace(0.15, 0.30, 61), np.linspace(0.18, 0.42, 73)],
            cmap="inferno", cmin=1, norm=matplotlib.colors.LogNorm(),
        )
        ax.plot([0.15, 0.30], [0.15, 0.30], "w--", lw=1.0, alpha=0.8)
        ax.axvline(0.245, color="cyan", ls=":", lw=1.0, alpha=0.8)
        ax.axhline(0.245, color="cyan", ls=":", lw=1.0, alpha=0.8)
        ax.set_title(
            f"{k}\nρ={d['density_gcm3']:.2f}, bif(<0.27)={100*d['frac_bifurcated_r2_lt_027']:.1f}%, gap={100*d['frac_r1_gap_022_027']:.1f}%",
            fontsize=8.5,
        )
        ax.set_xlim(0.15, 0.30)
        ax.set_ylim(0.18, 0.42)
    for ax in axes[len(panel_keys):]:
        ax.axis("off")
    for ax in axes[-ncols:]:
        ax.set_xlabel(r"$r_1$ (nearest acceptor O, nm)")
    for ax in axes[::ncols]:
        ax.set_ylabel(r"$r_2$ (2nd nearest acceptor O, nm)")
    fig.suptitle("Inherent Structure Proton Bifurcation Map: $(r_1, r_2)$", fontsize=13, y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_r1_r2_map.png", dpi=150)
    plt.close(fig)

    # --- Figure 3: Discretization metrics vs Pressure & Cutoff Plateau ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)

    # Panel A: Cutoff sensitivity <n_HB>(r_cut)
    ax = axes[0]
    rc_vals = [0.22, 0.23, 0.24, 0.245, 0.25, 0.26, 0.27]
    for color, (label, d) in zip(cmap, liq300):
        p_str = label.split("_")[2]
        ys = [d["cut_summary"][f"{rc:.3f}"]["mean_hb_per_mol"] for rc in rc_vals]
        ax.plot(rc_vals, ys, "o-", lw=1.7, ms=4, color=color, label=f"Liq 300K {p_str}")
    for label, d in crystals:
        ckey = label.split("_")[0]
        col, ls = cryst_styles.get(ckey, ("gray", "--"))
        ys = [d["cut_summary"][f"{rc:.3f}"]["mean_hb_per_mol"] for rc in rc_vals]
        ax.plot(rc_vals, ys, "s", ls=ls, lw=1.7, ms=4, color=col, label=label)
    ax.axhline(4.0, color="gray", ls=":", lw=1.0)
    ax.set_xlabel(r"IS cutoff $r_{\mathrm{HO}}^{\mathrm{cut}}$ (nm)", fontsize=10)
    ax.set_ylabel(r"Mean HBs per molecule $\langle n_{\mathrm{HB}} \rangle$", fontsize=10)
    ax.set_title("Plateau Check: Cutoff Sensitivity in IS", fontsize=11)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: Valley depth ratio & Bifurcated fraction vs Pressure (300K & 250K liquids + crystal points)
    ax = axes[1]
    ps_300 = [int(k.split("_")[2].replace("bar", "")) / 1000.0 for k, _ in liq300]  # kbar (= 0.1 GPa)
    vr_300 = [d["valley_ratio_goh"] for _, d in liq300]
    bif_300 = [d["frac_bifurcated_r2_lt_027"] for _, d in liq300]
    gap_300 = [d["frac_r1_gap_022_027"] for _, d in liq300]
    ax.plot(ps_300, vr_300, "o-", lw=2, color="#1f77b4", label=r"Liq 300K: $g_{\min}/g_{\max}$")
    ax.plot(ps_300, bif_300, "s-", lw=2, color="#ff7f0e", label=r"Liq 300K: frac($r_2 < 0.27$ nm)")
    ax.plot(ps_300, gap_300, "^-", lw=2, color="#2ca02c", label=r"Liq 300K: frac($r_1 \in [0.22,0.27]$)")
    if liq250:
        ps_250 = [int(k.split("_")[2].replace("bar", "")) / 1000.0 for k, _ in liq250]
        vr_250 = [d["valley_ratio_goh"] for _, d in liq250]
        ax.plot(ps_250, vr_250, "o--", lw=1.6, color="#1f77b4", alpha=0.7, label=r"Liq 250K: $g_{\min}/g_{\max}$")
    for label, d in crystals:
        p_kbar = int(label.split("_")[2].replace("bar", "")) / 1000.0
        ax.scatter([p_kbar], [d["valley_ratio_goh"]], s=90, marker="*", zorder=5, label=f"{label}: $g_{{\\min}}/g_{{\\max}}$")
    ax.set_xlabel("Pressure (kbar; 10 kbar = 1 GPa)", fontsize=10)
    ax.set_ylabel("Ambiguity / Frustration Metric", fontsize=10)
    ax.set_title("Discretization Breakdown vs Pressure", fontsize=11)
    ax.legend(fontsize=7.2, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Coordination number distribution at r_cut = 0.245 nm
    ax = axes[2]
    ks = [2, 3, 4, 5, 6]
    show_items = [x for x in liq300 if x[0] in ("liq_300K_1bar", "liq_300K_3000bar", "liq_300K_10000bar", "liq_300K_20000bar")] + crystals
    x = np.arange(len(ks))
    width = 0.8 / max(len(show_items), 1)
    for idx, (label, d) in enumerate(show_items):
        vals = [100.0 * d["cut_summary"]["0.245"]["coord_hist"][str(k)] for k in ks]
        ax.bar(x + (idx - (len(show_items) - 1) / 2) * width, vals, width=width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("IS Coordination Number ($r_{\\mathrm{HO}} < 0.245$ nm)", fontsize=10)
    ax.set_ylabel("Fraction of Molecules (%)", fontsize=10)
    ax.set_title("Ice-Rule Deviation in IS", fontsize=11)
    ax.legend(fontsize=7.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_discretization_summary.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", type=Path, default=Path("pilot_basis/runs"))
    parser.add_argument("--out-dir", type=Path, default=Path("pilot_basis/analysis"))
    args = parser.parse_args()

    results = {}
    rows = []
    for state_dir in sorted(args.base_dir.iterdir()):
        if not state_dir.is_dir():
            continue
        summary = summarize_state_dir(state_dir, pattern="quench_steep_*.gro")
        if summary is None:
            continue
        results[state_dir.name] = summary
        rows.append({
            "state": state_dir.name,
            "frames": summary["n_frames"],
            "N_mol": summary["n_mol"],
            "rho_g_cm3": round(summary["density_gcm3"], 4),
            "r_peak1_nm": round(summary["r_peak1"], 4),
            "r_val_nm": round(summary["r_val"], 4),
            "g_val": round(summary["g_val"], 4),
            "g_val/g_pk": round(summary["valley_ratio_goh"], 5),
            "E_val/E_pk": round(summary["valley_ratio_epair"], 5),
            "gap_r1_%": round(100.0 * summary["frac_r1_gap_022_027"], 2),
            "bif_r2<0.27_%": round(100.0 * summary["frac_bifurcated_r2_lt_027"], 2),
            "nHB_0.245": round(summary["nhb_0245"], 3),
            "dnHB/dr": round(summary["nhb_slope_023_026"], 2),
            "ice_rule_%": round(100.0 * summary["frac_ice_rule_0245"], 2),
            "coord5+_%": round(100.0 * summary["frac_coord5plus_0245"], 2),
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "summary_table.csv", index=False)
    print(df.to_string(index=False))

    # Save json without private numpy arrays
    serializable = {
        k: {sk: sv for sk, sv in v.items() if not sk.startswith("_")}
        for k, v in results.items()
    }
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    # Check steep vs fine and steep vs sd0 comparisons wherever they exist
    conv_rows = []
    for state_dir in sorted(args.base_dir.iterdir()):
        if not state_dir.is_dir():
            continue
        for method, pat in [("steep_vs_fine", "quench_fine_*.gro"), ("steep_vs_sd0", "quench_sd0_*.gro")]:
            if list(state_dir.glob(pat)):
                cmp = compare_quench_methods(state_dir, state_dir, "quench_steep_*.gro", pat)
                cmp["state"] = state_dir.name
                cmp["comparison"] = method
                conv_rows.append(cmp)
    if conv_rows:
        print("\n=== Quench Convergence Comparison ===")
        df_conv = pd.DataFrame(conv_rows)[
            ["state", "comparison", "n_frames", "mean_atom_rmsd_nm", "max_atom_disp_nm", "hb_label_agreement_0245", "mean_abs_delta_nhb_0245"]
        ]
        print(df_conv.to_string(index=False))
        df_conv.to_csv(args.out_dir / "quench_comparison.csv", index=False)

    # Also summarize unquenched instantaneous snapshots for direct IS-vs-Instantaneous contrast
    inst_rows = []
    inst_results = {}
    for state_dir in sorted(args.base_dir.iterdir()):
        if not state_dir.is_dir():
            continue
        inst_sum = summarize_state_dir(state_dir, pattern="snap_*.gro")
        if inst_sum is None:
            continue
        inst_results[state_dir.name] = inst_sum
        is_sum = results.get(state_dir.name)
        inst_rows.append({
            "state": state_dir.name,
            "inst_g_val/g_pk": round(inst_sum["valley_ratio_goh"], 4),
            "IS_g_val/g_pk": round(is_sum["valley_ratio_goh"], 4) if is_sum else np.nan,
            "inst_gap_r1_%": round(100.0 * inst_sum["frac_r1_gap_022_027"], 2),
            "IS_gap_r1_%": round(100.0 * is_sum["frac_r1_gap_022_027"], 2) if is_sum else np.nan,
            "inst_bif_%": round(100.0 * inst_sum["frac_bifurcated_r2_lt_027"], 2),
            "IS_bif_%": round(100.0 * is_sum["frac_bifurcated_r2_lt_027"], 2) if is_sum else np.nan,
        })
    if inst_rows:
        print("\n=== Instantaneous vs Quenched (IS) Sharpening ===")
        df_inst = pd.DataFrame(inst_rows)
        print(df_inst.to_string(index=False))
        df_inst.to_csv(args.out_dir / "inst_vs_is.csv", index=False)

    if results:
        make_plots(results, args.out_dir)
        print(f"\nSaved plots to {args.out_dir}")


if __name__ == "__main__":
    main()
