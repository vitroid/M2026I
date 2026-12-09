#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Analyze the 37-state wide-(T, P) & 4-water-model production sweep downloaded from `pm`."""

from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NSITES = {"tip4pice": 4, "tip4p2005": 4, "spce": 3, "tip3p": 3}


def read_gro(path: Path, n_sites: int) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    n_atoms = int(lines[1].strip())
    n_mol = n_atoms // n_sites
    coords = np.empty((n_atoms, 3), dtype=np.float64)
    for idx in range(n_atoms):
        line = lines[2 + idx]
        coords[idx, 0] = float(line[20:28])
        coords[idx, 1] = float(line[28:36])
        coords[idx, 2] = float(line[36:44])
    box = np.array([float(x) for x in lines[2 + n_atoms].split()[:3]], dtype=np.float64)
    return coords.reshape(n_mol, n_sites, 3), box


def unwrap_molecules(coords: np.ndarray, box: np.ndarray) -> np.ndarray:
    out = coords.copy()
    o_pos = out[:, 0:1, :]
    delta = out[:, 1:, :] - o_pos
    delta -= box[None, None, :] * np.round(delta / box[None, None, :])
    out[:, 1:, :] = o_pos + delta
    return out


def compute_geom(coords: np.ndarray, box: np.ndarray):
    coords = unwrap_molecules(coords, box)
    n_mol = coords.shape[0]
    o_pos = coords[:, 0, :]
    oh = coords[:, 1:3, :] - o_pos[:, None, :]
    d_oo = o_pos[None, :, :] - o_pos[:, None, :]
    d_oo -= box[None, None, :] * np.round(d_oo / box[None, None, :])
    r_oo = np.linalg.norm(d_oo, axis=-1)
    np.fill_diagonal(r_oo, np.inf)
    vec_ho = d_oo[:, None, :, :] - oh[:, :, None, :]
    r_ho = np.linalg.norm(vec_ho, axis=-1)
    diag = np.arange(n_mol)
    r_ho[diag, :, diag] = np.inf
    return d_oo, r_oo, oh, r_ho


def eval_err_bias_f1(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    n_hb = int(np.sum(y == 1))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    err = 100.0 * (fp + fn) / max(n_hb, 1)
    bias = 100.0 * (fp - fn) / max(n_hb, 1)
    return err, bias, f1


def parse_state_name(name: str) -> tuple[str, int, int]:
    m = re.match(r"^(tip4pice|tip4p2005|spce|tip3p)_(\d+)K_(m?)(\d+)bar$", name)
    if not m:
        raise ValueError(f"Unexpected state name: {name}")
    model = m.group(1)
    temp = int(m.group(2))
    press = -int(m.group(4)) if m.group(3) == "m" else int(m.group(4))
    return model, temp, press


def analyze_state(state_dir: Path, oo_cutoff: float = 0.50) -> dict | None:
    model, temp, press = parse_state_name(state_dir.name)
    n_sites = MODEL_NSITES[model]
    snaps = sorted(state_dir.glob("snap_*.gro"))
    if not snaps:
        return None

    # Accumulate directed candidates across frames
    r_oo_all, r_ho_all, th_all, r_oth_all, y_all = [], [], [], [], []
    is_r_ho_flat_list, is_rho_list, is_dens_list, is_nmol_list = [], [], [], []
    sd0_flip_pct = np.nan

    for snap in snaps:
        tag = snap.stem.split("_")[1]
        is_path = state_dir / f"quench_steep_{tag}.gro"
        if not is_path.exists():
            continue
        c_s, b_s = read_gro(snap, n_sites)
        c_is, b_is = read_gro(is_path, n_sites)
        n_mol = c_s.shape[0]
        vol = float(np.prod(b_is))
        is_rho_list.append(n_mol / vol)
        is_dens_list.append((n_mol * 18.01528) / (6.02214076e23 * vol * 1e-21))
        is_nmol_list.append(n_mol)

        d_oo, r_oo, oh, r_ho = compute_geom(c_s, b_s)
        _, _, _, r_ho_is = compute_geom(c_is, b_is)
        is_r_ho_flat_list.append(r_ho_is[r_ho_is < 0.45])

        # Check sd0 flip rate on frame 01
        sd0_path = state_dir / f"quench_sd0_{tag}.gro"
        if sd0_path.exists():
            c_sd, b_sd = read_gro(sd0_path, n_sites)
            _, _, _, r_ho_sd = compute_geom(c_sd, b_sd)
            m_st = r_ho_is < 0.245
            m_sd = r_ho_sd < 0.245
            sd0_flip_pct = 100.0 * float(np.sum(m_st ^ m_sd)) / max(int(m_st.sum()), 1)

        # Nearest & 2nd nearest O for each proton in instantaneous frame
        top2_idx = np.argpartition(r_ho, 2, axis=2)[:, :, :2]
        top2_val = np.take_along_axis(r_ho, top2_idx, axis=2)
        ord2 = np.argsort(top2_val, axis=2)
        best_o_idx = np.take_along_axis(top2_idx, ord2[:, :, 0:1], axis=2)[:, :, 0]
        best_o_d = np.take_along_axis(top2_val, ord2[:, :, 0:1], axis=2)[:, :, 0]
        sec_o_d = np.take_along_axis(top2_val, ord2[:, :, 1:2], axis=2)[:, :, 0]

        pi, pj = np.where(r_oo < oo_cutoff)
        rij = r_oo[pi, pj]
        d_oo_p = d_oo[pi, pj]

        for h in (0, 1):
            oh_v = oh[pi, h, :]
            oh_n = np.linalg.norm(oh_v, axis=-1)
            cos_a = np.sum(oh_v * d_oo_p, axis=-1) / (oh_n * rij)
            th = np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))
            is_best = best_o_idx[pi, h] == pj
            r_oth = np.where(is_best, sec_o_d[pi, h], best_o_d[pi, h])

            r_oo_all.append(rij)
            r_ho_all.append(r_ho[pi, h, pj])
            th_all.append(th)
            r_oth_all.append(r_oth)
            y_all.append((r_ho_is[pi, h, pj] < 0.245).astype(np.int8))

    r_oo_a = np.concatenate(r_oo_all)
    r_ho_a = np.concatenate(r_ho_all)
    th_a = np.concatenate(th_all)
    r_oth_a = np.concatenate(r_oth_all)
    y_a = np.concatenate(y_all)

    # IS g_OH valley ratio
    edges = np.arange(0.0, 0.451, 0.002)
    centers = 0.5 * (edges[:-1] + edges[1:])
    shell_v = (4.0 / 3.0) * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    counts = np.zeros(len(centers))
    denom = 0.0
    for rf, nm, rh in zip(is_r_ho_flat_list, is_nmol_list, is_rho_list):
        c, _ = np.histogram(rf, bins=edges)
        counts += c
        denom += (2 * nm) * rh
    g_oh = counts / (denom * shell_v)
    pk_m = (centers >= 0.14) & (centers <= 0.21)
    g_pk = float(g_oh[pk_m].max())
    r_pk = float(centers[pk_m][np.argmax(g_oh[pk_m])])
    val_m = (centers >= max(r_pk + 0.015, 0.20)) & (centers <= 0.285)
    g_val = float(g_oh[val_m].min())

    # Evaluate universal fixed definitions (parameters from TIP4P/Ice 300 K, 1 bar ONLY!)
    is_best_a = r_ho_a <= r_oth_a
    defs = {
        "Chandler":          (r_oo_a < 0.35) & (th_a < 30.0),
        "P1_rHO_0245":       (r_ho_a < 0.2451),
        "P2_rHO_th_lin":     (r_ho_a < 0.2899 - 0.00124 * th_a),
        "1stO_only":         is_best_a,
        "1stO_cap026":       is_best_a & (r_ho_a < 0.260),
        "1stO_cap027":       is_best_a & (r_ho_a < 0.270),
        "1stO_cap028":       is_best_a & (r_ho_a < 0.280),
        "P2_comp_uncapped":  (r_ho_a < 0.891 * r_oth_a + 0.0177),
        "P2_comp_clean":     (r_ho_a < 0.89 * r_oth_a + 0.018) & (r_ho_a < 0.265),
        "P3_clean_cap027":   (r_ho_a < 0.6697 - 0.01598 * th_a + 15.5379 * (r_oth_a - r_ho_a)) & (r_ho_a < 0.270),
    }

    row = {
        "state": state_dir.name,
        "model": model,
        "T_K": temp,
        "P_bar": press,
        "rho": round(float(np.mean(is_dens_list)), 4),
        "IS_nHB": round(2.0 * float(y_a.sum()) / (len(is_nmol_list) * is_nmol_list[0]), 3),
        "IS_gval_gpk": round(g_val / max(g_pk, 1e-9), 5),
        "sd0_flip_%": round(sd0_flip_pct, 2),
    }
    for dname, pred in defs.items():
        err, bias, f1 = eval_err_bias_f1(y_a, pred.astype(np.int8))
        row[f"err_{dname}"] = round(err, 2)
        row[f"bias_{dname}"] = round(bias, 2)

    # Also compute in-domain retrained linear optimum for (r_HO, r_other_O) to check transfer gap
    X_in = np.column_stack([r_ho_a, r_oth_a - r_ho_a])
    pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1e6, max_iter=1000))])
    pipe.fit(X_in, y_a)
    pred_in = (pipe.predict_proba(X_in)[:, 1] >= 0.5).astype(np.int8)
    err_in, _, _ = eval_err_bias_f1(y_a, pred_in)
    row["err_P2_comp_indomain"] = round(err_in, 2)
    return row


def main() -> None:
    runs_dir = Path("server_prod/runs")
    out_dir = Path("server_prod/analysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        r = analyze_state(d)
        if r is not None:
            rows.append(r)
            print(f"[OK] {r['state']:24s} rho={r['rho']:.3f} sd0={r['sd0_flip_%']:5.2f}% | Ch={r['err_Chandler']:5.2f} P1={r['err_P1_rHO_0245']:5.2f} 1stO={r['err_1stO_only']:5.2f} 1stO.27={r['err_1stO_cap027']:5.2f} P2cap={r['err_P2_comp_clean']:5.2f} P3cap={r['err_P3_clean_cap027']:5.2f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "full_37state_summary.csv", index=False)

    # Summary statistics across all 37 state points
    print("\n=== MEAN ERROR ACROSS ALL 37 STATES (T=220..500K, P=-1000..20000bar, 4 WATER MODELS) ===")
    err_cols = [c for c in df.columns if c.startswith("err_")]
    for c in err_cols:
        print(f"  {c:26s}: mean={df[c].mean():.2f}%, max={df[c].max():.2f}%, mean_abs_bias={df[c.replace('err_','bias_')].abs().mean() if c.replace('err_','bias_') in df.columns else np.nan:.2f}%")

    # --- Plot: Global Phase-Diagram Comparison across T, P, and 4 Water Models ---
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=160)
    styles = [
        ("err_Chandler",         "Chandler ($r_{OO}<0.35, \\theta<30^\\circ$)", "--", "o", "#7f7f7f"),
        ("err_P1_rHO_0245",      "P1: $r_{HO} < 0.245$ nm",                      "-",  "s", "#1f77b4"),
        ("err_P2_rHO_th_lin",    "P2: $r_{HO} < 0.290 - 0.00124\\theta$",        "-",  "^", "#2ca02c"),
        ("err_1stO_only",        "1stO only (0 params)",                         ":",  "d", "#ffbb78"),
        ("err_1stO_cap027",      "1stO & $r_{HO} < 0.27$ nm (1 param!)",         "-",  "D", "#ff7f0e"),
        ("err_P3_clean_cap027",  "P3-MB: $(r_{HO}, \\theta, r_{2})$ + cap",      "-",  "*", "#d62728"),
    ]

    # Panel A: TIP4P/Ice Temperature sweep (1 bar + 500 bar for 400-500 K)
    ax = axes[0, 0]
    sub_t = df[(df["model"] == "tip4pice") & (df["P_bar"].isin([1, 500]))].sort_values("T_K")
    for col, lbl, ls, mk, c in styles:
        ax.plot(sub_t["T_K"], sub_t[col], ls=ls, marker=mk, lw=1.9, ms=5.5, color=c, label=lbl)
    ax.plot(sub_t["T_K"], sub_t["sd0_flip_%"], "k:", lw=2.0, marker="x", label="IS floor (steep≠sd0)")
    ax.set_xlabel("Temperature $T$ (K)")
    ax.set_ylabel("Error per True HB (%)")
    ax.set_title("TIP4P/Ice: Wide Temperature Sweep (220–500 K, low $P$)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: TIP4P/Ice Pressure sweep at 300 K (plus stretched -1000 bar at 280 K annotated)
    ax = axes[0, 1]
    sub_p = df[(df["model"] == "tip4pice") & (df["T_K"] == 300)].sort_values("P_bar")
    for col, lbl, ls, mk, c in styles:
        ax.plot(sub_p["P_bar"] / 1000.0, sub_p[col], ls=ls, marker=mk, lw=1.9, ms=5.5, color=c, label=lbl)
    ax.plot(sub_p["P_bar"] / 1000.0, sub_p["sd0_flip_%"], "k:", lw=2.0, marker="x", label="IS floor (steep≠sd0)")
    ax.set_xlabel("Pressure $P$ (kbar; 10 kbar = 1 GPa)")
    ax.set_ylabel("Error per True HB (%)")
    ax.set_title("TIP4P/Ice: Wide Pressure Sweep at 300 K (1–20,000 bar)")
    ax.grid(alpha=0.25)

    # Panel C: Error reduction vs Chandler across ALL 37 states (scatter vs density!)
    ax = axes[1, 0]
    for col, lbl, _, mk, c in [
        ("err_P1_rHO_0245",     "P1: $r_{HO} < 0.245$",              "-", "s", "#1f77b4"),
        ("err_P2_rHO_th_lin",   "P2: $(r_{HO}, \\theta)$ linear",    "-", "^", "#2ca02c"),
        ("err_1stO_cap027",     "1stO & $r_{HO} < 0.27$ nm (1 param)", "-", "D", "#ff7f0e"),
        ("err_P3_clean_cap027", "P3-MB: $(r_{HO}, \\theta, r_2)$",   "-", "*", "#d62728"),
    ]:
        gain = df["err_Chandler"] - df[col]  # positive = beats Chandler!
        ax.scatter(df["rho"], gain, s=42, marker=mk, color=c, alpha=0.85, label=f"{lbl} (mean {gain.mean():+.2f}%)")
    ax.axhline(0.0, color="black", ls="--", lw=1.2)
    ax.set_xlabel(r"Density $\rho$ (g/cm$^3$)")
    ax.set_ylabel("Error Reduction vs Chandler (% pts, >0 = better)")
    ax.set_title("Advantage Over Chandler Across All 37 States (4 Models, 0.85–1.35 g/cm³)")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: 4 Water Models at 300 K (1 bar, 10 kbar) & 400 K (500 bar)
    ax = axes[1, 1]
    conds = [(300, 1, "300K\n1bar"), (400, 500, "400K\n500bar"), (300, 10000, "300K\n10kbar")]
    wmodels = ["tip4pice", "tip4p2005", "spce", "tip3p"]
    x_labels, ch_v, p2c_v, p3c_v = [], [], [], []
    for t_k, p_b, clbl in conds:
        for wm in wmodels:
            s = df[(df["model"] == wm) & (df["T_K"] == t_k) & (df["P_bar"] == p_b)]
            if len(s):
                x_labels.append(f"{wm.replace('tip4p','T4P/')}\n{clbl}")
                ch_v.append(float(s["err_Chandler"].iloc[0]))
                p2c_v.append(float(s["err_1stO_cap027"].iloc[0]))
                p3c_v.append(float(s["err_P3_clean_cap027"].iloc[0]))
    x = np.arange(len(x_labels))
    w = 0.27
    ax.bar(x - w, ch_v, width=w, color="#7f7f7f", label="Chandler")
    ax.bar(x, p2c_v, width=w, color="#ff7f0e", label="1stO & r_HO < 0.27 nm (1 param)")
    ax.bar(x + w, p3c_v, width=w, color="#d62728", label="P3-MB (3-var 1-line)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=6.5, rotation=30, ha="right")
    ax.set_ylabel("Zero-Shot Error per True HB (%)")
    ax.set_title("4 Water Models (TIP4P/Ice, TIP4P/2005, SPC/E, TIP3P)")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_global_37states.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved global 37-state summary & plot to {out_dir}")


if __name__ == "__main__":
    main()
