#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Generate publication-ready JCP-style figures (Figs. 1-5, vector PDF + 300-dpi PNG)
for M2026I, following REVIEW.md / JCP figure guidelines:
  - No overall figure titles (titles go in captions)
  - JCP print-scale fonts (8-10 pt at 7.0 in double-column width)
  - Consistent notation (r_OH, r_other, theta_OOH, epsilon_HB, bit/HB)
  - Colorblind-safe / perceptually uniform colormaps + distinct linestyles & markers
  - Exact Nearest-O (r_OH < 0.27 nm) series across all panels including Fig. 5
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Add repo root to import existing analysis helpers cleanly
import sys
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pilot_basis.analyze_basis import summarize_state_dir
from pipeline.extract_features import extract_frame_df
from pipeline.analyze_network_and_boundaries import evaluate_network_for_mask
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUT = REPO / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# JCP typography & clean styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "axes.titlesize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] Saved {stem}.pdf & {stem}.png", flush=True)


def make_fig1() -> None:
    """Fig. 1: IS g_OH(r), P(E_pair), and 4-panel (r1, r2) proton distributions."""
    runs = REPO / "pilot_basis/runs"
    liq_keys = [
        ("liq_300K_1bar", "Liq. 1 bar"),
        ("liq_300K_1000bar", "Liq. 1 kbar"),
        ("liq_300K_3000bar", "Liq. 3 kbar"),
        ("liq_300K_6000bar", "Liq. 6 kbar"),
        ("liq_300K_10000bar", "Liq. 10 kbar"),
        ("liq_300K_20000bar", "Liq. 20 kbar"),
    ]
    cryst_keys = [
        ("ice1h_250K_1bar", "Ice Ih (1 bar)", "#CC3311", "--"),
        ("ice6_300K_10000bar", "Ice VI (10 kbar)", "#AA3377", "-."),
        ("ice7_300K_40000bar", "Ice VII (40 kbar)", "#111111", ":"),
    ]
    data = {}
    for k, _ in liq_keys:
        data[k] = summarize_state_dir(runs / k, "quench_steep_*.gro")
    for k, _, _, _ in cryst_keys:
        data[k] = summarize_state_dir(runs / k, "quench_steep_*.gro")

    fig = plt.figure(figsize=(7.0, 5.5))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.0], hspace=0.36)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.28)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1], wspace=0.14)

    cmap = plt.cm.viridis(np.linspace(0.05, 0.90, len(liq_keys)))

    # (a) IS g_OH(r)
    ax = fig.add_subplot(gs_top[0])
    for col, (k, lbl) in zip(cmap, liq_keys):
        d = data[k]
        ax.plot(d["_r_grid"], d["_g_oh"], lw=1.3, color=col, label=lbl)
    for k, lbl, col, ls in cryst_keys:
        d = data[k]
        ax.plot(d["_r_grid"], d["_g_oh"], lw=1.35, color=col, ls=ls, label=lbl)
    ax.set_xlim(0.145, 0.355)
    ax.set_ylim(0, 26.5)
    ax.axvspan(0.22, 0.27, color="#EE7733", alpha=0.10)
    ax.set_xlabel(r"Intermolecular $r_{\mathrm{OH}}$ (nm)")
    ax.set_ylabel(r"IS $g_{\mathrm{OH}}(r)$")
    ax.text(0.03, 0.93, "(a)", transform=ax.transAxes, fontweight="bold", va="top")
    ax.legend(fontsize=6.2, frameon=True, loc="upper right", ncol=2, handlelength=1.6, columnspacing=0.8)
    ax.grid(alpha=0.22)

    # Valley inset
    ax_in = ax.inset_axes([0.36, 0.22, 0.59, 0.35])
    for col, (k, _) in zip(cmap, liq_keys):
        ax_in.plot(data[k]["_r_grid"], data[k]["_g_oh"], lw=1.1, color=col)
    for k, _, col, ls in cryst_keys:
        ax_in.plot(data[k]["_r_grid"], data[k]["_g_oh"], lw=1.15, color=col, ls=ls)
    ax_in.set_xlim(0.20, 0.29)
    ax_in.set_ylim(0, 0.65)
    ax_in.tick_params(labelsize=6.5)
    ax_in.grid(alpha=0.22)

    # (b) IS P(E_pair)
    ax = fig.add_subplot(gs_top[1])
    for col, (k, lbl) in zip(cmap, liq_keys):
        d = data[k]
        ax.plot(d["_e_centers"], d["_e_hist"], lw=1.3, color=col, label=lbl)
    for k, lbl, col, ls in cryst_keys:
        d = data[k]
        ax.plot(d["_e_centers"], d["_e_hist"], lw=1.35, color=col, ls=ls, label=lbl)
    ax.set_xlim(-32, 10)
    ax.set_ylim(0, 0.23)
    ax.set_xlabel(r"IS pair energy $E_{\mathrm{pair}}$ (kJ/mol)")
    ax.set_ylabel(r"Probability density ($\mathrm{mol/kJ}$)")
    ax.text(0.03, 0.93, "(b)", transform=ax.transAxes, fontweight="bold", va="top")
    ax.grid(alpha=0.22)

    # (c)-(f) 4-panel (r1, r2) distributions
    panels = [
        ("liq_300K_1bar", "(c) Liq. 1 bar", r"$\rho=1.00$"),
        ("liq_300K_10000bar", "(d) Liq. 10 kbar", r"$\rho=1.23$"),
        ("liq_300K_20000bar", "(e) Liq. 20 kbar", r"$\rho=1.34$"),
        ("ice6_300K_10000bar", "(f) Ice VI 10 kbar", r"$\rho=1.33$"),
    ]
    for idx, (k, ptitle, rhotxt) in enumerate(panels):
        ax = fig.add_subplot(gs_bot[idx])
        d = data[k]
        ax.hist2d(
            d["_r1"], d["_r2"],
            bins=[np.linspace(0.15, 0.29, 57), np.linspace(0.18, 0.38, 65)],
            cmap="inferno", cmin=1, norm=matplotlib.colors.LogNorm(vmin=1, vmax=1500),
        )
        ax.plot([0.15, 0.29], [0.15, 0.29], color="#333333", ls="--", lw=1.0, alpha=0.85)
        ax.axvline(0.245, color="#0072B2", ls=":", lw=0.95, alpha=0.85)
        ax.axhline(0.245, color="#0072B2", ls=":", lw=0.95, alpha=0.85)
        ax.set_xlim(0.15, 0.29)
        ax.set_ylim(0.18, 0.38)
        ax.set_xticks([0.16, 0.20, 0.24, 0.28])
        ax.set_xlabel(r"$r_1$ (nm)")
        if idx == 0:
            ax.set_ylabel(r"$r_2$ (nm)")
        else:
            ax.set_yticklabels([])
        ax.text(0.04, 0.94, ptitle, transform=ax.transAxes, fontsize=7.4, fontweight="bold", va="top")
        ax.text(0.96, 0.05, rhotxt + r" g/cm$^3$", transform=ax.transAxes, fontsize=6.6, va="bottom", ha="right", color="#222222")

    save_fig(fig, "fig1")


def load_directed_frames(state_name: str) -> pd.DataFrame:
    d = REPO / "pilot_basis/runs" / state_name
    dfs = []
    for snap in sorted(d.glob("snap_*.gro")):
        tag = snap.stem.split("_")[1]
        sd0 = d / f"quench_sd0_{tag}.gro"
        dfs.append(extract_frame_df(snap, d / f"quench_steep_{tag}.gro", sd0 if sd0.exists() else None, state_name, int(tag)))
    return pd.concat(dfs, ignore_index=True)


def make_fig2(df_1bar: pd.DataFrame, df_10k: pd.DataFrame) -> None:
    """Fig. 2: 2D posterior probability distributions & decision boundaries at 300 K (1 bar & 10 kbar)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4), gridspec_kw={"wspace": 0.30, "hspace": 0.28})
    states = [
        (df_1bar, "(a)", "(b)", "300 K, 1 bar"),
        (df_10k,  "(c)", "(d)", "300 K, 10 kbar"),
    ]
    for row_i, (df, tag_l, tag_r, st_lbl) in enumerate(states):
        r_oh = df["r_HO"].to_numpy()
        th = df["theta_OOH"].to_numpy()
        r_oth = df["r_other_O_for_H"].to_numpy()
        y = df["hb_IS_0245"].to_numpy()

        # Left: (r_OH, theta_OOH)
        ax = axes[row_i, 0]
        xb = np.linspace(0.15, 0.32, 69)
        yb = np.linspace(0.0, 65.0, 66)
        tot, _, _ = np.histogram2d(r_oh, th, bins=[xb, yb])
        pos, _, _ = np.histogram2d(r_oh[y == 1], th[y == 1], bins=[xb, yb])
        with np.errstate(divide="ignore", invalid="ignore"):
            prob = np.where(tot >= 5, pos / tot, np.nan)
        im = ax.pcolormesh(xb, yb, prob.T, cmap="RdBu", vmin=0.0, vmax=1.0, shading="auto")
        xc, yc = 0.5 * (xb[:-1] + xb[1:]), 0.5 * (yb[:-1] + yb[1:])
        ax.contour(xc, yc, np.nan_to_num(prob.T, nan=-1.0), levels=[0.5], colors=["black"], linewidths=1.3)
        th_line = np.linspace(0, 65, 200)
        ax.axvline(0.2451, color="#0072B2", ls="--", lw=1.5, label=r"$r_{\mathrm{OH}} = 0.245$ nm")
        ax.plot(0.2899 - 0.00124 * th_line, th_line, color="#009E73", ls="-", lw=1.6, label=r"2-body linear")
        d_oh = 0.09572
        th_ch = np.linspace(0, 30, 100)
        r_ch = np.sqrt(0.35**2 + d_oh**2 - 2 * 0.35 * d_oh * np.cos(np.radians(th_ch)))
        ax.plot(r_ch, th_ch, color="#AA3377", ls=":", lw=1.8, label=r"Luzar–Chandler")
        ax.plot([0.15, r_ch[-1]], [30.0, 30.0], color="#AA3377", ls=":", lw=1.8)
        ax.set_xlim(0.15, 0.32)
        ax.set_ylim(0, 65)
        ax.set_ylabel(r"$\theta_{\mathrm{OOH}}$ (deg)")
        if row_i == 1:
            ax.set_xlabel(r"Instantaneous $r_{\mathrm{OH}}$ (nm)")
        ax.text(0.04, 0.94, f"{tag_l} {st_lbl}", transform=ax.transAxes, fontweight="bold", fontsize=8.0, va="top",
                bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.5))
        if row_i == 0:
            ax.legend(fontsize=6.5, loc="upper right", facecolor="white", framealpha=0.9)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(r"$P(y = 1)$", fontsize=7.8)
        cb.ax.tick_params(labelsize=7.2)

        # Right: (r_OH, r_other)
        ax = axes[row_i, 1]
        xb2 = np.linspace(0.15, 0.33, 73)
        yb2 = np.linspace(0.15, 0.36, 85)
        tot2, _, _ = np.histogram2d(r_oh, r_oth, bins=[xb2, yb2])
        pos2, _, _ = np.histogram2d(r_oh[y == 1], r_oth[y == 1], bins=[xb2, yb2])
        with np.errstate(divide="ignore", invalid="ignore"):
            prob2 = np.where(tot2 >= 5, pos2 / tot2, np.nan)
        im2 = ax.pcolormesh(xb2, yb2, prob2.T, cmap="RdBu", vmin=0.0, vmax=1.0, shading="auto")
        xc2, yc2 = 0.5 * (xb2[:-1] + xb2[1:]), 0.5 * (yb2[:-1] + yb2[1:])
        ax.contour(xc2, yc2, np.nan_to_num(prob2.T, nan=-1.0), levels=[0.5], colors=["black"], linewidths=1.3)
        ax.plot([0.15, 0.33], [0.15, 0.33], color="#222222", ls="--", lw=1.4, label=r"$r_{\mathrm{OH}} = r_{\mathrm{other}}$")
        ro_line = np.linspace(0.15, 0.36, 200)
        ax.plot(0.891 * ro_line + 0.0177, ro_line, color="#EE7733", lw=1.7, label=r"Competition linear")
        sub_sd = df[df["hb_IS_sd0_0245"] >= 0]
        flips = sub_sd[sub_sd["hb_IS_0245"] != sub_sd["hb_IS_sd0_0245"]]
        ax.scatter(flips["r_HO"], flips["r_other_O_for_H"], s=7, color="#66EE22", edgecolor="black", lw=0.25, alpha=0.8, label=r"Path-dependent IS")
        ax.set_xlim(0.15, 0.33)
        ax.set_ylim(0.15, 0.36)
        ax.set_ylabel(r"Competing $r_{\mathrm{other}}$ (nm)")
        if row_i == 1:
            ax.set_xlabel(r"Instantaneous $r_{\mathrm{OH}}$ (nm)")
        ax.text(0.04, 0.94, f"{tag_r} {st_lbl}", transform=ax.transAxes, fontweight="bold", fontsize=8.0, va="top",
                bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.5))
        if row_i == 0:
            ax.legend(fontsize=6.3, loc="lower right", facecolor="white", framealpha=0.92)
        cb2 = fig.colorbar(im2, ax=ax, pad=0.02)
        cb2.set_label(r"$P(y = 1)$", fontsize=7.8)
        cb2.ax.tick_params(labelsize=7.2)

    save_fig(fig, "fig2")


def make_fig3() -> None:
    """Fig. 3: Feature hierarchy error and conditional entropy vs pressure (300 K)."""
    all_df = pd.read_csv(REPO / "pipeline/benchmarks/within_state_benchmark.csv")
    states = ["liq_300K_1bar", "liq_300K_1000bar", "liq_300K_3000bar", "liq_300K_6000bar", "liq_300K_10000bar", "liq_300K_20000bar"]
    ps = [0.001, 1.0, 3.0, 6.0, 10.0, 20.0]

    # Also compute exact Nearest-O (< 0.27 nm) error across the 6 pressure points
    nearest_errs = []
    for st in states:
        d = load_directed_frames(st)
        y = d["hb_IS_0245"].to_numpy()
        p = ((d["is_closest_O_for_H"] == 1) & (d["r_HO"] < 0.27)).to_numpy().astype(int)
        nearest_errs.append(100.0 * float(np.sum(y != p)) / float(np.sum(y)))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.25), gridspec_kw={"wspace": 0.26})

    # (a) Error per HB
    ax = axes[0]
    series = [
        ("Chandler_fixed",    "Luzar–Chandler",          "--", "o", "#777777"),
        ("P1_rHO_lin",        r"Level 1: $r_{\mathrm{OH}}$", "-", "s", "#0072B2"),
        ("P2_rHO_th_lin",     r"Level 2: $(r_{\mathrm{OH}}, \theta)$", "-", "^", "#009E73"),
        ("L3_HGB_2body_full", "Level 3: All 2-body (12)", "-.", "v", "#AA3377"),
        ("L4_HGB_all",        "Level 4: All 2+many (28)", "-", "*", "#CC3311"),
    ]
    for mkey, lbl, ls, mk, col in series:
        ys = [float(all_df[(all_df["state"] == st) & (all_df["model"] == mkey)]["err_per_HB_%"].iloc[0]) for st in states]
        ax.plot(ps, ys, ls=ls, marker=mk, lw=1.4, ms=4.5, color=col, label=lbl)
    ax.plot(ps, nearest_errs, ls="-", marker="D", lw=1.6, ms=4.5, color="#EE7733", label=r"Nearest-O ($<0.27$ nm)")

    # Shaded IS quench-path floor
    fp, fy = [], []
    for p, st in zip(ps, states):
        val = float(all_df[(all_df["state"] == st) & (all_df["model"] == "P1_rHO_lin")]["sd0_floor_%"].iloc[0])
        if not np.isnan(val):
            fp.append(p)
            fy.append(val)
    ax.plot(fp, fy, "k:", lw=1.5, marker="x", ms=5, label="IS path disagreement")
    ax.fill_between(fp, 0, fy, color="gray", alpha=0.13)
    ax.set_xlabel("Pressure (kbar)")
    ax.set_ylabel(r"Error per HB $\varepsilon_{\mathrm{HB}}$ (%)")
    ax.set_ylim(0, 26.0)
    ax.text(0.03, 0.94, "(a)", transform=ax.transAxes, fontweight="bold", va="top")
    ax.grid(alpha=0.22)

    # (b) Conditional entropy H(y | x) (bit/HB)
    ax = axes[1]
    ent_series = [
        ("P1_rHO_lin",        r"Level 1: $r_{\mathrm{OH}}$", "-", "s", "#0072B2"),
        ("P2_rHO_th_lin",     r"Level 2: $(r_{\mathrm{OH}}, \theta)$", "-", "^", "#009E73"),
        ("P2_rHO_comp_lin",   r"Competition: $(r_{\mathrm{OH}}, \Delta r)$", "-", "D", "#EE7733"),
        ("L3_HGB_2body_full", "Level 3: All 2-body (12)", "-.", "v", "#AA3377"),
        ("L4_HGB_all",        "Level 4: All 2+many (28)", "-", "*", "#CC3311"),
    ]
    for mkey, lbl, ls, mk, col in ent_series:
        ys = [float(all_df[(all_df["state"] == st) & (all_df["model"] == mkey)]["bits_per_HB"].iloc[0]) for st in states]
        ax.plot(ps, ys, ls=ls, marker=mk, lw=1.4, ms=4.5, color=col, label=lbl)
    ax.set_xlabel("Pressure (kbar)")
    ax.set_ylabel(r"Conditional entropy $H(y\mid\mathbf{x})$ (bit/HB)")
    ax.text(0.03, 0.94, "(b)", transform=ax.transAxes, fontweight="bold", va="top")
    ax.grid(alpha=0.22)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, fontsize=6.4, frameon=True, handlelength=1.5, columnspacing=0.9)
    save_fig(fig, "fig3")


def make_fig4() -> None:
    """Fig. 4: Wide 37-state (T, P) & 4-water-model transferability test."""
    df = pd.read_csv(REPO / "server_prod/analysis/full_37state_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.25), gridspec_kw={"wspace": 0.26, "hspace": 0.34})

    styles = [
        ("err_Chandler",        "Luzar–Chandler",               "--", "o", "#777777"),
        ("err_P1_rHO_0245",     r"$r_{\mathrm{OH}} < 0.245$ nm","-",  "s", "#0072B2"),
        ("err_P2_rHO_th_lin",   "2-body linear",                "-",  "^", "#009E73"),
        ("err_1stO_only",       "Nearest-O (no cap)",           ":",  "d", "#F0B27A"),
        ("err_1stO_cap027",     r"Nearest-O ($<0.27$ nm)",      "-",  "D", "#EE7733"),
        ("err_P3_clean_cap027", "3-var competition",            "-.", "*", "#CC3311"),
    ]

    # (a) Temperature sweep
    ax = axes[0, 0]
    sub_t = df[(df["model"] == "tip4pice") & (df["P_bar"].isin([1, 500]))].sort_values("T_K")
    for col, lbl, ls, mk, c in styles:
        ax.plot(sub_t["T_K"], sub_t[col], ls=ls, marker=mk, lw=1.35, ms=3.8, color=c, label=lbl)
    ax.plot(sub_t["T_K"], sub_t["sd0_flip_%"], "k:", lw=1.4, marker="x", ms=4.0, label="IS path disagreement")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"Error per HB $\varepsilon_{\mathrm{HB}}$ (%)")
    ax.set_ylim(-1, 51)
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, fontweight="bold", va="top")
    ax.legend(fontsize=5.8, loc="upper left", bbox_to_anchor=(0.0, 0.87), frameon=True, handlelength=1.5)
    ax.grid(alpha=0.22)

    # (b) Pressure sweep at 300 K
    ax = axes[0, 1]
    sub_p = df[(df["model"] == "tip4pice") & (df["T_K"] == 300)].sort_values("P_bar")
    for col, lbl, ls, mk, c in styles:
        ax.plot(sub_p["P_bar"] / 1000.0, sub_p[col], ls=ls, marker=mk, lw=1.35, ms=3.8, color=c)
    ax.plot(sub_p["P_bar"] / 1000.0, sub_p["sd0_flip_%"], "k:", lw=1.4, marker="x", ms=4.0)
    ax.set_xlabel("Pressure (kbar)")
    ax.set_ylabel(r"Error per HB $\varepsilon_{\mathrm{HB}}$ (%)")
    ax.text(0.03, 0.95, "(b)", transform=ax.transAxes, fontweight="bold", va="top")
    ax.grid(alpha=0.22)

    # (c) Gain over Luzar-Chandler vs density across all 37 states
    ax = axes[1, 0]
    for col, lbl, mk, c in [
        ("err_P1_rHO_0245",     r"$r_{\mathrm{OH}} < 0.245$ nm", "s", "#0072B2"),
        ("err_P2_rHO_th_lin",   "2-body linear",                 "^", "#009E73"),
        ("err_1stO_cap027",     r"Nearest-O ($<0.27$ nm)",       "D", "#EE7733"),
        ("err_P3_clean_cap027", "3-var competition",             "*", "#CC3311"),
    ]:
        gain = df["err_Chandler"] - df[col]
        ax.scatter(df["rho"], gain, s=22, marker=mk, color=c, alpha=0.85, label=f"{lbl} ({gain.mean():+.2f}%)")
    ax.axhline(0.0, color="black", ls="--", lw=0.9)
    ax.set_ylim(-3.8, 8.0)
    ax.set_xlabel(r"Density $\rho$ (g/cm$^3$)")
    ax.set_ylabel(r"$\varepsilon_{\mathrm{HB}}^{\mathrm{LC}} - \varepsilon_{\mathrm{HB}}$ (%)")
    ax.text(0.03, 0.95, "(c)", transform=ax.transAxes, fontweight="bold", va="top")
    ax.legend(fontsize=6.0, loc="lower left", frameon=True)
    ax.grid(alpha=0.22)

    # (d) 4 water models bar chart grouped cleanly into 3 condition blocks
    ax = axes[1, 1]
    conds = [(300, 1, "300 K, 1 bar"), (400, 500, "400 K, 0.5 kbar"), (300, 10000, "300 K, 10 kbar")]
    wmodels = ["tip4pice", "tip4p2005", "spce", "tip3p"]
    wshort = {"tip4pice": "Ice", "tip4p2005": "2005", "spce": "SPC/E", "tip3p": "TIP3P"}
    xs, x_labels, ch_v, no_v, p3_v = [], [], [], [], []
    group_centers = []
    pos = 0.0
    for g_idx, (tk, pb, clbl) in enumerate(conds):
        g_xs = []
        for wm in wmodels:
            s = df[(df["model"] == wm) & (df["T_K"] == tk) & (df["P_bar"] == pb)]
            if len(s):
                xs.append(pos)
                g_xs.append(pos)
                x_labels.append(wshort[wm])
                ch_v.append(float(s["err_Chandler"].iloc[0]))
                no_v.append(float(s["err_1stO_cap027"].iloc[0]))
                p3_v.append(float(s["err_P3_clean_cap027"].iloc[0]))
                pos += 1.0
        group_centers.append((float(np.mean(g_xs)), clbl))
        if g_idx < len(conds) - 1:
            ax.axvline(pos - 0.15, color="#cccccc", ls=":", lw=0.8)
            pos += 0.7
    xs = np.array(xs)
    w = 0.27
    ax.bar(xs - w, ch_v, width=w, color="#777777", label="Luzar–Chandler")
    ax.bar(xs, no_v, width=w, color="#EE7733", label=r"Nearest-O ($<0.27$ nm)")
    ax.bar(xs + w, p3_v, width=w, color="#CC3311", label="3-var competition")
    ax.set_xticks(xs)
    ax.set_xticklabels(x_labels, fontsize=6.4, rotation=42, ha="right")
    ax.set_ylim(0, 62)
    for cx, clbl in group_centers:
        ax.text(cx, 54.0, clbl, ha="center", va="top", fontsize=6.1, color="#333333")
    ax.set_ylabel(r"Error per HB $\varepsilon_{\mathrm{HB}}$ (%)")
    ax.text(0.03, 0.96, "(d)", transform=ax.transAxes, fontweight="bold", va="top")
    ax.legend(fontsize=5.8, loc="upper left", bbox_to_anchor=(0.0, 0.81), frameon=True, ncol=1, handlelength=1.4)
    ax.grid(axis="y", alpha=0.22)

    save_fig(fig, "fig4")


def make_fig5(df_1bar: pd.DataFrame, df_10k: pd.DataFrame) -> None:
    """Fig. 5: Coordination P(n) and King ring P(R) fidelity using EXACT Nearest-O (<0.27 nm)."""
    # Fit 2-body linear model on 300 K, 1 bar
    y_tr = df_1bar["hb_IS_0245"].to_numpy(dtype=np.int8)
    lr_2b = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1e6, max_iter=1000))])
    lr_2b.fit(df_1bar[["r_HO", "theta_OOH"]].to_numpy(dtype=np.float64), y_tr)

    methods = [
        ("IS",       "Inherent structure",       "#111111"),
        ("LC",       "Luzar–Chandler",           "#888888"),
        ("rOH",      r"$r_{\mathrm{OH}} < 0.245$ nm", "#0072B2"),
        ("2b_lin",   "2-body linear",            "#009E73"),
        ("nearestO", r"Nearest-O ($<0.27$ nm)",  "#EE7733"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), gridspec_kw={"wspace": 0.24, "hspace": 0.32})
    for row_i, (df, tag_c, tag_r, st_lbl) in enumerate([
        (df_1bar, "(a)", "(b)", "300 K, 1 bar"),
        (df_10k,  "(c)", "(d)", "300 K, 10 kbar"),
    ]):
        n_mol = int(df["donor"].max()) + 1
        frames = sorted(df["frame"].unique())
        r_oh = df["r_HO"].to_numpy()
        r_oo = df["r_OO"].to_numpy()
        th = df["theta_OOH"].to_numpy()
        best = df["is_closest_O_for_H"].to_numpy() == 1
        masks = {
            "IS": df["hb_IS_0245"].to_numpy() == 1,
            "LC": (r_oo < 0.35) & (th < 30.0),
            "rOH": r_oh < 0.2451,
            "2b_lin": lr_2b.predict_proba(df[["r_HO", "theta_OOH"]].to_numpy())[:, 1] >= 0.5,
            "nearestO": best & (r_oh < 0.27),
        }

        c_avg, r_avg = {}, {}
        for mk, _, _ in methods:
            cvecs, rvecs = [], []
            for fid in frames:
                fi = df["frame"].to_numpy() == fid
                out = evaluate_network_for_mask(df.loc[fi], masks[mk][fi], n_mol=n_mol)
                cvecs.append([out["coord_p"][k] for k in range(8)])
                rvecs.append([out["ring_p"][r] for r in range(3, 9)])
            c_avg[mk] = np.mean(cvecs, axis=0)
            r_avg[mk] = np.mean(rvecs, axis=0)

        # Left: P(n)
        ax = axes[row_i, 0]
        ks = [2, 3, 4, 5, 6]
        x = np.arange(len(ks))
        w = 0.82 / len(methods)
        for idx, (mk, lbl, col) in enumerate(methods):
            vals = [100.0 * c_avg[mk][k] for k in ks]
            ax.bar(x + (idx - (len(methods) - 1) / 2) * w, vals, width=w, color=col, alpha=0.92, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_ylabel("Molecules (%)")
        ax.set_ylim(0, 92 if row_i == 0 else 86)
        if row_i == 1:
            ax.set_xlabel("Coordination number $n$")
        ax.text(0.03, 0.94, f"{tag_c} {st_lbl}", transform=ax.transAxes, fontweight="bold", va="top")
        ax.grid(axis="y", alpha=0.22)

        # Right: P(R)
        ax = axes[row_i, 1]
        rs = [4, 5, 6, 7, 8]
        x = np.arange(len(rs))
        for idx, (mk, lbl, col) in enumerate(methods):
            vals = [100.0 * r_avg[mk][r - 3] for r in rs]
            ax.bar(x + (idx - (len(methods) - 1) / 2) * w, vals, width=w, color=col, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels([str(r) for r in rs])
        ax.set_ylabel("Rings (%)")
        ax.set_ylim(0, 36)
        if row_i == 1:
            ax.set_xlabel("Ring size $R$")
        ax.text(0.03, 0.94, f"{tag_r} {st_lbl}", transform=ax.transAxes, fontweight="bold", va="top")
        ax.grid(axis="y", alpha=0.22)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=5, fontsize=6.7, frameon=True, handlelength=1.4, columnspacing=1.0)
    save_fig(fig, "fig5")


def main() -> None:
    make_fig1()
    df_1bar = load_directed_frames("liq_300K_1bar")
    df_10k = load_directed_frames("liq_300K_10000bar")
    make_fig2(df_1bar, df_10k)
    make_fig3()
    make_fig4()
    make_fig5(df_1bar, df_10k)
    print("\nAll 5 JCP publication figures generated successfully.")


if __name__ == "__main__":
    main()
