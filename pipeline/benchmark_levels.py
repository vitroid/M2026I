#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Hierarchical HB benchmark (Levels 1-4), AIC/BIC parsimony analysis, and cross-(T,P) transferability."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


FEAT_2BODY_9 = [
    "r_OO", "r_HO", "r_Hother_Oa",
    "r_Od_Ha_min", "r_Od_Ha_max",
    "r_Hd_Ha_min", "r_Hd_Ha_max",
    "r_Hother_Ha_min", "r_Hother_Ha_max",
]
FEAT_2BODY_FULL = FEAT_2BODY_9 + ["theta_OOH", "theta_OHO", "E_pair"]
FEAT_COMP = [
    "is_closest_O_for_H", "r_other_O_for_H", "dr_comp_H",
    "r_comp_H1_to_Oa", "r_comp_H2_to_Oa", "r_comp_H3_to_Oa",
]
FEAT_ENV = [
    "n_O_035_d", "n_O_035_a", "n_O_045_d", "n_O_045_a",
    "cn_d2_1", "cn_d2_2", "cn_d2_3", "cn_d2_4", "cn_d2_5", "cn_d2_6",
]


def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    n_hb = int(np.sum(y_true == 1))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    err_per_hb = (fp + fn) / max(n_hb, 1)
    bias_per_hb = (fp - fn) / max(n_hb, 1)
    out = {
        "n_hb": n_hb,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": prec,
        "recall": rec,
        "F1": f1,
        "err_per_HB_%": 100.0 * err_per_hb,
        "bias_per_HB_%": 100.0 * bias_per_hb,
    }
    if y_prob is not None:
        p = np.clip(y_prob, 1e-12, 1.0 - 1e-12)
        nll = -float(np.sum(y_true * np.log(p) + (1 - y_true) * np.log(1.0 - p)))
        out["NLL"] = nll
        out["bits_per_HB"] = (nll / np.log(2.0)) / max(n_hb, 1)
    else:
        out["NLL"] = np.nan
        out["bits_per_HB"] = np.nan
    return out


def optimize_1d_threshold(x: np.ndarray, y: np.ndarray, less_than: bool = True) -> float:
    """Find threshold minimizing FP + FN (equivalently maximizing F1/accuracy)."""
    vals = x if less_than else -x
    order = np.argsort(vals)
    s_vals = vals[order]
    s_y = y[order]
    # Total positives
    total_pos = int(s_y.sum())
    # Cumulative positives and negatives up to index i (predict 1 for <= i)
    cum_pos = np.cumsum(s_y)
    cum_neg = np.arange(1, len(s_y) + 1) - cum_pos
    # Errors = FP + FN = cum_neg + (total_pos - cum_pos)
    errs = cum_neg + (total_pos - cum_pos)
    best_i = int(np.argmin(errs))
    thr = 0.5 * (s_vals[best_i] + s_vals[min(best_i + 1, len(s_vals) - 1)])
    return float(thr if less_than else -thr)


def optimize_2d_rect(x1: np.ndarray, x2: np.ndarray, y: np.ndarray, grid1: np.ndarray, grid2: np.ndarray) -> tuple[float, float]:
    """Grid-search optimal rectangular cutoff (x1 < t1) & (x2 < t2) minimizing FP + FN."""
    best_err = np.inf
    best_pair = (float(grid1[0]), float(grid2[0]))
    for t1 in grid1:
        m1 = x1 < t1
        # restrict to m1
        x2_sub = x2[m1]
        y_sub = y[m1]
        fn_out = int(y[~m1].sum())
        for t2 in grid2:
            m2 = x2_sub < t2
            fp = int(np.sum(m2 & (y_sub == 0)))
            fn = fn_out + int(np.sum((~m2) & (y_sub == 1)))
            err = fp + fn
            if err < best_err:
                best_err = err
                best_pair = (float(t1), float(t2))
    return best_pair


def make_logistic(degree: int = 1) -> Pipeline:
    steps = []
    if degree > 1:
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    steps.append(("scaler", StandardScaler()))
    # Very weak L2 regularization (C=1e6) so fit is effectively exact MLE for AIC/BIC
    steps.append(("clf", LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")))
    return Pipeline(steps)


def make_hgb(max_depth: int = 6, max_iter: int = 200) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=max_depth,
        max_iter=max_iter,
        learning_rate=0.08,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=42,
    )


def run_state_benchmark(df: pd.DataFrame, state_name: str) -> tuple[pd.DataFrame, dict]:
    """Evaluate all Level 1-4 models using 5-fold frame-grouped CV."""
    # Pre-filter to r_OO < 0.50 nm (already true)
    y = df["hb_IS_0245"].to_numpy(dtype=np.int8)
    groups = df["frame"].to_numpy()
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df, y, groups))
    n_frames = int(df["frame"].nunique())

    # Intrinsic IS floor from sd0 if available
    sd0 = df["hb_IS_sd0_0245"].to_numpy()
    has_sd0 = sd0 >= 0
    if np.any(has_sd0):
        disagree = int(np.sum(y[has_sd0] != sd0[has_sd0]))
        n_hb_sd0 = int(np.sum(y[has_sd0] == 1))
        sd0_floor_pct = 100.0 * disagree / max(n_hb_sd0, 1)
    else:
        sd0_floor_pct = np.nan

    records = []

    def add_record(model_name: str, level: str, n_vars: int, k_params: int | None, y_pred: np.ndarray, y_prob: np.ndarray | None = None, notes: str = ""):
        m = eval_predictions(y, y_pred, y_prob)
        n_hb = m["n_hb"]
        nll = m["NLL"]
        # AIC / BIC using out-of-fold NLL (and also per-single-frame scaled AIC/BIC!)
        if k_params is not None and not np.isnan(nll):
            aic_full = 2.0 * nll + 2.0 * k_params
            bic_full = 2.0 * nll + k_params * np.log(n_hb)
            # Per-frame (1-frame effective sample size) AIC/BIC to inspect N-scaling
            nll_1f = nll / n_frames
            n_hb_1f = n_hb / n_frames
            aic_1f = 2.0 * nll_1f + 2.0 * k_params
            bic_1f = 2.0 * nll_1f + k_params * np.log(n_hb_1f)
        else:
            aic_full = bic_full = aic_1f = bic_1f = np.nan
        records.append({
            "state": state_name,
            "level": level,
            "model": model_name,
            "n_vars": n_vars,
            "k_params": k_params if k_params is not None else -1,
            "F1": m["F1"],
            "err_per_HB_%": m["err_per_HB_%"],
            "bias_per_HB_%": m["bias_per_HB_%"],
            "bits_per_HB": m["bits_per_HB"],
            "AIC_10f": aic_full,
            "BIC_10f": bic_full,
            "AIC_1f": aic_1f,
            "BIC_1f": bic_1f,
            "sd0_floor_%": sd0_floor_pct,
            "notes": notes,
        })

    # --- Fixed literature baselines ---
    # 1. Chandler (r_OO < 0.35 nm & theta_OOH < 30 deg)
    pred_ch = ((df["r_OO"].to_numpy() < 0.35) & (df["theta_OOH"].to_numpy() < 30.0)).astype(np.int8)
    add_record("Chandler_fixed", "Baseline", 2, 2, pred_ch, None, "rOO<0.35 & th<30")

    # 2. Tsuchiya curve (from work/comparechandler+mm.py): theta < -a^(r_HO - b) + c
    r_ho_arr = df["r_HO"].to_numpy(dtype=np.float64)
    th_arr = df["theta_OOH"].to_numpy(dtype=np.float64)
    # Prevent overflow for large r_HO
    exp_arg = np.clip((r_ho_arr - 0.22) * np.log(3.355e32), -500, 500)
    pred_ts = (th_arr < (-np.exp(exp_arg) + 42.0)).astype(np.int8)
    add_record("Tsuchiya_fixed", "Baseline", 2, 3, pred_ts, None, "theta<-a^(rHO-b)+c")

    # --- Level 1: Single-variable optimal thresholds (CV) ---
    for col, name in [("r_HO", "L1_rHO_thr"), ("r_OO", "L1_rOO_thr"), ("E_pair", "L1_Epair_thr")]:
        x = df[col].to_numpy(dtype=np.float64)
        pred_oof = np.zeros(len(y), dtype=np.int8)
        thrs = []
        for tr, va in splits:
            thr = optimize_1d_threshold(x[tr], y[tr], less_than=True)
            thrs.append(thr)
            pred_oof[va] = (x[va] < thr).astype(np.int8)
        add_record(name, "L1", 1, 1, pred_oof, None, f"thr={np.mean(thrs):.4f}")

    # --- Level 2: Optimized 2D rectangular cutoffs (CV) ---
    r_oo_arr = df["r_OO"].to_numpy(dtype=np.float64)
    pred_ch_opt = np.zeros(len(y), dtype=np.int8)
    ch_params = []
    for tr, va in splits:
        t1, t2 = optimize_2d_rect(
            r_oo_arr[tr], th_arr[tr], y[tr],
            np.linspace(0.30, 0.38, 17), np.linspace(22.0, 42.0, 21),
        )
        ch_params.append((t1, t2))
        pred_ch_opt[va] = ((r_oo_arr[va] < t1) & (th_arr[va] < t2)).astype(np.int8)
    add_record("L2_rOO_th_rect", "L2_rect", 2, 2, pred_ch_opt, None, f"rOO<{np.mean([p[0] for p in ch_params]):.3f},th<{np.mean([p[1] for p in ch_params]):.1f}")

    pred_ho_rect = np.zeros(len(y), dtype=np.int8)
    ho_params = []
    for tr, va in splits:
        t1, t2 = optimize_2d_rect(
            r_ho_arr[tr], th_arr[tr], y[tr],
            np.linspace(0.21, 0.27, 25), np.linspace(26.0, 52.0, 27),
        )
        ho_params.append((t1, t2))
        pred_ho_rect[va] = ((r_ho_arr[va] < t1) & (th_arr[va] < t2)).astype(np.int8)
    add_record("L2_rHO_th_rect", "L2_rect", 2, 2, pred_ho_rect, None, f"rHO<{np.mean([p[0] for p in ho_params]):.4f},th<{np.mean([p[1] for p in ho_params]):.1f}")

    # --- Parametric Probabilistic Models (Exact MLE -> AIC / BIC / CV bits/HB) ---
    param_specs = [
        ("P1_rHO_lin",       "L1_prob", ["r_HO"],                     1),
        ("P1_rHO_quad",      "L1_prob", ["r_HO"],                     2),
        ("P1_rOO_lin",       "L1_prob", ["r_OO"],                     1),
        ("P1_Epair_lin",     "L1_prob", ["E_pair"],                   1),
        ("P2_rOO_th_lin",    "L2_prob", ["r_OO", "theta_OOH"],        1),
        ("P2_rOO_th_quad",   "L2_prob", ["r_OO", "theta_OOH"],        2),
        ("P2_rHO_th_lin",    "L2_prob", ["r_HO", "theta_OOH"],        1),
        ("P2_rHO_th_quad",   "L2_prob", ["r_HO", "theta_OOH"],        2),
        ("P2_rHO_rOO_lin",   "L2_prob", ["r_HO", "r_OO"],             1),
        ("P2_rHO_rOO_quad",  "L2_prob", ["r_HO", "r_OO"],             2),
        ("P2_rHO_Epair_lin", "L2_prob", ["r_HO", "E_pair"],           1),
        ("P2_rHO_comp_lin",  "L2_mb",   ["r_HO", "dr_comp_H"],        1),
        ("P2_rHO_comp_quad", "L2_mb",   ["r_HO", "dr_comp_H"],        2),
        ("P3_rHO_th_comp",   "L3_mb",   ["r_HO", "theta_OOH", "dr_comp_H"], 1),
    ]
    fitted_full = {}
    for mname, lvl, cols, deg in param_specs:
        X = df[cols].to_numpy(dtype=np.float64)
        prob_oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            pipe = make_logistic(degree=deg)
            pipe.fit(X[tr], y[tr])
            prob_oof[va] = pipe.predict_proba(X[va])[:, 1]
        pred_oof = (prob_oof >= 0.5).astype(np.int8)
        # Number of fitted parameters (intercept + coefs)
        n_d = len(cols)
        k_params = (1 + n_d) if deg == 1 else (1 + n_d + n_d * (n_d + 1) // 2)
        add_record(mname, lvl, n_d, k_params, pred_oof, prob_oof)
        # Also fit on full state for transfer evaluation if needed
        if state_name == "liq_300K_1bar":
            pipe_full = make_logistic(degree=deg)
            pipe_full.fit(X, y)
            fitted_full[mname] = (cols, pipe_full)

    # --- Non-parametric ML Benchmarks (Levels 2, 3, 4) ---
    hgb_specs = [
        ("L2_HGB_rOO_th",     "L2_ML", ["r_OO", "theta_OOH"]),
        ("L2_HGB_rHO_th",     "L2_ML", ["r_HO", "theta_OOH"]),
        ("L2_HGB_rHO_comp",   "L2_mb", ["r_HO", "dr_comp_H"]),
        ("L3_HGB_2body9",     "L3_ML", FEAT_2BODY_9),
        ("L3_HGB_2body_full", "L3_ML", FEAT_2BODY_FULL),
        ("L4_HGB_2b_comp",    "L4_ML", FEAT_2BODY_FULL + FEAT_COMP),
        ("L4_HGB_all",        "L4_ML", FEAT_2BODY_FULL + FEAT_COMP + FEAT_ENV),
    ]
    for mname, lvl, cols in hgb_specs:
        X = df[cols].to_numpy(dtype=np.float64)
        prob_oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            clf = make_hgb()
            clf.fit(X[tr], y[tr])
            prob_oof[va] = clf.predict_proba(X[va])[:, 1]
        pred_oof = (prob_oof >= 0.5).astype(np.int8)
        add_record(mname, lvl, len(cols), None, pred_oof, prob_oof)
        if state_name == "liq_300K_1bar":
            clf_full = make_hgb()
            clf_full.fit(X, y)
            fitted_full[mname] = (cols, clf_full)

    return pd.DataFrame(records), fitted_full


def make_benchmark_plots(all_df: pd.DataFrame, transfer_df: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Fig 1: Hierarchy Error/HB across Pressures at 300 K (with Intrinsic sd0 Floor!) ---
    liq300_states = [
        "liq_300K_1bar", "liq_300K_1000bar", "liq_300K_3000bar",
        "liq_300K_6000bar", "liq_300K_10000bar", "liq_300K_20000bar",
    ]
    ps_kbar = [0.001, 1.0, 3.0, 6.0, 10.0, 20.0]

    models_to_plot = [
        ("Chandler_fixed",     "Chandler (rOO<0.35, θ<30°)",        "--", "o", "#7f7f7f"),
        ("P1_rHO_lin",         "L1: r_HO alone (1 var, k=2)",       "-",  "s", "#1f77b4"),
        ("P2_rHO_th_quad",     "L2: (r_HO, θ) quad (2 vars, k=6)",  "-",  "^", "#2ca02c"),
        ("P2_rHO_comp_lin",    "L2-MB: (r_HO, Δr_comp) (2 vars)",   "-.", "D", "#ff7f0e"),
        ("L3_HGB_2body_full",  "L3: Full 2-body ceiling (ML)",      "-",  "v", "#9467bd"),
        ("L4_HGB_all",         "L4: 2-body + Many-body (ML)",       "-",  "*", "#d62728"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)

    # Left: Error per HB (%) vs Pressure
    ax = axes[0]
    for mkey, label, ls, mk, col in models_to_plot:
        ys = []
        for st in liq300_states:
            sub = all_df[(all_df["state"] == st) & (all_df["model"] == mkey)]
            ys.append(float(sub["err_per_HB_%"].iloc[0]) if len(sub) else np.nan)
        ax.plot(ps_kbar, ys, ls=ls, marker=mk, lw=2.0, ms=6, color=col, label=label)

    # Plot intrinsic sd0 floor where measured
    floor_p, floor_y = [], []
    for p, st in zip(ps_kbar, liq300_states):
        sub = all_df[(all_df["state"] == st) & (all_df["model"] == "P1_rHO_lin")]
        if len(sub) and not np.isnan(sub["sd0_floor_%"].iloc[0]):
            floor_p.append(p)
            floor_y.append(float(sub["sd0_floor_%"].iloc[0]))
    if floor_p:
        ax.plot(floor_p, floor_y, "k:", lw=2.2, marker="X", ms=7, label="Part-1 IS floor (steep vs sd0)")
        ax.fill_between(floor_p, 0, floor_y, color="gray", alpha=0.12)

    ax.set_xlabel("Pressure (kbar; 10 kbar = 1 GPa)", fontsize=11)
    ax.set_ylabel("Classification Error per True HB: (FP+FN)/N_HB (%)", fontsize=10.5)
    ax.set_title("Feature Hierarchy vs Pressure (Liquid 300 K, 5-fold Frame CV)", fontsize=11.5)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    # Right: Conditional Entropy (bits per HB) vs Pressure
    ax = axes[1]
    for mkey, label, ls, mk, col in models_to_plot[1:]:
        ys = []
        for st in liq300_states:
            sub = all_df[(all_df["state"] == st) & (all_df["model"] == mkey)]
            ys.append(float(sub["bits_per_HB"].iloc[0]) if len(sub) else np.nan)
        ax.plot(ps_kbar, ys, ls=ls, marker=mk, lw=2.0, ms=6, color=col, label=label)
    ax.set_xlabel("Pressure (kbar; 10 kbar = 1 GPa)", fontsize=11)
    ax.set_ylabel("Cross-Validated Entropy H(IS | x) (bits / true HB)", fontsize=10.5)
    ax.set_title("Information-Theoretic Uncertainty vs Pressure (300 K)", fontsize=11.5)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_hierarchy_vs_pressure.png", dpi=160)
    plt.close(fig)

    # --- Fig 2: Parsimony / Pareto Curve (k parameters vs Error & bits/HB) at 1 bar vs 10000 bar ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)
    pareto_models = [
        "P1_rOO_lin", "P1_Epair_lin", "P1_rHO_lin", "P1_rHO_quad",
        "P2_rOO_th_lin", "P2_rOO_th_quad",
        "P2_rHO_th_lin", "P2_rHO_th_quad",
        "P2_rHO_rOO_lin", "P2_rHO_rOO_quad",
        "P2_rHO_comp_lin", "P2_rHO_comp_quad",
        "P3_rHO_th_comp",
    ]
    for ax, st, title in zip(axes, ["liq_300K_1bar", "liq_300K_10000bar"], ["Ambient: 300 K, 1 bar", "High-P: 300 K, 10000 bar"]):
        sub = all_df[(all_df["state"] == st) & (all_df["model"].isin(pareto_models))].copy()
        colors = {"L1_prob": "#1f77b4", "L2_prob": "#2ca02c", "L2_mb": "#ff7f0e", "L3_mb": "#d62728"}
        for _, r in sub.iterrows():
            c = colors.get(r["level"], "black")
            ax.scatter(r["k_params"], r["err_per_HB_%"], s=75, color=c, zorder=4)
            ax.annotate(r["model"], (r["k_params"], r["err_per_HB_%"]), textcoords="offset points", xytext=(5, 3), fontsize=7.5)
        # Horizontal reference lines for Chandler, L3 2-body ceiling, L4 many-body, and sd0 floor
        for mkey, lbl, ls, col in [
            ("Chandler_fixed", "Chandler fixed", "--", "gray"),
            ("L3_HGB_2body_full", "L3 Full 2-body ML", "-.", "#9467bd"),
            ("L4_HGB_all", "L4 Many-body ML", ":", "#d62728"),
        ]:
            val = float(all_df[(all_df["state"] == st) & (all_df["model"] == mkey)]["err_per_HB_%"].iloc[0])
            ax.axhline(val, ls=ls, lw=1.4, color=col, label=f"{lbl} ({val:.2f}%)")
        fl = float(sub["sd0_floor_%"].iloc[0])
        if not np.isnan(fl):
            ax.axhline(fl, ls="-", lw=1.6, color="black", alpha=0.6, label=f"IS sd0 floor ({fl:.2f}%)")
        ax.set_xlabel("Number of Model Parameters $k$", fontsize=10.5)
        ax.set_ylabel("Error per True HB (%)", fontsize=10.5)
        ax.set_title(f"Parsimony / Pareto Frontier — {title}", fontsize=11.5)
        ax.set_xlim(1.2, 7.8)
        ax.legend(fontsize=7.8, loc="upper right")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_parsimony_pareto.png", dpi=160)
    plt.close(fig)

    # --- Fig 3: Cross-Condition Transfer (Trained on 300 K, 1 bar -> Tested across all liquids) ---
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=160)
    t_states = [
        "liq_250K_1bar", "liq_250K_3000bar", "liq_250K_6000bar",
        "liq_300K_1bar", "liq_300K_1000bar", "liq_300K_3000bar",
        "liq_300K_6000bar", "liq_300K_10000bar", "liq_300K_20000bar",
    ]
    t_models = [
        ("Chandler_fixed",    "Chandler fixed",             "--", "o", "#7f7f7f"),
        ("P1_rHO_lin",        "P1: r_HO alone (1 var)",     "-",  "s", "#1f77b4"),
        ("P2_rHO_th_quad",    "P2: (r_HO, θ) quad",         "-",  "^", "#2ca02c"),
        ("P2_rHO_comp_lin",   "P2-MB: (r_HO, Δr_comp)",     "-.", "D", "#ff7f0e"),
        ("L3_HGB_2body_full", "L3: Full 2-body ML",         "-",  "v", "#9467bd"),
        ("L4_HGB_all",        "L4: Many-body ML",           "-",  "*", "#d62728"),
    ]
    x = np.arange(len(t_states))
    for mkey, label, ls, mk, col in t_models:
        ys = []
        for st in t_states:
            sub = transfer_df[(transfer_df["test_state"] == st) & (transfer_df["model"] == mkey)]
            ys.append(float(sub["err_per_HB_%"].iloc[0]) if len(sub) else np.nan)
        ax.plot(x, ys, ls=ls, marker=mk, lw=2.0, ms=6, color=col, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("liq_", "") for s in t_states], rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Transfer Error per True HB (%)", fontsize=10.5)
    ax.set_title("Transferability: Models Trained ONLY at (300 K, 1 bar) Tested Across (T, P)", fontsize=11.5)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_transferability.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("pipeline/datasets"))
    parser.add_argument("--out-dir", type=Path, default=Path("pipeline/benchmarks"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load all liquid datasets (plus ice6/ice7 for transfer check)
    datasets: dict[str, pd.DataFrame] = {}
    for p in sorted(args.data_dir.glob("*.pkl.gz")):
        st = p.name.replace(".pkl.gz", "")
        datasets[st] = pd.read_pickle(p)

    # Run within-state benchmarks on all 9 liquid states
    all_tables = []
    trained_300_1bar = {}
    for st, df in datasets.items():
        if not st.startswith("liq_"):
            continue
        print(f"[BENCH] {st} ({len(df)} directed pairs, {int(df['hb_IS_0245'].sum())} HBs)...", flush=True)
        tbl, fitted = run_state_benchmark(df, st)
        all_tables.append(tbl)
        if st == "liq_300K_1bar":
            trained_300_1bar = fitted

    all_df = pd.concat(all_tables, ignore_index=True)
    all_df.to_csv(args.out_dir / "within_state_benchmark.csv", index=False)

    # Cross-condition transfer: train ONLY on liq_300K_1bar, test on all states (liquids + crystals!)
    transfer_rows = []
    for st, df in datasets.items():
        y = df["hb_IS_0245"].to_numpy(dtype=np.int8)
        # Fixed Chandler
        pred_ch = ((df["r_OO"].to_numpy() < 0.35) & (df["theta_OOH"].to_numpy() < 30.0)).astype(np.int8)
        m_ch = eval_predictions(y, pred_ch, None)
        transfer_rows.append({"test_state": st, "model": "Chandler_fixed", **m_ch})
        # Trained models from 300 K, 1 bar
        for mname, (cols, clf) in trained_300_1bar.items():
            X = df[cols].to_numpy(dtype=np.float64)
            prob = clf.predict_proba(X)[:, 1]
            pred = (prob >= 0.5).astype(np.int8)
            m = eval_predictions(y, pred, prob)
            transfer_rows.append({"test_state": st, "model": mname, **m})

    transfer_df = pd.DataFrame(transfer_rows)
    transfer_df.to_csv(args.out_dir / "transfer_from_300K_1bar.csv", index=False)

    # Print readable tables for key states: 300K 1bar, 300K 6000bar, 300K 10000bar
    for st in ("liq_300K_1bar", "liq_300K_6000bar", "liq_300K_10000bar", "liq_300K_20000bar"):
        print(f"\n================ {st} ================")
        sub = all_df[all_df["state"] == st][
            ["level", "model", "n_vars", "k_params", "F1", "err_per_HB_%", "bias_per_HB_%", "bits_per_HB", "AIC_1f", "BIC_1f", "notes"]
        ].copy()
        for col in ("F1", "bits_per_HB"):
            sub[col] = sub[col].round(4)
        for col in ("err_per_HB_%", "bias_per_HB_%", "AIC_1f", "BIC_1f"):
            sub[col] = sub[col].round(2)
        print(sub.to_string(index=False))

    make_benchmark_plots(all_df, transfer_df, args.out_dir)
    print(f"\nSaved benchmark tables and plots to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
