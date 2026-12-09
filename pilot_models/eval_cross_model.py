#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Extract directed-pair features for 3-site (SPC/E) and 4-site (TIP4P/2005) water
and evaluate zero-shot transferability of models trained ONLY on TIP4P/Ice (300 K, 1 bar)."""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

F_ELEC = 138.935457520287

MODEL_FF = {
    "tip4pice": {
        "n_sites": 4,
        "sigma": 0.31668,
        "epsilon": 0.88211,
        "charges": np.array([0.0, 0.5897, 0.5897, -1.1794]),
    },
    "tip4p2005": {
        "n_sites": 4,
        "sigma": 0.31589,
        "epsilon": 0.774908,
        "charges": np.array([0.0, 0.5564, 0.5564, -1.1128]),
    },
    "spce": {
        "n_sites": 3,
        "sigma": 0.316557,
        "epsilon": 0.650194,
        "charges": np.array([-0.8476, 0.4238, 0.4238]),
    },
}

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


def read_gro(path: Path, n_sites: int) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    n_atoms = int(lines[1].strip())
    if n_atoms % n_sites != 0:
        raise ValueError(f"{path}: n_atoms={n_atoms} not divisible by n_sites={n_sites}")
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


def compute_is_r_ho(coords: np.ndarray, box: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    return r_oo, np.stack([r_h1o, r_h2o], axis=1)


def extract_frame_df(snap_path: Path, is_path: Path, model_key: str, state_name: str, frame_id: int, oo_cutoff: float = 0.50) -> pd.DataFrame:
    ff = MODEL_FF[model_key]
    n_sites = ff["n_sites"]
    coords, box = read_gro(snap_path, n_sites)
    coords = unwrap_molecules(coords, box)
    n_mol = coords.shape[0]

    o_pos = coords[:, 0, :]
    oh = coords[:, 1:3, :] - o_pos[:, None, :]

    d_oo = o_pos[None, :, :] - o_pos[:, None, :]
    d_oo -= box[None, None, :] * np.round(d_oo / box[None, None, :])
    r_oo = np.linalg.norm(d_oo, axis=-1)
    np.fill_diagonal(r_oo, np.inf)
    r_oo2 = r_oo ** 2

    vec_ho = d_oo[:, None, :, :] - oh[:, :, None, :]
    r_ho = np.linalg.norm(vec_ho, axis=-1)
    diag = np.arange(n_mol)
    r_ho[diag, :, diag] = np.inf

    top2_idx = np.argpartition(r_ho, 2, axis=2)[:, :, :2]
    top2_val = np.take_along_axis(r_ho, top2_idx, axis=2)
    order = np.argsort(top2_val, axis=2)
    best_o_idx = np.take_along_axis(top2_idx, order[:, :, 0:1], axis=2)[:, :, 0]
    best_o_dist = np.take_along_axis(top2_val, order[:, :, 0:1], axis=2)[:, :, 0]
    second_o_dist = np.take_along_axis(top2_val, order[:, :, 1:2], axis=2)[:, :, 0]

    r_ho_flat = r_ho.reshape(2 * n_mol, n_mol)
    inc_idx = np.argpartition(r_ho_flat, 6, axis=0)[:6, :]
    inc_val = np.take_along_axis(r_ho_flat, inc_idx, axis=0)
    inc_ord = np.argsort(inc_val, axis=0)
    inc_idx = np.take_along_axis(inc_idx, inc_ord, axis=0)
    inc_val = np.take_along_axis(inc_val, inc_ord, axis=0)
    inc_mol = inc_idx // 2

    n_o_035 = (r_oo < 0.35).sum(axis=1)
    n_o_045 = (r_oo < 0.45).sum(axis=1)

    is_coords, is_box = read_gro(is_path, n_sites)
    r_oo_is, r_ho_is = compute_is_r_ho(is_coords, is_box)

    pair_i, pair_j = np.where(r_oo < oo_cutoff)
    n_pairs = len(pair_i)

    # Exact E_pair for 3-site or 4-site model
    shift = (o_pos[pair_i] + d_oo[pair_i, pair_j]) - o_pos[pair_j]
    q = ff["charges"]
    nz = np.where(q != 0.0)[0]  # charged site indices ([1,2,3] for 4-site; [0,1,2] for 3-site)
    q_nz = q[nz]
    q_prod = q_nz[:, None] * q_nz[None, :]
    sites_i_q = coords[pair_i][:, nz, :]
    sites_j_q = coords[pair_j][:, nz, :] + shift[:, None, :]
    dist_q = np.linalg.norm(sites_i_q[:, :, None, :] - sites_j_q[:, None, :, :], axis=-1)
    e_coul = F_ELEC * np.sum(q_prod[None, :, :] / dist_q, axis=(1, 2))
    rij = r_oo[pair_i, pair_j]
    sr6 = (ff["sigma"] / rij) ** 6
    e_lj = 4.0 * ff["epsilon"] * (sr6 * sr6 - sr6)
    e_pair = e_lj + e_coul

    # H-H distances: sites 1 and 2 are always HW1, HW2
    h_i = coords[pair_i, 1:3, :]
    h_j = coords[pair_j, 1:3, :] + shift[:, None, :]
    r_hh = np.linalg.norm(h_i[:, :, None, :] - h_j[:, None, :, :], axis=-1)

    cn_d2 = np.empty((n_pairs, 6), dtype=np.float64)
    for start in range(0, n_pairs, 2048):
        end = min(start + 2048, n_pairs)
        s2 = r_oo2[pair_i[start:end], :] + r_oo2[pair_j[start:end], :]
        cn_d2[start:end] = np.sort(np.partition(s2, 6, axis=1)[:, :6], axis=1)

    r_od_ha_min = np.minimum(r_ho[pair_j, 0, pair_i], r_ho[pair_j, 1, pair_i])
    r_od_ha_max = np.maximum(r_ho[pair_j, 0, pair_i], r_ho[pair_j, 1, pair_i])

    other_inc = np.empty((n_pairs, 3), dtype=np.float64)
    for p_idx in range(n_pairs):
        di, aj = pair_i[p_idx], pair_j[p_idx]
        other_inc[p_idx] = inc_val[:, aj][inc_mol[:, aj] != di][:3]

    d_oo_pairs = d_oo[pair_i, pair_j]
    rows_list = []
    for h in (0, 1):
        h_other = 1 - h
        oh_vec = oh[pair_i, h, :]
        ho_vec = vec_ho[pair_i, h, pair_j, :]
        r_ho_val = r_ho[pair_i, h, pair_j]
        oh_norm = np.linalg.norm(oh_vec, axis=-1)
        theta_ooh = np.degrees(np.arccos(np.clip(np.sum(oh_vec * d_oo_pairs, axis=-1) / (oh_norm * rij), -1.0, 1.0)))
        theta_oho = np.degrees(np.arccos(np.clip(np.sum((-oh_vec) * ho_vec, axis=-1) / (oh_norm * r_ho_val), -1.0, 1.0)))

        is_best = (best_o_idx[pair_i, h] == pair_j).astype(np.int8)
        r_other_O = np.where(is_best == 1, second_o_dist[pair_i, h], best_o_dist[pair_i, h])
        dr_comp = r_other_O - r_ho_val

        r_ho_is_val = r_ho_is[pair_i, h, pair_j]
        rows_list.append(pd.DataFrame({
            "state": state_name,
            "frame": np.int16(frame_id),
            "r_OO": rij.astype(np.float32),
            "r_HO": r_ho_val.astype(np.float32),
            "theta_OOH": theta_ooh.astype(np.float32),
            "theta_OHO": theta_oho.astype(np.float32),
            "E_pair": e_pair.astype(np.float32),
            "r_Hother_Oa": r_ho[pair_i, h_other, pair_j].astype(np.float32),
            "r_Od_Ha_min": r_od_ha_min.astype(np.float32),
            "r_Od_Ha_max": r_od_ha_max.astype(np.float32),
            "r_Hd_Ha_min": np.minimum(r_hh[:, h, 0], r_hh[:, h, 1]).astype(np.float32),
            "r_Hd_Ha_max": np.maximum(r_hh[:, h, 0], r_hh[:, h, 1]).astype(np.float32),
            "r_Hother_Ha_min": np.minimum(r_hh[:, h_other, 0], r_hh[:, h_other, 1]).astype(np.float32),
            "r_Hother_Ha_max": np.maximum(r_hh[:, h_other, 0], r_hh[:, h_other, 1]).astype(np.float32),
            "is_closest_O_for_H": is_best,
            "r_other_O_for_H": r_other_O.astype(np.float32),
            "dr_comp_H": dr_comp.astype(np.float32),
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
            "r_HO_IS": r_ho_is_val.astype(np.float32),
            "hb_IS_0245": (r_ho_is_val < 0.245).astype(np.int8),
        }))
    return pd.concat(rows_list, ignore_index=True)


def eval_err_f1(y: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    n_hb = int(np.sum(y == 1))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    err = 100.0 * (fp + fn) / max(n_hb, 1)
    bias = 100.0 * (fp - fn) / max(n_hb, 1)
    return err, bias, f1


def make_logistic(degree: int = 1) -> Pipeline:
    steps = []
    if degree > 1:
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    steps.append(("scaler", StandardScaler()))
    steps.append(("clf", LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")))
    return Pipeline(steps)


def make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=6, max_iter=200, learning_rate=0.08,
        min_samples_leaf=40, l2_regularization=1.0, random_state=42,
    )


def main() -> None:
    runs_dir = Path("pilot_models/runs")
    ds_dir = Path("pilot_models/datasets")
    out_dir = Path("pilot_models/analysis")
    ds_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract datasets for TIP4P/2005 and SPC/E + quick IS density / HB count diagnostics
    target_datasets: dict[str, pd.DataFrame] = {}
    is_diag = []
    for state_dir in sorted(runs_dir.iterdir()):
        if not state_dir.is_dir() or state_dir.name.startswith("_"):
            continue
        mkey = "tip4p2005" if state_dir.name.startswith("tip4p2005") else "spce"
        pkl_path = ds_dir / f"{state_dir.name}.pkl.gz"
        if pkl_path.exists():
            df = pd.read_pickle(pkl_path)
        else:
            snaps = sorted(state_dir.glob("snap_*.gro"))
            dfs = []
            for snap in snaps:
                tag = snap.stem.split("_")[1]
                is_path = state_dir / f"quench_steep_{tag}.gro"
                dfs.append(extract_frame_df(snap, is_path, mkey, state_dir.name, int(tag)))
            df = pd.concat(dfs, ignore_index=True)
            df.to_pickle(pkl_path, compression="gzip")
        target_datasets[state_dir.name] = df

        # Density from IS gro files
        dens = []
        for g in sorted(state_dir.glob("quench_steep_*.gro")):
            coords, box = read_gro(g, MODEL_FF[mkey]["n_sites"])
            dens.append((coords.shape[0] * 18.01528) / (6.02214076e23 * np.prod(box) * 1e-21))
        n_hb_per_mol = 2.0 * df["hb_IS_0245"].sum() / (10 * 512)
        is_diag.append({
            "state": state_dir.name,
            "model": mkey,
            "rho_g_cm3": round(float(np.mean(dens)), 4),
            "IS_nHB_0.245": round(float(n_hb_per_mol), 3),
            "r_HO_IS_med_HB": round(float(df.loc[df["hb_IS_0245"] == 1, "r_HO_IS"].median()), 4),
        })

    print("=== Extracted TIP4P/2005 & SPC/E Summary ===")
    df_diag = pd.DataFrame(is_diag)
    print(df_diag.to_string(index=False))
    df_diag.to_csv(out_dir / "model_is_summary.csv", index=False)

    # Also include TIP4P/Ice matching states for direct 3-model comparison
    for st in ("liq_250K_1bar", "liq_300K_1bar", "liq_300K_10000bar"):
        p = Path("pipeline/datasets") / f"{st}.pkl.gz"
        target_datasets["tip4pice_" + st.replace("liq_", "")] = pd.read_pickle(p)

    # 2. Train ALL models ONLY on TIP4P/Ice (300 K, 1 bar)
    train_df = pd.read_pickle("pipeline/datasets/liq_300K_1bar.pkl.gz")
    y_tr = train_df["hb_IS_0245"].to_numpy(dtype=np.int8)

    model_specs = [
        ("P1_rHO_lin",        ["r_HO"],                              lambda: make_logistic(1)),
        ("P2_rOO_th_lin",     ["r_OO", "theta_OOH"],                 lambda: make_logistic(1)),
        ("P2_rHO_th_lin",     ["r_HO", "theta_OOH"],                 lambda: make_logistic(1)),
        ("P2_rHO_comp_lin",   ["r_HO", "dr_comp_H"],                 lambda: make_logistic(1)),
        ("P3_rHO_th_comp",    ["r_HO", "theta_OOH", "dr_comp_H"],    lambda: make_logistic(1)),
        ("L3_HGB_2body_full", FEAT_2BODY_FULL,                       make_hgb),
        ("L4_HGB_all",        FEAT_2BODY_FULL + FEAT_COMP + FEAT_ENV, make_hgb),
    ]
    trained = {}
    for mname, cols, builder in model_specs:
        clf = builder()
        clf.fit(train_df[cols].to_numpy(dtype=np.float64), y_tr)
        trained[mname] = (cols, clf)

    # 3. Evaluate zero-shot transfer AND in-domain 5-fold CV for every target state
    rows = []
    for st in sorted(target_datasets.keys()):
        df = target_datasets[st]
        y = df["hb_IS_0245"].to_numpy(dtype=np.int8)
        groups = df["frame"].to_numpy()
        splits = list(GroupKFold(n_splits=5).split(df, y, groups))

        # Fixed Chandler & Tsuchiya
        pred_ch = ((df["r_OO"].to_numpy() < 0.35) & (df["theta_OOH"].to_numpy() < 30.0)).astype(np.int8)
        err, bias, f1 = eval_err_f1(y, pred_ch)
        rows.append({"state": st, "model": "Chandler_fixed", "transfer_err_%": err, "transfer_bias_%": bias, "indomain_err_%": err, "penalty_%": 0.0})

        r_ho_arr = df["r_HO"].to_numpy(dtype=np.float64)
        th_arr = df["theta_OOH"].to_numpy(dtype=np.float64)
        exp_arg = np.clip((r_ho_arr - 0.22) * np.log(3.355e32), -500, 500)
        pred_ts = (th_arr < (-np.exp(exp_arg) + 42.0)).astype(np.int8)
        err, bias, f1 = eval_err_f1(y, pred_ts)
        rows.append({"state": st, "model": "Tsuchiya_fixed", "transfer_err_%": err, "transfer_bias_%": bias, "indomain_err_%": err, "penalty_%": 0.0})

        for mname, cols, builder in model_specs:
            X = df[cols].to_numpy(dtype=np.float64)
            # Zero-shot transfer from TIP4P/Ice 300K 1bar (for tip4pice_300K_1bar use OOF CV as fair benchmark)
            if st == "tip4pice_300K_1bar":
                prob_oof = np.zeros(len(y))
                for tr, va in splits:
                    c = builder()
                    c.fit(X[tr], y[tr])
                    prob_oof[va] = c.predict_proba(X[va])[:, 1]
                t_err, t_bias, _ = eval_err_f1(y, (prob_oof >= 0.5).astype(np.int8))
                in_err = t_err
            else:
                _, clf = trained[mname]
                t_pred = (clf.predict_proba(X)[:, 1] >= 0.5).astype(np.int8)
                t_err, t_bias, _ = eval_err_f1(y, t_pred)
                # In-domain 5-fold CV
                prob_oof = np.zeros(len(y))
                for tr, va in splits:
                    c = builder()
                    c.fit(X[tr], y[tr])
                    prob_oof[va] = c.predict_proba(X[va])[:, 1]
                in_err, _, _ = eval_err_f1(y, (prob_oof >= 0.5).astype(np.int8))

            rows.append({
                "state": st,
                "model": mname,
                "transfer_err_%": t_err,
                "transfer_bias_%": t_bias,
                "indomain_err_%": in_err,
                "penalty_%": t_err - in_err,
            })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_dir / "cross_model_transfer.csv", index=False)

    order_models = [
        "Chandler_fixed", "Tsuchiya_fixed", "P1_rHO_lin",
        "P2_rOO_th_lin", "P2_rHO_th_lin", "P2_rHO_comp_lin",
        "P3_rHO_th_comp", "L3_HGB_2body_full", "L4_HGB_all",
    ]
    print("\n=== ZERO-SHOT TRANSFER ERROR (%) [Trained ONLY on TIP4P/Ice 300K 1bar] ===")
    piv_t = res_df.pivot(index="state", columns="model", values="transfer_err_%")[order_models].round(2)
    print(piv_t.to_string())

    print("\n=== TRANSFER PENALTY = Transfer - In-Domain CV (%) ===")
    piv_p = res_df.pivot(index="state", columns="model", values="penalty_%")[order_models].round(2)
    print(piv_p.to_string())

    print("\n=== ZERO-SHOT TRANSFER BIAS = (FP-FN)/N_HB (%) ===")
    piv_b = res_df.pivot(index="state", columns="model", values="transfer_bias_%")[order_models].round(2)
    print(piv_b.to_string())

    # Plot cross-model comparison
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160, sharey=False)
    plot_models = [
        ("Chandler_fixed",    "Chandler",           "#7f7f7f"),
        ("P1_rHO_lin",        "P1: r_HO",           "#1f77b4"),
        ("P2_rHO_th_lin",     "P2: (r_HO, θ)",      "#2ca02c"),
        ("P2_rHO_comp_lin",   "P2-MB: (r_HO, Δr)",  "#ff7f0e"),
        ("P3_rHO_th_comp",    "P3: (r_HO, θ, Δr)",  "#d62728"),
        ("L3_HGB_2body_full", "L3: 2-body ML",      "#9467bd"),
        ("L4_HGB_all",        "L4: Many-body ML",   "#8c564b"),
    ]
    conditions = [("250K_1bar", "Supercooled: 250 K, 1 bar"), ("300K_1bar", "Ambient: 300 K, 1 bar"), ("300K_10000bar", "High-P: 300 K, 10000 bar")]
    water_models = [("tip4pice", "TIP4P/Ice\n(train)"), ("tip4p2005", "TIP4P/2005\n(4-site)"), ("spce", "SPC/E\n(3-site, d_OH=0.10nm)")]

    for ax, (cond, title) in zip(axes, conditions):
        x = np.arange(len(water_models))
        width = 0.80 / len(plot_models)
        for idx, (mkey, lbl, col) in enumerate(plot_models):
            vals = [float(piv_t.loc[f"{wm}_{cond}", mkey]) for wm, _ in water_models]
            in_vals = [float(res_df[(res_df["state"] == f"{wm}_{cond}") & (res_df["model"] == mkey)]["indomain_err_%"].iloc[0]) for wm, _ in water_models]
            xpos = x + (idx - (len(plot_models) - 1) / 2) * width
            ax.bar(xpos, vals, width=width, color=col, alpha=0.88, label=lbl)
            # Mark in-domain optimum as small black tick
            ax.scatter(xpos, in_vals, color="black", s=12, zorder=5)
        ax.set_xticks(x)
        ax.set_xticklabels([wlbl for _, wlbl in water_models], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Zero-Shot Transfer Error per True HB (%)\n(black dots = in-domain retrained optimum)", fontsize=9.5)
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Cross-Water-Model Transferability (Trained ONLY on TIP4P/Ice at 300 K, 1 bar)", fontsize=12.5, y=0.99)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_cross_model_transfer.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved cross-model figure to {out_dir / 'fig_cross_model_transfer.png'}", flush=True)


if __name__ == "__main__":
    main()
