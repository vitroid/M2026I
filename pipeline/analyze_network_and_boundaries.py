#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Task C:
1. Verify network topology fidelity (mean <n_HB>, coordination distribution P(n),
   3/4/5-coord defect fractions, and shortest-path ring size distribution P(R))
   for HB definitions trained ONLY on TIP4P/Ice (300 K, 1 bar) vs IS ground truth.
2. Plot 2D posterior probability maps & decision boundaries in both
   (r_HO, theta_OOH) and (r_HO, r_other_O) planes with IS-indeterminacy overlay.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def king_ring_counts(n_nodes: int, edges: list[tuple[int, int]], max_ring: int = 8) -> dict[int, int]:
    """Count unique primitive/shortest-path rings (King criterion: shortest path between
    each pair of neighbors of a node not using that node) up to max_ring."""
    adj: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        if u != v and v not in adj[u]:
            adj[u].append(v)
            adj[v].append(u)

    found_rings: set[tuple[int, ...]] = set()
    max_depth = max_ring - 2  # path between u and v avoiding root has length R - 2

    for root in range(n_nodes):
        nbrs = adj[root]
        deg = len(nbrs)
        if deg < 2:
            continue
        for a_idx in range(deg):
            start = nbrs[a_idx]
            # BFS from start avoiding root up to max_depth
            dist = {start: 0}
            parent: dict[int, int] = {start: -1}
            q = deque([start])
            while q:
                curr = q.popleft()
                d_curr = dist[curr]
                if d_curr >= max_depth:
                    continue
                for nxt in adj[curr]:
                    if nxt == root or nxt in dist:
                        continue
                    dist[nxt] = d_curr + 1
                    parent[nxt] = curr
                    q.append(nxt)
            for b_idx in range(a_idx + 1, deg):
                target = nbrs[b_idx]
                if target not in dist:
                    continue
                ring_len = dist[target] + 2
                if ring_len < 3 or ring_len > max_ring:
                    continue
                # Reconstruct one shortest path target -> ... -> start -> root
                path = [target]
                c = target
                while parent[c] != -1:
                    c = parent[c]
                    path.append(c)
                path.append(root)
                # Canonicalize cycle (invariant under rotation and reversal)
                k = len(path)
                m = min(path)
                mi = path.index(m)
                r1 = tuple(path[mi:] + path[:mi])
                rev = list(reversed(path))
                ri = rev.index(m)
                r2 = tuple(rev[ri:] + rev[:ri])
                found_rings.add(min(r1, r2))

    counts = {r: 0 for r in range(3, max_ring + 1)}
    for cyc in found_rings:
        counts[len(cyc)] += 1
    return counts


def evaluate_network_for_mask(df_frame: pd.DataFrame, mask: np.ndarray, n_mol: int = 512) -> dict:
    don = df_frame["donor"].to_numpy()[mask]
    acc = df_frame["acceptor"].to_numpy()[mask]
    # Undirected unique HB edges between molecules
    u = np.minimum(don, acc)
    v = np.maximum(don, acc)
    if len(u) > 0:
        pairs = np.unique(np.stack([u, v], axis=1), axis=0)
        deg = np.zeros(n_mol, dtype=np.int32)
        np.add.at(deg, pairs[:, 0], 1)
        np.add.at(deg, pairs[:, 1], 1)
        edges = [(int(a), int(b)) for a, b in pairs]
    else:
        deg = np.zeros(n_mol, dtype=np.int32)
        edges = []

    coord_p = {k: float(np.mean(deg == k)) for k in range(0, 8)}
    rings = king_ring_counts(n_mol, edges, max_ring=8)
    tot_rings = sum(rings.values())
    ring_p = {r: (rings[r] / tot_rings if tot_rings > 0 else 0.0) for r in range(3, 9)}
    return {
        "mean_nHB": float(deg.mean()),
        "coord_p": coord_p,
        "ring_counts": rings,
        "ring_p": ring_p,
        "rings_per_mol": tot_rings / n_mol,
    }


def main() -> None:
    out_dir = Path("pipeline/network_and_boundaries")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fit canonical linear models on TIP4P/Ice 300 K, 1 bar
    df_tr = pd.read_pickle("pipeline/datasets/liq_300K_1bar.pkl.gz")
    y_tr = df_tr["hb_IS_0245"].to_numpy(dtype=np.int8)

    def fit_lr(cols: list[str]) -> Pipeline:
        p = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=1e6, max_iter=1000))])
        p.fit(df_tr[cols].to_numpy(dtype=np.float64), y_tr)
        return p

    lr_rHO = fit_lr(["r_HO"])
    lr_rHO_th = fit_lr(["r_HO", "theta_OOH"])
    lr_rHO_comp = fit_lr(["r_HO", "dr_comp_H"])
    lr_rHO_th_comp = fit_lr(["r_HO", "theta_OOH", "dr_comp_H"])

    def get_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
        r_ho = df["r_HO"].to_numpy(dtype=np.float64)
        r_oo = df["r_OO"].to_numpy(dtype=np.float64)
        th = df["theta_OOH"].to_numpy(dtype=np.float64)
        r_other = df["r_other_O_for_H"].to_numpy(dtype=np.float64)
        return {
            "IS_true": df["hb_IS_0245"].to_numpy() == 1,
            "Chandler": (r_oo < 0.35) & (th < 30.0),
            "P1_rHO": lr_rHO.predict_proba(df[["r_HO"]].to_numpy())[:, 1] >= 0.5,
            "P2_rHO_th": lr_rHO_th.predict_proba(df[["r_HO", "theta_OOH"]].to_numpy())[:, 1] >= 0.5,
            "P2_rHO_comp": lr_rHO_comp.predict_proba(df[["r_HO", "dr_comp_H"]].to_numpy())[:, 1] >= 0.5,
            "P2_comp_clean": (r_ho < 0.89 * r_other + 0.018) & (r_ho < 0.27),
            "P3_rHO_th_comp": lr_rHO_th_comp.predict_proba(df[["r_HO", "theta_OOH", "dr_comp_H"]].to_numpy())[:, 1] >= 0.5,
        }

    # --- Part 1: Network topology fidelity across states ---
    eval_states = ["liq_250K_1bar", "liq_300K_1bar", "liq_300K_6000bar", "liq_300K_10000bar"]
    summary_rows = []
    detailed = {}

    for st in eval_states:
        df = pd.read_pickle(f"pipeline/datasets/{st}.pkl.gz")
        masks = get_masks(df)
        n_mol = int(df["donor"].max()) + 1
        frames = sorted(df["frame"].unique())

        st_agg = {}
        for mname, full_mask in masks.items():
            nhbs, c3s, c4s, c5s, r5s, r6s, r7s, rpm = [], [], [], [], [], [], [], []
            coord_vecs, ring_vecs = [], []
            for fid in frames:
                f_idx = (df["frame"].to_numpy() == fid)
                res = evaluate_network_for_mask(df.loc[f_idx], full_mask[f_idx], n_mol=n_mol)
                nhbs.append(res["mean_nHB"])
                c3s.append(res["coord_p"][3])
                c4s.append(res["coord_p"][4])
                c5s.append(res["coord_p"][5])
                r5s.append(res["ring_p"][5])
                r6s.append(res["ring_p"][6])
                r7s.append(res["ring_p"][7])
                rpm.append(res["rings_per_mol"])
                coord_vecs.append([res["coord_p"][k] for k in range(0, 8)])
                ring_vecs.append([res["ring_p"][r] for r in range(3, 9)])
            st_agg[mname] = {
                "mean_nHB": float(np.mean(nhbs)),
                "P3_%": 100.0 * float(np.mean(c3s)),
                "P4_%": 100.0 * float(np.mean(c4s)),
                "P5_%": 100.0 * float(np.mean(c5s)),
                "R5_%": 100.0 * float(np.mean(r5s)),
                "R6_%": 100.0 * float(np.mean(r6s)),
                "R7_%": 100.0 * float(np.mean(r7s)),
                "rings_per_mol": float(np.mean(rpm)),
                "coord_vec": np.mean(coord_vecs, axis=0),
                "ring_vec": np.mean(ring_vecs, axis=0),
            }
        detailed[st] = st_agg
        ref = st_agg["IS_true"]
        for mname, d in st_agg.items():
            tv_coord = 0.5 * float(np.sum(np.abs(d["coord_vec"] - ref["coord_vec"])))
            tv_ring = 0.5 * float(np.sum(np.abs(d["ring_vec"] - ref["ring_vec"])))
            summary_rows.append({
                "state": st,
                "method": mname,
                "mean_nHB": round(d["mean_nHB"], 3),
                "d_nHB": round(d["mean_nHB"] - ref["mean_nHB"], 3),
                "P3_%": round(d["P3_%"], 2),
                "P4_%": round(d["P4_%"], 2),
                "P5_%": round(d["P5_%"], 2),
                "TV_coord_%": round(100.0 * tv_coord, 2),
                "R5_%": round(d["R5_%"], 2),
                "R6_%": round(d["R6_%"], 2),
                "R7_%": round(d["R7_%"], 2),
                "TV_ring_%": round(100.0 * tv_ring, 2),
            })

    df_net = pd.DataFrame(summary_rows)
    df_net.to_csv(out_dir / "network_topology_fidelity.csv", index=False)
    for st in eval_states:
        print(f"\n=== Network Topology Fidelity: {st} ===")
        print(df_net[df_net["state"] == st].drop(columns=["state"]).to_string(index=False))

    # --- Plot 1: Network Coordination & Ring Distribution at 300 K (1 bar & 10000 bar) ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=160)
    show_m = [
        ("IS_true",       "IS ground truth",        "#111111"),
        ("Chandler",      "Chandler (rOO<0.35,θ<30)", "#7f7f7f"),
        ("P1_rHO",        "P1: r_HO < 0.245",       "#1f77b4"),
        ("P2_rHO_th",     "P2: (r_HO, θ) linear",   "#2ca02c"),
        ("P2_comp_clean", "P2-MB: r_HO < 0.89 r_2nd + 0.018", "#ff7f0e"),
    ]
    for row_i, st in enumerate(["liq_300K_1bar", "liq_300K_10000bar"]):
        # Left: Coordination distribution P(n)
        ax = axes[row_i, 0]
        ks = [2, 3, 4, 5, 6]
        x = np.arange(len(ks))
        w = 0.82 / len(show_m)
        for idx, (mk, lbl, col) in enumerate(show_m):
            vals = [100.0 * detailed[st][mk]["coord_vec"][k] for k in ks]
            ax.bar(x + (idx - (len(show_m) - 1) / 2) * w, vals, width=w, color=col, alpha=0.9, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Coordination Number $n$")
        ax.set_ylabel("Molecules (%)")
        ax.set_title(f"{st}: Coordination Distribution $P(n)$")
        ax.grid(axis="y", alpha=0.25)
        if row_i == 0:
            ax.legend(fontsize=7.8, loc="upper right")

        # Right: Ring size distribution P(R)
        ax = axes[row_i, 1]
        rs = [4, 5, 6, 7, 8]
        x = np.arange(len(rs))
        for idx, (mk, lbl, col) in enumerate(show_m):
            vals = [100.0 * detailed[st][mk]["ring_vec"][r - 3] for r in rs]
            ax.bar(x + (idx - (len(show_m) - 1) / 2) * w, vals, width=w, color=col, alpha=0.9, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels([str(r) for r in rs])
        ax.set_xlabel("Ring Size $R$ (King shortest-path)")
        ax.set_ylabel("Rings (%)")
        ax.set_title(f"{st}: Ring Size Distribution $P(R)$")
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_network_topology.png", dpi=160)
    plt.close(fig)

    # --- Plot 2: 2D Posterior Probability & Decision Boundary Maps ---
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.0), dpi=160)
    for row_i, st in enumerate(["liq_300K_1bar", "liq_300K_10000bar"]):
        df = pd.read_pickle(f"pipeline/datasets/{st}.pkl.gz")
        r_ho = df["r_HO"].to_numpy()
        th = df["theta_OOH"].to_numpy()
        r_oth = df["r_other_O_for_H"].to_numpy()
        y = df["hb_IS_0245"].to_numpy()

        # Left panel: (r_HO, theta_OOH) posterior map P(IS=1 | r_HO, theta)
        ax = axes[row_i, 0]
        xb = np.linspace(0.15, 0.32, 69)
        yb = np.linspace(0.0, 65.0, 66)
        tot, _, _ = np.histogram2d(r_ho, th, bins=[xb, yb])
        pos, _, _ = np.histogram2d(r_ho[y == 1], th[y == 1], bins=[xb, yb])
        with np.errstate(divide="ignore", invalid="ignore"):
            prob = np.where(tot >= 5, pos / tot, np.nan)
        im = ax.pcolormesh(xb, yb, prob.T, cmap="RdBu", vmin=0.0, vmax=1.0, shading="auto")
        xc = 0.5 * (xb[:-1] + xb[1:])
        yc = 0.5 * (yb[:-1] + yb[1:])
        # Empirical P=0.5 contour
        ax.contour(xc, yc, np.nan_to_num(prob.T, nan=-1.0), levels=[0.5], colors=["black"], linewidths=1.8)
        # Overlay analytical boundaries
        th_line = np.linspace(0, 65, 200)
        ax.axvline(0.2451, color="#1f77b4", ls="--", lw=2.0, label="P1: $r_{HO} = 0.245$ nm")
        ax.plot(0.2899 - 0.00124 * th_line, th_line, color="#009E73", ls="-", lw=2.2, label="2-body linear: $r_{\\mathrm{OH}} = 0.290 - 0.00124\\theta$")
        # Chandler boundary mapped onto (r_HO, theta) via law of cosines (d_OH=0.09572, r_OO=0.35)
        d_oh = 0.09572
        th_ch = np.linspace(0, 30, 100)
        r_ho_ch = np.sqrt(0.35**2 + d_oh**2 - 2 * 0.35 * d_oh * np.cos(np.radians(th_ch)))
        ax.plot(r_ho_ch, th_ch, color="#AA3377", ls=":", lw=2.3, label="Chandler ($r_{\\mathrm{OO}}<0.35, \\theta<30^\\circ$)")
        ax.plot([0.15, r_ho_ch[-1]], [30.0, 30.0], color="#AA3377", ls=":", lw=2.3)
        ax.set_xlim(0.15, 0.32)
        ax.set_ylim(0, 65)
        ax.set_xlabel(r"Instantaneous $r_{\mathrm{HO}}$ (nm)")
        ax.set_ylabel(r"Angle $\theta_{\mathrm{OOH}}$ (deg)")
        ax.set_title(f"{st}: $P(\\mathrm{{HB}}_{{\\mathrm{{IS}}}}=1 \\mid r_{{\\mathrm{{HO}}}}, \\theta)$")
        if row_i == 0:
            ax.legend(fontsize=8, loc="upper right", facecolor="white", framealpha=0.9)
        plt.colorbar(im, ax=ax, label="$P(\\mathrm{HB_{IS}}=1)$")

        # Right panel: (r_HO, r_other_O) posterior map + IS-indeterminacy ridge!
        ax = axes[row_i, 1]
        xb2 = np.linspace(0.15, 0.33, 73)
        yb2 = np.linspace(0.15, 0.36, 85)
        tot2, _, _ = np.histogram2d(r_ho, r_oth, bins=[xb2, yb2])
        pos2, _, _ = np.histogram2d(r_ho[y == 1], r_oth[y == 1], bins=[xb2, yb2])
        with np.errstate(divide="ignore", invalid="ignore"):
            prob2 = np.where(tot2 >= 5, pos2 / tot2, np.nan)
        im2 = ax.pcolormesh(xb2, yb2, prob2.T, cmap="RdBu", vmin=0.0, vmax=1.0, shading="auto")
        xc2 = 0.5 * (xb2[:-1] + xb2[1:])
        yc2 = 0.5 * (yb2[:-1] + yb2[1:])
        ax.contour(xc2, yc2, np.nan_to_num(prob2.T, nan=-1.0), levels=[0.5], colors=["black"], linewidths=1.8)
        # Diagonal r_OH = r_other (bifurcated separatrix)
        ax.plot([0.15, 0.33], [0.15, 0.33], color="#222222", ls="--", lw=1.6, label="$r_{\\mathrm{OH}} = r_{\\mathrm{other}}$ (nearest-O boundary)")
        # Universal linear competition boundary: r_OH = 0.89 * r_other + 0.018
        r_oth_line = np.linspace(0.15, 0.36, 200)
        ax.plot(0.891 * r_oth_line + 0.0177, r_oth_line, color="#ff9900", lw=2.3, label="Linear fit: $r_{\\mathrm{OH}} = 0.891\\,r_{\\mathrm{other}} + 0.0177$")
        # Overlay IS-indeterminate points (steep != sd0)
        sub_sd = df[df["hb_IS_sd0_0245"] >= 0]
        flips = sub_sd[sub_sd["hb_IS_0245"] != sub_sd["hb_IS_sd0_0245"]]
        ax.scatter(flips["r_HO"], flips["r_other_O_for_H"], s=10, color="lime", edgecolor="black", lw=0.3, alpha=0.75, label="IS indeterminate (steep≠sd0)")
        ax.set_xlim(0.15, 0.33)
        ax.set_ylim(0.15, 0.36)
        ax.set_xlabel(r"Instantaneous $r_{\mathrm{HO}}$ (nm)")
        ax.set_ylabel(r"Competing acceptor distance $r_{\mathrm{other\,O}}$ (nm)")
        ax.set_title(f"{st}: $P(\\mathrm{{HB}}_{{\\mathrm{{IS}}}}=1 \\mid r_{{\\mathrm{{HO}}}}, r_{{\\mathrm{{other\\,O}}}})$ & IS Ridge")
        if row_i == 0:
            ax.legend(fontsize=7.8, loc="lower right", facecolor="white", framealpha=0.92)
        plt.colorbar(im2, ax=ax, label="$P(\\mathrm{HB_{IS}}=1)$")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_decision_boundaries.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved network & decision boundary figures to {out_dir}")


if __name__ == "__main__":
    main()
