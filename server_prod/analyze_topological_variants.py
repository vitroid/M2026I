#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Compare existing topological HB definitions against IS labels on the 37-state sweep.

Definitions
  LC            : r_OO < 0.35 nm and theta < 30 deg (Luzar-Chandler)
  nearest_O     : proton donates to its nearest O (no cap)
  nearest_O_cap : nearest O and r_OH < 0.27 nm (this work)
  HI2010        : nearest O, and r_OH is the shortest O-H distance between the two molecules
                  (Henchman & Irudayam 2010)
  HI2010_cap    : HI2010 and r_OH < 0.27 nm
  Smith2005     : nearest O and theta_HOO <= 30 deg (Smith et al. 2005)
  Smith2005_cap : Smith2005 and r_OH < 0.27 nm
Labels: IS (steepest-descent quench) r_OH < 0.245 nm.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from analyze_server_sweep import (MODEL_NSITES, read_gro, compute_geom,
                                  eval_err_bias_f1, parse_state_name)

CAP = 0.270


def analyze(state_dir: Path, oo_cutoff: float = 0.50) -> dict | None:
    model, temp, press = parse_state_name(state_dir.name)
    ns = MODEL_NSITES[model]
    snaps = sorted(state_dir.glob("snap_*.gro"))
    cols = {k: [] for k in ("r_oo", "r_ho", "th", "best", "pairmin", "y")}
    for snap in snaps:
        tag = snap.stem.split("_")[1]
        isp = state_dir / f"quench_steep_{tag}.gro"
        if not isp.exists():
            continue
        c_s, b_s = read_gro(snap, ns)
        c_is, b_is = read_gro(isp, ns)
        d_oo, r_oo, oh, r_ho = compute_geom(c_s, b_s)
        _, _, _, r_ho_is = compute_geom(c_is, b_is)
        nearest = np.argmin(r_ho, axis=2)  # (N, 2)
        pi, pj = np.where(r_oo < oo_cutoff)
        rij = r_oo[pi, pj]
        dv = d_oo[pi, pj]
        for h in (0, 1):
            ohv = oh[pi, h, :]
            cos_a = np.sum(ohv * dv, axis=-1) / (np.linalg.norm(ohv, axis=-1) * rij)
            th = np.degrees(np.arccos(np.clip(cos_a, -1, 1)))
            pm = np.minimum.reduce([
                r_ho[pi, 0, pj], r_ho[pi, 1, pj], r_ho[pj, 0, pi], r_ho[pj, 1, pi]])
            cols["r_oo"].append(rij)
            cols["r_ho"].append(r_ho[pi, h, pj])
            cols["th"].append(th)
            cols["best"].append(nearest[pi, h] == pj)
            cols["pairmin"].append(pm)
            cols["y"].append((r_ho_is[pi, h, pj] < 0.245).astype(np.int8))
    a = {k: np.concatenate(v) for k, v in cols.items()}
    near = a["best"]
    hi = near & (a["r_ho"] <= a["pairmin"] + 1e-12)
    cap = a["r_ho"] < CAP
    defs = {
        "LC": (a["r_oo"] < 0.35) & (a["th"] < 30.0),
        "nearest_O": near,
        "nearest_O_cap": near & cap,
        "HI2010": hi,
        "HI2010_cap": hi & cap,
        "Smith2005": near & (a["th"] <= 30.0),
        "Smith2005_cap": near & (a["th"] <= 30.0) & cap,
    }
    row = {"state": state_dir.name, "model": model, "T_K": temp, "P_bar": press}
    for name, pred in defs.items():
        err, bias, f1 = eval_err_bias_f1(a["y"], pred.astype(np.int8))
        row[f"err_{name}"] = round(err, 2)
        row[f"bias_{name}"] = round(bias, 2)
    return row


def main() -> None:
    runs = Path("server_prod/runs")
    rows = []
    for d in sorted(runs.iterdir()):
        if d.is_dir() and not d.name.startswith("_"):
            r = analyze(d)
            if r:
                rows.append(r)
                print(r["state"], r["err_LC"], r["err_nearest_O_cap"], r["err_HI2010"],
                      r["err_HI2010_cap"], r["err_Smith2005_cap"], flush=True)
    df = pd.DataFrame(rows)
    out = Path("server_prod/analysis")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "topological_variants_37state.csv", index=False)
    print("\nmean err / mean |bias| / wins vs LC")
    for c in [c for c in df.columns if c.startswith("err_")]:
        n = c[4:]
        wins = int((df[c] < df["err_LC"]).sum())
        print(f"{n:16s} {df[c].mean():6.2f} {df['bias_' + n].abs().mean():6.2f} {wins}/{len(df)}")


if __name__ == "__main__":
    main()
