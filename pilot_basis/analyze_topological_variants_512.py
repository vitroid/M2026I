#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Crystals and network fidelity for LC, nearest-O (cap 0.27) and H&I 2010 definitions (512-molecule set)."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server_prod"))
sys.path.insert(0, str(ROOT / "pipeline"))
from analyze_server_sweep import read_gro, compute_geom, eval_err_bias_f1  # noqa: E402
from analyze_network_and_boundaries import king_ring_counts  # noqa: E402

NS = 4
CAP = 0.27


def frame_defs(snap: Path, isp: Path):
    c_s, b_s = read_gro(snap, NS)
    c_is, b_is = read_gro(isp, NS)
    d_oo, r_oo, oh, r_ho = compute_geom(c_s, b_s)
    _, _, _, r_ho_is = compute_geom(c_is, b_is)
    nearest = np.argmin(r_ho, axis=2)
    pi, pj = np.where(r_oo < 0.5)
    rij = r_oo[pi, pj]
    dv = d_oo[pi, pj]
    out = {k: [] for k in ("don", "acc", "y", "LC", "nearest_O_cap", "HI2010")}
    for h in (0, 1):
        ohv = oh[pi, h, :]
        cos_a = np.sum(ohv * dv, axis=-1) / (np.linalg.norm(ohv, axis=-1) * rij)
        th = np.degrees(np.arccos(np.clip(cos_a, -1, 1)))
        pm = np.minimum.reduce([r_ho[pi, 0, pj], r_ho[pi, 1, pj],
                                r_ho[pj, 0, pi], r_ho[pj, 1, pi]])
        rh = r_ho[pi, h, pj]
        near = nearest[pi, h] == pj
        out["don"].append(pi)
        out["acc"].append(pj)
        out["y"].append(r_ho_is[pi, h, pj] < 0.245)
        out["LC"].append((rij < 0.35) & (th < 30.0))
        out["nearest_O_cap"].append(near & (rh < CAP))
        out["HI2010"].append(near & (rh <= pm + 1e-12))
    return {k: np.concatenate(v) for k, v in out.items()}, len(c_s)


def network(don, acc, mask, n_mol):
    d, a = don[mask], acc[mask]
    u, v = np.minimum(d, a), np.maximum(d, a)
    pairs = np.unique(np.stack([u, v], 1), axis=0) if len(u) else np.zeros((0, 2), int)
    deg = np.zeros(n_mol, int)
    np.add.at(deg, pairs[:, 0], 1)
    np.add.at(deg, pairs[:, 1], 1)
    coord = np.array([np.mean(deg == k) for k in range(8)])
    rings = king_ring_counts(n_mol, [(int(x), int(y)) for x, y in pairs], max_ring=8)
    tot = sum(rings.values())
    rp = np.array([rings[r] / tot if tot else 0.0 for r in range(3, 9)])
    return coord, rp


def main() -> None:
    runs = ROOT / "pilot_basis" / "runs"
    rows = []
    for d in sorted(runs.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        agg = {m: [] for m in ("LC", "nearest_O_cap", "HI2010")}
        ys = []
        nets = {m: [] for m in ("IS", "LC", "nearest_O_cap", "HI2010")}
        for snap in sorted(d.glob("snap_*.gro")):
            tag = snap.stem.split("_")[1]
            isp = d / f"quench_steep_{tag}.gro"
            if not isp.exists():
                continue
            f, n_mol = frame_defs(snap, isp)
            ys.append(f["y"])
            for m in agg:
                agg[m].append(f[m])
            nets["IS"].append(network(f["don"], f["acc"], f["y"], n_mol))
            for m in agg:
                nets[m].append(network(f["don"], f["acc"], f[m], n_mol))
        if not ys:
            continue
        y = np.concatenate(ys)
        row = {"state": d.name}
        ref_c = np.mean([c for c, _ in nets["IS"]], axis=0)
        ref_r = np.mean([r for _, r in nets["IS"]], axis=0)
        for m in agg:
            err, bias, _ = eval_err_bias_f1(y, np.concatenate(agg[m]).astype(np.int8))
            row[f"err_{m}"] = round(err, 2)
            row[f"bias_{m}"] = round(bias, 2)
            c = np.mean([c for c, _ in nets[m]], axis=0)
            r = np.mean([r for _, r in nets[m]], axis=0)
            row[f"TVcoord_{m}"] = round(50.0 * np.abs(c - ref_c).sum(), 2)
            row[f"TVring_{m}"] = round(50.0 * np.abs(r - ref_r).sum(), 2)
        rows.append(row)
        print(row, flush=True)
    out = ROOT / "pilot_basis" / "analysis"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "topological_variants_512.csv", index=False)


if __name__ == "__main__":
    main()
