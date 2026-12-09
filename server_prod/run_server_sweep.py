#!/usr/bin/env python3
"""Wide (T, P) & 4-water-model production sweep (1000 molecules/box, 3 frames + quench + sd0)
designed for the 128-core compute server `pm` (/r7/matto/HydrogenBond_prod).
Uses only Python stdlib + GROMACS `gmx` (2021.4 compatible).
"""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
RUNS = BASE / "runs"
MDP_DIR = BASE / "mdp"

MODELS = {
    "tip4pice":  ("tip4p_ice.itp",  "init_tip4p_1000.gro"),
    "tip4p2005": ("tip4p_2005.itp", "init_tip4p_1000.gro"),
    "spce":      ("spce.itp",       "init_spce_1000.gro"),
    "tip3p":     ("tip3p.itp",      "init_tip3p_1000.gro"),
}

# (model, temp_K, press_bar, eq_ps)
STATE_SPECS = [
    # --- TIP4P/Ice full (T, P) phase map (26 points) ---
    ("tip4pice", 280.0, -1000.0, 120.0),  # stretched / negative-P low density
    ("tip4pice", 220.0,     1.0, 200.0),
    ("tip4pice", 240.0,     1.0, 180.0),
    ("tip4pice", 260.0,     1.0, 150.0),
    ("tip4pice", 280.0,     1.0, 120.0),
    ("tip4pice", 300.0,     1.0, 120.0),
    ("tip4pice", 320.0,     1.0, 120.0),
    ("tip4pice", 340.0,     1.0, 120.0),
    ("tip4pice", 360.0,     1.0, 120.0),
    ("tip4pice", 400.0,   500.0, 120.0),  # hot low-density liquid
    ("tip4pice", 450.0,   500.0, 120.0),
    ("tip4pice", 500.0,   500.0, 120.0),  # near-supercritical / very hot fluid
    # 250 K high-P isotherm
    ("tip4pice", 250.0,  1000.0, 160.0),
    ("tip4pice", 250.0,  3000.0, 160.0),
    ("tip4pice", 250.0,  6000.0, 160.0),
    ("tip4pice", 250.0, 10000.0, 160.0),
    # 300 K high-P isotherm
    ("tip4pice", 300.0,  1000.0, 120.0),
    ("tip4pice", 300.0,  3000.0, 120.0),
    ("tip4pice", 300.0,  6000.0, 120.0),
    ("tip4pice", 300.0, 10000.0, 120.0),
    ("tip4pice", 300.0, 15000.0, 120.0),
    ("tip4pice", 300.0, 20000.0, 120.0),
    # 350 K high-P isotherm
    ("tip4pice", 350.0,  1000.0, 120.0),
    ("tip4pice", 350.0,  5000.0, 120.0),
    ("tip4pice", 350.0, 10000.0, 120.0),
    ("tip4pice", 350.0, 20000.0, 120.0),
    # --- TIP4P/2005 (4 points) ---
    ("tip4p2005", 250.0,     1.0, 150.0),
    ("tip4p2005", 300.0,     1.0, 120.0),
    ("tip4p2005", 400.0,   500.0, 120.0),
    ("tip4p2005", 300.0, 10000.0, 120.0),
    # --- SPC/E (4 points) ---
    ("spce",      250.0,     1.0, 150.0),
    ("spce",      300.0,     1.0, 120.0),
    ("spce",      400.0,   500.0, 120.0),
    ("spce",      300.0, 10000.0, 120.0),
    # --- TIP3P (3 points) ---
    ("tip3p",     300.0,     1.0, 120.0),
    ("tip3p",     400.0,   500.0, 120.0),
    ("tip3p",     300.0, 10000.0, 120.0),
]


def run_cmd(cmd: list[str], cwd: Path, stdin_text: str | None = None, log_file: Path | None = None) -> None:
    env = os.environ.copy()
    env["GMX_MAXBACKUP"] = "-1"
    res = subprocess.run(
        cmd, cwd=str(cwd), input=stdin_text, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
    )
    if log_file is not None:
        log_file.write_text(res.stdout, encoding="utf-8")
    if res.returncode != 0:
        print(f"[ERROR] {cwd.name}: {' '.join(cmd)}\n{res.stdout[-1500:]}", flush=True)
        raise RuntimeError(f"Failed: {' '.join(cmd)}")


def write_shared_mdps() -> None:
    MDP_DIR.mkdir(parents=True, exist_ok=True)
    (MDP_DIR / "melt.mdp").write_text("""integrator               = md
dt                       = 0.002
nsteps                   = 25000
nstxout                  = 0
nstvout                  = 0
nstlog                   = 5000
nstenergy                = 5000
cutoff-scheme            = Verlet
nstlist                  = 20
coulombtype              = PME
rcoulomb                 = 0.9
fourierspacing           = 0.12
pme-order                = 4
ewald-rtol               = 1e-5
vdwtype                  = Cut-off
rvdw                     = 0.9
DispCorr                 = EnerPres
tcoupl                   = V-rescale
tc-grps                  = System
tau-t                    = 0.5
ref-t                    = 500.0
pcoupl                   = no
gen-vel                  = yes
gen-temp                 = 500.0
gen-seed                 = 20261209
pbc                      = xyz
""", encoding="utf-8")

    (MDP_DIR / "quench_steep.mdp").write_text("""integrator               = steep
emtol                    = 1.0
emstep                   = 0.002
nsteps                   = 50000
cutoff-scheme            = Verlet
nstlist                  = 10
coulombtype              = PME
rcoulomb                 = 0.9
fourierspacing           = 0.12
pme-order                = 4
ewald-rtol               = 1e-5
vdwtype                  = Cut-off
rvdw                     = 0.9
DispCorr                 = EnerPres
pbc                      = xyz
""", encoding="utf-8")

    (MDP_DIR / "quench_sd0.mdp").write_text("""integrator               = sd
dt                       = 0.0005
nsteps                   = 4000
nstxout                  = 0
nstvout                  = 0
nstlog                   = 4000
nstenergy                = 4000
cutoff-scheme            = Verlet
nstlist                  = 10
coulombtype              = PME
rcoulomb                 = 0.9
fourierspacing           = 0.12
pme-order                = 4
ewald-rtol               = 1e-5
vdwtype                  = Cut-off
rvdw                     = 0.9
DispCorr                 = EnerPres
tc-grps                  = System
tau-t                    = 0.02
ref-t                    = 0.0
pcoupl                   = no
gen-vel                  = no
pbc                      = xyz
""", encoding="utf-8")


def write_npt_mdp(path: Path, temp_k: float, press_bar: float, nsteps: int, nstxout: int, gen_vel: bool, seed: int) -> None:
    comp = "4.5e-5" if press_bar < 15000 else "2.0e-5"
    vel_block = (
        f"gen-vel                  = yes\ngen-temp                 = {temp_k}\ngen-seed                 = {seed}\n"
        if gen_vel else "gen-vel                  = no\ncontinuation             = no\n"
    )
    path.write_text(f"""integrator               = md
dt                       = 0.002
nsteps                   = {nsteps}
nstxout                  = {nstxout}
nstvout                  = 0
nstfout                  = 0
nstlog                   = 10000
nstenergy                = 10000
cutoff-scheme            = Verlet
nstlist                  = 20
coulombtype              = PME
rcoulomb                 = 0.9
fourierspacing           = 0.12
pme-order                = 4
ewald-rtol               = 1e-5
vdwtype                  = Cut-off
rvdw                     = 0.9
DispCorr                 = EnerPres
tcoupl                   = V-rescale
tc-grps                  = System
tau-t                    = 0.5
ref-t                    = {temp_k}
pcoupl                   = C-rescale
pcoupltype               = isotropic
tau-p                    = 2.0
compressibility          = {comp}
ref-p                    = {press_bar}
{vel_block}pbc                      = xyz
""", encoding="utf-8")


def write_topol(path: Path, itp_name: str, title: str) -> None:
    rel = os.path.relpath(BASE / itp_name, path.parent)
    path.write_text(f'#include "{rel}"\n\n[ system ]\n{title}\n\n[ molecules ]\nSOL  1000\n', encoding="utf-8")


def prepare_melt(model: str, nt: int = 8) -> Path:
    itp_name, init_gro = MODELS[model]
    d = RUNS / f"_melt_{model}"
    d.mkdir(parents=True, exist_ok=True)
    out = d / "melt.gro"
    if out.exists():
        return out
    t0 = time.time()
    write_topol(d / "topol.top", itp_name, f"{model} melt")
    run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "melt.mdp"), "-c", str(BASE / init_gro), "-p", "topol.top", "-o", "melt.tpr", "-maxwarn", "1"], d, log_file=d / "melt.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "melt", "-nt", str(nt), "-pin", "off"], d, log_file=d / "melt.mdrun.log")
    print(f"[MELT] {model} done in {time.time() - t0:.1f}s", flush=True)
    return out


def state_tag(model: str, temp_k: float, press_bar: float) -> str:
    p_str = f"m{int(abs(press_bar))}bar" if press_bar < 0 else f"{int(press_bar)}bar"
    return f"{model}_{int(temp_k)}K_{p_str}"


def run_one_state(spec: tuple[str, float, float, float], nt: int = 4) -> None:
    model, temp_k, press_bar, eq_ps = spec
    itp_name, _ = MODELS[model]
    name = state_tag(model, temp_k, press_bar)
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    done = d / ".done"
    if done.exists():
        print(f"[SKIP] {name}", flush=True)
        return

    t0 = time.time()
    print(f"[START] {name}", flush=True)
    write_topol(d / "topol.top", itp_name, name)
    melt_gro = RUNS / f"_melt_{model}" / "melt.gro"

    # Equilibration
    eq_steps = int(round(eq_ps / 0.002))
    write_npt_mdp(d / "eq.mdp", temp_k, press_bar, eq_steps, 0, gen_vel=True, seed=abs(hash(name)) % 1000000 + 13)
    run_cmd(["gmx", "grompp", "-f", "eq.mdp", "-c", str(melt_gro), "-p", "topol.top", "-o", "eq.tpr", "-maxwarn", "1"], d, log_file=d / "eq.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "eq", "-nt", str(nt), "-pin", "off"], d, log_file=d / "eq.mdrun.log")

    # Production: 60 ps, 3 independent frames spaced by 20 ps
    n_frames = 3
    prod_steps = 30000
    write_npt_mdp(d / "prod.mdp", temp_k, press_bar, prod_steps, prod_steps // n_frames, gen_vel=False, seed=1)
    run_cmd(["gmx", "grompp", "-f", "prod.mdp", "-c", "eq.gro", "-t", "eq.cpt", "-p", "topol.top", "-o", "prod.tpr", "-maxwarn", "1"], d, log_file=d / "prod.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "prod", "-nt", str(nt), "-pin", "off"], d, log_file=d / "prod.mdrun.log")

    run_cmd(["gmx", "trjconv", "-f", "prod.trr", "-s", "prod.tpr", "-o", "frame_.gro", "-sep", "-pbc", "mol"], d, stdin_text="0\n", log_file=d / "trjconv.log")
    for idx in range(1, n_frames + 1):
        src = d / f"frame_{idx}.gro"
        if src.exists():
            src.replace(d / f"snap_{idx:02d}.gro")
    if (d / "frame_0.gro").exists():
        (d / "frame_0.gro").unlink()

    # Quench all 3 frames with rigid steep
    for idx in range(1, n_frames + 1):
        tag = f"{idx:02d}"
        out_steep = d / f"quench_steep_{tag}.gro"
        run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "quench_steep.mdp"), "-c", f"snap_{tag}.gro", "-p", "topol.top", "-o", f"qs_{tag}.tpr", "-maxwarn", "1"], d, log_file=d / f"qs_{tag}.grompp.log")
        run_cmd(["gmx", "mdrun", "-deffnm", f"qs_{tag}", "-c", out_steep.name, "-nt", str(nt), "-pin", "off"], d, log_file=d / f"qs_{tag}.mdrun.log")
        for ext in (".tpr", ".trr", ".edr"):
            p = d / f"qs_{tag}{ext}"
            if p.exists():
                p.unlink()

    # Also run 1 sd0+steep frame (snap_01) for IS-indeterminacy mapping across the full (T, P) diagram
    run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "quench_sd0.mdp"), "-c", "snap_01.gro", "-p", "topol.top", "-o", "qsd_01.tpr", "-maxwarn", "1"], d, log_file=d / "qsd_01.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "qsd_01", "-c", "qsd_01.gro", "-nt", str(nt), "-pin", "off"], d, log_file=d / "qsd_01.mdrun.log")
    run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "quench_steep.mdp"), "-c", "qsd_01.gro", "-p", "topol.top", "-o", "qsds_01.tpr", "-maxwarn", "1"], d, log_file=d / "qsds_01.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "qsds_01", "-c", "quench_sd0_01.gro", "-nt", str(nt), "-pin", "off"], d, log_file=d / "qsds_01.mdrun.log")
    for prefix in ("qsd_01", "qsds_01"):
        for ext in (".tpr", ".trr", ".edr", ".cpt", ".gro"):
            p = d / f"{prefix}{ext}"
            if p.exists():
                p.unlink()

    # Clean large trajectory binaries to keep disk tidy
    for fn in ("eq.trr", "prod.trr", "eq.tpr", "prod.tpr"):
        p = d / fn
        if p.exists():
            p.unlink()

    done.write_text("ok\n", encoding="utf-8")
    print(f"[DONE]  {name} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    t0 = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    write_shared_mdps()

    # 1. Melt all 4 models in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(prepare_melt, m, 8) for m in MODELS]
        for fut in futs:
            fut.result()

    # 2. Run all 37 state points across 12 workers x 4 threads (= 48 cores out of 128)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(run_one_state, spec, 4) for spec in STATE_SPECS]
        for fut in futs:
            fut.result()

    print(f"\n=== ALL 37 SERVER STATE POINTS COMPLETED in {(time.time() - t0)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
