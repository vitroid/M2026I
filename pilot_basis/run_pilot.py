#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Pilot MD + Quench orchestrator for Part 1: Inherent Structure (IS) Basis Discretization Check.

Runs TIP4P/Ice simulations across:
  - Liquid water at 300 K: 1, 1000, 3000, 6000, 10000, 20000 bar (512 mol)
  - Liquid water at 250 K: 1, 3000, 6000 bar (512 mol)
  - Crystal controls: Ice Ih (250 K, 1 bar; 432 mol), Ice VI (300 K, 10000 bar; 640 mol),
    Ice VII (300 K, 20000 bar; 1024 mol)
Extracts 10 independent frames per state point and quenches them with rigid SETTLE `steep`,
plus cross-checks quench convergence (`steep_fine` and zero-velocity overdamped `sd0 + steep`)
on key state points.
"""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/Volumes/Caches/Dropbox/gitbox/HydrogenBond/pilot_basis")
RUNS = BASE / "runs"
MDP_DIR = BASE / "mdp"
ITP_PATH = BASE / "tip4p_ice.itp"


def run_cmd(cmd: list[str], cwd: Path, stdin_text: str | None = None, log_file: Path | None = None) -> None:
    env = os.environ.copy()
    env["GMX_MAXBACKUP"] = "-1"
    res = subprocess.run(
        cmd,
        cwd=str(cwd),
        input=stdin_text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    if log_file is not None:
        log_file.write_text(res.stdout, encoding="utf-8")
    if res.returncode != 0:
        print(f"[ERROR] Command failed in {cwd}: {' '.join(cmd)}", flush=True)
        print(res.stdout[-2000:], flush=True)
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def write_topol(path: Path, n_mol: int, title: str) -> None:
    rel_itp = os.path.relpath(ITP_PATH, path.parent)
    path.write_text(
        f'#include "{rel_itp}"\n\n[ system ]\n{title}\n\n[ molecules ]\nSOL  {n_mol}\n',
        encoding="utf-8",
    )


def write_npt_mdp(
    path: Path,
    temp_k: float,
    press_bar: float,
    nsteps: int,
    nstxout: int,
    pcoupltype: str = "isotropic",
    gen_vel: bool = False,
    seed: int = 20261209,
) -> None:
    if pcoupltype == "isotropic":
        comp = "4.5e-5" if press_bar < 15000 else "2.0e-5"
        refp = f"{press_bar}"
    elif pcoupltype == "semiisotropic":
        comp = "1.5e-5 1.5e-5"
        refp = f"{press_bar} {press_bar}"
    elif pcoupltype == "anisotropic":
        comp = "1.5e-5 1.5e-5 1.5e-5 0.0 0.0 0.0"
        refp = f"{press_bar} {press_bar} {press_bar} 0.0 0.0 0.0"
    else:
        raise ValueError(pcoupltype)

    vel_block = (
        f"gen-vel                  = yes\ngen-temp                 = {temp_k}\ngen-seed                 = {seed}\n"
        if gen_vel
        else "gen-vel                  = no\ncontinuation             = no\n"
    )
    text = f"""integrator               = md
dt                       = 0.002
nsteps                   = {nsteps}
nstxout                  = {nstxout}
nstvout                  = 0
nstfout                  = 0
nstxout-compressed       = 0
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
ref-t                    = {temp_k}

pcoupl                   = C-rescale
pcoupltype               = {pcoupltype}
tau-p                    = 2.0
compressibility          = {comp}
ref-p                    = {refp}

{vel_block}pbc                      = xyz
"""
    path.write_text(text, encoding="utf-8")


def write_shared_mdps() -> None:
    MDP_DIR.mkdir(parents=True, exist_ok=True)
    # Standard rigid steepest descent (small initial step avoids SETTLE warnings)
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

    # Ultra-fine rigid steepest descent (4x smaller step, tighter tolerance)
    (MDP_DIR / "quench_fine.mdp").write_text("""integrator               = steep
emtol                    = 0.1
emstep                   = 0.0005
nsteps                   = 80000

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

    # Zero-velocity overdamped SD quench (exact SETTLE rigidity, distinct descent path)
    (MDP_DIR / "quench_sd0.mdp").write_text("""integrator               = sd
dt                       = 0.0005
nsteps                   = 4000
nstxout                  = 0
nstvout                  = 0
nstxout-compressed       = 0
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


def prepare_melted_liquid(nt: int = 8) -> Path:
    d = RUNS / "_init_melt"
    d.mkdir(parents=True, exist_ok=True)
    melt_gro = d / "melt.gro"
    if melt_gro.exists():
        return melt_gro
    print("[INIT] Generating cubic 512-mol Ice Ic and melting at 500 K (50 ps)...", flush=True)
    t0 = time.time()
    ice_gro = d / "1c.gro"
    with open(ice_gro, "w", encoding="utf-8") as f:
        subprocess.run(["genice2", "1c", "-r", "4", "4", "4", "-w", "tip4p"], stdout=f, stderr=subprocess.DEVNULL, check=True)
    write_topol(d / "topol.top", 512, "TIP4P/Ice 512 liquid")
    run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "melt.mdp"), "-c", "1c.gro", "-p", "topol.top", "-o", "melt.tpr", "-maxwarn", "1"], d, log_file=d / "melt.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "melt", "-nt", str(nt)], d, log_file=d / "melt.mdrun.log")
    print(f"[INIT] Melt done in {time.time() - t0:.1f}s", flush=True)
    return melt_gro


def run_state(
    name: str,
    init_gro: Path,
    n_mol: int,
    temp_k: float,
    press_bar: float,
    eq_ps: float,
    prod_ps: float,
    n_frames: int = 10,
    pcoupltype: str = "isotropic",
    pre_em: bool = False,
    nt: int = 4,
) -> Path:
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    done_marker = d / ".md_done"
    if done_marker.exists():
        print(f"[SKIP] {name} MD already done", flush=True)
        return d

    t0 = time.time()
    print(f"[START] {name}: T={temp_k} K, P={press_bar} bar, N={n_mol}, eq={eq_ps} ps, prod={prod_ps} ps (nt={nt})", flush=True)
    write_topol(d / "topol.top", n_mol, f"TIP4P/Ice {name}")

    start_coord = str(init_gro)
    if pre_em:
        run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "quench_steep.mdp"), "-c", start_coord, "-p", "topol.top", "-o", "init_em.tpr", "-maxwarn", "1"], d, log_file=d / "init_em.grompp.log")
        run_cmd(["gmx", "mdrun", "-deffnm", "init_em", "-nt", str(nt)], d, log_file=d / "init_em.mdrun.log")
        start_coord = "init_em.gro"

    # Equilibration
    eq_steps = int(round(eq_ps / 0.002))
    write_npt_mdp(d / "eq.mdp", temp_k, press_bar, eq_steps, nstxout=0, pcoupltype=pcoupltype, gen_vel=True, seed=abs(hash(name)) % 1000000 + 1)
    run_cmd(["gmx", "grompp", "-f", "eq.mdp", "-c", start_coord, "-p", "topol.top", "-o", "eq.tpr", "-maxwarn", "1"], d, log_file=d / "eq.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "eq", "-nt", str(nt)], d, log_file=d / "eq.mdrun.log")

    # Production
    prod_steps = int(round(prod_ps / 0.002))
    nstxout = prod_steps // n_frames
    write_npt_mdp(d / "prod.mdp", temp_k, press_bar, prod_steps, nstxout=nstxout, pcoupltype=pcoupltype, gen_vel=False)
    run_cmd(["gmx", "grompp", "-f", "prod.mdp", "-c", "eq.gro", "-t", "eq.cpt", "-p", "topol.top", "-o", "prod.tpr", "-maxwarn", "1"], d, log_file=d / "prod.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "prod", "-nt", str(nt)], d, log_file=d / "prod.mdrun.log")

    # Extract frames 1..n_frames (skip t=0 which is frame0.gro)
    run_cmd(
        ["gmx", "trjconv", "-f", "prod.trr", "-s", "prod.tpr", "-o", "frame_.gro", "-sep", "-pbc", "mol"],
        d,
        stdin_text="0\n",
        log_file=d / "trjconv.log",
    )
    # Rename frame_1.gro .. frame_{n_frames}.gro -> snap_01.gro .. snap_10.gro
    for idx in range(1, n_frames + 1):
        src = d / f"frame_{idx}.gro"
        dst = d / f"snap_{idx:02d}.gro"
        if src.exists():
            src.replace(dst)
    # Remove frame_0.gro (redundant with eq.gro)
    f0 = d / "frame_0.gro"
    if f0.exists():
        f0.unlink()

    done_marker.write_text("ok\n", encoding="utf-8")
    print(f"[DONE]  {name} MD finished in {time.time() - t0:.1f}s", flush=True)
    return d


def quench_state(name: str, nt: int = 4, check_convergence: bool = False) -> None:
    d = RUNS / name
    snaps = sorted(d.glob("snap_*.gro"))
    if not snaps:
        raise RuntimeError(f"No snap_*.gro found in {d}")

    t0 = time.time()
    for snap in snaps:
        tag = snap.stem.split("_")[1]
        out_steep = d / f"quench_steep_{tag}.gro"
        if not out_steep.exists():
            run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "quench_steep.mdp"), "-c", snap.name, "-p", "topol.top", "-o", f"qs_{tag}.tpr", "-maxwarn", "1"], d, log_file=d / f"qs_{tag}.grompp.log")
            run_cmd(["gmx", "mdrun", "-deffnm", f"qs_{tag}", "-c", out_steep.name, "-nt", str(nt)], d, log_file=d / f"qs_{tag}.mdrun.log")
            # Clean heavy intermediates (keep log & final gro)
            for ext in (".tpr", ".trr", ".edr"):
                p = d / f"qs_{tag}{ext}"
                if p.exists():
                    p.unlink()

    if check_convergence:
        # Cross-check first 5 frames with (a) steep_fine (emstep=0.0005, emtol=0.1) and (b) sd0 + steep_fine
        for snap in snaps[:5]:
            tag = snap.stem.split("_")[1]
            out_fine = d / f"quench_fine_{tag}.gro"
            if not out_fine.exists():
                run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "quench_fine.mdp"), "-c", snap.name, "-p", "topol.top", "-o", f"qf_{tag}.tpr", "-maxwarn", "1"], d, log_file=d / f"qf_{tag}.grompp.log")
                run_cmd(["gmx", "mdrun", "-deffnm", f"qf_{tag}", "-c", out_fine.name, "-nt", str(nt)], d, log_file=d / f"qf_{tag}.mdrun.log")
                for ext in (".tpr", ".trr", ".edr"):
                    p = d / f"qf_{tag}{ext}"
                    if p.exists():
                        p.unlink()

            out_sd0 = d / f"quench_sd0_{tag}.gro"
            if not out_sd0.exists():
                run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "quench_sd0.mdp"), "-c", snap.name, "-p", "topol.top", "-o", f"qsd_{tag}.tpr", "-maxwarn", "1"], d, log_file=d / f"qsd_{tag}.grompp.log")
                run_cmd(["gmx", "mdrun", "-deffnm", f"qsd_{tag}", "-c", f"qsd_{tag}.gro", "-nt", str(nt)], d, log_file=d / f"qsd_{tag}.mdrun.log")
                run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "quench_fine.mdp"), "-c", f"qsd_{tag}.gro", "-p", "topol.top", "-o", f"qsds_{tag}.tpr", "-maxwarn", "1"], d, log_file=d / f"qsds_{tag}.grompp.log")
                run_cmd(["gmx", "mdrun", "-deffnm", f"qsds_{tag}", "-c", out_sd0.name, "-nt", str(nt)], d, log_file=d / f"qsds_{tag}.mdrun.log")
                for prefix in (f"qsd_{tag}", f"qsds_{tag}"):
                    for ext in (".tpr", ".trr", ".edr", ".cpt", ".gro"):
                        p = d / f"{prefix}{ext}"
                        if p.exists() and p != out_sd0:
                            p.unlink()

    print(f"[QUENCH] {name} done in {time.time() - t0:.1f}s (conv_check={check_convergence})", flush=True)


def prepare_crystal_gro(name: str, ice_type: str, reps: tuple[int, int, int]) -> Path:
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    gro = d / f"init_{ice_type}.gro"
    if not gro.exists():
        with open(gro, "w", encoding="utf-8") as f:
            subprocess.run(
                ["genice2", ice_type, "-r", str(reps[0]), str(reps[1]), str(reps[2]), "-w", "tip4p"],
                stdout=f,
                stderr=subprocess.DEVNULL,
                check=True,
            )
    return gro


def main() -> None:
    t_start = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    write_shared_mdps()

    # Step 1: Melt cubic 512-mol liquid
    melt_gro = prepare_melted_liquid(nt=8)

    # Step 2: Run 300 K pressure ladder sequentially (chaining density) in one worker,
    # while crystal controls run concurrently in a second worker!
    def run_liq_300_ladder() -> None:
        prev = melt_gro
        for p in (1, 1000, 3000, 6000, 10000, 20000):
            name = f"liq_300K_{p}bar"
            d = run_state(name, prev, 512, 300.0, float(p), eq_ps=80.0, prod_ps=100.0, n_frames=10, pcoupltype="isotropic", nt=4)
            prev = d / "eq.gro"

    def run_crystals() -> None:
        g1h = prepare_crystal_gro("ice1h_250K_1bar", "1h", (3, 3, 3))
        run_state("ice1h_250K_1bar", g1h, 432, 250.0, 1.0, eq_ps=40.0, prod_ps=60.0, n_frames=10, pcoupltype="semiisotropic", pre_em=True, nt=4)

        g6 = prepare_crystal_gro("ice6_300K_10000bar", "6", (4, 4, 4))
        run_state("ice6_300K_10000bar", g6, 640, 300.0, 10000.0, eq_ps=40.0, prod_ps=60.0, n_frames=10, pcoupltype="semiisotropic", pre_em=True, nt=4)

        g7 = prepare_crystal_gro("ice7_300K_20000bar", "7", (4, 4, 4))
        run_state("ice7_300K_20000bar", g7, 1024, 300.0, 20000.0, eq_ps=40.0, prod_ps=60.0, n_frames=10, pcoupltype="isotropic", pre_em=True, nt=4)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f_liq = ex.submit(run_liq_300_ladder)
        f_cry = ex.submit(run_crystals)
        f_liq.result()
        f_cry.result()

    # Step 3: Run 250 K liquids (starting from equilibrated 300 K structures at matching pressures)
    # in parallel (2 at a time)
    liq250_specs = [
        ("liq_250K_1bar", RUNS / "liq_300K_1bar/eq.gro", 1.0),
        ("liq_250K_3000bar", RUNS / "liq_300K_3000bar/eq.gro", 3000.0),
        ("liq_250K_6000bar", RUNS / "liq_300K_6000bar/eq.gro", 6000.0),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(run_state, name, init_g, 512, 250.0, p, 120.0, 150.0, 10, "isotropic", False, 4)
            for name, init_g, p in liq250_specs
        ]
        for fut in futs:
            fut.result()

    # Step 4: Quench all 12 state points (2 workers x 4 threads), with convergence cross-checks on 5 key states
    all_states = [
        ("liq_300K_1bar", True),
        ("liq_300K_1000bar", False),
        ("liq_300K_3000bar", False),
        ("liq_300K_6000bar", True),
        ("liq_300K_10000bar", True),
        ("liq_300K_20000bar", True),
        ("liq_250K_1bar", False),
        ("liq_250K_3000bar", False),
        ("liq_250K_6000bar", False),
        ("ice1h_250K_1bar", False),
        ("ice6_300K_10000bar", True),
        ("ice7_300K_20000bar", False),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(quench_state, name, 4, conv) for name, conv in all_states]
        for fut in futs:
            fut.result()

    print(f"\n=== ALL PILOT SIMULATIONS & QUENCHES FINISHED in {(time.time() - t_start)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
