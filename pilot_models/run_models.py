#!/opt/homebrew/opt/python@3.11/bin/python3.11
"""Run TIP4P/2005 and SPC/E liquid water simulations + quenches for cross-model transferability."""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import time
from pathlib import Path

BASE = Path("/Volumes/Caches/Dropbox/gitbox/HydrogenBond/pilot_models")
RUNS = BASE / "runs"
MDP_DIR = Path("/Volumes/Caches/Dropbox/gitbox/HydrogenBond/pilot_basis/mdp")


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


def write_topol(path: Path, itp_path: Path, n_mol: int, title: str) -> None:
    rel_itp = os.path.relpath(itp_path, path.parent)
    path.write_text(
        f'#include "{rel_itp}"\n\n[ system ]\n{title}\n\n[ molecules ]\nSOL  {n_mol}\n',
        encoding="utf-8",
    )


def write_npt_mdp(path: Path, temp_k: float, press_bar: float, nsteps: int, nstxout: int, gen_vel: bool, seed: int) -> None:
    vel_block = (
        f"gen-vel                  = yes\ngen-temp                 = {temp_k}\ngen-seed                 = {seed}\n"
        if gen_vel
        else "gen-vel                  = no\ncontinuation             = no\n"
    )
    path.write_text(f"""integrator               = md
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
pcoupltype               = isotropic
tau-p                    = 2.0
compressibility          = 4.5e-5
ref-p                    = {press_bar}

{vel_block}pbc                      = xyz
""", encoding="utf-8")


def prepare_melt(model_tag: str, itp_path: Path, genice_w: str, nt: int = 4) -> Path:
    d = RUNS / f"_melt_{model_tag}"
    d.mkdir(parents=True, exist_ok=True)
    melt_gro = d / "melt.gro"
    if melt_gro.exists():
        return melt_gro
    t0 = time.time()
    print(f"[MELT] {model_tag}...", flush=True)
    with open(d / "1c.gro", "w", encoding="utf-8") as f:
        subprocess.run(["genice2", "1c", "-r", "4", "4", "4", "-w", genice_w], stdout=f, stderr=subprocess.DEVNULL, check=True)
    write_topol(d / "topol.top", itp_path, 512, f"{model_tag} melt")
    run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "melt.mdp"), "-c", "1c.gro", "-p", "topol.top", "-o", "melt.tpr", "-maxwarn", "1"], d, log_file=d / "melt.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "melt", "-nt", str(nt)], d, log_file=d / "melt.mdrun.log")
    print(f"[MELT] {model_tag} done in {time.time() - t0:.1f}s", flush=True)
    return melt_gro


def run_state_and_quench(name: str, itp_path: Path, init_gro: Path, temp_k: float, press_bar: float, eq_ps: float, prod_ps: float, n_frames: int = 10, nt: int = 4) -> Path:
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    done_marker = d / ".all_done"
    if done_marker.exists():
        print(f"[SKIP] {name}", flush=True)
        return d

    t0 = time.time()
    print(f"[START] {name} (T={temp_k}K, P={press_bar}bar, nt={nt})", flush=True)
    write_topol(d / "topol.top", itp_path, 512, name)

    eq_steps = int(round(eq_ps / 0.002))
    write_npt_mdp(d / "eq.mdp", temp_k, press_bar, eq_steps, 0, gen_vel=True, seed=abs(hash(name)) % 1000000 + 7)
    run_cmd(["gmx", "grompp", "-f", "eq.mdp", "-c", str(init_gro), "-p", "topol.top", "-o", "eq.tpr", "-maxwarn", "1"], d, log_file=d / "eq.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "eq", "-nt", str(nt)], d, log_file=d / "eq.mdrun.log")

    prod_steps = int(round(prod_ps / 0.002))
    nstxout = prod_steps // n_frames
    write_npt_mdp(d / "prod.mdp", temp_k, press_bar, prod_steps, nstxout, gen_vel=False, seed=1)
    run_cmd(["gmx", "grompp", "-f", "prod.mdp", "-c", "eq.gro", "-t", "eq.cpt", "-p", "topol.top", "-o", "prod.tpr", "-maxwarn", "1"], d, log_file=d / "prod.grompp.log")
    run_cmd(["gmx", "mdrun", "-deffnm", "prod", "-nt", str(nt)], d, log_file=d / "prod.mdrun.log")

    run_cmd(["gmx", "trjconv", "-f", "prod.trr", "-s", "prod.tpr", "-o", "frame_.gro", "-sep", "-pbc", "mol"], d, stdin_text="0\n", log_file=d / "trjconv.log")
    for idx in range(1, n_frames + 1):
        src = d / f"frame_{idx}.gro"
        if src.exists():
            src.replace(d / f"snap_{idx:02d}.gro")
    if (d / "frame_0.gro").exists():
        (d / "frame_0.gro").unlink()

    # Quench all 10 frames with rigid SETTLE steep
    for snap in sorted(d.glob("snap_*.gro")):
        tag = snap.stem.split("_")[1]
        out_steep = d / f"quench_steep_{tag}.gro"
        run_cmd(["gmx", "grompp", "-f", str(MDP_DIR / "quench_steep.mdp"), "-c", snap.name, "-p", "topol.top", "-o", f"qs_{tag}.tpr", "-maxwarn", "1"], d, log_file=d / f"qs_{tag}.grompp.log")
        run_cmd(["gmx", "mdrun", "-deffnm", f"qs_{tag}", "-c", out_steep.name, "-nt", str(nt)], d, log_file=d / f"qs_{tag}.mdrun.log")
        for ext in (".tpr", ".trr", ".edr"):
            p = d / f"qs_{tag}{ext}"
            if p.exists():
                p.unlink()

    done_marker.write_text("ok\n", encoding="utf-8")
    print(f"[DONE]  {name} finished (MD+10 quenches) in {time.time() - t0:.1f}s", flush=True)
    return d


def run_model_suite(model_tag: str, itp_path: Path, genice_w: str) -> None:
    melt = prepare_melt(model_tag, itp_path, genice_w, nt=4)
    d_300_1 = run_state_and_quench(f"{model_tag}_300K_1bar", itp_path, melt, 300.0, 1.0, eq_ps=80.0, prod_ps=100.0, n_frames=10, nt=4)
    run_state_and_quench(f"{model_tag}_300K_10000bar", itp_path, d_300_1 / "eq.gro", 300.0, 10000.0, eq_ps=80.0, prod_ps=100.0, n_frames=10, nt=4)
    run_state_and_quench(f"{model_tag}_250K_1bar", itp_path, d_300_1 / "eq.gro", 250.0, 1.0, eq_ps=100.0, prod_ps=120.0, n_frames=10, nt=4)


def main() -> None:
    t0 = time.time()
    RUNS.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        f1 = ex.submit(run_model_suite, "tip4p2005", BASE / "tip4p_2005.itp", "tip4p")
        f2 = ex.submit(run_model_suite, "spce", BASE / "spce.itp", "spce")
        f1.result()
        f2.result()
    print(f"\n=== ALL TIP4P/2005 & SPC/E RUNS FINISHED in {(time.time() - t0)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
