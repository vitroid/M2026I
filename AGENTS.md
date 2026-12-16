# AGENTS.md — AI-Agent Entry Point for M2026I

This repository is structured as an **Agent-Native Research Artifact** for:

> **Masakazu Matsumoto**, *Benchmarking Hydrogen-Bond Definitions in Liquid Water against Inherent Structures* (2026).  
> Preprint: <https://doi.org/10.26434/chemrxiv.15014107>

## 1. Source-of-Truth Hierarchy

Treat files in the following authority order when inspecting, auditing, or extending this work:

1. **Executable logic & automated assertions**: `server_prod/analyze_topological_variants.py`, `pilot_basis/analyze_topological_variants_512.py`, `server_prod/analyze_server_sweep.py`, `pilot_basis/analyze_basis.py`, `pipeline/*.py`, `tests/test_claims.py`, and the committed coordinate files (`snap_*.gro`, `quench_*.gro`). No external library repository is pinned; GROMACS 2021.4 / 2025.1 and Python 3.11 with numpy, pandas, scikit-learn are the only dependencies.
2. **Machine-readable scientific specification**: `claims.yaml` (assumptions, model provenance, quantitative claims C1-C7, explicit non-claims).
3. **Exploration & review record**: `EXPLORATION.md` (dead ends, numerical thresholds, peer-review findings, revision history).
4. **Human-readable manuscript renderings**: `paper/M2026I.tex` (English, AIP/JCP), `paper/M2026I-preprint.tex`, `paper/manuscript_ja.tex` (Japanese), and their PDFs.

If any discrepancy is detected between a manuscript and the code/`claims.yaml`, **treat it as a bug** and open a `peer-review` Issue or PR.

## 2. Environment & Verification Commands

```bash
# Python 3.11+ ; pyyaml is optional (the tests fall back to text checks)
# 1. Verify all scientific claims, result tables, and manuscript sync (< 30 s, standard library only)
python3 -m unittest discover -s tests -v

# 2. Reproduce the result tables used by the claims from the committed .gro files
python3 server_prod/analyze_topological_variants.py          # 37-state table (~30 s)
python3 pilot_basis/analyze_topological_variants_512.py      # 512-molecule set, crystals, network TV (~1 min)
python3 server_prod/analyze_server_sweep.py                  # NO / NO27 / fitted baselines on the 37 states
python3 pilot_basis/analyze_basis.py --base-dir pilot_basis/runs --out-dir pilot_basis/analysis

# 3. Rebuild the manuscripts
cd paper && make all
```

## 3. Core Assumptions & Explicit Non-Claims

Read `claims.yaml` (`assumptions` and `non_claims`) before extrapolating or citing:

- **Core assumptions**: the inherent structure (IS) from a constant-volume rigid-body steepest-descent quench is the ground truth; a directed candidate (i, h → j) is bonded when the IS intermolecular r_OH < 0.245 nm; condensed phases only; rigid classical water models.
- **Parameter / data provenance**: the water models are from the literature; no parameter of LC, NO, HI, or SM was tuned; the 0.27 nm cap (NO27, HI27) was chosen on the first valley of g_OH at 300 K, 1 bar and compared with 0.26 and 0.28 nm on the same 37 states. Initial-velocity seeds were not recorded (see `EXPLORATION.md`), so reruns of MD reproduce the results statistically, not bit by bit.
- **Explicit non-claims (do NOT over-extrapolate)**: the HI definition is not new (Henchman & Irudayam 2010); the ranking does not hold for ice VII and is not claimed outside condensed phases or rigid models; quench-path disagreement is not a lower bound for definition error; no dynamic quantities were evaluated; the 37-state means come from 3 frames per state.

## 4. Open Extension Hooks (For Forking Agents & Researchers)

1. Add a definition to the `defs` dictionary in `server_prod/analyze_topological_variants.py` (e.g., a density-adaptive one-parameter rule, the Hammerich-Buch acceptor-count rule, or an energetic criterion) and rerun to rank it against LC, NO, HI, and SM on the same 37 states.
2. Investigate the ice VII failure of the topological definitions (6.5% vs 2.8% for LC): analyze the false positives (668) and false negatives (679) in `pilot_basis/runs/ice7_300K_40000bar`.
3. Replace the rigid models by flexible, polarizable, or ab initio trajectories and re-measure the ranking and the 0.27 nm cap; add constant-pressure quenches and more frames per state.
4. **Open peer review**: Submit structured verification reports, counterexamples, or critiques using `.github/ISSUE_TEMPLATE/peer-review.yml`.
