# M2026I — Benchmarking Hydrogen-Bond Definitions in Liquid Water against Inherent Structures

Repository: <https://github.com/vitroid/M2026I>

Supplementary code, force-field topologies, instantaneous/quenched configurations (`.gro`), analysis tables, figures, and manuscript files for:

> **Benchmarking Hydrogen-Bond Definitions in Liquid Water against Inherent Structures**  
> Masakazu Matsumoto, ChemRxiv (2026), <https://doi.org/10.26434/chemrxiv.15014107>

This repository is an **Agent-Native Research Artifact**: `claims.yaml` (machine-readable claims and non-claims), `tests/test_claims.py` (executable verification and manuscript sync), `EXPLORATION.md` (dead ends and review log), `AGENTS.md` (entry point for AI agents), `CITATION.cff`, and an open peer-review Issue template (`.github/ISSUE_TEMPLATE/peer-review.yml`).
Permanent archive (release v1.0): [![SWH](https://archive.softwareheritage.org/badge/swh:1:rel:495fbde19ba04623dd58649f6a808af681ea2da6/)](https://archive.softwareheritage.org/swh:1:rel:495fbde19ba04623dd58649f6a808af681ea2da6;origin=https://github.com/vitroid/M2026I;visit=swh:1:snp:486a9bdc5a924013e0bd2071b714e92e36da180d)  
`swh:1:rel:495fbde19ba04623dd58649f6a808af681ea2da6` (commit `swh:1:rev:93f5e27f1ae44725064e4e3aaef2ca862b77cf4b`)

Verify everything with `python3 -m unittest discover -s tests -v`.
Code and scripts are MIT-licensed; manuscripts, figures, and prose are CC BY 4.0 (see `LICENSE`).

## Repository Structure

```text
M2026I/
├── paper/                          # English & Japanese manuscripts, JCP figures, & PDFs
│   ├── M2026I.tex, M2026I.pdf      # English AIP/JCP two-column reprint (ChemRxiv)
│   ├── M2026I-preprint.tex, .pdf   # English single-column preprint
│   ├── M2026I.docx                 # Word export for coauthor editing
│   ├── manuscript_ja.tex, .pdf     # Japanese working draft
│   ├── references.bib              # BibTeX references
│   ├── make_jcp_figures.py         # Publication figure generator (Figs. 1-5)
│   └── figures/                    # Vector PDF & 300-dpi PNG figures (fig1..fig5)
├── pilot_basis/                    # Part I: IS discretization & quench-path indeterminacy
│   ├── tip4p_ice.itp               # TIP4P/Ice topology (SETTLE rigid)
│   ├── mdp/                        # GROMACS MD and rigid quench MDP files
│   ├── run_pilot.py                # 12-state MD + steep / steep_fine / sd0 quench runner
│   ├── analyze_basis.py            # IS g_OH(r), P(E_pair), (r1, r2), cutoff & path comparisons
│   ├── runs/                       # Instantaneous (snap_*.gro) & quenched IS (quench_*.gro)
│   └── analysis/                   # Summary CSVs/JSON and diagnostic figures
├── pipeline/                       # Part II & III: Feature hierarchy, AIC/BIC, & topology
│   ├── extract_features.py         # Directed-pair (i, h -> j) 2-body & many-body extractor
│   ├── benchmark_levels.py         # Level 1-4 5-fold frame CV, AIC/BIC, bits/HB, transferability
│   ├── analyze_network_and_boundaries.py  # Coordination P(n), King rings P(R), 2D posteriors
│   ├── benchmarks/                 # Within-state & cross-(T, P) CSVs and figures
│   └── network_and_boundaries/     # Topology fidelity CSV and boundary/topology figures
├── pilot_models/                   # Part III: 512-mol cross-water-model transfer (TIP4P/2005, SPC/E)
│   ├── tip4p_2005.itp
│   ├── spce.itp
│   ├── run_models.py               # MD + rigid quench runner for TIP4P/2005 and SPC/E
│   ├── eval_cross_model.py         # Zero-shot transfer vs in-domain CV evaluation
│   ├── runs/                       # Instantaneous & quenched IS snapshots
│   └── analysis/                   # Cross-model transfer CSVs and figure
└── server_prod/                    # Part III: Wide (T, P) & 4-model 37-state 1000-mol test set
    ├── tip4p_ice.itp, tip4p_2005.itp, spce.itp, tip3p.itp
    ├── init_tip4p_1000.gro, init_spce_1000.gro, init_tip3p_1000.gro
    ├── run_server_sweep.py         # 37-state (220-500 K, -1000-20000 bar, 4 models) runner
    ├── analyze_server_sweep.py     # Global 37-state evaluation & plotting
    ├── runs/                       # Instantaneous & quenched IS (steep + sd0) snapshots
    └── analysis/                   # full_37state_summary.csv & fig_global_37states.png
```

## Software Requirements

- **GROMACS** (2021.4 or 2025.1; needed only to re-run MD/quench trajectories)
- **GenIce2** (`>= 2.2`; needed only to regenerate initial crystal boxes)
- **Python 3.11+** with `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`
- **LuaLaTeX** (`ltjsarticle`) to compile `paper/manuscript_ja.tex`

## Reproducing All Tables and Figures from Included Snapshots

Because all instantaneous (`snap_*.gro`) and quenched IS (`quench_*.gro`) coordinate files are included, every analysis table and figure in the manuscript can be reproduced directly without re-running GROMACS:

```bash
# Part I: IS discretization, bifurcation, and quench-path comparison
python3 pilot_basis/analyze_basis.py --base-dir pilot_basis/runs --out-dir pilot_basis/analysis

# Part II: Extract directed-pair features and run Level 1-4 & AIC/BIC benchmarks
python3 pipeline/extract_features.py --runs-dir pilot_basis/runs --out-dir pipeline/datasets
python3 pipeline/benchmark_levels.py --data-dir pipeline/datasets --out-dir pipeline/benchmarks
python3 pipeline/analyze_network_and_boundaries.py

# Part III: Cross-water-model transferability (TIP4P/2005 & SPC/E, 512 mol)
python3 pilot_models/eval_cross_model.py

# Part III: Wide (T, P) and 4-model 37-state test set (1000 mol)
python3 server_prod/analyze_server_sweep.py
python3 server_prod/analyze_topological_variants.py        # LC / NO / NO27 / HI / HI27 / Smith
python3 pilot_basis/analyze_topological_variants_512.py    # crystals and network fidelity (512 mol)

# Compile Japanese LaTeX draft
cd paper && lualatex manuscript_ja.tex && lualatex manuscript_ja.tex
```

## Key Result

Across 37 liquid state points (T = 220-500 K, P = -1000 to 20000 bar, four rigid water models: TIP4P/Ice, TIP4P/2005, SPC/E, TIP3P), the parameter-free topological definition of Henchman and Irudayam (each proton donates to its nearest intermolecular oxygen, provided that the O-H distance is the shortest O-H distance between the two molecules) has the lowest mean error per true hydrogen bond against inherent-structure labels (18.06% versus 21.38% for Luzar-Chandler; mean absolute bias 0.79% versus 9.20%; better than Luzar-Chandler at 37/37 states) and reproduces the coordination and ring-size distributions of the inherent structure more closely.
A nearest-oxygen rule with a 0.27 nm cap (18.26%) performs almost as well.
In ice VII at 40000 bar, however, Luzar-Chandler has the smaller error (2.84% versus 6.52%).
Details and non-claims are in `claims.yaml`.
