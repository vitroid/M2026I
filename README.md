# M2026I — Inherent-Structure Hydrogen Bond Definition in Water

Repository: <https://github.com/vitroid/M2026I>

Supplementary code, force-field topologies, instantaneous/quenched configurations (`.gro`), analysis tables, figures, and manuscript files for:

> **固有構造に基づく水の水素結合定義：高圧における不確定性と最接近酸素基準**  
> *(Inherent-Structure-Based Hydrogen-Bond Definition in Water: High-Pressure Indeterminacy and the Nearest-Oxygen Criterion)*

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

# Compile Japanese LaTeX draft
cd paper && lualatex manuscript_ja.tex && lualatex manuscript_ja.tex
```

## Key Result

Across all 37 condensed-phase liquid state points ($T = 220\text{–}500\text{ K}$, $P = -1000\text{–}20{,}000\text{ bar}$, four water models: TIP4P/Ice, TIP4P/2005, SPC/E, TIP3P), the single-parameter **nearest-oxygen criterion**—assigning each proton to its single nearest intermolecular oxygen subject to $r_{\mathrm{OH}} < 0.27\text{ nm}$—outperforms the Luzar–Chandler definition in every state point (37/37; mean error per HB $18.26\%$ vs. $21.38\%$; mean absolute bias $1.71\%$ vs. $9.20\%$) while substantially improving coordination and ring-size distribution fidelity.
