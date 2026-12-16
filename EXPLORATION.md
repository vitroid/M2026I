# EXPLORATION.md — Dead Ends, Thresholds, and Review Audit Log

This file records high-value negative knowledge, numerical pitfalls, parameter boundaries, and peer-review audits that are intentionally condensed or omitted from the human-readable manuscript.

## 1. Dead Ends & Abandoned Approaches

- **Flexible-bond conjugate-gradient quench**: GROMACS cannot combine conjugate-gradient minimization with SETTLE. Replacing SETTLE by stiff harmonic bonds (k = 5e5 kJ/mol/nm^2) stretched the intramolecular O-H bond by about 3% (0.09572 → 0.09853 nm) under intermolecular electrostatic forces and changed the rigid-water potential-energy surface. Only SETTLE-constrained rigid quenches (steep, steep_fine, sd0 + steep) are used.
- **"Derive a new nearest-oxygen criterion" framing**: the first manuscript presented the nearest-oxygen rule with a 0.27 nm cap as a discovery. Reading Henchman & Irudayam (J. Phys. Chem. B 114, 16792, 2010) showed that the topological definition is not new. The paper was reframed as an IS benchmark of existing and modified definitions; the full H&I rule (nearest oxygen AND r_OH is the shortest O-H distance of the molecular pair) turned out to be the best, and the 0.27 nm cap is unnecessary under it.
- **Per-state "intrinsic floor" language**: the disagreement between the steepest-descent and the overdamped quench was first described as an intrinsic floor of classification error. This is wrong, because it is the difference between two algorithms and not a lower bound. It is now called quench-path disagreement (claims.yaml NC3).
- **Level-4 p-value style statistics and per-frame significance tests**: dropped to keep the main line narrow; paired per-frame reductions are reported only in Sec. IV.
- **Gas-liquid, supercritical, and vapor validation**: abandoned because the IS is not defined there (minimization clusters or reorients dangling hydrogens).
- **Anisotropic C-rescale coupling for ice Ih**: C-rescale does not support anisotropic coupling; semi-isotropic coupling is used for ice Ih and ice VI.

## 2. Numerical Pitfalls & Performance Notes

- **Random seeds not reproducible**: `pilot_basis/run_pilot.py`, `pilot_models/run_models.py`, and `server_prod/run_server_sweep.py` generate initial velocities with `seed=abs(hash(name)) % 1000000 + offset`. Python randomizes string hashing per process, so the seeds were not recorded and the MD runs cannot be reproduced bit by bit. The committed `snap_*.gro` and `quench_*.gro` files make every analysis reproducible without rerunning MD. The scripts are left unchanged because they document how the data were generated.
- **Crystal compressibility**: Ice Ih and ice VI use 1.5e-5 bar^-1 (semi-isotropic) and ice VII uses 2.0e-5 bar^-1 (isotropic) in the code. An earlier manuscript text said "1.0-1.5e-5"; the text was corrected.
- **AIC normalization**: pooled 10-frame AIC prefers the quadratic two-body model (8399.9 vs 8419.4) while the single-frame normalized AIC prefers the linear one (847.3 vs 850.8). The manuscript treats the information criteria as a guide and bases conclusions on cross-validated errors.
- **Unicode in metadata**: always open `claims.yaml` and `CITATION.cff` with `encoding="utf-8"` (macOS locales such as euc_jp fail).
- **Single-precision GROMACS** and 3 frames per liquid state were accepted as sufficient for a classification benchmark; there is no replica-based uncertainty for the 37-state means.

## 3. Parameter-Space Thresholds & Fragile Regimes

- **IS label threshold** r_OH^IS < 0.245 nm: changing it to 0.235 or 0.255 nm, or using the sd0 quench label for frame 01, leaves NO27 ahead of LC at 37/37 states (mean errors 18.22, 18.26, 18.49, 18.50% vs 21.29, 21.38, 21.66, 21.94%).
- **Cap 0.27 nm**: 0.26 / 0.27 / 0.28 nm give 18.32 / 18.26 / 18.34% for NO27; a cap of 0.245 nm still wins at 37/37 (18.97%). A single r_OH < 0.245 nm rule wins only 28 to 30 of 37 states and loses to LC in high-pressure SPC/E.
- **Ice VII (300 K, 40000 bar)**: LC error 2.84%, NO27 6.57%, HI 6.52% (668 false positives, 679 false negatives for NO27). The cause was not analyzed. At 20000 bar the ice VII control melted, so 40000 bar was used.
- **220 and 240 K states** may not be fully equilibrated within the run lengths.
- **Quench-path disagreement** (steep vs sd0 label agreement): 97.72% (liq 300 K, 1 bar), 93.22% (6 kbar), 91.86% (10 kbar), 93.86% (20 kbar); at least 99.98% in ice VI and VII. Among the flipped protons, 79% (1 bar), 93% (6 kbar), 92% (10 kbar) switch to a different acceptor oxygen.
- **Stratification by disagreement**: states with disagreement below 10% (n = 24): LC 14.22 → NO27 11.80%; at or above 10% (n = 13): 34.62 → 30.20%.

## 4. Adversarial Peer-Review & Revision Audit Log

| Review ID | Reviewer / Model | Finding | Resolution | Verification |
| :--- | :--- | :--- | :--- | :--- |
| R1 | Claude Sonnet 5.5 (`paper-review` style) | Ice VII is not reported; LC wins there (2.84% vs 6.57%). | Added the crystal table and the sentence restricting the conclusion to liquid water and lower-pressure ices. | `tests/test_claims.py::test_C7` |
| R2 | Claude Sonnet 5.5 | The "AIC/BIC reject the quadratic model" claim depends on the single-frame normalization. | Information criteria are now described as a guide; conclusions rest on cross-validated error. | commit 5164956 |
| R3 | Claude Sonnet 5.5 | The "intrinsic floor" is a difference between two algorithms, not a lower bound. | Reworded everywhere; added non-claim NC3. | commit 5164956 |
| R4 | Claude Sonnet 5.5 | The 0.27 nm cap was selected on the same 37 states. | Disclosed in Methods; HI shows that the cap is not needed. | `tests/test_claims.py::test_C2` |
| R5 | Claude Sonnet 5.5 | Label robustness is untested. | Added thresholds 0.235/0.255 nm and sd0 labels; ranking unchanged. | Sec. V.B of the manuscript |
| R6 | Claude Sonnet 5.5 | Partner switching at bifurcated protons was asserted, not measured. | Measured 79-93% of flipped protons switch acceptor. | Sec. III.B |
| R7 | Claude Sonnet 5.5 | Compressibility in Methods (1.0-1.5e-5) disagrees with the code. | Methods corrected to 1.5e-5 (Ice Ih, VI) and 2.0e-5 (Ice VII). | `pilot_basis/run_pilot.py`, `server_prod/run_server_sweep.py` |
| R8 | Claude Sonnet 5.5 | Seeds depend on Python's randomized `hash()`. | Not fixable retroactively; documented here and in the Methods. | Section 2 of this file |
| R9 | Henchman & Irudayam 2010 (literature check) | The nearest-oxygen rule is not new. | Reframed; HI evaluated as the best definition; HI/Smith comparison added. | `server_prod/analyze_topological_variants.py` |
| R10 | Agent-native retrofit audit | Code-vs-LaTeX drift between English and Japanese manuscripts after reframing. | Both manuscripts contain the same result numbers; sync is now tested. | `tests/test_claims.py::test_01_manuscript_sync` |
