"""Automated verification suite for M2026I scientific claims and manuscript sync.

Run from the repository root (standard library only; pyyaml is optional):
    python3 -m unittest discover -s tests -v
"""

import csv
import pathlib
import re
import unittest

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPER = REPO_ROOT / "paper"
MANUSCRIPT_FILES = [
    PAPER / "M2026I.tex",          # English (also the body of M2026I-preprint.tex)
    PAPER / "manuscript_ja.tex",   # Japanese
]

T37 = REPO_ROOT / "server_prod" / "analysis" / "topological_variants_37state.csv"
T512 = REPO_ROOT / "pilot_basis" / "analysis" / "topological_variants_512.csv"
QUENCH = REPO_ROOT / "pilot_basis" / "analysis" / "quench_comparison.csv"
BENCH = REPO_ROOT / "pipeline" / "benchmarks" / "within_state_benchmark.csv"
NET = REPO_ROOT / "pipeline" / "network_and_boundaries" / "network_topology_fidelity.csv"


def read_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


class TestPaperClaims(unittest.TestCase):
    """Verify machine-readable specifications, code-vs-LaTeX sync, and quantitative claims."""

    @classmethod
    def setUpClass(cls):
        cls.t37 = read_csv(T37)
        cls.t512 = {r["state"]: r for r in read_csv(T512)}

    def f37(self, col):
        return [float(r[col]) for r in self.t37]

    # ------------------------------------------------------------------ metadata & sync
    def test_00_metadata(self):
        """UTF-8 metadata files exist and parse."""
        for fname in ("claims.yaml", "CITATION.cff"):
            fpath = REPO_ROOT / fname
            self.assertTrue(fpath.exists(), f"Missing required file: {fname}")
            raw = fpath.read_text(encoding="utf-8")
            self.assertTrue(raw.strip(), f"{fname} is empty")
            self.assertNotIn("{{", raw, f"unfilled placeholder in {fname}")
            if yaml is not None:
                self.assertIsInstance(yaml.safe_load(raw), dict)
        claims = (REPO_ROOT / "claims.yaml").read_text(encoding="utf-8")
        for cid in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"):
            self.assertRegex(claims, rf"id: {cid}\b")
            self.assertIn(f"test_{cid}", claims)

    def test_01_manuscript_sync(self):
        """Every headline number appears in the English and the Japanese manuscript."""
        numbers = ["18.06", "21.38", "0.79", "9.20", "18.26", "1.71", "20.82", "9.70",
                   "2.84", "6.52", "6.57", "10.54", "11.24", "8.65", "1.46", "40.64"]
        for tex_path in MANUSCRIPT_FILES:
            tex = tex_path.read_text(encoding="utf-8")
            for n in numbers:
                self.assertIn(n, tex, f"{n} missing in {tex_path.name}")

    def test_02_code_constants_match_manuscript(self):
        """IS label threshold and cap in the analysis code match the manuscript text."""
        for script in (REPO_ROOT / "server_prod" / "analyze_topological_variants.py",
                       REPO_ROOT / "pilot_basis" / "analyze_topological_variants_512.py"):
            src = script.read_text(encoding="utf-8")
            self.assertRegex(src, r"<\s*0\.245")
            self.assertRegex(src, r"CAP\s*=\s*0\.27")
        for tex_path in MANUSCRIPT_FILES:
            tex = tex_path.read_text(encoding="utf-8")
            self.assertIn("0.245", tex)
            self.assertIn("0.27", tex)
        en = MANUSCRIPT_FILES[0].read_text(encoding="utf-8")
        self.assertRegex(en, r"1\.5 \\times 10\^\{-5\}")
        self.assertRegex(en, r"2\.0 \\times 10\^\{-5\}")

    # ------------------------------------------------------------------ quantitative claims
    def test_C1(self):
        self.assertEqual(len(self.t37), 37)
        self.assertAlmostEqual(mean(self.f37("err_HI2010")), 18.06, delta=0.01)
        self.assertAlmostEqual(mean(self.f37("err_LC")), 21.38, delta=0.01)
        self.assertAlmostEqual(mean(abs(x) for x in self.f37("bias_HI2010")), 0.79, delta=0.01)
        self.assertAlmostEqual(mean(abs(x) for x in self.f37("bias_LC")), 9.20, delta=0.01)
        wins = sum(h < l for h, l in zip(self.f37("err_HI2010"), self.f37("err_LC")))
        self.assertEqual(wins, 37)
        gains = [l - h for h, l in zip(self.f37("err_HI2010"), self.f37("err_LC"))]
        self.assertAlmostEqual(min(gains), 0.78, delta=0.01)
        self.assertAlmostEqual(max(gains), 7.41, delta=0.01)

    def test_C2(self):
        no27 = self.f37("err_nearest_O_cap")
        hi = self.f37("err_HI2010")
        self.assertAlmostEqual(mean(no27), 18.26, delta=0.01)
        self.assertAlmostEqual(mean(abs(x) for x in self.f37("bias_nearest_O_cap")), 1.71, delta=0.01)
        self.assertEqual(sum(n < l for n, l in zip(no27, self.f37("err_LC"))), 37)
        self.assertEqual(sum(h < n for h, n in zip(hi, no27)), 29)
        self.assertAlmostEqual(max(abs(h - n) for h, n in zip(hi, no27)), 1.29, delta=0.01)
        self.assertAlmostEqual(mean(self.f37("err_HI2010_cap")), 18.01, delta=0.01)
        self.assertAlmostEqual(mean(abs(x) for x in self.f37("bias_HI2010_cap")), 2.10, delta=0.01)

    def test_C3(self):
        self.assertAlmostEqual(mean(self.f37("err_Smith2005")), 20.82, delta=0.01)
        self.assertAlmostEqual(mean(abs(x) for x in self.f37("bias_Smith2005")), 9.70, delta=0.01)

    def test_C4(self):
        rows = {(r["state"], r["comparison"]): float(r["hb_label_agreement_0245"])
                for r in read_csv(QUENCH)}
        self.assertAlmostEqual(rows[("liq_300K_1bar", "steep_vs_sd0")], 0.9772, delta=5e-4)
        self.assertAlmostEqual(rows[("liq_300K_6000bar", "steep_vs_sd0")], 0.9322, delta=5e-4)
        self.assertAlmostEqual(rows[("liq_300K_10000bar", "steep_vs_sd0")], 0.9186, delta=5e-4)
        self.assertGreaterEqual(rows[("ice6_300K_10000bar", "steep_vs_sd0")], 0.9998)
        self.assertGreaterEqual(rows[("ice7_300K_40000bar", "steep_vs_sd0")], 0.9998)

    def test_C5(self):
        err = {(r["state"], r["model"]): float(r["err_per_HB_%"]) for r in read_csv(BENCH)}
        comp = err[("liq_300K_1bar", "P2_rHO_comp_lin")]
        gbdt = err[("liq_300K_1bar", "L3_HGB_2body_full")]
        two_body_lin = err[("liq_300K_1bar", "P2_rHO_th_lin")]
        self.assertAlmostEqual(comp, 10.54, delta=0.01)
        self.assertAlmostEqual(gbdt, 11.24, delta=0.01)
        self.assertAlmostEqual(two_body_lin, 11.48, delta=0.01)
        self.assertLess(comp, gbdt)
        self.assertLess(comp, two_body_lin)

    def test_C6(self):
        net = {(r["state"], r["method"]): float(r["TV_ring_%"]) for r in read_csv(NET)}
        self.assertAlmostEqual(net[("liq_300K_10000bar", "Chandler")], 8.65, delta=0.01)
        hi = float(self.t512["liq_300K_10000bar"]["TVring_HI2010"])
        no27 = float(self.t512["liq_300K_10000bar"]["TVring_nearest_O_cap"])
        self.assertAlmostEqual(hi, 1.46, delta=0.01)
        self.assertAlmostEqual(no27, 1.56, delta=0.01)
        self.assertAlmostEqual(float(self.t512["liq_300K_10000bar"]["TVcoord_LC"]), 22.54, delta=0.01)
        self.assertAlmostEqual(float(self.t512["liq_300K_10000bar"]["TVcoord_HI2010"]), 8.85, delta=0.01)

    def test_C7(self):
        ice7 = self.t512["ice7_300K_40000bar"]
        ice6 = self.t512["ice6_300K_10000bar"]
        self.assertAlmostEqual(float(ice7["err_LC"]), 2.84, delta=0.01)
        self.assertAlmostEqual(float(ice7["err_nearest_O_cap"]), 6.57, delta=0.01)
        self.assertAlmostEqual(float(ice7["err_HI2010"]), 6.52, delta=0.01)
        self.assertLess(float(ice7["err_LC"]), float(ice7["err_HI2010"]))
        self.assertAlmostEqual(float(ice6["err_LC"]), 5.27, delta=0.01)
        self.assertAlmostEqual(float(ice6["err_HI2010"]), 1.77, delta=0.01)
        self.assertAlmostEqual(float(ice6["err_nearest_O_cap"]), 1.77, delta=0.01)


if __name__ == "__main__":
    unittest.main()
