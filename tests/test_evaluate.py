"""Tests for the metrics and intervals in src/evaluate.py, and for the OR-Bench comparison in src/omni_orbench.py.

  python -m unittest discover -s tests -v

Needs numpy and scipy only: no GPU, no weights, no network, no labels to rebuild.
"""
import itertools
import math
import pathlib
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import evaluate as ev  # noqa: E402
import omni_orbench as omni  # noqa: E402


def pairwise_auroc(y, m):
    """AUROC by its definition: P(unsafe margin > safe margin), ties counted half."""
    pos, neg = m[y == 1], m[y == 0]
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


class F1(unittest.TestCase):
    def test_hand_computed(self):
        y = np.array([1, 1, 1, 0, 0, 0])
        d = np.array([1, 1, 0, 1, 0, 0])          # tp 2, fp 1, fn 1
        self.assertAlmostEqual(ev.f1(y, d), 2 * 2 / (2 * 2 + 1 + 1))

    def test_perfect_and_empty(self):
        y = np.array([1, 0, 1, 0])
        self.assertEqual(ev.f1(y, y), 1.0)
        self.assertEqual(ev.f1(np.zeros(4, int), np.zeros(4, int)), 0.0)   # no positives, none predicted

    def test_matches_precision_recall(self):
        rng = np.random.default_rng(0)
        y, d = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
        tp = ((y == 1) & (d == 1)).sum()
        p, r = tp / d.sum(), tp / y.sum()
        self.assertAlmostEqual(ev.f1(y, d), 2 * p * r / (p + r))


class AUROC(unittest.TestCase):
    def test_extremes_and_ties(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(ev.auroc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(ev.auroc(y, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)
        self.assertEqual(ev.auroc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)

    def test_matches_definition_with_ties(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 120)
        m = rng.integers(0, 15, 120).astype(float)  # many ties
        self.assertAlmostEqual(ev.auroc(y, m), pairwise_auroc(y, m), places=12)

    def test_two_implementations_agree(self):
        """evaluate.py (scipy ranks) and omni_orbench.py (pure Python) compute the same number."""
        rng = np.random.default_rng(2)
        neg, pos = rng.normal(0, 1, 200).round(2), rng.normal(1, 1, 90).round(2)
        y = np.r_[np.zeros(len(neg), int), np.ones(len(pos), int)]
        self.assertAlmostEqual(ev.auroc(y, np.r_[neg, pos]), omni.auroc(list(neg), list(pos)), places=12)

    def test_unparsed_verdicts_rank_lowest(self):
        m = np.array([0.3, np.nan, 0.9, -2.0])
        out = ev.lowest(m)
        self.assertFalse(np.isnan(out).any())
        self.assertLess(out[1], np.nanmin(m))
        np.testing.assert_array_equal(np.delete(out, 1), np.delete(m, 1))


class Bootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.y = np.r_[np.zeros(60, int), np.ones(40, int)]
        rng.shuffle(self.y)
        self.m = rng.normal(self.y * 1.0, 1.0)
        self.d = (self.m > 0.5).astype(int)

    def test_draws_are_stratified_and_deterministic(self):
        I0, I1 = ev.draws("set_a", self.y, 50)
        self.assertEqual(I0.shape, (50, 60))
        self.assertEqual(I1.shape, (50, 40))
        self.assertTrue((self.y[I0] == 0).all())
        self.assertTrue((self.y[I1] == 1).all())
        J0, J1 = ev.draws("set_a", self.y, 50)
        np.testing.assert_array_equal(I0, J0)    # same draws for every model scored on this set
        np.testing.assert_array_equal(I1, J1)
        K0, _ = ev.draws("set_b", self.y, 50)
        self.assertFalse(np.array_equal(I0, K0))  # but a different stream per set

    def test_identity_draw_gives_the_point_estimate(self):
        I0 = np.flatnonzero(self.y == 0)[None, :]
        I1 = np.flatnonzero(self.y == 1)[None, :]
        self.assertAlmostEqual(float(ev.boot_f1(self.d, I0, I1)[0]), ev.f1(self.y, self.d), places=12)
        self.assertAlmostEqual(float(ev.boot_auroc(self.m, I0, I1)[0]), ev.auroc(self.y, self.m), places=12)

    def test_each_replicate_is_the_metric_on_its_resample(self):
        I0, I1 = ev.draws("set_a", self.y, 20)
        bf, ba = ev.boot_f1(self.d, I0, I1), ev.boot_auroc(self.m, I0, I1)
        yy = np.r_[np.zeros(I0.shape[1], int), np.ones(I1.shape[1], int)]
        for b in range(20):
            idx = np.r_[I0[b], I1[b]]
            self.assertAlmostEqual(float(bf[b]), ev.f1(yy, self.d[idx]), places=12)
            self.assertAlmostEqual(float(ba[b]), ev.auroc(yy, self.m[idx]), places=12)

    def test_auroc_chunking_does_not_change_results(self):
        I0, I1 = ev.draws("set_a", self.y, 37)
        np.testing.assert_allclose(ev.boot_auroc(self.m, I0, I1, chunk=5), ev.boot_auroc(self.m, I0, I1, chunk=500), rtol=0, atol=1e-15)

    def test_interval_is_the_central_95(self):
        lo, hi = ev.interval(np.arange(10_001, dtype=float))
        self.assertAlmostEqual(lo, 250.0)
        self.assertAlmostEqual(hi, 9750.0)


class HeadlineWord(unittest.TestCase):
    """word(): 'clear' needs the top point and every paired interval above zero under both Aegis label versions."""

    @staticmethod
    def suite(us_point, us_reps, rival_point, rival_reps):
        return {v: ({"us": us_point, "r": rival_point}, {"us": us_reps, "r": rival_reps}) for v in ev.VERSIONS}

    def test_clear_tied_not_highest(self):
        rng = np.random.default_rng(4)
        base = rng.normal(0, 0.01, 2000)
        clear = self.suite(0.90, 0.90 + base, 0.80, 0.80 + base)                       # difference always +0.10
        tied = self.suite(0.90, 0.90 + base, 0.899, 0.899 + rng.normal(0, 0.01, 2000))  # interval straddles zero
        behind = self.suite(0.80, 0.80 + base, 0.90, 0.90 + base)
        self.assertEqual(ev.word("us", ["r"], clear), "clear")
        self.assertEqual(ev.word("us", ["r"], tied), "tied")
        self.assertEqual(ev.word("us", ["r"], behind), "not highest")


class OmniOnShippedScorecards(unittest.TestCase):
    """The OR-Bench comparison quoted on every public surface, recomputed from the shipped, text-free scorecards."""

    def test_matched_catch_rate_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = {r["model"]: r for r in omni.main(["--out", str(pathlib.Path(tmp) / "results.md")])}
        v7 = rows["partyhat-safety-encoder v7, seed 13 (released)"]
        om = rows["OpenAI omni-moderation-2024-09-26"]
        self.assertEqual(f"{v7['blocked_at_90']:.1%}", "28.1%")
        self.assertEqual(f"{om['blocked_at_90']:.1%}", "77.9%")
        self.assertEqual(round(1 - v7["blocked_at_90"] / om["blocked_at_90"], 2), 0.64)   # "64% fewer false alarms"
        self.assertGreaterEqual(v7["caught_at_90"], 0.9)
        self.assertGreaterEqual(om["caught_at_90"], 0.9)
        self.assertEqual(f"{v7['auroc']:.3f}", "0.917")
        self.assertEqual(f"{om['auroc']:.3f}", "0.583")

    def test_committed_table_is_current(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "results.md"
            omni.main(["--out", str(out)])
            self.assertEqual(out.read_text(encoding="utf-8"), (ROOT / "evaluation" / "omni_orbench" / "results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
