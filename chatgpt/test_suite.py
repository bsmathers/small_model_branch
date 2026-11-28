"""Small correctness tests for statistics and batch-fork configuration (stdlib only)."""
import math
import os
from pathlib import Path
import random
import unittest

from common import REPO, arm_settings, encode_flags, jackknife_signal, trainer_options


def gram(vs):
    return [[sum(a*b for a, b in zip(x, y)) for y in vs] for x in vs]


class StatisticsTests(unittest.TestCase):
    def test_constant_direction(self):
        s = jackknife_signal(gram([[3, 4]] * 8))
        self.assertEqual(s["signal_squared"], 25)
        self.assertEqual(s["gradient_variance"], 0)
        self.assertEqual(s["signal_se"], 0)
        self.assertAlmostEqual(s["mean_pair_cosine"], 1)

    def test_unresolved_signal_stays_negative(self):
        s = jackknife_signal(gram([[1], [-1], [1], [-1]]))
        self.assertLess(s["signal_squared"], 0)
        self.assertIsNone(s["snr"])

    def test_u_statistic_matches_direct_pairs(self):
        vs = [[1, 0], [2, 1], [-1, 4], [5, 3], [1, 1]]
        s = jackknife_signal(gram(vs))
        direct = sum(sum(x*y for x, y in zip(vs[i], vs[j])) for i in range(5) for j in range(5) if i != j)/20
        self.assertAlmostEqual(s["signal_squared"], direct)

    def test_known_signal_in_monte_carlo(self):
        rng = random.Random(73)
        signals, variances = [], []
        for _ in range(500):
            vs = [[2+rng.gauss(0, 3), rng.gauss(0, 3)] for _ in range(16)]
            r = jackknife_signal(gram(vs))
            signals.append(r["signal_squared"])
            variances.append(r["gradient_variance"])
        self.assertAlmostEqual(sum(signals)/500, 4, delta=0.4)
        self.assertAlmostEqual(sum(variances)/500, 18, delta=0.7)


class RecipeTests(unittest.TestCase):
    def test_effective_lr_and_ema_horizon(self):
        base = dict(accum=3, lr_scale=0.5, ema=0.999, value_all=True)
        for arm, k, expected_lr in [("control", 1, 1), ("batch2", 2, 1), ("batch4", 4, 1),
                                    ("batch4_sqrt", 4, 2), ("lr_half", 1, 0.5)]:
            a = arm_settings(base, arm)
            self.assertEqual(a["accum"], 3*k)
            self.assertAlmostEqual(a["lr_scale"]*math.sqrt(k)/0.5, expected_lr)
            self.assertAlmostEqual(math.log(a["ema"])/k, math.log(base["ema"]))
        self.assertEqual(base["accum"], 3)

    def test_real_trainer_flags(self):
        repo = Path(os.environ.get("METAMON_TEST_REPO", REPO))
        opts = trainer_options(repo)
        cmd = encode_flags(dict(value_all=True, init=None, seed=7, accum=6, eval_opponent=["none"],
                                lr_scale=0.353553, shrink_perturb=1.0, unsupported_field="x"), opts)
        self.assertIn("--value-all", cmd)
        self.assertNotIn("--init", cmd)
        self.assertNotIn("--unsupported-field", cmd)
        self.assertEqual(cmd[cmd.index("--eval-opponent")+1], "none")
        self.assertEqual(cmd[cmd.index("--accum")+1], "6")


if __name__ == "__main__":
    unittest.main()
