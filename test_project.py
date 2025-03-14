import unittest

import numpy as np
import pandas as pd
import train as t


class BracketTests(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual(t.seed_number(pd.Series(["X01", "Z16b"])).tolist(), [1, 16])

    def test_order(self):
        games = pd.DataFrame(dict(Season=[2023], WTeamID=[3], LTeamID=[1], league=["W"]))
        self.assertEqual(t.pairs(games).y.iloc[0], 0)

    def test_reverse(self):
        with self.assertRaises(ValueError):
            t.parse(pd.Series(["2025_1234_1101"]))

    def test_season(self):
        pairs = t.parse(pd.Series(["2025_1101_1102"]))
        idx = pd.MultiIndex.from_tuples([(2024, 1101), (2025, 1101)])
        teams = pd.DataFrame({"seed": [1, 3]}, index=idx)
        self.assertEqual(t.differences(pairs, teams).seed[0], -14)

    def test_symmetry(self):
        x = pd.DataFrame({"margin": [-1, 2, 4]})
        y = [0, 1, 1]
        np.testing.assert_allclose(t.predict(x, y, x) + t.predict(x, y, -x), 1)
