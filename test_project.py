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
