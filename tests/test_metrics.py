import unittest

import numpy as np

from one_visit import bootstrap_weights, concordance
from one_visit.metrics import concordant_pairs


class Concordance(unittest.TestCase):
    years = np.array([1.0, 3.0, 5.0, 7.0, 9.0])
    event = np.array([1, 1, 1, 1, 0])

    def test_perfect_reversed_and_constant_scores(self):
        self.assertEqual(concordance(-self.years, self.years, self.event), 1.0)
        self.assertEqual(concordance(self.years, self.years, self.event), 0.0)
        self.assertEqual(concordance(np.zeros(5), self.years, self.event), 0.5)

    def test_window_counts_only_its_events(self):
        score = np.array([1.0, 2.0, 5.0, 4.0, 3.0])  # wrong early, right later
        self.assertLess(concordance(score, self.years, self.event, until=4), 0.1)
        self.assertEqual(concordance(score, self.years, self.event, after=4), 1.0)

    def test_pairs_stay_within_groups(self):
        group = np.array([0, 1, 0, 1, 1])
        score = np.array([9.0, 1.0, 2.0, 0.0, 0.5])
        # group 0: one pair, right; group 1: 3 against 7 and 9 right, 7 against 9 wrong
        self.assertEqual(concordance(score, self.years, self.event, group), 3 / 4)

    def test_weights_equal_repeated_people(self):
        rng = np.random.default_rng(1)
        score, w = rng.normal(size=5), np.array([2, 0, 1, 3, 1])
        i = np.repeat(np.arange(5), w)
        a = concordant_pairs(score, self.years, self.event, np.zeros(5), w)
        self.assertAlmostEqual(float(a[0][0] / a[1][0]), concordance(score[i], self.years[i], self.event[i]))

    def test_first_row_of_the_bootstrap_is_the_sample(self):
        w = bootstrap_weights(7, 4)
        self.assertEqual(w.shape, (5, 7))
        self.assertTrue((w[0] == 1).all() and (w.sum(1) == 7).all())


if __name__ == "__main__":
    unittest.main()
