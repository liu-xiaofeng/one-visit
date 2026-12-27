import unittest

import numpy as np
import pandas as pd

from one_visit import Study, lasting_events


def study(times, impaired, scan_time=0.0):
    scans = pd.DataFrame({"person": [1], "cohort": ["A"], "time": [scan_time], "x": [0.0]})
    visits = pd.DataFrame({"person": 1, "time": times, "impaired": impaired, "memory": 30.0})
    return Study(scans, visits, ["x"], ["memory"], ["memory"])


class LastingEvents(unittest.TestCase):
    def outcome(self, *a, **k):
        return tuple(lasting_events(study(*a, **k)).iloc[0])

    def test_first_impairment_that_stays(self):
        self.assertEqual(self.outcome([0, 1, 2, 3], [0, 0, 1, 1]), (2.0, 1.0))

    def test_impairment_taken_back_at_the_next_visit_does_not_count(self):
        self.assertEqual(self.outcome([0, 1, 2, 3], [0, 1, 0, 0]), (3.0, 0.0))

    def test_impairment_at_the_last_visit_counts(self):
        self.assertEqual(self.outcome([0, 1, 2], [0, 0, 1]), (2.0, 1.0))

    def test_impaired_at_the_scan_or_never_seen_again_is_missing(self):
        self.assertTrue(np.isnan(self.outcome([0, 1], [1, 1])).all())
        self.assertTrue(np.isnan(self.outcome([0], [0])).all())

    def test_label_of_the_day_is_the_closest_visit_within_half_a_year(self):
        s = study([0, 0.4, 2], [0, 1, 1], scan_time=0.3)
        self.assertEqual(s.labels_of_the_day().impaired[0], 1.0)
        self.assertTrue(np.isnan(study([0, 2], [0, 1], scan_time=1.0).labels_of_the_day().impaired[0]))

    def test_missing_columns_are_named(self):
        with self.assertRaisesRegex(ValueError, "cohort"):
            Study(pd.DataFrame({"person": [1], "time": [0.0], "x": [0.0]}), pd.DataFrame(), ["x"], [])


if __name__ == "__main__":
    unittest.main()
