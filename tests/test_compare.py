import unittest

import numpy as np
import pandas as pd

from one_visit import FollowUpModel, OneVisitModel, bootstrap_weights, compare, concordance, synthetic
from one_visit.compare import ARMS, _table


class Comparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = synthetic.cohort(500, seed=3)
        cls.result = compare(cls.study, bootstrap=50)

    def test_every_person_is_tested_once_and_by_all_trainings(self):
        f = self.result.forecasts
        self.assertFalse(f.person.duplicated().any())
        self.assertFalse(f[["first visit only", "first scan, later labels", "all scans and visits"]].isna().any().any())

    def test_forecasts_are_better_than_chance(self):
        t = self.result.table
        self.assertTrue((t[(t.kind == "C-index")].value > 0.55).all())

    def test_later_visits_never_reach_the_one_visit_model(self):
        changed = synthetic.cohort(500, seed=3)
        later = changed.visits.time > 0.5
        changed.visits.loc[later, "memory"] = 0.0
        a = self.study.labels_of_the_day().loc[self.study.scans.time <= 0.01]
        b = changed.labels_of_the_day().loc[changed.scans.time <= 0.01]
        np.testing.assert_array_equal(a.memory, b.memory)

    def test_gains_add_up(self):
        for _, t in self.result.table.groupby("window"):
            v = t.set_index("name").value
            self.assertAlmostEqual(v["both, all follow-up"], v["later labels"] + v["later scans"])
            self.assertAlmostEqual(v["later labels minus later scans"], v["later labels"] - v["later scans"])

    def test_intervals_of_the_gains_are_paired(self):
        n, rng = 36, np.random.default_rng(46)
        a, b, c = rng.integers(0, 6, (3, n))
        years, event, cohort = np.arange(1, n + 1) / 4, (np.arange(n) % 3 != 0).astype(int), np.arange(n) % 2
        f = pd.DataFrame({"person": np.arange(n), "part": 0, "cohort": cohort, "years": years, "event": event, **dict(zip(ARMS, (a, b, c)))})
        t = _table(f, 4, 80, 12).set_index(["window", "name"])
        for window, after, until in (("within 4 years", 0, 4), ("later", 4, np.inf)):
            draws = []
            for w in bootstrap_weights(n, 80, 12):
                i = np.repeat(np.arange(n), w.astype(int))
                first, labels, scans = (concordance(s[i], years[i], event[i], cohort[i], after, until) for s in (a, b, c))
                draws.append([scans - first, (labels - first) - (scans - labels)])
            for v, name in zip(np.transpose(draws), ("both, all follow-up", "later labels minus later scans")):
                np.testing.assert_allclose(t.loc[(window, name), ["value", "low", "high"]].to_numpy(float), [v[0], *np.quantile(v[1:], [0.025, 0.975])])

    def test_report_names_all_contrasts(self):
        text = str(self.result)
        for words in ("later labels", "later scans", "all follow-up", "later labels minus later scans", "within 4 years"):
            self.assertIn(words, text)

    def test_models_refuse_empty_labels(self):
        with self.assertRaises(ValueError):
            OneVisitModel().fit(np.zeros((40, 2)), {"impaired": np.zeros(40)})


class Models(unittest.TestCase):
    def test_position_follows_the_stage(self):
        rng = np.random.default_rng(0)
        stage = rng.uniform(-2, 2, 400)
        X = np.column_stack([stage + rng.normal(0, 0.3, 400), rng.normal(size=400)])
        m = OneVisitModel().fit(X, {"score": -stage, "impaired": (stage > 1).astype(float)}, {"score": -1})
        self.assertGreater(np.corrcoef(m.predict(X), stage)[0, 1], 0.9)

    def test_follow_up_model_is_reproducible(self):
        a = compare(synthetic.cohort(300, seed=5), folds=2, bootstrap=0).forecasts
        b = compare(synthetic.cohort(300, seed=5), folds=2, bootstrap=0).forecasts
        np.testing.assert_array_equal(a["all scans and visits"], b["all scans and visits"])
        self.assertTrue(callable(FollowUpModel().fit))


if __name__ == "__main__":
    unittest.main()
