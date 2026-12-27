"""The two ways to teach a forecast."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

from .metrics import concordance

TREES = dict(max_iter=60, learning_rate=0.07, max_leaf_nodes=6, l2_regularization=5.0)
PENALTIES = 10.0 ** np.arange(-3, 2)


def person_weights(person: np.ndarray) -> np.ndarray:
    """Weights that give every person the same total weight."""
    _, code, count = np.unique(person, return_inverse=True, return_counts=True)
    return 1.0 / count[code]


def _leaf(n: int, most: int = 30) -> int:
    return min(most, max(5, n // 30))


class Trees:
    """Boosted trees on inputs that are first put into 250 quantile bins.

    scikit-learn bins weighted samples many times more slowly than unweighted ones; with at most 250
    distinct values per input it has nothing left to bin.
    """

    def __init__(self, n: int, classify: bool = False, seed: int = 0):
        kind = HistGradientBoostingClassifier if classify else HistGradientBoostingRegressor
        self.model = kind(min_samples_leaf=_leaf(n), random_state=seed, **TREES)

    def _bin(self, X):
        return np.column_stack([np.searchsorted(e, x) for e, x in zip(self.edges.T, X.T)]).astype(float)

    def fit(self, X, y, weight=None) -> Trees:
        self.edges = np.quantile(X, np.linspace(0, 1, 251)[1:-1], axis=0)
        self.model.fit(self._bin(X), y, sample_weight=weight)
        return self

    def predict(self, X):
        return self.model.predict(self._bin(X))

    def probability(self, X):
        return self.model.predict_proba(self._bin(X))[:, 1]


class OneVisitModel:
    """Reads from an image how far a person has come, taught by the labels of a single day.

    One ridge regression and one set of boosted trees per label; the estimates are standardized with
    constants of the training people, turned so that high is worse, and averaged. The result is the
    *position*. Nothing here refers to a later visit.
    """

    def __init__(self, min_people: int = 30, seed: int = 0):
        self.min_people, self.seed = min_people, seed

    def fit(self, X: np.ndarray, labels: dict[str, np.ndarray], sign: dict[str, int] | None = None) -> OneVisitModel:
        sign, self.parts = sign or {}, []
        for name, y in labels.items():
            y = np.asarray(y, float)
            known = ~np.isnan(y)
            if known.sum() < self.min_people or np.ptp(y[known]) == 0:
                continue
            A, b = X[known], y[known]
            ridge = RidgeCV(np.logspace(0, 4, 5)).fit(A, b)
            trees = Trees(len(b), seed=self.seed).fit(A, b)
            estimate = (ridge.predict(A) + trees.predict(A)) / 2
            self.parts.append((sign.get(name, 1), ridge, trees, estimate.mean(), estimate.std()))
        if not self.parts:
            raise ValueError("no label with enough people")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """The position: higher means further along."""
        return np.mean([s * ((r.predict(X) + t.predict(X)) / 2 - m) / d for s, r, t, m, d in self.parts], axis=0)


class RidgeCox:
    """Cox regression with a ridge penalty and cohorts as strata (Breslow ties)."""

    def __init__(self, penalty: float):
        self.penalty = penalty

    def fit(self, X, years, event, stratum, weight) -> RidgeCox:
        self.mean, self.sd = X.mean(0), X.std(0) + 1e-9
        order = np.lexsort((-years, stratum))
        X, years, event = ((X - self.mean) / self.sd)[order], years[order], event[order]
        stratum, weight = stratum[order], weight[order]
        new = np.r_[True, stratum[1:] != stratum[:-1]]
        first = np.maximum.accumulate(np.where(new, np.arange(len(years)), 0))
        last = np.r_[np.flatnonzero((years[1:] != years[:-1]) | new[1:]), len(years) - 1]
        end = last[np.searchsorted(last, np.arange(len(years)))]
        total, k = weight.sum(), weight * event

        def loss(b):
            z = np.clip(X @ b, -30, 30)
            risk = weight * np.exp(z)
            c = np.r_[0, np.cumsum(risk)]
            at_risk = c[end + 1] - c[first]
            cx = np.vstack([np.zeros(X.shape[1]), np.cumsum(X * risk[:, None], 0)])
            mean = (cx[end + 1] - cx[first]) / at_risk[:, None]
            value = -(k * (z - np.log(at_risk))).sum() / total + self.penalty * (b @ b) / 2
            return value, -(k[:, None] * (X - mean)).sum(0) / total + self.penalty * b

        self.b = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.sd) @ self.b


class FollowUpModel:
    """Learns from what happened to the people after their scans.

    Part 1, the risk of the event: ridge Cox regression and boosted trees for the hazard of each year.
    Part 2, the future test scores at their exact times: ridge regression and boosted trees.
    ``predict`` adds the ranks of the two parts, so it orders the people of one call.
    """

    def __init__(self, copies: int = 3, years: int = 10, ahead: float = 5.0, min_events: int = 5, seed: int = 0):
        self.copies, self.years, self.ahead = copies, years, ahead
        self.min_events, self.rng = min_events, np.random.default_rng(seed)

    # ------------------------------------------------------------------ part 1
    def _fit_risk(self, X, person, years, event, stratum):
        w = person_weights(person)
        people, code = np.unique(person, return_inverse=True)
        fold = self.rng.integers(0, 4, len(people))[code]

        def held_out(penalty):
            c = []
            for k in range(4):
                a, b = fold != k, fold == k
                m = RidgeCox(penalty).fit(X[a], years[a], event[a], stratum[a], w[a])
                c.append(concordance(m.predict(X[b]), years[b], event[b], stratum[b]))
            return np.nanmean(c)

        best = PENALTIES[int(np.argmax([held_out(p) for p in PENALTIES]))]
        self.cox = RidgeCox(best).fit(X, years, event, stratum, w)
        n = np.minimum(np.ceil(years).astype(int), self.years)
        row = np.repeat(np.arange(len(n)), n)
        year = np.concatenate([np.arange(k) for k in n])
        now = (event[row] > 0) & (year == n[row] - 1) & (np.ceil(years[row]) <= self.years)
        self.hazards = []
        for _ in range(self.copies):
            m = np.bincount(self.rng.integers(0, len(people), len(people)), minlength=len(people))[code]
            use = m[row] > 0
            if now[use].sum() < 3:
                continue
            trees = Trees(len(n), classify=True)
            self.hazards.append(trees.fit(np.column_stack([X[row], year])[use], now[use], (m * w)[row][use]))

    def _risk(self, X):
        r = rankdata(self.cox.predict(X))
        h = np.zeros(len(X))
        for m in self.hazards:
            p = [m.probability(np.column_stack([X, np.full(len(X), y)])).clip(0, 0.99) for y in (0, 3, 6)]
            h += rankdata(-sum(np.log1p(-q) for q in p))
        return r + rankdata(h) if self.hazards else r

    # ------------------------------------------------------------------ part 2
    @staticmethod
    def _expand(X, years):
        t = ((years - 2) / 2)[:, None]
        return np.hstack([X, t, X * t])

    def _fit_scores(self, X, person, pairs, today, sign):
        self.scores = []
        for name, now in today.items():
            later = pairs[pairs.score == name]
            if later.empty or len(np.unique(person[later.scan])) < 30:
                continue
            known = np.flatnonzero(~np.isnan(now))
            i = np.r_[later.scan.to_numpy(), known]
            t = np.r_[later.years.to_numpy(), np.zeros(len(known))]
            y = np.r_[later.value.to_numpy(), now[known]]
            people, code = np.unique(person[i], return_inverse=True)
            w, fits = person_weights(person[i]), []
            for _ in range(self.copies):
                m = np.bincount(self.rng.integers(0, len(people), len(people)), minlength=len(people))[code]
                use = m > 0
                A = X[i[use]]
                ridge = RidgeCV(np.logspace(0, 4, 5)).fit(self._expand(A, t[use]), y[use], sample_weight=(m * w)[use])
                trees = Trees(len(people)).fit(np.column_stack([A, t[use]]), y[use], (m * w)[use])
                fits.append((ridge, trees))
            self.scores.append((sign.get(name, 1), fits))

    def _future(self, X):
        t, out = np.full(len(X), self.ahead), []
        for s, fits in self.scores:
            v = sum(r.predict(self._expand(X, t)) + g.predict(np.column_stack([X, t])) for r, g in fits)
            out.append(s * (v - v.mean()) / (v.std() + 1e-12))
        return np.mean(out, axis=0)

    def fit(self, X, person, cohort, years, event, pairs, today, sign=None) -> FollowUpModel:
        """X: one row per training scan. years, event: see ``lasting_events``. pairs: later scores, with
        ``scan`` as the row of X. today: scores of the day of the scan, {name: values}."""
        person = np.asarray(person)
        known = ~np.isnan(event)
        stratum = np.unique(np.asarray(cohort), return_inverse=True)[1]
        self.cox, self.hazards = None, []
        first = known & ~_repeated(person)
        if np.nansum(event[first]) >= self.min_events:
            self._fit_risk(X[known], person[known], years[known], event[known], stratum[known])
        self._fit_scores(X, person, pairs, today, sign or {})
        if self.cox is None and not self.scores:
            raise ValueError("too few events and too few later scores")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Order of the people of this call: higher means earlier impairment."""
        parts = ([self._risk(X)] if self.cox is not None else []) + ([self._future(X)] if self.scores else [])
        return sum(rankdata(p) for p in parts)


def _repeated(person: np.ndarray) -> np.ndarray:
    """True for every scan but the first of a person (scans are sorted by time)."""
    out = np.ones(len(person), bool)
    out[np.unique(person, return_index=True)[1]] = False
    return out
