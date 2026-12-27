"""The comparison: the same people teach three models, new people test them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import bootstrap_weights, concordant_pairs
from .models import FollowUpModel, OneVisitModel
from .study import Study, lasting_events

ARMS = {
    "first visit only": "one scan, labels of that day",
    "first scan, later labels": "one scan, labels of all later visits",
    "all scans and visits": "every scan, labels of all later visits",
}
CONTRASTS = {
    "later labels": ("first scan, later labels", "first visit only"),
    "later scans": ("all scans and visits", "first scan, later labels"),
    "both, all follow-up": ("all scans and visits", "first visit only"),
}
BALANCE = "later labels minus later scans"


@dataclass
class Comparison:
    """``table``: C-index of every training, the gains and the difference between the two gains, by window. ``forecasts``: one row per
    test person with the three scores."""

    table: pd.DataFrame
    forecasts: pd.DataFrame

    def __str__(self) -> str:
        t, windows = self.table, list(dict.fromkeys(self.table.window))
        head = f"{len(self.forecasts):,} people tested, {int(self.forecasts.event.sum()):,} events\n\n"
        width = max(map(len, t.name)) + 4
        lines = [" " * width + "".join(f"{w:>28s}" for w in windows)]
        lines.append(" " * width + "".join(f"{int(t[t.window == w].events.iloc[0]):>21,} events" for w in windows))
        for kind, title in (("C-index", "C-index"), ("difference", "Gain from"), ("balance", "Difference between the two gains")):
            lines.append(title)
            for name in dict.fromkeys(t[t.kind == kind].name):
                row = "  " + name.ljust(width - 2)
                for w in windows:
                    r = t[(t.kind == kind) & (t.name == name) & (t.window == w)].iloc[0]
                    s = ".3f" if kind == "C-index" else "+.3f"
                    row += f"{r.value:{s}} ({r.low:{s}} to {r.high:{s}})".rjust(28)
                lines.append(row)
        return head + "\n".join(lines)


def _standardize(X: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return (X - X[reference].mean(0)) / (X[reference].std(0) + 1e-9)


def compare(
    study: Study,
    folds: int = 5,
    split: float = 4.0,
    bootstrap: int = 1000,
    copies: int = 3,
    seed: int = 0,
    leave_out_cohorts: bool = False,
) -> Comparison:
    """Train three models on the same followed people and test them on people they have not seen.

    split              years that separate the early from the later events
    leave_out_cohorts  test every cohort with models that have seen none of its people, in place of folds
    """
    scans, rng = study.scans, np.random.default_rng(seed)
    person, cohort = scans.person.to_numpy(), scans.cohort.to_numpy()
    people, code = np.unique(person, return_inverse=True)
    first = np.zeros(len(scans), bool)
    first[np.unique(code, return_index=True)[1]] = True
    outcome, today, pairs = lasting_events(study), study.labels_of_the_day(), study.later_scores()
    years, event = outcome.years.to_numpy(), outcome.event.to_numpy()
    raw, sign = scans[study.inputs].to_numpy(float), {s: study.sign(s) for s in study.scores}
    part = np.unique(cohort, return_inverse=True)[1] if leave_out_cohorts else rng.permutation(len(people))[code] % folds
    followed = np.isin(person, scans.person.iloc[pairs.scan.unique()]) & np.isin(person, person[first & today.notna().any(axis=1).to_numpy()])
    tested, rows = first & ~np.isnan(event), []
    for k in np.unique(part):
        train, test = (part != k) & followed, np.flatnonzero((part == k) & tested)
        if not len(test) or not train.any():
            continue
        once = train & first
        X = _standardize(raw, once)  # the scales come from the first scans of the training people
        labels = {c: today[c].to_numpy()[once] for c in today}
        out = {"first visit only": OneVisitModel(seed=seed).fit(X[once], labels, sign).predict(X[test])}
        for name, use in (("first scan, later labels", once), ("all scans and visits", train)):
            at = np.flatnonzero(use)
            place = pd.Series(np.arange(len(at)), index=at)
            p = pairs[pairs.scan.isin(at)]
            p = p.assign(scan=place[p.scan].to_numpy())
            model = FollowUpModel(copies=copies, seed=seed)
            model.fit(X[at], person[at], cohort[at], years[at], event[at], p, {s: today[s].to_numpy()[at] for s in study.scores}, sign)
            out[name] = model.predict(X[test])
        rows.append(pd.DataFrame({"person": person[test], "cohort": cohort[test], "part": k, "years": years[test], "event": event[test], **out}))
    if not rows:
        raise ValueError("nobody to test")
    f = pd.concat(rows, ignore_index=True)
    return Comparison(_table(f, split, bootstrap, seed), f)


def _table(f: pd.DataFrame, split: float, bootstrap: int, seed: int) -> pd.DataFrame:
    who = np.unique(f.person, return_inverse=True)[1]
    draws, rows = bootstrap_weights(who.max() + 1, bootstrap, seed), []
    for window, (a, b) in {f"within {split:g} years": (0, split), "later": (split, np.inf)}.items():
        good, n = {m: 0.0 for m in ARMS}, 0.0
        for _, z in f.groupby("part"):
            w = draws[:, who[z.index]]
            for m in ARMS:
                g, c = concordant_pairs(z[m], z.years, z.event, z.cohort, w, a, b)
                good[m] = good[m] + g
            n = n + c
        events = int(((f.event > 0) & (f.years > a) & (f.years <= b)).sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            c = {m: good[m] / n for m in ARMS}
        values = [("C-index", m, c[m]) for m in ARMS] + [("difference", d, c[x] - c[y]) for d, (x, y) in CONTRASTS.items()]
        gain = {name: v for kind, name, v in values if kind == "difference"}
        values.append(("balance", BALANCE, gain["later labels"] - gain["later scans"]))  # paired: the same samples of people
        for kind, name, v in values:
            low, high = np.nanquantile(v[1:], [0.025, 0.975]) if len(v) > 1 else (np.nan, np.nan)
            rows.append(dict(window=window, kind=kind, name=name, value=v[0], low=low, high=high, events=events))
    return pd.DataFrame(rows)
