"""The two tables of a cohort study, and the outcome that is forecast."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HALF_YEAR = 0.5


@dataclass
class Study:
    """Scans and visits of the same people.

    scans   one row per scan: ``person``, ``cohort``, ``time`` (years, any origin per person) and the inputs
    visits  one row per visit: ``person``, ``time``, ``impaired`` (0 or 1, may be missing) and the test scores
    inputs  names of the input columns of ``scans``
    scores  names of the score columns of ``visits``; ``worse_if_low`` lists those for which low is worse
    """

    scans: pd.DataFrame
    visits: pd.DataFrame
    inputs: list[str]
    scores: list[str]
    worse_if_low: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name, table, columns in (
            ("scans", self.scans, ["person", "cohort", "time", *self.inputs]),
            ("visits", self.visits, ["person", "time", "impaired", *self.scores]),
        ):
            missing = [c for c in columns if c not in table]
            if missing:
                raise ValueError(f"{name} has no column {', '.join(missing)}")
        self.scans = self.scans.sort_values(["person", "time"], kind="stable").reset_index(drop=True)
        self.visits = self.visits.sort_values(["person", "time"], kind="stable").reset_index(drop=True)
        if self.scans[self.inputs].isna().any().any():
            raise ValueError("the inputs of the scans must not have missing values")

    def sign(self, score: str) -> int:
        """+1 if high values of the score are worse, -1 if low values are."""
        return -1 if score in self.worse_if_low else 1

    def labels_of_the_day(self) -> pd.DataFrame:
        """For every scan the diagnosis and scores of the closest visit, at most half a year away."""
        names = ["impaired", *self.scores]
        out = pd.DataFrame(np.nan, index=self.scans.index, columns=names)
        pairs = self.scans[["person", "time"]].reset_index().merge(
            self.visits[["person", "time", *names]], on="person", suffixes=("", "_visit")
        )
        pairs["gap"] = (pairs.time_visit - pairs.time).abs()
        pairs = pairs[pairs.gap <= HALF_YEAR].sort_values("gap", kind="stable")
        for name in names:
            first = pairs.dropna(subset=[name]).drop_duplicates("index").set_index("index")[name]
            out.loc[first.index, name] = first.astype(float)
        return out

    def later_scores(self, horizon: float = 10.0) -> pd.DataFrame:
        """Every pair of a scan and a score of a visit up to ``horizon`` years later: scan, score, years, value."""
        pairs = self.scans[["person", "time"]].reset_index(names="scan").merge(
            self.visits[["person", "time", *self.scores]], on="person", suffixes=("", "_visit")
        )
        pairs["years"] = pairs.time_visit - pairs.time
        pairs = pairs[pairs.years.between(HALF_YEAR, horizon)]
        return pairs.melt(["scan", "years"], self.scores, "score", "value").dropna(subset=["value"])


def lasting_events(study: Study) -> pd.DataFrame:
    """Time from every scan of an unimpaired person to the first lasting impairment.

    An impairment is lasting if the next visit does not take it back. Rows follow ``study.scans``:
    ``years`` and ``event`` (0 = still unimpaired at the last visit) are missing for scans at which the
    person was impaired, had no diagnosis within half a year, or was not seen again.
    """
    today = study.labels_of_the_day().impaired.to_numpy()
    years = np.full(len(study.scans), np.nan)
    event = np.full(len(study.scans), np.nan)
    diagnoses = {p: d for p, d in study.visits.dropna(subset=["impaired"]).groupby("person")}
    for i, (person, start) in enumerate(study.scans[["person", "time"]].itertuples(index=False)):
        if today[i] != 0 or person not in diagnoses:
            continue
        d = diagnoses[person]
        later = d.time.to_numpy() - start
        keep = later > HALF_YEAR
        if not keep.any():
            continue
        later, bad = later[keep], d.impaired.to_numpy()[keep] >= 1
        taken_back = np.r_[~bad[1:], False]
        first = np.flatnonzero(bad & ~taken_back)
        years[i], event[i] = (later[first[0]], 1.0) if len(first) else (later[-1], 0.0)
    return pd.DataFrame({"years": years, "event": event}, index=study.scans.index)
