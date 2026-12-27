"""Concordance by the time of the event, with people as the unit of the bootstrap."""

from __future__ import annotations

import numpy as np


def bootstrap_weights(n_people: int, copies: int, seed: int = 0) -> np.ndarray:
    """How often every person is drawn: first row the sample itself, then ``copies`` bootstrap samples."""
    rng = np.random.default_rng(seed)
    draws = [np.bincount(rng.integers(0, n_people, n_people), minlength=n_people) for _ in range(copies)]
    return np.vstack([np.ones(n_people), *draws]) if copies else np.ones((1, n_people))


def concordant_pairs(score, years, event, group, weight, after=0.0, until=np.inf):
    """Weighted numbers of ordered and of comparable pairs, one value per row of ``weight``.

    A pair is a person with an event in the window (``after``, ``until``] and a person of the same group
    who was free of the event for longer.
    """
    score, years, group = np.asarray(score, float), np.asarray(years, float), np.asarray(group)
    case = np.flatnonzero((np.asarray(event) > 0) & (years > after) & (years <= until))
    pair = (years[None] > years[case][:, None]) & (group[None] == group[case][:, None])
    order = (score[None] < score[case][:, None]) + 0.5 * (score[None] == score[case][:, None])
    w = np.atleast_2d(weight).astype(float)
    return tuple(((w @ m.T.astype(float)) * w[:, case]).sum(1) for m in (pair * order, pair))


def concordance(score, years, event, group=None, after=0.0, until=np.inf) -> float:
    """C-index within groups for events in a window; missing if there is no comparable pair."""
    group = np.zeros(len(years), int) if group is None else group
    good, all_ = concordant_pairs(score, years, event, group, np.ones(len(years)), after, until)
    return float(good[0] / all_[0]) if all_[0] else float("nan")
