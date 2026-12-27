"""Made-up cohorts: people move along one course, scans show the point they have reached."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .study import Study


def cohort(people: int = 3000, regions: int = 12, speed_in_scan: float = 0.0, seed: int = 0) -> Study:
    """A study of two cohorts with up to 10 years of yearly visits and a scan about every second year.

    Everybody moves along the same course; the further along, the faster. Tests stay normal at the start
    of the course, while the regions of the scan change one after the other from early on.
    ``speed_in_scan``: how strongly a pattern of the scan, unrelated to the point reached, tells the speed
    of a person. With 0, a scan shows only where a person stands.
    """
    rng = np.random.default_rng(seed)
    names = [f"region_{k + 1:02d}" for k in range(regions)]
    centers = np.linspace(-3.4, 1.6, regions)
    scans, visits = [], []
    pattern = rng.normal(size=regions)
    pattern /= np.linalg.norm(pattern)
    for p in range(people):
        site = "A" if rng.random() < 0.5 else "B"
        trait = rng.normal()
        speed = np.exp(0.6 * rng.normal() + speed_in_scan * trait)
        stage, last = rng.normal(-1.6, 1.7), rng.choice([0, 2, 4, 6, 8, 10], p=[0.2, 0.15, 0.2, 0.2, 0.15, 0.1])
        for year in range(last + 1):
            memory = 28.5 - 7.0 / (1 + np.exp(-(stage - 0.3) / 0.6)) + rng.normal(0, 0.9)
            daily = 9.0 / (1 + np.exp(-(stage - 0.8) / 0.5)) + rng.normal(0, 0.5)
            seen = rng.random() > 0.12 or year == 0
            if seen:
                time = year + rng.uniform(-0.2, 0.2) * (year > 0)
                visits.append((p, time, float(stage + rng.normal(0, 0.35) > 0.6), memory, max(daily, 0.0)))
                if year % 2 == 0 and (year == 0 or rng.random() < 0.6):
                    x = 1 / (1 + np.exp(-(stage - centers) / 0.6)) + 0.9 * trait * pattern * (speed_in_scan > 0)
                    scans.append((p, site, time, *(x + rng.normal(0, 0.55, regions) + 0.35 * rng.normal())))
            stage += speed * 0.16 * np.exp(0.18 * stage)
    scans = pd.DataFrame(scans, columns=["person", "cohort", "time", *names])
    visits = pd.DataFrame(visits, columns=["person", "time", "impaired", "memory", "daily_life"])
    return Study(scans, visits, names, ["memory", "daily_life"], worse_if_low=["memory"])
