"""Command line: ``one-visit demo`` and ``one-visit compare``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import synthetic
from .compare import compare
from .study import Study


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="one-visit", description="Train on one visit per person, on later labels, or on all scans, and compare the forecasts.")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="run the comparison for synthetic people")
    demo.add_argument("--people", type=int, default=3000)
    demo.add_argument("--tables", metavar="FOLDER", help="only write the two tables of the synthetic study, as an example of the input")
    run = sub.add_parser("compare", help="run the comparison for two tables")
    run.add_argument("scans", help="CSV: person, cohort, time, inputs")
    run.add_argument("visits", help="CSV: person, time, impaired, scores")
    run.add_argument("--worse-if-low", nargs="*", default=[], metavar="SCORE")
    run.add_argument("--leave-out-cohorts", action="store_true")
    for p in (demo, run):
        p.add_argument("--split", type=float, default=4.0, help="years that separate early from later events")
        p.add_argument("--bootstrap", type=int, default=1000)
        p.add_argument("--seed", type=int, default=0)
    a = parser.parse_args(argv)
    if a.command == "demo":
        study, leave = synthetic.cohort(a.people, seed=a.seed), False
        if a.tables:
            folder = Path(a.tables)
            folder.mkdir(parents=True, exist_ok=True)
            study.scans.round(4).to_csv(folder / "scans.csv", index=False)
            study.visits.round(4).to_csv(folder / "visits.csv", index=False)
            print(f"{folder / 'scans.csv'}, {folder / 'visits.csv'}")
            return
    else:
        scans, visits = pd.read_csv(a.scans), pd.read_csv(a.visits)
        inputs = [c for c in scans if c not in ("person", "cohort", "time")]
        scores = [c for c in visits if c not in ("person", "time", "impaired")]
        study, leave = Study(scans, visits, inputs, scores, a.worse_if_low), a.leave_out_cohorts
    print(compare(study, split=a.split, bootstrap=a.bootstrap, seed=a.seed, leave_out_cohorts=leave))


if __name__ == "__main__":
    main()
