# Input and data

## Two tables

`one-visit demo --tables example` writes the tables of a synthetic study in this form.

**Scans**, one row per scan

| Column | Content |
|---|---|
| person | any code |
| cohort | people are compared only within a cohort |
| time | years, from any starting point of the person |
| all other columns | inputs of the models, for example regional uptake, volumes, age and sex; no missing values |

**Visits**, one row per visit

| Column | Content |
|---|---|
| person | the same code as in the scans |
| time | years, from the same starting point |
| impaired | 1 or 0, empty if there was no diagnosis |
| all other columns | test scores, empty if not taken |

Scores for which low values are worse are named with `--worse-if-low` or `Study(..., worse_if_low=[...])`. Inputs that depend on the scanner or tracer should be standardized within each of them beforehand.

## In Python

```python
import pandas as pd
from one_visit import Study, compare

study = Study(
    scans=pd.read_csv("scans.csv"),
    visits=pd.read_csv("visits.csv"),
    inputs=["region_01", "region_02"],
    scores=["memory", "daily_life"],
    worse_if_low=["memory"],
)
result = compare(study, leave_out_cohorts=True)
print(result)
result.table      # every number of the report
result.forecasts  # the 3 scores of every test person
```

## Study data

Our results come from PET, MRI, blood and clinical data of 8 studies. Their agreements do not allow us to pass on data of participants, so this repository contains none. Researchers can apply to the studies.

| Study | Access |
|---|---|
| ADNI, ADNI-DoD | [ADNI data](https://adni.loni.usc.edu/data-samples/adni-data/) and [LONI Image and Data Archive](https://ida.loni.usc.edu) |
| HABS | [Harvard Aging Brain Study](https://habs.mgh.harvard.edu) |
| HABS-HD, MCSA, AIBL | [LONI Image and Data Archive](https://ida.loni.usc.edu) |
| SCAN | [National Alzheimer's Coordinating Center](https://naccdata.org) |
| OASIS-3 | [Open Access Series of Imaging Studies](https://www.oasis-brains.org) |

## Source data

[`data/Source_Data.xlsx`](../data/Source_Data.xlsx) holds the values behind our results, as aggregates over participants. Each sheet holds one analysis, and the first sheet lists them.
