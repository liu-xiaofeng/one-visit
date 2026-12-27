# one-visit

**Measures how much a forecast learns from one visit per person, from later labels and from later scans.**

Machine-learning models that forecast a disease learn from people who were followed for years. That is slow and expensive, and it collects two different things: *labels*, what was later recorded about each person, and *scans*, later images of the same people. `one-visit` measures what each of them is worth. The same people teach 3 models, and new people, seen once, test them.

![The same people teach 3 models: from their first visit only, from their first scan with the labels of all later visits, and from all scans and visits. For impairment within 4 years the models are level; for later impairment the later labels help.](docs/overview.png)

## Results

In 6 cohorts of aging and Alzheimer's disease (10,108 people with PET and MRI), we ranked 4,784 cognitively normal people by their risk of impairment, in 5-fold cross-validation over people.

| Topic | Result |
|---|---|
| One visit | For impairment **within 4 years**, a model that saw people once ranks about as well as one with all follow-up (C-index 0.732 and 0.727). |
| All follow-up | Further ahead, follow-up is better. Its advantage grows on average by 0.013 for **every year** between the scan and the impairment (95% interval 0.006 to 0.020). For impairment after more than 4 years it reaches 0.777, against 0.736. |
| Later labels and later scans | The gain comes mainly from the **later labels**: added to the first scans they raise the C-index by 0.050 (95% interval 0.022 to 0.080). Later scans, as more examples for training, give no clear further gain (-0.003, -0.017 to 0.010). |
| New cohorts | The same holds in cohorts left out of training: the later labels add 0.042 (0.020 to 0.065), the later scans -0.010 (-0.024 to 0.002), and both together 0.032 (0.012 to 0.051). |
| Time of the labels | It matters by itself. With the same scans and the same learning method, labels taken about 5 years after the scan instead of on its day raise the C-index for later impairment by 0.041 (0.010 to 0.072). |
| Deep networks | Within 4 years the result is the same: with a 3D network and with a pretrained 3D Transformer, one visit ranks about as well as all follow-up. |

For a cohort this means: the first visits can already rank risk for the next years, and recording how people do later extends the ranking, even where nobody can be scanned again.

## Try it

```bash
git clone https://github.com/liu-xiaofeng/one-visit.git
cd one-visit
pip install .
one-visit demo
```

The demo makes up 3,000 people who move along one course of disease and takes less than a minute.

```text
2,152 people tested, 396 events

                                                within 4 years                       later
                                                    199 events                  197 events
C-index
  first visit only                      0.737 (0.703 to 0.771)      0.689 (0.650 to 0.728)
  first scan, later labels              0.770 (0.740 to 0.801)      0.739 (0.704 to 0.773)
  all scans and visits                  0.769 (0.737 to 0.800)      0.734 (0.698 to 0.769)
Gain from
  later labels                       +0.033 (+0.017 to +0.050)   +0.050 (+0.028 to +0.073)
  later scans                        -0.001 (-0.007 to +0.005)   -0.005 (-0.012 to +0.003)
  both, all follow-up                +0.032 (+0.018 to +0.047)   +0.045 (+0.027 to +0.065)
Difference between the two gains
  later labels minus later scans     +0.034 (+0.014 to +0.055)   +0.055 (+0.028 to +0.080)
```

In this made-up cohort the labels of later visits help early and late, and later scans do not. Give the scan a pattern that tells who declines faster, and follow-up gains much more: [`examples/speed_in_the_scan.py`](examples/speed_in_the_scan.py).

## Use your own cohort

The cohort needs people who were scanned again and followed after that. Two tables are enough: one row per scan (`person, cohort, time`, inputs) and one row per visit (`person, time, impaired`, scores).

```bash
one-visit compare scans.csv visits.csv --worse-if-low memory
```

```python
from one_visit import Study, compare

result = compare(Study(scans, visits, inputs, scores, worse_if_low=["memory"]))
print(result)
```

The inputs can be regional values of any scan, blood markers or other measurements, and the event any condition that some people already have on the first day. With `--leave-out-cohorts` every cohort is tested by models that have never seen its people. The [data page](docs/data.md) describes the tables.

## Method

| Training | Learns from | Color above |
|---|---|---|
| First visit only | one scan per person, diagnosis and scores of that day | pink |
| First scan, later labels | the same scan, and the diagnoses and scores of all later visits | amber |
| All scans and visits | every scan with everything recorded after it | blue |

All models use ridge regression and boosted trees on the same inputs, people with many scans do not count more than others, and nobody is tested by a model that has seen them. The [method page](docs/method.md) explains the models, the outcome, the test and what the comparison cannot show.

## In this repository

```text
src/one_visit/   the package: study tables, models, comparison, synthetic cohorts
examples/        when follow-up also helps for the near future
tests/           unit tests, run with python -m unittest discover -s tests
docs/            method, input format, access to the study data
data/            values behind our results, sorted by analysis
```

## Data

This repository contains no data of participants. The values behind our results are in [data/Source_Data.xlsx](data/Source_Data.xlsx), with one sheet for each analysis; the [data page](docs/data.md) shows where to apply for access to the studies.

This is research software. It is not meant for decisions about single patients.

## License

[MIT](LICENSE)
