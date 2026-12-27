# Method

## Aim

A cohort that follows its people collects two things after the first visit: new labels (diagnoses, test scores) and new scans. `compare` measures separately what each of them teaches a model that has to rank new people from one scan. It is a compact implementation, written for any cohort.

| Training | Scans | Labels |
|---|---|---|
| First visit only | the first of each person | diagnosis and scores of that day |
| First scan, later labels | the first of each person | diagnosis and scores of that day and of all later visits |
| All scans and visits | all | diagnosis and scores of the day of each scan and of all visits after it |

The people are the same in the 3 trainings: everybody with labels on the day of the first scan and a score at a later visit. The difference between the first two is the gain from the **later labels**, that between the last two the gain from the **later scans**. The report also gives their sum, the gain from all follow-up, and the difference between the two gains, with intervals from the same bootstrap samples. The steps are taken in this order. With the first step the model also changes from reading the present state to learning a forecast.

## The outcome

The event is the first impairment that is not taken back at the next visit, more than half a year after the scan. An impairment at the last visit counts. People who stay unimpaired are censored at their last diagnosis. Only people who are unimpaired on the day of their first scan are tested, and only from this scan.

## The models

**`OneVisitModel`** fits a ridge regression and boosted trees to each label of the day, standardizes the estimates with constants of the training people, turns them so that high is worse, and averages them. The result is the *position*: how far a person has come, read from the scan. Nothing in it refers to a later visit.

**`FollowUpModel`** has two parts and adds their ranks.

1. The risk of the event: a ridge Cox regression with cohorts as strata, and boosted trees for the hazard of each of the 10 years after a scan. This part needs at least 5 people with an event after their first scan.
2. The future scores: ridge regression and boosted trees with the exact time from scan to visit as an input. The forecast 5 years ahead is used.

Every scan, or pair of a scan and a visit, is weighted by one over their number in the same person, so people with many scans or visits do not count more than others. In the boosted yearly hazards a scan gives one row for every year under observation.

## The test

People are divided into 5 folds. With `leave_out_cohorts=True` every cohort is instead tested by models that have seen none of its people. The scales of the inputs come from the first scans of the training people.

The C-index says how often, of two people of the same cohort, the one with the higher score has the event first. It is computed for events within `split` years (default 4) and for later events, each against everybody who stayed free of the event for longer. Confidence intervals come from a bootstrap over people, with the same samples for all models; they describe the choice of the test people, not how the models would vary if they were trained again.

## Limits of the comparison

- Later scans are examined as further examples for training. Whether a second scan of a person improves the forecast *for that person* is another question.
- Few later scans are followed by many more years. In our cohorts just under half of the 6,563 people with amyloid PET were scanned again, and only 1,008 of them were observed for 4 years after a later scan.
- An interval that includes zero does not prove that there is no gain.
