"""A case in which follow-up helps for the near future as well.

In the first cohort a scan shows only how far a person has come. In the second a pattern in the scan also
tells who will decline faster. People who are seen once cannot teach this pattern, later labels can.
"""

from one_visit import compare, synthetic

for title, strength in (("A scan shows where a person stands", 0.0), ("A scan also shows the speed", 0.6)):
    study = synthetic.cohort(1500, speed_in_scan=strength)
    print(f"{title}\n{'-' * len(title)}\n{compare(study, bootstrap=500)}\n")
