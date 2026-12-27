"""Compare what one visit, later labels and later scans teach a forecast.

Three trainings on the same people: their first visit only, their first scan with the labels of all
later visits, or all their scans and visits. The forecasts are compared on people whom no model has
seen, by the time from the scan to the event.
"""

from .compare import Comparison, compare
from .metrics import bootstrap_weights, concordance
from .models import FollowUpModel, OneVisitModel
from .study import Study, lasting_events

__all__ = [
    "Comparison",
    "FollowUpModel",
    "OneVisitModel",
    "Study",
    "bootstrap_weights",
    "compare",
    "concordance",
    "lasting_events",
]
__version__ = "0.1.0"
