"""Keep skill GEPA runs inside their evaluation limit and report what was spent.

GEPA charges one evaluation per attempted case, including cases whose task call
fails before scoring. It checks the limit only between iterations, so this stops
the search unless one whole iteration still fits. The limit itself is unchanged.
"""

import math
from threading import Lock
from typing import Callable

MINIBATCH = 3  # DSPy's default; GEPA pads smaller training sets up to it
MERGE_SAMPLE = 5  # validation cases GEPA scores before fully validating a merge


class GepaBudget:
    def __init__(self, iterations: int, n_train: int, n_val: int):
        self.cases = n_train + n_val
        self.limit = iterations * self.cases
        validation = n_val or n_train  # DSPy validates on train when val is empty
        # An iteration is either parent + child minibatches or a merge sample,
        # then at most one full validation. It never does both.
        self.reserve = max(2 * MINIBATCH, MERGE_SAMPLE) + validation
        self.minimum = validation + self.reserve  # the baseline is validated first
        self._state = None
        self._lock = Lock()
        self._calls = {"scoring": 0, "feedback": 0, "raised": 0}

    @property
    def min_iterations(self) -> int:
        return math.ceil(self.minimum / self.cases)

    def should_stop(self, state) -> bool:
        self._state = state  # GEPA updates this object in place
        return state.total_num_evals + self.reserve > self.limit

    def counted(self, metric: Callable) -> Callable:
        """Count actual metric calls. DSPy may run them on several threads."""
        def wrapped(gold, pred, trace=None, pred_name=None, pred_trace=None):
            with self._lock:
                self._calls["scoring" if pred_name is None else "feedback"] += 1
            try:
                return metric(gold, pred, trace, pred_name, pred_trace)
            except BaseException:
                with self._lock:
                    self._calls["raised"] += 1
                raise
        return wrapped

    def report(self) -> dict:
        with self._lock:
            calls = dict(self._calls)
        return {
            "evaluation_limit": self.limit,
            "iteration_reserve": self.reserve,
            # None: the search stopped before the baseline validation finished.
            "evaluations_charged": None if self._state is None else self._state.total_num_evals,
            "metric_calls": calls,
        }
