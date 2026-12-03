"""Emit a first stable prediction and continue watching for revisions."""

from collections import deque

import numpy as np


class StabilityReporter:
    def __init__(self):
        self.recent = deque(maxlen=3)
        self.reported = None

    def update(self, right_probability):
        """Return a newly reported class (0 or 1), or None when it stays unchanged."""
        self.recent.append(right_probability)
        if len(self.recent) < 3:
            return None
        low, high = min(self.recent), max(self.recent)
        if high - low > 0.05 or low < 0.5 <= high:
            return None
        decision = int(low >= 0.5)
        if decision == self.reported:
            return None
        self.reported = decision
        return decision


def replay_reports(probabilities, times):
    first = np.empty(len(probabilities), dtype=int)
    final = np.empty_like(first)
    first_times = np.full(len(probabilities), times[-1])
    revisions = np.zeros_like(first)
    for trial, sequence in enumerate(probabilities):
        reporter = StabilityReporter()
        emitted = False
        for step, probability in enumerate(sequence):
            decision = reporter.update(probability)
            if decision is None:
                continue
            if emitted:
                revisions[trial] += 1
            else:
                first[trial] = decision
                first_times[trial] = times[step]
                emitted = True
        # Use the deadline prediction if a trial never produced a stable report.
        final[trial] = reporter.reported if emitted else int(sequence[-1] >= 0.5)
        if not emitted:
            first[trial] = final[trial]
    return first, final, first_times, revisions
