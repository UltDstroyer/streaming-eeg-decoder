import unittest

import numpy as np

from stability_reporter import StabilityReporter, replay_reports


class StabilityReporterTests(unittest.TestCase):
    def test_first_report_and_stable_reversal(self):
        reporter = StabilityReporter()
        values = [0.51, 0.52, 0.51, 0.49, 0.51, 0.47, 0.48, 0.49, 0.48]
        self.assertEqual([reporter.update(value) for value in values],
                         [None, None, 1, None, None, None, None, 0, None])

    def test_replay_keeps_running_and_uses_fallback_if_needed(self):
        probabilities = np.array([[0.52, 0.53, 0.51, 0.48, 0.47, 0.49],
                                  [0.8, 0.7, 0.8, 0.7, 0.8, 0.7]])
        first, final, times, revisions = replay_reports(probabilities, np.arange(6))
        np.testing.assert_array_equal(first, [1, 1])
        np.testing.assert_array_equal(final, [0, 1])
        np.testing.assert_array_equal(times, [2, 5])
        np.testing.assert_array_equal(revisions, [1, 0])
