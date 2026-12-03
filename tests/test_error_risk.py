import unittest

import numpy as np

from error_risk import report_features


class ErrorRiskTests(unittest.TestCase):
    def test_features_track_reported_class_during_unstable_updates(self):
        probabilities = np.array([[.8, .81, .8, .2, .21, .2]])
        features, reports, trials, steps = report_features(probabilities, np.arange(6) / 10)
        np.testing.assert_array_equal(steps, [2, 3, 4, 5])
        np.testing.assert_array_equal(trials, [0, 0, 0, 0])
        np.testing.assert_array_equal(reports, [1, 1, 1, 0])
        np.testing.assert_allclose(features[:, 0], [.2, .8, .79, .2])

    def test_future_probabilities_do_not_change_earlier_risk_features(self):
        times = np.arange(6) / 10
        probabilities = np.array([[.8, .81, .8, .2, .21, .2]])
        before = report_features(probabilities[:, :4], times[:4])
        after = report_features(probabilities, times)
        for prefix, full in zip(before, after):
            np.testing.assert_array_equal(prefix, full[:len(prefix)])
