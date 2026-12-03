import unittest
from unittest.mock import patch

import numpy as np

import zhou2020 as zhou


class ZhouTests(unittest.TestCase):
    def test_holdout_is_disjoint_and_locked_before_opening(self):
        self.assertEqual(len(zhou.DEVELOPMENT_SUBJECTS), 16)
        self.assertEqual(len(zhou.TEST_SUBJECTS), 4)
        self.assertFalse(set(zhou.DEVELOPMENT_SUBJECTS) & set(zhou.TEST_SUBJECTS))
        with patch.object(zhou, "load_subject") as load:
            with self.assertRaises(PermissionError):
                zhou.load_dataset("test")
            with self.assertRaises(PermissionError):
                zhou.load_dataset("development", unlock_test=True)
            load.assert_not_called()

    def test_stability_reports_and_revises_in_a_four_class_trial(self):
        probabilities = np.full((2, len(zhou.TIMES), 4), .1)
        probabilities[0, :3, 2] = .7
        probabilities[0, 3:, 3] = .7
        probabilities[1, :, 1] = .7
        first, final, latency, revised, wrong = zhou.stable_reports(probabilities, np.array([3, 1]))
        np.testing.assert_array_equal(first, [2, 1])
        np.testing.assert_array_equal(final, [3, 1])
        np.testing.assert_allclose(latency, [.7, .7])
        np.testing.assert_array_equal(revised, [True, False])
        np.testing.assert_array_equal(wrong, [False, False])


    def test_gate_can_block_revisions_without_delaying_first_report(self):
        probabilities = np.full((1, len(zhou.TIMES), 4), .1)
        probabilities[0, :3, 2] = .7
        probabilities[0, 3:, 3] = .7
        gate = np.zeros(probabilities.shape[:2], dtype=bool)
        first, final, latency, revised, wrong = zhou.stable_reports(
            probabilities, np.array([2]), allow_revision=gate,
        )
        np.testing.assert_array_equal(first, [2])
        np.testing.assert_array_equal(final, [2])
        np.testing.assert_allclose(latency, [.7])
        self.assertFalse(revised[0] or wrong[0])


    def test_closed_publication_gate_abstains_without_deadline_fallback(self):
        probabilities = np.full((1, len(zhou.TIMES), 4), .1)
        probabilities[:, :, 1] = .7
        first, final, latency, revised, wrong = zhou.stable_reports(
            probabilities, np.array([1]), allow_report=np.zeros(probabilities.shape[:2], dtype=bool),
            fallback=False,
        )
        np.testing.assert_array_equal(first, [-1])
        np.testing.assert_array_equal(final, [-1])
        self.assertTrue(np.isnan(latency[0]))
        self.assertFalse(revised[0] or wrong[0])

    def test_theta_features_preserve_csp_and_fill_unavailable_windows(self):
        trials = np.ones((1, 26, 500), dtype=np.float32)
        filters = np.eye(26)[:8]
        theta = np.full((1, len(zhou.TIMES)), -np.inf)
        theta[:, zhou.TIMES >= 2] = 2.
        baseline = zhou.decoder_features(trials, filters)
        augmented = zhou.decoder_features(trials, filters, theta)
        np.testing.assert_array_equal(augmented[..., :-1], baseline)
        np.testing.assert_array_equal(augmented[..., -1], np.where(np.isfinite(theta), theta, 0))
        with self.assertRaises(ValueError):
            zhou.decoder_features(trials, filters, theta[:, :-1])


    def test_committing_first_report_prevents_a_later_stable_reversal(self):
        probabilities = np.full((1, len(zhou.TIMES), 4), .1)
        probabilities[0, :3, 2] = .7
        probabilities[0, 3:, 3] = .7
        first, final, latency, revised, wrong = zhou.stable_reports(
            probabilities, np.array([2]), commit_first=True,
        )
        np.testing.assert_array_equal(first, [2])
        np.testing.assert_array_equal(final, [2])
        np.testing.assert_allclose(latency, [.7])
        self.assertFalse(revised[0] or wrong[0])
