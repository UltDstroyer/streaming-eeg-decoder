import unittest

import numpy as np

from report_gates import TIMES, candidate_updates, evaluate_gate, first_steps


class ReportGateTests(unittest.TestCase):
    def test_blocking_a_reversal_preserves_the_previous_report(self):
        probabilities = np.zeros((2, len(TIMES)))
        probabilities[0, :3] = .8
        probabilities[1, :3] = .2
        probabilities[1, 3:] = .8
        candidates = candidate_updates(probabilities)
        labels = np.array([1, 0])
        first, _, _, _, _, final, wrong, _ = evaluate_gate(probabilities, labels, candidates)
        self.assertEqual((first, final, wrong), (1., 0., 1.))
        candidates[:, 3:] = False
        first, _, _, _, _, final, wrong, _ = evaluate_gate(probabilities, labels, candidates)
        self.assertEqual((first, final, wrong), (1., 1., 0.))

    def test_no_accepted_report_uses_deadline(self):
        accepted = np.zeros((1, len(TIMES)), dtype=bool)
        np.testing.assert_array_equal(TIMES[first_steps(accepted)], [10.])
