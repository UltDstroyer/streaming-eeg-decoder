import unittest

import numpy as np

from bci2a_adapted_gru import align_filters, covariance_history


class AdaptedGruTests(unittest.TestCase):
    def test_aligns_permuted_components_within_class(self):
        reference = np.eye(4)
        personal = -reference[[1, 0, 3, 2]]
        np.testing.assert_array_equal(align_filters(personal, reference), -reference)

    def test_covariance_prefixes_are_causal(self):
        rng = np.random.default_rng(4)
        eeg = rng.normal(size=(2, 3, 500))
        original = covariance_history(eeg)
        eeg[..., 250:] *= 10
        changed = covariance_history(eeg)
        np.testing.assert_array_equal(original[:, :6], changed[:, :6])
        self.assertFalse(np.allclose(original[:, -1], changed[:, -1]))
