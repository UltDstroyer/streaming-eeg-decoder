import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import bci2a_comparison as bci


class Bci2aTests(unittest.TestCase):
    def test_reserved_participants_are_locked_before_downloading(self):
        self.assertEqual(len(bci.DEVELOPMENT_SUBJECTS), 7)
        self.assertFalse(set(bci.DEVELOPMENT_SUBJECTS) & set(bci.TEST_SUBJECTS))
        with patch.object(bci, "load_session") as load:
            with self.assertRaises(PermissionError):
                bci.load_dataset("test")
            with self.assertRaises(PermissionError):
                bci.load_dataset("development", unlock_test=True)
            load.assert_not_called()

    def test_extracts_four_seconds_after_the_two_second_cue(self):
        sample = np.zeros((6 * bci.RATE, 25))
        sample[:2 * bci.RATE, 0] = np.sin(2 * np.pi * 6 * np.arange(2 * bci.RATE) / bci.RATE)
        run = SimpleNamespace(X=sample, fs=bci.RATE, trial=np.ones(48),
                              y=np.tile(np.arange(1, 5), 12))
        x, y, theta = bci.extract_run(run)
        self.assertEqual(x.shape, (48, 22, 4 * bci.RATE))
        np.testing.assert_array_equal(np.bincount(y), [12] * 4)
        self.assertTrue(np.isneginf(theta[:, bci.TIMES < 2]).all())
        self.assertTrue(np.isfinite(theta[:, bci.TIMES >= 2]).all())
