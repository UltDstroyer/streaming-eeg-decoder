import unittest

import numpy as np

from zhou_riemannian import riemannian_mean, shrunk_covariances, tangent_vectors


class RiemannianTests(unittest.TestCase):
    def test_diagonal_covariances_have_elementwise_geometric_mean(self):
        covariances = np.array([np.diag([1., 9.]), np.diag([4., 1.])])
        reference = riemannian_mean(covariances)
        np.testing.assert_allclose(reference, np.diag([2., 3.]))
        np.testing.assert_allclose(tangent_vectors(covariances, reference).mean(axis=0), 0., atol=1e-7)

    def test_shrinkage_keeps_rank_deficient_covariance_positive_definite(self):
        trial = np.tile(np.arange(10, dtype=float), (3, 1))[None, ...]
        result = shrunk_covariances(trial)
        self.assertTrue(np.all(np.linalg.eigvalsh(result) > 0))
        np.testing.assert_allclose(np.trace(result, axis1=1, axis2=2), 1.)
