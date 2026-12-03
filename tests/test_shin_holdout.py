import unittest
from unittest.mock import patch

import shin2017 as shin


class ShinHoldoutTests(unittest.TestCase):
    def test_development_bundles_exclude_reserved_participants(self):
        development = {subject for first, last in shin.DEVELOPMENT_BUNDLES
                       for subject in range(first, last + 1)}
        reserved = {subject for first, last in shin.TEST_BUNDLES
                    for subject in range(first, last + 1)}
        self.assertEqual(development, set(range(1, 26)))
        self.assertEqual(reserved, set(range(26, 30)))
        self.assertFalse(development & reserved)

    def test_locked_modes_cannot_open_an_archive(self):
        with patch.object(shin, "archive_path") as archive:
            with self.assertRaises(PermissionError):
                shin.load_shin("test", unlock_test=False)
            with self.assertRaises(PermissionError):
                shin.load_shin("development", unlock_test=True)
            archive.assert_not_called()
