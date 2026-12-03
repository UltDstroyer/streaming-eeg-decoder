from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import benchmark


class HoldoutTests(unittest.TestCase):
    def test_partitions_are_disjoint_and_cover_eligible_subjects(self):
        self.assertEqual(len(benchmark.TEST), 20)
        self.assertEqual(len(benchmark.DEV), 86)
        self.assertFalse(benchmark.TEST.intersection(benchmark.DEV))
        self.assertEqual(benchmark.TEST.union(benchmark.DEV), set(benchmark.SUBJECTS))

    def test_each_missing_control_blocks_before_download(self):
        cases = (
            (False, True, True, "--unlock-test"),
            (True, False, True, "allow_test_data"),
            (True, True, False, "confirm_final_evaluation"),
        )
        for requested, allow, confirm, expected in cases:
            with self.subTest(expected=expected), TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "test_access.toml").write_text(
                    f"allow_test_data = {str(allow).lower()}\n"
                    f"confirm_final_evaluation = {str(confirm).lower()}\n"
                )
                with patch.object(benchmark, "ROOT", root), patch.object(benchmark, "urlopen") as download:
                    with self.assertRaisesRegex(PermissionError, expected):
                        benchmark.load_trials(benchmark.TEST, partition="test", unlock_test=requested)
                    download.assert_not_called()
                    self.assertFalse((root / "data").exists())

    def test_development_loader_rejects_reserved_subjects(self):
        with patch.object(benchmark, "urlopen") as download:
            with self.assertRaisesRegex(PermissionError, "partition boundary"):
                benchmark.load_trials([min(benchmark.TEST)], partition="development")
            download.assert_not_called()

    def test_cv_rejects_unlock_argument_before_loading(self):
        with patch("sys.argv", ["benchmark.py", "cv", "--unlock-test"]), patch.object(
            benchmark, "load_trials"
        ) as load, patch("sys.stderr"):
            with self.assertRaises(SystemExit) as error:
                benchmark.main()
        self.assertEqual(error.exception.code, 2)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
