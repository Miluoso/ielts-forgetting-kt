from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from loaders import load_duolingo


class AbsoluteEventTimestampTests(unittest.TestCase):
    def _write_source(self, directory: str, timestamps) -> Path:
        frame = pd.DataFrame({
            "p_recall": [1.0, 0.0, 1.0],
            "timestamp": timestamps,
            "delta": [0.0, 86_400.0, 0.0],
            "user_id": ["u1", "u1", "u2"],
            "learning_language": ["es", "es", "fr"],
            "ui_language": ["en", "en", "en"],
            "lexeme_id": ["a", "a", "b"],
            "lexeme_string": ["casa", "casa", "maison"],
            "history_seen": [0, 1, 0],
            "history_correct": [0, 1, 0],
            "session_seen": [1, 1, 1],
            "session_correct": [1, 0, 1],
        })
        path = Path(directory) / "learning_traces.csv"
        frame.to_csv(path, index=False)
        return path

    def test_mixed_second_and_millisecond_timestamps_are_preserved_as_absolute_time(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write_source(
                directory,
                [1_704_067_200_500, 1_704_067_260, 1_704_067_200],
            )
            result = load_duolingo(str(path))

        self.assertIn("event_ts", result.columns)
        self.assertEqual(result["event_ts"].dtype, np.dtype("float64"))
        np.testing.assert_allclose(
            result["event_ts"].to_numpy(),
            [1_704_067_200.5, 1_704_067_260.0, 1_704_067_200.0],
            rtol=0,
            atol=1e-7,
        )
        # t_days remains learner-relative rather than being mistaken for UTC time.
        self.assertEqual(result.loc[0, "t_days"], 0.0)
        self.assertAlmostEqual(
            result.loc[1, "t_days"], 59.5 / 86_400.0, places=12
        )
        self.assertEqual(result.loc[2, "t_days"], 0.0)

    def test_non_finite_or_non_positive_timestamps_are_rejected(self):
        for invalid in (np.nan, 0.0, -1.0):
            with self.subTest(timestamp=invalid), tempfile.TemporaryDirectory() as directory:
                path = self._write_source(
                    directory,
                    [1_704_067_200.0, invalid, 1_704_067_200.0],
                )
                with self.assertRaisesRegex(ValueError, "finite positive Unix times"):
                    load_duolingo(str(path))


if __name__ == "__main__":
    unittest.main()
