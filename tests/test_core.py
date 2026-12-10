"""Unit tests for pure I-VAMOS text, consensus, and geometry helpers."""

from pathlib import Path
import sys
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from ivamos.audio import replace_numbers_with_korean_labels
from ivamos.ocr import (
    ensemble_recent_lines,
    is_inside_roi_box,
    is_same_line,
    is_valid_korean_word,
    select_consensus_candidate,
)


class TestIVAMOSCore(unittest.TestCase):
    def test_replace_numbers_with_korean_labels(self):
        self.assertEqual(replace_numbers_with_korean_labels("1"), "일번")
        self.assertEqual(replace_numbers_with_korean_labels("5 홍길동"), "오번 홍길동")
        self.assertEqual(replace_numbers_with_korean_labels("10 무소속"), "십번 무소속")

    def test_is_valid_korean_word(self):
        self.assertTrue(is_valid_korean_word("1 미래당 김철수"))
        self.assertFalse(is_valid_korean_word("Candidate #5!"))

    def test_is_inside_roi_box(self):
        self.assertTrue(is_inside_roi_box((10, 12, 80, 30), roi_width=400, roi_height=72))
        self.assertFalse(is_inside_roi_box((10, 2, 80, 30), roi_width=400, roi_height=72))

    def test_is_same_line(self):
        self.assertTrue(is_same_line((10, 20, 100, 20), (14, 23, 98, 20)))
        self.assertFalse(is_same_line((10, 20, 100, 20), (10, 60, 100, 20)))

    def test_consensus_and_ensemble(self):
        frames = [
            [{"text": "5 미래당", "conf": 85.0, "bbox": (10, 10, 100, 20)}],
            [{"text": "5 미래당", "conf": 92.0, "bbox": (11, 11, 100, 20)}],
            [{"text": "5 미레당", "conf": 74.0, "bbox": (10, 10, 100, 20)}],
        ]
        best, _, _, summary = select_consensus_candidate(frames)
        self.assertEqual(best, "5미래당")
        self.assertEqual(summary["5미래당"][0], 2)

        indexed = list(enumerate(frames, start=1))
        ensembled = ensemble_recent_lines(indexed)
        self.assertEqual(len(ensembled), 1)
        self.assertEqual(ensembled[0]["conf"], 92.0)


if __name__ == "__main__":
    unittest.main()
