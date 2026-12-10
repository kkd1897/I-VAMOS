"""Offline Korean ballot OCR, validation, and multi-frame consensus logic."""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import VotingConfig

try:
    import cv2
    import numpy as np
    from PIL import Image
    import tesserocr
    from .vision import remove_horizontal_lines_with_padding
except ImportError:  # pragma: no cover - optional when running pure unit tests
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    tesserocr = None
    remove_horizontal_lines_with_padding = None  # type: ignore[assignment]


def is_valid_korean_word(text: str) -> bool:
    """Return True if OCR output contains only Hangul, digits, spaces, or periods."""
    cleaned = text.replace("\u00A0", " ").strip()
    return bool(re.match(r"^[가-힣0-9. ]+$", cleaned))


def is_inside_roi_box(
    bbox: Tuple[float, float, float, float],
    roi_width: int,
    roi_height: int,
    margin: int = 5,
) -> bool:
    """Return True if the text bounding box stays vertically inside the ROI margins."""
    _, y, _, h = bbox
    top = y
    bottom = y + h
    return margin < top < roi_height - margin and margin < bottom < roi_height - margin


def is_same_line(
    bbox1: Tuple[float, float, float, float],
    bbox2: Tuple[float, float, float, float],
    threshold: float = 15.0,
) -> bool:
    """Check whether two bounding boxes refer to the same ballot text line."""
    c1 = (bbox1[0] + bbox1[2] / 2.0, bbox1[1] + bbox1[3] / 2.0)
    c2 = (bbox2[0] + bbox2[2] / 2.0, bbox2[1] + bbox2[3] / 2.0)
    dist = math.hypot(c1[0] - c2[0], c1[1] - c2[1])
    return dist < threshold


def select_consensus_candidate(
    recent_center_frames: Sequence[Sequence[Dict[str, Any]]]
) -> Tuple[str, List[str], List[str], Dict[str, Tuple[int, float]]]:
    """Compute majority-count + peak-confidence consensus over Stage 1 frames."""
    all_texts = [
        " ".join(item["text"] for item in frame) for frame in recent_center_frames
    ]
    cleaned = [t.replace(" ", "") for t in all_texts]
    counter = Counter(cleaned)

    conf_summary: Dict[str, Tuple[int, float]] = {}
    for text, count in counter.items():
        max_conf = 0.0
        for frame in recent_center_frames:
            for item in frame:
                if item["text"].replace(" ", "") == text:
                    max_conf = max(max_conf, float(item["conf"]))
        conf_summary[text] = (count, max_conf)

    best_text = max(conf_summary.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]
    return best_text, all_texts, cleaned, conf_summary


def ensemble_recent_lines(
    recent_frames: Sequence[Tuple[int, Sequence[Dict[str, Any]]]],
    same_line_threshold: float = 15.0,
) -> List[Dict[str, Any]]:
    """Select the highest-confidence bounding box for each line across recent frames."""
    if not recent_frames:
        return []
    ref_frame_num, ref_lines = recent_frames[-1]
    final_lines: List[Dict[str, Any]] = []
    for ref_line in ref_lines:
        candidates = [(ref_frame_num, ref_line)]
        for past_frame_num, past_lines in list(recent_frames)[:-1]:
            for past_line in past_lines:
                if is_same_line(
                    ref_line["bbox"], past_line["bbox"], threshold=same_line_threshold
                ):
                    candidates.append((past_frame_num, past_line))
        _, best_line = max(candidates, key=lambda pair: pair[1]["conf"])
        final_lines.append(best_line)
    return final_lines


class BallotOCR:
    """Offline TesserOCR interface for ballot candidate names and adjacent numbers."""

    def __init__(self, config: VotingConfig) -> None:
        if tesserocr is None:
            raise RuntimeError(
                "tesserocr is required to run BallotOCR. Install tesserocr and Tesseract tessdata."
            )
        self.config = config
        self.api = tesserocr.PyTessBaseAPI(
            lang=config.ocr_lang, path=str(config.tessdata_dir)
        )
        self.api.SetVariable("tessedit_ocr_engine_mode", "1")
        self.api.SetPageSegMode(tesserocr.PSM.SINGLE_LINE)

    def close(self) -> None:
        self.api.End()

    def recognize_roi_lines(
        self, binary_roi: np.ndarray, roi_width: int, roi_height: int
    ) -> List[Dict[str, Any]]:
        """Recognize valid Korean ballot text lines inside the central ROI."""
        results: List[Dict[str, Any]] = []
        scale = self.config.scale_factor
        try:
            self.api.SetImage(Image.fromarray(binary_roi))
            self.api.Recognize()
            iterator = self.api.GetIterator()
            level = tesserocr.RIL.TEXTLINE
            if not iterator:
                return results

            while True:
                try:
                    textline = iterator.GetUTF8Text(level)
                    conf = iterator.Confidence(level)
                    bbox = iterator.BoundingBox(level)
                    if (
                        textline
                        and textline.strip()
                        and bbox
                        and conf > self.config.conf_threshold
                    ):
                        x1, y1, x2, y2 = bbox
                        box = (
                            x1 / scale,
                            y1 / scale,
                            (x2 - x1) / scale,
                            (y2 - y1) / scale,
                        )
                        if is_valid_korean_word(textline) and is_inside_roi_box(
                            box, roi_width, roi_height
                        ):
                            results.append(
                                {
                                    "text": textline.strip(),
                                    "conf": conf,
                                    "bbox": box,
                                }
                            )
                except RuntimeError:
                    pass
                if not iterator.Next(level):
                    break
        except Exception as exc:
            print(f"[Tesserocr Error] {exc}")
        return results

    def detect_candidate_numbers(
        self, frame_bgr: np.ndarray, check_bottom: bool = False
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Detect candidate number (1-10) above or below the central ROI for guidance."""
        cfg = self.config
        masked = frame_bgr.copy()
        cv2.rectangle(
            masked,
            (cfg.rect_x, cfg.rect_y),
            (cfg.rect_x + cfg.rect_w, cfg.rect_y + cfg.rect_h),
            (255, 255, 255),
            -1,
        )

        if not check_bottom:
            upper = masked[
                cfg.cand_padding_y : cfg.rect_y,
                cfg.cand_padding_x : cfg.cand_padding_x + cfg.cand_sym_length,
            ]
            top_info = self._ocr_number_area(upper, area="top")
            if top_info:
                return top_info, None
        else:
            lower = masked[
                cfg.rect_y + cfg.rect_h : cfg.frame_height - cfg.cand_padding_y,
                cfg.cand_padding_x : cfg.cand_padding_x + cfg.cand_sym_length,
            ]
            bottom_info = self._ocr_number_area(lower, area="bottom")
            if bottom_info:
                return None, bottom_info

        return None, None

    def _ocr_number_area(
        self, crop_bgr: np.ndarray, area: str = "top"
    ) -> Optional[Dict[str, Any]]:
        if crop_bgr.size == 0:
            return None
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        _, bin_img = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        bin_img = cv2.equalizeHist(bin_img)
        bin_img, _ = remove_horizontal_lines_with_padding(bin_img)

        number_items: List[Dict[str, Any]] = []
        try:
            self.api.SetImage(Image.fromarray(bin_img))
            self.api.Recognize()
            level = tesserocr.RIL.TEXTLINE
            iterator = self.api.GetIterator()
            if iterator:
                while True:
                    try:
                        text = iterator.GetUTF8Text(level)
                        conf = iterator.Confidence(level)
                        bbox = iterator.BoundingBox(level)
                        if (
                            text
                            and bbox
                            and conf > self.config.conf_threshold
                            and re.fullmatch(r"(10|[1-9])", text.strip())
                        ):
                            x1, y1, x2, y2 = bbox
                            number_items.append(
                                {
                                    "text": text.strip(),
                                    "center_y": (y1 + y2) // 2,
                                    "bbox": (x1, y1, x2 - x1, y2 - y1),
                                }
                            )
                    except RuntimeError:
                        pass
                    if not iterator.Next(level):
                        break
        except Exception as exc:
            print(f"[Tesserocr Number Error] {exc}")

        if not number_items:
            return None

        if area == "top":
            return max(number_items, key=lambda n: n["center_y"])
        return min(number_items, key=lambda n: n["center_y"])
