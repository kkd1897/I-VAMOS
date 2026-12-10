"""Image preprocessing, lens undistortion, and line removal for paper ballots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


def load_undistortion_maps(
    calibration_path: Path, frame_size: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """Load camera calibration matrices and precompute remap tables."""
    data = np.load(str(calibration_path))
    mtx = data["mtx"]
    dist = data["dist"]
    new_camera_mtx, _ = cv2.getOptimalNewCameraMatrix(
        mtx, dist, frame_size, 1, frame_size
    )
    return cv2.initUndistortRectifyMap(
        mtx, dist, None, new_camera_mtx, frame_size, cv2.CV_16SC2
    )


def create_center_mask(
    frame_width: int,
    frame_height: int,
    width_ratio: float = 0.8,
    height_ratio: float = 0.7,
) -> np.ndarray:
    """Create a binary 3-channel mask keeping the central ballot area."""
    box_w = frame_width * width_ratio
    box_h = frame_height * height_ratio
    cx, cy = frame_width // 2, frame_height // 2
    x1 = int(cx - box_w // 2)
    y1 = int(cy - box_h // 2)
    x2 = int(cx + box_w // 2)
    y2 = int(cy + box_h // 2)

    mask = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 1
    return mask


def thicken_black_text(
    binary_img: np.ndarray, kernel_size: Tuple[int, int] = (2, 1), iterations: int = 1
) -> np.ndarray:
    """Thicken dark text strokes (0) on a white background (255) for low-vision clarity."""
    inverted = 255 - binary_img
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    dilated = cv2.dilate(inverted, kernel, iterations=iterations)
    return 255 - dilated


def invert_grayscale(img_gray: np.ndarray) -> np.ndarray:
    """Invert a grayscale image (light mode <-> dark high-contrast mode)."""
    return 255 - img_gray


def is_text_edge_present(
    gray_roi: np.ndarray, ratio_thresh: float = 0.01
) -> Tuple[bool, float]:
    """Check whether sufficient Canny edges exist in the ROI to run OCR."""
    edges = cv2.Canny(gray_roi, 50, 150)
    edge_ratio = float(np.count_nonzero(edges)) / float(gray_roi.size)
    return edge_ratio > ratio_thresh, edge_ratio


def remove_lines_with_padding(
    gray_img: np.ndarray,
    vertical_extend: int = 200,
    horizontal_extend: int = 500,
    hough_threshold: int = 20,
    min_line_length: int = 30,
    line_thickness: int = 30,
) -> Tuple[np.ndarray, Dict[str, List[Tuple[int, int, int, int]]]]:
    """Erase horizontal and vertical ballot grid lines before OCR."""
    cleaned = gray_img.copy()
    edges = cv2.Canny(cleaned, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=hough_threshold,
        minLineLength=min_line_length,
        maxLineGap=5,
    )

    removed_lines: Dict[str, List[Tuple[int, int, int, int]]] = {
        "vertical": [],
        "horizontal": [],
    }
    height, width = cleaned.shape

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
            if angle > 80:
                top_y = max(0, min(y1, y2) - vertical_extend)
                bottom_y = min(height - 1, max(y1, y2) + vertical_extend)
                avg_x = int((x1 + x2) / 2)
                cv2.line(cleaned, (avg_x, top_y), (avg_x, bottom_y), 255, line_thickness)
                removed_lines["vertical"].append((avg_x, top_y, avg_x, bottom_y))
            elif angle < 10:
                left_x = max(0, min(x1, x2) - horizontal_extend)
                right_x = min(width - 1, max(x1, x2) + horizontal_extend)
                avg_y = int((y1 + y2) / 2)
                cv2.line(
                    cleaned, (left_x, avg_y), (right_x, avg_y), 255, line_thickness
                )
                removed_lines["horizontal"].append((left_x, avg_y, right_x, avg_y))

    return cleaned, removed_lines


def remove_horizontal_lines_with_padding(
    gray_img: np.ndarray, horizontal_extend: int = 500, line_thickness: int = 30
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """Erase horizontal ballot dividers inside the candidate-number search strip."""
    cleaned = gray_img.copy()
    edges = cv2.Canny(cleaned, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, threshold=10, minLineLength=20, maxLineGap=5
    )

    removed_lines: List[Tuple[int, int, int, int]] = []
    _, width = cleaned.shape

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
            if angle < 10:
                left_x = max(0, min(x1, x2) - horizontal_extend)
                right_x = min(width - 1, max(x1, x2) + horizontal_extend)
                avg_y = int((y1 + y2) / 2)
                cv2.line(
                    cleaned, (left_x, avg_y), (right_x, avg_y), 255, line_thickness
                )
                removed_lines.append((left_x, avg_y, right_x, avg_y))

    return cleaned, removed_lines
