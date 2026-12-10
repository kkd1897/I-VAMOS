"""Configuration parameters for the I-VAMOS offline voting guidance system."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class VotingConfig:
    """Runtime and algorithmic configuration for I-VAMOS."""

    participant_id: str = "TEST"
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    fullscreen: bool = True
    record_video: bool = True

    # ROI geometry (central reading window for ballot candidate row)
    roi_width_ratio: float = 0.65
    roi_height_ratio: float = 0.15
    roi_x_offset: int = -15
    big_center_width_ratio: float = 0.8
    big_center_height_ratio: float = 0.7

    # Candidate number (symbol) search strips above/below the central ROI
    cand_sym_length: int = 40
    cand_padding_x: int = 95
    cand_padding_y: int = 72

    # OCR & temporal state-machine thresholds
    num_frames_to_check: int = 5
    conf_threshold: float = 70.0
    same_line_threshold: float = 15.0
    edge_ratio_threshold: float = 0.01
    scale_factor: float = 1.0
    center_hold_time: float = 4.5
    tts_repeat_interval: float = 2.0
    tolerance_frames_stage1: int = 5
    tolerance_frames_stage2: int = 2
    symbol_miss_limit: int = 5
    ocr_lang: str = "kor"

    # Focus display metadata
    af_mode_manual: int = 0
    af_mode_auto_continuous: int = 2
    current_focus_mode: int = 0
    manual_focus_position: float = 9.0

    # Asset & data paths
    tessdata_dir: Path = Path(os.environ.get("TESSDATA_PREFIX", str(PROJECT_ROOT / "tessdata")))
    calibration_file: Path = PROJECT_ROOT / "assets" / "calibration" / "calibration_data_manual.npz"
    beep_sound_file: Path = PROJECT_ROOT / "assets" / "audio" / "beep.mp3"
    correct_sound_file: Path = PROJECT_ROOT / "assets" / "audio" / "correct.mp3"
    log_root: Path = PROJECT_ROOT / "logs"
    font_path: str = os.environ.get("IVAMOS_FONT_PATH", "C:/Windows/Fonts/malgun.ttf")
    font_size: int = 22
    video_fps: int = 30

    @property
    def rect_w(self) -> int:
        return int(self.frame_width * self.roi_width_ratio)

    @property
    def rect_h(self) -> int:
        return int(self.frame_height * self.roi_height_ratio)

    @property
    def rect_x(self) -> int:
        return (self.frame_width - self.rect_w) // 2 + self.roi_x_offset

    @property
    def rect_y(self) -> int:
        return (self.frame_height - self.rect_h) // 2
