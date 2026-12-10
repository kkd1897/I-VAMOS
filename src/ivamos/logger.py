"""Session event, TTS consensus, and optional video logger for user studies."""

from __future__ import annotations

import datetime
from pathlib import Path
import time
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import VotingConfig


class SessionLogger:
    """Writes timestamped event logs, OCR/TTS summaries, and optional study videos."""

    def __init__(self, config: VotingConfig) -> None:
        self.config = config
        self.log_dir = config.log_root / config.participant_id
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.now_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.start_time = time.time()
        self.event_counter = 0

        self._event_file = open(
            self.log_dir / f"log_event_{self.now_str}.log", "w", encoding="utf-8"
        )
        self._tts_file = open(
            self.log_dir / f"log_tts_{self.now_str}.log", "w", encoding="utf-8"
        )

        self._out_color: Optional[cv2.VideoWriter] = None
        self._out_light: Optional[cv2.VideoWriter] = None
        self._out_dark: Optional[cv2.VideoWriter] = None

        if config.record_video:
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            self._out_color = cv2.VideoWriter(
                str(self.log_dir / f"color_view_{self.now_str}.avi"),
                fourcc,
                config.video_fps,
                (config.frame_width, config.frame_height),
            )
            self._out_light = cv2.VideoWriter(
                str(self.log_dir / f"light_mode_{self.now_str}.avi"),
                fourcc,
                config.video_fps,
                (config.rect_w, config.rect_h),
            )
            self._out_dark = cv2.VideoWriter(
                str(self.log_dir / f"dark_mode_{self.now_str}.avi"),
                fourcc,
                config.video_fps,
                (config.rect_w, config.rect_h),
            )

    def log_event(self, frame_number: int, fps: float, message: str) -> str:
        self.event_counter += 1
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        elapsed = time.time() - self.start_time
        elapsed_str = (
            time.strftime("%H:%M:%S", time.gmtime(elapsed))
            + f".{int((elapsed % 1) * 1000):03d}"
        )
        self._event_file.write(
            f"[{self.event_counter:04d}][{timestamp}][frame {frame_number}]"
            f"[+{elapsed_str}][fps {fps:.1f}] {message}\n"
        )
        if frame_number % 300 == 0:
            self._event_file.flush()
        return timestamp

    def log_tts(
        self,
        timestamp: str,
        frame_number: int,
        all_texts: Sequence[str],
        cleaned: Sequence[str],
        conf_summary: Dict[str, Tuple[int, float]],
        tts_text: str,
    ) -> None:
        self._tts_file.write("=" * 40 + "\n")
        self._tts_file.write(
            f"[{self.event_counter:04d}][{timestamp}][frame {frame_number}] "
            f"Frames {frame_number - len(all_texts) + 1} ~ {frame_number}\n"
        )
        self._tts_file.write(f"- OCR results: {list(all_texts)}\n")
        self._tts_file.write(f"- Normalized: {list(cleaned)}\n")
        self._tts_file.write("- Count & Confidence summary:\n")
        for text, (count, conf) in conf_summary.items():
            self._tts_file.write(f"  - {text}: count={count}, max_conf={conf:.1f}\n")
        self._tts_file.write(f'- Final TTS text: "{tts_text}"\n')
        self._tts_file.write("=" * 40 + "\n\n")
        if frame_number % 300 == 0:
            self._tts_file.flush()

    def write_frames(
        self,
        color_frame: np.ndarray,
        light_bgr: np.ndarray,
        dark_bgr: np.ndarray,
    ) -> None:
        if self._out_color is not None:
            self._out_color.write(color_frame)
        if self._out_light is not None:
            self._out_light.write(light_bgr)
        if self._out_dark is not None:
            self._out_dark.write(dark_bgr)

    def close(self) -> None:
        for writer in (self._out_color, self._out_light, self._out_dark):
            if writer is not None:
                writer.release()
        self._tts_file.close()
        self._event_file.close()
