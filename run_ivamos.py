"""CLI entrypoint for I-VAMOS."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Ensure src/ is importable when invoked directly as `python run_ivamos.py`
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ivamos.app import run_app
from ivamos.config import VotingConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="I-VAMOS: Offline multimodal ballot reading and voting guidance system."
    )
    parser.add_argument(
        "--id", dest="participant_id", default="TEST", help="Participant/session ID (default: TEST)"
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="OpenCV camera device index (default: 0)"
    )
    parser.add_argument(
        "--tessdata",
        type=Path,
        default=None,
        help="Path to Tesseract tessdata directory containing kor.traineddata",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Path to camera calibration .npz file",
    )
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="Run in a resizable window instead of fullscreen",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Disable saving AVI study recordings under logs/",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = VotingConfig(
        participant_id=args.participant_id,
        camera_index=args.camera,
        fullscreen=not args.windowed,
        record_video=not args.no_record,
    )
    if args.tessdata is not None:
        config.tessdata_dir = args.tessdata
    if args.calibration is not None:
        config.calibration_file = args.calibration

    run_app(config)


if __name__ == "__main__":
    main()
