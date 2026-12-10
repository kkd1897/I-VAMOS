"""Interactive chessboard camera calibration utility for I-VAMOS."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def calibrate_camera(
    camera_index: int,
    cols: int,
    rows: int,
    required_samples: int,
    output_path: Path,
) -> None:
    chessboard_size = (cols, rows)
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)

    objpoints = []
    imgpoints = []
    frame_size = None

    cap = cv2.VideoCapture(camera_index)
    print(f"Press 'a' to capture a chessboard sample ({required_samples} total). Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame_size = gray.shape[::-1]
            found, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

            if found:
                corners_refined = cv2.cornerSubPix(
                    gray,
                    corners,
                    (11, 11),
                    (-1, -1),
                    criteria=(
                        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                        30,
                        0.001,
                    ),
                )
                cv2.drawChessboardCorners(frame, chessboard_size, corners_refined, found)

            cv2.putText(
                frame,
                f"Samples: {len(objpoints)}/{required_samples}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.imshow("I-VAMOS Camera Calibration", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("a") and found:
                objpoints.append(objp.copy())
                imgpoints.append(corners_refined)
                print(f"Captured sample {len(objpoints)}/{required_samples}")
            elif key == ord("q"):
                break

            if len(objpoints) >= required_samples:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if not objpoints or frame_size is None:
        print("Calibration aborted: no chessboard samples captured.")
        return

    _, mtx, dist, _, _ = cv2.calibrateCamera(
        objpoints, imgpoints, frame_size, None, None
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(output_path), mtx=mtx, dist=dist)
    print(f"Calibration saved to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate webcam lens distortion for I-VAMOS.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--cols", type=int, default=8, help="Inner corners horizontally")
    parser.add_argument("--rows", type=int, default=5, help="Inner corners vertically")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assets/calibration/calibration_data_manual.npz"),
    )
    args = parser.parse_args()
    calibrate_camera(args.camera, args.cols, args.rows, args.samples, args.output)


if __name__ == "__main__":
    main()
