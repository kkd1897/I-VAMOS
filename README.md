# I-VAMOS

**I-VAMOS: Independent Voting with an Accessible Multimodal Offline System for Visually Impaired Users**  
*Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems (CHI '26)*

**Authors:** Gyeongdeok Kim, Chungman Lim, Gyungmin Jin, Gunhyuk Park (HAMLab, GIST)  
**Paper:** [ACM Digital Library (DOI: 10.1145/3772318.3791336)](https://dl.acm.org/doi/10.1145/3772318.3791336)

---

## Overview

**I-VAMOS** is a fully offline multimodal voting assistance prototype that enables blind and low-vision voters to read paper ballots and mark their chosen candidate privately and independently—without internet connectivity, braille literacy, or human assistance.

### How It Works
1. **Lens Undistortion & Ballot Preprocessing (`src/ivamos/vision.py`):** Applies calibrated camera undistortion, masks peripheral clutter, binarizes the reading ROI, and erases horizontal/vertical ballot dividers via Hough line detection.
2. **Offline Korean OCR & Multi-Frame Consensus (`src/ivamos/ocr.py`):** Uses local `tesserocr` (`kor.traineddata`) to detect adjacent candidate numbers (`1–10`) and full candidate/party rows inside the central reading zone.
3. **3-Stage Multimodal Guidance (`src/ivamos/app.py`, `src/ivamos/audio.py`):**
   - **Stage 0 (Search):** Detects nearby candidate numbers above/below the center and announces vertical guidance via Windows SAPI TTS.
   - **Stage 1 (Alignment Hold):** Emits rhythmic beep cues (`beep.mp3`) while the candidate row stays centered for `4.5s` and aggregates OCR hypotheses across frames.
   - **Stage 2 (Confirmation):** Plays confirmation chime (`correct.mp3`) and announces the consensus candidate (repeated every `2.0s` while centered) alongside thickened light-mode and inverted dark-mode visual enhancement views for low-vision voters.

---

## Repository Structure

```text
I-VAMOS/
├── run_ivamos.py                     # CLI entrypoint
├── requirements.txt                  # Python dependencies
├── src/ivamos/
│   ├── config.py                     # VotingConfig parameters & paths
│   ├── vision.py                     # Undistortion, ROI masking, line removal, contrast views
│   ├── ocr.py                        # Offline TesserOCR & multi-frame consensus
│   ├── audio.py                      # Dual-channel Windows SAPI TTS & pygame cues
│   ├── logger.py                     # Session event, TTS, and video recording logger
│   └── app.py                        # Main 3-stage ballot reading loop
├── tools/
│   └── calibrate_camera.py           # Chessboard webcam calibration script
├── tests/
│   └── test_core.py                  # Unit tests for pure text & consensus helpers
└── assets/
    ├── audio/                        # beep.mp3, correct.mp3
    └── calibration/                  # calibration_data_manual.npz
```

---

## Setup (Windows 10/11, Offline-Ready)

1. **Install Python 3.10+** and dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. **Download Tesseract Korean traineddata (`kor.traineddata`):**  
   Place `kor.traineddata` from [tesseract-ocr/tessdata](https://github.com/tesseract-ocr/tessdata) inside a local `tessdata/` folder (or pass `--tessdata <path>`).
3. **(Optional) Recalibrate your camera:**
   ```bash
   python tools/calibrate_camera.py --camera 0 --samples 20
   ```
4. **Run I-VAMOS:**
   ```bash
   python run_ivamos.py --id P01 --camera 0 --tessdata ./tessdata
   ```
   Pass `--windowed` for non-fullscreen debugging or `--no-record` to disable `.avi` study recordings.

### Keyboard Controls
| Key | Action |
| :--- | :--- |
| `Space` | Toggle OCR on/off |
| `d` | Cycle display mode (`Debug Color` → `Light High-Contrast` → `Dark High-Contrast`) |
| `f` | Announce voting completion and pause OCR |
| `Esc` | Stop and save session logs |

---

## Citation

```bibtex
@inproceedings{kim2026ivamos,
  title     = {I-VAMOS: Independent Voting with an Accessible Multimodal Offline System for Visually Impaired Users},
  author    = {Kim, Gyeongdeok and Lim, Chungman and Jin, Gyungmin and Park, Gunhyuk},
  booktitle = {Proceedings of the 2026 CHI Conference on Human Factors in Computing Systems (CHI '26)},
  year      = {2026},
  doi       = {10.1145/3772318.3791336}
}
```
