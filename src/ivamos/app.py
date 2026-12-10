"""Main real-time voting guidance loop for I-VAMOS (CHI '26)."""

from __future__ import annotations

from collections import deque
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .audio import AudioGuidance, replace_numbers_with_korean_labels
from .config import VotingConfig
from .logger import SessionLogger
from .ocr import BallotOCR, ensemble_recent_lines, select_consensus_candidate
from .vision import (
    create_center_mask,
    invert_grayscale,
    is_text_edge_present,
    load_undistortion_maps,
    remove_lines_with_padding,
    thicken_black_text,
)


WINDOW_NAME = "I-VAMOS Offline Voting System"


def _load_font(font_path: str, font_size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype(font_path, font_size)
    except OSError:
        return ImageFont.load_default()


def run_app(config: VotingConfig) -> None:
    """Initialize camera, OCR, audio guidance, and run the 3-stage ballot loop."""
    audio = AudioGuidance(config)
    ocr = BallotOCR(config)
    logger = SessionLogger(config)
    font = _load_font(config.font_path, config.font_size)

    cap = cv2.VideoCapture(config.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)
    print(f"[I-VAMOS] Reported camera FPS: {cap.get(cv2.CAP_PROP_FPS)}")

    mapx, mapy = load_undistortion_maps(
        config.calibration_file, (config.frame_width, config.frame_height)
    )
    big_center_mask = create_center_mask(
        config.frame_width,
        config.frame_height,
        config.big_center_width_ratio,
        config.big_center_height_ratio,
    )
    white_background = (
        np.ones((config.frame_height, config.frame_width, 3), dtype=np.uint8) * 255
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    if config.fullscreen:
        cv2.setWindowProperty(
            WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )

    audio.speak_candidate_async("오씨알 시스템이 시작되었습니다.")
    time.sleep(1.5)

    # State machine variables
    ocr_enabled = True
    display_mode = 0  # 0: debug color view, 1: light high-contrast, 2: dark high-contrast
    stage = 0
    frame_number = 0
    measured_fps = float(config.video_fps)
    prev_frame_time = time.time()

    center_hold_duration = 0.0
    missed_frames_stage1 = 0
    missed_frames_stage2 = 0
    symbol_missed_top = 0
    symbol_missed_bottom = 0
    last_tts_time = 0.0
    tts_text = ""

    top_info: Optional[Dict[str, Any]] = None
    bottom_info: Optional[Dict[str, Any]] = None
    recent_center_frames: Deque[List[Dict[str, Any]]] = deque()
    recent_frames: Deque[Tuple[int, List[Dict[str, Any]]]] = deque(
        maxlen=config.num_frames_to_check
    )

    logger.log_event(frame_number, measured_fps, "System started")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame_number += 1
            orig = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            orig = cv2.remap(orig, mapx, mapy, interpolation=cv2.INTER_LINEAR)
            orig = orig * big_center_mask + white_background * (1 - big_center_mask)

            img_pil = Image.fromarray(orig)
            draw = ImageDraw.Draw(img_pil)

            roi = orig[
                config.rect_y : config.rect_y + config.rect_h,
                config.rect_x : config.rect_x + config.rect_w,
            ]
            roi_height, roi_width = roi.shape[:2]

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            _, bin_roi = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
            )
            removed_bin, removed_lines = remove_lines_with_padding(bin_roi)

            if ocr_enabled:
                text_exists, _ = is_text_edge_present(gray, config.edge_ratio_threshold)
                ocr_results: List[Dict[str, Any]] = []
                if text_exists:
                    ocr_results = ocr.recognize_roi_lines(
                        removed_bin, roi_width, roi_height
                    )
                center_triggered = len(ocr_results) > 0

                now = time.time()
                delta_time = now - prev_frame_time
                measured_fps = 1.0 / delta_time if delta_time > 0 else 0.0
                prev_frame_time = now

                # Stage 0: guide voter toward a candidate row using adjacent candidate numbers
                if stage == 0:
                    if center_triggered:
                        logger.log_event(frame_number, measured_fps, "Stage 0 -> 1")
                        stage = 1
                        missed_frames_stage1 = 0
                        center_hold_duration = 0.0
                        recent_center_frames.clear()
                        symbol_missed_top = 0
                        symbol_missed_bottom = 0
                        top_info = None
                        bottom_info = None
                    else:
                        check_bottom = symbol_missed_top >= config.symbol_miss_limit
                        top_info, bottom_info = ocr.detect_candidate_numbers(
                            orig, check_bottom=check_bottom
                        )
                        if top_info:
                            symbol_missed_top = 0
                            symbol_missed_bottom = 0
                            label = replace_numbers_with_korean_labels(top_info["text"])
                            audio.speak_symbol_async(f".상단에 기호 {label}이 있습니다.")
                        elif bottom_info:
                            symbol_missed_top = 0
                            symbol_missed_bottom = 0
                            label = replace_numbers_with_korean_labels(
                                bottom_info["text"]
                            )
                            audio.speak_symbol_async(f".하단에 기호 {label}이 있습니다.")
                        else:
                            if symbol_missed_top < config.symbol_miss_limit:
                                symbol_missed_top += 1
                                logger.log_event(
                                    frame_number,
                                    measured_fps,
                                    f"Top number not detected: {symbol_missed_top}",
                                )
                            elif symbol_missed_bottom < config.symbol_miss_limit:
                                symbol_missed_bottom += 1
                                logger.log_event(
                                    frame_number,
                                    measured_fps,
                                    f"Top and bottom number not detected: {symbol_missed_bottom}",
                                )
                            else:
                                logger.log_event(
                                    frame_number,
                                    measured_fps,
                                    "Top and bottom number not detected: >= limit",
                                )
                                symbol_missed_top = 0
                                symbol_missed_bottom = 0
                                audio.speak_symbol_async(
                                    "기호 번호를 인식하지 못했습니다. 종이를 조금만 위아래로 조정해보세요.",
                                    nothing=True,
                                )

                # Stage 1: hold candidate centered with beep cues & accumulate OCR frames
                elif stage == 1:
                    if center_triggered:
                        audio.play_beep_async()
                        missed_frames_stage1 = 0
                        center_hold_duration += delta_time
                        recent_center_frames.append(list(ocr_results))

                        if center_hold_duration > config.center_hold_time:
                            ts = logger.log_event(
                                frame_number, measured_fps, "Stage 1 -> 2"
                            )
                            stage = 2
                            audio.play_correct_async()

                            raw_best, all_texts, cleaned, conf_summary = (
                                select_consensus_candidate(recent_center_frames)
                            )
                            tts_text = replace_numbers_with_korean_labels(raw_best)
                            logger.log_tts(
                                ts,
                                frame_number,
                                all_texts,
                                cleaned,
                                conf_summary,
                                tts_text,
                            )
                            logger.log_event(
                                frame_number,
                                measured_fps,
                                "(Stage 2) Candidate announced",
                            )
                            audio.speak_candidate_async(tts_text)
                            last_tts_time = now
                    else:
                        missed_frames_stage1 += 1
                        logger.log_event(
                            frame_number,
                            measured_fps,
                            f"(Stage 1) Center missed: {missed_frames_stage1}",
                        )
                        if missed_frames_stage1 > config.tolerance_frames_stage1:
                            logger.log_event(
                                frame_number, measured_fps, "Stage 1 -> 0"
                            )
                            center_hold_duration = 0.0
                            recent_center_frames.clear()
                            missed_frames_stage1 = 0
                            stage = 0

                # Stage 2: lock on confirmed candidate & repeat TTS until paper moves
                elif stage == 2:
                    if center_triggered:
                        missed_frames_stage2 = 0
                        if now - last_tts_time > config.tts_repeat_interval:
                            logger.log_event(
                                frame_number,
                                measured_fps,
                                "(Stage 2) Candidate repeated",
                            )
                            audio.speak_candidate_async(tts_text)
                            last_tts_time = now
                    else:
                        missed_frames_stage2 += 1
                        logger.log_event(
                            frame_number,
                            measured_fps,
                            f"(Stage 2) Center missed: {missed_frames_stage2}",
                        )
                        if missed_frames_stage2 > config.tolerance_frames_stage2:
                            logger.log_event(
                                frame_number, measured_fps, "Stage 2 -> 0"
                            )
                            stage = 0
                            center_hold_duration = 0.0
                            recent_center_frames.clear()
                            tts_text = ""
                            last_tts_time = 0.0
                            missed_frames_stage2 = 0

                # Multi-frame overlay ensemble
                recent_frames.append((frame_number, ocr_results))
                if len(recent_frames) == config.num_frames_to_check:
                    final_lines = ensemble_recent_lines(
                        recent_frames, config.same_line_threshold
                    )
                    for line in final_lines:
                        x, y, w, h = line["bbox"]
                        x_i, y_i = int(x) + config.rect_x, int(y) + config.rect_y
                        w_i, h_i = int(w), int(h)
                        if center_triggered:
                            draw.rectangle(
                                [(x_i, y_i), (x_i + w_i, y_i + h_i)],
                                outline=(0, 255, 0),
                                width=2,
                            )
                            draw.text(
                                (10, 115),
                                f"인식된 글자: {line['text']}",
                                font=font,
                                fill=(0, 0, 0),
                            )

                draw.text((10, 65), f"Stage: {stage}", font=font, fill=(0, 0, 0))
                if center_triggered:
                    draw.text(
                        (10, 90),
                        f"라인 수: {len(ocr_results)}",
                        font=font,
                        fill=(0, 0, 0),
                    )

            focus_label = (
                "Auto Focus"
                if config.current_focus_mode == config.af_mode_auto_continuous
                else f"Manual: {config.manual_focus_position:.1f}"
            )
            draw.text((10, 5), focus_label, font=font, fill=(255, 255, 0))
            draw.text(
                (10, 35),
                f"OCR: {'ON' if ocr_enabled else 'OFF'}",
                font=font,
                fill=(0, 255, 255),
            )
            draw.text(
                (460, 35), f"FPS: {measured_fps:.2f}", font=font, fill=(0, 255, 255)
            )

            result_img = np.array(img_pil)

            if ocr_enabled:
                for kind in ("vertical", "horizontal"):
                    for x1, y1, x2, y2 in removed_lines[kind]:
                        cv2.line(
                            result_img,
                            (
                                int(x1 / config.scale_factor + config.rect_x),
                                int(y1 / config.scale_factor + config.rect_y),
                            ),
                            (
                                int(x2 / config.scale_factor + config.rect_x),
                                int(y2 / config.scale_factor + config.rect_y),
                            ),
                            (0, 0, 255),
                            2,
                        )
                if top_info:
                    x, y, w, h = top_info["bbox"]
                    x += config.cand_padding_x
                    y += config.cand_padding_y
                    cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 1)
                    cv2.putText(
                        result_img,
                        top_info["text"],
                        (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        1,
                    )
                if bottom_info:
                    x, y, w, h = bottom_info["bbox"]
                    x += config.cand_padding_x
                    y += config.rect_y + config.rect_h
                    cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 1)
                    cv2.putText(
                        result_img,
                        bottom_info["text"],
                        (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        1,
                    )

            cv2.rectangle(
                result_img,
                (config.rect_x, config.rect_y),
                (config.rect_x + config.rect_w, config.rect_y + config.rect_h),
                (255, 0, 0),
                2,
            )

            # High-contrast visual enhancement views for low-vision voters
            light_img = thicken_black_text(removed_bin)
            dark_img = invert_grayscale(light_img)
            logger.write_frames(
                result_img,
                cv2.cvtColor(light_img, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(dark_img, cv2.COLOR_GRAY2BGR),
            )

            if display_mode == 0:
                cv2.imshow(WINDOW_NAME, result_img)
            elif display_mode == 1:
                cv2.imshow(WINDOW_NAME, light_img)
            else:
                cv2.imshow(WINDOW_NAME, dark_img)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # Esc
                break
            elif key == ord(" "):
                ocr_enabled = not ocr_enabled
                status_text = "OCR 켜짐" if ocr_enabled else "OCR 꺼짐"
                logger.log_event(frame_number, measured_fps, status_text)
                audio.speak_candidate_async(status_text)
            elif key == ord("d"):
                display_mode = (display_mode + 1) % 3
                mode_text = ["디버그 영상", "라이트 모드", "다크 모드"][display_mode]
                logger.log_event(
                    frame_number, measured_fps, f"Display mode changed: {mode_text}"
                )
                audio.speak_candidate_async(mode_text)
            elif key == ord("f"):
                finish_text = "투표를 완료하였습니다."
                ocr_enabled = False
                logger.log_event(frame_number, measured_fps, finish_text)
                audio.speak_candidate_async(finish_text)
    finally:
        audio.speak_candidate_async("오씨알 시스템을 종료합니다.")
        logger.log_event(frame_number, measured_fps, "System shutting down")
        logger.close()
        cap.release()
        ocr.close()
        time.sleep(1.5)
        audio.close()
        cv2.destroyAllWindows()
