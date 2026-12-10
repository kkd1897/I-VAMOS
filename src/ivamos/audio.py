"""Auditory guidance (Windows SAPI dual-channel TTS + pygame sound cues)."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Optional

from .config import VotingConfig


_NUM_TO_KOREAN = {
    "10": "십번",
    "1": "일번",
    "2": "이번",
    "3": "삼번",
    "4": "사번",
    "5": "오번",
    "6": "육번",
    "7": "칠번",
    "8": "팔번",
    "9": "구번",
}


def replace_numbers_with_korean_labels(text: str) -> str:
    """Convert candidate numbers 1-10 into clear Korean spoken labels (e.g., '1' -> '일번')."""
    result = re.sub(
        r"(?<!\d)(10)(?=[가-힣A-Za-z])?",
        lambda m: _NUM_TO_KOREAN[m.group(1)],
        text,
    )
    for num in map(str, range(1, 10)):
        pattern = rf"(?<!\d)({num})(?=[가-힣A-Za-z])?"
        result = re.sub(pattern, lambda m: _NUM_TO_KOREAN[m.group(1)], result)
    return result


class AudioGuidance:
    """Manages non-overlapping beep/confirmation tones and dual-channel SAPI TTS."""

    def __init__(self, config: VotingConfig) -> None:
        import pygame
        import pythoncom
        import win32com.client

        self._pythoncom = pythoncom
        self._win32com = win32com
        self._pygame = pygame

        pygame.mixer.init()
        self.beep_sound = self._load_sound(config.beep_sound_file)
        self.correct_sound = self._load_sound(config.correct_sound_file)

        self.symbol_voice = self._create_voice()
        self.candidate_voice = self._create_voice()

        self.symbol_event = threading.Event()
        self.candidate_event = threading.Event()
        self.beep_event = threading.Event()
        self.correct_event = threading.Event()
        self.prev_no_symbol = True

    def _load_sound(self, path: Path):
        if not path.exists():
            raise FileNotFoundError(f"Audio asset not found: {path}")
        return self._pygame.mixer.Sound(str(path))

    def _create_voice(self):
        self._pythoncom.CoInitialize()
        return self._win32com.client.Dispatch("SAPI.SpVoice")

    def play_beep_async(self) -> None:
        threading.Thread(target=self.play_beep, daemon=True).start()

    def play_correct_async(self) -> None:
        threading.Thread(target=self.play_correct, daemon=True).start()

    def speak_symbol_async(self, text: str, nothing: bool = False) -> None:
        threading.Thread(
            target=self.speak_symbol, args=(text, nothing), daemon=True
        ).start()

    def speak_candidate_async(self, text: str) -> None:
        threading.Thread(target=self.speak_candidate, args=(text,), daemon=True).start()

    def play_beep(self) -> None:
        self.stop_symbol()
        if self.beep_event.is_set():
            return
        self.beep_event.set()
        try:
            self.beep_sound.play()
            while self._pygame.mixer.get_busy():
                time.sleep(0.05)
        finally:
            self.beep_event.clear()

    def play_correct(self) -> None:
        self.stop_symbol()
        if self.correct_event.is_set():
            return
        self.correct_event.set()
        try:
            self.correct_sound.play()
            while self._pygame.mixer.get_busy():
                time.sleep(0.05)
        finally:
            self.correct_event.clear()

    def speak_symbol(self, text: str, nothing: bool = False) -> None:
        if self.candidate_event.is_set():
            return
        if not nothing and self.prev_no_symbol:
            self.stop_symbol()
        elif self.symbol_event.is_set():
            return

        if self.symbol_voice.Status.RunningState != 1:
            return

        self.symbol_event.set()
        try:
            self.symbol_voice.Speak(text, 1)
            while self.symbol_voice.Status.RunningState != 1:
                time.sleep(0.05)
        finally:
            self.symbol_event.clear()
            self.prev_no_symbol = nothing

    def speak_candidate(self, text: str) -> None:
        self.stop_symbol()
        if self.candidate_event.is_set():
            return
        if self.candidate_voice.Status.RunningState != 1:
            return

        self.candidate_event.set()
        try:
            self.candidate_voice.Speak(text, 1)
            while self.candidate_voice.Status.RunningState != 1:
                time.sleep(0.05)
        finally:
            self.candidate_event.clear()

    def stop_symbol(self, timeout: float = 1.0) -> None:
        if self.symbol_event.is_set() and self.symbol_voice.Status.RunningState != 1:
            try:
                self.symbol_voice.Speak("", 2)
            except Exception as exc:
                print(f"[AudioGuidance] Failed to interrupt symbol TTS: {exc}")

        deadline = time.time() + timeout
        while self.symbol_event.is_set() and time.time() < deadline:
            time.sleep(0.02)

    def close(self) -> None:
        try:
            self._pygame.mixer.quit()
        except Exception:
            pass
