import re
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

import numpy as np
from PIL import Image

from .device import RESOURCES


PLAYER_ACTIVITY = ".CoursePlayerWithNoteActivity"
TIME_PATTERN = r"^\d{1,2}:\d{2}(:\d{2})?$"
OCR_TIME_PATTERN = r"^[*· ]*\d{1,2}:\d{2}(:\d{2})?[ ]*$"
PROBE_INTERVAL = 10
CONTROL_VISIBLE_SECONDS = 4


class Playback(StrEnum):
    INITIALIZING = "initializing"
    PLAYING = "playing"
    PAUSED = "paused"
    BUFFERING = "buffering"
    ENDED = "ended"
    INTERRUPTED = "interrupted"
    ERROR = "error"
    UNKNOWN = "unknown"
    LEFT = "left"


class Controls(StrEnum):
    VISIBLE = "visible"
    HIDDEN = "hidden"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Observation:
    state: Playback
    controls: Controls = Controls.UNKNOWN
    position: int | None = None
    duration: int | None = None
    advanced: bool = False
    motion: bool = False
    end_hint: bool = False
    audio_active: bool = False

    @property
    def has_timing(self):
        return self.position is not None and self.duration is not None

    @property
    def buffering(self):
        return self.state in {Playback.INITIALIZING, Playback.BUFFERING}


@lru_cache(maxsize=1)
def fullscreen_glyph():
    with Image.open(RESOURCES / "image" / "chaoxing" / "player_fullscreen.png") as template:
        return np.asarray(template.convert("RGB")).min(axis=2) > 220


def has_fullscreen_glyph(frame, match):
    x, y, width, height = match.box
    glyph = fullscreen_glyph()
    if glyph.shape != (height, width):
        return False
    # The masked template scores bright backgrounds highly. Check that the
    # white pixels form the actual arrows against the dimmed video.
    bright = frame[y:y + height, x:x + width].min(axis=2) > 220
    return (bright.shape == glyph.shape and np.mean(bright[glyph]) >= 0.85
            and np.mean(bright[~glyph]) <= 0.25)


def parse_time(text):
    if not text or not re.fullmatch(TIME_PATTERN, text):
        return None
    parts = [int(part) for part in text.split(":")]
    if any(part >= 60 for part in parts[1:]):
        return None
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part
    return seconds


def format_time(seconds):
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def estimated_position(position, duration, age):
    return min(duration - 1, position + max(0, int(age)))


class PlayerMonitor:
    def __init__(self, navigation, *, started=False):
        self.nav = navigation
        self.last_timing = None
        self.last_position = None
        self.duration = None
        self.previous_image = None
        self.previous_controls = Controls.UNKNOWN
        self.has_played = started
        self.moving_samples = 0
        self.pending_dialog = None

    @staticmethod
    def scrubber(frame):
        width = frame.shape[1]
        left, right = round(width * 0.11), round(width * 0.77)
        top, bottom = round(width * 0.47), round(width * 0.56)
        white = frame[top:bottom, left:right].min(axis=2) > 222
        radius = round(width * 0.019)
        margin = radius + 4
        if min(white.shape) <= 2 * margin or radius < 3:
            return None
        y, x = np.ogrid[-margin:margin + 1, -margin:margin + 1]
        distance = np.hypot(x, y)
        inner = distance <= radius * 0.92
        edge = (distance >= radius * 1.02) & (distance <= margin) & (np.abs(y) > radius * 0.37)
        patches = np.lib.stride_tricks.sliding_window_view(white, (2 * margin + 1, 2 * margin + 1))
        fill = patches[..., inner].mean(axis=-1)
        outside = patches[..., edge].mean(axis=-1)
        scores = np.where((fill >= 0.90) & (outside < 0.30), fill - outside, 0)
        row, col = np.unravel_index(scores.argmax(), scores.shape)
        if scores[row, col] > 0:
            return left + int(col) + margin, top + int(row) + margin
        return None

    def timer(self, frame, *, duration):
        height, width = frame.shape[:2]
        # Timer widgets sit just above the bottom edge of the portrait video.
        bottom = min(height, round(width * 0.546))
        top = max(0, bottom - round(width * 0.054))
        left, right = ((0.764, 0.897) if duration else (0.008, 0.137))
        crop = np.ascontiguousarray(frame[top:bottom, round(left * width):round(right * width)])
        text = self.nav.device.read_text(crop, OCR_TIME_PATTERN)
        return parse_time(text.lstrip("*· ").rstrip() if text else None)

    @staticmethod
    def brightness(frame, x, y):
        return float(np.mean(frame[y - 2:y + 3, x - 2:x + 3].min(axis=2)))

    def pause_icon(self, frame):
        match = self.nav.common_best(frame, "player_pause")
        if not match:
            return False
        x, y = match.center
        middle = self.brightness(frame, x, y)
        outside = min(self.brightness(frame, x - 14, y), self.brightness(frame, x + 14, y))
        return outside > 215 and outside - middle > 14

    def play_icon(self, frame):
        match = self.nav.common_best(frame, "player_play")
        if not match:
            return False
        x, y = match.center
        inside = min(self.brightness(frame, x - 10, y), self.brightness(frame, x + 7, y))
        outside = self.brightness(frame, x + 22, y - 11)
        return inside > 215 and inside - outside > 14

    @staticmethod
    def spinner(frame):
        width = frame.shape[1]
        x, y = width // 2, round(width * 0.292)
        radius = round(width * 0.050)
        patch = frame[y - radius:y + radius + 1, x - radius:x + radius + 1]
        if patch.shape[:2] != (2 * radius + 1, 2 * radius + 1):
            return False
        blue, green, red = patch.transpose(2, 0, 1).astype(np.int16)
        distances = np.hypot(*np.ogrid[-radius:radius + 1, -radius:radius + 1])
        cyan = (blue > 130) & (green > 80) & (green - red > 45) & (blue - red > 80)
        ring = (distances > 0.57 * radius) & (distances < 0.94 * radius)
        middle = distances < 0.52 * radius
        return np.mean(cyan[ring]) > 0.16 and np.mean(cyan[middle]) < 0.12

    def observe(self, frame, activity):
        in_player = bool(activity and activity.endswith(self.nav.player_activity))
        if frame.shape[0] <= frame.shape[1]:
            self.pending_dialog = None
            self.last_timing = None
            self.previous_image = None
            self.moving_samples = 0
            return Observation(Playback.UNKNOWN)
        in_app = in_player or bool(activity and activity.startswith(f"{self.nav.app_package}/"))
        previous_dialog, self.pending_dialog = self.pending_dialog, self.nav.video_load_error(frame) if in_app else None
        if self.pending_dialog:
            self.previous_image = None
            self.moving_samples = 0
            self.last_timing = None
            return Observation(Playback.ERROR if self.pending_dialog == previous_dialog else Playback.INTERRUPTED)
        if not in_player:
            self.last_timing = None
            self.previous_image = None
            self.moving_samples = 0
            return Observation(Playback.LEFT if activity else Playback.UNKNOWN)

        width = frame.shape[1]
        lower = frame[frame.shape[0] // 2::12, ::12].max(axis=2)
        if np.mean(lower < 40) < 0.90:
            self.previous_image = None
            self.moving_samples = 0
            self.last_timing = None
            return Observation(Playback.INTERRUPTED)

        visible = bool(self.nav.player_controls(frame))
        controls = Controls.VISIBLE if visible else Controls.HIDDEN
        signals = self.nav.playback_signals() if hasattr(self.nav, "playback_signals") else None
        if not isinstance(signals, dict):
            signals = None
        audio_active = bool(signals and signals.get("audio_active"))
        media_state = signals.get("media_state") if signals else None
        system_playing = audio_active or media_state == "playing"

        if media_state == "buffering" or (self.spinner(frame) and not system_playing):
            self.previous_image = None
            self.moving_samples = 0
            self.last_timing = None
            return Observation(Playback.BUFFERING if self.has_played else Playback.INITIALIZING, controls)
        top, left = round(width * 0.105), round(width * 0.11)
        image = frame[top:round(width * 0.47):6, left:round(width * 0.89):6].astype(np.int16)
        if visible:
            # Avoid mistaking a change of the central icon for a moving picture.
            y0, y1 = (round((width * edge - top) / 6) for edge in (0.23, 0.35))
            x0, x1 = (round((width * edge - left) / 6) for edge in (0.43, 0.57))
            image[y0:y1, x0:x1] = 0
        previous, self.previous_image = self.previous_image, image
        moving = (previous is not None and controls == self.previous_controls and previous.shape == image.shape
                  and image.size and np.mean(np.max(np.abs(image - previous), axis=2) > 12) >= 0.008)
        self.previous_controls = controls
        self.moving_samples = self.moving_samples + 1 if moving else 0
        motion = self.moving_samples >= 2
        if not visible:
            self.last_timing = None
            if motion or system_playing:
                self.has_played = True
                return Observation(Playback.PLAYING, controls, motion=True, audio_active=audio_active)
            return Observation(Playback.UNKNOWN, controls)

        position = self.timer(frame, duration=False)
        if position is None and signals and isinstance(signals.get("position_sec"), int):
            position = signals["position_sec"]
        play = self.play_icon(frame)
        # Re-read the total at the end so that an earlier OCR estimate cannot verify completion.
        duration = self.duration
        if play or duration is None or position == duration:
            duration = self.timer(frame, duration=True)
        if duration == 0:
            self.last_timing = None
            return Observation(Playback.INITIALIZING, controls)
        if duration is not None and position is not None and position > duration:
            self.duration = None
            self.last_timing = None
            return Observation(Playback.UNKNOWN, controls)
        if duration is not None:
            self.duration = duration
        prior = self.last_timing
        prior_position = self.last_position
        self.last_timing = (position, duration) if position is not None and duration is not None else None
        advanced = position is not None and self.last_position is not None and position > self.last_position
        if position is not None:
            self.last_position = position

        if duration is not None and position == duration and prior == (position, duration) and not motion and not system_playing:
            state = Playback.ENDED
        elif advanced or motion or (system_playing and not play):
            state = Playback.PLAYING
            self.has_played = True
        elif play and (position is None or position != duration):
            state = Playback.PAUSED
        elif self.pause_icon(frame):
            state = Playback.PLAYING
        else:
            state = Playback.UNKNOWN
        end_hint = False
        if state == Playback.PAUSED and not advanced and not motion:
            # A previous near-end timer can bridge an occasional OCR miss while the play icon stays visible.
            end_position = position if position is not None else prior_position
            end_total = duration if duration is not None else self.duration
            end_hint = end_position is not None and end_total is not None and 0 <= end_total - end_position <= 2
            if not end_hint and self.has_played and position is None:
                thumb = self.scrubber(frame)
                end_hint = thumb is not None and thumb[0] >= width * .737
        return Observation(state, controls, position, duration, advanced, motion, end_hint)
