"""Offline recording replay device for scan termination and regression testing."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


class OutOfTrace(RuntimeError):
    """Raised when the algorithm under test requests more swipes than exist in the recording."""


def _load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


class ReplayDevice:
    """Replays recorded swipe after_frames in order and tracks gesture divergences."""

    def __init__(self, recording_dir: Path | str, *, recognizer=None):
        self.root = Path(recording_dir)
        self.meta = json.loads((self.root / "meta.json").read_text(encoding="utf-8"))
        events_path = self.root / "events.jsonl"
        self.events = [
            json.loads(line)
            for line in events_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.swipes = [ev for ev in self.events if ev.get("type") == "swipe" and ev.get("after_frame") is not None]
        self._frame_cache: dict[int, np.ndarray] = {}
        self.address = "replay-device"
        self.recognizer = recognizer
        self.swipe_index = 0
        self.divergences: list[dict] = []
        self.clicks: list[tuple[int, int]] = []
        self.backs = 0

        initial_id = self._initial_frame_id()
        self.current_frame_id = initial_id
        self._current = self.load_frame(initial_id)

    def _initial_frame_id(self) -> int:
        for ev in self.events:
            if ev.get("type") in {"capture", "viewport"} and ev.get("frame") is not None:
                return int(ev["frame"])
        frames = sorted((self.root / "frames").glob("*.png"))
        if not frames:
            raise FileNotFoundError(f"录像目录缺少帧图片：{self.root}")
        return int(frames[0].stem)

    def load_frame(self, frame_id: int) -> np.ndarray:
        if frame_id not in self._frame_cache:
            path = self.root / "frames" / f"{frame_id:06d}.png"
            if not path.is_file():
                raise OutOfTrace(f"录像缺少第 {frame_id} 帧：{path.name}")
            self._frame_cache[frame_id] = _load_bgr(path)
        return self._frame_cache[frame_id]

    def screenshot(self, dispatch=None) -> np.ndarray:
        return self._current

    def scroll(self, frame, *, start=0.84, end=0.44, lane=0.50, axis="vertical", dispatch=None, **_kwargs):
        if self.swipe_index >= len(self.swipes):
            raise OutOfTrace(f"请求第 {self.swipe_index + 1} 次滑动，但录像仅包含 {len(self.swipes)} 次滑动")
        rec = self.swipes[self.swipe_index]
        self.swipe_index += 1
        rec_start = float(rec.get("start", 0.84))
        rec_end = float(rec.get("end", 0.44))
        rec_lane = float(rec.get("lane", 0.50))
        rec_axis = rec.get("axis", "vertical")
        if (
            abs(float(start) - rec_start) > 0.03
            or abs(float(end) - rec_end) > 0.03
            or abs(float(lane) - rec_lane) > 0.05
            or axis != rec_axis
        ):
            self.divergences.append({
                "step": self.swipe_index - 1,
                "expected": {"start": rec_start, "end": rec_end, "lane": rec_lane, "axis": rec_axis},
                "actual": {"start": float(start), "end": float(end), "lane": float(lane), "axis": axis},
            })
        self.current_frame_id = int(rec["after_frame"])
        self._current = self.load_frame(self.current_frame_id)

    def click(self, point, dispatch=None):
        self.clicks.append((int(point[0]), int(point[1])))

    def esc(self, dispatch=None):
        self.backs += 1

    def foreground_activity(self, dispatch=None):
        return "com.chaoxing.mobile/.ChapterDetailActivity"

    def foreground_package(self, dispatch=None):
        return "com.chaoxing.mobile"

    def network_state(self, dispatch=None):
        return "validated_default_network"

    def package_version(self, package, dispatch=None):
        return self.meta.get("app_version") or "6.3.7"

    def match(self, frame, template, area, threshold, **kwargs):
        if self.recognizer is not None:
            return self.recognizer.match(frame, template, area, threshold, **kwargs)
        return []

    def match_templates(self, frame, templates, area, thresholds, **kwargs):
        if self.recognizer is not None:
            return self.recognizer.match_templates(frame, templates, area, thresholds, **kwargs)
        return []

    def recognize(self, frame, kind, params, label):
        if self.recognizer is not None:
            return self.recognizer.recognize(frame, kind, params, label)
        return []
