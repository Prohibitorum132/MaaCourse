"""Per-container scan recorder with ring buffer, size caps, retention, and zip export."""

from collections import deque
from hashlib import sha1
import json
from pathlib import Path
import re
import shutil
import subprocess
from time import monotonic, time
import zipfile

import numpy as np
from PIL import Image

from .device import ROOT, RUNTIME

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


RECORDING_MODES = ("off", "on_failure", "always")
RING_BUFFER_FRAMES = 200
MAX_DIR_FRAMES = 400
MAX_DIR_BYTES = 120 * 1024 * 1024
MAX_KEEP_RUNS = 20

_CODE_VERSION_CACHE: str | None = None


def slugify(value: str, default: str = "unknown") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned[:64] or default


def code_version() -> str:
    global _CODE_VERSION_CACHE
    if _CODE_VERSION_CACHE is not None:
        return _CODE_VERSION_CACHE
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        _CODE_VERSION_CACHE = f"{sha}-dirty" if dirty else (sha or "unknown")
    except (OSError, subprocess.SubprocessError):
        _CODE_VERSION_CACHE = "unknown"
    return _CODE_VERSION_CACHE


def course_config_sha1(course_path: str | Path | None) -> str:
    if not course_path:
        return ""
    try:
        return sha1(Path(course_path).read_bytes()).hexdigest()
    except OSError:
        return ""


def _write_png(path: Path, frame: np.ndarray) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    if cv2 is not None:
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        rgb = np.ascontiguousarray(frame[:, :, ::-1])
        Image.fromarray(rgb).save(path, format="PNG", compress_level=3)
    return path.stat().st_size


def prune_recordings(root: Path, keep_runs: int = MAX_KEEP_RUNS) -> None:
    if keep_runs < 0 or not root.is_dir():
        return
    runs = [entry for entry in root.iterdir() if entry.is_dir()]
    if len(runs) <= keep_runs:
        return
    runs.sort(key=lambda item: item.stat().st_mtime, reverse=True)
    for stale in runs[keep_runs:]:
        shutil.rmtree(stale, ignore_errors=True)


def export_recordings_zip(source_dir: Path | str, destination_zip: Path | str) -> Path:
    source = Path(source_dir).resolve()
    if not source.exists():
        raise FileNotFoundError(f"找不到录像目录：{source}")
    destination = Path(destination_zip)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        if source.is_file():
            archive.write(source, arcname=source.name)
        else:
            for item in sorted(source.rglob("*")):
                if item.is_file():
                    archive.write(item, arcname=item.relative_to(source.parent).as_posix())
    return destination


class NullRecorder:
    """No-op recorder attached to CourseNavigation by default."""

    mode = "off"
    active = False
    last_dir: Path | None = None

    def begin(self, meta: dict) -> Path | None:
        return None

    def frame(self, image) -> int | None:
        return None

    def event(self, event_type: str, **fields) -> dict | None:
        return None

    def finish(self, outcome: str, reason: str = "", *, flush: bool | None = None) -> Path | None:
        return None

    def discard(self) -> None:
        pass


class ScanRecorder:
    """Records frames and structured scan events per chapter container."""

    def __init__(
        self,
        mode: str = "on_failure",
        root: Path | str = RUNTIME / "recordings",
        *,
        max_ring: int = RING_BUFFER_FRAMES,
        max_frames: int = MAX_DIR_FRAMES,
        max_bytes: int = MAX_DIR_BYTES,
        max_runs: int = MAX_KEEP_RUNS,
    ):
        if mode not in RECORDING_MODES:
            raise ValueError(f"无效的录像模式：{mode}")
        self.mode = mode
        self.root = Path(root)
        self.max_ring = max(1, int(max_ring))
        self.max_frames = max(1, int(max_frames))
        self.max_bytes = max(1, int(max_bytes))
        self.max_runs = max(1, int(max_runs))
        self.active = False
        self.truncated = False
        self.last_dir: Path | None = None
        self._dir: Path | None = None
        self._meta: dict = {}
        self._started_at = 0.0
        self._t0 = 0.0
        self._seq = 0
        self._next_frame = 0
        self._written_frames = 0
        self._written_bytes = 0
        self._frame_id_map: dict[int, tuple[int, np.ndarray]] = {}
        self._frame_id_order: deque[int] = deque()
        self._ring: deque[tuple[int, np.ndarray]] = deque(maxlen=self.max_ring)
        self._events: list[dict] = []
        self._events_file = None
        self._pruned = False

    def _reset_session(self) -> None:
        if self._events_file is not None:
            try:
                self._events_file.close()
            except OSError:
                pass
            self._events_file = None
        self.active = False
        self.truncated = False
        self._dir = None
        self._meta = {}
        self._seq = 0
        self._next_frame = 0
        self._written_frames = 0
        self._written_bytes = 0
        self._frame_id_map.clear()
        self._frame_id_order.clear()
        self._ring.clear()
        self._events.clear()

    def _container_dir(self, meta: dict) -> Path:
        run_id = slugify(meta.get("run_id") or "run", "run")
        course_slug = slugify(meta.get("course") or "course", "course")
        chapter_id = slugify(meta.get("chapter") or "chapter", "chapter")
        container = slugify(meta.get("container") or "body", "body")
        base = self.root / run_id / course_slug / chapter_id / container
        if not base.exists():
            return base
        index = 2
        while (candidate := self.root / run_id / course_slug / chapter_id / f"{container}_{index}").exists():
            index += 1
        return candidate

    def begin(self, meta: dict) -> Path | None:
        self.discard()
        if self.mode == "off":
            return None
        if not self._pruned:
            prune_recordings(self.root, self.max_runs)
            self._pruned = True
        self._started_at = time()
        self._t0 = monotonic()
        self._meta = {
            "format": 1,
            "run_id": meta.get("run_id") or "",
            "course": meta.get("course") or "",
            "course_config_sha1": meta.get("course_config_sha1") or "",
            "chapter": meta.get("chapter") or "",
            "container": meta.get("container") or "body",
            "layout": meta.get("layout") or "",
            "app_version": meta.get("app_version"),
            "code_version": meta.get("code_version") or code_version(),
            "screen": list(meta["screen"]) if meta.get("screen") else None,
            "environment": meta.get("environment"),
            "started_at": self._started_at,
        }
        self._dir = self._container_dir(self._meta)
        self.active = True
        if self.mode == "always":
            (self._dir / "frames").mkdir(parents=True, exist_ok=True)
            self._events_file = (self._dir / "events.jsonl").open("w", encoding="utf-8")
            self._write_meta("running", "")
        return self._dir

    def _remember_frame_id(self, obj_id: int, frame_idx: int, image: np.ndarray) -> None:
        self._frame_id_map[obj_id] = (frame_idx, image)
        self._frame_id_order.append(obj_id)
        # Keep bounded live refs so Python cannot reuse id() for active recent frames while avoiding unbounded RAM.
        limit = max(32, self.max_ring)
        while len(self._frame_id_order) > limit:
            old_id = self._frame_id_order.popleft()
            self._frame_id_map.pop(old_id, None)

    def frame(self, image) -> int | None:
        if not self.active or self.mode == "off" or not isinstance(image, np.ndarray) or not image.size:
            return None
        obj_id = id(image)
        cached = self._frame_id_map.get(obj_id)
        if cached is not None and cached[1] is image:
            return cached[0]

        frame_idx = self._next_frame
        self._next_frame += 1
        self._remember_frame_id(obj_id, frame_idx, image)

        if self._meta.get("screen") is None and image.ndim >= 2:
            self._meta["screen"] = [int(image.shape[1]), int(image.shape[0])]

        if self.mode == "always":
            if not self.truncated:
                if self._written_frames >= self.max_frames or self._written_bytes >= self.max_bytes:
                    self.truncated = True
                else:
                    target = self._dir / "frames" / f"{frame_idx:06d}.png"
                    size = _write_png(target, image)
                    self._written_frames += 1
                    self._written_bytes += size
                    if self._written_bytes > self.max_bytes:
                        self.truncated = True
        else:
            if len(self._ring) == self.max_ring:
                self.truncated = True
            self._ring.append((frame_idx, image.copy()))
        return frame_idx

    def event(self, event_type: str, **fields) -> dict | None:
        if not self.active or self.mode == "off":
            return None
        self._seq += 1
        record = {
            "seq": self._seq,
            "t": round(monotonic() - self._t0, 4),
            "type": event_type,
            **fields,
        }
        if self.mode == "always" and self._events_file is not None:
            self._events_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._events_file.flush()
        else:
            self._events.append(record)
        return record

    def _write_meta(self, outcome: str, reason: str, *, ended_at: float | None = None) -> None:
        if self._dir is None:
            return
        payload = {
            **self._meta,
            "outcome": outcome,
            "reason": reason,
            "truncated": self.truncated,
            "frames": self._next_frame,
            "ended_at": ended_at,
        }
        (self._dir / "meta.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def finish(self, outcome: str, reason: str = "", *, flush: bool | None = None) -> Path | None:
        if not self.active or self.mode == "off":
            self._reset_session()
            return None
        ended_at = time()
        should_write = self.mode == "always" or (flush if flush is not None else outcome != "ok")
        if not should_write:
            self.discard()
            return None

        target_dir = self._dir
        if self.mode == "on_failure":
            frames_dir = target_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            for frame_idx, image in self._ring:
                if self._written_frames >= self.max_frames or self._written_bytes >= self.max_bytes:
                    self.truncated = True
                    break
                size = _write_png(frames_dir / f"{frame_idx:06d}.png", image)
                self._written_frames += 1
                self._written_bytes += size
                if self._written_bytes > self.max_bytes:
                    self.truncated = True
            with (target_dir / "events.jsonl").open("w", encoding="utf-8") as handle:
                for record in self._events:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        self._write_meta(outcome, reason, ended_at=ended_at)
        self.last_dir = target_dir
        self._reset_session()
        return target_dir

    def discard(self) -> None:
        self._reset_session()
