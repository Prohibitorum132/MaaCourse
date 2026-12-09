"""Viewport displacement validation, fingerprinting, scan budgets, and termination tracking."""

from dataclasses import dataclass
from statistics import median
from time import monotonic

import numpy as np

from .device import pixel_roi
from .layout_runtime import LayoutRuntime
from .progress import ReviewRequired
from .scan_recorder import NullRecorder


DEFAULT_BUDGET_FRAMES = 60
DEFAULT_CONTAINER_SECONDS = 180.0
DEFAULT_CHAPTER_SECONDS = 480.0
DEFAULT_TOP_SWIPES = 20
DEFAULT_FAST_FORWARD_STEPS = 80
MAX_BUDGET_MULTIPLIER = 3

RATIO_INITIAL_MIN = 0.45
RATIO_INITIAL_MAX = 1.75
RATIO_MEDIAN_LOW = 0.60
RATIO_MEDIAN_HIGH = 1.40

FINGERPRINT_MEAN_THRESHOLD = 3.0
FINGERPRINT_P99_THRESHOLD = 40.0


class ScanBudgetExceeded(ReviewRequired):
    """Raised when a chapter or container scan exceeds its frame, time, or cycle budget."""

    category = "scan_budget"
    history_state = "needs_review"


@dataclass(frozen=True)
class ScanBudget:
    frames: int = DEFAULT_BUDGET_FRAMES
    container_seconds: float = DEFAULT_CONTAINER_SECONDS
    chapter_seconds: float = DEFAULT_CHAPTER_SECONDS
    top_swipes: int = DEFAULT_TOP_SWIPES
    fast_forward_steps: int = DEFAULT_FAST_FORWARD_STEPS

    @classmethod
    def from_course(cls, course) -> "ScanBudget":
        if not isinstance(course, dict):
            return cls()
        raw = course.get("scan_budget")
        if not isinstance(raw, dict):
            return cls()
        defaults = cls()

        def pick(key, default, cast):
            if key not in raw:
                return default
            value = cast(raw[key])
            limit = cast(default * MAX_BUDGET_MULTIPLIER)
            if value <= 0 or value > limit:
                raise ValueError(f"scan_budget.{key} 必须在 1–{limit} 之间")
            return value

        return cls(
            frames=pick("frames", defaults.frames, int),
            container_seconds=pick("container_seconds", defaults.container_seconds, float),
            chapter_seconds=pick("chapter_seconds", defaults.chapter_seconds, float),
            top_swipes=pick("top_swipes", defaults.top_swipes, int),
            fast_forward_steps=pick("fast_forward_steps", defaults.fast_forward_steps, int),
        )


def validate_scan_budget(course) -> dict | None:
    if not isinstance(course, dict) or "scan_budget" not in course:
        return None
    raw = course["scan_budget"]
    allowed = {"frames", "container_seconds", "chapter_seconds", "top_swipes", "fast_forward_steps"}
    if not isinstance(raw, dict) or set(raw) - allowed:
        raise ValueError("scan_budget 包含不支持的配置项")
    for key, value in raw.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"scan_budget.{key} 必须为数字")
    ScanBudget.from_course(course)
    return dict(raw)


@dataclass(frozen=True)
class ShiftResult:
    value: int | None
    accepted: bool
    method: str
    reject_reason: str | None = None
    raw_value: int | None = None


def dynamic_masks(frame, blocks=(), *, banner_ratio: float = 0.0) -> list[tuple[int, int, int, int]]:
    """Build pixel boxes (x0, y0, x1, y1) for dynamic areas to exclude from fingerprints."""
    if not isinstance(frame, np.ndarray) or frame.ndim < 2:
        return []
    height, width = frame.shape[:2]
    masks: list[tuple[int, int, int, int]] = []
    if banner_ratio > 0:
        masks.append((0, 0, width, round(height * banner_ratio)))
    # Exclude right-edge scrollbar column
    sb_width = max(12, round(width * 0.028))
    masks.append((width - sb_width, 0, width, height))
    # Exclude floating circular blue FAB (e.g. "写笔记") in the lower-right corner when present
    if frame.ndim == 3 and frame.shape[2] >= 3:
        fx0, fy0 = round(width * 0.76), round(height * 0.66)
        fx1, fy1 = round(width * 0.98), round(height * 0.90)
        patch = frame[fy0:fy1, fx0:fx1].astype(np.int16)
        if patch.size:
            b, g, r = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
            fab = (b >= 180) & (g >= 120) & (b - r >= 90)
            if fab.mean() >= 0.08:
                ys, xs = np.nonzero(fab)
                pad = max(6, round(width * 0.015))
                masks.append((
                    max(0, fx0 + int(xs.min()) - pad),
                    max(0, fy0 + int(ys.min()) - pad),
                    min(width, fx0 + int(xs.max()) + pad),
                    min(height, fy0 + int(ys.max()) + pad),
                ))
    for block in blocks:
        poster = getattr(block, "poster_span", None)
        if getattr(block, "kind", None) == "video" and poster:
            y0, y1 = int(poster[0]), int(poster[1])
            masks.append((0, max(0, y0), width, min(height, y1)))
    return masks


def compute_fingerprint(frame, area, *, masks=()) -> np.ndarray | None:
    """Compute a 16-level quantized, 8x downsampled grayscale fingerprint of the body area."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or not frame.size:
        return None
    x, y, w, h = pixel_roi(frame, area)
    if w < 16 or h < 16:
        return None
    crop = frame[y:y + h, x:x + w]
    gray = (
        0.114 * crop[:, :, 0].astype(np.float32)
        + 0.587 * crop[:, :, 1].astype(np.float32)
        + 0.299 * crop[:, :, 2].astype(np.float32)
    ).astype(np.uint8)

    # Always mask rightmost scrollbar strip inside the body crop
    sb = max(8, round(w * 0.025))
    gray[:, max(0, w - sb):] = 0
    for mx0, my0, mx1, my1 in masks:
        lx0 = max(0, int(mx0) - x)
        ly0 = max(0, int(my0) - y)
        lx1 = min(w, int(mx1) - x)
        ly1 = min(h, int(my1) - y)
        if lx1 > lx0 and ly1 > ly0:
            gray[ly0:ly1, lx0:lx1] = 0

    # Downsample by 8x via block averaging for stability against 1-2px jitter
    dh, dw = h // 8, w // 8
    if dh < 2 or dw < 2:
        small = gray[::8, ::8]
    else:
        small = gray[:dh * 8, :dw * 8].reshape(dh, 8, dw, 8).mean(axis=(1, 3)).astype(np.uint8)
    # Quantize to 16 levels in 0..255 scale
    return ((small >> 4) << 4).astype(np.uint8)


def fingerprints_same(first: np.ndarray | None, second: np.ndarray | None) -> bool:
    if first is None or second is None or first.shape != second.shape or not first.size:
        return False
    diff = np.abs(first.astype(np.int16) - second.astype(np.int16))
    return bool(float(diff.mean()) <= FINGERPRINT_MEAN_THRESHOLD and float(np.percentile(diff, 99)) <= FINGERPRINT_P99_THRESHOLD)


class ViewportTracker:
    """Tracks viewport offset, ratio validation, fingerprints, cycle detection, and scan budgets."""

    def __init__(
        self,
        area,
        frame_height: int,
        *,
        budget: ScanBudget | None = None,
        recorder=None,
        clock=monotonic,
        chapter_started_at: float | None = None,
    ):
        self.area = area
        self.frame_height = int(frame_height) if frame_height else 1280
        self.budget = budget if budget is not None else ScanBudget()
        self.recorder = recorder if recorder is not None else NullRecorder()
        self.clock = clock
        self.started_at = float(clock())
        self.chapter_started_at = float(chapter_started_at) if chapter_started_at is not None else self.started_at
        self.offset = 0
        self.frames_seen = 0
        self.top_swipes = 0
        self.fast_forward_steps = 0
        self.accepted_ratios: list[float] = []
        self.fingerprints: list[tuple[int, np.ndarray]] = []
        self.gaps = 0

    def check_budget(self, *, kind: str = "frame") -> None:
        now = float(self.clock())
        if self.frames_seen > self.budget.frames:
            raise ScanBudgetExceeded(f"单容器扫描超过 {self.budget.frames} 帧（已覆盖偏移 0–{self.offset}）")
        if now - self.started_at > self.budget.container_seconds:
            raise ScanBudgetExceeded(f"单容器扫描超过 {self.budget.container_seconds:.0f} 秒（已覆盖偏移 0–{self.offset}）")
        if now - self.chapter_started_at > self.budget.chapter_seconds:
            raise ScanBudgetExceeded(f"单章扫描合计超过 {self.budget.chapter_seconds:.0f} 秒（已覆盖偏移 0–{self.offset}）")
        if kind == "top" and self.top_swipes >= self.budget.top_swipes:
            raise ScanBudgetExceeded(f"向上回到顶部滑动超过 {self.budget.top_swipes} 次")
        if kind == "fast_forward" and self.fast_forward_steps >= self.budget.fast_forward_steps:
            raise ScanBudgetExceeded(f"测验表单快进超过 {self.budget.fast_forward_steps} 步")

    def expected_displacement(self, distance: float) -> float:
        area_px = max(1.0, self.frame_height * self.area[3])
        return max(1.0, abs(float(distance)) * area_px)

    def validate_ratio(self, shift: int, distance: float, *, at_boundary: bool = False) -> tuple[bool, str | None]:
        if distance <= 0:
            return True, None
        expected = self.expected_displacement(distance)
        ratio = shift / expected
        if len(self.accepted_ratios) < 3:
            low, high = RATIO_INITIAL_MIN, RATIO_INITIAL_MAX
        else:
            med = median(self.accepted_ratios)
            low, high = RATIO_MEDIAN_LOW * med, RATIO_MEDIAN_HIGH * med
        if at_boundary:
            ok = ratio <= high
        else:
            ok = low <= ratio <= high
        if ok:
            if not at_boundary:
                self.accepted_ratios.append(ratio)
            return True, None
        return False, f"ratio {ratio:.2f} outside [{low:.2f}, {high:.2f}] (expected={expected:.0f})"

    def _log_shift(self, before, after, direction: int, result: ShiftResult, *, methods=None) -> None:
        if getattr(self.recorder, "active", False) is not True:
            return
        payload = {
            "before_frame": self.recorder.frame(before),
            "after_frame": self.recorder.frame(after),
            "direction": direction,
            "method": result.method,
            "value": result.value if result.accepted else result.raw_value,
            "accepted": result.accepted,
            "reject_reason": result.reject_reason,
        }
        if methods is not None:
            payload["methods"] = methods
        self.recorder.event("shift", **payload)

    def measure(
        self,
        nav,
        before,
        after,
        direction: int,
        distance: float,
        *,
        same_fn,
        blank_fn,
        sparse_fn,
        document_tab: bool = False,
        before_masks=(),
        after_masks=(),
    ) -> ShiftResult:
        from .shift_estimate import estimate_shift

        is_array = isinstance(before, np.ndarray) and isinstance(after, np.ndarray)
        at_boundary = False
        if is_array:
            try:
                edges = nav.video_edges(after)
                at_boundary = bool(edges[1 if direction > 0 else 0])
            except (TypeError, IndexError):
                at_boundary = False

        # Check blank-suffix scrollbar displacement before declaring stationary on identical blank tails.
        if same_fn(nav, before, after, self.area):
            blank = blank_fn(nav, before, after, self.area, direction)
            if blank and blank > 8:
                ok, reason = self.validate_ratio(blank, distance, at_boundary=at_boundary) if is_array else (True, None)
                result = ShiftResult(blank if ok else None, ok, "blank", reason, raw_value=blank)
                self._log_shift(before, after, direction, result)
                return result

        expected = self.expected_displacement(distance) if (is_array and distance > 0) else None
        # dynamic_masks produces (x0, y0, x1, y1) corner boxes; phase_shift consumes (x, y, w, h).
        phase_masks = tuple(
            (mx0, my0, max(0, mx1 - mx0), max(0, my1 - my0))
            for mx0, my0, mx1, my1 in (before_masks or ())
            if mx1 > mx0 and my1 > my0
        )
        est = estimate_shift(
            nav,
            before,
            after,
            self.area,
            direction,
            expected=expected,
            masks=phase_masks,
            same_fn=same_fn,
        )

        if est.status == "stationary":
            result = ShiftResult(0, True, "stationary", raw_value=0)
            self._log_shift(before, after, direction, result, methods=est.methods)
            return result

        if est.status == "verified" and est.value is not None and est.value > 8:
            # Multi-method consensus is never vetoed by ratio validation (ratio is tiebreaker only).
            if est.reason.startswith("consensus:") or not is_array or distance <= 0:
                if is_array and distance > 0 and not at_boundary:
                    ratio = est.value / max(1.0, self.expected_displacement(distance))
                    if RATIO_INITIAL_MIN <= ratio <= RATIO_INITIAL_MAX:
                        if len(self.accepted_ratios) < 3:
                            self.accepted_ratios.append(ratio)
                        else:
                            med = median(self.accepted_ratios)
                            if RATIO_MEDIAN_LOW * med <= ratio <= RATIO_MEDIAN_HIGH * med:
                                self.accepted_ratios.append(ratio)
                result = ShiftResult(est.value, True, est.reason, raw_value=est.value)
                self._log_shift(before, after, direction, result, methods=est.methods)
                return result
            ok, reason = self.validate_ratio(est.value, distance, at_boundary=at_boundary)
            result = ShiftResult(est.value if ok else None, ok, est.reason, reason, raw_value=est.value)
            self._log_shift(before, after, direction, result, methods=est.methods)
            return result

        # Fallback to scrollbar blank-shift or sparse-overlap for low-texture / clipped document pages.
        candidate = None
        method = "none"
        blank = blank_fn(nav, before, after, self.area, direction)
        if blank is not None and blank > 8:
            candidate, method = int(blank), "blank"
        if candidate is None:
            sparse = sparse_fn(before, after, self.area, direction)
            if sparse is None and document_tab:
                x, y, width, height = self.area
                sparse = sparse_fn(before, after, (x, y + 0.008, width, height - 0.008), direction, faint=True)
            if sparse and sparse > 8:
                candidate, method = int(sparse), "sparse"

        if candidate is not None:
            if is_array and distance > 0:
                ok, reason = self.validate_ratio(candidate, distance, at_boundary=at_boundary)
            else:
                ok, reason = True, None
            result = ShiftResult(candidate if ok else None, ok, method, reason, raw_value=candidate)
            self._log_shift(before, after, direction, result, methods=est.methods)
            return result

        if is_array:
            fp_before = compute_fingerprint(before, self.area, masks=before_masks)
            fp_after = compute_fingerprint(after, self.area, masks=after_masks)
            if fingerprints_same(fp_before, fp_after):
                result = ShiftResult(0, True, "fingerprint")
                self._log_shift(before, after, direction, result, methods=est.methods)
                return result

        result = ShiftResult(None, False, "none", est.reason or "unverified_displacement")
        self._log_shift(before, after, direction, result, methods=est.methods)
        return result

    def record_frame(self, frame, *, masks=()) -> None:
        self.frames_seen += 1
        self.check_budget(kind="frame")
        if not isinstance(frame, np.ndarray):
            return
        fp = compute_fingerprint(frame, self.area, masks=masks)
        if fp is None:
            return
        one_screen = max(200, round(self.frame_height * self.area[3]))
        for prev_offset, prev_fp in self.fingerprints:
            if abs(self.offset - prev_offset) > one_screen and fingerprints_same(fp, prev_fp):
                raise ScanBudgetExceeded(
                    f"检测到重复画面（偏移 {prev_offset} 与 {self.offset}），偏移不可信"
                )
        self.fingerprints.append((self.offset, fp))

    def advance(self, shift: int) -> None:
        if shift <= 8:
            return
        self.offset += int(shift)

    def observe_end(self, nav, frame, *, chapter: str | None = None, container: str | None = None) -> str | None:
        if nav.video_edges(frame)[1]:
            return "footer_or_scrollbar"
        lr = getattr(nav, "layout_runtime", None)
        if isinstance(lr, LayoutRuntime) and isinstance(frame, np.ndarray):
            lines = getattr(nav, "flow_text_hits", ()) if getattr(nav, "flow_text_frame", None) is frame else ()
            snap = getattr(getattr(nav, "ui_tree", None), "cached", None)
            if lr.matches_end_marker(frame, lines=lines, snapshot=snap):
                return "blueprint_end"
        return None
