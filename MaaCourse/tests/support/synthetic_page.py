"""Synthetic scrollable long-page simulator for deterministic viewport tests."""

from dataclasses import dataclass
import numpy as np


@dataclass
class AnimationOverlay:
    """Draws a changing colored patch in a fixed viewport rectangle on each frame."""

    box: tuple[int, int, int, int]  # (x, y, w, h)
    colors: tuple[tuple[int, int, int], ...] = ((60, 120, 240), (240, 120, 60), (60, 220, 140))


@dataclass
class LazyInsert:
    """Splices additional content into the long canvas when scrolled past trigger_offset."""

    trigger_offset: int
    insert_y: int
    content: np.ndarray
    triggered: bool = False


def make_textured_canvas(
    body_height: int,
    width: int = 720,
    *,
    seed: int = 42,
    stripe_height: int = 48,
    repeating_period: int | None = None,
) -> np.ndarray:
    """Build a crisp textured canvas with distinct horizontal bands for reliable list_shift matching."""
    rng = np.random.default_rng(seed)
    canvas = np.full((body_height, width, 3), 252, dtype=np.uint8)
    period = repeating_period or body_height
    base = np.full((period, width, 3), 252, dtype=np.uint8)
    for y in range(20, period - 20, stripe_height):
        shade = int(rng.integers(45, 165))
        bar_w = int(rng.integers(width // 3, int(width * 0.78)))
        x0 = int(rng.integers(45, max(46, width - bar_w - 45)))
        h = min(18, period - y - 4)
        if h > 0:
            # Draw deterministic patterned bars with unique textures per band
            base[y:y + h, x0:x0 + bar_w] = (shade, (shade + 35) % 210, (shade + 70) % 210)
            for cx in range(x0 + 6, x0 + bar_w - 6, int(rng.integers(14, 32))):
                base[y + 3:y + max(4, h - 3), cx:cx + 4] = 245
    if repeating_period is not None:
        reps = (body_height + period - 1) // period
        canvas = np.tile(base, (reps, 1, 1))[:body_height].copy()
    else:
        canvas = base
    return canvas


class SyntheticPage:
    """Simulates a mobile WebView viewport over a long canvas with realistic anomalies."""

    def __init__(
        self,
        body_canvas: np.ndarray,
        *,
        viewport_height: int = 1280,
        header_height: int = 254,
        ratio: float = 0.95,
        jitter: float = 0.0,
        overscroll: int = 0,
        animations: tuple[AnimationOverlay, ...] = (),
        lazy_loads: tuple[LazyInsert, ...] = (),
        fake_shifts: dict[int, int] | None = None,
        repeating_loop: int | None = None,
        initial_offset: int = 0,
        seed: int = 7,
    ):
        self.canvas = body_canvas.copy()
        self.width = int(body_canvas.shape[1])
        self.viewport_height = int(viewport_height)
        self.header_height = int(header_height)
        self.body_view_height = self.viewport_height - self.header_height
        self.ratio = float(ratio)
        self.jitter = float(jitter)
        self.overscroll = int(overscroll)
        self.animations = list(animations)
        self.lazy_loads = list(lazy_loads)
        self.fake_shifts = dict(fake_shifts or {})
        self.repeating_loop = repeating_loop
        self.rng = np.random.default_rng(seed)

        self.header = np.full((self.header_height, self.width, 3), 248, dtype=np.uint8)
        self.header[60:95, 290:430] = (90, 90, 90)
        self.header[165:200, 35:320] = (60, 60, 60)

        self.offset = max(0, min(int(initial_offset), self.max_offset))
        self.step_count = 0
        self.frame_tick = 0
        self._pending_bounce = 0
        self._pending_fake_shift = 0
        self.swipes: list[dict] = []

    @property
    def max_offset(self) -> int:
        if self.repeating_loop is not None:
            return 10**9
        return max(0, int(self.canvas.shape[0]) - self.body_view_height)

    def _apply_lazy_loads(self) -> None:
        for item in self.lazy_loads:
            if not item.triggered and self.offset >= item.trigger_offset:
                item.triggered = True
                y = max(0, min(item.insert_y, self.canvas.shape[0]))
                self.canvas = np.concatenate([self.canvas[:y], item.content, self.canvas[y:]], axis=0)

    def render(self) -> np.ndarray:
        self.frame_tick += 1
        frame = np.full((self.viewport_height, self.width, 3), 255, dtype=np.uint8)
        frame[:self.header_height] = self.header

        effective_offset = self.offset + self._pending_bounce + self._pending_fake_shift
        self._pending_bounce = 0
        self._pending_fake_shift = 0

        if self.repeating_loop is not None:
            period = int(self.repeating_loop)
            pos = effective_offset % period
            needed = self.body_view_height
            chunks = []
            while needed > 0:
                take = min(needed, self.canvas.shape[0] - pos)
                chunks.append(self.canvas[pos:pos + take])
                needed -= take
                pos = 0
            body = np.concatenate(chunks, axis=0)
        else:
            start = max(0, min(effective_offset, max(0, self.canvas.shape[0] - 1)))
            end = min(self.canvas.shape[0], start + self.body_view_height)
            body = self.canvas[start:end]
        frame[self.header_height:self.header_height + body.shape[0]] = body

        for anim in self.animations:
            x, y, w, h = anim.box
            color = anim.colors[self.frame_tick % len(anim.colors)]
            frame[y:y + h, x:x + w] = color
        return frame

    def scroll(self, frame, *, start=0.84, end=0.44, lane=0.50, axis="vertical", **_kwargs) -> np.ndarray:
        self.swipes.append({"start": start, "end": end, "lane": lane, "axis": axis, "before_offset": self.offset})
        if axis != "vertical":
            return self.render()
        direction = 1 if start > end else -1
        distance = abs(start - end)
        factor = self.ratio * (1.0 + float(self.rng.uniform(-self.jitter, self.jitter)) if self.jitter else 1.0)
        delta = round(direction * distance * self.viewport_height * factor)

        step = self.step_count
        self.step_count += 1

        if step in self.fake_shifts:
            self._pending_fake_shift = self.fake_shifts[step]
            return self.render()

        target = self.offset + delta
        if self.repeating_loop is None:
            if target > self.max_offset:
                if self.offset == self.max_offset and self.overscroll:
                    self._pending_bounce = -self.overscroll
                self.offset = self.max_offset
            elif target < 0:
                if self.offset == 0 and self.overscroll:
                    self._pending_bounce = self.overscroll
                self.offset = 0
            else:
                self.offset = target
        else:
            self.offset = max(0, target)
        self._apply_lazy_loads()
        return self.render()
