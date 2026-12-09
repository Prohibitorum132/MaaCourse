"""Collect review evidence for visible content that has no verified handler."""

from dataclasses import dataclass

import numpy as np

from .flow_media import ContentBlock, cover_fingerprint, video_poster_bounds
from .layout_runtime import LayoutRuntime


TASK_LABEL = "未归类任务点"
PLAY_LABEL = "未关联播放入口"
UNMAPPED_LABEL = "未识别内容"


def _spans(block):
    if isinstance(block, dict):
        spans = [block.get("anchor_span"), block.get("poster_span")]
    else:
        spans = [getattr(block, "anchor_span", None), getattr(block, "poster_span", None)]
    return [span for span in spans if span]


def _overlaps(band, span, tolerance):
    return band[0] < span[1] + tolerance and band[1] > span[0] - tolerance


def visual_bands(frame, top, blocks, tolerance):
    """Large coloured regions that no recognized block explains.

    Plain text paragraphs stay sparse and nearly colourless, so only image-like
    or media-like bands survive. They become evidence, never a task to click.
    """
    height, width = frame.shape[:2]
    left, right = round(width * .03), round(width * .97)
    body = frame[top:max(top + 1, height - 6), left:right]
    if body.shape[0] < height * .10 or body.size == 0:
        return []
    low = body.min(axis=2).astype(np.int16)
    high = body.max(axis=2).astype(np.int16)
    dense = ((low < 225).mean(axis=1) > .55) & (((high - low) > 34).mean(axis=1) > .22)
    mask = np.r_[False, dense, False]
    edges = np.flatnonzero(mask[1:] != mask[:-1])
    spans = [span for block in blocks for span in _spans(block)]
    found = []
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start < body.shape[0] * .10:
            continue
        columns = (body[start:end].min(axis=2) < 225).mean(axis=0) > .35
        if columns.mean() < .45:
            continue
        band = (top + int(start), top + int(end))
        if any(_overlaps(band, span, tolerance) for span in spans):
            continue
        found.append(band)
    return found[:2]


def task_marker_bound(position, next_position, blocks, tolerance, width):
    """Known video anchors are exact. Other blocks must start near this marker."""
    for block in blocks:
        if isinstance(block, dict):
            kind, anchor, span = block["kind"], block["anchor_y"], block["anchor_span"]
            boundary = span is not None
            quiz_form = block["state"] in {"pending", "done"}
        else:
            kind, anchor, span = block.kind, block.y, block.anchor_span
            boundary = block.boundary_hint
            quiz_form = block.target_confirmed
        if kind == "video" and abs(anchor - position) <= tolerance:
            return True
        if kind != "video" and boundary:
            # A verified quiz form starts below its heading and its introduction.
            gap = .44 if kind == "quiz" and quiz_form else .36
            start = span[0] if span else anchor
            if position - tolerance <= start < min(next_position, position + width * gap):
                return True
            # OCR-built quiz cards can carry an approximate span start while their anchor
            # (the 由此作答 divider) stays reliable; the task marker sits just above it.
            if kind == "quiz" and quiz_form and anchor < next_position and 0 <= anchor - position <= width * gap:
                return True
    return False


@dataclass(frozen=True)
class Candidate:
    box: tuple
    offset: int
    position: float
    image: object
    fingerprint: str = ""

    @classmethod
    def from_hit(cls, frame, offset, hit, *, fingerprint=""):
        x, y, width, height = map(int, hit.box)
        margin = round(frame.shape[1] * .11)
        crop = frame[max(0, y - margin):y + height + margin, ::2][::2].copy()
        return cls((x, y, width, height), offset, offset + hit.center[1], crop, fingerprint)


class UnknownContent:
    def __init__(self, tolerance):
        self.tolerance = tolerance
        self.pending = []
        self.markers = []
        self.plays = []
        self.bands = []
        self.ignored_regions = []
        self.ignored_count = 0
        self.width = 0

    def _is_ignored(self, candidate) -> bool:
        if not self.ignored_regions:
            return False
        cx, cy, cw, ch = candidate.box
        c_top = candidate.offset + cy
        c_bottom = c_top + ch
        c_left, c_right = cx, cx + cw
        for ix0, iy0, ix1, iy1 in self.ignored_regions:
            if c_left < ix1 and c_right > ix0 and c_top < iy1 and c_bottom > iy0:
                return True
        return False

    @staticmethod
    def _same_fingerprint(fp1: str, fp2: str) -> bool:
        if not fp1 or not fp2:
            return False
        try:
            return (int(fp1, 16) ^ int(fp2, 16)).bit_count() <= 8
        except ValueError:
            return False

    def add(self, items, frame, offset, hit, *, fingerprint=""):
        pos = hit.center[1] + offset
        for item in items:
            if abs(item.position - pos) <= self.tolerance:
                return
            if fingerprint and item.fingerprint and self._same_fingerprint(fingerprint, item.fingerprint):
                return
        items.append(Candidate.from_hit(frame, offset, hit, fingerprint=fingerprint))

    def add_band(self, frame, offset, start, end):
        position = offset + (start + end) / 2
        if all(abs(item.position - position) > self.tolerance for item in self.bands):
            width = frame.shape[1]
            left, right = round(width * .05), round(width * .95)
            margin = round(width * .11)
            crop = frame[max(0, int(start) - margin):int(end) + margin, ::2][::2].copy()
            box = (left, int(start), right - left, int(end - start))
            self.bands.append(Candidate(box, offset, position, crop))

    def observe(self, nav, frame, offset, blocks):
        self.width = frame.shape[1]
        lr = getattr(nav, "layout_runtime", None)
        if isinstance(lr, LayoutRuntime) and isinstance(frame, np.ndarray):
            lines = getattr(nav, "flow_text_hits", ()) if getattr(nav, "flow_text_frame", None) is frame else ()
            snap = getattr(getattr(nav, "ui_tree", None), "cached", None)
            self.ignored_regions.extend(lr.ignored_regions(frame, offset, lines=lines, snapshot=snap))
        top = nav.video_body_top(frame)
        markers = nav.video_markers(frame)
        for index, (marker, is_pending) in enumerate(markers):
            position = marker.center[1]
            if all(abs(old - position - offset) > self.tolerance for old in self.markers):
                self.markers.append(position + offset)
            next_position = markers[index + 1][0].center[1] if index + 1 < len(markers) else float("inf")
            if is_pending and not task_marker_bound(position, next_position, blocks, self.tolerance, self.width):
                self.add(self.pending, frame, offset, marker)
        for hit in nav.play_buttons(frame):
            if hit.score <= .80 or abs(hit.center[0] - self.width / 2) > self.width * .10:
                continue
            if any(block.kind == "video" and block.poster_span
                   and abs(sum(block.poster_span) / 2 - hit.center[1]) <= self.tolerance for block in blocks):
                continue
            start, end = video_poster_bounds(frame, hit)
            if top <= start and end < frame.shape[0]:
                fp = ""
                if hasattr(nav, "video_cover"):
                    cover = nav.video_cover(frame, hit)
                    if isinstance(cover, np.ndarray) and cover.size:
                        fp = cover_fingerprint(cover)
                self.add(self.plays, frame, offset, hit, fingerprint=fp)
        for start, end in visual_bands(frame, round(top), blocks, self.tolerance):
            self.add_band(frame, offset, start, end)

    def unbound(self, blocks):
        blocks = tuple(blocks)
        for candidate in self.pending:
            if self._is_ignored(candidate):
                self.ignored_count += 1
                continue
            next_position = min((value for value in self.markers if value > candidate.position + self.tolerance),
                                default=float("inf"))
            if not task_marker_bound(candidate.position, next_position, blocks, self.tolerance, self.width):
                yield candidate, TASK_LABEL, "partial", "已核实待完成任务点，附近无可确认的内容入口"
        centers = [sum(block.poster_span) / 2 for block in blocks if block.kind == "video" and getattr(block, "poster_span", None)]
        video_fps = [fp for block in blocks if block.kind == "video" and (fp := getattr(block, "fingerprint", ""))]
        for candidate in self.plays:
            if self._is_ignored(candidate):
                self.ignored_count += 1
                continue
            if candidate.fingerprint and any(self._same_fingerprint(candidate.fingerprint, fp) for fp in video_fps):
                continue
            if all(abs(candidate.position - center) > self.tolerance for center in centers):
                yield candidate, PLAY_LABEL, "observed", "可见播放入口，未核实属于独立任务点"
        spans = [span for block in blocks for span in _spans(block)]
        for candidate in self.bands:
            if self._is_ignored(candidate):
                self.ignored_count += 1
                continue
            box = candidate.box
            if any(_overlaps((box[1], box[1] + box[3]), span, self.tolerance) for span in spans):
                continue
            yield candidate, UNMAPPED_LABEL, "observed", "可见大面积内容区，未核实是否属于任务点"

    def add_to_inventory(self, index, nav):
        evidence = {}
        for candidate, label, state, reason in self.unbound(index.blocks.values()):
            _, top, _, height = candidate.box
            block = ContentBlock("unknown", candidate.position, label, state, reason,
                                 boundary_hint=state == "partial",
                                 anchor_span=(candidate.offset + top, candidate.offset + top + height))
            [(key, _)] = index.observe(None, nav, 0, blocks=(block,))
            evidence[index.content_id(key)] = (candidate, label, reason, state == "partial")
        return evidence
