"""Verify horizontal tab strips and numbered content viewers."""

from dataclasses import dataclass
from statistics import median

import numpy as np

from .layout_runtime import LayoutRuntime
from .page_preview import tab_text_targets
from .progress import ReviewRequired


CHAPTER_HEADER = (.025, .075, .93, .115)
TAB_SCROLL_LIMIT = 24


class HorizontalTabs:
    def __init__(self, nav, frame, visible):
        self.nav = nav
        self.reference = frame
        self.frame = frame
        if visible:
            middle = round(median(hit.center[1] for hit in visible.values()))
            radius = round(frame.shape[0] * .035)
            self.bounds = (max(0, middle - radius), min(frame.shape[0], middle + radius))
        else:
            lr = getattr(nav, "layout_runtime", None)
            bp_strip = lr.tab_strip() if isinstance(lr, LayoutRuntime) else None
            if bp_strip is not None:
                fh = frame.shape[0]
                self.bounds = (max(0, round(bp_strip[1] * fh)), min(fh, round((bp_strip[1] + bp_strip[3]) * fh)))
            else:
                self.bounds = (round(frame.shape[0] * .16), round(frame.shape[0] * .26))
        header_bottom = min(.19, self.bounds[0] / frame.shape[0] - .005)
        self.header = (*CHAPTER_HEADER[:3], max(0.01, header_bottom - CHAPTER_HEADER[1]))
        self.names = ()
        self.moved = False
        self.coverage = {}

    def read(self, frame):
        if frame.shape != self.reference.shape or not self.nav.same_list(self.reference, frame, self.header):
            raise ReviewRequired("横向核对时离开了原章节")
        return tab_text_targets(self.nav.device, frame, {}, None, strip=self.bounds, allow_unselected=True)

    @staticmethod
    def active(tabs):
        return next((name for name, (_, selected) in tabs.items() if selected), None)

    def step(self, frame, tabs, direction, active):
        nav = self.nav
        top, bottom = self.bounds
        height, width = frame.shape[:2]
        lane = (top + bottom) / (2 * height)
        region = (.03, top / height, .94, (bottom - top) / height)
        start, end = (.72, .40) if direction > 0 else (.40, .72)
        after = nav.scroll(frame, axis="horizontal", lane=lane, start=start, end=end, settle=.55)
        for attempt in range(2):
            next_tabs = self.read(after)
            selected = self.active(next_tabs)
            if active and selected and active != selected:
                raise ReviewRequired("横向手势切换了活动标签，须核对标签条")
            if set(tabs) == set(next_tabs) and nav.same_list(frame, after, region):
                return after, next_tabs, 0
            shifts = [hit.center[0] - next_tabs[name][0].center[0] for name, (hit, _) in tabs.items()
                      if name in next_tabs]
            if shifts:
                shift = round(median(shifts))
                if max(abs(n - shift) for n in shifts) <= width * .012:
                    candidates = ((self.aligned(frame, after, value), value) for value in range(shift - 2, shift + 3)
                                  if 4 <= direction * value <= width * .62)
                    error, measured = min(candidates, default=(float("inf"), 0))
                    if error < 3.5:
                        return after, next_tabs, measured
            if attempt == 0:
                nav.pause(.30)
                after = nav.dismiss_course_notice(nav.capture())
        raise ReviewRequired("横向标签条未能核实相邻画面，当前章节覆盖待核对")

    def aligned(self, before, after, shift):
        top, bottom = self.bounds
        width = before.shape[1]
        margin = round(width * .035)
        if shift < 0:
            before, after, shift = after, before, -shift
        old = before[top:bottom:2, margin + shift:width - margin:2].astype(np.int16)
        new = after[top:bottom:2, margin:width - margin - shift:2]
        # OCR supplies candidate positions. The shared colored strip must also match.
        if not old.size or np.mean(old.min(axis=2) < 244) < .10 or np.mean(new.min(axis=2) < 244) < .10:
            return float("inf")
        return float(np.mean(np.abs(old - new)))

    def walk(self, frame, tabs, direction, active):
        offset = 0
        yield frame, tabs, offset
        stationary = False
        for _ in range(TAB_SCROLL_LIMIT):
            self.nav.check_cancelled()
            after, next_tabs, shift = self.step(frame, tabs, direction, active)
            frame, tabs = after, next_tabs
            if not shift:
                if stationary:
                    return
                stationary = True
                continue
            stationary = False
            offset += shift
            yield frame, tabs, offset
        raise ReviewRequired("横向标签条未核实到边界，须核对隐藏的标签")

    def cover(self, visible):
        from .tab_contrast import tab_strip_overflows

        frame = self.frame
        tabs = self.read(frame)
        if not tabs:
            raise ReviewRequired("未能核实章节标签的文字和位置")
        overflowed = tab_strip_overflows(frame, [hit.box for hit, _ in tabs.values()])
        active = self.active(tabs)
        for frame, tabs, left_offset in self.walk(frame, tabs, -1, active):
            pass
        order, offsets = {}, []
        tolerance = frame.shape[1] * .024
        for _, visible_tabs, offset in self.walk(frame, tabs, 1, active):
            for name, (hit, _) in visible_tabs.items():
                x = offset + hit.center[0]
                if name in order and abs(order[name] - x) > tolerance:
                    raise ReviewRequired("横向标签条含同名标签或位置改变，须核对原目标")
                order.setdefault(name, x)
            offsets.append(offset)
        self.moved = left_offset != 0 or len(offsets) > 1
        if not self.moved:
            # Preserve verified template-backed labels on a fixed strip.
            for name, hit in visible.items():
                order.setdefault(name, hit.center[0])
        self.names = tuple(sorted(order, key=order.__getitem__))
        self.frame = self.nav.dismiss_course_notice(self.nav.capture())
        self.read(self.frame)
        self.coverage = {"axis": "horizontal", "left": True, "right": True, "overflow": overflowed,
                         "offsets": offsets, "labels": list(self.names)}
        if overflowed and not self.moved:
            self.coverage["tab_enumeration"] = "overflow_not_moved"
            self.coverage["needs_review"] = True
        return self

    def find(self, frame, name):
        if name not in self.names:
            raise ReviewRequired("目标标签不在已核实的横向覆盖范围内")
        tabs = self.read(frame)
        active = self.active(tabs)
        for direction in (-1, 1):
            for frame, tabs, _ in self.walk(frame, tabs, direction, active):
                if name in tabs:
                    return frame, tabs[name][0]
        raise ReviewRequired("重新进入后未能定位原横向标签")


@dataclass(frozen=True)
class NumberedPage:
    number: int
    total: int
    previous: object = None
    following: object = None


def cover_numbered_pages(nav, initial, read):
    current = initial
    total = current.total
    if not 1 <= current.number <= total:
        raise ReviewRequired("未核实预览页码")
    for direction, last in ((-1, 1), (1, total)):
        while current.number != last:
            nav.ready()
            button = current.previous if direction < 0 else current.following
            if button is None:
                raise ReviewRequired("未找到可核实的上一页或下一页控件")
            expected = current.number + direction
            nav.tap(button)

            def advanced(frame):
                page = read(frame)
                return page if page and (page.number, page.total) == (expected, total) else None

            _, current = nav.wait_for(advanced, "未核实预览连续翻到相邻页", 5)
    return {"axis": "pages", "first": 1, "last": current.number, "total": total}
