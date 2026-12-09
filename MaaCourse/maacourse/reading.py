"""Probe-style adapter for reading task points.

No model and no type guessing: the platform decides. A pending task marker with a
readable card underneath is clicked, the adapter watches for an in-app reader (or an
in-place expansion), then looks for the only oracle that cannot lie -- the marker
turning from pending to done. Failures are recorded by rung and never retried blindly.
"""

from dataclasses import dataclass
from time import monotonic

from .flow_media import ReadingTarget, same_chapter_viewport
from .progress import ReviewRequired

OPEN_TIMEOUT = 3.5
BLOCK_BUDGET = 120.0
CHAPTER_BUDGET = 300.0
READER_SCROLL_LIMIT = 12


@dataclass(frozen=True)
class Rung:
    name: str
    dwell: float
    scroll: bool = False


# Cheapest first: many reading points complete on open or after a short dwell.
RUNGS = (
    Rung("短停留", 3.0),
    Rung("长停留", 8.0),
    Rung("滚到底", 2.0, scroll=True),
    Rung("模拟阅读", 12.0, scroll=True),
)


def _wait_reader(nav, before_activity, before, timeout):
    """Return (state, frame, activity) with state in in_app / in_place / left_app / none."""
    deadline = monotonic() + timeout
    frame = before
    while monotonic() < deadline:
        nav.pause(.30)
        frame = nav.capture()
        activity = nav.foreground_activity()
        if activity and activity != before_activity:
            if activity.startswith(f"{nav.app_package}/"):
                return "in_app", frame, activity
            return "left_app", frame, activity
        if not same_chapter_viewport(nav, before, frame):
            return "in_place", frame, activity or ""
    return "none", frame, nav.foreground_activity() or ""


def _scroll_reader(nav):
    frame = nav.capture()
    for _ in range(READER_SCROLL_LIMIT):
        try:
            if nav.video_edges(frame)[1]:
                break
        except (TypeError, IndexError):
            break
        frame = nav.scroll(frame, start=.80, end=.58, settle=.45)
    nav.pause(.8)


def _marker_done(scan, anchor, frame):
    """Only a marker at the probed chapter position counts; a green dot elsewhere does not."""
    offset = scan.offset if isinstance(scan.offset, int) else 0
    tolerance = max(scan.tolerance, 12)
    for marker, pending in scan.nav.video_markers(frame):
        if abs(offset + marker.center[1] - anchor) <= tolerance:
            return not pending
    return False


def complete_reading(scan, row, block):
    if block.status == "done":
        scan.update(row, "done", "任务点已完成标记", block=block, state="done")
        return True
    return False


def run_reading(scan, row, block):
    nav = scan.nav
    if getattr(nav, "read_only", False):
        nav.require_writable("阅读任务点")
    started = monotonic()
    chapter_started = getattr(scan, "reading_started", None)
    if not isinstance(chapter_started, (int, float)):
        chapter_started = scan.reading_started = started
    last = "未尝试"
    for rung in RUNGS:
        if monotonic() - started > BLOCK_BUDGET or monotonic() - chapter_started > CHAPTER_BUDGET:
            raise ReviewRequired(f"阅读任务点探针预算用完（最后一步：{last}）")
        if block.status == "done":
            scan.update(row, "done", "任务点已变绿", block=block, state="done")
            return scan.require_chapter(scan.frame), "done", "阅读任务点已完成"
        target = block.target
        if not isinstance(target, ReadingTarget):
            raise ReviewRequired("阅读任务点缺少可点击的标题区")
        before_activity = nav.foreground_activity() or ""
        before = scan.frame if scan.frame is not None else nav.capture()
        absolute = (scan.offset if isinstance(scan.offset, int) else 0) + target.marker.center[1]
        x, y, width, height = target.box
        nav.click((x + width // 2, y + height // 2))
        scan.metrics["reading_probes"] = scan.metrics.get("reading_probes", 0) + 1
        state, frame, _activity = _wait_reader(nav, before_activity, before, OPEN_TIMEOUT)
        if state == "left_app":
            nav.send_back()
            scan.frame = scan.restore_block_page(row)
            raise ReviewRequired("阅读任务点点击后离开了学习通")
        if state == "in_app":
            if rung.scroll:
                _scroll_reader(nav)
            if rung.dwell > 0:
                nav.pause(rung.dwell)
            scan.frame = scan.restore_block_page(row)
        else:
            if rung.scroll:
                _scroll_reader(nav)
            nav.pause(rung.dwell)
            scan.frame = nav.capture()
        if _marker_done(scan, absolute, scan.frame):
            scan.update(row, "done", f"任务点已变绿（{rung.name}）", block=block, state="done")
            scan.metrics["reading_done"] = scan.metrics.get("reading_done", 0) + 1
            return scan.require_chapter(scan.frame), "done", f"阅读任务点完成（{rung.name}）"
        last = rung.name
        if rung is not RUNGS[-1]:
            from .chapter_scan import InventoryChanged

            try:
                block = scan.locate(row)
            except InventoryChanged as error:
                raise ReviewRequired(f"阅读任务点探针丢失原位置（最后一步：{last}）") from error
    raise ReviewRequired(f"阅读任务点未在预算内完成（最后一步：{last}）")