"""Recognition and scroll coverage for chapter content containers."""

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from math import ceil
import re
from unicodedata import normalize as unicode_normalize

from PIL import Image

import numpy as np

from .control import Cancelled, OperationTimedOut
from .device import AdbDisconnected, Match, pixel_roi
from .inner_scroll import INNER_SCROLL_LIMIT, clipped_band, scroll_inner
from .layout_runtime import LayoutRuntime
from .navigation import HardStop, PageTimeout, sparse_list_shift
from .page_preview import FILE_SIZE, FILE_SUFFIX, PageRecognizer, center_y, normalize
from .progress import ReviewRequired
from .scan_recorder import NullRecorder
from .viewport import (
    ScanBudget, ViewportTracker, compute_fingerprint, dynamic_masks, fingerprints_same,
)


FLOW_BANNER = (.025, .12, .93, .075)
FLOW_BODY_TOP = .198
BODY_AREA = (.035, FLOW_BODY_TOP, .90, 1 - FLOW_BODY_TOP)
DOCUMENT_TABS = {"handout", "courseware"}
DOCUMENT_TAB_KEYWORDS = ("讲义", "课件")
DOC_CONTAINER_MAX_SWIPES = 3
QUIZ_QNO_STALL_LIMIT = 5
DOCUMENT_PLACEHOLDERS = {"pdf", "ppt", "pptx", "doc", "docx", "任务点", "加载中", "正在加载", "加载失败"}


class FlowPageLost(PageTimeout):
    pass


def play_glyphs(frame, top=None):
    """Find bright right-pointing triangles against a video poster."""
    height, width = frame.shape[:2]
    top = round(height * FLOW_BODY_TOP) if top is None else top
    tiles = frame[top::3, ::3]
    white = tiles.min(axis=2) >= 222
    results = []
    for size in sorted({max(6, round(width * fraction / 3)) for fraction in (.045, .055, .065, .075)}):
        h, w = white.shape
        border = size // 2 + 2
        if h <= size * 2 or w <= size * 2:
            continue
        ys = slice(border, h - border)
        xs = slice(size, w - size)
        shape = (h - 2 * border, w - 2 * size)
        inside = np.zeros(shape, dtype=np.uint8)
        outside = np.zeros(shape, dtype=np.uint8)
        for dx, dy in ((.13, -.30), (.13, 0), (.13, .30), (.30, -.20), (.30, .20), (.48, 0), (.65, 0)):
            x, y = round(dx * size), round(dy * size)
            inside += white[ys.start + y:ys.stop + y, xs.start + x:xs.stop + x]
        for dx, dy in ((-.13, -.23), (-.13, 0), (-.13, .23), (.52, -.40), (.52, .40), (.81, -.25), (.81, .25)):
            x, y = round(dx * size), round(dy * size)
            outside += white[ys.start + y:ys.stop + y, xs.start + x:xs.stop + x]
        matches = np.argwhere((inside == 7) & (outside <= 1))
        for y, x in matches.tolist():
            cx, cy = (x + size + round(.36 * size)) * 3, top + (y + border) * 3
            if any(abs(cx - match.center[0]) < width * .025 and abs(cy - match.center[1]) < width * .025
                   for match in results):
                continue
            sample = frame[max(top, cy - 3 * size):cy + 3 * size:3,
                           max(0, cx - 4 * size):cx + 4 * size:3]
            if sample.size and sample.min(axis=2).mean() < 183:
                results.append(Match((cx - size, cy - size, 2 * size, 2 * size), .80))
    return results


def colored_task_markers(frame, lines, top=None):
    height, width = frame.shape[:2]
    top = round(height * FLOW_BODY_TOP) if top is None else top
    pad = max(2, round(width * .011))
    for line in lines:
        label = normalize(line.text)
        if label not in {"任务点", "任务点已完成"}:
            continue
        x, y, w, h = line.box
        if x > width * .18 or y < top:
            continue
        left = max(0, x - round(width * .07))
        if left == x:
            continue
        patch = frame[max(top, y - pad):y + h + pad, left:x].astype(np.int16)
        blue, green, red = patch.transpose(2, 0, 1)
        pending = label == "任务点"
        if pending:
            mask = (red >= 231) & (green >= 112) & (green <= 218) & (green - blue >= 40)
        else:
            mask = (green > 140) & (green - red > 55) & (green - blue > 45)
        if mask.sum() >= max(9, round(45 * (width / 720) ** 2)):
            yield Match((left, y, x + w - left, h), .81), pending


@dataclass(frozen=True)
class ContentBlock:
    kind: str
    y: float
    label: str
    status: str
    evidence: str
    target: object = None
    fingerprint: str = ""
    poster_span: tuple[float, float] | None = None
    legacy_fingerprint: str = ""
    aspect_ratio: float | None = None
    boundary_hint: bool = False
    target_confirmed: bool = False
    anchor_span: tuple[float, float] | None = None


def video_poster_bounds(frame, button):
    center = button.center[1]
    half_height = round(frame.shape[1] * .25)
    return center - half_height, center + half_height


def _attachment_task_state(element, markers, boundaries, width):
    """Return ('pending'|'done', marker) when an attachment sits immediately under a task marker."""
    if not markers:
        return None
    card_top = element.box[1]
    limit = width * .36
    candidates = [
        (marker, pending) for marker, pending in markers
        if 0 <= card_top - marker.center[1] <= limit
    ]
    if not candidates:
        return None
    marker, pending = max(candidates, key=lambda item: item[0].center[1])
    my = marker.center[1]
    # Ensure no other content boundary or task marker sits between this marker and the attachment card.
    if any(my < other.center[1] < card_top for other, _ in markers if other is not marker):
        return None
    if any(my + 4 < edge < card_top - 4 for edge in boundaries):
        return None
    return ("pending" if pending else "done"), marker


def visible_blocks(nav, frame):
    from .flow_document import supported_attachment

    markers = nav.video_markers(frame)
    buttons = nav.play_buttons(frame)
    elements = flow_elements(nav, frame, markers=markers, buttons=buttons)
    boundaries = content_boundaries(nav, frame, elements)
    rows = list(flow_video_rows(nav, frame, markers, buttons, boundaries=boundaries))
    emitted = []
    for marker, pending, button in rows:
        block = video_block(nav, frame, marker, pending, button)
        emitted.append(block)
        yield block
    waiting_videos = unpaired_video_markers(nav, frame, markers, rows, boundaries=boundaries)
    for marker in waiting_videos:
        block = ContentBlock("video", marker.center[1], "视频", "partial", "等待下方播放入口", boundary_hint=True)
        emitted.append(block)
        yield block
    doc_tab = getattr(nav, "active_content_tab", None)
    pdf_icons = nav.common_matches(frame, "document_pdf_icon") if doc_tab in {"handout", "courseware"} else ()
    frame_width = frame.shape[1] if hasattr(frame, "shape") else 720
    for element in elements:
        if element.kind == "attachment":
            if not element.confirmed and element.label.casefold().endswith(".pdf") and any(
                    icon.center[0] < element.box[0] and abs(icon.center[1] - center_y(element.box)) < frame.shape[0] * .035
                    for icon in pdf_icons):
                element = replace(element, confirmed=True, evidence="同一行的 PDF 图标与文件名")
            confirmed = (supported_attachment(element.label) and element.confirmed
                         and not element.evidence.startswith("自定义"))
            if confirmed or element.confirmed:
                task_info = _attachment_task_state(element, markers, boundaries, frame_width) if confirmed else None
                if task_info is not None:
                    task_state, _ = task_info
                    block_status = task_state
                    block_evidence = (f"{element.evidence}（任务点已完成）" if task_state == "done"
                                      else f"{element.evidence}（任务点）")
                else:
                    block_status = "pending" if confirmed else "partial"
                    block_evidence = element.evidence
                block = ContentBlock("attachment", center_y(element.box), element.label, block_status,
                                     block_evidence, element if confirmed else None, boundary_hint=True,
                                     target_confirmed=confirmed,
                                     anchor_span=(element.box[1], element.box[1] + element.box[3]))
                emitted.append(block)
                yield block
        elif element.kind == "embedded":
            body = text_in_body(nav, frame)
            explicit = element.confirmed and element.evidence.startswith("自定义") and bool(element.label)
            if not explicit and clipped_video_poster(frame, element, elements, markers, waiting_videos):
                continue
            nearby = [line.text for line in body if abs(center_y(line.box) - center_y(element.box)) < frame.shape[0] * .14]
            verified = element.box[1] > nav.video_body_top(frame) and element.box[1] + element.box[3] < frame.shape[0] - 8
            heading = any("幻灯片" in line or "内嵌课件" in line for line in nearby)
            y, height = element.box[1], element.box[3]
            entry = slide_entry(element, body, frame, verified)
            block = ContentBlock("embedded", center_y(element.box), element.label or (entry.label if entry else ""),
                                 "pending" if entry else "partial", element.evidence, entry,
                                 poster_span=(y, y + height) if not explicit and not heading and entry is None else None,
                                 boundary_hint=bool(explicit or heading or entry), target_confirmed=entry is not None,
                                 anchor_span=(y, y + height))
            emitted.append(block)
            yield block
    quiz_hits = []
    for name, status in (("quiz_finished", "done"), ("quiz_form_start", "pending")):
        for hit in nav.common_matches(frame, name):
            label = clean_quiz_label(quiz_heading(nav, frame, hit))
            quiz_hits.append((hit.center[1], label))
            block = ContentBlock("quiz", hit.center[1], label or "测验", status, name, hit,
                                 boundary_hint=True, target_confirmed=True,
                                 anchor_span=(hit.box[1], hit.box[1] + hit.box[3]))
            emitted.append(block)
            yield block
    # Some themes do not match the quiz templates at all. "章节测验" + "由此作答" is a
    # reliable OCR pair for an inline form, and the card title gives it a unique label.
    for block in inline_quiz_blocks(nav, frame, quiz_hits):
        emitted.append(block)
        yield block
    for element in config_elements(nav, frame):
        block = ContentBlock(element.kind, center_y(element.box), element.label or element.kind,
                             "pending", element.evidence, element, boundary_hint=True,
                             target_confirmed=True,
                             anchor_span=(element.box[1], element.box[1] + element.box[3]))
        emitted.append(block)
        yield block
    for block in manual_task_blocks(nav, frame, markers, boundaries, emitted, elements):
        emitted.append(block)
        yield block
    lr = getattr(nav, "layout_runtime", None)
    if isinstance(lr, LayoutRuntime) and isinstance(frame, np.ndarray):
        snap = getattr(getattr(nav, "ui_tree", None), "cached", None)
        lines = text_in_body(nav, frame)
        recognizer = PageRecognizer(nav.device) if hasattr(nav, "device") else None
        for block in lr.custom_blocks(
            nav, frame, lines=lines, snapshot=snap, recognizer=recognizer,
            markers=markers, existing=emitted,
        ):
            emitted.append(block)
            yield block


def video_block(nav, frame, marker, pending, button):
    from .navigation import VideoTarget

    cover = nav.video_cover(frame, button)
    if cover is None:
        return ContentBlock("video", marker.center[1], "视频", "partial", "等待完整视频封面", boundary_hint=True)
    height, width = frame.shape[:2]
    top, bottom = video_poster_bounds(frame, button)
    required = video_completion_fraction(nav, frame, marker.center[1], button.box[1])
    target = VideoTarget(marker, button, frame, nav.active_chapter, completion_fraction=required)
    return ContentBlock("video", marker.center[1], "视频", "pending" if pending else "done",
                        "同一内容块内的任务点和播放入口", target, cover_fingerprint(cover), (top, bottom),
                        legacy_cover_fingerprint(cover), round(.89 * width / (bottom - top), 3),
                        boundary_hint=True, target_confirmed=True, anchor_span=(marker.box[1], bottom))


def video_completion_fraction(nav, frame, top, bottom):
    values = set()
    for y, text in block_text(nav, frame):
        if top < y < bottom and "观看时长" in text and "总时长" in text:
            result = re.search(r"总时长(?:的)?\s*(\d{1,3})\s*%", unicode_normalize("NFKC", text))
            if result and 1 <= int(result[1]) <= 100:
                values.add(int(result[1]))
    return next(iter(values)) / 100 if len(values) == 1 else None


READING_LABEL = "阅读任务点"
READING_MIN_CARD = 60
READING_TITLE_WINDOW = 420

QUIZ_HEADERS = {"章节测验", "章节测试", "随堂测验", "课程测验"}
MANUAL_TASK_KEYWORDS = ("投票问卷", "调查问卷", "问卷调查", "主题讨论", "随堂讨论")


def manual_task_blocks(nav, frame, markers, boundaries, existing_blocks, elements=()):
    """Identify explicit human-interactive task cards (polls/surveys/discussions) under a task marker."""
    if not markers or not isinstance(frame, np.ndarray):
        return ()
    from .unknown_content import task_marker_bound

    height, width = frame.shape[:2]
    tolerance = max(8, round(width * .012))
    lines = text_in_body(nav, frame)
    if not lines:
        return ()
    # Include confirmed attachment/embedded cards as already-bound blocks.
    bound_blocks = list(existing_blocks)
    for el in elements:
        if el.kind in {"attachment", "embedded"} and el.confirmed:
            bound_blocks.append(ContentBlock(
                el.kind, center_y(el.box), el.label, "pending", el.evidence,
                boundary_hint=True, anchor_span=(el.box[1], el.box[1] + el.box[3]),
            ))
    results = []
    for index, (marker, pending) in enumerate(markers):
        pos = marker.center[1]
        next_pos = markers[index + 1][0].center[1] if index + 1 < len(markers) else float("inf")
        if task_marker_bound(pos, next_pos, bound_blocks, tolerance, width):
            continue
        card_top = marker.box[1] + marker.box[3]
        limit = min(height, next_pos, card_top + height * .28)
        for edge in boundaries:
            if card_top < edge < limit:
                limit = edge
        matched_line = None
        matched_kw = None
        for line in lines:
            cy = center_y(line.box)
            if not (card_top < cy <= limit):
                continue
            norm = normalize(line.text)
            for kw in MANUAL_TASK_KEYWORDS:
                if kw in norm:
                    matched_line = line
                    matched_kw = kw
                    break
            if matched_kw:
                break
        if matched_kw is None:
            continue
        end_y = min(limit, matched_line.box[1] + matched_line.box[3] + round(height * .06))
        block = ContentBlock(
            "manual", pos, matched_kw, "pending" if pending else "done",
            f"需人工交互任务点（{matched_kw}）",
            boundary_hint=True, target_confirmed=False,
            anchor_span=(marker.box[1], end_y),
        )
        results.append(block)
        bound_blocks.append(block)
    return tuple(results)
QUIZ_QUESTION = re.compile(
    r"^(?:第)?(?:[0-9]{1,3}|[一二三四五六七八九十]{1,3})(?:题)?(?:单选|多选|判断|填空|简答|问答)"
)
_QUIZ_ENTITY = re.compile(r"&(amp|nbsp|lt|gt|quot|apos);", re.I)
_QUIZ_PREFIX = re.compile(r"^\s*(?:第)?[0-9]{1,3}(?:\s*[.．]\s*[0-9]{1,3})*\s*[_\-—:：、]?\s*")


def clean_quiz_label(text):
    """Stable display/identity label: decode entities, drop section numbers, normalize."""
    if not isinstance(text, str):
        return None
    value = _QUIZ_ENTITY.sub(" ", text)
    value = _QUIZ_PREFIX.sub("", value)
    return normalize(value) or None


@dataclass(frozen=True)
class ReadingTarget:
    """Clickable title band of a reading task card, plus the marker that owns it."""

    box: tuple[int, int, int, int]
    marker: Match
    marker_y: float


def reading_blocks(nav, frame, blocks):
    """Promote unbound task markers with readable card text into opt-in reading probes.

    Only markers that already sit above card text qualify. A marker without readable
    content stays on the unknown path, so the probe never clicks a bare dot. Done
    markers are emitted as evidence rows so a resumed run can verify completion.
    """
    from .unknown_content import task_marker_bound

    height, width = frame.shape[:2]
    tolerance = max(8, round(width * .012))
    body_top = nav.video_body_top(frame)
    markers = nav.video_markers(frame)
    if not markers:
        return ()
    lines = [line for line in text_in_body(nav, frame)
             if center_y(line.box) >= body_top and len(normalize(line.text)) >= 2]
    results = []
    for index, (marker, pending) in enumerate(markers):
        position = marker.center[1]
        next_position = markers[index + 1][0].center[1] if index + 1 < len(markers) else float("inf")
        if task_marker_bound(position, next_position, blocks, tolerance, width):
            continue
        if not pending:
            results.append(ContentBlock(
                "reading", position, READING_LABEL, "done", "任务点已完成",
                ReadingTarget((0, 0, 0, 0), marker, position),
                boundary_hint=True, anchor_span=(position - tolerance, position + tolerance),
            ))
            continue
        top = marker.box[1] + marker.box[3] + max(2, round(width * .006))
        limit = min(height - 4, next_position - 6)
        for block in blocks:
            span = block.anchor_span or block.poster_span
            if span and span[0] > position + tolerance:
                limit = min(limit, span[0] - 4)
        if limit - top < READING_MIN_CARD:
            continue
        card = [line for line in lines
                if top - 2 <= center_y(line.box) <= min(limit, top + READING_TITLE_WINDOW)
                and normalize(line.text) not in {"任务点", "任务点已完成"}]
        if not card:
            continue
        title = min(card, key=lambda line: line.box[1])
        box = (round(width * .04), max(0, title.box[1] - 8), round(width * .92), title.box[3] + 16)
        span = (top, min(limit, max(top + READING_MIN_CARD, title.box[1] + title.box[3] + 8)))
        results.append(ContentBlock(
            "reading", position, READING_LABEL, "pending",
            f"待完成阅读任务点：{title.text.strip()}", ReadingTarget(box, marker, position),
            boundary_hint=True, target_confirmed=True, anchor_span=span,
        ))
    return tuple(results)


def slide_entry(element, lines, frame, visible):
    from .page_preview import Element

    if not visible:
        return None
    _, top, _, height = element.box
    headings = [line for line in lines if ("幻灯片" in line.text or "内嵌课件" in line.text)
                and top - .10 * frame.shape[0] <= center_y(line.box) <= top + height]
    buttons = [line for line in lines if normalize(line.text) in {"打开课件", "查看课件", "课件预览", "打开预览"}
               and top <= center_y(line.box) <= top + height and line.score >= .85]
    if len(headings) != 1 or len(buttons) != 1:
        return None
    return Element("embedded", tuple(buttons[0].box), "标题与明确的课件预览入口", headings[0].text.strip(),
                   buttons[0].score)


def quiz_footers(nav, frame):
    tolerance = max(6, round(frame.shape[1] * .012))
    saves = nav.common_matches(frame, "quiz_save")
    submits = nav.common_matches(frame, "quiz_submit")
    return [submit for submit in submits
            if sum(abs(save.center[1] - submit.center[1]) <= tolerance for save in saves) == 1]


def content_scene(nav, frame):
    """Keep one immutable block list for the current captured frame and tab."""
    if frame is not getattr(nav, "last_frame", None) or frame is None:
        return _scene_with_reading(nav, frame)
    tab = getattr(nav, "active_content_tab", None)
    cached = getattr(nav, "content_scene_cache", None)
    if cached is not None and cached[0] is frame and cached[1] == tab:
        return cached[2]
    blocks = _scene_with_reading(nav, frame)
    nav.content_scene_cache = (frame, tab, blocks)
    return blocks


def _scene_with_reading(nav, frame):
    blocks = tuple(visible_blocks(nav, frame))
    allowed = getattr(nav, "allowed_content", ())
    if not isinstance(allowed, (set, frozenset, tuple, list)) or "reading" not in allowed:
        return blocks
    extra = reading_blocks(nav, frame, blocks)
    if not extra:
        return blocks
    return tuple(sorted((*blocks, *extra), key=lambda block: block.y))



def viewport_scene(nav, frame, offset, previous=None):
    blocks = content_scene(nav, frame)
    if previous is None:
        return blocks
    old, old_offset = previous
    shift = round(offset - old_offset)
    body_top = nav.video_body_top(frame)
    pending = [block for block in content_scene(nav, old)
               if block.kind == "video" and block.status == "partial" and block.y - shift < body_top]
    if shift <= 0 or len(pending) != 1:
        return blocks
    anchor = pending[0]
    buttons = nav.play_buttons(frame)
    if not buttons:
        return blocks
    button = min(buttons, key=lambda hit: hit.center[1])
    if any(block.target_confirmed and block.y < button.center[1] for block in blocks):
        return blocks
    if any(marker.center[1] < button.box[1] for marker, _ in nav.video_markers(frame)):
        return blocks
    old_markers = [(marker, state) for marker, state in nav.video_markers(old)
                   if abs(marker.center[1] - anchor.y) <= 4]
    if len(old_markers) != 1:
        return blocks
    marker, is_pending = old_markers[0]
    top, bottom = video_poster_bounds(frame, button)
    if top < body_top or bottom >= frame.shape[0]:
        return blocks
    if top + shift > old.shape[0] or top + shift - marker.center[1] > frame.shape[1] * .55:
        return blocks
    right = round(frame.shape[1] * .94)
    left = round(frame.shape[1] * .05)
    end = min(bottom, old.shape[0] - shift)
    if end - top < (bottom - top) * .25:
        return blocks
    for columns in (slice(left, left + 12), slice(right - 12, right)):
        if not strips_agree(old[top + shift:end + shift:3, columns], frame[top:end:3, columns]):
            return blocks
    lower = max(top, bottom - (bottom - top) // 4)
    if end - lower >= 12:
        if not strips_agree(old[lower + shift:end + shift:3, left:right:4], frame[lower:end:3, left:right:4]):
            return blocks
    elif end - top < (bottom - top) * .45:
        return blocks
    x, y, w, h = marker.box
    joined = video_block(nav, frame, Match((x, y - shift, w, h), marker.score), is_pending, button)
    if joined.target is None:
        return blocks
    required = video_completion_fraction(nav, old, marker.center[1], min(old.shape[0], button.box[1] + shift))
    target = replace(joined.target, anchor_y=joined.y + offset,
                     completion_fraction=joined.target.completion_fraction or required)
    return (*blocks, replace(joined, target=target, evidence="相邻画面的任务点和封面边缘一致"))


def inline_quiz_blocks(nav, frame, existing=()):
    """Inline quiz cards that the quiz templates miss (OCR evidence chain).

    Requires the grey "章节测验" header, the "由此作答" divider and at least one
    question number (or save+submit) below it. The card title becomes the label so
    several forms in one chapter stay distinguishable.
    """
    height, width = frame.shape[:2]
    body_top = nav.video_body_top(frame)
    tolerance = max(8, round(width * .012))
    lines = text_in_body(nav, frame)
    markers = nav.video_markers(frame)
    results = []
    for line in lines:
        if normalize(line.text) != "由此作答":
            continue
        divider = center_y(line.box)
        if divider < body_top:
            continue
        header = max((item for item in lines
                      if normalize(item.text) in QUIZ_HEADERS and item.box[0] < .25 * width
                      and 0 < divider - center_y(item.box) < .26 * height),
                     key=lambda item: center_y(item.box), default=None)
        if header is None:
            continue
        card = [item for item in lines if divider < center_y(item.box) <= divider + .42 * height]
        question = any(QUIZ_QUESTION.match(normalize(item.text)) for item in card)
        footer = (any(normalize(item.text) == "保存" for item in card)
                  and any(normalize(item.text) == "提交" for item in card))
        if not (question or footer):
            continue
        if any(abs(divider - position) <= tolerance * 3 for position, _label in existing):
            continue
        hit = Match(tuple(line.box), float(getattr(line, "score", .85)))
        label = clean_quiz_label(quiz_heading(nav, frame, hit)) or "测验"
        if any(block.label == label and abs(block.y - divider) <= tolerance * 3 for block in results):
            continue
        above = [(marker, pending) for marker, pending in markers
                 if 0 < header.box[1] - marker.center[1] <= .35 * height]
        status = "pending"
        if above:
            _marker, pending = max(above, key=lambda item: item[0].center[1])
            status = "pending" if pending else "done"
        ends = [item.box[1] for item in lines
                if normalize(item.text) in QUIZ_HEADERS and item.box[1] > header.box[1]]
        ends += [marker.center[1] for marker, _pending in markers if marker.center[1] > header.box[1]]
        end = min([*ends, height])
        results.append(ContentBlock(
            "quiz", divider, label, status, "内嵌测验卡片（测验标题 + 由此作答）",
            hit,
            boundary_hint=True, target_confirmed=True, anchor_span=(header.box[1], end),
        ))
    return tuple(results)


def strips_agree(old, new):
    if not old.size or old.shape != new.shape:
        return False
    return bool(np.std(old) >= 6 and np.mean(np.abs(old.astype(np.int16) - new.astype(np.int16))) < 7)

def clipped_video_poster(frame, slide, elements, markers, waiting_videos):
    height = frame.shape[0]
    top = slide.box[1]
    if top < height * .78:
        return False
    preceding = [marker for marker, _ in markers if marker.center[1] < top]
    if not preceding or preceding[-1] not in waiting_videos:
        return False
    marker_y = preceding[-1].center[1]
    if any(item.kind in {"attachment", "quiz", "boundary"} and item.confirmed
           and marker_y < center_y(item.box) < top for item in elements):
        return False
    return any(item.kind == "condition" and item.confirmed and marker_y < item.box[1] < top
               and 0 <= top - (item.box[1] + item.box[3]) <= height * .12 for item in elements)


def quiz_heading(nav, frame, marker):
    """A form/result can use a nearby named heading as its visible identity."""
    height = frame.shape[0]
    y = marker.center[1]
    lines = text_in_body(nav, frame)
    width = frame.shape[1]
    # A chapter quiz card has a left-aligned title below its grey header.
    # The completion badge sits to the right of that title.
    headers = [line for line in lines if normalize(line.text) in QUIZ_HEADERS
               and line.box[0] < .25 * width and 0 < y - center_y(line.box) < .26 * height]
    if headers:
        header = max(headers, key=lambda line: center_y(line.box))
        title_lines = sorted(
            (line for line in lines
             if abs(line.box[0] - header.box[0]) < .065 * width
             and .028 * height < center_y(line.box) - center_y(header.box) < .14 * height
             and center_y(line.box) <= y + .035 * height and line.score >= .80
             and 1 <= len(normalize(line.text)) <= 36
             and normalize(line.text) not in ({"任务点", "待完成", "已完成", "由此作答"} | QUIZ_HEADERS)),
            key=lambda line: line.box[1],
        )
        grouped = []
        for item in title_lines:
            if not grouped:
                grouped.append(item)
            elif 0 <= item.box[1] - (grouped[-1].box[1] + grouped[-1].box[3]) < .04 * height:
                grouped.append(item)
            else:
                break
        if grouped:
            joined = normalize(" ".join(_QUIZ_ENTITY.sub(" ", item.text) for item in grouped))
            if 1 < len(joined) <= 48:
                return joined
    headings = [(center_y(line.box), normalize(_QUIZ_ENTITY.sub(" ", line.text))) for line in lines
                if 0 < y - center_y(line.box) < .16 * height
                and 3 < len(normalize(line.text)) <= 36
                and normalize(line.text).endswith(("测验", "测试", "自测"))
                and normalize(line.text) not in (QUIZ_HEADERS | {"内嵌测验"})]
    if headings:
        return max(headings)[1]
    # The chapter title can name a single generic form. Multiple forms with the same
    # fallback are still distinguished by anchors and need independent form evidence.
    if not isinstance(getattr(nav, "active_chapter", None), str):
        return None
    if frame is not getattr(nav, "flow_quiz_title_frame", None):
        area = pixel_roi(frame, (.025, .13, .92, .064))
        lines = PageRecognizer(nav.device).ocr(frame, roi=area)
        titles = [line.text.strip() for line in lines
                  if normalize(line.text).startswith(normalize(nav.active_chapter))
                  and normalize(line.text).endswith(("测验", "测试", "自测"))]
        nav.flow_quiz_title_frame = frame
        nav.flow_quiz_title = titles[0] if len(titles) == 1 else None
    return nav.flow_quiz_title


@lru_cache(maxsize=1)
def cosine_basis():
    samples = np.arange(32) + .5
    return np.cos(np.pi * np.arange(8)[:, None] * samples / 32)


def cover_fingerprint(cover):
    gray = Image.fromarray(np.clip(cover.mean(axis=2), 0, 255).astype(np.uint8))
    samples = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    basis = cosine_basis()
    coefficients = (basis @ (samples - samples.mean()) @ basis.T).ravel()
    bits = coefficients > np.median(coefficients[1:])
    bits[0] = False
    return np.packbits(bits).tobytes().hex()


def legacy_cover_fingerprint(cover):
    gray = cover.mean(axis=2)
    bands = [np.array([tile.mean() for tile in np.array_split(band, 9, axis=1)])
             for band in np.array_split(gray, 8, axis=0)]
    bits = np.diff(np.stack(bands), axis=1) > 0
    return np.packbits(bits).tobytes().hex()


def edit_distance_le_one(a: str, b: str) -> bool:
    """Return True if Levenshtein edit distance between normalized strings a and b is <= 1.

    Strings with differing digit sequences (e.g. '文档1.pdf' vs '文档2.pdf') or short strings (<5 chars)
    require exact equality so numbered items are never merged.
    """
    if a == b:
        return True
    if len(a) < 5 or len(b) < 5:
        return False
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(c1 != c2 for c1, c2 in zip(a, b)) <= 1
    short, long_s = (a, b) if la < lb else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long_s):
        if short[i] != long_s[j]:
            diffs += 1
            if diffs > 1:
                return False
            j += 1
        else:
            i += 1
            j += 1
    return True


def strong_identity_match(first, second) -> bool:
    """Check whether two blocks/rows refer to the same content item by strong identity (kind + label/fingerprint)."""
    kind1 = first["kind"] if isinstance(first, dict) else first.kind
    kind2 = second["kind"] if isinstance(second, dict) else second.kind
    if kind1 != kind2 or kind1 == "unknown":
        return False
    lbl1 = (first["label"] if isinstance(first, dict) else first.label) or ""
    lbl2 = (second["label"] if isinstance(second, dict) else second.label) or ""
    if (lbl1 == "测验末尾") != (lbl2 == "测验末尾"):
        return False
    if lbl1 == "测验末尾":
        return False

    fp1 = (first.get("fingerprint") if isinstance(first, dict) else first.fingerprint) or ""
    fp2 = (second.get("fingerprint") if isinstance(second, dict) else second.fingerprint) or ""
    if kind1 == "video" and fp1 and fp2:
        try:
            if (int(fp1, 16) ^ int(fp2, 16)).bit_count() <= 8:
                return True
        except ValueError:
            pass

    norm1, norm2 = normalize(lbl1), normalize(lbl2)
    generic = {"", "视频", "测验", "附件", "文档", "课件", "讲义", "内嵌文档", "未知"}
    if len(norm1) >= 2 and len(norm2) >= 2 and norm1 not in generic and norm2 not in generic:
        return edit_distance_le_one(norm1, norm2)
    return False


class ChapterContentIndex:
    def __init__(self):
        self.blocks = {}
        self.ids = {}
        self.identity_counts = {}
        self.legacy_ids = {}
        self.legacy_counts = {}
        self.position_buckets = defaultdict(list)
        self.tolerance = None
        self.warnings = []

    def content_id(self, key):
        if key in self.ids:
            return self.ids[key]
        return f"candidate:{key[0]}:{key[1]}"

    def video_poster_candidates(self):
        """Exclude weak slide candidates enclosed by a video verified in any overlapping viewport."""
        tolerance = self.tolerance or 0
        posters = [block.poster_span for block in self.blocks.values()
                   if block.kind == "video" and block.poster_span is not None]
        return {key for key, block in self.blocks.items()
                if block.kind == "embedded" and block.poster_span is not None
                and any(start - tolerance <= block.poster_span[0] and block.poster_span[1] <= end + tolerance
                        for start, end in posters)}

    def observe(self, frame, nav, offset, *, existing_only=False, revisiting=False, blocks=None, approximate=False):
        if self.tolerance is None:
            self.tolerance = max(6, round(frame.shape[1] * .0195)) if hasattr(frame, "shape") else 14
        tolerance = self.tolerance
        frame_height = frame.shape[0] if isinstance(frame, np.ndarray) else 1280
        strong_window = 0.60 * frame_height
        weak_tolerance = max(tolerance, round(0.15 * frame_height)) if approximate else tolerance
        seen = set()
        for block in sorted(content_scene(nav, frame) if blocks is None else blocks, key=lambda item: item.y):
            position = block.y + offset
            bucket = int(position // (tolerance + 1))

            # Step 1: Strong identity match within ±0.6 screen during discovery (tolerates offset drift).
            # Strict relocation (existing_only=True without approximate) keeps tight positional matching.
            strong_candidates = []
            if not existing_only or approximate:
                strong_candidates = [
                    key for key, prior in self.blocks.items()
                    if key not in seen
                    and abs(key[1] - position) <= strong_window
                    and strong_identity_match(prior, block)
                ]

            matched_by_strong = False
            if strong_candidates:
                matched_by_strong = True
                if len(strong_candidates) > 1:
                    self.warnings.append(f"强身份匹配到多个候选（{block.kind}:{block.label}），按最近位置选择")
                key = min(strong_candidates, key=lambda item: abs(item[1] - position))
                candidates = [key]
            else:
                # Step 2: Position match for weak/unlabeled blocks (relaxed window when offset is approximate).
                pos_candidates = [
                    key for key, prior in self.blocks.items()
                    if key not in seen
                    and key[0] == block.kind
                    and abs(key[1] - position) <= weak_tolerance
                    and (block.label == "测验末尾") == (prior.label == "测验末尾")
                    and (block.kind != "unknown" or block.label == prior.label)
                    and not (
                        prior.status != "partial" and block.status != "partial"
                        and prior.label and block.label
                        and not edit_distance_le_one(normalize(prior.label), normalize(block.label))
                        and not (block.kind == "quiz" and "测验" in (prior.label, block.label))
                    )
                    and not (
                        prior.fingerprint and block.fingerprint
                        and (int(prior.fingerprint, 16) ^ int(block.fingerprint, 16)).bit_count() > 8
                    )
                ]
                if len(pos_candidates) > 1:
                    self.warnings.append(f"位置匹配到多个候选（{block.kind}:{block.label}），按最近位置选择")
                    key = min(pos_candidates, key=lambda item: abs(item[1] - position))
                    candidates = [key]
                else:
                    candidates = pos_candidates
                    key = candidates[0] if candidates else (block.kind, position)

            if existing_only and not candidates:
                continue
            if not candidates and key in self.blocks:
                key = (block.kind, position + .001)
            if key in seen:
                continue
            seen.add(key)
            prior = self.blocks.get(key)
            if prior and block.kind == "quiz" and block.label == "测验" and prior.label != "测验":
                block = replace(block, label=prior.label)
            if key not in self.ids and not existing_only:
                anchor = (block.kind, round(position / (tolerance + 1)))
                ordinal = self.identity_counts.get(anchor, 0) + 1
                self.identity_counts[anchor] = ordinal
                self.ids[key] = "anchor:" + sha256(repr((*anchor, ordinal)).encode()).hexdigest()[:24]
            if key not in self.legacy_ids and block.status != "partial" and not existing_only:
                # Reproduce the v2 key for recovery without making it the new identity.
                signature = (block.kind, normalize(block.label), block.legacy_fingerprint)
                ordinal = self.legacy_counts.get(signature, 0) + 1
                self.legacy_counts[signature] = ordinal
                self.legacy_ids[key] = sha256(repr((*signature, ordinal)).encode()).hexdigest()[:24]
            if not existing_only and (prior is None or block.status != "partial"):
                fingerprint = prior.fingerprint if prior and prior.fingerprint else block.fingerprint
                span = block.poster_span
                if span is not None:
                    span = (span[0] + offset, span[1] + offset)
                # Store chapter-relative bounds without keeping a screenshot.
                anchor_span = tuple(y + offset for y in block.anchor_span) if block.anchor_span else None
                # Keep original anchor_y when deduplicated by strong identity under approximate drift.
                stored_y = prior.y if (prior is not None and matched_by_strong and approximate) else position
                self.blocks[key] = replace(block, y=stored_y, target=None, fingerprint=fingerprint, poster_span=span,
                                           anchor_span=anchor_span)
            if prior is None:
                self.position_buckets[block.kind, bucket].append(key)
            yield key, block


def text_in_body(nav, frame):
    if frame is not getattr(nav, "flow_text_frame", None):
        roi = pixel_roi(frame, chapter_body_area(nav, frame))
        hits = PageRecognizer(nav.device).ocr(frame, roi=roi)
        nav.flow_text_hits = hits
        nav.flow_text_frame = frame
        cache = getattr(nav, "_v3_ocr_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            try:
                nav._v3_ocr_cache = cache
            except AttributeError:
                cache = None
        if isinstance(cache, dict):
            cache[id(frame)] = (frame, hits)
            while len(cache) > 4:
                cache.pop(next(iter(cache)))
    return nav.flow_text_hits


def content_types(nav, frame, *, include_video=True):
    kinds = set()
    if nav.common_best(frame, "quiz_form_start") or nav.common_best(frame, "quiz_finished"):
        kinds.add("quiz")
    if include_video and nav.play_buttons(frame):
        kinds.add("video")
    for line in text_in_body(nav, frame):
        if FILE_SUFFIX.search(line.text):
            kinds.add("attachment")
        elif normalize(line.text) == "章节测验":
            kinds.add("quiz")
        elif include_video and "观看时长" in line.text:
            kinds.add("video")
    return kinds


def unpaired_pending_video(nav, frame, markers, pairs):
    return bool(unpaired_video_markers(nav, frame, markers, pairs))


def unpaired_video_markers(nav, frame, markers, pairs, *, boundaries=None):
    paired = {marker for marker, _, _ in pairs}
    lines = block_text(nav, frame)
    if boundaries is None:
        boundaries = content_boundaries(nav, frame)
    unmatched = []
    for index, (marker, pending) in enumerate(markers):
        if marker in paired:
            continue
        start = marker.center[1]
        ends = [y for y in boundaries if y > start]
        if index + 1 < len(markers):
            ends.append(markers[index + 1][0].center[1])
        end = min(ends, default=float("inf"))
        if any(start < y < end and ("观看时长" in label or "视频不可" in label) for y, label in lines):
            unmatched.append(marker)
    return unmatched


def content_boundaries(nav, frame, elements=()):
    # Isolated controls and file size pairs are stronger boundaries than prose mentioning a filename.
    lines = text_in_body(nav, frame)
    boundaries = [center_y(line.box) for line in lines if normalize(line.text) == "由此作答"]
    if frame is not None:
        height, width = frame.shape[:2]
        for line in lines:
            if FILE_SUFFIX.search(line.text) and any(
                FILE_SIZE.fullmatch(other.text.strip()) and 0 < other.box[1] - line.box[1] < .07 * height
                and abs(other.box[0] - line.box[0]) < .16 * width
                for other in lines
            ):
                boundaries.append(center_y(line.box))
        for element in elements:
            if element.kind in {"boundary", "attachment", "quiz", "embedded"} and element.confirmed:
                boundaries.append(center_y(element.box))
    if isinstance(getattr(nav, "content_profile", None), dict):
        boundaries.extend(center_y(element.box) for element in custom_flow_elements(nav, frame)
                          if element.kind in {"boundary", "attachment", "quiz", "embedded"} and element.confirmed)
    return boundaries


def flow_video_rows(nav, frame, markers, buttons, *, boundaries=None):
    lines = block_text(nav, frame)
    if boundaries is None:
        boundaries = content_boundaries(nav, frame)
    lower_bound = nav.video_body_top(frame)
    for button in sorted(buttons, key=lambda hit: (hit.center[1], -hit.score)):
        _, y = button.center
        lower_bound = max([lower_bound, *(edge for edge in boundaries if edge < y)])
        local = [(marker, pending) for marker, pending in markers
                 if lower_bound < marker.center[1] < button.box[1]]
        lower_bound = y
        if len(local) != 1:
            continue
        marker, pending = local[0]
        nearby = [value for center, value in lines if marker.center[1] < center < y]
        if pending and not nearby and nav.video_cover(frame, button) is None:
            continue
        if button.score == .80 and pending and not any("观看时长" in value or "视频不可" in value for value in nearby):
            continue
        yield marker, pending, button


def block_text(nav, frame):
    lines = [(center_y(hit.box), hit.text) for hit in text_in_body(nav, frame)]
    if isinstance(getattr(nav, "content_profile", None), dict):
        lines.extend((center_y(element.box), "观看时长") for element in custom_flow_elements(nav, frame)
                     if element.kind == "condition" and element.confirmed)
    return lines


def flow_elements(nav, frame, *, markers=None, buttons=None):
    recognizer = PageRecognizer(nav.device)
    lines = text_in_body(nav, frame)
    elements = recognizer.content(frame, lines, include_embedded=True, flow=True,
                                  top=chapter_body_area(nav, frame)[1], markers=markers, play=buttons)
    return [*elements, *custom_flow_elements(nav, frame)]


def config_elements(nav, frame):
    """Course-declared rules for content kinds the built-in recognizer does not know."""
    rules = getattr(nav, "content_rules", ())
    if not isinstance(rules, (tuple, list)) or not rules:
        return ()
    if frame is getattr(nav, "config_frame", None):
        return nav.config_hits
    recognizer = PageRecognizer(nav.device)
    profile = {"id": "content-rules", "rules": [
        {"element": rule["kind"], "region": rule["region"], "method": rule["method"],
         "value": rule["value"], "threshold": rule["threshold"], "relation": "fixed"}
        for rule in rules]}
    labels = {rule["kind"]: rule["label"] for rule in rules}
    hits = tuple(replace(element, label=labels.get(element.kind, element.kind), confirmed=True)
                 for element in recognizer.custom_elements(frame, text_in_body(nav, frame), profile))
    nav.config_hits = hits
    nav.config_frame = frame
    return hits


def custom_flow_elements(nav, frame):
    profile = getattr(nav, "content_profile", None)
    if not profile:
        return ()
    if frame is not getattr(nav, "flow_custom_frame", None):
        recognizer = PageRecognizer(nav.device)
        nav.flow_custom_elements = tuple(recognizer.custom_elements(frame, text_in_body(nav, frame), profile))
        nav.flow_custom_frame = frame
    return nav.flow_custom_elements


def chapter_body_area(nav, frame):
    top = getattr(nav, "active_content_top", None)
    if isinstance(top, int):
        ratio = top / frame.shape[0]
        return (BODY_AREA[0], ratio, BODY_AREA[2], 1 - ratio)
    return BODY_AREA


def scroll_body_area(nav, frame):
    lr = getattr(nav, "layout_runtime", None)
    if isinstance(lr, LayoutRuntime):
        custom_area = lr.scroll_area("content")
        if custom_area is not None:
            return custom_area
    x, y, width, height = chapter_body_area(nav, frame)
    if not hasattr(frame, "shape"):
        return x, y, width, height
    margin = 14 / frame.shape[0]
    return (x + .008, y + margin, width - .023, height - 2 * margin)


def scroll_lane_override(nav):
    lr = getattr(nav, "layout_runtime", None)
    if isinstance(lr, LayoutRuntime):
        custom_lane = lr.scroll_lane("content")
        if custom_lane is not None:
            return custom_lane
    return None


def same_chapter_viewport(nav, before, after, area=None):
    area = scroll_body_area(nav, before) if area is None else area
    if nav.same_list(before, after, area) is True:
        return True
    if not isinstance(before, np.ndarray) or not isinstance(after, np.ndarray) or before.shape != after.shape:
        return False
    x, y, width, height = pixel_roi(before, area)
    if width < 24 or height < 24:
        return False
    # WebView can re-rasterize or rebound a stationary page up to ±8 px after a boundary gesture.
    # A real match leaves >99% of pixels within a couple of levels (a shifted page leaves
    # 9–38% of a band ambiguous), so a 4% band tolerance still rejects every wrong shift while
    # absorbing one small animated strip (e.g. the task-point bar repainting at the page bottom).
    pad = 9
    old = before[y + pad:y + height - pad:2, x:x + width:3].astype(np.int16)
    for shift in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6, -7, 7, -8, 8):
        new = after[y + pad + shift:y + height - pad + shift:2, x:x + width:3]
        delta = np.max(np.abs(old - new), axis=2)
        if delta.mean() < 1.65 and all(np.mean(band > 24) < .04 for band in np.array_split(delta, 5)):
            return True
    return False


def blank_viewport_shift(nav, before, after, area, direction):
    if not isinstance(before, np.ndarray) or not isinstance(after, np.ndarray) or before.shape != after.shape:
        return None
    old, new = nav.video_scrollbar(before), nav.video_scrollbar(after)
    if not isinstance(old, tuple) or not isinstance(new, tuple) or old[0] != new[0] or old[3] != new[3]:
        return None
    length = old[2] - old[1]
    if not length or new[2] - new[1] != length:
        return None
    step = (old[3] - old[0]) / length
    shift = round(direction * (new[1] - old[1]) * step)
    x, y, width, height = pixel_roi(before, area)
    margin = ceil(2 * step) + 2
    if step > 12 or shift - margin <= 8 or shift + margin >= height - 96:
        return None
    if direction < 0:
        before, after = after, before
    # Even the largest possible overlap must be blank after scrollbar rounding.
    # A scrollbar alone never authorizes alignment through visible targets.
    overlap = shift - margin
    earlier = before[y + overlap:y + height:4, x:x + width:4]
    later = after[y:y + height - overlap:4, x:x + width:4]
    if all(patch.size and np.mean(patch.min(axis=2) >= 244) >= .998 for patch in (earlier, later)):
        return shift
    return None


def document_body_text_ready(nav, frame):
    labels = (normalize(line.text) for line in text_in_body(nav, frame) if line.score >= .65)
    return any(len(label) >= 3 and label not in DOCUMENT_PLACEHOLDERS for label in labels)


def chapter_body_loading(nav, frame):
    if not isinstance(frame, np.ndarray):
        return False
    x, y, width, height = pixel_roi(frame, chapter_body_area(nav, frame))
    content = frame[y + round(height * .16):y + height:4, x:x + width:4]
    if not content.size or np.mean(content.min(axis=2) < 220) >= .005:
        return False
    # The task badge can be painted before its WebView form or media arrives.
    loading = {"任务点", "加载中", "正在加载"}
    labels = {normalize(line.text) for line in text_in_body(nav, frame) if line.score >= .65}
    if bool(labels & loading) and not any(len(label) > 1 and label not in loading for label in labels):
        return True
    if getattr(nav, "active_content_tab", None) not in DOCUMENT_TABS or document_body_text_ready(nav, frame):
        return False
    # A centered spinner or a file icon without its filename is a loading placeholder.
    width = frame.shape[1]
    strip = frame[y:y + height, round(width * .455):round(width * .545)]
    neutral_ink = (strip.min(axis=2) < 217) & (np.ptp(strip, axis=2) < 10)
    rows = np.flatnonzero(np.count_nonzero(neutral_ink, axis=1) >= 2)
    return bool(labels & DOCUMENT_PLACEHOLDERS) or bool(
        len(rows) >= max(3, round(width * .006)) and rows[-1] - rows[0] <= round(width * .065))


def _has_verified_body_content(nav, frame, blocks):
    if blocks:
        return True
    if nav.passive_content_body(frame) is True:
        return True
    if isinstance(frame, np.ndarray):
        lines = [line for line in text_in_body(nav, frame) if len(normalize(getattr(line, "text", ""))) >= 2]
        if len(lines) >= 2:
            return True
    return False


def _network_ok(nav):
    device = getattr(nav, "device", None)
    if device is None or not hasattr(nav, "device_call"):
        return True
    try:
        state = nav.device_call(device.network_state)
    except (Cancelled, HardStop, AdbDisconnected, OperationTimedOut):
        raise
    except Exception:
        return True
    return state != "no_default_network"


def _is_document_tab_name(container_name) -> bool:
    if not isinstance(container_name, str):
        return False
    if container_name in DOCUMENT_TABS:
        return True
    return any(keyword in container_name for keyword in DOCUMENT_TAB_KEYWORDS)


def _has_quiz_form_footer_v3(nav, frame) -> bool:
    try:
        if quiz_footers(nav, frame):
            return True
    except (TypeError, AttributeError):
        pass
    if not isinstance(frame, np.ndarray) or not frame.size:
        return False
    height, width = frame.shape[:2]
    bottom_top = round(height * 0.60)
    lines = text_in_body(nav, frame)
    if not isinstance(lines, (list, tuple)):
        return False
    bottom_texts = [
        normalize(getattr(line, "text", ""))
        for line in lines
        if hasattr(line, "box") and (line.box[1] + line.box[3] / 2) >= bottom_top
    ]
    return any("提交" in t for t in bottom_texts) and any("保存" in t for t in bottom_texts)


def chapter_viewports(nav, frame, *, from_top=True, coverage=None, budget=None, chapter_started_at=None):
    """Yield ordered, overlapping viewports with a position relative to the first frame."""
    area = scroll_body_area(nav, frame)
    lane_override = scroll_lane_override(nav)
    frame_height = frame.shape[0] if hasattr(frame, "shape") else 1280
    resolved_budget = budget if budget is not None else ScanBudget.from_course(getattr(nav, "course", None))
    recorder = getattr(nav, "recorder", None)
    if getattr(recorder, "active", False) is not True:
        recorder = NullRecorder()
    raw_clock = getattr(nav, "clock", None)
    clock = raw_clock if callable(raw_clock) and isinstance(raw_clock(), (int, float)) else None
    tracker_kwargs = {"budget": resolved_budget, "recorder": recorder, "chapter_started_at": chapter_started_at}
    if clock is not None:
        tracker_kwargs["clock"] = clock
    tracker = ViewportTracker(area, frame_height, **tracker_kwargs)
    chapter_id = getattr(nav, "active_chapter", None)
    container_name = getattr(nav, "active_content_tab", None)
    is_doc_tab = _is_document_tab_name(container_name)

    def check(image):
        if not nav.flow_page(image):
            raise FlowPageLost("扫描时离开了原章节")
        if isinstance(nav.video_load_error(image), str):
            raise FlowPageLost("章节正文显示加载异常")

    def frame_masks(image, blocks=()):
        masks = dynamic_masks(image, blocks)
        lr = getattr(nav, "layout_runtime", None)
        if isinstance(lr, LayoutRuntime) and isinstance(image, np.ndarray):
            lines = getattr(nav, "flow_text_hits", ()) if getattr(nav, "flow_text_frame", None) is image else ()
            snap = getattr(getattr(nav, "ui_tree", None), "cached", None)
            masks.extend(lr.fixed_overlay_masks(image, lines=lines, snapshot=snap))
        return masks

    def move(image, direction, *, partial=False, current_blocks=(), inside_quiz=False):
        distances = (.24, .18, .14) if direction > 0 else (.43, .24, .14)
        if partial:
            distances = (.14, .10, .07)
        elif inside_quiz:
            distances = (.34, *distances)
        base_gesture = {"lane": lane_override} if lane_override is not None else {}
        gestures = [(distance, dict(base_gesture)) for distance in distances]
        if coverage is not None and any(block.kind == "embedded" and block.boundary_hint
                                        for block in current_blocks):
            gestures += [(.17, {"lane": .95}), (.12, {"lane": .08})]
        last_stationary = None
        intercepted = False
        fp_stationary_distances = set()
        before_masks = frame_masks(image, current_blocks)
        for step, (distance, gesture) in enumerate(gestures):
            nav.check_cancelled()
            check(image)
            # A stationary image can mean a swallowed gesture. Read accessibility
            # only at this checkpoint, not on every moving screenshot.
            if step == 1 and last_stationary is not None:
                from .ui_tree import UITreeProvider
                if isinstance(getattr(nav, "ui_tree", None), UITreeProvider):
                    nav.refresh_ui_tree(force=True)
            start, end = (.88, .88 - distance)
            if direction < 0:
                start, end = end, start
            try:
                after = nav.scroll(image, start=start, end=end, settle=.55, **gesture)
            except PageTimeout:
                intercepted = True
                continue
            intercepted = intercepted or getattr(nav, "last_scroll_guarded", False) is True
            check(after)
            after_masks = frame_masks(after)
            result = tracker.measure(
                nav, image, after, direction, distance,
                same_fn=same_chapter_viewport,
                blank_fn=blank_viewport_shift,
                sparse_fn=sparse_list_shift,
                document_tab=is_doc_tab,
                before_masks=before_masks,
                after_masks=after_masks,
            )
            if result.value == 0:
                last_stationary = after
                if result.method == "fingerprint":
                    fp_stationary_distances.add(distance)
                    if len(fp_stationary_distances) >= 2 and not intercepted:
                        return after, 0, "stable_fingerprint"
                continue
            if result.value is not None:
                return after, result.value, ""

            clamp_methods = {"list_shift", "single:list", "single:list_plausible", "single:phase_high"}
            first_shift = result.raw_value if result.method in clamp_methods else None
            nav.pause(.30)
            settled = nav.capture()
            check(settled)
            result = tracker.measure(
                nav, image, settled, direction, distance,
                same_fn=same_chapter_viewport,
                blank_fn=blank_viewport_shift,
                sparse_fn=sparse_list_shift,
                document_tab=is_doc_tab,
                before_masks=before_masks,
                after_masks=before_masks,
            )
            if result.value == 0:
                last_stationary = settled
                if result.method == "fingerprint":
                    fp_stationary_distances.add(distance)
                    if len(fp_stationary_distances) >= 2 and not intercepted:
                        return settled, 0, "stable_fingerprint"
                continue
            if result.value is not None:
                return settled, result.value, ""

            # Near an edge the WebView clamps the swipe to the remaining pixels.
            # Two independent overlap measurements outweigh the gesture estimate.
            if (first_shift and result.method in clamp_methods and result.raw_value
                    and abs(first_shift - result.raw_value) <= 2
                    and result.raw_value < tracker.expected_displacement(distance)):
                return settled, result.raw_value, ""

            # PR-3: Forward-only scanning (no reverse-scroll restore).
            # Accept the settled frame as a new segment, estimate offset, record gap, and continue.
            est_shift = max(12, round(tracker.expected_displacement(distance)))
            if direction > 0:
                tracker.gaps += 1
                if coverage is not None:
                    coverage["gaps"] = tracker.gaps
                    coverage["approximate"] = True
                if recorder.active:
                    recorder.event(
                        "gap",
                        before_frame=recorder.frame(image),
                        after_frame=recorder.frame(settled),
                        gaps=tracker.gaps,
                        offset=tracker.offset,
                        estimated_shift=est_shift,
                    )
            return settled, est_shift, ""
        target_frame = last_stationary if last_stationary is not None else image
        edge_index = 1 if direction > 0 else 0
        at_expected_edge = bool(nav.video_edges(target_frame)[edge_index])
        if intercepted and not at_expected_edge:
            # Verify whether the gesture was truly swallowed or the container is already at this edge
            # by probing once in the opposite direction.
            rev_dir = -direction
            rev_start, rev_end = (.88, .72) if rev_dir > 0 else (.72, .88)
            try:
                rev_after = nav.scroll(target_frame, start=rev_start, end=rev_end, settle=.50, **base_gesture)
                check(rev_after)
                rev_res = tracker.measure(
                    nav, target_frame, rev_after, rev_dir, .16,
                    same_fn=same_chapter_viewport,
                    blank_fn=blank_viewport_shift,
                    sparse_fn=sparse_list_shift,
                    document_tab=is_doc_tab,
                    before_masks=before_masks,
                    after_masks=frame_masks(rev_after),
                )
            except PageTimeout:
                rev_res = None
            if rev_res is not None and rev_res.value and rev_res.value > 8:
                # Container scrolled in the opposite direction, proving target_frame was at the true edge.
                back_start, back_end = (.88, .64) if direction > 0 else (.64, .88)
                restored = nav.scroll(rev_after, start=back_start, end=back_end, settle=.50, **base_gesture)
                check(restored)
                probe_evidence = "reverse_probe_bottom" if direction > 0 else "reverse_probe_top"
                return restored, 0, probe_evidence
            provider = getattr(nav, "ui_tree", None)
            snapshot = getattr(provider, "cached", None)
            if snapshot is not None and hasattr(target_frame, "shape"):
                from .scroll_controller import is_single_screen_snapshot
                if is_single_screen_snapshot(snapshot, target_frame.shape[1::-1], package=getattr(nav, "app_package", "com.chaoxing.mobile")):
                    return target_frame, 0, "single_screen"
            raise FlowPageLost("图片区域避让后页面仍未移动，缺少独立边界证据，不能把滑动失败视为扫描完成")
        evidence = "stable_fingerprint" if fp_stationary_distances else "stationary_bottom"
        return target_frame, 0, evidence

    def finish_scan(evidence):
        if coverage is not None:
            if (not coverage.get("top") and up_stationary_clean and tracker.offset == 0
                    and (not hasattr(nav, "video_scrollbar") or nav.video_scrollbar(frame) is None)):
                coverage["top"] = True
                coverage["top_evidence"] = "single_screen"
            coverage.update(bottom=True, end_evidence=evidence)
        if recorder.active:
            recorder.event("end", evidence=evidence)

    check(frame)
    if chapter_body_loading(nav, frame):
        def body_ready(image):
            check(image)
            if is_doc_tab:
                return document_body_text_ready(nav, image)
            return not chapter_body_loading(nav, image)

        try:
            frame, _ = nav.wait_for(body_ready, "等待章节正文内容加载超时", 8, interval=.30)
        except FlowPageLost:
            raise
        except PageTimeout as error:
            raise FlowPageLost(str(error)) from error

    quiz_steps = 0
    quiz_footer_seen = False
    quiz_fast_forward = True
    doc_container_mode = False
    doc_swipes = 0
    doc_found_item = False
    up_stationary_clean = False
    top_evidence = ""
    top_observed = bool(nav.video_edges(frame)[0])
    if top_observed:
        top_evidence = "scrollbar_top"
    else:
        lr = getattr(nav, "layout_runtime", None)
        if isinstance(lr, LayoutRuntime) and isinstance(frame, np.ndarray):
            lines = getattr(nav, "flow_text_hits", ()) if getattr(nav, "flow_text_frame", None) is frame else ()
            snap = getattr(getattr(nav, "ui_tree", None), "cached", None)
            if lr.matches_top_marker(frame, lines=lines, snapshot=snap):
                top_observed = True
                top_evidence = "blueprint_top_marker"
    if from_top and not top_observed:
        while not nav.video_edges(frame)[0]:
            tracker.check_budget(kind="top")
            tracker.top_swipes += 1
            frame, shift, up_method = move(frame, -1)
            if not shift:
                if up_method in {"reverse_probe_top", "single_screen"}:
                    top_observed = True
                    top_evidence = up_method
                elif up_method in {"stationary_bottom", "stable_fingerprint"}:
                    up_stationary_clean = True
                break
        if nav.video_edges(frame)[0]:
            top_observed = True
            top_evidence = "scrollbar_top"
        elif not top_observed and up_stationary_clean:
            provider = getattr(nav, "ui_tree", None)
            snapshot = getattr(provider, "cached", None)
            if snapshot is not None and hasattr(frame, "shape"):
                from .scroll_controller import is_single_screen_snapshot
                if is_single_screen_snapshot(snapshot, frame.shape[1::-1], package=getattr(nav, "app_package", "com.chaoxing.mobile")):
                    top_observed = True
                    top_evidence = "single_screen"
    if coverage is not None:
        coverage.update(top=bool(top_observed), bottom=False, offsets=[], gaps=0)
        if top_evidence:
            coverage["top_evidence"] = top_evidence

    while True:
        check(frame)
        tracker.record_frame(frame)
        if coverage is not None:
            coverage["offsets"].append(tracker.offset)
            coverage["visible_end"] = tracker.offset + (frame.shape[0] if hasattr(frame, "shape") else 1280)
        if recorder.active:
            recorder.event("viewport", frame=recorder.frame(frame), offset=tracker.offset)
        replacement = yield frame, tracker.offset
        if replacement is not None:
            frame = replacement
            quiz_steps = 0

        end_evidence = tracker.observe_end(nav, frame, chapter=chapter_id, container=container_name)
        if end_evidence is not None:
            finish_scan(end_evidence)
            return

        blocks = content_scene(nav, frame) if isinstance(frame, np.ndarray) else ()

        # PR-5(a): Document container shortcut (dedicated handout/courseware tabs only).
        # Never truncate mixed body containers on a first-screen attachment card.
        if coverage is not None and from_top and is_doc_tab and isinstance(frame, np.ndarray):
            has_non_doc = any(b.kind in {"video", "quiz"} for b in blocks)
            if has_non_doc:
                doc_container_mode = False
            elif tracker.frames_seen == 1 and not doc_container_mode:
                if document_body_text_ready(nav, frame):
                    doc_container_mode = True
            if doc_container_mode:
                markers = nav.video_markers(frame) if hasattr(nav, "video_markers") else ()
                has_marker = bool(markers) if isinstance(markers, (list, tuple)) else False
                bottom_clipped_marker = any(
                    marker.center[1] > frame.shape[0] * 0.85 for marker, _ in markers
                ) if has_marker else False
                if has_marker and not bottom_clipped_marker:
                    doc_found_item = True
                    finish_scan("document_container")
                    return
                if doc_swipes >= DOC_CONTAINER_MAX_SWIPES:
                    if not doc_found_item:
                        coverage["document_no_marker"] = True
                    finish_scan("document_container")
                    return
                doc_swipes += 1

        # PR-5(b): Quiz progression by monotonic question number (max_qno) during inventory scan.
        # Only for quiz-shaped containers: on a mixed reading page an inline quiz must not hijack
        # the rest of the chapter just because its question numbers are visible.
        if quiz_fast_forward and coverage is not None and isinstance(frame, np.ndarray) and not _has_quiz_form_footer_v3(nav, frame):
            from .quiz import visible_question_numbers

            qnos = visible_question_numbers(nav, frame)
            quiz_confirmed = (
                bool(qnos)
                or any(b.kind == "quiz" and b.status == "pending" and b.target_confirmed for b in blocks)
                or bool(nav.common_best(frame, "quiz_form_start"))
            )
            if quiz_confirmed and qnos:
                max_qno = max(qnos)
                missing_qnos: list[int] = []
                stagnant_steps = 0
                stationary_streak = 0
                lazy_waits = 0
                q_distance = 0.43
                base_gesture = {"lane": lane_override} if lane_override is not None else {}
                resumed_after_quiz = False
                while True:
                    nav.check_cancelled()
                    tracker.check_budget(kind="fast_forward")
                    tracker.fast_forward_steps += 1
                    prev_fp = compute_fingerprint(frame, area)
                    q_start, q_end = 0.88, 0.88 - q_distance
                    try:
                        after = nav.scroll(frame, start=q_start, end=q_end, settle=.55, **base_gesture)
                    except PageTimeout:
                        quiz_fast_forward = False
                        resumed_after_quiz = True
                        break
                    check(after)

                    after_fp = compute_fingerprint(after, area)
                    same_view = same_chapter_viewport(nav, frame, after, area)
                    same_fp = False if same_view else fingerprints_same(prev_fp, after_fp)

                    est_step = max(20, round(tracker.expected_displacement(q_distance) * 0.95))
                    measured = nav.list_shift(frame, after, area, 1) if hasattr(nav, "list_shift") else None
                    step_delta = measured if isinstance(measured, int) and measured > 8 else (0 if (same_view or same_fp) else est_step)

                    next_qnos = visible_question_numbers(nav, after)
                    footer_now = _has_quiz_form_footer_v3(nav, after)

                    if next_qnos and max(next_qnos) > max_qno:
                        if min(next_qnos) > max_qno + 1:
                            # Discontinuity detected: shorten swipe distance for next step and log missing qnos.
                            missing_qnos.extend(range(max_qno + 1, min(next_qnos)))
                            q_distance = 0.24
                        else:
                            q_distance = 0.43
                        max_qno = max(next_qnos)
                        stagnant_steps = 0
                        stationary_streak = 0
                        lazy_waits = 0
                    elif not footer_now:
                        if not same_view and not same_fp:
                            # Fingerprint changed but max_qno did not increase: possible lazy load.
                            nav.pause(.60)
                            settled = nav.capture()
                            check(settled)
                            settled_qnos = visible_question_numbers(nav, settled)
                            footer_now = _has_quiz_form_footer_v3(nav, settled)
                            if settled_qnos and max(settled_qnos) > max_qno:
                                if min(settled_qnos) > max_qno + 1:
                                    missing_qnos.extend(range(max_qno + 1, min(settled_qnos)))
                                max_qno = max(settled_qnos)
                                stagnant_steps = 0
                                lazy_waits = 0
                                after = settled
                            else:
                                lazy_waits += 1
                                stagnant_steps += 1
                                after = settled
                                if lazy_waits >= 3:
                                    tracker.gaps += 1
                                    coverage["gaps"] = tracker.gaps
                                    coverage["approximate"] = True
                                    lazy_waits = 0
                        else:
                            stationary_streak += 1
                            stagnant_steps += 1

                    advanced = False
                    if step_delta > 0:
                        tracker.advance(step_delta)
                        tracker.record_frame(after, masks=frame_masks(after))
                        frame = after
                        coverage["offsets"].append(tracker.offset)
                        coverage["visible_end"] = tracker.offset + frame.shape[0]
                        if recorder.active:
                            recorder.event("viewport", frame=recorder.frame(frame), offset=tracker.offset)
                        # The fast path may run across several screens. Hand each one to the
                        # caller so the inventory still observes every viewport instead of
                        # silently skipping the content between question-number jumps.
                        replacement = yield frame, tracker.offset
                        if replacement is not None:
                            frame = replacement
                        advanced = True

                    if footer_now:
                        frame = after
                        if not advanced:
                            replacement = yield frame, tracker.offset
                            if replacement is not None:
                                frame = replacement
                        coverage["quiz"] = {
                            "max_qno": max_qno,
                            "missing": sorted(set(missing_qnos)),
                            "footer": True,
                        }
                        # Check whether additional content exists below the quiz footer.
                        footer_fp = compute_fingerprint(frame, area)
                        probe = nav.scroll(frame, start=0.88, end=0.45, settle=.55, **base_gesture)
                        check(probe)
                        if same_chapter_viewport(nav, frame, probe, area) or fingerprints_same(
                            footer_fp, compute_fingerprint(probe, area)
                        ):
                            finish_scan("form_bounded")
                            return
                        probe_shift = nav.list_shift(frame, probe, area, 1) if hasattr(nav, "list_shift") else None
                        tracker.advance(probe_shift if isinstance(probe_shift, int) and probe_shift > 8 else est_step)
                        frame = probe
                        coverage["approximate"] = True
                        resumed_after_quiz = True
                        break

                    if stationary_streak >= 2:
                        coverage["quiz"] = {
                            "max_qno": max_qno,
                            "missing": sorted(set(missing_qnos)),
                            "footer": False,
                        }
                        finish_scan("stationary_bottom" if same_view else "stable_fingerprint")
                        return

                    if stagnant_steps >= QUIZ_QNO_STALL_LIMIT:
                        # A mixed page ends its inline quiz before the chapter ends, and a long
                        # quiz can end without a footer. Neither is a budget failure: stop the
                        # fast-forward, keep what was measured, and let the normal scan continue
                        # from the current viewport instead of failing the whole chapter.
                        coverage["quiz"] = {
                            "max_qno": max_qno,
                            "missing": sorted(set(missing_qnos)),
                            "footer": False,
                            "stalled": True,
                        }
                        coverage["approximate"] = True
                        quiz_fast_forward = False
                        resumed_after_quiz = True
                        frame = after
                        break

                if resumed_after_quiz:
                    continue

        # Only lengthen steps deep into the first form. Keep the smaller step
        # around short forms and subsequent boundaries in mixed chapters.
        quiz_start = any(block.kind == "quiz" and block.status == "pending" and block.target_confirmed
                         for block in blocks)
        if not quiz_footer_seen and (quiz_start or quiz_steps):
            quiz_footer_seen = bool(quiz_footers(nav, frame))
            quiz_steps += 1
        partial = any(block.status == "partial" and block.kind == "video" for block in blocks)
        frame, shift, end_method = move(frame, 1, partial=partial, current_blocks=blocks,
                                        inside_quiz=quiz_steps > 2 and not quiz_footer_seen)
        if not shift and coverage is not None and coverage.get("inner_steps", 0) < INNER_SCROLL_LIMIT:
            band = clipped_band(frame, content_scene(nav, frame), max(6, round(frame.shape[1] * .02)))
            if band is not None:
                after, inner_shift = scroll_inner(nav, frame, band, area)
                if inner_shift:
                    check(after)
                    coverage["inner_steps"] = coverage.get("inner_steps", 0) + 1
                    coverage["inner"] = True
                    frame, shift = after, inner_shift
        if not shift:
            if (
                not chapter_body_loading(nav, frame)
                and _network_ok(nav)
                and _has_verified_body_content(nav, frame, blocks)
            ):
                finish_scan(end_method or "stationary_bottom")
                return
            raise ReviewRequired("章节正文没有可验证的滚动终点")
        if coverage is not None and hasattr(frame, "shape") and shift >= round(frame.shape[0] * area[3]) - 64:
            if tracker.gaps == 0:
                tracker.gaps += 1
                coverage["gaps"] = tracker.gaps
                coverage["approximate"] = True
        if coverage is not None and not coverage.get("top") and up_stationary_clean and shift > 8:
            # First downward swipe succeeded cleanly after upward-stationary with no interceptor,
            # confirming the transient scrollbar had simply faded out at the true top.
            coverage["top"] = True
            coverage["top_evidence"] = "stationary_top"
        tracker.advance(shift)
