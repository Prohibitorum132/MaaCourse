"""Analyze one screenshot in a worker with no connection to Android."""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
from types import SimpleNamespace
import unicodedata

import numpy as np
from PIL import Image
from maa.controller import CustomController
from maa.define import LoggingLevelEnum
from maa.pipeline import JOCR, JRecognitionType
from maa.tasker import Tasker

from .device import RESOURCES, CourseError, MaaDevice, pixel_roi, read_config
from .device_worker import DeviceWorker
from .layouts import DIRECTORY, FLOW, TABS, decode_template, layout_base_mode, validate_layout
from .navigation import PLAY_SAMPLES


MAX_FRAME_PIXELS = 12_000_000
CHAPTER_NUMBER = re.compile(r"^([0-9]{1,3}(?:\s*[.．]\s*[0-9]{1,3}){1,3})(?![0-9.．])\s*(.*)")
CHAPTER_HEADING = re.compile(
    r"^(?:第\s*([一二三四五六七八九十百零〇两0-9]{1,6})\s*[章节讲篇单元]|专题\s*([一二三四五六七八九十百零〇两0-9]{1,6}))"
    r"(?:\s*[.．、:：\-]?\s*)(.*)"
)
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def chinese_to_int(token: str) -> int | None:
    token = token.strip()
    if not token:
        return None
    if token.isascii() and token.isdigit():
        value = int(token)
        return value if value > 0 else None
    total = 0
    current = 0
    seen_digit = False
    for ch in token:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
            seen_digit = True
        elif ch == "十":
            total += (current if seen_digit else 1) * 10
            current = 0
            seen_digit = False
        elif ch == "百":
            if not seen_digit:
                return None
            total += current * 100
            current = 0
            seen_digit = False
        else:
            return None
    total += current
    return total if total > 0 else None


def parse_chapter_number(text: str) -> tuple[str, str] | None:
    """Parse dotted numeric ('1.1') or Chinese heading ('第三章', '专题二') into (chapter_id, rest)."""
    cleaned = unicodedata.normalize("NFKC", text).strip()
    match = CHAPTER_NUMBER.match(cleaned)
    if match:
        chapter_id = re.sub(r"\s+", "", match[1]).replace("．", ".")
        return chapter_id, match[2]
    heading = CHAPTER_HEADING.match(cleaned)
    if heading:
        raw_num = heading[1] or heading[2]
        number = chinese_to_int(raw_num)
        if number is not None:
            return str(number), heading[3]
    return None
FILE_SUFFIX = re.compile(r"\.(?:pptx?|pdf|docx?|xlsx?)(?![\w.])", re.IGNORECASE)
FILE_SIZE = re.compile(r"^\d+(?:\.\d+)?\s*(?:KB|MB|GB)$", re.IGNORECASE)
TABS_FOUND = {
    "video": ("video_tab", "videos_active"), "quiz": ("quiz_tab", "quiz_active"),
    "handout": ("document_handout_tab", "document_handout_active"),
    "courseware": ("document_courseware_tab", "document_courseware_active"),
}


TAB_LABELS = {"视频": "video", "测验": "quiz", "讲义": "handout", "课件": "courseware"}


def tab_text_targets(device, frame, templates, anchor, *, strip=None, allow_unselected=False):
    from .device import Match

    height, width = frame.shape[:2]
    if strip is not None:
        top, bottom = strip
    elif anchor is not None:
        top = max(0, anchor.box[1] - round(height * .012))
        bottom = min(height, anchor.box[1] + anchor.box[3] + round(height * .012))
    else:
        top, bottom = round(height * .16), round(height * .36)
    region = frame[top:bottom].astype(np.int16)
    blue, green, red = region.transpose(2, 0, 1)
    selected = (blue >= 235) & (green >= 130) & (green <= 180) & (red <= 55)
    inactive = (blue >= 245) & (red >= 215) & (red <= 244) & (blue - red >= 12) & (green - red >= 3)
    selected_band = max(selected.sum(axis=1), default=0) >= width * .035
    inactive_band = max(inactive.sum(axis=1), default=0) >= width * .035
    if not (selected_band or inactive_band) or (not allow_unselected and not (selected_band and inactive_band)):
        return {}

    candidates = {}
    ambiguous = set()
    for hit in PageRecognizer(device).ocr(frame, roi=(0, top, width, bottom - top)):
        label = normalize(hit.text)
        x, y, w, h = hit.box
        if (not 1 <= len(label) <= 12 or not label.isalnum() or hit.score < .60
                or (anchor is not None and abs(y + h / 2 - anchor.center[1]) >= height * .027)):
            continue
        if strip is not None and (hit.score < .78 or x < width * .023 or x + w > width * .977):
            continue
        pad = max(2, round(width * .008))
        x0, x1 = max(0, x - pad), min(width, x + w + pad)
        y0, y1 = max(0, y - top - pad), min(bottom - top, y + h - top + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        active_score = selected[y0:y1, x0:x1].mean()
        inactive_score = inactive[y0:y1, x0:x1].mean()
        if max(active_score, inactive_score) < .36:
            continue
        name = TAB_LABELS.get(label, f"label:{label}")
        if any(tab != name and box.box[0] <= x + w / 2 <= box.box[0] + box.box[2]
               and abs(box.center[1] - (y + h / 2)) < height * .025 for tab, (box, _) in templates.items()):
            continue
        if name in candidates:
            ambiguous.add(name)
        box = (x, y, w, min(height - y, h + 2 * pad))
        candidates[name] = (Match(box, hit.score), active_score > inactive_score)

    candidates = {name: result for name, result in candidates.items() if name not in ambiguous}
    if len(candidates) >= 2 and sum(active for _, active in candidates.values()) != 1:
        from .tab_contrast import selected_by_contrast

        ordered = sorted(candidates.items(), key=lambda item: item[1][0].center[0])
        winner, _ = selected_by_contrast(frame, [hit.box for _, (hit, _) in ordered])
        if winner is not None:
            candidates = {name: (hit, idx == winner) for idx, (name, (hit, _)) in enumerate(ordered)}
    if not templates and not allow_unselected and not (any(active for _, active in candidates.values())
                              and any(not active for _, active in candidates.values())):
        return {}
    return candidates


@dataclass(frozen=True)
class Element:
    kind: str
    box: tuple
    evidence: str
    label: str = ""
    score: float | None = None
    confirmed: bool = True
    chapter: str = ""
    relation: str = "fixed"


@dataclass(frozen=True)
class Preview:
    page: str
    elements: tuple[Element, ...]
    chapter_candidates: tuple[Element, ...]
    course_title: str
    course_verified: bool
    notes: tuple[str, ...]


def normalize(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def rule_text_matches(expected, text):
    expected, text = (" ".join(unicodedata.normalize("NFKC", value).casefold().split()) for value in (expected, text))
    chapter = CHAPTER_NUMBER.fullmatch(expected)
    if chapter and not chapter[2]:
        actual = CHAPTER_NUMBER.match(text)
        return bool(actual and actual[1].replace(" ", "") == chapter[1].replace(" ", ""))
    return bool(expected and expected in text)


def combined(boxes):
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    return (left, top, max(x + w for x, _, w, _ in boxes) - left,
            max(y + h for _, y, _, h in boxes) - top)


def center_y(box):
    return box[1] + box[3] / 2


def shared_attachment_card(frame, upper, lower):
    width = frame.shape[1]
    left = min(upper[0], lower[0])
    # A common pale gutter is evidence that a slightly indented OCR line
    # belongs to the same attachment card.
    gutter = frame[round(center_y(upper)):round(center_y(lower)),
                   max(0, left - round(width * .015)):max(0, left - round(width * .006))]
    if not gutter.size:
        return False
    low, high = gutter.min(axis=2), gutter.max(axis=2)
    return bool(np.mean((low >= 224) & (high <= 249) & (high - low <= 13)) >= .90)


def inside(box, region):
    x, y, w, h = box
    left, top, width, height = region
    return left <= x + w / 2 <= left + width and top <= y + h / 2 <= top + height


def same_spot(first, second):
    return inside(first, second) or inside(second, first)


def bbox_element(kind, hit, evidence, **kwargs):
    return Element(kind, tuple(hit.box), evidence, score=float(hit.score), **kwargs)


def preview_scale(size):
    return min(720 / min(size), 1800 / max(size))


class ScreenshotController(CustomController):
    def connect(self):
        return True

    def request_uuid(self):
        return "maacourse-preview"

    def unavailable(self, *_args):
        return False

    start_app = stop_app = screencap = click = swipe = unavailable
    touch_down = touch_move = touch_up = click_key = input_text = key_down = key_up = unavailable


def preview_worker(pipe):
    if os.name != "nt":
        os.setsid()
    try:
        request = pipe.recv()
        if request is None:
            return
        operation, payload, _ = request
        if operation == "pipeline_node":
            log_dir, args = payload
        elif operation != "preview":
            raise ValueError("预览仅支持截图识别")
        elif len(payload) == 7:
            image, original_size, layouts, titles, course_sample, log_dir, snapshot = payload
        else:
            image, original_size, layouts, titles, course_sample, log_dir = payload
            snapshot = None
        os.chdir(log_dir)
        Tasker.set_stdout_level(LoggingLevelEnum.Off)
        Tasker.set_log_dir(Path(log_dir))
        controller = ScreenshotController()
        if not controller.post_connection().wait().succeeded:
            raise CourseError("无法启动离线识别器")
        device = MaaDevice(controller)
        if operation == "pipeline_node":
            result = inspect_pipeline_node(*args, device=device)
        else:
            result = PageRecognizer(device).inspect(
                image, original_size, layouts, titles, course_sample, snapshot=snapshot
            )
        pipe.send((True, result))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        pipe.send((False, (None, str(error))))
    finally:
        pipe.close()


def recognize_page(image, layouts, titles=(), course_sample=None, *, cancel=None, snapshot=None):
    if min(image.size) < 160 or image.width * image.height > MAX_FRAME_PIXELS:
        raise ValueError("请选择短边至少 160 像素、总像素不超过 1200 万的应用截图")
    size = image.size
    scale = preview_scale(size)
    image = image.convert("RGB").resize(tuple(round(side * scale) for side in size), Image.Resampling.LANCZOS)
    with TemporaryDirectory(prefix="maacourse-preview-") as log_dir:
        worker = DeviceWorker(target=preview_worker)
        worker.bind(None, cancel)
        try:
            return worker.call(
                "preview", image, size, layouts, titles, course_sample, log_dir, snapshot,
                name="页面识别", limit=35,
            )
        finally:
            worker.close()


def inspect_pipeline_node(document, node_id, frame, snapshot, anchor, course_name, *, device=None):
    from .pipeline_runner import PipelineRunner

    def ignore(*_args):
        pass

    nav = SimpleNamespace(report=ignore, pause=ignore, click=ignore, capture=lambda: frame)
    if device is not None:
        nav.device = device
    runner = PipelineRunner(nav, document, course_name=course_name)
    runner.ctx.last_box = anchor
    result = runner.run_single_node(node_id, frame=frame, snapshot=snapshot)
    return result, runner.ctx.last_box


def recognize_pipeline_node(document, node_id, frame, snapshot, anchor, course_name, *, cancel=None):
    with TemporaryDirectory(prefix="maacourse-preview-") as log_dir:
        worker = DeviceWorker(target=preview_worker)
        worker.bind(None, cancel)
        try:
            return worker.call(
                "pipeline_node", log_dir, (document, node_id, frame, snapshot, anchor, course_name),
                name="流程节点识别", limit=35,
            )
        finally:
            worker.close()


def recognize_sequence(images, layouts, titles=(), course_sample=None, *, cancel=None):
    from .flow_media import BODY_AREA
    from .navigation import CourseNavigation

    previous = None
    results = []
    for image in images:
        if cancel is not None and cancel.is_set():
            return ()
        result = recognize_page(image, layouts, titles, course_sample, cancel=cancel)
        scale = preview_scale(image.size)
        pixels = np.asarray(image.convert("RGB").resize(tuple(round(side * scale) for side in image.size)))
        previous_title = tuple(e.chapter for e in results[-1].elements if e.kind == "chapter_title") if results else ()
        title = tuple(e.chapter for e in result.elements if e.kind == "chapter_title")
        note = "序列起点，整章覆盖待核对。"
        if previous is not None:
            shift = None
            if result.page == results[-1].page == FLOW and title and title == previous_title:
                shift = CourseNavigation.list_shift(previous, pixels, BODY_AREA, 1)
            note = f"已核对与前一画面的重叠，向下位移 {shift} 像素。" if shift else "与前一画面的连续覆盖待核对。"
        results.append(replace(result, notes=(*result.notes, note)))
        previous = pixels
    return tuple(results)


class PageRecognizer:
    def __init__(self, device):
        self.device = device
        self.common = read_config("recognition.json")

    def match(self, frame, name):
        spec = self.common[name]
        return self.device.match(frame, f"chaoxing/{name}.png", spec["roi"], spec["threshold"],
                                 method=spec.get("method", 5), green_mask=spec.get("green_mask", False))

    def best(self, frame, name):
        return max(self.match(frame, name), key=lambda hit: hit.score, default=None)

    def ocr(self, frame, *, roi=(0, 0, 0, 0), single=False):
        return self.device.recognize(
            frame, JRecognitionType.OCR, JOCR(model="preview_zh", threshold=.56, roi=roi, only_rec=single), "OCR"
        )

    def inspect(self, image, size, layouts, titles, course_sample, *, snapshot=None):
        for layout in layouts:
            validate_layout(layout)
        frame = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        height, width = frame.shape[:2]
        lines = sorted(self.ocr(frame), key=lambda hit: (hit.box[1], hit.box[0]))
        title_region = pixel_roi(frame, (.09, .042, .78, .078))
        header = [line for line in lines if inside(line.box, title_region)]
        title = "".join(line.text for line in header)
        course_verified = bool(titles and normalize(title) and normalize(title) in {normalize(t) for t in titles})
        sample_hit = None
        if course_sample is not None:
            image_sample, region, threshold = course_sample
            sample_hit = self.custom_match(frame, image_sample, region, threshold, "course.png")
            course_verified |= bool(sample_hit)

        selected = self.best(frame, "chapters_active")
        if selected is None:
            from .tab_contrast import selected_by_contrast

            nav_labels = {"任务", "知识图谱", "章节", "更多"}
            tab_rows = {}
            for line in lines:
                txt = line.text.strip()
                if txt in nav_labels and height * 0.16 <= line.box[1] <= height * 0.62:
                    tab_rows.setdefault(round(line.box[1] / max(1.0, height * 0.02)), []).append(line)
            group = max(tab_rows.values(), key=len, default=())
            if len(group) >= 2:
                ordered = sorted(group, key=lambda line: line.box[0])
                winner, _ = selected_by_contrast(frame, [tuple(line.box) for line in ordered])
                if winner is not None and ordered[winner].text.strip() == "章节":
                    from .device import Match

                    ch = ordered[winner]
                    selected = Match(tuple(ch.box), float(ch.score))
        progress = self.best(frame, "chapters_ready")
        chapter_rows = self.chapter_rows(frame, lines, selected, progress) if selected else []
        inner_header = any(normalize(line.text) == "章节" for line in header)
        discussion = any(normalize(line.text) == "讨论" and inside(line.box, pixel_roi(frame, (.82, .038, .18, .105)))
                         for line in lines)
        tab_targets = {}
        for tab, (inactive, active) in TABS_FOUND.items():
            selected_tab = self.best(frame, active)
            if hit := selected_tab or self.best(frame, inactive):
                tab_targets[tab] = (hit, selected_tab is not None)
        anchor = next((hit for hit, active in tab_targets.values() if active), None)
        for tab, target in tab_text_targets(self.device, frame, tab_targets, anchor).items():
            tab_targets.setdefault(tab, target)
        tabs = [hit for hit, _ in tab_targets.values()]
        notes = ["结果仅覆盖当前截图。"]
        elements = []
        candidates = []
        if (selected and (progress or chapter_rows)) and not (inner_header and discussion):
            page = DIRECTORY
            elements.append(bbox_element("tab", selected, "已选中的章节标签", label="章节"))
            if sample_hit:
                elements.append(bbox_element("course_title", sample_hit[0], "课程标题样本", label=title))
            elif header:
                elements.append(Element("course_title", combined([tuple(line.box) for line in header]), "页头 OCR",
                                        title, min(line.score for line in header), course_verified))
            if titles and not course_verified:
                notes.append("页头未与当前课程或别名核对，确认课程后再采用章节。")
            for row in chapter_rows:
                elements.append(row)
                candidates.append(row)
                if badge := self.badge(frame, row):
                    elements.append(badge)
        elif len(tabs) >= 2:
            page = TABS
            elements.extend(bbox_element("tab", hit, "正文标签模板") for hit in tabs)
            top = max(hit.box[1] + hit.box[3] for hit in tabs) / height
            elements.extend(self.content(frame, lines, include_embedded=True, flow=True, top=top))
        elif inner_header and discussion:
            page = FLOW
            elements.extend(self.content(frame, lines, include_embedded=True, flow=True))
            if not any(element.kind != "chapter_title" for element in elements):
                notes.append("已识别无标签页头，正文元素仍需核对。")
        else:
            page = "unknown"
            notes.append("页面锚点不足，请确认截图包含学习通应用页头及正文。")

        # Support user-defined v2 Base Layout entry_guard classification when built-in anchors do not claim the page.
        if page == "unknown" and layouts:
            from .layout_runtime import LayoutRuntime

            matched_id, matched_bp, guard_notes = LayoutRuntime.classify_page(
                frame, layouts, lines=lines, snapshot=snapshot, recognizer=self,
            )
            if matched_id is not None and matched_bp is not None:
                page = matched_id
                notes[-1] = f"已通过自定义布局锚点识别页面（{matched_bp['name']}）。"
                if guard_notes:
                    notes.append("命中锚点：" + "、".join(guard_notes[:4]))

        for layout in layouts:
            base_mode = layout_base_mode(layout)
            if layout.get("id") == page or base_mode == page or page == "unknown":
                elements.extend(self.custom_elements(frame, lines, layout, snapshot=snapshot))
        elements = self.associate(elements, flow=page in {FLOW, TABS})
        if any(element.kind == "video" and not element.confirmed for element in elements):
            notes.append("有视频的任务点未可靠配对，请保留为候选。")
        if any(element.kind == "embedded" and not element.confirmed for element in elements):
            notes.append("内嵌课件候选需人工确认。")

        factor_x, factor_y = size[0] / width, size[1] / height
        def original(element):
            x, y, w, h = element.box
            return replace(element, box=(round(x * factor_x), round(y * factor_y),
                                         round((x + w) * factor_x) - round(x * factor_x),
                                         round((y + h) * factor_y) - round(y * factor_y)))
        return Preview(page, tuple(map(original, sorted(elements, key=lambda e: e.box[1]))),
                       tuple(map(original, candidates)), title if page == DIRECTORY else "",
                       course_verified if page == DIRECTORY else False, tuple(notes))

    def chapter_rows(self, frame, lines, selected, progress):
        height, width = frame.shape[:2]
        marker = progress or selected
        y_min = marker.box[1] + marker.box[3]
        rows = []
        for line in lines:
            x, y, w, h = line.box
            parsed = parse_chapter_number(line.text)
            if parsed and .11 * width <= x <= .29 * width and y_min <= y and y + h <= height - 4:
                chapter, tail_text = parsed
                if any(row.chapter == chapter for row in rows):
                    continue
                name = tail_text.strip(" ：:、")
                boxes = [tuple(line.box)]
                right = x + w
                for tail in sorted(lines, key=lambda hit: hit.box[0]):
                    tx, _, tw, _ = tail.box
                    if (tail is not line and right - 3 <= tx <= right + .095 * width
                            and abs(center_y(tail.box) - center_y(line.box)) <= .013 * height):
                        name = f"{name} {tail.text.strip()}".strip()
                        boxes.append(tuple(tail.box))
                        right = tx + tw
                for next_line in lines:
                    nx, ny, nw, nh = next_line.box
                    if (name and .21 * width <= nx <= .32 * width and 0 < ny - y - h < .028 * height
                            and not parse_chapter_number(next_line.text) and nw < (right - x) * .67):
                        name += next_line.text.strip()
                        boxes.append(tuple(next_line.box))
                        break
                rows.append(Element("chapter_row", combined(boxes), "章节编号 OCR，可人工校正",
                                    name, line.score, False, chapter))
        return rows

    @staticmethod
    def badge_bounds(frame, row):
        width = frame.shape[1]
        x, y, _, _ = row.box
        return round(width * .045), y - 16, min(x, round(width * .13)), y + 46

    @classmethod
    def blank_chapter_badge(cls, frame, row):
        left, top, right, bottom = cls.badge_bounds(frame, row)
        height, width = frame.shape[:2]
        if top < 0 or bottom > height or right - left < width * .055:
            return False
        patch = frame[top:bottom, left:right].astype(np.int16)
        low, high = patch.min(axis=2), patch.max(axis=2)
        # The grey connector is visible even when the chapter has no task badge.
        return bool(np.mean(low >= 220) >= .90 and np.mean(high - low > 20) <= .005
                    and np.mean(low < 160) <= .01)

    def badge(self, frame, row, *, read_digits=True):
        left, top, right, bottom = self.badge_bounds(frame, row)
        top, bottom = max(0, top), min(frame.shape[0], bottom)
        if right <= left or bottom <= top:
            return None
        blue, green, red = frame[top:bottom, left:right].astype(np.int16).transpose(2, 0, 1)
        orange = (red >= 228) & (green >= 109) & (green < 219) & (green - blue > 40)
        green_badge = (green > 135) & (green - red > 65) & (green - blue > 42)
        for mask, state in ((orange, "橙色徽标"), (green_badge, "绿色徽标")):
            ys, xs = np.nonzero(mask)
            if len(xs) < 115:
                continue
            box = (int(left + xs.min()), int(top + ys.min()), int(xs.max() - xs.min() + 1),
                   int(ys.max() - ys.min() + 1))
            patch = frame[box[1]:box[1] + box[3], box[0]:box[0] + box[2]]
            digits = self.badge_digits(patch) if read_digits and state == "橙色徽标" else ""
            return Element("chapter_badge", box, "仅在同一章节行的左侧取证", f"{state} {digits}".strip(),
                           chapter=row.chapter, relation="row")
        return None

    def badge_digits(self, patch):
        height, width = patch.shape[:2]
        yy, xx = np.ogrid[-1:1:complex(height), -1:1:complex(width)]
        glyph = (patch.min(axis=2) > 218) & (xx ** 2 + yy ** 2 <= .66)
        columns = glyph.sum(axis=0) >= max(2, round(height * .09))
        groups = np.count_nonzero(columns & ~np.r_[False, columns[:-1]])
        if not 1 <= groups <= 3:
            return ""
        ys, xs = np.nonzero(glyph)
        if ys.max() - ys.min() < height * .28:
            return ""
        ink = (~glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).astype(np.uint8) * 255
        canvas = np.pad(ink, 4, constant_values=255).repeat(3, axis=0).repeat(3, axis=1)
        bgr = np.repeat(canvas[:, :, None], 3, axis=2)
        hits = self.device.recognize(bgr, JRecognitionType.OCR, JOCR(threshold=.91, only_rec=True), "徽标数字")
        return next((hit.text for hit in hits if len(hit.text) == groups and re.fullmatch(r"[1-9][0-9]*", hit.text)), "")

    def content(self, frame, lines, *, include_embedded, flow=False, top=None, markers=None, play=None):
        height, width = frame.shape[:2]
        top = (.198 if flow else self.common["play_cover"]["roi"][1]) if top is None else top
        elements = []
        for line in lines:
            value = unicodedata.normalize("NFKC", line.text)
            if inside(line.box, pixel_roi(frame, (.03, .125, .89, .10))) and (parsed := parse_chapter_number(value)):
                elements.append(bbox_element("chapter_title", line, "正文标题 OCR", label=value, chapter=parsed[0]))
            if FILE_SUFFIX.search(value) and line.box[0] >= width * .12:
                size = next((item for item in lines if FILE_SIZE.fullmatch(item.text.strip())
                             and 0 < item.box[1] - line.box[1] < .07 * height
                             and abs(item.box[0] - line.box[0]) < width * .16), None)
                filename = value
                boxes = [tuple(line.box)]
                if size:
                    previous_line = max((item for item in lines if
                                         0 <= line.box[1] - item.box[1] - item.box[3] < .015 * height
                                         and not FILE_SUFFIX.search(item.text) and not FILE_SIZE.fullmatch(item.text.strip())
                                         and (abs(item.box[0] - line.box[0]) < .025 * width
                                              or (abs(item.box[0] - line.box[0]) < .055 * width
                                                  and item.box[2] >= .25 * width
                                                  and shared_attachment_card(frame, item.box, line.box)))),
                                        key=lambda item: (item.box[1] + item.box[3], item.score), default=None)
                    if previous_line:
                        filename = unicodedata.normalize("NFKC", previous_line.text).strip() + filename
                        boxes.append(tuple(previous_line.box))
                if size:
                    boxes.append(tuple(size.box))
                box = combined(boxes)
                elements.append(Element("attachment", box, "文件后缀和大小" if size else "文件后缀",
                                        filename, line.score, size is not None))
            if normalize(value) in {"章节测验", "由此作答", "测验待完成"}:
                elements.append(bbox_element("quiz", line, "测验文字", label=value))
            if any(word in value for word in ("加载失败", "网络异常", "网络连接失败")):
                elements.append(bbox_element("error", line, "异常提示文字", label=value))
            if flow and any(word in value for word in ("观看时长", "视频不可")):
                elements.append(bbox_element("condition", line, "视频条件文字", label=value))

        if not any(e.kind == "quiz" for e in elements):
            if form := self.best(frame, "quiz_form_start"):
                elements.append(bbox_element("quiz", form, "由此作答模板"))
            elif footer := self.best(frame, "quiz_submit"):
                save = self.best(frame, "quiz_save")
                if save and abs(save.center[1] - footer.center[1]) <= 8:
                    elements.append(bbox_element("quiz", footer, "同一行的保存与提交按钮。此前题目还需扫描",
                                                 confirmed=False))

        if markers is None:
            markers = [(hit, status) for name, status in (("video_task_pending", True), ("video_task_done", False))
                       for hit in self.match(frame, name)]
            if flow:
                from .flow_media import colored_task_markers

                markers += [(hit, pending) for hit, pending in colored_task_markers(frame, lines, round(height * top))
                            if all(abs(hit.center[1] - prior.center[1]) > width * .028 for prior, _ in markers)]
        for hit, pending in markers:
            evidence = "任务点模板" if hit.score != .81 else "任务点文字及颜色"
            elements.append(bbox_element("pending" if pending else "done", hit, evidence, relation="block"))
        if play is None:
            area = (.035, top, .93, 1 - top) if flow else self.common["play_cover"]["roi"]
            play = self.device.match_templates(frame, [f"chaoxing/{name}.png" for name in PLAY_SAMPLES], area,
                                               [self.common[name]["threshold"] for name in PLAY_SAMPLES])
            if flow:
                from .flow_media import play_glyphs

                play = [*play, *play_glyphs(frame, round(height * top))]
        videos = []
        for hit in sorted(play, key=lambda hit: -hit.score):
            if not any(abs(hit.center[0] - (e.box[0] + e.box[2] / 2)) <= width / 30
                       and abs(hit.center[1] - center_y(e.box)) <= width / 30 for e in videos):
                evidence = "播放三角形" if hit.score == .80 else "播放按钮模板"
                videos.append(bbox_element("video", hit, evidence, confirmed=False))
        elements.extend(videos)
        if include_embedded:
            elements.extend(self.slide_candidates(frame, lines, videos, top=top))
        return elements

    @staticmethod
    def slide_candidates(frame, lines, videos, *, top=.18):
        height, width = frame.shape[:2]
        zone = frame[:, round(width * .08):round(width * .92):4].astype(np.int16)
        saturated = (zone.max(axis=2) - zone.min(axis=2) > 40) & (zone.min(axis=2) < 158)
        color = np.median(zone, axis=1)
        flat = (np.abs(zone - color[:, None]).max(axis=2) < 16) & saturated
        rows = np.flatnonzero((flat.mean(axis=1) > .77) & (np.arange(height) > height * top))
        for span in np.split(rows, np.flatnonzero(np.diff(rows) > .03 * height) + 1):
            if not len(span) or len(span) < .035 * height:
                continue
            top, bottom = int(span[0]), int(span[-1])
            box = (round(width * .05), top, round(width * .90), bottom - top + 1)
            if any(top - .13 * height < center_y(video.box) < bottom + .13 * height for video in videos):
                continue
            label = next((line.text for line in lines if inside(line.box, box)), "")
            yield Element("embedded", box, "宽幅色块疑似课件，请人工确认", label, confirmed=False)

    def custom_match(self, frame, image, region, threshold, name):
        roi = pixel_roi(frame, region)
        if image.width > roi[2] or image.height > roi[3]:
            return []
        template = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        key = f"preview/{name}"
        if not self.device.resource.override_image(key, template):
            raise CourseError("无法装载布局模板")
        return sorted(self.device.match(frame, key, region, threshold), key=lambda hit: -hit.score)

    def custom_elements(self, frame, lines, layout, *, snapshot=None):
        from .template_resolver import resolve_rules
        yield from resolve_rules(self, frame, lines, layout, snapshot=snapshot)

    @staticmethod
    def associate(elements, *, flow=False):
        unique = []
        for element in elements:
            if not any(element.kind == other.kind and same_spot(element.box, other.box) for other in unique):
                unique.append(element)
        ordered = sorted(unique, key=lambda e: center_y(e.box))
        markers = []
        result = []
        for element in ordered:
            if element.kind in {"pending", "done"} and element.relation == "block" and element.confirmed:
                markers.append(element)
            if element.kind == "chapter_badge" and element.relation == "row" and not element.chapter:
                rows = [row for row in unique if row.kind == "chapter_row" and element.box[0] < row.box[0]
                        and row.box[1] - 12 <= center_y(element.box) <= row.box[1] + 45]
                if len(rows) == 1:
                    element = replace(element, chapter=rows[0].chapter)
                else:
                    element = replace(element, confirmed=False)
            if element.kind == "video":
                nearby = [marker for marker in markers if center_y(marker.box) < element.box[1]
                          and (flow or center_y(element.box) - center_y(marker.box) < 555)]
                if len(nearby) == 1 and not element.evidence.startswith(("自定义", "手动")):
                    state = "待完成" if nearby[0].kind == "pending" else "已完成"
                    element = replace(element, confirmed=True, label=state,
                                      evidence=f"{element.evidence}及同内容块的任务点")
                markers.clear()
            elif element.kind in {"attachment", "quiz", "embedded", "boundary"} and element.confirmed:
                markers.clear()
            result.append(element)
        return result
