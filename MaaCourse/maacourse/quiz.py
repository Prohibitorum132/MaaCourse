import json
import re
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from maa.pipeline import JOCR, JRecognitionType
from PIL import Image

from .ai import AnalysisResult, analyze_image
from .device import AdbDisconnected, CourseError, TextInputError
from .layouts import FLOW
from .navigation import Cancelled, PageTimeout, sparse_list_shift
from .progress import ReviewRequired


QUESTION_TYPES = {"single": "单选题", "multiple": "多选题", "judge": "判断题", "blank": "填空题"}
QNO_HEADER_PATTERN = re.compile(
    r"^\s*(\d{1,3})\s*[.．、]?\s*[\[【]\s*(?:单选题|多选题|判断题|填空题|简答题|论述题|问答题|阅读理解|完形填空|名词解释|单选|多选|判断|填空)"
)
CHAPTER_BANNER = (0.03, 0.12, 0.93, 0.095)
SCROLL_LIMIT = 160
FLOW_SCROLL_LIMIT = 240
FLOW_QUIZ_MAX_HEIGHT = 90_000


class QuizReviewRequired(ReviewRequired):
    category = "quiz_review"


class QuizOverlapUnknown(QuizReviewRequired):
    pass


def quiz_diagnostic(nav, **detail):
    if getattr(nav, "debug_quiz", None) is True:
        nav.quiz_diagnostic(json.dumps(detail, ensure_ascii=False))


@dataclass(frozen=True)
class Choice:
    x: int
    y: int
    selected: bool

    @property
    def center(self):
        return self.x, self.y


@dataclass
class Question:
    number: int
    kind: str
    image: np.ndarray | Path | None
    choices: tuple[Choice, ...]
    blanks: tuple[tuple[int, int], ...] = ()
    top: int = 0
    letters: tuple[str | None, ...] | None = None
    signature: bytes | None = None


@dataclass(frozen=True)
class Fill:
    x: int
    y: int
    text: str
    index: int = 1


@dataclass
class QuizProgress:
    reference: np.ndarray | None = None
    questions: list[Question] = field(default_factory=list)
    answers: dict[int, AnalysisResult] = field(default_factory=dict)
    verified: set[int] = field(default_factory=set)
    issues: dict[int, str] = field(default_factory=dict)
    existing_choices: dict[int, frozenset[str]] = field(default_factory=dict)
    fill_checkpoint: tuple[int, int] | None = None
    option_proofs: dict = field(default_factory=dict)
    verified_footer: np.ndarray | None = None
    on_reference: object = None
    dirty: bool = False
    checkpoint: "QuizCheckpoint | None" = None

    def issue(self, nav, number, reason):
        self.issues.setdefault(number, reason)
        nav.report(f"第 {number} 题需核对（{reason}）")

    def verify(self, nav, number):
        self.verified.add(number)
        nav.report(f"第 {number} 题已核实（{len(self.verified)}/{len(self.questions)} 题）")


@dataclass
class QuizCheckpoint:
    anchor: np.ndarray
    top: int
    offset: int
    covered: int
    origin: int
    buffer: np.ndarray
    questions: tuple[Question, ...]
    number: int

    def locate(self, nav, frame):
        height = frame.shape[0]
        area = (0.19, self.top / height, 0.72, 1 - self.top / height)

        def inspect(navigation, image):
            if not navigation.same_list(self.anchor, image, area):
                return False
            body = image[self.top:]
            return any(question_number(navigation, body, box) == self.number
                       for box, _ in question_headers(navigation, body, len(body)))

        return seek_quiz(nav, frame, inspect, limit=12)


def _same_quiz_heading(actual, expected):
    if actual is None or expected is None:
        return False
    if actual == expected:
        return True
    from .flow_media import clean_quiz_label

    cleaned_actual = clean_quiz_label(actual)
    cleaned_expected = clean_quiz_label(expected)
    return bool(cleaned_actual and cleaned_actual == cleaned_expected)


@dataclass
class QuizScope:
    heading: str
    anchor_y: float
    next_anchor: float | None
    frame: object
    offset: float | None

    def observe(self, nav, frame, *, direction=None):
        if frame is self.frame:
            return self.offset
        from .flow_media import chapter_body_area, quiz_heading

        region = chapter_body_area(nav, frame)
        # Toggling a choice changes the left control column without scrolling.
        text_region = (.192, region[1], .72, region[3])
        if self.offset is not None and (nav.same_list(self.frame, frame, region)
                                        or (direction is None and nav.same_list(self.frame, frame, text_region))):
            self.frame = frame
            return self.offset
        if self.offset is not None and direction is not None:
            shift = nav.list_shift(self.frame, frame, region, direction)
            if not shift:
                shift = sparse_quiz_shift(self.frame, frame, region, down=direction > 0)
            if shift:
                self.frame = frame
                self.offset += direction * shift
                return self.offset
        self.frame = frame
        self.offset = None
        # Re-anchor only on this uniquely named form. Footer buttons alone have no identity.
        anchors = [hit for marker in ("quiz_form_start", "quiz_finished") for hit in nav.common_matches(frame, marker)
                   if _same_quiz_heading(quiz_heading(nav, frame, hit), self.heading)]
        if len(anchors) == 1:
            self.offset = self.anchor_y - anchors[0].center[1]
        return self.offset

    def allows(self, nav, frame, y):
        offset = self.observe(nav, frame)
        if offset is None:
            return False
        position = offset + y
        return (position > self.anchor_y - 24
                and (self.next_anchor is None or position < self.next_anchor - 16))


def quiz_top(nav, frame):
    return quiz_status(nav, frame, "quiz_finished") or quiz_status(nav, frame, "quiz_form_start")


def quiz_status(nav, frame, marker):
    heading = getattr(nav, "quiz_heading", None)
    if not isinstance(heading, str):
        return nav.common_best(frame, marker)
    from .flow_media import quiz_heading

    matches = [hit for hit in nav.common_matches(frame, marker)
               if _same_quiz_heading(quiz_heading(nav, frame, hit), heading)]
    if len(matches) != 1:
        return None
    scope = getattr(nav, "quiz_scope", None)
    if isinstance(scope, QuizScope) and not scope.allows(nav, frame, matches[0].center[1]):
        return None
    return matches[0]


def quiz_footer(nav, frame):
    if isinstance(getattr(nav, "quiz_heading", None), str):
        from .flow_media import quiz_heading

        pairs = [submit for submit in nav.common_matches(frame, "quiz_submit")
                 if sum(abs(save.center[1] - submit.center[1]) <= 8
                        for save in nav.common_matches(frame, "quiz_save")) == 1]
        scope = getattr(nav, "quiz_scope", None)
        if isinstance(scope, QuizScope):
            pairs = [hit for hit in pairs if scope.allows(nav, frame, hit.center[1])]
        if len(pairs) != 1:
            return None
        for hit in nav.common_matches(frame, "quiz_form_start"):
            if hit.center[1] >= pairs[0].center[1]:
                continue
            title = quiz_heading(nav, frame, hit)
            if _same_quiz_heading(title, nav.quiz_heading):
                continue
            if isinstance(scope, QuizScope) and scope.offset is not None:
                relative = scope.offset + hit.center[1] - scope.anchor_y
                if relative < -24 or (title is None and abs(relative) <= 24):
                    continue
            raise QuizReviewRequired("无法确认保存和提交按钮属于原测验")
        return pairs[0]
    submit = nav.common_best(frame, "quiz_submit")
    save = nav.common_best(frame, "quiz_save")
    if submit and save and abs(submit.center[1] - save.center[1]) <= 8:
        return submit
    return None


def flow_quiz_top(nav, frame):
    if nav.flow_page(frame):
        return quiz_top(nav, frame)
    return None


def shared_chapter_body(nav):
    return getattr(nav, "content_layout", None) == FLOW or isinstance(getattr(nav, "active_content_tab", None), str)


def quiz_body(nav, frame):
    if shared_chapter_body(nav):
        if not nav.flow_page(frame):
            raise QuizReviewRequired("无法确认仍在原章节的测验")
        return nav.video_body_top(frame)
    tab = nav.common_best(frame, "quiz_active")
    if not tab:
        raise QuizReviewRequired("无法确认仍在章节测验页面")
    _, y, _, height = tab.box
    return y + height


def quiz_layout(nav, frame):
    top = quiz_body(nav, frame)
    height = frame.shape[0]
    return top, (0.06, top / height, 0.88, (height - top) / height)


def same_quiz(nav, reference, frame):
    if shared_chapter_body(nav):
        from .flow_media import FLOW_BANNER

        if not nav.flow_page(frame) or not nav.same_list(reference, frame, FLOW_BANNER):
            return False
        scope = getattr(nav, "quiz_scope", None)
        if isinstance(scope, QuizScope):
            offset = scope.observe(nav, frame)
            return offset is not None and (scope.next_anchor is None
                                          or offset + nav.video_body_top(frame) < scope.next_anchor)
        return True
    return bool(nav.common_best(frame, "quiz_active") and nav.same_list(reference, frame, CHAPTER_BANNER))


def seek_quiz(nav, frame, inspect, *, down=False, limit=None):
    reference = frame
    _, area = quiz_layout(nav, frame)
    def checked(image):
        if not same_quiz(nav, reference, image):
            raise QuizReviewRequired("测验页面发生变化，请核对当前章节")
        return image if inspect(nav, image) else None

    try:
        return nav.scan_list(frame, checked, area=area, limit=limit, prefer_down=down,
                             edges=lambda image: (bool(quiz_top(nav, image)), bool(quiz_footer(nav, image))))
    except PageTimeout as error:
        raise QuizOverlapUnknown(str(error)) from error


def check_quiz_completion(nav, reference):
    frame = nav.capture()
    if not same_quiz(nav, reference, frame):
        raise QuizReviewRequired("请在模拟器打开原章节的「测验」页，并确认已处理提交弹窗")

    flow = shared_chapter_body(nav)

    def submitted(navigation, image):
        if quiz_status(navigation, image, "quiz_finished"):
            return True
        if quiz_status(navigation, image, "quiz_form_start") or (not flow and quiz_footer(navigation, image)):
            raise QuizReviewRequired("模拟器仍显示答题表单，请先点击「提交」并确认")
        return False

    if submitted(nav, frame):
        return True
    return seek_quiz(nav, frame, submitted, limit=None if flow else 3) is not None


def save_quiz_draft(nav, reference):
    if getattr(nav, "read_only", False):
        nav.require_writable("保存测验草稿")
    def footer(_nav, frame):
        if not same_quiz(nav, reference, frame):
            raise QuizReviewRequired("保存前无法确认原测验")
        return quiz_footer(nav, frame)

    frame = seek_quiz(nav, nav.capture(), footer, down=True)
    if frame is None:
        raise QuizReviewRequired("无法确认测验底部，已保留现有答案")
    submit = footer(nav, frame)
    saves = [hit for hit in nav.common_matches(frame, "quiz_save")
             if abs(hit.center[1] - submit.center[1]) <= 8 and hit.box != submit.box]
    if len(saves) != 1:
        raise QuizReviewRequired("无法唯一定位保存按钮，已保留现有答案")
    nav.click(saves[0].center)

    def inspect(image):
        hits = nav.device.recognize(image, JRecognitionType.OCR,
                                    JOCR(model="preview_zh", threshold=0.85), "核对测验保存")
        labels = [(re.sub(r"\s+", "", hit.text).strip("？?。！!"), hit.box) for hit in hits]
        if any("提交" in label and ("确认" in label or "确定" in label) for label, _ in labels):
            raise QuizReviewRequired("检测到提交确认，已保留当前页面")
        buttons = [box for label, box in labels if label in {"确认", "确定"}]
        if any(label in {"保存成功", "已保存", "答案已保存", "暂存成功", "草稿已保存"} for label, _ in labels):
            return "saved", buttons[0] if len(buttons) == 1 else None
        if any(label in {"是否保存", "是否保存答案", "确认保存", "确定保存", "确定保存答案",
                         "是否保存当前答案", "确认保存答案"} for label, _ in labels):
            if len(buttons) == 1 and any(label == "取消" for label, _ in labels):
                return "confirm", buttons[0]
        return None

    def confirm(box):
        x, y, w, h = box
        nav.click((x + w // 2, y + h // 2))

    try:
        _, (status, button) = nav.wait_for(inspect, "未确认保存结果", 4, interval=0.25)
        if status == "confirm":
            confirm(button)

            def saved(image):
                result = inspect(image)
                return result if result and result[0] == "saved" else None

            _, (_, button) = nav.wait_for(saved, "未确认答案保存成功", 4, interval=0.25)
        if button is not None:
            confirm(button)
    except PageTimeout as error:
        raise QuizReviewRequired("保存结果未确认，已保留当前页面") from error


def submit_quiz(nav, reference, *, verify_finished=True):
    """Scroll to the quiz footer, tap Submit, confirm the dialog, and optionally verify completion."""
    if getattr(nav, "read_only", False):
        nav.require_writable("提交测验")

    def footer(_nav, frame):
        if not same_quiz(nav, reference, frame):
            raise QuizReviewRequired("提交前无法确认原测验")
        return quiz_footer(nav, frame)

    frame = seek_quiz(nav, nav.capture(), footer, down=True)
    if frame is None:
        raise QuizReviewRequired("无法确认测验底部提交按钮，已保留当前页面")
    submit = footer(nav, frame)
    if submit is None:
        raise QuizReviewRequired("无法唯一定位提交按钮，已保留当前页面")
    nav.report("正在点击测验「提交」按钮")
    nav.click(submit.center)

    def inspect_submit(image):
        if quiz_status(nav, image, "quiz_finished"):
            return "finished", None
        hits = nav.device.recognize(image, JRecognitionType.OCR,
                                    JOCR(model="preview_zh", threshold=0.85), "核对测验提交")
        labels = [(re.sub(r"\s+", "", hit.text).strip("？?。！!"), hit.box) for hit in hits]
        buttons = [box for label, box in labels if label in {"确认", "确定", "确认提交", "确定提交", "提交"}]
        if any(label in {"提交成功", "交卷成功", "已完成"} for label, _ in labels):
            ok_btns = [box for label, box in labels if label in {"确认", "确定", "我知道了"}]
            return "submitted", ok_btns[0] if len(ok_btns) == 1 else None
        if any(
            ("提交" in label or "交卷" in label)
            and any(k in label for k in ("确认", "确定", "是否", "修改", "作答"))
            for label, _ in labels
        ):
            confirm_btns = [box for label, box in labels if label in {"确认", "确定", "确认提交", "确定提交"}]
            if len(confirm_btns) == 1:
                return "confirm", confirm_btns[0]
        if len(buttons) == 1 and any(label == "取消" for label, _ in labels):
            return "confirm", buttons[0]
        return None

    def click_box(box):
        x, y, w, h = box
        nav.click((x + w // 2, y + h // 2))

    try:
        _, (status, button) = nav.wait_for(inspect_submit, "未确认提交弹窗或结果", 6, interval=0.3)
        if status == "confirm" and button is not None:
            nav.report("正在确认测验提交弹窗")
            click_box(button)
            nav.pause(0.8)
            try:
                _, (after_status, after_btn) = nav.wait_for(
                    lambda img: (
                        ("finished", None)
                        if quiz_status(nav, img, "quiz_finished")
                        else (
                            res if (res := inspect_submit(img)) and res[0] in {"submitted", "finished"} else None
                        )
                    ),
                    "等待提交结果",
                    6,
                    interval=0.35,
                )
                if after_btn is not None and after_status == "submitted":
                    click_box(after_btn)
                    nav.pause(0.4)
            except PageTimeout:
                pass
        elif status == "submitted" and button is not None:
            click_box(button)
            nav.pause(0.4)
    except PageTimeout as error:
        if not verify_finished:
            return False
        raise QuizReviewRequired("未确认提交弹窗或提交结果，请核对当前测验页面") from error

    if verify_finished:
        if not check_quiz_completion(nav, reference):
            raise QuizReviewRequired("已点击提交但尚未确认学习通显示「已完成」，请人工核对")
    nav.report("测验已提交并核实完成")
    return True


def sparse_quiz_shift(before, after, area, *, down):
    return sparse_list_shift(before, after, area, 1 if down else -1)


def move_quiz(nav, frame, reference, area, *, down, distance=0.23):
    direction = 1 if down else -1

    def _measure_shift(before, after):
        shift = nav.list_shift(before, after, area, direction)
        if shift is None and before.shape == after.shape:
            shift = sparse_quiz_shift(before, after, area, down=down)
        return shift

    def _check_after(after):
        if not same_quiz(nav, reference, after):
            raise QuizReviewRequired("滚动时离开了原测验页面")
        if down and isinstance(getattr(nav, "quiz_heading", None), str):
            from .flow_media import quiz_heading

            other = [hit for hit in nav.common_matches(after, "quiz_form_start")
                     if (title := quiz_heading(nav, after, hit)) is not None
                     and not _same_quiz_heading(title, nav.quiz_heading)]
            footer = quiz_footer(nav, after)
            if other and (footer is None or any(hit.center[1] < footer.center[1] for hit in other)):
                raise QuizReviewRequired("尚未确认原测验结束就出现了下一份测验")

    # Build progressively smaller probe distances when a swipe overshoots a tall or sparse question.
    probes = [distance]
    for candidate in (round(min(distance * 0.65, 0.15), 3), 0.10, 0.07):
        if candidate < probes[-1] - 0.01:
            probes.append(candidate)

    current = frame
    for step_idx, step_dist in enumerate(probes):
        start, end = (0.83, 0.83 - step_dist) if down else (0.83 - step_dist, 0.83)
        attempts = 2 if step_idx == 0 else 1
        moved_without_overlap = False
        last_after = None
        for _ in range(attempts):
            after = nav.scroll(current, start=start, end=end, settle=0.65)
            for attempt in range(2):
                _check_after(after)
                shift = _measure_shift(frame, after)
                if shift is not None:
                    return after, shift
                if attempt == 0:
                    nav.pause(0.25)
                    after = nav.capture()
            last_after = after
            if not nav.same_list(current, after, area):
                moved_without_overlap = True
                break
        if moved_without_overlap and last_after is not None and step_idx + 1 < len(probes):
            # Probe back in the opposite direction to re-anchor and retry with a smaller step.
            restored = nav.scroll(last_after, start=end, end=start, settle=0.65)
            _check_after(restored)
            shift = _measure_shift(frame, restored)
            if shift is not None:
                return restored, shift
            if nav.same_list(frame, restored, area):
                current = restored
                continue
            # One extra small reverse nudge to bring the original content back into view.
            nudged = nav.scroll(restored, start=0.72 if not down else 0.60, end=0.60 if not down else 0.72, settle=0.55)
            _check_after(nudged)
            shift = _measure_shift(frame, nudged)
            if shift is not None:
                return nudged, shift
            if nav.same_list(frame, nudged, area):
                current = nudged
                continue
            break
    raise QuizOverlapUnknown("无法确认相邻测验画面的重叠范围")


def read_quiz(nav, first, *, distance=0.23):
    top, area = quiz_layout(nav, first)
    frame = first
    offset = 0
    parts = [first[top:]]
    flow = shared_chapter_body(nav)
    for _ in range((FLOW_SCROLL_LIMIT if flow else SCROLL_LIMIT) + 1):
        if quiz_footer(nav, frame):
            return np.concatenate(parts), frame, offset, top, area
        after, shift = move_quiz(nav, frame, first, area, down=True, distance=distance)
        if flow and offset + shift + len(parts[0]) > FLOW_QUIZ_MAX_HEIGHT:
            raise QuizReviewRequired("内嵌测验超过可核对的题目范围，请人工处理")
        parts.append(after[-shift:])
        frame = after
        offset += shift
    raise QuizReviewRequired("扫描范围内未找到测验底部的保存和提交按钮")


def blue_pixels(picture):
    blue, green, red = picture.astype(np.int16).transpose(2, 0, 1)
    return (blue > 150) & (green > 70) & (blue - red > 75) & (green - red > 40)


def selected_choice(frame, x, y):
    radius = round(frame.shape[1] * 0.023)
    region = frame[y - radius:y + radius, x - radius:x + radius]
    return bool(blue_pixels(region).mean() > 0.55)


def choices_in(frame, start, end):
    width = frame.shape[1]
    left, right = round(width * 0.075), round(width * 0.175)
    lines = blue_pixels(frame[start:end, left:right])
    edges = np.flatnonzero(np.diff(np.r_[False, lines.any(axis=1), False]))
    for top, bottom in zip(edges[::2], edges[1::2]):
        if top == 0 or bottom == end - start or not 0.067 * width <= bottom - top <= 0.096 * width:
            continue
        columns = np.flatnonzero(lines[top:bottom].any(axis=0))
        if not 0.067 * width <= columns[-1] - columns[0] + 1 <= 0.096 * width:
            continue
        x, y = left + int(columns[0] + columns[-1]) // 2, start + int(top + bottom) // 2
        yield Choice(x, y, selected_choice(frame, x, y))


def blank_field_rows(frame, start, end, *, include_clipped=False):
    width = frame.shape[1]
    left, right = round(width * 0.083), round(width * 0.914)

    def edges(x):
        strip = frame[start:end, x - 4:x + 5].astype(np.int16)
        return (((strip.min(axis=2) >= 213) & (strip.max(axis=2) <= 250)
                 & (np.ptp(strip, axis=2) <= 8))).any(axis=1)

    lines = edges(left) & edges(right)
    boundaries = np.flatnonzero(np.diff(np.r_[False, lines, False]))
    for top, bottom in zip(boundaries[::2], boundaries[1::2]):
        complete = 0 < top and bottom < end - start
        if (complete or include_clipped) and 0.17 * width <= bottom - top <= 0.33 * width:
            yield start + int(top), start + int(bottom)


def blank_fields(frame, start, end):
    x = round(frame.shape[1] * 0.34)
    for top, bottom in blank_field_rows(frame, start, end):
        yield x, (top + bottom) // 2


def fill_viewport_shift(before, after, area):
    if before.shape != after.shape:
        return None
    height, width = before.shape[:2]
    top = round(area[1] * height)
    left, right = round(width * 0.09), round(width * 0.91)
    frames = []
    for frame in (before, after):
        masked = frame.copy()
        for start, end in blank_field_rows(frame, top, height, include_clipped=True):
            masked[start:end, left:right] = 255
        frames.append(masked)
    down = sparse_quiz_shift(*frames, area, down=True)
    up = sparse_quiz_shift(*frames, area, down=False)
    if (down is None) == (up is None):
        return None
    return down if down is not None else -up


def matching_blank(points, y, width):
    matches = [point for point in points if abs(point[1] - y) <= round(width * 0.02)]
    return matches[0] if len(matches) == 1 else None


def matching_choice(choices, x, y, width):
    matches = [item for item in choices if abs(item.y - y) <= round(width * 0.02) and abs(item.x - x) <= 3]
    return matches[0] if len(matches) == 1 else None


def seek_quiz_control(nav, frame, reference, offset, top, area, field_y, locate, *, distance):
    # Bring this control toward the middle once. Crossing the middle without finding
    # it means another swipe in the opposite direction would revisit the same rows.
    middle = (top + frame.shape[0]) / 2
    down = top + field_y - offset > middle
    edge = quiz_footer if down else quiz_top
    while True:
        nav.check_cancelled()
        expected = top + field_y - offset
        if locate(frame, expected) is not None:
            return frame, offset, True
        delta = expected - middle
        if abs(delta) <= 1 or (delta > 0) != down or edge(nav, frame):
            break
        step = min(distance, max(0.06, abs(delta) / frame.shape[0]))
        frame, shift = move_quiz(nav, frame, reference, area, down=down, distance=step)
        if shift <= 0:
            break
        offset += shift if down else -shift
    return frame, offset, False


def seek_quiz_blank(nav, frame, reference, offset, top, area, field_y, *, distance):
    def locate(image, y):
        height, width = image.shape[:2]
        return matching_blank(blank_fields(image, top, height), y, width)

    frame, offset, found = seek_quiz_control(nav, frame, reference, offset, top, area, field_y, locate,
                                             distance=distance)
    if not found:
        raise QuizReviewRequired("未能回到待处理的填空框")
    return frame, offset


def question_headers(nav, sheet, footer_y):
    from .question_resolver import custom_question_headers

    headers = []
    end = min(footer_y, len(sheet))
    for box, kind in custom_question_headers(nav, sheet, footer_y):
        # A configured type marker is not enough: retain independent number proof.
        if not question_number(nav, sheet, box):
            continue
        nearby = [(previous, previous_kind) for previous, previous_kind in headers
                  if abs(previous[1] - box[1]) <= 4]
        if any(previous_kind != kind for _, previous_kind in nearby):
            raise QuizReviewRequired("自定义题头规则存在冲突，请在模板工作室核对")
        if not nearby:
            headers.append((box, kind))
    for kind in QUESTION_TYPES:
        nav.check_cancelled()
        template = f"chaoxing/quiz_type_{kind}.png"
        threshold = 0.88 if kind == "blank" else 0.91
        for start in range(0, end, 1968):
            strip = np.ascontiguousarray(sheet[start:min(start + 2048, end)])
            if len(strip) < 40:
                continue
            for hit in nav.device.match(strip, template, (0.10, 0, 0.22, 1), threshold):
                x, y, w, h = hit.box
                box = x, start + y, w, h
                quiz_diagnostic(nav, event="题头模板", kind=kind, score=hit.score, threshold=threshold, box=box)
                if any(abs(previous[1] - box[1]) <= 4 for previous, _ in headers):
                    continue
                if hit.score < 0.91 and not question_number(nav, sheet, box):
                    continue
                headers.append((box, kind))
    return sorted(headers, key=lambda item: item[0][1])


def visible_question_numbers(nav, frame, *, top: int | None = None) -> list[int]:
    """Read visible quiz question numbers by OCR-ing only the left 0-35% width of the body (cached per frame)."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or not frame.size:
        return []
    cache = getattr(nav, "_v3_qno_cache", None)
    if isinstance(cache, dict) and id(frame) in cache:
        cached_frame, cached_nums = cache[id(frame)]
        if cached_frame is frame:
            return list(cached_nums)

    height, width = frame.shape[:2]
    if top is None:
        raw_top = nav.video_body_top(frame) if hasattr(nav, "video_body_top") else None
        top = raw_top if isinstance(raw_top, (int, float)) else round(height * 0.198)
    top = max(0, min(int(top), height - 1))
    roi = (0, top, max(16, round(width * 0.35)), max(16, height - top))

    from .page_preview import PageRecognizer

    try:
        hits = PageRecognizer(nav.device).ocr(frame, roi=roi)
    except Exception:
        hits = ()
    if not isinstance(hits, (list, tuple)):
        hits = ()

    nums: list[int] = []
    seen: set[int] = set()
    for hit in sorted(hits, key=lambda item: item.box[1]):
        text = str(getattr(hit, "text", "") or "").strip()
        match = QNO_HEADER_PATTERN.match(text)
        if not match:
            continue
        qno = int(match.group(1))
        if 1 <= qno <= 500 and qno not in seen:
            seen.add(qno)
            nums.append(qno)

    if not isinstance(cache, dict):
        cache = {}
        try:
            nav._v3_qno_cache = cache
        except AttributeError:
            cache = None
    if isinstance(cache, dict):
        cache[id(frame)] = (frame, tuple(nums))
        while len(cache) > 8:
            cache.pop(next(iter(cache)))
    return nums


def question_number(nav, sheet, box):
    x, y, _, h = box
    left = round(sheet.shape[1] * 0.067)
    if x <= left:
        return None
    crop = np.ascontiguousarray(sheet[max(0, y - 6):y + h + 6, left:x])
    reading = nav.device.read_text(crop, r"^\s*\d+\.?\s*$")
    digits = re.fullmatch(r"\s*(\d+)\.?\s*", reading or "")
    quiz_diagnostic(nav, event="题号 OCR", box=box, reading=reading)
    return int(digits[1]) if digits else None


def read_questions(nav, sheet, footer_y, *, first_number=1, headers=None, ends_at_footer=True):
    if headers is None:
        headers = question_headers(nav, sheet, footer_y)
    if not headers:
        raise QuizReviewRequired("未找到可定位的测验题")
    first_control = round(sheet.shape[1] * 0.067)
    right = round(sheet.shape[1] * 0.935)
    questions = []
    for index, (box, kind) in enumerate(headers):
        _, y, _, h = box
        end = headers[index + 1][0][1] - 8 if index + 1 < len(headers) else footer_y
        number = first_number + index
        if question_number(nav, sheet, box) != number or end <= y + h:
            raise QuizOverlapUnknown(f"第 {number} 题题号不连续或题目范围不完整")
        top = max(0, y - 7)
        content = sheet[top:end, first_control:right]
        options = tuple(choices_in(sheet, y + h, end)) if kind != "blank" else ()
        blanks = tuple(blank_fields(sheet, y + h, end)) if kind == "blank" else ()
        if kind == "blank" and not blanks:
            raise QuizOverlapUnknown(f"第 {number} 题未核实填空框")
        questions.append(Question(number, kind, content, options, blanks, top))

    # Only the tail lacks a following question number that would reveal a missed header.
    if ends_at_footer:
        left, edge = (round(sheet.shape[1] * ratio) for ratio in (0.053, 0.946))
        _, y, _, h = headers[-1][0]
        pixels = sheet[y + h:footer_y, left:edge]
        separator = ((pixels.min(axis=2) >= 225) & (pixels.max(axis=2) <= 245)
                     & (np.ptp(pixels, axis=2) <= 4)).mean(axis=1) > 0.97
        runs = np.flatnonzero(np.diff(np.r_[False, separator, False]))
        if len(runs) > 2 and any(gap > 24 for gap in runs[2::2] - runs[1:-1:2]):
            raise QuizOverlapUnknown("题目分隔与题号不符，无法核实所有题目")
    return questions


def read_quiz_questions(nav, first, cache, *, distance, option_proofs, on_question=None,
                        progress=None, resumed=None):
    """Read closed questions and keep at most the unfinished section in RAM."""
    top, area = quiz_layout(nav, first)
    frame = first
    offset = origin = covered = 0
    sampled_offset = None
    viewport_headers = []
    buffer = first[top:].copy()
    scope = getattr(nav, "quiz_scope", None)
    form_start = 0
    if isinstance(scope, QuizScope) and resumed is None:
        marker = quiz_top(nav, first)
        if marker is None:
            raise QuizOverlapUnknown("无法核实当前测验卡片起点")
        form_start = max(0, marker.box[1] + marker.box[3] - top)
    questions = []
    if resumed is not None:
        frame, checkpoint = resumed
        top = checkpoint.top
        offset, covered, origin = checkpoint.offset, checkpoint.covered, checkpoint.origin
        buffer = checkpoint.buffer
        questions = list(checkpoint.questions)
    while True:
        nav.check_cancelled()
        footer = quiz_footer(nav, frame) if offset == covered else None
        end = offset + footer.box[1] - top - origin if footer else len(buffer)
        headers = question_headers(nav, buffer, end)
        if sampled_offset != offset:
            viewport = np.ascontiguousarray(frame[top:])
            bottom = footer.box[1] - top if footer else len(viewport)
            viewport_headers = question_headers(nav, viewport, bottom)
            sampled_offset = offset
        for (x, y, w, h), kind in viewport_headers:
            position = offset + y - origin
            if position < 0 or position + h > end:
                continue
            headers = [(box, label) for box, label in headers if abs(box[1] - position) > 4]
            headers.append(((x, position, w, h), kind))
        if form_start > origin:
            headers = [item for item in headers if origin + item[0][1] >= form_start]
        headers.sort(key=lambda item: item[0][1])
        complete = headers if footer else headers[:-1]
        if complete:
            checkpoint = None
            if progress is not None and offset == covered:
                checkpoint = QuizCheckpoint(frame, top, offset, covered, origin, buffer,
                                            tuple(questions), len(questions) + 1)
            boundary = headers[1][0][1] - 8 if len(headers) > 1 else end
            if len(headers) > 1 and question_number(nav, buffer, headers[1][0]) != len(questions) + 2:
                raise QuizOverlapUnknown(f"未核实第 {len(questions) + 1} 题的下边界")
            records = read_questions(nav, buffer, boundary, first_number=len(questions) + 1,
                                     headers=complete[:1], ends_at_footer=bool(footer and len(headers) == 1))
            for question in records:
                question.letters = tuple(option_letter(nav, buffer, option) for option in question.choices)
                question.signature = question_signature(question, buffer.shape[1])
                path = cache / f"{question.number}.png"
                image = Image.fromarray(np.ascontiguousarray(question.image[:, :, ::-1]))
                image.save(path, compress_level=3)
                question.image = path
                question.top += origin
                choices = []
                for option, letter in zip(question.choices, question.letters):
                    choice = Choice(option.x, option.y + origin, option.selected)
                    option_proofs[choice] = (letter, option_proof(buffer, option))
                    choices.append(choice)
                question.choices = tuple(choices)
                question.blanks = tuple((x, y + origin) for x, y in question.blanks)
                questions.append(question)
                if on_question is not None:
                    frame, offset = on_question(question, questions, frame, offset, top, area)
                if checkpoint is not None:
                    progress.checkpoint = checkpoint
            if len(headers) > 1:
                buffer = buffer[boundary:].copy()
                origin += boundary
                continue
        if footer:
            if not complete or not questions:
                raise QuizReviewRequired("未能核对测验底部与最后一道题")
            if offset == covered:
                return questions, frame, offset, top, area
            # The write may have moved away from the footer. Keep the result
            # and reposition using verified overlaps before returning it.
            while offset < covered:
                frame, shift = move_quiz(nav, frame, first, area, down=True, distance=distance)
                if shift <= 0:
                    raise QuizOverlapUnknown("回填后未能返回测验底部")
                offset += shift
            if not quiz_footer(nav, frame):
                raise QuizOverlapUnknown("回填后未能重新确认测验底部")
            return questions, frame, offset, top, area
        if buffer.nbytes > 32 * 1024 * 1024:
            raise QuizReviewRequired("单题区域过长或未识别到题目边界")
        frame, shift = move_quiz(nav, frame, first, area, down=True, distance=distance)
        if shift <= 0 or shift >= frame.shape[0] - top:
            raise QuizOverlapUnknown("无法确认测验连续覆盖")
        offset += shift
        quiz_diagnostic(nav, event="测验滚动", offset=offset, shift=shift)
        if offset > covered:
            buffer = np.concatenate((buffer, frame[covered - offset:]))
            covered = offset


def option_letter(nav, sheet, option):
    radius = round(sheet.shape[1] * 0.026)
    glyph = np.ascontiguousarray(sheet[option.y - radius:option.y + radius,
                                      option.x - radius:option.x + radius])
    pattern = r"^[A-Ha-h]$"
    letter = nav.device.read_text(glyph, pattern)
    if letter:
        return letter.upper()
    ink = glyph.min(axis=2) > 220 if option.selected else blue_pixels(glyph)
    rows, columns = np.nonzero(ink)
    if not len(rows):
        return None
    image = np.where(ink, 0, 255).astype(np.uint8)[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    padded = np.pad(image, 6, constant_values=255).repeat(2, axis=0).repeat(2, axis=1)
    letter = nav.device.read_text(padded[:, :, None].repeat(3, axis=2), pattern)
    return letter.upper() if letter else None


def question_content(question, width):
    image = question_pixels(question)
    if question.blanks:
        # Only the stem above the first field is independent of text entry.
        end = question.blanks[0][1] - question.top - round(width * 0.17)
        image = image[:max(1, end)]
    ink = image.min(axis=2) < 195
    if question.choices:
        left = round(width * 0.067)
        radius = round(width * 0.053)
        for choice in question.choices:
            y = choice.y - question.top
            ink[max(0, y - radius):y + radius, :choice.x - left + radius] = False
    rows = np.flatnonzero(ink.any(axis=1))
    return ink[:rows[-1] + 1] if len(rows) else ink[:0]


def question_pixels(question):
    if isinstance(question.image, Path):
        with Image.open(question.image) as image:
            return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    return question.image


def question_layout(questions):
    return [(question.number, question.kind, len(question.choices), len(question.blanks)) for question in questions]


def question_signature(question, width):
    if question.signature is not None:
        return question.signature
    ink = question_content(question, width)
    return sha256(str(ink.shape).encode() + ink.tobytes()).digest()


def option_proof(frame, option):
    width = frame.shape[1]
    radius = round(width * .024)
    left = option.x + round(width * .075)
    right = round(width * .91)
    if option.y < radius or option.y + radius >= len(frame) or left >= right:
        return None
    ink = frame[option.y - radius:option.y + radius, left:right].min(axis=2) < 155
    if not ink.any():
        return None
    return sha256(ink.tobytes()).digest()


def same_questions(old, new, width):
    return question_layout(old) == question_layout(new) and all(
        question_signature(before, width) == question_signature(after, width)
        for before, after in zip(old, new)
    )


def solve_questions(nav, sheet, questions, settings, progress=None, *, suggestions_only=False):
    pending = {}
    if progress is None:
        progress = QuizProgress(questions=questions)
    if suggestions_only:
        progress.verified.clear()
    manual = {}
    for question in questions:
        number = question.number
        result = progress.answers.get(number)
        if number in progress.verified:
            if question.kind == "blank" or result is None:
                progress.verified.discard(number)
            else:
                selected = {letter for letter, choice in zip("ABCDEFGH", question.choices) if choice.selected}
                if selected == {item.strip().upper() for item in result.answer}:
                    continue
                progress.verified.remove(number)
        nav.ready()
        label = QUESTION_TYPES[question.kind]
        nav.report(f"正在解析第 {number} 题（{label}）")
        if question.kind != "blank":
            options = question.choices
            if not 2 <= len(options) <= 8 or (question.kind == "judge" and len(options) != 2):
                manual[number] = "未识别到完整选项"
                continue
            letters = question.letters if question.letters is not None else tuple(
                option_letter(nav, sheet, option) for option in options)
            if letters != tuple("ABCDEFGH"[:len(options)]):
                manual[number] = "未能核对选项字母"
                continue
        if result is None:
            image = Image.fromarray(np.ascontiguousarray(question_pixels(question)[:, :, ::-1]))
            image.thumbnail((1920, 1920))
            encoded = BytesIO()
            image.save(encoded, format="PNG")
            try:
                result = analyze_image(settings, encoded.getvalue(), quiz=True)
            except CourseError as error:
                nav.check_cancelled()
                manual[number] = f"AI 解析失败（{error}）"
                continue
            nav.check_cancelled()
        if progress.on_reference is not None:
            progress.on_reference(question, result, None)
        if result.needs_review or label != result.question_type.strip():
            manual[number] = "AI 答案或题型未通过校验"
            continue
        if question.kind == "blank":
            answers = tuple(item.strip() for item in result.answer)
            if not question.blanks or len(answers) != len(question.blanks) or not all(
                    answer and len(answer) <= 500 and all(character.isprintable() for character in answer)
                    for answer in answers):
                manual[number] = "参考答案与可定位的填空框数量或内容不符"
                if answers:
                    nav.report(f"第 {question.number} 题填空参考答案（按顺序）" + "、".join(answers))
                continue
            progress.answers[number] = result
            if suggestions_only:
                nav.report(f"第 {number} 题填空参考答案（按顺序）" + "、".join(answers))
                continue
            for index, ((x, y), answer) in enumerate(zip(question.blanks, answers), 1):
                pending[Fill(x, y, answer, index)] = number
            nav.report(f"第 {number} 题解析已通过")
            continue
        answer = {item.strip().upper() for item in result.answer}
        if (not answer or len(answer) != len(result.answer) or not answer.issubset(letters)
                or (question.kind != "multiple" and len(answer) != 1)):
            manual[number] = "AI 答案与可见选项不符"
            continue
        if suggestions_only:
            progress.answers[number] = result
            selected = {letter for letter, choice in zip(letters, options) if choice.selected}
            suggestion = "、".join(letter for letter in letters if letter in answer)
            if selected:
                comparison = "一致" if selected == answer else "不同"
                suggestion += f"（当前选项与参考答案{comparison}）"
            nav.report(f"第 {number} 题参考答案 {suggestion}")
            continue
        requested = [choice for letter, choice in zip(letters, options) if letter in answer]
        progress.existing_choices.pop(number, None)
        if any(choice.selected and choice not in requested for choice in options):
            progress.answers[number] = result
            progress.existing_choices[number] = frozenset(
                letter for letter, choice in zip(letters, options) if choice.selected)
            manual[number] = "已有选择与参考答案不一致，已保留原选择"
            continue
        progress.answers[number] = result
        nav.report(f"第 {number} 题解析已通过")
        if all(choice.selected for choice in requested):
            progress.verify(nav, number)
        for choice in requested:
            if not choice.selected:
                pending[choice] = number
    for number, reason in manual.items():
        progress.issue(nav, number, reason)
        if progress.on_reference is not None:
            question = next(question for question in questions if question.number == number)
            progress.on_reference(question, progress.answers.get(number), reason)
    return pending, list(manual)


def fill_answer(nav, frame, reference, area, point, text, *, previous_y=None, enabled=None, verify_existing=False, verify_only=False):
    height, width = frame.shape[:2]
    _, y = point

    def focused_editor():
        try:
            return nav.device_call(nav.device.focused_text_editor, nav.app_package, backend="ime")
        except TextInputError as error:
            if error.status in {"NO_EDITOR", "IME_UNAVAILABLE"}:
                return None
            raise

    def check_fill_enabled():
        if enabled is not None and not enabled():
            raise QuizReviewRequired("自动填入已关闭，请先审核参考答案，再手动填写")

    reason = None
    try:
        with nav.device_call(nav.device.use_text_ime):
            before = nav.capture()
            if not same_quiz(nav, reference, before) or not nav.same_list(frame, before, area):
                raise QuizReviewRequired("点击前无法确认原测验位置")
            previous = focused_editor()
            revision = nav.ready()
            nav.click(point)
            for delay in (0.15, 0.25, 0.35, 0.45, 0.55):
                nav.pause(delay)
                focus = focused_editor()
                if focus and focus != previous:
                    break
            else:
                if focus:
                    nav.device_call(nav.device.hide_text_keyboard, nav.app_package, focus)
                raise TextInputError("FOCUS_NOT_MOVED")
            if revision != nav.ready():
                raise TextInputError("FOCUS_CHANGED")
            if enabled is not None and not enabled():
                nav.device_call(nav.device.hide_text_keyboard, nav.app_package, focus)
                raise QuizReviewRequired("自动填入已关闭，请先审核参考答案，再手动填写")
            try:
                nav.device_call(nav.device.input_text, nav.app_package, text, focus=focus,
                                backend="ime", wait=nav.pause,
                                **({"verify_only": True} if verify_only else {}),
                                **({"verify_existing": True, "before_commit": check_fill_enabled}
                                   if verify_existing else {}))
            except QuizReviewRequired:
                nav.device_call(nav.device.hide_text_keyboard, nav.app_package, focus)
                raise
            except TextInputError as error:
                if error.status in {"FOCUS_CHANGED", "NO_EDITOR"}:
                    raise QuizReviewRequired(str(error)) from error
                reason = str(error)
            nav.device_call(nav.device.hide_text_keyboard, nav.app_package, focus)
            nav.pause(0.35)
    except (QuizReviewRequired, Cancelled, AdbDisconnected):
        raise
    except TextInputError as error:
        if error.status in {"FOCUS_CHANGED", "NO_EDITOR", "IME_RESTORE_FAILED"}:
            raise QuizReviewRequired(str(error)) from error
        reason = str(error)
    except (CourseError, OSError) as error:
        reason = f"自动填空组件不可用（{error}）"

    left, top, wide, depth = area
    # Another visible editor can lose its caret or restore its placeholder when focus moves.
    margin = round(width * 0.18)
    scan_top = round(top * height)
    positions = [field_y for _, field_y in blank_fields(frame, scan_top, height)]
    editors = {y, *positions}
    if previous_y is not None:
        editors.add(previous_y)
    fixed = []
    boundary = top + depth
    cursor = top
    for editor_y in sorted(editors):
        upper = min(boundary, (editor_y - margin) / height)
        if upper > cursor:
            fixed.append((left, cursor, wide, upper - cursor))
        cursor = max(cursor, (editor_y + margin) / height)
    if cursor < boundary:
        fixed.append((left, cursor, wide, boundary - cursor))
    aligned = False
    for delay in (0, 0.2, 0.35, 0.55, 0.7):
        if delay:
            nav.pause(delay)
        updated = nav.capture()
        aligned = same_quiz(nav, reference, updated) and all(nav.same_list(frame, updated, part) for part in fixed)
        if not aligned:
            continue
        actual_positions = [field_y for _, field_y in blank_fields(updated, scan_top, height)]
        if len(positions) == len(actual_positions) and all(
                abs(expected - actual) <= 5 for expected, actual in zip(positions, actual_positions)):
            return updated, reason, 0
    if same_quiz(nav, reference, updated):
        shift = fill_viewport_shift(frame, updated, area)
        if shift is not None:
            return updated, reason, shift
    if aligned:
        raise QuizReviewRequired("回填后未能重新定位已读回的填空框")
    raise QuizReviewRequired("回填后无法确认原测验位置" + (f"（{reason}）" if reason else ""))


def apply_answers(nav, bottom, start, offset, top, area, pending, progress=None, *, enabled=None, distance=0.23,
                  return_offset=False, verify_only=False):
    if progress is None:
        progress = QuizProgress()
    remaining = Counter(pending.values())
    frame = nav.capture()
    if not same_quiz(nav, start, frame) or not nav.same_list(bottom, frame, area):
        raise QuizReviewRequired("AI 解析期间测验画面发生变化，已保留现有答案")
    fill_positions = {(number, fill.index): fill.y for fill, number in pending.items() if isinstance(fill, Fill)}
    retry_fill = next((fill for fill, number in pending.items() if isinstance(fill, Fill)
                       and (number, fill.index) == progress.fill_checkpoint), None)
    if retry_fill is not None:
        number = pending[retry_fill]
        nav.report(f"回到第 {number} 题第 {retry_fill.index} 空重试")
        frame, offset = seek_quiz_blank(nav, frame, start, offset, top, area, retry_fill.y, distance=distance)

    def record_failure(item, number, reason):
        progress.issue(nav, number, reason)
        if isinstance(item, Fill):
            progress.fill_checkpoint = progress.fill_checkpoint or (number, item.index)
            if (result := progress.answers.get(number)) is not None:
                answers = "　".join(f"第 {index} 空 {answer.strip()}"
                                   for index, answer in enumerate(result.answer, 1))
                nav.report(f"第 {number} 题填空参考　{answers}")
            del pending[item]
        else:
            for option in [option for option, owner in pending.items() if owner == number]:
                del pending[option]

    stable_text = (0.192, area[1], 0.75, area[3])
    previous_fill = None
    missing_checkpoint_view = None
    while pending:
        width, height = frame.shape[1], frame.shape[0]
        margin = round(width * 0.05)
        visible = list(choices_in(frame, top, height))
        blank_points = list(blank_fields(frame, top, height))
        first_blanks = {}
        for item, number in pending.items():
            if isinstance(item, Fill):
                first_blanks[number] = min(first_blanks.get(number, item.index), item.index)
        candidates = [(item, number) for item, number in pending.items()
                      if not isinstance(item, Fill) or item.index == first_blanks[number]]
        if retry_fill in pending:
            candidates.sort(key=lambda item: item[1] != pending[retry_fill])

        processed = False
        for item, number in candidates:
            if item not in pending:
                continue
            if enabled is not None and not enabled():
                raise QuizReviewRequired("自动填入已关闭，请在模拟器核对当前答案")
            y = top + item.y - offset
            count = f"（已核实 {len(progress.verified)}/{len(progress.questions)} 题）"
            shift = 0
            reason = None
            if isinstance(item, Fill):
                point = matching_blank(blank_points, y, width)
                if point is None:
                    continue
                action = "正在核对保存后的" if verify_only else "正在回填"
                nav.report(f"{action}第 {number} 题第 {item.index} 空{count}")
                try:
                    previous_y = top + previous_fill.y - offset if previous_fill is not None else None
                    frame, reason, shift = fill_answer(nav, frame, start, area, point, item.text,
                                                       previous_y=previous_y, enabled=enabled,
                                                       **({"verify_only": True} if verify_only else {}),
                                                       **({"verify_existing": True} if return_offset else {}))
                    previous_fill = item
                    offset += shift
                    if reason is None and progress.fill_checkpoint == (number, item.index):
                        progress.fill_checkpoint = None
                except QuizReviewRequired as error:
                    progress.fill_checkpoint = (number, item.index)
                    progress.issue(nav, number, str(error))
                    raise QuizReviewRequired(f"第 {number} 题第 {item.index} 空{error}") from error
            else:
                control = matching_choice(visible, item.x, y, width) if top + margin <= y <= height - margin else None
                if control is None:
                    continue
                if item in progress.option_proofs:
                    expected_letter, expected_ink = progress.option_proofs[item]
                    if (expected_letter is None or expected_ink is None
                            or option_letter(nav, frame, control) != expected_letter
                            or option_proof(frame, control) != expected_ink):
                        record_failure(item, number, "原选项字母或文字无法核实")
                        processed = True
                        continue
                nav.report(f"正在回填第 {number} 题{count}")
                if not selected_choice(frame, control.x, control.y):
                    nav.tap(control)
                    updated = nav.capture()
                    if not same_quiz(nav, start, updated) or not nav.same_list(frame, updated, stable_text):
                        reason = "点击后无法确认原测验位置"
                        progress.issue(nav, number, reason)
                        raise QuizReviewRequired(f"第 {number} 题{reason}")
                    if not selected_choice(updated, control.x, control.y):
                        reason = "点击后未能核实选中状态"
                    frame = updated
            processed = True
            if reason is not None:
                record_failure(item, number, reason)
            else:
                del pending[item]
                remaining[number] -= 1
                if remaining[number] == 0:
                    progress.verify(nav, number)
            if shift:
                break

        if processed:
            continue

        # Follow one pending control until it is located or reported missing.
        # A new direction decision for every viewport can oscillate at the edge.
        pool = candidates
        if retry_fill in pending:
            pool = [candidate for candidate in candidates if candidate[1] == pending[retry_fill]]
        target, number = max(pool, key=lambda candidate: candidate[0].y)

        def locate(image, y):
            height, width = image.shape[:2]
            if isinstance(target, Fill):
                return matching_blank(blank_fields(image, top, height), y, width)
            if top + margin <= y <= height - margin:
                return matching_choice(choices_in(image, top, height), target.x, y, width)
            return None

        frame, offset, found = seek_quiz_control(nav, frame, start, offset, top, area, target.y, locate,
                                                 distance=distance)
        if not found:
            reason = (f"未能重新定位第 {target.index} 空" if isinstance(target, Fill) else "未能重新定位选项")
            record_failure(target, number, reason)
            if isinstance(target, Fill) and progress.fill_checkpoint == (number, target.index):
                missing_checkpoint_view = frame
    if progress.fill_checkpoint in fill_positions and frame is not missing_checkpoint_view:
        try:
            frame, offset = seek_quiz_blank(nav, frame, start, offset, top, area,
                                       fill_positions[progress.fill_checkpoint], distance=distance)
        except QuizReviewRequired as error:
            nav.report(str(error))
    return (frame, offset) if return_offset else frame


def answer_quiz(
    nav,
    frame,
    settings,
    *,
    progress=None,
    automatic=None,
    streaming=False,
    bank=None,
    use_ai=True,
    post_action="save_draft",
    reopen_after_save=False,
    bank_context=None,
):
    if getattr(nav, "read_only", False):
        nav.require_writable("测验答题")
    extra = {
        "bank": bank,
        "use_ai": use_ai,
        "post_action": post_action,
        "reopen_after_save": reopen_after_save,
        "bank_context": bank_context,
    }
    if not streaming:
        return process_quiz(nav, frame, settings, progress=progress, automatic=automatic, **extra)
    with TemporaryDirectory(prefix="maacourse-quiz-") as directory:
        try:
            return process_quiz(
                nav, frame, settings, progress=progress, automatic=automatic, cache=Path(directory), **extra
            )
        finally:
            if progress is not None:
                for question in progress.questions:
                    if isinstance(question.image, Path):
                        question.image = None


def process_questions_in_order(
    nav,
    start,
    settings,
    progress,
    automatic,
    cache,
    *,
    resumed=None,
    post_action="save_draft",
    reopen_after_save=False,
):
    use_automatic = automatic is not None and automatic()
    previous = {question.number: question for question in progress.questions}
    unresolved = ([question.number for question in resumed[1].questions if question.number not in progress.answers]
                  if resumed is not None and not use_automatic else [])

    def handle(question, questions, frame, offset, top, area):
        number = question.number
        old = previous.get(number)
        if old is not None and (question_layout([old]) != question_layout([question])
                                or old.signature != question.signature):
            raise QuizOverlapUnknown(f"重试时第 {number} 题的身份或控件发生变化")
        progress.questions = questions
        progress.issues.pop(number, None)
        pending, manual = solve_questions(nav, frame, [question], settings, progress,
                                          suggestions_only=not use_automatic)
        if not use_automatic:
            unresolved.extend(manual)
            return frame, offset
        if number in manual and number in progress.existing_choices:
            return frame, offset
        if not automatic():
            raise QuizReviewRequired("自动填入已关闭，请在模拟器核对当前答案")
        if pending:
            progress.dirty = True
            frame, offset = apply_answers(nav, frame, start, offset, top, area, pending, progress,
                                          enabled=automatic, distance=0.14, return_offset=True)
        if number not in progress.verified:
            if progress.on_reference is not None:
                progress.on_reference(question, progress.answers.get(number), progress.issues.get(number))
            raise QuizReviewRequired(f"第 {number} 题未核实（{progress.issues.get(number, '未确认答案')}）")
        return frame, offset

    progress.option_proofs.clear()
    questions, frame, _, _, _ = read_quiz_questions(nav, start, cache, distance=0.14,
                                                    option_proofs=progress.option_proofs, on_question=handle,
                                                    progress=progress, resumed=resumed)
    if previous and max(previous) > len(questions):
        raise QuizOverlapUnknown("重试时测验题目数量减少")
    if not use_automatic:
        return False, tuple(unresolved)
    if post_action == "none":
        if not unresolved:
            progress.verified_footer = frame
            progress.checkpoint = None
        return False, tuple(unresolved)
    if post_action == "submit" and not unresolved:
        submit_quiz(nav, start, verify_finished=True)
        progress.dirty = False
        progress.checkpoint = None
        return True, ()
    if progress.dirty and post_action == "save_draft":
        save_quiz_draft(nav, start)
        progress.dirty = False
        if not reopen_after_save:
            if not unresolved:
                progress.verified_footer = nav.capture()
                progress.checkpoint = None
            return False, tuple(unresolved)
        if (reopen := getattr(nav, "reopen_current_quiz", None)) is not None:
            frame = reopen()
        else:
            chapter = nav.find_chapter(nav.return_to_chapters(), nav.active_chapter, pending_only=False)
            frame = nav.show_quiz(nav.load_chapter(chapter))
        if not same_quiz(nav, start, frame):
            raise QuizReviewRequired("保存后未能重新确认原测验")
    elif not reopen_after_save:
        if not unresolved:
            progress.verified_footer = frame
            progress.checkpoint = None
        return False, tuple(unresolved)
    top_frame = seek_quiz(nav, frame, quiz_top)
    if top_frame is None or quiz_status(nav, top_frame, "quiz_finished"):
        raise QuizReviewRequired("回填后未能重新核实原测验起点")
    verified_cache = cache / "verified"
    verified_cache.mkdir()
    def verify_saved_blank(question, _, image, offset, top, area):
        if question.kind != "blank":
            return image, offset
        number = question.number
        if number > len(questions) or not same_questions([questions[number - 1]], [question], image.shape[1]):
            raise QuizReviewRequired(f"保存后第 {number} 题身份发生变化")
        answers = progress.answers[number].answer
        fields = {Fill(x, y, value.strip(), index): number
                  for index, ((x, y), value) in enumerate(zip(question.blanks, answers, strict=True), 1)}
        progress.verified.discard(number)
        image, offset = apply_answers(nav, image, top_frame, offset, top, area, fields, progress,
                                      enabled=automatic, distance=0.14, return_offset=True, verify_only=True)
        if number not in progress.verified:
            raise QuizReviewRequired(f"保存后第 {number} 题填空内容未获核实")
        return image, offset

    current, footer, _, _, _ = read_quiz_questions(nav, top_frame, verified_cache, distance=0.14,
                                                    option_proofs={}, on_question=verify_saved_blank)
    if not same_questions(questions, current, frame.shape[1]):
        raise QuizReviewRequired("回填后题目身份或布局发生变化")
    for question in current:
        if question.kind == "blank":
            continue
        selected = {letter for letter, choice in zip(question.letters, question.choices) if choice.selected}
        expected = {answer.strip().upper() for answer in progress.answers[question.number].answer}
        if question.number in progress.existing_choices:
            if selected != progress.existing_choices[question.number]:
                raise QuizReviewRequired(f"第 {question.number} 题原有选择在回读时发生变化")
            unresolved.append(question.number)
            continue
        if selected != expected:
            progress.verified.discard(question.number)
            progress.issue(nav, question.number, "提交前整卷复核发现选择状态发生变化")
            unresolved.append(question.number)
    if not unresolved:
        progress.verified_footer = footer
        progress.checkpoint = None
    return False, tuple(unresolved)


def process_quiz(
    nav,
    frame,
    settings,
    *,
    progress=None,
    automatic=None,
    cache=None,
    bank=None,
    use_ai=True,
    post_action="save_draft",
    reopen_after_save=False,
    bank_context=None,
):
    if progress is None:
        progress = QuizProgress()
    if progress.reference is not None and not same_quiz(nav, progress.reference, frame):
        raise QuizReviewRequired("未回到原章节测验，请确认页面后重试")
    progress.verified_footer = None
    nav.report("正在扫描测验题目")
    # Fast path: when Android UI tree exposes the quiz DOM, solve in text batches and tap live nodes.
    from .quiz_tree import try_answer_quiz_via_tree

    tree_result = try_answer_quiz_via_tree(
        nav,
        frame,
        settings,
        progress=progress,
        automatic=automatic,
        bank=bank,
        use_ai=use_ai,
        post_action=post_action,
        reopen_after_save=reopen_after_save,
        bank_context=bank_context,
    )
    if tree_result is not None:
        return tree_result
    if not use_ai or settings is None:
        raise QuizReviewRequired("UI 树不可用且未启用视觉 AI 解析，请手动答题或在设置中启用 AI")
    if cache is not None and progress.checkpoint is not None:
        checkpoint = progress.checkpoint
        progress.checkpoint = None
        try:
            anchor = checkpoint.locate(nav, frame)
        except QuizOverlapUnknown:
            anchor = None
        if anchor is not None:
            nav.report(f"已回到第 {checkpoint.number} 题，核对后继续")
            return process_questions_in_order(
                nav, progress.reference, settings, progress, automatic, cache,
                resumed=(anchor, checkpoint), post_action=post_action, reopen_after_save=reopen_after_save,
            )
        frame = nav.capture()
    progress.existing_choices.clear()
    start = seek_quiz(nav, frame, quiz_top)
    if start is None:
        raise QuizOverlapUnknown("未识别到测验起点或已完成标记")
    if quiz_status(nav, start, "quiz_finished"):
        return True, ()
    progress.reference = start
    if cache is not None:
        return process_questions_in_order(
            nav, start, settings, progress, automatic, cache,
            post_action=post_action, reopen_after_save=reopen_after_save,
        )
    for distance in (0.23, 0.14):
        try:
            sheet, bottom, offset, top, area = read_quiz(nav, start, distance=distance)
            footer = quiz_footer(nav, bottom)
            questions = read_questions(nav, sheet, offset + footer.box[1] - top)
            if progress.questions and question_layout(progress.questions) != question_layout(questions):
                if distance == 0.14 and progress.fill_checkpoint is not None:
                    number, index = progress.fill_checkpoint
                    for question in questions:
                        if question.number == number and len(question.blanks) >= index:
                            try:
                                seek_quiz_blank(nav, bottom, start, offset, top, area,
                                                question.blanks[index - 1][1], distance=distance)
                            except QuizReviewRequired as error:
                                nav.report(str(error))
                            break
                raise QuizOverlapUnknown("题号、题型或答案控件数量发生变化")
            break
        except QuizOverlapUnknown:
            if distance == 0.14:
                raise
            nav.report("测验画面尚未对齐，正在从顶部用短滑重新扫描")
            recovery = nav.capture()
            if not same_quiz(nav, start, recovery):
                raise QuizReviewRequired("重新扫描前无法确认仍在原测验")
            start = seek_quiz(nav, recovery, quiz_top)
            if start is None:
                raise QuizReviewRequired("重新扫描时未找到测验顶部")
            if quiz_status(nav, start, "quiz_finished"):
                return True, ()
    if progress.questions and not same_questions(progress.questions, questions, sheet.shape[1]):
        for before, after in zip(progress.questions, questions):
            if question_signature(before, sheet.shape[1]) != question_signature(after, sheet.shape[1]):
                progress.answers.pop(after.number, None)
                progress.verified.discard(after.number)
                nav.report(f"第 {after.number} 题截图有变化，重新核对该题")
    progress.questions = questions
    use_automatic = automatic is not None and automatic()
    pending, unresolved = solve_questions(nav, sheet, questions, settings, progress, suggestions_only=not use_automatic)
    if use_automatic:
        if not automatic():
            raise QuizReviewRequired("自动填入已关闭，请在模拟器核对当前答案")
        frame = bottom
        if pending:
            frame = apply_answers(nav, bottom, start, offset, top, area, pending, progress,
                                  enabled=automatic, distance=distance)
        unresolved = [question.number for question in questions if question.number not in progress.verified]
        if not unresolved:
            footer_frame = frame if quiz_footer(nav, frame) else seek_quiz(nav, frame, quiz_footer, down=True)
            if footer_frame is None:
                raise QuizReviewRequired("回填后未能返回测验底部")
            progress.verified_footer = footer_frame
    for question in questions:
        if question.number not in unresolved:
            progress.issues.pop(question.number, None)
    return False, tuple(unresolved)
