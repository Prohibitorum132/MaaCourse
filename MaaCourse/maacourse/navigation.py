import json
import re
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from itertools import count
from sqlite3 import Error as DatabaseError
from threading import Event
from time import monotonic
from uuid import uuid4

import numpy as np
from PIL import Image

from .control import Cancelled, remaining_operation_time
from .course import DEFAULT_COURSE, load_course, require_automation, resolve_chapter_scope
from .device import RESOURCES, RUNTIME, AdbDisconnected, CourseError, MaaDevice, Match, RecognitionError, pixel_roi, read_config
from .layouts import AUTO, FLOW, TABS, automation_layout, automation_layouts, enabled_content
from .layout_runtime import LayoutRuntime
from .locator import CourseLocator, Strategy
from .player import PLAYER_ACTIVITY, PROBE_INTERVAL, Controls, Playback, PlayerMonitor, has_fullscreen_glyph
from .progress import ProgressUnknown, ReviewRequired
from .scan_recorder import NullRecorder


APP_PACKAGE = "com.chaoxing.mobile"
APP_LAUNCHER = f"{APP_PACKAGE}/.activity.SplashActivity"
INPUT_SETTLE_SECONDS = 1.5
VIDEO_RETRY_LIMIT = 3
VIDEO_LIST_RETRIES = 2
RETRY_RESUME_SECONDS = 30
RECOVERY_PROBE_INTERVAL = 2
PLAYBACK_STALL_SECONDS = 60
VIDEO_DIALOG_BUTTONS = {
    "load": ("video_load_retry", "video_dialog_cancel"),
    "progress": ("video_progress_retry", "video_dialog_return"),
    "quiz": ("video_quiz_confirm", "video_quiz_confirm"),
    "network": (None, "video_quiz_confirm"),
}
PAGE_TIMEOUT = 15
PAGE_RETRIES = 3
PAGE_REENTRIES = 3
PAGE_RESTARTS = 1
NETWORK_WAIT_SECONDS = 120
NETWORK_POLL_SECONDS = 5
PLAY_SAMPLES = ("play_cover", "play_sample", "play_cover_2", "play_cover_3", "play_cover_4")
COURSE_PROGRESS_PATTERN = r"^\s*([0-9]+)\s*[/／]\s*([0-9]+)\s*$"


def sparse_list_shift(before, after, area, direction, *, faint=False):
    if not isinstance(before, np.ndarray) or not isinstance(after, np.ndarray) or before.shape != after.shape:
        return None
    if direction < 0:
        before, after = after, before
    x, y, width, height = pixel_roi(before, area)
    columns = np.linspace(x, x + width - 1, 64, dtype=int)
    old, new = (frame[y:y + height, columns].min(axis=2).astype(np.int16) for frame in (before, after))
    scores = []
    stride, threshold = (2, 248) if faint else (4, 210)
    for shift in range(1, height - 180):
        a, b = old[shift::stride], new[:height - shift:stride]
        left, right = a < threshold, b < threshold
        if np.count_nonzero(left) >= 55 and np.count_nonzero(right) >= 55:
            delta = np.abs(a - b)
            if faint:
                # Score a pale card edge itself so the surrounding white area cannot mask an error.
                delta = delta[left | right]
            scores.append((float(delta.mean()), shift))
    scores.sort()
    if not scores:
        return None
    error, best = scores[0]
    # A clipped card or form can still provide enough distinct ink for one offset.
    if error <= 0.75 and all(other - error >= 0.18 or abs(shift - best) <= 3 for other, shift in scores[1:]):
        return best
    return None


class PageTimeout(CourseError):
    category = "page_recognition"


class LoadFailed(PageTimeout):
    pass


class PageRecoveryFailed(PageTimeout):
    category = "page_recovery"

    def __init__(self, message, event_id):
        super().__init__(message)
        self.event_id = event_id


class LocalNetworkUnavailable(CourseError):
    category = "local_network"


class VideoLoadFailed(CourseError):
    category = "player_error"

    def __init__(self, message, *, dialog=None):
        super().__init__(message)
        self.dialog = dialog


class RecoveryFailed(VideoLoadFailed):
    def __init__(self, message, category, event_id=None):
        super().__init__(message)
        self.category = category
        self.event_id = event_id


class VideoIdentityUnknown(ReviewRequired):
    category = "video_identity"


class VideoStateUnknown(ReviewRequired):
    category = "page_recognition"


class AppUnexpectedExit(CourseError):
    category = "app_exited"


class HardStop(ReviewRequired):
    category = "hard_stop"
    history_state = "hard_stop"


class ReadOnlyViolation(CourseError):
    category = "read_only"


@dataclass
class RecoveryEvent:
    target: "VideoTarget | None"
    chapter: str | None
    id: str = field(default_factory=lambda: uuid4().hex)
    player: int = 0
    reentry: int = 0
    restart: int = 0
    dialogs: set[str] = field(default_factory=set)
    network: str = "unknown"

    def category(self, error=None):
        category = getattr(error, "category", "player_error")
        if category == "adb_disconnected" or isinstance(error, ReviewRequired):
            return category
        if self.network == "no_default_network":
            return "local_network"
        distinct_app_failures = len(self.dialogs) >= 2 or (self.dialogs and isinstance(error, LoadFailed))
        if self.network == "validated_default_network" and distinct_app_failures:
            return "service_suspected"
        return category


class NoPendingVideo(CourseError):
    def __init__(self, chapter_id):
        super().__init__(f"章节 {chapter_id} 的视频已从头到尾核对，未发现未完成任务点")
        self.chapter_id = chapter_id


class NoPendingChapter(CourseError):
    pass


@dataclass(frozen=True)
class ChapterMatch:
    chapter_id: str
    match: Match
    pending: bool | None = None
    no_task: bool = False
    pending_count: int | None = None


@dataclass(frozen=True)
class VideoTarget:
    marker: Match
    button: Match
    frame: np.ndarray
    chapter: str | None = None
    anchor_y: float | None = None
    completion_fraction: float | None = None
    require_chapter_confirmation: bool = False


class CourseNavigation:
    app_package = APP_PACKAGE
    launcher = APP_LAUNCHER
    player_activity = PLAYER_ACTIVITY

    def __init__(self, device, report=print, preview=lambda frame: None, cancel=None, course_path=None, control=None,
                 diagnostics=None, runtime=RUNTIME):
        self.reopen_current_quiz = None
        self.quiz_scope = None
        self.reopen_content_attachment = None
        self.active_content_tab = None
        self.content_tab_strip = None
        self.active_content_top = None
        self.flow_reference = None
        self.device = device
        self.report = report
        self.diagnostics = diagnostics if diagnostics is not None else report
        self.preview = preview
        self.control = control
        self.cancel = control.cancel if control is not None else (cancel if cancel is not None else Event())
        self.clock = control.time if control is not None else monotonic
        self.frame_revision = 0
        self.capture_count = 0
        self.last_frame = None
        self.match_frame = None
        self.common_cache = {}
        self.common = read_config("recognition.json")
        self.course = require_automation(load_course(course_path, runtime=runtime), runtime=runtime)
        self.course_path = str(Path(course_path or DEFAULT_COURSE).resolve())
        self.locator = CourseLocator(self, self.course)
        self.badge_frame = None
        self.badge_entries = ()
        self.visible_badges = {}
        self.saved_badges = {}
        self._inventory_seen = {}
        self._had_chapter_data = None
        self._initial_directory_synced = False
        self._chapter_rows_frame = None
        self._chapter_rows_cache = ()
        self._hard_stop_frame_counter = 0
        self.directory_layout, self.directory_profile, self.configured_content_layout, self.content_profile = (
            automation_layouts(self.course, runtime)
        )
        self.content_layout = self.configured_content_layout
        self.layout_runtime = LayoutRuntime(
            self.course,
            runtime=runtime,
            package=self.app_package,
            directory_blueprint=self.directory_profile,
            content_blueprint=self.content_profile,
        )
        self.allowed_content = enabled_content(self.course)
        self.content_rules = tuple(self.course.get("content_rules") or ())
        self.declared_kinds = frozenset(rule["kind"] for rule in self.content_rules) | self.layout_runtime.declared_kinds
        self.active_video = None
        self.player_monitor = None
        self.recovery_event = None
        self.manifest_execution = False
        self.on_recovered_playback = None
        self.completed_video_frame = None
        self.active_chapter = None
        self._pipeline_chapter_reference: tuple[str, np.ndarray] | None = None
        self.expected_pending = None
        self.retry_resume_until = None
        self.failure_frame = None
        self.progress_history = None
        self.run_id = None
        self.progress_frame = None
        self.progress_snapshot = None
        self.restart_app_closed = None
        self.recorder = NullRecorder()
        self.read_only = False
        self.environment_report = None
        from .ui_tree import UITreeProvider
        self.ui_tree = UITreeProvider(lambda: self.device_call(self.device.read_ui_tree),
                                      pause=self.pause, clock=self.clock, package=self.app_package) if isinstance(device, MaaDevice) else None
        if isinstance(device, MaaDevice):
            device.bind_control(control, self.cancel)

    def require_writable(self, action="内容交互"):
        if self.read_only:
            raise ReadOnlyViolation(f"只读扫描模式禁止执行：{action}")

    def playback_signals(self):
        """Return cached Android system playback signals on real devices (None in offline/mock mode)."""
        if not isinstance(self.device, MaaDevice):
            return None
        now = float(self.clock())
        cached = getattr(self, "_playback_signals_cache", None)
        if cached is not None and now - cached[0] < 1.5:
            return cached[1]
        try:
            signals = self.device_call(self.device.playback_signals, self.app_package)
        except (Cancelled, HardStop, AdbDisconnected):
            raise
        except (CourseError, OSError):
            signals = None
        self._playback_signals_cache = (now, signals)
        return signals

    def check_cancelled(self):
        if self.cancel.is_set():
            if self.restart_app_closed:
                raise Cancelled("已停止自动化，学习通已关闭", app_closed=True)
            raise Cancelled("已取消课程导航")
        remaining_operation_time()

    def pause(self, seconds):
        self.check_cancelled()
        seconds = remaining_operation_time(seconds)
        if self.control is not None:
            self.control.wait(seconds)
        else:
            self.cancel.wait(seconds)
        self.check_cancelled()

    def ready(self):
        revision = self.control.ready() if self.control is not None else 0
        self.check_cancelled()
        return revision

    def capture(self):
        while True:
            revision = self.ready()
            frame = self.device_call(self.device.screenshot)
            self.capture_count += 1
            if revision == self.ready():
                self.frame_revision, self.last_frame = revision, frame
                if getattr(self, "recorder", None) is not None and self.recorder.active:
                    fid = self.recorder.frame(frame)
                    self.recorder.event("capture", frame=fid)
                self.preview(frame)
                return frame

    def prepare_input(self):
        revision = self.ready()
        if revision != self.frame_revision and self.last_frame is not None:
            before = self.last_frame
            after = self.capture()
            if not self.same_list(before, after, (0, 0.03, 1, 0.94)):
                raise CourseError("暂停期间页面发生变化，已停止本次任务，请从当前页面重新开始")
            revision = self.frame_revision
        return revision

    def device_call(self, operation, *args, coordinate=False, **kwargs):
        if coordinate and getattr(self, "ui_tree", None) is not None:
            self.ui_tree.invalidate()
        prepare = self.prepare_input if coordinate else self.ready
        revision = prepare()
        if self.control is None:
            result = operation(*args, **kwargs)
            remaining_operation_time()
            return result

        def dispatch(post):
            nonlocal revision
            while True:
                self.check_cancelled()
                job = self.control.post_if_ready(revision, post)
                if job is not None:
                    return job
                revision = prepare()

        result = operation(*args, dispatch=dispatch, **kwargs)
        remaining_operation_time()
        return result

    def refresh_ui_tree(self, *, force=False, container=None):
        provider = getattr(self, "ui_tree", None)
        if provider is None:
            return None
        scope = f"{self.course_path}|{self.active_chapter or ''}|{container or getattr(self, 'active_content_tab', None) or 'body'}"
        return provider.snapshot(scope, force=force)

    def foreground_activity(self):
        return self.device_call(self.device.foreground_activity)

    def check_player_departure(self, activity):
        if not activity or activity.startswith(f"{self.app_package}/"):
            return
        foreground = activity.split("/", 1)[0]
        if self.device_call(self.device.app_exited_to_home, self.app_package, foreground) is True:
            raise AppUnexpectedExit("学习通进程已退出，模拟器已回到桌面")
        raise VideoStateUnknown("前台已离开学习通。已保留当前页面，请核对")

    def common_matches(self, frame, name):
        self.check_cancelled()
        if frame is not self.match_frame:
            self.match_frame = frame
            self.common_cache.clear()
        if name not in self.common_cache:
            spec = self.common[name]
            area = spec["roi"]
            if name.startswith(("video_task_", "quiz_")) and name not in {"quiz_tab", "quiz_active"}:
                x, y, w, h = area
                if isinstance(top := getattr(self, "active_content_top", None), int):
                    y = top / frame.shape[0]
                    area = (x, y, w, 1 - y)
                elif getattr(self, "content_layout", TABS) == FLOW:
                    top = min(y, .198)
                    area = (x, top, w, y + h - top)
            self.common_cache[name] = self.device.match(frame, f"chaoxing/{name}.png", area, spec["threshold"],
                                                        method=spec.get("method", 5), green_mask=spec.get("green_mask", False))
        return self.common_cache[name]

    def common_best(self, frame, name):
        return max(self.common_matches(frame, name), key=lambda hit: hit.score, default=None)

    def course_match(self, frame, name):
        self.check_cancelled()
        spec = self.course.get(name)
        if not isinstance(spec, dict) or not spec.get("template"):
            return None
        template = (PurePosixPath(self.course["template_root"]) / spec["template"]).as_posix()
        return max(self.device.match(frame, template,
                                     spec["roi"], spec["threshold"]),
                   key=lambda hit: hit.score, default=None)

    def dismiss_course_notice(self, frame):
        if not isinstance(frame, np.ndarray):
            return frame
        height, width = frame.shape[:2]
        edge = frame[round(height * .11):round(height * .14):4, ::8]
        center = frame[round(height * .39):round(height * .66):6,
                       round(width * .17):round(width * .83):6]
        if not center.size or not edge.size or np.mean(edge.max(axis=2) < 178) < .85:
            return frame
        if np.mean(center.min(axis=2) > 208) < .64:
            return frame

        from .page_preview import PageRecognizer, normalize

        labels = {"通知": [], "取消": [], "查看": []}
        for line in PageRecognizer(self.device).ocr(frame, roi=pixel_roi(frame, (.11, .37, .78, .36))):
            label = normalize(line.text)
            if label in labels and line.score >= .88:
                labels[label].append(Match(tuple(line.box), line.score))
        if any(len(items) != 1 for items in labels.values()):
            return frame
        title, cancel, view = (labels[name][0] for name in ("通知", "取消", "查看"))
        if not (.43 * width < title.center[0] < .57 * width
                and .20 * width < cancel.center[0] < .43 * width
                and .57 * width < view.center[0] < .80 * width
                and .11 * height < cancel.center[1] - title.center[1]
                and abs(cancel.center[1] - view.center[1]) < .018 * height):
            return frame
        if not (self.foreground_activity() or "").startswith(f"{self.app_package}/"):
            return frame
        self.tap(cancel)
        self.report("已关闭学习通通知，继续核对当前页面")
        return self.capture()

    def check_hard_stop(self, frame):
        """Detect face verification, captcha, or login-required screens without clicking."""
        if not isinstance(frame, np.ndarray) or not frame.size:
            return
        rules = self.common.get("hard_stop_rules") or {}
        if not isinstance(rules, dict):
            return
        # Template-based rules (if present in recognition.json and image exists) run every frame.
        for key, rule in rules.items():
            if not isinstance(rule, dict):
                continue
            template_name = rule.get("template")
            if template_name and (RESOURCES / "image" / template_name).is_file():
                roi = rule.get("roi", (0.0, 0.0, 1.0, 1.0))
                threshold = float(rule.get("threshold", 0.88))
                try:
                    hits = self.device.match(frame, template_name, roi, threshold)
                except RecognitionError:
                    hits = ()
                if isinstance(hits, (list, tuple)) and hits:
                    self.failure_frame = frame
                    label = rule.get("label", key)
                    raise HardStop(f"检测到必停界面（{label}），已保留现场并暂停队列")

        # Text-based rules run once every 3 frames (frames 1, 4, 7, ...).
        self._hard_stop_frame_counter += 1
        if self._hard_stop_frame_counter % 3 != 1:
            return
        from .page_preview import PageRecognizer, normalize

        if getattr(self, "_hard_stop_ocr_frame", None) is frame:
            lines = self._hard_stop_ocr_lines
        elif getattr(self, "flow_text_frame", None) is frame and getattr(self, "flow_text_hits", None):
            lines = self.flow_text_hits
        else:
            try:
                lines = PageRecognizer(self.device).ocr(frame)
            except RecognitionError:
                return
            self._hard_stop_ocr_frame = frame
            self._hard_stop_ocr_lines = lines
        if not isinstance(lines, (list, tuple)) or not lines:
            return
        texts = [(str(getattr(line, "text", "")), normalize(str(getattr(line, "text", "")))) for line in lines]
        content_markers = ("任务点", "章节测验", "由此作答", "单选题", "多选题", "判断题", "填空题")
        in_dense_content = len(texts) >= 12 and any(
            marker in raw for raw, _ in texts for marker in content_markers
        )
        explicit_cues = ("验证", "请", "立即", "重新", "完成", "拖动", "安全", "刷脸", "登录失效", "其他设备")
        quiz_line_re = re.compile(r"^\s*(?:\d{1,3}\s*[.．、]?\s*[\[【]|[A-H]\s*[.．、\s])")
        for key, rule in rules.items():
            if not isinstance(rule, dict):
                continue
            contains = rule.get("contains") or ()
            exact = {normalize(item) for item in (rule.get("exact") or ())}
            for raw, norm in texts:
                matched_exact = bool(norm and norm in exact)
                matched_contains = any(keyword in raw for keyword in contains)
                if not (matched_exact or matched_contains):
                    continue
                if matched_contains and not matched_exact:
                    # Avoid false HardStop when keywords like "滑块"/"人脸识别"/"验证码" appear inside
                    # normal course prose or quiz questions rather than a security modal/dialog.
                    has_explicit_cue = any(cue in raw for cue in explicit_cues)
                    if quiz_line_re.match(raw) and not has_explicit_cue:
                        continue
                    if (in_dense_content or len(norm) > 28) and not has_explicit_cue:
                        continue
                self.failure_frame = frame
                label = rule.get("label", key)
                raise HardStop(f"检测到必停界面（{label}），已保留现场并暂停队列")

    def wait_for(self, detect, message, seconds=24, *, interval=0.75):
        deadline = self.clock() + seconds
        while self.clock() < deadline:
            frame = self.dismiss_course_notice(self.capture())
            self.check_hard_stop(frame)
            result = detect(frame)
            self.check_cancelled()
            if result:
                return frame, result
            self.pause(min(interval, max(0, deadline - self.clock())))
        raise PageTimeout(message)

    def return_to_page(self, detect, message, *, back_limit=1):
        frame = self.dismiss_course_notice(self.capture())
        for attempt in range(back_limit + 1):
            if detect(frame):
                return frame
            if attempt == back_limit or self.device_call(self.device.foreground_package) != self.app_package:
                break
            self.send_back()
            try:
                frame, _ = self.wait_for(detect, message, 4)
                return frame
            except PageTimeout:
                frame = self.capture()
        raise PageTimeout(message)

    def tap(self, match):
        self.click(match.center)
        self.pause(INPUT_SETTLE_SECONDS)

    def click(self, point):
        if getattr(self, "recorder", None) is not None and self.recorder.active:
            before_fid = self.recorder.frame(self.last_frame)
            self.recorder.event("click", point=[int(point[0]), int(point[1])], before_frame=before_fid)
        self.device_call(self.device.click, point, coordinate=True)

    def scroll(self, frame, *, settle=INPUT_SETTLE_SECONDS, refresh_tree=False, **gesture):
        frame = self.dismiss_course_notice(frame)
        self.last_scroll_guarded = False
        provider = getattr(self, "ui_tree", None)
        if refresh_tree and provider is not None and gesture.get("axis", "vertical") == "vertical":
            self.refresh_ui_tree(force=True, container="pipeline")
        if provider is not None and provider.cached is not None:
            from .scroll_controller import gesture_intercepted, safe_scroll_gesture
            snapshot = provider.cached
            if provider.clock() - snapshot.captured_at <= provider.ttl:
                frame_size = frame.shape[1::-1]
                planned = safe_scroll_gesture(snapshot, frame_size, gesture, package=self.app_package)
                if planned is None:
                    self.last_scroll_guarded = True
                    raise PageTimeout("图片或输入控件覆盖滑动起手区域，无法确认到底；请调整页面或设置滚动区域")
                self.last_scroll_guarded = gesture_intercepted(snapshot, frame_size, planned, package=self.app_package)
                gesture = planned
        recording = getattr(self, "recorder", None) is not None and self.recorder.active
        before_fid = self.recorder.frame(frame) if recording else None
        self.device_call(self.device.scroll, frame, coordinate=True, **gesture)
        self.pause(settle)
        after = self.dismiss_course_notice(self.capture())
        if recording:
            after_fid = self.recorder.frame(after)
            self.recorder.event(
                "swipe",
                start=gesture.get("start", 0.84),
                end=gesture.get("end", 0.44),
                lane=gesture.get("lane", 0.50),
                axis=gesture.get("axis", "vertical"),
                duration_ms=490,
                before_frame=before_fid,
                after_frame=after_fid,
            )
        if self.quiz_scope is not None and gesture.get("axis", "vertical") == "vertical":
            direction = 1 if gesture.get("start", .84) > gesture.get("end", .44) else -1
            self.quiz_scope.observe(self, after, direction=direction)
        return after

    def open_next_video(self, chapter_id=None, *, skip_chapters=(), retry=True):
        from .session import prepare_chapter_videos

        if "video" not in self.allowed_content:
            raise ReviewRequired("课程配置未启用视频处理")
        chapter_id, details = self.open_chapter(chapter_id, skip_chapters=skip_chapters, retry=retry)
        try:
            if getattr(self, "content_layout", TABS) == FLOW:
                frame = details
            else:
                frame = prepare_chapter_videos(self, chapter_id, details, retry=retry)
            self.open_pending_video(frame, chapter_id)
            return chapter_id
        except PageTimeout as error:
            self.raise_page_failure(f"课程页面加载失败（{error}）", error)

    def chapter_scope(self):
        return resolve_chapter_scope(self.course)

    def open_chapter(self, chapter_id=None, *, skip_chapters=(), retry=True):
        scope = self.chapter_scope()
        if chapter_id and scope is not None and chapter_id not in scope:
            raise CourseError(f"章节 {chapter_id} 不在当前课程的章节范围内")

        self.active_video = None
        if chapter_id:
            self.active_chapter = chapter_id
        selected = None
        requested = chapter_id

        def start():
            activity = self.foreground_activity()
            if activity and not activity.startswith(f"{self.app_package}/"):
                return self.launch_app()
            return self.locate_course_start()

        def enter(source):
            nonlocal selected, requested
            selected = None
            frame = self.load_course_chapters(*source, retry=False)
            if requested is None:
                frame = self.maybe_initial_sync_chapters(frame)
            self.report("正在查找带橙色任务数的章节")
            chapter = self.find_chapter(frame, requested, skip_chapters, pending_only=requested is None)
            requested = self.active_chapter = chapter.chapter_id
            self.expected_pending = chapter.pending_count
            selected = chapter
            return chapter.chapter_id, self.load_chapter(chapter, retry=False, pending_only=False)

        def current():
            if selected is None:
                raise PageTimeout("尚未确认进入目标章节")
            details, _ = self.wait_for(lambda frame: self.chapter_details_ready(frame, selected.chapter_id),
                                       "等待章节详情页面加载超时", PAGE_TIMEOUT)
            return selected.chapter_id, details

        def reenter():
            if selected is not None:
                return enter((self.return_to_chapters(), "chapters"))
            try:
                frame, page = start()
            except PageTimeout:
                if (self.foreground_activity() or "").startswith(f"{self.app_package}/"):
                    self.send_back()
                return enter(start())
            if page in {"course", "chapters"}:
                frame = self.return_to_page(lambda image: self.common_best(image, "course_list"),
                                            "未能返回「我学的课」", back_limit=2)
                page = "course_list"
            elif page == "course_list":
                frame = self.return_to_page(lambda image: self.start_page(image) == "home",
                                            "未能返回学习通首页")
                page = "home"
            return enter((frame, page))

        try:
            if not retry:
                return enter(start())
            return self.recover_page(lambda: enter(start()), current, reenter, lambda: enter(self.recover_app()),
                                     target="chapter_details")
        except PageTimeout as error:
            self.raise_page_failure(f"课程页面加载失败（{error}）", error)

    def recover_page(self, initial, current, reenter, restart, *, target="course_page"):
        deadline = None
        error = None
        event_id = uuid4().hex
        attempts = {"reentry": 0, "restart": 0}

        def log(stage, outcome):
            payload = {"recovery_id": event_id, "chapter": getattr(self, "active_chapter", None),
                       "course": self.course.get("name"), "target": target,
                       "stage": stage, "outcome": outcome, "attempts": attempts,
                       "evidence": str(error) if error else None}
            try:
                self.diagnostics(json.dumps(payload, ensure_ascii=False))
            except (AttributeError, DatabaseError, OSError):
                pass

        for label, limit, action in (
            ("initial", 1, initial), ("verify", 1, current),
            ("reentry", PAGE_REENTRIES, reenter), ("restart", PAGE_RESTARTS, restart),
        ):
            for attempt in range(1, limit + 1):
                self.ready()
                if label in attempts:
                    activity = self.foreground_activity()
                    if isinstance(activity, str) and not activity.startswith(f"{self.app_package}/"):
                        foreground = activity.split("/", 1)[0]
                        if self.device_call(self.device.app_exited_to_home, self.app_package, foreground) is not True:
                            raise ReviewRequired("前台已离开学习通，请核对当前应用") from error
                        if label == "reentry":
                            break
                    attempts[label] = attempt
                    action_name = "返回上一级重新进入" if label == "reentry" else "重启学习通并恢复原页面"
                    self.report(f"{error}。{action_name}（{attempt}/{limit}）")
                    log(label, "attempt")
                retry_action = action
                waited = False
                while True:
                    self.ready()
                    try:
                        result = retry_action()
                        if error is not None:
                            log(label, "recovered")
                        return result
                    except PageTimeout as failed:
                        error = failed
                        log(label, "attempt_failed")
                        if self.device_call(self.device.network_state) != "no_default_network":
                            break
                        if deadline is None:
                            deadline = self.clock() + NETWORK_WAIT_SECONDS
                        self.report("模拟器网络已断开，等待网络恢复")
                        while self.clock() < deadline:
                            self.pause(min(NETWORK_POLL_SECONDS, deadline - self.clock()))
                            if self.device_call(self.device.network_state) != "no_default_network":
                                if waited:
                                    raise LocalNetworkUnavailable("模拟器网络反复断开") from error
                                waited = True
                                self.report("模拟器网络已恢复，重新识别原页面")
                                retry_action = current
                                break
                        else:
                            raise LocalNetworkUnavailable(f"{error}。等待网络恢复超时，队列已停止自动继续") from error
        log("terminal", "failed")
        self.failure_frame = self.last_frame
        raise PageRecoveryFailed(str(error), event_id) from error

    def raise_page_failure(self, message, error):
        self.ready()
        network = self.device_call(self.device.network_state)
        self.check_cancelled()
        if network == "no_default_network":
            raise LocalNetworkUnavailable(f"{message}。模拟器没有默认网络连接。") from error
        if isinstance(error, PageRecoveryFailed):
            raise PageRecoveryFailed(message, error.event_id) from error
        raise PageTimeout(message) from error

    def locate_course_start(self):
        from .document import is_document_viewer

        if is_document_viewer(self, self.foreground_activity()):
            self.send_back()

        def known_page(frame):
            page = self.start_page(frame)
            if page:
                return page
            if any(self.common_best(frame, name) for name in ("quiz_tab", "quiz_active", "chapters_tab", "chapters_active")):
                return "other_course"
            if (self.foreground_activity() or "").endswith(".ChapterDetailActivity"):
                return "other_course"
            return None

        for attempt in range(4):
            frame, page = self.wait_for(known_page, "请在学习通首页、我的课程或目标课程页面启动", 8)
            if page != "other_course":
                return frame, page
            if attempt < 3:
                self.report("正在返回课程列表以定位目标课程")
                self.send_back()
        raise CourseError("未能返回课程列表，请在学习通打开「我的课程」后重试")

    def load_course_chapters(self, frame, page, *, retry=True):
        if page == "home":
            self.tap(self.common_best(frame, "my_courses"))
            self.report("已点击「我的课程」")
            frame, _ = self.wait_for(lambda image: self.common_best(image, "course_list"),
                                     "未检测到「我学的课」课程列表", PAGE_TIMEOUT)
            page = "course_list"

        retries = PAGE_RETRIES if retry else 0
        attempt = 0
        degraded_retry_used = False
        while True:
            try:
                if page == "course_list":
                    self.tap(self.find_course_entry(frame))
                    frame, page = self.wait_for(self.course_page, "等待目标课程页面加载超时", PAGE_TIMEOUT)
                    self.report(f"已进入「{self.course['name']}」")
                if page == "course":
                    tab = self.common_best(frame, "chapters_tab")
                    if tab is None:
                        anchor = self.chapters_anchor(frame)
                        tab = anchor[0] if anchor is not None else None
                    if tab is not None:
                        self.tap(tab)
                    self.report("正在等待章节列表加载")
                return self.wait_for_chapters()
            except LoadFailed:
                raise
            except PageTimeout as error:
                if (
                    page == "course_list"
                    and not degraded_retry_used
                    and self.locator.strategy["entry"] == Strategy.OCR
                    and self.last_frame is not None
                    and (self.common_best(self.last_frame, "chapters_active")
                         or self.common_best(self.last_frame, "chapters_tab"))
                ):
                    self.locator.degrade("entry", "点击课程入口后未能确认课程标题")
                    degraded_retry_used = True
                    self.report(f"{error}，降级为课程入口模板，返回课程列表后重新进入")
                    frame = self.return_to_page(lambda image: self.common_best(image, "course_list"),
                                                "未能返回「我学的课」", back_limit=2)
                    page = "course_list"
                    continue
                if attempt >= retries:
                    raise
                attempt += 1
                self.report(f"{error}，返回课程列表后重新进入（{attempt}/{retries}）")
                frame = self.return_to_page(lambda image: self.common_best(image, "course_list"),
                                            "未能返回「我学的课」", back_limit=2)
                page = "course_list"

    def load_chapter(self, chapter, *, retry=True, pending_only=False, show_tab=None):
        retries = PAGE_RETRIES if retry else 0
        attempt = 0
        degraded_retry_used = False
        while True:
            self.locator.reset_chapter_mismatch()
            strategy_before = self.locator.strategy["chapter"]
            self.select_chapter(chapter)
            try:
                frame, _ = self.wait_for(lambda image: self.chapter_details_ready(image, chapter.chapter_id),
                                         "等待章节详情页面加载超时", PAGE_TIMEOUT)
                return frame if show_tab is None else show_tab(frame)
            except PageTimeout as error:
                just_degraded = (
                    strategy_before == Strategy.OCR
                    and self.locator.strategy["chapter"] == Strategy.TEMPLATE
                )
                if (
                    not degraded_retry_used
                    and strategy_before == Strategy.OCR
                    and (
                        just_degraded
                        or (self.foreground_activity() or "").endswith(".ChapterDetailActivity")
                    )
                ):
                    if not just_degraded:
                        self.locator.degrade(
                            "chapter",
                            f"进入章节 {chapter.chapter_id} 后详情页核对超时",
                            chapter_id=chapter.chapter_id,
                        )
                    degraded_retry_used = True
                    self.report(f"{error}，降级为章节模板，返回章节列表后重新进入")
                    frame = self.return_to_chapters()
                    chapter = self.find_chapter(frame, chapter.chapter_id, pending_only=pending_only)
                    continue
                if attempt >= retries:
                    raise
                attempt += 1
                self.report(f"{error}，返回章节列表后重新进入（{attempt}/{retries}）")
                frame = self.return_to_chapters()
                chapter = self.find_chapter(frame, chapter.chapter_id, pending_only=pending_only)

    def chapter_tabs_ready(self, frame):
        return next((hit for hit, active in self.chapter_tab_targets(frame).values() if active), None)

    def chapter_details_ready(self, frame, chapter_id):
        layout = getattr(self, "configured_content_layout", getattr(self, "content_layout", TABS))
        pipeline = self.course.get("pipeline")
        custom_pipeline = (isinstance(pipeline, str) and bool(pipeline)
                           or self.course.get("entry_pipeline_full_course") is True)
        tabs = self.chapter_tabs_ready(frame)
        if tabs and layout == FLOW and not custom_pipeline:
            raise ReviewRequired("已进入标签式正文。请在课程编辑中把「章节正文」改为「标签式正文」。")
        if (self.foreground_activity() or "").endswith(".ChapterDetailActivity"):
            from .flow_document import flow_chapter

            observed = flow_chapter(self.device, frame)
            locator = getattr(self, "locator", None)
            if observed is not None and observed != chapter_id:
                if isinstance(locator, CourseLocator) and locator.strategy["chapter"] == Strategy.OCR:
                    locator.record_chapter_mismatch(chapter_id, observed)
                    if locator.strategy["chapter"] == Strategy.TEMPLATE:
                        raise PageTimeout(f"进入的章节号（{observed}）与目标章节 {chapter_id} 不一致")
                return None
            if observed == chapter_id:
                if isinstance(frame, np.ndarray):
                    self._pipeline_chapter_reference = (chapter_id, frame)
                if isinstance(locator, CourseLocator):
                    locator.reset_chapter_mismatch()
                if custom_pipeline:
                    self.content_layout = TABS if tabs else FLOW
                    self.flow_reference = None if tabs else frame
                    return tabs or True
                if tabs and layout == TABS:
                    self.content_layout = TABS
                    return tabs
                if tabs and layout == AUTO:
                    self.content_layout = TABS
                    return tabs
                if layout in {FLOW, AUTO}:
                    self.content_layout = FLOW
                    self.flow_reference = frame
                    return True
                raise ReviewRequired("已进入无标签正文。请在课程编辑的「页面布局」中选择「无标签正文」。")
        if tabs and layout == TABS:
            return tabs
        if tabs and (layout == AUTO or custom_pipeline):
            self.content_layout = TABS
            self.flow_reference = None
            return tabs
        return None

    def _confirmed_pipeline_chapter(self, frame):
        from .flow_document import CHAPTER_ACTIVITY, CHAPTER_TITLE_REGION, flow_chapter

        activity = self.foreground_activity() or ""
        if not activity.startswith(f"{self.app_package}/") or not activity.endswith(CHAPTER_ACTIVITY):
            return None
        reference = self._pipeline_chapter_reference
        if reference is not None and reference[1].shape == frame.shape:
            chapter, before = reference
            x, y, width, height = pixel_roi(frame, CHAPTER_TITLE_REGION)
            area = np.s_[y:y + height, x:x + width]
            if np.array_equal(before[area], frame[area]):
                return chapter
        chapter = flow_chapter(self.device, frame)
        if not chapter:
            return None
        self._pipeline_chapter_reference = (chapter, frame)
        return chapter

    def prepare_pipeline_chapter(self, frame):
        """Bind a chapter reached by custom clicks before running reusable content steps."""
        chapter = self._confirmed_pipeline_chapter(frame)
        if not chapter:
            raise ReviewRequired("未能核实当前章节编号，请打开学习通章节并确保章节标题可见")
        if self.active_chapter == chapter and (
            self.flow_page(frame) if self.using_content_scan() else self.chapter_tabs_ready(frame)
        ):
            return chapter
        self.active_chapter = chapter
        tab = self.chapter_tabs_ready(frame)
        self.content_layout = TABS if tab else FLOW
        self.flow_reference = None if tab else frame
        self.active_content_tab = None
        self.active_content_top = None
        self.content_tab_strip = None
        return chapter

    def chapter_content_tabs(self, frame):
        return {tab: result[0] for tab, result in self.chapter_tab_targets(frame).items()}

    def active_tab_match(self, frame, tab):
        target = self.chapter_tab_targets(frame).get(tab)
        return target[0] if target and target[1] else None

    def chapter_tab_targets(self, frame):
        from .page_preview import TABS_FOUND, tab_text_targets

        if frame is getattr(self, "content_tab_frame", None):
            return self.content_tab_targets
        inactive, selected = {}, []
        for tab, (normal_template, selected_template) in TABS_FOUND.items():
            if hit := self.common_best(frame, normal_template):
                inactive[tab] = hit
            if hit := self.common_best(frame, selected_template):
                selected.append((tab, hit))
        selected.sort(key=lambda item: item[1].score, reverse=True)
        anchor = selected[0][1] if selected else None
        # The colored pills can make different selected templates match the same place.
        # Read the labels independently before assigning a tab or its selection state.
        found = tab_text_targets(self.device, frame, {}, anchor)
        identified = [hit for hit, active in found.values() if active]
        if len(identified) == 1:
            anchor = identified[0]
        elif len(found) >= 2:
            from .tab_contrast import selected_by_contrast

            ordered = sorted(found.items(), key=lambda item: item[1][0].center[0])
            boxes = [hit.box for _, (hit, _) in ordered]
            winner, _ = selected_by_contrast(frame, boxes)
            if winner is not None:
                found = {name: (hit, idx == winner) for idx, (name, (hit, _)) in enumerate(ordered)}
                anchor = ordered[winner][1][0]
            else:
                found = {}
                anchor = None
        elif not found and selected and (len(selected) == 1 or selected[0][1].score - selected[1][1].score >= .04):
            tab, anchor = selected[0]
            found = {tab: (anchor, True)}
        else:
            found = {}
            anchor = None

        if anchor is not None:
            for tab, hit in inactive.items():
                if (tab not in found and abs(hit.center[1] - anchor.center[1]) < frame.shape[0] * .035
                        and all(abs(hit.center[0] - known.center[0]) > .5 * max(hit.box[2], known.box[2])
                                for known, _ in found.values())):
                    found[tab] = (hit, False)
        self.content_tab_frame = frame
        self.content_tab_targets = dict(sorted(found.items(), key=lambda item: item[1][0].center[0]))
        return self.content_tab_targets

    def cover_chapter_tabs(self, frame, visible):
        from .container_coverage import HorizontalTabs

        activity = self.foreground_activity() or ""
        if not activity.startswith(f"{self.app_package}/") or not activity.endswith(".ChapterDetailActivity"):
            raise ReviewRequired("未确认当前为章节正文，无法核对横向标签")
        return HorizontalTabs(self, frame, visible).cover(visible)

    def activate_content_tab(self, frame, tab, *, strip=None):
        frame = self.dismiss_course_notice(frame)
        hit = None
        if strip is not None:
            frame, hit = strip.find(frame, tab)

        def selected(image):
            header = strip.header if strip is not None else (.025, .079, .93, .075)
            if not self.same_list(frame, image, header):
                return None
            if strip is None:
                return self.active_tab_match(image, tab)
            target = strip.read(image).get(tab)
            return target[0] if target and target[1] else None

        if not (active := selected(frame)):
            hit = hit or self.chapter_content_tabs(frame).get(tab)
            if hit is None:
                raise PageTimeout("重新进入章节后未能定位原正文标签")
            self.tap(hit)
            frame, active = self.wait_for(selected, "未能核实原正文标签已选中", PAGE_TIMEOUT)
        self.active_content_tab = tab
        self.active_content_top = active.box[1] + active.box[3]
        self.flow_reference = frame
        return frame

    def using_content_scan(self):
        return self.content_layout == FLOW or isinstance(self.active_content_tab, str)

    def flow_page(self, frame):
        from .flow_media import FLOW_BANNER

        reference = getattr(self, "flow_reference", None)
        if reference is None or not self.same_list(reference, frame, FLOW_BANNER):
            lr = getattr(self, "layout_runtime", None)
            if isinstance(lr, LayoutRuntime) and lr.custom_content and isinstance(frame, np.ndarray):
                lines = getattr(self, "flow_text_hits", ()) if getattr(self, "flow_text_frame", None) is frame else ()
                snap = getattr(getattr(self, "ui_tree", None), "cached", None)
                if lr.content_matches_guard(frame, lines=lines, snapshot=snap):
                    return True
            return False
        tab = getattr(self, "active_content_tab", None)
        if not isinstance(tab, str):
            return True
        top = getattr(self, "active_content_top", None)
        if isinstance(top, int) and frame.shape == reference.shape:
            end = (top - 5) / frame.shape[0]
            if end >= .08 and self.same_list(reference, frame, (.03, end - .05, .90, .05)):
                return True
        return self.active_tab_match(frame, tab) is not None

    def passive_content_body(self, frame):
        tab = getattr(self, "active_content_tab", None)
        if tab in {"video", "quiz"} or (tab is None and self.content_layout != FLOW):
            return False
        from .flow_media import chapter_body_area, text_in_body
        from .page_preview import normalize

        if self.video_load_error(frame):
            return False
        lines = [normalize(line.text) for line in text_in_body(self, frame)]
        if lines:
            states = {"加载中", "正在加载", "加载失败", "网络异常", "任务点", "由此作答", "保存", "提交"}
            content = [line for line in lines if len(line) > 2 and line not in states
                       and not any(hint in line for hint in ("观看时长", "章节测验", "视频不可"))]
            # Chrome labels such as the 任务点 header may share the body with real content.
            return len(content) >= 2
        if tab is None:
            return False
        x, y, w, h = pixel_roi(frame, chapter_body_area(self, frame))
        region = frame[y + 12:y + h - 12:4, x:x + w:4]
        return bool(region.size and np.mean(region.min(axis=2) < 225) < .001
                    and self.device_call(self.device.network_state) == "validated_default_network")

    def flow_content(self, frame):
        from .flow_media import content_types

        if self.flow_page(frame):
            return content_types(self, frame)

    def load_chapter_videos(self, frame, chapter, *, retry=True):
        return self.load_chapter(chapter, retry=retry, pending_only=True, show_tab=self.show_video_list)

    def show_video_list(self, frame):
        if not self.video_page(frame):
            tab = self.chapter_video_tab(frame) or self.common_best(frame, "video_tab")
            if tab is None:
                raise PageTimeout("未识别到原章节的视频标签")
            self.tap(tab)
        frame, _ = self.wait_for(self.video_list_ready, "等待章节视频列表加载超时", PAGE_TIMEOUT)
        return frame

    def open_chapter_tab(self, frame, chapter_id, show_tab, *, retry=True, recover=True, verify=None):
        if not retry:
            return show_tab(frame)

        def enter(chapters):
            chapter = self.find_chapter(chapters, chapter_id, pending_only=False)
            return show_tab(self.load_chapter(chapter, retry=False))

        if recover:
            def current():
                if verify is not None:
                    latest, _ = self.wait_for(lambda image: self.same_list(frame, image, (.025, .12, .93, .098))
                                              and verify(image), "尚未核实原章节标签内容", 4)
                    return latest
                raise PageTimeout("当前页面尚未核实业务结果")

            return self.recover_page(
                lambda: show_tab(frame), current, lambda: enter(self.return_to_chapters()),
                lambda: enter(self.load_course_chapters(*self.recover_app(), retry=False)),
                target=getattr(show_tab, "__name__", "chapter_tab"),
            )

        retries = PAGE_RETRIES if retry else 0
        for attempt in range(retries + 1):
            try:
                if attempt:
                    chapter = self.find_chapter(self.return_to_chapters(), chapter_id, pending_only=False)
                    frame = self.load_chapter(chapter, retry=False)
                return show_tab(frame)
            except PageTimeout as error:
                if attempt == retries:
                    raise
                self.report(f"{error}，返回章节列表后重新进入章节 {chapter_id}（{attempt + 1}/{retries}）")

    def select_chapter(self, chapter):
        self.tap(chapter.match)
        self.report(f"已选择章节 {chapter.chapter_id}")

    def return_to_chapters(self):
        self.return_to_page(lambda frame: self.course_page(frame) == "chapters",
                            "未确认返回原课程的章节列表", back_limit=3)
        return self.wait_for_chapters()

    def open_pending_video(self, frame, chapter_id, *, on_open=None):
        self.require_writable("播放视频")
        target = self.find_pending_video(frame)
        self.record_learning_task(chapter_id, "video", "completed" if target is None else "pending",
                                  source="video_list_verified")
        if target is None:
            raise NoPendingVideo(chapter_id)
        self.open_video_target(target, chapter_id, on_open=on_open)

    def open_video_target(self, target, chapter_id, *, on_open=None):
        self.require_writable("播放视频")
        self.active_video = None
        self.player_monitor = None
        self.recovery_event = None
        self.completed_video_frame = None
        self.active_chapter = chapter_id
        self.retry_resume_until = None
        self.failure_frame = None
        if on_open is not None:
            on_open()
        try:
            error_frame = self.play_target(target)
        except (AppUnexpectedExit, VideoLoadFailed) as error:
            if getattr(self, "manifest_execution", False) is True:
                if isinstance(error, AppUnexpectedExit):
                    raise
                frame = self.capture()
                if not self.video_load_error(frame):
                    raise
                self.retry_active_video(frame)
            else:
                self.recover_video(error)
        else:
            if error_frame is not None:
                self.retry_active_video(error_frame)

    def record_learning_task(self, chapter_id, task_type, status, *, source, confirmed_change=False):
        if self.progress_history is not None:
            self.progress_history.records.update_task(
                self.device.address, self.course["name"], chapter_id, task_type, status,
                source=source, run_id=self.run_id, confirmed_change=confirmed_change,
            )

    def record_learning_review(self, chapter_id, task_type, reason):
        if self.progress_history is not None:
            self.progress_history.records.mark_needs_review(
                self.device.address, self.course["name"], chapter_id, task_type, reason, run_id=self.run_id,
            )

    def play_target(self, target):
        latest = self.capture()
        if getattr(target, "require_chapter_confirmation", False) is True:
            current_chapter = self._confirmed_pipeline_chapter(latest)
            if current_chapter != target.chapter:
                raise VideoIdentityUnknown(f"播放前无法核实仍在原章节 {target.chapter}，请重新定位视频")
        if (getattr(self, "content_layout", TABS) == FLOW
                or isinstance(getattr(self, "active_content_tab", None), str)):
            activity = self.foreground_activity() or ""
            if (not activity.startswith(f"{self.app_package}/") or not activity.endswith(".ChapterDetailActivity")
                    or not self.flow_page(latest)
                    or not self.same_list(target.frame, latest, (.025, .19, .93, .79))):
                raise VideoIdentityUnknown("点击播放前章节正文已变化，请重新定位原视频。")
        elif not self.video_page(latest) or not self.same_list(target.frame, latest, (.025, .19, .93, .79)):
            target = self.tracked_video(latest, target, pending=True)
            if target is None:
                raise VideoIdentityUnknown("播放入口位置已变化，未能重新定位原视频")
        self.active_video = target
        self.tap(target.button)
        try:
            frame, state = self.wait_for_player_result(PAGE_TIMEOUT)
        except PageTimeout as error:
            raise VideoLoadFailed("点击播放入口后未确认实际播放或播放器状态") from error
        if state == Playback.ERROR:
            return frame
        if state == Playback.PLAYING:
            self.report(f"章节 {self.active_chapter} 的视频已开始播放。按 Esc 可返回。")
        else:
            self.report(f"章节 {self.active_chapter} 的播放器已打开")
        return None

    def wait_for_player_result(self, seconds):
        monitor = self.current_player_monitor()
        last_probe = self.clock()
        activity = None
        observation = None

        def settled(frame):
            nonlocal last_probe, activity, observation
            activity = self.foreground_activity()
            self.check_player_departure(activity)
            observation = monitor.observe(frame, activity)
            state = observation.state
            if self.resume_paused_after_retry(frame, observation):
                return None
            if state in {Playback.ERROR, Playback.ENDED}:
                return state
            if state == Playback.PLAYING and (observation.advanced or observation.motion):
                return state
            if state == Playback.PAUSED and observation.duration is not None:
                return state
            last_probe = self.probe_player_controls(frame, observation, last_probe)
            return None

        try:
            return self.wait_for(settled, "等待播放器加载结果超时", seconds)
        except PageTimeout as error:
            if (activity and activity.endswith(self.player_activity) and observation is not None
                    and not observation.buffering and observation.state != Playback.INTERRUPTED):
                raise VideoStateUnknown("已打开播放器，但未能核实播放状态。已保留当前页面，请核对") from error
            raise

    def make_player_monitor(self, *, started=False):
        return PlayerMonitor(self, started=started)

    def current_player_monitor(self):
        if self.player_monitor is None:
            self.player_monitor = self.make_player_monitor()
        return self.player_monitor

    def probe_player_controls(self, frame, observation, last_probe, *, interval=PROBE_INTERVAL):
        now = self.clock()
        if now - last_probe < interval:
            return last_probe
        if observation.controls == Controls.VISIBLE:
            return now
        if observation.controls == Controls.HIDDEN and observation.state in {Playback.PLAYING, Playback.UNKNOWN}:
            self.show_player_controls(frame)
            return now
        return last_probe

    def show_player_controls(self, frame):
        width = frame.shape[1]
        # A point inside the image, away from the progress bar and center button.
        self.click((round(width * 0.25), round(width * 0.36)))

    def click_video_dialog(self, frame, dialog, *, leave=False):
        retry_button, exit_button = VIDEO_DIALOG_BUTTONS[dialog]
        action = exit_button if leave else retry_button
        button = self.common_best(frame, "video_dialog_return") if leave and dialog == "load" else None
        if action:
            button = button or self.common_best(frame, action)
        if not leave and not button and dialog in {"load", "progress"}:
            alternate = "progress" if dialog == "load" else "load"
            button = self.common_best(frame, VIDEO_DIALOG_BUTTONS[alternate][0])
        if not button:
            raise VideoLoadFailed("已识别视频弹窗，但未找到对应按钮")
        self.click(button.center)

    def retry_active_video(self, frame):
        dialog = self.video_load_error(frame)
        if dialog:
            self.recover_video(VideoLoadFailed(f"播放器弹窗（{dialog}）"), frame, dialog)

    def discard_player_state(self, frame=None):
        frame = self.capture() if frame is None else frame
        for _ in range(3):
            self.check_cancelled()
            activity = self.foreground_activity() or ""
            if not activity.startswith(f"{self.app_package}/"):
                break
            dialog = self.video_load_error(frame)
            if dialog:
                try:
                    self.click_video_dialog(frame, dialog, leave=True)
                except VideoLoadFailed:
                    self.send_back()
                else:
                    self.pause(INPUT_SETTLE_SECONDS)
            elif self.flow_page(frame) or self.video_list_ready(frame) or self.course_page(frame) == "chapters":
                return frame
            elif activity.endswith(self.player_activity) or self.player_controls(frame):
                self.send_back()
            else:
                break
            frame = self.capture()
        return frame

    def recovery_log(self, event, stage, outcome, error=None):
        record = {
            "recovery_id": event.id, "chapter": event.chapter, "stage": stage, "outcome": outcome,
            "attempts": {"player": event.player, "reentry": event.reentry, "restart": event.restart},
            "limits": ({"player": 2, "reentry": 1, "restart": 0} if getattr(self, "manifest_execution", False) is True
                       else {"player": VIDEO_RETRY_LIMIT, "reentry": VIDEO_LIST_RETRIES, "restart": 1}),
            "dialogs": sorted(event.dialogs), "android_network": event.network, "category": event.category(error),
        }
        if self.restart_app_closed is not None:
            record["app_closed"] = self.restart_app_closed
        if error:
            record["evidence"] = str(error)
        try:
            self.diagnostics(json.dumps(record, ensure_ascii=False))
        except (DatabaseError, OSError):
            pass

    def recover_video(self, error, frame=None, dialog=None):
        exited = isinstance(error, AppUnexpectedExit)
        manifest = getattr(self, "manifest_execution", False) is True
        if exited and manifest:
            raise error
        if self.recovery_event is None:
            self.recovery_event = RecoveryEvent(self.active_video, self.active_chapter)
        event = self.recovery_event
        self.restart_app_closed = None
        if dialog:
            event.dialogs.add(dialog)
        self.failure_frame = frame if frame is not None else self.last_frame
        stage = "detection"
        self.recovery_log(event, stage, "detected", error)
        try:
            if exited:
                detail = self.device_call(self.device.last_app_exit, self.app_package)
                if detail:
                    self.recovery_log(event, "android_exit_info", "detected", f"Android 最近的进程退出记录 · {detail}")
            stages = (("restart", 1),) if exited else (
                ("player", VIDEO_RETRY_LIMIT), ("reentry", VIDEO_LIST_RETRIES), ("restart", 1),
            )
            if manifest:
                stages = (("player", 2), ("reentry", 1))
            for stage, limit in stages:
                first_attempt = getattr(event, stage) + 1
                for attempt in range(first_attempt, limit + 1):
                    self.ready()
                    if stage == "player":
                        frame = self.capture()
                        current_dialog = self.video_load_error(frame)
                        if not current_dialog:
                            if attempt == first_attempt and dialog is not None:
                                try:
                                    self.verify_video_recovery()
                                except (VideoLoadFailed, PageTimeout) as verification_error:
                                    error = verification_error
                                    if error_dialog := getattr(error, "dialog", None):
                                        event.dialogs.add(error_dialog)
                                    self.recovery_log(event, "detection", "verification_failed", error)
                                    frame = self.capture()
                                    current_dialog = self.video_load_error(frame)
                                else:
                                    self.check_cancelled()
                                    self.recovery_log(event, "detection", "recovered")
                                    self.failure_frame = None
                                    return
                            if not current_dialog:
                                break
                        dialog = current_dialog
                        self.failure_frame = frame
                        if dialog == "network":
                            event.dialogs.add(dialog)
                            event.network = self.device_call(self.device.network_state)
                            if event.network == "no_default_network":
                                raise LocalNetworkUnavailable("模拟器网络已断开")
                            break
                    elif event.target is None:
                        raise VideoIdentityUnknown(f"{error}。未能确认原视频条目，请核对") from error

                    setattr(event, stage, attempt)
                    self.recovery_log(event, stage, "attempt")
                    action = {"player": "处理播放器错误", "reentry": "重新进入原视频", "restart": "重启学习通"}[stage]
                    self.report(f"{action}（{attempt}/{limit}），完成后验证播放状态")
                    try:
                        if stage == "player":
                            self.retry_video_in_player(frame, dialog)
                        elif stage == "reentry":
                            self.reenter_original_video(self.leave_video_player(), target=event.target)
                        else:
                            if exited:
                                self.player_monitor = None
                                start_frame, page = self.launch_app()
                            else:
                                start_frame, page = self.reopen_app()
                            chapters = self.load_course_chapters(start_frame, page, retry=False)
                            video_list = self.reopen_video_chapter(chapters, event.chapter)
                            self.reenter_original_video(video_list, target=event.target)
                    except (VideoLoadFailed, PageTimeout, NoPendingChapter) as attempt_error:
                        error = attempt_error
                        if self.last_frame is not None:
                            self.failure_frame = self.last_frame
                        if evidence := getattr(error, "dialog", None):
                            event.dialogs.add(evidence)
                        self.recovery_log(event, stage, "attempt_failed", error)
                    else:
                        self.check_cancelled()
                        self.recovery_log(event, stage, "recovered")
                        self.failure_frame = None
                        return
            raise error
        except NoPendingVideo:
            self.failure_frame = None
            self.recovery_log(event, stage, "recovered")
            raise
        except AppUnexpectedExit as exit_error:
            if manifest:
                self.recovery_log(event, stage, "failed", exit_error)
                raise
            if exited or event.restart:
                self.recovery_log(event, stage, "failed", exit_error)
                raise RecoveryFailed("学习通再次退出，已用完当前视频的重启次数",
                                     exit_error.category, event.id) from exit_error
            self.recover_video(exit_error, self.last_frame)
            return
        except Cancelled as cancelled:
            self.recovery_log(event, stage, "cancelled", cancelled)
            raise
        except ReviewRequired as review:
            if isinstance(review, VideoStateUnknown) and self.last_frame is not None:
                self.failure_frame = self.last_frame
            self.recovery_log(event, stage, "needs_review", review)
            raise
        except LocalNetworkUnavailable as disconnected:
            self.recovery_log(event, stage, "failed", disconnected)
            raise
        except (CourseError, OSError) as failed:
            if self.cancel.is_set():
                self.recovery_log(event, stage, "cancelled")
                self.check_cancelled()
            if event.restart and not isinstance(failed, AdbDisconnected):
                try:
                    event.network = self.device_call(self.device.network_state)
                except AdbDisconnected as disconnected:
                    failed = disconnected
            category = event.category(failed)
            self.recovery_log(event, stage, "failed", failed)
            reason = {
                "adb_disconnected": "ADB 连接已中断",
                "local_network": "模拟器没有默认网络连接",
                "service_suspected": "模拟器网络已通过 Android 验证，学习通多种操作失败，疑似服务端不可用",
            }.get(category, "重启学习通后仍无法验证原视频" if event.restart else "无法恢复原视频")
            raise RecoveryFailed(f"{reason}（{failed}）。恢复事件 {event.id}", category, event.id) from failed
        finally:
            self.retry_resume_until = None

    def retry_video_in_player(self, frame, dialog):
        self.click_video_dialog(frame, dialog)
        if dialog == "quiz":
            page = self.wait_after_video_dialog(self.video_list_ready, "点击确定后未返回视频列表")
            if self.confirmed_video_row(page, self.active_video):
                self.completed_video_frame = page
                return
            raise VideoLoadFailed("测验加载弹窗关闭后已离开播放器")
        self.retry_resume_until = self.clock() + RETRY_RESUME_SECONDS
        if dialog == "progress":
            after = self.wait_after_video_dialog(lambda image: not self.video_load_error(image), "进度错误弹窗仍未关闭")
            self.resume_after_progress_retry(after)
        self.verify_video_recovery()

    def leave_video_player(self):
        def parent(frame):
            return self.video_list_ready(frame) or self.course_page(frame) == "chapters"

        frame = self.capture()
        if getattr(self, "manifest_execution", False) is True:
            frame = self.discard_player_state(frame)
            if not parent(frame):
                frame = self.return_to_page(parent, "未确认返回原视频列表", back_limit=2)
        elif dialog := self.video_load_error(frame):
            self.click_video_dialog(frame, dialog, leave=True)
            frame = self.wait_after_video_dialog(parent, "未确认退出播放器")
        elif not parent(frame):
            frame = self.return_to_page(parent, "未确认返回原视频列表")
        if self.course_page(frame) == "chapters":
            self.check_chapter_progress(frame)
            return self.reopen_video_chapter(frame, self.active_chapter)
        return frame

    def reenter_original_video(self, frame, *, target):
        tracked, completed = self.find_tracked_video(frame, target)
        if completed:
            self.completed_video_frame = tracked.frame
            return
        self.active_video = tracked
        self.retry_resume_until = self.clock() + RETRY_RESUME_SECONDS
        self.tap(tracked.button)
        self.verify_video_recovery()

    def verify_video_recovery(self):
        monitor = self.current_player_monitor()
        last_probe = self.clock()
        sample = None
        observation = None
        stationary = False

        def verified(frame):
            nonlocal sample, observation, last_probe, stationary
            activity = self.foreground_activity()
            self.check_player_departure(activity)
            observation = monitor.observe(frame, activity)
            stationary = False
            if observation.state == Playback.ERROR:
                raise VideoLoadFailed(f"验证期间再次出现播放器弹窗（{monitor.pending_dialog}）",
                                      dialog=monitor.pending_dialog)
            if observation.state == Playback.LEFT:
                if self.confirmed_video_row(frame, self.active_video):
                    self.completed_video_frame = frame
                    return Playback.LEFT
                raise VideoLoadFailed("验证期间离开播放器，未确认恢复播放")
            if observation.state == Playback.ENDED:
                return Playback.ENDED
            if self.resume_paused_after_retry(frame, observation):
                sample = None
                return None
            if observation.state in {Playback.PLAYING, Playback.UNKNOWN} and observation.has_timing:
                now = self.clock()
                position, duration = observation.position, observation.duration
                if sample is not None and duration == sample[1]:
                    advance = position - sample[0]
                    if observation.state == Playback.PLAYING and 0 < advance <= now - sample[2] + 2:
                        return observation
                    stationary = advance == 0 and not observation.motion
                sample = (position, duration, now)
            elif observation.state not in {Playback.PLAYING, Playback.UNKNOWN}:
                sample = None
            last_probe = self.probe_player_controls(frame, observation, last_probe, interval=RECOVERY_PROBE_INTERVAL)
            return None

        try:
            _, result = self.wait_for(verified, "恢复验证超时，播放时间没有推进", PAGE_TIMEOUT, interval=0.8)
        except PageTimeout as error:
            if observation is not None and not (observation.buffering or stationary
                                                  or observation.state == Playback.INTERRUPTED):
                raise VideoStateUnknown("未能核实原视频播放时间已推进。已保留当前页面，请核对") from error
            raise
        if result == Playback.ENDED:
            if self.active_video is None:
                raise VideoIdentityUnknown("视频已结束，但未能确认原视频任务点，请核对")
            activity = self.foreground_activity()
            if activity and activity.endswith(self.player_activity):
                self.send_back()
            self.completed_video_frame = self.confirm_completed_video(self.active_video)
        elif result != Playback.LEFT and self.on_recovered_playback is not None:
            self.on_recovered_playback(result)

    def wait_after_video_dialog(self, detect, message):
        try:
            frame, _ = self.wait_for(detect, message, PAGE_TIMEOUT, interval=0.2)
            return frame
        except PageTimeout as error:
            raise VideoLoadFailed(message) from error

    def resume_paused_after_retry(self, frame, observation):
        if self.retry_resume_until is None:
            return False
        state = observation.state
        if (self.clock() >= self.retry_resume_until or state in {Playback.LEFT, Playback.ENDED, Playback.ERROR}
                or (state == Playback.PLAYING and (observation.advanced or observation.motion))):
            self.retry_resume_until = None
            return False
        if state == Playback.PAUSED and observation.controls == Controls.VISIBLE:
            button = self.common_best(frame, "player_play")
            if button:
                self.click(button.center)
                self.retry_resume_until = None
                self.report("检测到重试后播放器暂停，已点击中央播放按钮")
                return True
        return False

    def resume_after_progress_retry(self, frame):
        monitor = self.current_player_monitor()
        deadline = self.clock() + 9
        last_position, stationary_since = None, self.clock()
        probed = tapped_scrubber = False
        tapped_icons = set()
        while self.clock() < deadline:
            activity = self.foreground_activity()
            observation = monitor.observe(frame, activity)
            if (monitor.pending_dialog or observation.state in {Playback.LEFT, Playback.ENDED}
                    or observation.advanced or observation.motion):
                if observation.state in {Playback.LEFT, Playback.ENDED} or (
                        observation.state == Playback.PLAYING and (observation.advanced or observation.motion)):
                    self.retry_resume_until = None
                return
            if not probed and observation.controls == Controls.HIDDEN and observation.state == Playback.UNKNOWN:
                self.show_player_controls(frame)
                probed = True
            if observation.controls == Controls.VISIBLE and observation.position is not None:
                now = self.clock()
                if observation.position != last_position:
                    last_position, stationary_since = observation.position, now
                elif now - stationary_since >= 1.5:
                    if not tapped_scrubber and (point := monitor.scrubber(frame)):
                        self.click(point)
                        tapped_scrubber, stationary_since = True, now
                    else:
                        for name, shown in (("player_play", monitor.play_icon), ("player_pause", monitor.pause_icon)):
                            if name not in tapped_icons and shown(frame) and (button := self.common_best(frame, name)):
                                self.click(button.center)
                                if name == "player_play":
                                    self.retry_resume_until = None
                                tapped_icons.add(name)
                                stationary_since = now
                                break
            self.pause(0.5)
            frame = self.capture()

    def find_tracked_video(self, frame, target):
        if target is not None and getattr(target, "anchor_y", None) is not None:
            from .flow_media import chapter_viewports, viewport_scene

            old_cover = self.video_cover(target.frame, target.button)
            previous = None
            for image, offset in chapter_viewports(self, frame):
                candidates = [block for block in viewport_scene(self, image, offset, previous)
                              if block.kind == "video" and block.target is not None
                              and abs(block.y + offset - target.anchor_y) <= 24
                              and self.same_video_cover(old_cover, self.video_cover(image, block.target.button))]
                if len(candidates) == 1:
                    block = candidates[0]
                    tracked = replace(block.target, anchor_y=block.y + offset,
                                      completion_fraction=target.completion_fraction)
                    return tracked, block.status == "done"
                previous = (image, offset)
            raise VideoIdentityUnknown("未能在相邻画面确认跨屏视频任务点")

        def inspect(frame):
            if not self.video_list_ready(frame):
                raise PageTimeout("未确认已重新进入章节视频列表")
            for completed in (True, False):
                refreshed = self.tracked_video(frame, target, pending=not completed)
                if refreshed:
                    return refreshed, completed
            return None

        found = self.scan_video_list(frame, inspect)
        if found is None:
            raise VideoIdentityUnknown("未能重新确认原视频及其任务点状态，请核对")
        return found

    def send_back(self, *, settle=INPUT_SETTLE_SECONDS):
        if getattr(self, "recorder", None) is not None and self.recorder.active:
            before_fid = self.recorder.frame(self.last_frame)
            self.recorder.event("back", before_frame=before_fid)
        self.device_call(self.device.esc, coordinate=True)
        self.pause(settle)

    def recover_app(self):
        activity = self.foreground_activity()
        if isinstance(activity, str) and not activity.startswith(f"{self.app_package}/"):
            foreground = activity.split("/", 1)[0]
            if self.device_call(self.device.app_exited_to_home, self.app_package, foreground) is True:
                return self.launch_app()
            raise ReviewRequired("前台已离开学习通，请核对当前应用")
        return self.reopen_app()

    def reopen_app(self):
        self.device_call(self.device.stop_app, self.app_package)
        self.restart_app_closed = True
        self.pause(INPUT_SETTLE_SECONDS)
        return self.launch_app()

    def launch_app(self):
        self.device_call(self.device.start_app, self.launcher)
        if self.restart_app_closed:
            self.restart_app_closed = False
        self.pause(INPUT_SETTLE_SECONDS)
        return self.wait_for(self.start_page, "打开学习通后未识别到课程入口", PAGE_TIMEOUT)

    def start_page(self, frame):
        if self.common_best(frame, "my_courses"):
            return "home"
        if self.common_best(frame, "course_list"):
            return "course_list"
        return self.course_page(frame)

    def course_page(self, frame):
        anchor = self.chapters_anchor(frame)
        if anchor is None:
            return None
        if not self.locator.title_matches(frame):
            return None
        return "chapters" if anchor[1] else "course"

    def chapters_anchor(self, frame):
        """Selected 章节 tab, or the inactive one: templates first, OCR for redesigned pages."""
        if frame is getattr(self, "_tab_anchor_frame", None):
            return self._tab_anchor_cache
        anchor = None
        selected = self.common_best(frame, "chapters_active")
        if selected is not None:
            anchor = (selected, True)
        else:
            inactive = self.common_best(frame, "chapters_tab")
            anchor = (inactive, False) if inactive is not None else self.ocr_chapters_anchor(frame)
        self._tab_anchor_frame, self._tab_anchor_cache = frame, anchor
        return anchor

    def ocr_chapters_anchor(self, frame, *, roi=None):
        from .page_preview import PageRecognizer

        height, width = frame.shape[:2]
        search_roi = roi if roi is not None else (
            round(width * .02), round(height * .22), round(width * .96), round(height * .40)
        )
        try:
            lines = PageRecognizer(self.device).ocr(frame, roi=search_roi)
        except (Cancelled, HardStop, AdbDisconnected):
            raise
        except (RecognitionError, CourseError, AttributeError, TypeError):
            return None
        if not isinstance(lines, (list, tuple)):
            return None
        labels = {"任务", "知识图谱", "章节", "更多"}
        rows = {}
        for line in lines:
            text = getattr(line, "text", "").strip()
            if text in labels:
                rows.setdefault(round(line.box[1] / max(1.0, height * .02)), []).append(line)
        group = max(rows.values(), key=len, default=())
        chapter = next((line for line in group if line.text.strip() == "章节"), None)
        if len(group) < 2 or chapter is None:
            return None
        from .tab_contrast import selected_by_contrast

        ordered = sorted(group, key=lambda line: line.box[0])
        boxes = [tuple(line.box) for line in ordered]
        winner, _ = selected_by_contrast(frame, boxes)
        if winner is not None:
            is_selected = ordered[winner] is chapter
        else:
            is_selected = self.blue_underline(frame, chapter.box)
        return Match(tuple(chapter.box), float(chapter.score)), is_selected

    @staticmethod
    def blue_underline(frame, box):
        """Selected-tab indicator below the OCR text box.

        The indicator is not guaranteed to touch the text box: on the 职业综合英语
        course page it is painted 19–23 px lower, so the old ``bottom + 0.45*h``
        window (324 px) missed a bar at 330–334 px. Search a taller band, then
        require one continuous blue run instead of scattered antialiased pixels.
        """
        if not isinstance(frame, np.ndarray) or not frame.size:
            return False
        x, y, width, height = (int(value) for value in box)
        if width <= 0 or height <= 0:
            return False
        x0, x1 = max(0, x), min(frame.shape[1], x + width)
        top = max(0, y + height - 2)
        bottom = min(frame.shape[0], y + height + max(10, round(height * 1.2)))
        strip = frame[top:bottom, x0:x1].astype(np.int16)
        if not strip.size:
            return False
        blue, green, red = strip.transpose(2, 0, 1)
        mask = (blue > 140) & (blue - red > 60) & (blue - green > 20)
        if not mask.any():
            return False
        # Indicator rows carry a wide blue segment; glyph antialiasing does not.
        row_hits = mask.sum(axis=1) >= max(4, round((x1 - x0) * .18))
        if not row_hits.any():
            return False
        run, best = 0, 0
        for row in mask[row_hits]:
            for value in row:
                run = run + 1 if value else 0
                if run > best:
                    best = run
        return bool(best >= max(10, round(width * .30)))

    def course_list_tabs(self, frame):
        """Read switchable course-list tabs (e.g. '我学的课', '我教的课') via OCR."""
        from .page_preview import PageRecognizer, normalize

        if not isinstance(frame, np.ndarray) or not frame.size:
            return []
        try:
            lines = PageRecognizer(self.device).ocr(frame, roi=pixel_roi(frame, (0.02, 0.08, 0.96, 0.14)))
        except (Cancelled, HardStop, AdbDisconnected):
            raise
        except (RecognitionError, CourseError, AttributeError, TypeError):
            return []
        if not isinstance(lines, (list, tuple)):
            return []
        known_tabs = {"我学的课", "我教的课", "全部课程", "进行中", "已结课"}
        found = []
        seen = set()
        for line in sorted(lines, key=lambda h: h.box[0]):
            label = normalize(getattr(line, "text", ""))
            if label in known_tabs and label not in seen:
                seen.add(label)
                found.append((label, Match(tuple(line.box), float(getattr(line, "score", 0.9)))))
        return found[:3]

    def find_course_entry(self, frame):
        latest = frame

        def inspect(image):
            nonlocal latest
            latest = image
            if not self.common_best(image, "course_list"):
                raise PageTimeout("已离开「我学的课」课程列表")
            return self.locator.find_entry(image)

        def inspect_other_tab(image):
            nonlocal latest
            latest = image
            if not self.common_best(image, "course_list") and not self.course_list_tabs(image):
                raise PageTimeout("已离开课程列表页面")
            return self.locator.find_entry(image)

        entry = self.scan_list(frame, inspect, area=(0.035, 0.12, 0.90, 0.86), limit=6)
        if entry is None:
            # Try switching course-list tabs (e.g., 我学的课 / 我教的课, up to 3 tabs) safely.
            tabs = self.course_list_tabs(frame)
            default_tab = next((hit for label, hit in tabs if label == "我学的课"), None)
            switched = False
            if len(tabs) > 1:
                for label, hit in tabs[:3]:
                    if label == "我学的课":
                        continue
                    self.tap(hit)
                    switched = True
                    tab_frame = self.capture()
                    latest = tab_frame
                    try:
                        entry = self.scan_list(tab_frame, inspect_other_tab, area=(0.035, 0.12, 0.90, 0.86), limit=6)
                    except PageTimeout:
                        entry = None
                    if entry is not None:
                        break
            if entry is None and switched and default_tab is not None:
                # Always restore the primary '我学的课' tab before template fallback or error.
                self.tap(default_tab)
                latest = self.capture()

        if entry is None and self.locator.strategy["entry"] == Strategy.OCR:
            self.locator.degrade("entry", "扫描课程列表未匹配到课程名称")
            entry = self.scan_list(latest, inspect, area=(0.035, 0.12, 0.90, 0.86), limit=6)
        if entry is None:
            raise CourseError(f"在课程列表中未找到「{self.course['name']}」")
        return entry

    def wait_for_chapters(self):
        def loaded(frame):
            if self.course_page(frame) != "chapters" or self.common_best(frame, "chapters_empty"):
                return None
            return (self.common_best(frame, "chapters_ready") or self.common_best(frame, "group_collapsed")
                    or self.chapter_list_end(frame)
                    or any(self.chapter_matches(frame, chapter) for chapter in self.course["chapters"]
                           if chapter.get("template"))
                    or bool(self.chapter_number_rows(frame)))

        try:
            frame, _ = self.wait_for(loaded, "等待章节列表加载超时", PAGE_TIMEOUT)
        except PageTimeout as error:
            if self.last_frame is not None and self.common_best(self.last_frame, "chapters_empty"):
                raise LoadFailed("学习通章节页显示「暂无内容」") from error
            raise
        if self.progress_history is not None:
            if getattr(self, "_had_chapter_data", None) is None:
                self._had_chapter_data = self._has_saved_chapter_data()
            self.observe_chapter_badges(frame)
        self.check_chapter_progress(frame)
        return frame

    def _has_saved_chapter_data(self) -> bool:
        from .progress import ProgressHistory

        history = getattr(self, "progress_history", None)
        if not isinstance(history, ProgressHistory):
            return True
        if history.chapter_inventory(self.course_path):
            return True
        return any(cp == self.course_path for cp, _, _ in history.chapter_badges(self.device.address))

    def maybe_initial_sync_chapters(self, frame):
        """In auto chapter mode, scan the chapter directory once when no cached data exists yet."""
        from .progress import ProgressHistory

        if (
            self.chapter_scope() is not None
            or not isinstance(getattr(self, "progress_history", None), ProgressHistory)
            or getattr(self, "_initial_directory_synced", False)
            or getattr(self, "_had_chapter_data", True) is not False
        ):
            return frame
        self._initial_directory_synced = True
        self.report("首次进入自动章节模式，正在扫描目录以统计已完成与待完成章节…")
        try:
            completed, observed, total = self.sync_chapter_badges()
        except (Cancelled, HardStop, AdbDisconnected):
            raise
        except (CourseError, ReviewRequired):
            return frame
        no_task = sum(done is None for done in self.saved_badges.values())
        tracked = max(0, total - no_task)
        remaining = max(0, tracked - completed)
        self.report(f"目录统计完成：共 {observed} 章（含任务点 {tracked} 章），已完成 {completed} 章，待完成 {remaining} 章")
        self._had_chapter_data = True
        return self.capture()

    def chapter_list_end(self, frame):
        return self.common_best(frame, "chapter_list_end") or self.common_best(frame, "list_end")

    def check_chapter_progress(self, frame):
        if self.progress_history is None:
            return
        if frame is self.progress_frame:
            return self.progress_snapshot
        address, course = self.device.address, self.course["name"]
        label = self.common_best(frame, "chapters_ready")
        if not label:
            return self.progress_history.read_course_progress(address, course)
        label_left, top, width, height = label.box
        left = label_left + width
        right = left + round(frame.shape[1] * 0.19)
        margin = max(3, height // 5)
        crop = np.ascontiguousarray(frame[max(0, top - margin):top + height + margin, left:right])
        digits = self.device.read_text(crop, COURSE_PROGRESS_PATTERN)
        match = re.fullmatch(COURSE_PROGRESS_PATTERN, digits or "")
        reading = tuple(map(int, match.groups())) if match else None
        # The header counts course-wide task points. Directory badges belong to individual chapter rows.
        snapshot = self.progress_history.update_course_progress(address, course, reading)
        self.progress_frame, self.progress_snapshot = frame, snapshot
        return snapshot

    @staticmethod
    def orange_at(frame, x, y, radius=14):
        patch = frame[max(0, y - radius):y + radius, max(0, x - radius):x + radius]
        blue, green, red = patch.transpose(2, 0, 1).astype(np.int16)
        orange = (red >= 231) & (green >= 112) & (green <= 218) & (green - blue >= 40)
        return np.count_nonzero(orange) >= 0.32 * (2 * radius) ** 2

    def chapter_matches(self, frame, chapter):
        self.check_cancelled()
        if not chapter.get("template"):
            return []
        template = (PurePosixPath(self.course["template_root"]) / chapter["template"]).as_posix()
        return self.device.match(frame, template, chapter.get("roi", self.course["chapter_roi"]),
                                 chapter.get("threshold", self.course["chapter_threshold"]))

    def template_chapter_entries(self, frame, chapter_id=None, skip_chapters=(), *, pending_only=True):
        matches = []
        for chapter in self.course["chapters"]:
            if chapter["id"] in skip_chapters or (chapter_id and chapter_id != chapter["id"]):
                continue
            if not chapter.get("template"):
                continue
            dx, dy = chapter.get("badge_offset", self.course["badge_offset"])
            for hit in self.chapter_matches(frame, chapter):
                x, y, _, _ = hit.box
                px, py = x + dx, y + dy
                if self.orange_at(frame, px, py):
                    matches.append(ChapterMatch(chapter["id"], hit, True))
                elif not pending_only:
                    patch = frame[max(0, py - 12):py + 12, max(0, px - 12):px + 12].astype(np.int16)
                    blue, green, red = patch.transpose(2, 0, 1)
                    done = np.count_nonzero((green > 140) & (green - red > 80) & (green - blue > 45)) >= 128
                    matches.append(ChapterMatch(chapter["id"], hit, False if done else None))
        return sorted(matches, key=lambda entry: (entry.match.box[1], -entry.match.score))

    def chapter_entries(self, frame, chapter_id=None, skip_chapters=(), *, pending_only=True):
        return self.locator.chapter_entries(
            frame, chapter_id=chapter_id, skip_chapters=skip_chapters, pending_only=pending_only
        )

    def chapter_number_rows(self, frame):
        from .page_preview import PageRecognizer

        if frame is self._chapter_rows_frame:
            return self._chapter_rows_cache
        selected = self.chapters_anchor(frame)
        if selected is None or selected[1] is not True:
            return ()
        selected = selected[0]
        recognizer = PageRecognizer(self.device)
        try:
            lines = recognizer.ocr(frame, roi=pixel_roi(frame, (.07, .16, .84, .84)))
        except RecognitionError:
            return ()
        if not isinstance(lines, (list, tuple)):
            return ()
        rows = [(row, recognizer.badge(frame, row, read_digits=False)) for row in recognizer.chapter_rows(
            frame, sorted(lines, key=lambda hit: (hit.box[1], hit.box[0])),
            selected, self.common_best(frame, "chapters_ready")
        ) if row.score >= .82]
        self._chapter_rows_frame = frame
        self._chapter_rows_cache = rows
        return rows

    def observe_chapter_badges(self, frame):
        from .page_preview import PageRecognizer

        if frame is self.badge_frame:
            return self.visible_badges
        rows = self.chapter_number_rows(frame)
        entries = self.chapter_entries(frame, pending_only=False)
        valid_entries = []
        for entry in entries:
            y = entry.match.center[1]
            near = [(row, badge) for row, badge in rows if row.box[1] - 15 <= y <= row.box[1] + row.box[3] + 15]
            if not near:
                valid_entries.append(entry)
            elif len(near) == 1 and near[0][0].chapter == entry.chapter_id:
                row, badge = near[0]
                pending = badge.label != "绿色徽标" if badge else entry.pending
                no_task = pending is None and PageRecognizer.blank_chapter_badge(frame, row)
                valid_entries.append(ChapterMatch(entry.chapter_id, entry.match, pending, no_task))
        self.badge_entries = valid_entries
        scope = self.chapter_scope()
        badges = {row.chapter: badge.label == "绿色徽标" for row, badge in rows
                  if badge and (scope is None or row.chapter in scope)}
        for entry in valid_entries:
            if entry.no_task and (scope is None or entry.chapter_id in scope):
                badges.setdefault(entry.chapter_id, None)
        if self.progress_history is not None:
            new_inventory = []
            for row, _ in rows:
                if row.chapter not in self._inventory_seen or (
                    row.label and self._inventory_seen[row.chapter][0] != row.label
                ):
                    ordinal = self._inventory_seen.get(row.chapter, (None, len(self._inventory_seen)))[1]
                    self._inventory_seen[row.chapter] = (row.label, ordinal)
                    new_inventory.append((row.chapter, row.label, ordinal))
            if new_inventory:
                self.progress_history.save_chapter_inventory(self.course_path, new_inventory)
            changes = {chapter: done for chapter, done in badges.items()
                       if chapter not in self.saved_badges or self.saved_badges[chapter] != done}
            if changes:
                self.progress_history.save_chapter_badges(self.device.address, self.course_path, changes)
                self.saved_badges.update(changes)
        self.visible_badges = badges
        self.badge_frame = frame
        return badges

    def sync_chapter_badges(self):
        frame = self.capture()
        if self.course_page(frame) != "chapters":
            raise CourseError("请在学习通打开所选课程的「章节」目录后再同步。")
        observed = {}
        scope = self.chapter_scope()

        def inspect(image):
            if self.course_page(image) != "chapters":
                raise ReviewRequired("同步时离开了所选课程的章节目录。")
            observed.update(self.observe_chapter_badges(image))
            return bool(scope is not None and scope <= observed.keys()) or None

        self.scan_list(frame, inspect, area=(.035, .265, .90, .70),
                       edges=lambda image: (bool(self.common_best(image, "chapters_ready")),
                                            bool(self.chapter_list_end(image))),
                       expand=lambda image: self.common_best(image, "group_collapsed"),
                       stationary_edges=True, allow_static=True, limit=48)
        total = len(scope) if scope is not None else len(observed)
        return sum(done is True for done in observed.values()), len(observed), total

    @staticmethod
    def same_list(before, after, area):
        if before.shape != after.shape:
            return False
        x, y, w, h = pixel_roi(before, area)
        old = before[y:y + h:3, x:x + w:3].astype(np.int16)
        new = after[y:y + h:3, x:x + w:3].astype(np.int16)
        return bool(np.mean(np.abs(old - new)) < 0.55)

    @staticmethod
    def list_shift(before, after, area, direction):
        if before.shape != after.shape:
            return None
        x, y, w, h = pixel_roi(before, area)
        if direction < 0:
            before, after = after, before
        columns = np.linspace(x, x + w - 1, 35, dtype=int)
        old = before[y:y + h, columns].min(axis=2).astype(np.int16)
        new = after[y:y + h, columns].min(axis=2).astype(np.int16)
        stripe = np.arange(0, 52, 2)
        # A mostly blank list tail may have texture only near the top. Search
        # the viewport for a strip, then verify the shared region at that shift.
        for start in range(h - 68, 0, -47):
            sample = old[start + stripe]
            if sample.std(axis=0).max() < 12:
                continue
            shifts = np.arange(1, min(start, h - 96) + 1)
            scores = np.abs(new[start - shifts[:, None] + stripe] - sample).mean(axis=(1, 2))
            matches = []
            for shift in shifts[scores <= 2.5]:
                error = np.abs(old[shift::5] - new[:h - shift:5]).mean()
                if error < 4:
                    matches.append((int(shift), error))
            if matches and matches[-1][0] - matches[0][0] <= 4:
                return min(matches, key=lambda match: match[1])[0]
        return None

    @staticmethod
    def lists_overlap(before, after, area, direction):
        return CourseNavigation.list_shift(before, after, area, direction) is not None

    def scan_list(self, frame, inspect, *, area, edges=None, scroll_shift=None,
                  require_coverage=False, prefer_down=False, expand=None, limit=18, scroll_settle=0.4,
                  stationary_edges=False, allow_static=False):
        def bounds(image):
            return edges(image) if edges is not None else (False, False)

        top, bottom = bounds(frame)
        first_direction = 1 if top or (prefer_down and not bottom) else -1
        inspected = None
        start_at_edge = False
        for direction in (first_direction, -first_direction):
            start_edge, end_edge = (0, 1) if direction > 0 else (1, 0)
            covered = start_at_edge or bounds(frame)[start_edge]
            stationary = 0
            missing_overlap = 0
            moved = False
            for step in (count() if limit is None else range(limit + 1)):
                self.check_cancelled()
                if frame is not inspected:
                    if (result := inspect(frame)) is not None:
                        return result
                    inspected = frame
                if expand is not None and (group := expand(frame)) is not None:
                    self.tap(group)
                    frame = self.capture()
                    covered, stationary = False, 0
                    continue
                at_top, at_bottom = bounds(frame)
                if at_top and at_bottom:
                    return None
                if (at_top, at_bottom)[start_edge]:
                    covered = True
                if (at_top, at_bottom)[end_edge]:
                    if covered:
                        return None
                    break
                if stationary >= 2:
                    # The video WebView can hide its scrollbar at either end.
                    if stationary_edges and covered and (moved or allow_static):
                        return None
                    start_at_edge = stationary_edges
                    break
                if step == limit:
                    break
                start, end = (0.86, 0.62) if direction > 0 else (0.62, 0.86)
                after = self.scroll(frame, start=start, end=end, settle=scroll_settle)
                shift = scroll_shift(frame, after) if scroll_shift is not None else None
                movement = shift * direction if shift is not None else None
                same = self.same_list(frame, after, area)
                if (stationary_edges or limit is None) and movement is None and not same:
                    movement = self.list_shift(frame, after, area, direction)
                unchanged = same if movement is None else abs(movement) <= 8 and (same or stationary_edges)
                if unchanged:
                    stationary += 1
                    frame = after
                    continue
                stationary = 0
                if limit is None:
                    missing_overlap = missing_overlap + 1 if movement is None or movement <= 0 else 0
                    if missing_overlap >= 3:
                        raise PageTimeout("连续滚动时无法核实页面位移")
                moved = True
                if covered and require_coverage:
                    visible_height = pixel_roi(after, area)[3]
                    if movement is None:
                        covered = self.lists_overlap(frame, after, area, direction)
                    else:
                        covered = 8 < movement < visible_height - 100
                frame = after
        if require_coverage:
            raise PageTimeout("无法确认列表已从顶部到底部连续覆盖，请核对当前页面")
        return None

    def find_chapter(self, frame, chapter_id, skip_chapters=(), *, pending_only=True):
        progress = None
        scope = {chapter_id} if chapter_id else self.chapter_scope()
        remaining = None if scope is None else (scope - set(skip_chapters))
        scope_checked = object()
        saw_any_entries = False
        latest = frame

        def inspect(image):
            nonlocal progress, saw_any_entries, latest
            latest = image
            if self.course_page(image) != "chapters":
                raise PageTimeout("查找章节时无法确认目标课程的章节列表")

            if progress is None and self.common_best(image, "chapters_ready"):
                progress = self.check_chapter_progress(image)
            self.observe_chapter_badges(image)
            if (
                not self.badge_entries
                and self.locator.strategy["chapter"] == Strategy.OCR
                and not self.common_best(image, "group_collapsed")
                and self.locator.has_template("chapter", chapter_id=chapter_id)
            ):
                self.locator.degrade("chapter", "目录页已确认但 OCR 未读出章节行", chapter_id=chapter_id)
                self.badge_frame = None
                self.observe_chapter_badges(image)
            if self.badge_entries:
                saw_any_entries = True
            entries = (
                entry for entry in self.badge_entries
                if (scope is None or entry.chapter_id in scope) and entry.chapter_id not in skip_chapters
            )
            for entry in entries:
                if not pending_only or entry.pending is True:
                    return entry
                if remaining is not None and (entry.pending is False or entry.no_task):
                    remaining.discard(entry.chapter_id)
            return scope_checked if pending_only and remaining is not None and not remaining else None

        def scan(start_frame):
            return self.scan_list(
                start_frame, inspect, area=(0.035, 0.265, 0.90, 0.70), require_coverage=pending_only,
                edges=lambda image: (bool(self.common_best(image, "chapters_ready")), bool(self.chapter_list_end(image))),
                expand=lambda image: self.common_best(image, "group_collapsed"),
            )

        found = scan(frame)
        if found is None and self.locator.strategy["chapter"] == Strategy.OCR and (
            not saw_any_entries or chapter_id is not None
        ):
            reason = "目录页已确认但 OCR 未读出章节行" if not saw_any_entries else f"扫描完整目录后未找到章节 {chapter_id}"
            self.locator.degrade("chapter", reason, chapter_id=chapter_id)
            self.badge_frame = None
            found = scan(latest)

        if found is scope_checked:
            target = f"章节 {chapter_id}" if chapter_id else "已启用章节"
            raise NoPendingChapter(f"已核对{target}，未发现待处理任务点")
        if found is not None:
            if found.pending_count is None and isinstance(latest, np.ndarray) and latest.size:
                pending_count = self._read_chapter_pending_count(latest, found)
                if pending_count is not None:
                    found = ChapterMatch(found.chapter_id, found.match, found.pending, found.no_task, pending_count)
            return found
        if pending_only:
            if scope is None and saw_any_entries:
                raise NoPendingChapter("已核对完整章节列表，未发现待处理任务点")
            if (chapter_id is None and progress and not progress.warning and progress.total is not None
                    and progress.completed == progress.total):
                raise NoPendingChapter("已核对完整章节列表，课程没有剩余任务点")
            self.failure_frame = self.last_frame if self.last_frame is not None else frame
            detail = f"，课程任务点进度为 {progress.status()}" if progress else ""
            target = f"章节 {chapter_id}" if chapter_id else "已启用章节"
            raise ProgressUnknown(f"未能确认{target}的任务点状态{detail}，请核对")
        raise VideoIdentityUnknown(f"未能在原课程中重新定位章节 {chapter_id}，请核对")

    def _read_chapter_pending_count(self, frame, entry) -> int | None:
        """Read the orange badge digit count for a single target chapter row."""
        from .page_preview import PageRecognizer

        if entry.pending is False or entry.no_task:
            return 0
        try:
            rows = self.chapter_number_rows(frame)
            row = next((r for r, _ in rows if r.chapter == entry.chapter_id), None)
            if row is None:
                return None
            badge = PageRecognizer(self.device).badge(frame, row, read_digits=True)
            if badge is None:
                return None
            label = str(getattr(badge, "label", "") or "")
            if label.startswith("绿色徽标"):
                return 0
            match = re.search(r"(\d+)\s*$", label)
            return int(match.group(1)) if match else None
        except (Cancelled, HardStop, AdbDisconnected):
            raise
        except (RecognitionError, CourseError, AttributeError, TypeError, ValueError):
            return None

    def chapter_video_tab(self, frame):
        if self.common_best(frame, "quiz_tab"):
            return self.common_best(frame, "videos_active") or self.common_best(frame, "video_tab")
        if self.quiz_ready(frame):
            return self.common_best(frame, "video_tab")
        return None

    def quiz_ready(self, frame):
        tab = self.common_best(frame, "quiz_active")
        if not tab:
            return False
        height, width = frame.shape[:2]
        _, y, _, tab_height = tab.box
        top = y + tab_height
        body = frame[top:round(height * 0.91):6, width // 16:width * 15 // 16:6]
        return np.mean(body.min(axis=2) < 190) > 0.004 and not self.video_load_error(frame)

    def open_quiz(self, chapter_id, *, retry=True):
        if getattr(self, "content_layout", TABS) == FLOW:
            from .flow_media import FLOW_BODY_TOP
            from .quiz import flow_quiz_top

            frame = self.capture()
            if not self.flow_page(frame) or self.active_chapter != chapter_id:
                _, frame = self.open_chapter(chapter_id, retry=retry)

            def inspect(image):
                if not self.flow_page(image):
                    raise ReviewRequired("查找测验时离开了原章节。")
                return image if flow_quiz_top(self, image) else None

            found = self.scan_list(frame, inspect, area=(.05, FLOW_BODY_TOP, .89, 1 - FLOW_BODY_TOP),
                                   scroll_shift=self.video_scroll_shift, limit=180)
            if found is None:
                raise ReviewRequired("未确认原章节的内嵌测验起点或完成标记。")
            return found
        try:
            if not retry:
                _, details = self.open_chapter(chapter_id, retry=False)
                return self.show_quiz(details)
            return self.open_chapter_tab(self.capture(), chapter_id, self.show_quiz)
        except (PageTimeout, NoPendingChapter) as error:
            self.raise_page_failure(f"章节 {chapter_id} 的测验加载失败（{error}）", error)

    def reopen_video_chapter(self, frame, chapter_id):
        chapter = self.find_chapter(frame, chapter_id, pending_only=False)
        if isinstance(getattr(self, "active_content_tab", None), str):
            tab = self.active_content_tab
            return self.activate_content_tab(self.load_chapter(chapter, retry=False), tab,
                                             strip=self.content_tab_strip)
        return self.load_chapter_videos(frame, chapter, retry=False)

    def show_quiz(self, frame):
        if not self.common_best(frame, "quiz_active"):
            tab = self.common_best(frame, "quiz_tab")
            if tab is None:
                raise PageTimeout("未识别到当前章节的测验标签")
            self.tap(tab)
        frame, _ = self.wait_for(self.quiz_ready, "等待测验试题加载超时", PAGE_TIMEOUT)
        return frame

    def video_page(self, frame):
        if self.using_content_scan():
            return self.flow_page(frame)
        return self.common_best(frame, "quiz_tab") and self.common_best(frame, "videos_active")

    def video_list_ready(self, frame):
        if self.using_content_scan():
            return self.flow_page(frame)
        return self.video_page(frame) and (
            self.video_markers(frame)
            or self.common_best(frame, "list_end")
            or self.play_buttons(frame)
        )

    def play_buttons(self, frame):
        self.check_cancelled()
        area = self.common["play_cover"]["roi"]
        if self.using_content_scan():
            top = self.video_body_top(frame) / frame.shape[0]
            area = (.035, top, .93, 1 - top)
        matches = self.device.match_templates(frame, [f"chaoxing/{name}.png" for name in PLAY_SAMPLES],
                                              area,
                                              [self.common[name]["threshold"] for name in PLAY_SAMPLES])
        if self.using_content_scan():
            from .flow_media import play_glyphs

            matches = [*matches, *play_glyphs(frame, self.video_body_top(frame))]
        buttons = []
        for match in sorted(matches, key=lambda hit: hit.score, reverse=True):
            x, y = match.center
            spacing = frame.shape[1] / 30
            if all(abs(x - bx) > spacing or abs(y - by) > spacing for bx, by in (button.center for button in buttons)):
                buttons.append(match)
        return buttons

    def video_markers(self, frame):
        markers = []
        for hit in self.common_matches(frame, "video_task_done"):
            x, y, _, _ = hit.box
            patch = frame[y + 19:y + 39, x + 14:x + 34].astype(np.int16)
            blue, green, red = patch.transpose(2, 0, 1)
            if np.count_nonzero((green > 140) & (green - red > 55) & (green - blue > 45)) >= 128:
                markers.append((hit, False))
        for hit in self.common_matches(frame, "video_task_pending"):
            x, y, _, _ = hit.box
            if self.orange_at(frame, x + 23, y + 23, radius=10):
                markers.append((hit, True))
        if self.using_content_scan():
            from .flow_media import colored_task_markers, text_in_body

            top = self.video_body_top(frame)
            markers = [(hit, pending) for hit, pending in markers if hit.center[1] >= top]
            for hit, pending in colored_task_markers(frame, text_in_body(self, frame), top):
                if all(abs(marker.center[1] - hit.center[1]) > frame.shape[1] * .028 for marker, _ in markers):
                    markers.append((hit, pending))
        return sorted(markers, key=lambda item: item[0].center[1])

    def video_rows(self, frame, markers, buttons=None):
        if buttons is None:
            buttons = self.play_buttons(frame)
        if self.using_content_scan():
            from .flow_media import flow_video_rows

            yield from flow_video_rows(self, frame, markers, buttons)
            return
        for button in sorted(buttons, key=lambda hit: (hit.center[1], -hit.score)):
            preceding = [(marker, pending) for marker, pending in markers if marker.center[1] < button.center[1]]
            if preceding:
                marker, pending = preceding[-1]
                if 90 < button.center[1] - marker.center[1] < 570:
                    yield marker, pending, button

    def video_body_top(self, frame):
        if isinstance(top := getattr(self, "active_content_top", None), int):
            return top
        if getattr(self, "content_layout", TABS) == FLOW:
            from .flow_media import FLOW_BODY_TOP

            return round(frame.shape[0] * FLOW_BODY_TOP)
        tab = self.common_best(frame, "quiz_tab")
        return tab.box[1] + tab.box[3] if tab else round(frame.shape[0] * 0.31)

    def video_scrollbar(self, frame):
        top, height = self.video_body_top(frame), frame.shape[0]
        # The WebView's transient gray thumb runs along the rightmost pixels.
        edge = frame[top:, -max(2, frame.shape[1] // 180):].astype(np.int16)
        is_thumb = ((edge.min(axis=(1, 2)) >= 130) & (edge.max(axis=(1, 2)) <= 246)
                    & (np.ptp(edge, axis=(1, 2)) <= 5))
        runs = np.flatnonzero(np.diff(np.r_[False, is_thumb, False]))
        spans = [(top + start, top + end) for start, end in zip(runs[::2], runs[1::2])
                 if end - start >= round(height * 0.025)]
        if len(spans) == 1:
            start, end = spans[0]
            return top, start, end, height
        return None

    def video_scroll_position(self, frame):
        if thumb := self.video_scrollbar(frame):
            return self.video_thumb_offset(thumb)
        return None

    @staticmethod
    def video_thumb_offset(thumb):
        top, start, end, bottom = thumb
        return (start - top) * (bottom - top) / (end - start)

    def video_scroll_shift(self, before, after):
        old, new = self.video_scrollbar(before), self.video_scrollbar(after)
        if old and new and old[0] == new[0] and old[3] == new[3] and abs((old[2] - old[1]) - (new[2] - new[1])) <= 4:
            return self.video_thumb_offset(new) - self.video_thumb_offset(old)
        return None

    def video_edges(self, frame):
        footer = bool(self.common_best(frame, "list_end"))
        if thumb := self.video_scrollbar(frame):
            top, start, end, bottom = thumb
            return start - top <= 4, footer or bottom - end <= 4
        return False, footer

    def scan_video_list(self, frame, inspect, *, require_coverage=False):
        if self.using_content_scan():
            from .flow_media import chapter_viewports

            for image, _ in chapter_viewports(self, frame, from_top=require_coverage):
                if (result := inspect(image)) is not None:
                    return result
            return None
        return self.scan_list(frame, inspect, area=(0.035, 0.31, 0.90, 0.68), edges=self.video_edges,
                              scroll_shift=self.video_scroll_shift, require_coverage=require_coverage,
                              stationary_edges=True, prefer_down=True, limit=None)

    def video_cover(self, frame, button):
        from .flow_media import video_poster_bounds

        height, width = frame.shape[:2]
        top, bottom = video_poster_bounds(frame, button)
        if top < self.video_body_top(frame) or bottom >= height:
            return None
        left, right = round(width * 0.05), round(width * 0.94)
        return frame[top:bottom:3, left:right:4].astype(np.int16)

    @staticmethod
    def same_video_cover(old, new):
        if new is None or old.shape != new.shape:
            return False
        height = len(old)
        for shift in (0, -1, 1, -2, 2):
            start, end = max(0, shift), min(height, height + shift)
            difference = np.abs(old[start:end] - new[start - shift:end - shift]).mean(axis=2)
            if difference.mean() <= 4 and all(tile.mean() <= 9 for band in np.array_split(difference, 6, axis=0)
                                              for tile in np.array_split(band, 5, axis=1)):
                return True
        return False

    def find_pending_video(self, frame):
        saw_pending = saw_done = unknown_row = False
        flow = getattr(self, "content_layout", TABS) == FLOW
        if flow:
            self.flow_scanned_content = set()

        def inspect(frame):
            nonlocal saw_pending, saw_done, unknown_row
            if not self.video_page(frame):
                raise PageTimeout("查找视频时无法确认章节视频列表")
            markers = self.video_markers(frame)
            buttons = self.play_buttons(frame)
            rows = list(self.video_rows(frame, markers, buttons))
            if flow:
                from .flow_media import content_types, unpaired_pending_video

                self.flow_scanned_content.update(content_types(self, frame, include_video=False))
                saw_pending |= (any(pending for _, pending, _ in rows)
                                or unpaired_pending_video(self, frame, markers, rows))
            else:
                saw_pending |= any(pending for _, pending in markers)
            saw_done |= any(not pending for _, pending, _ in rows)
            for marker, pending, button in rows:
                if pending and self.video_cover(frame, button) is not None:
                    return VideoTarget(marker, button, frame, self.active_chapter)
            visible_top = self.video_body_top(frame)
            at_top, _ = self.video_edges(frame)
            paired_buttons = {button for _, _, button in rows}
            unknown_row |= any(button not in paired_buttons and (at_top or button.center[1] - visible_top >= 570)
                               for button in buttons)
            return None

        try:
            found = self.scan_video_list(frame, inspect, require_coverage=True)
        except PageTimeout as error:
            self.failure_frame = self.last_frame if self.last_frame is not None else frame
            raise VideoStateUnknown(str(error)) from error
        if found is not None:
            return found
        if saw_pending or not saw_done or unknown_row:
            self.failure_frame = self.last_frame if self.last_frame is not None else frame
            raise VideoIdentityUnknown("未能核实视频列表的任务点及播放入口，请核对")
        return None

    def tracked_video(self, frame, target, *, pending):
        if (target is None or frame.shape != target.frame.shape or not self.video_page(frame)
                or (target.chapter is not None and target.chapter != self.active_chapter)):
            return None
        if (getattr(target, "require_chapter_confirmation", False) is True
                and self._confirmed_pipeline_chapter(frame) != target.chapter):
            return None
        banner = (0.025, 0.079, 0.93, 0.184)
        if self.using_content_scan():
            from .flow_media import FLOW_BANNER

            banner = FLOW_BANNER
        if not self.same_list(target.frame, frame, banner):
            return None
        old = self.video_cover(target.frame, target.button)
        anchored = getattr(target, "anchor_y", None) is not None
        if old is None or (not anchored and np.std(old) < 8):
            return None

        old_offset = self.video_scroll_position(target.frame)
        new_offset = self.video_scroll_position(frame)
        # Completion changes the marker and can collapse the duration condition.
        # With no scrollbar, require the original marker position and a unique cover.
        matches = []
        for marker, is_pending, button in self.video_rows(frame, self.video_markers(frame)):
            if not self.same_video_cover(old, self.video_cover(frame, button)):
                continue
            if old_offset is not None and new_offset is not None:
                original_y = target.marker.center[1] - self.video_body_top(target.frame) + old_offset
                refreshed_y = marker.center[1] - self.video_body_top(frame) + new_offset
                if abs(refreshed_y - original_y) > 24:
                    continue
            elif anchored or button.center[1] == target.button.center[1]:
                # An unchanged cover position with a displaced marker cannot prove which row owns it.
                if abs(marker.center[1] - target.marker.center[1]) > 9:
                    continue
            matches.append((replace(target, marker=marker, button=button, frame=frame), is_pending))
        if len(matches) == 1 and matches[0][1] == pending:
            if old_offset is None or new_offset is None:
                other_covers = (self.video_cover(target.frame, button)
                                for _, _, button in self.video_rows(target.frame, self.video_markers(target.frame))
                                if abs(button.center[1] - target.button.center[1]) > 9)
                if any(self.same_video_cover(old, cover) for cover in other_covers):
                    return None
            return matches[0][0]
        return None

    def confirmed_video_row(self, frame, target):
        return self.tracked_video(frame, target, pending=False) is not None

    def confirm_completed_video(self, target, frame=None):
        if frame is not None and self.confirmed_video_row(frame, target):
            return frame
        if target is None or not (self.foreground_activity() or "").startswith(f"{self.app_package}/"):
            raise VideoIdentityUnknown("未能确认原视频任务点，请核对")
        try:
            frame, _ = self.wait_for(lambda image: self.confirmed_video_row(image, target),
                                     "没有看到原视频任务点变为已完成", PAGE_TIMEOUT)
            return frame
        except PageTimeout:
            pass

        pending_seen = False
        chapter_frame = None
        chapter_id = target.chapter or self.active_chapter
        for attempt in range(1, VIDEO_LIST_RETRIES + 1):
            self.report(f"重新进入原章节复核视频任务点（{attempt}/{VIDEO_LIST_RETRIES}）")
            try:
                chapter_frame = self.reopen_video_chapter(self.return_to_chapters(), chapter_id)
                tracked, completed = self.find_tracked_video(chapter_frame, target)
            except (PageTimeout, VideoIdentityUnknown):
                continue
            if completed:
                return tracked.frame
            self.record_learning_task(chapter_id, "video", "pending", source="video_list_verified",
                                      confirmed_change=pending_seen)
            pending_seen = True
        if (not self.using_content_scan() and not pending_seen and chapter_frame is not None
                and self.find_pending_video(chapter_frame) is None):
            self.record_learning_task(chapter_id, "video", "completed", source="video_list_verified")
            raise NoPendingVideo(chapter_id)
        raise VideoStateUnknown("复核后仍未确认原视频任务点完成，请在学习通核对")

    def player_controls(self, frame):
        height = frame.shape[0]
        lower = frame[height // 2::12, ::12].max(axis=2)
        return (np.mean(lower < 40) > 0.90
                and any(has_fullscreen_glyph(frame, hit) for hit in self.common_matches(frame, "player_fullscreen"))
                and bool(self.common_best(frame, "player_menu")))

    def quiz_error_title_matches(self, frame):
        names = ("video_quiz_error", "video_quiz_error_720")
        if any(self.common_best(frame, name) for name in names):
            return True
        x, y, width, height = pixel_roi(frame, self.common[names[0]]["roi"])
        title = Image.fromarray(frame[y:y + height, x:x + width])
        templates = [f"chaoxing/{name}.png" for name in names]
        thresholds = [self.common[name]["threshold"] for name in names]
        for scale in (0.97, 1.03):
            resized = title.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
            if self.device.match_templates(np.asarray(resized), templates, (0, 0, 1, 1), thresholds):
                return True
        return False

    def video_load_error(self, frame):
        height, width = frame.shape[:2]
        top, bottom = round(height * 0.44), round(height * 0.60)
        panel = frame[top:bottom:6, round(width * 0.15):round(width * 0.85):6]
        margins = np.concatenate((frame[top:bottom:6, :width // 10:6],
                                  frame[top:bottom:6, width * 9 // 10::6]), axis=1)
        neutral = panel.max(axis=2) - panel.min(axis=2) < 20
        if np.mean((panel.min(axis=2) > 205) & neutral) < 0.70 or np.mean(margins.max(axis=2) < 50) < 0.80:
            return None
        if self.common_best(frame, "video_quiz_confirm"):
            if self.quiz_error_title_matches(frame):
                return "quiz"
            from .page_preview import PageRecognizer, normalize

            roi = pixel_roi(frame, (.15, .42, .70, .115))
            lines = PageRecognizer(self.device).ocr(frame, roi=roi)
            message = "".join(normalize(line.text) for line in
                              sorted(lines, key=lambda line: (line.box[1], line.box[0])) if line.score >= .80)
            if message in {"网络未连接请检查您的网络设置", "网络未连接请检查网络设置"}:
                return "network"
        retry = self.common_best(frame, "video_load_retry") or self.common_best(frame, "video_progress_retry")
        if not retry:
            return None
        if self.common_best(frame, "video_dialog_cancel"):
            return "load"
        if self.common_best(frame, "video_dialog_return"):
            return "load" if self.common_best(frame, "video_error") else "progress"
        return None

    def back(self):
        if self.device_call(self.device.foreground_package) != self.app_package:
            raise CourseError("学习通当前不在模拟器前台")
        before = self.capture()
        if self.video_load_error(before):
            self.retry_active_video(before)
            return
        was_player = self.player_controls(before)
        self.send_back()
        if was_player:
            self.wait_for(self.video_page, "已发送 Esc，但未确认返回视频列表", 7)
            self.report("Esc 已返回章节视频列表")
        else:
            after = self.capture()
            if self.same_list(before, after, (0.0, 0.03, 1.0, 0.96)):
                raise CourseError("已发送 Esc，页面看起来没有切换")
            self.report("已发送 Esc 返回键")
