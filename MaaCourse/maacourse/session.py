import json
from sqlite3 import Error as DatabaseError
from uuid import uuid4

from .device import AdbDisconnected, CourseError
from .document import view_documents_from_details
from .layouts import CONTENT_TYPES, DEFAULT_CONTENT_TYPES, FLOW, TABS, enabled_content
from .locator import CourseLocator, Strategy
from .navigation import (
    AppUnexpectedExit, Cancelled, HardStop, LocalNetworkUnavailable, NoPendingChapter, NoPendingVideo,
    PageRecoveryFailed, PageTimeout, VideoIdentityUnknown, VideoStateUnknown,
)
from .player import Playback, format_time
from .progress import ProgressHistory, ReviewRequired
from .video_playback import monitor_playback, monitor_with_recovery, verify_opened_video


class CourseSkipped(CourseError):
    category = "course_skipped"

    def __init__(self, reason, *, failure_frame=None):
        super().__init__(reason)
        self.reason = reason
        self.failure_frame = failure_frame


NON_SKIPPABLE_ERRORS = (
    Cancelled,
    HardStop,
    LocalNetworkUnavailable,
    AppUnexpectedExit,
    AdbDisconnected,
    CourseSkipped,
)
NON_SKIPPABLE_CATEGORIES = frozenset({
    "service_suspected",
    "local_network",
    "device_operation",
    "adb_disconnected",
    "hard_stop",
})
COURSE_REENTRY_LIMIT = 2


def _is_non_skippable(error) -> bool:
    return isinstance(error, NON_SKIPPABLE_ERRORS) or getattr(error, "category", None) in NON_SKIPPABLE_CATEGORIES


def prepare_chapter_videos(nav, chapter, details, *, retry=True):
    if nav.progress_history is not None and "attachment" in enabled_content(nav.course):
        details = nav.open_chapter_tab(
            details, chapter, lambda frame: view_documents_from_details(nav, frame, chapter, allow_empty=True),
            retry=retry,
        )
    try:
        return nav.open_chapter_tab(details, chapter, nav.show_video_list, retry=retry)
    except (PageTimeout, LocalNetworkUnavailable) as error:
        nav.record_learning_review(chapter, "video", str(error))
        raise


class LearningSession:
    def __init__(self, navigation, history=None, *, run_id=None, chapter_review=None, playback_logs=True,
                 allow_skip_continue=False, pipeline_quiz=None, pipeline_confirm=None, pipeline_report=None):
        self.nav = navigation
        self.history = history if history is not None else ProgressHistory()
        self.nav.progress_history = self.history
        self.address = navigation.device.address
        self.course = navigation.course["name"]
        self.run_id = run_id or uuid4().hex
        self.nav.run_id = self.run_id
        self.chapter_review = chapter_review
        self.pipeline_quiz = pipeline_quiz
        self.pipeline_confirm = pipeline_confirm
        self.pipeline_report = pipeline_report
        self.playback_logs = playback_logs
        self.allow_skip_continue = bool(allow_skip_continue)
        self.chapter = None
        self.failed_chapters = set()
        self.skip_reason = None
        self.recovered_timing = None
        self.skipped_content = 0
        self.result_detail = ""
        self.resume_content_scan = False
        self.nav.on_recovered_playback = self.record_recovered_playback

    def record(self, state, message, observation=None, *, publish=True):
        self.history.add(self.run_id, self.address, self.course, self.chapter, state, message, observation)
        if publish:
            self.nav.report(message)

    def record_recovered_playback(self, observation):
        position, duration = observation.position, observation.duration
        self.recovered_timing = (position, duration, self.nav.clock())
        self.record(Playback.PLAYING, f"已恢复播放 {format_time(position)} / {format_time(duration)}", observation)

    def run(self, chapter_id=None, *, resume=False, monitor_only=False):
        previous_chapter = self.history.last_chapter(self.address, self.course, run_id=self.run_id if resume else None)
        self.record("starting", "正在识别学习通当前页面")
        try:
            return self.watch_course(chapter_id, previous_chapter, resume=resume, monitor_only=monitor_only)
        except HardStop as error:
            self.chapter = self.nav.active_chapter or self.chapter
            self.record_terminal("hard_stop", str(error), error)
            raise
        except CourseSkipped as error:
            self.chapter = self.nav.active_chapter or self.chapter
            self.skip_reason = error.reason
            if error.failure_frame is not None:
                self.nav.failure_frame = error.failure_frame
            self.record("course_skipped", str(error))
            return "skipped"
        except ReviewRequired as error:
            self.chapter = self.nav.active_chapter or self.chapter
            self.record(error.history_state, str(error))
            return "needs_review"
        except (Cancelled, KeyboardInterrupt) as error:
            message = str(error) if getattr(error, "app_closed", False) else "已停止课程监测"
            self.record_terminal("cancelled", message, error)
            raise
        except (CourseError, OSError) as error:
            self.chapter = self.nav.active_chapter or self.chapter
            self.record_terminal("failed", str(error), error)
            raise

    def record_terminal(self, state, message, error):
        try:
            self.record(state, message)
        except (DatabaseError, OSError) as history_error:
            error.add_note(f"无法写入学习记录（{history_error}）")

    def course_level_recover(self, reason, *, skip_restart=False):
        """L3 course-level recovery: re-enter from course list (<=2), optional restart app (1), then template fallback (1)."""
        nav = self.nav
        last_error = reason

        def reenter_from_list():
            if self._has_entry_pipeline():
                self._run_entry_pipeline()
                return self.nav.capture()
            try:
                frame = nav.return_to_page(
                    lambda image: nav.common_best(image, "course_list"),
                    "未能返回「我学的课」",
                    back_limit=3,
                )
                return nav.load_course_chapters(frame, "course_list", retry=False)
            except PageTimeout:
                return nav.load_course_chapters(*nav.locate_course_start(), retry=False)

        def restart_and_enter():
            restored = nav.recover_app()
            if self._has_entry_pipeline():
                self._run_entry_pipeline()
                return self.nav.capture()
            return nav.load_course_chapters(*restored, retry=False)

        for attempt in range(1, COURSE_REENTRY_LIMIT + 1):
            nav.ready()
            self.record("course_recovering", f"课程级恢复：返回课程列表重进（{attempt}/{COURSE_REENTRY_LIMIT}）")
            try:
                return reenter_from_list()
            except NON_SKIPPABLE_ERRORS:
                raise
            except (CourseError, OSError) as error:
                if _is_non_skippable(error):
                    raise
                last_error = str(error)

        if not skip_restart:
            nav.ready()
            self.record("course_recovering", "课程级恢复：重启学习通并重新进入课程（1/1）")
            try:
                return restart_and_enter()
            except NON_SKIPPABLE_ERRORS:
                raise
            except (CourseError, OSError) as error:
                if _is_non_skippable(error):
                    raise
                last_error = str(error)

        locator = getattr(nav, "locator", None)
        if isinstance(locator, CourseLocator):
            degraded = False
            for stage in ("entry", "title"):
                if locator.strategy[stage] == Strategy.OCR and locator.has_template(stage):
                    locator.degrade(stage, f"课程级恢复降级兜底：{last_error}")
                    degraded = True
            if degraded:
                nav.ready()
                self.record("course_recovering", "课程级恢复：已降级为备用模板，最后尝试重新进入课程")
                try:
                    return reenter_from_list()
                except NON_SKIPPABLE_ERRORS:
                    raise
                except (CourseError, OSError) as error:
                    if _is_non_skippable(error):
                        raise
                    last_error = str(error)

        failure_frame = getattr(nav, "failure_frame", None)
        if failure_frame is None:
            failure_frame = getattr(nav, "last_frame", None)
        raise CourseSkipped(f"课程级恢复失败，已跳过当前课程（{last_error}）", failure_frame=failure_frame)

    def _has_entry_pipeline(self) -> bool:
        course = getattr(self.nav, "course", None)
        return isinstance(course, dict) and isinstance(course.get("entry_pipeline"), str) and bool(course["entry_pipeline"])

    def _run_entry_pipeline(self) -> dict:
        entry_pid = self.nav.course["entry_pipeline"]
        result = self._run_pipeline(entry_pid)
        if result["status"] != "completed":
            raise ReviewRequired(f"自定义课程流程未正常完成：{result['detail']}")
        return result

    def _run_pipeline(self, pipeline_id):
        from .device import RUNTIME
        from .pipeline_runner import PipelineRunner
        from .pipeline_schema import load_pipeline_file

        runtime = getattr(getattr(self.nav, "layout_runtime", None), "runtime", None) or RUNTIME

        def load(pid):
            return load_pipeline_file(runtime, pid, check_images=False)

        try:
            doc = load(pipeline_id)
        except ValueError as error:
            raise ReviewRequired(f"无法加载课程绑定的流程：{error}") from error
        self.record("pipeline_started", f"正在执行自定义流程「{doc['name']}」")
        titles = {node["id"]: node.get("title") or node["type"] for node in doc["nodes"]}

        def report_node(node_id, status, detail, _box):
            if self.pipeline_report is not None:
                state = {"running": "运行中", "success": "成功", "error": "失败"}[status]
                self.pipeline_report(f"{doc['name']} · {titles.get(node_id, node_id)} · {state} · {detail}")

        return PipelineRunner(
            self.nav, doc, pipeline_loader=load, watch_video=self.watch_opened_video,
            review_quiz=self.chapter_review, pipeline_quiz=self.pipeline_quiz, confirm_workbench=self.pipeline_confirm,
            on_node_state=report_node if self.pipeline_report is not None else None,
        ).run()

    def _run_chapter_pipeline(self, pipeline_id):
        result = self._run_pipeline(pipeline_id)
        self.flow_skipped = sum(skill.startswith("skip_manual:") for skill in result["skills"])
        self.skipped_content += self.flow_skipped
        self.history.records.save_chapter_run(self.run_id, self.nav.course_path, self.chapter, json.dumps({
            "pipeline": pipeline_id, "steps": result["steps"], "skills": result["skills"],
            "pipeline_status": result["status"], "device": self.address,
            "unresolved": int(result["status"] != "completed"), "skipped": self.flow_skipped,
        }))
        if result["status"] != "completed":
            raise ReviewRequired(f"自定义章节流程未正常完成：{result['detail']}")

    def watch_course(self, chapter_id, previous_chapter, *, resume=False, monitor_only=False):
        self.resume_content_scan = resume
        self.nav.ready()
        if not monitor_only and self.nav.course.get("entry_pipeline_full_course"):
            if not self._has_entry_pipeline():
                raise ReviewRequired("请先为整门课程绑定一个自定义流程")
            if chapter_id:
                raise ReviewRequired("整门课使用自定义流程，请用全课程任务执行")
            result = self._run_entry_pipeline()
            if not result["course_verified"]:
                raise ReviewRequired("自定义流程已结束，请核对课程任务点完成状态")
            self.result_detail = "已按自定义流程核实课程完成"
            self.record("course_verified", self.result_detail)
            return "completed"
        activity = self.nav.foreground_activity()
        if activity and activity.endswith(self.nav.player_activity) and resume and (chapter_id or previous_chapter):
            self.nav.send_back()
            activity = self.nav.foreground_activity()
        if activity and activity.endswith(self.nav.player_activity):
            self.chapter = chapter_id or (previous_chapter if resume else None)
            hint = f"（上次记录章节 {previous_chapter}）" if previous_chapter else ""
            self.record("resumed", f"已重新识别当前播放器{hint}，正在监测已有播放")
            self.monitor_with_recovery()
            self.record("unverified", "当前视频从已有播放器恢复，任务点请在学习通中确认")
            return "needs_review"
        if monitor_only:
            raise ReviewRequired("学习通当前没有打开播放器")
        if self._has_entry_pipeline():
            self._run_entry_pipeline()
        chapter_pipeline = self.nav.course.get("pipeline")
        skipped = set()
        preferred = chapter_id or (previous_chapter if resume else None)
        course_entry_recoveries = 0
        while True:
            self.chapter = None
            try:
                try:
                    self.chapter, details = self.nav.open_chapter(
                        preferred, skip_chapters=frozenset(skipped | self.failed_chapters)
                    )
                except NoPendingChapter as empty:
                    if preferred and not chapter_id:
                        preferred = None
                        continue
                    self.record("list_scanned", str(empty))
                    if self.failed_chapters:
                        failed_list = "、".join(sorted(self.failed_chapters))
                        self.skip_reason = f"已跳过失败章节：{failed_list}"
                        self.result_detail = f"已完成其余章节，跳过 {len(self.failed_chapters)} 个失败章节（{failed_list}）"
                        return "completed_with_skips"
                    return "completed"
                layout = getattr(self.nav, "content_layout", None)
                selective = ("enabled_content" in self.nav.course
                             and not set(DEFAULT_CONTENT_TYPES).issubset(enabled_content(self.nav.course)))
                tabbed_scan = False
                if chapter_pipeline:
                    self._run_chapter_pipeline(chapter_pipeline)
                    directory = self.nav.return_to_chapters()
                    if not selective and not self.flow_skipped:
                        entry = self.nav.find_chapter(directory, self.chapter, pending_only=False)
                        if entry.pending is not False:
                            raise ReviewRequired("章节流程已结束，章节目录尚未核实该章所有任务点完成")
                elif layout == FLOW:
                    if not self.watch_flow_chapter(details):
                        return "needs_review"
                    directory = self.nav.return_to_chapters()
                    entry = self.nav.find_chapter(directory, self.chapter, pending_only=False)
                    if entry.pending is not False and not self.flow_skipped:
                        raise ReviewRequired("章节目录尚未核实该章所有任务点完成，请核对剩余内容。")
                elif layout == TABS and self.watch_tabbed_chapter(details):
                    tabbed_scan = True
                    directory = self.nav.return_to_chapters()
                    if not selective and not self.flow_skipped:
                        entry = self.nav.find_chapter(directory, self.chapter, pending_only=False)
                        if entry.pending is not False:
                            raise ReviewRequired("章节目录尚未核实该章所有任务点完成，请核对剩余内容。")
                else:
                    allowed = enabled_content(self.nav.course)
                    if "video" in allowed:
                        try:
                            frame = prepare_chapter_videos(self.nav, self.chapter, details)
                        except PageTimeout as error:
                            self.nav.raise_page_failure(f"课程页面加载失败（{error}）", error)
                        if not self.verify_chapter_videos(frame):
                            return "needs_review"
                    elif "attachment" in allowed:
                        self.nav.open_chapter_tab(details, self.chapter, lambda frame: view_documents_from_details(
                            self.nav, frame, self.chapter, allow_empty=True))
                    if self.chapter_review is not None and "quiz" in allowed:
                        self.chapter_review(self.chapter)
                    self.nav.return_to_chapters()
                if getattr(self, "flow_skipped", 0) or selective:
                    self.result_detail = f"已处理所选类型，跳过 {self.skipped_content} 项" if self.skipped_content else "已结束所选类型的处理"
                    self.record("chapter_selected_content", f"章节 {self.chapter} {self.result_detail}")
                else:
                    if chapter_pipeline or layout == FLOW or tabbed_scan:
                        self.history.records.confirm_chapter_run(self.run_id, self.nav.course_path, self.chapter)
                    self.record("chapter_verified", f"章节 {self.chapter} 已返回章节列表核对")
                if chapter_id:
                    return "completed"
                skipped.add(self.chapter)
                preferred = None
            except NON_SKIPPABLE_ERRORS:
                raise
            except (ReviewRequired, PageRecoveryFailed, VideoIdentityUnknown, VideoStateUnknown, CourseError) as error:
                if not self.allow_skip_continue or _is_non_skippable(error):
                    raise
                failed_chapter = self.chapter or getattr(self.nav, "active_chapter", None)
                if failed_chapter:
                    self.chapter = failed_chapter
                    self.failed_chapters.add(failed_chapter)
                    self.record("chapter_skipped", f"章节 {failed_chapter} 失败（{error}），正在执行课程级恢复")
                    self.course_level_recover(str(error), skip_restart=isinstance(error, PageRecoveryFailed))
                    if chapter_id:
                        raise CourseSkipped(
                            f"指定章节 {chapter_id} 失败并已跳过（{error}）",
                            failure_frame=getattr(self.nav, "failure_frame", None),
                        ) from error
                    preferred = None
                    continue
                if course_entry_recoveries >= 1:
                    raise CourseSkipped(
                        f"无法定位或进入课程（{error}）",
                        failure_frame=getattr(self.nav, "failure_frame", None),
                    ) from error
                course_entry_recoveries += 1
                self.course_level_recover(str(error), skip_restart=isinstance(error, PageRecoveryFailed))
                preferred = chapter_id

    def verify_chapter_videos(self, frame):
        try:
            return self.watch_chapter_videos(frame)
        except (VideoIdentityUnknown, VideoStateUnknown) as error:
            self.history.records.mark_needs_review(self.address, self.course, self.chapter, "video", str(error),
                                                   run_id=self.run_id)
            raise

    def watch_tabbed_chapter(self, details):
        nav = self.nav
        if not hasattr(details, "shape"):
            return False
        tabs = nav.chapter_content_tabs(details)
        if not any(nav.active_tab_match(details, tab) for tab in tabs):
            return False

        strip = nav.cover_chapter_tabs(details, tabs)
        details = strip.frame
        # A quiz may wait for the user to confirm submission. Visit other tabs first.
        quiz_tabs = {"quiz", "label:章节测验", "label:章节测试", "label:课程测验", "label:随堂测验"}
        ordered_tabs = sorted(strip.names, key=lambda tab: tab in quiz_tabs)
        summaries = dict.fromkeys(ordered_tabs)
        self.flow_skipped = 0
        nav.chapter_tab_coverage = strip.coverage
        nav.content_tab_strip = strip if strip.moved else None
        expected_pending = getattr(nav, "expected_pending", None)
        cumulative_pending = 0
        try:
            for index, tab in enumerate(ordered_tabs):
                if isinstance(expected_pending, int) and expected_pending > 0 and cumulative_pending >= expected_pending:
                    summaries[tab] = {
                        "found": 0, "processed": 0, "skipped": 0, "needs_review": 0, "relocations": 0,
                        "scan_frames": 0, "unassigned_videos": 0, "unknown": 0,
                        "covered": True, "unresolved": 0, "pending_count": 0,
                        "end_evidence": "skipped_after_reconcile", "states": {},
                    }
                    continue
                # Each tab has its own scroll origin and content identities.
                def activate(frame, name=tab):
                    return nav.activate_content_tab(frame, name, strip=strip if strip.moved else None)

                try:
                    details = nav.open_chapter_tab(details, self.chapter, activate)
                    self.watch_flow_chapter(details, container=tab, activate=activate, summaries=summaries,
                                            prior_pending=cumulative_pending)
                except (ReviewRequired, PageTimeout) as error:
                    if _is_non_skippable(error) or not self.allow_skip_continue:
                        raise
                    existing = summaries.get(tab)
                    if existing is None:
                        summaries[tab] = {
                            "found": 0, "processed": 0, "skipped": 0, "needs_review": 1, "relocations": 0,
                            "scan_frames": 0, "unassigned_videos": 0, "unknown": 0,
                            "covered": False, "unresolved": 1, "pending_count": 0, "states": {},
                        }
                    else:
                        existing["unresolved"] = max(1, existing.get("unresolved", 0))
                    nav.report(f"标签「{tab}」部分内容待核对（{error}）")
                    if index + 1 < len(ordered_tabs):
                        activity = nav.foreground_activity() or ""
                        if not activity.startswith(f"{nav.app_package}/"):
                            raise
                        if not activity.endswith(".ChapterDetailActivity"):
                            directory = nav.return_to_chapters()
                            entry = nav.find_chapter(directory, self.chapter, pending_only=False)
                            details = nav.load_chapter(entry, retry=False)
                            continue
                tab_summary = summaries.get(tab) or {}
                cumulative_pending += int(tab_summary.get("pending_count", 0))
                details = nav.capture()
        finally:
            nav.active_content_tab = nav.active_content_top = nav.flow_reference = None
            nav.chapter_tab_coverage = nav.content_tab_strip = None
        unresolved = sum(summary["unresolved"] for summary in summaries.values() if summary is not None)
        if unresolved:
            raise ReviewRequired(f"本章共有 {unresolved} 个内容块待人工核对")
        video_states = [status for summary in summaries.values() if summary is not None
                        for kind, status in summary["states"].values() if kind == "video"]
        if video_states and all(status == "done" for status in video_states):
            nav.record_learning_task(self.chapter, "video", "completed", source="video_list_verified")
        return True

    def watch_flow_chapter(self, details, *, container=None, activate=None, summaries=None, prior_pending=0):
        return self.watch_chapter_inventory(details, container=container, activate=activate, summaries=summaries,
                                            prior_pending=prior_pending)

    def watch_chapter_inventory(self, details, *, container=None, activate=None, summaries=None, prior_pending=0):
        from .chapter_scan import ChapterScan

        if container is None:
            self.flow_skipped = 0
            summaries = {"body": None}
        scan = ChapterScan(self, details, container, activate, prior_pending=prior_pending)
        try:
            scan.run()
        finally:
            summary = scan.summary()
            summaries[container or "body"] = summary
            self.flow_skipped += summary["skipped"]
            self.skipped_content += summary["skipped"]
            recorded = [item for item in summaries.values() if item is not None]
            metrics = {name: sum(item[name] for item in recorded) for name in scan.metrics}
            tab_coverage = getattr(self.nav, "chapter_tab_coverage", None)
            container_details = {"tab_strip": tab_coverage} if isinstance(tab_coverage, dict) else {}
            self.history.records.save_chapter_run(self.run_id, self.nav.course_path, self.chapter, json.dumps({
                **metrics, **container_details, "device": self.address, "types": sorted(self.nav.allowed_content),
                "covered": len(recorded) == len(summaries) and all(item["covered"] for item in recorded),
                "unresolved": metrics["needs_review"],
                "results": {identity: state[1] for item in recorded for identity, state in item["states"].items()},
            }))
        if container is None and summary["unresolved"]:
            raise ReviewRequired(f"本章共有 {summary['unresolved']} 个内容块待人工核对")
        return True

    def watch_chapter_videos(self, frame):
        def opened():
            self.record("opened", f"开始监测章节 {self.chapter} 的视频")

        while True:
            try:
                self.nav.open_pending_video(frame, self.chapter, on_open=opened)
                frame = self.watch_opened_video()
            except NoPendingVideo as empty:
                self.record("chapter_scanned", str(empty))
                return True
            if frame is None:
                return False

    def monitor(self):
        anchor, self.recovered_timing = self.recovered_timing, None
        return monitor_playback(self.nav, self.record, anchor, playback_logs=self.playback_logs)

    def monitor_with_recovery(self):
        return monitor_with_recovery(self.nav, self.record, self.monitor)

    def watch_opened_video(self):
        active_chapter = getattr(self.nav, "active_chapter", None)
        if isinstance(active_chapter, str):
            self.chapter = active_chapter
        frame = verify_opened_video(self.nav, self.monitor_with_recovery)
        chapter = self.chapter or self.nav.active_chapter
        message = f"章节 {chapter} 的原视频任务点已显示完成" if chapter else "原视频任务点已显示完成"
        self.record("verified", message)
        return frame
