import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep, time
from unittest import TestCase, mock

import numpy as np

from maacourse.control import LeaseBusy, TaskControl
from maacourse.course import DEFAULT_COURSE, load_course, save_course
from maacourse.device import CourseError, MaaDevice, Match
from maacourse.navigation import Cancelled, CourseNavigation, PageTimeout, RecoveryFailed, VideoLoadFailed
from maacourse.pipeline_skills import QuizSelection
from maacourse.progress import ProgressHistory, ProgressUnknown
from maacourse.tasks import TaskManager, TaskStore
from src.core.task_manager import TaskManager as GuiTaskManager
from src.core.settings import Settings


class TaskQueueTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = TaskStore(Path(self.temp.name) / "tasks.sqlite3")

    def wait_for(self, condition, manager=None):
        deadline = monotonic() + 3
        while monotonic() < deadline:
            if manager:
                manager.tick()
            if condition():
                return
            sleep(0.01)
        self.fail("worker did not reach the expected state")

    def state(self, task_id):
        return self.store.get(task_id)["state"]

    def cleanup_manager(self, manager):
        if not manager.closed:
            manager.close()
            self.wait_for(lambda: manager.closed, manager)

    def test_distinct_devices_run_in_parallel_and_same_serial_waits(self):
        a = self.store.enqueue(adb=None, serial="device-a")
        b = self.store.enqueue(adb=None, serial="device-b")
        a_next = self.store.enqueue(adb=None, serial="device-a")
        future = self.store.enqueue(adb=None, serial="device-c", scheduled=time() + 3600)
        permitted = {serial: Event() for serial in ("device-a", "device-b")}

        def runner(task, control):
            permitted[task["serial"]].wait(2)
            return "completed"

        manager = TaskManager(self.store, runner=runner)
        self.addCleanup(self.cleanup_manager, manager)
        manager.tick()
        self.assertEqual({a, b}, set(manager.active))
        self.assertEqual(self.state(a_next), "queued")
        self.assertEqual(self.state(future), "queued")
        permitted["device-a"].set()
        self.wait_for(lambda: self.state(a_next) == "completed", manager)
        self.assertEqual(self.state(b), "running")
        permitted["device-b"].set()
        self.wait_for(lambda: self.state(b) == "completed", manager)
        manager.stop(future)
        self.assertEqual(self.state(future), "stopped")

    def test_pause_and_resume_keep_runner_and_stop_leaves_queued_tasks(self):
        task_id = self.store.enqueue(adb=None, serial="device-a")
        later = self.store.enqueue(adb=None, serial="device-a", scheduled=time() + 3600)
        advance = Event()
        passed = Event()

        def runner(task, control):
            advance.wait(2)
            control.ready()
            passed.set()
            control.wait(60)
            return "completed"

        manager = TaskManager(self.store, runner=runner)
        self.addCleanup(self.cleanup_manager, manager)
        manager.tick()
        manager.pause(task_id)
        advance.set()
        self.assertEqual(self.state(task_id), "paused")
        self.assertFalse(passed.wait(0.08))
        manager.resume(task_id)
        self.assertTrue(passed.wait(2))
        self.assertEqual(self.state(task_id), "running")
        manager.pause(task_id)
        manager.close()
        self.wait_for(lambda: manager.closed, manager)
        self.assertEqual(self.state(task_id), "stopped")
        self.assertEqual(self.state(later), "queued")

    def test_persisted_queue_only_has_one_dispatcher(self):
        old = self.store.enqueue(adb=None, serial="device-a")
        self.store.update(old, "running", "old execution")
        new = self.store.enqueue(adb=None, serial="device-a", scheduled=time() + 3600)
        manager = TaskManager(self.store, runner=mock.Mock())
        self.addCleanup(self.cleanup_manager, manager)
        self.assertEqual(self.state(old), "interrupted")
        self.assertEqual(self.state(new), "queued")
        with self.assertRaises(LeaseBusy):
            TaskManager(self.store)

    def test_pipeline_confirmation_waits_for_its_own_workbench_action(self):
        task_id = self.store.enqueue(adb=None, serial="device-a")

        def runner(_task, control):
            def check_cancelled():
                if control.cancel.is_set():
                    raise Cancelled()
            nav = mock.MagicMock(check_cancelled=check_cancelled)
            confirmed = manager.wait_for_pipeline_confirmation(nav, control, task_id, "人工确认后继续")
            return "completed" if confirmed else "needs_review"

        manager = TaskManager(self.store, runner=runner)
        self.addCleanup(self.cleanup_manager, manager)
        manager.tick()
        self.wait_for(lambda: self.state(task_id) == "awaiting_pipeline", manager)
        manager.finish_quiz(task_id)
        manager.pause(task_id)
        self.assertEqual(self.state(task_id), "awaiting_pipeline")
        manager.finish_pipeline_confirmation(task_id)
        self.wait_for(lambda: self.state(task_id) == "completed", manager)

    def test_pipeline_quiz_preparation_and_completion_use_separate_workbench_actions(self):
        manager = TaskManager(self.store, runner=mock.Mock(), options=lambda: {"ai_enabled": False})
        self.addCleanup(self.cleanup_manager, manager)
        task_id = self.store.enqueue(adb=None, serial="device-a")
        control = TaskControl()
        frame = np.zeros((12, 12, 3), dtype=np.uint8)
        selection = QuizSelection("3.3", "quiz-a", frame, "专题测试")
        nav = mock.Mock(quiz_heading=None)
        nav.capture.return_value = frame
        with mock.patch("maacourse.tasks.same_quiz", return_value=True), mock.patch(
            "maacourse.tasks.quiz_status", return_value=False
        ), mock.patch("maacourse.tasks.check_quiz_completion", return_value=False), mock.patch.object(
            manager, "wait_for_quiz", return_value=True
        ) as wait:
            self.assertIn("人工作答", manager.run_pipeline_quiz(nav, control, task_id, "prepare", selection))
            wait.assert_not_called()
            self.assertIn("结果已核实", manager.run_pipeline_quiz(nav, control, task_id, "confirm", selection))
            wait.assert_called_once_with(nav, control, task_id, "3.3", frame, "请在学习通人工提交原测验", can_retry=False)
        self.assertIsNone(nav.quiz_heading)

    def test_enqueue_checks_full_course_scope_and_missing_pipeline(self):
        runtime = self.store.path.parent
        path = runtime / "course.json"
        document = {"name": "自定义课程", "entry_pipeline_full_course": True,
                    "entry_pipeline": "chaoxing_enter_course", "pipeline": "pipeline_" + "a" * 32}
        save_course(path, document, runtime=runtime)
        with self.assertRaisesRegex(CourseError, "取消指定章节"):
            self.store.enqueue(adb=None, serial="device-a", course_path=path, chapter="3.2")
        self.assertTrue(self.store.enqueue(adb=None, serial="device-a", course_path=path))

        document["entry_pipeline_full_course"] = False
        save_course(path, document, runtime=runtime)
        with self.assertRaisesRegex(CourseError, "绑定流程无法加载"):
            self.store.enqueue(adb=None, serial="device-a", course_path=path)
        self.assertTrue(self.store.enqueue(adb=None, serial="device-a", course_path=path, mode="monitor"))

    def test_batch_is_atomic_and_runs_in_order_for_selected_device(self):
        other = self.store.enqueue(adb=None, serial="other")
        with self.assertRaises(CourseError):
            self.store.enqueue_many([(None, "1.1", "watch"), (None, "invalid", "watch")], adb=None, serial="selected")
        self.assertEqual(self.store.pending("selected"), [])
        ids = self.store.enqueue_many([(None, "1.1", "watch"), (None, "2.1", "watch")], adb=None, serial="selected")
        started = []
        allow_next = Event()

        def run(task, _control):
            started.append(task["id"])
            return "completed"

        manager = TaskManager(self.store, workers=1, runner=run, eligible=lambda task: task["serial"] == "selected"
                              and (task["id"] == ids[0] or allow_next.is_set()))
        self.addCleanup(self.cleanup_manager, manager)
        self.wait_for(lambda: self.state(ids[0]) == "completed", manager)
        self.assertEqual(started, [ids[0]])
        self.assertEqual(self.state(ids[1]), "queued")
        allow_next.set()
        self.wait_for(lambda: self.state(ids[1]) == "completed", manager)
        self.assertEqual(started, ids)
        self.assertEqual(self.state(other), "queued")

    def test_close_can_preserve_a_checkpoint_for_explicit_restore(self):
        task = self.store.enqueue(adb=None, serial="selected")
        entered = Event()

        def run(_task, control):
            entered.set()
            control.wait(60)
            return "completed"

        manager = TaskManager(self.store, workers=1, runner=run)
        self.addCleanup(self.cleanup_manager, manager)
        manager.tick()
        self.assertTrue(entered.wait(2))
        manager.close(preserve_running=True)
        self.wait_for(lambda: manager.closed, manager)
        self.assertEqual(self.store.restore("selected")["id"], task)
        self.store.requeue_interrupted(task, None)
        self.assertEqual(self.state(task), "queued")
        self.assertEqual(self.store.get(task)["mode"], "resume")

    def test_quiz_handoff_waits_for_continue_and_respects_toggle(self):
        nav = mock.Mock()
        options = {"ai_enabled": False}
        passed = []

        def run(task, control):
            manager.review_quiz(nav, control, task["id"], "1.1")
            passed.append(task["id"])
            return "completed"

        manager = TaskManager(self.store, runner=run, options=lambda: options)
        self.addCleanup(self.cleanup_manager, manager)
        disabled = self.store.enqueue(adb=None, serial="selected")
        self.wait_for(lambda: self.state(disabled) == "completed", manager)
        nav.open_quiz.assert_not_called()

        options["ai_enabled"] = True
        enabled = self.store.enqueue(adb=None, serial="selected")
        with mock.patch("maacourse.tasks.answer_quiz", return_value=(False, ())), \
                mock.patch("maacourse.tasks.check_quiz_completion", side_effect=[False, True]) as verify:
            self.wait_for(lambda: self.state(enabled) == "awaiting_quiz", manager)
            nav.open_quiz.assert_called_once_with("1.1")
            self.assertEqual(passed, [disabled])
            manager.pause(enabled)
            self.assertEqual(self.state(enabled), "awaiting_quiz")
            manager.finish_quiz(enabled)
            self.wait_for(lambda: any("尚未确认" in event["detail"] for event in self.store.events(enabled)), manager)
            self.assertEqual(self.state(enabled), "awaiting_quiz")
            manager.finish_quiz(enabled)
            self.wait_for(lambda: self.state(enabled) == "completed", manager)
            self.assertEqual(verify.call_count, 2)
        self.assertEqual(passed, [disabled, enabled])

    def test_close_interrupts_waiting_quiz(self):
        nav = mock.Mock()

        def run(task, control):
            def check_cancelled():
                if control.cancel.is_set():
                    raise Cancelled()

            nav.check_cancelled.side_effect = check_cancelled
            manager.review_quiz(nav, control, task["id"], "1.1")
            return "completed"

        manager = TaskManager(self.store, runner=run, options=lambda: {"ai_enabled": True})
        self.addCleanup(self.cleanup_manager, manager)
        task_id = self.store.enqueue(adb=None, serial="selected")
        with mock.patch("maacourse.tasks.answer_quiz", return_value=(False, ())):
            self.wait_for(lambda: self.state(task_id) == "awaiting_quiz", manager)
            manager.close(preserve_running=True)
            self.wait_for(lambda: manager.closed, manager)
        self.assertEqual(self.state(task_id), "interrupted")

    def test_quiz_retry_preserves_first_failure_and_reuses_cached_suggestions(self):
        nav = mock.Mock()
        nav.open_quiz.return_value = "original"
        nav.capture.return_value = "current"
        attempts = []

        def answer(_nav, frame, _settings, *, progress, automatic):
            self.assertIsNone(automatic)
            attempts.append(frame)
            if frame == "original":
                progress.answers[1] = "cached suggestion"
                progress.issues[8] = "未定位到全部填空框"
                return False, (8,)
            self.assertEqual(progress.answers, {1: "cached suggestion"})
            return False, ()

        def run(task, control):
            manager.review_quiz(nav, control, task["id"], "2.1")
            return "completed"

        manager = TaskManager(self.store, runner=run, options=lambda: {"ai_enabled": True, "quiz_auto_submit": True})
        self.addCleanup(self.cleanup_manager, manager)
        task_id = self.store.enqueue(adb=None, serial="selected")
        with mock.patch("maacourse.tasks.answer_quiz", side_effect=answer), \
                mock.patch("maacourse.tasks.check_quiz_completion", side_effect=[False, True]) as verify:
            self.wait_for(lambda: self.state(task_id) == "quiz_retry", manager)
            manager.finish_quiz(task_id)
            self.wait_for(lambda: self.state(task_id) == "quiz_retry"
                          and "尚未确认" in self.store.get(task_id)["detail"], manager)
            self.assertIn("第 8 题（未定位到全部填空框）", self.store.get(task_id)["detail"])
            manager.finish_quiz(task_id, retry=True)
            self.wait_for(lambda: self.state(task_id) == "awaiting_quiz", manager)
            self.assertEqual(attempts, ["original", "current"])
            self.assertEqual(verify.call_count, 1)
            manager.finish_quiz(task_id)
            self.wait_for(lambda: self.state(task_id) == "completed", manager)

    def test_legacy_auto_submit_setting_still_requires_manual_submission(self):
        nav = mock.Mock()
        control = mock.Mock()
        manager = TaskManager.__new__(TaskManager)
        manager.store = self.store
        for enabled, unresolved in ((False, ()), (True, (2,)), (True, ())):
            with self.subTest(enabled=enabled, unresolved=unresolved), \
                    mock.patch("maacourse.tasks.answer_quiz", return_value=(False, unresolved)), \
                    mock.patch("maacourse.tasks.check_quiz_completion", return_value=True) as verify:
                manager.options = lambda: {"ai_enabled": True, "quiz_auto_submit": enabled}
                manager.review_quiz(nav, control, "offline", "2.1")
                verify.assert_called_once()
        nav.tap.assert_not_called()
        nav.device_call.assert_not_called()

    def test_automatic_quiz_retries_from_fresh_frame_then_waits_for_manual_submit(self):
        nav = mock.Mock()
        nav.open_quiz.return_value = "original"
        nav.capture.return_value = "current"
        manager = TaskManager.__new__(TaskManager)
        manager.store = self.store
        manager.options = lambda: {"ai_enabled": True, "quiz_auto_fill_submit": True}
        attempts = []

        def answer(_nav, frame, _settings, *, progress, automatic):
            self.assertTrue(automatic())
            attempts.append(frame)
            if frame == "original":
                progress.answers[1] = "cached answer"
                progress.issues[8] = "未确认输入焦点"
                return False, (8,)
            self.assertEqual(progress.answers, {1: "cached answer"})
            self.assertEqual(progress.issues, {})
            progress.verified_footer = object()
            return False, ()

        with mock.patch("maacourse.tasks.answer_quiz", side_effect=answer), \
                mock.patch.object(manager, "wait_for_quiz", return_value=True) as wait:
            manager.review_quiz(nav, mock.Mock(), "offline", "2.1")
        self.assertEqual(attempts, ["original", "current"])
        wait.assert_called_once()
        self.assertIn("逐题回读草稿", wait.call_args.args[5])
        self.assertFalse(wait.call_args.kwargs["can_retry"])

    def test_verified_draft_waits_for_manual_submission(self):
        nav = mock.Mock()
        nav.common_best.return_value = None
        manager = TaskManager.__new__(TaskManager)
        manager.store = self.store
        manager.options = lambda: {"ai_enabled": True, "quiz_auto_fill_submit": True}

        def prepare(_nav, _chapter, reference, _settings, progress, **_kwargs):
            progress.verified_footer = object()
            self.assertEqual(reference, "original")
            return False, ()

        with mock.patch.object(manager, "quiz_attempts", side_effect=prepare), \
                mock.patch.object(manager, "wait_for_quiz", return_value=True) as wait:
            manager.review_quiz(nav, mock.Mock(), "offline", "2.1", reference="original", quiz_key="chapter_quiz")
        self.assertIn("逐题回读草稿", wait.call_args.args[5])
        self.assertFalse(wait.call_args.kwargs["can_retry"])

    def test_automatic_quiz_enters_manual_retry_wait_after_two_attempts(self):
        nav = mock.Mock()

        def run(task, control):
            manager.review_quiz(nav, control, task["id"], "2.1")
            return "completed"

        manager = TaskManager(self.store, runner=run,
                              options=lambda: {"ai_enabled": True, "quiz_auto_fill_submit": True})
        self.addCleanup(self.cleanup_manager, manager)
        task_id = self.store.enqueue(adb=None, serial="selected")
        with mock.patch("maacourse.tasks.answer_quiz", side_effect=[PageTimeout("首次扫描超时"),
                                                                   (False, (8, 9))]) as answer, \
                mock.patch("maacourse.tasks.check_quiz_completion", return_value=True):
            self.wait_for(lambda: self.state(task_id) == "quiz_retry", manager)
            self.assertEqual(answer.call_count, 2)
            self.assertIn("首次扫描超时", self.store.get(task_id)["detail"])
            self.assertIn("未核实题号 8、9", self.store.get(task_id)["detail"])
            manager.finish_quiz(task_id)
            self.wait_for(lambda: self.state(task_id) == "completed", manager)

    def test_automatic_quiz_stops_before_retry_when_cancelled(self):
        nav = mock.Mock()
        nav.ready.side_effect = [0, Cancelled()]
        manager = TaskManager.__new__(TaskManager)
        manager.store = self.store
        manager.options = lambda: {"ai_enabled": True, "quiz_auto_fill_submit": True}
        with mock.patch("maacourse.tasks.answer_quiz", return_value=(False, (8,))) as answer, \
                self.assertRaises(Cancelled):
            manager.review_quiz(nav, mock.Mock(), "offline", "2.1")
        answer.assert_called_once()

    def test_review_requeues_same_task_for_its_device_without_duplicates(self):
        task_id = self.store.enqueue(adb=None, serial="selected", chapter="2.1")
        self.store.update(task_id, "running", "执行中")
        self.store.update(task_id, "needs_review", "待核对")
        queued = self.store.enqueue(adb=None, serial="selected", scheduled=time() + 3600)
        self.store.update(queued, "stopped", "取消等待任务")
        self.assertEqual(self.store.review("selected")["id"], task_id)
        self.assertFalse(self.store.requeue_review(task_id, "another-device", None))
        self.assertTrue(self.store.requeue_review(task_id, "selected", "adb-new.exe"))
        self.assertFalse(self.store.requeue_review(task_id, "selected", "adb-new.exe"))
        task = self.store.get(task_id)
        self.assertEqual((task["state"], task["mode"], task["chapter"], task["adb"]),
                         ("queued", "resume", "2.1", "adb-new.exe"))

    def test_recovery_failure_reaches_gui_queue_and_pauses_other_requests_until_manual_resume(self):
        runtime = Path(self.temp.name)
        settings = Settings(runtime)
        settings.values["on_error"] = "continue"
        manager = GuiTaskManager(settings, mock.Mock(), runtime)
        self.addCleanup(self.cleanup_manager, manager.engine)
        self.store = manager.store
        manager.bind(mock.Mock(address="selected", adb_path="adb"))
        task_id = self.store.enqueue(adb=None, serial="selected")
        next_task = self.store.enqueue(adb=None, serial="selected")
        device = mock.Mock(address="selected")
        device.control_session.side_effect = nullcontext
        device.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"
        evidence = np.zeros((64, 32, 3), np.uint8)

        def fail_in_chapter(nav, *_args, **_kwargs):
            nav.active_chapter = "2.1"
            nav.failure_frame = evidence
            raise RecoveryFailed("重启后服务器仍疑似不可用", "service_suspected", "incident-test")

        with mock.patch.object(MaaDevice, "connect", return_value=device) as connect_device, \
                mock.patch.object(CourseNavigation, "open_chapter", autospec=True, side_effect=fail_in_chapter) as seek:
            self.wait_for(lambda: self.state(task_id) == "failed", manager)
            manager.tick()
            seek.assert_called_once()
            connect_device.assert_called_once()
            device.screenshot.assert_not_called()

        self.assertTrue(manager.held)
        self.assertEqual(self.state(next_task), "queued")
        self.assertEqual(self.store.failure_category(task_id), "service_suspected")
        self.assertTrue(manager.engine.failure_path(f"{task_id}-incident-test").is_file())
        self.assertEqual([event["kind"] for event in self.store.events(task_id)][-3:],
                         ["snapshot", "failure_evidence", "failed"])
        history = ProgressHistory(runtime / "learning.sqlite3")
        self.assertEqual(history.last_chapter("selected", load_course()["name"], run_id=task_id), "2.1")
        manager.resume_review(manager.review())
        self.assertEqual(self.state(task_id), "queued")
        self.assertEqual(self.store.get(task_id)["mode"], "resume")
        self.assertFalse(manager.held)

    def test_mid_chapter_failure_is_not_retried_by_learning_session(self):
        runtime = Path(self.temp.name)
        settings = Settings(runtime)
        manager = GuiTaskManager(settings, mock.Mock(), runtime)
        self.addCleanup(self.cleanup_manager, manager.engine)
        self.store = manager.store
        manager.bind(mock.Mock(address="selected", adb_path="adb"))
        task_id = self.store.enqueue(adb=None, serial="selected")
        device = mock.Mock(address="selected")
        device.control_session.side_effect = nullcontext
        device.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"
        with mock.patch.object(MaaDevice, "connect", return_value=device), \
                mock.patch.object(CourseNavigation, "open_chapter", return_value=("2.1", "details")) as seek, \
                mock.patch("maacourse.session.prepare_chapter_videos", return_value="video-list"), \
                mock.patch.object(CourseNavigation, "open_pending_video", side_effect=[None, PageTimeout("页面异常")]) as open_video, \
                mock.patch("maacourse.session.LearningSession.watch_opened_video", return_value="chapter-list"):
            self.wait_for(lambda: self.state(task_id) == "failed", manager)
            manager.tick()
            seek.assert_called_once()
            self.assertEqual(open_video.call_args_list, [mock.call("video-list", "2.1", on_open=mock.ANY),
                                                        mock.call("chapter-list", "2.1", on_open=mock.ANY)])
        self.assertEqual(self.store.failure_category(task_id), "page_recognition")

    def test_progress_unknown_reaches_queue_as_review_in_both_task_modes(self):
        device = mock.Mock(address="selected")
        device.control_session.side_effect = nullcontext
        device.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"
        manager = TaskManager(self.store)
        self.addCleanup(self.cleanup_manager, manager)

        def unknown(nav, *args, **kwargs):
            nav.active_chapter = "2.1"
            nav.failure_frame = np.zeros((64, 32, 3), np.uint8)
            raise ProgressUnknown("课程进度矛盾")

        with mock.patch.object(MaaDevice, "connect", return_value=device), \
                mock.patch.object(CourseNavigation, "open_chapter", autospec=True, side_effect=unknown):
            for mode in ("watch", "open"):
                with self.subTest(mode=mode):
                    task_id = self.store.enqueue(adb=None, serial="selected", mode=mode)
                    self.wait_for(lambda: self.state(task_id) == "needs_review", manager)
                    events = [event["kind"] for event in self.store.events(task_id)]
                    self.assertEqual(events[-2:], ["snapshot", "needs_review"])
                    self.assertIsNone(self.store.failure_category(task_id))
        history = ProgressHistory(self.store.path.parent / "learning.sqlite3")
        self.assertEqual([e[3] for e in history.recent("selected")].count("progress_unknown"), 2)

    def test_persistent_recovery_runs_one_restart_and_records_one_failure(self):
        runtime = Path(self.temp.name)
        manager = GuiTaskManager(Settings(runtime), mock.Mock(), runtime)
        self.addCleanup(self.cleanup_manager, manager.engine)
        self.store = manager.store
        manager.bind(mock.Mock(address="selected", adb_path="adb"))
        task_id = self.store.enqueue(adb=None, serial="selected")
        next_task = self.store.enqueue(adb=None, serial="selected")
        device = mock.Mock(address="selected")
        device.control_session.side_effect = nullcontext
        device.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"
        device.network_state.return_value = "unknown"
        frame = np.zeros((64, 32, 3), np.uint8)

        def recover(nav, *_args, **_kwargs):
            target = mock.Mock()
            nav.active_video, nav.active_chapter = target, "2.1"
            nav.capture = mock.Mock(return_value=frame)
            nav.video_load_error = mock.Mock(return_value="load")
            nav.click_video_dialog = mock.Mock()
            nav.wait_after_video_dialog = mock.Mock(return_value=frame)
            nav.course_page = mock.Mock(return_value=None)
            nav.tap, nav.pause = mock.Mock(), mock.Mock()
            nav.find_tracked_video = mock.Mock(return_value=(target, False))
            nav.wait_for = mock.Mock(return_value=(frame, "home"))
            nav.load_course_chapters = mock.Mock(return_value=frame)
            nav.reopen_video_chapter = mock.Mock(return_value=frame)
            nav.verify_video_recovery = mock.Mock(side_effect=VideoLoadFailed("播放器仍提示加载失败"))
            nav.retry_active_video(frame)

        with mock.patch.object(MaaDevice, "connect", return_value=device), \
                mock.patch.object(CourseNavigation, "open_chapter", autospec=True, side_effect=recover):
            self.wait_for(lambda: self.state(task_id) == "failed", manager)
            manager.tick()
        self.assertEqual(self.state(next_task), "queued")
        self.assertTrue(manager.held)
        device.stop_app.assert_called_once()
        device.start_app.assert_called_once()
        events = self.store.events(task_id)
        recoveries = [json.loads(event["detail"]) for event in events if event["kind"] == "recovery"]
        self.assertEqual(len({event["recovery_id"] for event in recoveries}), 1)
        self.assertEqual(recoveries[-1]["attempts"], {"player": 3, "reentry": 2, "restart": 1})
        self.assertEqual([event["kind"] for event in events].count("failed"), 1)

    def test_cancellation_is_stopped_and_never_queued_again(self):
        task = self.store.enqueue(adb=None, serial="selected")
        entered = Event()

        def run(_task, control):
            entered.set()
            control.wait(60)
            raise Cancelled("已取消")

        runner = mock.Mock(side_effect=run)
        manager = TaskManager(self.store, runner=runner)
        self.addCleanup(self.cleanup_manager, manager)
        manager.tick()
        self.assertTrue(entered.wait(2))
        manager.stop(task)
        self.wait_for(lambda: self.state(task) == "stopped", manager)
        manager.tick()
        runner.assert_called_once()
        self.assertIsNone(self.store.failure_category(task))


class PauseAndCourseTests(TestCase):
    def test_resume_never_uses_old_coordinates_after_page_changes(self):
        control = TaskControl()
        device = mock.Mock()
        before = np.zeros((1280, 720, 3), np.uint8)
        after = np.full_like(before, 255)
        device.screenshot.side_effect = [before, after]
        navigation = CourseNavigation(device, control=control)
        navigation.capture()
        control.pause()
        control.resume()
        with self.assertRaisesRegex(CourseError, "暂停期间页面发生变化"):
            navigation.tap(Match((10, 20, 30, 40), 1))
        device.click.assert_not_called()

    def test_invalid_course_edit_preserves_original_and_disabled_rows(self):
        source = json.loads(DEFAULT_COURSE.read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "course.json"
            source["chapters"][0]["enabled"] = False
            save_course(path, source)
            saved = path.read_bytes()
            self.assertEqual(len(load_course(path)["chapters"]), 17)
            self.assertFalse(json.loads(saved)["chapters"][0]["enabled"])
            source["entry"]["roi"] = [0, 0, 5, 1]
            with self.assertRaises(CourseError):
                save_course(path, source)
            self.assertEqual(path.read_bytes(), saved)

    def test_name_only_course_loads_passes_automation_and_validates_chapter_scope(self):
        from maacourse.course import require_automation, resolve_chapter_scope

        with TemporaryDirectory() as directory:
            path = Path(directory) / "minimal.json"
            path.write_text(json.dumps({"name": "高等数学"}, ensure_ascii=False), encoding="utf-8")
            course = require_automation(load_course(path))
            self.assertEqual(course["name"], "高等数学")
            self.assertEqual(course["entry"], {})
            self.assertEqual(course["title"], {})
            self.assertEqual(course["chapters"], [])
            self.assertIsNone(resolve_chapter_scope(course))
            prepared = TaskStore.prepare_entry(None, "emu-1", path, "1.1", "watch", None, 0)
            self.assertEqual(prepared[4], "高等数学")

            # Valid chapter_scope list
            path.write_text(json.dumps({"name": "高等数学", "chapter_scope": ["1.1", "2.3"]}, ensure_ascii=False),
                            encoding="utf-8")
            scoped = load_course(path)
            self.assertEqual(resolve_chapter_scope(scoped), {"1.1", "2.3"})

            # Invalid chapter_scope cases: empty, duplicate, invalid format, >500 items
            for bad_scope in ([], ["1.1", "1.1"], ["bad-id"], [f"1.{i}" for i in range(501)], 123):
                path.write_text(json.dumps({"name": "高等数学", "chapter_scope": bad_scope}, ensure_ascii=False),
                                encoding="utf-8")
                with self.assertRaises(CourseError):
                    load_course(path)
