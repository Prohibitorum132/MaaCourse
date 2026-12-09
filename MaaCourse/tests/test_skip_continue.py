from contextlib import closing, nullcontext
from pathlib import Path
from sqlite3 import connect
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.device import CourseError, MaaDevice, Match
from maacourse.navigation import (
    CourseNavigation, HardStop, LocalNetworkUnavailable, NoPendingChapter, NoPendingVideo, PageTimeout,
)
from maacourse.page_preview import PageRecognizer
from maacourse.progress import ProgressHistory, ReviewRequired
from maacourse.session import LearningSession
from maacourse.tasks import TaskStore
from src.core.settings import Settings
from src.core.task_manager import TaskManager as GuiTaskManager


class SkipContinueTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = Path(self.temp.name)

    def wait_for(self, condition, manager):
        deadline = monotonic() + 4
        while monotonic() < deadline:
            manager.tick()
            if condition():
                return
            sleep(0.01)
        self.fail("worker did not reach expected state")

    def cleanup_manager(self, manager):
        if not manager.engine.closed:
            manager.close()
            self.wait_for(lambda: manager.engine.closed, manager)

    def test_switch_off_pauses_queue_on_chapter_review_required(self):
        settings = Settings(self.runtime)
        settings.update(on_error="pause")
        manager = GuiTaskManager(settings, mock.Mock(), self.runtime)
        self.addCleanup(self.cleanup_manager, manager)
        manager.bind(mock.Mock(address="emu-1", adb_path="adb"))
        task1 = manager.store.enqueue(adb=None, serial="emu-1")
        task2 = manager.store.enqueue(adb=None, serial="emu-1")

        device = mock.Mock(address="emu-1")
        device.control_session.side_effect = nullcontext
        device.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"

        with mock.patch.object(MaaDevice, "connect", return_value=device), \
                mock.patch.object(CourseNavigation, "open_chapter", side_effect=ReviewRequired("章节待核对")):
            self.wait_for(lambda: manager.store.get(task1)["state"] == "needs_review", manager)
            manager.tick()

        self.assertTrue(manager.held)
        self.assertEqual(manager.store.get(task2)["state"], "queued")

    def test_switch_on_skips_failed_chapter_and_finishes_remaining_without_pausing(self):
        settings = Settings(self.runtime)
        settings.update(on_error="continue")
        manager = GuiTaskManager(settings, mock.Mock(), self.runtime)
        self.addCleanup(self.cleanup_manager, manager)
        manager.bind(mock.Mock(address="emu-1", adb_path="adb"))
        task_id = manager.store.enqueue(adb=None, serial="emu-1")

        history = ProgressHistory(self.runtime / "learning.sqlite3")
        nav = mock.Mock()
        nav.course = {"name": "测试课程"}
        nav.course_path = "course.json"
        nav.app_package = "com.chaoxing.mobile"
        nav.player_activity = ".CoursePlayerWithNoteActivity"
        nav.device.address = "emu-1"
        nav.content_layout = None
        nav.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"
        nav.active_chapter = None
        nav.failure_frame = None
        nav.last_frame = None
        nav.common_best.return_value = Match((100, 100, 100, 40), 0.99)
        nav.return_to_page.return_value = "course-list"
        nav.load_course_chapters.return_value = "chapters"

        def open_chapter(preferred, skip_chapters=(), **kwargs):
            if "1" not in skip_chapters:
                nav.active_chapter = "1"
                return "1", "details-1"
            if "2" not in skip_chapters:
                nav.active_chapter = "2"
                return "2", "details-2"
            raise NoPendingChapter("全部扫描完成")

        nav.open_chapter.side_effect = open_chapter
        session = LearningSession(nav, history, run_id=task_id, allow_skip_continue=True)
        with mock.patch("maacourse.session.prepare_chapter_videos", side_effect=[ReviewRequired("第1章异常"), "video-list-2"]), \
                mock.patch.object(session, "verify_chapter_videos", return_value=True):
            result = session.run()

        self.assertEqual(result, "completed_with_skips")
        self.assertEqual(session.failed_chapters, {"1"})
        nav.load_course_chapters.assert_called_once()

        # Verify GuiTaskManager does NOT pause on completed_with_skips
        manager.store.update(task_id, "completed_with_skips", session.result_detail, skip_reason=session.skip_reason)
        manager.finished(manager.store.get(task_id), "completed_with_skips", session.result_detail)
        self.assertFalse(manager.held)
        self.assertIn("1", manager.store.get(task_id)["skip_reason"])

    def test_switch_on_skips_course_after_l3_fails_and_queue_continues(self):
        settings = Settings(self.runtime)
        settings.update(on_error="continue")
        manager = GuiTaskManager(settings, mock.Mock(), self.runtime)
        self.addCleanup(self.cleanup_manager, manager)
        manager.bind(mock.Mock(address="emu-1", adb_path="adb"))
        task1 = manager.store.enqueue(adb=None, serial="emu-1")
        task2 = manager.store.enqueue(adb=None, serial="emu-1")

        device = mock.Mock(address="emu-1")
        device.control_session.side_effect = nullcontext
        device.foreground_activity.return_value = "com.chaoxing.mobile/.Main"
        device.screenshot.return_value = np.full((1280, 720, 3), 240, dtype=np.uint8)

        calls = {"task_num": 0}

        def fake_open_chapter(nav, *args, **kwargs):
            if nav.run_id == task1:
                raise CourseError("在课程列表中未找到课程")
            raise NoPendingChapter("第二门课全部完成")

        with mock.patch.object(MaaDevice, "connect", return_value=device), \
                mock.patch.object(CourseNavigation, "open_chapter", autospec=True, side_effect=fake_open_chapter), \
                mock.patch.object(CourseNavigation, "return_to_page", side_effect=PageTimeout("no list")), \
                mock.patch.object(CourseNavigation, "locate_course_start", side_effect=CourseError("no entry")), \
                mock.patch.object(CourseNavigation, "recover_app", side_effect=CourseError("still no entry")):
            self.wait_for(lambda: manager.store.get(task2)["state"] == "completed", manager)

        row1 = manager.store.get(task1)
        self.assertEqual(row1["state"], "skipped")
        self.assertIsNotNone(row1["skip_reason"])
        self.assertEqual(manager.store.get(task2)["state"], "completed")
        self.assertFalse(manager.held)

    def test_switch_on_still_pauses_queue_on_local_network_unavailable(self):
        settings = Settings(self.runtime)
        settings.update(on_error="continue")
        manager = GuiTaskManager(settings, mock.Mock(), self.runtime)
        self.addCleanup(self.cleanup_manager, manager)
        manager.bind(mock.Mock(address="emu-1", adb_path="adb"))
        task1 = manager.store.enqueue(adb=None, serial="emu-1")
        task2 = manager.store.enqueue(adb=None, serial="emu-1")

        device = mock.Mock(address="emu-1")
        device.control_session.side_effect = nullcontext
        device.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"

        with mock.patch.object(MaaDevice, "connect", return_value=device), \
                mock.patch.object(CourseNavigation, "open_chapter", side_effect=LocalNetworkUnavailable("断网")):
            self.wait_for(lambda: manager.store.get(task1)["state"] == "failed", manager)
            manager.tick()

        self.assertTrue(manager.held)
        self.assertEqual(manager.store.failure_category(task1), "local_network")
        self.assertEqual(manager.store.get(task2)["state"], "queued")

    def test_hard_stop_never_clicks_and_always_pauses_queue(self):
        frame = np.full((1280, 720, 3), 240, dtype=np.uint8)
        device = mock.Mock(address="emu-1")
        device.screenshot.return_value = frame
        nav = CourseNavigation(device, report=mock.Mock())

        hits = [SimpleNamespace(text="请完成人脸识别验证", box=(100, 400, 300, 40), score=0.96)]
        with mock.patch.object(PageRecognizer, "ocr", return_value=hits):
            with self.assertRaises(HardStop):
                nav.wait_for(lambda f: False, "timeout", seconds=2)

        device.click.assert_not_called()
        self.assertIs(nav.failure_frame, frame)

        # Even with on_error="continue", HardStop always pauses the queue
        settings = Settings(self.runtime)
        settings.update(on_error="continue")
        manager = GuiTaskManager(settings, mock.Mock(), self.runtime)
        self.addCleanup(self.cleanup_manager, manager)
        manager.bind(mock.Mock(address="emu-1", adb_path="adb"))
        task1 = manager.store.enqueue(adb=None, serial="emu-1")
        task2 = manager.store.enqueue(adb=None, serial="emu-1")

        run_device = mock.Mock(address="emu-1")
        run_device.control_session.side_effect = nullcontext
        run_device.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"

        with mock.patch.object(MaaDevice, "connect", return_value=run_device), \
                mock.patch.object(CourseNavigation, "open_chapter", side_effect=HardStop("检测到人脸识别")):
            self.wait_for(lambda: manager.store.get(task1)["state"] == "failed", manager)
            manager.tick()

        self.assertTrue(manager.held)
        self.assertEqual(manager.store.failure_category(task1), "hard_stop")
        self.assertEqual(manager.store.get(task2)["state"], "queued")
        run_device.click.assert_not_called()

    def test_task_store_migrates_skip_reason_column(self):
        db_path = self.runtime / "legacy.sqlite3"
        with closing(connect(db_path)) as db, db:
            db.execute("""
                CREATE TABLE tasks (
                    id TEXT PRIMARY KEY, adb TEXT, serial TEXT NOT NULL, course_path TEXT NOT NULL,
                    course_name TEXT NOT NULL, chapter TEXT, mode TEXT NOT NULL,
                    scheduled REAL NOT NULL, created REAL NOT NULL,
                    state TEXT NOT NULL, detail TEXT NOT NULL,
                    started REAL, finished REAL
                )
            """)
        store = TaskStore(db_path)
        task_id = store.enqueue(adb=None, serial="emu-1")
        self.assertIsNone(store.get(task_id)["skip_reason"])
        store.update(task_id, "skipped", "已跳过", skip_reason="入口识别失败")
        row = store.get(task_id)
        self.assertEqual(row["state"], "skipped")
        self.assertEqual(row["skip_reason"], "入口识别失败")
        self.assertIsNotNone(row["finished"])
