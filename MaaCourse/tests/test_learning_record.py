import os
from contextlib import closing
from pathlib import Path
from sqlite3 import connect
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from maacourse.diagnostics import prune
from maacourse.navigation import CourseNavigation, LocalNetworkUnavailable, NoPendingVideo, PageTimeout, VideoIdentityUnknown
from maacourse.progress import ProgressHistory


class LearningRecordTests(TestCase):
    def test_legacy_data_migrates_once_with_an_original_database_backup(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "learning.sqlite3"
            with closing(connect(path)) as db, db:
                db.execute("""CREATE TABLE learning_event (
                    id INTEGER PRIMARY KEY, run_id TEXT, device TEXT, course TEXT, chapter TEXT, state TEXT, utc TEXT)""")
                db.execute("""CREATE TABLE chapter_document (
                    device TEXT, course TEXT, chapter TEXT, tab TEXT, viewed_at TEXT,
                    PRIMARY KEY (device, course, chapter, tab))""")
                db.executemany("INSERT INTO learning_event VALUES (?, 'old', 'adb-A', '课程', '2.3', ?, ?)", [
                    (1, "chapter_verified", "2026-11-27T03:03:00Z"),
                    (2, "chapter_scanned", "2026-11-27T03:04:00Z"),
                ])
                db.execute("INSERT INTO chapter_document VALUES ('adb-A', '课程', '2.3', 'handout', '2026-11-27T03:00:00Z')")
            history = ProgressHistory(path)
            records = history.records
            with closing(connect(path.with_suffix(".v0.sqlite3"))) as backup:
                self.assertEqual(backup.execute("PRAGMA user_version").fetchone(), (0,))
                self.assertEqual(backup.execute("SELECT count(*) FROM learning_event").fetchone(), (2,))
            row = records.get_chapter_records("adb-A", "课程")["2.3"]
            self.assertEqual(row.checked_at, "2026-11-27T03:03:00Z")
            self.assertEqual([(task.task_type, task.status) for task in row.tasks], [("handout", "viewed")])
            records.update_task("adb-A", "课程", "2.3", "video", "completed", source="video_list_verified")
            with closing(connect(path)) as db, db:
                db.execute("DELETE FROM learning_event")
            reopened = ProgressHistory(path)
            self.assertEqual(reopened.verified_chapters("adb-A"), [("课程", "2.3")])
            self.assertEqual(len(reopened.records.get_chapter_records("adb-A", "课程")["2.3"].tasks), 2)
            self.assertFalse(reopened.records.get_chapter_records("adb-B", "课程"))

    def test_review_preserves_trusted_completion_and_clears_after_verification(self):
        with TemporaryDirectory() as directory:
            history = ProgressHistory(Path(directory) / "learning.sqlite3")
            key = ("device", "课程", "2.3")
            store = history.records
            history.mark_document_viewed(*key, "handout")
            store.update_task(*key, "courseware", "not_applicable")
            store.update_task(*key, "video", "completed", completed_count=3, total_count=3)
            store.update_task(*key, "quiz", "completed")
            store.mark_needs_review(*key, "video", "页面超时")
            chapter = store.get_chapter_records(*key[:2])[key[2]]
            video = next(task for task in chapter.tasks if task.task_type == "video")
            self.assertEqual((video.status, video.completed_count, chapter.status), ("completed", 3, "needs_review"))
            store.update_task(*key, "video", "pending")
            self.assertEqual(store.get_chapter_records(*key[:2])[key[2]].status, "needs_review")
            store.update_task(*key, "video", "completed")
            result = store.get_course_summary(*key[:2], chapter_ids=("2.3", "2.4"))
            self.assertEqual((result.total, result.completed, result.documents, result.needs_review), (2, 1, 1, 0))

    def test_cleanup_protects_active_logs_recovery_screenshots_and_database(self):
        with TemporaryDirectory() as directory:
            runtime = Path(directory)
            failures = runtime / "failures"
            failures.mkdir()
            active = runtime / "maafw.log"
            old_log = runtime / "maafw.bak.log"
            protected = failures / "current.png"
            old_frame = failures / "old.png"
            database = runtime / "learning.sqlite3"
            for path in (active, old_log, protected, old_frame, database):
                path.write_bytes(b"fixture")
                os.utime(path, (1, 1))
            prune(runtime, 3, 20, protected={protected.name}, now=400000)
            self.assertFalse(old_log.exists())
            self.assertFalse(old_frame.exists())
            self.assertTrue(all(path.exists() for path in (active, protected, database)))


class PageRecoveryTests(TestCase):
    def setUp(self):
        self.nav = CourseNavigation(mock.Mock(), report=mock.Mock())

    def test_network_return_reidentifies_current_page_without_escalating(self):
        clock = [0]
        self.nav.clock = lambda: clock[0]
        self.nav.pause = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
        self.nav.device.network_state.side_effect = ["no_default_network", "no_default_network", "validated_default_network"]
        initial = mock.Mock(side_effect=PageTimeout("课程列表加载超时"))
        current, reenter, restart = mock.Mock(return_value="原课程"), mock.Mock(), mock.Mock()
        self.assertEqual(self.nav.recover_page(initial, current, reenter, restart), "原课程")
        self.assertEqual(clock[0], 10)
        current.assert_called_once()
        reenter.assert_not_called()
        restart.assert_not_called()

    def test_offline_timeout_does_not_spend_page_retries_or_restart(self):
        clock = [0]
        self.nav.clock = lambda: clock[0]
        self.nav.pause = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
        self.nav.device.network_state.return_value = "no_default_network"
        initial = mock.Mock(side_effect=PageTimeout("首页加载超时"))
        current, reenter, restart = mock.Mock(), mock.Mock(), mock.Mock()
        with self.assertRaises(LocalNetworkUnavailable):
            self.nav.recover_page(initial, current, reenter, restart)
        self.assertEqual(clock[0], 120)
        initial.assert_called_once()
        current.assert_not_called()
        reenter.assert_not_called()
        restart.assert_not_called()

    def test_finished_video_rechecks_original_chapter_and_can_finish_whole_list(self):
        self.nav.foreground_activity = mock.Mock(return_value=f"{self.nav.app_package}/.Chapter")
        self.nav.confirmed_video_row = mock.Mock(return_value=False)
        self.nav.wait_for = mock.Mock(side_effect=PageTimeout("尚未更新"))
        self.nav.return_to_chapters = mock.Mock(return_value="chapters")
        self.nav.reopen_video_chapter = mock.Mock(return_value="original-list")
        original = mock.Mock(chapter="2.3", frame="confirmed-green")
        self.nav.find_tracked_video = mock.Mock(return_value=(original, True))
        self.assertEqual(self.nav.confirm_completed_video(original, "unrefreshed-list"), "confirmed-green")
        self.nav.reopen_video_chapter.assert_called_once_with("chapters", "2.3")
        self.nav.find_tracked_video.side_effect = VideoIdentityUnknown("封面已变化")
        self.nav.find_pending_video = mock.Mock(return_value=None)
        with self.assertRaises(NoPendingVideo):
            self.nav.confirm_completed_video(original, "unrefreshed-list")
        self.nav.find_pending_video.assert_called_once_with("original-list")
