import json
from contextlib import nullcontext, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest import TestCase, mock

import numpy as np

from main import main
from maacourse.control import TaskControl
from maacourse.device import AdbDisconnected, MaaDevice, Match
from maacourse.document import document_ready, pdf_title, verify_document, view_chapter_documents
from maacourse.navigation import (
    Cancelled, ChapterMatch, CourseNavigation, NoPendingChapter, PageTimeout, RecoveryFailed,
    VideoIdentityUnknown, VideoLoadFailed, VideoStateUnknown, VideoTarget,
)
from maacourse.player import Controls, Observation, Playback
from maacourse.progress import CourseProgress, ProgressHistory, ProgressUnknown
from maacourse.session import LearningSession


class ListScanTests(TestCase):
    def setUp(self):
        self.nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        self.nav.active_chapter = "2.1"
        self.top_y = 395
        self.content = np.random.default_rng(41).integers(80, 245, (2500, 1, 1), dtype=np.uint8)
        self.marker = Match((22, 428, 146, 50), 0.99)
        self.button = Match((330, 687, 60, 66), 0.99)
        self.header = Match((455, 308, 132, 87), 0.99)

    def viewports(self, offsets, *, thumb=False):
        frames = []
        track = 1280 - self.top_y
        for offset in offsets:
            frame = np.full((1280, 720, 3), 255, np.uint8)
            frame[self.top_y:, 39:682] = self.content[offset:offset + track]
            if thumb:
                thumb_height = round(track * track / (track + offsets[-1]))
                start = self.top_y + round(offset / offsets[-1] * (track - thumb_height)) if offsets[-1] else self.top_y
                frame[start:start + thumb_height, -8:] = 170
            frames.append(frame)

        def scroll(frame, *, start, end, **kwargs):
            index = next(i for i, image in enumerate(frames) if frame is image)
            index = max(0, min(index + (1 if start > end else -1), len(frames) - 1))
            return frames[index]

        self.nav.scroll = mock.Mock(side_effect=scroll)
        return frames

    def chapters(self, *, progress=(8, 86), pending=True):
        self.top_y = 330
        top, middle, bottom = frames = self.viewports((0, 300, 600))
        self.nav.course_page = mock.Mock(return_value="chapters")
        self.nav.common_best = mock.Mock(side_effect=lambda frame, name: (
            self.header if (name == "chapters_ready" and frame is top) or (name == "list_end" and frame is bottom) else None
        ))
        self.nav.check_chapter_progress = mock.Mock(return_value=CourseProgress(*progress, None))
        self.nav.chapter_number_rows = mock.Mock(return_value=[])
        self.nav.chapter_entries = mock.Mock(side_effect=lambda frame, *args, **kwargs: (
            [ChapterMatch("2.1", self.marker, pending)] if frame is top else [ChapterMatch("4.5", self.marker, False)]
        ))
        return frames

    def test_chapter_pending_above_initial_footer_is_found(self):
        _, _, bottom = self.chapters()
        self.assertEqual(self.nav.find_chapter(bottom, "2.1").chapter_id, "2.1")
        self.assertLess(self.nav.scroll.call_args_list[0].kwargs["start"], self.nav.scroll.call_args_list[0].kwargs["end"])

    def test_last_chapter_and_complete_course_require_continuous_scan(self):
        _, _, bottom = self.chapters(progress=(86, 86), pending=False)
        with self.assertRaises(NoPendingChapter):
            self.nav.find_chapter(bottom, None)
        self.assertEqual(self.nav.scroll.call_count, 2)
        self.nav.check_chapter_progress.return_value = CourseProgress(8, 86, None)
        with self.assertRaises(ProgressUnknown):
            self.nav.find_chapter(bottom, None)

    def test_find_chapter_skips_green_and_blank_rows_and_reaches_later_yellow_badge(self):
        top, middle, _ = self.chapters(progress=(0, 66), pending=False)
        self.nav.course["chapters"] = [{"id": chapter} for chapter in ("1.1", "1.2", "1.8")]
        finished = ChapterMatch("1.1", self.marker, False)
        no_task = ChapterMatch("1.2", self.marker, no_task=True)
        next_chapter = ChapterMatch("1.8", self.marker, True)
        self.nav.chapter_entries.side_effect = lambda frame, *args, **kwargs: (
            [finished, no_task] if frame is top else [next_chapter] if frame is middle else []
        )
        self.assertIs(self.nav.find_chapter(top, None), next_chapter)
        self.nav.scroll.assert_called_once()

    def test_cross_course_return_finds_entry_above_retained_scroll(self):
        top, _, bottom = self.viewports((0, 300, 600))
        entry = Match((121, 701, 183, 40), 0.99)
        self.nav.start_page = mock.Mock(side_effect=lambda frame: "course_list" if frame is bottom else None)
        self.nav.common_best = mock.Mock(return_value=self.header)
        self.nav.capture = mock.Mock(side_effect=["other-course", bottom])
        self.nav.send_back = mock.Mock()
        self.nav.course_match = mock.Mock(side_effect=lambda frame, name: entry if frame is top else None)
        frame, page = self.nav.locate_course_start()
        self.assertEqual(page, "course_list")
        self.assertIs(self.nav.find_course_entry(frame), entry)
        self.nav.send_back.assert_called_once()

    def videos(self, offsets, *, pending=False, footer=False, thumb=True, has_rows=True):
        frames = self.viewports(offsets, thumb=thumb)
        self.nav.video_page = mock.Mock(return_value=True)
        self.nav.common_best = mock.Mock(side_effect=lambda frame, name: (
            self.header if name == "quiz_tab" or (footer and name == "list_end" and frame is frames[-1]) else None
        ))
        self.nav.video_markers = mock.Mock(side_effect=lambda frame: (
            [(self.marker, pending and frame is frames[0])] if has_rows and frame is not frames[-1] else []
        ))
        self.nav.play_buttons = mock.Mock(side_effect=lambda frame: (
            [self.button] if has_rows and frame is not frames[-1] else []
        ))
        return frames

    def test_videos_above_green_or_blank_footer_are_found_from_bottom(self):
        for footer in (False, True):
            with self.subTest(footer=footer):
                top, middle, bottom = self.videos((0, 280, 560), pending=True, footer=footer)
                initial = bottom if footer else middle
                target = self.nav.find_pending_video(initial)
                self.assertIs(target.frame, top)
                self.assertEqual(target.chapter, "2.1")

    def test_blank_footer_alone_cannot_verify_chapter(self):
        _, bottom = self.videos((0, 280), footer=True, thumb=False, has_rows=False)
        history = mock.Mock()
        self.nav.foreground_activity = mock.Mock(return_value="com.chaoxing.mobile/.Chapters")
        self.nav.open_chapter = mock.Mock(return_value=("2.1", bottom))
        self.nav.open_chapter_tab = mock.Mock(return_value=bottom)
        review = mock.Mock()
        self.assertEqual(LearningSession(self.nav, history, chapter_review=review).run("2.1"), "needs_review")
        review.assert_not_called()
        self.assertNotIn("chapter_verified", [call.args[4] for call in history.add.call_args_list])

    def test_gap_between_positive_video_edges_cannot_complete(self):
        top, _ = self.videos((0, 1100), footer=True)
        with self.assertRaises(VideoStateUnknown):
            self.nav.find_pending_video(top)

    def test_verified_video_list_handoff_with_overlapping_viewports(self):
        top, _, _ = self.videos((0, 280, 560), footer=True)
        self.assertIsNone(self.nav.find_pending_video(top))
        self.assertEqual(self.nav.scroll.call_count, 2)
        self.assertEqual(self.nav.video_markers.call_count, 3)

    def test_completed_list_is_verified_from_bottom_without_scrollbar(self):
        _, _, bottom = self.videos((0, 280, 560), thumb=False)
        self.assertIsNone(self.nav.find_pending_video(bottom))
        gestures = [call.kwargs["start"] > call.kwargs["end"] for call in self.nav.scroll.call_args_list]
        self.assertEqual(gestures, [True] * 2 + [False] * 4)

    def test_completed_video_list_covers_short_final_scroll_above_blank_tail(self):
        self.content[:] = 255
        self.content[395:560] = np.random.default_rng(43).integers(80, 245, (165, 1, 1), dtype=np.uint8)
        top, nearly_bottom, bottom = self.videos((0, 331, 355), thumb=False)
        area = (0.035, 0.31, 0.90, 0.68)
        self.assertEqual(self.nav.list_shift(nearly_bottom, bottom, area, 1), 24)
        self.assertEqual(self.nav.list_shift(bottom, nearly_bottom, area, -1), 24)
        self.assertIsNone(self.nav.find_pending_video(top))

    def test_matching_row_and_upper_cover_with_changed_lower_cover_is_unverified(self):
        top, _ = self.videos((0, 300), thumb=False)
        self.nav.video_markers = mock.Mock(return_value=[(self.marker, False)])
        self.nav.play_buttons = mock.Mock(return_value=[self.button])
        target = VideoTarget(self.marker, self.button, top, "2.1")
        self.assertTrue(self.nav.confirmed_video_row(top.copy(), target))
        different = top.copy()
        y = self.button.center[1]
        different[y + 70:y + 160, 70:630] = 12
        self.assertFalse(self.nav.confirmed_video_row(different, target))
        self.nav.scroll = mock.Mock(return_value=different)
        with self.assertRaises(VideoIdentityUnknown):
            self.nav.find_tracked_video(different, target)

    def test_same_cover_at_another_document_offset_is_not_the_original_video(self):
        top, bottom = self.videos((0, 520))
        bottom[:, :-8] = top[:, :-8]
        self.nav.video_markers = mock.Mock(return_value=[(self.marker, False)])
        self.nav.play_buttons = mock.Mock(return_value=[self.button])
        target = VideoTarget(self.marker, self.button, top, "2.1")
        self.assertFalse(self.nav.confirmed_video_row(bottom, target))

    def test_reused_cover_without_a_document_offset_cannot_confirm_green(self):
        source, _ = self.videos((0, 280), thumb=False)
        first = Match((330, 575, 60, 50), 0.99)
        second = Match((330, 1025, 60, 50), 0.99)
        second_marker = Match((22, 868, 146, 50), 0.99)
        source[870:1230] = source[420:780]
        after = source.copy()
        self.nav.video_markers = mock.Mock(side_effect=lambda frame: (
            [(self.marker, True), (second_marker, False)] if frame is source else [(self.marker, False)]
        ))
        self.nav.play_buttons = mock.Mock(side_effect=lambda frame: [first, second] if frame is source else [first])
        target = VideoTarget(self.marker, first, source, "2.1")
        self.assertFalse(self.nav.confirmed_video_row(after, target))


class RecoveryEvidenceTests(TestCase):
    def setUp(self):
        self.device = mock.Mock(address="offline")
        self.device.network_state.return_value = "validated_default_network"
        self.device.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"
        self.nav = CourseNavigation(self.device, report=mock.Mock(), diagnostics=mock.Mock())
        self.nav.active_chapter = "2.1"
        self.nav.active_video = mock.Mock(frame="verified-frame")
        self.nav.capture = mock.Mock(return_value="latest")
        self.nav.video_load_error = mock.Mock(return_value="load")
        self.nav.click_video_dialog = mock.Mock()
        self.nav.wait_after_video_dialog = mock.Mock(return_value="list")
        self.nav.course_page = mock.Mock(return_value=None)
        self.nav.verify_video_recovery = mock.Mock(side_effect=VideoLoadFailed("test popup", dialog="load"))
        self.nav.tap = mock.Mock()
        self.nav.pause = mock.Mock()
        self.nav.wait_for = mock.Mock(return_value=("start", "home"))
        self.nav.load_course_chapters = mock.Mock(return_value="chapters")
        self.nav.reopen_video_chapter = mock.Mock(return_value="restarted-list")
        self.nav.find_tracked_video = mock.Mock(return_value=(self.nav.active_video, False))

    def recovery_events(self):
        return [json.loads(call.args[0]) for call in self.nav.diagnostics.call_args_list]

    def test_repeated_disappearing_popup_stays_in_one_recovery_budget(self):
        self.nav.video_load_error.side_effect = lambda frame: "load" if frame == "popup" else None
        self.nav.capture.side_effect = ["clear", "popup", "popup", "popup", "popup", "popup"]
        with self.assertRaises(RecoveryFailed) as failure:
            self.nav.retry_active_video("popup")
        events = self.recovery_events()
        self.assertEqual({event["recovery_id"] for event in events}, {failure.exception.event_id})
        self.assertEqual(events[1]["outcome"], "verification_failed")
        self.assertEqual(events[-1]["attempts"], {"player": 3, "reentry": 2, "restart": 1})
        self.assertEqual(events[-1]["outcome"], "failed")
        self.device.stop_app.assert_called_once_with(self.nav.app_package)
        self.device.start_app.assert_called_once_with(self.nav.launcher)

    def test_missing_time_reading_preserves_player_for_review(self):
        del self.nav.wait_for, self.nav.verify_video_recovery
        now = [0.0]
        self.nav.clock = lambda: now[0]
        self.nav.pause.side_effect = lambda seconds: now.__setitem__(0, now[0] + seconds)
        self.nav.probe_player_controls = mock.Mock(return_value=0)
        monitor = self.nav.make_player_monitor = mock.Mock()
        monitor.return_value.observe.side_effect = lambda *args: (
            Observation(Playback.PLAYING, Controls.VISIBLE, 10, 120, True) if now[0] < 1
            else Observation(Playback.UNKNOWN) if now[0] < 21
            else Observation(Playback.PLAYING, Controls.VISIBLE, 11, 120, True)
        )
        with self.assertRaisesRegex(VideoStateUnknown, "已保留当前页面"):
            self.nav.verify_video_recovery()
        self.assertGreaterEqual(now[0], 15)
        self.assertLess(now[0], 16)

    def test_monitor_times_out_buffering_and_fixed_progress(self):
        for observation in (Observation(Playback.BUFFERING),
                            Observation(Playback.PLAYING, Controls.VISIBLE, 20, 120)):
            with self.subTest(state=observation.state):
                now = [0.0]
                self.nav.clock = lambda: now[0]
                self.nav.pause.side_effect = lambda seconds: now.__setitem__(0, now[0] + seconds)
                self.nav.probe_player_controls = mock.Mock(return_value=0)
                self.nav.make_player_monitor = mock.Mock()
                self.nav.player_monitor = None
                self.nav.make_player_monitor.return_value.observe.return_value = observation
                self.nav.recover_video = mock.Mock(side_effect=RecoveryFailed("budget exhausted", "player_error"))
                with self.assertRaises(RecoveryFailed):
                    LearningSession(self.nav, mock.Mock()).monitor_with_recovery()
                self.nav.recover_video.assert_called_once()
                self.assertGreaterEqual(now[0], 60)
                self.assertLess(now[0], 62)

    def test_monitor_keeps_current_player_when_picture_moves_or_timing_is_unknown(self):
        for motion in (True, False):
            with self.subTest(motion=motion):
                now = [0.0]
                self.nav.clock = lambda: now[0]
                self.nav.pause.side_effect = lambda seconds: now.__setitem__(0, now[0] + seconds)
                self.nav.probe_player_controls = mock.Mock(return_value=0)
                self.nav.make_player_monitor = mock.Mock()
                self.nav.player_monitor = None
                self.nav.make_player_monitor.return_value.observe.side_effect = lambda *_: (
                    Observation(Playback.LEFT) if now[0] >= 85
                    else Observation(Playback.PLAYING, Controls.VISIBLE, 127, 285, True) if now[0] == 0
                    else Observation(Playback.PLAYING, Controls.HIDDEN, motion=True) if motion
                    else Observation(Playback.UNKNOWN, Controls.HIDDEN)
                )
                self.nav.recover_video = mock.Mock()
                session = LearningSession(self.nav, mock.Mock())
                if motion:
                    self.assertEqual(session.monitor_with_recovery()[1], Playback.LEFT)
                    self.assertGreaterEqual(now[0], 85)
                else:
                    with self.assertRaisesRegex(VideoStateUnknown, "已保留当前播放器"):
                        session.monitor_with_recovery()
                    self.assertGreaterEqual(now[0], 60)
                self.nav.recover_video.assert_not_called()

    def test_recovery_stops_after_recognition_loss_without_reopening_again(self):
        self.nav.video_load_error.return_value = None
        self.nav.leave_video_player = mock.Mock(return_value="original-list")
        self.nav.verify_video_recovery.side_effect = VideoStateUnknown("已保留当前页面")
        with self.assertRaises(VideoStateUnknown):
            self.nav.recover_video(VideoLoadFailed("已确认播放进度停滞"))
        self.assertEqual(self.recovery_events()[-1]["attempts"], {"player": 0, "reentry": 1, "restart": 0})
        self.assertEqual(self.recovery_events()[-1]["outcome"], "needs_review")
        self.nav.leave_video_player.assert_called_once()
        self.device.stop_app.assert_not_called()

    def test_original_completed_video_can_be_confirmed_after_third_level(self):
        target = self.nav.active_video
        self.nav.find_tracked_video.side_effect = [(target, False), (target, False), (target, True)]
        self.nav.retry_active_video("popup")
        self.assertEqual(self.nav.completed_video_frame, "verified-frame")
        self.assertEqual(self.nav.tap.call_count, 2)
        self.nav.find_tracked_video.assert_called_with("restarted-list", target)
        self.assertEqual(self.recovery_events()[-1]["outcome"], "recovered")
        self.device.start_app.assert_called_once()

    def test_progress_unknown_keeps_trusted_snapshot_in_normal_navigation_and_recovery(self):
        for stage in ("normal", "reentry", "restart"):
            with self.subTest(stage=stage), TemporaryDirectory() as directory:
                history = ProgressHistory(Path(directory) / "learning.sqlite3")
                address, course = self.device.address, self.nav.course["name"]
                history.update_course_progress(address, course, (9, 86))
                evidence = ProgressUnknown("任务点总进度降为 0/86")
                history.update_course_progress(address, course, (0, 86))
                if stage == "normal":
                    self.nav.open_chapter = mock.Mock(side_effect=evidence)
                else:
                    self.nav.recovery_event = None
                    self.nav.open_chapter = mock.Mock(return_value=("2.1", "details"))
                    self.nav.open_chapter_tab = mock.Mock(return_value="videos")
                    self.nav.open_pending_video = mock.Mock(side_effect=lambda *_, **__: self.nav.retry_active_video("popup"))
                    self.nav.wait_after_video_dialog.side_effect = evidence if stage == "reentry" else None
                    self.nav.load_course_chapters.side_effect = evidence if stage == "restart" else None
                session = LearningSession(self.nav, history)
                self.assertEqual(session.run(), "needs_review")
                self.assertEqual(history.read_course_progress(address, course).completed, 9)
                self.assertEqual([event[3] for event in history.recent(address)], ["progress_unknown", "starting"])
                if stage != "normal":
                    self.assertEqual(self.recovery_events()[-1]["outcome"], "needs_review")
        self.device.stop_app.assert_called_once()


class PublicOperationTests(TestCase):
    def setUp(self):
        self.control = TaskControl()
        self.device = MaaDevice.__new__(MaaDevice)
        self.device.controller = mock.Mock(connected=True)
        self.nav = CourseNavigation(self.device, control=self.control)
        self.nav.wait_for = mock.Mock(return_value=("frame", "home"))

    def test_stop_wins_before_native_restart_dispatch(self):
        real_post = self.control.post_if_ready

        def stop_before_post(revision, post):
            self.control.stop()
            return real_post(revision, post)

        self.control.post_if_ready = mock.Mock(side_effect=stop_before_post)
        with self.assertRaises(Cancelled) as stopped:
            self.nav.reopen_app()
        self.assertFalse(stopped.exception.app_closed)
        self.device.controller.post_stop_app.assert_not_called()
        self.device.controller.post_start_app.assert_not_called()

    def test_already_dispatched_close_returns_without_holding_stop_or_relaunching(self):
        dispatched, complete, stopped = Event(), Event(), Event()
        errors = []
        job = self.device.controller.post_stop_app.return_value
        job.succeeded = True

        def wait():
            dispatched.set()
            complete.wait(2)
            return job

        def recover():
            try:
                self.nav.reopen_app()
            except Cancelled as error:
                errors.append(error)

        def stop():
            self.control.stop()
            stopped.set()

        job.wait.side_effect = wait
        worker = Thread(target=recover)
        canceller = Thread(target=stop)
        worker.start()
        try:
            self.assertTrue(dispatched.wait(1))
            canceller.start()
            self.assertTrue(stopped.wait(1))
        finally:
            complete.set()
            worker.join(2)
            if canceller.ident:
                canceller.join(2)
        self.assertEqual(len(errors), 1)
        self.assertTrue(errors[0].app_closed)
        self.device.controller.post_stop_app.assert_called_once()
        self.device.controller.post_start_app.assert_not_called()

    def test_read_reconnects_once_but_failed_click_has_no_retry_or_restart(self):
        calls = self.device.controller
        bad, recovered = mock.Mock(succeeded=False), mock.Mock(succeeded=True)
        recovered.get.return_value = np.zeros((1280, 720, 3), np.uint8)
        calls.post_screencap.side_effect = [bad, recovered]
        bad.wait.return_value, recovered.wait.return_value = bad, recovered
        calls.post_connection.return_value.wait.return_value = recovered
        self.assertIs(self.nav.capture(), recovered.get.return_value)
        calls.post_connection.assert_called_once()
        calls.connected = False
        calls.post_click.return_value = bad
        with self.assertRaises(AdbDisconnected):
            self.nav.click((30, 40))
        calls.post_click.assert_called_once_with(30, 40)
        calls.post_connection.assert_called_once()
        calls.post_stop_app.assert_not_called()

    def test_cli_watch_exit_codes_for_normal_review_and_failure(self):
        device = mock.Mock()
        device.control_session.side_effect = nullcontext
        with mock.patch("sys.argv", ["main.py", "watch"]), mock.patch.object(MaaDevice, "connect", return_value=device), \
                mock.patch("maacourse.adapters.get_adapter"), mock.patch.object(LearningSession, "run") as run, \
                mock.patch("maacourse.session.ProgressHistory"), \
                redirect_stderr(StringIO()):
            for result, code in (("completed", 0), ("needs_review", 2)):
                with self.subTest(result=result):
                    run.return_value = result
                    self.assertEqual(main(), code)
            run.side_effect = RecoveryFailed("budget exhausted", "player_error")
            self.assertEqual(main(), 1)


class DocumentPrototypeTests(TestCase):
    def setUp(self):
        self.nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        self.nav.device.foreground_activity.return_value = "com.chaoxing.mobile/.PdfViewer"
        self.nav.device.read_text.return_value = "example.pdf"
        self.blank = np.full((1280, 720, 3), 255, np.uint8)
        self.loaded = self.blank.copy()
        for y in range(290, 800, 32):
            self.loaded[y:y + 4, 140:470:3] = 45

    def test_viewer_requires_title_suffix_and_visible_body(self):
        self.assertFalse(document_ready(self.nav, self.blank))
        self.nav.device.read_text.assert_not_called()
        self.assertTrue(document_ready(self.nav, self.loaded))
        self.nav.device.read_text.return_value = "handouts"
        self.assertFalse(document_ready(self.nav, self.loaded))

    def test_wrapped_pdf_title_accepts_extension_on_second_line(self):
        self.nav.device.read_text.side_effect = ["first and second lines overlap", "last.pdf"]
        self.assertTrue(pdf_title(self.nav, self.loaded))
        self.assertEqual(self.nav.device.read_text.call_count, 2)

    def test_document_wait_requires_two_frames_and_times_out_at_fifteen_seconds(self):
        now = [0.0]
        self.nav.clock = lambda: now[0]
        self.nav.pause = lambda seconds: now.__setitem__(0, now[0] + seconds)
        self.nav.capture = mock.Mock(side_effect=[self.loaded, self.blank, self.loaded, self.loaded])
        self.assertIs(verify_document(self.nav), self.loaded)
        self.assertEqual(self.nav.capture.call_count, 4)
        now[0] = 0
        self.nav.capture = mock.Mock(return_value=self.blank)
        with self.assertRaises(PageTimeout):
            verify_document(self.nav)
        self.assertEqual(now[0], 15)
        self.nav.device.click.assert_not_called()
        self.nav.device.scroll.assert_not_called()

    def test_other_app_with_pdf_title_cannot_pass(self):
        now = [0.0]
        self.nav.clock = lambda: now[0]
        self.nav.pause = lambda seconds: now.__setitem__(0, now[0] + seconds)
        self.nav.capture = mock.Mock(return_value=self.loaded)
        self.nav.device.foreground_activity.return_value = "org.other/.Viewer"
        with self.assertRaises(PageTimeout):
            verify_document(self.nav)


class DocumentViewingTests(TestCase):
    def setUp(self):
        self.nav = mock.Mock()
        self.nav.course = {"name": "练习", "chapters": [{"id": "4.5"}]}
        self.nav.progress_history = None
        self.nav.open_chapter.side_effect = lambda chapter: (chapter, self.frame)
        self.nav.open_chapter_tab.side_effect = lambda frame, chapter, show: show(frame)
        self.frame = "handout"
        self.handout = Match((46, 380, 60, 60), 0.99)
        self.courseware = Match((46, 475, 60, 60), 0.99)
        self.courseware_tab = Match((182, 260, 98, 68), 0.99)
        self.nav.common_best.side_effect = self.recognize
        self.nav.common_matches.side_effect = lambda frame, _: {
            "handout": [self.handout], "courseware": [self.courseware],
        }.get(frame, [])
        self.nav.tap.side_effect = self.tap
        self.nav.capture.side_effect = lambda: self.frame
        self.nav.wait_for.side_effect = self.wait_for
        self.nav.return_to_page.side_effect = self.return_to_page
        viewer = mock.patch("maacourse.document.pdf_viewer", side_effect=lambda nav, frame: frame.endswith("-reader"))
        viewer.start()
        self.addCleanup(viewer.stop)

    def recognize(self, frame, name):
        if frame not in {"handout", "courseware"}:
            return None
        if name == "quiz_tab" or name == f"document_{frame}_active":
            return True
        if name == "document_courseware_tab":
            return self.courseware_tab
        return None

    def tap(self, button):
        if button == self.handout:
            self.frame = "handout-reader"
        elif button == self.courseware_tab:
            self.frame = "courseware"
        elif button == self.courseware:
            self.frame = "courseware-reader"

    def wait_for(self, detect, message, seconds):
        result = detect(self.frame)
        if result:
            return self.frame, result
        raise PageTimeout(message)

    def return_to_page(self, detect, message):
        self.frame = self.frame.removesuffix("-reader")
        return self.wait_for(detect, message, 4)[0]

    def test_handout_and_courseware_are_opened_and_viewed_sequentially(self):
        view_chapter_documents(self.nav, "4.5")
        self.nav.open_chapter.assert_called_once_with("4.5")
        self.nav.open_chapter_tab.assert_called_once_with("handout", "4.5", mock.ANY)
        self.assertEqual(self.nav.tap.call_args_list, [
            mock.call(self.handout), mock.call(self.courseware_tab), mock.call(self.courseware),
        ])
        self.assertEqual(self.nav.pause.call_args_list, [mock.call(4), mock.call(4)])
        self.assertEqual(self.frame, "courseware")
        self.assertEqual(self.nav.return_to_page.call_count, 2)
        self.nav.report.assert_any_call("章节 4.5 的「讲义」PDF 已查看")
        self.nav.report.assert_any_call("章节 4.5 的「课件」PDF 已查看")

    def test_completed_documents_are_committed_separately_and_not_reopened(self):
        with TemporaryDirectory() as directory:
            history = ProgressHistory(Path(directory) / "learning.sqlite3")
            self.nav.progress_history = history
            self.nav.device.address = "test-device"
            view_chapter_documents(self.nav, "4.5")
            history = ProgressHistory(history.path)
            self.nav.progress_history = history
            self.frame = "handout"
            self.nav.tap.reset_mock()
            view_chapter_documents(self.nav, "4.5")
            self.assertEqual(history.viewed_documents("test-device", "练习", "4.5"), {"handout", "courseware"})
            self.assertEqual(history.viewed_documents("other-device", "练习", "4.5"), set())
            self.nav.tap.assert_not_called()

    def test_partial_document_run_only_checkpoints_confirmed_pdf(self):
        with TemporaryDirectory() as directory:
            history = ProgressHistory(Path(directory) / "learning.sqlite3")
            self.nav.progress_history = history
            self.nav.device.address = "test-device"
            self.nav.pause.side_effect = [None, Cancelled()]
            with self.assertRaises(Cancelled):
                view_chapter_documents(self.nav, "4.5")
            self.assertEqual(history.viewed_documents("test-device", "练习", "4.5"), {"handout"})

    def test_missing_pdf_or_interrupted_dwell_does_not_report_viewed(self):
        self.nav.common_matches.return_value = []
        self.nav.common_matches.side_effect = None
        with self.assertRaisesRegex(PageTimeout, "未找到 PDF"):
            view_chapter_documents(self.nav, "4.5", ("handout",))
        self.nav.tap.assert_not_called()
        self.nav.pause.assert_not_called()
        self.nav.common_matches.return_value = [self.handout]
        self.nav.pause.side_effect = Cancelled()
        with self.assertRaises(Cancelled):
            view_chapter_documents(self.nav, "4.5", ("handout",))
        self.nav.return_to_page.assert_not_called()
        self.assertFalse(any("已查看" in call.args[0] for call in self.nav.report.call_args_list))

    def test_returning_to_list_during_dwell_does_not_report_viewed(self):
        def leave_reader(_seconds):
            self.frame = "handout"

        self.nav.pause.side_effect = leave_reader
        with self.assertRaisesRegex(PageTimeout, "离开阅读器"):
            view_chapter_documents(self.nav, "4.5", ("handout",))
        self.nav.return_to_page.assert_not_called()
