import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from maacourse.ai import AISettings, analyze_image
from maacourse.device import AdbDisconnected, CourseError, Match, android_network_state
from maacourse.navigation import (
    Cancelled, ChapterMatch, CourseNavigation, NoPendingChapter, NoPendingVideo, PageTimeout, VideoLoadFailed,
    VideoStateUnknown, VideoTarget,
)
from maacourse.player import Controls, Observation, Playback, PlayerMonitor, fullscreen_glyph, parse_time
from maacourse.progress import ProgressHistory, ProgressUnknown
from maacourse.session import LearningSession


ACTIVITY = "com.chaoxing.mobile/.player.course.CoursePlayerWithNoteActivity"


class PlayerTests(TestCase):
    def setUp(self):
        self.nav = mock.Mock()
        self.nav.player_activity = ".CoursePlayerWithNoteActivity"
        self.nav.video_load_error.return_value = None
        self.nav.player_controls.return_value = True
        self.monitor = PlayerMonitor(self.nav)
        self.monitor.spinner = mock.Mock(return_value=False)
        self.monitor.play_icon = mock.Mock(return_value=True)
        self.monitor.pause_icon = mock.Mock(return_value=False)
        self.frame = np.zeros((1280, 720, 3), np.uint8)

    def test_timing_formats_and_confirmation(self):
        self.assertEqual(parse_time("08:04"), 484)
        self.assertEqual(parse_time("1:08:04"), 4084)
        self.assertIsNone(parse_time("1:68:04"))
        self.monitor.timer = mock.Mock(side_effect=[482, 484, 484, 484, 484, 484])
        self.assertEqual(self.monitor.observe(self.frame, ACTIVITY).state, Playback.PAUSED)
        self.assertNotEqual(self.monitor.observe(self.frame, ACTIVITY).state, Playback.ENDED)
        self.assertEqual(self.monitor.observe(self.frame, ACTIVITY).state, Playback.ENDED)

    def test_paused_end_hint_survives_an_intermittent_timer_read(self):
        self.monitor.timer = mock.Mock(side_effect=[296, 299, 298, 299, None, None, 150, 299])
        for _ in range(2):
            self.monitor.observe(self.frame, ACTIVITY)
        observation = self.monitor.observe(self.frame, ACTIVITY)
        self.assertEqual(observation.state, Playback.PAUSED)
        self.assertTrue(observation.end_hint)
        self.assertFalse(observation.has_timing)
        self.assertFalse(self.monitor.observe(self.frame, ACTIVITY).end_hint)

    def test_hidden_spinner_and_unconfirmed_activity(self):
        self.nav.player_controls.return_value = False
        observation = self.monitor.observe(self.frame, ACTIVITY)
        self.assertEqual((observation.state, observation.controls), (Playback.UNKNOWN, Controls.HIDDEN))
        self.assertEqual(self.monitor.observe(self.frame, None).state, Playback.UNKNOWN)
        self.monitor.spinner.return_value = True
        self.assertEqual(self.monitor.observe(self.frame, ACTIVITY).state, Playback.INITIALIZING)
        self.monitor.has_played = True
        self.assertEqual(self.monitor.observe(self.frame, ACTIVITY).state, Playback.BUFFERING)

    def test_dialog_requires_two_consecutive_frames_in_player(self):
        self.nav.video_load_error.side_effect = ["load", None, "progress", "progress"]
        self.nav.player_controls.return_value = False
        self.assertEqual(self.monitor.observe(self.frame, ACTIVITY).state, Playback.INTERRUPTED)
        self.assertEqual(self.monitor.observe(self.frame, ACTIVITY).state, Playback.UNKNOWN)
        self.assertEqual(self.monitor.observe(self.frame, "com.chaoxing.mobile/.Home").state, Playback.LEFT)
        self.assertEqual(self.monitor.observe(self.frame, ACTIVITY).state, Playback.INTERRUPTED)
        self.assertEqual(self.monitor.observe(self.frame, ACTIVITY).state, Playback.ERROR)

    def test_quiz_popup_remains_actionable_from_learning_app_dialog_activity(self):
        self.nav.app_package = "com.chaoxing.mobile"
        self.nav.video_load_error.return_value = "quiz"
        activity = "com.chaoxing.mobile/.DialogActivity"
        self.assertEqual(self.monitor.observe(self.frame, activity).state, Playback.INTERRUPTED)
        self.assertEqual(self.monitor.observe(self.frame, activity).state, Playback.ERROR)
        self.assertEqual(self.monitor.observe(self.frame, "com.other/.Main").state, Playback.LEFT)

    def test_pause_icon_does_not_count_as_progress(self):
        self.monitor.play_icon.return_value = False
        self.monitor.pause_icon.return_value = True
        self.monitor.timer = mock.Mock(side_effect=[87, 299, 87, 89])
        self.assertFalse(self.monitor.observe(self.frame, ACTIVITY).advanced)
        self.assertFalse(self.monitor.observe(self.frame, ACTIVITY).advanced)
        self.assertTrue(self.monitor.observe(self.frame, ACTIVITY).advanced)

    def test_ocr_accepts_scrubber_artifact_but_keeps_time_validation(self):
        self.nav.device.read_text.side_effect = ["*04:59", "05:69"]
        self.assertEqual(self.monitor.timer(self.frame, duration=True), 299)
        self.assertIsNone(self.monitor.timer(self.frame, duration=False))

    def test_fullscreen_template_requires_arrows_with_background_contrast(self):
        nav = CourseNavigation(mock.Mock())
        hit = Match((640, 354, 38, 38), 0.999)
        nav.common_matches = mock.Mock(return_value=[hit])
        patch = self.frame[354:392, 640:678]
        patch[:] = 255
        self.assertFalse(nav.player_controls(self.frame))
        patch[:] = 130
        patch[fullscreen_glyph()] = 255
        self.assertTrue(nav.player_controls(self.frame))

    def test_motion_supports_playback_after_previously_reading_time(self):
        for visible in (True, False):
            with self.subTest(visible=visible):
                self.nav.player_controls.return_value = visible
                monitor = PlayerMonitor(self.nav, started=True)
                monitor.spinner = mock.Mock(return_value=False)
                monitor.play_icon = mock.Mock(return_value=False)
                monitor.pause_icon = mock.Mock(return_value=False)
                monitor.timer = mock.Mock(return_value=None)
                monitor.duration, monitor.last_position = 285, 127
                for intensity in (80, 120, 90):
                    frame = self.frame.copy()
                    frame[100:142, 300:353] = intensity
                    observation = monitor.observe(frame, ACTIVITY)
                self.assertEqual(observation.state, Playback.PLAYING)
                self.assertTrue(observation.motion)
                self.assertFalse(observation.advanced)
                self.assertFalse(monitor.observe(frame, ACTIVITY).motion)


class CompletionTests(TestCase):
    def test_requires_same_row_and_visible_completion_marker(self):
        nav = CourseNavigation(mock.Mock())
        nav.video_page = mock.Mock(return_value=True)
        nav.common_best = mock.Mock(return_value=None)
        frame = np.zeros((1280, 720, 3), np.uint8)
        frame[700:820, 96:580] = 160
        marker = Match((22, 439, 146, 50), 0.99)
        button = Match((330, 805, 62, 70), 0.99)
        target = VideoTarget(marker, button, frame)
        nav.video_markers = mock.Mock()
        nav.video_rows = mock.Mock(return_value=[(marker, True, button)])
        self.assertFalse(nav.confirmed_video_row(frame.copy(), target))
        moved = Match((22, 415, 215, 50), 0.99)
        nav.video_rows.return_value = [(moved, False, button)]
        self.assertFalse(nav.confirmed_video_row(frame.copy(), target))
        done = Match((22, 440, 215, 50), 0.99)
        nav.video_rows.return_value = [(done, False, button)]
        self.assertTrue(nav.confirmed_video_row(frame.copy(), target))
        another_chapter = frame.copy()
        another_chapter[130:190, 30:320] = 255
        self.assertFalse(nav.confirmed_video_row(another_chapter, target))

    def test_session_continues_only_after_app_confirmation(self):
        for verified in (False, True):
            with self.subTest(verified=verified), TemporaryDirectory() as directory:
                history = ProgressHistory(Path(directory) / "learning.sqlite3")
                nav = mock.Mock()
                nav.course = {"name": "练习课程"}
                nav.app_package = "com.chaoxing.mobile"
                nav.player_activity = ".CoursePlayerWithNoteActivity"
                nav.device.address = "emulator-a"
                nav.foreground_activity.side_effect = ["com.chaoxing.mobile/.main.Main", ACTIVITY]
                nav.reopens = 0
                nav.completed_video_frame = None
                nav.active_chapter = "1.1"
                nav.video_load_error.return_value = None
                nav.open_chapter.return_value = "1.1", "details"
                nav.open_pending_video.side_effect = [None, NoPendingVideo("1.1")]
                if verified:
                    nav.confirm_completed_video.return_value = "verified-list"
                else:
                    nav.confirm_completed_video.side_effect = VideoStateUnknown("没有看到原任务点变绿")
                session = LearningSession(nav, history)
                session.monitor = mock.Mock(return_value=("player-frame", Playback.ENDED))
                session.run("1.1")
                states = [event[3] for event in history.recent("emulator-a")]
                self.assertEqual(nav.open_pending_video.call_count, 1 + int(verified))
                self.assertEqual("verified" in states, verified)
                self.assertEqual("unverified" in states, not verified)
                self.assertEqual(history.last_chapter("emulator-a", "练习课程"), "1.1")
                self.assertIsNone(history.last_chapter("emulator-b", "练习课程"))

    def test_completion_recognizes_shifted_video_with_same_textured_cover(self):
        nav = CourseNavigation(mock.Mock())
        nav.video_page = mock.Mock(return_value=True)
        nav.common_best = mock.Mock(return_value=None)
        before = np.full((1280, 720, 3), 255, dtype=np.uint8)
        after = before.copy()
        before[510:880, 32:688] = 120
        before[790:830, 120:350] = 30
        after[610:980, 32:688] = before[510:880, 32:688]
        marker = Match((22, 440, 146, 50), 0.99)
        button = Match((330, 665, 62, 70), 0.99)
        target = VideoTarget(marker, button, before)
        green = Match((22, 555, 215, 50), 0.99)
        moved_button = Match((330, 765, 62, 70), 0.99)
        nav.video_markers = mock.Mock()
        nav.video_rows = mock.Mock(return_value=[(green, False, moved_button)])

        self.assertTrue(nav.confirmed_video_row(after, target))
        after[890:930, 120:350] = 120
        self.assertFalse(nav.confirmed_video_row(after, target))

    def test_chapter_review_runs_after_bottom_before_returning_to_chapter_list(self):
        nav = mock.Mock()
        nav.course = {"name": "练习课程"}
        nav.app_package = "com.chaoxing.mobile"
        nav.player_activity = ".CoursePlayerWithNoteActivity"
        nav.foreground_activity.return_value = f"{nav.app_package}/.Chapters"
        steps = mock.Mock()
        steps.open.side_effect = [("1.1", "details"), NoPendingChapter("all scanned")]
        steps.scan.side_effect = NoPendingVideo("1.1")
        nav.open_chapter = steps.open
        nav.open_pending_video = steps.scan
        nav.open_chapter_tab.return_value = "videos"
        nav.return_to_chapters = steps.back

        session = LearningSession(nav, history=mock.Mock(), chapter_review=steps.review)

        self.assertEqual(session.run(), "completed")
        self.assertEqual(steps.mock_calls, [
            mock.call.open(None, skip_chapters=frozenset()), mock.call.scan("videos", "1.1", on_open=mock.ANY),
            mock.call.review("1.1"), mock.call.back(), mock.call.open(None, skip_chapters=frozenset({"1.1"})),
        ])

    def test_restore_checks_original_chapter_then_continues_course_if_already_done(self):
        nav = mock.Mock()
        nav.course = {"name": "练习课程"}
        nav.app_package = "com.chaoxing.mobile"
        nav.player_activity = ".CoursePlayerWithNoteActivity"
        nav.device.address = "emulator-a"
        nav.foreground_activity.return_value = f"{nav.app_package}/.Chapters"
        nav.open_chapter.side_effect = [NoPendingChapter("original chapter is complete"), NoPendingChapter("done")]
        with TemporaryDirectory() as directory:
            history = ProgressHistory(Path(directory) / "learning.sqlite3")
            history.add("original", "emulator-a", "练习课程", "2.1", "unverified", "待核对")
            history.add("another", "emulator-a", "练习课程", "4.1", "opened", "其他章节")
            session = LearningSession(nav, history, run_id="original")
            self.assertEqual(session.run(resume=True), "completed")

        self.assertEqual(nav.open_chapter.call_args_list, [mock.call("2.1", skip_chapters=frozenset()),
                                                         mock.call(None, skip_chapters=frozenset())])

    def test_stalled_blank_list_does_not_trigger_chapter_review(self):
        nav = CourseNavigation(mock.Mock())
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        nav.video_page = mock.Mock(return_value=True)
        nav.video_markers = mock.Mock(return_value=[])
        nav.play_buttons = mock.Mock(return_value=[])
        nav.common_best = mock.Mock(return_value=None)
        nav.video_list_ready = mock.Mock(return_value=False)
        nav.scroll = mock.Mock(return_value=frame)

        with self.assertRaises(VideoStateUnknown):
            nav.find_pending_video(frame)


    def test_conflicting_progress_ends_session_for_review_without_recording_completion(self):
        nav = mock.Mock(active_chapter="2.1")
        nav.course = {"name": "练习课程"}
        nav.player_activity = ".Player"
        nav.app_package = "com.chaoxing.mobile"
        nav.foreground_activity.return_value = "com.chaoxing.mobile/.Chapters"
        nav.open_chapter.side_effect = ProgressUnknown("0/86 与绿勾矛盾")
        session = LearningSession(nav, history=mock.Mock())
        self.assertEqual(session.run(), "needs_review")
        states = [call.args[4] for call in session.history.add.call_args_list]
        self.assertEqual(states, ["starting", "progress_unknown"])
        self.assertEqual(session.chapter, "2.1")


class VideoRecoveryTests(TestCase):
    def persistent_player(self):
        device = mock.Mock()
        device.network_state.return_value = "validated_default_network"
        nav = CourseNavigation(device, report=mock.Mock(), diagnostics=mock.Mock())
        nav.active_video = mock.Mock()
        nav.active_chapter = "2.1"
        nav.capture = mock.Mock(return_value="dialog")
        nav.video_load_error = mock.Mock(return_value="load")
        nav.click_video_dialog = mock.Mock()
        nav.wait_after_video_dialog = mock.Mock(return_value="video-list")
        nav.course_page = mock.Mock(return_value=None)
        nav.verify_video_recovery = mock.Mock(side_effect=VideoLoadFailed("播放器仍然报错"))
        nav.tap = mock.Mock()
        nav.find_tracked_video = mock.Mock(return_value=(nav.active_video, False))
        nav.pause = mock.Mock()
        nav.launch_app = mock.Mock(return_value=("start-frame", "home"))
        nav.load_course_chapters = mock.Mock(return_value="chapters")
        nav.reopen_video_chapter = mock.Mock(return_value="list-after-restart")
        return nav

    def test_persistent_error_uses_one_event_and_reports_failed_after_restart(self):
        nav = self.persistent_player()

        with self.assertRaisesRegex(VideoLoadFailed, "重启学习通后仍无法验证原视频") as caught:
            nav.retry_active_video("dialog")

        self.assertEqual(caught.exception.category, "player_error")
        nav.device.stop_app.assert_called_once_with(nav.app_package)
        nav.launch_app.assert_called_once_with()
        nav.load_course_chapters.assert_called_once_with("start-frame", "home", retry=False)
        nav.reopen_video_chapter.assert_called_once_with("chapters", "2.1")
        self.assertEqual(nav.verify_video_recovery.call_count, 6)
        self.assertEqual(nav.click_video_dialog.call_args_list, [mock.call("dialog", "load")] * 3
                         + [mock.call("dialog", "load", leave=True)] * 2)
        self.assertEqual(nav.find_tracked_video.call_args_list, [mock.call("video-list", nav.active_video)] * 2
                         + [mock.call("list-after-restart", nav.active_video)])
        events = [json.loads(call.args[0]) for call in nav.diagnostics.call_args_list]
        self.assertEqual({event["recovery_id"] for event in events}, {caught.exception.event_id})
        self.assertEqual(events[-1]["outcome"], "failed")
        self.assertEqual(events[-1]["attempts"], {"player": 3, "reentry": 2, "restart": 1})
        self.assertIsNone(nav.retry_resume_until)

    def test_reentry_accepts_identified_completed_video_without_local_end_event(self):
        nav = self.persistent_player()
        target = nav.active_video
        nav.find_tracked_video.return_value = (target, True)
        nav.retry_active_video("dialog")
        self.assertIs(nav.completed_video_frame, target.frame)
        nav.tap.assert_not_called()
        nav.device.stop_app.assert_not_called()

    def test_stuck_dialog_never_opens_unconfirmed_video_list(self):
        nav = self.persistent_player()
        nav.wait_after_video_dialog.side_effect = VideoLoadFailed("仍停留在播放器弹窗")
        with self.assertRaisesRegex(VideoLoadFailed, "重启学习通后"):
            nav.retry_active_video("dialog")
        nav.find_tracked_video.assert_called_once_with("list-after-restart", nav.active_video)
        nav.device.esc.assert_not_called()
        nav.device.stop_app.assert_called_once()

    def test_genuine_recovery_ends_event_before_reentry(self):
        nav = self.persistent_player()
        nav.verify_video_recovery.side_effect = [VideoLoadFailed("仍报错"), None]
        nav.retry_active_video("dialog")
        nav.device.stop_app.assert_not_called()
        nav.find_tracked_video.assert_not_called()
        event = json.loads(nav.diagnostics.call_args.args[0])
        self.assertEqual(event["outcome"], "recovered")
        self.assertEqual(event["attempts"], {"player": 2, "reentry": 0, "restart": 0})

    def test_repeated_error_after_progress_reuses_the_current_video_budget(self):
        nav = self.persistent_player()
        nav.verify_video_recovery.side_effect = [VideoLoadFailed("仍报错"), None] + [VideoLoadFailed("仍报错")] * 4
        nav.retry_active_video("dialog")
        with self.assertRaises(VideoLoadFailed):
            nav.retry_active_video("dialog")

        events = [json.loads(call.args[0]) for call in nav.diagnostics.call_args_list]
        self.assertEqual(len({event["recovery_id"] for event in events}), 1)
        self.assertEqual(events[-1]["attempts"], {"player": 3, "reentry": 2, "restart": 1})

    def test_diagnostic_write_failure_does_not_interrupt_recovery(self):
        nav = self.persistent_player()
        nav.diagnostics.side_effect = OSError("无法写入诊断记录")
        nav.verify_video_recovery.side_effect = None
        nav.retry_active_video("dialog")
        nav.verify_video_recovery.assert_called_once()
        nav.device.stop_app.assert_not_called()

    def test_service_suspicion_requires_multiple_app_failures_and_validated_network(self):
        nav = self.persistent_player()
        nav.verify_video_recovery.side_effect = VideoLoadFailed("另一种已确认的弹窗", dialog="quiz")
        with self.assertRaises(VideoLoadFailed) as caught:
            nav.retry_active_video("dialog")
        self.assertEqual(caught.exception.category, "service_suspected")
        self.assertEqual(nav.verify_video_recovery.call_count, 6)
        nav.device.stop_app.assert_called_once()

    def test_network_probe_runs_after_restart(self):
        for network, expected in (("no_default_network", "local_network"), (None, "adb_disconnected")):
            with self.subTest(category=expected):
                nav = self.persistent_player()
                nav.device.network_state.return_value = network
                if network is None:
                    nav.device.network_state.side_effect = AdbDisconnected("断开")
                with self.assertRaises(VideoLoadFailed) as caught:
                    nav.retry_active_video("dialog")
                self.assertEqual(caught.exception.category, expected)
                nav.device.stop_app.assert_called_once()
                nav.device.network_state.assert_called_once()
                operations = [call[0] for call in nav.device.mock_calls]
                self.assertLess(operations.index("stop_app"), operations.index("network_state"))

    def test_stop_while_recovering_propagates_cancelled_without_restart(self):
        nav = self.persistent_player()
        nav.verify_video_recovery.side_effect = lambda **_: (nav.cancel.set(), nav.check_cancelled())
        with self.assertRaises(Cancelled):
            nav.retry_active_video("dialog")
        nav.device.stop_app.assert_not_called()
        self.assertIsNone(nav.retry_resume_until)
        self.assertEqual(json.loads(nav.diagnostics.call_args.args[0])["outcome"], "cancelled")

    def test_verification_requires_time_to_advance_and_rejects_popup_before_progress(self):
        nav = self.persistent_player()
        del nav.verify_video_recovery
        timer = [0.0]
        nav.clock = lambda: timer[0]
        nav.pause.side_effect = lambda seconds: timer.__setitem__(0, timer[0] + seconds)
        nav.probe_player_controls = mock.Mock(return_value=0)
        monitor = mock.Mock(pending_dialog="load")
        nav.make_player_monitor = mock.Mock(return_value=monitor)
        monitor.observe.side_effect = [
            Observation(Playback.PLAYING, Controls.VISIBLE, 5, 120),
            Observation(Playback.ERROR),
        ]
        with self.assertRaisesRegex(VideoLoadFailed, "再次出现"):
            nav.verify_video_recovery()
        for observation in (Observation(Playback.PAUSED, Controls.VISIBLE, 5, 120),
                            Observation(Playback.PLAYING, Controls.HIDDEN, motion=True)):
            with self.subTest(observation=observation):
                timer[0] = 0
                monitor.observe.side_effect = None
                monitor.observe.return_value = observation
                with self.assertRaisesRegex(VideoStateUnknown, "已保留当前页面"):
                    nav.verify_video_recovery()

    def test_recovery_verifies_advancing_clock_across_short_hidden_control_gaps(self):
        nav = self.persistent_player()
        del nav.verify_video_recovery
        now = [0.0]
        nav.clock = lambda: now[0]
        nav.pause.side_effect = lambda seconds: now.__setitem__(0, now[0] + seconds)
        nav.probe_player_controls = mock.Mock(return_value=0)
        monitor = nav.make_player_monitor = mock.Mock()
        nav.on_recovered_playback = mock.Mock()

        def observe(*_):
            if 1 <= now[0] < 4:
                return Observation(Playback.UNKNOWN, Controls.HIDDEN)
            return Observation(Playback.PLAYING, Controls.VISIBLE, 294 + int(now[0]), 370, True)

        monitor.return_value.observe.side_effect = observe
        nav.verify_video_recovery()
        self.assertGreaterEqual(now[0], 4)
        self.assertLess(now[0], 5)
        nav.on_recovered_playback.assert_called_once_with(Observation(Playback.PLAYING, Controls.VISIBLE, 298, 370, True))

    def test_initial_recovery_progress_reaches_history_before_hidden_control_monitoring(self):
        nav = self.persistent_player()
        nav.device.address = "emulator-a"
        del nav.verify_video_recovery
        nav.find_pending_video = mock.Mock(return_value=nav.active_video)
        nav.play_target = mock.Mock(return_value="dialog")
        nav.clock = mock.Mock(return_value=10)
        nav.probe_player_controls = mock.Mock(return_value=10)
        nav.make_player_monitor = mock.Mock()
        nav.make_player_monitor.return_value.observe.side_effect = [
            Observation(Playback.PLAYING, Controls.VISIBLE, 315, 340),
            Observation(Playback.PLAYING, Controls.VISIBLE, 316, 340),
            Observation(Playback.UNKNOWN, Controls.HIDDEN),
            Observation(Playback.LEFT),
        ]
        with TemporaryDirectory() as directory:
            history = ProgressHistory(Path(directory) / "learning.sqlite3")
            session = LearningSession(nav, history)
            session.chapter = "2.1"
            nav.open_pending_video("list", "2.1", on_open=lambda: session.record("opened", "视频已打开"))
            self.assertEqual(history.latest(session.run_id)[:4], ("2.1", "playing", 316, 340))
            self.assertEqual(session.monitor()[1], Playback.LEFT)
            nav.make_player_monitor.assert_called_once()
            self.assertIn("playing_estimated", [item[3] for item in history.recent()])

    def test_disappearing_dialog_does_not_use_old_coordinates(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock(), diagnostics=mock.Mock())
        nav.device.network_state.return_value = "unknown"
        nav.capture = mock.Mock(return_value="normal-playback")
        nav.video_load_error = mock.Mock(side_effect=["progress", None])
        nav.verify_video_recovery = mock.Mock()
        nav.retry_active_video("old-dialog")
        nav.device.click.assert_not_called()
        nav.verify_video_recovery.assert_called_once_with()
        events = [json.loads(call.args[0]) for call in nav.diagnostics.call_args_list]
        self.assertEqual([event["outcome"] for event in events], ["detected", "recovered"])
        self.assertEqual({event["recovery_id"] for event in events}, {events[0]["recovery_id"]})

    def test_progress_retry_uses_playhead_and_icon_only_while_frozen(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        nav.capture = mock.Mock(return_value="frozen")
        timer = [0.0]
        nav.clock = lambda: timer[0]
        def advance(seconds):
            timer[0] += seconds
        nav.pause = advance
        playhead, center = (184, 361), Match((327, 169, 66, 64), 0.99)
        nav.common_best = mock.Mock(return_value=center)
        monitor = mock.Mock(pending_dialog=None)
        nav.make_player_monitor = mock.Mock(return_value=monitor)
        monitor.scrubber.return_value = playhead
        monitor.play_icon.return_value = True
        monitor.pause_icon.return_value = False
        monitor.observe.side_effect = lambda *_: Observation(Playback.PAUSED, Controls.VISIBLE, 82, 425, timer[0] >= 4)

        nav.resume_after_progress_retry("frozen")

        self.assertEqual(nav.device.click.call_args_list, [mock.call(playhead), mock.call(center.center)])
        nav.device.esc.assert_not_called()

    def test_quiz_error_confirms_and_keeps_original_completed_video(self):
        nav = self.persistent_player()
        nav.active_video = "original-target"
        nav.capture = mock.Mock(return_value="dialog")
        nav.video_load_error = mock.Mock(return_value="quiz")
        confirm = Match((312, 704, 90, 50), .99)
        nav.common_best = mock.Mock(return_value=confirm)
        nav.wait_after_video_dialog = mock.Mock(return_value="video-list")
        nav.confirmed_video_row = mock.Mock(return_value=True)
        del nav.click_video_dialog

        nav.retry_active_video("dialog")

        nav.device.click.assert_called_once_with(confirm.center)
        nav.device.esc.assert_not_called()
        nav.tap.assert_not_called()
        self.assertEqual(nav.completed_video_frame, "video-list")

    def test_blank_quiz_body_excludes_active_tab_pixels(self):
        nav = CourseNavigation(mock.Mock())
        nav.common_best = mock.Mock(return_value=Match((420, 309, 132, 86), 0.99))
        nav.video_load_error = mock.Mock(return_value=None)
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        frame[318:384, 430:542] = (255, 153, 0)
        self.assertFalse(nav.quiz_ready(frame))
        frame[548:562, 76:340] = 32
        self.assertTrue(nav.quiz_ready(frame))

    def test_monitor_estimates_hidden_progress_and_does_not_recover_without_dialog(self):
        nav = mock.Mock()
        nav.course = {"name": "课程"}
        nav.resume_paused_after_retry.return_value = False
        nav.clock.side_effect = [0, 1, 9, 14, 40, 55, 56]
        nav.current_player_monitor.return_value.observe.side_effect = [
            Observation(Playback.PLAYING, Controls.VISIBLE, 87, 299),
            Observation(Playback.UNKNOWN, Controls.HIDDEN),
            Observation(Playback.PLAYING, Controls.VISIBLE, 96, 299, True),
            Observation(Playback.BUFFERING, Controls.HIDDEN),
            Observation(Playback.BUFFERING, Controls.HIDDEN),
            Observation(Playback.LEFT),
        ]
        session = LearningSession(nav, history=mock.Mock())
        self.assertEqual(session.monitor()[1], Playback.LEFT)
        events = {call.args[4]: call.args[6] for call in session.history.add.call_args_list}
        self.assertEqual(events["playing_estimated"].position, 95)
        self.assertEqual(events["playing"].position, 96)
        self.assertEqual(nav.probe_player_controls.call_args_list[1].args[1].controls, Controls.HIDDEN)

    def test_paused_at_end_reaches_completion_verification(self):
        nav = mock.Mock()
        nav.course = {"name": "课程"}
        nav.resume_paused_after_retry.return_value = False
        nav.clock.side_effect = [0, 1, 4, 8]
        nav.current_player_monitor.return_value.observe.return_value = Observation(
            Playback.PAUSED, Controls.VISIBLE, 298, 299)
        session = LearningSession(nav, history=mock.Mock())
        self.assertEqual(session.monitor()[1], Playback.ENDED)

    def test_unknown_obstruction_at_player_start_reaches_recovery(self):
        nav = CourseNavigation(mock.Mock())
        nav.foreground_activity = mock.Mock(return_value=ACTIVITY)
        nav.check_player_departure = mock.Mock()
        nav.probe_player_controls = mock.Mock(return_value=0)
        nav.current_player_monitor = mock.Mock()
        nav.current_player_monitor.return_value.observe.return_value = Observation(Playback.INTERRUPTED)
        nav.resume_paused_after_retry = mock.Mock(return_value=False)
        nav.capture = mock.Mock(return_value="video-list")
        nav.video_page = mock.Mock(return_value=True)
        nav.same_list = mock.Mock(return_value=True)
        nav.tap = mock.Mock()

        def wait(inspect, *_):
            self.assertIsNone(inspect("obstructed"))
            raise PageTimeout("player timeout")

        nav.wait_for = wait
        with self.assertRaises(VideoLoadFailed):
            nav.play_target(mock.Mock())

    def test_tabbed_chapter_does_not_accept_number_from_previous_chapter(self):
        nav = CourseNavigation(mock.Mock())
        nav.foreground_activity = mock.Mock(return_value="com.chaoxing.mobile/.ChapterDetailActivity")
        nav.chapter_tabs_ready = mock.Mock(return_value="tabs")
        with mock.patch("maacourse.flow_document.flow_chapter", side_effect=["1.1", "1.2"]):
            self.assertIsNone(nav.chapter_details_ready(object(), "1.2"))
            self.assertEqual(nav.chapter_details_ready(object(), "1.2"), "tabs")

    def test_hidden_control_probe_clicks_video_at_ten_seconds(self):
        nav = CourseNavigation(mock.Mock())
        nav.clock = mock.Mock(side_effect=[9, 10, 11])
        frame = np.zeros((1280, 720, 3), np.uint8)
        hidden = Observation(Playback.UNKNOWN, Controls.HIDDEN)
        self.assertEqual(nav.probe_player_controls(frame, hidden, 0), 0)
        self.assertEqual(nav.probe_player_controls(frame, hidden, 0), 10)
        self.assertEqual(nav.probe_player_controls(frame, hidden, 10), 10)
        nav.device.click.assert_called_once_with((180, 259))

    def test_after_load_retry_detected_pause_is_resumed_once(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        dialog, after = "error-dialog", "paused-player"
        nav.clock = mock.Mock(return_value=10)
        nav.video_load_error = mock.Mock(return_value="load")
        nav.capture = mock.Mock(return_value=dialog)
        nav.wait_after_video_dialog = mock.Mock(return_value=after)
        nav.click_video_dialog = mock.Mock()
        center = Match((330, 175, 60, 60), 0.99)
        nav.common_best = mock.Mock(return_value=center)
        paused = Observation(Playback.PAUSED, Controls.VISIBLE, 282, 324)
        self.assertFalse(nav.resume_paused_after_retry(after, paused))
        nav.verify_video_recovery = mock.Mock()
        nav.retry_video_in_player(dialog, "load")
        nav.clock.return_value = 22
        self.assertTrue(nav.resume_paused_after_retry(after, paused))
        self.assertFalse(nav.resume_paused_after_retry(after, paused))
        nav.device.click.assert_called_once_with(center.center)

    def test_real_playback_progress_disarms_retry_resume(self):
        nav = CourseNavigation(mock.Mock())
        nav.clock = mock.Mock(return_value=10)
        nav.retry_resume_until = 30
        advancing = Observation(Playback.PLAYING, Controls.VISIBLE, 283, 324, True)
        paused = Observation(Playback.PAUSED, Controls.VISIBLE, 283, 324)
        self.assertFalse(nav.resume_paused_after_retry(None, advancing))
        self.assertFalse(nav.resume_paused_after_retry(None, paused))
        nav.device.click.assert_not_called()

    def test_quiz_dialog_with_unmatched_title_tries_nearby_scales(self):
        nav = CourseNavigation(mock.Mock())
        frame = np.zeros((1280, 720, 3), np.uint8)
        frame[530:790, 90:630] = 238
        confirm = Match((320, 714, 80, 52), .99)
        nav.common_best = mock.Mock(side_effect=lambda _, name: confirm if name == "video_quiz_confirm" else None)
        nav.device.match_templates.side_effect = [[], [confirm]]
        self.assertEqual(nav.video_load_error(frame), "quiz")
        self.assertEqual(nav.device.match_templates.call_count, 2)

    def test_chapter_retries_from_fresh_parent_page(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        first = ChapterMatch("1.1", Match((0, 0, 20, 20), 0.99))
        refreshed = ChapterMatch("1.1", Match((0, 300, 20, 20), 0.99))
        nav.tap = mock.Mock()
        nav.video_page = mock.Mock(return_value=True)
        nav.wait_for = mock.Mock(side_effect=[PageTimeout("blank detail")] * 3 + [("video-tab", True), ("video-list", True)])
        nav.return_to_chapters = mock.Mock(return_value="chapters")
        nav.find_chapter = mock.Mock(return_value=refreshed)

        self.assertEqual(nav.load_chapter_videos("chapters", first), "video-list")
        self.assertEqual(nav.tap.call_args_list, [mock.call(first.match)] + [mock.call(refreshed.match)] * 3)
        self.assertEqual(nav.find_chapter.call_args_list, [mock.call("chapters", "1.1", pending_only=True)] * 3)

    def test_normal_navigation_checks_documents_before_video_scan(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        nav.progress_history = mock.Mock()
        chapter = ChapterMatch("2.1", Match((135, 450, 100, 40), .99))
        tab = Match((315, 320, 105, 65), .99)
        steps = mock.Mock()
        nav.select_chapter = steps.select
        nav.tap = steps.tap
        nav.open_pending_video = steps.scan
        nav.locate_course_start = mock.Mock(return_value=("course", "course"))
        nav.load_course_chapters = mock.Mock(return_value="chapters")
        nav.find_chapter = mock.Mock(return_value=chapter)
        nav.wait_for = mock.Mock(side_effect=[("details", tab), ("videos", True)])
        nav.chapter_video_tab = mock.Mock(return_value=tab)
        nav.video_page = mock.Mock(return_value=False)
        steps.documents.return_value = "documents-done"
        with mock.patch("maacourse.session.view_documents_from_details", steps.documents):
            self.assertEqual(nav.open_next_video("2.1"), "2.1")
        self.assertEqual(steps.mock_calls, [
            mock.call.select(chapter),
            mock.call.documents(nav, "details", "2.1", allow_empty=True),
            mock.call.tap(tab),
            mock.call.scan("videos", "2.1"),
        ])

    def test_page_timeout_exhausts_three_reentries_and_one_restart(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        nav.locate_course_start = mock.Mock(return_value=("current", "chapters"))
        nav.return_to_page = mock.Mock(return_value="parent")
        nav.reopen_app = mock.Mock(return_value=("reopened", "home"))
        nav.load_course_chapters = mock.Mock(side_effect=PageTimeout("blank detail"))

        with self.assertRaisesRegex(PageTimeout, "课程页面加载失败"):
            nav.open_next_video("1.1")

        self.assertEqual(nav.reopen_app.call_count, 1)
        self.assertEqual(nav.load_course_chapters.call_args_list,
                         [mock.call("current", "chapters", retry=False)]
                         + [mock.call("parent", "course_list", retry=False)] * 3
                         + [mock.call("reopened", "home", retry=False)])

    def test_quiz_timeout_reopens_original_chapter_and_loads_quiz_directly(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        chapter = ChapterMatch("2.1", Match((135, 450, 100, 40), .99))
        steps = mock.Mock()
        nav.capture = mock.Mock(return_value="initial-details")
        nav.show_quiz = steps.quiz
        nav.return_to_chapters = steps.back
        nav.find_chapter = steps.find
        nav.load_chapter = steps.load
        nav.show_video_list = steps.video
        steps.quiz.side_effect = [PageTimeout("等待测验试题加载超时"), "quiz"]
        steps.back.return_value = "chapters"
        steps.find.return_value = chapter
        steps.load.return_value = "original-chapter-details"
        self.assertEqual(nav.open_quiz("2.1"), "quiz")
        self.assertEqual(steps.mock_calls, [
            mock.call.quiz("initial-details"), mock.call.back(), mock.call.find("chapters", "2.1", pending_only=False),
            mock.call.load(chapter, retry=False), mock.call.quiz("original-chapter-details"),
        ])

    def test_network_dump_requires_validated_capability_on_matching_default_network(self):
        wifi = "NetworkAgentInfo{network{102} [Capabilities: INTERNET&VALIDATED]}"
        self.assertEqual(android_network_state(f"Active default network: 102\n{wifi}"), "validated_default_network")
        self.assertEqual(android_network_state(f"Active default network: 101\n{wifi}"), "unknown")
        self.assertEqual(android_network_state(f"Active default network: none\n{wifi}"), "no_default_network")
        self.assertEqual(android_network_state(wifi), "unknown")


class ProgressHistoryTests(TestCase):
    def test_chapter_badges_include_prior_completions_and_do_not_merge_course_paths(self):
        from maacourse.page_preview import Element

        with TemporaryDirectory() as directory:
            path = Path(directory) / "learning.sqlite3"
            history = ProgressHistory(path)
            nav = CourseNavigation(mock.Mock(address="emulator-a"))
            nav.progress_history = history
            first = Match((100, 400, 120, 32), .99)
            second = Match((100, 504, 120, 32), .99)
            nav.chapter_entries = mock.Mock(return_value=[
                ChapterMatch("1.1", first, False),
                ChapterMatch("1.1", second, True),  # An identical title in chapter 2.
                ChapterMatch("2.1", second, None),
            ])
            row = Element("chapter_row", first.box, "OCR", chapter="1.1")
            other = Element("chapter_row", second.box, "OCR", chapter="2.1")
            marker = Element("chapter_badge", first.box, "badge", label="绿色徽标")
            nav.chapter_number_rows = mock.Mock(return_value=[(row, marker), (other, None)])
            unverified_background = np.zeros((1280, 720, 3), dtype=np.uint8)
            self.assertEqual(nav.observe_chapter_badges(unverified_background), {"1.1": True})
            self.assertEqual([entry.chapter_id for entry in nav.badge_entries], ["1.1", "2.1"])
            self.assertEqual(history.verified_chapters("emulator-a"), [])
            self.assertEqual(history.chapter_badges("emulator-a"), [(nav.course_path, "1.1", 1)])

            orange = Element("chapter_badge", first.box, "badge", label="橙色徽标")
            nav.chapter_number_rows.return_value = [(row, orange), (other, None)]
            self.assertEqual(nav.observe_chapter_badges(unverified_background.copy()), {"1.1": False})
            self.assertIs(nav.badge_entries[0].pending, True)
            history.save_chapter_badges("emulator-a", "another-path", {"1.1": True})
            self.assertCountEqual(ProgressHistory(path).chapter_badges("emulator-a"), [
                (nav.course_path, "1.1", 0),
                ("another-path", "1.1", 1),
            ])
            self.assertEqual(history.chapter_badges("emulator-b"), [])

    def test_sync_accumulates_visible_chapters_across_viewports(self):
        nav = CourseNavigation(mock.Mock())
        nav.course["chapters"] = [{"id": "1.1"}, {"id": "2.1"}]
        nav.capture = mock.Mock(return_value="first")
        nav.course_page = mock.Mock(return_value="chapters")
        nav.observe_chapter_badges = mock.Mock(side_effect=[{"1.1": True}, {"2.1": False}])

        def scan(frame, inspect, **options):
            self.assertIsNone(inspect(frame))
            return inspect("next")

        nav.scan_list = mock.Mock(side_effect=scan)
        self.assertEqual(nav.sync_chapter_badges(), (1, 2, 2))
        nav.course_page.return_value = "course_list"
        with self.assertRaisesRegex(CourseError, "章节"):
            nav.sync_chapter_badges()
        self.assertEqual(nav.scan_list.call_count, 1)

    def test_task_point_regression_preserves_trusted_snapshot(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "learning.sqlite3"
            history = ProgressHistory(path)
            nav = CourseNavigation(mock.Mock(address="emulator-a"))
            nav.progress_history = history
            course = nav.course["name"]
            history.update_course_progress("emulator-a", course, (35, 86))
            nav.common_best = mock.Mock(return_value=Match((62, 400, 150, 42), 0.99))
            nav.device.read_text.return_value = " 0 / 86 "
            frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
            frame[570:588, 43:61] = (112, 203, 0)
            snapshot = nav.check_chapter_progress(frame)
            self.assertRegex(snapshot.status(), "0/86.*35/86")
            self.assertIsNone(nav.failure_frame)
            loaded = ProgressHistory(path)
            self.assertIn(course, loaded.unknown_course_progress("emulator-a"))
            self.assertFalse(loaded.unknown_course_progress("another"))
            nav.device.read_text.return_value = "36/86"
            nav.check_chapter_progress(frame.copy())
            self.assertEqual(loaded.read_course_progress("emulator-a", course).completed, 36)
            self.assertFalse(loaded.unknown_course_progress("emulator-a"))

    def test_zero_task_points_can_coexist_with_green_chapter_and_blank_rows(self):
        from maacourse.page_preview import Element

        with TemporaryDirectory() as directory:
            history = ProgressHistory(Path(directory) / "learning.sqlite3")
            nav = CourseNavigation(mock.Mock(address="emulator-a"))
            nav.progress_history = history
            nav.course["chapters"] = [{"id": chapter} for chapter in ("1.1", "1.2")]
            nav.course_page = mock.Mock(return_value="chapters")
            nav.common_best = mock.Mock(return_value=Match((62, 265, 150, 30), .99))
            nav.device.read_text.return_value = "0/66"
            first = Match((100, 515, 218, 34), .99)
            second = Match((104, 642, 333, 31), .99)
            nav.chapter_entries = mock.Mock(return_value=[ChapterMatch("1.1", first, False),
                                                          ChapterMatch("1.2", second)])
            row = Element("chapter_row", first.box, "OCR", chapter="1.1")
            green = Element("chapter_badge", first.box, "颜色", label="绿色徽标")
            blank = Element("chapter_row", second.box, "OCR", chapter="1.2")
            nav.chapter_number_rows = mock.Mock(return_value=[(row, green), (blank, None)])
            frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
            frame[610:740:4, 60:62] = 207  # The dashed grey connector.
            frame[520:548, 48:75] = (112, 203, 0)

            self.assertEqual(nav.check_chapter_progress(frame).status(), "0/66")
            self.assertFalse(history.unknown_course_progress("emulator-a"))
            self.assertEqual(nav.observe_chapter_badges(frame), {"1.1": True, "1.2": None})
            self.assertTrue(nav.badge_entries[1].no_task)
            self.assertCountEqual(history.chapter_badges("emulator-a"),
                                  [(nav.course_path, "1.1", 1), (nav.course_path, "1.2", None)])
            nav.scroll = mock.Mock()
            with self.assertRaises(NoPendingChapter):
                nav.find_chapter(frame, None)
            nav.scroll.assert_not_called()

            later = frame.copy()
            later[642:672, 49:75] = (70, 165, 250)
            self.assertEqual(nav.observe_chapter_badges(later), {"1.1": True})
            self.assertFalse(nav.badge_entries[1].no_task)
            orange = Element("chapter_badge", second.box, "颜色", label="橙色徽标")
            nav.chapter_number_rows.return_value = [(row, green), (blank, orange)]
            self.assertEqual(nav.find_chapter(later.copy(), None).chapter_id, "1.2")
            self.assertCountEqual(history.chapter_badges("emulator-a"),
                                  [(nav.course_path, "1.1", 1), (nav.course_path, "1.2", 0)])

    def test_missing_reads_keep_timing_for_current_video_only(self):
        with TemporaryDirectory() as directory:
            history = ProgressHistory(Path(directory) / "learning.sqlite3")
            def add(state, timing=None):
                history.add("run", "device", "course", "2.1", state, state, timing)
            add("opened")
            add("playing", Observation(Playback.PLAYING, Controls.VISIBLE, 312, 324))
            add("playing_estimated", Observation(Playback.PLAYING, Controls.HIDDEN, 318, 324))
            add("unknown", Observation(Playback.UNKNOWN, Controls.VISIBLE))
            self.assertEqual(history.latest("run")[1:4], ("playing_estimated", 312, 324))
            add("unverified")
            self.assertEqual(history.latest("run")[1:4], ("unverified", 312, 324))
            add("opened")
            self.assertEqual(history.latest("run")[2:4], (None, None))


class AITests(TestCase):
    def test_requests_use_selected_provider_and_require_review(self):
        answer = {"question_type": "单选", "question": "1 + 1 = ?", "answer": ["2"],
                  "explanation": "一加一等于二。", "needs_review": False}
        text = json.dumps(answer)
        responses = {
            "openai": {"output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}]},
            "gemini": {"candidates": [{"content": {"parts": [{"text": text}]}}]},
            "deepseek": {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]},
        }
        keys = {"OPENAI_API_KEY": "test-key", "GEMINI_API_KEY": "test-key", "DEEPSEEK_API_KEY": "test-key"}
        for provider, response in responses.items():
            with self.subTest(provider=provider), mock.patch.dict(os.environ, keys), \
                    mock.patch.object(AISettings, "saved_key", return_value=""), \
                    mock.patch("maacourse.ai.send_json", return_value=response) as send:
                model = "deepseek-flash" if provider == "deepseek" else "test-model"
                result = analyze_image(AISettings(provider, model), b"\x89PNG\r\n\x1a\nimage")
                self.assertEqual(result.answer, ("2",))
                self.assertTrue(result.needs_review)
                endpoint, headers, payload = send.call_args.args
                self.assertIn("inlineData" if provider == "gemini" else "base64,", str(payload))
                if provider == "deepseek":
                    self.assertEqual(endpoint, "https://api.deepseek.com/chat/completions")
                    self.assertEqual(headers, {"Authorization": "Bearer test-key"})
                    self.assertEqual(payload["response_format"], {"type": "json_object"})
                    self.assertIn("JSON", payload["messages"][0]["content"])

    def test_deepseek_retries_blank_and_reads_partial_json(self):
        settings = AISettings("deepseek", "deepseek-flash", "fake-deepseek-key")
        empty = {"choices": [{"message": {"content": " "}, "finish_reason": "stop"}]}
        response = {"choices": [{"message": {"content": '{"question":"2 + 2?","answer":"4"}'}}]}
        with mock.patch("maacourse.ai.send_json", side_effect=[empty, response]) as send:
            result = analyze_image(settings, b"\x89PNG\r\n\x1a\nimage")
        self.assertEqual(send.call_count, 2)
        self.assertEqual(result.answer, ("4",))
        self.assertTrue(result.needs_review)

    def test_deepseek_distinguishes_truncation_from_empty_response(self):
        settings = AISettings("deepseek", "deepseek-flash", "fake-deepseek-key")
        for finish, message, calls in (("length", "被截断", 1), ("stop", "连续返回空白", 2)):
            with self.subTest(finish=finish), mock.patch("maacourse.ai.send_json", return_value={
                "choices": [{"message": {"content": " "}, "finish_reason": finish}],
            }) as send:
                with self.assertRaisesRegex(CourseError, message):
                    analyze_image(settings, b"\x89PNG\r\n\x1a\nimage")
                self.assertEqual(send.call_count, calls)

    def test_no_request_without_api_key(self):
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}), mock.patch("maacourse.ai.send_json") as send:
            with mock.patch.object(AISettings, "saved_key", return_value=""), self.assertRaises(CourseError):
                analyze_image(AISettings("openai", "test-model"), b"\x89PNG\r\n\x1a\nimage")
            send.assert_not_called()

    def test_pasted_key_overrides_saved_key_and_environment(self):
        settings = AISettings("openai", "test-model", "pasted-test-key")
        with mock.patch.object(AISettings, "saved_key") as saved, mock.patch("maacourse.ai.send_json") as send:
            send.return_value = {"output": []}
            with self.assertRaisesRegex(CourseError, "未返回可解析"):
                analyze_image(settings, b"\x89PNG\r\n\x1a\nimage")
            self.assertEqual(send.call_args.args[1]["Authorization"], "Bearer pasted-test-key")
            saved.assert_not_called()
            self.assertNotIn("pasted-test-key", repr(settings))
