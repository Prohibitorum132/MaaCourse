from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.device import Match
from maacourse.flow_document import attachment_viewer_kind, same_attachment_title
from maacourse.flow_media import ContentBlock, blank_viewport_shift, chapter_viewports, same_chapter_viewport
from maacourse.navigation import CourseNavigation, LocalNetworkUnavailable, VideoLoadFailed
from maacourse.player import Controls, Observation, Playback
from maacourse.session import LearningSession


def quiz_frames():
    rng = np.random.default_rng(187)
    frame = np.full((1280, 720, 3), 252, dtype=np.uint8)
    frame[265:1220, 75:641] = rng.integers(22, 255, (955, 566, 3), dtype=np.uint8)
    jitter = frame.copy()
    jitter[255:] = np.roll(frame[255:], 1, axis=0)
    jitter[-10:] = 185
    return frame, jitter


class ViewportRecoveryTests(TestCase):
    def test_quiz_boundary_jitter_is_stationary_with_proven_top(self):
        frame, jitter = quiz_frames()
        nav = mock.Mock()
        nav.same_list.side_effect = CourseNavigation.same_list
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_edges.return_value = (True, False)
        nav.scroll.return_value = jitter
        nav.common_matches.return_value = []
        self.assertTrue(same_chapter_viewport(nav, frame, jitter))
        coverage = {}
        with mock.patch("maacourse.flow_media.content_scene", return_value=[
            ContentBlock("quiz", 560, "专题测试", "pending", "已识别表单", target_confirmed=True)
        ]):
            views = list(chapter_viewports(nav, frame, coverage=coverage))
        self.assertEqual([y for _, y in views], [0])
        self.assertEqual(coverage["end_evidence"], "stationary_bottom")
        self.assertFalse(any("lane" in call.kwargs for call in nav.scroll.call_args_list))

    def test_settles_before_reversing_and_still_follows_a_real_scroll(self):
        first, jitter = quiz_frames()
        moved = first.copy()
        moved[250:-210] = first[460:]
        nav = mock.Mock()
        nav.same_list.side_effect = CourseNavigation.same_list
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_edges.side_effect = lambda img: (img is first, img is moved)
        animated = np.zeros_like(first)
        nav.scroll.side_effect = [animated, moved]
        nav.capture.return_value = jitter
        nav.list_shift.side_effect = lambda _, img, area, direction: 210 if img is moved else None
        coverage = {}
        with mock.patch("maacourse.flow_media.content_scene", return_value=[]):
            views = list(chapter_viewports(nav, first, coverage=coverage))
        self.assertEqual([y for _, y in views], [0, 210])
        self.assertTrue(coverage["bottom"])
        self.assertTrue(all(c.kwargs["start"] > c.kwargs["end"] for c in nav.scroll.call_args_list))
        nav.pause.assert_called_once_with(.30)

    def test_clipped_attachment_can_prove_short_scroll_with_sparse_overlap(self):
        first = np.full((1280, 720, 3), 255, dtype=np.uint8)
        first[350:499, 32:687] = 242
        rng = np.random.default_rng(41)
        first[386:456, 62:240] = rng.integers(18, 175, (70, 178, 3), dtype=np.uint8)
        moved = np.full_like(first, 255)
        moved[340:1200] = first[414:1274]
        nav = mock.Mock(active_content_top=328, flow_text_frame=first, flow_text_hits=[])
        nav.same_list.side_effect = CourseNavigation.same_list
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_edges.side_effect = lambda frame: (frame is first, frame is moved)
        nav.list_shift.return_value = None
        nav.scroll.return_value = moved
        with mock.patch("maacourse.flow_media.content_scene", return_value=[]):
            coverage = {}
            self.assertEqual([position for _, position in chapter_viewports(nav, first, coverage=coverage)], [0, 74])
        self.assertTrue(coverage["bottom"])

    def test_document_tab_can_verify_a_pale_card_edge_without_visible_text(self):
        first = np.full((1280, 720, 3), 255, dtype=np.uint8)
        first[411:593, 32:686] = 244
        first[450:547, 62:150] = (88, 92, 255)
        moved = np.full_like(first, 255)
        moved[395:1110] = first[565:1280]
        nav = mock.Mock(active_content_top=384, active_content_tab="handout",
                        flow_text_frame=first, flow_text_hits=[])
        nav.same_list.side_effect = CourseNavigation.same_list
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_edges.side_effect = lambda frame: (frame is first, frame is moved)
        nav.list_shift.return_value = None
        nav.scroll.return_value = moved
        with mock.patch("maacourse.flow_media.content_scene", return_value=[]):
            coverage = {}
            offsets = [position for _, position in chapter_viewports(nav, first, coverage=coverage)]
            self.assertEqual(len(offsets), 2)
            self.assertEqual(offsets[0], 0)
            self.assertAlmostEqual(offsets[1], 170, delta=1)
        self.assertTrue(coverage["bottom"])

    def test_blank_suffix_scroll_is_verified_by_matching_scrollbars(self):
        first = np.full((1280, 720, 3), 255, dtype=np.uint8)
        second = first.copy()
        nav = mock.Mock()
        nav.same_list.return_value = True
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_edges.side_effect = lambda frame: (frame is first, frame is second)
        nav.video_scrollbar.side_effect = lambda frame: (320, 870, 1062, 1280) if frame is first else (320, 1088, 1280, 1280)
        nav.scroll.return_value = second

        # The scroll-distance bound rejects a jump larger than the overlap.
        area = (.04, .27, .90, .71)
        self.assertIsNone(blank_viewport_shift(nav, first, second, area, 1))
        nav.video_scrollbar.side_effect = lambda frame: (320, 1018, 1210, 1280) if frame is first else (320, 1088, 1280, 1280)
        self.assertEqual(blank_viewport_shift(nav, first, second, area, 1), 350)
        with (
            mock.patch("maacourse.flow_media.content_scene", return_value=[]),
            mock.patch("maacourse.flow_media.text_in_body", return_value=[]),
        ):
            coverage = {}
            self.assertEqual([position for _, position in chapter_viewports(nav, first, coverage=coverage)], [0, 350])
        self.assertTrue(coverage["bottom"])
        second[410:510, 80:500] = 110
        self.assertIsNone(blank_viewport_shift(nav, first, second, area, 1))

    def test_task_badge_can_appear_before_the_quiz_body_loads(self):
        form, _ = quiz_frames()
        shell = np.full_like(form, 255)
        nav = mock.Mock()
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_edges.return_value = (True, True)

        def wait_for(ready, *_args, **_kwargs):
            self.assertFalse(ready(shell))
            self.assertTrue(ready(form))
            return form, True

        nav.wait_for.side_effect = wait_for
        marker = SimpleNamespace(text="任务点", score=.99)
        with mock.patch("maacourse.flow_media.text_in_body", return_value=[marker]):
            views = list(chapter_viewports(nav, shell, coverage={}))
        self.assertEqual(len(views), 1)
        self.assertIs(views[0][0], form)
        nav.scroll.assert_not_called()

    def test_attachment_tab_waits_for_filename_after_loading_spinner_disappears(self):
        blank = np.full((1280, 720, 3), 255, dtype=np.uint8)
        spinner = blank.copy()
        spinner[796:810, 367:375] = 165
        ready = blank.copy()
        nav = mock.Mock(active_content_tab="handout", active_content_top=384)
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_edges.return_value = (True, True)

        def capture_when_ready(check, *args, **kwargs):
            self.assertFalse(check(blank))
            self.assertTrue(check(ready))
            return ready, True

        def recognized(_, image):
            return [SimpleNamespace(text="章节讲义.pdf", score=.99)] if image is ready else []

        nav.wait_for.side_effect = capture_when_ready
        with mock.patch("maacourse.flow_media.text_in_body", side_effect=recognized):
            images = list(chapter_viewports(nav, spinner, coverage={}))
        self.assertIs(images[0][0], ready)
        nav.scroll.assert_not_called()

    def test_short_page_with_positive_top_and_bottom_needs_no_swipe(self):
        frame, _ = quiz_frames()
        nav = mock.Mock()
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_edges.return_value = (True, True)
        coverage = {}
        self.assertEqual(len(list(chapter_viewports(nav, frame, coverage=coverage))), 1)
        self.assertTrue(coverage["bottom"])
        nav.scroll.assert_not_called()


class CourseNoticeTests(TestCase):
    def test_scroll_closes_only_verified_notice_before_validating_overlap(self):
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        notice = np.full_like(frame, 103)
        notice[468:860, 90:630] = 240
        lines = [SimpleNamespace(text=text, box=box, score=.99) for text, box in (
            ("通知", (320, 515, 80, 38)), ("取消", (185, 788, 80, 40)), ("查看", (451, 788, 80, 40)))]
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        nav.foreground_activity = mock.Mock(return_value=f"{nav.app_package}/.ChapterDetailActivity")
        nav.capture = mock.Mock(side_effect=[notice, frame])
        nav.tap = mock.Mock()
        nav.pause = mock.Mock()
        with mock.patch("maacourse.page_preview.PageRecognizer.ocr", return_value=lines):
            self.assertIs(nav.scroll(frame), frame)
        self.assertEqual(nav.tap.call_count, 1)
        self.assertEqual(nav.tap.call_args.args[0].center, (225, 808))

        with mock.patch("maacourse.page_preview.PageRecognizer.ocr", return_value=lines[:2]):
            self.assertIs(nav.dismiss_course_notice(notice), notice)
        self.assertEqual(nav.tap.call_count, 1)


class VideoFailureRecoveryTests(TestCase):
    def test_manifest_dialog_tries_twice_then_reopens_original_video(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        nav.manifest_execution = True
        nav.active_chapter = "1.8"
        nav.active_video = mock.sentinel.video
        nav.foreground_activity = mock.Mock(return_value=f"{nav.app_package}/.CoursePlayerActivity")
        nav.capture = mock.Mock(return_value="dialog")
        nav.video_load_error = mock.Mock(return_value="load")
        nav.retry_video_in_player = mock.Mock(side_effect=VideoLoadFailed("重试失败"))
        nav.leave_video_player = mock.Mock(return_value="chapter")
        nav.reenter_original_video = mock.Mock()
        nav.reopen_app = mock.Mock()

        nav.retry_active_video("dialog")

        self.assertEqual(nav.retry_video_in_player.call_args_list, [mock.call("dialog", "load")] * 2)
        nav.leave_video_player.assert_called_once()
        nav.reenter_original_video.assert_called_once_with("chapter", target=mock.sentinel.video)
        nav.reopen_app.assert_not_called()

    def test_confirm_only_network_dialog_reopens_original_video_after_reconnect(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        nav.manifest_execution = True
        nav.active_chapter = "1.8"
        nav.active_video = mock.sentinel.video
        nav.capture = mock.Mock(return_value="dialog")
        nav.video_load_error = mock.Mock(return_value="network")
        nav.device.network_state.side_effect = ["no_default_network", "validated_default_network"]
        nav.leave_video_player = mock.Mock(return_value="chapter")
        nav.retry_video_in_player = mock.Mock()
        nav.reenter_original_video = mock.Mock()

        with self.assertRaises(LocalNetworkUnavailable):
            nav.retry_active_video("dialog")
        nav.leave_video_player.assert_not_called()

        nav.retry_active_video("dialog")
        nav.retry_video_in_player.assert_not_called()
        nav.leave_video_player.assert_called_once()
        nav.reenter_original_video.assert_called_once_with("chapter", target=mock.sentinel.video)

    def test_discard_closes_dialog_before_leaving_player(self):
        nav = CourseNavigation(mock.Mock())
        nav.foreground_activity = mock.Mock(side_effect=[
            f"{nav.app_package}/video{nav.player_activity}",
            f"{nav.app_package}/video{nav.player_activity}",
            f"{nav.app_package}/.ChapterDetailActivity",
        ])
        nav.capture = mock.Mock(side_effect=["player", "chapter"])
        nav.video_load_error = mock.Mock(side_effect=["load", None, None])
        nav.click_video_dialog = mock.Mock()
        nav.flow_page = mock.Mock(side_effect=lambda image: image == "chapter")
        nav.video_list_ready = mock.Mock(return_value=False)
        nav.course_page = mock.Mock(return_value=None)
        nav.send_back = mock.Mock()
        nav.pause = mock.Mock()

        self.assertEqual(nav.discard_player_state("dialog"), "chapter")
        nav.click_video_dialog.assert_called_once_with("dialog", "load", leave=True)
        nav.send_back.assert_called_once()

    def test_only_measured_threshold_triggers_task_point_verification(self):
        nav = mock.Mock()
        nav.course = {"name": "混合"}
        nav.active_video = SimpleNamespace(completion_fraction=.90)
        nav.resume_paused_after_retry.return_value = False
        nav.clock.side_effect = [0, 1, 4, 10]
        nav.current_player_monitor.return_value.observe.return_value = Observation(
            Playback.PAUSED, Controls.VISIBLE, 574, 637)
        session = LearningSession(nav, history=mock.Mock())
        self.assertEqual(session.monitor()[1], Playback.ENDED)

    def test_word_reader_and_title_must_agree(self):
        nav = mock.Mock(app_package="com.chaoxing.mobile")
        expected = "《蔡康永的说话之道》.docx"
        self.assertEqual(attachment_viewer_kind(nav, "cn.wps.moffice_eng/.WriterPreviewActivity", expected), "wps")
        self.assertIsNone(attachment_viewer_kind(nav, "cn.wps.moffice_eng/.WriterEditActivity", expected))
        self.assertTrue(same_attachment_title("蔡康永的说话之道", expected, allow_extensionless=True))
        self.assertTrue(same_attachment_title("蔡康永的説话之道.docx", expected))
        self.assertFalse(same_attachment_title("蔡康永的说话之道.pdf", expected))
