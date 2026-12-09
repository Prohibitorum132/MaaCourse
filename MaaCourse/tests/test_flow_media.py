from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.device import Match
from maacourse.flow_media import (ChapterContentIndex, ContentBlock, flow_video_rows,
                                  unpaired_pending_video, visible_blocks)
from maacourse.layouts import FLOW
from maacourse.navigation import CourseNavigation, VideoIdentityUnknown, VideoTarget
from maacourse.page_preview import Element
from maacourse.quiz import quiz_body, same_quiz
from maacourse.tasks import TaskManager


class FlowMediaTests(TestCase):
    def test_second_scan_does_not_reuse_a_video_based_on_cover_alone(self):
        nav = mock.Mock()
        index = ChapterContentIndex()
        target = object()
        video = ContentBlock("video", 500, "视频", "pending", "cover", target, "c060e0f0f0f0fcd6")
        with mock.patch("maacourse.flow_media.visible_blocks", return_value=[video]):
            first = list(index.observe(None, nav, 3387))
            second = list(index.observe(None, nav, 3346, existing_only=True))
        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])
        self.assertEqual(list(index.blocks), [("video", 3887)])

    def test_clipped_video_poster_does_not_create_an_embedded_slide(self):
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        marker = Match((25, 925, 145, 50), .96)
        nav = mock.Mock()
        nav.video_markers.return_value = [(marker, True)]
        nav.play_buttons.return_value = []
        nav.common_matches.return_value = []
        nav.video_body_top.return_value = 254
        condition = Element("condition", (120, 1010, 520, 35), "视频条件文字", "观看时长")
        condition_text = SimpleNamespace(box=condition.box, text=condition.label)
        slide = Element("embedded", (36, 1125, 648, 45), "宽幅色块", "新华社", confirmed=False)
        with mock.patch("maacourse.flow_media.flow_elements", return_value=[condition, slide]), \
                mock.patch("maacourse.flow_media.text_in_body", return_value=[condition_text]):
            self.assertEqual([(block.kind, block.status) for block in visible_blocks(nav, frame)],
                             [("video", "partial")])
            nav.video_markers.return_value = []
            self.assertEqual([block.kind for block in visible_blocks(nav, frame)], ["embedded"])

    def test_video_pairs_require_their_own_marker_and_watch_condition(self):
        nav = mock.Mock()
        nav.video_body_top.return_value = 254
        marker = Match((30, 285, 120, 40), .98)
        button = Match((335, 630, 48, 48), .98)
        later = Match((335, 1060, 48, 48), .98)
        condition = SimpleNamespace(box=(100, 398, 320, 25), text="观看时长需满足条件")
        attachment = SimpleNamespace(box=(100, 530, 300, 28), text="演示文稿.pptx")
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        size = SimpleNamespace(box=(100, 571, 80, 24), text="34 MB")
        mention = SimpleNamespace(box=attachment.box, text="详见 附录.pdf。")
        with mock.patch("maacourse.flow_media.text_in_body", return_value=[condition]) as ocr:
            self.assertEqual(list(flow_video_rows(nav, frame, [(marker, True)], [button, later])),
                             [(marker, True, button)])
            ocr.return_value = [condition, mention]
            self.assertEqual(list(flow_video_rows(nav, frame, [(marker, True)], [button])),
                             [(marker, True, button)])
            ocr.return_value = [condition, attachment, size]
            self.assertEqual(list(flow_video_rows(nav, frame, [(marker, True)], [button])), [])
            self.assertTrue(unpaired_pending_video(nav, frame, [(marker, True)], []))

    def test_video_click_refuses_a_changed_flow_frame(self):
        nav = mock.Mock(content_layout=FLOW, app_package="com.chaoxing.mobile")
        nav.foreground_activity.return_value = "com.chaoxing.mobile/example.ChapterDetailActivity"
        nav.flow_page.return_value = True
        nav.same_list.return_value = False
        match = Match((335, 630, 48, 48), .98)
        with self.assertRaises(VideoIdentityUnknown):
            CourseNavigation.play_target(nav, VideoTarget(match, match, object(), "1.2"))
        nav.tap.assert_not_called()

    def test_inline_quiz_uses_fixed_chapter_header_after_scrolling(self):
        nav = mock.Mock(content_layout=FLOW)
        nav.flow_page.return_value = True
        nav.video_body_top.return_value = 254
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        self.assertEqual(quiz_body(nav, frame), 254)
        self.assertTrue(same_quiz(nav, frame, frame))
        nav.flow_page.return_value = False
        self.assertFalse(same_quiz(nav, frame, frame))
        nav.common_best.assert_not_called()

    def test_ai_disabled_enters_manual_verification_for_inline_quiz(self):
        manager = TaskManager.__new__(TaskManager)
        manager.options = lambda: {"ai_enabled": False}
        manager.wait_for_quiz = mock.Mock(return_value=True)
        nav = mock.Mock(content_layout=FLOW)
        nav.common_best.return_value = None
        control = mock.Mock()
        manager.review_quiz(nav, control, "task", "1.3")
        self.assertIn("手动答题并提交", manager.wait_for_quiz.call_args.args[5])
        nav.record_learning_task.assert_called_once_with("1.3", "quiz", "completed", source="quiz_page")
