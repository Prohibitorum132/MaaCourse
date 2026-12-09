"""Regression tests covering all 7 real-device anomalies from 2026-12-05 runs (test / test2 / test3)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maacourse.chapter_scan import ChapterScan, count_pending_rows
from maacourse.content_adapters import complete_manual, complete_preview
from maacourse.device import Match
from maacourse.flow_document import viewer_content
from maacourse.flow_media import (
    ContentBlock,
    FlowPageLost,
    chapter_viewports,
    manual_task_blocks,
    quiz_heading,
)
from maacourse.navigation import CourseNavigation
from maacourse.quiz import QuizScope, quiz_footer, quiz_status
from maacourse.scroll_controller import gesture_intercepted, is_single_screen_snapshot
from maacourse.ui_tree import parse_ui_tree
from maacourse.unknown_content import PLAY_LABEL, UnknownContent
from maacourse.viewport import ViewportTracker, dynamic_masks
from tests.support.synthetic_page import SyntheticPage, make_textured_canvas


def _line(text, x, y, w=220, h=30, score=0.95):
    return SimpleNamespace(text=text, box=(x, y, w, h), score=score)


class Phase1AnomalyRegressionTests(unittest.TestCase):
    # --- Anomaly 1: test/2.3 quiz_heading vs clean_quiz_label mismatch ---
    def test_quiz_status_matches_cleaned_heading_with_section_prefix(self):
        nav = mock.Mock(quiz_heading="专题测试", quiz_scope=None)
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        hit = Match((294, 592, 130, 33), 0.98)
        nav.common_matches.side_effect = lambda _f, name: [hit] if name == "quiz_form_start" else []
        with mock.patch("maacourse.flow_media.quiz_heading", return_value="2.3 专题测试"):
            self.assertEqual(quiz_status(nav, frame, "quiz_form_start"), hit)

    def test_quiz_scope_and_footer_match_cleaned_heading_with_entities(self):
        nav = mock.Mock(quiz_heading="para34")
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        start = Match((294, 500, 130, 30), 0.98)
        submit = Match((460, 1100, 140, 48), 0.99)
        save = Match((120, 1100, 140, 48), 0.99)
        scope = QuizScope("para34", 515.0, None, frame, 0.0)
        nav.quiz_scope = scope
        nav.same_list.return_value = True
        nav.common_matches.side_effect = lambda _f, name: {
            "quiz_form_start": [start],
            "quiz_finished": [],
            "quiz_submit": [submit],
            "quiz_save": [save],
        }[name]
        with mock.patch("maacourse.flow_media.quiz_heading", return_value="1.1.1_Para. 3 &amp; 4"):
            self.assertEqual(quiz_status(nav, frame, "quiz_form_start"), start)
            self.assertEqual(quiz_footer(nav, frame), submit)

    def test_quiz_heading_joins_wrapped_two_line_card_title(self):
        frame = np.full((1280, 720, 3), 250, dtype=np.uint8)
        marker = Match((294, 835, 130, 30), 0.95)
        lines = [
            _line("章节测验", 42, 604, 120, 28),
            _line("马克思主义中国化的历史进程和理论", 44, 675, 480, 34),
            _line("成果", 44, 715, 80, 34),
            _line("由此作答", 294, 835, 130, 30),
        ]
        nav = SimpleNamespace(active_chapter="2.1", video_body_top=lambda _f: 250)
        with mock.patch("maacourse.flow_media.text_in_body", return_value=lines):
            title = quiz_heading(nav, frame, marker)
        self.assertEqual(title, "马克思主义中国化的历史进程和理论成果")

    # --- Anomaly 2: plain non-task attachments must not inflate pending count or trigger doc_container on body ---
    def test_plain_attachments_excluded_from_pending_badge_count(self):
        rows = [
            {"kind": "attachment", "label": "被溺爱的孩子.docx", "status": "pending", "state": "pending", "evidence": "文件后缀和大小"},
            {"kind": "attachment", "label": "共情时代.docx", "status": "done", "state": "done", "evidence": "文件后缀和大小（任务点已完成）"},
            {"kind": "attachment", "label": "言语识别.docx", "status": "pending", "state": "pending", "evidence": "文件后缀和大小（任务点）"},
            {"kind": "quiz", "label": "人物访谈", "status": "pending", "state": "pending", "evidence": "quiz_form_start"},
        ]
        self.assertEqual(count_pending_rows(rows), 2)

    def test_mixed_body_container_does_not_trigger_document_container_shortcut(self):
        canvas = make_textured_canvas(2600, width=720, seed=7)
        page = SyntheticPage(canvas, viewport_height=1280, ratio=0.90)
        nav = SimpleNamespace(
            course={"name": "test2"},
            device=SimpleNamespace(recognize=lambda *_a, **_k: (), network_state=lambda: "validated_default_network"),
            annotations=None,
            active_chapter="2.1.8",
            active_content_tab=None,  # mixed body container, NOT a doc tab!
            active_content_top=None,
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_edges=lambda _f: (page.offset == 0, False),
            video_scrollbar=lambda _f: None,
            video_markers=lambda _f: [(Match((25, 1259, 127, 19), 0.85), True)],
            scroll=lambda f, **kw: page.scroll(f, **kw),
            capture=page.render,
            pause=lambda _s: None,
            check_cancelled=lambda: None,
            common_best=lambda _f, _n: None,
            common_matches=lambda _f, _n: (),
            passive_content_body=lambda _f: True,
            video_body_top=lambda _f: 253,
            list_shift=CourseNavigation.list_shift,
            same_list=CourseNavigation.same_list,
        )
        attachment = ContentBlock("attachment", 1136.0, "邓云乡《清代八股文》.docx", "pending", "文件后缀和大小",
                                  boundary_hint=True, target_confirmed=True, anchor_span=(1099, 1173))
        coverage = {}
        with mock.patch("maacourse.flow_media.chapter_body_loading", return_value=False), \
             mock.patch("maacourse.flow_media.document_body_text_ready", return_value=True), \
             mock.patch("maacourse.flow_media.content_scene", return_value=(attachment,)), \
             mock.patch("maacourse.flow_media.text_in_body", return_value=[]):
            views = list(chapter_viewports(nav, page.render(), from_top=True, coverage=coverage))
        self.assertNotEqual(coverage.get("end_evidence"), "document_container")
        self.assertGreater(len(views), 2)

    def test_complete_preview_skips_already_done_attachment(self):
        scan = mock.Mock()
        row = {"content_id": "a1", "kind": "attachment", "label": "共情时代.docx", "status": "pending", "evidence": "x"}
        block = ContentBlock("attachment", 500.0, "共情时代.docx", "done", "文件后缀和大小（任务点已完成）")
        self.assertTrue(complete_preview(scan, row, block))
        scan.update.assert_called_once()

    # --- Anomaly 3 & 4: reverse probe on intercepted edge + single-screen top proof ---
    def test_intercepted_top_uses_reverse_probe_instead_of_false_flow_page_lost(self):
        canvas = make_textured_canvas(2400, width=720, seed=55)
        page = SyntheticPage(canvas, viewport_height=1280, ratio=0.90)

        def scroll_guarded(f, **kw):
            nav.last_scroll_guarded = True
            return page.scroll(f, **kw)

        nav = SimpleNamespace(
            course={"name": "test3"},
            app_package="com.chaoxing.mobile",
            device=SimpleNamespace(recognize=lambda *_a, **_k: (), network_state=lambda: "validated_default_network"),
            annotations=None,
            active_chapter="2.1",
            active_content_tab="label:1讲义",
            active_content_top=380,
            last_scroll_guarded=False,
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_edges=lambda _f: (False, False),  # scrollbar faded out!
            video_scrollbar=lambda _f: None,
            video_markers=lambda _f: [],
            scroll=scroll_guarded,
            capture=page.render,
            pause=lambda _s: None,
            check_cancelled=lambda: None,
            common_best=lambda _f, _n: None,
            common_matches=lambda _f, _n: (),
            passive_content_body=lambda _f: True,
            video_body_top=lambda _f: 380,
            list_shift=CourseNavigation.list_shift,
            same_list=CourseNavigation.same_list,
        )
        coverage = {}
        with mock.patch("maacourse.flow_media.chapter_body_loading", return_value=False), \
             mock.patch("maacourse.flow_media.document_body_text_ready", return_value=False), \
             mock.patch("maacourse.flow_media.content_scene", return_value=()), \
             mock.patch("maacourse.flow_media.text_in_body", return_value=[]):
            views = list(chapter_viewports(nav, page.render(), from_top=True, coverage=coverage))
        self.assertTrue(coverage["top"])
        self.assertEqual(coverage.get("top_evidence"), "reverse_probe_top")
        self.assertTrue(coverage["bottom"])
        self.assertGreaterEqual(len(views), 2)

    def test_single_screen_no_scrollbar_proves_both_top_and_bottom(self):
        canvas = make_textured_canvas(1026, width=720, seed=19)
        page = SyntheticPage(canvas, viewport_height=1280, ratio=0.90)
        nav = SimpleNamespace(
            course={"name": "test2"},
            device=SimpleNamespace(recognize=lambda *_a, **_k: (), network_state=lambda: "validated_default_network"),
            annotations=None,
            active_chapter="2.1.5",
            active_content_tab=None,
            active_content_top=None,
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_edges=lambda _f: (False, False),
            video_scrollbar=lambda _f: None,
            video_markers=lambda _f: [],
            scroll=lambda f, **kw: page.scroll(f, **kw),
            capture=page.render,
            pause=lambda _s: None,
            check_cancelled=lambda: None,
            common_best=lambda _f, _n: None,
            common_matches=lambda _f, _n: (),
            passive_content_body=lambda _f: True,
            video_body_top=lambda _f: 253,
            list_shift=CourseNavigation.list_shift,
            same_list=CourseNavigation.same_list,
        )
        coverage = {}
        with mock.patch("maacourse.flow_media.chapter_body_loading", return_value=False), \
             mock.patch("maacourse.flow_media.content_scene", return_value=()), \
             mock.patch("maacourse.flow_media.text_in_body", return_value=[]):
            views = list(chapter_viewports(nav, page.render(), from_top=True, coverage=coverage))
        self.assertEqual(len(views), 1)
        self.assertTrue(coverage["top"])
        self.assertTrue(coverage["bottom"])
        self.assertEqual(coverage.get("top_evidence"), "single_screen")

    def test_gesture_intercepted_false_when_planned_gesture_clears_image(self):
        xml = (
            '<hierarchy rotation="0"><node class="android.webkit.WebView" package="com.chaoxing.mobile" '
            'bounds="[0,200][720,1280]" scrollable="true">'
            '<node class="android.widget.Image" package="com.chaoxing.mobile" bounds="[100,400][620,800]" />'
            '</node></hierarchy>'
        )
        snap = parse_ui_tree(xml, size=(720, 1280))
        self.assertFalse(gesture_intercepted(snap, (720, 1280), {"start": 0.88, "end": 0.64, "lane": 0.50}))
        self.assertTrue(gesture_intercepted(snap, (720, 1280), {"start": 0.50, "end": 0.25, "lane": 0.50}))
        self.assertTrue(is_single_screen_snapshot(snap, (720, 1280)))

    # --- Anomaly 5: dynamic_masks corner-box conversion in ViewportTracker.measure + PLAY_LABEL pHash dedup ---
    def test_viewport_tracker_converts_corner_masks_for_phase_shift(self):
        canvas = make_textured_canvas(2600, width=720, seed=42)
        page = SyntheticPage(canvas, viewport_height=1280, ratio=1.0)
        area = (0.043, 0.209, 0.877, 0.780)
        f0 = page.render()
        f1 = page.scroll(f0, start=0.88, end=0.64)  # ~307px
        video_block = ContentBlock("video", 500.0, "视频", "done", "marker", poster_span=(480, 720))
        masks = dynamic_masks(f0, [video_block])
        tracker = ViewportTracker(area, 1280)
        nav = SimpleNamespace(
            video_edges=lambda _f: (False, False),
            list_shift=lambda *_a: None,  # force phase_shift to carry the measurement
            same_list=lambda *_a: False,
        )
        res = tracker.measure(
            nav, f0, f1, 1, 0.24,
            same_fn=lambda *_a: False,
            blank_fn=lambda *_a: None,
            sparse_fn=lambda *_a: None,
            before_masks=masks,
            after_masks=masks,
        )
        self.assertTrue(res.accepted, res)
        self.assertIsNotNone(res.value)
        self.assertLessEqual(abs(res.value - 307), 8)

    def test_unknown_play_label_deduplicates_same_video_by_cover_fingerprint(self):
        rng = np.random.default_rng(123)
        poster = rng.integers(30, 220, size=(360, 640, 3), dtype=np.uint8)
        frame1 = np.full((1280, 720, 3), 245, dtype=np.uint8)
        frame2 = np.full((1280, 720, 3), 245, dtype=np.uint8)
        frame1[500:860, 40:680] = poster
        frame2[350:710, 40:680] = poster
        nav = SimpleNamespace(
            annotations=None,
            video_body_top=lambda _f: 250,
            video_markers=lambda _f: [],
            play_buttons=lambda f: [Match((322, 645 if f is frame1 else 495, 73, 70), 0.92)],
            video_cover=lambda f, hit: f[hit.center[1] - 180:hit.center[1] + 180:3, 40:680:4].astype(np.int16),
        )
        unk = UnknownContent(tolerance=26)
        # Simulate gap offset drift of 150px between frame1 (y=680) and frame2 (offset=250 + y=530 = 780 -> 100px drift!)
        unk.observe(nav, frame1, 0, ())
        unk.observe(nav, frame2, 250, ())
        plays = [label for _, label, _, _ in unk.unbound(()) if label == PLAY_LABEL]
        self.assertEqual(len(plays), 1)

    # --- Anomaly 6: faint scanned attachment page detected as loaded ---
    def test_viewer_content_detects_faint_gray_scanned_document(self):
        # Synthetic faint-gray scanned book page (paper luma=252, faint text luma=205)
        frame = np.full((1280, 720, 3), 252, dtype=np.uint8)
        for row_y in range(320, 820, 36):
            frame[row_y:row_y + 12, 160:600] = 205
        nav = mock.Mock()
        nav.app_package = "com.chaoxing.mobile"
        nav.foreground_activity.return_value = "com.chaoxing.mobile/.DocViewer"
        with mock.patch("maacourse.flow_document.attachment_viewer_kind", return_value="native"), \
             mock.patch("maacourse.flow_document.PageRecognizer.ocr",
                        return_value=[_line("如何在工作中运用共情力.docx", 110, 60, 420, 32)]):
            self.assertTrue(viewer_content(nav, frame, "如何在工作中运用共情力.docx"))

    # --- Anomaly 7: manual interactive poll task card gracefully skipped ---
    def test_manual_poll_task_detected_and_gracefully_skipped(self):
        frame = np.full((1280, 720, 3), 250, dtype=np.uint8)
        marker = (Match((12, 370, 140, 40), 0.90), True)
        lines = [
            _line("1.1 问卷", 30, 170, 180, 34),
            _line("任务点", 60, 375, 90, 30),
            _line("投票问卷", 55, 480, 90, 60),
            _line("结束时间：手动结束", 160, 495, 220, 30),
        ]
        nav = SimpleNamespace(video_body_top=lambda _f: 250, report=mock.Mock())
        with mock.patch("maacourse.flow_media.text_in_body", return_value=lines):
            blocks = manual_task_blocks(nav, frame, [marker], [], [])
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].kind, "manual")
        self.assertEqual(blocks[0].label, "投票问卷")

        scan = SimpleNamespace(
            update=mock.Mock(),
            applied_skips=set(),
            metrics={"skipped": 0},
            nav=nav,
        )
        row = {"content_id": "m1", "kind": "manual", "label": "投票问卷", "status": "pending", "evidence": blocks[0].evidence}
        self.assertTrue(complete_manual(scan, row, blocks[0]))
        self.assertEqual(scan.metrics["skipped"], 1)
        self.assertIn("m1", scan.applied_skips)


if __name__ == "__main__":
    unittest.main()
