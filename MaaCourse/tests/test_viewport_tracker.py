from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.device import Match
from maacourse.flow_media import ContentBlock, chapter_viewports
from maacourse.navigation import CourseNavigation
from maacourse.viewport import ScanBudget, ScanBudgetExceeded, ViewportTracker, validate_scan_budget
from tests.support.synthetic_page import AnimationOverlay, LazyInsert, SyntheticPage, make_textured_canvas


def _make_nav(page: SyntheticPage, *, passive_body=True):
    nav = mock.Mock()
    nav.course = {"name": "测试课程"}
    nav.active_chapter = "2.3"
    nav.active_content_tab = None
    nav.active_content_top = None
    nav.same_list.side_effect = CourseNavigation.same_list
    nav.list_shift.side_effect = CourseNavigation.list_shift
    nav.flow_page.return_value = True
    nav.video_load_error.return_value = None
    nav.video_edges.return_value = (False, False)
    nav.video_scrollbar.return_value = None
    nav.passive_content_body.return_value = passive_body
    nav.device_call.side_effect = lambda fn, *args, **kwargs: "validated_default_network"
    nav.common_best.return_value = None
    nav.scroll.side_effect = page.scroll
    nav.capture.side_effect = page.render
    nav.pause = mock.Mock()
    nav.clock = mock.Mock(return_value=100.0)
    return nav


class ViewportTrackerSyntheticTests(TestCase):
    def test_fake_shift_is_rejected_and_does_not_inflate_offset(self):
        # Create a 2-screen canvas; inject a bogus 600px jump on step 0 (far above 1.6x expected ~230px)
        canvas = make_textured_canvas(2400, seed=101)
        page = SyntheticPage(canvas, ratio=0.95, fake_shifts={0: 600})
        nav = _make_nav(page)
        tracker = ViewportTracker((0.04, 0.21, 0.90, 0.77), 1280)
        f0 = page.render()
        f_jump = page.scroll(f0, start=0.88, end=0.64)
        # 600 / (0.24 * 986) = 2.53 > 1.60 -> must be rejected!
        res = tracker.measure(
            nav, f0, f_jump, 1, 0.24,
            same_fn=lambda *_: False,
            blank_fn=lambda *_: None,
            sparse_fn=lambda *_: None,
        )
        self.assertFalse(res.accepted)
        self.assertIsNone(res.value)
        self.assertIn("ratio", res.reject_reason)

    def test_animation_at_bottom_terminates_via_stable_fingerprint(self):
        # 1-screen page with an animated video poster that breaks strict same_chapter_viewport
        from maacourse.flow_media import same_chapter_viewport

        canvas = make_textured_canvas(1026, seed=12)
        anim = AnimationOverlay((100, 420, 480, 180))
        page = SyntheticPage(canvas, animations=(anim,))
        nav = _make_nav(page)
        nav.video_edges.return_value = (True, False)
        f0 = page.render()
        f1 = page.render()
        self.assertFalse(same_chapter_viewport(nav, f0, f1))
        video_block = ContentBlock("video", 400, "视频", "done", "marker", poster_span=(410, 610))
        coverage = {}
        with (
            mock.patch("maacourse.flow_media.content_scene", return_value=[video_block]),
            mock.patch("maacourse.flow_media.text_in_body", return_value=[]),
        ):
            views = list(chapter_viewports(nav, f0, from_top=False, coverage=coverage))
        self.assertEqual(len(views), 1)
        self.assertTrue(coverage["bottom"])
        self.assertIn(coverage["end_evidence"], {"stable_fingerprint", "stationary_bottom"})

    def test_lazy_load_extends_page_and_continues_scanning(self):
        canvas = make_textured_canvas(1700, seed=21)
        extra = make_textured_canvas(700, seed=99)
        page = SyntheticPage(canvas, ratio=0.80, lazy_loads=(LazyInsert(trigger_offset=300, insert_y=1500, content=extra),))
        nav = _make_nav(page)
        nav.video_edges.side_effect = lambda frame: (page.offset == 0, False)
        coverage = {}
        with (
            mock.patch("maacourse.flow_media.content_scene", return_value=[]),
            mock.patch("maacourse.flow_media.text_in_body", return_value=[]),
        ):
            views = list(chapter_viewports(nav, page.render(), from_top=False, coverage=coverage))
        self.assertTrue(page.lazy_loads[0].triggered)
        self.assertTrue(coverage["bottom"])
        self.assertGreater(views[-1][1], 900)

    def test_short_one_screen_page_terminates_without_review_error(self):
        canvas = make_textured_canvas(1026, seed=33)
        page = SyntheticPage(canvas)
        nav = _make_nav(page, passive_body=False)
        nav.video_edges.return_value = (True, False)
        ocr_lines = [
            SimpleNamespace(text="第一章引言内容", box=(80, 340, 260, 32), score=0.95),
            SimpleNamespace(text="阅读并思考以下问题", box=(80, 420, 300, 32), score=0.94),
        ]
        coverage = {}
        with (
            mock.patch("maacourse.flow_media.content_scene", return_value=[]),
            mock.patch("maacourse.flow_media.text_in_body", return_value=ocr_lines),
        ):
            views = list(chapter_viewports(nav, page.render(), from_top=False, coverage=coverage))
        self.assertEqual(len(views), 1)
        self.assertTrue(coverage["bottom"])
        self.assertEqual(coverage["end_evidence"], "stationary_bottom")

    def test_overlapping_scan_observes_each_form_boundary_in_a_multi_quiz_chapter(self):
        page = SyntheticPage(make_textured_canvas(6200, seed=55), ratio=.95)
        nav = _make_nav(page)
        nav.video_edges.side_effect = lambda _: (page.offset == 0, False)
        landmarks = (("start", 800), ("footer", 2420), ("start", 2620),
                     ("footer", 3500), ("start", 3720), ("footer", 5800))
        coverage = {}
        seen = set()

        def footer_matches(_, name):
            if name not in {"quiz_save", "quiz_submit"}:
                return []
            x = 120 if name == "quiz_save" else 480
            return [Match((x, y - page.offset - 20, 100, 40), .98)
                    for kind, y in landmarks if kind == "footer" and 332 <= y - page.offset <= 1242]

        nav.common_matches.side_effect = footer_matches

        def blocks(*_):
            return [ContentBlock("quiz", y - page.offset, "章节测验", "pending",
                                 "已识别表单", target_confirmed=True)
                    for kind, y in landmarks if kind == "start" and 332 <= y - page.offset <= 1242]

        with (
            mock.patch("maacourse.flow_media.content_scene", side_effect=blocks),
            mock.patch("maacourse.flow_media.text_in_body", return_value=[]),
        ):
            for _, offset in chapter_viewports(nav, page.render(), from_top=False, coverage=coverage):
                self.assertEqual(offset, page.offset)
                seen.update((kind, y) for kind, y in landmarks if 332 <= y - page.offset <= 1242)

        self.assertTrue(coverage["bottom"])
        self.assertEqual(coverage["gaps"], 0)
        self.assertEqual(seen, set(landmarks))
        self.assertTrue(any(step["start"] - step["end"] > .30 for step in page.swipes))

    def test_repeating_cyclic_page_raises_scan_budget_exceeded(self):
        # Repeating pattern every 1200px (> 1 screen) with 240px step -> exact frame repeats at offset 1200
        canvas = make_textured_canvas(2400, seed=77, repeating_period=1200)
        page = SyntheticPage(canvas, ratio=0.78125, repeating_loop=1200)
        nav = _make_nav(page)
        nav.video_edges.return_value = (False, False)
        coverage = {}
        with (
            mock.patch("maacourse.flow_media.content_scene", return_value=[]),
            mock.patch("maacourse.flow_media.text_in_body", return_value=[]),
        ):
            with self.assertRaisesRegex(ScanBudgetExceeded, "重复画面"):
                list(chapter_viewports(nav, page.render(), from_top=False, coverage=coverage))

    def test_scan_budget_validation_and_frame_cap(self):
        self.assertEqual(ScanBudget.from_course({"scan_budget": {"frames": 90}}).frames, 90)
        with self.assertRaises(ValueError):
            validate_scan_budget({"scan_budget": {"frames": 200}})  # > 3 * 60 = 180
        with self.assertRaises(ValueError):
            validate_scan_budget({"scan_budget": {"unknown_key": 10}})

        canvas = make_textured_canvas(5000, seed=88)
        page = SyntheticPage(canvas, ratio=0.80)
        nav = _make_nav(page)
        nav.video_edges.return_value = (True, False)
        with (
            mock.patch("maacourse.flow_media.content_scene", return_value=[]),
            mock.patch("maacourse.flow_media.text_in_body", return_value=[]),
        ):
            with self.assertRaises(ScanBudgetExceeded):
                list(chapter_viewports(nav, page.render(), from_top=False, budget=ScanBudget(frames=3)))

    def test_unverified_restore_records_gap_instead_of_flow_page_lost(self):
        rng = np.random.default_rng(123)
        f0 = rng.integers(30, 220, size=(1280, 720, 3), dtype=np.uint8)
        f_bad = rng.integers(30, 220, size=(1280, 720, 3), dtype=np.uint8)
        f_after = rng.integers(30, 220, size=(1280, 720, 3), dtype=np.uint8)
        nav = mock.Mock()
        nav.course = {"name": "毛概"}
        nav.active_chapter = "2.1"
        nav.active_content_tab = "讲义"
        nav.active_content_top = None
        nav.same_list.side_effect = CourseNavigation.same_list
        nav.list_shift.return_value = None
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_edges.side_effect = lambda img: (img is f0, img is f_after)
        nav.video_scrollbar.return_value = None
        nav.passive_content_body.return_value = True
        nav.common_best.return_value = None
        nav.device_call.return_value = "validated_default_network"
        nav.scroll.side_effect = [f_bad, f_after]
        nav.capture.side_effect = [f_bad, f_after, f_after]
        nav.pause = mock.Mock()
        nav.clock = mock.Mock(return_value=10.0)
        coverage = {}
        with (
            mock.patch("maacourse.flow_media.content_scene", return_value=[]),
            mock.patch("maacourse.flow_media.text_in_body", return_value=[]),
        ):
            views = list(chapter_viewports(nav, f0, from_top=False, coverage=coverage))
        self.assertEqual(len(views), 3)
        self.assertGreaterEqual(coverage["gaps"], 1)
        self.assertTrue(coverage.get("approximate"))
        self.assertTrue(coverage["bottom"])
        # Forward-only: every scroll must move downward (start > end), never reverse-restoring
        for call in nav.scroll.call_args_list:
            self.assertGreater(call.kwargs["start"], call.kwargs["end"])

    def test_identity_dedup_survives_40px_fake_shift(self):
        from maacourse.flow_media import ChapterContentIndex

        frame = make_textured_canvas(1280, seed=5)
        index = ChapterContentIndex()
        att_v1 = ContentBlock("attachment", 620.0, "第二课第三节 感受的流变.pptx", "pending", "附件卡片", target_confirmed=True)
        att_v2 = ContentBlock("attachment", 310.0, "第二课第三节 感受的流变.pptx", "pending", "附件卡片", target_confirmed=True)
        # Real shift was 310px, but fake/approximate offset drifted by +40px (350px)
        k1 = list(index.observe(frame, mock.Mock(), 0, blocks=[att_v1]))[0][0]
        k2 = list(index.observe(frame, mock.Mock(), 350, blocks=[att_v2], approximate=True))[0][0]
        self.assertEqual(k1, k2)
        self.assertEqual(len(index.blocks), 1)
