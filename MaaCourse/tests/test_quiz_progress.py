"""Tests for PR-5 document container shortcut and quiz question-number progression."""

import json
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

from maacourse.device import Match
from maacourse.flow_media import ContentBlock, chapter_viewports
from maacourse.navigation import CourseNavigation
from maacourse.quiz import visible_question_numbers
from maacourse.viewport import ScanBudget, ScanBudgetExceeded
from tests.support.synthetic_page import LazyInsert, SyntheticPage, make_textured_canvas

FIXTURES = ROOT / "tests" / "fixtures" / "v3"


def _load_bgr(name: str) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(Image.open(FIXTURES / name).convert("RGB"))[:, :, ::-1])


class QuizProgressAndDocumentContainerTests(unittest.TestCase):
    def test_document_container_stops_after_marker_or_three_swipes(self):
        # 30-page document simulated as a very tall 12000px canvas
        canvas = make_textured_canvas(12000, width=720, seed=101)
        page = SyntheticPage(canvas, viewport_height=1280, ratio=0.90)
        nav = SimpleNamespace(
            course={"name": "毛概"},
            device=SimpleNamespace(recognize=lambda *_a, **_k: (), network_state=lambda: "validated_default_network"),
            annotations=None,
            active_chapter="2.1",
            active_content_tab="label:1讲义",
            active_content_top=380,
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_edges=lambda _f: (page.offset == 0, False),
            video_markers=lambda _f: [],  # no task marker in lecture handout
            scroll=lambda f, **kw: page.scroll(f, **kw),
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
             mock.patch("maacourse.flow_media.document_body_text_ready", return_value=True), \
             mock.patch("maacourse.flow_media.content_scene", return_value=()), \
             mock.patch("maacourse.flow_media.text_in_body", return_value=[]):
            views = list(chapter_viewports(nav, page.render(), from_top=True, coverage=coverage))

        self.assertTrue(coverage["bottom"])
        self.assertEqual(coverage["end_evidence"], "document_container")
        self.assertTrue(coverage.get("document_no_marker"))
        # First screen + at most 3 swipes = at most 4 viewports (never scrolls 30 pages!)
        self.assertLessEqual(len(views), 4)

    def test_quiz23_fixture_sequence_progresses_monotonically_to_form_bounded(self):
        # Use real probe_quiz23_0..6.png images and their recorded OCR lines from probe_quiz23.json
        frames = [_load_bgr(f"probe_quiz23_{i}.png") for i in range(7)]
        probe_data = json.loads((FIXTURES / "probe_quiz23.json").read_text(encoding="utf-8"))
        # Frame 0 -> step 0 (q1), Frame 1 -> step 1 (q1), Frame 2 -> q1,q2, Frame 3 -> q2,q3, Frame 4 -> q2,q3, Frame 5 -> q3,q4, Frame 6 -> q4 + footer
        lines_by_idx = {0: ["1.[单选题]"]}
        for entry in probe_data:
            lines_by_idx[entry["step"]] = entry["lines"]

        state = {"idx": 0}

        def fake_scroll(_f, **_kw):
            if state["idx"] < len(frames) - 1:
                state["idx"] += 1
            return frames[state["idx"]]

        def fake_ocr(img, roi=None):
            idx = next((i for i, f in enumerate(frames) if f is img), state["idx"])
            return [SimpleNamespace(text=t, box=(60, 380 + j * 90, 180, 30), score=0.96)
                    for j, t in enumerate(lines_by_idx.get(idx, []))]

        nav = SimpleNamespace(
            course={"name": "形势与政策1"},
            device=SimpleNamespace(network_state=lambda: "validated_default_network"),
            annotations=None,
            active_chapter="2.3",
            active_content_tab="body",
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_edges=lambda _f: (state["idx"] == 0, False),
            scroll=fake_scroll,
            capture=lambda: frames[state["idx"]],
            pause=lambda _s: None,
            check_cancelled=lambda: None,
            common_best=lambda f, name: Match((100, 420, 200, 36), 0.95) if name == "quiz_form_start" and f is frames[0] else None,
            common_matches=lambda f, name: (
                [Match((120, 1100, 100, 40), 0.98)] if name == "quiz_save" and f is frames[-1]
                else [Match((480, 1100, 100, 40), 0.98)] if name == "quiz_submit" and f is frames[-1]
                else []
            ),
            passive_content_body=lambda _f: True,
            video_body_top=lambda _f: 254,
            list_shift=CourseNavigation.list_shift,
            same_list=CourseNavigation.same_list,
        )
        coverage = {}
        with mock.patch("maacourse.flow_media.chapter_body_loading", return_value=False), \
             mock.patch("maacourse.flow_media.content_scene", return_value=()), \
             mock.patch("maacourse.page_preview.PageRecognizer.ocr", side_effect=fake_ocr):
            list(chapter_viewports(nav, frames[0], from_top=True, coverage=coverage))

        self.assertTrue(coverage["bottom"])
        self.assertEqual(coverage["end_evidence"], "form_bounded")
        self.assertEqual(coverage["quiz"]["max_qno"], 4)
        self.assertEqual(coverage["quiz"]["missing"], [])
        self.assertTrue(coverage["quiz"]["footer"])

    def test_long_40_question_quiz_with_lazy_load_and_missing_qno_completes_form_bounded(self):
        # 40 questions spaced 450px apart = 18000px + lazy insert -> >35 swipes (exceeds old 30-step limit)
        canvas = make_textured_canvas(18000, width=720, seed=40)
        extra = make_textured_canvas(900, width=720, seed=41)
        page = SyntheticPage(
            canvas, viewport_height=1280, ratio=0.95,
            lazy_loads=(LazyInsert(trigger_offset=4000, insert_y=4500, content=extra),),
        )

        # Skip question 15 in OCR to verify missing question number recording
        def qnos_for_offset(off: int) -> list[int]:
            base = max(1, (off // 450) + 1)
            q1 = min(40, base)
            q2 = min(40, base + 1)
            return [q for q in sorted({q1, q2}) if q != 15]

        def fake_ocr(_img, roi=None):
            qnos = qnos_for_offset(page.offset)
            return [SimpleNamespace(text=f"{q}.[单选题]", box=(60, 400 + i * 200, 140, 32), score=0.96)
                    for i, q in enumerate(qnos)]

        nav = SimpleNamespace(
            course={"name": "长测验"},
            device=SimpleNamespace(network_state=lambda: "validated_default_network"),
            annotations=None,
            active_chapter="2.3",
            active_content_tab="body",
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_edges=lambda _f: (page.offset == 0, False),
            scroll=lambda f, **kw: page.scroll(f, **kw),
            capture=page.render,
            pause=lambda _s: None,
            check_cancelled=lambda: None,
            common_best=lambda _f, name: Match((100, 400, 200, 40), 0.95) if name == "quiz_form_start" and page.offset == 0 else None,
            common_matches=lambda _f, name: (
                [Match((120, 1100, 100, 40), 0.98)] if name == "quiz_save" and page.offset >= page.max_offset
                else [Match((480, 1100, 100, 40), 0.98)] if name == "quiz_submit" and page.offset >= page.max_offset
                else []
            ),
            passive_content_body=lambda _f: True,
            video_body_top=lambda _f: 254,
            list_shift=CourseNavigation.list_shift,
            same_list=CourseNavigation.same_list,
        )
        coverage = {}
        with mock.patch("maacourse.flow_media.chapter_body_loading", return_value=False), \
             mock.patch("maacourse.flow_media.content_scene", return_value=()), \
             mock.patch("maacourse.page_preview.PageRecognizer.ocr", side_effect=fake_ocr):
            list(chapter_viewports(nav, page.render(), from_top=True, coverage=coverage, budget=ScanBudget()))

        self.assertTrue(page.lazy_loads[0].triggered)
        self.assertEqual(coverage["end_evidence"], "form_bounded")
        self.assertEqual(coverage["quiz"]["max_qno"], 40)
        self.assertIn(15, coverage["quiz"]["missing"])

    def test_visible_question_numbers_caches_per_frame_and_uses_left_35_percent_roi(self):
        frame = np.full((1280, 720, 3), 250, dtype=np.uint8)
        nav = SimpleNamespace(device=mock.Mock(), video_body_top=lambda _f: 254)
        hits = [
            SimpleNamespace(text="1.[单选题]", box=(50, 400, 120, 30), score=0.96),
            SimpleNamespace(text="2.[多选题]", box=(50, 780, 120, 30), score=0.95),
            SimpleNamespace(text="A 选项内容", box=(50, 500, 160, 30), score=0.95),
        ]
        with mock.patch("maacourse.page_preview.PageRecognizer.ocr", return_value=hits) as ocr_mock:
            first = visible_question_numbers(nav, frame)
            second = visible_question_numbers(nav, frame)
        self.assertEqual(first, [1, 2])
        self.assertEqual(second, [1, 2])
        ocr_mock.assert_called_once()
        # Verify ROI width is ~35% of screen width (252px)
        roi = ocr_mock.call_args.kwargs["roi"]
        self.assertEqual(roi[0], 0)
        self.assertLessEqual(roi[2], 260)


if __name__ == "__main__":
    unittest.main()
