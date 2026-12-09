import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.flow_media import ChapterContentIndex, ContentBlock, chapter_viewports
from maacourse.layouts import AUTO, DIRECTORY, FLOW, TABS, automation_layout, enabled_content
from maacourse.device import Match
from maacourse.navigation import CourseNavigation, PageRecoveryFailed, PageTimeout
from maacourse.page_preview import Element
from maacourse.progress import ProgressHistory
from maacourse.quiz import QuizReviewRequired, quiz_footer, quiz_status, read_quiz_questions


class ContentUpgradeTests(TestCase):
    def test_course_content_policy_preserves_defaults_and_validates_opt_in(self):
        course = {"entry": {"template": "entry.png"}, "title": {"template": "title.png"},
                  "chapters": [{"id": "1.1", "template": "chapter.png"}]}
        self.assertEqual(automation_layout(course), (TABS, None))
        course.update(layouts={"directory": DIRECTORY, "content": AUTO}, enabled_content=["video"])
        self.assertEqual(automation_layout(course), (AUTO, None))
        self.assertEqual(enabled_content(course), {"video"})
        with self.assertRaises(ValueError):
            enabled_content({"enabled_content": ["video", "video"]})
        with TemporaryDirectory() as folder:
            runtime = Path(folder)
            (runtime / "layouts").mkdir()
            key = "layout_" + "a" * 32
            (runtime / "layouts" / f"{key}.json").write_text(json.dumps({
                "id": key, "version": 1, "base": FLOW, "name": "Flow", "rules": [],
            }), encoding="utf-8")
            course["layouts"]["content"] = key
            self.assertEqual(automation_layout(course, runtime), (None, None))
            course["run_custom_content_rules"] = True
            self.assertEqual(automation_layout(course, runtime)[0], FLOW)

    def test_recovery_logs_one_event_and_exact_attempt_counts(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock(), diagnostics=mock.Mock())
        actions = [mock.Mock(side_effect=PageTimeout("not ready")) for _ in range(4)]
        with self.assertRaises(PageRecoveryFailed) as failure:
            nav.recover_page(*actions)
        self.assertEqual([action.call_count for action in actions], [1, 1, 3, 1])
        logs = [json.loads(call.args[0]) for call in nav.diagnostics.call_args_list]
        self.assertEqual({log["recovery_id"] for log in logs}, {failure.exception.event_id})
        self.assertEqual(logs[-1]["attempts"], {"reentry": 3, "restart": 1})

    def test_long_index_deduplicates_overlapping_video_viewports(self):
        for size in (24, 48):
            nav = mock.Mock()
            nav.flow_page.return_value = True
            nav.video_edges.side_effect = lambda page: (page == 0, page == size - 2)
            nav.scroll.side_effect = lambda page, **_: page + 1
            nav.list_shift.return_value = 450
            index = ChapterContentIndex()

            def visible(_, page):
                return [ContentBlock("video", y, "视频", "done", "marker") for y in (220, 670)]

            with mock.patch("maacourse.flow_media.visible_blocks", side_effect=visible):
                for frame, offset in chapter_viewports(nav, 0):
                    list(index.observe(frame, nav, offset))
            self.assertEqual(len(index.blocks), size)
            self.assertEqual(nav.scroll.call_count, size - 2)

    def test_chapter_scan_keeps_a_long_video_marker_and_cover_in_one_viewport(self):
        nav = mock.Mock()
        nav.flow_page.return_value = True
        nav.video_edges.side_effect = lambda offset: (offset == 0, offset == 1660)
        nav.scroll.side_effect = lambda offset, *, start, end, settle: min(1660, offset + round((start - end) * 1550))
        nav.list_shift.side_effect = lambda before, after, *_: after - before
        index = ChapterContentIndex()

        def visible(_, offset):
            marker_y = 1499 - offset
            if not 254 < marker_y < 1280:
                return []
            cover_bottom = 1900 - offset + 180
            status = "pending" if cover_bottom < 1280 else "partial"
            return [ContentBlock("video", marker_y, "视频", status, "fixture")]

        with mock.patch("maacourse.flow_media.visible_blocks", side_effect=visible):
            for frame, offset in chapter_viewports(nav, 0):
                list(index.observe(frame, nav, offset))

        self.assertEqual(len(index.blocks), 1)
        self.assertEqual(index.blocks["video", 1499].status, "pending")

    def test_overlapping_ocr_and_slide_boxes_keep_fractional_centers(self):
        nav = mock.Mock()
        nav.video_markers.return_value = []
        nav.play_buttons.return_value = []
        nav.common_matches.return_value = []
        nav.video_body_top.return_value = 255
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        index = ChapterContentIndex()
        first = [Element("attachment", (40, 540, 620, 101), "文件后缀和大小", "课件.pptx"),
                 Element("embedded", (40, 790, 620, 100), "宽幅色块", "示例课件", confirmed=False)]
        second = [Element("attachment", (40, 339, 620, 101), "文件后缀和大小", "课件.pptx"),
                  Element("embedded", (40, 589, 620, 100), "宽幅色块", "示例课件", confirmed=False)]
        with mock.patch("maacourse.flow_media.flow_elements", side_effect=[first, second]), \
                mock.patch("maacourse.flow_media.text_in_body", return_value=[]):
            before = [key for key, _ in index.observe(frame, nav, 0)]
            after = [key for key, _ in index.observe(frame, nav, 201)]

        self.assertEqual(before, [("attachment", 590.5), ("embedded", 840.0)])
        self.assertEqual(after, before)
        self.assertEqual(len(index.blocks), 2)

    def test_submission_reservation_survives_task_and_database_reopen(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "learning.sqlite3"
            key = ("device", "course.json", "1.1", "chapter_quiz")
            self.assertTrue(ProgressHistory(path).records.begin_quiz_submission(key))
            records = ProgressHistory(path).records
            self.assertFalse(records.begin_quiz_submission(key))
            self.assertEqual(records.quiz_submission(key), "uncertain")
            records.verify_quiz_submission(key)
            self.assertEqual(records.quiz_submission(key), "verified")
            self.assertTrue(records.begin_quiz_submission(("device", "other.json", "1.1", "chapter_quiz")))

    def test_named_quiz_only_accepts_its_own_status_and_footer(self):
        nav = mock.Mock(quiz_heading="第二次测验")
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        markers = {
            "quiz_finished": [Match((600, 330, 70, 26), .97)],
            "quiz_form_start": [Match((300, 630, 70, 26), .98)],
            "quiz_submit": [Match((560, 1080, 70, 26), .99)],
            "quiz_save": [Match((160, 1080, 70, 26), .99)],
        }
        nav.common_matches.side_effect = lambda _, name: markers[name]
        labels = {343: "第一次测验", 643: "第二次测验"}
        with mock.patch("maacourse.flow_media.quiz_heading", side_effect=lambda _, __, m: labels[m.center[1]]):
            self.assertIsNone(quiz_status(nav, frame, "quiz_finished"))
            self.assertEqual(quiz_status(nav, frame, "quiz_form_start"), markers["quiz_form_start"][0])
            self.assertEqual(quiz_footer(nav, frame), markers["quiz_submit"][0])
            labels[643] = "第三次测验"
            with self.assertRaises(QuizReviewRequired):
                quiz_footer(nav, frame)

    def test_streaming_quiz_reads_120_questions_beyond_old_pixel_budget(self):
        count = 120
        record_height = 600
        top = 180
        viewport_height = 780
        end = count * record_height + 35

        def frame_at(offset):
            frame = np.full((top + viewport_height, 160, 3), 255, dtype=np.uint8)
            for number in range(1, count + 1):
                position = 20 + (number - 1) * record_height - offset
                if 0 <= position < viewport_height:
                    frame[top + position, 15, :] = number
                separator = position + 430
                if 0 <= separator < viewport_height:
                    frame[top + separator, :, :] = 230
            return frame

        def headers(_, image, bottom):
            return [((40, int(row), 10, 3), "blank")
                    for row in np.flatnonzero(image[:bottom, 15, 0] <= count)]

        def reading(crop, _):
            return str(crop.min())

        nav = mock.Mock()
        nav.device.read_text.side_effect = reading
        nav.content_layout = FLOW
        offset = 0
        handled = []

        def on_question(question, questions, frame, scanned_offset, top, area):
            handled.append((question.number, scanned_offset))
            return frame, scanned_offset

        def move(*_, **__):
            nonlocal offset
            offset += 400
            return frame_at(offset), 400

        def footer(*_):
            if offset <= end < offset + viewport_height:
                return SimpleNamespace(box=(0, top + end - offset, 30, 10))
            return None

        with TemporaryDirectory() as folder, \
                mock.patch("maacourse.quiz.quiz_layout", return_value=(top, (0, .2, 1, .8))), \
                mock.patch("maacourse.quiz.move_quiz", side_effect=move), \
                mock.patch("maacourse.quiz.quiz_footer", side_effect=footer), \
                mock.patch("maacourse.quiz.question_headers", side_effect=headers), \
                mock.patch("maacourse.quiz.blank_fields", side_effect=lambda _, start, end: [(20, start + 30)]):
            questions, _, position, _, _ = read_quiz_questions(
                nav, frame_at(0), Path(folder), distance=.23, option_proofs={}, on_question=on_question)
            self.assertEqual([question.number for question in questions], list(range(1, count + 1)))
            self.assertEqual([number for number, _ in handled], list(range(1, count + 1)))
            self.assertEqual(handled[0], (1, 0))
            self.assertGreater(position, 65_000)
            self.assertTrue(all(isinstance(question.image, Path) and question.image.is_file() for question in questions))
