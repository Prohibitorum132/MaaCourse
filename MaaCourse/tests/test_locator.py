import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.device import CourseError, Match
from maacourse.flow_document import flow_chapter
from maacourse.locator import CourseLocator, Strategy
from maacourse.navigation import ChapterMatch, CourseNavigation, NoPendingChapter, PageTimeout
from maacourse.page_preview import Element, PageRecognizer, parse_chapter_number
from maacourse.progress import ProgressHistory, ReviewRequired


def _ocr_hit(text, box, score=0.95):
    return SimpleNamespace(text=text, box=box, score=score)


class LocatorEntryAndTitleTests(TestCase):
    def setUp(self):
        self.frame = np.full((1280, 720, 3), 240, dtype=np.uint8)
        self.diagnostics = []
        self.nav = CourseNavigation(mock.Mock(), report=mock.Mock(), diagnostics=self.diagnostics.append)

    def test_ocr_finds_single_and_multiline_course_entry_and_aliases(self):
        self.nav.course["name"] = "马克思主义基本原理概论"
        self.nav.course["title_aliases"] = ["马原"]
        self.nav.locator = CourseLocator(self.nav, self.nav.course)

        # Single line exact match
        hits = [
            _ocr_hit("大学英语", (120, 300, 200, 36)),
            _ocr_hit("马克思主义基本原理概论", (120, 460, 420, 36)),
        ]
        with mock.patch.object(PageRecognizer, "ocr", return_value=hits):
            match = self.nav.locator.find_entry(self.frame)
        self.assertIsNotNone(match)
        self.assertEqual(match.box, (120, 460, 420, 36))
        self.assertEqual(self.nav.locator.strategy["entry"], Strategy.OCR)

        # Two wrapped lines within same card (vertical gap < 0.028 * 1280 = 35.8px)
        wrapped = [
            _ocr_hit("马克思主义基本", (120, 460, 300, 36)),
            _ocr_hit("原理概论", (120, 510, 180, 36)),  # gap = 14px
        ]
        with mock.patch.object(PageRecognizer, "ocr", return_value=wrapped):
            match = self.nav.locator.find_entry(self.frame)
        self.assertIsNotNone(match)
        self.assertEqual(match.box, (120, 460, 300, 86))

        # Alias match
        with mock.patch.object(PageRecognizer, "ocr", return_value=[_ocr_hit("马原", (120, 600, 100, 34))]):
            match = self.nav.locator.find_entry(self.frame)
        self.assertIsNotNone(match)
        self.assertEqual(match.box, (120, 600, 100, 34))

        # Substring must NOT match ("英语" must not match "大学英语")
        self.nav.course["name"] = "英语"
        self.nav.course["title_aliases"] = []
        self.nav.locator = CourseLocator(self.nav, self.nav.course)
        with mock.patch.object(PageRecognizer, "ocr", return_value=[_ocr_hit("大学英语", (120, 300, 200, 36))]):
            self.assertIsNone(self.nav.locator.find_entry(self.frame))

    def test_ambiguous_entry_degrades_to_template_and_logs_diagnostic(self):
        template_hit = Match((150, 500, 200, 40), 0.93)
        self.nav.course_match = mock.Mock(return_value=template_hit)
        name = self.nav.course["name"]
        hits = [
            _ocr_hit(name, (120, 300, 400, 36)),
            _ocr_hit(name, (120, 520, 400, 36)),
        ]
        with mock.patch.object(PageRecognizer, "ocr", return_value=hits):
            match = self.nav.locator.find_entry(self.frame)
        self.assertEqual(match, template_hit)
        self.assertEqual(self.nav.locator.strategy["entry"], Strategy.TEMPLATE)
        self.assertEqual(len(self.nav.locator.fallback_log), 1)
        event = json.loads(self.diagnostics[-1])
        self.assertEqual(event["event"], "locator_fallback")
        self.assertEqual(event["stage"], "entry")

    def test_degrade_without_entry_template_raises_course_error(self):
        self.nav.course["entry"] = {}
        self.nav.locator = CourseLocator(self.nav, self.nav.course)
        name = self.nav.course["name"]
        hits = [
            _ocr_hit(name, (120, 300, 400, 36)),
            _ocr_hit(name, (120, 520, 400, 36)),
        ]
        with mock.patch.object(PageRecognizer, "ocr", return_value=hits):
            with self.assertRaisesRegex(CourseError, "未配置课程入口样本"):
                self.nav.locator.find_entry(self.frame)

    def test_title_ocr_caches_per_frame_and_degrades_after_three_misses(self):
        title_hit = Match((140, 60, 240, 40), 0.96)
        self.nav.course_match = mock.Mock(return_value=title_hit)
        anchor = Match((300, 150, 100, 40), 0.95)
        self.nav.common_best = mock.Mock(side_effect=lambda frame, name: anchor if name == "chapters_active" else None)

        with mock.patch.object(PageRecognizer, "ocr", return_value=[_ocr_hit("其他课程", (120, 60, 200, 36))]) as ocr:
            # Frame 1 called twice: cached on second call, streak stays 1
            f1 = self.frame.copy()
            self.assertIsNone(self.nav.course_page(f1))
            self.assertIsNone(self.nav.course_page(f1))
            self.assertEqual(ocr.call_count, 1)
            self.assertEqual(self.nav.locator.strategy["title"], Strategy.OCR)

            # Frame 2: streak 2
            self.assertIsNone(self.nav.course_page(self.frame.copy()))
            self.assertEqual(self.nav.locator.strategy["title"], Strategy.OCR)

            # Frame 3: streak 3 -> degrades to TEMPLATE and matches via course_match
            self.assertEqual(self.nav.course_page(self.frame.copy()), "chapters")
            self.assertEqual(self.nav.locator.strategy["title"], Strategy.TEMPLATE)

            # Sticky: frame 4 uses template directly without invoking OCR
            calls_before = ocr.call_count
            self.assertEqual(self.nav.course_page(self.frame.copy()), "chapters")
            self.assertEqual(ocr.call_count, calls_before)

    def test_load_course_chapters_degrades_entry_on_title_timeout_without_spending_retries(self):
        list_frame = self.frame.copy()
        wrong_course_frame = self.frame.copy()
        right_course_frame = self.frame.copy()
        anchor = Match((300, 150, 100, 40), 0.95)

        self.nav.tap = mock.Mock()
        self.nav.common_best = mock.Mock(
            side_effect=lambda frame, name: anchor if name in {"chapters_active", "course_list"} else None
        )
        self.nav.find_course_entry = mock.Mock(return_value=Match((120, 400, 200, 40), 0.95))
        self.nav.return_to_page = mock.Mock(return_value=list_frame)
        self.nav.wait_for_chapters = mock.Mock(return_value=right_course_frame)

        def fake_wait_for(detect, message, seconds=24, **kwargs):
            if self.nav.locator.strategy["entry"] == Strategy.OCR:
                self.nav.last_frame = wrong_course_frame
                raise PageTimeout(message)
            return right_course_frame, "chapters"

        self.nav.wait_for = mock.Mock(side_effect=fake_wait_for)
        # Even with retry=False (0 PAGE_RETRIES), the OCR->TEMPLATE degrade retry must succeed
        result = self.nav.load_course_chapters(list_frame, "course_list", retry=False)
        self.assertIs(result, right_course_frame)
        self.assertEqual(self.nav.locator.strategy["entry"], Strategy.TEMPLATE)
        self.assertEqual(self.nav.find_course_entry.call_count, 2)


class LocatorChapterTests(TestCase):
    def setUp(self):
        self.frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        self.diagnostics = []
        self.nav = CourseNavigation(mock.Mock(address="emu-1"), report=mock.Mock(), diagnostics=self.diagnostics.append)

    def test_ocr_chapter_entries_reads_orange_green_and_blank_badges_and_saves_inventory(self):
        with TemporaryDirectory() as directory:
            history = ProgressHistory(Path(directory) / "learning.sqlite3")
            self.nav.progress_history = history
            self.nav.course["chapters"] = []
            self.nav.course["chapter_scope"] = "all"
            self.nav.locator = CourseLocator(self.nav, self.nav.course)

            row1 = Element("chapter_row", (120, 420, 260, 32), "OCR", label="课程导论", score=0.96, chapter="1.1")
            row2 = Element("chapter_row", (120, 520, 260, 32), "OCR", label="基础知识", score=0.95, chapter="1.2")
            row3 = Element("chapter_row", (120, 620, 260, 32), "OCR", label="无任务节", score=0.94, chapter="1.3")
            green = Element("chapter_badge", (45, 420, 30, 30), "badge", label="绿色徽标", chapter="1.1")
            orange = Element("chapter_badge", (45, 520, 30, 30), "badge", label="橙色徽标", chapter="1.2")
            self.nav.chapter_number_rows = mock.Mock(return_value=[(row1, green), (row2, orange), (row3, None)])

            entries = self.nav.chapter_entries(self.frame, pending_only=False)
            self.assertEqual([(e.chapter_id, e.pending, e.no_task) for e in entries], [
                ("1.1", False, False),
                ("1.2", True, True if False else False),
                ("1.3", None, True),
            ])
            pending = self.nav.chapter_entries(self.frame, pending_only=True)
            self.assertEqual([e.chapter_id for e in pending], ["1.2"])

            badges = self.nav.observe_chapter_badges(self.frame)
            self.assertEqual(badges, {"1.1": True, "1.2": False, "1.3": None})
            inventory = history.chapter_inventory(self.nav.course_path)
            self.assertEqual([(cid, name, ordinal) for cid, name, ordinal, _ in inventory], [
                ("1.1", "课程导论", 0),
                ("1.2", "基础知识", 1),
                ("1.3", "无任务节", 2),
            ])

    def test_zero_ocr_rows_degrades_to_template_and_hits(self):
        template_hit = ChapterMatch("1.1", Match((120, 420, 200, 34), 0.94), True)
        self.nav.course_page = mock.Mock(return_value="chapters")
        self.nav.common_best = mock.Mock(
            side_effect=lambda f, name: Match((60, 250, 150, 30), 0.99) if name in {"chapters_ready", "list_end"} else None
        )
        self.nav.chapter_number_rows = mock.Mock(return_value=[])
        self.nav.template_chapter_entries = mock.Mock(return_value=[template_hit])

        found = self.nav.find_chapter(self.frame, "1.1", pending_only=True)
        self.assertEqual(found.chapter_id, "1.1")
        self.assertEqual(self.nav.locator.strategy["chapter"], Strategy.TEMPLATE)
        self.assertEqual(json.loads(self.diagnostics[-1])["stage"], "chapter")

    def test_zero_ocr_rows_without_chapter_template_raises_review_required(self):
        self.nav.course["chapters"] = []
        self.nav.course["chapter_scope"] = "all"
        self.nav.locator = CourseLocator(self.nav, self.nav.course)
        self.nav.course_page = mock.Mock(return_value="chapters")
        self.nav.common_best = mock.Mock(
            side_effect=lambda f, name: Match((60, 250, 150, 30), 0.99) if name in {"chapters_ready", "list_end"} else None
        )
        self.nav.chapter_number_rows = mock.Mock(return_value=[])

        with self.assertRaisesRegex(ReviewRequired, "没有样本"):
            self.nav.find_chapter(self.frame, "1.1", pending_only=True)

    def test_chapter_details_mismatch_twice_degrades_and_reenters_with_template(self):
        chapter_ocr = ChapterMatch("1.1", Match((120, 420, 200, 34), 0.92), True)
        chapter_tpl = ChapterMatch("1.1", Match((120, 460, 200, 34), 0.95), True)
        self.nav.tap = mock.Mock()
        self.nav.foreground_activity = mock.Mock(return_value="com.chaoxing.mobile/.ChapterDetailActivity")
        self.nav.chapter_tabs_ready = mock.Mock(return_value=Match((100, 200, 80, 30), 0.96))
        self.nav.return_to_chapters = mock.Mock(return_value=self.frame)
        self.nav.find_chapter = mock.Mock(return_value=chapter_tpl)

        # wait_for runs detect repeatedly on captured frames
        frames = [self.frame.copy(), self.frame.copy(), self.frame.copy()]
        self.nav.capture = mock.Mock(side_effect=frames)
        self.nav.pause = mock.Mock()

        with mock.patch("maacourse.flow_document.flow_chapter", side_effect=["2.1", "2.1", "1.1"]):
            details = self.nav.load_chapter(chapter_ocr, retry=False)

        self.assertIs(details, frames[2])
        self.assertEqual(self.nav.locator.strategy["chapter"], Strategy.TEMPLATE)
        self.nav.return_to_chapters.assert_called_once()
        self.nav.find_chapter.assert_called_once()

    def test_scope_all_completes_after_full_coverage_without_pending(self):
        self.nav.course["chapters"] = []
        self.nav.course["chapter_scope"] = "all"
        self.nav.locator = CourseLocator(self.nav, self.nav.course)
        self.nav.course_page = mock.Mock(return_value="chapters")
        self.nav.common_best = mock.Mock(
            side_effect=lambda f, name: Match((60, 250, 150, 30), 0.99) if name in {"chapters_ready", "list_end"} else None
        )
        row1 = Element("chapter_row", (120, 420, 260, 32), "OCR", label="已完成", score=0.96, chapter="1.1")
        green = Element("chapter_badge", (45, 420, 30, 30), "badge", label="绿色徽标", chapter="1.1")
        self.nav.chapter_number_rows = mock.Mock(return_value=[(row1, green)])

        with self.assertRaises(NoPendingChapter):
            self.nav.find_chapter(self.frame, None, pending_only=True)

    def test_parse_chapter_number_handles_chinese_headings_consistently(self):
        self.assertEqual(parse_chapter_number("1.1 导论"), ("1.1", "导论"))
        self.assertEqual(parse_chapter_number("第三章 导论"), ("3", "导论"))
        self.assertEqual(parse_chapter_number("第十二节 实战"), ("12", "实战"))
        self.assertEqual(parse_chapter_number("专题二 专题讨论"), ("2", "专题讨论"))
        self.assertEqual(parse_chapter_number("第20章 复习"), ("20", "复习"))
        self.assertIsNone(parse_chapter_number("普通标题没有编号"))

        hits = [
            _ocr_hit("章节", (320, 70, 80, 32)),
            _ocr_hit("讨论", (620, 70, 80, 32)),
            _ocr_hit("第三章 导论", (60, 180, 300, 36)),
        ]
        with mock.patch.object(PageRecognizer, "ocr", return_value=hits):
            self.assertEqual(flow_chapter(mock.Mock(), self.frame), "3")


class CourseNameMatchingV2Tests(TestCase):
    def setUp(self):
        self.frame = np.full((1280, 720, 3), 240, dtype=np.uint8)
        self.nav = CourseNavigation(mock.Mock(), report=mock.Mock(), diagnostics=mock.Mock())

    def test_semester_suffix_ellipsis_and_fullwidth_matching(self):
        self.nav.course["name"] = "职业综合英语（2026秋）"
        self.nav.course["title_aliases"] = []
        self.nav.locator = CourseLocator(self.nav, self.nav.course)

        for ocr_text in ("职业综合英语（20…", "职业综合英语...", "职业综合英语", "职业综合英语(2026秋)"):
            with self.subTest(ocr_text=ocr_text):
                with mock.patch.object(PageRecognizer, "ocr", return_value=[_ocr_hit(ocr_text, (100, 400, 320, 36))]):
                    hit = self.nav.locator.find_entry(self.frame)
                self.assertIsNotNone(hit, ocr_text)
                self.assertEqual(hit.box, (100, 400, 320, 36))

    def test_short_name_does_not_match_superstring(self):
        self.nav.course["name"] = "英语"
        self.nav.course["title_aliases"] = []
        self.nav.locator = CourseLocator(self.nav, self.nav.course)
        with mock.patch.object(PageRecognizer, "ocr", return_value=[_ocr_hit("大学英语", (100, 400, 200, 36))]):
            self.assertIsNone(self.nav.locator.find_entry(self.frame))

    def test_ambiguous_stripped_suffix_degrades_while_exact_full_match_wins(self):
        template_hit = Match((100, 500, 200, 40), 0.94)
        self.nav.course_match = mock.Mock(return_value=template_hit)
        self.nav.course["name"] = "形势与政策"
        self.nav.course["title_aliases"] = []
        self.nav.locator = CourseLocator(self.nav, self.nav.course)

        ambiguous_hits = [
            _ocr_hit("形势与政策（上）", (100, 300, 300, 36)),
            _ocr_hit("形势与政策（下）", (100, 500, 300, 36)),
        ]
        with mock.patch.object(PageRecognizer, "ocr", return_value=ambiguous_hits):
            hit = self.nav.locator.find_entry(self.frame)
        self.assertEqual(hit, template_hit)
        self.assertEqual(self.nav.locator.strategy["entry"], Strategy.TEMPLATE)

        # When course name specifies （上）, exact full match (tier 1) beats stripped match (tier 2) unambiguously
        self.nav.course["name"] = "形势与政策（上）"
        self.nav.locator = CourseLocator(self.nav, self.nav.course)
        with mock.patch.object(PageRecognizer, "ocr", return_value=ambiguous_hits):
            hit = self.nav.locator.find_entry(self.frame)
        self.assertEqual(hit.box, (100, 300, 300, 36))
        self.assertEqual(self.nav.locator.strategy["entry"], Strategy.OCR)

    def test_find_course_entry_switches_course_list_tabs_when_not_in_first_tab(self):
        self.nav.course["name"] = "职业综合英语（2026秋）"
        self.nav.locator = CourseLocator(self.nav, self.nav.course)
        tab1_frame = self.frame.copy()
        tab2_frame = self.frame.copy()
        target_hit = Match((120, 420, 300, 36), 0.95)
        self.nav.common_best = mock.Mock(return_value=Match((200, 60, 120, 40), 0.99))
        self.nav.tap = mock.Mock()
        self.nav.capture = mock.Mock(return_value=tab2_frame)
        self.nav.scan_list = mock.Mock(side_effect=[None, target_hit])
        tabs = [
            ("我学的课", Match((80, 140, 100, 36), 0.95)),
            ("我教的课", Match((240, 140, 100, 36), 0.95)),
        ]
        self.nav.course_list_tabs = mock.Mock(return_value=tabs)
        found = self.nav.find_course_entry(tab1_frame)
        self.assertEqual(found, target_hit)
        self.nav.tap.assert_called_once_with(tabs[1][1])
