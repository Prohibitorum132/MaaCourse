"""Tests for OCR-based inline quiz card detection (quiz templates miss some themes)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maacourse.device import Match
from maacourse.flow_media import ContentBlock, inline_quiz_blocks
from maacourse.unknown_content import task_marker_bound


def frame():
    return np.full((1280, 720, 3), 248, dtype=np.uint8)


def line(text, x, y, width=240, height=32, score=.95):
    return SimpleNamespace(text=text, box=(x, y, width, height), score=score)


def card_lines(*, divider=True, question=True, done=False):
    lines = [
        line("章节测验", 38, 798, 150, 28),
        line("Para.1", 38, 882, 160, 40),
    ]
    if divider:
        lines.append(line("由此作答", 294, 1028, 130, 30))
    if question:
        lines.append(line("1.[判断题]", 39, 1112, 150, 34))
        lines.append(line("Dressing in the latest fashion trends may give", 40, 1163, 560, 38))
    return lines


def nav_stub(*, markers=None):
    return SimpleNamespace(
        active_chapter="1.1.1",
        video_body_top=lambda _f: 250,
        video_markers=lambda _f: list(markers or []),
    )


class InlineQuizTests(unittest.TestCase):
    def detect(self, nav, lines, existing=()):
        with mock.patch("maacourse.flow_media.text_in_body", return_value=lines):
            return inline_quiz_blocks(nav, frame(), existing)

    def test_header_divider_and_question_make_a_quiz_block(self):
        marker = (Match((7, 700, 145, 47), .81), True)
        blocks = self.detect(nav_stub(markers=[marker]), card_lines())
        self.assertEqual(len(blocks), 1)
        block = blocks[0]
        self.assertEqual((block.kind, block.status, block.label), ("quiz", "pending", "para1"))
        self.assertEqual(block.anchor_span[0], 798)
        self.assertEqual(block.y, 1043.0)
        self.assertTrue(block.target_confirmed)
        # The pending task marker above binds to this form instead of becoming unknown.
        self.assertTrue(task_marker_bound(marker[0].center[1], float("inf"), blocks, 26, 720))

    def test_green_marker_above_the_card_marks_it_done(self):
        blocks = self.detect(nav_stub(markers=[(Match((7, 700, 145, 47), .81), False)]), card_lines())
        self.assertEqual(blocks[0].status, "done")

    def test_divider_without_question_or_footer_is_not_a_quiz(self):
        blocks = self.detect(nav_stub(), card_lines(question=False))
        self.assertEqual(blocks, ())

    def test_text_mentioning_the_header_without_divider_is_not_a_quiz(self):
        blocks = self.detect(nav_stub(), card_lines(divider=False))
        self.assertEqual(blocks, ())

    def test_existing_template_quiz_position_is_not_duplicated(self):
        blocks = self.detect(nav_stub(), card_lines(), existing=[(1044.0, "para1")])
        self.assertEqual(blocks, ())

    def test_quiz_with_drifted_span_still_binds_the_marker_above_its_divider(self):
        block = ContentBlock("quiz", 1240.5, "para1", "pending", "章节测验卡片",
                             Match((294, 1028, 130, 30), .85), boundary_hint=True,
                             target_confirmed=True, anchor_span=(1001, 2028))
        # Span start drifted above the marker, but the divider is 41 px below it.
        self.assertTrue(task_marker_bound(1199, float("inf"), (block,), 26, 720))

    def test_widened_header_and_question_formats_are_recognized(self):
        for header, question in (("随堂测验", "第1题判断题"), ("章节测试", "1、单选题"),
                                 ("章节测验", "(1)多选题")):
            with self.subTest(header=header, question=question):
                lines = [
                    line(header, 38, 798, 150, 28),
                    line("Para.1", 38, 882, 160, 40),
                    line("由此作答", 294, 1028, 130, 30),
                    line(question, 39, 1112, 150, 34),
                ]
                blocks = self.detect(nav_stub(), lines)
                self.assertEqual(len(blocks), 1, header)

    def test_quiz_label_drops_section_prefix_and_html_entity(self):
        from maacourse.flow_media import clean_quiz_label

        self.assertEqual(clean_quiz_label("1.1.1_Para. 3 &amp; 4"), "para34")
        self.assertEqual(clean_quiz_label("Para. 1"), "para1")
        self.assertEqual(clean_quiz_label("2.3 专题测试"), "专题测试")

    def test_title_with_html_entity_and_section_prefix_is_cleaned(self):
        lines = [
            line("章节测验", 38, 798, 150, 28),
            line("1.1.1_Para. 3 &amp; 4", 38, 882, 300, 40),
            line("由此作答", 294, 1028, 130, 30),
            line("3.[判断题]", 39, 1112, 150, 34),
        ]
        blocks = self.detect(nav_stub(), lines)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].label, "para34")

    def test_two_cards_get_distinct_labels(self):
        lines = card_lines() + [
            line("章节测验", 38, 1500, 150, 28),
            line("Para.2", 38, 1584, 160, 40),
            line("由此作答", 294, 1730, 130, 30),
            line("2.[单选题]", 39, 1814, 150, 34),
        ]
        blocks = self.detect(nav_stub(), lines)
        self.assertEqual([block.label for block in blocks], ["para1", "para2"])


if __name__ == "__main__":
    unittest.main()