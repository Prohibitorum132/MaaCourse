"""Unit tests for fuzzy/wildcard RuleEngine matching, generalization hints, batch AI solver, and 40-question UI-tree quiz engine."""

import json
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from maacourse.ai import AISettings, AnalysisResult, analyze_text_batch
from maacourse.chapter_manifest import build_manifest
from maacourse.layouts import validate_matcher
from maacourse.quiz import QuizProgress, answer_quiz
from maacourse.quiz_tree import try_answer_quiz_via_tree
from maacourse.rule_engine import RuleEngine, suggest_generalizations
from maacourse.ui_tree import UITreeProvider, parse_ui_tree


def _blank_frame(w: int = 720, h: int = 1280) -> np.ndarray:
    return np.full((h, w, 3), 255, dtype=np.uint8)


def _paint_selected_blue(frame: np.ndarray, cx: int, cy: int, radius: int = 24) -> None:
    """Paint a solid Chaoxing blue circle around (cx, cy) so selected_choice() returns True."""
    frame[max(0, cy - radius) : cy + radius, max(0, cx - radius) : cx + radius] = (240, 150, 30)


def _make_quiz_xml(total_questions: int, scroll_y: int, selected: set[tuple[int, str]], *, include_blank_at: int | None = None) -> str:
    """Build realistic Chaoxing WebView UIAutomator XML for `total_questions` questions scrolled by `scroll_y`."""
    nodes = ['<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,200][720,1280]" '
             'text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true">']
    nodes.append('<node package="com.chaoxing.mobile" class="android.view.View" bounds="[20,210][200,240]" '
                 'text="章节测验" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false"/>')
    nodes.append('<node package="com.chaoxing.mobile" class="android.view.View" bounds="[20,245][260,275]" '
                 'text="3.3 专题测试" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false"/>')

    y = 300
    for q in range(1, total_questions + 1):
        qy0, qy1 = y - scroll_y, y + 60 - scroll_y
        b_str = f"[40,{qy0}][680,{qy1}]" if 260 <= qy0 and qy1 <= 1280 else "[0,0][0,0]"
        if include_blank_at is not None and q == include_blank_at:
            nodes.append(
                f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{b_str}" '
                f'text="{q}.[填空题] 共建一带一路坚持___、___理念。" content-desc="" resource-id="" '
                f'clickable="false" enabled="true" scrollable="false"/>'
            )
            y += 70
            for bi in (1, 2):
                ly0, ly1 = y - scroll_y, y + 40 - scroll_y
                lb = f"[40,{ly0}][200,{ly1}]" if 260 <= ly0 and ly1 <= 1280 else "[0,0][0,0]"
                nodes.append(
                    f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{lb}" '
                    f'text="第{bi}空:" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false"/>'
                )
                y += 45
                ey0, ey1 = y - scroll_y, y + 90 - scroll_y
                eb = f"[40,{ey0}][660,{ey1}]" if 260 <= ey0 and ey1 <= 1280 else "[0,0][0,0]"
                nodes.append(
                    f'<node package="com.chaoxing.mobile" class="android.widget.EditText" bounds="{eb}" '
                    f'text="" content-desc="" resource-id="ananas-editor-answer312412{q}{bi}" '
                    f'clickable="true" enabled="true" scrollable="false"/>'
                )
                y += 100
        else:
            nodes.append(
                f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{b_str}" '
                f'text="{q}.[单选题] 测试题目第 {q} 题题干内容" content-desc="" resource-id="" '
                f'clickable="false" enabled="true" scrollable="false"/>'
            )
            y += 70
            for letter in ("A", "B", "C"):
                oy0, oy1 = y - scroll_y, y + 50 - scroll_y
                ob = f"[60,{oy0}][660,{oy1}]" if 260 <= oy0 and oy1 <= 1280 else "[0,0][0,0]"
                is_sel = "true" if (q, letter) in selected else "false"
                nodes.append(
                    f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{ob}" '
                    f'text="{letter} 第{q}题选项{letter}" content-desc="" resource-id="" '
                    f'clickable="true" enabled="true" scrollable="false" selected="{is_sel}" checked="{is_sel}"/>'
                )
                y += 60
        y += 20

    fy0, fy1 = y - scroll_y, y + 60 - scroll_y
    fb_save = f"[80,{fy0}][300,{fy1}]" if 200 <= fy0 and fy1 <= 1280 else "[0,0][0,0]"
    fb_sub = f"[400,{fy0}][620,{fy1}]" if 200 <= fy0 and fy1 <= 1280 else "[0,0][0,0]"
    nodes.append(f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{fb_save}" '
                 'text="保存" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>')
    nodes.append(f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{fb_sub}" '
                 'text="提交" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>')
    nodes.append("</node>")
    return '<hierarchy rotation="0">' + "".join(nodes) + "</hierarchy>"


class FuzzyMatchingTests(unittest.TestCase):
    def test_wildcard_contains_and_id_prefix_matchers(self):
        frame = _blank_frame()
        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,200][720,1280]" '
            'text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[60,400][600,450]" '
            'text="毛泽东思想的历史地位与当代价值.pdf" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[60,520][600,570]" '
            'text="在纪念毛泽东同志诞辰120周年座谈会上的讲话.doc" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.widget.EditText" bounds="[60,700][600,790]" '
            'text="" content-desc="" resource-id="ananas-editor-answer31241231" clickable="true" enabled="true" scrollable="false"/>'
            '</node></hierarchy>'
        )
        snap = parse_ui_tree(xml, size=(720, 1280), scope="test")

        # 1. Wildcard *.pdf matches PDF only
        spec_wc = validate_matcher({"matcher": "ui_node", "web": True, "wildcard": "*.pdf"})
        hits_wc = RuleEngine.match_one(spec_wc, frame, snapshot=snap)
        self.assertEqual(len(hits_wc), 1)
        self.assertIn(".pdf", hits_wc[0].label)

        # 2. text_contains fuzzy match
        spec_sub = validate_matcher({"matcher": "ui_node", "text_contains": "历史地位"})
        hits_sub = RuleEngine.match_one(spec_sub, frame, snapshot=snap)
        self.assertEqual(len(hits_sub), 1)

        # 3. resource_id_prefix matches dynamic editor IDs
        spec_pref = validate_matcher({"matcher": "ui_node", "resource_id_prefix": "ananas-editor-answer"})
        hits_pref = RuleEngine.match_one(spec_pref, frame, snapshot=snap)
        self.assertEqual(len(hits_pref), 1)

        # 4. OCR wildcard
        lines = [SimpleNamespace(text="1.1.1 课程介绍.pdf", box=(80, 600, 300, 36), score=0.95)]
        spec_ocr = validate_matcher({"matcher": "ocr_text", "wildcard": "*.pdf", "region": [0, 0, 1, 1], "threshold": 0.8})
        hits_ocr = RuleEngine.match_one(spec_ocr, frame, lines=lines)
        self.assertEqual(len(hits_ocr), 1)

    def test_suggest_generalizations_for_real_examples(self):
        pdf_sugg = suggest_generalizations("毛泽东思想的历史地位与当代价值.pdf", "")
        modes = {(m, v) for _, m, v in pdf_sugg}
        self.assertIn(("wildcard", "*.pdf"), modes)

        editor_sugg = suggest_generalizations("", "ananas-editor-answer31241231")
        self.assertTrue(any(m == "id_prefix" and v == "ananas-editor-answer" for _, m, v in editor_sugg))

        q_sugg = suggest_generalizations("1.[单选题] 聚焦2035年建成文化强国战略目标", "")
        self.assertTrue(any(m == "regex" for _, m, _ in q_sugg))


class TreeManifestAndBatchAITests(unittest.TestCase):
    def test_manifest_parses_choice_options_and_blank_editors(self):
        xml = _make_quiz_xml(10, scroll_y=0, selected=set(), include_blank_at=9)
        snap = parse_ui_tree(xml, size=(720, 1280), scope="quiz")
        manifest = build_manifest(snap)
        self.assertEqual(len(manifest.questions), 10)
        q1 = manifest.questions[0]
        self.assertEqual(q1.number, 1)
        self.assertEqual(q1.kind, "单选题")
        self.assertEqual([letter for letter, _ in q1.option_nodes], ["A", "B", "C"])

        q9 = manifest.questions[8]
        self.assertEqual(q9.number, 9)
        self.assertEqual(q9.kind, "填空题")
        self.assertEqual(len(q9.blank_nodes), 2)
        self.assertIn("ananas-editor-answer", snap.nodes[q9.blank_nodes[0][1]].resource_id)

    def test_analyze_text_batch_parses_structured_json(self):
        settings = AISettings("openai", "gpt-4o-mini", api_key="sk-test123")
        fake_json = json.dumps({
            "results": [
                {"number": 1, "question_type": "单选题", "answer": ["B"], "explanation": "解析1", "needs_review": False},
                {"number": 2, "question_type": "多选题", "answer": ["A", "C"], "explanation": "解析2", "needs_review": False},
            ]
        })
        questions = [
            {"number": 1, "question_type": "单选题", "text": "题1", "options": ["A 1", "B 2"], "blank_count": 0},
            {"number": 2, "question_type": "多选题", "text": "题2", "options": ["A 1", "B 2", "C 3"], "blank_count": 0},
        ]
        with mock.patch("maacourse.ai.request_text_json", return_value=fake_json):
            parsed = analyze_text_batch(settings, questions)
        self.assertEqual(set(parsed), {1, 2})
        self.assertEqual(parsed[1].answer, ("B",))
        self.assertEqual(parsed[2].answer, ("A", "C"))
        self.assertFalse(parsed[1].needs_review)


class FortyQuestionTreeQuizTests(unittest.TestCase):
    def test_40_question_quiz_solved_in_4_batches_and_completed_smoothly(self):
        total = 40
        state = {"scroll_y": 0, "selected": set(), "max_scroll": total * 270 + 100}

        def render_frame():
            frame = _blank_frame()
            # Paint a unique subtle body pixel marker well below FLOW_BANNER so same_list detects scroll motion
            frame[600:620, 300:340] = (state["scroll_y"] % 200 + 20, (state["scroll_y"] // 200) % 200 + 20, 120)
            xml = _make_quiz_xml(total, state["scroll_y"], state["selected"])
            snap = parse_ui_tree(xml, size=(720, 1280), scope="quiz")
            for q, letter in state["selected"]:
                # Paint blue circle at the selected option's visible position if on screen
                for n in snap.nodes:
                    if n.label.startswith(f"{letter} 第{q}题") and n.visible:
                        bx, by, bw, bh = snap.box(n, (720, 1280))
                        _paint_selected_blue(frame, bx + round(720 * 0.045), by + bh // 2)
            return frame

        def read_tree():
            return _make_quiz_xml(total, state["scroll_y"], state["selected"]), (720, 1280)

        provider = UITreeProvider(read_tree, pause=lambda _s: None, clock=lambda: 0.0)

        class FakeNav:
            app_package = "com.chaoxing.mobile"
            content_layout = "chapter_content_flow"
            active_content_tab = None
            quiz_heading = None
            quiz_scope = None
            ui_tree = provider

            def __init__(self):
                self.reports = []
                self.swipes = 0
                self.clicks = 0

            def report(self, msg):
                self.reports.append(msg)

            def ready(self):
                return 0

            def check_cancelled(self):
                pass

            def pause(self, _s):
                pass

            def video_body_top(self, _frame):
                return 260

            def flow_page(self, _frame):
                return True

            def common_best(self, _frame, _name):
                return None

            def common_matches(self, _frame, _name):
                return []

            def same_list(self, a, b, area):
                x = round(area[0] * 720)
                y = round(area[1] * 1280)
                w = round(area[2] * 720)
                h = round(area[3] * 1280)
                return bool(np.array_equal(a[y : y + h, x : x + w], b[y : y + h, x : x + w]))

            def capture(self):
                return render_frame()

            def click(self, point):
                self.clicks += 1
                px, py = point
                snap = parse_ui_tree(_make_quiz_xml(total, state["scroll_y"], state["selected"]), size=(720, 1280), scope="quiz")
                for n in snap.nodes:
                    if not n.visible or not n.label:
                        continue
                    box = snap.box(n, (720, 1280))
                    if box and box[0] <= px <= box[0] + box[2] and box[1] <= py <= box[1] + box[3]:
                        for q in range(1, total + 1):
                            for letter in ("A", "B", "C"):
                                if n.label == f"{letter} 第{q}题选项{letter}":
                                    state["selected"].add((q, letter))
                                    return

            def scroll(self, _frame, *, start, end, settle=0.5):
                self.swipes += 1
                delta = round((start - end) * 1280)
                state["scroll_y"] = max(0, min(state["max_scroll"], state["scroll_y"] + delta))
                return render_frame()

        nav = FakeNav()
        batch_calls = []

        def fake_batch(_settings, qs):
            batch_calls.append([q["number"] for q in qs])
            return {
                q["number"]: AnalysisResult("单选题", q["text"], ("B",), "ok", False)
                for q in qs
            }

        progress = QuizProgress()
        settings = AISettings("openai", "gpt-4o-mini", api_key="sk-test")
        with mock.patch("maacourse.quiz_tree.analyze_text_batch", side_effect=fake_batch):
            result = try_answer_quiz_via_tree(nav, render_frame(), settings, progress=progress, automatic=lambda: True)

        self.assertIsNotNone(result)
        completed, unresolved = result
        self.assertFalse(completed)
        self.assertEqual(unresolved, ())
        # 40 questions solved in exactly 4 batch calls of 10!
        self.assertEqual(len(batch_calls), 4)
        self.assertEqual(len(progress.verified), 40)
        self.assertIsNotNone(progress.verified_footer)
        # Smooth ~50% screen scrolling takes far fewer swipes than legacy 120-240 swipes!
        self.assertLess(nav.swipes, 30)

    def test_empty_ui_tree_returns_none_for_visual_fallback(self):
        xml = '<hierarchy rotation="0"><node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,200][720,1280]" text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true"/></hierarchy>'
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        nav = SimpleNamespace(ui_tree=provider, app_package="com.chaoxing.mobile")
        res = try_answer_quiz_via_tree(nav, _blank_frame(), AISettings("openai", "gpt-4o-mini"), progress=QuizProgress())
        self.assertIsNone(res)


if __name__ == "__main__":
    unittest.main()
