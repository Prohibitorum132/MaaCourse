import json
from base64 import b64encode
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.ai import AnalysisResult
from maacourse.navigation import Cancelled, CourseNavigation, PageTimeout
from maacourse.quiz import (
    Choice, Fill, Question, QuizOverlapUnknown, QuizProgress, QuizReviewRequired, answer_quiz, apply_answers,
    blank_fields, check_quiz_completion, choices_in, fill_answer, fill_viewport_shift, quiz_footer, read_questions,
    question_headers, same_questions, save_quiz_draft,
    solve_questions,
    sparse_quiz_shift,
)
from maacourse.device import CourseError, MaaDevice, Match, TEXT_IME, TextInputError
from maacourse.tasks import TaskManager


class QuizTests(TestCase):
    def test_save_draft_confirms_save_without_using_submit_button(self):
        nav = mock.Mock()
        frame = self.make_frame()
        submit = Match((420, 1110, 120, 50), .98)
        save = Match((180, 1110, 120, 50), .98)
        confirm = (400, 700, 110, 48)
        nav.common_matches.return_value = [save]
        nav.device.recognize.side_effect = [
            [SimpleNamespace(text=label, box=confirm) for label in ("是否保存答案？", "确定", "取消")],
            [SimpleNamespace(text=label, box=confirm) for label in ("保存成功", "确定")],
        ]
        nav.wait_for.side_effect = lambda inspect, *args, **kwargs: (frame, inspect(frame))
        with mock.patch("maacourse.quiz.seek_quiz", return_value=frame), \
                mock.patch("maacourse.quiz.same_quiz", return_value=True), \
                mock.patch("maacourse.quiz.quiz_footer", return_value=submit):
            save_quiz_draft(nav, frame)
        self.assertEqual(nav.click.call_args_list, [
            mock.call(save.center), mock.call((455, 724)), mock.call((455, 724)),
        ])
        nav.tap.assert_not_called()

    def test_intel_blank_candidate_requires_number_and_field(self):
        nav = mock.Mock()
        frame = self.make_frame()
        candidate = Match((82, 420, 100, 34), .884106)
        nav.device.match.side_effect = lambda image, template, area, threshold: (
            [candidate] if template.endswith("quiz_type_blank.png") and threshold <= candidate.score else [])
        nav.device.read_text.return_value = None
        self.assertEqual(question_headers(nav, frame, 900), [])
        nav.device.read_text.return_value = "8."
        self.assertEqual(question_headers(nav, frame, 900), [(candidate.box, "blank")])
        with self.assertRaises(QuizOverlapUnknown):
            read_questions(nav, frame, 900, first_number=7)
        with self.assertRaises(QuizOverlapUnknown):
            read_questions(nav, frame, 900, first_number=8)
        with mock.patch("maacourse.quiz.blank_fields", return_value=[(340, 560)]):
            self.assertEqual(read_questions(nav, frame, 900, first_number=8)[0].number, 8)

    def make_frame(self):
        return np.full((1280, 720, 3), 255, dtype=np.uint8)

    def add_choice(self, frame, x, y, *, selected=False):
        square = frame[y - 28:y + 28, x - 28:x + 28]
        blue = (255, 160, 0)
        if selected:
            square[:] = blue
        else:
            square[[0, -1], :] = blue
            square[:, [0, -1]] = blue

    def test_detects_size_position_and_selection_of_visible_controls(self):
        frame = self.make_frame()
        self.add_choice(frame, 87, 662)
        self.add_choice(frame, 87, 755, selected=True)
        frame[870:880, 57:125] = (255, 160, 0)
        self.assertEqual(list(choices_in(frame, 345, 1000)), [
            Choice(86, 662, False), Choice(86, 755, True),
        ])

    def test_footer_requires_save_and_submit_in_same_row(self):
        nav = mock.Mock()
        frame = self.make_frame()
        nav.common_best.side_effect = [Match((480, 870, 100, 42), .99), Match((140, 830, 100, 42), .99)]
        self.assertIsNone(quiz_footer(nav, frame))
        submit = Match((480, 870, 100, 42), .99)
        nav.common_best.side_effect = [submit, Match((140, 870, 100, 42), .99)]
        self.assertIs(quiz_footer(nav, frame), submit)

    def test_completion_reports_open_form_without_scrolling(self):
        frame = self.make_frame()
        nav = mock.Mock()
        nav.capture.return_value = frame
        nav.common_best.side_effect = lambda _frame, name: name == "quiz_active"
        with mock.patch("maacourse.quiz.quiz_footer", return_value=Match((480, 870, 100, 42), .99)), \
                self.assertRaisesRegex(QuizReviewRequired, "仍显示答题表单"):
            check_quiz_completion(nav, frame)
        nav.scan_list.assert_not_called()
        nav.tap.assert_not_called()

    def test_completion_accepts_visible_finished_status_immediately(self):
        frame = self.make_frame()
        nav = mock.Mock()
        nav.capture.return_value = frame
        nav.common_best.side_effect = lambda _frame, name: name in {"quiz_active", "quiz_finished"}
        self.assertTrue(check_quiz_completion(nav, frame))
        nav.scan_list.assert_not_called()

    def test_quiz_rescans_from_top_with_shorter_swipe_after_overlap_failure(self):
        top, next_frame = self.make_frame(), self.make_frame()
        nav = mock.Mock()
        nav.capture.return_value = next_frame
        nav.common_best.side_effect = lambda _frame, name: name == "quiz_active"
        area = (0.06, 340 / 1280, 0.88, 940 / 1280)
        with mock.patch("maacourse.quiz.seek_quiz", return_value=top) as seek, \
                mock.patch("maacourse.quiz.read_quiz",
                           side_effect=[QuizOverlapUnknown(), (top, top, 0, 340, area)]) as read, \
                mock.patch("maacourse.quiz.quiz_footer", return_value=Match((480, 880, 100, 42), .99)), \
                mock.patch("maacourse.quiz.read_questions", return_value=[]):
            self.assertEqual(answer_quiz(nav, top, mock.Mock()), (False, ()))
        self.assertIs(seek.call_args.args[1], next_frame)
        self.assertEqual(read.call_args.kwargs["distance"], 0.14)

    def test_sparse_fill_sections_require_unique_visible_overlap(self):
        first, second = self.make_frame(), self.make_frame()
        generator = np.random.default_rng(18)
        first[790:816, 105:300] = generator.integers(165, 220, (26, 195, 1), dtype=np.uint8)
        first[1030:1047, 65:160] = generator.integers(150, 200, (17, 95, 1), dtype=np.uint8)
        second[340:882] = first[738:1280]
        area = (0.06, 340 / 1280, 0.88, 940 / 1280)
        self.assertEqual(sparse_quiz_shift(first, second, area, down=True), 398)
        blank = self.make_frame()
        self.assertIsNone(sparse_quiz_shift(blank, blank, area, down=True))

    def test_requires_continuous_question_numbers_before_requesting_ai(self):
        nav = mock.Mock()
        nav.device.match.side_effect = lambda _frame, name, *_args: (
            [Match((82, 190, 100, 34), .99), Match((82, 820, 100, 34), .99)]
            if name.endswith("single.png") else []
        )
        nav.device.read_text.side_effect = ["1.", "3."]
        with self.assertRaisesRegex(QuizReviewRequired, "题号不连续"):
            read_questions(nav, self.make_frame(), 1100)

    def test_unrecognized_final_card_prevents_full_quiz_confirmation(self):
        nav = mock.Mock()
        nav.device.match.side_effect = lambda _frame, name, *_args: (
            [Match((82, 190, 100, 34), .99)] if name.endswith("single.png") else [])
        nav.device.read_text.return_value = "1."
        frame = self.make_frame()
        frame[500, 30:689] = 233
        frame[880, 30:689] = 233
        self.assertEqual(read_questions(nav, frame, 1010, ends_at_footer=False)[0].number, 1)
        with self.assertRaisesRegex(QuizReviewRequired, "题目分隔与题号不符"):
            read_questions(nav, frame, 1010)

    def test_ai_answers_map_to_verified_letters_and_fill_blanks_are_local_suggestions(self):
        nav = mock.Mock()
        nav.device.read_text.side_effect = ["A", "B", "c"]
        frame = self.make_frame()
        options = tuple(Choice(87, y, False) for y in (400, 500, 600))
        questions = [Question(1, "multiple", frame[120:720], options),
                     Question(2, "blank", frame[730:1100], ())]
        with mock.patch("maacourse.quiz.analyze_image", side_effect=[
            AnalysisResult("多选题", "practice", ("A", "C"), "", False),
            AnalysisResult("填空题", "practice", ("答案",), "", False),
        ]) as analyze:
            pending, manual = solve_questions(nav, frame, questions, mock.Mock())
        self.assertEqual(pending, {options[0]: 1, options[2]: 1})
        self.assertEqual(manual, [2])
        self.assertTrue(all(call.kwargs == {"quiz": True} for call in analyze.call_args_list))

    def test_invalid_or_conflicting_answers_preserve_existing_choices(self):
        frame = self.make_frame()
        options = (Choice(87, 400, True), Choice(87, 495, False))
        question = Question(1, "judge", frame[120:700], options)
        for result in (AnalysisResult("判断题", "practice", ("B",), "", False),
                       AnalysisResult("判断题", "practice", ("Z",), "", False),
                       AnalysisResult("判断题", "practice", ("A",), "", True)):
            nav = mock.Mock()
            nav.device.read_text.side_effect = ["A", "B"]
            with self.subTest(result=result), mock.patch("maacourse.quiz.analyze_image", return_value=result):
                self.assertEqual(solve_questions(nav, frame, [question], mock.Mock()), ({}, [1]))

    def test_chooses_unicode_fills_only_when_count_matches(self):
        frame = self.make_frame()
        question = Question(8, "blank", frame, (), ((245, 530), (245, 783)))
        nav = mock.Mock()
        with mock.patch("maacourse.quiz.analyze_image", return_value=AnalysisResult(
                "填空题", "practice", ("甲", "乙"), "", False)):
            self.assertEqual(solve_questions(nav, frame, [question], mock.Mock()), (
                {Fill(245, 530, "甲"): 8, Fill(245, 783, "乙", 2): 8}, []))
        with mock.patch("maacourse.quiz.analyze_image", return_value=AnalysisResult(
                "填空题", "practice", ("甲",), "", False)):
            self.assertEqual(solve_questions(nav, frame, [question], mock.Mock()), ({}, [8]))

    def simulate_text_editors(self, nav, tokens):
        nav.device_call.side_effect = lambda operation, *args, **kwargs: operation(*args, **kwargs)
        nav.device.use_text_ime.return_value = nullcontext()
        nav.device.focused_text_editor.side_effect = tokens

    def test_fill_uses_visible_box_and_must_be_read_back(self):
        frame = self.make_frame()
        frame[562:735, 59:61] = 235
        frame[562:735, 657:659] = 235
        point, = blank_fields(frame, 340, 1280)
        self.assertEqual(point, (245, 648))
        target = Fill(245, 308, "中文内容")
        nav = mock.Mock()
        nav.capture.return_value = frame
        nav.same_list.return_value = True
        area = (0.06, 340/1280, .88, 940/1280)
        self.simulate_text_editors(nav, ["old", "old", "first", "first", "second"])
        nav.device.input_text.side_effect = [TextInputError("NOT_VERIFIED"), None]
        progress = QuizProgress()
        self.assertIs(apply_answers(nav, frame, frame, 0, 340, area, {target: 2}, progress), frame)
        self.assertIn("未能核实写入后的完整文本", progress.issues[2])
        self.assertEqual(progress.verified, set())
        self.assertIs(apply_answers(nav, frame, frame, 0, 340, area, {target: 2}, progress), frame)
        self.assertEqual(progress.verified, {2})
        self.assertEqual(nav.click.call_args_list, [mock.call(point), mock.call(point)])
        self.assertEqual(nav.device.input_text.call_args_list, [
            mock.call(nav.app_package, "中文内容", focus="first", backend="ime", wait=nav.pause),
            mock.call(nav.app_package, "中文内容", focus="second", backend="ime", wait=nav.pause),
        ])
        nav.device.hide_text_keyboard.assert_called_with(nav.app_package, "second")

    def test_fill_waits_for_quiz_viewport_to_recover_after_ime_hides(self):
        frame = self.make_frame()
        frame[562:735, 59:61] = 235
        frame[562:735, 657:659] = 235
        transient = frame.copy()
        transient[160:250, 50:650] = 60
        nav = mock.Mock()
        nav.same_list.side_effect = lambda before, after, area: after is not transient
        nav.capture.side_effect = [frame, transient, frame]
        self.simulate_text_editors(nav, ["old", "new"])
        result, reason, shift = fill_answer(nav, frame, frame, (0.06, 340/1280, .88, 940/1280),
                                            (245, 648), "已填写")
        self.assertIs(result, frame)
        self.assertIsNone(reason)
        self.assertEqual(shift, 0)
        nav.pause.assert_any_call(0.2)
        nav.device.input_text.assert_called_once()

    def test_filling_rebases_the_other_blank_after_keyboard_scroll(self):
        top = 340
        area = (0.06, top/1280, .88, (1280-top)/1280)
        sheet = np.full((1140, 720, 3), 255, dtype=np.uint8)
        for start, end in ((220, 396), (480, 656)):
            sheet[start:end, 59:61] = 235
            sheet[start:end, 657:659] = 235
        for row, column, length in ((170, 103, 242), (198, 213, 162), (428, 127, 151), (447, 81, 360),
                                    (452, 96, 258), (674, 149, 400), (695, 77, 300), (737, 200, 147)):
            sheet[row:row+4, column:column+length] = 60
        initial = self.make_frame()
        initial[top:] = sheet[:1280-top]
        updated = initial.copy()
        shift = 132
        updated[top:] = sheet[shift:shift+1280-top]
        updated[top+250-shift:top+254-shift, 105:351] = 60
        self.assertEqual(fill_viewport_shift(updated, initial, area), -shift)
        nav = mock.Mock()
        nav.same_list.side_effect = CourseNavigation.same_list
        nav.common_best.side_effect = lambda frame, name: name if name == "quiz_active" else None
        current = initial
        nav.capture.side_effect = lambda: current
        self.simulate_text_editors(nav, ["old", "first", "first", "second"])

        def enter(*args, **kwargs):
            nonlocal current
            current = updated

        nav.device.input_text.side_effect = enter
        pending = {Fill(245, 308, "甲"): 8, Fill(245, 568, "乙", 2): 8}
        progress = QuizProgress()
        self.assertIs(apply_answers(nav, initial, initial, 0, top, area, pending, progress), updated)
        self.assertEqual(nav.click.call_args_list, [mock.call((245, 648)), mock.call((245, 776))])
        self.assertEqual(progress.verified, {8})

    def test_blanks_are_written_by_index_even_when_only_the_second_is_visible_at_first(self):
        top = 340
        area = (0.06, top/1280, .88, (1280-top)/1280)
        upper, bottom = self.make_frame(), self.make_frame()
        for frame, center in ((upper, 540), (upper, 790), (bottom, 467)):
            frame[center-85:center+85, 59:61] = 235
            frame[center-85:center+85, 657:659] = 235
        nav = mock.Mock()
        nav.capture.return_value = bottom
        nav.same_list.return_value = True
        nav.common_best.side_effect = lambda frame, name: name if name == "quiz_active" else None
        progress = QuizProgress()
        pending = {
            Fill(245, 450, "后一个答案", 2): 8,
            Fill(245, 200, "前一个答案", 1): 8,
        }
        with mock.patch("maacourse.quiz.move_quiz", return_value=(upper, 323)) as move, \
                mock.patch("maacourse.quiz.fill_answer", return_value=(upper, None, 0)) as write:
            self.assertIs(apply_answers(nav, bottom, upper, 323, top, area, pending, progress), upper)
        move.assert_called_once()
        self.assertFalse(move.call_args.kwargs["down"])
        self.assertEqual([call.args[4:6] for call in write.call_args_list],
                         [((245, 540), "前一个答案"), ((245, 790), "后一个答案")])
        self.assertEqual(progress.verified, {8})

    def test_unrecognized_blank_does_not_reverse_direction_after_crossing_viewport_center(self):
        top = 340
        area = (0.06, top/1280, .88, (1280-top)/1280)
        before, after = self.make_frame(), self.make_frame()
        nav = mock.Mock()
        nav.capture.return_value = before
        nav.same_list.return_value = True
        nav.common_best.side_effect = lambda frame, name: name if name == "quiz_active" else None
        progress = QuizProgress()
        pending = {Fill(245, 760, "无法定位"): 8}
        with mock.patch("maacourse.quiz.move_quiz", return_value=(after, 170)) as move, \
                mock.patch("maacourse.quiz.fill_answer") as write:
            self.assertIs(apply_answers(nav, before, before, 360, top, area, pending, progress), after)
        move.assert_called_once()
        self.assertFalse(move.call_args.kwargs["down"])
        write.assert_not_called()
        self.assertEqual(progress.issues, {8: "未能重新定位第 1 空"})
        self.assertEqual(progress.fill_checkpoint, (8, 1))

    def test_clipped_blank_edges_are_not_clickable_centers(self):
        frame = self.make_frame()
        for start, end in ((290, 480), (600, 775), (1125, 1290)):
            frame[start:end, 59:61] = 235
            frame[start:end, 657:659] = 235
        self.assertEqual(list(blank_fields(frame, 340, 1280)), [(245, 687)])

    def test_failed_blank_leaves_other_blanks_pending(self):
        frame = self.make_frame()
        for start in (450, 704):
            frame[start:start+174, 59:61] = 235
            frame[start:start+174, 657:659] = 235
        nav = mock.Mock()
        nav.capture.return_value = frame
        nav.same_list.return_value = True
        self.simulate_text_editors(nav, ["old", "first", "first", "second"])
        nav.device.input_text.side_effect = [TextInputError("NOT_VERIFIED"), None]
        progress = QuizProgress()
        pending = {Fill(245, 197, "甲"): 8, Fill(245, 451, "乙", 2): 8}
        result = apply_answers(nav, frame, frame, 0, 340, (0.06, 340/1280, .88, 940/1280), pending, progress)
        self.assertIs(result, frame)
        self.assertEqual(nav.click.call_args_list, [mock.call((245, 537)), mock.call((245, 791))])
        self.assertEqual(progress.fill_checkpoint, (8, 1))
        self.assertNotIn(8, progress.verified)

    def test_retry_goes_to_saved_blank_and_leaves_it_visible_if_it_fails_again(self):
        top = 340
        area = (0.06, top/1280, .88, (1280-top)/1280)
        upper, bottom = self.make_frame(), self.make_frame()
        for frame, y in ((upper, 528), (bottom, 860)):
            frame[y-85:y+85, 59:61] = 235
            frame[y-85:y+85, 657:659] = 235
        nav = mock.Mock()
        nav.capture.return_value = bottom
        nav.same_list.return_value = True
        nav.common_best.side_effect = lambda frame, name: name if name == "quiz_active" else None
        progress = QuizProgress(fill_checkpoint=(8, 2))
        pending = {Fill(245, 1090, "另一题"): 9, Fill(245, 188, "原来漏掉的空", 2): 8}

        def fill(_nav, frame, _start, _area, point, text, **kwargs):
            if frame is upper:
                self.assertEqual(point, (245, 528))
                self.assertEqual(text, "原来漏掉的空")
                return frame, "再次回读失败", 0
            self.assertEqual(point, (245, 860))
            self.assertEqual(text, "另一题")
            return frame, None, 0

        with mock.patch("maacourse.quiz.move_quiz", side_effect=[(upper, 570), (bottom, 570), (upper, 570)]) as move, \
                mock.patch("maacourse.quiz.fill_answer", side_effect=fill) as write:
            result = apply_answers(nav, bottom, upper, 570, top, area, pending, progress)
        self.assertIs(result, upper)
        self.assertEqual([call.args[-1] for call in write.call_args_list], ["原来漏掉的空", "另一题"])
        self.assertEqual([call.kwargs["down"] for call in move.call_args_list], [False, True, False])
        self.assertEqual(progress.fill_checkpoint, (8, 2))
        self.assertEqual(progress.verified, {9})

    def test_visible_fill_without_writable_node_reports_numbered_reference_answers(self):
        frame = self.make_frame()
        frame[562:735, 59:61] = 235
        frame[562:735, 657:659] = 235
        nav = mock.Mock()
        nav.capture.return_value = frame
        self.simulate_text_editors(nav, ["same"] * 6)
        progress = QuizProgress(answers={8: AnalysisResult("填空题", "practice", ("甲", "乙"), "", False)})
        apply_answers(nav, frame, frame, 0, 340, (0.06, 340/1280, .88, 940/1280),
                      {Fill(245, 308, "甲"): 8}, progress)
        self.assertIn("未确认填空框取得新焦点", progress.issues[8])
        nav.report.assert_any_call("第 8 题填空参考　第 1 空 甲　第 2 空 乙")
        nav.device.input_text.assert_not_called()
        self.assertNotIn(8, progress.verified)

    def test_nine_question_form_continues_past_a_local_fill_failure(self):
        upper, bottom = self.make_frame(), self.make_frame()
        upper[450:490, 155:450] = 85
        targets = {}
        for number in range(1, 8):
            y = 395 + (number - 1) * 90
            self.add_choice(upper, 87, y)
            targets[Choice(86, y - 340, False)] = number
        self.add_choice(upper, 87, 1025)
        self.add_choice(upper, 87, 1115)
        targets[Choice(86, 685, False)] = 6
        targets[Choice(86, 775, False)] = 7
        for number, y in ((8, 560), (9, 900)):
            bottom[y - 85:y + 85, 59:61] = 235
            bottom[y - 85:y + 85, 657:659] = 235
            targets[Fill(245, y + 600, "填空")] = number

        nav = mock.Mock()
        nav.common_best.side_effect = lambda frame, name: name if name == "quiz_active" else None
        nav.same_list.return_value = True
        area = (0.06, 340/1280, .88, 940/1280)
        current = bottom

        def tap(choice):
            nonlocal current
            current = current.copy()
            self.add_choice(current, choice.x + 1, choice.y, selected=True)

        def move(*_args, **_kwargs):
            nonlocal current
            current = upper
            return current, 940

        nav.tap.side_effect = tap
        nav.capture.side_effect = lambda: current
        self.simulate_text_editors(nav, ["old", "first", "first", "second"])
        nav.device.input_text.side_effect = [TextInputError("WINDOW_NOT_READY"), None]
        progress = QuizProgress(questions=[Question(n, "blank", bottom, ()) for n in range(1, 10)])
        with mock.patch("maacourse.quiz.move_quiz", side_effect=move):
            apply_answers(nav, bottom, bottom, 940, 340, area, targets.copy(), progress)
        self.assertEqual(progress.verified, {1, 2, 3, 4, 5, 6, 7, 9})
        self.assertEqual(nav.tap.call_count, 9)
        self.assertEqual(progress.issues, {8: "Android 窗口尚未就绪"})

        current = bottom
        nav.tap.reset_mock()
        self.simulate_text_editors(nav, ["old", "new"])
        nav.device.input_text.side_effect = TextInputError("FOCUS_CHANGED")
        with mock.patch("maacourse.quiz.move_quiz") as scroll, self.assertRaisesRegex(
                QuizReviewRequired, "输入焦点已切换"):
            apply_answers(nav, bottom, bottom, 940, 340, area, targets.copy(), QuizProgress())
        nav.tap.assert_not_called()
        scroll.assert_not_called()

    def test_retry_reuses_cached_suggestion_without_trusting_previous_field_verification(self):
        frame = self.make_frame()
        frame[440:455, 120:290] = 88
        frame[550:720, 59:61] = 235
        frame[550:720, 657:659] = 235
        questions = [
            Question(1, "single", frame[:400], (Choice(86, 290, True), Choice(86, 380, False))),
            Question(8, "blank", frame[400:], (), ((245, 635),), 400),
        ]
        updated = frame.copy()
        updated[590:610, 160:270] = 65
        retry_questions = [
            Question(1, "single", updated[:400], (Choice(86, 290, False), Choice(86, 380, True))),
            Question(8, "blank", updated[400:], (), ((245, 635),), 400),
        ]
        self.assertTrue(same_questions(questions, retry_questions, 720))
        nav = mock.Mock()
        nav.capture.return_value = updated
        nav.same_list.return_value = True
        nav.device_call.return_value = "OK"
        nav.common_best.side_effect = lambda frame, name: name if name == "quiz_active" else None
        answers = {1: AnalysisResult("单选题", "practice", ("A",), "", False),
                   8: AnalysisResult("填空题", "practice", ("中文",), "", False)}
        progress = QuizProgress(reference=frame, questions=questions, answers=answers, verified={1, 8})
        area = (0.06, 340/1280, .88, 940/1280)
        # A fresh scan supplies positions in stitched-sheet coordinates, relative to the quiz tab.
        retry_questions[1].blanks = ((245, 295),)
        retry_questions[1].top = 60
        with mock.patch("maacourse.quiz.seek_quiz", return_value=updated), \
                mock.patch("maacourse.quiz.read_quiz", return_value=(updated, updated, 0, 340, area)), \
                mock.patch("maacourse.quiz.quiz_footer", return_value=Match((480, 880, 100, 42), .99)), \
                mock.patch("maacourse.quiz.read_questions", return_value=retry_questions), \
                mock.patch("maacourse.quiz.option_letter", side_effect=("A", "B")), \
                mock.patch("maacourse.quiz.analyze_image") as analyze:
            self.assertEqual(answer_quiz(nav, updated, mock.Mock(), progress=progress), (False, ()))
        analyze.assert_not_called()
        nav.tap.assert_not_called()
        nav.device_call.assert_not_called()
        nav.report.assert_any_call("第 1 题参考答案 A（当前选项与参考答案不同）")
        nav.report.assert_any_call("第 8 题填空参考答案（按顺序）中文")
        self.assertEqual(progress.verified, set())

    def test_retry_returns_to_saved_blank_when_control_count_still_differs(self):
        frame = self.make_frame()
        prior = [Question(8, "blank", frame, (), ((245, 308), (245, 565)))]
        fresh = [Question(8, "blank", frame, (), ((245, 315),))]
        progress = QuizProgress(reference=frame, questions=prior, fill_checkpoint=(8, 1))
        nav = mock.Mock()
        nav.capture.return_value = frame
        nav.same_list.return_value = True
        nav.common_best.side_effect = lambda image, name: name if name == "quiz_active" else None
        area = (0.06, 340/1280, .88, 940/1280)
        with mock.patch("maacourse.quiz.seek_quiz", return_value=frame), \
                mock.patch("maacourse.quiz.read_quiz", return_value=(frame, frame, 0, 340, area)) as read, \
                mock.patch("maacourse.quiz.quiz_footer", return_value=Match((480, 880, 100, 42), .99)), \
                mock.patch("maacourse.quiz.read_questions", return_value=fresh), \
                mock.patch("maacourse.quiz.seek_quiz_blank") as restore, \
                mock.patch("maacourse.quiz.analyze_image") as analyze, \
                self.assertRaisesRegex(QuizOverlapUnknown, "答案控件数量发生变化"):
            answer_quiz(nav, frame, mock.Mock(), progress=progress, automatic=lambda: True)
        self.assertEqual([call.kwargs["distance"] for call in read.call_args_list], [0.23, 0.14])
        restore.assert_called_once_with(nav, frame, frame, 0, 340, area, 315, distance=0.14)
        analyze.assert_not_called()

    def test_retry_reanalyzes_only_the_question_whose_stem_image_changed(self):
        frame = self.make_frame()
        stem = frame[340:800, 48:674].copy()
        stem[50:55, 40:160] = 40
        changed = stem.copy()
        changed[57:61, 40:145] = 40
        prior = [
            Question(1, "blank", stem, (), ((245, 308),)),
            Question(2, "blank", stem, (), ((245, 308),)),
        ]
        fresh = [prior[0], Question(2, "blank", changed, (), ((245, 308),))]
        kept = AnalysisResult("填空题", "practice", ("甲",), "", False)
        obsolete = AnalysisResult("填空题", "practice", ("旧",), "", False)
        resolved = AnalysisResult("填空题", "practice", ("新",), "", False)
        progress = QuizProgress(reference=frame, questions=prior, answers={1: kept, 2: obsolete})
        nav = mock.Mock()
        nav.same_list.return_value = True
        nav.common_best.side_effect = lambda image, name: name if name == "quiz_active" else None
        area = (0.06, 340/1280, .88, 940/1280)
        with mock.patch("maacourse.quiz.seek_quiz", return_value=frame), \
                mock.patch("maacourse.quiz.read_quiz", return_value=(frame, frame, 0, 340, area)), \
                mock.patch("maacourse.quiz.quiz_footer", return_value=Match((480, 880, 100, 42), .99)), \
                mock.patch("maacourse.quiz.read_questions", return_value=fresh), \
                mock.patch("maacourse.quiz.analyze_image", return_value=resolved) as analyze:
            self.assertEqual(answer_quiz(nav, frame, mock.Mock(), progress=progress), (False, ()))
        analyze.assert_called_once()
        self.assertEqual(progress.answers, {1: kept, 2: resolved})

    def test_ai_quiz_manual_and_automatic_modes_with_ime_readback(self):
        frame = self.make_frame()
        frame[562:735, 59:61] = 235
        frame[562:735, 657:659] = 235
        area = (0.06, 340/1280, .88, 940/1280)
        question = Question(1, "blank", frame, (), ((245, 308),))
        button = Match((480, 880, 100, 42), .99)
        answer = "中文，English 123！"
        result = AnalysisResult("填空题", "practice", (answer,), "", False)

        cases = ((False, 0), (True, 0), (True, 1), (True, 2))
        for enabled, failures in cases:
            with self.subTest(enabled=enabled, failures=failures):
                nav = mock.Mock()
                nav.open_quiz.return_value = nav.capture.return_value = frame
                nav.same_list.return_value = True
                nav.common_best.side_effect = lambda image, name: name if name == "quiz_active" else None
                self.simulate_text_editors(nav, ["old", "first", "first", "second"])
                nav.device.input_text.side_effect = [TextInputError("NOT_VERIFIED")] * failures + [None]

                manager = TaskManager.__new__(TaskManager)
                manager.store = mock.Mock()
                manager.options = lambda: {"ai_enabled": True, "quiz_auto_fill_submit": enabled}
                with mock.patch("maacourse.tasks.AISettings.load"), \
                        mock.patch.object(manager, "wait_for_quiz", return_value=True) as handoff, \
                        mock.patch("maacourse.quiz.seek_quiz", return_value=frame), \
                        mock.patch("maacourse.quiz.read_quiz", return_value=(frame, frame, 0, 340, area)), \
                        mock.patch("maacourse.quiz.quiz_footer", return_value=button), \
                        mock.patch("maacourse.quiz.read_questions", return_value=[question]), \
                        mock.patch("maacourse.quiz.analyze_image", return_value=result) as analyze:
                    manager.review_quiz(nav, mock.Mock(), "offline", "2.1")
                analyze.assert_called_once()
                if not enabled:
                    nav.report.assert_any_call(f"第 1 题填空参考答案（按顺序）{answer}")
                    nav.device_call.assert_not_called()
                    nav.click.assert_not_called()
                else:
                    tokens = ["first", "second"] if failures else ["first"]
                    self.assertEqual(nav.device.input_text.call_args_list, [
                        mock.call(nav.app_package, answer, focus=token, backend="ime", wait=nav.pause)
                        for token in tokens
                    ])
                nav.tap.assert_not_called()
                handoff.assert_called_once()
                if enabled and failures == 2:
                    self.assertIn("自动答题重试失败", handoff.call_args.args[5])
                    self.assertTrue(handoff.call_args.kwargs["can_retry"])
                elif enabled:
                    self.assertIn("逐题回读草稿", handoff.call_args.args[5])
                    self.assertFalse(handoff.call_args.kwargs["can_retry"])

    def test_android_component_encodes_exact_unicode_and_time_bounds_dispatch(self):
        device = MaaDevice.__new__(MaaDevice)
        device.quiz_helper_path = "/data/local/tmp/quiz.dex"
        device.quiz_screen_helper_path = "/data/local/tmp/quiz-screen.dex"
        device.controller = mock.Mock()
        job = device.controller.post_shell.return_value
        job.wait.return_value = job
        job.succeeded = True
        job.get.return_value = "OK\n"
        dispatch = mock.Mock(side_effect=lambda post: post())
        value = "填空答案"
        self.assertEqual(device.quiz_accessibility("com.chaoxing.mobile", "fill", (0.34, 0.5), value,
                                                   dispatch=dispatch), "OK")
        encoded = b64encode(value.encode("utf-8")).decode("ascii")
        device.controller.post_shell.assert_called_once_with(
            "CLASSPATH=/data/local/tmp/quiz.dex app_process /system/bin QuizInput "
            f"fill com.chaoxing.mobile 0.34000000 0.50000000 {encoded}", timeout=9000)
        dispatch.assert_called_once()
        device.controller.post_shell.reset_mock()
        self.assertEqual(device.quiz_accessibility("org.maacourse.editorlab", "fill_screen", (0.34, 0.5), value,
                                                   dispatch=dispatch), "OK")
        device.controller.post_shell.assert_called_once_with(
            "CLASSPATH=/data/local/tmp/quiz-screen.dex app_process /system/bin QuizInput "
            f"fill_screen org.maacourse.editorlab 0.34000000 0.50000000 {encoded}", timeout=9000)

    def test_ime_selection_restores_keyboard_even_on_cancellation(self):
        device = MaaDevice.__new__(MaaDevice)
        device.controller = mock.Mock()
        original = "com.example.keyboard/.Keyboard$Service"
        selected, lab_enabled = original, False
        commands = []

        def shell(command, *, timeout):
            nonlocal selected, lab_enabled
            commands.append(command)
            if command == "settings get secure default_input_method":
                result = selected
            elif command == "ime list -a -s":
                result = f"{original}\n{TEXT_IME}\n"
            elif command == "ime list -s":
                result = original
            elif command == f"ime enable {TEXT_IME}":
                lab_enabled = True
                result = ""
            elif command == f"ime disable {TEXT_IME}":
                lab_enabled = False
                result = ""
            elif command.startswith("ime set "):
                selected = command.removeprefix("ime set ").strip("'")
                result = ""
            else:
                self.fail(f"Unexpected command {command}")
            job = mock.Mock(succeeded=True)
            job.get.return_value = result
            return mock.Mock(wait=mock.Mock(return_value=job))

        device.controller.post_shell.side_effect = shell
        dispatch = mock.Mock(side_effect=lambda post: post())
        with self.assertRaises(Cancelled), device.use_text_ime(dispatch=dispatch):
            self.assertEqual(selected, TEXT_IME)
            self.assertTrue(lab_enabled)
            dispatch.side_effect = Cancelled("已停止")
            raise Cancelled("已停止")
        self.assertEqual(selected, original)
        self.assertFalse(lab_enabled)
        self.assertEqual(commands[-3:], [
            f"ime set '{original}'", "settings get secure default_input_method", f"ime disable {TEXT_IME}",
        ])

    def test_saved_field_comparison_never_commits_on_match_or_mismatch(self):
        device = MaaDevice.__new__(MaaDevice)
        for status in ("OK", "NOT_VERIFIED"):
            send = mock.Mock(return_value={"status": status})
            with mock.patch.object(device, "_text_backend", return_value=(send, "focus")):
                def verify():
                    device.input_text("pkg", "第一空", focus="focus", backend="ime",
                                      verify_only=True, wait=lambda _: None)
                if status == "OK":
                    verify()
                else:
                    with self.assertRaises(TextInputError):
                        verify()
            operations = [call.args[1] for call in send.call_args_list]
            self.assertEqual(operations, ["verify", "verify" if status == "OK" else "verify_wrapped"])

    def test_quiz_restart_uses_bound_inline_quiz(self):
        from maacourse.layouts import FLOW

        nav = mock.Mock(content_layout=FLOW)
        nav.recover_app.return_value = ("home_frame", "home")
        nav.reopen_current_quiz.return_value = "second_quiz"
        with mock.patch("maacourse.tasks.answer_quiz",
                        side_effect=[QuizOverlapUnknown("gap")] * 4 + [(True, ())]) as answer:
            result = TaskManager.quiz_attempts(None, nav, "1.2", "reference", None, QuizProgress(),
                                               retrying=False, durable=True)
        self.assertEqual(result, (True, ()))
        nav.load_course_chapters.assert_called_once_with("home_frame", "home", retry=False)
        nav.reopen_current_quiz.assert_called_once_with(nav.load_course_chapters.return_value)
        nav.open_quiz.assert_not_called()
        self.assertEqual(answer.call_args.args[1], "second_quiz")

    def test_ime_commit_waits_for_two_exact_results_and_hides_with_same_token(self):
        device = MaaDevice.__new__(MaaDevice)
        device.controller = mock.Mock()
        package = "com.example.editor"
        focus = "35090bb4-8217-4cd6-9a12-edf9faa44dff"
        responses = iter(("OK", "NOT_VERIFIED", "OK", "OK", "OK"))
        calls = []

        def shell(command, *, timeout):
            calls.append(command)
            result = json.dumps({"protocol": 2, "status": next(responses)})
            job = mock.Mock(succeeded=True)
            job.get.return_value = f'Broadcast completed: result=-1, data="{result}"'
            return mock.Mock(wait=mock.Mock(return_value=job))

        device.controller.post_shell.side_effect = shell
        wait = mock.Mock()
        value = "中，English 123！"
        device.input_text(package, value, focus=focus, backend="ime", wait=wait)
        device.hide_text_keyboard(package, focus)
        self.assertEqual(wait.call_args_list, [mock.call(0.35), mock.call(0.45), mock.call(0.35)])
        self.assertEqual(len(calls), 5)
        self.assertIn(f"--es operation commit --es focus {focus}", calls[0])
        self.assertTrue(all(f"--es operation verify --es focus {focus}" in call for call in calls[1:4]))
        self.assertTrue(all(call.endswith(b64encode(value.encode()).decode()) for call in calls[:4]))
        self.assertTrue(calls[-1].endswith(f"--es operation hide --es focus {focus}"))

    def test_applied_choice_is_confirmed_on_a_fresh_screenshot(self):
        nav = mock.Mock()
        frame = self.make_frame()
        marked = frame.copy()
        self.add_choice(frame, 87, 655)
        self.add_choice(marked, 87, 655, selected=True)
        nav.capture.side_effect = [frame, marked]
        nav.same_list.return_value = True
        target = Choice(86, 315, False)
        result = apply_answers(nav, frame, frame, 0, 340, (0.19, 0.27, 0.75, 0.73), {target: 1})
        self.assertIs(result, marked)
        self.assertEqual(nav.tap.call_args.args[0].center, (86, 655))

    def test_rejects_stale_frame_before_tapping(self):
        nav = mock.Mock()
        nav.capture.return_value = self.make_frame()
        nav.same_list.return_value = False
        frame = self.make_frame()
        with self.assertRaisesRegex(QuizReviewRequired, "画面发生变化"):
            apply_answers(nav, frame, frame, 0, 340, (0.19, 0.27, 0.75, 0.73), {Choice(86, 315, False): 1})
        nav.tap.assert_not_called()

    def test_already_completed_page_never_calls_ai_or_taps(self):
        nav = mock.Mock()
        frame = self.make_frame()
        with mock.patch("maacourse.quiz.seek_quiz", return_value=frame), \
                mock.patch("maacourse.quiz.analyze_image") as analyze:
            self.assertEqual(answer_quiz(nav, frame, mock.Mock()), (True, ()))
        analyze.assert_not_called()
        nav.tap.assert_not_called()

    def test_automatic_parse_requires_explicit_false_without_changing_manual_mode(self):
        payload = {"question_type": "单选题", "question": "practice", "answer": ["A"]}
        self.assertTrue(AnalysisResult.parse(json.dumps(payload), quiz=True).needs_review)
        payload["needs_review"] = False
        self.assertFalse(AnalysisResult.parse(json.dumps(payload), quiz=True).needs_review)
        self.assertTrue(AnalysisResult.parse(json.dumps(payload)).needs_review)
