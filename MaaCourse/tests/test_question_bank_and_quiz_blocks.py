"""Comprehensive tests for local/OCS question bank, multi-question auto-save fix,
composable quiz building blocks, and GUI/report integration."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PySide6.QtWidgets import QApplication, QWidget

from maacourse.ai import AnalysisResult
from maacourse.device import CourseError, Match
from maacourse.pipeline_runner import PipelineRunner
from maacourse.pipeline_schema import make_blank_pipeline, make_edge, make_node, validate_pipeline
from maacourse.question_bank import (
    OCSConfigStore,
    QuestionBankResolver,
    QuestionBankStore,
    extract_ocs_answer,
    normalize_judge_bool,
    normalize_stem,
    query_ocs_wrapper,
    resolve_answer_for_live_options,
    validate_ocs_wrappers,
)
from maacourse.quiz import QuizProgress, submit_quiz
from maacourse.quiz_tree import try_answer_quiz_via_tree
from maacourse.report import build_run_report
from maacourse.tasks import TaskManager, TaskStore
from maacourse.ui_tree import UITreeProvider, parse_ui_tree
from src.core.pipeline_store import PipelineStore
from src.core.settings import Settings
from src.gui.dialogs.pipeline_editor import PipelineEditor
from src.gui.dialogs.run_report import RunReportDialog
from src.gui.pages.question_bank import (
    ImportBankDialog,
    MissedQuestionsDialog,
    OCSConfigDialog,
    QuestionBankPage,
)
from src.gui.worker import Jobs


def _ensure_qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _FakeHTTPResponse:
    def __init__(self, payload: dict | str, status: int = 200):
        raw = json.dumps(payload, ensure_ascii=False) if isinstance(payload, dict) else payload
        self._buf = io.BytesIO(raw.encode("utf-8"))
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class QuestionBankCoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = Path(self.temp.name)
        self.store = QuestionBankStore(self.runtime)

    def test_normalization_and_judge_tokens(self):
        self.assertEqual(
            normalize_stem("1. （单选题）中国的首都是哪里？"),
            normalize_stem("第 1 题：中国的首都是哪里?"),
        )
        self.assertEqual(normalize_stem("  [多选] Python   支持  面向 对象！ "), normalize_stem("python支持面向对象"))
        for token in ("对", "正确", "T", "true", "√", "是"):
            self.assertIs(normalize_judge_bool(token), True, token)
        for token in ("错", "错误", "F", "false", "×", "否"):
            self.assertIs(normalize_judge_bool(token), False, token)
        self.assertIsNone(normalize_judge_bool("不确定"))

    def test_crud_soft_delete_restore_and_kind_isolation(self):
        rec = self.store.add(
            kind="single",
            stem="中国的首都是？",
            options=["上海", "北京", "广州", "深圳"],
            answer="B",
            status="verified",
            course_key="course_a",
        )
        self.assertEqual(rec["answer"], ["B"])
        self.assertEqual(rec["status"], "verified")

        # Kind isolation: single entry must NOT match multiple
        self.assertFalse(self.store.match_local(stem="中国的首都是？", kind="multiple", course_key="course_a").matched)
        exact = self.store.match_local(stem="1. 中国的首都是?", kind="single", course_key="course_a")
        self.assertTrue(exact.matched)
        self.assertEqual(exact.level, "exact")

        # Update + disable excludes from matching
        updated = self.store.update(rec["id"], explanation="北京是中华人民共和国首都")
        self.assertEqual(updated["explanation"], "北京是中华人民共和国首都")
        self.store.set_enabled(rec["id"], False)
        self.assertFalse(self.store.match_local(stem="中国的首都是？", kind="single").matched)
        self.store.set_enabled(rec["id"], True)

        # Soft delete hides from list & matching, restore brings back
        self.assertTrue(self.store.soft_delete(rec["id"]))
        self.assertEqual(self.store.list_questions(), [])
        self.assertFalse(self.store.match_local(stem="中国的首都是？", kind="single").matched)
        self.assertTrue(self.store.restore(rec["id"]))
        self.assertEqual(len(self.store.list_questions()), 1)

    def test_shuffled_option_resolution_and_blank_count_guard(self):
        # Bank has A=苹果, B=香蕉 with answer A
        # Live quiz shuffled options to A=香蕉, B=苹果 -> must resolve to ("B",)
        resolved, err = resolve_answer_for_live_options(
            kind="single",
            bank_answer=["A"],
            bank_options=["A. 苹果", "B. 香蕉"],
            live_options=["A. 香蕉", "B. 苹果"],
            available_letters=("A", "B"),
        )
        self.assertEqual(err, "")
        self.assertEqual(resolved, ("B",))

        # Multiple choice with shuffled options: bank A#C (红、蓝) -> live B=红, D=蓝
        resolved_multi, err = resolve_answer_for_live_options(
            kind="multiple",
            bank_answer=["A", "C"],
            bank_options=["红", "绿", "蓝", "黄"],
            live_options=["黄", "红", "绿", "蓝"],
            available_letters=("A", "B", "C", "D"),
        )
        self.assertEqual(err, "")
        self.assertEqual(resolved_multi, ("B", "D"))

        # Judge question maps text answer to live A/B letter
        resolved_judge, err = resolve_answer_for_live_options(
            kind="judge",
            bank_answer=["正确"],
            bank_options=[],
            live_options=["A. 错误", "B. 正确"],
            available_letters=("A", "B"),
        )
        self.assertEqual(err, "")
        self.assertEqual(resolved_judge, ("B",))

        # Blank count mismatch must reject
        bad_blank, bad_err = resolve_answer_for_live_options(
            kind="blank",
            bank_answer=["H2O"],
            bank_options=[],
            live_options=[],
            expected_blanks=2,
        )
        self.assertIsNone(bad_blank)
        self.assertTrue(bad_err)
        ok_blank, ok_err = resolve_answer_for_live_options(
            kind="blank",
            bank_answer=["H2O", "O2"],
            bank_options=[],
            live_options=[],
            expected_blanks=2,
        )
        self.assertEqual(ok_err, "")
        self.assertEqual(ok_blank, ("H2O", "O2"))

    def test_multi_answer_conflict_triggers_manual_review(self):
        self.store.add(kind="single", stem="Python 的创始人是谁？", options=["Guido", "Linus"], answer="A", status="verified")
        self.store.add(kind="single", stem="Python 的创始人是谁？", options=["Guido", "Linus"], answer="B", status="pending")
        resolver = QuestionBankResolver(self.runtime, use_local=True, use_ocs=False)
        res, match = resolver.resolve(
            stem="Python 的创始人是谁？",
            kind="单选题",
            live_options=["Guido", "Linus"],
            available_letters=("A", "B"),
            task_id="t1",
        )
        self.assertIsNotNone(res)
        self.assertTrue(match.conflict)
        self.assertTrue(res.needs_review)

    def test_import_duplicates_within_one_batch(self):
        first = {"kind": "single", "stem": "首都是哪里？", "answer": "A"}
        second = dict(first, stem="1. 首都是哪里？", answer="B")
        result = self.store.import_records([first, second], duplicate_policy="update")
        self.assertEqual(result, {"added": 1, "updated": 1, "skipped": 0})
        record = self.store.list_questions()[0]
        self.assertEqual(record["answer"], ["B"])
        self.store.set_enabled(record["id"], False)
        self.assertEqual(len(self.store.find_duplicates(first["stem"], "single")), 1)
        self.store.soft_delete(record["id"])
        self.assertEqual(self.store.import_records([first, second])["skipped"], 1)

    def test_event_summary_filters_and_hit_precedence(self):
        self.store.record_event(task_id="a", match_level="fuzzy", source="local")
        self.store.record_event(task_id="a", match_level="fuzzy", source="ocs")
        self.store.record_event(task_id="a", match_level="miss", source="ocs", conflict=True)
        self.store.record_event(task_id="b", match_level="exact", source="local")
        self.assertEqual(self.store.task_bank_summary()["total"], 4)
        self.assertFalse(any(self.store.task_bank_summary([]).values()))
        self.assertEqual(
            self.store.task_bank_summary(["a", "a", ""]),
            {"total": 3, "local_hits": 1, "ocs_hits": 1, "fuzzy_hits": 1, "conflicts": 1, "misses": 1},
        )

    def test_import_export_csv_json_ocs_and_performance(self):
        # CSV with A/B/C/D columns + 1 invalid line (empty answer)
        csv_path = self.runtime / "sample.csv"
        csv_path.write_text(
            "题型,题干,A,B,C,D,答案,解析\n"
            "单选题,地球是太阳系第几颗行星？,第一,第二,第三,第四,C,水金地火\n"
            "判断题,太阳从东边升起,,,,,对,\n"
            "单选题,缺少答案的坏行,A1,B1,,,\n",
            encoding="utf-8-sig",
        )
        records, errors = QuestionBankStore.parse_import_file(csv_path)
        self.assertEqual(len(records), 2)
        self.assertEqual(len(errors), 1)
        summary = self.store.import_records(records, duplicate_policy="skip")
        self.assertEqual(summary["added"], 2)

        # Duplicate skip vs update
        summary_skip = self.store.import_records(records, duplicate_policy="skip")
        self.assertEqual(summary_skip["skipped"], 2)
        records[0]["explanation"] = "更新后的解析"
        summary_upd = self.store.import_records([records[0]], duplicate_policy="update")
        self.assertEqual(summary_upd["updated"], 1)

        # OCS JSON import (title/type/options/answer with # separator)
        ocs_path = self.runtime / "ocs.json"
        ocs_path.write_text(
            json.dumps(
                [
                    {
                        "title": "以下哪些是编程语言？",
                        "type": "multiple",
                        "options": "Python\nJava\nPhotoshop",
                        "answer": "Python#Java",
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        ocs_recs, ocs_errs = QuestionBankStore.parse_import_file(ocs_path)
        self.assertEqual(ocs_errs, [])
        self.assertEqual(len(ocs_recs), 1)
        self.assertEqual(ocs_recs[0]["kind"], "multiple")
        self.assertEqual(ocs_recs[0]["answer"], ["Python", "Java"])
        self.store.import_records(ocs_recs)

        # Export round-trip (OCS format + MaaCourse JSON + CSV)
        out_ocs = self.runtime / "export_ocs.json"
        out_csv = self.runtime / "export.csv"
        self.assertEqual(self.store.export_json(out_ocs, ocs_format=True), out_ocs)
        self.assertEqual(self.store.export_csv(out_csv), out_csv)
        exported_ocs = json.loads(out_ocs.read_text(encoding="utf-8"))
        self.assertEqual(len(exported_ocs), 3)
        self.assertTrue(all("title" in row and "answer" in row for row in exported_ocs))

        # Performance sanity: 1,000 records imported & exact/fuzzy matched fast
        bulk = [
            {
                "kind": "single",
                "stem": f"计算机网络第 {i} 道测试题目关于 TCP 协议握手过程",
                "options": ["选项一", "选项二", "选项三", "选项四"],
                "answer": ["A"],
            }
            for i in range(1000)
        ]
        t0 = perf_counter()
        self.store.import_records(bulk, duplicate_policy="keep")
        t1 = perf_counter()
        self.assertLess(t1 - t0, 5.0)
        t2 = perf_counter()
        hit = self.store.match_local(stem="计算机网络第 777 道测试题目关于 TCP 协议握手过程", kind="single")
        t3 = perf_counter()
        self.assertTrue(hit.matched)
        self.assertLess(t3 - t2, 0.1)


class OCSAdapterAndResolverTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = Path(self.temp.name)
        self.store = QuestionBankStore(self.runtime)
        self.ocs_cfg = OCSConfigStore(self.runtime)

    def test_validate_and_extract_ocs_answer_without_eval(self):
        valid = validate_ocs_wrappers(
            json.dumps(
                [
                    {
                        "name": "测试题库",
                        "url": "https://quiz.example.com/api/search",
                        "method": "post",
                        "contentType": "json",
                        "data": {"title": "${title}", "type": "${type}"},
                        "handler": "return (res) => res.code === 1 ? [res.data.question, res.data.answer] : undefined",
                    }
                ]
            )
        )
        self.assertEqual(len(valid), 1)
        with self.assertRaises(CourseError):
            validate_ocs_wrappers(json.dumps([{"name": "坏地址", "url": "javascript:alert(1)"}]))

        ans = extract_ocs_answer(
            {"code": 1, "data": {"question": "水的化学式", "answer": "H2O"}},
            handler_hint="return (res) => res.code === 1 ? [res.data.question, res.data.answer] : undefined",
        )
        self.assertEqual(ans, ["H2O"])
        self.assertEqual(extract_ocs_answer({"code": 0, "msg": "not found"}), [])

    def test_query_ocs_wrapper_and_resolver_auto_cache(self):
        wrapper = {
            "name": "MockOCS",
            "url": "https://quiz.example.com/query",
            "method": "post",
            "contentType": "json",
            "data": {"q": "${title}", "t": "${type}", "opts": "${options}"},
            "handler": "return (res) => res.code === 1 ? [res.data.q, res.data.ans] : undefined",
        }
        self.ocs_cfg.save(enabled=True, auto_cache=True, wrappers=[wrapper])

        captured_reqs = []

        def fake_urlopen(req, timeout=8.0):
            captured_reqs.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _FakeHTTPResponse({"code": 1, "data": {"q": "光速约为每秒多少万千米？", "ans": "30万千米"}})

        with mock.patch("maacourse.question_bank.urlopen", side_effect=fake_urlopen):
            raw, err = query_ocs_wrapper(wrapper, title="光速约为每秒多少万千米？", kind="single", options=["10万千米", "30万千米"])
            self.assertEqual(err, "")
            self.assertEqual(raw, ["30万千米"])
            self.assertEqual(captured_reqs[0][1]["t"], "single")

            resolver = QuestionBankResolver(self.runtime, use_local=True, use_ocs=True)
            res1, m1 = resolver.resolve(
                stem="光速约为每秒多少万千米？",
                kind="单选题",
                live_options=["A. 10万千米", "B. 30万千米"],
                available_letters=("A", "B"),
                task_id="task-ocs",
                course_name="大学物理",
                chapter="1.1",
                question_number=1,
            )
            self.assertIsNotNone(res1)
            self.assertEqual(res1.answer, ("B",))
            self.assertEqual(m1.source, "ocs")

            # Second query hits local SQLite auto-cache without calling OCS again!
            calls_before = len(captured_reqs)
            res2, m2 = resolver.resolve(
                stem="光速约为每秒多少万千米？",
                kind="单选题",
                live_options=["A. 30万千米", "B. 10万千米"],
                available_letters=("A", "B"),
                task_id="task-ocs",
                question_number=2,
            )
            self.assertEqual(len(captured_reqs), calls_before)
            self.assertIsNotNone(res2)
            self.assertEqual(m2.source, "local_bank")
            # Even with shuffled options on second query, auto-cached options resolve to A!
            self.assertEqual(res2.answer, ("A",))

            # Miss is recorded in recent_missed and task_bank_summary
            with mock.patch("maacourse.question_bank.urlopen", return_value=_FakeHTTPResponse({"code": 0})):
                res3, m3 = resolver.resolve(
                    stem="一道完全不存在的题目",
                    kind="单选题",
                    live_options=["甲", "乙"],
                    available_letters=("A", "B"),
                    task_id="task-ocs",
                    course_name="大学物理",
                    chapter="1.1",
                    question_number=3,
                )
            self.assertIsNone(res3)
            self.assertEqual(m3.level, "miss")
            summary = self.store.task_bank_summary(["task-ocs"])
            self.assertEqual(summary["total"], 3)
            self.assertEqual(summary["ocs_hits"], 1)
            self.assertEqual(summary["local_hits"], 1)
            self.assertEqual(summary["misses"], 1)
            missed = self.store.recent_missed()
            self.assertEqual(len(missed), 1)
            self.assertEqual(missed[0]["stem"], "一道完全不存在的题目")


class MultiQuestionAutoSaveAndSubmitTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = Path(self.temp.name)
        self.store = QuestionBankStore(self.runtime)
        self.store.add(kind="single", stem="中国的首都是？", options=["上海", "北京"], answer="B", status="verified")
        self.store.add(kind="judge", stem="1加1等于2", options=[], answer="对", status="verified")
        self.store.add(kind="single", stem="水的化学式是？", options=["H2O", "CO2"], answer="A", status="verified")

    @staticmethod
    def _make_viewport_xml(q_index: int, selected: set[tuple[int, str]], with_footer: bool = False) -> str:
        # Three single-viewport snapshots mimicking an Android WebView that only exposes visible questions!
        def opt(qn: int, letter: str, text: str, y1: int, y2: int) -> str:
            sel = "true" if (qn, letter) in selected else "false"
            return (
                f'<node package="com.chaoxing.mobile" class="android.view.View" '
                f'text="{letter}. {text}" clickable="true" selected="{sel}" checked="{sel}" '
                f'bounds="[60,{y1}][660,{y2}]"/>'
            )

        if q_index == 0:
            body = (
                '<node package="com.chaoxing.mobile" class="android.view.View" text="1 【单选题】 中国的首都是？" bounds="[40,220][680,290]"/>'
                + opt(1, "A", "上海", 310, 390)
                + opt(1, "B", "北京", 410, 490)
            )
        elif q_index == 1:
            body = (
                '<node package="com.chaoxing.mobile" class="android.view.View" text="2 【判断题】 1加1等于2" bounds="[40,220][680,290]"/>'
                + opt(2, "A", "对", 310, 390)
                + opt(2, "B", "错", 410, 490)
            )
        else:
            body = (
                '<node package="com.chaoxing.mobile" class="android.view.View" text="3 【单选题】 水的化学式是？" bounds="[40,220][680,290]"/>'
                + opt(3, "A", "H2O", 310, 390)
                + opt(3, "B", "CO2", 410, 490)
            )
        footer = ""
        if with_footer:
            footer = (
                '<node package="com.chaoxing.mobile" class="android.widget.Button" text="保存" clickable="true" bounds="[80,980][320,1080]"/>'
                '<node package="com.chaoxing.mobile" class="android.widget.Button" text="提交" clickable="true" bounds="[400,980][640,1080]"/>'
            )
        return (
            '<hierarchy>'
            '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,100][720,1280]">'
            '<node package="com.chaoxing.mobile" class="android.view.View" text="章节测验" bounds="[40,120][300,190]"/>'
            f"{body}{footer}"
            '</node>'
            '</hierarchy>'
        )

    def _make_multi_q_nav(self):
        state = {"page": 0, "selected": set(), "reports": [], "taps": []}
        frames = [np.full((1280, 720, 3), fill_value=20 + i * 60, dtype=np.uint8) for i in range(3)]

        def current_snap(force=False, container="quiz"):
            xml = self._make_viewport_xml(state["page"], state["selected"], with_footer=(state["page"] == 2))
            return parse_ui_tree(xml, size=(720, 1280))

        class _FakeProvider(UITreeProvider):
            def __init__(self):
                pass

            def snapshot(self, container="quiz", force=False):
                return current_snap(force=force, container=container)

        def click(point):
            x, y = point
            state["taps"].append((state["page"], x, y))
            q_num = state["page"] + 1
            if 300 <= y <= 400:
                state["selected"].add((q_num, "A"))
            elif 400 < y <= 500:
                state["selected"].add((q_num, "B"))

        def scroll(_frame, *, start=0.82, end=0.34, settle=0.5):
            if start > end and state["page"] < 2:
                state["page"] += 1
            elif start < end and state["page"] > 0:
                state["page"] -= 1
            return frames[state["page"]]

        nav = SimpleNamespace(
            app_package="com.chaoxing.mobile",
            ui_tree=_FakeProvider(),
            quiz_heading=None,
            active_chapter="1.1",
            reopen_current_quiz=mock.Mock(),
            return_to_chapters=mock.Mock(),
            find_chapter=mock.Mock(),
            load_chapter=mock.Mock(),
            show_quiz=mock.Mock(),
            refresh_ui_tree=current_snap,
            capture=lambda: frames[state["page"]],
            click=click,
            tap=mock.Mock(),
            scroll=scroll,
            same_list=lambda a, b, area=None: bool(np.array_equal(a, b)),
            pause=lambda _s=0: None,
            check_cancelled=lambda: None,
            ready=lambda: None,
            report=lambda msg: state["reports"].append(msg),
            common_best=lambda frame, name, **kw: Match((80, 980, 240, 100), 1.0)
            if (name in ("quiz_save", "quiz_submit") and np.array_equal(frame, frames[2]))
            else None,
            common_matches=lambda frame, name, **kw: (),
            ocr_text=lambda _frame, _area=None: "",
            ocr_lines=lambda _frame, _area=None: (),
        )
        return nav, frames[0], state

    def test_multi_question_dynamic_discovery_and_in_place_save_no_loop(self):
        nav, ref_frame, state = self._make_multi_q_nav()
        resolver = QuestionBankResolver(self.runtime, use_local=True, use_ocs=False)
        progress = QuizProgress(reference=ref_frame)

        with mock.patch("maacourse.quiz.same_quiz", return_value=True), \
                mock.patch("maacourse.quiz.quiz_body", return_value=120), \
                mock.patch("maacourse.quiz.save_quiz_draft") as save_mock, \
                mock.patch("maacourse.quiz_tree.analyze_text_batch") as ai_mock:
            result = try_answer_quiz_via_tree(
                nav,
                ref_frame,
                settings=None,
                progress=progress,
                automatic=lambda: True,
                bank=resolver,
                use_ai=False,
                post_action="save_draft",
                reopen_after_save=False,
            )

        self.assertEqual(result, (False, ()))
        # All 3 questions discovered dynamically across scroll viewports and solved from bank!
        self.assertEqual([q.number for q in progress.questions], [1, 2, 3])
        self.assertEqual(progress.verified, {1, 2, 3})
        self.assertEqual(state["selected"], {(1, "B"), (2, "A"), (3, "A")})
        # Zero AI calls made!
        ai_mock.assert_not_called()
        # Draft saved ONCE in place; NEVER exited/re-entered chapter!
        save_mock.assert_called_once_with(nav, ref_frame)
        nav.reopen_current_quiz.assert_not_called()
        nav.return_to_chapters.assert_not_called()
        nav.load_chapter.assert_not_called()

    def test_post_action_submit_calls_submit_quiz_and_completes(self):
        nav, ref_frame, _state = self._make_multi_q_nav()
        resolver = QuestionBankResolver(self.runtime, use_local=True, use_ocs=False)
        progress = QuizProgress(reference=ref_frame)

        with mock.patch("maacourse.quiz.same_quiz", return_value=True), \
                mock.patch("maacourse.quiz.quiz_body", return_value=120), \
                mock.patch("maacourse.quiz.save_quiz_draft") as save_mock, \
                mock.patch("maacourse.quiz.submit_quiz") as submit_mock:
            result = try_answer_quiz_via_tree(
                nav,
                ref_frame,
                settings=None,
                progress=progress,
                automatic=lambda: True,
                bank=resolver,
                use_ai=False,
                post_action="submit",
            )

        self.assertEqual(result, (True, ()))
        submit_mock.assert_called_once_with(nav, ref_frame, verify_finished=True)
        save_mock.assert_not_called()

    def test_submit_quiz_handles_confirm_dialog_and_verifies_finished(self):
        frame = np.zeros((1000, 500, 3), dtype=np.uint8)
        finished = {"done": False, "clicks": []}

        def click(pt):
            finished["clicks"].append(pt)
            if len(finished["clicks"]) >= 2:
                finished["done"] = True

        def fake_wait_for(pred, _msg, _timeout, interval=0.3):
            res = pred(frame)
            if res is None:
                raise AssertionError("wait_for predicate returned None")
            return frame, res

        def fake_recognize(_image, _rtype, _param, _desc):
            if finished["done"]:
                return [SimpleNamespace(text="提交成功", box=(180, 480, 140, 40))]
            return [
                SimpleNamespace(text="确认提交测验？", box=(140, 420, 220, 40)),
                SimpleNamespace(text="确认提交", box=(200, 520, 120, 40)),
            ]

        nav = SimpleNamespace(
            device=SimpleNamespace(recognize=fake_recognize),
            capture=lambda: frame,
            click=click,
            tap=mock.Mock(),
            wait_for=fake_wait_for,
            pause=lambda _s=0: None,
            check_cancelled=lambda: None,
            report=mock.Mock(),
            scroll=lambda f, **kw: f,
            scan_list=lambda f, pred, **kw: f if pred(f) is not None else None,
            same_list=lambda _a, _b, _area=None: True,
            common_best=lambda _f, name, **kw: Match((300, 900, 120, 60), 1.0)
            if name == "quiz_submit"
            else (Match((80, 900, 120, 60), 1.0) if name == "quiz_save" else None),
            common_matches=lambda _f, _name, **kw: (),
        )
        with mock.patch("maacourse.quiz.same_quiz", return_value=True), \
                mock.patch("maacourse.quiz.quiz_body", return_value=120), \
                mock.patch("maacourse.quiz.quiz_footer", return_value=Match((300, 900, 120, 60), 1.0)), \
                mock.patch("maacourse.quiz.quiz_status", side_effect=lambda _n, _f, name: name == "quiz_finished" and finished["done"]):
            submit_quiz(nav, frame, verify_finished=True)

        # Click 1: submit button; Click 2: confirm dialog button -> finished!
        self.assertEqual(len(finished["clicks"]), 2)
        self.assertTrue(finished["done"])


class PipelineQuizBuildingBlocksTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = Path(self.temp.name)
        self.task_store = TaskStore(self.runtime / "tasks.sqlite3")

    def _build_quiz_graph(self, *, only_when_complete: bool = True) -> dict:
        doc = make_blank_pipeline("可组合测验积木")
        n_loc = make_node("locate_quiz", node_id="loc", params={"chapter": "2.1"})
        n_fill = make_node("fill_quiz", node_id="fill", params={"use_bank": True, "use_ocs": False, "use_ai": False})
        n_sub = make_node("submit_quiz", node_id="sub", params={"only_when_complete": only_when_complete})
        n_save = make_node("save_quiz_draft", node_id="save", params={"reopen_verify": False})
        doc["nodes"].extend([n_loc, n_fill, n_sub, n_save])
        doc["edges"] = [
            make_edge("start", "loc", "next"),
            make_edge("loc", "fill", "next"),
            make_edge("fill", "sub", "next"),
            make_edge("fill", "save", "on_error"),
            make_edge("sub", "end", "next"),
            make_edge("sub", "save", "on_error"),
            make_edge("save", "end", "next"),
        ]
        return validate_pipeline(doc, check_images=False)

    def _make_pipeline_nav(self):
        frame = np.zeros((80, 80, 3), dtype=np.uint8)
        return SimpleNamespace(
            capture=lambda: frame,
            pause=lambda _s=0: None,
            check_cancelled=lambda: None,
            report=mock.Mock(),
            record_learning_task=mock.Mock(),
            prepare_pipeline_chapter=lambda _f: "2.1",
            common_matches=lambda _f, name: (Match((10, 10, 20, 20), 1.0),) if name == "quiz_form_start" else (),
            common_best=lambda _f, name: None,
            course={"name": "测试课程"},
            course_path="course_1",
            quiz_heading=None,
            reopen_current_quiz=mock.Mock(),
        )

    def test_complete_quiz_flows_fill_to_submit(self):
        doc = self._build_quiz_graph()
        nav = self._make_pipeline_nav()
        manager = TaskManager.__new__(TaskManager)
        manager.store = self.task_store
        manager.options = lambda: {"question_bank_enabled": True, "ocs_bank_enabled": False, "ai_enabled": False}
        control = mock.Mock()

        def fake_answer(_nav, _frame, _settings, *, progress, **kwargs):
            progress.questions = [SimpleNamespace(number=1)]
            progress.dirty = True
            return False, ()

        with mock.patch("maacourse.tasks.same_quiz", return_value=True), \
                mock.patch("maacourse.tasks.quiz_status", return_value=False), \
                mock.patch("maacourse.tasks.answer_quiz", side_effect=fake_answer), \
                mock.patch("maacourse.tasks.submit_quiz") as submit_mock, \
                mock.patch("maacourse.tasks.save_quiz_draft") as save_mock:
            runner = PipelineRunner(
                nav,
                doc,
                pipeline_quiz=lambda step, sel: manager.run_pipeline_quiz(nav, control, "t1", step, sel),
            )
            summary = runner.run()

        self.assertEqual(summary["status"], "completed")
        self.assertEqual(runner.ctx.executed_nodes, ["start", "loc", "fill", "sub", "end"])
        submit_mock.assert_called_once()
        save_mock.assert_not_called()

    def test_incomplete_quiz_routes_fill_on_error_to_save_draft_without_reopen(self):
        doc = self._build_quiz_graph()
        nav = self._make_pipeline_nav()
        manager = TaskManager.__new__(TaskManager)
        manager.store = self.task_store
        manager.options = lambda: {"question_bank_enabled": True, "ocs_bank_enabled": False, "ai_enabled": False}
        control = mock.Mock()

        def fake_answer(_nav, _frame, _settings, *, progress, **kwargs):
            progress.questions = [SimpleNamespace(number=1), SimpleNamespace(number=2)]
            progress.dirty = True
            return False, (2,)

        with mock.patch("maacourse.tasks.same_quiz", return_value=True), \
                mock.patch("maacourse.tasks.quiz_status", return_value=False), \
                mock.patch("maacourse.tasks.answer_quiz", side_effect=fake_answer), \
                mock.patch("maacourse.tasks.submit_quiz") as submit_mock, \
                mock.patch("maacourse.tasks.save_quiz_draft") as save_mock:
            runner = PipelineRunner(
                nav,
                doc,
                pipeline_quiz=lambda step, sel: manager.run_pipeline_quiz(nav, control, "t2", step, sel),
            )
            summary = runner.run()

        self.assertEqual(summary["status"], "completed")
        self.assertEqual(runner.ctx.executed_nodes, ["start", "loc", "fill", "save", "end"])
        save_mock.assert_called_once()
        submit_mock.assert_not_called()
        nav.reopen_current_quiz.assert_not_called()

    def test_submit_quiz_only_when_complete_guard_routes_to_save_draft(self):
        doc = make_blank_pipeline("提交保底")
        n_loc = make_node("locate_quiz", node_id="loc", params={"chapter": "2.1"})
        n_prep = make_node("prepare_quiz", node_id="prep")
        n_sub = make_node("submit_quiz", node_id="sub", params={"only_when_complete": True})
        n_save = make_node("save_quiz_draft", node_id="save")
        doc["nodes"].extend([n_loc, n_prep, n_sub, n_save])
        doc["edges"] = [
            make_edge("start", "loc", "next"),
            make_edge("loc", "prep", "next"),
            make_edge("prep", "sub", "next"),
            make_edge("sub", "end", "next"),
            make_edge("sub", "save", "on_error"),
            make_edge("save", "end", "next"),
        ]
        nav = self._make_pipeline_nav()
        manager = TaskManager.__new__(TaskManager)
        manager.store = self.task_store
        manager.options = lambda: {"question_bank_enabled": True, "ocs_bank_enabled": False, "ai_enabled": False}
        control = mock.Mock()

        with mock.patch("maacourse.tasks.same_quiz", return_value=True), \
                mock.patch("maacourse.tasks.quiz_status", return_value=False), \
                mock.patch("maacourse.tasks.answer_quiz", return_value=(False, (3,))), \
                mock.patch("maacourse.tasks.submit_quiz") as submit_mock, \
                mock.patch("maacourse.tasks.save_quiz_draft") as save_mock:
            runner = PipelineRunner(
                nav,
                doc,
                pipeline_quiz=lambda step, sel: manager.run_pipeline_quiz(nav, control, "t3", step, sel),
            )
            summary = runner.run()

        self.assertEqual(summary["status"], "completed")
        self.assertEqual(runner.ctx.executed_nodes, ["start", "loc", "prep", "sub", "save", "end"])
        submit_mock.assert_not_called()
        save_mock.assert_called_once()


class QuestionBankGuiAndReportTests(unittest.TestCase):
    def setUp(self):
        self.app = _ensure_qapp()
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = Path(self.temp.name)
        self.settings = Settings(self.runtime)
        self.store = QuestionBankStore(self.runtime)

    def _make_fake_window(self):
        fake = SimpleNamespace(
            settings=self.settings,
            pipelines=PipelineStore(self.runtime),
            devices=SimpleNamespace(adb=lambda: None, current=lambda: None),
            jobs=None,
            save_settings=lambda **kw: self.settings.update(**kw),
            current_course_name=lambda: "测试课程",
            current_course_path=lambda: None,
        )
        return fake

    def test_question_bank_page_and_dialogs_offscreen(self):
        win = self._make_fake_window()
        page = QuestionBankPage(win)
        self.addCleanup(page.deleteLater)

        # Add a question via editor controls
        page.new_question()
        page.stem_edit.setPlainText("软件工程瀑布模型的第一阶段是？")
        page.options_edit.setPlainText("A. 需求分析\nB. 编码实现")
        page.answer_edit.setText("A")
        page.save_question()
        self.assertEqual(len(self.store.list_questions()), 1)

        # Search filter works
        page.search.setText("瀑布模型")
        self.assertEqual(page.tree.topLevelItemCount(), 1)
        page.search.setText("不存在的关键词")
        self.assertEqual(page.tree.topLevelItemCount(), 0)
        page.search.clear()

        # Import dialog preview + confirm
        imp_file = self.runtime / "imp.json"
        imp_file.write_text(
            json.dumps([{"title": "HTTP 默认端口是？", "type": "single", "options": "80\n443", "answer": "80"}], ensure_ascii=False),
            encoding="utf-8",
        )
        imp_dlg = ImportBankDialog(self.store, imp_file, page)
        self.addCleanup(imp_dlg.deleteLater)
        self.assertEqual(len(imp_dlg.records), 1)
        imp_dlg._confirm()
        self.assertEqual(imp_dlg.summary["added"], 1)

        # OCS config dialog validation + save
        ocs_store = OCSConfigStore(self.runtime)
        ocs_dlg = OCSConfigDialog(win, ocs_store, parent=page)
        self.addCleanup(ocs_dlg.deleteLater)
        ocs_dlg._fill_example()
        ocs_dlg._save()
        self.assertEqual(len(ocs_store.load()["wrappers"]), 1)

        # Missed questions dialog quick-add
        self.store.record_event(
            task_id="t9",
            course_name="软件工程",
            chapter="1.1",
            question_number=2,
            kind="single",
            stem="敏捷宣言强调什么？",
            options=["个体与互动", "繁琐流程"],
            match_level="miss",
            source="miss",
        )
        missed_dlg = MissedQuestionsDialog(self.store, page)
        self.addCleanup(missed_dlg.deleteLater)
        self.assertEqual(missed_dlg.tree.topLevelItemCount(), 1)
        missed_dlg.tree.setCurrentItem(missed_dlg.tree.topLevelItem(0))
        missed_dlg.ans_edit.setText("个体与互动")
        missed_dlg._add_current()
        self.assertEqual(len(self.store.list_questions(keyword="敏捷宣言")), 1)

    def test_pipeline_editor_inspector_for_quiz_blocks(self):
        parent = QWidget()
        self.addCleanup(parent.deleteLater)
        parent.settings = self.settings
        parent.pipelines = PipelineStore(self.runtime)
        parent.devices = SimpleNamespace(adb=lambda: None, current=None)
        parent.task_active = lambda: False
        parent.jobs = Jobs(parent)
        parent.save_settings = lambda **kw: self.settings.update(**kw)
        parent.current_course_name = lambda: "测试课程"
        parent.current_course_path = lambda: None
        editor = PipelineEditor(parent)
        self.addCleanup(editor.deleteLater)
        for ntype in ("fill_quiz", "save_quiz_draft", "submit_quiz", "auto_quiz"):
            node = make_node(ntype)
            editor._on_node_selected(node)
            self.assertEqual(editor.selected_node, node)

    def test_run_report_includes_question_bank_summary(self):
        task_store = TaskStore(self.runtime / "tasks.sqlite3")
        task_id = task_store.enqueue(adb=None, serial="emu-1")
        self.store.record_event(
            task_id=task_id,
            course_name="软件工程",
            chapter="1.1",
            question_number=1,
            kind="single",
            stem="测试题一",
            options=["A", "B"],
            match_level="exact",
            source="local_bank",
            bank_answer=["A"],
        )
        self.store.record_event(
            task_id=task_id,
            course_name="软件工程",
            chapter="1.1",
            question_number=2,
            kind="single",
            stem="测试题二",
            options=["A", "B"],
            match_level="ocs",
            source="ocs",
            bank_answer=["B"],
        )
        report = build_run_report(task_store, run_ids=[task_id])
        self.assertIsNotNone(report.bank_summary)
        self.assertEqual(report.bank_summary["total"], 2)
        self.assertEqual(report.bank_summary["local_hits"], 1)
        self.assertEqual(report.bank_summary["ocs_hits"], 1)

        md = report.to_markdown()
        self.assertIn("题库命中", md)
        self.assertIn("本地 1", md)
        self.assertIn("OCS 1", md)

        fake_win = self._make_fake_window()
        fake_win.tasks = SimpleNamespace(store=task_store, interested=lambda: task_id)
        fake_win.history = None
        from PySide6.QtWidgets import QWidget
        parent = QWidget()
        self.addCleanup(parent.deleteLater)
        parent.tasks = fake_win.tasks
        parent.history = None
        parent.settings = self.settings
        dlg = RunReportDialog(parent)
        self.addCleanup(dlg.deleteLater)
        self.assertIn("题库命中 2/2", dlg.summary.text())


if __name__ == "__main__":
    unittest.main()
