"""Regression tests for P0 fixes across IME, quiz_tree, scanning, exceptions, reading, and control."""

from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maacourse.ai import AIRequestError, AISettings, AnalysisResult
from maacourse.chapter_scan import ChapterScan, read_only_scan_chapter
from maacourse.content_adapters import CONFIG_ADAPTER, run_config
from maacourse.control import Cancelled
from maacourse.device import AdbDisconnected, CourseError, MaaDevice, Match, TEXT_IME
from maacourse.environment import inspect_environment
from maacourse.flow_media import ContentBlock, ReadingTarget, _network_ok, chapter_viewports
from maacourse.layout_runtime import LayoutRuntime
from maacourse.layouts import DEFAULT_CONTENT_TYPES, FLOW, builtin_layout
from maacourse.navigation import CourseNavigation, HardStop, PageTimeout
from maacourse.page_preview import PageRecognizer
from maacourse.progress import ProgressHistory, ReviewRequired
from maacourse.quiz import QuizProgress, QuizScope, Question
from maacourse.quiz_tree import _footer_visible, try_answer_quiz_via_tree
from maacourse.reading import RUNGS, _wait_reader, run_reading
from maacourse.scroll_controller import gesture_intercepted, is_single_screen_snapshot, safe_scroll_gesture
from maacourse.session import LearningSession
from maacourse.tasks import TaskStore
from maacourse.ui_tree import UITreeProvider, parse_ui_tree
from maacourse.viewport import ScanBudget, ScanBudgetExceeded
from maacourse.windows_job import WindowsJob
from tests.test_environment import FakeDevice, _default_shell
from tests.test_quiz_tree_and_fuzzy import _blank_frame, _make_quiz_xml, _paint_selected_blue


class ImeProtocolAndDeviceTests(unittest.TestCase):
    def test_editor_lab_ime_supports_verify_wrapped_and_password_guard(self):
        source = (ROOT / "android" / "editor-lab" / "EditorLabIme.java").read_text(encoding="utf-8")
        self.assertIn('"verify_wrapped".equals(operation)', source)
        self.assertIn("pendingText == null", source)
        self.assertIn("isPasswordInput(editor)", source)

    def test_use_text_ime_persists_and_recovers_after_crash(self):
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            original = "com.example.ime/.SoftKeyboard"
            state = {"selected": original, "enabled": False}

            def make_device():
                device = MaaDevice.__new__(MaaDevice)
                device.address = "emu-crash-test"
                device._device_key = "bootkey123456"
                device.controller = mock.Mock()

                def shell(command, *, timeout):
                    if command == "settings get secure default_input_method":
                        out = state["selected"]
                    elif command == "ime list -a -s":
                        out = f"{original}\n{TEXT_IME}\n"
                    elif command == "ime list -s":
                        out = f"{original}\n{TEXT_IME}\n" if state["enabled"] else original
                    elif command == f"ime enable {TEXT_IME}":
                        state["enabled"] = True
                        out = ""
                    elif command == f"ime disable {TEXT_IME}":
                        state["enabled"] = False
                        out = ""
                    elif command.startswith("ime set "):
                        state["selected"] = command.removeprefix("ime set ").strip("'")
                        out = ""
                    else:
                        self.fail(f"Unexpected command: {command}")
                    job = mock.Mock(succeeded=True)
                    job.get.return_value = out
                    return mock.Mock(wait=mock.Mock(return_value=job))

                device.controller.post_shell.side_effect = shell
                return device

            with mock.patch("maacourse.device.RUNTIME", runtime):
                # Simulate worker dying mid-IME session so finally cannot restore keyboard.
                dev1 = make_device()
                dev1._worker = SimpleNamespace(pipe=object())
                with dev1.use_text_ime():
                    self.assertEqual(state["selected"], TEXT_IME)
                    dev1._worker.pipe = None  # worker crashed/killed
                # Keyboard stayed stuck on TEXT_IME, but restore record was persisted.
                self.assertEqual(state["selected"], TEXT_IME)

                # Next session detects stuck TEXT_IME and restores original keyboard on exit.
                dev2 = make_device()
                with dev2.use_text_ime():
                    self.assertEqual(state["selected"], TEXT_IME)
                self.assertEqual(state["selected"], original)
                self.assertFalse(state["enabled"])

    def test_read_ui_tree_uses_private_tmp_and_cleans_up(self):
        device = MaaDevice.__new__(MaaDevice)
        device.controller = mock.Mock()
        commands = []

        def shell(command, *, timeout):
            commands.append(command)
            out = '<?xml version="1.0"?><hierarchy rotation="0"></hierarchy>' if "uiautomator" in command else "Physical size: 720x1280"
            job = mock.Mock(succeeded=True)
            job.get.return_value = out
            return mock.Mock(wait=mock.Mock(return_value=job))

        device.controller.post_shell.side_effect = shell
        xml, size = device.read_ui_tree()
        self.assertIn("<hierarchy", xml)
        self.assertEqual(size, (720, 1280))
        self.assertIn("/data/local/tmp/maacourse-uitree.xml", commands[0])
        self.assertNotIn("/sdcard/", commands[0])
        self.assertTrue(commands[0].endswith("rm -f /data/local/tmp/maacourse-uitree.xml)"))

    def test_dead_worker_reconnects_inside_control_session(self):
        device = MaaDevice.__new__(MaaDevice)
        device.auto_reconnect = True
        device._session_active = True
        device._specification = (ROOT, None, "emu-1", None, ROOT / "resource")
        device._worker = SimpleNamespace(pipe=None, control=None, cancel=None)
        good_job = mock.Mock(succeeded=True)
        good_job.get.return_value = "ok"

        def restart(_control=None):
            device._worker = SimpleNamespace(pipe=object(), control=None, cancel=None)

        with mock.patch.object(device, "start_worker", side_effect=restart) as start_mock, \
             mock.patch.object(device, "bind_control"):
            result = device.read_job(lambda: mock.Mock(wait=lambda: good_job), "fail", None)
        start_mock.assert_called_once()
        self.assertIs(result, good_job)


class QuizTreeAndAIFixTests(unittest.TestCase):
    def test_analysis_result_parse_strips_markdown_fences(self):
        fenced = '```json\n{"question_type":"单选题","question":"1+1","answer":["A"],"explanation":"2","needs_review":false}\n```'
        res = AnalysisResult.parse(fenced, quiz=True)
        self.assertEqual(res.answer, ("A",))
        self.assertFalse(res.needs_review)

    def test_non_splittable_ai_error_does_not_bisect_storm(self):
        xml = _make_quiz_xml(20, scroll_y=0, selected=set())
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        nav = SimpleNamespace(
            ui_tree=provider,
            app_package="com.chaoxing.mobile",
            content_layout=FLOW,
            active_content_tab=None,
            quiz_heading=None,
            quiz_scope=None,
            report=lambda _m: None,
            ready=lambda: 0,
            check_cancelled=lambda: None,
            flow_page=lambda _f: True,
            video_body_top=lambda _f: 260,
            common_best=lambda _f, _n: None,
            common_matches=lambda _f, _n: [],
        )
        progress = QuizProgress()
        settings = AISettings("openai", "gpt-4o-mini", api_key="sk-test")
        calls = []

        def fail_401(_settings, qs):
            calls.append(len(qs))
            raise AIRequestError("AI 接口返回 HTTP 401，请检查 API Key", http_status=401, splittable=False)

        with mock.patch("maacourse.quiz_tree.analyze_text_batch", side_effect=fail_401):
            res = try_answer_quiz_via_tree(nav, _blank_frame(), settings, progress=progress, automatic=lambda: False)
        self.assertEqual(len(calls), 1)
        self.assertEqual(res[0], False)
        self.assertEqual(len(res[1]), 20)

    def test_manual_mode_persists_references_without_crashing_on_none_image(self):
        xml = _make_quiz_xml(2, scroll_y=0, selected=set())
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        nav = SimpleNamespace(
            ui_tree=provider,
            app_package="com.chaoxing.mobile",
            content_layout=FLOW,
            active_content_tab=None,
            quiz_heading=None,
            quiz_scope=None,
            report=lambda _m: None,
            ready=lambda: 0,
            check_cancelled=lambda: None,
            flow_page=lambda _f: True,
            video_body_top=lambda _f: 260,
            common_best=lambda _f, _n: None,
            common_matches=lambda _f, _n: [],
        )
        with TemporaryDirectory() as tmp:
            store = TaskStore(Path(tmp) / "tasks.sqlite3")
            tid = store.enqueue(adb=None, serial="emu-1")
            progress = QuizProgress(
                on_reference=lambda q, r, issue: store.save_quiz_reference(tid, "1.1", "k", q, r, issue)
            )
            fake = lambda _s, qs: {q["number"]: AnalysisResult("单选题", q["text"], ("A",), "ok", False) for q in qs}
            with mock.patch("maacourse.quiz_tree.analyze_text_batch", side_effect=fake):
                try_answer_quiz_via_tree(nav, _blank_frame(), AISettings("openai", "gpt-4o-mini", "sk-t"),
                                         progress=progress, automatic=lambda: False)
            refs = store.quiz_references(tid)
            self.assertEqual(len(refs), 2)
            self.assertEqual(refs[0]["answer"], "A")
            self.assertEqual(store.quiz_reference_image(tid, "1.1", "k", 1), b"")

    def test_offscreen_existing_selection_blocks_overwrite_and_scope_guards_footer(self):
        # Question 1 has option C pre-selected off-screen; AI answers A -> must preserve C and not tap A.
        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,200][720,1280]" '
            'text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[20,210][200,240]" text="章节测验" clickable="false" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[40,300][680,360]" text="1.[单选题] 测试" clickable="false" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[60,380][660,430]" text="A 选项A" clickable="true" enabled="true" scrollable="false" selected="false" checked="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[60,440][660,490]" text="B 选项B" clickable="true" enabled="true" scrollable="false" selected="false" checked="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[0,0][0,0]" text="C 选项C" clickable="true" enabled="true" scrollable="false" selected="true" checked="true"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[80,900][300,960]" text="保存" clickable="true" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[400,900][620,960]" text="提交" clickable="true" enabled="true" scrollable="false"/>'
            '</node></hierarchy>'
        )
        snap = parse_ui_tree(xml, size=(720, 1280), scope="quiz")
        # Scoped FLOW page must not match an unscoped tree footer.
        scoped_nav = SimpleNamespace(
            quiz_scope=QuizScope("q1", 300.0, 800.0, _blank_frame(), 0.0),
            quiz_heading="q1",
            common_matches=lambda _f, _n: [],
            common_best=lambda _f, _n: None,
        )
        self.assertFalse(_footer_visible(scoped_nav, _blank_frame(), snap, 260))

        clicks = []
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        nav = SimpleNamespace(
            ui_tree=provider,
            app_package="com.chaoxing.mobile",
            content_layout=FLOW,
            active_content_tab=None,
            quiz_heading=None,
            quiz_scope=None,
            report=lambda _m: None,
            ready=lambda: 0,
            check_cancelled=lambda: None,
            pause=lambda _s: None,
            video_body_top=lambda _f: 260,
            flow_page=lambda _f: True,
            common_best=lambda _f, _n: None,
            common_matches=lambda _f, _n: [],
            same_list=lambda *_a: True,
            capture=_blank_frame,
            click=lambda pt: clicks.append(pt),
            scroll=lambda f, **_kw: f,
        )
        progress = QuizProgress()
        fake = lambda _s, qs: {1: AnalysisResult("单选题", "测试", ("A",), "ok", False)}
        with mock.patch("maacourse.quiz_tree.analyze_text_batch", side_effect=fake):
            _, unresolved = try_answer_quiz_via_tree(
                nav, _blank_frame(), AISettings("openai", "gpt-4o-mini", "sk-t"),
                progress=progress, automatic=lambda: True,
            )
        self.assertEqual(clicks, [])
        self.assertEqual(unresolved, (1,))
        self.assertIn(1, progress.existing_choices)

    def test_tall_multi_choice_spans_two_viewports_and_verifies(self):
        # Option A visible at scroll=0, option C visible at scroll=600 -> must tap both across scroll.
        state = {"scroll_y": 0, "selected": set()}

        def build_xml():
            sy = state["scroll_y"]
            def b(y0, y1):
                a, c = y0 - sy, y1 - sy
                return f"[60,{a}][660,{c}]" if 260 <= a and c <= 1280 else "[0,0][0,0]"
            sel_a = "true" if (1, "A") in state["selected"] else "false"
            sel_c = "true" if (1, "C") in state["selected"] else "false"
            return (
                '<hierarchy rotation="0">'
                '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,200][720,1280]" scrollable="true">'
                '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[20,210][200,240]" text="章节测验" clickable="false" enabled="true"/>'
                f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{b(300, 360)}" text="1.[多选题] 超高多选题" clickable="false" enabled="true"/>'
                f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{b(400, 450)}" text="A 第一项" clickable="true" enabled="true" selected="{sel_a}" checked="{sel_a}"/>'
                f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{b(900, 950)}" text="B 第二项" clickable="true" enabled="true" selected="false" checked="false"/>'
                f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{b(1450, 1500)}" text="C 第三项" clickable="true" enabled="true" selected="{sel_c}" checked="{sel_c}"/>'
                f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{b(1600, 1660)}" text="保存" clickable="true" enabled="true"/>'
                f'<node package="com.chaoxing.mobile" class="android.view.View" bounds="{b(1600, 1660)}" text="提交" clickable="true" enabled="true"/>'
                '</node></hierarchy>'
            )

        def render():
            f = _blank_frame()
            f[600:620, 300:340] = (state["scroll_y"] % 200 + 20, 80, 120)
            return f

        provider = UITreeProvider(lambda: (build_xml(), (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)

        def click(pt):
            snap = parse_ui_tree(build_xml(), size=(720, 1280), scope="quiz")
            for n in snap.nodes:
                box = snap.box(n, (720, 1280))
                if box and box[0] <= pt[0] <= box[0] + box[2] and box[1] <= pt[1] <= box[1] + box[3]:
                    if n.label.startswith("A "):
                        state["selected"].add((1, "A"))
                    elif n.label.startswith("C "):
                        state["selected"].add((1, "C"))

        def scroll(_f, *, start, end, settle=0.5):
            state["scroll_y"] = max(0, min(700, state["scroll_y"] + round((start - end) * 1280)))
            return render()

        def same_list(a, b, area):
            x, y, w, h = round(area[0] * 720), round(area[1] * 1280), round(area[2] * 720), round(area[3] * 1280)
            return bool(np.array_equal(a[y : y + h, x : x + w], b[y : y + h, x : x + w]))

        nav = SimpleNamespace(
            ui_tree=provider, app_package="com.chaoxing.mobile", content_layout=FLOW,
            active_content_tab=None, quiz_heading=None, quiz_scope=None,
            report=lambda _m: None, ready=lambda: 0, check_cancelled=lambda: None,
            pause=lambda _s: None, video_body_top=lambda _f: 260, flow_page=lambda _f: True,
            common_best=lambda _f, _n: None, common_matches=lambda _f, _n: [],
            same_list=same_list,
            capture=render, click=click, scroll=scroll,
        )
        progress = QuizProgress()
        fake = lambda _s, qs: {1: AnalysisResult("多选题", "超高多选题", ("A", "C"), "ok", False)}
        with mock.patch("maacourse.quiz_tree.analyze_text_batch", side_effect=fake):
            completed, unresolved = try_answer_quiz_via_tree(
                nav, render(), AISettings("openai", "gpt-4o-mini", "sk-t"),
                progress=progress, automatic=lambda: True,
            )
        self.assertFalse(completed)
        self.assertEqual(unresolved, ())
        self.assertEqual(state["selected"], {(1, "A"), (1, "C")})
        self.assertIsNotNone(progress.verified_footer)


class CoreEngineP0FixTests(unittest.TestCase):
    def test_single_screen_uses_native_display_size_and_rejects_offscreen_next_section(self):
        # 1080x1920 native emulator scaled to 720x1280 Maa screenshot.
        xml_high_res = (
            '<hierarchy rotation="0"><node package="com.chaoxing.mobile" class="android.webkit.WebView" '
            'bounds="[0,300][1080,1920]" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.widget.Image" bounds="[60,400][1020,1800]" />'
            '</node></hierarchy>'
        )
        snap = parse_ui_tree(xml_high_res, size=(1080, 1920))
        self.assertTrue(is_single_screen_snapshot(snap, (720, 1280)))

        # Offscreen "下一节" below 1280 must NOT declare single screen.
        xml_offscreen_footer = (
            '<hierarchy rotation="0"><node package="com.chaoxing.mobile" class="android.webkit.WebView" '
            'bounds="[0,200][720,1280]" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.view.View" text="正文" bounds="[40,300][680,1600]" />'
            '<node package="com.chaoxing.mobile" class="android.view.View" text="下一节" bounds="[40,2100][680,2160]" />'
            '</node></hierarchy>'
        )
        snap2 = parse_ui_tree(xml_offscreen_footer, size=(720, 1280))
        self.assertFalse(is_single_screen_snapshot(snap2, (720, 1280)))

    def test_safe_scroll_gesture_never_self_triggers_gesture_intercepted(self):
        xml = (
            '<hierarchy rotation="0"><node package="com.chaoxing.mobile" class="android.webkit.WebView" '
            'bounds="[0,200][720,1280]" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.widget.Image" bounds="[32,254][686,1280]" />'
            '</node></hierarchy>'
        )
        snap = parse_ui_tree(xml, size=(720, 1280))
        planned = safe_scroll_gesture(snap, (720, 1280), {"start": 0.88, "end": 0.64})
        self.assertIsNotNone(planned)
        self.assertFalse(gesture_intercepted(snap, (720, 1280), planned))

    def test_box_returns_none_when_scaled_dimension_rounds_to_zero(self):
        xml = (
            '<hierarchy rotation="0"><node package="com.chaoxing.mobile" class="android.view.View" '
            'bounds="[100,100][101,101]" text="x" /></hierarchy>'
        )
        snap = parse_ui_tree(xml, size=(2160, 3840))
        self.assertIsNone(snap.box(snap.nodes[0], (360, 640)))

    def test_cancelled_and_adb_disconnected_not_swallowed(self):
        # UITreeProvider re-raises AdbDisconnected immediately without sleeping.
        pause = mock.Mock()
        provider = UITreeProvider(mock.Mock(side_effect=AdbDisconnected("lost")), pause=pause)
        with self.assertRaises(AdbDisconnected):
            provider.snapshot("chapter")
        pause.assert_not_called()

        # _network_ok re-raises Cancelled and AdbDisconnected.
        nav = SimpleNamespace(
            device=SimpleNamespace(network_state=lambda: "ok"),
            device_call=mock.Mock(side_effect=Cancelled("stop")),
        )
        with self.assertRaises(Cancelled):
            _network_ok(nav)

        # read_only_scan_chapter re-raises HardStop and restores nav.read_only.
        ro_nav = SimpleNamespace(
            read_only=False,
            run_id=None,
            progress_history=None,
            device=SimpleNamespace(address="emu-1", package_version=lambda _p: "6.3.7"),
            device_call=lambda fn, *a, **k: fn(*a, **k),
            course={"name": "课"},
            course_path="c.json",
            content_layout=FLOW,
            content_profile=None,
            recorder=None,
            _chapter_pending_count=None,
            annotations=None,
            layout_runtime=None,
            ui_tree=None,
            app_package="com.chaoxing.mobile",
            foreground_activity=lambda: "com.chaoxing.mobile/.ChapterDetailActivity",
            flow_page=mock.Mock(side_effect=HardStop("人脸识别")),
            report=lambda _m: None,
        )
        with TemporaryDirectory() as tmp:
            ro_nav.progress_history = ProgressHistory(Path(tmp) / "l.sqlite3")
            with self.assertRaises(HardStop):
                read_only_scan_chapter(ro_nav, "1.1", _blank_frame())
        self.assertFalse(ro_nav.read_only)

    def test_default_four_enabled_content_is_not_selective(self):
        # Explicit default 4 content types must still verify directory completion and confirm chapter run.
        nav = mock.Mock()
        nav.course = {"name": "默认四类", "enabled_content": list(DEFAULT_CONTENT_TYPES)}
        nav.course_path = "course.json"
        nav.content_layout = FLOW
        nav.player_activity = ".CoursePlayerWithNoteActivity"
        nav.foreground_activity.return_value = "com.chaoxing.mobile/.ChapterDetailActivity"
        nav.device.address = "emu-1"
        nav.open_chapter.return_value = ("1.1", _blank_frame())
        nav.return_to_chapters.return_value = _blank_frame()
        nav.find_chapter.return_value = SimpleNamespace(pending=False)
        with TemporaryDirectory() as tmp:
            history = ProgressHistory(Path(tmp) / "l.sqlite3")
            session = LearningSession(nav, history=history)
            with mock.patch.object(session, "watch_flow_chapter", return_value=True), \
                 mock.patch.object(history.records, "confirm_chapter_run") as confirm:
                result = session.watch_course("1.1", None)
        self.assertEqual(result, "completed")
        confirm.assert_called_once()

    def test_reading_probe_relocates_between_rungs_and_applies_scroll_dwell_and_fresh_capture(self):
        stale = np.full((1280, 720, 3), 240, dtype=np.uint8)
        fresh = np.full((1280, 720, 3), 250, dtype=np.uint8)
        nav = SimpleNamespace(
            read_only=False,
            app_package="com.chaoxing.mobile",
            foreground_activity=mock.Mock(return_value="com.chaoxing.mobile/.ChapterDetailActivity"),
            capture=mock.Mock(return_value=fresh),
            click=mock.Mock(),
            pause=mock.Mock(),
            send_back=mock.Mock(),
            video_edges=mock.Mock(return_value=(True, True)),
        )
        block = ContentBlock(
            "reading", 500, "阅读", "pending", "待完成",
            ReadingTarget((30, 592, 660, 48), Match((7, 500, 145, 47), .81), 500),
            boundary_hint=True, target_confirmed=True, anchor_span=(550, 720),
        )
        scan = SimpleNamespace(
            nav=nav, offset=0, tolerance=9, frame=stale, metrics={},
            update=mock.Mock(),
            require_chapter=lambda f: f,
            restore_block_page=mock.Mock(return_value=fresh),
            locate=mock.Mock(return_value=block),
        )
        checked_frames = []

        def fake_done(_scan, _anchor, frm):
            checked_frames.append(frm)
            return False

        with mock.patch("maacourse.reading._wait_reader", side_effect=[
            ("in_place", stale, "com.chaoxing.mobile/.ChapterDetailActivity"),
            ("in_app", stale, "com.chaoxing.mobile/.Reader"),
            ("in_app", stale, "com.chaoxing.mobile/.Reader"),
            ("in_app", stale, "com.chaoxing.mobile/.Reader"),
        ]), mock.patch("maacourse.reading._scroll_reader"), \
            mock.patch("maacourse.reading._marker_done", side_effect=fake_done):
            with self.assertRaises(ReviewRequired):
                run_reading(scan, {"anchor_y": 500, "content_id": "r"}, block)

        # Relocated exactly 3 times (between rungs 0->1, 1->2, 2->3; never after last rung).
        self.assertEqual(scan.locate.call_count, len(RUNGS) - 1)
        # in_place rung checked fresh post-dwell frame, not stale pre-dwell frame.
        self.assertIs(checked_frames[0], fresh)
        # All 4 rungs paused for their configured dwell, including scroll rungs (2.0 and 12.0).
        pauses = [c.args[0] for c in nav.pause.call_args_list]
        self.assertEqual(pauses, [3.0, 8.0, 2.0, 12.0])

        # Transient None from foreground_activity in _wait_reader does not trigger left_app.
        nav_none = SimpleNamespace(
            app_package="com.chaoxing.mobile",
            foreground_activity=mock.Mock(return_value=None),
            capture=mock.Mock(return_value=stale),
            pause=mock.Mock(),
            same_list=lambda *_a: True,
        )
        state, _, _ = _wait_reader(nav_none, "com.chaoxing.mobile/.ChapterDetailActivity", stale, 0.05)
        self.assertEqual(state, "none")

    def test_layout_runtime_evaluate_content_cache_not_poisoned_by_empty_lines(self):
        bp = {
            "version": 2,
            "id": "custom_test",
            "name": "测试布局",
            "role": "content",
            "package": "com.chaoxing.mobile",
            "elements": [
                {
                    "id": "end_text",
                    "slot": "end_marker",
                    "label": "到底",
                    "matchers": [{"matcher": "ocr_text", "text": "没有更多内容", "region": [0, 0, 1, 1], "threshold": 0.8}],
                }
            ],
        }
        rt = LayoutRuntime({"name": "demo"}, content_blueprint=bp, package="com.chaoxing.mobile")
        frame = _blank_frame()
        hits_empty = rt.evaluate_content(frame, lines=(), recognizer=None)
        line = SimpleNamespace(text="没有更多内容", box=(240, 1180, 200, 30), score=0.95)
        hits_with_lines = rt.evaluate_content(frame, lines=[line], recognizer=None)
        self.assertEqual(hits_empty, [])
        self.assertEqual(len(hits_with_lines), 1)

    def test_publish_does_not_skip_verification_when_ui_tree_coverage_unproven(self):
        frame = _blank_frame()
        nav = mock.Mock()
        nav.course_path = "demo"
        nav.app_package = "com.chaoxing.mobile"
        nav.report = mock.Mock()
        with TemporaryDirectory() as tmp:
            history = ProgressHistory(Path(tmp) / "l.sqlite3")
            session = SimpleNamespace(nav=nav, history=history, address="emu-1",
                                      course="demo", chapter="1.1", run_id="r1",
                                      allow_skip_continue=False)
            scan = ChapterScan(session, frame)
            row = {
                "content_id": "v1", "kind": "video", "label": "视频", "status": "pending",
                "evidence": "marker", "anchor_y": 500.0, "anchor_span": (400, 600),
                "fingerprint": "00ff00ff00ff00ff", "aspect_ratio": 1.7, "state": "pending",
                "legacy_id": None, "ordinal": 1, "prev_id": None, "next_id": None,
            }
            cov = {
                "top": True, "bottom": True, "gaps": 0, "approximate": False,
                "end_evidence": "stationary_bottom",
                "ui_tree": {"status": "available", "coverage_proven": False, "task_points": 1},
            }
            discover_mock = mock.Mock(return_value=([dict(row)], dict(cov), (frame, 0)))
            with mock.patch.object(scan, "discover", discover_mock):
                scan.publish(frame, {"layout": FLOW}, None)
            # Must run discover twice (independent verification scan) because coverage_proven is False!
            self.assertEqual(discover_mock.call_count, 2)

    def test_quiz_fast_forward_enforces_fast_forward_step_budget(self):
        f1 = np.full((1280, 720, 3), 240, dtype=np.uint8)
        step = [0]

        def scroll(_f, **_kw):
            step[0] += 1
            img = np.full((1280, 720, 3), 240, dtype=np.uint8)
            img[400:440, 200:300] = (step[0] * 17 % 200, 80, 120)
            return img

        nav = SimpleNamespace(
            course={"name": "quiz"},
            device=SimpleNamespace(recognize=lambda *_a, **_k: (), network_state=lambda: "validated_default_network"),
            annotations=None,
            active_chapter="1.1",
            active_content_tab=None,
            active_content_top=None,
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_edges=lambda _f: (step[0] == 0, False),
            video_scrollbar=lambda _f: None,
            video_markers=lambda _f: [],
            scroll=scroll,
            capture=lambda: f1,
            pause=lambda _s: None,
            check_cancelled=lambda: None,
            common_best=lambda _f, _n: None,
            common_matches=lambda _f, _n: (),
            passive_content_body=lambda _f: True,
            video_body_top=lambda _f: 253,
            list_shift=lambda *_a: 300,
            same_list=lambda *_a: False,
        )
        budget = ScanBudget(fast_forward_steps=3)
        coverage = {}
        with mock.patch("maacourse.flow_media.chapter_body_loading", return_value=False), \
             mock.patch("maacourse.flow_media.content_scene", return_value=()), \
             mock.patch("maacourse.quiz.visible_question_numbers", side_effect=lambda _n, _f: [step[0] + 1]), \
             mock.patch("maacourse.flow_media._has_quiz_form_footer_v3", return_value=False), \
             mock.patch("maacourse.flow_media.text_in_body", return_value=[]):
            with self.assertRaises(ScanBudgetExceeded):
                list(chapter_viewports(nav, f1, from_top=True, coverage=coverage, budget=budget))

    def test_hard_stop_ignores_course_quiz_text_and_caches_ocr_per_frame(self):
        frame = _blank_frame()
        device = mock.Mock(address="emu-1")
        nav = CourseNavigation(device, report=mock.Mock())
        quiz_lines = [
            SimpleNamespace(text="章节测验", box=(40, 200, 120, 30), score=0.95),
            SimpleNamespace(text="1.[单选题] 质量为m的滑块沿光滑斜面下滑的加速度为", box=(40, 300, 600, 35), score=0.95),
            SimpleNamespace(text="A. 人脸识别技术在安防中的应用", box=(40, 360, 500, 30), score=0.95),
        ]
        with mock.patch.object(PageRecognizer, "ocr", return_value=quiz_lines) as ocr_mock:
            nav.check_hard_stop(frame)
            # Force next OCR-eligible tick with same frame object -> must reuse cache.
            nav._hard_stop_frame_counter = 3
            nav.check_hard_stop(frame)
        self.assertEqual(ocr_mock.call_count, 1)

        # Genuine captcha/face modal still triggers HardStop.
        frame2 = _blank_frame()
        modal_lines = [SimpleNamespace(text="向右拖动滑块完成验证", box=(100, 400, 320, 36), score=0.96)]
        nav._hard_stop_frame_counter = 0
        with mock.patch.object(PageRecognizer, "ocr", return_value=modal_lines):
            with self.assertRaises(HardStop):
                nav.check_hard_stop(frame2)

    def test_environment_allows_dark_video_player_and_validates_package_name(self):
        dark = np.full((1280, 720, 3), 18, dtype=np.uint8)
        shell = _default_shell(**{
            "settings get secure ui_night_mode": "1",
            "dumpsys activity activities": "topResumedActivity=ActivityRecord{1 u0 com.chaoxing.mobile/.player.CoursePlayerWithNoteActivity t1}",
        })
        report = inspect_environment(FakeDevice(dark, shell), verified_versions={"chaoxing": ["6.3.7"]})
        by_key = {c.key: c for c in report.checks}
        self.assertEqual(by_key["night_mode"].level, "ok")

        bad_report = inspect_environment(FakeDevice(_blank_frame(), _default_shell()), app_package="com.a; id")
        by_key_bad = {c.key: c for c in bad_report.checks}
        self.assertEqual(by_key_bad["app_version"].level, "block")

    def test_config_adapter_rejects_external_app_exit(self):
        nav = SimpleNamespace(
            read_only=False,
            app_package="com.chaoxing.mobile",
            foreground_activity=mock.Mock(side_effect=["com.chaoxing.mobile/.ChapterDetailActivity", "com.android.chrome/.Main"]),
            click=mock.Mock(),
            pause=mock.Mock(),
            send_back=mock.Mock(),
            same_list=lambda *_a: True,
            wait_for=lambda fn, _msg, _sec, interval=0.6: (_blank_frame(), fn(_blank_frame())),
        )
        scan = SimpleNamespace(nav=nav, frame=_blank_frame(), restore_block_page=mock.Mock(return_value=_blank_frame()))
        block = ContentBlock("audio", 500, "音频", "pending", "rule", target=Match((100, 480, 200, 60), 0.9))
        with self.assertRaisesRegex(ReviewRequired, "离开了学习通"):
            run_config(scan, {"kind": "audio", "label": "音频"}, block)
        nav.send_back.assert_called_once()
        self.assertFalse(CONFIG_ADAPTER.owns_viewer(nav, {}, "com.android.chrome/.Main"))
        self.assertTrue(CONFIG_ADAPTER.owns_viewer(nav, {}, "com.chaoxing.mobile/.AudioViewer"))

    def test_windows_job_stop_respects_timeout_even_if_active_nonzero(self):
        job = WindowsJob.__new__(WindowsJob)
        job.handle = 12345

        def fake_query(_handle, _cls, ptr, _size, _ret):
            ptr._obj.active = 1
            return 1

        fake_kernel = SimpleNamespace(
            TerminateJobObject=mock.Mock(return_value=1),
            QueryInformationJobObject=mock.Mock(side_effect=fake_query),
        )
        with mock.patch("maacourse.windows_job.kernel", fake_kernel):
            job.stop(timeout=0.1)
        fake_kernel.TerminateJobObject.assert_called_once_with(12345, 1)
        self.assertGreaterEqual(fake_kernel.QueryInformationJobObject.call_count, 1)


if __name__ == "__main__":
    unittest.main()
