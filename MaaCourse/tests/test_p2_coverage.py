"""P2 test coverage expansion: CLI subcommands, services, DeviceManager, DPAPI, WindowsJob, and GUI pages/dialogs."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from importlib.metadata import PackageNotFoundError
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock
from zipfile import ZipFile

import numpy as np
from PIL import Image

import main as cli_main
from maacourse.ai import AISettings, AnalysisResult
from maacourse.ai_credentials import delete_key, load_key, save_key
from maacourse.device import CourseError, Match
from maacourse.progress import ProgressHistory, ReviewRequired
from maacourse.scan_recorder import ScanRecorder
from maacourse.tasks import TaskStore
from src.core.course_manager import CourseManager
from src.core.device_manager import ConnectedDevice, DeviceManager
from src.core.events import ActivityLog
from src.core.pipeline_store import PipelineStore
from src.core.settings import Settings
from src.services import ai_service, maa_service


def _fake_control_session():
    @contextmanager
    def _ctx():
        yield
    return _ctx()


class P2CliSubcommandTests(unittest.TestCase):
    def _run_cli(self, argv):
        out, err = StringIO(), StringIO()
        with mock.patch.object(sys, "argv", ["main.py", *argv]), redirect_stdout(out), redirect_stderr(err):
            code = cli_main.main()
        return code, out.getvalue(), err.getvalue()

    def test_devices_and_history_and_gui_dispatch(self):
        fake_dev = SimpleNamespace(address="127.0.0.1:5555", adb_path=Path("adb.exe"))
        with mock.patch("maacourse.device.find_devices", return_value=[fake_dev]):
            code, out, _ = self._run_cli(["devices", "--adb", "adb.exe"])
        self.assertEqual(code, 0)
        self.assertIn("127.0.0.1:5555", out)

        with mock.patch("maacourse.progress.ProgressHistory") as hist_cls:
            hist_cls.return_value.recent.return_value = [("2026-12-05T00:00:00Z", "emu-1", "1.1", "done", "ok")]
            code, out, _ = self._run_cli(["history", "--serial", "emu-1"])
        self.assertEqual(code, 0)
        self.assertIn("1.1\tok", out)

        with mock.patch("src.gui.main_window.run_gui") as run_gui:
            code, _, _ = self._run_cli(["gui", "--serial", "emu-1"])
        self.assertEqual(code, 0)
        run_gui.assert_called_once_with(None, "emu-1", None)

    def test_view_documents_requires_chapter_and_inspect_ui_writes_bundle(self):
        with mock.patch.object(sys, "argv", ["main.py", "view-documents"]), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                cli_main.main()
        self.assertEqual(ctx.exception.code, 2)

        with TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "page.json"
            fake_dev = mock.Mock()
            fake_dev.control_session.side_effect = _fake_control_session
            fake_dev.screenshot.return_value = np.zeros((40, 30, 3), dtype=np.uint8)
            fake_snap = SimpleNamespace(nodes=[object()], size=(30, 40), xml="<hierarchy/>")
            fake_manifest = SimpleNamespace(
                items=[], task_points=0, questions=[], to_dict=lambda: {"items": []},
            )
            with (
                mock.patch("maacourse.device.MaaDevice.connect", return_value=fake_dev),
                mock.patch("maacourse.ui_tree.UITreeProvider.snapshot", return_value=fake_snap),
                mock.patch("maacourse.chapter_manifest.build_manifest", return_value=fake_manifest),
            ):
                code, out, _ = self._run_cli(["inspect-ui", "--output", str(out_json)])
            self.assertEqual(code, 0)
            self.assertIn("1 个节点", out)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_json.with_suffix(".xml").is_file())
            self.assertTrue(out_json.with_suffix(".png").is_file())
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["display_size"], [30, 40])

    def test_navigation_commands_back_check_document_watch_run_and_scan(self):
        fake_dev = mock.Mock()
        fake_dev.control_session.side_effect = _fake_control_session
        fake_nav = mock.Mock()
        fake_nav.open_chapter.return_value = ("1.1", object())
        fake_adapter = SimpleNamespace(resources=Path("."), navigation=mock.Mock(return_value=fake_nav))

        base_patches = [
            mock.patch("maacourse.adapters.get_adapter", return_value=fake_adapter),
            mock.patch("maacourse.course.load_course", return_value={"name": "测试课"}),
            mock.patch("maacourse.course.require_automation", side_effect=lambda c: c),
            mock.patch("maacourse.device.MaaDevice.connect", return_value=fake_dev),
            mock.patch("maacourse.progress.ProgressHistory"),
        ]
        with base_patches[0], base_patches[1], base_patches[2], base_patches[3], base_patches[4]:
            code, _, _ = self._run_cli(["back", "--record", "off"])
            self.assertEqual(code, 0)
            fake_nav.back.assert_called_once()

            with mock.patch("maacourse.document.verify_document") as verify_doc:
                code, out, _ = self._run_cli(["check-document", "--record", "off"])
            self.assertEqual(code, 0)
            self.assertIn("已确认", out)
            verify_doc.assert_called_once_with(fake_nav)

            with mock.patch("maacourse.document.view_chapter_documents") as view_docs:
                code, _, _ = self._run_cli(["view-documents", "--chapter", "1.1", "--document-tab", "handout", "--record", "off"])
            self.assertEqual(code, 0)
            view_docs.assert_called_once_with(fake_nav, "1.1", ("handout",))

            with mock.patch("maacourse.session.LearningSession") as session_cls:
                session_cls.return_value.run.return_value = "needs_review"
                code, _, _ = self._run_cli(["watch", "--chapter", "1.1", "--record", "off"])
            self.assertEqual(code, 2)

            code, _, _ = self._run_cli(["run", "--chapter", "1.1", "--record", "off"])
            self.assertEqual(code, 0)
            fake_nav.open_next_video.assert_called_once_with("1.1")

            summary = {
                "chapter": "1.1", "found": 2, "unknown": 0, "scan_frames": 3,
                "needs_review": 0, "errors": [], "end_evidence": "stationary_bottom",
                "elapsed": 1.2, "recording_dirs": [],
            }
            with mock.patch("maacourse.chapter_scan.read_only_scan_chapter", return_value=summary):
                code, out, _ = self._run_cli(["scan", "--chapter", "1.1", "--record", "off"])
            self.assertEqual(code, 0)
            self.assertIn("chapter=1.1 found=2", out)

            with mock.patch("maacourse.session.LearningSession") as session_cls:
                session_cls.return_value.run.side_effect = ReviewRequired("需要人工核对")
                code, _, err = self._run_cli(["watch", "--record", "off"])
            self.assertEqual(code, 2)
            self.assertIn("需要人工核对", err)


class P2ServicesAndCoreTests(unittest.TestCase):
    def test_ai_service_analyze_resizes_and_test_connection_validates_answer(self):
        big = Image.new("RGB", (2400, 1200), "white")
        captured = {}

        def fake_analyze(settings, png_bytes):
            captured["size"] = Image.open(mock.MagicMock(read=lambda *a: png_bytes)).size if False else None
            from io import BytesIO
            with Image.open(BytesIO(png_bytes)) as img:
                captured["size"] = img.size
            return AnalysisResult("单选", "2+2?", ("4",), "4", False)

        with mock.patch("src.services.ai_service.analyze_image", side_effect=fake_analyze):
            res = ai_service.analyze(AISettings("openai", "gpt-4o-mini"), big)
        self.assertEqual(res.answer, ("4",))
        self.assertLessEqual(max(captured["size"]), 1920)

        with mock.patch("src.services.ai_service.analyze", return_value=AnalysisResult("单选", "q", (), "", True)):
            with self.assertRaisesRegex(CourseError, "未读出内置测试题"):
                ai_service.test_connection(AISettings("openai", "gpt-4o-mini"))

    def test_maa_service_version_discover_capture_and_match_sample(self):
        self.assertTrue(maa_service.framework_version().startswith("MaaFramework"))
        with mock.patch("src.services.maa_service.package_version", side_effect=PackageNotFoundError("maafw")):
            self.assertEqual(maa_service.framework_version(), "MaaFramework")

        d1 = SimpleNamespace(address="emu-1", adb_path=Path("adb.exe"))
        d2 = SimpleNamespace(address="emu-1", adb_path=Path("adb2.exe"))
        with mock.patch("src.services.maa_service.find_devices", return_value=[d1, d2]):
            found = maa_service.discover("")
        self.assertEqual(len(found), 1)

        # Manual TCP address without adb.exe raises helpful CourseError
        with mock.patch("src.services.maa_service.find_devices", return_value=[]):
            with self.assertRaisesRegex(CourseError, "adb.exe"):
                maa_service.connect("", "127.0.0.1:5555", True)

        # BGR -> RGB conversion in capture
        bgr = np.zeros((10, 12, 3), dtype=np.uint8)
        bgr[:, :] = (10, 20, 200)  # B=10, G=20, R=200
        fake_dev = mock.Mock()
        fake_dev.screenshot.return_value = bgr
        img = maa_service.capture(fake_dev)
        self.assertEqual(img.size, (12, 10))
        self.assertEqual(img.getpixel((0, 0)), (200, 20, 10))

        # match_sample selects highest score hit
        fake_dev.resource.override_image.return_value = True
        fake_dev.match.return_value = [Match((0, 0, 5, 5), 0.72), Match((2, 2, 5, 5), 0.94)]
        best = maa_service.match_sample(fake_dev, img, img, (0, 0, 1, 1), 0.7)
        self.assertEqual(best.score, 0.94)

    def test_device_manager_lifecycle_and_back_error_guard(self):
        with TemporaryDirectory() as tmp:
            mgr = DeviceManager(Settings(Path(tmp)))
            with self.assertRaisesRegex(CourseError, "先在工作台连接"):
                mgr.require()

            handle = mock.Mock(address="emu-1", adb_path="adb.exe")
            handle.control_session.side_effect = _fake_control_session
            handle.screenshot.return_value = np.zeros((20, 10, 3), dtype=np.uint8)
            img = Image.new("RGB", (10, 20), "white")
            with mock.patch("src.services.maa_service.connect", return_value=(handle, img)):
                connected = mgr.connect("adb.exe", "emu-1", "auto")
            self.assertIsInstance(connected, ConnectedDevice)
            self.assertEqual(connected.size, (10, 20))
            mgr.current = connected

            with mock.patch("src.core.device_manager.CourseNavigation") as nav_cls:
                nav_cls.player_activity = ".PlayerActivity"
                nav = nav_cls.return_value
                nav.foreground_activity.return_value = "com.chaoxing.mobile/.PlayerActivity"
                nav.capture.return_value = np.zeros((20, 10, 3), dtype=np.uint8)
                nav.video_load_error.return_value = "网络错误"
                with self.assertRaisesRegex(CourseError, "视频错误弹窗"):
                    mgr.back()

            mgr.close()
            handle.close.assert_called_once()
            self.assertIsNone(mgr.current)

    @unittest.skipUnless(os.name == "nt", "Windows DPAPI test")
    def test_ai_credentials_dpapi_roundtrip_and_delete(self):
        with TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "OPENAI_API_KEY.dpapi"
            self.assertEqual(load_key(key_path), "")
            save_key(key_path, "sk-roundtrip-12345")
            self.assertEqual(load_key(key_path), "sk-roundtrip-12345")

            # Corrupt blob raises CourseError
            key_path.write_bytes(b"not-a-valid-dpapi-blob")
            with self.assertRaises(CourseError):
                load_key(key_path)

            delete_key(key_path)
            self.assertFalse(key_path.exists())
            self.assertEqual(load_key(key_path), "")

    @unittest.skipUnless(os.name == "nt", "Windows Job Object test")
    def test_windows_job_terminates_child_process_cleanly(self):
        from maacourse.windows_job import WindowsJob

        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        job = WindowsJob(int(proc._handle))
        try:
            job.stop(timeout=3.0)
            self.assertIsNotNone(proc.wait(timeout=3.0))
        finally:
            job.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=3.0)


class P2GuiPagesAndDialogsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def _make_stub_window(self, runtime: Path):
        from PySide6.QtWidgets import QDialog
        from src.gui.worker import Jobs

        win = QDialog()
        win.settings = Settings(runtime)
        win.courses = CourseManager(runtime)
        win.layouts = win.courses.layouts
        win.pipelines = PipelineStore(runtime)
        win.log = ActivityLog()
        win.jobs = Jobs(win)
        win.adb_override = None
        win.serial_override = None
        win.devices = SimpleNamespace(current=None, environment=None)
        win.tasks = None
        win.document_control = None
        win.chapter_sync_control = None
        win.history = ProgressHistory(runtime / "learning.sqlite3")
        win.task_active = lambda: False
        win.show_page = mock.Mock()
        win.show_samples = mock.Mock()
        win.import_course = mock.Mock()
        win.edit_course = mock.Mock()
        win.remove_course = mock.Mock()
        win.preview_file = mock.Mock()
        win.save_queue = mock.Mock()
        win.show_run_report = mock.Mock()
        win.show_history = mock.Mock()
        win.select_device = mock.Mock()
        win.preview_device = mock.Mock()
        win.run_environment_check = mock.Mock()
        win.restore_task = mock.Mock()
        win.show_plan = mock.Mock()
        win.show_quiz_ai = mock.Mock()
        win.continue_quiz = mock.Mock()
        win.view_documents = mock.Mock()
        win.sync_chapters = mock.Mock()
        win.enqueue = mock.Mock()
        win.refresh = mock.Mock()
        win.show_quiz_references = mock.Mock()
        win.start_or_continue = mock.Mock()
        win.pause_or_resume = mock.Mock()
        win.stop_tasks = mock.Mock()
        win.capture_image = mock.Mock()
        return win

    def test_courses_page_templates_page_and_dashboard_render(self):
        from PySide6.QtWidgets import QPushButton
        from src.gui.pages.courses import CoursesPage
        from src.gui.pages.dashboard import Dashboard
        from src.gui.pages.templates import TemplatesPage

        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            win = self._make_stub_window(runtime)
            try:
                win.courses.save(CourseManager.document() | {"name": "高等数学A"})
                records = win.courses.courses()

                courses_page = CoursesPage(win)
                courses_page.load(records)
                button_texts = [b.text() for b in courses_page.findChildren(QPushButton)]
                self.assertIn("流程工作室", button_texts)
                self.assertNotIn("模板工作室", button_texts)
                courses_page.search.setText("不存在的课程")
                self.assertIn("显示 0 门", courses_page.info.text())

                templates_page = TemplatesPage(win)
                self.assertGreater(templates_page.choice.count(), 0)
                self.assertFalse(templates_page.delete_button.isEnabled())
                created = win.pipelines.create("测试自定义流程")
                templates_page.reload(select_id=created["id"])
                self.assertTrue(templates_page.delete_button.isEnabled())

                dashboard = Dashboard(win)
                dashboard.queue.load(records, [])
                dashboard.render(
                    None, False, None, None, [], None, None, False, True, None,
                    {}, {}, operation=None, environment=None, env_checking=False,
                    inventories={}, has_recent_tasks=False,
                )
            finally:
                win.jobs.close()
                win.close()
                self.app.processEvents()

    def test_run_report_dialog_reload_and_async_exports(self):
        from PySide6.QtWidgets import QFileDialog
        from src.gui.dialogs.run_report import RunReportDialog

        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            win = self._make_stub_window(runtime)
            task_store = TaskStore(runtime / "tasks.sqlite3")
            win.tasks = SimpleNamespace(store=task_store, interested=lambda: None)
            frame = np.full((120, 90, 3), 200, dtype=np.uint8)
            rec = ScanRecorder("always", runtime / "recordings")
            rec.begin({"run_id": "run-1", "course": "毛概", "chapter": "1.1", "container": "body"})
            fid = rec.frame(frame)
            rec.event("capture", frame=fid)
            rec.finish("ok")

            dlg = RunReportDialog(win)
            try:
                self.assertIsNotNone(dlg.report)

                # Async export recordings zip
                r_zip = runtime / "out_recordings.zip"
                with mock.patch.object(QFileDialog, "getSaveFileName", return_value=(str(r_zip), "")):
                    dlg.export_recordings()
                win.jobs.pending["export"][0].result(timeout=5)
                win.jobs.poll()
                self.assertTrue(r_zip.is_file())
            finally:
                dlg.close()
                win.jobs.close()
                win.close()
                self.app.processEvents()

    def test_layout_preview_dirty_prompt_and_pipeline_recorder_draft(self):
        from PySide6.QtWidgets import QDialog, QMessageBox
        from src.gui.dialogs.ai_analysis import AnalysisDialog
        from src.gui.dialogs.device_selector import DeviceSelector
        from src.gui.dialogs.layout_preview import LayoutPreview
        from src.gui.dialogs.pipeline_recorder import PipelineRecorderDialog

        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            win = self._make_stub_window(runtime)
            try:
                preview = LayoutPreview(win)
                preview.show()
                preview._dirty = True
                with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as ask:
                    preview.done(QDialog.DialogCode.Accepted)
                ask.assert_called_once()
                self.assertTrue(preview.isVisible())
                preview._dirty = False
                preview.close()

                # PipelineRecorderDialog offline step recording -> generated_nodes
                img = Image.new("RGB", (360, 640), "white")
                rec_dlg = PipelineRecorderDialog(win, initial_image=img)
                rec_dlg.toggle_recording()
                rec_dlg._on_screen_tapped(180, 320)
                rec_dlg._on_screen_swiped(180, 500, 180, 200)
                rec_dlg.record_wait()
                rec_dlg.record_back()
                self.assertEqual(len(rec_dlg.steps), 4)
                rec_dlg.undo_step()
                self.assertEqual(len(rec_dlg.steps), 3)
                rec_dlg.generate_draft()
                self.assertEqual(len(rec_dlg.generated_nodes), 3)
                rec_dlg.close()

                # AnalysisDialog cleans up signal on close
                ai_dlg = AnalysisDialog(win, AISettings("openai", "gpt-4o-mini"))
                ai_dlg.close()

                # DeviceSelector renders discovered devices without crashing
                fake_dev = SimpleNamespace(address="127.0.0.1:5555", adb_path=Path("adb.exe"), name="MuMu")
                with mock.patch("src.services.maa_service.discover", return_value=[fake_dev]):
                    dev_dlg = DeviceSelector(win)
                    dev_dlg.scan()
                    win.jobs.pending["device"][0].result(timeout=5)
                    win.jobs.poll()
                    self.assertEqual(dev_dlg.devices.count(), 1)
                    dev_dlg.close()
            finally:
                win.jobs.close()
                win.close()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
