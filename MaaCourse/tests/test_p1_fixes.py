"""Regression tests for P1 fixes: SQLite WAL/pruning, GUI lifecycle/performance, AI client, and scan guards."""

from __future__ import annotations

from contextlib import closing
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest import mock
from urllib.error import HTTPError

import numpy as np

from maacourse.ai import (
    AIRequestError,
    AISettings,
    AnalysisResult,
    analyze_image,
    request_json,
    request_text_json,
    send_json,
)
from maacourse.container_coverage import HorizontalTabs
from maacourse.device import CourseError, Match
from maacourse.diagnostics import diagnostic_files, prune
from maacourse.learning_record import LearningRecordStore
from maacourse.progress import ProgressHistory
from maacourse.shift_estimate import ShiftEstimate
from maacourse.tasks import TaskStore
from maacourse.viewport import ViewportTracker

PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-png-data"


class P1DatabaseAndPruningTests(unittest.TestCase):
    def test_progress_history_enables_wal_mode(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = ProgressHistory(root / "progress.sqlite3")
            with closing(sqlite3.connect(history.path)) as conn:
                mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            self.assertEqual(str(mode).lower(), "wal")

    def test_publish_chapter_scan_preserves_viewed_status_and_updates_timestamp(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "learning.sqlite3"
            ProgressHistory(db_path)
            record = LearningRecordStore(db_path)
            key = ("dev-1", "course-1", "1.1")
            block = {
                "content_id": "att-1",
                "legacy_id": None,
                "kind": "attachment",
                "label": "第一讲.pdf",
                "status": "viewed",
                "evidence": "opened",
                "anchor_y": 200.0,
                "anchor_span": [180.0, 240.0],
                "fingerprint": "fp1",
                "prev_id": None,
                "next_id": None,
                "state": "viewed",
                "aspect_ratio": 1.0,
                "ordinal": 0,
            }
            record.publish_chapter_scan(key, "flow", "scan-1", {"v": 1}, {"bottom": True}, [dict(block)])
            with closing(sqlite3.connect(record.path)) as conn:
                conn.execute("UPDATE chapter_content SET updated_at = '2000-01-01T00:00:00Z'")
                conn.commit()

            rescanned = dict(block, status="pending", label="第一讲.pdf（重扫）")
            record.publish_chapter_scan(key, "flow", "scan-2", {"v": 1}, {"bottom": True}, [rescanned])
            self.assertEqual(rescanned["status"], "viewed")
            with closing(sqlite3.connect(record.path)) as conn:
                row = conn.execute(
                    "SELECT status, updated_at FROM chapter_content WHERE content_id='att-1'"
                ).fetchone()
            self.assertEqual(row[0], "viewed")
            self.assertNotEqual(row[1], "2000-01-01T00:00:00Z")

    def test_task_store_prunes_terminal_quiz_references_and_releases_completed_with_skips_snapshots(self):
        with TemporaryDirectory() as tmp:
            store = TaskStore(Path(tmp) / "tasks.sqlite3")
            t_old = "task-old"
            t_active = "task-active"
            with closing(store.connection()) as db, db:
                db.execute(
                    """INSERT INTO tasks
                       (id, adb, serial, course_path, course_name, chapter, mode, scheduled, created, started, finished, state, detail)
                       VALUES (?, '', '127.0.0.1:5555', 'c1.json', '旧课', NULL, 'watch', 100.0, 100.0, 100.0, 100.0, 'completed_with_skips', 'done')""",
                    (t_old,),
                )
                db.execute(
                    """INSERT INTO tasks
                       (id, adb, serial, course_path, course_name, chapter, mode, scheduled, created, started, finished, state, detail)
                       VALUES (?, '', '127.0.0.1:5555', 'c2.json', '进行中', NULL, 'watch', 200.0, 200.0, 200.0, 200.0, 'needs_review', 'review')""",
                    (t_active,),
                )
                store.add_event(db, t_old, "snapshot", "old-skip.png")
                store.add_event(db, t_active, "snapshot", "active.png")

            q = SimpleNamespace(number=1, image=None)
            ans = AnalysisResult("单选题", "题干", ("A",), "解析", False)
            store.save_quiz_reference(t_old, "1.1", "quiz-1", q, ans, None)
            store.save_quiz_reference(t_active, "1.1", "quiz-1", q, ans, None)

            protected = store.protected_snapshots()
            self.assertNotIn("old-skip.png", protected)
            self.assertIn("active.png", protected)

            store.prune_diagnostics(before=500.0)
            self.assertEqual(store.quiz_references(t_old), [])
            self.assertEqual(len(store.quiz_references(t_active)), 1)

    def test_diagnostics_includes_and_prunes_recordings_judgments_and_uitree(self):
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            for rel in (
                "maafw.log",
                "judgments/old.png",
                "uitree/dump.xml",
                "recordings/run-1/001.jpg",
                "recordings/run-1/events.jsonl",
            ):
                p = runtime / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"x" * 64)
                os.utime(p, (1000, 1000))

            found = {p.name for p, _ in diagnostic_files(runtime)}
            self.assertTrue({"maafw.log", "old.png", "dump.xml", "001.jpg", "events.jsonl"} <= found)

            prune(runtime, days=1, limit=50, now=500000)
            self.assertTrue((runtime / "maafw.log").exists())
            self.assertFalse((runtime / "judgments/old.png").exists())
            self.assertFalse((runtime / "uitree/dump.xml").exists())
            self.assertFalse((runtime / "recordings/run-1").exists())


class P1AIClientTests(unittest.TestCase):
    def test_settings_base_url_validation_persistence_and_delete_key(self):
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            # 4-arg positional compatibility (provider, model, api_key, runtime)
            legacy = AISettings("openai", "gpt-4o-mini", "sk-test", runtime)
            self.assertEqual(legacy.base_url, "")
            legacy.validate()

            # OpenRouter / Ollama model names accepted for openai/deepseek, blocked for gemini
            AISettings("openai", "Qwen/Qwen2.5-VL:7b", "sk-test", runtime, base_url="http://127.0.0.1:11434/v1/").validate()
            with self.assertRaises(CourseError):
                AISettings("gemini", "bad/model", "key", runtime).validate()
            with self.assertRaises(CourseError):
                AISettings("openai", "gpt-4o-mini", "key", runtime, base_url="ftp://bad.local").validate()
            with self.assertRaises(CourseError):
                AISettings("openai", "gpt-4o-mini", "key", runtime, base_url="https://bad host/v1").validate()

            saved = AISettings("openai", "Qwen/Qwen2.5-VL:7b", "", runtime, base_url="http://127.0.0.1:11434/v1/")
            saved.save()
            loaded = AISettings.load(runtime)
            self.assertEqual(loaded.provider, "openai")
            self.assertEqual(loaded.model, "Qwen/Qwen2.5-VL:7b")
            self.assertEqual(loaded.base_url, "http://127.0.0.1:11434/v1")

            key_file = loaded.key_path()
            key_file.write_bytes(b"encrypted-stub")
            self.assertTrue(key_file.exists())
            loaded.delete_key()
            self.assertFalse(key_file.exists())

    def test_custom_base_url_routing_for_openai_deepseek_and_gemini(self):
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            oa = AISettings("openai", "qwen2.5vl:7b", "ollama-key", runtime, base_url="http://127.0.0.1:11434/v1/")
            chat_resp = {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]}
            with mock.patch("maacourse.ai.send_json", return_value=chat_resp) as send:
                out = request_json(oa, "prompt", PNG_BYTES, {"type": "object"})
            self.assertEqual(out, '{"ok": true}')
            endpoint, headers, payload = send.call_args.args
            self.assertEqual(endpoint, "http://127.0.0.1:11434/v1/chat/completions")
            self.assertEqual(headers, {"Authorization": "Bearer ollama-key"})
            self.assertIn("messages", payload)
            self.assertEqual(payload["response_format"], {"type": "json_object"})

            with mock.patch("maacourse.ai.send_json", return_value=chat_resp) as send:
                out_text = request_text_json(oa, "sys", "user", {"type": "object"})
            self.assertEqual(out_text, '{"ok": true}')
            self.assertEqual(send.call_args.args[0], "http://127.0.0.1:11434/v1/chat/completions")

            ds = AISettings("deepseek", "custom-model", "ds-key", runtime, base_url="https://proxy.example/v1")
            with mock.patch("maacourse.ai.send_json", return_value=chat_resp) as send:
                request_text_json(ds, "sys", "user", {"type": "object"})
            self.assertEqual(send.call_args.args[0], "https://proxy.example/v1/chat/completions")
            self.assertNotIn("thinking", send.call_args.args[2])

            gm = AISettings("gemini", "gemini-2.5-flash", "gm-key", runtime, base_url="https://gem-proxy.example")
            gm_resp = {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}
            with mock.patch("maacourse.ai.send_json", return_value=gm_resp) as send:
                out_gm = request_json(gm, "prompt", PNG_BYTES, {"type": "object"})
            self.assertEqual(out_gm, '{"ok": true}')
            self.assertEqual(
                send.call_args.args[0],
                "https://gem-proxy.example/v1beta/models/gemini-2.5-flash:generateContent",
            )

    def test_send_json_extracts_error_body_and_retries_transient_429(self):
        err_body = json.dumps({"error": {"message": "Rate limit reached for gpt-4o"}}).encode("utf-8")

        def make_http_err(code):
            return HTTPError("https://api.example/v1", code, "Too Many Requests", {}, BytesIO(err_body))

        ok_resp = mock.MagicMock()
        ok_resp.__enter__.return_value = BytesIO(b'{"status": "ok"}')
        ok_resp.__exit__.return_value = False

        with (
            mock.patch("maacourse.ai.urlopen", side_effect=[make_http_err(429), ok_resp]) as mock_open,
            mock.patch("maacourse.ai._sleep_retry") as mock_sleep,
        ):
            data = send_json("https://api.example/v1", {"Authorization": "Bearer k"}, {"a": 1})
        self.assertEqual(data, {"status": "ok"})
        self.assertEqual(mock_open.call_count, 2)
        mock_sleep.assert_called_once()

        # Non-retryable 400 immediately raises with extracted body detail
        bad_body = json.dumps({"error": {"message": "invalid_image_format"}}).encode("utf-8")
        bad_err = HTTPError("https://api.example/v1", 400, "Bad Request", {}, BytesIO(bad_body))
        with (
            mock.patch("maacourse.ai.urlopen", side_effect=bad_err),
            mock.patch("maacourse.ai._sleep_retry") as mock_sleep2,
        ):
            with self.assertRaises(AIRequestError) as ctx:
                send_json("https://api.example/v1", {"Authorization": "Bearer k"}, {"a": 1})
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertIn("invalid_image_format", str(ctx.exception))
        mock_sleep2.assert_not_called()

    def test_null_output_and_gemini_safety_responses_handled_cleanly(self):
        with TemporaryDirectory() as tmp:
            oa = AISettings("openai", "gpt-4o-mini", "sk-test", Path(tmp))
            with mock.patch("maacourse.ai.send_json", return_value={"output": None}):
                with self.assertRaisesRegex(CourseError, "未返回可解析"):
                    analyze_image(oa, PNG_BYTES)

            with mock.patch(
                "maacourse.ai.send_json",
                return_value={"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "no"}]}]},
            ):
                with self.assertRaisesRegex(CourseError, "拒绝"):
                    analyze_image(oa, PNG_BYTES)

            gm = AISettings("gemini", "gemini-2.5-flash", "gm-key", Path(tmp))
            with mock.patch(
                "maacourse.ai.send_json",
                return_value={"candidates": [{"content": None, "finishReason": "SAFETY"}]},
            ):
                with self.assertRaisesRegex(CourseError, "SAFETY"):
                    analyze_image(gm, PNG_BYTES)


class P1ScanGuardTests(unittest.TestCase):
    def test_horizontal_tabs_flags_overflow_not_moved(self):
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        nav = mock.Mock()
        nav.same_list.return_value = True
        nav.dismiss_course_notice.side_effect = lambda img: img
        nav.capture.return_value = frame
        nav.scroll.return_value = frame
        visible = {"video": Match((40, 280, 120, 36), 0.99)}
        tab_map = {"video": (visible["video"], True)}
        with (
            mock.patch("maacourse.container_coverage.tab_text_targets", return_value=tab_map),
            mock.patch("maacourse.tab_contrast.tab_strip_overflows", return_value=True),
        ):
            strip = HorizontalTabs(nav, frame, visible).cover(visible)
        self.assertFalse(strip.moved)
        self.assertEqual(strip.coverage.get("tab_enumeration"), "overflow_not_moved")
        self.assertTrue(strip.coverage.get("needs_review"))

    def test_viewport_tracker_does_not_pollute_ratios_with_consensus_outlier(self):
        tracker = ViewportTracker((0.04, 0.21, 0.90, 0.77), 1280)
        tracker.accepted_ratios = [0.95, 0.96, 0.94]
        nav = mock.Mock()
        nav.video_edges.return_value = (False, False)
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        # Expected displacement for distance=0.24 is ~236px; 660px is ~2.8x outlier!
        est = ShiftEstimate(status="verified", value=660, reason="consensus:ocr+phase", methods={"ocr": 660})
        with mock.patch("maacourse.shift_estimate.estimate_shift", return_value=est):
            res = tracker.measure(
                nav, frame, frame, 1, 0.24,
                same_fn=lambda *_: False,
                blank_fn=lambda *_: None,
                sparse_fn=lambda *_: None,
            )
        self.assertTrue(res.accepted)
        self.assertEqual(res.value, 660)
        self.assertEqual(tracker.accepted_ratios, [0.95, 0.96, 0.94])


class P1GuiLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_course_preview_only_is_cached_without_disk_reread(self):
        from src.core.course_manager import CourseManager

        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            mgr = CourseManager(runtime)
            mgr.save(CourseManager.document() | {"name": "缓存测试课程"})
            courses = mgr.courses()
            self.assertGreaterEqual(len(courses), 1)
            with mock.patch("src.core.course_manager.preview_only", side_effect=AssertionError("should not reread")):
                self.assertFalse(courses[-1].preview_only)

    def test_jobs_lazy_timer_and_abandoned_owner_cleanup(self):
        from PySide6.QtWidgets import QDialog
        from src.gui.worker import Jobs

        parent = QDialog()
        jobs = Jobs(parent)
        self.assertFalse(jobs.timer.isActive())
        done_called = []
        abandoned = []
        gate = Event()
        owner = QDialog()
        owner.show()
        try:
            ok = jobs.submit(
                "connect",
                lambda: (gate.wait(2), "fake-handle")[1],
                lambda r: done_called.append(r),
                lambda e: done_called.append(("err", e)),
                owner=owner,
                on_abandoned=lambda r: abandoned.append(r),
            )
            self.assertTrue(ok)
            self.assertTrue(jobs.timer.isActive())
            owner.reject()
            gate.set()
            jobs.pending["connect"][0].result(timeout=5)
            jobs.poll()
            self.assertEqual(done_called, [])
            self.assertEqual(abandoned, ["fake-handle"])
            self.assertFalse(jobs.timer.isActive())
        finally:
            jobs.close()
            owner.close()
            parent.close()

    def test_pipeline_editor_click_fixed_point_and_dirty_prompt(self):
        from PySide6.QtWidgets import QDialog, QMessageBox
        from maacourse.pipeline_schema import make_blank_pipeline, make_edge, make_node
        from src.core.pipeline_store import PipelineStore
        from src.core.course_manager import CourseManager
        from src.core.events import ActivityLog
        from src.gui.dialogs.pipeline_editor import PipelineEditor
        from src.gui.widgets import DecimalSpinBox
        from src.gui.worker import Jobs

        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            window = QDialog()
            window.pipelines = PipelineStore(runtime)
            window.courses = CourseManager(runtime)
            window.log = ActivityLog()
            window.task_active = lambda: False
            window.jobs = Jobs(window)
            window.devices = SimpleNamespace(current=None)
            doc = make_blank_pipeline("固定点击测试")
            click_node = make_node("click", node_id="click_1", params={"target": "fixed_point", "x": 0.25, "y": 0.75})
            doc["nodes"].append(click_node)
            doc["edges"] = [make_edge("start", "click_1"), make_edge("click_1", "end")]
            saved = window.pipelines.save(doc)
            editor = PipelineEditor(window, initial_id=saved["id"])
            try:
                node_ref = next(n for n in editor.current_doc["nodes"] if n["id"] == "click_1")
                editor._on_node_selected(node_ref)
                spins = editor.findChildren(DecimalSpinBox)
                values = [round(s.value(), 2) for s in spins]
                self.assertIn(0.25, values)
                self.assertIn(0.75, values)

                # Dirty prompt cancels pipeline switch and restores previous picker index
                editor._mark_dirty()
                other_idx = next(
                    i for i in range(editor.pipeline_picker.count())
                    if editor.pipeline_picker.itemData(i) != saved["id"]
                )
                with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as ask_sw:
                    editor.pipeline_picker.setCurrentIndex(other_idx)
                ask_sw.assert_called_once()
                self.assertEqual(editor.pipeline_picker.currentData(), saved["id"])
                self.assertEqual(editor.current_doc["id"], saved["id"])

                # Dirty prompt cancels close when dialog is visible
                editor.show()
                with mock.patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as ask:
                    editor.done(QDialog.DialogCode.Accepted)
                ask.assert_called_once()
                self.assertTrue(editor.isVisible())
                editor._dirty = False
            finally:
                editor.close()
                window.jobs.close()
                window.close()
                self.app.processEvents()

    def test_dark_mode_canvas_and_settings_base_url_clear_key(self):
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtWidgets import QDialog
        from src.core.settings import Settings
        from src.gui.components.pipeline_canvas import PipelineCanvas
        from src.gui.dialogs.pipeline_recorder import RecorderScreenCanvas
        from src.gui.pages.settings import SettingsPage
        from src.gui.theme import apply_theme
        from src.gui.worker import Jobs
        from maacourse.pipeline_schema import make_blank_pipeline

        apply_theme(self.app, "dark")
        canvas = PipelineCanvas()
        canvas.load_pipeline(make_blank_pipeline("暗色测试"))
        canvas.resize(320, 200)
        img = QImage(320, 200, QImage.Format.Format_ARGB32)
        painter = QPainter(img)
        canvas.render(painter)
        painter.end()

        rec = RecorderScreenCanvas()
        rec.resize(240, 200)
        rec.grab()

        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            window = QDialog()
            window.settings = Settings(runtime)
            window.jobs = Jobs(window)
            saved_payload = {}
            window.save_settings = lambda **kw: saved_payload.update(kw)
            page = SettingsPage(window)
            try:
                page.model.setText("gpt-4o-mini")
                page.base_url.setText("http://127.0.0.1:8080/v1")
                key_path = AISettings("openai", "", runtime=runtime).key_path()
                key_path.write_bytes(b"stub-key")
                page.update_key()
                self.assertTrue(page.clear_key_button.isEnabled())
                page.clear_key()
                self.assertFalse(key_path.exists())
                self.assertFalse(page.clear_key_button.isEnabled())
                page.save()
                reloaded = AISettings.load(runtime)
                self.assertEqual(reloaded.base_url, "http://127.0.0.1:8080/v1")
            finally:
                window.jobs.close()
                window.close()
                apply_theme(self.app, "light")
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
