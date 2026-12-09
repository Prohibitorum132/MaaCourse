from contextlib import closing
import json
from pathlib import Path
from sqlite3 import connect
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from maacourse.device import CourseError, Match
from maacourse.environment import Check, EnvironmentReport, inspect_environment, load_verified_versions
from maacourse.tasks import TaskStore


class FakeJob:
    def __init__(self, output=None, *, succeeded=True, error=None):
        self._output = output
        self.succeeded = succeeded
        self._error = error

    def wait(self, **_kwargs):
        if self._error is not None:
            raise self._error
        return self

    def get(self):
        return self._output


class FakeController:
    def __init__(self, responses):
        self.responses = responses
        self.commands = []

    def post_shell(self, command, timeout=3000):
        self.commands.append((command, timeout))
        result = self.responses.get(command)
        if callable(result):
            return result(command, timeout)
        if isinstance(result, FakeJob):
            return result
        if result is None:
            return FakeJob("", succeeded=False)
        return FakeJob(result, succeeded=True)


class FakeDevice:
    def __init__(self, frame, shell_responses, matches=None):
        self._frame = frame
        self.controller = FakeController(shell_responses)
        self._matches = matches or {}

    def screenshot(self, dispatch=None):
        return self._frame

    def wait_job(self, post, dispatch=None, **_kwargs):
        return post().wait()

    def match(self, frame, template, area, threshold, **_kwargs):
        hits = self._matches.get(template, ())
        return [hit for hit in hits if hit.score >= threshold]


def _default_shell(**overrides):
    base = {
        "settings get secure ui_night_mode": "1",
        "settings get system font_scale": "1.0",
        "dumpsys package com.chaoxing.mobile": "  versionCode=100\n  versionName=6.3.7\n",
        "dumpsys connectivity": (
            "Active default network: 100\n"
            "  network{100} Capabilities: INTERNET&VALIDATED\n"
        ),
    }
    base.update(overrides)
    return base


class EnvironmentCheckTests(TestCase):
    def test_all_ok_environment(self):
        frame = np.full((1280, 720, 3), 240, dtype=np.uint8)
        device = FakeDevice(
            frame,
            _default_shell(),
            matches={"chaoxing/my_courses.png": [Match((520, 400, 120, 80), 0.91)]},
        )
        report = inspect_environment(device, verified_versions={"chaoxing": ["6.3.7"]})
        self.assertEqual(report.level(), "ok")
        by_key = {check.key: check for check in report.checks}
        self.assertEqual(set(by_key), {"aspect", "night_mode", "font_scale", "app_version", "network", "anchors"})
        for key, check in by_key.items():
            self.assertEqual(check.level, "ok", (key, check))
        # Verify all shell calls used 3s timeout
        self.assertTrue(all(timeout == 3000 for _, timeout in device.controller.commands))
        roundtrip = EnvironmentReport.from_json(report.to_json())
        self.assertEqual(roundtrip.level(), "ok")
        self.assertEqual(len(roundtrip.checks), 6)

    def test_aspect_landscape_blocks_and_nonstandard_portrait_warns(self):
        landscape = np.full((720, 1280, 3), 240, dtype=np.uint8)
        report = inspect_environment(FakeDevice(landscape, _default_shell()), verified_versions={"chaoxing": ["6.3.7"]})
        by_key = {c.key: c for c in report.checks}
        self.assertEqual(by_key["aspect"].level, "block")
        self.assertEqual(report.level(), "block")

        tall_portrait = np.full((1600, 720, 3), 240, dtype=np.uint8)  # ratio 2.22
        report = inspect_environment(FakeDevice(tall_portrait, _default_shell()), verified_versions={"chaoxing": ["6.3.7"]})
        by_key = {c.key: c for c in report.checks}
        self.assertEqual(by_key["aspect"].level, "warn")
        self.assertEqual(report.level(), "warn")

    def test_night_mode_setting_or_dark_screenshot_blocks(self):
        bright = np.full((1280, 720, 3), 240, dtype=np.uint8)
        report = inspect_environment(
            FakeDevice(bright, _default_shell(**{"settings get secure ui_night_mode": "2"})),
            verified_versions={"chaoxing": ["6.3.7"]},
        )
        by_key = {c.key: c for c in report.checks}
        self.assertEqual(by_key["night_mode"].level, "block")

        dark = np.full((1280, 720, 3), 24, dtype=np.uint8)
        report = inspect_environment(
            FakeDevice(dark, _default_shell(**{"settings get secure ui_night_mode": "1"})),
            verified_versions={"chaoxing": ["6.3.7"]},
        )
        by_key = {c.key: c for c in report.checks}
        self.assertEqual(by_key["night_mode"].level, "block")

    def test_font_scale_and_app_version_and_network_levels(self):
        bright = np.full((1280, 720, 3), 240, dtype=np.uint8)
        shell = _default_shell(**{
            "settings get system font_scale": "1.15",
            "dumpsys package com.chaoxing.mobile": "  versionName=6.9.0\n",
            "dumpsys connectivity": "Active default network: 100\n",  # connected but not VALIDATED
        })
        report = inspect_environment(FakeDevice(bright, shell), verified_versions={"chaoxing": ["6.3.7"]})
        by_key = {c.key: c for c in report.checks}
        self.assertEqual(by_key["font_scale"].level, "warn")
        self.assertEqual(by_key["app_version"].level, "warn")
        self.assertEqual(by_key["network"].level, "warn")
        self.assertEqual(report.level(), "warn")

        shell_blocked = _default_shell(**{
            "dumpsys package com.chaoxing.mobile": "Unable to find package: com.chaoxing.mobile",
            "dumpsys connectivity": "Active default network: none\n",
        })
        report = inspect_environment(FakeDevice(bright, shell_blocked), verified_versions={"chaoxing": ["6.3.7"]})
        by_key = {c.key: c for c in report.checks}
        self.assertEqual(by_key["app_version"].level, "block")
        self.assertEqual(by_key["network"].level, "block")

    def test_anchor_near_threshold_warns(self):
        bright = np.full((1280, 720, 3), 240, dtype=np.uint8)
        # my_courses threshold in recognition.json is 0.82; 0.79 is within 0.05 below threshold
        device = FakeDevice(
            bright,
            _default_shell(),
            matches={"chaoxing/my_courses.png": [Match((520, 400, 120, 80), 0.79)]},
        )
        report = inspect_environment(device, verified_versions={"chaoxing": ["6.3.7"]})
        by_key = {c.key: c for c in report.checks}
        self.assertEqual(by_key["anchors"].level, "warn")
        self.assertIn("改版", by_key["anchors"].message)

    def test_shell_timeout_yields_warn_without_raising(self):
        bright = np.full((1280, 720, 3), 240, dtype=np.uint8)
        timeout_job = FakeJob(error=TimeoutError("shell timed out"))
        course_error_job = FakeJob(error=CourseError("worker timeout"))
        failed_job = FakeJob("", succeeded=False)
        shell = {
            "settings get secure ui_night_mode": timeout_job,
            "settings get system font_scale": course_error_job,
            "dumpsys package com.chaoxing.mobile": timeout_job,
            "dumpsys connectivity": failed_job,
        }
        report = inspect_environment(FakeDevice(bright, shell), verified_versions={"chaoxing": ["6.3.7"]})
        by_key = {c.key: c for c in report.checks}
        for key in ("night_mode", "font_scale", "app_version", "network"):
            self.assertEqual(by_key[key].level, "warn", (key, by_key[key]))
        self.assertEqual(report.level(), "warn")

    def test_verified_versions_file_loads(self):
        versions = load_verified_versions()
        self.assertIn("chaoxing", versions)
        self.assertIsInstance(versions["chaoxing"], list)

    def test_task_store_migrates_and_persists_environment_column(self):
        with TemporaryDirectory() as directory:
            db_path = Path(directory) / "tasks.sqlite3"
            # Create legacy table without environment column
            with closing(connect(db_path)) as db, db:
                db.execute("""
                    CREATE TABLE tasks (
                        id TEXT PRIMARY KEY, adb TEXT, serial TEXT NOT NULL, course_path TEXT NOT NULL,
                        course_name TEXT NOT NULL, chapter TEXT, mode TEXT NOT NULL,
                        scheduled REAL NOT NULL, created REAL NOT NULL,
                        state TEXT NOT NULL, detail TEXT NOT NULL,
                        started REAL, finished REAL
                    )
                """)
            store = TaskStore(db_path)
            task_id = store.enqueue(adb=None, serial="emulator-5554")
            self.assertIsNone(store.get(task_id)["environment"])
            report = EnvironmentReport(
                checks=(Check("aspect", "ok", "正常", "720x1280"),),
                captured_at=1234.5,
            )
            store.save_environment(task_id, report)
            saved = json.loads(store.get(task_id)["environment"])
            self.assertEqual(saved["level"], "ok")
            self.assertEqual(saved["checks"][0]["key"], "aspect")
