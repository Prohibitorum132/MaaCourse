"""Tests for PR-4 task-point count reconciliation across single and multi-tab chapters."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maacourse.chapter_scan import (
    ChapterScan,
    count_pending_rows,
    read_only_scan_chapter,
    reconcile_pending_counts,
)
from maacourse.device import Match
from maacourse.flow_media import ContentBlock
from maacourse.layouts import TABS
from maacourse.navigation import ChapterMatch, CourseNavigation
from maacourse.unknown_content import PLAY_LABEL, TASK_LABEL, UNMAPPED_LABEL


class CountReconcileTests(unittest.TestCase):
    def test_count_pending_rows_follows_strict_counting_rules(self):
        rows = [
            # Counted (4): pending video, pending quiz, pending attachment w/ task marker, unknown pending task marker
            {"kind": "video", "label": "微课1", "status": "pending", "state": "pending", "evidence": "待完成视频"},
            {"kind": "quiz", "label": "章节测验", "status": "pending", "state": "pending", "evidence": "测验表单"},
            {"kind": "attachment", "label": "讲义.pdf", "status": "pending", "state": "pending", "evidence": "任务点附件"},
            {"kind": "unknown", "label": TASK_LABEL, "status": "partial", "state": "partial", "evidence": "橙色任务点"},
            # Excluded: done video, unassigned play entry, unmapped image, orphan quiz footer
            {"kind": "video", "label": "已完成微课", "status": "done", "state": "done", "evidence": "已完成"},
            {"kind": "unknown", "label": PLAY_LABEL, "status": "observed", "state": "observed", "evidence": "未关联"},
            {"kind": "unknown", "label": UNMAPPED_LABEL, "status": "observed", "state": "observed", "evidence": "图片"},
            {"kind": "quiz", "label": "测验末尾", "status": "partial", "state": "partial", "evidence": "尾部"},
        ]
        self.assertEqual(count_pending_rows(rows), 4)

    def test_reconcile_five_outcomes(self):
        # 1) Exact match -> reconciled
        self.assertEqual(reconcile_pending_counts(3, 3, bottom=False), ("reconciled", None))
        # 2) Fewer at bottom -> under + needs_review reason
        status, reason = reconcile_pending_counts(2, 3, bottom=True)
        self.assertEqual(status, "under")
        self.assertIn("2/3", reason)
        # 3) More than expected -> over + needs_review reason
        status, reason = reconcile_pending_counts(4, 3, bottom=True)
        self.assertEqual(status, "over")
        self.assertIn("4/3", reason)
        # 4) expected_pending is None -> fallback to bottom check
        self.assertEqual(reconcile_pending_counts(2, None, bottom=True), ("ok", None))
        self.assertEqual(reconcile_pending_counts(2, None, bottom=False), ("continue", None))
        # 5) expected_pending == 0 -> fallback ok at bottom
        self.assertEqual(reconcile_pending_counts(0, 0, bottom=True), ("ok", None))

    def test_read_only_multi_tab_stops_early_when_cumulative_count_reconciles(self):
        frame = np.full((1280, 720, 3), 245, dtype=np.uint8)
        strip = SimpleNamespace(
            frame=frame,
            moved=False,
            names=("1讲义", "2课件", "3教师微课", "4测验", "5拓展"),
            coverage={"axis": "horizontal", "overflow": True, "labels": ["1讲义", "2课件", "3教师微课", "4测验", "5拓展"]},
        )
        active_tab = {"name": "1讲义"}

        def open_tab(details, chapter_id, activate):
            activate(details)
            return frame

        def activate_tab(img, name, strip=None):
            active_tab["name"] = name
            return frame

        nav = SimpleNamespace(
            course={"name": "毛概"},
            course_path="maogai.json",
            content_layout=TABS,
            content_profile={},
            allowed_content={"video", "attachment", "quiz"},
            declared_kinds=frozenset(),
            app_package="com.chaoxing.mobile",
            foreground_activity=lambda: "com.chaoxing.mobile/.ChapterDetailActivity",
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_body_top=lambda _f: 380,
            video_markers=lambda _f: [],
            play_buttons=lambda _f: [],
            passive_content_body=lambda _f: True,
            report=mock.Mock(),
            device_call=lambda fn, *a, **k: fn(*a, **k),
            device=SimpleNamespace(address="emu-1", package_version=lambda _p: "6.3.7", network_state=lambda: "validated_default_network"),
            chapter_content_tabs=lambda _f: {"1讲义": Match((50, 330, 90, 40), 0.98)},
            active_tab_match=lambda _f, t: Match((50, 330, 90, 40), 0.98) if t == "1讲义" else None,
            cover_chapter_tabs=lambda _f, _t: strip,
            open_chapter_tab=open_tab,
            activate_content_tab=activate_tab,
            capture=lambda: frame,
            expected_pending=2,
            run_id="run-reconcile",
            progress_history=None,
            recorder=None,
        )

        # Tab 1 (1讲义) has 0 pending, Tab 2 (2课件) has 1 pending, Tab 3 (3教师微课) has 1 pending -> reaches expected=2!
        # Tabs 4 and 5 must be skipped_after_reconcile without scanning!
        blocks_by_tab = {
            "1讲义": [],
            "2课件": [ContentBlock("attachment", 500.0, "课件.pptx", "pending", "任务点附件", target_confirmed=True)],
            "3教师微课": [ContentBlock("video", 520.0, "教师微课", "pending", "任务点视频", target_confirmed=True)],
            "4测验": [ContentBlock("quiz", 540.0, "测验", "pending", "测验表单", target_confirmed=True)],
            "5拓展": [],
        }
        scanned_tabs = []

        def fake_viewports(_nav, start, *, coverage=None, **_kw):
            scanned_tabs.append(active_tab["name"])
            coverage.update(top=True, bottom=True, offsets=[0], visible_end=1280, gaps=0, end_evidence="stationary_bottom")
            yield start, 0

        with mock.patch("maacourse.chapter_scan.chapter_viewports", side_effect=fake_viewports), \
             mock.patch("maacourse.chapter_scan.viewport_scene", side_effect=lambda *_a, **_k: blocks_by_tab[active_tab["name"]]), \
             mock.patch("maacourse.chapter_scan.quiz_footers", return_value=[]):
            result = read_only_scan_chapter(nav, "2.1", frame)

        self.assertEqual(scanned_tabs, ["1讲义", "2课件", "3教师微课"])
        self.assertEqual(result["pending_count"], 2)
        self.assertEqual(result["reconcile_status"], "reconciled")
        self.assertEqual(result["needs_review"], 0)
        by_tab = {c["container"]: c for c in result["containers"]}
        self.assertEqual(by_tab["3教师微课"]["end_evidence"], "count_reconciled")
        self.assertEqual(by_tab["4测验"]["end_evidence"], "skipped_after_reconcile")
        self.assertEqual(by_tab["5拓展"]["end_evidence"], "skipped_after_reconcile")

    def test_read_chapter_pending_count_parses_orange_and_green_badges(self):
        nav = CourseNavigation(mock.Mock(address="emu-1"), report=mock.Mock(), diagnostics=mock.Mock())
        row = SimpleNamespace(chapter="1.1.1", box=(100, 500, 200, 32))
        nav.chapter_number_rows = mock.Mock(return_value=[(row, None)])
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)

        entry = ChapterMatch("1.1.1", Match((100, 500, 200, 32), 0.96), pending=True)
        with mock.patch("maacourse.page_preview.PageRecognizer.badge",
                        return_value=SimpleNamespace(label="橙色徽标 4")):
            self.assertEqual(nav._read_chapter_pending_count(frame, entry), 4)

        done_entry = ChapterMatch("1.1", Match((100, 400, 200, 32), 0.96), pending=False)
        self.assertEqual(nav._read_chapter_pending_count(frame, done_entry), 0)


if __name__ == "__main__":
    unittest.main()
