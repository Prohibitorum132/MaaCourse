"""Regression tests for the 6 user-reported field issues."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maacourse.chapter_scan import ChapterScan
from maacourse.device import Match
from maacourse.environment import inspect_environment
from maacourse.flow_media import ContentBlock, chapter_viewports
from maacourse.locator import CourseLocator, Strategy
from maacourse.navigation import CourseNavigation
from maacourse.progress import ProgressHistory
from maacourse.quiz import move_quiz
from maacourse.viewport import ScanBudget, ScanBudgetExceeded
from tests.support.synthetic_page import SyntheticPage, make_textured_canvas
from tests.test_environment import FakeDevice, _default_shell


class UserFeedbackFixesTests(unittest.TestCase):
    def test_dark_desktop_wallpaper_outside_chaoxing_does_not_block(self):
        dark_desktop = np.full((1280, 720, 3), 20, dtype=np.uint8)
        shell = _default_shell(**{
            "settings get secure ui_night_mode": "1",
            "dumpsys activity activities": "  mResumedActivity: ActivityRecord{abc u0 com.android.launcher3/.Launcher t1}\n",
        })
        report = inspect_environment(FakeDevice(dark_desktop, shell), verified_versions={"chaoxing": ["6.3.7"]})
        by_key = {c.key: c for c in report.checks}
        self.assertEqual(by_key["night_mode"].level, "ok")
        self.assertNotEqual(report.level(), "block")

        # Inside Chaoxing, a genuinely dark screen must still block
        shell_in_app = _default_shell(**{
            "settings get secure ui_night_mode": "1",
            "dumpsys activity activities": "  mResumedActivity: ActivityRecord{abc u0 com.chaoxing.mobile/.MainActivity t2}\n",
        })
        report_in_app = inspect_environment(FakeDevice(dark_desktop, shell_in_app), verified_versions={"chaoxing": ["6.3.7"]})
        by_key_in_app = {c.key: c for c in report_in_app.checks}
        self.assertEqual(by_key_in_app["night_mode"].level, "block")

    def test_find_course_entry_uses_template_on_primary_tab_and_restores_tab_safely(self):
        frame = np.full((1280, 720, 3), 245, dtype=np.uint8)
        nav = CourseNavigation(mock.Mock(address="emu-1"), report=mock.Mock(), diagnostics=mock.Mock())
        nav.course["name"] = "test"
        nav.course["entry"] = {"template": "custom/test.png", "roi": [0.1, 0.1, 0.8, 0.8], "threshold": 0.8}
        nav.locator = CourseLocator(nav, nav.course)

        list_anchor = Match((30, 120, 120, 40), 0.99)
        entry_hit = Match((120, 420, 220, 40), 0.94)
        tapped = []

        nav.common_best = mock.Mock(side_effect=lambda _f, name: list_anchor if name == "course_list" else None)
        nav.course_match = mock.Mock(side_effect=lambda _f, kind: entry_hit if kind == "entry" else None)
        nav.tap = mock.Mock(side_effect=lambda hit: tapped.append(hit))
        nav.capture = mock.Mock(return_value=frame)
        tab_mine = Match((40, 120, 120, 36), 0.95)
        tab_teach = Match((200, 120, 120, 36), 0.95)
        nav.course_list_tabs = mock.Mock(return_value=[("我学的课", tab_mine), ("我教的课", tab_teach)])

        def fake_scan_list(img, inspect, **_kwargs):
            return inspect(img)

        nav.scan_list = mock.Mock(side_effect=fake_scan_list)
        with mock.patch.object(nav.locator, "_ocr", return_value=[]):
            found = nav.find_course_entry(frame)

        self.assertEqual(found, entry_hit)
        self.assertEqual(nav.locator.strategy["entry"], Strategy.TEMPLATE)
        # Switched to '我教的课' to check OCR, then restored '我学的课' before template fallback!
        self.assertEqual(tapped, [tab_teach, tab_mine])

    def test_find_course_entry_tab_switch_does_not_crash_on_missing_course_list_anchor(self):
        frame_mine = np.full((1280, 720, 3), 245, dtype=np.uint8)
        frame_teach = np.full((1280, 720, 3), 240, dtype=np.uint8)
        nav = CourseNavigation(mock.Mock(address="emu-1"), report=mock.Mock(), diagnostics=mock.Mock())
        nav.course["name"] = "形势与政策1"
        nav.course["entry"] = {}
        nav.locator = CourseLocator(nav, nav.course)

        list_anchor = Match((30, 120, 120, 40), 0.99)
        tab_mine = Match((40, 120, 120, 36), 0.95)
        tab_teach = Match((200, 120, 120, 36), 0.95)
        target_hit = Match((120, 380, 220, 36), 0.96)
        current_tab = {"frame": frame_mine}

        def fake_tap(hit):
            if hit == tab_teach:
                current_tab["frame"] = frame_teach
            elif hit == tab_mine:
                current_tab["frame"] = frame_mine

        nav.tap = mock.Mock(side_effect=fake_tap)
        nav.capture = mock.Mock(side_effect=lambda: current_tab["frame"])
        # Note: common_best("course_list") ONLY matches on frame_mine, NOT on frame_teach!
        nav.common_best = mock.Mock(
            side_effect=lambda f, name: list_anchor if name == "course_list" and f is frame_mine else None
        )
        nav.course_list_tabs = mock.Mock(return_value=[("我学的课", tab_mine), ("我教的课", tab_teach)])
        nav.scan_list = mock.Mock(side_effect=lambda img, inspect, **_kw: inspect(img))

        def fake_ocr(img, _area):
            if img is frame_teach:
                return [SimpleNamespace(text="形势与政策1", box=target_hit.box, score=0.96)]
            return []

        with mock.patch.object(nav.locator, "_ocr", side_effect=fake_ocr):
            found = nav.find_course_entry(frame_mine)
        self.assertEqual(found.box, target_hit.box)

    def test_move_quiz_probes_reverse_and_smaller_distance_when_overshooting(self):
        canvas = make_textured_canvas(3200, width=720, seed=19)
        page = SyntheticPage(canvas, viewport_height=1280, ratio=1.0)
        area = (0.06, 0.20, 0.88, 0.80)
        start_frame = page.render()
        scroll_calls = []

        def fake_scroll(cur, *, start=0.83, end=0.60, settle=0.65, **_kw):
            scroll_calls.append((round(start, 3), round(end, 3)))
            return page.scroll(cur, start=start, end=end)

        nav = SimpleNamespace(
            scroll=fake_scroll,
            capture=page.render,
            pause=lambda _s: None,
            flow_page=lambda _f: True,
            content_layout="chapter_content_flow",
            active_content_tab=None,
            quiz_heading=None,
            quiz_scope=None,
            same_list=CourseNavigation.same_list,
            common_best=lambda _f, _name: None,
            common_matches=lambda _f, _name: (),
        )

        # Simulate initial large swipe failing overlap (returns None on first swipe),
        # then reverse swipe restores start_frame, and smaller step (0.15) measures real shift!
        orig_list_shift = CourseNavigation.list_shift

        def controlled_list_shift(before, after, a, direction):
            # Force initial large 0.23 swipe (offset > 220) to fail overlap so adaptive smaller step kicks in
            real = orig_list_shift(before, after, a, direction)
            if real is not None and real > 220:
                return None
            return real

        nav.list_shift = controlled_list_shift

        with mock.patch("maacourse.quiz.sparse_quiz_shift", return_value=None):
            after, shift = move_quiz(nav, start_frame, start_frame, area, down=True, distance=0.23)

        self.assertGreater(shift, 0)
        self.assertLessEqual(shift, 220)
        # Confirmed adaptive flow: initial 0.23 down -> reverse up -> smaller 0.15 down
        self.assertGreaterEqual(len(scroll_calls), 3)
        self.assertGreater(scroll_calls[0][0], scroll_calls[0][1])  # down
        self.assertLess(scroll_calls[1][0], scroll_calls[1][1])     # reverse up

    def test_chapter_scan_retries_single_dropped_swipe_and_measures_exact_shift(self):
        canvas = make_textured_canvas(3600, width=720, seed=31)
        page = SyntheticPage(canvas, viewport_height=1280, ratio=0.80)
        first = page.render()
        swipes = {"count": 0}

        def fake_scroll(cur, *, start, end, settle=0.55, lane=None):
            swipes["count"] += 1
            if swipes["count"] == 1:
                return cur.copy()
            return page.scroll(cur, start=start, end=end)

        nav = SimpleNamespace(
            course={"name": "测验快进测试"},
            device=SimpleNamespace(match=lambda *_a, **_k: [], recognize=lambda *_a, **_k: (), network_state=lambda: "ok"),
            annotations=None,
            active_chapter="2.3",
            active_content_tab="body",
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_edges=lambda _f: (page.offset == 0, page.offset == page.max_offset),
            video_scrollbar=lambda _f: None,
            scroll=fake_scroll,
            capture=page.render,
            pause=lambda _s: None,
            check_cancelled=lambda: None,
            common_best=lambda _f, name: Match((100, 400, 200, 40), 0.95) if name == "quiz_form_start" and page.offset == 0 else None,
            passive_content_body=lambda _f: True,
            chapter_tab_coverage=None,
            video_body_top=lambda _f: 254,
            list_shift=CourseNavigation.list_shift,
            same_list=CourseNavigation.same_list,
        )
        coverage = {}
        with mock.patch("maacourse.flow_media.chapter_body_loading", return_value=False), \
             mock.patch("maacourse.flow_media.content_scene", return_value=()):
            frames = list(chapter_viewports(nav, first, from_top=True, coverage=coverage, budget=ScanBudget()))

        self.assertTrue(coverage["bottom"])
        self.assertEqual(coverage["gaps"], 0)
        self.assertEqual(frames[-1][1], page.max_offset)
        self.assertGreaterEqual(len(frames), 2)
        self.assertGreater(page.offset, 0)

    def test_chapter_scan_preserves_recognized_blocks_when_budget_exceeded_mid_scan(self):
        from maacourse.chapter_scan import read_only_scan_chapter

        frame = np.full((1280, 720, 3), 245, dtype=np.uint8)
        att_block = ContentBlock("attachment", 420.0, "讲义.pptx", "pending", "附件卡片",
                                 target=Match((100, 400, 300, 40), 0.95), anchor_span=(400, 440), target_confirmed=True)
        nav = SimpleNamespace(
            course={"name": "部分预算测试"},
            course_path="course.json",
            content_layout="chapter_content_flow",
            content_profile={},
            allowed_content={"video", "attachment", "quiz"},
            declared_kinds=frozenset(),
            app_package="com.chaoxing.mobile",
            foreground_activity=lambda: "com.chaoxing.mobile/.ChapterDetailActivity",
            flow_page=lambda _f: True,
            video_load_error=lambda _f: None,
            video_body_top=lambda _f: 254,
            video_markers=lambda _f: [],
            play_buttons=lambda _f: [],
            passive_content_body=lambda _f: True,
            report=mock.Mock(),
            device_call=lambda fn, *a, **k: fn(*a, **k),
            device=SimpleNamespace(address="emu-1", package_version=lambda _p: "6.3.7", network_state=lambda: "validated_default_network"),
        )
        session = SimpleNamespace(
            nav=nav,
            history=SimpleNamespace(records=mock.Mock()),
            address="emu-1",
            course="部分预算测试",
            chapter="2.1",
            run_id="run-1",
            allow_skip_continue=True,
        )
        nav.progress_history = session.history
        scan = ChapterScan(session, frame)

        def fake_viewports(_nav, start, *, coverage=None, **_kw):
            coverage.update(top=True, bottom=False, offsets=[0], visible_end=1280, gaps=0)
            yield start, 0
            raise ScanBudgetExceeded("单容器扫描超过上限")

        with mock.patch("maacourse.chapter_scan.chapter_viewports", side_effect=fake_viewports), \
             mock.patch("maacourse.chapter_scan.viewport_scene", return_value=[att_block]), \
             mock.patch("maacourse.chapter_scan.quiz_footers", return_value=[]):
            rows, coverage, _ = scan.read_inventory(frame)
            summary = read_only_scan_chapter(nav, session.chapter, frame, run_id=session.run_id)

        # Already-discovered attachment must be preserved for execution instead of dropping the whole chapter!
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["kind"], "attachment")
        self.assertEqual(coverage["end_evidence"], "budget_partial")
        self.assertIn("budget_exceeded", coverage)
        self.assertEqual((summary["found"], summary["needs_review"]), (1, 1))

    def test_maybe_initial_sync_chapters_runs_only_once_when_no_cached_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            history = ProgressHistory(Path(tmp) / "learning.sqlite3")
            frame = np.full((1280, 720, 3), 245, dtype=np.uint8)
            nav = CourseNavigation(mock.Mock(address="emu-1"), report=mock.Mock(), diagnostics=mock.Mock())
            nav.course["chapter_scope"] = "all"
            nav.course["chapters"] = []
            nav.progress_history = history
            nav.capture = mock.Mock(return_value=frame)
            nav.sync_chapter_badges = mock.Mock(return_value=(3, 8, 8))

            # Before any data exists: _has_saved_chapter_data() is False -> runs sync once
            nav._had_chapter_data = nav._has_saved_chapter_data()
            self.assertFalse(nav._had_chapter_data)
            nav.maybe_initial_sync_chapters(frame)
            nav.sync_chapter_badges.assert_called_once()

            # Second call in same session -> skipped
            nav.maybe_initial_sync_chapters(frame)
            nav.sync_chapter_badges.assert_called_once()

            # New navigation instance AFTER data was saved -> skipped immediately!
            history.save_chapter_badges("emu-1", nav.course_path, {"1.1": True})
            nav2 = CourseNavigation(mock.Mock(address="emu-1"), report=mock.Mock(), diagnostics=mock.Mock())
            nav2.course["chapter_scope"] = "all"
            nav2.course["chapters"] = []
            nav2.progress_history = history
            nav2.sync_chapter_badges = mock.Mock(return_value=(3, 8, 8))
            nav2._had_chapter_data = nav2._has_saved_chapter_data()
            self.assertTrue(nav2._had_chapter_data)
            nav2.maybe_initial_sync_chapters(frame)
            nav2.sync_chapter_badges.assert_not_called()


if __name__ == "__main__":
    unittest.main()
