"""Tests for proven-top scan entry and count reconciliation gating."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maacourse.chapter_scan import ChapterScan
from maacourse.flow_media import ContentBlock


def frame():
    return np.full((1280, 720, 3), 245, dtype=np.uint8)


def scan_with(nav):
    session = SimpleNamespace(nav=nav, history=SimpleNamespace(records=mock.Mock()),
                              address="test", chapter="1.1", run_id="run-1")
    return ChapterScan(session, frame())


def base_nav(**overrides):
    nav = mock.Mock()
    nav.course_path = "demo"
    nav.course = {"name": "测试"}
    nav.content_profile = None
    nav.declared_kinds = frozenset()
    nav.app_package = "com.chaoxing.mobile"
    nav.foreground_activity.return_value = "com.chaoxing.mobile/.ChapterDetailActivity"
    nav.flow_page.return_value = True
    nav.video_load_error.return_value = None
    nav.video_body_top.return_value = 250
    nav.video_markers.return_value = []
    nav.play_buttons.return_value = []
    nav.report = mock.Mock()
    nav.device.address = "test"
    nav.device.network_state.return_value = "validated_default_network"
    nav.device_call.side_effect = lambda method, *args, **kwargs: method(*args, **kwargs)
    for key, value in overrides.items():
        setattr(nav, key, value)
    return nav


class TopProofTests(unittest.TestCase):
    def test_ensure_top_leaves_a_just_activated_tab_alone(self):
        nav = base_nav()
        nav.video_edges.return_value = (False, False)
        scan = scan_with(nav)
        scan.container = "label:2课件"
        image = frame()
        with mock.patch.object(scan, "reenter") as reenter:
            result = scan.ensure_top(image)
        self.assertIs(result, image)
        nav.scroll.assert_not_called()
        reenter.assert_not_called()

    def test_ensure_top_scrolls_until_video_edges_proves_the_top(self):
        state = {"top": False, "scrolls": 0}
        nav = base_nav()
        nav.video_edges.side_effect = lambda _f: (state["top"], False)
        nav.same_list.return_value = False

        def scroll(image, **_kwargs):
            state["scrolls"] += 1
            if state["scrolls"] >= 2:
                state["top"] = True
            return image

        nav.scroll.side_effect = scroll
        scan = scan_with(nav)
        result = scan.ensure_top(frame())
        self.assertIsNotNone(result)
        self.assertEqual(state["scrolls"], 2)

    def test_ensure_top_reenters_when_no_upward_swipe_moves(self):
        nav = base_nav()
        nav.video_edges.side_effect = lambda _f: (False, False)
        nav.same_list.return_value = True
        scan = scan_with(nav)
        reentered = frame()

        def reenter():
            nav.video_edges.side_effect = lambda _f: (True, False)
            return reentered

        with mock.patch.object(scan, "reenter", side_effect=reenter) as patched:
            result = scan.ensure_top(frame())
        patched.assert_called_once()
        self.assertIs(result, reentered)

    def test_early_count_reconcile_ignores_unbound_markers(self):
        from maacourse.device import Match

        nav = base_nav()
        nav.video_edges.return_value = (True, False)
        nav.expected_pending = 3
        nav.video_markers.return_value = [(Match((7, 700, 145, 47), .81), True)]
        scan = scan_with(nav)
        blocks = [ContentBlock("quiz", float(100 * index), f"quiz{index}", "pending", "内嵌测验",
                               boundary_hint=True, target_confirmed=True,
                               anchor_span=(100.0 * index, 100.0 * index + 40))
                  for index in (1, 2)]
        scanned = []

        def viewports(_nav, _frame, *, coverage=None, **_kwargs):
            coverage.update(top=True, bottom=True, offsets=[0], visible_end=1280, gaps=0)
            for _ in range(3):
                scanned.append(_frame)
                yield _frame, 0

        with mock.patch("maacourse.chapter_scan.chapter_viewports", side_effect=viewports), \
             mock.patch("maacourse.chapter_scan.viewport_scene", return_value=blocks), \
             mock.patch("maacourse.chapter_scan.quiz_footers", return_value=[]):
            scan.read_inventory(frame())

        # Two recognized quizzes plus one unbound marker reach the badge count, but the
        # marker may still bind below; the scan must not stop on that coincidence.
        self.assertEqual(len(scanned), 3)

    def test_unproven_top_is_not_reconciled_by_the_directory_count(self):
        nav = base_nav()
        nav.video_edges.return_value = (True, False)  # ensure_top passes control to the scan
        nav.expected_pending = 4
        scan = scan_with(nav)
        blocks = [ContentBlock("quiz", 100.0 * index, f"quiz{index}", "pending", "内嵌测验",
                               boundary_hint=True, target_confirmed=True,
                               anchor_span=(100.0 * index, 100.0 * index + 40))
                  for index in range(1, 5)]

        def viewports(_nav, _frame, *, coverage=None, **_kwargs):
            coverage.update(top=False, bottom=True, offsets=[0], visible_end=1280, gaps=0)
            yield _frame, 0

        with mock.patch("maacourse.chapter_scan.chapter_viewports", side_effect=viewports), \
             mock.patch("maacourse.chapter_scan.viewport_scene", return_value=blocks), \
             mock.patch("maacourse.chapter_scan.quiz_footers", return_value=[]):
            rows, coverage, _last = scan.read_inventory(frame())

        self.assertEqual(len(rows), 4)
        self.assertFalse(coverage.get("reconciled"))
        self.assertEqual(coverage.get("reconcile_status"), "unverified_top")
        self.assertIn("目录计数不能作为收口证据", coverage.get("needs_review_reason", ""))


if __name__ == "__main__":
    unittest.main()