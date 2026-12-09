"""Tests for the opt-in reading task-point probe adapter."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maacourse.chapter_scan import ChapterScan
from maacourse.content_adapters import CONTENT_ADAPTERS
from maacourse.device import Match
from maacourse.flow_media import ContentBlock, ReadingTarget, reading_blocks
from maacourse.layouts import CONTENT_TYPES, enabled_content
from maacourse.progress import ProgressHistory, ReviewRequired
from maacourse.reading import _marker_done, run_reading


def frame(height=1280, width=720):
    return np.full((height, width, 3), 248, dtype=np.uint8)


def nav_stub(markers, *, lines=(), allowed={"reading"}):
    return SimpleNamespace(
        allowed_content=allowed,
        video_body_top=lambda _f: 253,
        video_markers=lambda _f: list(markers),
        foreground_activity=lambda: "com.chaoxing.mobile/.ChapterDetailActivity",
        app_package="com.chaoxing.mobile",
    )


class ReadingInventoryTests(unittest.TestCase):
    def test_pending_marker_with_card_text_becomes_a_reading_block(self):
        markers = [(Match((7, 500, 145, 47), .81), True)]
        nav = nav_stub(markers)
        lines = [SimpleNamespace(text="Para. 1", box=(38, 600, 180, 32), score=.95)]
        with mock.patch("maacourse.flow_media.text_in_body", return_value=lines):
            blocks = reading_blocks(nav, frame(), ())
        self.assertEqual(len(blocks), 1)
        block = blocks[0]
        self.assertEqual((block.kind, block.status), ("reading", "pending"))
        self.assertTrue(block.target_confirmed)
        self.assertIsInstance(block.target, ReadingTarget)
        self.assertEqual(block.target.box[1], 592)

    def test_marker_bound_to_a_video_is_not_promoted(self):
        marker = Match((7, 477, 145, 47), .81)
        video = ContentBlock("video", 500, "视频", "pending", "同一内容块内的任务点和播放入口",
                             target=mock.Mock(), boundary_hint=True, target_confirmed=True,
                             anchor_span=(480, 900))
        lines = [SimpleNamespace(text="视频标题", box=(38, 600, 180, 32), score=.95)]
        with mock.patch("maacourse.flow_media.text_in_body", return_value=lines):
            self.assertEqual(reading_blocks(nav_stub([(marker, True)]), frame(), (video,)), ())

    def test_marker_without_readable_card_stays_unknown(self):
        markers = [(Match((7, 500, 145, 47), .81), True)]
        with mock.patch("maacourse.flow_media.text_in_body", return_value=[]):
            self.assertEqual(reading_blocks(nav_stub(markers), frame(), ()), ())

    def test_done_marker_is_emitted_as_evidence_only(self):
        markers = [(Match((7, 500, 145, 47), .81), False)]
        with mock.patch("maacourse.flow_media.text_in_body", return_value=[]):
            blocks = reading_blocks(nav_stub(markers), frame(), ())
        self.assertEqual(len(blocks), 1)
        self.assertEqual((blocks[0].kind, blocks[0].status), ("reading", "done"))
        self.assertFalse(blocks[0].target_confirmed)

    def test_reading_is_opt_in_and_registered(self):
        self.assertIn("reading", CONTENT_TYPES)
        self.assertIn("reading", CONTENT_ADAPTERS)
        self.assertNotIn("reading", enabled_content({"name": "默认课程"}))
        self.assertIn("reading", enabled_content({"name": "课程", "enabled_content": ["video", "reading"]}))


class ReadingProbeTests(unittest.TestCase):
    def test_marker_done_uses_the_same_anchor_only(self):
        scan = SimpleNamespace(offset=1000, tolerance=9,
                               nav=SimpleNamespace(video_markers=lambda _f: [
                                   (Match((7, 100, 145, 47), .81), True),
                                   (Match((7, 300, 145, 47), .81), False),
                               ]))
        self.assertTrue(_marker_done(scan, 1324, frame()))
        self.assertFalse(_marker_done(scan, 1124, frame()))
        self.assertFalse(_marker_done(scan, 900, frame()))

    def test_probe_returns_done_when_the_marker_turns_green(self):
        nav = SimpleNamespace(
            read_only=False,
            app_package="com.chaoxing.mobile",
            foreground_activity=mock.Mock(return_value="com.chaoxing.mobile/reader.ReaderActivity"),
            capture=mock.Mock(return_value=frame()),
            click=mock.Mock(),
            pause=mock.Mock(),
            send_back=mock.Mock(),
            video_edges=mock.Mock(return_value=(True, True)),
        )
        block = ContentBlock("reading", 500, "阅读任务点", "pending", "待完成",
                             ReadingTarget((30, 592, 660, 48), Match((7, 500, 145, 47), .81), 500),
                             boundary_hint=True, target_confirmed=True, anchor_span=(550, 720))
        done = ContentBlock("reading", 500, "阅读任务点", "done", "任务点已完成",
                            ReadingTarget((0, 0, 0, 0), Match((7, 500, 145, 47), .81), 500),
                            boundary_hint=True, anchor_span=(491, 509))
        scan = SimpleNamespace(
            nav=nav, offset=0, tolerance=9, frame=frame(), metrics={},
            update=mock.Mock(),
            require_chapter=lambda f: f,
            restore_block_page=mock.Mock(return_value=frame()),
            locate=mock.Mock(return_value=done),
        )
        with mock.patch("maacourse.reading._wait_reader", return_value=("in_app", frame(), "reader")), \
             mock.patch("maacourse.reading._scroll_reader"), \
             mock.patch("maacourse.reading._marker_done", return_value=True):
            after, status, evidence = run_reading(scan, {"anchor_y": 500, "content_id": "r"}, block)
        self.assertEqual(status, "done")
        self.assertIn("短停留", evidence)
        scan.update.assert_called()
        nav.click.assert_called_once()

    def test_probe_aborts_when_an_external_app_opens(self):
        nav = SimpleNamespace(
            read_only=False,
            app_package="com.chaoxing.mobile",
            foreground_activity=mock.Mock(return_value="com.chaoxing.mobile/reader.ReaderActivity"),
            capture=mock.Mock(return_value=frame()),
            click=mock.Mock(),
            pause=mock.Mock(),
            send_back=mock.Mock(),
            video_edges=mock.Mock(return_value=(True, True)),
        )
        block = ContentBlock("reading", 500, "阅读任务点", "pending", "待完成",
                             ReadingTarget((30, 592, 660, 48), Match((7, 500, 145, 47), .81), 500),
                             boundary_hint=True, target_confirmed=True, anchor_span=(550, 720))
        scan = SimpleNamespace(nav=nav, offset=0, tolerance=9, frame=frame(), metrics={},
                               update=mock.Mock(), restore_block_page=mock.Mock(return_value=frame()))
        with mock.patch("maacourse.reading._wait_reader",
                        return_value=("left_app", frame(), "cn.wps.moffice_eng/.Reader")):
            with self.assertRaisesRegex(ReviewRequired, "离开了学习通"):
                run_reading(scan, {"anchor_y": 500, "content_id": "r"}, block)
        nav.send_back.assert_called_once()


class ReadingExecutionTests(unittest.TestCase):
    def test_execute_runs_the_reading_adapter_end_to_end(self):
        frame = np.full((1280, 720, 3), 245, dtype=np.uint8)
        state = {"clicked": False}

        def activity():
            return ("com.chaoxing.mobile/reader.ReaderActivity" if state["clicked"]
                    else "com.chaoxing.mobile/.ChapterDetailActivity")

        def markers(_frame):
            return [(Match((7, 500, 145, 47), .81), not state["clicked"])]

        nav = mock.Mock()
        nav.course_path = "demo"
        nav.course = {"name": "阅读测试"}
        nav.content_profile = None
        nav.app_package = "com.chaoxing.mobile"
        nav.allowed_content = {"reading"}
        nav.declared_kinds = frozenset()
        nav.foreground_activity.side_effect = activity
        nav.flow_page.return_value = True
        nav.video_load_error.return_value = None
        nav.video_body_top.return_value = 250
        nav.video_markers.side_effect = markers
        nav.common_matches.return_value = []
        nav.play_buttons.return_value = []
        nav.capture.return_value = frame
        nav.pause = mock.Mock()
        nav.click.side_effect = lambda _point: state.update(clicked=True)
        nav.device.address = "test"
        nav.device.network_state.return_value = "validated_default_network"
        nav.device_call.side_effect = lambda method, *args, **kwargs: method(*args, **kwargs)

        with TemporaryDirectory() as tmp:
            history = ProgressHistory(Path(tmp) / "learning.sqlite3")
            session = SimpleNamespace(nav=nav, history=history, address="test",
                                      course="阅读测试", chapter="1.1", run_id="run-1",
                                      allow_skip_continue=False)
            scan = ChapterScan(session, frame)
            scan.rows = [{
                "content_id": "anchor:read:body", "kind": "reading", "label": "阅读任务点",
                "status": "pending", "evidence": "待完成", "anchor_y": 500.0,
                "anchor_span": (550, 700), "fingerprint": "", "aspect_ratio": None,
                "state": "pending", "legacy_id": None, "ordinal": 1,
                "prev_id": None, "next_id": None,
            }]
            pending = ContentBlock(
                "reading", 500, "阅读任务点", "pending", "待完成，标题：章节测验",
                ReadingTarget((30, 592, 660, 48), Match((7, 500, 145, 47), .81), 500),
                boundary_hint=True, target_confirmed=True, anchor_span=(550, 700),
            )
            done = ContentBlock(
                "reading", 500, "阅读任务点", "done", "任务点已完成",
                ReadingTarget((0, 0, 0, 0), Match((7, 500, 145, 47), .81), 500),
                boundary_hint=True, anchor_span=(550, 700),
            )

            def viewports(_nav, _frame, *, from_top=True, coverage=None, **_kwargs):
                if coverage is not None:
                    coverage.update(top=True, bottom=True, offsets=[0], visible_end=1280, gaps=0)
                yield _frame, 0

            def scene(_nav, _frame, _offset, previous=None):
                return [done if state["clicked"] else pending]

            with mock.patch("maacourse.chapter_scan.chapter_viewports", side_effect=viewports), \
                 mock.patch("maacourse.chapter_scan.viewport_scene", side_effect=scene):
                scan.execute(frame)

        self.assertEqual(scan.summary()["processed"], 1)
        self.assertEqual(scan.rows[0]["status"], "done")
        self.assertIn("短停留", scan.rows[0]["evidence"])
        self.assertTrue(state["clicked"])


if __name__ == "__main__":
    unittest.main()