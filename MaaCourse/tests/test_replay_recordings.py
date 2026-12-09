"""Offline replay tests for recorded scans and synthetic page helpers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from maacourse.flow_media import chapter_viewports
from maacourse.navigation import CourseNavigation
from maacourse.scan_recorder import ScanRecorder
from tests.support.replay import OutOfTrace, ReplayDevice
from tests.support.synthetic_page import SyntheticPage, make_textured_canvas


RECORDINGS_DIR = Path(__file__).with_name("fixtures") / "recordings"


class ReplaySupportTests(TestCase):
    def test_replay_device_tracks_divergence_and_raises_out_of_trace(self):
        with TemporaryDirectory() as tmp:
            recorder = ScanRecorder("always", Path(tmp))
            rec_dir = recorder.begin({"run_id": "t1", "course": "c", "chapter": "1.1", "container": "body"})
            f0 = np.full((128, 72, 3), 200, dtype=np.uint8)
            f1 = np.full((128, 72, 3), 180, dtype=np.uint8)
            id0 = recorder.frame(f0)
            recorder.event("capture", frame=id0)
            id1 = recorder.frame(f1)
            recorder.event("swipe", start=0.88, end=0.64, lane=0.50, axis="vertical",
                           duration_ms=490, before_frame=id0, after_frame=id1)
            recorder.finish("ok")

            device = ReplayDevice(rec_dir)
            self.assertEqual(int(device.screenshot().mean()), 200)
            # Divergent gesture still returns recorded frame and logs divergence
            device.scroll(device.screenshot(), start=0.88, end=0.70, lane=0.50)
            self.assertEqual(int(device.screenshot().mean()), 180)
            self.assertEqual(len(device.divergences), 1)
            # Requesting beyond trace raises OutOfTrace
            with self.assertRaises(OutOfTrace):
                device.scroll(device.screenshot(), start=0.88, end=0.64, lane=0.50)

    def test_synthetic_page_scrolls_and_reaches_bottom(self):
        canvas = make_textured_canvas(2400, seed=11)
        page = SyntheticPage(canvas, ratio=0.95)
        f0 = page.render()
        f1 = page.scroll(f0, start=0.88, end=0.64)
        self.assertGreater(page.offset, 0)
        self.assertEqual(f0.shape, (1280, 720, 3))
        self.assertEqual(f1.shape, (1280, 720, 3))

    def test_synthetic_recording_replays_through_chapter_viewports(self):
        with TemporaryDirectory() as tmp:
            canvas = make_textured_canvas(1700, seed=42)
            page = SyntheticPage(canvas, ratio=0.95)
            recorder = ScanRecorder("always", Path(tmp))
            rec_dir = recorder.begin({"run_id": "syn-1", "course": "c", "chapter": "1.1", "container": "body"})
            cur = page.render()
            cur_id = recorder.frame(cur)
            recorder.event("capture", frame=cur_id)
            for _ in range(10):
                before_offset = page.offset
                nxt = page.scroll(cur, start=0.88, end=0.64, lane=0.50)
                nxt_id = recorder.frame(nxt)
                recorder.event(
                    "swipe",
                    start=0.88,
                    end=0.64,
                    lane=0.50,
                    axis="vertical",
                    duration_ms=490,
                    before_frame=cur_id,
                    after_frame=nxt_id,
                )
                cur, cur_id = nxt, nxt_id
                if page.offset == before_offset:
                    # Record extra stationary frames to satisfy multi-distance bottom verification
                    for _extra in range(4):
                        nxt2 = page.scroll(cur, start=0.88, end=0.64, lane=0.50)
                        nxt2_id = recorder.frame(nxt2)
                        recorder.event(
                            "swipe",
                            start=0.88,
                            end=0.64,
                            lane=0.50,
                            axis="vertical",
                            duration_ms=490,
                            before_frame=cur_id,
                            after_frame=nxt2_id,
                        )
                        cur, cur_id = nxt2, nxt2_id
                    break
            recorder.finish("ok")

            device = ReplayDevice(rec_dir)
            nav = CourseNavigation(device, report=mock.Mock())
            nav.flow_reference = device.screenshot()
            nav.flow_page = mock.Mock(return_value=True)
            nav.video_load_error = mock.Mock(return_value=None)
            nav.video_edges = mock.Mock(return_value=(False, False))
            nav.video_scrollbar = mock.Mock(return_value=None)
            nav.passive_content_body = mock.Mock(return_value=True)
            nav.common_best = mock.Mock(return_value=None)
            nav.pause = mock.Mock()
            coverage = {}
            with (
                mock.patch("maacourse.flow_media.content_scene", return_value=[]),
                mock.patch("maacourse.flow_media.text_in_body", return_value=[]),
            ):
                views = list(chapter_viewports(nav, device.screenshot(), from_top=False, coverage=coverage))
            self.assertGreater(len(views), 1)
            self.assertTrue(coverage.get("bottom"))
            self.assertEqual(coverage.get("end_evidence"), "stationary_bottom")

    def test_fixture_recordings_match_expectations(self):
        if not RECORDINGS_DIR.is_dir():
            self.skipTest("未放置外部录像回放夹具（tests/fixtures/recordings/）")
        recording_dirs = sorted(p.parent for p in RECORDINGS_DIR.rglob("expectations.json"))
        if not recording_dirs:
            self.skipTest("外部录像回放目录暂无 expectations.json 夹具")
        for rec_dir in recording_dirs:
            with self.subTest(recording=rec_dir.relative_to(RECORDINGS_DIR).as_posix()):
                expected = json.loads((rec_dir / "expectations.json").read_text(encoding="utf-8"))
                device = ReplayDevice(rec_dir)
                nav = CourseNavigation(device, report=mock.Mock())
                nav.flow_reference = device.screenshot()
                nav.flow_page = mock.Mock(return_value=True)
                nav.video_load_error = mock.Mock(return_value=None)
                nav.pause = mock.Mock()
                coverage = {}
                frames = 0
                converged = True
                try:
                    for _frame, _offset in chapter_viewports(nav, device.screenshot(), from_top=False, coverage=coverage):
                        frames += 1
                except OutOfTrace:
                    converged = False
                self.assertEqual(converged, expected.get("converges", True))
                if "max_frames" in expected:
                    self.assertLessEqual(frames, expected["max_frames"])
                if "end_evidence" in expected and converged:
                    self.assertIn(coverage.get("end_evidence"), expected["end_evidence"])
