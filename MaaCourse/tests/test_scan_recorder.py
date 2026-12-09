import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import zipfile

import numpy as np

from maacourse.navigation import CourseNavigation, ReadOnlyViolation
from maacourse.scan_recorder import ScanRecorder, export_recordings_zip, prune_recordings


class ScanRecorderTests(TestCase):
    def _frame(self, value=120):
        return np.full((64, 36, 3), value, dtype=np.uint8)

    def test_ring_buffer_keeps_only_latest_n_frames_and_on_failure_discards_ok(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "recordings"
            recorder = ScanRecorder("on_failure", root, max_ring=5, max_frames=20)

            # Normal completion must NOT write anything to disk
            recorder.begin({"run_id": "r1", "course": "毛概", "chapter": "1.1", "container": "body"})
            for i in range(4):
                recorder.frame(self._frame(i * 10))
                recorder.event("capture", frame=i)
            written = recorder.finish("ok")
            self.assertIsNone(written)
            self.assertFalse(root.exists())

            # Failure flushes ring buffer (last 5 frames only) and marks truncated=True
            recorder.begin({"run_id": "r2", "course": "毛概", "chapter": "2.1", "container": "讲义"})
            for i in range(8):
                fid = recorder.frame(self._frame(i * 20))
                recorder.event("capture", frame=fid)
            out_dir = recorder.finish("needs_review", "test failure")
            self.assertIsNotNone(out_dir)
            pngs = sorted(p.name for p in (out_dir / "frames").glob("*.png"))
            self.assertEqual(pngs, ["000003.png", "000004.png", "000005.png", "000006.png", "000007.png"])
            meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["truncated"])
            self.assertEqual(meta["outcome"], "needs_review")
            events = [json.loads(line) for line in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([e["seq"] for e in events], list(range(1, 9)))

    def test_always_mode_deduplicates_same_ndarray_and_enforces_frame_limit(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "recordings"
            recorder = ScanRecorder("always", root, max_frames=3)
            recorder.begin({"run_id": "r3", "course": "形势与政策1", "chapter": "2.3", "container": "body"})
            same = self._frame(50)
            self.assertEqual(recorder.frame(same), 0)
            self.assertEqual(recorder.frame(same), 0)  # deduplicated
            for i in range(1, 6):
                recorder.frame(self._frame(i * 30))
                recorder.event("viewport", frame=i, offset=i * 100)
            out_dir = recorder.finish("ok")
            self.assertIsNotNone(out_dir)
            pngs = list((out_dir / "frames").glob("*.png"))
            self.assertEqual(len(pngs), 3)
            meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["truncated"])
            events = [json.loads(line) for line in (out_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(events), 5)
            self.assertEqual([e["seq"] for e in events], [1, 2, 3, 4, 5])

            # Export zip works
            zip_path = Path(tmp) / "export.zip"
            export_recordings_zip(out_dir, zip_path)
            with zipfile.ZipFile(zip_path) as archive:
                names = archive.namelist()
            self.assertTrue(any(name.endswith("meta.json") for name in names))
            self.assertTrue(any(name.endswith("events.jsonl") for name in names))

    def test_prune_keeps_only_recent_runs_and_read_only_blocks_content_actions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "recordings"
            for i in range(5):
                (root / f"run_{i}").mkdir(parents=True)
            prune_recordings(root, keep_runs=3)
            self.assertEqual(len(list(root.iterdir())), 3)

        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        nav.read_only = True
        with self.assertRaises(ReadOnlyViolation):
            nav.open_video_target(mock.Mock(), "1.1")
        with self.assertRaises(ReadOnlyViolation):
            nav.open_pending_video(self._frame(), "1.1")
