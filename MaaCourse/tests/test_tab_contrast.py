"""Tests for PR-1 in-group tab contrast selection and tab-strip overflow detection."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maacourse.container_coverage import HorizontalTabs
from maacourse.device import Match
from maacourse.navigation import CourseNavigation
from maacourse.tab_contrast import selected_by_contrast, tab_strip_overflows, tab_styles

FIXTURES = ROOT / "tests" / "fixtures" / "v3"


def _load_bgr(name: str) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(Image.open(FIXTURES / name).convert("RGB"))[:, :, ::-1])


class TabContrastTests(unittest.TestCase):
    def test_eng_fixture_selects_chapters_by_bold_text_and_underline(self):
        frame = _load_bgr("eng.png")
        boxes = [(58, 274, 62, 34), (204, 274, 130, 34), (416, 274, 66, 34), (597, 274, 64, 34)]
        winner, conf = selected_by_contrast(frame, boxes)
        self.assertEqual(winner, 2)
        self.assertGreaterEqual(conf, 3.0)
        self.assertFalse(tab_strip_overflows(frame, boxes))

        # Verify ocr_chapters_anchor returns (Match, True) for eng.png
        nav = CourseNavigation(mock.Mock(address="emu-1"), report=mock.Mock(), diagnostics=mock.Mock())
        ocr_hits = [
            SimpleNamespace(text="任务", box=boxes[0], score=0.98),
            SimpleNamespace(text="知识图谱", box=boxes[1], score=0.98),
            SimpleNamespace(text="章节", box=boxes[2], score=0.99),
            SimpleNamespace(text="更多", box=boxes[3], score=0.97),
        ]
        with mock.patch("maacourse.page_preview.PageRecognizer.ocr", return_value=ocr_hits):
            anchor = nav.ocr_chapters_anchor(frame)
        self.assertIsNotNone(anchor)
        self.assertEqual(anchor[0].box, boxes[2])
        self.assertTrue(anchor[1])

    def test_blue_underline_search_band_reaches_a_bar_below_the_text_box(self):
        # Live 职业综合英语 frame: OCR box bottom is 311, the indicator sits at 330–334.
        frame = _load_bgr("eng.png")
        self.assertTrue(CourseNavigation.blue_underline(frame, (412, 282, 73, 29)))
        # A box far above the bar must not invent a selection.
        self.assertFalse(CourseNavigation.blue_underline(frame, (412, 180, 73, 29)))
        # Inactive tabs without a bar return False rather than raising.
        self.assertFalse(CourseNavigation.blue_underline(frame, (58, 274, 62, 34)))

    def test_probe_tab_0_selects_solid_blue_pill_and_detects_overflow(self):
        frame = _load_bgr("probe_tab_0.png")
        boxes = [(54, 336, 86, 34), (216, 336, 86, 34), (376, 336, 146, 34), (594, 336, 86, 34)]
        winner, conf = selected_by_contrast(frame, boxes)
        self.assertEqual(winner, 0)
        self.assertGreaterEqual(conf, 3.0)
        self.assertTrue(tab_strip_overflows(frame, boxes))

    def test_synthetic_identical_or_double_highlighted_returns_none(self):
        # 4 identical gray tabs -> None
        frame = np.full((600, 720, 3), 255, dtype=np.uint8)
        boxes = [(40, 200, 100, 36), (200, 200, 100, 36), (360, 200, 100, 36), (520, 200, 100, 36)]
        for x, y, w, h in boxes:
            frame[y + 8:y + h - 8, x + 10:x + w - 10] = (140, 140, 140)
        self.assertEqual(selected_by_contrast(frame, boxes), (None, 0.0))

        # 2 simultaneously blue-filled tabs -> None (ambiguous)
        double = frame.copy()
        for x, y, w, h in (boxes[0], boxes[2]):
            double[y - 10:y + h + 10, x - 15:x + w + 15] = (255, 150, 10)
        self.assertEqual(selected_by_contrast(double, boxes), (None, 0.0))

        # Single blue-filled tab out of 2 -> cleanly selects tab 0
        pair = np.full((600, 720, 3), 255, dtype=np.uint8)
        pair_boxes = [(80, 200, 120, 36), (320, 200, 120, 36)]
        pair[190:246, 60:220] = (255, 150, 10)      # blue pill
        pair[208:228, 95:185] = (255, 255, 255)    # white text
        pair[190:246, 300:460] = (248, 240, 232)   # inactive pill
        pair[208:228, 335:425] = (75, 75, 75)      # dark text
        winner, _ = selected_by_contrast(pair, pair_boxes)
        self.assertEqual(winner, 0)

    def test_synthetic_horizontal_tab_strip_enumerates_five_overflowing_tabs(self):
        # Build a 5-tab horizontal strip (width=960) scrolled in a 720px viewport
        strip_w = 960
        full = np.full((1280, strip_w, 3), 255, dtype=np.uint8)
        full[110:155, 40:300] = (70, 70, 70)  # stable header banner
        labels = ["1讲义", "2课件", "3教师微课", "4测验", "5拓展"]
        positions = [40, 220, 400, 610, 790]
        for idx, x in enumerate(positions):
            color = (255, 150, 10) if idx == 0 else (248, 238, 228)
            full[324:380, x:x + 145] = color
            # Draw distinct vertical ticks inside pill for aligned() pixel check
            full[338:366, x + 20:x + 40] = (60 + idx * 20, 80, 90)

        state = {"scroll_x": 0}

        def render():
            x0 = state["scroll_x"]
            img = full[:, x0:x0 + 720].copy()
            img[:300, :] = 255
            img[110:155, 40:300] = (70, 70, 70)
            return img

        def fake_scroll(_frame, *, axis="horizontal", start=0.72, end=0.40, **_kw):
            if axis == "horizontal":
                delta = 240 if start > end else -240
                state["scroll_x"] = max(0, min(strip_w - 720, state["scroll_x"] + delta))
            return render()

        def fake_read(_device, frame, _tpl, _anchor, *, strip=None, allow_unselected=False):
            x0 = state["scroll_x"]
            visible = {}
            for idx, (lbl, px) in enumerate(zip(labels, positions)):
                vx = px - x0
                if 16 <= vx and vx + 145 <= 704:
                    visible[f"label:{lbl}"] = (Match((vx, 330, 145, 44), 0.96), idx == 0)
            return visible

        nav = SimpleNamespace(
            device=mock.Mock(),
            check_cancelled=lambda: None,
            scroll=fake_scroll,
            capture=render,
            dismiss_course_notice=lambda f: f,
            pause=lambda _s: None,
            same_list=CourseNavigation.same_list,
        )
        first = render()
        with mock.patch("maacourse.container_coverage.tab_text_targets", side_effect=fake_read):
            initial_visible = {k: v[0] for k, v in fake_read(None, first, {}, None).items()}
            ht = HorizontalTabs(nav, first, initial_visible).cover(initial_visible)

        self.assertEqual(len(ht.names), 5)
        self.assertEqual(list(ht.names), [f"label:{lbl}" for lbl in labels])
        self.assertTrue(ht.coverage["overflow"])


if __name__ == "__main__":
    unittest.main()
