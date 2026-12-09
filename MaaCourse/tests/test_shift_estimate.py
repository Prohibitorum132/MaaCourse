"""Tests for PR-2 fused displacement estimation (phase correlation + text lines + list_shift)."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maacourse.flow_media import same_chapter_viewport
from maacourse.navigation import CourseNavigation
from maacourse.shift_estimate import estimate_shift, phase_shift, text_shift
from tests.support.synthetic_page import AnimationOverlay, SyntheticPage, make_textured_canvas

FIXTURES = ROOT / "tests" / "fixtures" / "v3"


def _load_bgr(name: str) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(Image.open(FIXTURES / name).convert("RGB"))[:, :, ::-1])


def _line(text: str, y: int):
    return SimpleNamespace(text=text, box=(60, y, 360, 28), score=0.95)


class ShiftEstimateFixtureTests(unittest.TestCase):
    def setUp(self):
        self.nav = SimpleNamespace(
            list_shift=CourseNavigation.list_shift,
            same_list=CourseNavigation.same_list,
        )
        self.tab_area = (0.043, 0.3086, 0.877, 0.6805)
        self.quiz_area = (0.035, 0.198, 0.90, 0.802)

    def test_restored_probe_frames_are_recognized_as_the_same_viewport(self):
        # Regression: probe_tab_0 restores with a -6 px residual and a repainting
        # task-point strip at the bottom; the old 2.5% per-band tolerance rejected it.
        for idx in (0, 1, 2, 3):
            f0 = _load_bgr(f"probe_tab_{idx}.png")
            fr = _load_bgr(f"probe_tab_{idx}_restored.png")
            self.assertTrue(same_chapter_viewport(self.nav, f0, fr, self.tab_area), idx)
            fd = _load_bgr(f"probe_tab_{idx}_down.png")
            self.assertFalse(same_chapter_viewport(self.nav, f0, fd, self.tab_area), idx)

    def test_restored_residuals_are_classified_as_stationary(self):
        # probe_tab_0 (-6px residual), probe_tab_1 (-3px residual), probe_tab_3 (0px)
        for idx in (0, 1, 2, 3):
            f0 = _load_bgr(f"probe_tab_{idx}.png")
            fr = _load_bgr(f"probe_tab_{idx}_restored.png")
            est = estimate_shift(self.nav, f0, fr, self.tab_area, 1, expected=307, same_fn=same_chapter_viewport)
            self.assertEqual(est.status, "stationary", (idx, est))
            self.assertEqual(est.value, 0)

    def test_down_swipes_are_verified_and_match_list_shift(self):
        for idx in (0, 1, 2, 3):
            f0 = _load_bgr(f"probe_tab_{idx}.png")
            fd = _load_bgr(f"probe_tab_{idx}_down.png")
            est = estimate_shift(self.nav, f0, fd, self.tab_area, 1, expected=307, same_fn=same_chapter_viewport)
            self.assertEqual(est.status, "verified", (idx, est))
            self.assertIsNotNone(est.value)
            if est.methods["list"]:
                self.assertLessEqual(abs(est.value - est.methods["list"]), 6)

    def test_quiz23_sequence_consensus_with_ratio_1_38(self):
        # Probe quiz23_1 -> 2 has real shift ~332px (~1.08-1.38 ratio); must be verified by consensus!
        for i in range(1, 6):
            fa = _load_bgr(f"probe_quiz23_{i}.png")
            fb = _load_bgr(f"probe_quiz23_{i + 1}.png")
            est = estimate_shift(self.nav, fa, fb, self.quiz_area, 1, expected=240, same_fn=same_chapter_viewport)
            self.assertEqual(est.status, "verified", (i, est))
            self.assertTrue(est.reason.startswith("consensus:"), est)
            self.assertLessEqual(abs(est.value - est.methods["list"]), 6)

    def test_animation_overlay_masked_phase_and_text_veto_on_fake_shift(self):
        canvas = make_textured_canvas(3000, width=720, seed=11)
        anim = AnimationOverlay((120, 420, 360, 180))
        page = SyntheticPage(canvas, viewport_height=1280, animations=(anim,), ratio=1.0)
        area = (0.035, 0.198, 0.90, 0.802)

        f0 = page.render()
        f1 = page.scroll(f0, start=0.88, end=0.64)  # real shift = 307px
        dy, resp = phase_shift(f0, f1, area, masks=(anim.box,))
        self.assertIsNotNone(dy)
        self.assertLessEqual(abs(dy - 307), 6)
        self.assertGreaterEqual(resp, 20.0)

        # Fake shift vetoed by text_shift: text lines didn't move (dy=0), even if pixel shift claims 307px!
        lines_before = [_line("第一章 绪论与概述", 400), _line("马克思主义中国化时代化", 520)]
        lines_after = [_line("第一章 绪论与概述", 402), _line("马克思主义中国化时代化", 521)]
        t_dy, t_n = text_shift(lines_before, lines_after)
        self.assertEqual(t_n, 2)
        self.assertLessEqual(abs(t_dy), 3)

        est = estimate_shift(
            self.nav, f0, f1, area, 1, expected=307, masks=(anim.box,),
            lines=(lines_before, lines_after), same_fn=same_chapter_viewport,
        )
        self.assertEqual(est.status, "stationary")
        self.assertEqual(est.value, 0)
        self.assertEqual(est.reason, "text_stationary_veto")


if __name__ == "__main__":
    unittest.main()
