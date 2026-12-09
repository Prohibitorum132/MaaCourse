from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.inner_scroll import INNER_SCROLL_LIMIT, clipped_band, scroll_inner


def frame():
    return np.zeros((1280, 720, 3), dtype=np.uint8)


def block(y, span=None, poster=None, kind="embedded"):
    return SimpleNamespace(kind=kind, y=y, anchor_span=span, poster_span=poster)


class ClippedBandTests(TestCase):
    def test_block_cut_by_the_viewport_bottom_is_a_container(self):
        self.assertEqual(clipped_band(frame(), (block(700, (690, 1270)),), 14), (690, 1270))

    def test_block_fully_above_the_fold_is_not_a_container(self):
        self.assertIsNone(clipped_band(frame(), (block(400, (390, 900)),), 14))

    def test_block_starting_near_the_bottom_edge_is_not_a_container(self):
        self.assertIsNone(clipped_band(frame(), (block(1080, (1070, 1270)),), 14))

    def test_block_without_a_span_is_ignored(self):
        self.assertIsNone(clipped_band(frame(), (block(700),), 14))


class ScrollInnerTests(TestCase):
    def nav(self, after, shift):
        nav = mock.Mock()
        nav.scroll.return_value = after
        nav.flow_page.return_value = True
        nav.list_shift.return_value = shift
        return nav

    def test_inner_shift_is_measured_inside_the_band(self):
        after = np.ones((1280, 720, 3), dtype=np.uint8)
        nav = self.nav(after, 40)
        result, shift = scroll_inner(nav, frame(), (400, 1200), (.035, .198, .90, .802))
        self.assertIs(result, after)
        self.assertEqual(shift, 40)
        area = nav.list_shift.call_args[0][2]
        self.assertAlmostEqual(area[1], 412 / 1280, places=3)
        self.assertLess(area[3], .802)

    def test_stationary_container_is_not_a_shift(self):
        before = frame()
        nav = self.nav(frame(), 0)
        result, shift = scroll_inner(nav, before, (400, 1200), (.035, .198, .90, .802))
        self.assertIs(result, before)
        self.assertEqual(shift, 0)

    def test_too_short_band_does_not_touch_the_screen(self):
        nav = self.nav(frame(), 40)
        _, shift = scroll_inner(nav, frame(), (1150, 1270), (.035, .198, .90, .802))
        self.assertEqual(shift, 0)
        nav.scroll.assert_not_called()

    def test_inner_scroll_limit_is_bounded(self):
        self.assertLessEqual(INNER_SCROLL_LIMIT, 60)