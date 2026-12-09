from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from maacourse.unknown_content import (PLAY_LABEL, TASK_LABEL, UNMAPPED_LABEL, UnknownContent,
                                       visual_bands)


def frame():
    return np.full((1280, 720, 3), 255, dtype=np.uint8)


def paint(image, top, bottom, colour=(40, 90, 170)):
    image[top:bottom, 30:690] = colour
    return image


class VisualBandTests(TestCase):
    def test_coloured_image_region_is_reported_as_unknown_evidence(self):
        image = paint(frame(), 400, 760)
        bands = visual_bands(image, 250, (), 14)
        self.assertEqual(len(bands), 1)
        self.assertLessEqual(abs(bands[0][0] - 400), 2)
        self.assertLessEqual(abs(bands[0][1] - 760), 2)

    def test_sparse_text_rows_are_not_an_image_band(self):
        image = frame()
        for y in range(300, 800, 22):
            image[y:y + 3, 40:640] = 20
        self.assertEqual(visual_bands(image, 250, (), 14), [])

    def test_band_already_covered_by_a_block_is_excluded(self):
        image = paint(frame(), 400, 760)
        block = SimpleNamespace(kind="video", y=410, anchor_span=(400, 760), poster_span=None)
        self.assertEqual(visual_bands(image, 250, (block,), 14), [])

    def test_short_band_and_narrow_band_are_ignored(self):
        self.assertEqual(visual_bands(paint(frame(), 400, 430), 250, (), 14), [])
        image = frame()
        image[400:760, 300:360] = (40, 90, 170)
        self.assertEqual(visual_bands(image, 250, (), 14), [])


class UnknownInventoryTests(TestCase):
    def test_band_and_unbound_marker_are_observed_evidence(self):
        content = UnknownContent(14)
        content.add_band(frame(), 0, 400, 760)
        marker = SimpleNamespace(box=(0, 300, 40, 40), center=(20, 320), score=.81)
        content.add(content.pending, frame(), 0, marker)
        items = list(content.unbound(()))
        self.assertEqual([(label, state) for _, label, state, _ in items],
                         [(TASK_LABEL, "partial"), (UNMAPPED_LABEL, "observed")])

    def test_band_spanning_known_block_is_not_recorded_twice(self):
        content = UnknownContent(14)
        content.add_band(frame(), 0, 400, 760)
        block = SimpleNamespace(kind="video", y=410, anchor_span=(400, 760), poster_span=None)
        self.assertEqual([label for _, label, _, _ in content.unbound((block,))], [])

    def test_play_entry_without_a_task_marker_is_kept_as_observed(self):
        content = UnknownContent(14)
        button = SimpleNamespace(box=(340, 700, 40, 40), center=(360, 720), score=.85)
        content.add(content.plays, frame(), 0, button)
        self.assertEqual([label for _, label, _, _ in content.unbound(())], [PLAY_LABEL])