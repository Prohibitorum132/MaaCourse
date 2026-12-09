import json
import os
from pathlib import Path
from unittest import TestCase, skipUnless

import numpy as np
from PIL import Image, ImageDraw

from maacourse.flow_media import play_glyphs
from maacourse.layouts import DIRECTORY, FLOW, TABS, builtin_layout
from maacourse.page_preview import preview_scale, recognize_page


FIXTURES = Path(__file__).with_name("fixtures") / "content-flow"
MANIFEST = json.loads((FIXTURES / "expectations.json").read_text(encoding="utf-8"))


def screenshots():
    left, top, right, bottom = MANIFEST["crop_insets"]
    for filename, expected in MANIFEST["screenshots"].items():
        with Image.open(FIXTURES / filename) as source:
            yield filename, expected, source.crop((left, top, source.width - right, source.height - bottom)).convert("RGB")


class ScreenshotFixtureTests(TestCase):
    def test_playing_glyphs_on_raw_and_scaled_screenshots(self):
        for filename, expected, image in screenshots():
            scale = preview_scale(image.size)
            scaled = image.resize(tuple(round(part * scale) for part in image.size), Image.Resampling.LANCZOS)
            for frame in (image, scaled):
                with self.subTest(filename=filename, size=frame.size):
                    self.assertEqual(len(play_glyphs(np.asarray(frame))), expected["play_glyphs"])

    @skipUnless(os.getenv("MAACOURSE_NATIVE_FIXTURES"), "run native OCR/template fixture suite explicitly")
    def test_native_page_recognition(self):
        layouts = [builtin_layout(layout) for layout in (DIRECTORY, TABS, FLOW)]
        overlay_dir = os.getenv("MAACOURSE_FIXTURE_OVERLAYS")
        for filename, expected, image in screenshots():
            with self.subTest(filename=filename):
                result = recognize_page(image, layouts)
                if overlay_dir:
                    self.save_overlay(Path(overlay_dir), filename, image, result)
                self.assertEqual(result.page, expected["page"])
                self.assertTrue(set(expected["contains"]) <= {item.kind for item in result.elements}, result.elements)
                if "chapter" in expected:
                    self.assertIn(expected["chapter"], {item.chapter for item in result.elements})

    @staticmethod
    def save_overlay(directory, filename, image, result):
        directory.mkdir(parents=True, exist_ok=True)
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
        for item in result.elements:
            x, y, width, height = item.box
            color = "#228854" if item.confirmed else "#e76210"
            draw.rectangle((x, y, x + width, y + height), outline=color, width=3)
            draw.text((x, max(0, y - 10)), item.kind, fill=color, stroke_width=1, stroke_fill="white")
        overlay.save(directory / filename)
