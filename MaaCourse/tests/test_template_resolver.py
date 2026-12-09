import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.layouts import FLOW, validate_layout
from maacourse.page_preview import PageRecognizer
from src.core.layout_store import LayoutStore
from src.core.settings import Settings


def rule(element, value, **extra):
    return dict(element=element, value=value, method="text", relation="fixed",
                region=[0, 0, 1, 1], threshold=.88, **extra)


def profile(rules):
    return dict(version=1, id="layout_" + "a" * 32, name="混合课程", base=FLOW, rules=rules)


def line(text, x, y):
    return SimpleNamespace(text=text, score=.98, box=(x, y, 40, 20))


class TemplateResolverTests(TestCase):
    def test_anchor_follows_repeated_blocks_after_translation(self):
        doc = validate_layout(profile([
            rule("chapter_title", "任务点"),
            rule("quiz", "练习", anchor=0, offset=[0, .03, .3, .15]),
        ]))
        recognizer = PageRecognizer(mock.Mock())
        frame = np.zeros((1000, 1000, 3), dtype=np.uint8)
        for shift in (0, 100):
            lines = [line("任务点", 100, 100 + shift), line("练习", 120, 160 + shift),
                     line("任务点", 100, 500 + shift), line("练习", 120, 560 + shift),
                     line("练习", 800, 160)]
            hits = list(recognizer.custom_elements(frame, lines, doc))
            self.assertEqual([hit.box[1] for hit in hits if hit.kind == "quiz"], [160 + shift, 560 + shift])

    def test_missing_anchor_does_not_use_absolute_fallback(self):
        doc = profile([rule("chapter_title", "缺失"), rule("quiz", "练习", anchor=0, offset=[0, 0, 1, 1])])
        hits = list(PageRecognizer(mock.Mock()).custom_elements(
            np.zeros((1000, 1000, 3), dtype=np.uint8), [line("练习", 100, 200)], doc))
        self.assertEqual(hits, [])

    def test_invalid_anchor_rejected(self):
        for anchor, offset in [(1, [0, 0, .5, .5]), (True, [0, 0, .5, .5]),
                               (0, [0, 0, 0, .5]), (0, [float("nan"), 0, .5, .5])]:
            with self.assertRaises(ValueError):
                validate_layout(profile([rule("chapter_title", "任务点"),
                    rule("quiz", "练习", anchor=anchor, offset=offset)]))

    def test_package_import_assigns_new_identity_and_preserves_anchors(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = LayoutStore(root)
            doc = store.save("混合课程", FLOW, [rule("chapter_title", "任务点"),
                rule("quiz", "练习", anchor=0, offset=[0, .03, .3, .15])])
            path = root / "package.json"
            store.export_package(doc["id"], path)
            imported = store.import_package(path)
            self.assertNotEqual(imported["id"], doc["id"])
            self.assertEqual(imported["rules"], doc["rules"])
            self.assertEqual(store.load(doc["id"]), doc)

    def test_legacy_model_settings_are_not_loaded(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "settings.json").write_text(json.dumps({"vision_judge_enabled": True,
                "vision_routes": {"Q2_page_type": "local"}, "theme": "dark"}), encoding="utf-8")
            settings = Settings(root)
            self.assertEqual(settings["theme"], "dark")
            self.assertFalse(any(key.startswith("vision_") for key in settings.values))

    def test_custom_question_header_requires_independent_number_proof(self):
        from maacourse.quiz import question_headers
        nav = mock.Mock(content_profile=None)
        nav.device.match.return_value = []
        sheet = np.zeros((1000, 720, 3), dtype=np.uint8)
        with mock.patch("maacourse.question_resolver.custom_question_headers", return_value=[((100, 200, 80, 25), "blank")]), \
                mock.patch("maacourse.quiz.question_number", return_value=None):
            self.assertEqual(question_headers(nav, sheet, 950), [])
        with mock.patch("maacourse.question_resolver.custom_question_headers", return_value=[((100, 200, 80, 25), "blank")]), \
                mock.patch("maacourse.quiz.question_number", return_value=1):
            self.assertEqual(question_headers(nav, sheet, 950), [((100, 200, 80, 25), "blank")])

    def test_conflicting_question_types_require_review(self):
        from maacourse.quiz import question_headers, QuizReviewRequired
        nav = mock.Mock(content_profile=None)
        nav.device.match.return_value = []
        with mock.patch("maacourse.question_resolver.custom_question_headers", return_value=[
                ((100, 200, 80, 25), "single"), ((100, 200, 80, 25), "blank")]), \
                mock.patch("maacourse.quiz.question_number", return_value=1):
            with self.assertRaises(QuizReviewRequired):
                question_headers(nav, np.zeros((1000, 720, 3), dtype=np.uint8), 950)
