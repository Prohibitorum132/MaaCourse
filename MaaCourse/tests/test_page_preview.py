from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.course import load_course, save_course
from maacourse.device import CourseError, Match
from maacourse.layouts import DEFAULT_LAYOUTS, FLOW, builtin_layout, validate_layout
from maacourse.navigation import CourseNavigation
from maacourse.page_preview import Element, PageRecognizer, rule_text_matches, tab_text_targets
from maacourse.tasks import TaskStore
from src.core.layout_store import LayoutStore


class PreviewConfigTests(TestCase):
    def test_template_free_course_can_enter_queue_and_custom_layout_is_preview_only(self):
        with TemporaryDirectory() as folder:
            runtime = Path(folder)
            path = runtime / "ocr_course.json"
            document = load_course()
            document.update(layouts=DEFAULT_LAYOUTS | {"content": FLOW}, entry={}, title={},
                            chapters=[{"id": "1.10", "name": "章节名称", "enabled": True}])
            save_course(path, document, runtime=runtime)
            self.assertEqual(load_course(path, runtime=runtime)["chapters"][0]["id"], "1.10")
            prepared = TaskStore.prepare_entry(None, "device", path, None, "watch", None, 0, runtime=runtime)
            self.assertEqual(prepared[4], document["name"])

            store = LayoutStore(runtime)
            custom = store.save("自定义正文", FLOW, [])
            preview_path = runtime / "preview.json"
            preview_doc = dict(document, layouts=DEFAULT_LAYOUTS | {"content": custom["id"]})
            save_course(preview_path, preview_doc, runtime=runtime)
            with self.assertRaisesRegex(CourseError, "仅支持预览"):
                TaskStore.prepare_entry(None, "device", preview_path, None, "watch", None, 0, runtime=runtime)

    def test_disabled_template_is_checked_for_unsafe_path(self):
        with TemporaryDirectory() as folder:
            document = load_course()
            document["chapters"].append({"id": "99", "enabled": False, "template": "../outside.png"})
            with self.assertRaisesRegex(CourseError, "模板路径无效"):
                save_course(Path(folder) / "course.json", document)

    def test_custom_layout_round_trip_and_reject_executable_fields(self):
        with TemporaryDirectory() as folder:
            store = LayoutStore(Path(folder))
            rule = {"element": "quiz", "method": "text", "region": [0, 0, 1, 1],
                    "threshold": .92, "value": "章节测验", "relation": "fixed"}
            saved = store.save("混合章节", FLOW, [rule])
            self.assertEqual(store.load(saved["id"]), saved)
            with self.assertRaises(ValueError):
                store.load("../other")
            for patch in ({"rules": [rule | {"action": "Click"}]}, {"script": "script"}, {"version": True}):
                with self.assertRaises(ValueError):
                    validate_layout(saved | patch)
            self.assertEqual(builtin_layout(FLOW)["rules"], [])


class PreviewAssociationTests(TestCase):
    def test_reads_an_unconfigured_tab_using_tab_background_and_ocr(self):
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        frame[270:323, 76:192] = (255, 153, 0)
        frame[270:323, 220:337] = (254, 241, 232)
        hits = [SimpleNamespace(text=title, box=(x, 283, 62, 28), score=.92)
                for x, title in [(102, "拓展阅读"), (248, "视频"), (460, "导航文字")]]
        with mock.patch.object(PageRecognizer, "ocr", return_value=hits):
            tabs = tab_text_targets(mock.Mock(), frame, {}, None)
        self.assertEqual({tab: selected for tab, (_, selected) in tabs.items()},
                         {"label:拓展阅读": True, "video": False})

    def test_named_tabs_override_conflicting_selected_templates(self):
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        frame[319:384, 178:290] = (255, 153, 0)
        frame[319:384, 322:434] = (254, 241, 232)
        frame[319:384, 466:578] = (254, 241, 232)
        hits = [SimpleNamespace(text=title, box=(x, 331, 70, 40), score=.97)
                for x, title in [(199, "课件"), (343, "视频"), (487, "测验")]]
        nav = CourseNavigation(mock.Mock())
        matches = {
            "document_courseware_active": Match((185, 325, 98, 52), 1.0),
            "videos_active": Match((171, 309, 122, 82), .883),
            "quiz_active": Match((167, 310, 132, 86), .899),
            "video_tab": Match((315, 309, 125, 80), .95),
            "quiz_tab": Match((455, 308, 132, 87), .96),
        }
        nav.common_best = mock.Mock(side_effect=lambda _, name: matches.get(name))
        with mock.patch.object(PageRecognizer, "ocr", return_value=hits):
            self.assertEqual(list(nav.chapter_content_tabs(frame)), ["courseware", "video", "quiz"])
            self.assertIsNotNone(nav.active_tab_match(frame, "courseware"))
            self.assertIsNone(nav.active_tab_match(frame, "video"))
            self.assertIsNone(nav.active_tab_match(frame, "quiz"))

    def test_chapter_text_rule_uses_the_entire_number(self):
        self.assertTrue(rule_text_matches("1.1", "１．１ 课程标题"))
        self.assertFalse(rule_text_matches("1.1", "1.10 另一章"))

    def test_wrapped_attachment_uses_the_shared_card_for_an_indented_title(self):
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        frame[594:776, 32:686] = (244, 242, 241)
        lines = [
            SimpleNamespace(box=(155, 664, 117, 46), text="稿.docx", score=.99),
            SimpleNamespace(box=(158, 718, 102, 27), text="37.34KB", score=.99),
            SimpleNamespace(box=(180, 622, 455, 32), text="（评点版本）1.非虚构初", score=.95),
        ]
        device = mock.Mock()
        device.match.return_value = []
        recognizer = PageRecognizer(device)

        def attachment():
            return next(el for el in recognizer.content(frame, lines, include_embedded=False,
                                                         flow=True, markers=[], play=[])
                        if el.kind == "attachment")

        full = attachment()
        self.assertEqual(full.label, "(评点版本)1.非虚构初稿.docx")
        self.assertTrue(full.confirmed)
        self.assertEqual(full.box[1], 622)

        # The same OCR geometry on plain chapter prose does not justify joining two lines.
        frame[594:656, 32:686] = 255
        self.assertEqual(attachment().label, "稿.docx")

    def test_video_does_not_inherit_marker_before_attachment_or_other_video(self):
        marker = Element("pending", (20, 100, 110, 30), "marker", relation="block")
        attachment = Element("attachment", (40, 170, 300, 40), "attachment")
        first = Element("video", (310, 280, 80, 50), "play", confirmed=False)
        second = Element("video", (310, 460, 80, 50), "play", confirmed=False)
        result = PageRecognizer.associate([marker, attachment, first])
        self.assertFalse(result[-1].confirmed)
        result = PageRecognizer.associate([marker, first, second])
        self.assertTrue(result[1].confirmed)
        self.assertFalse(result[2].confirmed)

    def test_conflicting_markers_cannot_confirm_video_state(self):
        markers = [Element(kind, (20, y, 110, 30), kind, relation="block")
                   for kind, y in (("pending", 100), ("done", 160))]
        video = Element("video", (310, 280, 80, 50), "play", confirmed=False)
        self.assertFalse(PageRecognizer.associate([*markers, video])[-1].confirmed)
