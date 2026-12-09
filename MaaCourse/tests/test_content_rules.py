from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.content_adapters import CONFIG_ADAPTER, adapter_for
from maacourse.flow_media import config_elements, visible_blocks
from maacourse.layouts import content_kinds, content_rules, enabled_content


class ContentRuleValidationTests(TestCase):
    def test_rule_defaults_label_and_keeps_only_known_fields(self):
        course = {"content_rules": [{"kind": "audio", "method": "text", "value": "音频",
                                     "region": [.0, .2, 1.0, .6], "threshold": .8}]}
        self.assertEqual(content_rules(course), [{"kind": "audio", "label": "audio", "method": "text",
                                                  "region": [.0, .2, 1.0, .6], "threshold": .8,
                                                  "value": "音频"}])
        self.assertIn("audio", content_kinds(course))

    def test_rule_cannot_shadow_built_in_or_unknown_kinds(self):
        for kind in ("video", "quiz", "unknown", "Audio", "a"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                content_rules({"content_rules": [{"kind": kind, "method": "area",
                                                  "region": [0, .2, 1, .6], "threshold": .7}]})

    def test_duplicate_or_excess_rules_are_rejected(self):
        rule = {"kind": "audio", "method": "area", "region": [0, .2, 1, .6], "threshold": .7}
        with self.assertRaises(ValueError):
            content_rules({"content_rules": [rule, dict(rule)]})
        with self.assertRaises(ValueError):
            content_rules({"content_rules": [dict(rule, kind=f"kind{i}") for i in range(9)]})

    def test_text_rule_needs_value_and_area_rule_does_not(self):
        with self.assertRaises(ValueError):
            content_rules({"content_rules": [{"kind": "audio", "method": "text",
                                              "region": [0, .2, 1, .6], "threshold": .7}]})
        rule = {"kind": "audio", "method": "area", "region": [0, .2, 1, .6], "threshold": .7, "value": "x"}
        with self.assertRaises(ValueError):
            content_rules({"content_rules": [rule]})

    def test_enabled_content_accepts_declared_kind_only(self):
        course = {"content_rules": [{"kind": "audio", "method": "area",
                                     "region": [0, .2, 1, .6], "threshold": .7}],
                  "enabled_content": ["video", "audio"]}
        self.assertEqual(enabled_content(course), frozenset({"video", "audio"}))
        with self.assertRaises(ValueError):
            enabled_content({"enabled_content": ["video", "audio"]})
        with self.assertRaises(ValueError):
            enabled_content(dict(course, enabled_content=["video", "live"]))

    def test_declared_kind_defaults_to_enabled(self):
        course = {"content_rules": [{"kind": "audio", "method": "area",
                                     "region": [0, .2, 1, .6], "threshold": .7}]}
        # Reading probes stay opt-in: a course without enabled_content never gets them by default.
        self.assertEqual(enabled_content(course),
                         frozenset({"video", "attachment", "embedded", "quiz", "audio"}))

    def test_adapter_for_falls_back_only_for_declared_kinds(self):
        self.assertEqual(adapter_for("video"), mock.ANY)
        self.assertIs(adapter_for("audio", {"audio"}), CONFIG_ADAPTER)
        self.assertIsNone(adapter_for("audio"))
        self.assertIsNone(adapter_for("audio", {"live"}))


class ConfigRecognitionTests(TestCase):
    def frame(self):
        return np.full((1280, 720, 3), 255, dtype=np.uint8)

    def nav(self):
        nav = mock.Mock(content_rules=[{"kind": "audio", "label": "音频条目", "method": "text",
                                        "region": [.0, .2, 1.0, .6], "threshold": .7, "value": "音频"}],
                        content_profile=None)
        nav.device = mock.Mock()
        nav.device.match.return_value = []
        nav.device.match_templates.return_value = []
        nav.device.read_text.return_value = ""
        nav.video_markers.return_value = []
        nav.play_buttons.return_value = []
        nav.common_matches.return_value = []
        nav.video_body_top.return_value = 250
        nav.active_content_tab = None
        return nav

    def lines(self):
        return [SimpleNamespace(text="音频：第一章", box=(40, 400, 400, 30), score=.92)]

    def test_config_rule_becomes_a_pending_content_block(self):
        nav = self.nav()
        with mock.patch("maacourse.flow_media.text_in_body", return_value=self.lines()):
            blocks = [block for block in visible_blocks(nav, self.frame()) if block.kind == "audio"]
        self.assertEqual(len(blocks), 1)
        self.assertEqual((blocks[0].status, blocks[0].label), ("pending", "音频条目"))
        self.assertTrue(blocks[0].target_confirmed)
        self.assertEqual(blocks[0].target.box, (40, 400, 400, 30))

    def test_config_elements_cache_per_frame(self):
        nav = self.nav()
        frame = self.frame()
        with mock.patch("maacourse.flow_media.text_in_body", return_value=self.lines()) as text:
            first = config_elements(nav, frame)
            second = config_elements(nav, frame)
        self.assertIs(first, second)
        self.assertEqual(text.call_count, 1)