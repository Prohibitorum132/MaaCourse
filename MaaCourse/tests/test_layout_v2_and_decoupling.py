"""Unit and integration tests for Layout Blueprint v2, RuleEngine, LayoutRuntime, and LayoutStore."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from maacourse.content_adapters import CONTENT_ADAPTERS, adapter_for
from maacourse.device import Match
from maacourse.flow_media import scroll_body_area, scroll_lane_override, visible_blocks
from maacourse.layout_runtime import LayoutRuntime
from maacourse.layouts import (
    BUILTIN_LAYOUTS,
    CONTENT_TYPES,
    DIRECTORY,
    FLOW,
    TABS,
    automation_layout,
    automation_layouts,
    encode_template,
    load_blueprint,
    load_preset_blueprint,
    make_blueprint_v2,
    merge_blueprints,
    upgrade_to_blueprint,
    validate_blueprint_v2,
    validate_layout,
)
from maacourse.page_preview import PageRecognizer
from maacourse.rule_engine import RuleEngine
from maacourse.ui_tree import parse_ui_tree
from maacourse.unknown_content import UnknownContent
from maacourse.viewport import ViewportTracker
from src.core.layout_store import LayoutStore


def _ocr(text: str, box: tuple[int, int, int, int], score: float = 0.95):
    return SimpleNamespace(text=text, box=box, score=score)


def _blank_frame(w: int = 720, h: int = 1280, color: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    frame = np.empty((h, w, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


class BlueprintSchemaTests(unittest.TestCase):
    def test_all_builtin_presets_load_and_validate(self):
        for preset_id in BUILTIN_LAYOUTS:
            doc = load_preset_blueprint(preset_id)
            self.assertEqual(doc["version"], 2)
            self.assertEqual(doc["id"], preset_id)
            self.assertTrue(doc["builtin"])
            self.assertIn("container", doc)
            self.assertIn("elements", doc)

    def test_v2_blueprint_rejects_executable_keys_and_invalid_slots(self):
        with self.assertRaises(ValueError):
            validate_layout({
                "version": 2,
                "id": "layout_" + "a" * 32,
                "name": "非法脚本布局",
                "role": "content",
                "container": {"traversal": "vertical_scroll"},
                "script": "import os",
            })
        with self.assertRaises(ValueError):
            make_blueprint_v2(
                layout_id="layout_" + "b" * 32,
                name="非法槽位",
                role="content",
                elements=[{
                    "id": "e1",
                    "slot": "DROP TABLE",
                    "matchers": [{"matcher": "region", "region": [0.1, 0.1, 0.2, 0.2]}],
                }],
            )

    def test_v1_layout_upgrades_losslessly_to_v2(self):
        v1 = {
            "version": 1,
            "id": "layout_" + "1" * 32,
            "base": FLOW,
            "name": "旧版流式布局",
            "rules": [
                {
                    "element": "quiz",
                    "method": "text",
                    "relation": "fixed",
                    "region": [0.05, 0.20, 0.90, 0.60],
                    "threshold": 0.85,
                    "value": "随堂小测",
                },
                {
                    "element": "condition",
                    "method": "text",
                    "relation": "fixed",
                    "region": [0.05, 0.20, 0.90, 0.60],
                    "threshold": 0.80,
                    "value": "完成条件",
                    "anchor": 0,
                    "offset": [0.0, 0.05, 0.5, 0.2],
                },
            ],
        }
        v2 = upgrade_to_blueprint(v1)
        validate_blueprint_v2(v2)
        self.assertEqual(v2["version"], 2)
        self.assertEqual(v2["extends"], FLOW)
        self.assertEqual(len(v2["elements"]), 2)
        self.assertEqual(v2["elements"][1]["anchor_id"], "v1_rule_0")
        self.assertEqual(v2["elements"][1]["offset"], [0.0, 0.05, 0.5, 0.2])

    def test_extends_inheritance_merges_and_detects_cycles(self):
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            store = LayoutStore(runtime)
            child = store.create_blueprint(
                name="继承无标签正文并新增问卷",
                role="content",
                traversal="vertical_scroll",
                extends=FLOW,
                container={"scroll_lane": 0.15, "top_markers": [
                    {"matcher": "ocr_text", "region": [0.05, 0.12, 0.80, 0.10], "value": "课程导学", "threshold": 0.80}
                ]},
                elements=[{
                    "id": "custom_survey",
                    "slot": "block:survey",
                    "label": "课程问卷",
                    "relation": "fixed",
                    "matchers": [{"matcher": "ocr_text", "region": [0.05, 0.20, 0.90, 0.70], "value": "满意度问卷", "threshold": 0.80}],
                }],
                behaviors={"block:survey": {"action": "generic:skip_with_reason", "params": {"reason": "问卷跳过"}}},
            )
            merged = load_blueprint(runtime, child["id"])
            # Inherited elements from FLOW + added custom_survey
            el_ids = [el["id"] for el in merged["elements"]]
            self.assertIn("task_pending", el_ids)
            self.assertIn("custom_survey", el_ids)
            self.assertEqual(merged["container"]["scroll_lane"], 0.15)
            self.assertEqual(merged["behaviors"]["block:survey"]["action"], "generic:skip_with_reason")

            # Create a cycle A -> B -> A and verify load_blueprint raises ValueError.
            a = store.create_blueprint(name="A", role="content")
            b = store.create_blueprint(name="B", role="content", extends=a["id"])
            a["extends"] = b["id"]
            store.save_blueprint(a)
            with self.assertRaises(ValueError):
                load_blueprint(runtime, a["id"])


class RuleEngineTests(unittest.TestCase):
    def test_all_five_matchers_and_fallback_chain(self):
        frame = _blank_frame(720, 1280)
        # Paint an orange badge cluster in the left margin (BGR: B=20, G=150, R=245)
        frame[400:420, 40:60] = (20, 150, 245)
        # Paint a blue tab pill in the tab strip (BGR: B=245, G=155, R=30)
        frame[230:260, 80:180] = (245, 155, 30)

        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,200][720,1280]" '
            'text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[50,520][400,580]" '
            'text="投票问卷：课堂反馈" content-desc="" resource-id="com.chaoxing.mobile:id/poll_card" '
            'clickable="true" enabled="true" scrollable="false"/>'
            '</node></hierarchy>'
        )
        snapshot = parse_ui_tree(xml, size=(720, 1280), scope="test")
        lines = [
            _ocr("课程公告", (60, 280, 200, 40), 0.94),
            _ocr("投票问卷：课堂反馈", (50, 520, 350, 60), 0.92),
        ]

        # 1. ui_node wins over ocr_text in fallback chain when snapshot is available
        chain = [
            {"matcher": "ui_node", "web": True, "text_regex": "投票问卷"},
            {"matcher": "ocr_text", "region": [0.0, 0.2, 1.0, 0.8], "value": "投票问卷", "threshold": 0.80},
        ]
        hits_ui = RuleEngine.match_chain(chain, frame, slot="block:poll", lines=lines, snapshot=snapshot)
        self.assertEqual(len(hits_ui), 1)
        self.assertEqual(hits_ui[0].source, "ui_node")
        self.assertEqual(hits_ui[0].box, (50, 520, 350, 60))

        # 2. Without snapshot, chain seamlessly falls back to ocr_text
        hits_ocr = RuleEngine.match_chain(chain, frame, slot="block:poll", lines=lines, snapshot=None)
        self.assertEqual(len(hits_ocr), 1)
        self.assertEqual(hits_ocr[0].source, "ocr_text")

        # 3. color_badge matches orange dot and blue_tab pill
        orange_hits = RuleEngine.match_color_badge(
            {"matcher": "color_badge", "color": "orange", "region": [0.0, 0.25, 0.20, 0.25]}, frame, slot="pending",
        )
        self.assertEqual(len(orange_hits), 1)
        self.assertEqual(orange_hits[0].source, "color_badge")

        blue_hits = RuleEngine.match_color_badge(
            {"matcher": "color_badge", "color": "blue_tab", "region": [0.0, 0.15, 0.50, 0.12]}, frame, slot="tab",
        )
        self.assertEqual(len(blue_hits), 1)

        # 4. template matcher delegates to recognizer.custom_match
        sample_img = Image.new("RGB", (12, 12), (10, 20, 30))
        encoded = encode_template(sample_img)
        fake_rec = mock.Mock()
        fake_rec.custom_match.return_value = [Match((100, 300, 12, 12), 0.93)]
        tpl_hits = RuleEngine.match_template(
            {"matcher": "template", "region": [0.0, 0.2, 0.5, 0.5], "value": encoded, "threshold": 0.88},
            frame, fake_rec, slot="video",
        )
        self.assertEqual(len(tpl_hits), 1)
        self.assertEqual(tpl_hits[0].source, "template")

        # 5. region matcher emits unconfirmed box
        reg_hits = RuleEngine.match_region(
            {"matcher": "region", "region": [0.1, 0.2, 0.3, 0.1]}, frame, slot="ignore",
        )
        self.assertEqual(len(reg_hits), 1)
        self.assertFalse(reg_hits[0].confirmed)

    def test_anchor_relative_element_and_entry_guard(self):
        frame = _blank_frame(720, 1280)
        lines = [
            _ocr("自定义学习平台", (120, 80, 300, 44), 0.96),
            _ocr("微课单元", (60, 400, 180, 40), 0.95),
            _ocr("进入讨论", (80, 520, 160, 40), 0.93),
        ]
        bp = make_blueprint_v2(
            layout_id="layout_" + "c" * 32,
            name="独立微课页",
            role="content",
            traversal="vertical_scroll",
            entry_guard={
                "all_of": [{"matcher": "ocr_text", "region": [0.05, 0.02, 0.90, 0.12], "value": "自定义学习平台", "threshold": 0.80}],
                "any_of": [],
            },
            elements=[
                {
                    "id": "unit_hdr",
                    "slot": "chapter_title",
                    "matchers": [{"matcher": "ocr_text", "region": [0.0, 0.20, 0.80, 0.30], "value": "微课单元", "threshold": 0.80}],
                },
                {
                    "id": "discuss_btn",
                    "slot": "block:discussion",
                    "relation": "relative",
                    "anchor_id": "unit_hdr",
                    "offset": [0.0, 0.05, 0.50, 0.20],
                    "matchers": [{"matcher": "ocr_text", "region": [0.0, 0.0, 1.0, 1.0], "value": "进入讨论", "threshold": 0.80}],
                },
            ],
            behaviors={"block:discussion": {"action": "generic:skip_with_reason", "params": {"reason": "讨论区自动跳过"}}},
        )
        ok, score, notes = RuleEngine.evaluate_guard(bp["entry_guard"], frame, lines=lines)
        self.assertTrue(ok)
        self.assertGreater(score, 0.9)
        self.assertTrue(notes)

        hits = RuleEngine.evaluate_blueprint(bp, frame, lines=lines)
        by_slot = {h.slot: h for h in hits}
        self.assertIn("block:discussion", by_slot)
        self.assertIn("相对锚点", by_slot["block:discussion"].evidence)
        self.assertEqual(by_slot["block:discussion"].action, "generic:skip_with_reason")

        # Missing anchor must yield zero dependent hits (no fallback to absolute click).
        hits_no_anchor = RuleEngine.evaluate_blueprint(bp, frame, lines=[lines[2]])
        self.assertEqual(hits_no_anchor, [])


class LayoutRuntimeAndUnlockTests(unittest.TestCase):
    def test_custom_directory_and_tabs_unlock_when_enabled(self):
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            store = LayoutStore(runtime)
            dir_bp = store.create_blueprint(name="自建目录基础布局", role="directory", traversal="expandable_list")
            tab_bp = store.create_blueprint(name="自建标签基础布局", role="content", traversal="horizontal_tabs")

            course_disabled = {
                "name": "测试课程",
                "layouts": {"directory": dir_bp["id"], "content": tab_bp["id"]},
                "run_custom_content_rules": False,
            }
            self.assertEqual(automation_layout(course_disabled, runtime), (None, None))

            course_enabled = {
                "name": "测试课程",
                "layouts": {"directory": dir_bp["id"], "content": tab_bp["id"]},
                "run_custom_content_rules": True,
            }
            dir_mode, dir_profile, content_mode, content_profile = automation_layouts(course_enabled, runtime)
            self.assertEqual(dir_mode, DIRECTORY)
            self.assertEqual(dir_profile["id"], dir_bp["id"])
            self.assertEqual(content_mode, TABS)
            self.assertEqual(content_profile["id"], tab_bp["id"])

    def test_layout_runtime_drives_custom_blocks_end_marker_ignore_and_adapter(self):
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            store = LayoutStore(runtime)
            bp = store.create_blueprint(
                name="全新自定义正文",
                role="content",
                traversal="vertical_scroll",
                entry_guard={
                    "all_of": [{"matcher": "ocr_text", "region": [0.05, 0.02, 0.90, 0.10], "value": "校本课程", "threshold": 0.80}],
                    "any_of": [],
                },
                container={
                    "scroll_area": [0.04, 0.22, 0.92, 0.72],
                    "scroll_lane": 0.20,
                    "end_markers": [
                        {"matcher": "ocr_text", "region": [0.20, 0.82, 0.60, 0.14], "value": "本章已结束", "threshold": 0.80}
                    ],
                },
                elements=[
                    {
                        "id": "poll_el",
                        "slot": "block:poll",
                        "label": "随堂投票",
                        "bind_task_marker": True,
                        "matchers": [{"matcher": "ocr_text", "region": [0.04, 0.20, 0.92, 0.70], "value": "课堂投票", "threshold": 0.80}],
                    },
                    {
                        "id": "ad_banner",
                        "slot": "ignore",
                        "label": "底部横幅",
                        "matchers": [{"matcher": "ocr_text", "region": [0.0, 0.70, 1.0, 0.20], "value": "学习提示", "threshold": 0.80}],
                    },
                ],
                behaviors={
                    "block:poll": {"action": "generic:skip_with_reason", "params": {"reason": "投票由人工填写"}},
                },
            )
            course = {
                "name": "校本课",
                "layouts": {"directory": DIRECTORY, "content": bp["id"]},
                "run_custom_content_rules": True,
            }
            lr = LayoutRuntime(course, runtime=runtime)
            frame = _blank_frame(720, 1280)
            lines = [
                _ocr("校本课程", (100, 60, 200, 40), 0.95),
                _ocr("课堂投票", (80, 460, 200, 44), 0.94),
                _ocr("学习提示", (80, 960, 200, 40), 0.92),
                _ocr("本章已结束", (260, 1100, 200, 44), 0.96),
            ]
            # Scroll geometry comes cleanly from blueprint
            nav = SimpleNamespace(layout_runtime=lr, annotations=None, flow_text_frame=frame, flow_text_hits=lines,
                                  video_edges=lambda _f: (False, False))
            self.assertEqual(scroll_body_area(nav, frame), (0.04, 0.22, 0.92, 0.72))
            self.assertEqual(scroll_lane_override(nav), 0.20)

            # Entry guard classifies the custom page
            self.assertTrue(lr.content_matches_guard(frame, lines=lines))

            # ViewportTracker honors blueprint end_markers
            tracker = ViewportTracker((0.04, 0.22, 0.92, 0.72), 1280)
            self.assertEqual(tracker.observe_end(nav, frame), "blueprint_end")

            # Custom block binds preceding orange task marker and resolves skip adapter
            marker = Match((36, 400, 80, 28), 0.95)
            blocks = lr.custom_blocks(nav, frame, lines=lines, markers=[(marker, True)])
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0].kind, "block:poll")
            self.assertEqual(blocks[0].status, "pending")
            self.assertEqual(blocks[0].y, marker.center[1])

            # Ignored regions suppress unknown content noise
            ignored = lr.ignored_regions(frame, offset=0, lines=lines)
            self.assertEqual(len(ignored), 1)

            # Behavior dispatch preserves CONTENT_ADAPTERS invariant and executes skip_with_reason
            self.assertEqual(set(CONTENT_ADAPTERS), set(CONTENT_TYPES))
            adapter = adapter_for("block:poll", lr.declared_kinds, layout_runtime=lr)
            self.assertIsNotNone(adapter)
            fake_scan = SimpleNamespace(
                frame=frame,
                applied_skips=set(),
                metrics={"skipped": 0},
                nav=SimpleNamespace(report=mock.Mock()),
                update=mock.Mock(),
            )
            row = {"content_id": "c1", "label": "随堂投票", "evidence": ""}
            self.assertTrue(adapter.complete_observed(fake_scan, row, blocks[0]))
            self.assertIn("c1", fake_scan.applied_skips)
            self.assertEqual(fake_scan.metrics["skipped"], 1)

    def test_page_recognizer_classifies_custom_base_layout_by_entry_guard(self):
        custom_bp = make_blueprint_v2(
            layout_id="layout_" + "d" * 32,
            name="独立评测页",
            role="custom",
            traversal="static",
            entry_guard={
                "all_of": [{"matcher": "ocr_text", "region": [0.05, 0.02, 0.90, 0.14], "value": "期末评测系统", "threshold": 0.80}],
                "any_of": [],
            },
            elements=[{
                "id": "poll_card",
                "slot": "block:poll",
                "label": "期末问卷",
                "matchers": [{"matcher": "ocr_text", "region": [0.05, 0.25, 0.90, 0.50], "value": "点击填写问卷", "threshold": 0.80}],
            }],
        )
        device = mock.Mock()
        device.match.return_value = []
        device.match_templates.return_value = []
        rec = PageRecognizer(device)
        rec.ocr = mock.Mock(return_value=[
            _ocr("期末评测系统", (120, 60, 300, 44), 0.95),
            _ocr("点击填写问卷", (100, 480, 260, 44), 0.93),
        ])
        img = Image.new("RGB", (720, 1280), (255, 255, 255))
        preview = rec.inspect(img, (720, 1280), [custom_bp], (), None)
        self.assertEqual(preview.page, custom_bp["id"])
        self.assertTrue(any(e.kind == "block:poll" for e in preview.elements))
        self.assertTrue(any("独立评测页" in note for note in preview.notes))


class LayoutStoreCrudTests(unittest.TestCase):
    def test_create_update_duplicate_export_import_delete(self):
        with TemporaryDirectory() as tmp:
            runtime = Path(tmp)
            store = LayoutStore(runtime)

            # Built-in presets appear in list_layouts and cannot be deleted
            builtins = store.list_layouts()
            self.assertEqual({b["id"] for b in builtins}, set(BUILTIN_LAYOUTS))
            with self.assertRaises(ValueError):
                store.delete(FLOW)

            # Create a user custom base layout
            created = store.create_blueprint(
                name="自建实验课页面",
                role="content",
                traversal="vertical_scroll",
                entry_guard={
                    "all_of": [{"matcher": "ocr_text", "region": [0.05, 0.02, 0.90, 0.12], "value": "实验课", "threshold": 0.80}],
                    "any_of": [],
                },
            )
            self.assertIn((created["id"], "自建实验课页面"), store.choices(directory=False))
            self.assertNotIn((created["id"], "自建实验课页面"), store.choices(directory=True))

            # Update in place
            created["name"] = "自建实验课页面 v2"
            updated = store.save_blueprint(created)
            self.assertEqual(updated["id"], created["id"])
            self.assertEqual(store.load(created["id"])["name"], "自建实验课页面 v2")

            # Duplicate (independent and inheriting)
            copied = store.duplicate(created["id"], new_name="实验课副本")
            self.assertNotEqual(copied["id"], created["id"])
            inherited = store.duplicate(created["id"], new_name="实验课子布局", inherit=True)
            self.assertEqual(inherited["extends"], created["id"])

            # Export and import v2 package cleanly
            pkg_path = runtime / "exported.json"
            store.export_package(created["id"], pkg_path)
            imported = store.import_package(pkg_path)
            self.assertNotEqual(imported["id"], created["id"])
            self.assertEqual(imported["version"], 2)
            self.assertEqual(imported["name"], "自建实验课页面 v2")

            # Delete user layout
            store.delete(imported["id"])
            with self.assertRaises(ValueError):
                store.load(imported["id"])


if __name__ == "__main__":
    unittest.main()
