from pathlib import Path
import os
from types import SimpleNamespace
from unittest import TestCase, mock, skipUnless
from xml.sax.saxutils import quoteattr

from maacourse.control import Cancelled, CourseError
from maacourse.ui_tree import UITreeProvider, parse_ui_tree
from maacourse.chapter_manifest import build_manifest
from maacourse.scroll_controller import safe_scroll_gesture

PACKAGE = "com.chaoxing.mobile"


def node(text="", *, cls="android.widget.TextView", bounds="[0,0][0,0]", children="", **attributes):
    attributes = {"text": text, "class": cls, "bounds": bounds, "package": PACKAGE, **attributes}
    return "<node " + " ".join(f"{key}={quoteattr(str(value))}" for key, value in attributes.items()) + ">" + children + "</node>"


def tree(body, *, web=True):
    return '<hierarchy rotation="0">' + (node(cls="android.webkit.WebView", bounds="[0,200][720,1280]", children=body) if web else body) + '</hierarchy>'


class UITreeTests(TestCase):
    def test_normalization_and_offscreen_nodes(self):
        snapshot = parse_ui_tree(tree(node(" A\u00a0&amp; Ｂ ")), size=(720, 1280))
        n = snapshot.select(text="A & B")[0]
        self.assertEqual(n.text, "A & B")
        self.assertFalse(n.visible)
        self.assertIsNone(snapshot.box(n, (720, 1280)))

    def test_coordinates_require_known_same_aspect_display(self):
        xml = tree(node("播放", bounds="[100,300][200,400]", clickable="true"))
        snapshot = parse_ui_tree(xml, size=(720, 1280))
        n = snapshot.select(text="播放")[0]
        self.assertEqual(snapshot.box(n, (360, 640)), (50, 150, 50, 50))
        self.assertIsNone(snapshot.box(n, (1280, 720)))
        unknown = parse_ui_tree(xml)
        self.assertIsNone(unknown.box(unknown.select(text="播放")[0], (720, 1280)))

    def test_box_rejects_node_from_another_snapshot_at_same_index(self):
        old = parse_ui_tree(tree(node("原目标", bounds="[100,300][200,400]")), size=(720, 1280))
        new = parse_ui_tree(tree(node("新目标", bounds="[100,500][200,600]")), size=(720, 1280))
        self.assertEqual(old.nodes[1].index, new.nodes[1].index)
        self.assertIsNone(new.box(old.nodes[1], (720, 1280)))
        self.assertEqual(new.box(new.nodes[1], (720, 1280)), (100, 500, 100, 100))

    def test_reject_malformed_and_entities(self):
        for xml in ('<hierarchy>', '<other/>', '<!DOCTYPE hierarchy><hierarchy/>', '<hierarchy rotation="9"/>'):
            with self.assertRaises(ValueError):
                parse_ui_tree(xml)

    def test_empty_webview_retries_once_then_falls_back(self):
        read = mock.Mock(return_value=(tree(""), (720, 1280)))
        pause = mock.Mock()
        provider = UITreeProvider(read, pause=pause)
        self.assertIsNone(provider.snapshot("chapter"))
        self.assertEqual(read.call_count, 2)
        pause.assert_called_once_with(1)
        self.assertEqual(provider.last_error, "empty_webview")

    def test_cache_scope_invalidation_and_refresh(self):
        now = [10]
        read = mock.Mock(return_value=(tree(node("任务点")), (720, 1280)))
        provider = UITreeProvider(read, clock=lambda: now[0])
        a = provider.snapshot("a")
        self.assertIs(provider.snapshot("a"), a)
        provider.snapshot("b")
        now[0] += 4
        provider.snapshot("b")
        provider.invalidate()
        provider.snapshot("b")
        provider.snapshot("b", force=True)
        self.assertEqual(read.call_count, 5)

    def test_failure_recovery_and_cancellation(self):
        read = mock.Mock(side_effect=[CourseError("dump crashed"), (tree(node("任务点")), (720, 1280))])
        provider = UITreeProvider(read, pause=lambda _: None)
        self.assertIsNotNone(provider.snapshot("a"))
        provider = UITreeProvider(mock.Mock(side_effect=Cancelled()), pause=mock.Mock())
        with self.assertRaises(Cancelled):
            provider.snapshot("a")
        provider.pause.assert_not_called()

    def test_locator_refreshes_and_rejects_ambiguous_or_invisible_targets(self):
        body = node("播放", clickable="true", bounds="[100,300][200,400]")
        read = mock.Mock(return_value=(tree(body), (720, 1280)))
        provider = UITreeProvider(read)
        provider.snapshot("a")
        self.assertEqual(provider.locate("a", {"text": "播放"}, (720, 1280)), (100, 300, 100, 100))
        self.assertEqual(read.call_count, 2)
        read.return_value = (tree(body + body), (720, 1280))
        self.assertIsNone(provider.locate("a", {"text": "播放"}, (720, 1280)))


class ChapterManifestTests(TestCase):
    def test_native_chapter_row_keeps_badge_attached_to_its_row(self):
        def row(number, count):
            return node(cls="android.view.ViewGroup", clickable="true", bounds="[0,300][720,400]", children=
                node(number, **{"resource-id": PACKAGE + ":id/tv_sub_index"}) +
                node("章节名称", **{"resource-id": PACKAGE + ":id/tv_name"}) +
                node(str(count), **{"resource-id": PACKAGE + ":id/tv_icon"}))
        manifest = build_manifest(parse_ui_tree(tree(row("1.1.1", 4) + row("1.1.2", 2), web=False)))
        self.assertEqual([(e.number, e.pending) for e in manifest.directory], [("1.1.1", 4), ("1.1.2", 2)])

    def test_six_videos_remain_distinct_even_offscreen(self):
        xml = tree("".join(node("任务点") + node("播放", cls="android.widget.Button", clickable="true") for _ in range(6)))
        manifest = build_manifest(parse_ui_tree(xml, scope="c|3.2"))
        self.assertEqual(manifest.task_points, 6)
        self.assertEqual(len(manifest.items), 6)
        self.assertEqual(len({i.identity for i in manifest.items}), 6)
        self.assertTrue(all(not i.visible for i in manifest.items))
        self.assertFalse(manifest.compare([])["coverage_proven"])

    def test_forty_text_questions_and_stable_identity(self):
        body = node("章节测验")
        for i in range(1, 41):
            body += node(f"{i}.[{'单选题' if i <= 20 else '多选题'}] 第{i}道题")
            body += node("A 对") + node("B 错")
        body += node("提交") + node("保存")
        manifest = build_manifest(parse_ui_tree(tree(body), scope="c|3.3"))
        self.assertEqual(len(manifest.questions), 40)
        self.assertEqual(manifest.questions[0].options, ("A 对", "B 错"))
        moved = build_manifest(parse_ui_tree(tree(body.replace('[0,0][0,0]', '[10,200][300,240]')), scope="c|3.3"))
        self.assertEqual([q.identity for q in manifest.questions], [q.identity for q in moved.questions])

    def test_picture_question_is_not_claimed_to_be_pure_text(self):
        body = node("章节测验") + node("1.[单选题] 公式见图") + node(cls="android.widget.Image") + node("A.一") + node("提交")
        manifest = build_manifest(parse_ui_tree(tree(body)))
        self.assertTrue(manifest.questions[0].has_image)
        self.assertEqual([i.kind for i in manifest.items], ["quiz"])

    def test_state_not_spread_across_mixed_contents(self):
        body = node("任务点已完成") + node("播放", clickable="true") + node("课件.jpg", cls="android.widget.Image")
        manifest = build_manifest(parse_ui_tree(tree(body)))
        self.assertTrue(all(i.state == "unknown" for i in manifest.items))
        self.assertEqual(manifest.completed_markers, 1)


class ScrollControllerTests(TestCase):
    def test_avoids_realistic_full_height_image(self):
        snapshot = parse_ui_tree(tree(node("课件.jpg", cls="android.widget.Image", bounds="[32,254][686,1280]")), size=(720, 1280))
        planned = safe_scroll_gesture(snapshot, (720, 1280), {"start": .88, "end": .64})
        self.assertIsNotNone(planned)
        x = planned["lane"] * 720
        self.assertTrue(x < 32 or x > 686)
        self.assertGreater(x, 8)
        self.assertLess(x, 712)

    def test_no_safe_start_is_not_a_bottom_signal(self):
        snapshot = parse_ui_tree(tree(node("图", cls="android.widget.Image", bounds="[0,200][720,1280]")), size=(720, 1280))
        self.assertIsNone(safe_scroll_gesture(snapshot, (720, 1280), {"start": .88, "end": .64}))

    def test_real_captured_fixture(self):
        xml = (Path(__file__).parent / "fixtures/ui-tree/math-image.xml").read_bytes()
        snapshot = parse_ui_tree(xml, size=(720, 1280), scope="math|1.1")
        manifest = build_manifest(snapshot)
        self.assertEqual([i.kind for i in manifest.items], ["video", "image"])
        self.assertEqual(manifest.task_points, 1)
        self.assertFalse(manifest.items[0].visible)
        self.assertTrue(manifest.items[1].visible)
        self.assertIsNotNone(safe_scroll_gesture(snapshot, (720, 1280), {"start": .88, "end": .64}))

    @skipUnless(os.getenv("MAACOURSE_NATIVE_FIXTURES"), "explicit native UI/vision comparison")
    def test_real_fixture_vision_comparison(self):
        from PIL import Image
        from maacourse.page_preview import recognize_page
        from maacourse.layouts import DIRECTORY, TABS, FLOW, builtin_layout
        fixtures = Path(__file__).parent / "fixtures/ui-tree"
        snapshot = parse_ui_tree((fixtures / "math-image.xml").read_bytes(), size=(720, 1280))
        with Image.open(fixtures / "math-image.png") as image:
            result = recognize_page(image.convert("RGB"), [builtin_layout(k) for k in (DIRECTORY, TABS, FLOW)])
        comparison = build_manifest(snapshot).compare(result.elements)
        self.assertFalse(comparison["coverage_proven"])
        self.assertEqual(comparison["task_points"], 1)
        self.assertEqual(next(row["ui"] for row in comparison["counts"] if row["kind"] == "image"), 1)
