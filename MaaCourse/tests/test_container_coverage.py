from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.container_coverage import HorizontalTabs, NumberedPage, cover_numbered_pages
from maacourse.device import MaaDevice, Match
from maacourse.flow_document import slide_viewer_state, view_embedded_slides
from maacourse.navigation import CourseNavigation, PageTimeout
from maacourse.progress import ReviewRequired


class TabStripTests(TestCase):
    def setUp(self):
        self.width = 720
        self.canvas = np.full((1280, 1120, 3), 255, dtype=np.uint8)
        self.tabs = {}
        names = ("handout", "courseware", "video", "quiz", "label:拓展阅读", "label:课堂活动", "label:资料")
        for index, name in enumerate(names):
            x = 22 + index * 154
            self.canvas[267:326, x:x + 129] = (254, 241, 233) if index != 2 else (255, 153, 0)
            self.canvas[286:308, x + 17:x + (67 + index)] = (70, 70, 72)
            self.tabs[name] = x
        self.pan = 210
        self.frames = {}
        self.nav = mock.Mock()
        self.nav.same_list.side_effect = CourseNavigation.same_list
        self.nav.dismiss_course_notice.side_effect = lambda frame: frame
        self.nav.capture.side_effect = self.capture
        self.nav.scroll.side_effect = self.scroll

    def capture(self):
        if self.pan not in self.frames:
            self.frames[self.pan] = self.canvas[:, self.pan:self.pan + self.width].copy()
        return self.frames[self.pan]

    def read(self, _device, frame, *_args, **_kwargs):
        offset = next(position for position, image in self.frames.items() if image is frame)
        return {name: (Match((left - offset + 13, 280, 100, 34), .99), name == "video")
                for name, left in self.tabs.items()
                if 10 <= left - offset < self.width - 140}

    def scroll(self, _frame, *, axis, lane, start, end, settle):
        self.assertEqual(axis, "horizontal")
        self.assertTrue(.22 < lane < .25)
        self.pan = max(0, min(self.canvas.shape[1] - self.width, self.pan + (180 if start > end else -180)))
        return self.capture()

    def test_overflow_scans_both_edges_and_can_relocate_a_hidden_tab(self):
        first = self.capture()
        visible = {name: value[0] for name, value in self.read(None, first).items()}
        self.assertNotIn("handout", visible)
        self.assertNotIn("label:资料", visible)
        with mock.patch("maacourse.container_coverage.tab_text_targets", side_effect=self.read):
            strip = HorizontalTabs(self.nav, first, visible).cover(visible)
            self.assertTrue(strip.moved)
            self.assertTrue(strip.coverage["left"] and strip.coverage["right"])
            self.assertEqual(strip.names, tuple(self.tabs))
            self.assertIs(strip.frame, self.capture())
            reached, target = strip.find(strip.frame, "handout")
            self.assertIs(reached, self.capture())
        self.assertEqual(target.center[0], 85)
        self.assertEqual(self.pan, 0)

    def test_pixel_overlap_corrects_rounded_ocr_tab_centers(self):
        self.pan = 0
        initial = self.capture()

        def shifted_ocr(device, frame, *args, **kwargs):
            tabs = self.read(device, frame, *args, **kwargs)
            if frame is not initial:
                return {name: (Match((x + 1, y, w, h), hit.score), active)
                        for name, (hit, active) in tabs.items() for x, y, w, h in (hit.box,)}
            return tabs

        visible = {name: hit for name, (hit, _) in self.read(None, initial).items()}
        with mock.patch("maacourse.container_coverage.tab_text_targets", side_effect=shifted_ocr):
            strip = HorizontalTabs(self.nav, initial, visible).cover(visible)
        self.assertEqual(strip.coverage["offsets"], [0, 180, 360, 400])

    def test_a_jump_without_overlap_keeps_coverage_unverified(self):
        first = self.capture()
        visible = {name: value[0] for name, value in self.read(None, first).items()}
        def invalid_move(_frame, **_kwargs):
            self.pan = 0 if self.pan else 400
            return self.capture()
        self.nav.scroll.side_effect = invalid_move
        with mock.patch("maacourse.container_coverage.tab_text_targets", side_effect=self.read):
            strip = HorizontalTabs(self.nav, first, visible)
            with self.assertRaises(ReviewRequired):
                strip.cover(visible)
        self.assertEqual(strip.coverage, {})

    def test_real_navigation_uses_the_verified_hidden_label(self):
        frame, selected = object(), object()
        tab = Match((520, 266, 130, 56), .99)
        nav = CourseNavigation(mock.Mock())
        nav.dismiss_course_notice = lambda image: image
        nav.same_list = lambda *_: True
        nav.tap = mock.Mock()
        nav.wait_for = lambda predicate, *_: (selected, predicate(selected))
        strip = mock.Mock()
        strip.find.return_value = frame, tab
        strip.read.side_effect = lambda image: {"label:资料": (tab, image is selected)}
        self.assertIs(nav.activate_content_tab(frame, "label:资料", strip=strip), selected)
        nav.tap.assert_called_once_with(tab)
        self.assertEqual(nav.active_content_tab, "label:资料")

    def test_horizontal_input_keeps_touch_inside_the_same_lane(self):
        controller = mock.Mock()
        device = SimpleNamespace(controller=controller, checked_job=lambda action, *_: action())
        MaaDevice.scroll(device, self.capture(), start=.72, end=.40, lane=.23, axis="horizontal")
        controller.post_swipe.assert_called_once_with(518, 294, 288, 294, 490)


class NumberedPreviewTests(TestCase):
    def test_previewer_reads_direction_controls_with_the_header_and_page_number(self):
        nav = mock.Mock(app_package="com.chaoxing.mobile")
        nav.foreground_activity.return_value = "com.chaoxing.mobile/.webapp.ui.WebAppCommonViewer"
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        header = [SimpleNamespace(text="内嵌幻灯片", box=(122, 72, 320, 34), score=.99)]
        controls = [SimpleNamespace(text=text, box=box, score=.99) for text, box in (
            ("上一页", (86, 1160, 101, 40)), ("2/3", (306, 1160, 72, 40)), ("下一页", (462, 1160, 102, 40)))]
        with mock.patch("maacourse.flow_document.PageRecognizer") as recognizer:
            recognizer.return_value.ocr.side_effect = [header, controls]
            page = slide_viewer_state(nav, frame, "内嵌幻灯片")
        self.assertEqual((page.number, page.total), (2, 3))
        self.assertLess(page.previous.center[0], page.following.center[0])

    def test_preview_rewinds_and_verifies_every_page(self):
        nav = mock.Mock()
        entry = SimpleNamespace(label="幻灯片")
        read = [NumberedPage(2, 3, "back", "next"), NumberedPage(1, 3, following="first-next"),
                NumberedPage(2, 3, "back", "next"), NumberedPage(3, 3, "back")]
        def wait(predicate, message, _seconds):
            value = predicate("page")
            if value is None:
                raise PageTimeout(message)
            return "page", value

        nav.wait_for.side_effect = wait
        with mock.patch("maacourse.flow_document.click_attachment"), mock.patch(
                "maacourse.flow_document.slide_viewer_state", side_effect=read):
            self.assertIn("连续覆盖第 1 至 3 页", view_embedded_slides(nav, "chapter", entry))
        self.assertEqual(nav.tap.call_args_list, [mock.call("back"), mock.call("first-next"), mock.call("next")])

    def test_preview_rejects_a_skipped_page(self):
        nav = mock.Mock()
        def wait(predicate, message, _seconds):
            self.assertIsNone(predicate("unexpected page"))
            raise PageTimeout(message)
        nav.wait_for.side_effect = wait
        with self.assertRaises(PageTimeout):
            cover_numbered_pages(nav, NumberedPage(1, 3, following="next"), lambda _: NumberedPage(3, 3))
        nav.tap.assert_called_once_with("next")
