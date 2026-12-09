from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

from maacourse.course import load_course, save_course
from maacourse.device import CourseError
from maacourse.flow_document import attachment_in_preview, view_flow_attachment, viewer_content
from maacourse.layouts import DEFAULT_LAYOUTS, FLOW, TABS
from maacourse.navigation import CourseNavigation, PageTimeout
from maacourse.page_preview import Element, Preview
from maacourse.progress import ReviewRequired
from maacourse.tasks import TaskStore


def attachment_preview(*extra):
    return Preview(FLOW, (
        Element("chapter_title", (20, 180, 160, 54), "标题", chapter="1.1"),
        Element("attachment", (170, 390, 430, 70), "文件后缀和大小", "课件.pptx"),
        *extra,
    ), (), "", False, ())


class FlowDocumentTests(TestCase):
    def test_configured_flow_can_enqueue_watch_and_open_video(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "flow.json"
            save_course(path, load_course() | {"layouts": DEFAULT_LAYOUTS | {"content": FLOW}})
            TaskStore.prepare_entry(None, "device", path, "1.1", "watch", None, 0)
            TaskStore.prepare_entry(None, "device", path, "1.1", "open", None, 0)

    def test_layout_mismatch_stops_before_reloading_chapter(self):
        nav = mock.Mock()
        del nav.configured_content_layout
        nav.content_layout = TABS
        nav.chapter_tabs_ready.return_value = None
        nav.foreground_activity.return_value = "com.chaoxing.mobile/example.ChapterDetailActivity"
        with mock.patch("maacourse.flow_document.flow_chapter", return_value="1.1"):
            with self.assertRaisesRegex(ReviewRequired, "选择「无标签正文」"):
                CourseNavigation.chapter_details_ready(nav, object(), "1.1")
            nav.content_layout = FLOW
            self.assertIs(CourseNavigation.chapter_details_ready(nav, object(), "1.1"), True)
            self.assertIsNone(CourseNavigation.chapter_details_ready(nav, object(), "1.10"))

    def test_multiple_or_mixed_attachments_require_review(self):
        for additional in (Element("video", (10, 80, 34, 40), "候选", confirmed=False),
                           Element("attachment", (20, 90, 100, 42), "文件", "另一份.pdf")):
            with self.subTest(kind=additional.kind), self.assertRaises(ReviewRequired):
                attachment_in_preview(attachment_preview(additional), "1.1")

    def test_only_unchanged_chapter_can_open_and_failed_viewer_needs_review(self):
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        nav = mock.Mock()
        nav.app_package = "com.chaoxing.mobile"
        nav.foreground_activity.return_value = "com.chaoxing.mobile/example.ChapterDetailActivity"
        nav.capture.return_value = frame
        nav.same_list.return_value = False
        nav.wait_for.side_effect = PageTimeout("未确认附件阅读器已显示正文")
        with mock.patch("maacourse.flow_document.recognize_page", return_value=attachment_preview()):
            with self.assertRaisesRegex(ReviewRequired, "画面发生变化"):
                view_flow_attachment(nav, "1.1", frame)
            nav.click.assert_not_called()
            nav.same_list.return_value = True
            with self.assertRaisesRegex(ReviewRequired, "未确认附件阅读器"):
                view_flow_attachment(nav, "1.1", frame)
            nav.click.assert_called_once_with((385, 425))
            nav.send_back.assert_not_called()

    def test_viewer_needs_same_filename_and_rendered_body(self):
        nav = mock.Mock()
        nav.app_package = "com.chaoxing.mobile"
        nav.foreground_activity.return_value = "com.chaoxing.mobile/.webapp.ui.WebAppCommonViewer"
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        with mock.patch("maacourse.flow_document.PageRecognizer") as recognizer:
            ocr = recognizer.return_value.ocr
            lines = [SimpleNamespace(text="课件.pptx", box=(157, 78, 401, 34)),
                     SimpleNamespace(text="第一张幻灯片的标题", box=(73, 164, 234, 21))]
            ocr.side_effect = lambda _, *, roi: [line for line in lines if line.box[1] < roi[1] + roi[3]]
            self.assertFalse(viewer_content(nav, frame, "课件.pptx"))
            frame[300:900, 100:240] = 12
            self.assertTrue(viewer_content(nav, frame, "课件.pptx"))
            self.assertFalse(viewer_content(nav, frame, "另一份.pptx"))

            frame[300:900, 100:240] = 255
            frame[300:475:5, 110:570] = (0, 151, 205)
            frame[805:900:5, 110:570] = (20, 20, 20)
            self.assertFalse(viewer_content(nav, frame, "课件.pptx"))
            frame[300:475:3, 110:570] = (0, 151, 205)
            self.assertTrue(viewer_content(nav, frame, "课件.pptx"))
