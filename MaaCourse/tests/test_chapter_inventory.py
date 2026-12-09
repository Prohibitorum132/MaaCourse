from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from maacourse.control import Cancelled
from maacourse.flow_media import ContentBlock, FlowPageLost
from maacourse.progress import ProgressHistory
from maacourse.session import LearningSession


class MixedInventoryTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.history = ProgressHistory(Path(directory.name) / "learning.sqlite3")
        # Different groups have distinct anchors, even if labels and covers repeat.
        self.spec = [
            ("video", "video", "视频"),
            ("pdf1", "attachment", "讲义.pdf"),
            ("slides", "embedded", "内嵌幻灯片"),
            ("quiz1", "quiz", "第一测验"),
            ("quiz2", "quiz", "第二测验"),
            ("pdf2", "attachment", "讲义.pdf"),
        ]
        self.frames = {}
        self.actioned = []
        self.current = None
        self.interrupt = None
        self.error = None
        self.nav = mock.Mock(course={"name": "混合章节"}, content_profile=None, course_path="demo",
                             content_layout="chapter_content_flow", app_package="com.chaoxing.mobile",
                             allowed_content={"video", "attachment", "embedded", "quiz"})
        self.nav.device.address = "test"
        self.nav.device.package_version.return_value = "7.0"
        self.nav.device_call.side_effect = lambda method, *args, **kwargs: method(*args, **kwargs)
        self.nav.foreground_activity.return_value = "com.chaoxing.mobile/.ChapterDetailActivity"
        self.nav.flow_page.return_value = True
        self.nav.same_list.return_value = True
        self.nav.video_load_error.return_value = None
        self.nav.common_matches.return_value = []
        self.nav.play_buttons.return_value = []
        self.nav.video_markers.return_value = []
        self.nav.video_body_top.return_value = 250
        self.nav.return_to_page.side_effect = lambda *_args, **_kwargs: self.current
        self.nav.return_to_chapters.return_value = "目录"
        self.nav.load_chapter.side_effect = lambda *_args, **_kwargs: self.frames[self.spec[0][0]]
        self.nav.device.network_state.return_value = "validated_default_network"
        self.nav.capture.side_effect = lambda: self.current
        self.nav.open_video_target.side_effect = lambda name, _: self.perform(name)
        self.key = ("test", "demo", "1.1")
        for name, _, _ in self.spec:
            self.add_frame(name)

    def add_frame(self, name):
        self.frames[name] = np.zeros((1280, 720, 3), dtype=np.uint8)

    def perform(self, name):
        if name == self.interrupt:
            raise Cancelled()
        if self.error is not None:
            self.error(name)
        self.actioned.append(name)

    def viewports(self, _, frame, *, from_top=True, coverage=None):
        if coverage is not None:
            coverage.update(top=True, bottom=False, offsets=[])
        for step, (name, _, _) in enumerate(self.spec):
            self.current = self.frames[name]
            if coverage is not None:
                coverage["offsets"].append(step * 500)
                coverage["visible_end"] = step * 500 + 1280
            yield self.current, step * 500
        if coverage is not None:
            coverage.update(bottom=True, end_evidence="footer_or_scrollbar")

    def live(self, _, frame, offset, previous=None):
        self.current = frame
        name, kind, label = next(item for item in self.spec if self.frames[item[0]] is frame)
        status = "done" if name in self.actioned and kind in {"video", "quiz"} else "pending"
        return [ContentBlock(kind, 510, label, status, "已核对", name, "0000000000000001" if kind == "video" else "",
                             aspect_ratio=1.78 if kind == "video" else None, target_confirmed=True)]

    def chapter(self, *, resume=False):
        def quiz(_, *, reference, quiz_key):
            name = next(name for name, frame in self.frames.items() if frame is reference)
            self.perform(name)

        session = LearningSession(self.nav, self.history, chapter_review=quiz)
        session.chapter = self.key[-1]
        session.resume_content_scan = resume
        session.watch_opened_video = mock.Mock(side_effect=lambda: self.current)

        def attachment(_, _chapter, _frame, *, document):
            self.perform(document)

        def slide(_, _frame, entry):
            self.perform(entry)
            return "末页 3/3"

        with mock.patch("maacourse.chapter_scan.chapter_viewports", side_effect=self.viewports), \
                mock.patch("maacourse.chapter_scan.viewport_scene", side_effect=self.live), \
                mock.patch("maacourse.content_adapters.view_flow_attachment", side_effect=attachment), \
                mock.patch("maacourse.content_adapters.view_embedded_slides", side_effect=slide):
            return session.watch_flow_chapter(self.frames["video"])

    def snapshot(self):
        return self.history.records.chapter_scan(self.key, "body")

    def test_initial_scan_interruption_resume_and_added_task(self):
        self.interrupt = "quiz1"
        with self.assertRaises(Cancelled):
            self.chapter()
        self.assertEqual(self.actioned, ["video", "pdf1", "slides"])
        first = self.snapshot()
        self.assertEqual(first["coverage"]["block_count"], 6)
        self.assertEqual(first["coverage"]["comparison"], "independent_scan")
        self.assertEqual(len({row["content_id"] for row in first["blocks"]}), 6)

        self.interrupt = None
        self.assertTrue(self.chapter(resume=True))
        self.assertEqual(self.actioned, [item[0] for item in self.spec])
        completed = self.snapshot()["blocks"]
        self.assertEqual([row["status"] for row in completed], ["done", "viewed", "viewed", "done", "done", "viewed"])
        self.assertIsNotNone(self.history.records.quiz_submission((*self.key, completed[3]["content_id"])))
        self.assertNotEqual(completed[3]["content_id"], completed[4]["content_id"])

        self.spec.append(("new_video", "video", "视频"))
        self.add_frame("new_video")
        self.assertTrue(self.chapter(resume=True))
        final = self.snapshot()
        self.assertEqual(self.actioned, [item[0] for item in self.spec])
        self.assertEqual(final["coverage"]["block_count"], 7)
        self.assertEqual([row["content_id"] for row in final["blocks"][:6]],
                         [row["content_id"] for row in completed])
        summary = self.history.records.latest_chapter_runs("test", "demo")["1.1"]
        self.assertEqual((summary["found"], summary["processed"], summary["needs_review"]), (7, 1, 0))
        self.assertGreater(summary["scan_frames"], 0)

    def test_long_chapter_starts_each_pass_after_reentering_at_the_top(self):
        original = self.viewports
        starts = []

        def viewports(nav, frame, **kwargs):
            starts.append(frame)
            if frame is not self.frames["video"]:
                raise FlowPageLost("卷尾反向定位无法核实重叠")
            yield from original(nav, frame, **kwargs)

        self.viewports = viewports
        self.assertTrue(self.chapter())
        self.assertEqual(len(starts), 3)
        self.assertEqual(self.nav.load_chapter.call_count, 2)
        self.assertEqual(self.actioned, [item[0] for item in self.spec])

    def test_cursor_gap_recovers_without_repeating_an_executed_block(self):
        original = self.viewports
        execution_count = 0

        def viewports(nav, frame, *, from_top=True, coverage=None):
            nonlocal execution_count
            if coverage is not None:
                yield from original(nav, frame, from_top=from_top, coverage=coverage)
                return
            execution_count += 1
            views = original(nav, frame, from_top=from_top)
            first = next(views)
            yield first
            if execution_count == 1:
                raise FlowPageLost("定位相邻内容时失去滚动重叠")
            yield from views

        self.viewports = viewports
        self.assertTrue(self.chapter())
        self.assertEqual(execution_count, 2)
        self.assertEqual(self.actioned, [item[0] for item in self.spec])
        self.assertEqual(self.nav.load_chapter.call_count, 3)

    def test_partial_and_plain_images_do_not_count_as_attempted_failures(self):
        from maacourse.progress import ReviewRequired

        self.spec[2:2] = [("image1", "embedded", ""), ("image2", "embedded", ""),
                          ("blocked1", "embedded", "有标题的课件1"), ("blocked2", "embedded", "有标题的课件2")]
        for name in ("image1", "image2", "blocked1", "blocked2"):
            self.add_frame(name)
        original = self.live

        def observations(nav, frame, offset, previous=None):
            if any(self.frames[name] is frame for name in ("image1", "image2")):
                return [ContentBlock("embedded", 500, "", "partial", "图片色带", poster_span=(470, 540))]
            for name in ("blocked1", "blocked2"):
                if self.frames[name] is frame:
                    return [ContentBlock("embedded", 500, name, "partial", "独立标题", boundary_hint=True)]
            return original(nav, frame, offset, previous)

        def missing_reader(name):
            if name == "pdf1":
                raise ReviewRequired("文件预览不可用")

        self.live = observations
        self.error = missing_reader
        with self.assertRaisesRegex(ReviewRequired, "本章共有 3 个内容块"):
            self.chapter()
        self.assertEqual(self.actioned, ["video", "slides", "quiz1", "quiz2", "pdf2"])
        run = self.history.records.latest_chapter_runs("test", "demo")["1.1"]
        self.assertEqual((run["found"], run["processed"], run["needs_review"], run["covered"]), (8, 5, 3, True))

    def test_unregistered_kind_never_uses_another_adapter(self):
        from maacourse.content_adapters import CONTENT_ADAPTERS
        from maacourse.layouts import CONTENT_TYPES
        from maacourse.progress import ReviewRequired

        self.assertEqual(set(CONTENT_ADAPTERS), set(CONTENT_TYPES))
        self.spec[2:2] = [("external", "discussion", "讨论")]
        self.add_frame("external")
        self.nav.allowed_content.add("discussion")
        with self.assertRaisesRegex(ReviewRequired, "1 个内容块"):
            self.chapter()
        self.assertEqual(self.actioned, ["video", "pdf1", "slides", "quiz1", "quiz2", "pdf2"])
        row = next(row for row in self.snapshot()["blocks"] if row["kind"] == "discussion")
        self.assertEqual(row["status"], "needs_review")
        self.assertIn("没有登记的处理适配器", row["evidence"])

    def test_unknown_task_records_evidence_and_allows_later_blocks(self):
        from maacourse.device import Match
        from maacourse.progress import ReviewRequired

        self.spec[2:2] = [("unclassified", "unknown", ""), ("extra_play", "unknown", "")]
        for name in ("unclassified", "extra_play"):
            self.add_frame(name)
        original = self.live
        def observations(nav, frame, offset, previous=None):
            if any(self.frames[name] is frame for name in ("unclassified", "extra_play")):
                return []
            return original(nav, frame, offset, previous)
        self.live = observations
        self.nav.video_markers.side_effect = lambda f: [(Match((32, 402, 112, 36), .96), True)] \
            if f is self.frames["unclassified"] else []
        self.nav.play_buttons.side_effect = lambda f: [Match((336, 490, 48, 56), .93)] \
            if f is self.frames["extra_play"] else []
        self.nav.content_evidence.side_effect = ["task.png", "play.png"]

        with self.assertRaisesRegex(ReviewRequired, "1 个内容块"):
            self.chapter()
        self.assertEqual(self.actioned, ["video", "pdf1", "slides", "quiz1", "quiz2", "pdf2"])
        saved = self.snapshot()
        unknown = [row for row in saved["blocks"] if row["kind"] == "unknown"]
        self.assertEqual([row["status"] for row in unknown], ["needs_review", "observed"])
        self.assertEqual([item["snapshot"] for item in saved["coverage"]["unknown_evidence"]], ["task.png", "play.png"])
        self.assertEqual(self.nav.content_evidence.call_count, 2)

    def test_confirmed_quiz_or_cross_frame_video_owns_its_task_marker(self):
        from maacourse.device import Match
        from maacourse.unknown_content import UnknownContent

        image = self.frames["video"]
        unknown = UnknownContent(24)
        self.nav.video_markers.return_value = [(Match((32, 402, 112, 36), .96), True)]
        unknown.observe(self.nav, image, 0, [])
        for owned in (ContentBlock("video", 420, "视频", "done", "跨屏确认", boundary_hint=True),
                      ContentBlock("quiz", 580, "测验", "pending", "起点", boundary_hint=True, anchor_span=(560, 650))):
            self.assertEqual(list(unknown.unbound([owned])), [])

    def test_quiz_heading_can_separate_its_task_marker_from_the_form_start(self):
        from maacourse.unknown_content import task_marker_bound

        quiz = ContentBlock("quiz", 608, "2.3 专题测试", "pending", "由此作答",
                            boundary_hint=True, target_confirmed=True, anchor_span=(592, 625))
        row = {"kind": "quiz", "anchor_y": 608, "anchor_span": [592, 625], "state": "pending"}
        for form in (quiz, row):
            self.assertTrue(task_marker_bound(307, float("inf"), [form], 26, 720))
            self.assertFalse(task_marker_bound(307, 550, [form], 26, 720))

    def test_known_partial_inventory_stops_when_unconfirmed_content_appears(self):
        from maacourse.chapter_scan import ChapterScan, InventoryChanged
        from maacourse.progress import ReviewRequired

        session = LearningSession(self.nav, self.history)
        session.chapter = self.key[-1]
        scan = ChapterScan(session, self.frames["video"])

        def publish(*_):
            scan.coverage["scan_mismatch_partial"] = True

        def execute(_):
            raise InventoryChanged("画面出现清单外的测验末尾")

        with mock.patch.object(scan, "publish", side_effect=publish) as published, \
                mock.patch.object(scan, "execute", side_effect=execute), \
                mock.patch.object(scan, "reenter") as reenter:
            with self.assertRaisesRegex(ReviewRequired, "剩余条目需核对"):
                scan.run()

        published.assert_called_once()
        reenter.assert_not_called()

    def test_footer_without_form_start_is_retained_for_review(self):
        from maacourse.device import Match
        from maacourse.progress import ReviewRequired

        submit = Match((490, 995, 104, 38), .98)
        save = Match((126, 995, 104, 38), .98)

        def hits(frame, name):
            if frame is not self.frames["slides"]:
                return []
            return {"quiz_save": [save], "quiz_submit": [submit]}.get(name, [])

        self.nav.common_matches.side_effect = hits
        with self.assertRaisesRegex(ReviewRequired, "1 个内容块"):
            self.chapter()
        self.assertEqual(self.actioned, [item[0] for item in self.spec])
        unknown = [row for row in self.snapshot()["blocks"] if row["status"] == "needs_review"]
        self.assertEqual([row["label"] for row in unknown], ["测验末尾"])

    def test_page_failure_does_not_execute_remaining_content(self):
        def page_lost(name):
            if name == "pdf1":
                raise FlowPageLost("原章节失去确认")

        self.error = page_lost
        with self.assertRaises(FlowPageLost):
            self.chapter()
        self.assertEqual(self.actioned, ["video"])
        self.assertEqual(self.snapshot()["blocks"][0]["status"], "done")

    def test_block_failure_continues_until_three_consecutive_failures(self):
        from maacourse.progress import ReviewRequired

        def bad_previews(name):
            if name in {"pdf1", "slides", "quiz1"}:
                raise ReviewRequired("画面未确认")

        self.error = bad_previews
        with self.assertRaisesRegex(ReviewRequired, "连续 3"):
            self.chapter()
        self.assertEqual(self.actioned, ["video"])
        self.assertEqual([row["status"] for row in self.snapshot()["blocks"][1:4]], ["needs_review"] * 3)

        self.error = None
        self.assertTrue(self.chapter(resume=True))
        self.assertEqual(self.actioned, [item[0] for item in self.spec])


class IdentityAndCoverageTests(TestCase):
    def test_ids_exclude_fingerprints_and_keep_identical_covers_at_separate_anchors(self):
        from maacourse.flow_media import ChapterContentIndex

        nav = mock.Mock()
        rows = (395, 855)
        manifests = []
        for fingerprint in ("0000000000000001", "ffffffffffffffff"):
            index = ChapterContentIndex()
            blocks = [ContentBlock("video", y, "视频", "done", "封面", fingerprint=fingerprint)
                      for y in rows]
            list(index.observe("frame", nav, 0, blocks=blocks))
            manifests.append(list(index.ids.values()))
        self.assertEqual(manifests[0], manifests[1])
        self.assertEqual(len(set(manifests[0])), 2)

    def test_cross_viewport_video_uses_shared_poster_edges(self):
        from maacourse.device import Match
        from maacourse.flow_media import viewport_scene

        rng = np.random.default_rng(59)
        original = np.full((1280, 720, 3), 255, dtype=np.uint8)
        new = np.full_like(original, 255)
        new[520:880, 33:680] = rng.integers(0, 255, (360, 647, 3), dtype=np.uint8)
        original[1080:1280] = new[520:720]
        old_marker = Match((25, 756, 150, 36), .98)
        button = Match((331, 670, 58, 60), .98)
        nav = mock.Mock(active_chapter="1.1")
        nav.video_body_top.return_value = 254
        nav.video_markers.side_effect = lambda image: [(old_marker, True)] if image is original else []
        nav.play_buttons.return_value = [button]
        nav.video_cover.return_value = new[520:880:3, 36:677:4]
        partial = ContentBlock("video", old_marker.center[1], "视频", "partial", "观看条件", boundary_hint=True)
        with mock.patch("maacourse.flow_media.block_text", return_value=[]), \
                mock.patch("maacourse.flow_media.content_scene",
                           side_effect=lambda _, image: (partial,) if image is original else ()):
            joined = viewport_scene(nav, new, 560, (original, 0))
            self.assertEqual(len(joined), 1)
            self.assertEqual(joined[0].target.anchor_y, old_marker.center[1])
            self.assertTrue(joined[0].target_confirmed)
            original[1080:1280, 36:48] = 0
            self.assertEqual(viewport_scene(nav, new, 560, (original, 0)), ())

    def test_v2_records_and_submission_reservations_survive_upgrade(self):
        from contextlib import closing
        from sqlite3 import connect

        with TemporaryDirectory() as directory:
            path = Path(directory) / "learning.sqlite3"
            with closing(connect(path)) as db, db:
                db.execute("""CREATE TABLE chapter_content (
                    device TEXT, course_key TEXT, chapter TEXT, content_id TEXT, kind TEXT, label TEXT,
                    status TEXT, evidence TEXT, updated_at TEXT,
                    PRIMARY KEY(device, course_key, chapter, content_id))""")
                db.execute("""CREATE TABLE quiz_submission (
                    device TEXT, course_key TEXT, chapter TEXT, quiz_key TEXT, state TEXT, updated_at TEXT,
                    PRIMARY KEY(device, course_key, chapter, quiz_key))""")
                db.execute("INSERT INTO chapter_content VALUES ('device','course','1.1','old','attachment','A.pdf','viewed','viewer','date')")
                db.execute("INSERT INTO quiz_submission VALUES ('device','course','1.1','chapter_quiz','uncertain','date')")
                db.execute("PRAGMA user_version=2")
            records = ProgressHistory(path).records
            key = ("device", "course", "1.1")
            self.assertEqual(records.quiz_submission((*key, "chapter_quiz")), "uncertain")
            self.assertTrue(path.with_suffix(".v2.sqlite3").is_file())
            row = dict(content_id="anchor:demo", kind="attachment", label="A.pdf", status="pending",
                       evidence="旧标题已核实", anchor_y=456, anchor_span=None, fingerprint="", aspect_ratio=None,
                       prev_id=None, next_id=None, state="pending", legacy_id="old", ordinal=1)
            records.publish_chapter_scan(key, "body", "scan", {}, {"bottom": True}, [row])
            self.assertEqual(records.chapter_scan(key, "body")["blocks"][0]["status"], "viewed")
            with closing(connect(path)) as db:
                self.assertEqual(db.execute("PRAGMA user_version").fetchone(), (3,))
                self.assertEqual(db.execute("SELECT status FROM chapter_content WHERE content_id='old'").fetchone(), ("viewed",))

    def test_second_quiz_footer_cannot_be_used_for_the_first(self):
        from maacourse.device import Match
        from maacourse.quiz import QuizScope, quiz_footer

        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        nav = mock.Mock(quiz_heading="第一测验", quiz_scope=QuizScope("第一测验", 410, 780, frame, 0))
        footer_1, footer_2 = Match((495, 657, 100, 35), .98), Match((495, 993, 100, 35), .99)
        save_1, save_2 = Match((125, 658, 100, 35), .98), Match((125, 994, 100, 35), .99)
        templates = {"quiz_submit": [footer_1, footer_2], "quiz_save": [save_1, save_2]}
        nav.common_matches.side_effect = lambda _, key: templates.get(key, [])
        self.assertIs(quiz_footer(nav, frame), footer_1)
        templates["quiz_submit"] = [footer_2]
        self.assertIsNone(quiz_footer(nav, frame))
