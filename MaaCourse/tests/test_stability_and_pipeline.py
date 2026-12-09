"""Tests for Phase 1 stability upgrades (Android playback signals, UI-tree PDF viewer)
and Phase 2/3 MaaPipelineEditor-style declarative Pipeline schema, runner, and store."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic
from types import SimpleNamespace
import os
import unittest
from unittest import mock

import numpy as np

from maacourse.device import Match, parse_android_playback_signals
from maacourse.flow_document import viewer_content
from maacourse.layouts import TABS
from maacourse.navigation import Cancelled, CourseNavigation, VideoIdentityUnknown, VideoStateUnknown, VideoTarget
from maacourse.pipeline_runner import PipelineRunner
from maacourse.pipeline_schema import (
    BUILTIN_PIPELINES,
    load_preset_pipeline,
    make_blank_pipeline,
    make_edge,
    make_group,
    make_node,
    pipeline_path_warnings,
    validate_pipeline,
)
from maacourse.player import Controls, Playback, PlayerMonitor
from maacourse.progress import ReviewRequired
from maacourse.ui_tree import UITreeProvider, parse_ui_tree
from src.core.pipeline_store import PipelineStore


def _portrait_player_frame(*, cyan_center: bool = False) -> np.ndarray:
    """Create a 720x1280 portrait video frame with black lower half and optional cyan center graphic."""
    frame = np.zeros((1280, 720, 3), dtype=np.uint8)
    # Upper video area (neutral gray scene)
    frame[50:420, :] = (80, 80, 80)
    if cyan_center:
        # Paint bright cyan ring around (360, 210) that would fool spinner() without system audio check
        yy, xx = np.ogrid[:1280, :720]
        dist = np.hypot(xx - 360, yy - 210)
        ring = (dist > 22) & (dist < 33)
        frame[ring] = (230, 190, 20)
    return frame


class AndroidPlaybackSignalsTests(unittest.TestCase):
    def test_parse_android_playback_signals_extracts_audio_media_and_wakelock(self):
        dump = (
            "AudioPlaybackConfiguration piid:47 type:android.media.MediaPlayer u/pid:10123/4512 "
            "package:com.chaoxing.mobile state:started attr:USAGE_MEDIA\n"
            "===MS===\n"
            "com.chaoxing.mobile/ChaoxingPlayer (userId=0)\n"
            "  state=PlaybackState {state=3, position=142500, buffered position=180000}\n"
            "===PW===\n"
            "Wake Locks: size=1\n"
            "  SCREEN_BRIGHT_WAKE_LOCK 'ChaoxingVideo' ACQ=-2m10s (uid=10123 pid=4512 pkg=com.chaoxing.mobile)\n"
        )
        sig = parse_android_playback_signals(dump, "com.chaoxing.mobile")
        self.assertTrue(sig["audio_active"])
        self.assertEqual(sig["media_state"], "playing")
        self.assertEqual(sig["position_sec"], 142)
        self.assertTrue(sig["wake_lock"])

    def test_player_monitor_uses_system_audio_for_static_ppt_and_suppresses_false_cyan_buffer(self):
        nav = SimpleNamespace(
            player_activity=".CoursePlayerWithNoteActivity",
            app_package="com.chaoxing.mobile",
            video_load_error=lambda _f: None,
            player_controls=lambda _f: False,
            playback_signals=lambda: {"audio_active": True, "media_state": "playing", "position_sec": 35, "wake_lock": True},
        )
        monitor = PlayerMonitor(nav, started=True)
        # Static identical frame with cyan center graphic -> still PLAYING (NOT buffering, NOT unknown!)
        frame = _portrait_player_frame(cyan_center=True)
        obs = monitor.observe(frame, "com.chaoxing.mobile/.CoursePlayerWithNoteActivity")
        self.assertEqual(obs.state, Playback.PLAYING)
        self.assertEqual(obs.controls, Controls.HIDDEN)
        self.assertTrue(obs.audio_active)
        self.assertTrue(obs.motion)

    def test_player_monitor_still_detects_real_buffering_when_audio_inactive(self):
        nav = SimpleNamespace(
            player_activity=".CoursePlayerWithNoteActivity",
            app_package="com.chaoxing.mobile",
            video_load_error=lambda _f: None,
            player_controls=lambda _f: False,
            playback_signals=lambda: {"audio_active": False, "media_state": "buffering", "position_sec": 35, "wake_lock": True},
        )
        monitor = PlayerMonitor(nav, started=True)
        frame = _portrait_player_frame(cyan_center=True)
        obs = monitor.observe(frame, "com.chaoxing.mobile/.CoursePlayerWithNoteActivity")
        self.assertEqual(obs.state, Playback.BUFFERING)


class UITreePdfViewerTests(unittest.TestCase):
    def test_pdf_viewer_confirmed_via_ui_tree_even_on_blank_light_cover(self):
        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.widget.FrameLayout" bounds="[0,0][720,1280]" text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false">'
            '<node package="com.chaoxing.mobile" class="android.widget.TextView" bounds="[80,50][620,110]" text="1.1.1 课程介绍.pdf" content-desc="" resource-id="com.chaoxing.mobile:id/title" clickable="false" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,130][720,1200]" text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[40,200][680,1000]" text="第1页 课程简介" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false"/>'
            '</node></node></hierarchy>'
        )
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        nav = SimpleNamespace(
            app_package="com.chaoxing.mobile",
            ui_tree=provider,
            foreground_activity=lambda: "com.chaoxing.mobile/.activity.DocumentReaderActivity",
            device=mock.Mock(),
        )
        # Blank white frame (would fail pure-pixel ink check!), yet UI tree confirms viewer cleanly!
        white_frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        with mock.patch("maacourse.document.is_document_viewer", return_value=True):
            self.assertTrue(viewer_content(nav, white_frame, "1.1.1 课程介绍.pdf"))

    def test_pdf_viewer_rejects_loading_state_in_ui_tree(self):
        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.widget.TextView" bounds="[80,50][620,110]" text="1.1.1 课程介绍.pdf" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.widget.TextView" bounds="[260,600][460,660]" text="正在加载" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false"/>'
            '</hierarchy>'
        )
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        nav = SimpleNamespace(
            app_package="com.chaoxing.mobile",
            ui_tree=provider,
            foreground_activity=lambda: "com.chaoxing.mobile/.activity.DocumentReaderActivity",
            device=mock.Mock(),
        )
        with mock.patch("maacourse.document.is_document_viewer", return_value=True):
            self.assertFalse(viewer_content(nav, np.full((1280, 720, 3), 255, dtype=np.uint8), "1.1.1 课程介绍.pdf"))


class PipelineSchemaAndRunnerTests(unittest.TestCase):
    def test_all_builtin_preset_pipelines_validate(self):
        for pid in BUILTIN_PIPELINES:
            doc = load_preset_pipeline(pid)
            self.assertEqual(doc["id"], pid)
            self.assertTrue(doc["builtin"])
            self.assertGreaterEqual(len(doc["nodes"]), 5)

    def test_pipeline_rejects_executable_fields_and_missing_start(self):
        bad = make_blank_pipeline("bad")
        bad["script"] = "os.system('calc')"
        with self.assertRaises(ValueError):
            validate_pipeline(bad)

        no_start = make_blank_pipeline("no_start")
        no_start["nodes"] = [n for n in no_start["nodes"] if n["type"] != "start"]
        no_start["edges"] = []
        with self.assertRaises(ValueError):
            validate_pipeline(no_start)

    def test_output_port_is_unique_and_successful_dangling_node_is_incomplete(self):
        doc = make_blank_pipeline("断线")
        doc["nodes"].append(make_node("wait", node_id="wait", params={"seconds": 0.0}))
        doc["edges"].append(make_edge("start", "wait"))
        with self.assertRaisesRegex(ValueError, "同一个输出端口"):
            validate_pipeline(doc)
        doc["edges"].pop(0)
        self.assertEqual(pipeline_path_warnings(doc), [
            "从开始节点出发无法到达结束节点", "「等待延时」的成功出口未连接",
        ])
        nav = SimpleNamespace(pause=mock.Mock())
        result = PipelineRunner(nav, doc).run()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["executed"], ["start", "wait"])
        doc["edges"].append(make_edge("wait", "end", "on_error"))
        self.assertEqual(pipeline_path_warnings(doc), ["「等待延时」的成功出口未连接"])

    def test_node_timeout_interrupts_wait_and_inherits_parent_deadline(self):
        main = make_blank_pipeline("主流程")
        child = make_blank_pipeline("子流程")
        wait = make_node("wait", node_id="wait", params={"seconds": 10.0})
        child["nodes"].append(wait)
        child["edges"] = [make_edge("start", "wait"), make_edge("wait", "end", "on_error")]
        call = make_node("call_pipeline", node_id="call", params={"pipeline_id": child["id"]})
        call["timeout"] = 0.5
        call["max_retries"] = 2
        main["nodes"].append(call)
        main["edges"] = [make_edge("start", "call"), make_edge("call", "end", "on_error")]
        elapsed = [0.0]

        def sleep(seconds):
            elapsed[0] += seconds

        nav = SimpleNamespace(clock=lambda: elapsed[0], pause=mock.Mock(side_effect=sleep), report=mock.Mock())
        trace = mock.Mock()
        result = PipelineRunner(nav, main, pipeline_loader=lambda _pid: child, on_node_state=trace).run()
        self.assertEqual(result["status"], "completed")
        self.assertNotIn(f"{child['id']}:end", result["executed"])
        nav.pause.assert_called_once_with(0.5)
        trace.assert_any_call("call", "error", "节点「调用外部流程」超时（0.5 秒）", None)

    def test_subflow_navigation_invalidates_caller_target_even_without_context_transfer(self):
        child = make_blank_pipeline("返回")
        child["nodes"].append(make_node("back", node_id="back"))
        child["edges"] = [make_edge("start", "back"), make_edge("back", "end")]
        for pass_context in (True, False):
            with self.subTest(pass_context=pass_context):
                doc = make_blank_pipeline("调用后尝试旧坐标")
                doc["nodes"].extend([
                    make_node("call_pipeline", node_id="call",
                              params={"pipeline_id": child["id"], "pass_context": pass_context}),
                    make_node("click", node_id="click"),
                ])
                doc["edges"] = [make_edge("start", "call"), make_edge("call", "click"), make_edge("click", "end")]
                nav = SimpleNamespace(send_back=mock.Mock(), click=mock.Mock(), report=mock.Mock())
                runner = PipelineRunner(nav, doc, pipeline_loader=lambda _pid: child)
                runner.ctx.last_box = (12, 24, 40, 40)
                result = runner.run()
                self.assertEqual(result["status"], "stopped_on_error")
                self.assertIsNone(runner.ctx.last_box)
                nav.click.assert_not_called()

    def test_click_rechecks_the_target_if_the_page_changes_between_nodes(self):
        package = "com.chaoxing.mobile"
        xml = (f'<hierarchy><node package="{package}" resource-id="{package}:id/play" '
               'text="播放" bounds="[30,50][90,100]"/></hierarchy>')
        snapshot = parse_ui_tree(xml, size=(120, 160))
        before = np.zeros((160, 120, 3), dtype=np.uint8)
        for click_after in (False, True):
            for target_changed in (False, True):
                with self.subTest(click_after=click_after, target_changed=target_changed):
                    after = before.copy()
                    if target_changed:
                        after[50:100, 30:90] = 255
                    else:
                        after[120:] = 255
                    doc = make_blank_pipeline("坐标复核")
                    doc["nodes"].append(make_node("find_ui_node", node_id="find", params={
                        "mode": "id", "value": "play", "web": False, "click_after": click_after,
                    }))
                    doc["edges"] = [make_edge("start", "find")]
                    if click_after:
                        doc["edges"].append(make_edge("find", "end"))
                    else:
                        doc["nodes"].append(make_node("click", node_id="click"))
                        doc["edges"].extend([make_edge("find", "click"), make_edge("click", "end")])
                    nav = SimpleNamespace(
                        capture=mock.Mock(side_effect=[before, after]), refresh_ui_tree=lambda **_: snapshot,
                        click=mock.Mock(), pause=mock.Mock(), report=mock.Mock(), same_list=CourseNavigation.same_list,
                    )
                    result = PipelineRunner(nav, doc).run()
                    if target_changed:
                        self.assertEqual(result["status"], "stopped_on_error")
                        self.assertIn("命中区域已变化", result["detail"])
                        nav.click.assert_not_called()
                    else:
                        self.assertEqual(result["status"], "completed")
                        nav.click.assert_called_once_with((60, 75))

    def test_video_skill_records_completion_only_after_original_task_is_verified(self):
        doc = make_blank_pipeline("视频")
        node = make_node("play_video", node_id="video")
        doc["nodes"].append(node)
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        target = SimpleNamespace(button=SimpleNamespace(box=(1, 2, 3, 4)))
        events = mock.Mock()
        nav = SimpleNamespace(
            app_package="com.chaoxing.mobile", player_activity=".Player", active_video=target,
            active_chapter="3.2", completed_video_frame=None, capture=lambda: frame,
            foreground_activity=lambda: "com.chaoxing.mobile/.Player", video_load_error=lambda _frame: False,
            open_video_target=events.open_video_target, send_back=events.send_back,
            confirm_completed_video=events.confirm_completed_video,
        )
        blocks = [SimpleNamespace(kind="video", status="pending", target=target)]
        events.confirm_completed_video.side_effect = VideoStateUnknown("未确认原视频")
        with mock.patch("maacourse.flow_media.visible_blocks", return_value=blocks), mock.patch(
            "maacourse.video_playback.monitor_with_recovery", return_value=(frame, Playback.ENDED)
        ) as monitor:
            runner = PipelineRunner(nav, doc)
            self.assertFalse(runner.run_single_node("video")[0])
            self.assertEqual(runner.ctx.completed_skills, [])
            events.confirm_completed_video.side_effect = None
            events.confirm_completed_video.return_value = frame
            self.assertTrue(runner.run_single_node("video")[0])
            self.assertEqual(runner.ctx.completed_skills, ["play_video"])
            self.assertEqual(monitor.call_count, 2)
            node["params"]["watch_to_end"] = False
            open_only = PipelineRunner(nav, doc)
            self.assertTrue(open_only.run_single_node("video")[0])
            self.assertEqual(open_only.ctx.completed_skills, [])
            self.assertEqual(monitor.call_count, 2)
        self.assertEqual([call[0] for call in events.mock_calls[:3]],
                         ["open_video_target", "send_back", "confirm_completed_video"])

    def test_stationary_scroll_requires_boundary_evidence(self):
        doc = make_blank_pipeline("滑动")
        doc["nodes"].append(make_node("scroll", node_id="scroll"))
        doc["nodes"].append(make_node("loop", node_id="loop"))
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        nav = SimpleNamespace(capture=lambda: frame, scroll=mock.Mock(return_value=frame),
                              same_list=lambda *_: True, video_edges=lambda _: (False, True),
                              last_scroll_guarded=True)
        runner = PipelineRunner(nav, doc)
        self.assertIn("未核实滚动边界", runner.run_single_node("scroll")[1])
        self.assertTrue(runner.run_single_node("loop")[0])
        self.assertTrue(nav.scroll.call_args.kwargs["refresh_tree"])
        nav.last_scroll_guarded = False
        self.assertIn("已识别到页面滚动边界", runner.run_single_node("scroll")[1])
        self.assertEqual(runner.run_single_node("loop")[:2], (False, "已识别到底部，退出循环"))

    def test_ui_locator_accepts_web_element_ids_and_explains_text_in_id_mode(self):
        xml = (
            '<hierarchy><node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,0][720,1280]">'
            '<node package="com.chaoxing.mobile" resource-id="html-play" text="播放" bounds="[20,50][100,110]"/>'
            '</node></hierarchy>'
        )
        snapshot = parse_ui_tree(xml, size=(720, 1280))
        frame = np.zeros((1280, 720, 3), dtype=np.uint8)
        doc = make_blank_pipeline("控件 ID")
        node = make_node("find_ui_node", node_id="find", params={"mode": "id", "value": "html-play"})
        doc["nodes"].append(node)
        runner = PipelineRunner(SimpleNamespace(), doc)
        self.assertTrue(runner.run_single_node("find", frame=frame, snapshot=snapshot)[0])
        node["params"]["value"] = "观看时长需 ≥ 总时长"
        ok, detail, _ = runner.run_single_node("find", frame=frame, snapshot=snapshot)
        self.assertFalse(ok)
        self.assertIn("包含文字", detail)
        self.assertIsNone(runner.ctx.last_box)

    def test_missing_named_child_entry_does_not_run_its_start(self):
        child = make_blank_pipeline("子流程")
        doc = make_blank_pipeline("主流程")
        doc["nodes"].append(make_node("call_pipeline", node_id="call", params={
            "pipeline_id": child["id"], "target_node": "removed_entry",
        }))
        nav = SimpleNamespace(report=mock.Mock())
        runner = PipelineRunner(nav, doc, pipeline_loader=lambda _: child)
        self.assertIn("找不到入口", runner.run_single_node("call")[1])
        nav.report.assert_not_called()

    def test_legacy_quiz_flag_cannot_override_manual_review(self):
        doc = make_blank_pipeline("测验")
        doc["nodes"].append(make_node("auto_quiz", node_id="quiz", params={"auto_submit": True}))
        frame = np.zeros((40, 40, 3), dtype=np.uint8)
        nav = SimpleNamespace(active_chapter="3.3", capture=lambda: frame, common_best=lambda *_: None)
        debug = PipelineRunner(nav, doc)
        self.assertFalse(debug.run_single_node("quiz")[0])
        review = mock.Mock()
        runner = PipelineRunner(nav, doc, review_quiz=review)
        self.assertTrue(runner.run_single_node("quiz")[0])
        review.assert_called_once_with("3.3", reference=frame, quiz_key=None)

    def test_custom_ui_rule_selects_video_for_independent_open_and_watch_steps(self):
        xml = ('<hierarchy><node package="com.chaoxing.mobile" resource-id="play-second" '
               'text="播放" bounds="[10,80][36,102]"/></hierarchy>')
        frame = np.zeros((120, 60, 3), dtype=np.uint8)
        snapshot = parse_ui_tree(xml, size=(60, 120))
        marker = Match((2, 5, 5, 5), 1.0)
        first = VideoTarget(marker, Match((10, 20, 26, 22), 1.0), frame, chapter="3.1")
        second = VideoTarget(marker, Match((10, 80, 26, 22), 1.0), frame, chapter="3.1")
        blocks = [SimpleNamespace(kind="video", status="pending", target=target) for target in (first, second)]
        nav = SimpleNamespace(capture=lambda: frame, refresh_ui_tree=lambda **_: snapshot,
                              prepare_pipeline_chapter=lambda _: "3.2", open_video_target=mock.Mock(),
                              report=mock.Mock())
        doc = make_blank_pipeline("视频步骤")
        doc["nodes"].extend([
            make_node("find_ui_node", node_id="choose", params={"value": "play-second", "mode": "id", "web": False}),
            make_node("locate_video", node_id="locate", params={"use_last_match": True}),
            make_node("open_video", node_id="open"),
            make_node("watch_video", node_id="watch"),
        ])
        route = ("start", "choose", "locate", "open", "watch", "end")
        doc["edges"] = [make_edge(source, target) for source, target in zip(route, route[1:])]
        watch = mock.Mock(return_value=frame)
        with mock.patch("maacourse.flow_media.visible_blocks", return_value=blocks):
            runner = PipelineRunner(nav, doc, watch_video=watch)
            self.assertFalse(runner.run_single_node("watch")[0])
            self.assertEqual(runner.run()["skills"], ["play_video"])
        selected, chapter = nav.open_video_target.call_args.args
        self.assertEqual(selected.button, second.button)
        self.assertEqual((selected.chapter, chapter), ("3.2", "3.2"))
        self.assertTrue(selected.require_chapter_confirmation)
        watch.assert_called_once()

    def test_tabbed_pipeline_rechecks_chapter_when_only_the_heading_changes(self):
        nav = CourseNavigation(mock.Mock())
        nav.content_layout = TABS
        nav.chapter_tabs_ready = lambda _frame: True
        nav.foreground_activity = lambda: f"{nav.app_package}/.ChapterDetailActivity"
        old = np.zeros((240, 180, 3), dtype=np.uint8)
        new = old.copy()
        new[36, 20] = 255
        unconfirmed = old.copy()
        unconfirmed[36, 20] = 128
        with mock.patch("maacourse.flow_document.flow_chapter", side_effect=["3.1", "3.2", None]) as read:
            self.assertEqual(nav.prepare_pipeline_chapter(old), "3.1")
            self.assertEqual(nav.prepare_pipeline_chapter(old.copy()), "3.1")
            self.assertEqual(nav.prepare_pipeline_chapter(new), "3.2")
            with self.assertRaisesRegex(ReviewRequired, "未能核实当前章节编号"):
                nav.prepare_pipeline_chapter(unconfirmed)
        self.assertEqual(read.call_count, 3)

    def test_pipeline_video_refuses_to_open_or_count_completion_in_another_chapter(self):
        nav = CourseNavigation(mock.Mock())
        frame = np.zeros((240, 180, 3), dtype=np.uint8)
        button = Match((20, 80, 30, 40), 1.0)
        target = VideoTarget(button, button, frame, chapter="3.2", require_chapter_confirmation=True)
        nav.active_chapter = "3.2"
        nav.capture = lambda: frame
        nav._confirmed_pipeline_chapter = lambda _frame: "3.3"
        nav.video_page = lambda _frame: True
        nav.tap = mock.Mock()
        with self.assertRaisesRegex(VideoIdentityUnknown, "原章节 3.2"):
            nav.play_target(target)
        self.assertIsNone(nav.tracked_video(frame, target, pending=False))
        nav.tap.assert_not_called()

    def test_attachment_stages_record_completion_only_after_viewer_verification(self):
        xml = ('<hierarchy><node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,0][60,120]">'
               '<node text="讲义.pdf" bounds="[10,80][36,102]"/></node></hierarchy>')
        frame = np.zeros((120, 60, 3), dtype=np.uint8)
        snapshot = parse_ui_tree(xml, size=(60, 120))
        nav = SimpleNamespace(capture=lambda: frame, refresh_ui_tree=lambda **_: snapshot, foreground_activity=mock.Mock())
        doc = make_blank_pipeline("附件步骤")
        doc["nodes"].extend(make_node(kind, node_id=kind) for kind in (
            "locate_attachment", "open_attachment", "verify_attachment",
        ))
        runner = PipelineRunner(nav, doc)
        with mock.patch("maacourse.flow_document.open_flow_attachment") as open_card, mock.patch(
            "maacourse.flow_document.verify_flow_attachment", return_value=(frame, True)
        ) as verify:
            self.assertTrue(runner.run_single_node("locate_attachment")[0])
            self.assertTrue(runner.run_single_node("open_attachment")[0])
            self.assertEqual(runner.ctx.completed_skills, [])
            self.assertTrue(runner.run_single_node("verify_attachment")[0])
        self.assertEqual(open_card.call_args.args[2].label, "讲义.pdf")
        self.assertEqual(verify.call_args.args[1], "讲义.pdf")
        self.assertEqual(runner.ctx.completed_skills, ["view_pdf:讲义.pdf"])

    def test_subflow_can_request_workbench_confirmation_and_emit_node_states(self):
        child = make_blank_pipeline("确认流程")
        child["nodes"].append(make_node("workbench_confirm", node_id="review",
                                        params={"message": "确认后继续"}))
        child["edges"] = [make_edge("start", "review"), make_edge("review", "end")]
        doc = make_blank_pipeline("主流程")
        doc["nodes"].append(make_node("call_pipeline", node_id="call", params={"pipeline_id": child["id"]}))
        doc["edges"] = [make_edge("start", "call"), make_edge("call", "end")]
        confirm = mock.Mock(return_value=True)
        trace = mock.Mock()
        runner = PipelineRunner(SimpleNamespace(report=mock.Mock()), doc, pipeline_loader=lambda _: child,
                                confirm_workbench=confirm, on_node_state=trace)
        self.assertEqual(runner.run()["status"], "completed")
        confirm.assert_called_once_with("确认后继续")
        trace.assert_any_call("确认流程/review", "success", "工作台已确认继续流程", None)

    def test_chapter_pipeline_precedes_tab_dispatch_and_still_checks_platform(self):
        from maacourse.session import LearningSession

        nav = mock.Mock(
            course={"name": "课程", "pipeline": "chaoxing_tabs_flow"}, course_path="course.json",
            player_activity=".Player", content_layout=TABS,
        )
        nav.device.address = "127.0.0.1:16384"
        nav.foreground_activity.return_value = "com.chaoxing.mobile/.Main"
        nav.open_chapter.return_value = ("3.2", "章节")
        nav.find_chapter.return_value = SimpleNamespace(pending=True)
        session = LearningSession(nav, history=mock.Mock())
        session._run_pipeline = mock.Mock(return_value={"status": "completed", "steps": 2, "skills": []})
        session.watch_tabbed_chapter = mock.Mock()
        with self.assertRaisesRegex(ReviewRequired, "章节目录尚未核实"):
            session.watch_course("3.2", None)
        session._run_pipeline.assert_called_once_with("chaoxing_tabs_flow")
        session.watch_tabbed_chapter.assert_not_called()

    def test_pipeline_runner_executes_branching_fuzzy_locate_and_loop(self):
        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,200][720,1280]" '
            'text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[80,400][600,460]" '
            'text="毛泽东思想概论.pdf" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[80,550][600,610]" '
            'text="投票问卷：课堂调研" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '</node></hierarchy>'
        )
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        clicks = []
        reports = []
        nav = SimpleNamespace(
            app_package="com.chaoxing.mobile",
            ui_tree=provider,
            capture=lambda: frame,
            click=lambda pt: clicks.append(pt),
            pause=lambda _s: None,
            report=lambda m: reports.append(m),
            check_cancelled=lambda: None,
        )

        n_start = make_node("start", node_id="start")
        n_find_pdf = make_node("find_ui_node", node_id="find_pdf", params={"mode": "wildcard", "value": "*.pdf", "web": True, "click_after": True})
        n_skip = make_node("skip_manual", node_id="skip_poll", params={"keywords": "投票问卷|调查问卷"})
        n_miss = make_node("find_ui_node", node_id="find_missing", params={"mode": "contains", "value": "不存在的按钮", "web": True})
        n_end = make_node("end", node_id="end", params={"message": "测试流结束"})

        doc = {
            "version": 1,
            "id": "pipeline_" + "a" * 32,
            "name": "测试分支流",
            "builtin": False,
            "description": "",
            "nodes": [n_start, n_find_pdf, n_skip, n_miss, n_end],
            "edges": [
                make_edge("start", "find_pdf", "next", edge_id="e1"),
                make_edge("find_pdf", "skip_poll", "next", edge_id="e2"),
                make_edge("skip_poll", "find_missing", "next", edge_id="e3"),
                # Miss routes cleanly through on_error -> end!
                make_edge("find_missing", "end", "on_error", edge_id="e4"),
            ],
        }
        trace = []
        runner = PipelineRunner(nav, doc, on_node_state=lambda nid, st, dt, _b: trace.append((nid, st)))
        summary = runner.run()
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["executed"], ["start", "find_pdf", "skip_poll", "find_missing", "end"])
        self.assertEqual(len(clicks), 1)
        self.assertIn(("find_pdf", "success"), trace)
        self.assertIn(("find_missing", "error"), trace)
        self.assertTrue(any("skip_manual" in s for s in summary["skills"]))

    def test_relative_below_and_exclude_text_skips_completed_video_and_clicks_pending_video(self):
        # Mirrors real 3.2 screen: top video is "任务点已完成" (play y=520), bottom video is "任务点" (play y=1140).
        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,200][720,1280]" '
            'text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[40,320][260,360]" '
            'text="任务点已完成" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[320,490][400,550]" '
            'text="播放" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[40,860][200,900]" '
            'text="任务点" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[320,1110][400,1170]" '
            'text="播放" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '</node></hierarchy>'
        )
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        clicks = []
        nav = SimpleNamespace(
            app_package="com.chaoxing.mobile",
            ui_tree=provider,
            capture=lambda: frame,
            click=lambda pt: clicks.append(pt),
            pause=lambda _s: None,
            report=lambda _m: None,
            check_cancelled=lambda: None,
        )
        doc = {
            "version": 1,
            "id": "pipeline_" + "b" * 32,
            "name": "仅点未完成视频",
            "builtin": False,
            "description": "",
            "nodes": [
                make_node("start", node_id="start"),
                make_node("find_ui_node", node_id="find_pending", params={
                    "mode": "contains", "value": "任务点", "exclude_text": "已完成", "web": True,
                }),
                make_node("find_ui_node", node_id="click_play", params={
                    "mode": "contains", "value": "播放", "relative_to_last": "below", "web": True, "click_after": True,
                }),
                make_node("end", node_id="end"),
            ],
            "edges": [
                make_edge("start", "find_pending", "next", edge_id="e1"),
                make_edge("find_pending", "click_play", "next", edge_id="e2"),
                make_edge("click_play", "end", "next", edge_id="e3"),
            ],
        }
        summary = PipelineRunner(nav, doc).run()
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(clicks, [(360, 1140)])

    def test_pipeline_store_crud_and_builtin_protection(self):
        with TemporaryDirectory() as tmp:
            store = PipelineStore(Path(tmp))
            self.assertEqual(len(store.list_pipelines()), len(BUILTIN_PIPELINES))
            with self.assertRaises(ValueError):
                store.delete("chaoxing_standard_flow")

            created = store.create("我的拖拽流", template_id="chaoxing_media_fast")
            self.assertIn((created["id"], "我的拖拽流"), store.choices())

            pkg = Path(tmp) / "export.json"
            store.export_package(created["id"], pkg)
            imported = store.import_package(pkg)
            self.assertNotEqual(imported["id"], created["id"])

            store.delete(imported["id"])
            with self.assertRaises(ValueError):
                store.load(imported["id"])

    def test_groups_schema_validation_and_persistence(self):
        doc = make_blank_pipeline("分组测试")
        n_wait = make_node("wait", node_id="w1", params={"seconds": 1.0})
        doc["nodes"].append(n_wait)
        doc["groups"] = [make_group("等待分组", ["w1", "end"], color="#0D9488")]
        validated = validate_pipeline(doc)
        self.assertEqual(len(validated["groups"]), 1)
        self.assertEqual(validated["groups"][0]["title"], "等待分组")

        # Invalid node reference inside a group must be rejected
        bad = make_blank_pipeline("坏分组")
        bad["groups"] = [make_group("无效成员", ["nonexistent_node"])]
        with self.assertRaises(ValueError):
            validate_pipeline(bad)

        with TemporaryDirectory() as tmp:
            store = PipelineStore(Path(tmp))
            saved = store.save(doc)
            reloaded = store.load(saved["id"])
            self.assertEqual(len(reloaded["groups"]), 1)
            self.assertEqual(reloaded["groups"][0]["node_ids"], ["w1", "end"])

    def test_external_call_pipeline_with_sub_entry_context_cycle_guard_and_bundle_io(self):
        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,200][720,1280]" '
            'text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[40,860][200,900]" '
            'text="任务点" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[320,1110][400,1170]" '
            'text="播放" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '</node></hierarchy>'
        )
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        clicks = []
        nav = SimpleNamespace(
            app_package="com.chaoxing.mobile",
            ui_tree=provider,
            capture=lambda: frame,
            click=lambda pt: clicks.append(pt),
            pause=lambda _s: None,
            report=lambda _m: None,
            check_cancelled=lambda: None,
        )

        with TemporaryDirectory() as tmp1, TemporaryDirectory() as tmp2:
            store1 = PipelineStore(Path(tmp1))
            # File B: sub-pipeline with a dedicated sub_entry that clicks "播放" below caller's last_box
            sub_doc = make_blank_pipeline("播放子流程")
            sub_doc["nodes"] = [
                make_node("start", node_id="start"),
                make_node("sub_entry", node_id="entry_play", params={"entry_name": "点播放入口"}),
                make_node("find_ui_node", node_id="find_play", params={
                    "mode": "contains", "value": "播放", "relative_to_last": "below", "web": True, "click_after": True,
                }),
                make_node("end", node_id="end", params={"message": "子流程播完"}),
            ]
            sub_doc["edges"] = [
                make_edge("start", "entry_play", "next", edge_id="se1"),
                make_edge("entry_play", "find_play", "next", edge_id="se2"),
                make_edge("find_play", "end", "next", edge_id="se3"),
            ]
            sub_saved = store1.save(sub_doc)

            # File A: main pipeline finds "任务点", then calls File B's "entry_play" passing context!
            main_doc = make_blank_pipeline("主流程")
            main_doc["nodes"] = [
                make_node("start", node_id="start"),
                make_node("find_ui_node", node_id="find_task", params={"mode": "contains", "value": "任务点", "web": True}),
                make_node("call_pipeline", node_id="call_sub", params={
                    "pipeline_id": sub_saved["id"],
                    "pipeline_name": sub_saved["name"],
                    "target_node": "entry_play",
                    "pass_context": True,
                }),
                make_node("end", node_id="end", params={"message": "主流程完成"}),
            ]
            main_doc["edges"] = [
                make_edge("start", "find_task", "next", edge_id="me1"),
                make_edge("find_task", "call_sub", "next", edge_id="me2"),
                make_edge("call_sub", "end", "next", edge_id="me3"),
            ]
            main_doc["groups"] = [make_group("外部视频调用段", ["find_task", "call_sub"])]
            main_saved = store1.save(main_doc)

            # Verify caller lookup & entry listing
            callers = store1.find_callers(sub_saved["id"])
            self.assertEqual(len(callers), 1)
            self.assertEqual(callers[0][0]["id"], main_saved["id"])
            entries = store1.entry_nodes_for(sub_saved["id"])
            self.assertTrue(any(eid == "entry_play" and "点播放入口" in lbl for eid, lbl in entries))

            # Run File A -> File B directly
            loader1 = lambda pid: store1.load(pid, check_images=False)
            summary = PipelineRunner(nav, main_saved, pipeline_loader=loader1).run()
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(clicks, [(360, 1140)])

            # Export multi-file bundle from store1 and import into a clean store2 -> cross-file IDs auto-remap!
            bundle_path = Path(tmp1) / "full_bundle.json"
            count = store1.export_bundle(main_saved["id"], bundle_path)
            self.assertEqual(count, 2)

            store2 = PipelineStore(Path(tmp2))
            imported_main, all_imported = store2.import_bundle(bundle_path)
            self.assertEqual(len(all_imported), 2)
            self.assertNotEqual(imported_main["id"], main_saved["id"])
            # Remapped call_pipeline target must point to the newly imported File B in store2!
            call_node = next(n for n in imported_main["nodes"] if n["id"] == "call_sub")
            self.assertNotEqual(call_node["params"]["pipeline_id"], sub_saved["id"])
            clicks.clear()
            loader2 = lambda pid: store2.load(pid, check_images=False)
            summary2 = PipelineRunner(nav, imported_main, pipeline_loader=loader2).run()
            self.assertEqual(summary2["status"], "completed")
            self.assertEqual(clicks, [(360, 1140)])

            # Cycle guard: File B calling File A must be cleanly intercepted without infinite recursion
            sub_cyclic = store1.load(sub_saved["id"])
            sub_cyclic["nodes"][2] = make_node("call_pipeline", node_id="find_play", params={
                "pipeline_id": main_saved["id"], "target_node": "start",
            })
            store1.save(sub_cyclic)
            cyc = PipelineRunner(nav, main_saved, pipeline_loader=loader1).run()
            self.assertEqual(cyc["status"], "stopped_on_error")
            self.assertIn("循环调用", cyc["detail"])

    def test_recorded_step_conversion_for_ui_node_template_point_and_swipe(self):
        from PIL import Image
        from src.gui.dialogs.pipeline_recorder import RecordedStep, crop_tap_template, hit_test_snapshot

        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.webkit.WebView" bounds="[0,0][720,1280]" '
            'text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="true">'
            '<node package="com.chaoxing.mobile" class="android.view.View" bounds="[100,300][400,380]" '
            'text="进入学习" content-desc="" resource-id="com.chaoxing.mobile:id/btn_enter" clickable="true" enabled="true" scrollable="false"/>'
            '</node></hierarchy>'
        )
        snap = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0).snapshot("test", force=True)
        node, box = hit_test_snapshot(snap, (720, 1280), 220, 340)
        self.assertIsNotNone(node)
        self.assertEqual(node.label, "进入学习")
        self.assertEqual(box, (100, 300, 300, 80))

        img = Image.new("RGB", (720, 1280), (60, 90, 130))
        tpl = crop_tap_template(img, 220, 340)
        self.assertIsNotNone(tpl)

        step = RecordedStep(
            kind="tap", x=220 / 720, y=340 / 1280, px=220, py=340,
            ui_label="进入学习", ui_id="btn_enter", ui_web=True, template_b64=tpl, strategy="ui_node",
        )
        n1 = step.to_pipeline_node()
        self.assertEqual(n1["type"], "find_ui_node")
        self.assertTrue(n1["params"]["click_after"])
        self.assertEqual(n1["params"]["value"], "进入学习")

        step.strategy = "template"
        n2 = step.to_pipeline_node()
        self.assertEqual(n2["type"], "find_template")
        self.assertTrue(n2["params"]["click_after"])

        step.strategy = "point"
        n3 = step.to_pipeline_node()
        self.assertEqual(n3["type"], "click")
        self.assertEqual(n3["params"]["target"], "fixed_point")

        swipe = RecordedStep(kind="swipe", direction="down", distance=0.42, lane=0.5)
        n4 = swipe.to_pipeline_node()
        self.assertEqual(n4["type"], "scroll")
        self.assertEqual(n4["params"]["direction"], "down")

    def test_custom_entry_pipeline_with_course_name_placeholder_and_full_course_mode(self):
        from maacourse.course import load_course, save_course
        from maacourse.session import LearningSession

        xml = (
            '<hierarchy rotation="0">'
            '<node package="com.chaoxing.mobile" class="android.widget.FrameLayout" bounds="[0,0][720,1280]" text="" content-desc="" resource-id="" clickable="false" enabled="true" scrollable="false">'
            '<node package="com.chaoxing.mobile" class="android.widget.TextView" bounds="[60,200][300,260]" text="我学的课" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.widget.TextView" bounds="[60,360][520,420]" text="形式与政策1" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '<node package="com.chaoxing.mobile" class="android.widget.TextView" bounds="[60,520][260,580]" text="章节" content-desc="" resource-id="" clickable="true" enabled="true" scrollable="false"/>'
            '</node></hierarchy>'
        )
        provider = UITreeProvider(lambda: (xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
        frame = np.full((1280, 720, 3), 255, dtype=np.uint8)
        clicks = []
        open_chapter_called = []

        with TemporaryDirectory() as tmp:
            rt = Path(tmp)
            course_path = rt / "c1.json"
            saved_course = save_course(course_path, {
                "name": "形式与政策1",
                "template_root": ".",
                "entry": {},
                "title": {},
                "chapters": [],
                "entry_pipeline": "chaoxing_enter_course",
                "entry_pipeline_full_course": True,
            }, runtime=rt)
            reloaded = load_course(course_path, runtime=rt)
            self.assertEqual(reloaded["entry_pipeline"], "chaoxing_enter_course")
            self.assertTrue(reloaded["entry_pipeline_full_course"])

            nav = SimpleNamespace(
                app_package="com.chaoxing.mobile",
                player_activity=".CoursePlayerWithNoteActivity",
                device=SimpleNamespace(address="127.0.0.1:16384"),
                course=saved_course,
                course_path=course_path,
                layout_runtime=SimpleNamespace(runtime=rt),
                ui_tree=provider,
                ready=lambda: None,
                foreground_activity=lambda: "com.chaoxing.mobile/.MainActivity",
                capture=lambda: frame,
                click=lambda pt: clicks.append(pt),
                pause=lambda _s: None,
                report=lambda _m: None,
                check_cancelled=lambda: None,
                open_chapter=lambda *a, **kw: open_chapter_called.append(True),
                active_chapter=None,
            )
            history = mock.MagicMock()
            session = LearningSession(nav, history=history)
            with self.assertRaisesRegex(ReviewRequired, "核对课程任务点"):
                session.watch_course(None, None)
            # Clicked 我学的课 (180,230), {{course_name}} -> 形式与政策1 (290,390), and 章节 (160,550)!
            self.assertEqual(clicks, [(180, 230), (290, 390), (160, 550)])
            # Full-course mode did not fall back to default open_chapter!
            self.assertEqual(open_chapter_called, [])

            verified = make_blank_pipeline("核对整门课")
            verified["nodes"].append(make_node("find_ui_node", node_id="proof", params={
                "mode": "text", "value": "课程任务点已全部完成", "web": False,
            }))
            verified["nodes"][1]["params"]["course_complete"] = True
            verified["edges"] = [make_edge("start", "proof"), make_edge("proof", "end")]
            saved_course["entry_pipeline"] = PipelineStore(rt).save(verified)["id"]
            with self.assertRaises(ReviewRequired):
                session.watch_course(None, None)
            done_xml = xml.replace('text="章节"', 'text="课程任务点已全部完成"')
            nav.ui_tree = UITreeProvider(lambda: (done_xml, (720, 1280)), pause=lambda _s: None, clock=lambda: 0.0)
            self.assertEqual(session.watch_course(None, None), "completed")
            self.assertEqual(open_chapter_called, [])

class PipelineEditorDebugTests(unittest.TestCase):
    def test_debug_button_uses_course_binding_and_replaces_snapshot(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QDialog
        from src.core.course_manager import CourseManager
        from src.core.events import ActivityLog
        from src.gui.dialogs.pipeline_editor import PipelineEditor
        from src.gui.worker import Jobs

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as directory:
            window = QDialog()
            runtime = Path(directory)
            window.pipelines = PipelineStore(runtime)
            window.courses = CourseManager(runtime)
            window.log = ActivityLog()
            window.task_active = lambda: False
            window.jobs = Jobs(window)
            device = mock.MagicMock()
            window.devices = SimpleNamespace(current=True, require=lambda: device)
            doc = window.pipelines.create("调试测试")
            course_id = window.courses.save(CourseManager.document() | {"name": "对应课程", "pipeline": doc["id"]})
            course = next(entry for entry in window.courses.courses() if entry.id == course_id)
            editor = PipelineEditor(window, initial_id=doc["id"])
            editor.current_snapshot = object()
            snapshot = object()
            nav = SimpleNamespace(clock=monotonic, report=mock.Mock(),
                                  capture=lambda: np.zeros((30, 20, 3), dtype=np.uint8),
                                  refresh_ui_tree=mock.Mock(return_value=snapshot))
            try:
                with mock.patch("maacourse.navigation.CourseNavigation", return_value=nav) as make_navigation:
                    editor.run_all_button.click()
                    window.jobs.pending["device"][0].result(timeout=5)
                    window.jobs.poll()
                self.assertEqual(make_navigation.call_args.kwargs["course_path"], course.path)
                self.assertEqual(editor.status_pill.text(), "调试完成")
                self.assertIs(editor.current_snapshot, snapshot)
                self.assertEqual(editor.current_image.size, (20, 30))
            finally:
                editor.close()
                window.jobs.close()
                app.processEvents()

    def test_stop_debug_keeps_editor_open_and_unsaved_changes(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QDialog
        from src.core.course_manager import CourseManager
        from src.core.events import ActivityLog
        from src.gui.dialogs.pipeline_editor import PipelineEditor
        from src.gui.worker import Jobs

        app = QApplication.instance() or QApplication([])
        entered_wait = Event()
        with TemporaryDirectory() as directory:
            window = QDialog()
            runtime = Path(directory)
            window.pipelines = PipelineStore(runtime)
            window.courses = CourseManager(runtime)
            window.log = ActivityLog()
            window.task_active = lambda: False
            window.jobs = Jobs(window)
            window.devices = SimpleNamespace(current=True, require=mock.MagicMock())
            doc = make_blank_pipeline("停止调试")
            doc["nodes"].append(make_node("wait", node_id="wait", params={"seconds": 10}))
            doc["edges"] = [make_edge("start", "wait"), make_edge("wait", "end")]
            window.pipelines.save(doc)
            editor = PipelineEditor(window, initial_id=doc["id"])
            editor._mark_dirty()

            def make_navigation(_device, *, cancel, **_options):
                def pause(seconds):
                    entered_wait.set()
                    if cancel.wait(seconds):
                        raise Cancelled()
                return SimpleNamespace(clock=monotonic, pause=pause, report=mock.Mock())

            try:
                with mock.patch("maacourse.navigation.CourseNavigation", side_effect=make_navigation):
                    editor.run_all_button.click()
                    self.assertTrue(entered_wait.wait(5))
                    app.processEvents()
                    self.assertIn("等待延时", editor.notice.text())
                    editor.stop_debug_button.click()
                    with self.assertRaises(Cancelled):
                        window.jobs.pending["device"][0].result(timeout=5)
                    window.jobs.poll()
                self.assertEqual(editor.status_pill.text(), "调试已停止")
                self.assertTrue(editor._dirty)
                self.assertEqual(editor.current_doc["id"], doc["id"])
                self.assertFalse(editor.cancel.is_set())
            finally:
                editor.close()
                window.jobs.close()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
