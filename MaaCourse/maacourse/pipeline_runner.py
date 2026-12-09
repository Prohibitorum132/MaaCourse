"""Declarative graph execution engine for MaaPipelineEditor-style workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from time import monotonic
from typing import TYPE_CHECKING, Callable

import numpy as np

from .control import OperationTimedOut, operation_deadline, remaining_operation_time
from .device import RecognitionError, TextInputError
from .navigation import HardStop, NoPendingVideo, PageTimeout, VideoLoadFailed, VideoTarget
from .pipeline_schema import DEFAULT_TIMEOUT, validate_pipeline
from .pipeline_skills import PipelineSkills, QuizSelection
from .progress import ReviewRequired
from .rule_engine import RuleEngine, RuleHit
from .ui_tree import UITreeProvider

if TYPE_CHECKING:
    from .page_preview import Element


@dataclass
class PipelineContext:
    last_frame: np.ndarray | None = None
    last_snapshot: object = None
    last_hit: RuleHit | None = None
    last_box: tuple[int, int, int, int] | None = None
    match_frame: np.ndarray | None = None
    viewport_revision: int = 0
    at_scroll_bottom: bool = False
    video_target: VideoTarget | None = None
    attachment_target: tuple[Element, np.ndarray] | None = None
    opened_video: bool = False
    opened_attachment: str | None = None
    quiz_selection: QuizSelection | None = None
    loop_counts: dict[str, int] = field(default_factory=dict)
    step_count: int = 0
    executed_nodes: list[str] = field(default_factory=list)
    completed_skills: list[str] = field(default_factory=list)

    def clear_match(self):
        self.last_hit = None
        self.last_box = None
        self.match_frame = None

    def invalidate_viewport(self):
        self.viewport_revision += 1
        self.last_frame = None
        self.last_snapshot = None
        self.at_scroll_bottom = False
        self.video_target = None
        self.attachment_target = None
        self.clear_match()

    def copy_viewport(self, other):
        self.viewport_revision = other.viewport_revision
        self.last_frame = other.last_frame
        self.last_snapshot = other.last_snapshot
        self.at_scroll_bottom = other.at_scroll_bottom
        self.last_hit = other.last_hit
        self.last_box = other.last_box
        self.match_frame = other.match_frame
        self.video_target = other.video_target
        self.attachment_target = other.attachment_target
        self.opened_video = other.opened_video
        self.opened_attachment = other.opened_attachment
        self.quiz_selection = other.quiz_selection


def _relative_region(last_box: tuple[int, int, int, int] | None, frame, rel: str) -> list[float] | None:
    """Compute a normalized [x, y, w, h] search region relative to the previous node's hit box."""
    if not rel or rel == "none" or last_box is None or not isinstance(frame, np.ndarray):
        return None
    fh, fw = frame.shape[:2]
    bx, by, bw, bh = last_box
    if rel == "below":
        top = min(0.98, max(0.0, (by + bh) / fh))
        height = min(1.0 - top, 0.45)
        return [0.0, top, 1.0, max(0.02, height)]
    if rel == "above":
        bottom = max(0.02, min(1.0, by / fh))
        top = max(0.0, bottom - 0.35)
        return [0.0, top, 1.0, max(0.02, bottom - top)]
    if rel == "right":
        left = min(0.96, max(0.0, (bx + bw) / fw))
        top = max(0.0, (by - round(fh * 0.02)) / fh)
        bottom = min(1.0, (by + bh + round(fh * 0.02)) / fh)
        return [left, top, max(0.04, 1.0 - left), max(0.02, bottom - top)]
    if rel == "around":
        top = max(0.0, (by - round(fh * 0.15)) / fh)
        bottom = min(1.0, (by + bh + round(fh * 0.25)) / fh)
        return [0.0, top, 1.0, max(0.02, bottom - top)]
    return None


def _node_to_matcher(ntype: str, params: dict) -> dict:
    """Convert a locate node's params dict into a standard RuleEngine matcher spec."""
    region = params.get("region")
    if ntype == "find_ui_node":
        spec: dict = {"matcher": "ui_node"}
        if region is not None:
            spec["region"] = list(region)
        if params.get("web"):
            spec["web"] = True
        mode = params.get("mode", "contains")
        val = str(params.get("value") or "").strip()
        if not val:
            return {}
        if mode == "wildcard":
            spec["wildcard"] = val
        elif mode == "id_prefix":
            spec["resource_id_prefix"] = val.lstrip("#")
        elif mode == "id":
            value = val.removeprefix("#")
            if value.startswith(":id/"):
                spec["resource_id_suffix"] = value
            elif ":id/" in value:
                spec["resource_id"] = value
            else:
                spec["resource_id_name"] = value
        elif mode == "regex":
            spec["text_regex"] = val
        elif mode == "text":
            spec["text"] = val
        else:
            spec["text_contains"] = val
        return spec

    if ntype == "find_ocr":
        val = str(params.get("value") or "").strip()
        if not val:
            return {}
        spec = {
            "matcher": "ocr_text",
            "region": list(region) if region is not None else [0.0, 0.0, 1.0, 1.0],
            "threshold": float(params.get("threshold", 0.80)),
        }
        mode = params.get("mode", "contains")
        if mode == "wildcard":
            spec["wildcard"] = val
        elif mode == "regex":
            spec["regex"] = val
        elif mode == "exact":
            spec["value"] = val
            spec["exact"] = True
        else:
            spec["value"] = val
        return spec

    if ntype == "find_template":
        spec = {
            "matcher": "template",
            "region": list(region) if region is not None else [0.0, 0.0, 1.0, 1.0],
            "threshold": float(params.get("threshold", 0.86)),
        }
        if params.get("value"):
            spec["value"] = params["value"]
        elif params.get("sample"):
            spec["sample"] = params["sample"]
        else:
            return {}
        return spec

    if ntype == "find_color":
        return {
            "matcher": "color_badge",
            "color": params.get("color", "orange"),
            "region": list(region) if region is not None else [0.0, 0.16, 0.30, 0.82],
            "min_pixels": int(params.get("min_pixels", 40)),
        }
    return {}


class PipelineRunner:
    """Executes a validated declarative Pipeline JSON graph against a CourseNavigation."""

    def __init__(
        self,
        nav,
        pipeline: dict,
        *,
        on_node_state: Callable[[str, str, str, tuple | None], None] | None = None,
        watch_video: Callable[[], object] | None = None,
        review_quiz: Callable[..., None] | None = None,
        pipeline_quiz: Callable[[str, QuizSelection], str] | None = None,
        confirm_workbench: Callable[[str], bool] | None = None,
        course_name: str | None = None,
        max_steps: int = 400,
        pipeline_loader: Callable[[str], dict] | None = None,
        max_call_depth: int = 8,
        _call_stack: tuple[str, ...] = (),
    ):
        self.nav = nav
        self.pipeline = validate_pipeline(pipeline, check_images=False)
        self.on_node_state = on_node_state
        self.watch_video = watch_video
        self.review_quiz = review_quiz
        self.pipeline_quiz = pipeline_quiz
        self.confirm_workbench = confirm_workbench
        course = getattr(nav, "course", None)
        self.course_name = str(course.get("name") or "") if course_name is None and isinstance(course, dict) else course_name
        self.clock = getattr(nav, "clock", monotonic)
        self.max_steps = max_steps
        self.pipeline_loader = pipeline_loader
        self.max_call_depth = max(1, int(max_call_depth))
        self._call_stack = _call_stack or (self.pipeline["id"],)
        self.package = self.pipeline.get("package") or getattr(nav, "app_package", "com.chaoxing.mobile")
        self.nodes = {n["id"]: n for n in self.pipeline["nodes"]}
        self.edges_from = {
            (edge["source"], edge.get("source_port", "next")): edge["target"] for edge in self.pipeline["edges"]
        }
        self.ctx = PipelineContext()
        self.skills = PipelineSkills(self)

    def _emit(self, node_id: str, status: str, detail: str = "", box: tuple | None = None) -> None:
        if self.on_node_state is not None:
            self.on_node_state(node_id, status, detail, box)

    def _capture(self, *, need_tree: bool = False):
        frame = self.nav.capture()
        self.ctx.last_frame = frame
        snap = None
        if need_tree:
            if hasattr(self.nav, "refresh_ui_tree"):
                snap = self.nav.refresh_ui_tree(force=True, container="pipeline")
            elif isinstance(getattr(self.nav, "ui_tree", None), UITreeProvider):
                snap = self.nav.ui_tree.snapshot("pipeline", force=True)
            self.ctx.last_snapshot = snap
        return frame, snap

    def _checkpoint(self):
        if hasattr(self.nav, "check_cancelled"):
            self.nav.check_cancelled()
        remaining_operation_time()

    def _pause(self, seconds):
        self._checkpoint()
        self.nav.pause(remaining_operation_time(seconds))
        self._checkpoint()

    def _match_is_current(self, source_frame, box, *, latest=None):
        if source_frame is None or not hasattr(self.nav, "same_list"):
            return True
        height, width = source_frame.shape[:2]
        x, y, w, h = box
        area = (x / width, y / height, w / width, h / height)
        if latest is None:
            latest = self.nav.capture()
        if self.nav.same_list(source_frame, latest, area):
            return True
        self.ctx.invalidate_viewport()
        return False

    def _ocr_lines(self, frame):
        from .page_preview import PageRecognizer

        if hasattr(self.nav, "device") and hasattr(self.nav.device, "recognize"):
            return PageRecognizer(self.nav.device).ocr(frame)
        return ()

    def _resolve_vars(self, value: str) -> str:
        """Substitute runtime template placeholders such as {{course_name}}."""
        if not value or "{{" not in value:
            return value
        if "{{course_name}}" in value and not self.course_name:
            raise ValueError("该节点引用 {{course_name}}，请从对应课程的编辑页打开流程调试")
        return value.replace("{{course_name}}", self.course_name or "")

    def execute_node(self, node: dict, *, frame=None, snapshot=None) -> tuple[bool, str, tuple | None]:
        """Execute a single node and return (succeeded, detail_message, hit_box)."""
        ntype = node["type"]
        raw_params = node.get("params") or {}
        params = {
            k: (self._resolve_vars(v) if isinstance(v, str) and k in {
                "value", "text", "message", "exclude_text", "label", "reason",
            } else v)
            for k, v in raw_params.items()
        }

        if ntype == "start":
            return True, "流程启动", None

        if ntype == "end":
            if params.get("course_complete") and self.ctx.last_hit is None:
                return False, "结束前未识别到课程完成凭据", None
            msg = str(params.get("message") or "流程完成")
            self.nav.report(msg)
            return True, msg, None

        if ntype == "wait":
            secs = float(params.get("seconds", 1.0))
            self.ctx.invalidate_viewport()
            self._pause(secs)
            return True, f"已等待 {secs:.1f}s", None

        if ntype == "back":
            count = max(1, int(params.get("count", 1)))
            wait_after = float(params.get("wait_after", 0.8))
            if not hasattr(self.nav, "send_back"):
                return False, "当前环境无法执行返回操作", None
            for _ in range(count):
                self._checkpoint()
                self.ctx.invalidate_viewport()
                self.nav.send_back(settle=wait_after)
            return True, f"已返回 {count} 次", None

        if ntype == "scroll":
            direction = params.get("direction", "down")
            vertical = direction in ("down", "up")
            cur = frame if frame is not None else self._capture()[0]
            dist = float(params.get("distance", 0.45))
            lane = float(params.get("lane", 0.50))
            settle = float(params.get("settle", 0.55))
            if not hasattr(self.nav, "scroll"):
                return False, "当前环境无法执行滑动操作", None
            self.ctx.invalidate_viewport()
            if direction == "down":
                after = self.nav.scroll(cur, start=0.84, end=max(0.10, 0.84 - dist), lane=lane,
                                        settle=settle, refresh_tree=True)
            elif direction == "up":
                after = self.nav.scroll(cur, start=0.22, end=min(0.90, 0.22 + dist), lane=lane,
                                        settle=settle, refresh_tree=True)
            elif direction == "left":
                after = self.nav.scroll(cur, axis="horizontal", start=0.80, end=max(0.10, 0.80 - dist), lane=lane, settle=settle)
            else:
                after = self.nav.scroll(cur, axis="horizontal", start=0.20, end=min(0.90, 0.20 + dist), lane=lane, settle=settle)
            self.ctx.last_frame = after
            if not (hasattr(self.nav, "same_list") and isinstance(cur, np.ndarray) and isinstance(after, np.ndarray)):
                return False, "无法核实滑动后的页面位置", None
            if not self.nav.same_list(cur, after, (0.04, 0.16, 0.92, 0.78)):
                return True, "页面已滑动", None
            if vertical and not getattr(self.nav, "last_scroll_guarded", False) and hasattr(self.nav, "video_edges"):
                edge = self.nav.video_edges(after)[1 if direction == "down" else 0]
                if edge:
                    self.ctx.at_scroll_bottom = direction == "down"
                    return False, "已识别到页面滚动边界", None
            return False, "页面未移动，未核实滚动边界", None

        if ntype == "click":
            target_mode = params.get("target", "last_match")
            ox, oy = int(params.get("offset_x", 0)), int(params.get("offset_y", 0))
            if target_mode == "last_match":
                if self.ctx.last_box is None:
                    return False, "没有可点击的上一步命中目标", None
                x, y, w, h = self.ctx.last_box
                pt = (x + w // 2 + ox, y + h // 2 + oy)
                box = self.ctx.last_box
                if not self._match_is_current(self.ctx.match_frame, box):
                    return False, "命中区域已变化，请重新定位点击目标", None
            else:
                cur = frame if frame is not None else self._capture()[0]
                fh, fw = cur.shape[:2] if isinstance(cur, np.ndarray) else (1280, 720)
                pt = (round(float(params.get("x", 0.5)) * fw) + ox, round(float(params.get("y", 0.5)) * fh) + oy)
                box = (pt[0] - 12, pt[1] - 12, 24, 24)
            self.ctx.invalidate_viewport()
            self.nav.click(pt)
            wait_after = float(params.get("wait_after", 0.6))
            if wait_after > 0:
                self._pause(wait_after)
            return True, f"已点击 ({pt[0]}, {pt[1]})", box

        if ntype == "input_text":
            text_val = str(params.get("text") or "")
            if not text_val:
                return False, "输入文字不能为空", None
            box = self.ctx.last_box if params.get("target", "last_match") == "last_match" else None
            if params.get("target", "last_match") == "last_match" and box is None:
                return False, "没有可输入的上一步命中目标", None
            if not hasattr(getattr(self.nav, "device", None), "input_text"):
                return False, "当前环境无法输入文字", None
            if box is not None and not self._match_is_current(self.ctx.match_frame, box):
                return False, "命中区域已变化，请重新定位输入框", None
            self.ctx.invalidate_viewport()
            if box is not None:
                x, y, w, h = box
                self.nav.click((x + w // 2, y + h // 2))
                self._pause(0.35)
            self.nav.device_call(self.nav.device.input_text, self.package, text_val, wait=self._pause)
            return True, f"已输入「{text_val[:20]}」", box

        if ntype == "loop":
            nid = node["id"]
            if params.get("stop_on_bottom", True) and self.ctx.at_scroll_bottom:
                self.ctx.loop_counts.pop(nid, None)
                return False, "已识别到底部，退出循环", None
            count = self.ctx.loop_counts.get(nid, 0)
            limit = int(params.get("max_iterations", 20))
            if count >= limit:
                self.ctx.loop_counts[nid] = 0
                return False, f"达到循环上限（{limit} 次），退出循环", None
            self.ctx.loop_counts[nid] = count + 1
            return True, f"第 {count + 1}/{limit} 轮循环", None

        if ntype == "condition":
            check = params.get("check", "at_bottom")
            if check == "has_last_match":
                ok = self.ctx.last_box is not None
                return ok, "存在上一步命中目标" if ok else "无上一步命中目标", self.ctx.last_box
            if check == "in_app":
                act = self.nav.foreground_activity() if hasattr(self.nav, "foreground_activity") else ""
                ok = bool(act and act.startswith(f"{self.package}/"))
                return ok, f"前台应用：{act or '未知'}", None
            cur = frame if frame is not None else self._capture()[0]
            at_bottom = bool(self.nav.video_edges(cur)[1]) if hasattr(self.nav, "video_edges") else False
            return at_bottom, "已到页面底部" if at_bottom else "未到页面底部", None

        if ntype in {"find_ui_node", "find_ocr", "find_template", "find_color"}:
            anchor = self.ctx.last_box
            anchor_frame = self.ctx.match_frame
            self.ctx.clear_match()
            if ntype == "find_ui_node" and params.get("mode") in ("id", "id_prefix"):
                key = str(params.get("value") or "").strip()
                if not key.lstrip("#"):
                    return False, "请先填写控件 ID", None
                if any(char.isspace() for char in key):
                    return False, "控件 ID 不能包含空白；按画面上的文字查找时请选择「包含文字」或「精确文字」", None
            spec = _node_to_matcher(ntype, params)
            if not spec:
                return False, "请先填写识别条件", None
            cur_frame, cur_snap = (frame, snapshot) if frame is not None else self._capture(need_tree=(ntype == "find_ui_node"))
            if ntype == "find_ui_node" and cur_snap is None:
                return False, "当前画面没有可用的控件树，请重新获取模拟器画面", None
            rel = str(params.get("relative_to_last") or "none")
            if rel != "none":
                if anchor is None:
                    return False, "设置了相对上一步查找，但上一步没有命中目标", None
                if not self._match_is_current(anchor_frame, anchor, latest=cur_frame):
                    return False, "上一步命中区域已变化，请重新定位相对查找的锚点", None
                rel_roi = _relative_region(anchor, cur_frame, rel)
                if rel_roi is not None:
                    spec["region"] = rel_roi
            lines = self._ocr_lines(cur_frame) if ntype == "find_ocr" else ()
            recognizer = None
            if ntype == "find_template" and hasattr(self.nav, "device"):
                from .page_preview import PageRecognizer
                recognizer = PageRecognizer(self.nav.device)
            hits = RuleEngine.match_one(
                spec, cur_frame, slot=ntype, lines=lines, snapshot=cur_snap,
                recognizer=recognizer, package=self.package, cache_key=f"pipe-{node['id']}.png",
            )
            exclude = str(params.get("exclude_text") or "").strip()
            if exclude and hits:
                bad_words = [w.strip().casefold() for w in exclude.replace("｜", "|").split("|") if w.strip()]
                hits = [h for h in hits if not any(w in (h.label or "").casefold() for w in bad_words)]
            if not hits:
                return False, "未匹配到目标", None
            # Pick the top-most hit (closest below anchor when rel == 'below') for deterministic pairing.
            hits.sort(key=lambda h: (h.box[1], h.box[0]))
            hit = hits[0]
            if params.get("click_after"):
                if not self._match_is_current(cur_frame, hit.box):
                    return False, "命中区域已变化，请重新定位点击目标", None
                self.ctx.invalidate_viewport()
                x, y, w, h = hit.box
                self.nav.click((x + w // 2, y + h // 2))
                self._pause(0.5)
            else:
                self.ctx.last_frame = cur_frame
                self.ctx.last_snapshot = cur_snap
                self.ctx.last_hit = hit
                self.ctx.last_box = hit.box
                self.ctx.match_frame = cur_frame
            return True, f"命中 {len(hits)} 处：{hit.label or hit.evidence}", hit.box

        handler = self.skills.handlers.get(ntype)
        if handler is not None:
            return handler(params, frame=frame, snapshot=snapshot)
        if ntype == "sub_entry":
            ename = str(params.get("entry_name") or node.get("title") or "外部入口")
            return True, f"经过外部入口「{ename}」", self.ctx.last_box
        if ntype == "call_pipeline":
            return self._run_call_pipeline(params)

        return False, f"未知节点类型：{ntype}", None

    def _run_call_pipeline(self, params: dict) -> tuple[bool, str, tuple | None]:
        target_pid = str(params.get("pipeline_id") or "").strip()
        if not target_pid:
            return False, "未指定要调用的外部流程文件", None
        if self.pipeline_loader is None:
            return False, "当前运行环境未配置外部流程加载器", None
        if len(self._call_stack) >= self.max_call_depth:
            return False, f"外部流程嵌套层级超过上限（{self.max_call_depth} 层）", None
        if target_pid in self._call_stack:
            return False, f"检测到循环调用外部流程（{target_pid}），已自动拦截", None
        try:
            target_doc = self.pipeline_loader(target_pid)
        except (OSError, ValueError) as error:
            return False, f"加载外部流程失败：{error}", None

        target_node = str(params.get("target_node") or "start").strip() or "start"
        if target_node == "start":
            target_node = next((n["id"] for n in target_doc.get("nodes", []) if n["type"] == "start"), None)
            if target_node is None:
                return False, f"外部流程「{target_doc['name']}」缺少有效入口节点", None
        elif not any(node["id"] == target_node for node in target_doc.get("nodes", [])):
            return False, f"外部流程「{target_doc['name']}」中找不到入口「{target_node}」", None

        remaining = self.max_steps - self.ctx.step_count
        if remaining <= 0:
            return False, "已达到最大执行步数，无法调用外部流程", None
        child = PipelineRunner(
            self.nav,
            target_doc,
            watch_video=self.watch_video,
            review_quiz=self.review_quiz,
            pipeline_quiz=self.pipeline_quiz,
            confirm_workbench=self.confirm_workbench,
            on_node_state=lambda nid, status, detail, box: self._emit(
                f"{target_doc['name']}/{nid}", status, detail, box),
            course_name=self.course_name,
            max_steps=remaining,
            pipeline_loader=self.pipeline_loader,
            max_call_depth=self.max_call_depth,
            _call_stack=self._call_stack + (target_pid,),
        )
        pass_ctx = bool(params.get("pass_context", True))
        child.ctx.viewport_revision = self.ctx.viewport_revision
        if pass_ctx:
            child.ctx.copy_viewport(self.ctx)

        self.nav.report(f"调用外部流程「{target_doc['name']}」（入口：{target_node}）")
        try:
            summary = child.run(start_node_id=target_node)
        finally:
            self.ctx.step_count += child.ctx.step_count
            self.ctx.completed_skills.extend(child.ctx.completed_skills)
            self.ctx.executed_nodes.extend(f"{target_pid}:{nid}" for nid in child.ctx.executed_nodes)
            if pass_ctx:
                self.ctx.copy_viewport(child.ctx)
            elif child.ctx.viewport_revision != self.ctx.viewport_revision:
                self.ctx.invalidate_viewport()
                self.ctx.opened_video = False
                self.ctx.opened_attachment = None
                self.ctx.quiz_selection = None

        ok = summary["status"] == "completed"
        detail = f"外部「{target_doc['name']}」({summary['steps']}步)：{summary['detail']}"
        return ok, detail, self.ctx.last_box

    def run_single_node(self, node_id: str, *, frame=None, snapshot=None) -> tuple[bool, str, tuple | None]:
        node = self.nodes[node_id]
        return self._execute_with_limits(node, frame=frame, snapshot=snapshot)

    def _execute_with_limits(self, node, *, frame=None, snapshot=None, retries=0):
        timeout = float(node.get("timeout", DEFAULT_TIMEOUT.get(node["type"], 15.0)))
        with operation_deadline(self.clock, timeout) as deadline:
            try:
                for attempt in range(retries + 1):
                    self._checkpoint()
                    suffix = f"（重试 {attempt}）" if attempt else ""
                    self._emit(node["id"], "running", node["title"] + suffix)
                    try:
                        ok, detail, box = self.execute_node(node, frame=frame, snapshot=snapshot)
                    except HardStop:
                        raise
                    except re.error as error:
                        ok, detail, box = False, f"正则表达式无效：{error}", None
                    except (PageTimeout, ReviewRequired, VideoLoadFailed, NoPendingVideo,
                            RecognitionError, TextInputError) as error:
                        ok, detail, box = False, str(error), None
                    except ValueError as error:
                        ok, detail, box = False, f"节点参数无效：{error}", None
                    self._checkpoint()
                    if ok or attempt == retries:
                        break
                    self._pause(0.5)
            except OperationTimedOut as error:
                if error.deadline is not deadline:
                    raise
                self.ctx.invalidate_viewport()
                ok, detail, box = False, f"节点「{node['title']}」超时（{timeout:g} 秒）", None
        self._emit(node["id"], "success" if ok else "error", detail, box)
        return ok, detail, box

    def run(self, *, start_node_id: str | None = None) -> dict:
        current_id = start_node_id or next(n["id"] for n in self.pipeline["nodes"] if n["type"] == "start")
        last_status = "incomplete"
        last_detail = ""
        course_verified = False
        while current_id is not None:
            self._checkpoint()
            if self.ctx.step_count >= self.max_steps:
                last_status = "max_steps"
                last_detail = f"达到最大执行步数（{self.max_steps}）"
                break
            node = self.nodes[current_id]
            self.ctx.step_count += 1
            self.ctx.executed_nodes.append(current_id)
            ok, detail, _ = self._execute_with_limits(node, retries=node.get("max_retries", 0))
            last_detail = detail
            if ok and node["type"] == "end":
                last_status = "completed"
                course_verified = bool(node.get("params", {}).get("course_complete"))
                break
            port = "next" if ok else "on_error"
            next_id = self.edges_from.get((current_id, port))
            if next_id is None:
                last_status = "incomplete" if ok else "stopped_on_error"
                if ok:
                    last_detail = f"节点「{node['title']}」的成功出口未连接，流程未到达结束节点（{detail}）"
                else:
                    last_detail = f"节点「{node['title']}」执行失败：{detail}"
                break
            current_id = next_id
        return {
            "status": last_status,
            "detail": last_detail,
            "course_verified": course_verified,
            "steps": self.ctx.step_count,
            "executed": list(self.ctx.executed_nodes),
            "skills": list(self.ctx.completed_skills),
        }
