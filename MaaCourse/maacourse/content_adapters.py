"""Execution, completion and recovery handlers for registered chapter content."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import MappingProxyType

from .flow_document import attachment_viewer_kind, is_slide_viewer, view_embedded_slides, view_flow_attachment
from .flow_media import chapter_viewports, normalize, viewport_scene
from .navigation import PageTimeout, VideoTarget
from .progress import ReviewRequired
from .reading import complete_reading, run_reading


@dataclass(frozen=True)
class ContentAdapter:
    run: Callable
    complete_observed: Callable
    owns_viewer: Callable | None = None
    clear_player: Callable | None = None


def identify(block):
    if isinstance(block, dict):
        return block["kind"], normalize(block["label"])
    return block.kind, normalize(block.label)


def complete_video(scan, row, block):
    if block.status != "done":
        return False
    scan.update(row, "done", block.evidence, block=block, state="done")
    return True


def complete_quiz(scan, row, block):
    if block.status != "done":
        return False
    scan.records.confirm_observed_quiz((*scan.key, row["content_id"]))
    scan.update(row, "done", "本表单完成标记与锚点一致", block=block, state="done")
    return True


def complete_preview(scan, row, block):
    if block.status == "done":
        scan.update(row, "done", block.evidence, block=block, state="done")
        return True
    if row["status"] != "viewed":
        return False
    scan.update(row, "viewed", row["evidence"], block=block, state=block.status)
    return True


def attachment_viewer(nav, row, activity):
    return attachment_viewer_kind(nav, activity, row["label"], for_exit=True)


def slide_viewer(nav, _row, activity):
    return is_slide_viewer(nav, activity)


def clear_video(nav, frame):
    if not nav.flow_page(frame) or nav.video_load_error(frame):
        return nav.discard_player_state(frame)
    return frame


def run_video(scan, row, block):
    nav = scan.nav
    if getattr(nav, "read_only", False):
        nav.require_writable("播放视频")
    target = block.target
    if isinstance(target, VideoTarget):
        target = replace(target, anchor_y=scan.offset + block.y)
    nav.open_video_target(target, scan.session.chapter)
    frame = scan.session.watch_opened_video()
    if not nav.flow_page(frame) or nav.video_load_error(frame):
        frame = scan.restore_block_page(row, frame)
        frame = nav.confirm_completed_video(target, frame)
    return scan.require_chapter(frame), "done", "原视频任务点已核实"


def run_attachment(scan, row, block):
    if getattr(scan.nav, "read_only", False):
        scan.nav.require_writable("打开附件")
    view_flow_attachment(scan.nav, scan.session.chapter, scan.frame, document=block.target)
    return scan.restore_block_page(row), "viewed", "附件标题及正文已核实"


def run_embedded(scan, row, block):
    if getattr(scan.nav, "read_only", False):
        scan.nav.require_writable("打开内嵌课件")
    evidence = view_embedded_slides(scan.nav, scan.frame, block.target)
    return scan.restore_block_page(row), "viewed", evidence


def run_quiz(scan, row, _block):
    from .quiz import QuizScope

    nav = scan.nav
    if getattr(nav, "read_only", False):
        nav.require_writable("测验答题")
    quizzes = [item for item in scan.rows if item["kind"] == "quiz"]
    labels = Counter(identify(item) for item in quizzes)
    heading = row["label"]
    if len(quizzes) > 1 and (heading == "测验" or labels[identify(row)] != 1):
        raise ReviewRequired("同章有多个无法区分的测验，需人工核对表单")
    if row["legacy_id"] and scan.records.quiz_submission((*scan.key, row["legacy_id"])) is not None:
        raise ReviewRequired("发现旧版测验提交记录，需人工核对原表单的结果")
    if len(quizzes) > 1 and scan.records.chapter_has_legacy_quiz_submission(scan.key):
        raise ReviewRequired("本章有旧版提交记录与多个测验，需人工核对每个表单")
    if scan.session.chapter_review is None:
        raise ReviewRequired("请在工作台处理测验")

    next_anchor = next((item["anchor_y"] for item in quizzes if item["ordinal"] > row["ordinal"]), None)
    scope = QuizScope(heading, row["anchor_y"], next_anchor, scan.frame, scan.offset) if len(quizzes) > 1 else None

    def reopen(directory=None):
        nav.quiz_scope = None
        frame = scan.reenter(directory)
        previous = None
        for image, offset in chapter_viewports(nav, frame):
            scan.metrics["scan_frames"] += 1
            candidates = [hit for hit in viewport_scene(nav, image, offset, previous)
                          if identify(hit) == identify(row) and hit.target_confirmed
                          and abs(hit.y + offset - row["anchor_y"]) <= scan.tolerance]
            if len(candidates) == 1:
                if scope is not None:
                    scope.frame, scope.offset = image, offset
                    nav.quiz_scope = scope
                return image
            previous = (image, offset)
        raise ReviewRequired("重新进入后未核实原测验表单")

    nav.quiz_heading = None if heading == "测验" else heading
    nav.quiz_scope = scope
    nav.reopen_current_quiz = reopen
    try:
        scan.session.chapter_review(scan.session.chapter, reference=scan.frame, quiz_key=row["content_id"])
        scan.records.confirm_observed_quiz((*scan.key, row["content_id"]))
    finally:
        nav.quiz_heading = None
        nav.quiz_scope = None
        nav.reopen_current_quiz = None
    return nav.capture(), "done", "原测验确认完成"


def complete_manual(scan, row, block):
    if block.status == "done":
        scan.update(row, "done", block.evidence, block=block, state="done")
        return True
    scan.update(row, "skipped", f"{block.evidence}，已自动跳过，请人工处理", block=block, state="pending")
    scan.applied_skips.add(row["content_id"])
    scan.metrics["skipped"] = len(scan.applied_skips)
    scan.nav.report(f"检测到「{row['label']}」属于需人工交互任务点，已记录并平滑跳过")
    return True


def run_manual(scan, row, block):
    complete_manual(scan, row, block)
    return scan.frame, "skipped", row["evidence"]


MANUAL_ADAPTER = ContentAdapter(run_manual, complete_manual)

CONTENT_ADAPTERS = MappingProxyType({
    "video": ContentAdapter(run_video, complete_video, clear_player=clear_video),
    "quiz": ContentAdapter(run_quiz, complete_quiz),
    "attachment": ContentAdapter(run_attachment, complete_preview, owns_viewer=attachment_viewer),
    "embedded": ContentAdapter(run_embedded, complete_preview, owns_viewer=slide_viewer),
    "reading": ContentAdapter(run_reading, complete_reading),
})


def run_config(scan, row, block):
    """Open a course-declared content kind and verify that the screen actually changed."""
    nav = scan.nav
    if getattr(nav, "read_only", False):
        nav.require_writable(f"打开配置类型 {row['kind']}")
    target = block.target
    before_activity = nav.foreground_activity()
    before = scan.frame if scan.frame is not None else nav.capture()
    x, y, width, height = target.box
    nav.click((x + width // 2, y + height // 2))
    nav.pause(1.2)

    def opened(image):
        activity = nav.foreground_activity()
        if activity and not activity.startswith(f"{nav.app_package}/"):
            return "left_app"
        if activity and activity != before_activity:
            return image
        if image is not None and image.shape == before.shape and not nav.same_list(before, image, (.03, .10, .94, .80)):
            return image
        return None

    try:
        _, result = nav.wait_for(opened, "未确认配置类型已打开", 8, interval=.60)
    except PageTimeout as error:
        raise ReviewRequired(f"「{row['label']}」未确认打开，需人工核对") from error
    if result == "left_app":
        nav.send_back()
        scan.restore_block_page(row)
        raise ReviewRequired(f"「{row['label']}」点击后离开了学习通，需人工核对")
    return scan.restore_block_page(row), "viewed", f"配置规则「{row['kind']}」已确认打开"


def complete_config(scan, row, block):
    return complete_preview(scan, row, block)


def _config_owns_viewer(nav, _row, activity):
    return bool(activity and activity.startswith(f"{nav.app_package}/"))


CONFIG_ADAPTER = ContentAdapter(run_config, complete_config,
                                owns_viewer=_config_owns_viewer)


def make_skip_adapter(reason: str = "需人工交互任务点，已平滑跳过") -> ContentAdapter:
    """Build a graceful-skip ContentAdapter for blueprint `generic:skip_with_reason` slots."""
    def _complete(scan, row, block):
        if block.status == "done":
            scan.update(row, "done", block.evidence, block=block, state="done")
            return True
        scan.update(row, "skipped", f"{block.evidence}（{reason}）", block=block, state="pending")
        scan.applied_skips.add(row["content_id"])
        scan.metrics["skipped"] = len(scan.applied_skips)
        scan.nav.report(f"检测到「{row['label']}」：{reason}")
        return True

    def _run(scan, row, block):
        _complete(scan, row, block)
        return scan.frame, "skipped", row["evidence"]

    return ContentAdapter(_run, _complete)


def _complete_ignore(scan, row, block):
    scan.update(row, "skipped", f"{block.evidence}（规则忽略）", block=block, state="done")
    return True


def _run_ignore(scan, row, block):
    _complete_ignore(scan, row, block)
    return scan.frame, "skipped", row["evidence"]


IGNORE_ADAPTER = ContentAdapter(_run_ignore, _complete_ignore)


def behavior_adapter(behavior: dict | None) -> ContentAdapter | None:
    """Map a v2 blueprint behavior declaration (`action`, `params`) onto a ContentAdapter."""
    if not isinstance(behavior, dict):
        return None
    action = behavior.get("action")
    params = behavior.get("params") or {}
    builtin_map = {
        "builtin:video": "video",
        "builtin:quiz": "quiz",
        "builtin:attachment": "attachment",
        "builtin:embedded": "embedded",
        "builtin:reading_probe": "reading",
    }
    if action in builtin_map:
        return CONTENT_ADAPTERS[builtin_map[action]]
    if action == "generic:open_and_verify":
        return CONFIG_ADAPTER
    if action == "generic:skip_with_reason":
        reason = str(params.get("reason") or "需人工交互任务点，已平滑跳过")
        return make_skip_adapter(reason)
    if action == "generic:ignore":
        return IGNORE_ADAPTER
    return None


def adapter_for(kind, declared=(), *, layout_runtime=None):
    """Built-in adapter, manual-skip handler, blueprint behavior, or declared course config adapter."""
    if kind == "manual":
        return MANUAL_ADAPTER
    if layout_runtime is not None and hasattr(layout_runtime, "behavior_for"):
        behavior = layout_runtime.behavior_for(kind)
        if behavior is not None:
            resolved = behavior_adapter(behavior)
            if resolved is not None:
                return resolved
    return CONTENT_ADAPTERS.get(kind) or (CONFIG_ADAPTER if kind in set(declared) else None)
