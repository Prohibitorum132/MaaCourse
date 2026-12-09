"""Composable content steps for declarative flows."""

from dataclasses import dataclass, replace

import numpy as np

from .rule_engine import RuleEngine, RuleHit


@dataclass
class QuizSelection:
    chapter: str
    key: str | None
    reference: np.ndarray
    heading: str | None = None
    progress: object = None
    unresolved: tuple = ()
    params: dict | None = None


class PipelineSkills:
    def __init__(self, runner):
        self.runner = runner
        self.nav = runner.nav
        self.ctx = runner.ctx
        self.handlers = {
            "play_video": self.play_video,
            "locate_video": self.locate_video,
            "open_video": self.open_video,
            "watch_video": self.watch_video,
            "view_pdf": self.view_pdf,
            "locate_attachment": self.locate_attachment,
            "open_attachment": self.open_attachment,
            "verify_attachment": self.verify_attachment,
            "auto_quiz": self.auto_quiz,
            "locate_quiz": self.locate_quiz,
            "prepare_quiz": self.prepare_quiz,
            "fill_quiz": self.fill_quiz,
            "save_quiz_draft": self.save_quiz_draft,
            "submit_quiz": self.submit_quiz,
            "confirm_quiz": self.confirm_quiz,
            "skip_manual": self.skip_manual,
            "locate_manual": self.locate_manual,
            "record_skip": self.record_skip,
            "workbench_log": self.workbench_log,
            "workbench_confirm": self.workbench_confirm,
        }

    def _page(self, frame, snapshot):
        return (frame, snapshot) if frame is not None else self.runner._capture(need_tree=True)

    def _frame(self, frame):
        return frame if frame is not None else self.runner._capture()[0]

    def _remember(self, hit, frame):
        self.ctx.last_hit = hit
        self.ctx.last_box = hit.box
        self.ctx.match_frame = frame

    def _anchor(self, params, frame):
        if not params.get("use_last_match", False):
            return None
        if self.ctx.last_box is None:
            raise ValueError("请先通过定位节点选中目标")
        if not self.runner._match_is_current(self.ctx.match_frame, self.ctx.last_box, latest=frame):
            raise ValueError("上一步命中区域已变化，请重新定位")
        return self.ctx.last_box

    @staticmethod
    def _select(candidates, box, anchor):
        if anchor is None:
            return candidates[0] if candidates else None
        x, y, w, h = anchor
        matches = []
        for item in candidates:
            left, top, width, height = box(item)
            if left < x + w and x < left + width and top < y + h and y < top + height:
                matches.append(item)
        return matches[0] if len(matches) == 1 else None

    def locate_video(self, params, *, frame=None, snapshot=None):
        from .flow_media import visible_blocks
        from .navigation import VideoTarget

        self.ctx.video_target = None
        if not hasattr(self.nav, "open_video_target"):
            return False, "当前环境无法核实视频任务点", None
        current = self._frame(frame)
        anchor = self._anchor(params, current)
        self.ctx.clear_match()
        prepare = getattr(self.nav, "prepare_pipeline_chapter", None)
        chapter = prepare(current) if prepare is not None else None
        blocks = [block for block in visible_blocks(self.nav, current)
                  if block.kind == "video" and block.target is not None
                  and (block.status == "pending" or not params.get("only_pending", True))]
        selected = self._select(blocks, lambda block: block.target.button.box, anchor)
        if selected is None:
            return False, "命中区域内没有唯一的视频入口" if anchor else "当前画面无符合条件的视频任务点", None
        target = selected.target
        if chapter is not None and isinstance(target, VideoTarget):
            target = replace(target, chapter=chapter, require_chapter_confirmation=True)
        self.ctx.video_target = target
        hit = RuleHit("video", target.button.box, "视频任务点和播放入口", getattr(selected, "label", "视频"))
        self._remember(hit, current)
        return True, "已定位视频播放入口", hit.box

    def open_video(self, _params, *, frame=None, snapshot=None):
        target = self.ctx.video_target
        if target is None:
            return False, "请先执行「定位视频任务点」", None
        self.ctx.opened_video = False
        self.ctx.invalidate_viewport()
        self.nav.open_video_target(target, getattr(target, "chapter", None) or getattr(self.nav, "active_chapter", None))
        self.ctx.opened_video = True
        return True, "已打开原视频播放器", target.button.box

    def watch_video(self, _params, *, frame=None, snapshot=None):
        from .video_playback import verify_opened_video

        if not self.ctx.opened_video:
            return False, "请先执行「打开已定位视频」以保留原任务点身份", None
        self.ctx.invalidate_viewport()
        watch = self.runner.watch_video
        self.ctx.last_frame = watch() if watch is not None else verify_opened_video(self.nav)
        if self.ctx.last_frame is None:
            return False, "未核实原视频任务点完成", None
        self.ctx.opened_video = False
        self.ctx.completed_skills.append("play_video")
        return True, "原视频任务点已核实完成", None

    def play_video(self, params, *, frame=None, snapshot=None):
        found = self.locate_video(params, frame=frame)
        if not found[0]:
            return found
        opened = self.open_video({})
        if not opened[0] or not params.get("watch_to_end", True):
            return opened
        ok, detail, _ = self.watch_video({})
        return ok, detail, opened[2]

    def locate_attachment(self, params, *, frame=None, snapshot=None):
        from .flow_document import supported_attachment
        from .page_preview import Element

        self.ctx.attachment_target = None
        current, snap = self._page(frame, snapshot)
        anchor = self._anchor(params, current)
        self.ctx.clear_match()
        wildcard = str(params.get("wildcard") or "*.pdf")
        hits = RuleEngine.match_one(
            {"matcher": "ui_node", "web": True, "wildcard": wildcard},
            current, snapshot=snap, package=self.runner.package,
        ) if snap is not None else []
        hit = self._select([item for item in hits if supported_attachment(item.label)], lambda item: item.box, anchor)
        if hit is None:
            hits = RuleEngine.match_one(
                {"matcher": "ocr_text", "wildcard": wildcard, "region": [0.04, 0.16, 0.92, 0.80], "threshold": 0.75},
                current, lines=self.runner._ocr_lines(current),
            )
            hit = self._select([item for item in hits if supported_attachment(item.label)], lambda item: item.box, anchor)
        if hit is None:
            return False, f"未能定位匹配 {wildcard} 的附件", None
        card = Element("attachment", hit.box, hit.evidence, label=hit.label, confirmed=True)
        self.ctx.attachment_target = (card, current)
        self._remember(hit, current)
        return True, f"已定位附件「{hit.label}」", hit.box

    def open_attachment(self, _params, *, frame=None, snapshot=None):
        from .flow_document import open_flow_attachment

        selected = self.ctx.attachment_target
        if selected is None:
            return False, "请先执行「定位附件」", None
        if not hasattr(self.nav, "foreground_activity"):
            return False, "当前环境无法打开附件", None
        card, source = selected
        self.ctx.opened_attachment = None
        self.ctx.invalidate_viewport()
        open_flow_attachment(self.nav, source, card)
        self.ctx.opened_attachment = card.label
        return True, f"已发送打开附件「{card.label}」的操作", card.box

    def verify_attachment(self, params, *, frame=None, snapshot=None):
        from .flow_document import VIEWER_WAIT, verify_flow_attachment

        label = self.ctx.opened_attachment
        if label is None:
            return False, "请先执行「打开已定位附件」", None
        self.ctx.last_frame, _ = verify_flow_attachment(
            self.nav, label, seconds=float(params.get("wait_seconds", VIEWER_WAIT)),
        )
        self.ctx.opened_attachment = None
        self.ctx.completed_skills.append(f"view_pdf:{label}")
        return True, f"已核实附件「{label}」的正文", None

    def view_pdf(self, params, *, frame=None, snapshot=None):
        found = self.locate_attachment(params, frame=frame, snapshot=snapshot)
        if not found[0]:
            return found
        opened = self.open_attachment({})
        if not opened[0]:
            return opened
        ok, detail, _ = self.verify_attachment(params)
        if ok and params.get("auto_return", True):
            self.ctx.invalidate_viewport()
            self.nav.send_back(settle=0.6)
        return ok, detail, opened[2]

    def auto_quiz(self, params, *, frame=None, snapshot=None):
        from .quiz import quiz_status

        if not hasattr(self.nav, "common_best"):
            return False, "当前环境无法核对测验状态", None
        current = self._frame(frame)
        if quiz_status(self.nav, current, "quiz_finished"):
            self.ctx.completed_skills.append("auto_quiz:already_done")
            return True, "测验已显示完成", None
        if self.runner.review_quiz is None:
            return False, "请从工作台的课程任务运行测验审核", None
        chapter = params.get("chapter") or getattr(self.nav, "active_chapter", None)
        if not chapter:
            return False, "请在测验节点指定所属章节，以便核对原测验", None
        self.ctx.invalidate_viewport()
        extra = {k: bool(params[k]) for k in ("use_bank", "use_ocs", "use_ai", "auto_save", "submit_after_verify") if k in params}
        if extra:
            self.runner.review_quiz(chapter, reference=current, quiz_key=params.get("quiz_key") or None, options_override=extra)
        else:
            self.runner.review_quiz(chapter, reference=current, quiz_key=params.get("quiz_key") or None)
        self.ctx.completed_skills.append("auto_quiz")
        return True, "已完成测验处理与核实", None

    def locate_quiz(self, params, *, frame=None, snapshot=None):
        from .flow_media import quiz_heading
        from .quiz import shared_chapter_body

        self.ctx.quiz_selection = None
        if not hasattr(self.nav, "common_matches"):
            return False, "当前环境无法核对测验表单", None
        current = self._frame(frame)
        markers = (*self.nav.common_matches(current, "quiz_form_start"), *self.nav.common_matches(current, "quiz_finished"))
        if len(markers) != 1:
            return False, "请先进入能唯一核实的测验表单", None
        observed = self.nav.prepare_pipeline_chapter(current)
        chapter = str(params.get("chapter") or observed).strip()
        if chapter != observed:
            return False, f"当前章节 {observed} 与配置的章节 {chapter} 不符", None
        heading = quiz_heading(self.nav, current, markers[0]) if shared_chapter_body(self.nav) else None
        self.ctx.quiz_selection = QuizSelection(chapter, str(params.get("quiz_key") or "").strip() or None, current,
                                               heading if heading and heading != "测验" else None)
        return True, f"已定位章节 {chapter} 的原测验", markers[0].box

    def _quiz_step(self, step, params=None):
        selection = self.ctx.quiz_selection
        if selection is None:
            return False, "请先执行「定位测验表单」", None
        if self.runner.pipeline_quiz is None:
            return False, "请从工作台的课程任务运行测验步骤", None
        self.ctx.invalidate_viewport()
        selection.params = dict(params or {})
        result = self.runner.pipeline_quiz(step, selection)
        ok, detail = result if isinstance(result, tuple) and len(result) == 2 else (True, str(result))
        if ok and step in {"confirm", "submit"}:
            self.ctx.quiz_selection = None
            self.ctx.completed_skills.append("auto_quiz")
        return ok, detail, None

    def prepare_quiz(self, params, *, frame=None, snapshot=None):
        return self._quiz_step("prepare", params)

    def fill_quiz(self, params, *, frame=None, snapshot=None):
        return self._quiz_step("fill", params)

    def save_quiz_draft(self, params, *, frame=None, snapshot=None):
        return self._quiz_step("save_draft", params)

    def submit_quiz(self, params, *, frame=None, snapshot=None):
        return self._quiz_step("submit", params)

    def confirm_quiz(self, params, *, frame=None, snapshot=None):
        return self._quiz_step("confirm", params)

    def locate_manual(self, params, *, frame=None, snapshot=None):
        current, snap = self._page(frame, snapshot)
        self.ctx.clear_match()
        keywords = str(params.get("keywords") or "投票问卷|调查问卷|主题讨论")
        hits = RuleEngine.match_one(
            {"matcher": "ui_node", "text_regex": keywords}, current, snapshot=snap, package=self.runner.package,
        ) if snap is not None else []
        if not hits:
            hits = RuleEngine.match_one(
                {"matcher": "ocr_text", "regex": keywords, "region": [0.02, 0.15, 0.96, 0.82], "threshold": 0.78},
                current, lines=self.runner._ocr_lines(current),
            )
        if not hits:
            return False, "未发现人工交互任务", None
        hit = hits[0]
        self._remember(hit, current)
        return True, f"已识别人工任务「{hit.label}」", hit.box

    def record_skip(self, params, *, frame=None, snapshot=None):
        hit = self.ctx.last_hit
        if hit is None or not hit.confirmed:
            return False, "请先通过定位节点识别要跳过的任务", None
        label = str(params.get("label") or hit.label).strip()
        if not label:
            return False, "请填写要显示在记录里的任务名称", None
        reason = str(params.get("reason") or "需人工交互，已自动跳过")
        self.nav.report(f"跳过「{label}」的原因是{reason}")
        self.ctx.completed_skills.append(f"skip_manual:{label}")
        return True, f"已记录跳过「{label}」", hit.box

    def skip_manual(self, params, *, frame=None, snapshot=None):
        found = self.locate_manual(params, frame=frame, snapshot=snapshot)
        return self.record_skip(params) if found[0] else found

    def workbench_log(self, params, *, frame=None, snapshot=None):
        message = str(params.get("message") or "").strip()
        if not message:
            return False, "请填写要显示在工作台的消息", None
        self.nav.report(message)
        return True, message, None

    def workbench_confirm(self, params, *, frame=None, snapshot=None):
        confirm = self.runner.confirm_workbench
        if confirm is None:
            return False, "请从工作台的课程任务运行人工确认步骤", None
        message = str(params.get("message") or "请在模拟器完成当前步骤后继续流程")
        self.ctx.invalidate_viewport()
        if confirm(message):
            return True, "工作台已确认继续流程", None
        return False, "未收到工作台确认", None
