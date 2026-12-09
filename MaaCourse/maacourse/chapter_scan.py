"""Scan and execute a verified chapter inventory, keeping a cursor on the content page."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from time import monotonic
from uuid import uuid4

from .content_adapters import adapter_for, identify
from .control import Cancelled
from .device import AdbDisconnected
from .flow_media import (ChapterContentIndex, ContentBlock, FlowPageLost, chapter_body_area,
                         chapter_viewports, quiz_footers, same_chapter_viewport,
                         scroll_body_area, viewport_scene)
from .navigation import HardStop, LocalNetworkUnavailable, PageRecoveryFailed, PageTimeout, VideoLoadFailed
from .progress import ReviewRequired
from .scan_recorder import NullRecorder, ScanRecorder, course_config_sha1
from .unknown_content import UNMAPPED_LABEL, PLAY_LABEL, TASK_LABEL, UnknownContent, task_marker_bound
from .viewport import ScanBudgetExceeded


class InventoryChanged(Exception):
    """The active viewport could not be reconciled with the published inventory."""


class InventoryCursorLost(FlowPageLost):
    """A read-only move lost overlap while locating the next content block."""


def fingerprint_matches(row, block):
    if row["kind"] != "video":
        return True
    old, new = row["fingerprint"], block.fingerprint
    if not old or not new:
        return False
    if row["aspect_ratio"] and block.aspect_ratio and abs(row["aspect_ratio"] - block.aspect_ratio) > .16:
        return False
    return (int(old, 16) ^ int(new, 16)).bit_count() <= 8


def incomplete_scan(coverage):
    if coverage.get("reconciled"):
        return False
    return any(coverage.get(flag) for flag in ("scan_mismatch_partial", "budget_exceeded", "gaps", "incomplete_bounds"))


def _row_counts_as_pending(row) -> bool:
    """Determine if an inventory row counts toward the chapter's orange pending task-point badge."""
    kind = row["kind"] if isinstance(row, dict) else row.kind
    state = row["state"] if isinstance(row, dict) else row.status
    status = row.get("status", state) if isinstance(row, dict) else row.status
    label = (row["label"] if isinstance(row, dict) else row.label) or ""
    evidence = (row.get("evidence", "") if isinstance(row, dict) else row.evidence) or ""

    if status in {"done", "viewed", "skipped"} or state in {"done", "viewed", "observed"}:
        return False
    if kind == "unknown":
        return label == TASK_LABEL
    if kind == "video":
        return status == "pending" or state == "pending"
    if kind == "quiz":
        return (status == "pending" or state == "pending") and label != "测验末尾"
    # Attachments and embedded docs only count toward the chapter's orange task badge when
    # bound to an explicit pending task-point marker. Plain non-task attachments stay
    # actionable (status='pending') without inflating the orange badge count.
    if kind in {"attachment", "embedded"}:
        return (status == "pending" or state == "pending") and "任务点" in evidence and "未绑定" not in evidence
    if status == "pending" or state == "pending":
        return "任务点" in evidence or "未绑定" not in evidence
    return False


def count_pending_rows(rows) -> int:
    return sum(1 for row in rows if _row_counts_as_pending(row))


def reconcile_pending_counts(
    found_pending: int,
    expected_pending: int | None,
    *,
    bottom: bool = True,
) -> tuple[str, str | None]:
    """Compare discovered pending task points against the chapter directory's orange badge digit.

    Returns (status, review_reason) where status in {'reconciled', 'under', 'over', 'ok', 'continue'}.
    """
    if expected_pending is None or expected_pending <= 0:
        return ("ok" if bottom else "continue", None)
    if found_pending == expected_pending:
        return ("reconciled", None)
    if found_pending > expected_pending:
        return ("over", f"任务点数量超出目录徽标（{found_pending}/{expected_pending}），可能重复识别")
    if bottom:
        return ("under", f"找到 {found_pending}/{expected_pending} 个待完成任务点")
    return ("continue", None)


class ChapterScan:
    def __init__(self, session, details, container=None, activate=None, *, prior_pending: int = 0):
        self.session = session
        self.nav = session.nav
        declared = getattr(self.nav, "declared_kinds", ())
        self.declared_kinds = frozenset(declared) if isinstance(declared, (set, frozenset, tuple, list)) else frozenset()
        self.records = session.history.records
        self.key = (session.address, self.nav.course_path, session.chapter)
        self.container = container or "body"
        self.activate = activate
        self.prior_pending = max(0, int(prior_pending))
        self.frame = details
        self.offset = None
        self.cursor = None
        self.previous = None
        self.rows = []
        self.coverage = {}
        self.metrics = dict(found=0, processed=0, skipped=0, needs_review=0, relocations=0, scan_frames=0,
                            unassigned_videos=0, unknown=0)
        self.processed = set()
        self.failed = set()
        self.failed_in_a_row = 0
        self.applied_skips = set()
        self.tolerance = max(12, round(details.shape[1] * .036))
        self.complete = False
        self.rebased = False
        self.scan_reentered = False
        self.unknown_evidence = {}

    def metadata(self):
        nav = self.nav
        version = nav.device_call(nav.device.package_version, nav.app_package)
        course = json.dumps({"course": nav.course, "profile": nav.content_profile}, sort_keys=True, ensure_ascii=False)
        return {"course_hash": sha256(course.encode()).hexdigest(), "layout_id": nav.content_layout,
                "container": self.container, "resolution": list(self.frame.shape[1::-1]), "app_version": version,
                "recognition_version": 8}

    def require_chapter(self, frame):
        activity = self.nav.foreground_activity()
        if not activity or not activity.startswith(f"{self.nav.app_package}/"):
            raise FlowPageLost("当前前台已离开学习通")
        if not self.nav.flow_page(frame) or self.nav.video_load_error(frame):
            raise FlowPageLost("未核实仍在原章节正文")
        return frame

    def reenter(self, directory=None):
        nav = self.nav
        self.metrics["relocations"] += 1
        chapter_id = self.session.chapter
        directory = nav.return_to_chapters() if directory is None else directory
        chapter = nav.find_chapter(directory, chapter_id, pending_only=False)
        frame = nav.load_chapter(chapter, retry=False)
        return self.activate(frame) if self.activate else frame

    def capture_count(self):
        value = getattr(self.nav, "capture_count", 0)
        return value if isinstance(value, int) else 0

    def can_reenter(self):
        nav = self.nav
        activity = nav.foreground_activity() or ""
        return (activity.startswith(f"{nav.app_package}/") and activity.endswith(".ChapterDetailActivity")
                and nav.device_call(nav.device.network_state) != "no_default_network")

    def discover(self, frame):
        try:
            return self.read_inventory(frame)
        except FlowPageLost as error:
            if self.scan_reentered or not self.can_reenter():
                raise
            self.scan_reentered = True
            self.nav.report(f"{error}，返回目录后重新扫描原章节一次")
            return self.read_inventory(self.reenter())

    def _at_top(self, image):
        try:
            edges = self.nav.video_edges(image)
        except (TypeError, AttributeError, IndexError):
            return False
        return bool(edges[0]) if isinstance(edges, (tuple, list)) and edges else False

    def ensure_top(self, frame):
        """Bring the chapter back to its first screen before an inventory scan.

        Opening a chapter can restore the last scroll position; scanning from there would
        silently cover only the lower half. Up to 10 strong upward swipes are tried, then
        the chapter is re-entered once. The caller still verifies the top via coverage.
        """
        nav = self.nav
        if self.container != "body":
            # A tab was just activated at its own top; re-entering would drop the tab.
            return frame
        edges = nav.video_edges(frame) if hasattr(nav, "video_edges") else None
        if not isinstance(edges, (tuple, list)):
            return frame
        if self._at_top(frame):
            return frame
        provider = getattr(nav, "ui_tree", None)
        cached_snapshot = getattr(provider, "cached", None)
        if (hasattr(nav, "video_scrollbar") and nav.video_scrollbar(frame) is None
                and cached_snapshot is not None and hasattr(frame, "shape")):
            from .scroll_controller import is_single_screen_snapshot
            if is_single_screen_snapshot(cached_snapshot, frame.shape[1::-1], package=nav.app_package):
                return frame
        for _ in range(10):
            before = frame
            try:
                frame = nav.scroll(frame, start=.18, end=.94, settle=.45)
            except PageTimeout:
                break
            if self._at_top(frame):
                return frame
            if nav.same_list(before, frame, chapter_body_area(nav, frame)) is True:
                break
        if self._at_top(frame):
            return frame
        if (hasattr(nav, "video_scrollbar") and nav.video_scrollbar(frame) is None
                and cached_snapshot is not None and hasattr(frame, "shape")):
            from .scroll_controller import is_single_screen_snapshot
            if is_single_screen_snapshot(cached_snapshot, frame.shape[1::-1], package=nav.app_package):
                return frame
        if self.can_reenter():
            nav.report("章节未回到顶部，重进章节后再扫描")
            self.metrics["relocations"] += 1
            frame = self.reenter()
            for _ in range(10):
                if self._at_top(frame):
                    return frame
                before = frame
                try:
                    frame = nav.scroll(frame, start=.18, end=.94, settle=.45)
                except PageTimeout:
                    break
                if nav.same_list(before, frame, chapter_body_area(nav, frame)) is True:
                    break
        return frame

    def read_inventory(self, frame):
        from .chapter_manifest import build_manifest
        from .ui_tree import UITreeProvider
        tree_manifest = None
        if isinstance(getattr(self.nav, "ui_tree", None), UITreeProvider):
            snapshot = self.nav.refresh_ui_tree(force=True, container=self.container)
            if snapshot is not None:
                tree_manifest = build_manifest(snapshot, package=self.nav.app_package)
                self.nav.report(f"UI 节点清单：{len(tree_manifest.items)} 项内容、{tree_manifest.task_points} 个任务点、"
                                f"{len(tree_manifest.questions)} 道文本题；正在与视觉清单核对")
            else:
                self.nav.report(f"UI 节点暂不可用，继续视觉扫描（{self.nav.ui_tree.last_error}）")
        index = ChapterContentIndex()
        coverage = {}
        previous = None
        footers = []
        unknown = UnknownContent(self.tolerance)
        self.require_chapter(frame)
        frame = self.ensure_top(frame)
        observed = 0
        start = self.capture_count()
        recorder = getattr(self.nav, "recorder", None)
        if not isinstance(recorder, ScanRecorder):
            recorder = NullRecorder()
        try:
            for image, offset in chapter_viewports(self.nav, frame, coverage=coverage):
                observed += 1
                if previous is not None and image.shape != previous[0].shape:
                    raise FlowPageLost("扫描期间截图尺寸发生变化")
                blocks = viewport_scene(self.nav, image, offset, previous)
                if recorder.active:
                    fid = recorder.frame(image)
                    recorder.event(
                        "blocks",
                        frame=fid,
                        offset=offset,
                        blocks=[
                            {
                                "kind": b.kind,
                                "label": b.label,
                                "status": b.status,
                                "y": round(float(b.y), 2),
                                "anchor_span": list(b.anchor_span) if b.anchor_span else None,
                                "poster_span": list(b.poster_span) if b.poster_span else None,
                            }
                            for b in blocks
                        ],
                    )
                    recorder.event("coverage", coverage=dict(coverage))
                list(index.observe(image, self.nav, offset, blocks=blocks,
                                   approximate=bool(coverage.get("approximate"))))
                for footer in quiz_footers(self.nav, image):
                    position = footer.center[1] + offset
                    if all(abs(position - known) > self.tolerance for known in footers):
                        footers.append(position)
                unknown.observe(self.nav, image, offset, blocks)
                previous = (image, offset)
                expected = getattr(self.nav, "expected_pending", None)
                if isinstance(expected, int) and expected > 0 and coverage.get("top"):
                    # Count only recognized blocks. Unbound pending markers may still bind
                    # to a quiz/video below, so including them would stop the scan early
                    # and publish a half inventory that happens to match the badge.
                    live_pending = count_pending_rows(index.blocks.values())
                    if self.prior_pending + live_pending >= expected:
                        coverage["bottom"] = True
                        coverage["end_evidence"] = "count_reconciled"
                        coverage["reconciled"] = True
                        break
        except ScanBudgetExceeded as error:
            has_recognized = any(block.kind != "unknown" for block in index.blocks.values())
            if not (has_recognized and previous is not None and coverage.get("top")):
                raise
            coverage["budget_exceeded"] = str(error)
            coverage["bottom"] = True
            coverage["end_evidence"] = "budget_partial"
            self.nav.report(f"{error}，将先处理已识别的内容块，其余部分留待核对")
        finally:
            self.metrics["scan_frames"] += max(observed, self.capture_count() - start)
        self.attach_quiz_footers(index, footers)
        self.unknown_evidence = unknown.add_to_inventory(index, self.nav)
        keys = sorted((key for key, block in index.blocks.items()
                       if block.kind != "embedded" or block.boundary_hint or block.target_confirmed),
                      key=lambda key: key[1])
        coverage["unassigned_videos"] = sum(label == PLAY_LABEL for _, label, _, _ in self.unknown_evidence.values())
        coverage["unknown"] = len(self.unknown_evidence)
        if unknown.ignored_count:
            coverage["ignored_unknown"] = unknown.ignored_count
        if not previous:
            raise ReviewRequired("尚未获取章节正文截图")
        if not coverage.get("top") or not coverage.get("bottom"):
            coverage["incomplete_bounds"] = True
        if not keys and not self.nav.passive_content_body(previous[0]):
            raise ReviewRequired("尚未识别到正文内容块")
        last_end = max((index.blocks[key].anchor_span or index.blocks[key].poster_span or (key[1], key[1]))[1]
                       for key in keys) if keys else 0
        if last_end > coverage.get("visible_end", 0):
            coverage["block_beyond_visible"] = True
        coverage["last_block_end"] = last_end
        coverage["block_count"] = len(keys)
        tab_coverage = getattr(self.nav, "chapter_tab_coverage", None)
        if self.container != "body" and isinstance(tab_coverage, dict):
            coverage["tab_strip"] = tab_coverage
        rows = self.build_rows(index, keys)
        found_pending = count_pending_rows(rows)
        coverage["pending_count"] = found_pending
        expected = getattr(self.nav, "expected_pending", None)
        if (isinstance(expected, int) and expected > 0 and self.container == "body"
                and coverage.get("top")):
            # Count reconciliation is only closure evidence when the scan proved it started
            # at the chapter top; otherwise a half chapter can match the badge by accident.
            r_status, r_reason = reconcile_pending_counts(
                self.prior_pending + found_pending,
                expected,
                bottom=bool(coverage.get("bottom")),
            )
            coverage["reconcile_status"] = r_status
            if r_status == "reconciled":
                coverage["reconciled"] = True
                coverage["end_evidence"] = "count_reconciled"
                coverage["bottom"] = True
            elif r_reason:
                coverage["needs_review_reason"] = r_reason
        elif isinstance(expected, int) and expected > 0 and not coverage.get("top"):
            coverage["reconcile_status"] = "unverified_top"
            coverage["needs_review_reason"] = "未能证明从章节顶部开始扫描，目录计数不能作为收口证据"
        if tree_manifest is not None:
            coverage["ui_tree"] = tree_manifest.compare(rows)
        return rows, coverage, previous

    def count_pending(self, rows=None) -> int:
        return count_pending_rows(self.rows if rows is None else rows)

    def attach_quiz_footers(self, index, footers):
        previous = float("-inf")
        for footer in sorted(footers):
            starts = [key for key, block in index.blocks.items() if block.kind == "quiz" and block.status == "pending"
                      and previous < block.y and footer - block.y >= max(60, self.tolerance * 3)]
            if len(starts) == 1:
                key = starts[0]
                block = index.blocks[key]
                start = block.anchor_span[0] if block.anchor_span else block.y
                index.blocks[key] = replace(block, anchor_span=(start, footer))
            else:
                orphan = ContentBlock("quiz", footer, "测验末尾", "partial", "已识别保存和提交按钮，原表单起点未核实",
                                      boundary_hint=True, anchor_span=(footer, footer))
                list(index.observe(None, self.nav, 0, blocks=(orphan,)))
            previous = footer

    def build_rows(self, index, keys):
        aliases = Counter(index.blocks[key].legacy_fingerprint for key in keys
                          if index.blocks[key].kind == "video" and index.blocks[key].legacy_fingerprint)
        labels = Counter(identify(index.blocks[key]) for key in keys)
        rows = []
        for ordinal, item in enumerate(keys, 1):
            block = index.blocks[item]
            # V2 videos are recoverable when their old fingerprint identified a single anchored row.
            alias = index.legacy_ids.get(item)
            if (block.kind == "video" and aliases[block.legacy_fingerprint] != 1
                    or block.kind in {"attachment", "quiz"} and labels[identify(block)] != 1):
                alias = None
            if block.kind == "unknown":
                alias = None
            if alias and self.container != "body":
                alias = f"{self.container}:{alias}"
            if block.kind == "quiz" and self.container == "quiz" and labels[identify(block)] == 1:
                quiz_count = sum(index.blocks[key].kind == "quiz" for key in keys)
                if quiz_count == 1:
                    alias = "chapter_quiz"
            identity = f"{index.content_id(item)}:{self.container}"
            rows.append(dict(content_id=identity, kind=block.kind, label=block.label, status=block.status,
                             evidence=block.evidence, anchor_y=round(block.y, 2),
                             anchor_span=block.anchor_span or block.poster_span,
                             fingerprint=block.fingerprint, aspect_ratio=block.aspect_ratio, state=block.status,
                             legacy_id=alias, ordinal=ordinal, prev_id=None, next_id=None))
        return rows

    def reconcile(self, rows, prior):
        old_rows = prior["blocks"] if prior else []
        reserved = {row["content_id"] for row in old_rows}
        claimed = set()
        for index, row in enumerate(rows):
            candidates = [old for old in old_rows if identify(old) == identify(row)
                          and abs(old["anchor_y"] - row["anchor_y"]) <= self.tolerance]
            if len(candidates) != 1:
                candidates = []
            if candidates:
                old = candidates[0]
                neighbor = self.neighbor_evidence(rows, index, old_rows, old["ordinal"] - 1)
                same_position = abs(old["anchor_y"] - row["anchor_y"]) <= self.tolerance / 2
                hash_check = row["kind"] != "video" or bool(
                    old["fingerprint"] and row["fingerprint"]
                    and (int(old["fingerprint"], 16) ^ int(row["fingerprint"], 16)).bit_count() <= 8)
                if old["content_id"] not in claimed and hash_check and (neighbor or same_position):
                    row["content_id"] = old["content_id"]
                    row["legacy_id"] = old["legacy_id"] or row["legacy_id"]
                    if (old["status"] == "viewed" and row["state"] == "pending"
                            and row["kind"] not in {"video", "quiz", "unknown"}):
                        row["status"], row["evidence"] = "viewed", old["evidence"]
                    claimed.add(row["content_id"])
                    continue
            if row["content_id"] in reserved:
                row["content_id"] += ":" + uuid4().hex[:12]
        for index, row in enumerate(rows):
            row["ordinal"] = index + 1
            row["prev_id"] = rows[index - 1]["content_id"] if index else None
            row["next_id"] = rows[index + 1]["content_id"] if index + 1 < len(rows) else None

    @staticmethod
    def neighbor_evidence(rows, index, old_rows, old_index):
        return any(0 <= index + direction < len(rows) and 0 <= old_index + direction < len(old_rows)
                   and identify(rows[index + direction]) == identify(old_rows[old_index + direction])
                   for direction in (-1, 1))

    def publish(self, start, metadata, prior):
        self.close_cursor()
        rows, coverage, last = self.discover(start)
        ui_tree_cmp = coverage.get("ui_tree") if isinstance(coverage.get("ui_tree"), dict) else None
        task_row_count = sum(
            1 for r in rows
            if r["kind"] != "unknown" and r["state"] != "observed"
            and (r["kind"] != "attachment" or "任务点" in str(r.get("evidence") or ""))
        )
        tree_corroborated = bool(
            ui_tree_cmp is not None
            and ui_tree_cmp.get("status") == "available"
            and ui_tree_cmp.get("coverage_proven") is True
            and not incomplete_scan(coverage)
            and task_row_count > 0
            and (
                coverage.get("reconciled")
                or (ui_tree_cmp.get("task_points", 0) > 0 and task_row_count >= ui_tree_cmp["task_points"])
            )
        )
        if tree_corroborated:
            coverage["comparison"] = "ui_tree_corroborated"
            self.nav.report("UI 控件树与本次视觉扫描已互相印证，跳过重复重进核对")
        elif (not prior or prior.get("metadata", metadata) != metadata
                or incomplete_scan(prior.get("coverage", {})) or not self.same_inventory(prior["blocks"], rows)):
            comparison_frame = last[0]
            if last[1] > 0:
                comparison_frame = self.reenter()
            elif coverage["end_evidence"] == "footer_or_scrollbar":
                self.nav.pause(.30)
                comparison_frame = self.nav.capture()
            confirm, proof, last = self.discover(comparison_frame)
            if not self.same_inventory(rows, confirm):
                if getattr(self.session, "allow_skip_continue", False):
                    agreed = []
                    for row in confirm:
                        if row["kind"] == "unknown" or row["state"] == "observed":
                            continue
                        matches = [old for old in rows if self.same_entry(old, row)]
                        if len(matches) == 1 and sum(self.same_entry(matches[0], other) for other in confirm) == 1:
                            agreed.append(row)
                    if agreed:
                        rows = agreed
                        coverage = dict(proof)
                        coverage["scan_mismatch_partial"] = True
                        self.nav.report("两次扫描局部存在差异，将先处理两次均已确认的内容块，其余留待人工核对")
                    else:
                        raise ReviewRequired("两次完整扫描的内容清单不一致，请核对章节")
                else:
                    raise ReviewRequired("两次完整扫描的内容清单不一致，请核对章节")
            else:
                rows, coverage = confirm, proof
            coverage["comparison"] = "independent_scan"
        else:
            coverage["comparison"] = "previous_verified_scan"
        self.record_unknown_evidence(rows, coverage)
        self.reconcile(rows, prior)
        self.records.publish_chapter_scan(self.key, self.container, uuid4().hex, metadata, coverage, rows)
        self.rows, self.coverage = rows, coverage
        self.frame, self.offset = last
        self.metrics["found"] = len(rows)
        self.metrics["unassigned_videos"] = coverage.get("unassigned_videos", 0)
        self.metrics["unknown"] = coverage.get("unknown", 0)
        pending = sum(row["kind"] == "unknown" and row["state"] == "partial" for row in rows)
        if pending:
            self.nav.report(f"发现 {pending} 个待完成任务点缺少可核实的入口，继续处理本章其他内容")
        if self.metrics["unassigned_videos"]:
            self.nav.report(f"有 {self.metrics['unassigned_videos']} 个播放入口未绑定独立任务点，未自动播放")
        unclassified = sum(1 for _, label, _, _ in self.unknown_evidence.values() if label == UNMAPPED_LABEL)
        if unclassified:
            self.nav.report(f"有 {unclassified} 处大面积内容未归类，已记录证据供核对")
        if coverage.get("ignored_unknown"):
            self.nav.report(f"已按标注忽略 {coverage['ignored_unknown']} 处未知候选")
        # Editing or moving a block can invalidate in-run outcomes under its old scan.
        active_ids = {row["content_id"] for row in rows}
        self.failed.intersection_update(active_ids)
        self.processed.intersection_update(active_ids)
        self.applied_skips.intersection_update(active_ids)
        self.metrics.update(processed=len(self.processed), skipped=len(self.applied_skips), needs_review=len(self.failed))

    def record_unknown_evidence(self, rows, coverage):
        details = []
        for row in rows:
            if row["kind"] != "unknown":
                continue
            key = row["content_id"].removesuffix(f":{self.container}")
            candidate, label, reason, blocking = self.unknown_evidence[key]
            payload = {"chapter": self.session.chapter, "container": self.container, "anchor_y": row["anchor_y"],
                       "viewport_offset": candidate.offset, "box": list(candidate.box),
                       "label": label, "reason": reason, "requires_review": blocking}
            save = getattr(self.nav, "content_evidence", None)
            if callable(save) and isinstance(snapshot := save(candidate.image), str):
                payload["snapshot"] = snapshot
            details.append(payload)
        if details:
            coverage["unknown_evidence"] = details

    def same_entry(self, old, new):
        if identify(old) != identify(new):
            return False
        if old["kind"] == "reading" and new["kind"] == "reading":
            # A reading row's anchor inherits the scan's approximate scroll offset; on a long
            # chapter the same card can land hundreds of pixels apart between two scans.
            # Order (this zip) plus pending/done state is the stable identity, so do not
            # fail the whole inventory on that drift. Real gaps still change the row count.
            return old["state"] == new["state"]
        if abs(old["anchor_y"] - new["anchor_y"]) > self.tolerance:
            return False
        if old["kind"] != "video":
            return True
        if not old.get("fingerprint") or not new.get("fingerprint"):
            return old["state"] == new["state"] == "partial"
        return (int(old["fingerprint"], 16) ^ int(new["fingerprint"], 16)).bit_count() <= 8

    def same_inventory(self, first, second):
        first = [row for row in first if row["state"] != "observed"]
        second = [row for row in second if row["state"] != "observed"]
        return len(first) == len(second) and all(self.same_entry(old, new) for old, new in zip(first, second))

    def close_cursor(self):
        if self.cursor is not None:
            self.cursor.close()
        self.cursor = None
        self.previous = None

    def reset_cursor(self, *, from_top, origin=0):
        self.close_cursor()
        self.rebased = False
        self.cursor = chapter_viewports(self.nav, self.frame, from_top=from_top)
        self.origin = origin
        self.offset = None
        self.replacement = None

    def advance(self):
        start = self.capture_count()
        try:
            previous = (self.frame, self.offset) if self.offset is not None else None
            frame, shift = self.cursor.send(self.replacement)
        except StopIteration:
            self.metrics["scan_frames"] += self.capture_count() - start
            return False
        except FlowPageLost as error:
            self.metrics["scan_frames"] += self.capture_count() - start
            raise InventoryCursorLost(str(error)) from error
        self.metrics["scan_frames"] += max(1, self.capture_count() - start)
        self.frame, self.offset = frame, self.origin + shift
        self.previous, self.replacement = previous, None
        return True

    def align_completed_video(self, row, block, after):
        from .navigation import VideoTarget

        if not isinstance(block.target, VideoTarget):
            return False
        target = replace(block.target, anchor_y=row["anchor_y"])
        fresh = self.nav.tracked_video(after, target, pending=False)
        if fresh is None:
            return False
        # The condition panel disappears between the task marker and the poster.
        old_gap = block.target.button.center[1] - block.target.marker.center[1]
        new_gap = fresh.button.center[1] - fresh.marker.center[1]
        delta = new_gap - old_gap
        if abs(delta) <= self.tolerance:
            delta = 0
        if abs(delta) > after.shape[0] * .25:
            return False
        for later in self.rows[row["ordinal"]:]:
            later["anchor_y"] += delta
            if later["anchor_span"]:
                later["anchor_span"] = tuple(y + delta for y in later["anchor_span"])
        self.frame = after
        self.metrics["relocations"] += 1
        self.reset_cursor(from_top=False, origin=round(row["anchor_y"] - fresh.marker.center[1]))
        self.rebased = True
        return True

    def align_after_action(self, before, before_offset, after):
        self.require_chapter(after)
        self.metrics["scan_frames"] += 1
        if same_chapter_viewport(self.nav, before, after):
            self.frame = self.replacement = after
            return
        old_thumb = self.nav.video_scroll_position(before)
        new_thumb = self.nav.video_scroll_position(after)
        if old_thumb is not None and new_thumb is not None:
            estimate = before_offset + new_thumb - old_thumb
        else:
            estimates = []
            for block in viewport_scene(self.nav, after, 0):
                matches = [row for row in self.rows if identify(row) == identify(block)
                           and (row["kind"] != "video" or fingerprint_matches(row, block))]
                if len(matches) == 1 and block.target_confirmed:
                    estimates.append((matches[0]["ordinal"], matches[0]["anchor_y"] - block.y))
            # Two adjacent anchors must agree on the shift before accepting a relocated viewport.
            estimates.sort()
            aligned = [a for (index, a), (other, b) in zip(estimates, estimates[1:])
                       if other == index + 1 and abs(a - b) <= self.tolerance]
            if not aligned or max(aligned) - min(aligned) > self.tolerance:
                self.frame = after
                raise InventoryChanged("返回后无法用相邻内容块核实位置")
            estimate = aligned[0]
        self.frame, self.offset = after, estimate
        self.metrics["relocations"] += 1
        self.reset_cursor(from_top=False, origin=estimate)
        self.rebased = True

    def live_rows(self):
        observed = {}
        blocks = viewport_scene(self.nav, self.frame, self.offset, self.previous)
        for block in blocks:
            candidates = [row for row in self.rows if identify(row) == identify(block)
                          and abs(row["anchor_y"] - block.y - self.offset) <= self.tolerance]
            if block.kind == "reading":
                # Reading markers inherit approximate scroll offsets; accept the nearest
                # reading row within half a screen, and never treat one as an unlisted block.
                near = [row for row in self.rows if row["kind"] == "reading"
                        and identify(row) == identify(block)
                        and abs(row["anchor_y"] - block.y - self.offset)
                        <= max(self.tolerance, self.frame.shape[0] * .5)]
                if near:
                    candidates = near
                elif not candidates:
                    continue
            if block.kind == "quiz" and block.label == "测验" and not candidates:
                # A clipped card can still show the start marker without its title.
                # Never act on that marker until the named card is visible.
                if any(row["kind"] == "quiz" and row["label"] != "测验末尾"
                       and abs(row["anchor_y"] - block.y - self.offset) <= self.tolerance for row in self.rows):
                    continue
            if block.status == "partial":
                # A cropped poster is only a hint. A complete target or an
                # unbound pending marker below still requires reconciliation.
                if block.kind == "video":
                    continue
                if block.boundary_hint and not candidates:
                    raise InventoryChanged("画面出现清单外的内容边界")
                continue
            if len(candidates) != 1 or not fingerprint_matches(candidates[0], block):
                if block.target_confirmed:
                    raise InventoryChanged("画面出现清单外或位置不一致的内容块")
                continue
            identity = candidates[0]["content_id"]
            if identity in observed:
                raise InventoryChanged("同一锚点出现多个内容块")
            observed[identity] = block
        # A clipped poster alone cannot account for a new pending task.
        self.check_for_unlisted_tasks([block for block in blocks
                                       if block.kind != "video" or block.status != "partial"])
        for footer in quiz_footers(self.nav, self.frame):
            position = self.offset + footer.center[1]
            paired = any(row["kind"] == "quiz" and row["anchor_span"]
                         and abs(position - row["anchor_span"][1]) <= self.tolerance
                         for row in self.rows)
            if not paired:
                raise InventoryChanged("画面出现清单外的测验末尾")
        return observed

    def check_for_unlisted_tasks(self, blocks):
        markers = self.nav.video_markers(self.frame)
        for index, (marker, pending) in enumerate(markers):
            if not pending:
                continue
            y = marker.center[1]
            next_y = markers[index + 1][0].center[1] if index + 1 < len(markers) else float("inf")
            if task_marker_bound(y, next_y, blocks, self.tolerance, self.frame.shape[1]):
                continue
            position = self.offset + y
            known = task_marker_bound(position, self.offset + next_y, self.rows, self.tolerance, self.frame.shape[1])
            known |= any(row["kind"] == "unknown" and row["label"] == TASK_LABEL
                         and abs(row["anchor_y"] - position) <= self.tolerance for row in self.rows)
            known |= any(row["kind"] == "reading" and row["label"] == "阅读任务点"
                         and abs(row["anchor_y"] - position)
                         <= max(self.tolerance, self.frame.shape[0] * .5) for row in self.rows)
            if not known:
                raise InventoryChanged("画面出现清单外的待完成任务点")

    def _find_live_by_strong_identity(self, row):
        from .flow_media import strong_identity_match

        if self.frame is None:
            return None
        blocks = viewport_scene(self.nav, self.frame, self.offset or 0, self.previous)
        matches = [
            block for block in blocks
            if block.status != "partial" and strong_identity_match(row, block)
        ]
        if len(matches) == 1:
            # Ensure no other row in this container shares the same strong identity
            same_rows = [r for r in self.rows if r["content_id"] != row["content_id"] and strong_identity_match(r, row)]
            if not same_rows:
                return matches[0]
        return None

    def locate(self, row):
        if self.offset is None and not self.advance():
            raise InventoryChanged("已到正文底部，尚未重定位原条目")
        if self.rebased:
            self.rebased = False
            self.nudge_toward(row)
        while True:
            if self.offset is None and not self.advance():
                raise InventoryChanged("已到正文底部，尚未重定位原条目")
            if block := self._find_live_by_strong_identity(row):
                return block
            if block := self.live_rows().get(row["content_id"]):
                return block
            limit = row["anchor_y"] + self.tolerance
            if row["kind"] == "reading":
                limit += self.frame.shape[0] * .6
            if not self.coverage.get("approximate") and self.offset > limit:
                raise InventoryChanged("已超过预计位置，尚未重定位原条目")
            if not self.advance():
                raise InventoryChanged("已到正文底部，尚未重定位原条目")

    def nudge_toward(self, row):
        height = self.frame.shape[0]
        expected_y = row["anchor_y"] - self.offset
        if expected_y >= self.nav.video_body_top(self.frame) - self.tolerance:
            return
        ratio = min(.36, max(.11, (.53 * height - expected_y) / height))
        before = self.frame
        after = self.nav.scroll(before, start=.54, end=.54 + ratio, settle=.55, lane=.95)
        self.require_chapter(after)
        self.metrics["scan_frames"] += 1
        shift = self.nav.list_shift(before, after, scroll_body_area(self.nav, after), -1)
        if not shift:
            self.frame = after
            raise InventoryChanged("按锚点短滑后无法核实相邻画面")
        self.frame = after
        self.reset_cursor(from_top=False, origin=self.offset - shift)

    def update(self, row, status, evidence, *, block=None, state=None):
        anchor = round(self.offset + block.y, 2) if block is not None and self.offset is not None else None
        self.records.update_chapter_block(self.key, row["content_id"], status, evidence, anchor_y=anchor, state=state)
        row["status"], row["evidence"] = status, evidence
        if anchor is not None:
            if row["anchor_span"]:
                row["anchor_span"] = tuple(y + anchor - row["anchor_y"] for y in row["anchor_span"])
            row["anchor_y"] = anchor
        if state is not None:
            row["state"] = state

    def mark_failure(self, row, reason, *, attempted=False):
        identity = row["content_id"]
        self.update(row, "needs_review", str(reason))
        self.failed.add(identity)
        self.metrics["needs_review"] = len(self.failed)
        if attempted:
            self.failed_in_a_row += 1

    def restore_block_page(self, row, frame=None):
        nav = self.nav
        frame = nav.capture() if frame is None else frame
        activity = nav.foreground_activity() or ""
        layout_runtime = getattr(nav, "layout_runtime", None)
        adapter = adapter_for(row["kind"], self.declared_kinds, layout_runtime=layout_runtime)
        if adapter is None:
            raise FlowPageLost("内容类型没有登记的处理适配器")
        if not (activity.startswith(f"{nav.app_package}/")
                or (adapter.owns_viewer is not None and adapter.owns_viewer(nav, row, activity))):
            raise FlowPageLost("无法核实原章节、播放器或文件预览")
        if adapter.clear_player is not None:
            frame = adapter.clear_player(nav, frame)
        if nav.flow_page(frame) and not nav.video_load_error(frame):
            return frame
        if nav.course_page(frame) == "chapters":
            return self.reenter(frame)
        return nav.return_to_page(nav.flow_page, "处理失败后未能回到原章节", back_limit=2)

    def execute(self, initial_frame, *, from_top=True):
        self.frame = initial_frame
        self.reset_cursor(from_top=from_top)
        for row in self.rows:
            identity = row["content_id"]
            if identity in self.failed or identity in self.processed:
                continue
            layout_runtime = getattr(self.nav, "layout_runtime", None)
            adapter = adapter_for(row["kind"], self.declared_kinds, layout_runtime=layout_runtime)
            if adapter is None:
                if row["kind"] == "unknown":
                    if row["state"] == "partial":
                        self.mark_failure(row, row["evidence"])
                else:
                    self.mark_failure(row, f"内容类型 {row['kind']} 没有登记的处理适配器")
                continue
            is_blueprint_custom = (
                isinstance(row["kind"], str)
                and row["kind"].startswith(("block:", "custom:"))
                and layout_runtime is not None
                and hasattr(layout_runtime, "behavior_for")
                and layout_runtime.behavior_for(row["kind"]) is not None
            )
            if row["kind"] != "manual" and not is_blueprint_custom and row["kind"] not in self.nav.allowed_content:
                self.update(row, "skipped", row["evidence"])
                self.applied_skips.add(identity)
                self.metrics["skipped"] = len(self.applied_skips)
                continue
            if row["state"] == "partial":
                self.mark_failure(row, "内容块缺少可核实的操作入口")
                continue
            if self.coverage.get("reconcile_status") == "over":
                from .flow_media import strong_identity_match

                duplicates = [r for r in self.rows if r["content_id"] != identity and strong_identity_match(r, row)]
                if duplicates:
                    self.mark_failure(row, "任务点数量超出目录徽标，跳过重复身份候选")
                    continue
            try:
                block = self.locate(row)
            except InventoryChanged:
                if row["kind"] != "reading":
                    raise
                # A probe row whose approximate anchor drifted must degrade to a block-level
                # review item; it must never turn the whole chapter into a failed rescan.
                self.mark_failure(row, "未能重新定位阅读任务点")
                continue
            if adapter.complete_observed(self, row, block):
                self.failed_in_a_row = 0
                continue
            if not block.target_confirmed or block.target is None:
                self.mark_failure(row, "内容块缺少可核实的操作入口")
                continue
            before, offset = self.frame, self.offset
            try:
                after, status, evidence = adapter.run(self, row, block)
            except (FlowPageLost, PageRecoveryFailed):
                raise
            except (ReviewRequired, PageTimeout, VideoLoadFailed) as error:
                self.mark_failure(row, error, attempted=row["kind"] != "reading")
                after = self.restore_block_page(row)
                if self.nav.device_call(self.nav.device.network_state) == "no_default_network":
                    raise LocalNetworkUnavailable("模拟器网络已断开")
                if self.failed_in_a_row >= 3:
                    raise ReviewRequired("连续 3 个内容块执行失败，已停止本章")
                self.align_after_action(before, offset, after)
                if row["kind"] == "reading":
                    self.reset_cursor(from_top=False, origin=self.offset or 0)
                continue
            self.require_chapter(after)
            self.update(row, status, evidence, block=block, state="done" if status == "done" else "pending")
            self.processed.add(identity)
            self.metrics["processed"] = len(self.processed)
            self.failed_in_a_row = 0
            if row["kind"] == "video" and status == "done" and self.align_completed_video(row, block, after):
                continue
            self.align_after_action(before, offset, after)
            # A probe can take a minute; restart the viewport budget so the remaining scan is
            # not charged for dwell time. Other adapters keep the existing cursor semantics.
            if row["kind"] == "reading":
                self.reset_cursor(from_top=False, origin=self.offset or 0)
        if self.offset is not None:
            self.live_rows()
        if self.metrics.get("reading_probes"):
            self.reset_cursor(from_top=False, origin=self.offset or 0)
        bounded_early = self.coverage.get("end_evidence") in {"count_reconciled", "document_container"}
        visible_end = self.coverage.get("visible_end", 0)
        frame_h = self.frame.shape[0] if hasattr(self.frame, "shape") else 1280
        while self.advance():
            if bounded_early and visible_end > 0 and self.offset >= max(0, visible_end - frame_h):
                break
            self.live_rows()
        self.complete = True

    def _recorder_meta(self, metadata):
        env = getattr(self.nav, "environment_report", None)
        env_json = env.to_json() if hasattr(env, "to_json") else (env if isinstance(env, dict) else None)
        return {
            "run_id": getattr(self.session, "run_id", None) or getattr(self.nav, "run_id", None) or uuid4().hex[:12],
            "course": self.nav.course.get("name", ""),
            "course_config_sha1": course_config_sha1(getattr(self.nav, "course_path", None)),
            "chapter": self.session.chapter or "",
            "container": self.container,
            "layout": metadata.get("layout_id", ""),
            "app_version": metadata.get("app_version"),
            "screen": metadata.get("resolution"),
            "environment": env_json,
        }

    def run(self):
        metadata = self.metadata()
        prior = self.records.chapter_scan(self.key, self.container)
        if prior and any(prior["metadata"].get(key) != value for key, value in metadata.items()
                         if key != "recognition_version"):
            prior = None
        recorder = getattr(self.nav, "recorder", None)
        if not isinstance(recorder, ScanRecorder):
            recorder = NullRecorder()
        recorder.begin(self._recorder_meta(metadata))
        outcome = "ok"
        reason = ""
        self.nav.manifest_execution = True
        try:
            if (prior and prior["metadata"] == metadata and metadata["app_version"]
                    and getattr(self.session, "resume_content_scan", False)
                    and not incomplete_scan(prior["coverage"])
                    and not any(row["kind"] in {"video", "quiz"} and row["state"] == "done"
                                for row in prior["blocks"])
                    and not any(row["kind"] == "unknown" and row["state"] == "partial" for row in prior["blocks"])):
                self.rows, self.coverage = prior["blocks"], prior["coverage"]
                self.metrics["found"] = len(self.rows)
                self.metrics["unassigned_videos"] = self.coverage.get("unassigned_videos", 0)
                self.metrics["unknown"] = self.coverage.get("unknown", 0)
            else:
                self.publish(self.frame, metadata, prior)
            cursor_reentered = False
            # Each verified form can collapse and move the remaining content.
            # Bound repairs without progress independently from those layout changes.
            repair_limit = 3 + sum(row["kind"] == "quiz" and row["state"] == "pending" for row in self.rows)
            stagnant = 0
            for attempt in range(repair_limit + 1):
                processed_before = len(self.processed)
                try:
                    if self.offset:
                        self.frame = self.reenter()
                    self.execute(self.frame)
                    gaps = self.coverage.get("gaps", 0)
                    reconciled = bool(self.coverage.get("reconciled"))
                    if gaps > 0 and not reconciled:
                        self.metrics["needs_review"] = max(1, self.metrics["needs_review"])
                        self.coverage["needs_review_reason"] = f"滚动中有 {gaps} 处无法核实的衔接"
                    if self.coverage.get("vision_bottom"):
                        self.metrics["needs_review"] = max(1, self.metrics["needs_review"])
                        self.coverage["needs_review_reason"] = "由 AI 裁判辅助判底，请人工核对章节进度"
                    if self.coverage.get("reconcile_status") in {"under", "over", "unverified_top"}:
                        self.metrics["needs_review"] = max(1, self.metrics["needs_review"])
                    if self.coverage.get("incomplete_bounds"):
                        self.metrics["needs_review"] = max(1, self.metrics["needs_review"])
                        self.coverage["needs_review_reason"] = "章节顶部或底部证据不完整，清单可能缺块"
                    if self.coverage.get("budget_exceeded"):
                        self.metrics["needs_review"] = max(1, self.metrics["needs_review"])
                        self.coverage["needs_review_reason"] = self.coverage["budget_exceeded"]
                    if self.coverage.get("scan_mismatch_partial"):
                        self.metrics["needs_review"] = max(1, self.metrics["needs_review"])
                        self.coverage["needs_review_reason"] = "两次扫描局部存在差异，已先处理确认部分"
                    if self.metrics["needs_review"] > 0 or (gaps > 0 and not reconciled):
                        outcome = "needs_review"
                        reason = self.coverage.get("needs_review_reason") or f"needs_review={self.metrics['needs_review']}"
                    return
                except InventoryCursorLost as error:
                    if cursor_reentered or attempt == repair_limit or not self.can_reenter():
                        raise
                    cursor_reentered = True
                    self.nav.report(f"{error}，返回目录后重新定位待处理内容一次")
                    self.frame, self.offset = self.reenter(), None
                except InventoryChanged as error:
                    stagnant = 0 if len(self.processed) > processed_before else stagnant + 1
                    if self.coverage.get("scan_mismatch_partial") or attempt == repair_limit or stagnant >= 2:
                        if self.coverage.get("scan_mismatch_partial"):
                            raise ReviewRequired(f"补扫后仍仅确认部分内容，剩余条目需核对（{error}）") from error
                        raise ReviewRequired("补扫后仍无法核实清单与正文的位置") from error
                    self.nav.report(f"{error}，正在补扫原章节")
                    self.require_chapter(self.frame)
                    self.publish(self.reenter(), metadata, {"blocks": self.rows, "coverage": self.coverage})
        except ScanBudgetExceeded as error:
            outcome = "budget_exceeded"
            reason = str(error)
            self.metrics["needs_review"] = max(1, self.metrics["needs_review"])
            self.coverage["needs_review_reason"] = reason
            self.nav.report(reason)
            if recorder.active:
                recorder.event("error", type=type(error).__name__, message=reason)
        except (Cancelled, HardStop, AdbDisconnected):
            outcome = "aborted"
            reason = "用户停止、安全硬停或设备断连"
            raise
        except Exception as error:
            outcome = type(error).__name__
            reason = str(error)
            if recorder.active:
                recorder.event("error", type=type(error).__name__, message=str(error))
            raise
        finally:
            self.nav.manifest_execution = False
            self.close_cursor()
            recorder.finish(outcome, reason)

    def summary(self):
        return {**self.metrics, "covered": self.complete,
                "unresolved": self.metrics["needs_review"],
                "pending_count": self.count_pending(),
                "end_evidence": self.coverage.get("end_evidence", ""),
                "states": {row["content_id"]: (row["kind"], row["status"]) for row in self.rows}}


def read_only_scan_chapter(nav, chapter_id, details, *, run_id=None):
    """Run read-only container inventory scan(s) for a chapter without clicking any content blocks."""
    from types import SimpleNamespace
    from .layouts import TABS
    from .progress import ProgressHistory

    previous_read_only = getattr(nav, "read_only", False)
    nav.read_only = True
    run_id = run_id or nav.run_id or uuid4().hex[:12]
    nav.run_id = run_id
    history = nav.progress_history if nav.progress_history is not None else ProgressHistory()
    session = SimpleNamespace(
        nav=nav,
        history=history,
        address=nav.device.address,
        course=nav.course["name"],
        chapter=chapter_id,
        run_id=run_id,
    )
    started = monotonic()
    results = []
    recorder = getattr(nav, "recorder", None) or NullRecorder()
    expected_pending = getattr(nav, "expected_pending", None)
    cumulative_pending = 0

    def scan_one(frame, container_name, *, prior_pending=0):
        scan = ChapterScan(session, frame, container=container_name, prior_pending=prior_pending)
        meta = scan.metadata()
        recorder.begin(scan._recorder_meta(meta))
        outcome = "ok"
        reason = ""
        rows, coverage = [], {}
        try:
            rows, coverage, _ = scan.read_inventory(frame)
            pending_here = coverage.get("pending_count", count_pending_rows(rows))
            needs_review = sum(1 for r in rows if r["kind"] == "unknown" and r["state"] == "partial")
            if not coverage.get("reconciled"):
                needs_review += coverage.get("gaps", 0)
            needs_review += bool(coverage.get("budget_exceeded"))
            needs_review += bool(coverage.get("incomplete_bounds"))
            if coverage.get("reconcile_status") in {"under", "over", "unverified_top"}:
                needs_review = max(1, needs_review)
            if needs_review > 0:
                outcome = "needs_review"
                reason = coverage.get("needs_review_reason") or f"needs_review={needs_review}"
            return {
                "chapter": chapter_id,
                "container": container_name,
                "found": len(rows),
                "pending_count": pending_here,
                "unknown": coverage.get("unknown", 0),
                "scan_frames": scan.metrics["scan_frames"],
                "needs_review": needs_review,
                "end_evidence": coverage.get("end_evidence", ""),
                "gaps": coverage.get("gaps", 0),
                "error": None,
                "recording_dir": None,
            }
        except (Cancelled, HardStop, AdbDisconnected):
            outcome = "aborted"
            reason = "用户停止、安全硬停或设备断连"
            raise
        except Exception as error:
            outcome = "budget_exceeded" if isinstance(error, ScanBudgetExceeded) else type(error).__name__
            reason = str(error)
            if recorder.active:
                recorder.event("error", type=type(error).__name__, message=str(error))
            return {
                "chapter": chapter_id,
                "container": container_name,
                "found": 0,
                "pending_count": 0,
                "unknown": 0,
                "scan_frames": scan.metrics["scan_frames"],
                "needs_review": 1,
                "end_evidence": "",
                "gaps": coverage.get("gaps", 0),
                "error": f"{type(error).__name__}: {error}",
                "recording_dir": None,
            }
        finally:
            rec_dir = recorder.finish(outcome, reason)
            last_dir_holder[0] = rec_dir

    try:
        layout = getattr(nav, "content_layout", None)
        tabs = nav.chapter_content_tabs(details) if layout == TABS and hasattr(details, "shape") else {}
        if layout == TABS and tabs and any(nav.active_tab_match(details, tab) for tab in tabs):
            strip = nav.cover_chapter_tabs(details, tabs)
            details = strip.frame
            nav.chapter_tab_coverage = strip.coverage
            try:
                for idx, tab in enumerate(strip.names):
                    if isinstance(expected_pending, int) and expected_pending > 0 and cumulative_pending >= expected_pending:
                        results.append({
                            "chapter": chapter_id,
                            "container": tab,
                            "found": 0,
                            "pending_count": 0,
                            "unknown": 0,
                            "scan_frames": 0,
                            "needs_review": 0,
                            "end_evidence": "skipped_after_reconcile",
                            "gaps": 0,
                            "error": None,
                            "recording_dir": None,
                        })
                        continue
                    details = nav.open_chapter_tab(
                        details,
                        chapter_id,
                        lambda frame, name=tab: nav.activate_content_tab(frame, name, strip=strip if strip.moved else None),
                    )
                    last_dir_holder = [None]
                    item = scan_one(details, tab, prior_pending=cumulative_pending)
                    item["recording_dir"] = last_dir_holder[0]
                    cumulative_pending += item["pending_count"]
                    if (isinstance(expected_pending, int) and expected_pending > 0
                            and cumulative_pending == expected_pending
                            and not item["error"] and item["gaps"] == 0 and item["unknown"] == 0):
                        item["end_evidence"] = "count_reconciled"
                        item["needs_review"] = 0
                    results.append(item)
                    details = nav.capture()
            finally:
                nav.active_content_tab = nav.active_content_top = nav.flow_reference = None
                nav.chapter_tab_coverage = None
        else:
            last_dir_holder = [None]
            item = scan_one(details, "body")
            item["recording_dir"] = last_dir_holder[0]
            cumulative_pending += item["pending_count"]
            results.append(item)
    finally:
        nav.read_only = previous_read_only

    total_needs_review = sum(r["needs_review"] for r in results)
    reconcile_status, reconcile_reason = reconcile_pending_counts(cumulative_pending, expected_pending, bottom=True)
    if reconcile_status in {"under", "over"}:
        total_needs_review = max(1, total_needs_review)

    elapsed = round(monotonic() - started, 2)
    return {
        "chapter": chapter_id,
        "containers": results,
        "found": sum(r["found"] for r in results),
        "pending_count": cumulative_pending,
        "expected_pending": expected_pending,
        "reconcile_status": reconcile_status,
        "reconcile_reason": reconcile_reason,
        "unknown": sum(r["unknown"] for r in results),
        "scan_frames": sum(r["scan_frames"] for r in results),
        "needs_review": total_needs_review,
        "end_evidence": ",".join(r["end_evidence"] for r in results if r["end_evidence"]),
        "elapsed": elapsed,
        "recording_dirs": [r["recording_dir"] for r in results if r["recording_dir"] is not None],
        "errors": [r["error"] for r in results if r["error"]],
    }
