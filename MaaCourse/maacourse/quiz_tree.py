"""UI-tree-first quiz engine for fast, reliable handling of large (40+ question) quizzes.

Reads the entire WebView quiz structure in one UIAutomator snapshot, solves pure-text
questions in fast batches of 10 via `analyze_text_batch` (falling back to Vision only
for questions containing images), and scrolls smoothly to tap visible option nodes or
fill visible blank editors without fragile 0.14-screen pixel stitching.

Returns `None` whenever the UI tree is unavailable or does not expose sequential quiz
questions, allowing `quiz.py` to fall back seamlessly to the visual pixel engine.
"""

from __future__ import annotations

from io import BytesIO
import re

import numpy as np
from PIL import Image

from .ai import AnalysisResult, analyze_image, analyze_text_batch
from .chapter_manifest import TreeQuestion, build_manifest
from .control import Cancelled
from .device import AdbDisconnected, CourseError
from .ui_tree import UITreeProvider


BATCH_SIZE = 10
SUPPORTED_KINDS = {"单选题": "single", "多选题": "multiple", "判断题": "judge", "填空题": "blank"}


def _extract_group_candidates(questions: tuple[TreeQuestion, ...], heading: str | None) -> list[TreeQuestion]:
    """Return questions from the matching quiz group (even when a scrolled viewport only exposes a slice)."""
    from .quiz import _same_quiz_heading

    if not questions:
        return []
    groups: dict[int, list[TreeQuestion]] = {}
    for q in questions:
        groups.setdefault(q.quiz, []).append(q)
    if len(groups) == 1:
        chosen = next(iter(groups.values()))
    elif isinstance(heading, str) and heading.strip():
        matched = [qs for qs in groups.values() if qs and _same_quiz_heading(qs[0].heading, heading)]
        if len(matched) != 1:
            return []
        chosen = matched[0]
    else:
        return []
    return sorted(chosen, key=lambda q: q.number)


def _select_quiz_group(questions: tuple[TreeQuestion, ...], heading: str | None):
    """Pick the single quiz question group matching `heading` (or the sole group)."""
    chosen = _extract_group_candidates(questions, heading)
    if not chosen:
        return None
    numbers = [q.number for q in chosen]
    if numbers != list(range(1, len(chosen) + 1)):
        return None
    return chosen


def _expected_blank_count(q: TreeQuestion) -> int:
    if q.blank_nodes:
        return len(q.blank_nodes)
    # Fallback: count underscore blank runs in question text
    runs = re.findall(r"_{2,}|（\s*）|\(\s*\)", q.text)
    return max(1, len(runs)) if q.kind == "填空题" else 0


def _validate_answer(q: TreeQuestion, result: AnalysisResult) -> tuple[bool, str]:
    if result.needs_review:
        return False, "AI 标记该题需人工核对"
    if result.question_type.strip() != q.kind:
        return False, f"AI 题型（{result.question_type}）与界面题型（{q.kind}）不一致"
    if q.kind == "填空题":
        expected_n = _expected_blank_count(q)
        answers = tuple(item.strip() for item in result.answer)
        if (
            not expected_n
            or len(answers) != expected_n
            or not all(ans and len(ans) <= 500 and all(ch.isprintable() for ch in ans) for ans in answers)
        ):
            return False, f"填空答案数量（{len(answers)}）与空格数（{expected_n}）不符"
        return True, ""

    available_letters = tuple(letter for letter, _ in q.option_nodes) or tuple("ABCDEFGH"[: len(q.options)])
    if len(available_letters) < 2 or (q.kind == "判断题" and len(available_letters) != 2):
        return False, "未在控件树中读取到完整选项"
    ans_set = {item.strip().upper() for item in result.answer if item.strip()}
    if not ans_set or len(ans_set) != len(result.answer) or not ans_set.issubset(set(available_letters)):
        return False, "AI 答案不在可见选项字母范围内"
    if q.kind in {"单选题", "判断题"} and len(ans_set) != 1:
        return False, f"{q.kind}只能有 1 个答案"
    return True, ""


def _record_reference(progress, question_obj, result, issue) -> None:
    if progress.on_reference is not None:
        progress.on_reference(question_obj, result, issue)


def _select_live_questions(manifest, heading: str | None, valid_nums: set[int] | None = None) -> dict[int, TreeQuestion]:
    candidates = _extract_group_candidates(manifest.questions, heading)
    if candidates:
        return {q.number: q for q in candidates if valid_nums is None or q.number in valid_nums}
    groups = {q.quiz for q in manifest.questions}
    if len(groups) <= 1:
        return {q.number: q for q in manifest.questions if valid_nums is None or q.number in valid_nums}
    return {}


def _question_visible_in_snapshot(snapshot, frame_size: tuple[int, int], number: int, heading: str | None, package: str) -> bool:
    if snapshot is None:
        return False
    manifest = build_manifest(snapshot, package=package)
    live = _select_live_questions(manifest, heading, {number})
    q = live.get(number)
    if q is None:
        return False
    return any(
        0 <= idx < len(snapshot.nodes) and snapshot.box(snapshot.nodes[idx], frame_size) is not None
        for idx in q.nodes
    )


def _option_node_in_snapshot(snapshot, number: int, letter: str, heading: str | None, package: str):
    if snapshot is None:
        return None
    manifest = build_manifest(snapshot, package=package)
    live = _select_live_questions(manifest, heading, {number})
    q = live.get(number)
    if q is None:
        return None
    for opt_letter, idx in q.option_nodes:
        if opt_letter == letter and 0 <= idx < len(snapshot.nodes):
            return snapshot.nodes[idx]
    return None


def _solve_text_questions_in_batches(
    nav,
    questions: list[TreeQuestion],
    settings,
    progress,
    *,
    bank=None,
    use_ai: bool = True,
    bank_context: dict | None = None,
) -> None:
    """Solve all pure-text questions via Question Bank/OCS first, then AI chunks of BATCH_SIZE."""
    ctx = bank_context or {}
    to_solve: list[TreeQuestion] = []
    for q in questions:
        if q.kind not in SUPPORTED_KINDS:
            progress.issue(nav, q.number, f"题型「{q.kind}」暂不支持自动作答")
            continue
        if q.number in progress.answers or q.has_image:
            continue
        if q.kind != "填空题" and len(q.options) < 2:
            continue
        if bank is not None:
            avail_letters = tuple(letter for letter, _ in q.option_nodes) or tuple("ABCDEFGH"[: len(q.options)])
            bank_res, match = bank.resolve(
                stem=q.text,
                kind=q.kind,
                live_options=q.options,
                available_letters=avail_letters,
                expected_blanks=_expected_blank_count(q) if q.kind == "填空题" else 0,
                course_key=str(ctx.get("course_key") or ""),
                task_id=str(ctx.get("task_id") or ""),
                course_name=str(ctx.get("course_name") or ""),
                chapter=str(ctx.get("chapter") or ""),
                question_number=q.number,
            )
            if bank_res is not None:
                if bank_res.needs_review:
                    progress.answers[q.number] = bank_res
                    reason = (
                        "本地题库存在多条冲突答案，请人工确认"
                        if match.conflict
                        else f"本地题库近似命中（{match.similarity:.0%}），请人工确认"
                    )
                    progress.issue(nav, q.number, reason)
                else:
                    ok, reason = _validate_answer(q, bank_res)
                    if ok:
                        progress.answers[q.number] = bank_res
                        progress.issues.pop(q.number, None)
                        src_label = "OCS 题库" if match.source == "ocs" else "本地题库"
                        nav.report(f"第 {q.number} 题命中{src_label}：{'、'.join(bank_res.answer)}")
                    else:
                        progress.issue(nav, q.number, reason)
                continue
        to_solve.append(q)

    if not to_solve:
        return

    if not use_ai or settings is None:
        for q in to_solve:
            progress.issue(nav, q.number, "题库未命中且未启用 AI 解析")
        return

    nav.report(f"通过 UI 控件树读取到 {len(questions)} 道题，正在批量解析 {len(to_solve)} 道纯文本题…")
    fatal_error: str | None = None

    def _run_chunk(chunk: list[TreeQuestion]):
        nonlocal fatal_error
        nav.ready()
        payload = [
            {
                "number": q.number,
                "question_type": q.kind,
                "text": q.text,
                "options": list(q.options),
                "blank_count": _expected_blank_count(q) if q.kind == "填空题" else 0,
            }
            for q in chunk
        ]
        nav.report(f"正在批量解析第 {chunk[0].number}–{chunk[-1].number} 题（本批 {len(chunk)} 题）")
        try:
            return analyze_text_batch(settings, payload)
        except (Cancelled, AdbDisconnected):
            raise
        except CourseError as error:
            nav.check_cancelled()
            # Never bisect on auth/quota/rate-limit/network errors — doing so multiplies failed calls.
            if getattr(error, "splittable", True) is False:
                fatal_error = f"AI 解析失败（{error}）"
                for q in chunk:
                    progress.issue(nav, q.number, fatal_error)
                return {}
            if len(chunk) > 1:
                mid = len(chunk) // 2
                nav.report(f"第 {chunk[0].number}–{chunk[-1].number} 题批量解析异常（{error}），自动拆分重试")
                merged = {}
                merged.update(_run_chunk(chunk[:mid]))
                if fatal_error is not None:
                    for q in chunk[mid:]:
                        progress.issue(nav, q.number, fatal_error)
                    return merged
                merged.update(_run_chunk(chunk[mid:]))
                return merged
            progress.issue(nav, chunk[0].number, f"AI 解析失败（{error}）")
            return {}

    for start in range(0, len(to_solve), BATCH_SIZE):
        chunk = to_solve[start : start + BATCH_SIZE]
        if fatal_error is not None:
            for q in chunk:
                progress.issue(nav, q.number, fatal_error)
            continue
        results = _run_chunk(chunk)
        for q in chunk:
            res = results.get(q.number)
            if res is None:
                if q.number not in progress.issues:
                    progress.issue(nav, q.number, "AI 未返回该题答案")
                continue
            ok, reason = _validate_answer(q, res)
            if not ok:
                progress.issue(nav, q.number, reason)
                continue
            progress.answers[q.number] = res
            progress.issues.pop(q.number, None)


def _solve_visible_image_question(nav, frame: np.ndarray, snapshot, q: TreeQuestion, settings, progress,
                                  question_map: dict[int, object] | None = None) -> bool:
    """Fallback to Vision LLM for a single question that contains images/formulas once visible."""
    fh, fw = frame.shape[:2]
    boxes = [b for idx in q.nodes if 0 <= idx < len(snapshot.nodes) and (b := snapshot.box(snapshot.nodes[idx], (fw, fh))) is not None]
    if not boxes:
        return False
    x0 = max(0, min(b[0] for b in boxes) - 8)
    y0 = max(0, min(b[1] for b in boxes) - 8)
    x1 = min(fw, max(b[0] + b[2] for b in boxes) + 8)
    y1 = min(fh, max(b[1] + b[3] for b in boxes) + 8)
    if x1 - x0 < 60 or y1 - y0 < 40:
        return False
    crop = np.ascontiguousarray(frame[y0:y1, x0:x1])
    q_obj = question_map.get(q.number) if question_map else None
    if q_obj is not None:
        q_obj.image = crop
    img = Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1]))
    img.thumbnail((1920, 1920))
    buf = BytesIO()
    img.save(buf, format="PNG")
    nav.report(f"第 {q.number} 题含图片，使用视觉 AI 单独解析")
    try:
        res = analyze_image(settings, buf.getvalue(), quiz=True)
    except (Cancelled, AdbDisconnected):
        raise
    except CourseError as error:
        nav.check_cancelled()
        progress.issue(nav, q.number, f"含图题视觉解析失败（{error}）")
        if q_obj is not None:
            _record_reference(progress, q_obj, None, progress.issues.get(q.number))
        return False
    ok, reason = _validate_answer(q, res)
    if not ok:
        progress.issue(nav, q.number, reason)
        if q_obj is not None:
            _record_reference(progress, q_obj, res, reason)
        return False
    progress.answers[q.number] = res
    progress.issues.pop(q.number, None)
    if q_obj is not None:
        _record_reference(progress, q_obj, res, None)
    return True


def _option_is_selected(frame: np.ndarray, node, box: tuple[int, int, int, int]) -> bool:
    from .quiz import choices_in, selected_choice

    if getattr(node, "selected", False) or getattr(node, "checked", False):
        return True
    _, y, _, h = box
    fh = frame.shape[0]
    row_choices = list(choices_in(frame, max(0, y - 6), min(fh, y + h + 6)))
    if len(row_choices) == 1:
        return bool(row_choices[0].selected)
    # Fallback check near the left radio/checkbox circle of the option row
    cx = min(frame.shape[1] - 20, max(20, box[0] + round(frame.shape[1] * 0.045)))
    cy = min(fh - 20, max(20, y + h // 2))
    return selected_choice(frame, cx, cy)


def _tap_point_for_option(frame: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int]:
    from .quiz import choices_in

    x, y, w, h = box
    fh = frame.shape[0]
    row_choices = list(choices_in(frame, max(0, y - 6), min(fh, y + h + 6)))
    if len(row_choices) == 1:
        return row_choices[0].center
    return x + min(w // 2, round(frame.shape[1] * 0.12)), y + h // 2


def _footer_visible(nav, frame: np.ndarray, snapshot, body_top: int) -> bool:
    from .quiz import quiz_footer

    if quiz_footer(nav, frame) is not None:
        return True
    # When multiple inline quizzes share a FLOW page, rely on scoped visual footer matching
    # rather than matching a submit/save pair belonging to another quiz on the same page.
    if getattr(nav, "quiz_scope", None) is not None:
        return False
    if snapshot is None:
        return False
    fh, fw = frame.shape[:2]
    has_submit = has_save = False
    for node in snapshot.nodes:
        if not node.web or not node.visible:
            continue
        box = snapshot.box(node, (fw, fh))
        if box is None or box[1] < body_top or box[1] + box[3] > fh:
            continue
        if node.label == "提交":
            has_submit = True
        elif node.label == "保存":
            has_save = True
    return has_submit and has_save


def _snapshot_quiz(nav, scope: str):
    if hasattr(nav, "refresh_ui_tree"):
        return nav.refresh_ui_tree(force=True, container=scope)
    provider = getattr(nav, "ui_tree", None)
    if isinstance(provider, UITreeProvider):
        return provider.snapshot(scope, force=True)
    return None


def try_answer_quiz_via_tree(
    nav,
    frame,
    settings,
    *,
    progress,
    automatic=None,
    bank=None,
    use_ai: bool = True,
    post_action: str = "save_draft",
    reopen_after_save: bool = False,
    bank_context: dict | None = None,
):
    """Attempt UI-tree-first quiz solving & filling.

    Dynamically discovers questions as the viewport scrolls downward (so Android WebViews
    that only expose currently visible DOM nodes never stop after Question 1), queries the
    Local/OCS Question Bank before AI, and executes the requested `post_action`
    (`"none"`, `"save_draft"`, or `"submit"`) without entering an infinite save/reopen loop.
    """
    from .quiz import (
        Question,
        QuizReviewRequired,
        blank_fields,
        fill_answer,
        quiz_layout,
        quiz_status,
        same_quiz,
        save_quiz_draft,
        submit_quiz,
    )

    provider = getattr(nav, "ui_tree", None)
    if not isinstance(provider, UITreeProvider):
        return None

    package = getattr(nav, "app_package", "com.chaoxing.mobile")
    heading = getattr(nav, "quiz_heading", None)

    snapshot = _snapshot_quiz(nav, "quiz")
    if snapshot is None or snapshot.status != "available":
        return None

    if quiz_status(nav, frame, "quiz_finished"):
        return True, ()

    manifest = build_manifest(snapshot, package=package)
    initial_questions = _select_quiz_group(manifest.questions, heading)
    if not initial_questions:
        return None

    top, area = quiz_layout(nav, frame)
    reference = progress.reference if progress.reference is not None else frame
    progress.reference = reference

    discovered: dict[int, TreeQuestion] = {q.number: q for q in initial_questions}
    question_map: dict[int, Question] = {
        q.number: Question(q.number, SUPPORTED_KINDS.get(q.kind, "single"), None, (), (), 0)
        for q in initial_questions
    }
    recorded_refs: set[int] = set()

    def _sync_progress_questions() -> list[TreeQuestion]:
        ordered = [discovered[n] for n in sorted(discovered)]
        progress.questions = [question_map[q.number] for q in ordered]
        return ordered

    def _solve_and_record(batch: list[TreeQuestion]) -> None:
        if not batch:
            return
        _solve_text_questions_in_batches(
            nav, batch, settings, progress, bank=bank, use_ai=use_ai, bank_context=bank_context
        )
        for q in batch:
            if not q.has_image and q.number not in recorded_refs:
                _record_reference(
                    progress,
                    question_map[q.number],
                    progress.answers.get(q.number),
                    progress.issues.get(q.number),
                )
                recorded_refs.add(q.number)

    def _merge_snapshot(cur_snap) -> dict[int, TreeQuestion]:
        if cur_snap is None:
            return {}
        live_manifest = build_manifest(cur_snap, package=package)
        live_by_num = _select_live_questions(live_manifest, heading)
        newly_discovered: list[TreeQuestion] = []
        for num in sorted(live_by_num):
            lq = live_by_num[num]
            prev = discovered.get(num)
            if prev is None:
                discovered[num] = lq
                question_map[num] = Question(num, SUPPORTED_KINDS.get(lq.kind, "single"), None, (), (), 0)
                newly_discovered.append(lq)
            else:
                # Upgrade partial question entry when scrolling reveals full options or blanks
                more_opts = len(lq.options) > len(prev.options)
                more_blanks = len(lq.blank_nodes) > len(prev.blank_nodes)
                if more_opts or more_blanks or (lq.has_image and not prev.has_image):
                    discovered[num] = lq
                    if num not in progress.answers and not lq.has_image:
                        newly_discovered.append(lq)
        if newly_discovered:
            _sync_progress_questions()
            _solve_and_record(newly_discovered)
        return live_by_num

    # Step 1: Solve initially visible pure-text questions (Bank -> OCS -> AI).
    questions = _sync_progress_questions()
    _solve_and_record(questions)

    use_automatic = automatic is not None and automatic()
    if not use_automatic:
        for q in questions:
            if q.has_image and q.number not in progress.answers:
                if not use_ai or settings is None or not _solve_visible_image_question(
                    nav, frame, snapshot, q, settings, progress, question_map
                ):
                    if q.number not in progress.issues:
                        progress.issue(nav, q.number, "含图题未在当前屏完整显示，需滚动后视觉解析或人工核对")
                    _record_reference(progress, question_map[q.number], progress.answers.get(q.number), progress.issues.get(q.number))
            res = progress.answers.get(q.number)
            if res is not None:
                nav.report(f"第 {q.number} 题参考答案：{'、'.join(res.answer)}")
        unresolved = tuple(q.number for q in questions if q.number not in progress.answers)
        return False, unresolved

    # Step 2: Smooth viewport traversal discovering & filling ALL questions 1..N through the footer.
    filled_blanks: dict[int, set[int]] = {}
    tapped_choices: dict[int, set[str]] = {}
    max_steps = max(60, len(discovered) * 4)

    def _process_visible_viewport(cur_frame: np.ndarray, cur_snap) -> np.ndarray:
        fh, fw = cur_frame.shape[:2]
        safe_top = top + 16
        safe_bottom = fh - 36
        live_by_num = _merge_snapshot(cur_snap)
        total = len(discovered)

        for num in sorted(live_by_num):
            if num in progress.verified or num in progress.issues:
                continue
            if not automatic():
                raise QuizReviewRequired("自动填入已关闭，请在模拟器核对当前答案")
            lq = live_by_num[num]
            if lq.kind not in SUPPORTED_KINDS:
                continue

            if num not in progress.answers:
                if lq.has_image:
                    if not use_ai or settings is None:
                        progress.issue(nav, num, "含图题需要启用 AI 视觉解析或人工核对")
                        continue
                    if not _solve_visible_image_question(nav, cur_frame, cur_snap, lq, settings, progress, question_map):
                        continue
                else:
                    continue

            result = progress.answers.get(num)
            if result is None:
                continue

            # ── Fill-in-the-blank handling ──────────────────────────────
            if lq.kind == "填空题":
                answers = tuple(item.strip() for item in result.answer)
                done_set = filled_blanks.setdefault(num, set())
                for blank_idx, node_idx in lq.blank_nodes:
                    if blank_idx in done_set or blank_idx > len(answers) or not (0 <= node_idx < len(cur_snap.nodes)):
                        continue
                    node = cur_snap.nodes[node_idx]
                    box = cur_snap.box(node, (fw, fh))
                    if box is None:
                        continue
                    # If bound to "第N空:" label instead of editor node, locate blank box right beneath it.
                    if "ananas-editor-answer" not in node.resource_id and "EditText" not in node.class_name:
                        below_pts = list(blank_fields(cur_frame, box[1] + box[3], min(fh, box[1] + box[3] + round(fw * 0.38))))
                        if not below_pts:
                            continue
                        point = below_pts[0]
                    else:
                        point = (box[0] + box[2] // 2, box[1] + box[3] // 2)
                    if not (safe_top <= point[1] <= safe_bottom):
                        continue
                    nav.report(f"正在回填第 {num} 题第 {blank_idx} 空（已核实 {len(progress.verified)}/{total} 题）")
                    updated, reason, _shift = fill_answer(
                        nav, cur_frame, reference, area, point, answers[blank_idx - 1],
                        enabled=automatic, verify_existing=True,
                    )
                    cur_frame = updated
                    if reason is not None:
                        progress.issue(nav, num, f"第 {blank_idx} 空：{reason}")
                        break
                    done_set.add(blank_idx)
                    progress.dirty = True
                if num not in progress.issues and len(done_set) >= len(answers):
                    progress.verify(nav, num)
                continue

            # ── Choice question handling (single / multiple / judge) ────
            expected = {item.strip().upper() for item in result.answer}
            visible_opts: dict[str, tuple[object, tuple[int, int, int, int]]] = {}
            currently_selected: set[str] = set()
            for letter, node_idx in lq.option_nodes:
                if not (0 <= node_idx < len(cur_snap.nodes)):
                    continue
                node = cur_snap.nodes[node_idx]
                if getattr(node, "selected", False) or getattr(node, "checked", False):
                    currently_selected.add(letter)
                box = cur_snap.box(node, (fw, fh))
                if box is None:
                    continue
                cy = box[1] + box[3] / 2
                if safe_top <= cy <= safe_bottom:
                    visible_opts[letter] = (node, box)
                    if _option_is_selected(cur_frame, node, box):
                        currently_selected.add(letter)

            # Check for existing conflicting selections (including off-screen tree nodes).
            unexpected_selected = currently_selected - expected
            if unexpected_selected:
                progress.existing_choices[num] = frozenset(currently_selected)
                progress.issue(nav, num, "已有选择与参考答案不一致，已保留原选择")
                continue

            done_choices = tapped_choices.setdefault(num, set())
            done_choices.update(currently_selected & expected)
            to_tap = [letter for letter in sorted(expected - done_choices) if letter in visible_opts]
            if not to_tap:
                if done_choices >= expected:
                    progress.verify(nav, num)
                continue

            failed = False
            for letter in to_tap:
                node, box = visible_opts[letter]
                tap_pt = _tap_point_for_option(cur_frame, box)
                nav.report(f"正在回填第 {num} 题选项 {letter}（已核实 {len(progress.verified)}/{total} 题）")
                nav.click(tap_pt)
                nav.pause(0.28)
                updated = nav.capture()
                if not same_quiz(nav, reference, updated):
                    raise QuizReviewRequired(f"第 {num} 题点击后无法确认仍在原测验页面")
                cur_frame = updated
                progress.dirty = True
                selected_ok = _option_is_selected(cur_frame, node, box)
                if not selected_ok:
                    check_snap = _snapshot_quiz(nav, "quiz")
                    refreshed = _option_node_in_snapshot(check_snap, num, letter, heading, package)
                    selected_ok = bool(refreshed is not None and (refreshed.selected or refreshed.checked))
                if not selected_ok:
                    nav.click(tap_pt)
                    nav.pause(0.30)
                    retry_frame = nav.capture()
                    if not same_quiz(nav, reference, retry_frame):
                        raise QuizReviewRequired(f"第 {num} 题重试点击后无法确认仍在原测验页面")
                    cur_frame = retry_frame
                    selected_ok = _option_is_selected(cur_frame, node, box)
                    if not selected_ok:
                        check_snap = _snapshot_quiz(nav, "quiz")
                        refreshed = _option_node_in_snapshot(check_snap, num, letter, heading, package)
                        selected_ok = bool(refreshed is not None and (refreshed.selected or refreshed.checked))
                if not selected_ok:
                    progress.issue(nav, num, f"点击选项 {letter} 后未能核实选中状态")
                    failed = True
                    break
                done_choices.add(letter)
            if not failed and done_choices >= expected:
                progress.verify(nav, num)
        return cur_frame

    def _sweep(cur_frame: np.ndarray, cur_snap, *, down: bool, stop_when_all_done: bool = False):
        stationary = 0
        steps = 0
        while steps < max(max_steps, len(discovered) * 4):
            steps += 1
            nav.check_cancelled()
            if not same_quiz(nav, reference, cur_frame):
                raise QuizReviewRequired("测验滚动期间离开了原测验页面")
            if cur_snap is not None:
                cur_frame = _process_visible_viewport(cur_frame, cur_snap)
            pending_nums = [
                n for n in sorted(discovered)
                if n not in progress.verified and n not in progress.issues
            ]
            at_footer = _footer_visible(nav, cur_frame, cur_snap, top)
            if stop_when_all_done and not pending_nums:
                return cur_frame, cur_snap, at_footer
            if down and at_footer:
                return cur_frame, cur_snap, True

            start_y, end_y = (0.82, 0.34) if down else (0.34, 0.82)
            after = nav.scroll(cur_frame, start=start_y, end=end_y, settle=0.50)
            if not same_quiz(nav, reference, after):
                raise QuizReviewRequired("测验滚动期间离开了原测验页面")
            if nav.same_list(cur_frame, after, area):
                stationary += 1
                if stationary >= 2:
                    cur_snap = _snapshot_quiz(nav, "quiz")
                    if cur_snap is not None:
                        cur_frame = _process_visible_viewport(after, cur_snap)
                    return cur_frame, cur_snap, _footer_visible(nav, cur_frame, cur_snap, top)
            else:
                stationary = 0
            cur_frame = after
            cur_snap = _snapshot_quiz(nav, "quiz")
        return cur_frame, cur_snap, _footer_visible(nav, cur_frame, cur_snap, top)

    # First ensure we are near the top of the quiz if question 1 isn't visible yet.
    cur_frame, cur_snap = frame, snapshot
    fh, fw = cur_frame.shape[:2]
    q1_num = min(discovered)
    q1_visible = _question_visible_in_snapshot(cur_snap, (fw, fh), q1_num, heading, package)
    if not q1_visible:
        for _ in range(max_steps // 2):
            after = nav.scroll(cur_frame, start=0.30, end=0.84, settle=0.45)
            if nav.same_list(cur_frame, after, area):
                break
            cur_frame = after
            cur_snap = _snapshot_quiz(nav, "quiz") or cur_snap
            if _question_visible_in_snapshot(cur_snap, (fw, fh), q1_num, heading, package):
                break

    # Primary smooth downward sweep covering ALL questions 1..N through the footer.
    cur_frame, cur_snap, at_footer = _sweep(cur_frame, cur_snap, down=True)

    # If any questions were clipped across a swipe fold, do one targeted upward sweep to catch them.
    questions = _sync_progress_questions()
    missed = [q.number for q in questions if q.number not in progress.verified and q.number not in progress.issues]
    if missed:
        nav.report(f"向下扫描结束，回扫补齐未触及的 {len(missed)} 道题：{missed[:8]}")
        cur_frame, cur_snap, _ = _sweep(cur_frame, cur_snap, down=False, stop_when_all_done=True)
        questions = _sync_progress_questions()
        if not any(q.number not in progress.verified and q.number not in progress.issues for q in questions):
            cur_frame, cur_snap, at_footer = _sweep(cur_frame, cur_snap, down=True)

    def _scroll_to_footer(c_frame, c_snap, is_footer):
        if is_footer:
            return c_frame, c_snap, True
        for _ in range(12):
            if _footer_visible(nav, c_frame, c_snap, top):
                return c_frame, c_snap, True
            nxt = nav.scroll(c_frame, start=0.82, end=0.38, settle=0.45)
            if nav.same_list(c_frame, nxt, area):
                break
            c_frame = nxt
            c_snap = _snapshot_quiz(nav, "quiz")
            if c_snap is not None:
                c_frame = _process_visible_viewport(c_frame, c_snap)
        return c_frame, c_snap, _footer_visible(nav, c_frame, c_snap, top)

    questions = _sync_progress_questions()
    total = len(questions)
    q_num_set = {q.number for q in questions}
    unresolved = tuple(q.number for q in questions if q.number not in progress.verified)

    if not unresolved:
        cur_frame, cur_snap, at_footer = _scroll_to_footer(cur_frame, cur_snap, at_footer)
        # Re-check after scrolling to footer in case footer viewport exposed an additional question!
        questions = _sync_progress_questions()
        total = len(questions)
        q_num_set = {q.number for q in questions}
        unresolved = tuple(q.number for q in questions if q.number not in progress.verified)

    if not unresolved:
        if post_action != "none" and not at_footer:
            raise QuizReviewRequired("所有题目已核实，但未能滚动到测验底部的保存和提交按钮")

        # Refresh snapshot after the last viewport's taps/fills before whole-quiz verification.
        cur_snap = _snapshot_quiz(nav, "quiz") or cur_snap

        # Re-verify choice states against the fresh UI tree snapshot when selection flags are exposed.
        if cur_snap is not None:
            verify_manifest = build_manifest(cur_snap, package=package)
            verify_live = _select_live_questions(verify_manifest, heading, q_num_set)
            any_tree_flags = any(
                0 <= idx < len(cur_snap.nodes) and (cur_snap.nodes[idx].selected or cur_snap.nodes[idx].checked)
                for lq in verify_live.values()
                for _, idx in lq.option_nodes
            )
            if any_tree_flags:
                regressed = []
                for q in questions:
                    if q.kind == "填空题":
                        continue
                    lq = verify_live.get(q.number)
                    res = progress.answers.get(q.number)
                    if lq is None or res is None:
                        continue
                    expected_set = {item.strip().upper() for item in res.answer}
                    actual_set = {
                        letter for letter, idx in lq.option_nodes
                        if 0 <= idx < len(cur_snap.nodes)
                        and (cur_snap.nodes[idx].selected or cur_snap.nodes[idx].checked)
                    }
                    if actual_set != expected_set:
                        progress.verified.discard(q.number)
                        progress.issue(nav, q.number, "提交前控件树复核发现选择状态与预期不一致")
                        regressed.append(q.number)
                if regressed:
                    return False, tuple(regressed)

        if post_action == "submit":
            submit_quiz(nav, reference, verify_finished=True)
            progress.dirty = False
            progress.checkpoint = None
            nav.report(f"整卷 {total} 题已全部自动填写并提交完成")
            return True, ()

        if post_action == "save_draft" and progress.dirty and hasattr(nav, "tap"):
            save_quiz_draft(nav, reference)
            progress.dirty = False
            if reopen_after_save:
                reopen = getattr(nav, "reopen_current_quiz", None)
                if reopen is not None:
                    cur_frame = reopen()
                elif (
                    getattr(nav, "active_chapter", None) is not None
                    and hasattr(nav, "return_to_chapters")
                    and hasattr(nav, "find_chapter")
                    and hasattr(nav, "load_chapter")
                    and hasattr(nav, "show_quiz")
                ):
                    chapter = nav.find_chapter(nav.return_to_chapters(), nav.active_chapter, pending_only=False)
                    cur_frame = nav.show_quiz(nav.load_chapter(chapter))
                else:
                    cur_frame = nav.capture()
                if not same_quiz(nav, reference, cur_frame):
                    raise QuizReviewRequired("保存后未能重新确认原测验")
                cur_snap = _snapshot_quiz(nav, "quiz")
                at_footer = _footer_visible(nav, cur_frame, cur_snap, top)
                cur_frame, cur_snap, at_footer = _scroll_to_footer(cur_frame, cur_snap, at_footer)
                if not at_footer:
                    raise QuizReviewRequired("保存草稿后未能返回测验底部按钮")
            else:
                cur_frame = nav.capture()

        progress.verified_footer = cur_frame
        progress.checkpoint = None
        nav.report(f"整卷 {total} 题已全部通过 UI 控件树核实完成")
    return False, unresolved
