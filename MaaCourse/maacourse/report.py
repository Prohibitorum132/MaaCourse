"""Aggregated run report builder and Markdown exporter."""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
from sqlite3 import connect


@dataclass(frozen=True)
class SkippedCourseItem:
    task_id: str
    course_name: str
    reason: str
    screenshot: Path | None = None
    finished_at: float | None = None


@dataclass(frozen=True)
class SkippedChapterItem:
    run_id: str
    course_name: str
    chapter: str
    reason: str
    utc: str = ""


@dataclass(frozen=True)
class ReviewBlockItem:
    course_name: str
    chapter: str
    kind: str
    label: str
    reason: str


@dataclass(frozen=True)
class LocatorFallbackItem:
    task_id: str
    course_name: str
    stage: str
    reason: str
    suggestion: str
    at: float | None = None


@dataclass(frozen=True)
class EnvironmentWarningItem:
    task_id: str
    course_name: str
    key: str
    level: str
    message: str


def _fallback_suggestion(stage: str) -> str:
    if stage == "entry":
        return "建议检查课程名或别名，或补充课程入口备用样本"
    if stage == "title":
        return "建议检查课程标题别名，或补充课程标题备用样本"
    if stage == "chapter":
        return "建议补充对应章节的备用样本"
    return "建议检查课程配置并补充备用样本"


@dataclass(frozen=True)
class RunReport:
    title: str
    task_ids: tuple[str, ...]
    skipped_courses: tuple[SkippedCourseItem, ...]
    skipped_chapters: tuple[SkippedChapterItem, ...]
    review_blocks: tuple[ReviewBlockItem, ...]
    locator_fallbacks: tuple[LocatorFallbackItem, ...]
    environment_warnings: tuple[EnvironmentWarningItem, ...]
    bank_summary: dict[str, int] | None = None

    def is_empty(self) -> bool:
        return not any((
            self.skipped_courses,
            self.skipped_chapters,
            self.review_blocks,
            self.locator_fallbacks,
            self.environment_warnings,
        ))

    def to_markdown(self, *, base_dir: Path | None = None) -> str:
        lines = [f"# {self.title}", ""]
        lines.append(f"- 覆盖任务数：{len(self.task_ids)}")
        lines.append(f"- 已跳过课程：{len(self.skipped_courses)}")
        lines.append(f"- 已跳过章节：{len(self.skipped_chapters)}")
        lines.append(f"- 待核对内容块：{len(self.review_blocks)}")
        lines.append(f"- 识别降级记录：{len(self.locator_fallbacks)}")
        lines.append(f"- 环境自检告警：{len(self.environment_warnings)}")
        if self.bank_summary and self.bank_summary.get("total", 0) > 0:
            bs = self.bank_summary
            hits = bs.get("local_hits", 0) + bs.get("ocs_hits", 0)
            lines.append(
                f"- 题库命中：{hits}/{bs['total']}（本地 {bs.get('local_hits', 0)} · OCS {bs.get('ocs_hits', 0)} · 冲突 {bs.get('conflicts', 0)} · 未命中 {bs.get('misses', 0)}）"
            )
        lines.append("")

        lines.append("## 1. 已跳过的课程")
        if self.skipped_courses:
            for item in self.skipped_courses:
                lines.append(f"- **{item.course_name}**（任务 `{item.task_id[:8]}`）：{item.reason}")
                if item.screenshot is not None:
                    rel = _relative_image_path(item.screenshot, base_dir)
                    lines.append(f"  - 截图：![{item.course_name}]({rel})")
        else:
            lines.append("- 无")
        lines.append("")

        lines.append("## 2. 已跳过的章节")
        if self.skipped_chapters:
            for item in self.skipped_chapters:
                lines.append(f"- **{item.course_name}** · 章节 `{item.chapter}`：{item.reason}")
        else:
            lines.append("- 无")
        lines.append("")

        lines.append("## 3. 待核对的内容块")
        if self.review_blocks:
            for item in self.review_blocks:
                label = f"（{item.label}）" if item.label else ""
                lines.append(f"- **{item.course_name}** · 章节 `{item.chapter}` · {item.kind}{label}：{item.reason}")
        else:
            lines.append("- 无")
        lines.append("")

        lines.append("## 4. 识别降级记录")
        if self.locator_fallbacks:
            for item in self.locator_fallbacks:
                lines.append(
                    f"- **{item.course_name}** · 阶段 `{item.stage}`：{item.reason}（{item.suggestion}）"
                )
        else:
            lines.append("- 无")
        lines.append("")

        lines.append("## 5. 环境自检警告")
        if self.environment_warnings:
            for item in self.environment_warnings:
                lines.append(f"- **{item.course_name}** · [{item.level}] `{item.key}`：{item.message}")
        else:
            lines.append("- 无")
        lines.append("")
        return "\n".join(lines)

    def export_markdown(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        content = self.to_markdown(base_dir=target.parent)
        target.write_text(content, encoding="utf-8")
        return target


def _relative_image_path(image_path: Path, base_dir: Path | None) -> str:
    if base_dir is None:
        return image_path.as_posix()
    try:
        rel = os.path.relpath(image_path.resolve(), base_dir.resolve())
        return Path(rel).as_posix()
    except ValueError:
        return image_path.as_posix()


def build_run_report(
    task_store,
    history=None,
    *,
    run_ids: list[str] | tuple[str, ...] | None = None,
    since: float | None = None,
    until: float | None = None,
    title: str | None = None,
) -> RunReport:
    """Aggregate run report from TaskStore and ProgressHistory by run_ids or time window."""
    failures_dir = task_store.path.parent / "failures"

    with closing(task_store.connection()) as db:
        if run_ids is not None:
            ids = list(dict.fromkeys(run_ids))
            if not ids:
                tasks = []
            else:
                placeholders = ",".join("?" for _ in ids)
                tasks = db.execute(
                    f"SELECT * FROM tasks WHERE id IN ({placeholders}) ORDER BY created DESC",
                    ids,
                ).fetchall()
        else:
            clauses = []
            params = []
            if since is not None:
                clauses.append("created >= ?")
                params.append(since)
            if until is not None:
                clauses.append("created <= ?")
                params.append(until)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            tasks = db.execute(f"SELECT * FROM tasks {where} ORDER BY created DESC LIMIT 100", params).fetchall()

        task_ids = tuple(row["id"] for row in tasks)
        task_map = {row["id"]: row for row in tasks}

        skipped_courses: list[SkippedCourseItem] = []
        locator_fallbacks: list[LocatorFallbackItem] = []
        environment_warnings: list[EnvironmentWarningItem] = []

        for row in tasks:
            task_id = row["id"]
            course_name = row["course_name"]
            if row["state"] == "skipped":
                snap_row = db.execute(
                    "SELECT detail FROM task_events WHERE task_id=? AND kind='snapshot' ORDER BY id DESC LIMIT 1",
                    (task_id,),
                ).fetchone()
                screenshot = None
                if snap_row:
                    candidate = failures_dir / f"{Path(snap_row['detail']).stem}.png"
                    if candidate.is_file():
                        screenshot = candidate
                reason = row["skip_reason"] or row["detail"] or "课程已跳过"
                skipped_courses.append(SkippedCourseItem(task_id, course_name, reason, screenshot, row["finished"]))

            env_raw = row["environment"] if "environment" in row.keys() else None
            if env_raw:
                try:
                    env_data = json.loads(env_raw)
                except ValueError:
                    env_data = None
                if isinstance(env_data, dict):
                    for check in env_data.get("checks", ()):
                        if isinstance(check, dict) and check.get("level") in {"warn", "block"}:
                            environment_warnings.append(EnvironmentWarningItem(
                                task_id=task_id,
                                course_name=course_name,
                                key=str(check.get("key", "")),
                                level=str(check.get("level", "warn")),
                                message=str(check.get("message", "")),
                            ))

            for event in db.execute(
                "SELECT at, detail FROM task_events WHERE task_id=? AND kind='recovery' ORDER BY id",
                (task_id,),
            ).fetchall():
                try:
                    payload = json.loads(event["detail"])
                except ValueError:
                    continue
                if isinstance(payload, dict) and payload.get("event") == "locator_fallback":
                    stage = str(payload.get("stage", ""))
                    reason = str(payload.get("reason", ""))
                    locator_fallbacks.append(LocatorFallbackItem(
                        task_id=task_id,
                        course_name=str(payload.get("course") or course_name),
                        stage=stage,
                        reason=reason,
                        suggestion=_fallback_suggestion(stage),
                        at=event["at"],
                    ))

    skipped_chapters: list[SkippedChapterItem] = []
    review_blocks: list[ReviewBlockItem] = []

    if history is not None and task_ids:
        placeholders = ",".join("?" for _ in task_ids)
        with closing(connect(history.path)) as db:
            # Skipped chapters from learning_event
            for run_id, course, chapter, message, utc in db.execute(
                f"""SELECT run_id, course, chapter, message, utc
                    FROM learning_event
                    WHERE run_id IN ({placeholders}) AND state='chapter_skipped'
                    ORDER BY id""",
                task_ids,
            ).fetchall():
                skipped_chapters.append(SkippedChapterItem(
                    run_id=run_id,
                    course_name=course,
                    chapter=chapter or "",
                    reason=message,
                    utc=utc or "",
                ))

            # Review tasks from chapter_task tied to these runs
            for course, chapter, task_type, reason in db.execute(
                f"""SELECT course, chapter, task_type, review_reason
                    FROM chapter_task
                    WHERE run_id IN ({placeholders}) AND review_reason IS NOT NULL
                    ORDER BY course, chapter, task_type""",
                task_ids,
            ).fetchall():
                review_blocks.append(ReviewBlockItem(
                    course_name=course,
                    chapter=chapter,
                    kind=task_type,
                    label="",
                    reason=reason,
                ))

            # Content blocks marked needs_review for courses/devices touched by these runs
            course_keys = {(row["serial"], row["course_path"]): row["course_name"] for row in tasks}
            seen_blocks = set()
            for (serial, course_path), course_name in course_keys.items():
                for chapter, kind, label, evidence in db.execute(
                    """SELECT chapter, kind, label, evidence FROM chapter_content
                       WHERE device=? AND course_key=? AND status='needs_review'
                         AND (kind != 'unknown' OR scan_id IN (SELECT scan_id FROM chapter_scan))
                       ORDER BY chapter, ordinal""",
                    (serial, course_path),
                ).fetchall():
                    key = (course_name, chapter, kind, label, evidence)
                    if key not in seen_blocks:
                        seen_blocks.add(key)
                        review_blocks.append(ReviewBlockItem(
                            course_name=course_name,
                            chapter=chapter,
                            kind=kind,
                            label=label or "",
                            reason=evidence or "待人工核对",
                        ))

    bank_summary = None
    bank_db = task_store.path.parent / "question_bank.sqlite3"
    if bank_db.is_file() and task_ids:
        try:
            from .question_bank import QuestionBankStore
            summary = QuestionBankStore(bank_db).task_bank_summary(task_ids)
            if summary.get("total", 0) > 0:
                bank_summary = summary
        except (OSError, Exception):
            bank_summary = None

    report_title = title or f"运行报告（{datetime.now().strftime('%Y-%m-%d %H:%M')}）"
    return RunReport(
        title=report_title,
        task_ids=task_ids,
        skipped_courses=tuple(skipped_courses),
        skipped_chapters=tuple(skipped_chapters),
        review_blocks=tuple(review_blocks),
        locator_fallbacks=tuple(locator_fallbacks),
        environment_warnings=tuple(environment_warnings),
        bank_summary=bank_summary,
    )
