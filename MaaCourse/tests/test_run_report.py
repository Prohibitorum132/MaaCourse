import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
from unittest import TestCase

from maacourse.environment import Check, EnvironmentReport
from maacourse.progress import ProgressHistory
from maacourse.report import build_run_report
from maacourse.tasks import TaskStore


class RunReportTests(TestCase):
    def test_build_run_report_groups_all_five_categories_and_exports_markdown_with_relative_paths(self):
        with TemporaryDirectory() as directory:
            runtime = Path(directory)
            store = TaskStore(runtime / "tasks.sqlite3")
            history = ProgressHistory(runtime / "learning.sqlite3")

            task_id = store.enqueue(adb=None, serial="emu-1")
            task = store.get(task_id)

            # 1. Environment report with ok + warn
            env = EnvironmentReport(
                checks=(
                    Check("aspect", "ok", "竖屏正常", "720x1280"),
                    Check("font_scale", "warn", "字体缩放为 1.2", "1.2"),
                ),
                captured_at=time(),
            )
            store.save_environment(task_id, env)

            # 2. Locator fallback diagnostic
            store.add_diagnostic(task_id, "recovery", json.dumps({
                "event": "locator_fallback",
                "stage": "entry",
                "reason": "同屏匹配到 2 个同名课程",
                "course": task["course_name"],
            }, ensure_ascii=False))

            # 3. Failure screenshot + skipped course state
            failures_dir = runtime / "failures"
            failures_dir.mkdir(parents=True, exist_ok=True)
            shot = failures_dir / f"{task_id}-abc.png"
            shot.write_bytes(b"\x89PNG\r\n\x1a\n")
            store.add_diagnostic(task_id, "snapshot", shot.name)
            store.update(task_id, "skipped", "课程级恢复失败，已跳过", skip_reason="入口未匹配")

            # 4. Skipped chapter + review content block + review task
            history.add(task_id, "emu-1", task["course_name"], "1.1", "chapter_skipped", "章节 1.1 失败")
            history.records.save_content(
                "emu-1", task["course_path"], "2.1", "block-1", "embedded", "课件.pptx", "needs_review", "需人工核对"
            )
            history.records.mark_needs_review("emu-1", task["course_name"], "2.1", "quiz", "测验题待核对", run_id=task_id)

            report = build_run_report(store, history, run_ids=[task_id], title="测试运行报告")
            self.assertFalse(report.is_empty())
            self.assertEqual(len(report.skipped_courses), 1)
            self.assertEqual(report.skipped_courses[0].reason, "入口未匹配")
            self.assertEqual(report.skipped_courses[0].screenshot, shot)
            self.assertEqual(len(report.skipped_chapters), 1)
            self.assertEqual(report.skipped_chapters[0].chapter, "1.1")
            self.assertEqual(len(report.review_blocks), 2)
            self.assertEqual(len(report.locator_fallbacks), 1)
            self.assertIn("课程名或别名", report.locator_fallbacks[0].suggestion)
            self.assertEqual(len(report.environment_warnings), 1)
            self.assertEqual(report.environment_warnings[0].key, "font_scale")

            export_path = runtime / "reports" / "summary.md"
            report.export_markdown(export_path)
            markdown = export_path.read_text(encoding="utf-8")
            self.assertIn("# 测试运行报告", markdown)
            self.assertIn(f"../failures/{shot.name}", markdown)
            self.assertIn("入口未匹配", markdown)
            self.assertIn("章节 `1.1`", markdown)
            self.assertIn("`font_scale`", markdown)
            self.assertIn("课程名或别名", markdown)
