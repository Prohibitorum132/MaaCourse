"""Dialog displaying the grouped run report with Markdown export."""

from datetime import datetime
from sqlite3 import Error as DatabaseError
from time import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QHeaderView, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
)

from maacourse.report import build_run_report
from maacourse.scan_recorder import export_recordings_zip

from ..widgets import ComboBox, button, heading, text


class RunReportDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.report = None
        self.setWindowTitle("本次运行报告 · MaaCourse")
        self.resize(840, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.addLayout(heading("本次运行报告", "汇总已跳过课程、跳过章节、待核对内容块、识别降级与环境警告。"))

        toolbar = QHBoxLayout()
        self.scope = ComboBox()
        self.scope.addItem("最近 24 小时", ("window", 86400))
        self.scope.addItem("最近 7 天", ("window", 7 * 86400))
        self.scope.addItem("最近一次任务", ("latest", None))
        if window.tasks is not None:
            try:
                rows = window.tasks.store.recent()[:20]
            except (OSError, DatabaseError):
                rows = ()
            for row in rows:
                stamp = datetime.fromtimestamp(row["created"]).strftime("%m-%d %H:%M")
                self.scope.addItem(f"任务 · {stamp} · {row['course_name']}", ("task", row["id"]))
        self.scope.currentIndexChanged.connect(self.reload)
        toolbar.addWidget(self.scope, 1)
        toolbar.addWidget(button("刷新", self.reload))
        layout.addLayout(toolbar)

        self.summary = text("", "muted", wrap=True)
        layout.addWidget(self.summary)

        self.tree = QTreeWidget()
        self.tree.setAlternatingRowColors(True)
        self.tree.setHeaderLabels(["分组 / 课程", "位置 / 阶段", "详情与建议"])
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.tree.setColumnWidth(0, 210)
        self.tree.setColumnWidth(1, 140)
        self.tree.currentItemChanged.connect(self.update_buttons)
        layout.addWidget(self.tree, 1)

        footer = QHBoxLayout()
        self.notice = text("", "muted", wrap=True)
        footer.addWidget(self.notice, 1)
        self.preview_btn = button("查看截图", self.preview_screenshot)
        self.preview_btn.setEnabled(False)
        footer.addWidget(self.preview_btn)
        footer.addWidget(button("导出录像…", self.export_recordings))
        footer.addWidget(button("导出 Markdown…", self.export_markdown, "primary"))
        footer.addWidget(button("关闭", self.accept))
        layout.addLayout(footer)

        self.reload()

    def reload(self):
        self.tree.clear()
        if self.window.tasks is None:
            self.summary.setText("任务引擎不可用，无法读取运行报告。")
            return
        kind, value = self.scope.currentData()
        store = self.window.tasks.store
        history = self.window.history
        try:
            if kind == "window":
                self.report = build_run_report(store, history, since=time() - value, title=f"运行报告 · {self.scope.currentText()}")
            elif kind == "latest":
                interested = self.window.tasks.interested()
                if not interested:
                    recent = store.recent()
                    interested = recent[0]["id"] if recent else None
                ids = [interested] if interested else []
                self.report = build_run_report(store, history, run_ids=ids, title="本次运行报告")
            else:
                self.report = build_run_report(store, history, run_ids=[value], title=f"运行报告 · {self.scope.currentText()}")
        except (OSError, DatabaseError) as error:
            self.report = None
            self.summary.setText(f"读取运行报告失败：{error}")
            self.update_buttons()
            return

        r = self.report
        bank_text = ""
        if r.bank_summary and r.bank_summary.get("total", 0) > 0:
            bs = r.bank_summary
            hits = bs.get("local_hits", 0) + bs.get("ocs_hits", 0)
            bank_text = (
                f" · 题库命中 {hits}/{bs['total']}"
                f"（本地 {bs.get('local_hits', 0)}/OCS {bs.get('ocs_hits', 0)}/冲突 {bs.get('conflicts', 0)}/未命中 {bs.get('misses', 0)}）"
            )
        self.summary.setText(
            f"覆盖任务 {len(r.task_ids)} 项 · 跳过课程 {len(r.skipped_courses)} · 跳过章节 {len(r.skipped_chapters)}"
            f" · 待核对块 {len(r.review_blocks)} · 识别降级 {len(r.locator_fallbacks)} · 环境警告 {len(r.environment_warnings)}{bank_text}"
        )

        self._add_group(
            f"1. 已跳过的课程（{len(r.skipped_courses)}）",
            [
                (item.course_name, f"任务 {item.task_id[:8]}", item.reason, item.screenshot)
                for item in r.skipped_courses
            ],
        )
        self._add_group(
            f"2. 已跳过的章节（{len(r.skipped_chapters)}）",
            [
                (item.course_name, f"章节 {item.chapter}", item.reason, None)
                for item in r.skipped_chapters
            ],
        )
        self._add_group(
            f"3. 待核对的内容块（{len(r.review_blocks)}）",
            [
                (item.course_name, f"章节 {item.chapter} · {item.kind}",
                 f"{item.label}：{item.reason}" if item.label else item.reason, None)
                for item in r.review_blocks
            ],
        )
        self._add_group(
            f"4. 识别降级记录（{len(r.locator_fallbacks)}）",
            [
                (item.course_name, item.stage, f"{item.reason}（{item.suggestion}）", None)
                for item in r.locator_fallbacks
            ],
        )
        self._add_group(
            f"5. 环境自检警告（{len(r.environment_warnings)}）",
            [
                (item.course_name, f"[{item.level}] {item.key}", item.message, None)
                for item in r.environment_warnings
            ],
        )
        self.tree.expandAll()
        self.update_buttons()

    def _add_group(self, title, rows):
        parent = QTreeWidgetItem([title, "", ""])
        self.tree.addTopLevelItem(parent)
        if not rows:
            empty = QTreeWidgetItem(["（无）", "", ""])
            parent.addChild(empty)
            return
        for col0, col1, col2, screenshot in rows:
            child = QTreeWidgetItem([col0, col1, col2])
            if screenshot is not None:
                child.setData(0, Qt.ItemDataRole.UserRole, screenshot)
            parent.addChild(child)

    def update_buttons(self):
        item = self.tree.currentItem()
        screenshot = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        self.preview_btn.setEnabled(bool(screenshot))

    def preview_screenshot(self):
        item = self.tree.currentItem()
        screenshot = item.data(0, Qt.ItemDataRole.UserRole) if item is not None else None
        if screenshot is not None:
            self.window.preview_file(screenshot)

    def export_recordings(self):
        if self.window.tasks is None:
            return
        recordings_root = self.window.tasks.store.path.parent / "recordings"
        if not recordings_root.is_dir() or not any(recordings_root.iterdir()):
            self.notice.setText("本地暂无已保存的扫描录像。")
            return
        source = recordings_root
        if self.report is not None and len(self.report.task_ids) == 1:
            candidate = recordings_root / self.report.task_ids[0]
            if candidate.is_dir():
                source = candidate
        default_name = f"recordings-{datetime.now().strftime('%Y%m%d-%H%M')}.zip"
        path, _ = QFileDialog.getSaveFileName(self, "导出扫描录像", default_name, "压缩包 (*.zip)")
        if not path:
            return
        jobs = getattr(self.window, "jobs", None)
        if jobs is not None:
            if not jobs.submit(
                "export",
                lambda: export_recordings_zip(source, path),
                lambda saved: self.notice.setText(f"已导出扫描录像：{saved}"),
                lambda error: self.notice.setText(f"导出录像失败（{error}）"),
                owner=self,
            ):
                self.notice.setText("已有导出任务正在进行，请稍候。")
                return
            self.notice.setText("正在后台打包扫描录像…")
            return
        try:
            saved = export_recordings_zip(source, path)
            self.notice.setText(f"已导出扫描录像：{saved}")
        except OSError as error:
            self.notice.setText(f"导出录像失败（{error}）")

    def export_markdown(self):
        if self.report is None:
            return
        default_name = f"run-report-{datetime.now().strftime('%Y%m%d-%H%M')}.md"
        path, _ = QFileDialog.getSaveFileName(self, "导出运行报告", default_name, "Markdown 文件 (*.md)")
        if not path:
            return
        try:
            saved = self.report.export_markdown(path)
            self.notice.setText(f"已导出运行报告：{saved}")
        except OSError as error:
            self.notice.setText(f"导出失败（{error}）")
