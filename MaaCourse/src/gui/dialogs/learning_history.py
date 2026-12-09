from datetime import datetime
from sqlite3 import Error as DatabaseError

from PySide6.QtCore import QSignalBlocker, QTimer, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QHeaderView, QProgressBar, QTreeWidget,
                               QTreeWidgetItem, QVBoxLayout)

from maacourse.learning_record import ChapterRecord, TASK_TYPES

from ..widgets import ComboBox, button, card, heading, icon_tile, text


TITLES = ("讲义", "课件", "视频", "测验")
STATUS = {"unknown": "未核对", "pending": "未完成", "viewed": "已查看", "completed": "已完成",
          "not_applicable": "无任务", "needs_review": "待核对"}


class LearningHistoryDialog(QDialog):
    def __init__(self, window, store):
        super().__init__(window)
        self.window = window
        self.store = store
        self.results = None
        self.setWindowTitle("学习记录")
        self.resize(880, 760)
        self.setMinimumSize(610, 490)
        self.setModal(False)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title = QHBoxLayout()
        title.addWidget(icon_tile("book"))
        title.addLayout(heading("学习记录", "查看各课程、章节的学习成果"), 1)
        title.addWidget(button("刷新", self.reload))
        layout.addLayout(title)

        summary, body = card()
        device_row = QHBoxLayout()
        device_label = text("学习设备", "muted")
        self.device = ComboBox()
        device_label.setBuddy(self.device)
        device_row.addWidget(device_label)
        device_row.addWidget(self.device, 1)
        body.addLayout(device_row)
        self.course = ComboBox()
        self.course.setAccessibleName("课程")
        body.addWidget(self.course)
        metrics = QHBoxLayout()
        self.metrics = []
        for label, role in (("全部任务已确认章节", "metric"), ("已查看文档", "learningMetric"),
                            ("待核对章节", "learningWarningMetric")):
            column = QVBoxLayout()
            column.addWidget(text(label, "muted"))
            value = text("—", role)
            column.addWidget(value)
            self.metrics.append(value)
            metrics.addLayout(column, 1)
        body.addLayout(metrics)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(7)
        self.progress.setAccessibleName("已确认章节比例")
        body.addWidget(self.progress)
        self.platform = text("", "muted", wrap=True)
        body.addWidget(self.platform)
        layout.addWidget(summary)

        section, body = card(compact=True)
        toolbar = QHBoxLayout()
        toolbar.addWidget(text("章节学习情况", "cardTitle"), 1)
        self.filter = ComboBox()
        self.filter.setAccessibleName("章节状态筛选")
        self.filter.addItem("全部章节", None)
        for key in ("completed", "pending", "needs_review", "unknown"):
            self.filter.addItem(STATUS[key], key)
        toolbar.addWidget(self.filter)
        body.addLayout(toolbar)
        self.table = QTreeWidget()
        self.table.setObjectName("learningChapterTable")
        self.table.setHeaderLabels(("章节", *TITLES, "详情"))
        self.table.setRootIsDecorated(False)
        self.table.setUniformRowHeights(False)
        self.table.header().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemClicked.connect(self.toggle_detail)
        self.table.itemActivated.connect(self.activate_detail)
        self.table.setExpandsOnDoubleClick(False)
        body.addWidget(self.table, 1)
        layout.addWidget(section, 1)
        footer = QHBoxLayout()
        self.notice = text("绿色 · 已确认　橙色 · 待处理　— · 未核对或无任务", "muted", wrap=True)
        footer.addWidget(self.notice, 1)
        footer.addWidget(button("重置筛选", lambda: self.filter.setCurrentIndex(0)))
        layout.addLayout(footer)

        self.device.currentIndexChanged.connect(self.load_courses)
        self.course.currentIndexChanged.connect(self.load_records)
        self.filter.currentIndexChanged.connect(self.render)
        self.timer = QTimer(self, interval=2000)
        self.timer.timeout.connect(self.reload)
        self.finished.connect(self.timer.stop)

    def update_activity(self, active):
        if not self.isVisible():
            return
        if active and not self.timer.isActive():
            self.timer.start()
        elif not active and self.timer.isActive():
            self.timer.stop()
            self.reload()

    def reload(self):
        try:
            self.catalog = self.store.catalog()
            self.configured = {str(c.path): (c.name, tuple(chapter["id"] for chapter in c.chapters))
                               for c in self.window.course_records if not c.error}
            current = self.window.devices.current
            address = current.address if current else None
            previous = self.device.currentData() or address
            with QSignalBlocker(self.device):
                self.device.clear()
                for device in sorted({device for device, _ in self.catalog} | ({address} if address else set())):
                    self.device.addItem(f"{device}（当前设备）" if device == address else device, device)
                if not self.device.count():
                    self.device.addItem("暂无本地学习记录", None)
                self.device.setCurrentIndex(max(0, self.device.findData(previous)))
            self.load_courses()
        except (DatabaseError, OSError) as error:
            self.notice.setText(f"读取学习记录失败（{error}）")

    def load_courses(self):
        device, previous = self.device.currentData(), self.course.currentData()
        entries = [(name, path) for path, (name, _) in self.configured.items()]
        configured_names = {name for name, _ in entries}
        entries.extend((name, None) for owner, name in self.catalog if owner == device and name not in configured_names)
        with QSignalBlocker(self.course):
            self.course.clear()
            for name, path in sorted(entries, key=lambda value: (value[0], value[1] or "")):
                duplicates = sum(other == name for other, _ in entries) > 1
                display = f"{name} · {path}" if duplicates else name
                self.course.addItem(display, (name, path))
            self.course.setCurrentIndex(max(0, self.course.findData(previous)))
        self.load_records()

    def load_records(self):
        device = self.device.currentData()
        course, path = self.course.currentData() or (None, None)
        configured = self.configured[path][1] if path else ()
        try:
            records = self.store.get_chapter_records(device, course)
            summary = self.store.get_course_summary(device, course, chapter_ids=configured, records=records)
            content = {chapter: counts for chapter, *counts in self.store.content_summary(device, path)}
            runs = self.store.latest_chapter_runs(device, path)
        except (DatabaseError, OSError) as error:
            self.notice.setText(f"读取学习记录失败（{error}）")
            return
        self.notice.setText("绿色 · 已确认　橙色 · 待处理　— · 未核对或无任务")
        ids = (*configured, *(chapter for chapter in records if chapter not in configured))
        rows = tuple(records.get(chapter, ChapterRecord(chapter, None)) for chapter in ids)
        completed = sum(runs.get(chapter.chapter, {}).get("platform_complete") or chapter.status == "completed"
                        for chapter in rows)
        for value, display in zip(self.metrics, (f"{completed} / {summary.total}",
                                                 summary.documents, summary.needs_review)):
            value.setText(str(display))
        self.progress.setRange(0, max(1, summary.total))
        self.progress.setValue(completed)
        platform = f"{summary.platform_completed} / {summary.platform_total}" if summary.platform_total else "未核对"
        detail = f"平台任务点 {platform}　·　本地已核对章节 {summary.checked} / {summary.total}"
        self.platform.setText(f"{detail}　·　{summary.platform_warning}" if summary.platform_warning else detail)
        result = (device, course, rows, content, runs)
        if self.results != result:
            self.results = result
            self.render()

    @staticmethod
    def toggle_detail(item, column):
        if column == 5 and item.childCount():
            item.setExpanded(not item.isExpanded())

    def activate_detail(self, item, column):
        if column != 5 and item.childCount():
            item.setExpanded(True)

    def render(self):
        if self.results is None:
            return
        expanded = set()
        for index in range(self.table.topLevelItemCount()):
            item = self.table.topLevelItem(index)
            if item.isExpanded():
                expanded.add(item.text(0))
        current = self.table.currentItem()
        selected = current.text(0) if current else None
        scroll = self.table.verticalScrollBar().value()
        self.table.clear()
        state = self.filter.currentData()
        for chapter in self.results[2]:
            run = self.results[4].get(chapter.chapter, {})
            status = ("completed" if run.get("platform_complete") else "needs_review" if run.get("unresolved") else
                      "pending" if run else chapter.status)
            if state and status != state:
                continue
            tasks = {task.task_type: task for task in chapter.tasks}
            item = QTreeWidgetItem([chapter.chapter, "", "", "", "", "›"])
            self.table.addTopLevelItem(item)
            checked = self.local_time(chapter.checked_at)
            lines = [f"最近核对　{checked or '—'}"]
            if counts := self.results[3].get(chapter.chapter):
                found, done, viewed, review = counts
                lines.append(f"正文内容 {found} 项　·　平台确认 {done}　·　已查看 {viewed}　·　待核对 {review}")
            if run:
                lines.append(f"最近运行跳过 {run.get('skipped', 0)} 项")
            for column, (kind, title) in enumerate(zip(TASK_TYPES, TITLES), 1):
                task = tasks.get(kind)
                if task is None:
                    item.setText(column, "—")
                    lines.append(f"{title}　未核对")
                    continue
                value = STATUS[task.status]
                if task.total_count is not None and task.completed_count is not None:
                    value = f"{task.completed_count}/{task.total_count}"
                elif task.status in {"unknown", "not_applicable"}:
                    value = "—"
                elif task.status == "completed" and kind == "video":
                    value = "全部完成"
                elif task.status in {"viewed", "completed"} and not task.review_reason:
                    value = "✓"
                if task.review_reason or task.status == "pending":
                    item.setForeground(column, QColor("#bd7a28"))
                elif task.status in {"viewed", "completed"}:
                    item.setForeground(column, QColor("#238b65"))
                item.setText(column, f"⚠ {value}" if task.review_reason else value)
                item.setToolTip(column, STATUS[task.status])
                when = self.local_time(task.completed_at or task.verified_at)
                entry = f"{title}　{STATUS[task.status]}" + (f"　{when}" if when else "")
                if task.review_reason:
                    entry += f"　·　待核对（{task.review_reason}）"
                lines.append(entry)
            detail = QTreeWidgetItem(item, ["\n".join(lines)])
            detail.setFirstColumnSpanned(True)
            detail.setFlags(Qt.ItemFlag.ItemIsEnabled)
            detail.setSizeHint(0, self.fontMetrics().size(0, "\n".join(lines)))
            item.setExpanded(chapter.chapter in expanded)
            if chapter.chapter == selected:
                self.table.setCurrentItem(item)
        self.table.verticalScrollBar().setValue(scroll)

    @staticmethod
    def local_time(value):
        return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M") if value else ""
