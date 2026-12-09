from PySide6.QtCore import QDateTime, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QHBoxLayout, QHeaderView,
                               QSizePolicy, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from maacourse.course import resolve_chapter_scope
from maacourse.tasks import STATES

from ..widgets import CalendarDateTimeEdit, ComboBox, button, card, line, text


class QueueTree(QTreeWidget):
    move_requested = Signal(int, int)

    def dropEvent(self, event):
        if event.source() is not self or self.currentItem() is None:
            return
        origin = self.indexOfTopLevelItem(self.currentItem())
        target = self.itemAt(event.position().toPoint())
        index = self.indexOfTopLevelItem(target) if target else self.topLevelItemCount()
        if target and event.position().toPoint().y() > self.visualItemRect(target).center().y():
            index += 1
        self.move_requested.emit(origin, index - int(origin < index))
        event.accept()


class TaskQueue(QWidget):
    changed = Signal()

    def __init__(self, open_courses, schedule):
        super().__init__()
        self.courses = {}
        self.inventories = {}
        self.setMinimumWidth(400)
        frame, layout = card()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(frame)
        header = QHBoxLayout()
        header.addWidget(text("任务队列", "cardTitle"))
        header.addStretch()
        self.count = text("已选 0 门", "pill")
        header.addWidget(self.count)
        header.addWidget(button("管理课程", open_courses, "link"))
        layout.addLayout(header)
        layout.addWidget(text("勾选要执行的课程，可拖动调整顺序。", "muted"))
        self.tree = QueueTree()
        self.tree.setAccessibleName("课程运行顺序")
        self.tree.setHeaderLabels(["课程", "已完成章节", "状态"])
        self.tree.headerItem().setToolTip(1, "统计启用章节中最近一次识别为绿勾的章节。")
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().resizeSection(1, 92)
        self.tree.header().resizeSection(2, 65)
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.tree.setMinimumHeight(114)
        self.tree.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.tree.itemChanged.connect(self.check_changed)
        self.tree.currentItemChanged.connect(lambda *_: self.update_move_buttons())
        self.tree.move_requested.connect(self.move)
        layout.addWidget(self.tree, 1)
        self.empty = text("课程库还是空的。添加或导入课程后，在这里勾选。", "muted", wrap=True)
        layout.addWidget(self.empty)
        controls = QHBoxLayout()
        self.up = button("上移", lambda: self.shift(-1))
        self.down = button("下移", lambda: self.shift(1))
        controls.addWidget(self.up)
        controls.addWidget(self.down)
        controls.addStretch()
        self.mode = ComboBox()
        self.mode.setAccessibleName("任务执行方式")
        self.mode.addItem("监测并继续", "watch")
        self.mode.addItem("仅打开首个视频", "open")
        self.mode.addItem("监测已打开的视频", "monitor")
        controls.addWidget(self.mode)
        layout.addLayout(controls)
        layout.addWidget(line())
        options = QHBoxLayout()
        self.timer = QCheckBox("定时启动")
        self.timer.toggled.connect(self.toggle_schedule)
        options.addWidget(self.timer)
        options.addStretch()
        self.chapter = ComboBox()
        self.chapter.setAccessibleName("指定运行章节")
        self.mode.currentIndexChanged.connect(self.update_chapters)
        options.addWidget(self.chapter)
        layout.addLayout(options)
        self.schedule_row = QWidget()
        schedule_layout = QHBoxLayout(self.schedule_row)
        schedule_layout.setContentsMargins(0, 0, 0, 0)
        self.when = CalendarDateTimeEdit(QDateTime.currentDateTime().addSecs(3600))
        self.when.setDisplayFormat("yyyy-MM-dd HH:mm")
        self.when.setAccessibleName("定时启动时间")
        self.save_schedule = button("添加到计划", schedule, "primary")
        schedule_layout.addWidget(self.when, 1)
        schedule_layout.addWidget(self.save_schedule)
        layout.addWidget(self.schedule_row)
        self.schedule_row.hide()
        self.scheduled = text("", "muted", wrap=True)
        layout.addWidget(self.scheduled)
        self.scheduled.hide()
        self.update_move_buttons()

    def toggle_schedule(self, value):
        if value:
            now = QDateTime.currentDateTime()
            self.when.setMinimumDateTime(now)
            if self.when.dateTime() <= now:
                self.when.setDateTime(now.addSecs(3600))
        self.schedule_row.setVisible(value)

    def rows(self):
        return [self.tree.topLevelItem(index) for index in range(self.tree.topLevelItemCount())]

    def load(self, courses, saved):
        self.courses = {course.id: course for course in courses}
        order = {row["id"]: bool(row.get("checked")) for row in saved
                 if isinstance(row, dict) and isinstance(row.get("id"), str)}
        ids = [key for key in order if key in self.courses]
        ids.extend(key for key in self.courses if key not in order)
        self.tree.blockSignals(True)
        self.tree.clear()
        for key in ids:
            course = self.courses[key]
            status = "未就绪" if course.error else "仅预览" if course.preview_only else "待执行"
            row = QTreeWidgetItem([course.name, f"— / {len(course.chapters)}", status])
            row.setData(0, Qt.ItemDataRole.UserRole, key)
            row.setFlags((row.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
                         & ~Qt.ItemFlag.ItemIsDropEnabled)
            row.setCheckState(0, Qt.CheckState.Checked if not course.block_reason and order.get(key, key == "default")
                              else Qt.CheckState.Unchecked)
            row.setToolTip(0, course.block_reason or course.name)
            row.setTextAlignment(1, Qt.AlignmentFlag.AlignCenter)
            row.setTextAlignment(2, Qt.AlignmentFlag.AlignCenter)
            self.tree.addTopLevelItem(row)
        self.tree.blockSignals(False)
        self.empty.setVisible(not ids)
        self.tree.setVisible(bool(ids))
        self.update_count()
        self.update_chapters()
        self.update_move_buttons()

    def state(self):
        return [{"id": row.data(0, Qt.ItemDataRole.UserRole), "checked": row.checkState(0) == Qt.CheckState.Checked}
                for row in self.rows()]

    def checked(self):
        return [self.courses[row["id"]] for row in self.state()
                if row["checked"] and not self.courses[row["id"]].block_reason]

    def check_changed(self, item, column):
        if column != 0:
            return
        course = self.courses[item.data(0, Qt.ItemDataRole.UserRole)]
        if course.block_reason and item.checkState(0) == Qt.CheckState.Checked:
            item.setCheckState(0, Qt.CheckState.Unchecked)
            return
        self.update_count()
        self.update_chapters()
        self.changed.emit()

    def update_count(self):
        self.count.setText(f"已选 {len(self.checked())} 门")

    def course_chapters(self, course):
        """Return union of chapter_inventory and configured chapters (respecting chapter_scope)."""
        scope = resolve_chapter_scope(course.document)
        entries = []
        seen = {}
        for entry in course.chapters:
            cid = entry["id"]
            if scope is not None and cid not in scope:
                continue
            seen[cid] = entry.get("name", "")
            entries.append((cid, seen[cid]))
        for cid, name, _ordinal, _seen in self.inventories.get(str(course.path), ()):
            if scope is not None and cid not in scope:
                continue
            if cid not in seen:
                seen[cid] = name or ""
                entries.append((cid, seen[cid]))
        if scope is not None:
            for cid in sorted(scope):
                if cid not in seen:
                    seen[cid] = ""
                    entries.append((cid, ""))
        return entries

    def update_chapters(self):
        selected = self.checked()
        previous = self.chapter.currentData()
        self.chapter.blockSignals(True)
        self.chapter.clear()
        self.chapter.addItem("自动选择章节", None)
        mode = self.mode.currentData()
        show_chapters = len(selected) == 1 and mode != "monitor" and not (
            mode == "watch" and selected[0].document.get("entry_pipeline_full_course") is True
        )
        if show_chapters:
            for cid, name in self.course_chapters(selected[0]):
                title = f"章节 {cid}"
                self.chapter.addItem(f"{title} · {name}" if name else title, cid)
        self.chapter.setCurrentIndex(max(0, self.chapter.findData(previous)))
        self.chapter.setVisible(show_chapters)
        self.chapter.blockSignals(False)

    def move(self, origin, target):
        count = self.tree.topLevelItemCount()
        if 0 <= origin < count and 0 <= target < count and origin != target:
            row = self.tree.takeTopLevelItem(origin)
            self.tree.insertTopLevelItem(target, row)
            self.tree.setCurrentItem(row)
            self.changed.emit()
        self.update_move_buttons()

    def shift(self, offset):
        index = self.tree.indexOfTopLevelItem(self.tree.currentItem())
        self.move(index, index + offset)

    def update_move_buttons(self):
        index = self.tree.indexOfTopLevelItem(self.tree.currentItem())
        self.up.setEnabled(index > 0)
        self.down.setEnabled(0 <= index < self.tree.topLevelItemCount() - 1)

    def update_status(self, device, active, pending, badges, unknown_progress, inventories=None):
        if inventories is not None and inventories != self.inventories:
            self.inventories = inventories
            self.update_chapters()
        waiting = {entry["course_path"] for entry in pending}
        for row in self.rows():
            course = self.courses[row.data(0, Qt.ItemDataRole.UserRole)]
            observed = badges.get(str(course.path), {})
            chapter_ids = {cid for cid, _ in self.course_chapters(course)} | observed.keys()
            known = chapter_ids & observed.keys()
            no_task = {chapter for chapter in known if observed[chapter] is None}
            tracked = chapter_ids - no_task
            completed = sum(observed[chapter] for chapter in known - no_task)
            count = "—"
            if device and known:
                prefix = "≥" if completed and known != chapter_ids else ""
                count = f"{prefix}{completed}" if completed or known == chapter_ids else "—"
            total_label = str(len(tracked)) if tracked else "—"
            row.setText(1, "无任务点" if no_task and not tracked else f"{count} / {total_label}")
            warning = unknown_progress.get(course.name)
            hint = f"已识别 {len(known)} / {len(chapter_ids)} 个章节，可点击「同步章节进度」刷新。"
            if no_task:
                hint += f" 已排除 {len(no_task)} 个无任务点章节。"
            row.setToolTip(1, f"{hint}\n{warning}" if warning else hint)
            status = "未就绪" if course.error else "仅预览" if course.preview_only else "待执行"
            if str(course.path) in waiting:
                status = "已排队"
            if active and active["course_path"] == str(course.path):
                status = STATES.get(active["state"], active["state"])
            row.setText(2, status)
