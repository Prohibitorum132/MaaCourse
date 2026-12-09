import sys
from datetime import datetime
from pathlib import Path
from queue import Empty
from sqlite3 import Error as DatabaseError
from time import monotonic

from PIL import Image
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog, QFrame, QHBoxLayout, QHeaderView, QMainWindow,
                               QLabel, QMessageBox, QScrollArea, QStackedWidget, QTreeWidget, QTreeWidgetItem,
                               QVBoxLayout, QWidget)

from maacourse.control import LeaseBusy, TaskControl
from maacourse.device import CourseError, RUNTIME
from maacourse.diagnostics import prune
from maacourse.navigation import Cancelled
from maacourse.progress import ProgressHistory
from maacourse.tasks import QUIZ_WAIT_STATES, STATES

from ..core.course_manager import CourseManager
from ..core.device_manager import DeviceManager
from ..core.events import ActivityLog
from ..core.pipeline_store import PipelineStore
from ..core.settings import Settings
from ..core.task_manager import TaskManager
from ..services import maa_service
from .components.image_selector import PicturePreview
from .dialogs.ai_analysis import AnalysisDialog
from .dialogs.course_editor import CourseEditor
from .dialogs.device_selector import DeviceSelector
from .dialogs.learning_history import LearningHistoryDialog
from .dialogs.run_report import RunReportDialog
from .dialogs.sample_library import SampleLibrary
from .pages.courses import CoursesPage
from .pages.dashboard import Dashboard
from .pages.question_bank import QuestionBankPage
from .pages.settings import SettingsPage
from .pages.templates import TemplatesPage
from .theme import apply_theme
from .widgets import ComboBox, button, heading, icon, icon_tile, line, scroll_page, set_role, text
from .worker import Jobs


class MainWindow(QMainWindow):
    def __init__(self, adb=None, serial=None, course_path=None, *, runtime=RUNTIME):
        super().__init__()
        self.settings = Settings(runtime)
        self.courses = CourseManager(runtime)
        self.layouts = self.courses.layouts
        self.pipelines = PipelineStore(runtime)
        self.devices = DeviceManager(self.settings)
        self.adb_override, self.serial_override = adb, serial
        self.log = ActivityLog()
        self.jobs = Jobs(self)
        self.tasks = None
        self.history = None
        self.document_control = None
        self.chapter_sync_control = None
        self.env_checking = False
        self.closing = False
        self._closing_since = None
        self._refresh_stamp = None
        self._cached_inventories = {}
        self._cached_badges = {}
        self._cached_unknown_progress = {}
        self._cached_has_recent_tasks = False
        self._courses_version = 0
        self.event_ids = {}
        self.history_window = None
        self.snapshot_task = None
        self.next_log_cleanup = 0
        self.last_error = None
        self.selected_page = 0
        try:
            self.history = ProgressHistory(runtime / "learning.sqlite3")
            self.tasks = TaskManager(self.settings, self.log, runtime)
        except (LeaseBusy, OSError, DatabaseError) as error:
            self.log.add(f"任务引擎暂不可用（{error}）", "异常")
        for notice in (self.settings.warning, self.courses.warning):
            if notice:
                self.log.add(notice, "异常")
        if course_path:
            try:
                self.courses.import_course(course_path)
            except (CourseError, OSError) as error:
                self.log.add(str(error), "异常")
        self.setWindowTitle("MaaCourse · 学习通课程助手")
        self.setWindowIcon(icon("logo", "#527FCE", 24))
        self.setMinimumSize(920, 620)
        self.resize(1160, 846)
        self.build()
        self.reload_courses()
        self.jobs.changed.connect(self.refresh)
        self.timer = QTimer(self, interval=650)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.refresh()

    def build(self):
        shell = QWidget()
        outer = QVBoxLayout(shell)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        top = QHBoxLayout()
        top.setSpacing(0)
        outer.addLayout(top, 1)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(194)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 24, 16, 18)
        side.setSpacing(6)
        brand = QHBoxLayout()
        brand.setSpacing(10)
        brand.addWidget(icon_tile("logo", brand=True))
        title = QVBoxLayout()
        title.setSpacing(1)
        title.addWidget(text("MaaCourse", "brand"))
        title.addWidget(text("学习通课程助手", "section"))
        brand.addLayout(title, 1)
        side.addLayout(brand)
        side.addSpacing(25)
        self.nav = []
        for index, (title, symbol) in enumerate((("工作台", "grid"), ("课程管理", "book"),
                                                ("设置", "settings"), ("流程工作室", "capture"),
                                                ("题库管理", "document"))):
            nav = button(title, lambda _checked=False, i=index: self.show_page(i), "nav")
            nav.setIcon(icon(symbol))
            nav.setAccessibleName(title)
            side.addWidget(nav)
            self.nav.append(nav)
        side.addStretch(1)
        side.addWidget(line())
        side.addSpacing(4)
        self.engine_status = text("任务引擎就绪" if self.tasks else "任务引擎不可用",
                                  "good" if self.tasks else "warning")
        side.addWidget(self.engine_status, 0, Qt.AlignmentFlag.AlignLeft)
        top.addWidget(sidebar)
        self.pages = QStackedWidget()
        self.dashboard = Dashboard(self)
        self.course_page = CoursesPage(self)
        self.settings_page = SettingsPage(self)
        self.templates_page = TemplatesPage(self)
        self.question_bank_page = QuestionBankPage(self)
        for page in (self.dashboard, self.course_page, self.settings_page, self.templates_page, self.question_bank_page):
            self.pages.addWidget(scroll_page(page))
        top.addWidget(self.pages, 1)
        foot = QFrame()
        foot.setObjectName("statusBar")
        footer = QHBoxLayout(foot)
        footer.setContentsMargins(16, 7, 18, 7)
        footer.addWidget(text(maa_service.framework_version(), "section"), 1)
        self.footer_device = text("ADB 未连接", "section")
        footer.addWidget(self.footer_device)
        outer.addWidget(foot)
        self.setCentralWidget(shell)
        self.show_page(0)

    def show_page(self, index):
        self.selected_page = index
        self.pages.setCurrentIndex(index)
        for position, widget in enumerate(self.nav):
            set_role(widget, "navActive" if position == index else "nav")
        if index == 2:
            self.settings_page.update_log_usage()
        elif index == 4:
            self.question_bank_page.reload()

    def reload_courses(self, checked_id=None):
        self.course_records = self.courses.courses()
        self._courses_version += 1
        self._refresh_stamp = None
        saved = self.dashboard.queue.state() or self.settings["queue"]
        if checked_id and not any(isinstance(row, dict) and row.get("id") == checked_id for row in saved):
            saved = [*saved, {"id": checked_id, "checked": True}]
        self.dashboard.queue.load(self.course_records, saved)
        self.course_page.load(self.course_records)
        if checked_id:
            self.save_queue()
        self.refresh()

    def save_queue(self):
        try:
            self.settings.update(queue=self.dashboard.queue.state())
        except OSError as error:
            self.log.add(f"队列顺序未能保存（{error}）", "异常")
        self.refresh()

    def save_settings(self, **values):
        self.settings.update(**values)
        self.next_log_cleanup = 0
        self.adb_override = self.serial_override = None
        if self.devices.current:
            self.devices.current.handle.auto_reconnect = self.settings["reconnect"]
        apply_theme(QApplication.instance(), self.settings["theme"])

    def task_active(self):
        return bool(self.tasks and self.tasks.active_id)

    def select_device(self):
        if self.task_active() or self.jobs.busy("device"):
            return
        dialog = DeviceSelector(self)
        if dialog.exec() and dialog.device:
            device = dialog.device
            self.devices.close()
            self.devices.current = device
            self.adb_override = self.serial_override = None
            try:
                self.settings.update(adb=device.adb_path, serial=device.address)
                self.settings_page.adb.setText(device.adb_path)
                self.settings_page.serial.setText(device.address)
            except OSError as error:
                self.log.add(f"设备已连接，默认地址未能保存（{error}）", "异常")
            if self.tasks:
                self.tasks.bind(device)
            self.log.add(f"已连接模拟器 {device.address}", "设备")
            self.run_environment_check()
            self.refresh()

    def run_environment_check(self):
        if not self.devices.current or self.task_active() or self.jobs.busy("device"):
            return
        self.env_checking = True
        self.refresh()

        def done(report):
            self.env_checking = False
            level = report.level()
            if level == "block":
                self.log.add(f"环境自检未通过：{report.blocking_summary()}", "环境")
            elif level == "warn":
                warns = "；".join(c.message for c in report.by_level("warn"))
                self.log.add(f"环境自检警告：{warns}", "环境")
            else:
                self.log.add("环境自检通过", "环境")
            self.refresh()

        def failed(message):
            self.env_checking = False
            self.log.add(f"环境自检未能完成（{message}）", "环境")
            self.refresh()

        if not self.jobs.submit("device", self.devices.inspect_environment, done, failed):
            self.env_checking = False

    def quiz_task_id(self):
        key = self.tasks.active_id if self.tasks else None
        if key and (task := self.tasks.store.get(key)) and task["state"] in QUIZ_WAIT_STATES:
            return key
        return None

    def capture_image(self, done, failed, *, quiz_task_id=None, for_analysis=False, for_layout=False, owner=None):
        if quiz_task_id and quiz_task_id != self.quiz_task_id():
            failed("当前任务已离开测验，请重新打开解析窗口。")
        elif self.task_active() and not quiz_task_id:
            failed("请等待任务结束或停止后再截取画面。")
        else:
            capture = self.devices.capture
            if for_layout:
                capture = self.devices.capture_for_preview
            elif for_analysis:
                capture = self.devices.capture_for_analysis
            if not self.jobs.submit("device", capture, done, failed, owner=owner):
                failed("设备正在处理请求，请稍后再试。")

    def preview_device(self):
        self.capture_image(lambda image: self.show_picture(image, "模拟器截图", device_controls=True),
                           lambda error: self.show_problem(error, "截图失败"))

    def preview_file(self, path):
        try:
            with Image.open(path) as image:
                self.show_picture(image.convert("RGB"), "异常截图")
        except OSError as error:
            self.show_problem(str(error), "无法打开截图")

    def show_picture(self, image, title, *, device_controls=False):
        dialog, layout = self.simple_dialog(title, f"{image.width} × {image.height}")
        view = PicturePreview()
        view.set_image(image)
        layout.addWidget(view, 1)
        footer = QHBoxLayout()
        notice = text("", "muted", wrap=True)
        footer.addWidget(notice, 1)
        if device_controls:
            def submit(work):
                if self.jobs.submit("device", work, completed, failed, owner=dialog):
                    reload_image.setEnabled(False)
                    go_back.setEnabled(False)

            def completed(result):
                view.set_image(result)
                failed("")

            def failed(message):
                notice.setText(message)
                reload_image.setEnabled(True)
                go_back.setEnabled(True)

            reload_image = button("刷新截图", lambda: submit(self.devices.capture))
            go_back = button("模拟器返回", lambda: submit(self.devices.back))
            go_back.setToolTip("向模拟器发送 Android 返回键")
            footer.addWidget(reload_image)
            footer.addWidget(go_back)
        footer.addWidget(button("关闭", dialog.accept))
        layout.addLayout(footer)
        dialog.exec()

    def show_problem(self, message, title="无法完成操作"):
        self.log.add(message, "异常")
        QMessageBox.warning(self, title, message)

    def import_course(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入现有课程配置", filter="课程配置 (*.json)")
        if path:
            try:
                course_id = self.courses.import_course(path)
                self.reload_courses(course_id)
                self.log.add(f"已导入 {Path(path).name}", "课程")
            except (CourseError, OSError) as error:
                self.show_problem(str(error), "导入课程失败")

    def edit_course(self, course=None):
        if course and self.course_in_use(course):
            self.show_problem("这门课仍有运行或计划任务，请先在工作台停止任务或取消计划。")
            return
        editor = CourseEditor(self, course)
        if editor.exec():
            self.reload_courses(editor.saved_id)
            self.log.add(f"已保存「{editor.doc['name']}」", "课程")

    def course_in_use(self, course):
        return self.tasks and str(course.path) in self.tasks.store.active_course_paths()

    def remove_course(self, course):
        if self.course_in_use(course):
            self.show_problem("这门课仍有运行或计划任务，请先在工作台停止任务或取消计划。")
            return
        if QMessageBox.question(self, "移出课程库", f"将「{course.name}」从课程库和工作台移出？课程文件与学习记录会保留。") != QMessageBox.StandardButton.Yes:
            return
        try:
            self.courses.remove(course.id)
            self.reload_courses()
            self.save_queue()
            self.log.add(f"已移出「{course.name}」", "课程")
        except OSError as error:
            self.show_problem(str(error))

    def show_samples(self):
        SampleLibrary(self).exec()

    def show_ai(self, settings):
        quiz_task_id = self.quiz_task_id()
        dialog = AnalysisDialog(self, settings, quiz_task_id=quiz_task_id)
        if self.devices.current and (quiz_task_id or not self.task_active()):
            dialog.capture()
        dialog.exec()

    def show_quiz_ai(self):
        from maacourse.ai import AISettings

        if key := self.quiz_task_id():
            try:
                settings = AISettings.load(self.settings.path.parent)
                settings.validate()
                dialog = AnalysisDialog(self, settings, quiz_task_id=key)
                dialog.capture()
                dialog.exec()
            except (CourseError, OSError) as error:
                self.show_problem(str(error), "无法打开测验解析")

    def view_documents(self):
        if not self.devices.current or self.task_active() or self.jobs.busy("device"):
            return
        courses = self.dashboard.queue.checked()
        chapter = self.dashboard.queue.chapter.currentData()
        if len(courses) != 1:
            self.show_problem("请勾选一门课程。", "无法查看讲义和课件")
            return
        if chapter is None:
            dialog, layout = self.simple_dialog("选择章节", courses[0].name)
            chapters = ComboBox()
            chapters.setAccessibleName("要查看的章节")
            for cid, name in self.dashboard.queue.course_chapters(courses[0]):
                chapters.addItem(f"{cid} · {name}" if name else cid, cid)
            layout.addWidget(chapters)
            row = QHBoxLayout()
            row.addStretch()
            row.addWidget(button("取消", dialog.reject))
            confirm = button("查看讲义和课件", dialog.accept, "primary")
            confirm.setEnabled(chapters.count() > 0)
            row.addWidget(confirm)
            layout.addLayout(row)
            if dialog.exec() != QDialog.DialogCode.Accepted or self.task_active() or self.jobs.busy("device"):
                return
            chapter = chapters.currentData()
        control = self.document_control = TaskControl()

        def work():
            try:
                result = self.devices.view_documents(courses[0].path, chapter, control=control,
                                                     report=lambda message: self.log.add(message, "文档"), history=self.history)
            except Cancelled:
                return False
            return result or True

        def done(viewed):
            self.document_control = None
            if isinstance(viewed, str):
                message = f"章节 {chapter} 的附件「{viewed}」已打开，请在学习通核对任务点"
            else:
                message = f"章节 {chapter} 的讲义和课件已查看" if viewed else "已停止查看文档"
            self.log.add(message, "文档")

        def failed(error):
            self.document_control = None
            if not self.closing:
                self.show_problem(error, "查看讲义和课件失败")

        if not self.jobs.submit("device", work, done, failed):
            self.document_control = None

    def sync_chapters(self):
        if not self.devices.current or not self.history or self.task_active() or self.jobs.busy("device"):
            return
        courses = self.dashboard.queue.checked()
        if len(courses) != 1:
            return
        control = self.chapter_sync_control = TaskControl()
        course = courses[0]

        def work():
            try:
                return self.devices.sync_chapters(course.path, control=control, history=self.history)
            except Cancelled:
                return None

        def done(result):
            self.chapter_sync_control = None
            if result is None:
                self.log.add("已停止同步，保留已识别的章节状态。", "章节进度")
            else:
                completed, observed, total = result
                self.log.add(f"「{course.name}」已识别 {observed} / {total} 个启用章节，其中 {completed} 个显示绿勾。",
                             "章节进度")
            self.refresh()

        def failed(error):
            self.chapter_sync_control = None
            if not self.closing:
                self.show_problem(error, "无法同步章节进度")

        if not self.jobs.submit("device", work, done, failed):
            self.chapter_sync_control = None

    def enqueue(self, scheduled=False):
        if not self.tasks or not self.devices.current or self.task_active():
            return
        try:
            env = self.devices.environment
            if env is not None and env.level() == "block":
                raise CourseError(f"环境自检未通过，无法开始任务：{env.blocking_summary()}")
            courses = self.dashboard.queue.checked()
            mode = self.dashboard.queue.mode.currentData()
            if not courses or (mode != "watch" and len(courses) != 1):
                raise CourseError("请先勾选课程。当前执行方式只支持选择一门课程。")
            if scheduled and mode == "monitor":
                raise CourseError("监测已打开的视频需要立即执行。")
            when = self.dashboard.queue.when.dateTime().toSecsSinceEpoch() if scheduled else None
            pending_paths = {row["course_path"] for row in self.tasks.pending()
                             if (when is None and row["scheduled"] <= datetime.now().timestamp())
                             or (when is not None and row["scheduled"] == when)}
            chapter = self.dashboard.queue.chapter.currentData() if len(courses) == 1 and mode != "monitor" else None
            entries = [(course.path, chapter, mode) for course in courses if str(course.path) not in pending_paths]
            if not entries:
                raise CourseError("所选课程已经在同一时间的队列中，请查看任务计划。")
            self.tasks.enqueue(entries, when)
            if scheduled:
                self.dashboard.queue.timer.setChecked(False)
            self.tick()
        except (CourseError, OSError, DatabaseError) as error:
            self.show_problem(str(error), "无法加入队列")

    def start_or_continue(self):
        env = self.devices.environment
        if env is not None and env.level() == "block":
            self.show_problem(f"环境自检未通过，无法开始任务：{env.blocking_summary()}", "环境检查未通过")
            return
        if self.tasks and self.tasks.held and self.tasks.pending():
            self.tasks.set_held(False)
            self.log.add("已继续任务队列", "队列")
            self.tick()
        else:
            self.enqueue()

    def pause_or_resume(self):
        if self.task_active():
            key = self.tasks.active_id
            task = self.tasks.store.get(key)
            if task and task["state"] == "awaiting_pipeline":
                if not self.jobs.busy("device"):
                    self.tasks.engine.finish_pipeline_confirmation(key)
            elif key == self.quiz_task_id():
                self.continue_quiz(retry=self.tasks.store.get(key)["state"] == "quiz_retry")
            elif key in self.tasks.engine.paused:
                self.tasks.engine.resume(key)
            else:
                self.tasks.engine.pause(key)
            self.refresh()
        elif self.tasks and not self.jobs.busy("device"):
            try:
                if row := self.tasks.review():
                    self.tasks.resume_review(row)
                    self.tick()
            except (OSError, DatabaseError) as error:
                self.show_problem(str(error), "无法恢复待核对任务")

    def continue_quiz(self, *, retry=False):
        if (key := self.quiz_task_id()) and not self.jobs.busy("device"):
            self.tasks.engine.finish_quiz(key, retry=retry)
            self.refresh()

    def stop_tasks(self):
        operation = self.document_control or self.chapter_sync_control
        if operation is not None:
            operation.stop()
            self.refresh()
            return
        if not self.tasks:
            return
        pending = self.tasks.pending()
        if pending:
            prompt = f"停止当前自动化并取消此设备的 {len(pending)} 项等待任务？当前学习通页面会保留。"
            if QMessageBox.question(self, "停止队列", prompt) != QMessageBox.StandardButton.Yes:
                return
            self.tasks.cancel_pending()
        if active := self.tasks.active_id:
            self.tasks.engine.stop(active)
        self.refresh()

    def restore_task(self):
        if row := self.tasks.recovery():
            self.tasks.restore(row)
            self.tick()

    def simple_dialog(self, title, description):
        dialog = QDialog(self)
        dialog.setWindowTitle(f"{title} · MaaCourse")
        dialog.resize(720, 480)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.addLayout(heading(title, description))
        return dialog, layout

    def show_plan(self):
        if not self.tasks:
            return
        dialog, layout = self.simple_dialog("任务计划", "这里显示当前设备的等待任务。到点时需要保持软件打开、设备已连接。")
        table = QTreeWidget()
        table.setRootIsDecorated(False)
        table.setAlternatingRowColors(True)
        table.setHeaderLabels(["安排时间", "课程", "执行方式"])
        table.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.setColumnWidth(0, 155)

        def update():
            selected = table.currentItem()
            key = selected.data(0, Qt.ItemDataRole.UserRole) if selected else None
            table.clear()
            for entry in self.tasks.pending():
                stamp = datetime.fromtimestamp(entry["scheduled"]).strftime("%Y-%m-%d %H:%M")
                item = QTreeWidgetItem([stamp, entry["course_name"], "仅打开" if entry["mode"] == "open" else "监测并继续"])
                item.setData(0, Qt.ItemDataRole.UserRole, entry["id"])
                table.addTopLevelItem(item)
                if entry["id"] == key:
                    table.setCurrentItem(item)
            remove.setEnabled(table.currentItem() is not None)

        def cancel():
            if selected := table.currentItem():
                self.tasks.engine.stop(selected.data(0, Qt.ItemDataRole.UserRole))
                update()

        layout.addWidget(table, 1)
        footer = QHBoxLayout()
        footer.addStretch()
        remove = button("取消选中计划", cancel)
        table.currentItemChanged.connect(lambda current, _: remove.setEnabled(current is not None))
        footer.addWidget(remove)
        footer.addWidget(button("关闭", dialog.accept))
        layout.addLayout(footer)
        update()
        dialog.exec()
        self.refresh()

    def show_history(self):
        if self.history is None:
            self.show_problem("本地学习记录暂不可用。")
            return
        if self.history_window is None:
            self.history_window = LearningHistoryDialog(self, self.history.records)
        dialog = self.history_window
        dialog.reload()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.update_activity(self.task_active() or self.jobs.busy("device"))

    def show_run_report(self):
        if self.tasks is None:
            self.show_problem("任务引擎暂不可用，无法查看运行报告。")
            return
        RunReportDialog(self).exec()

    def show_quiz_references(self):
        if self.tasks is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("任务详情 · 参考答案")
        dialog.resize(780, 760)
        layout = QVBoxLayout(dialog)
        task_picker, questions = ComboBox(), ComboBox()
        layout.addWidget(task_picker)
        layout.addWidget(questions)
        answer = text("", wrap=True)
        answer.setTextFormat(Qt.TextFormat.PlainText)
        answer.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(answer)
        picture = QLabel()
        picture.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        preview = QScrollArea()
        preview.setWidget(picture)
        preview.setWidgetResizable(True)
        layout.addWidget(preview, 1)
        rows = []

        def show_question(index):
            picture.clear()
            if index < 0:
                answer.setText("这个任务暂无参考答案。")
                return
            row = rows[index]
            answer.setText("\n".join(part for part in (
                f"参考答案　{row['answer']}" if row["answer"] else "待生成参考答案",
                row["explanation"], f"待核对　{row['issue']}" if row["issue"] else None,
            ) if part))
            pixmap = QPixmap()
            payload = self.tasks.store.quiz_reference_image(task_picker.currentData(), *row_key(row))
            if payload and pixmap.loadFromData(payload, "PNG"):
                picture.setPixmap(pixmap.scaledToWidth(min(680, pixmap.width()),
                                                      Qt.TransformationMode.SmoothTransformation))
            preview.verticalScrollBar().setValue(0)

        def row_key(row):
            return row["chapter"], row["quiz_key"], row["number"]

        def load_questions(*, preserve=False):
            nonlocal rows
            updated = self.tasks.store.quiz_references(task_picker.currentData())
            if preserve and updated == rows:
                return
            selected = questions.currentData() if preserve else None
            rows = updated
            questions.blockSignals(True)
            questions.clear()
            for row in rows:
                title = row["quiz_key"].removeprefix("heading:") if row["quiz_key"] != "chapter_quiz" else "测验"
                questions.addItem(f"章节 {row['chapter']} · {title} · 第 {row['number']} 题", row_key(row))
            if selected is not None and (index := questions.findData(selected)) >= 0:
                questions.setCurrentIndex(index)
            questions.blockSignals(False)
            show_question(questions.currentIndex())

        for task in self.tasks.store.recent():
            stamp = datetime.fromtimestamp(task["created"]).strftime("%m-%d %H:%M")
            task_picker.addItem(f"{stamp} · {task['course_name']}", task["id"])
        current = task_picker.findData(self.tasks.interested())
        if current >= 0:
            task_picker.setCurrentIndex(current)
        task_picker.currentIndexChanged.connect(lambda _: load_questions())
        questions.currentIndexChanged.connect(show_question)
        refresh = QTimer(dialog)
        refresh.timeout.connect(lambda: load_questions(preserve=True))
        refresh.start(2500)
        def add_current_to_bank():
            index = questions.currentIndex()
            if index < 0 or index >= len(rows):
                return
            row = rows[index]
            self.show_page(4)
            self.question_bank_page.new_question()
            self.question_bank_page.answer_edit.setText((row["answer"] or "").replace("、", "#"))
            self.question_bank_page.explanation_edit.setPlainText(row["explanation"] or "")
            self.question_bank_page.source_edit.setText("capture")
            self.question_bank_page.notice.setText(
                f"已带入章节 {row['chapter']} 第 {row['number']} 题参考答案，请补全题干后保存。"
            )
            dialog.accept()

        ref_actions = QHBoxLayout()
        ref_actions.addWidget(button("刷新参考答案", load_questions))
        ref_actions.addWidget(button("加入本地题库", add_current_to_bank, "primary"))
        layout.addLayout(ref_actions)
        load_questions()
        dialog.exec()

    def tick(self):
        try:
            if self.tasks:
                self.tasks.tick(self.jobs.busy("device") or QApplication.activeModalWidget() is not None)
            if monotonic() >= self.next_log_cleanup:
                self.next_log_cleanup = monotonic() + 900
                self.clean_logs()
            self.last_error = None
            self.refresh()
        except (OSError, DatabaseError) as error:
            if str(error) != self.last_error:
                self.dashboard.log.add("异常", f"无法读取任务状态（{error}）")
                self.last_error = str(error)
        if self.closing:
            waited = monotonic() - (self._closing_since or monotonic())
            tasks_done = not self.tasks or self.tasks.engine.closed
            jobs_done = not any(self.jobs.pending)
            if (tasks_done and jobs_done) or (tasks_done and waited >= 5.0) or waited >= 8.0:
                self.close()

    def clean_logs(self):
        store = self.tasks.store if self.tasks else None
        if store is None or self.jobs.busy("maintenance"):
            return
        runtime_dir = self.settings.path.parent
        days = self.settings["log_days"]
        limit = self.settings["log_limit"]

        def work():
            before = prune(runtime_dir, days, limit, protected=store.protected_snapshots())
            store.prune_diagnostics(before)

        def done(_result):
            self.dashboard.log.update_image_button()
            if self.selected_page == 2:
                self.settings_page.update_log_usage()

        def failed(error):
            self.dashboard.log.add("异常", f"清理日志失败（{error}）")

        self.jobs.submit("maintenance", work, done, failed)

    def _db_stamp(self, device):
        paths = []
        if self.tasks is not None:
            p = self.tasks.store.path
            paths.extend((p, p.with_name(p.name + "-wal")))
        if self.history is not None:
            p = self.history.path
            paths.extend((p, p.with_name(p.name + "-wal")))
        parts = [device.address if device else None, self._courses_version]
        for path in paths:
            try:
                st = path.stat()
                parts.append((st.st_mtime_ns, st.st_size))
            except OSError:
                parts.append(None)
        return tuple(parts)

    def refresh(self):
        device = self.devices.current
        task = active = recovery = review = observation = None
        operation = None
        pending = []
        key = None
        stamp = self._db_stamp(device)
        need_static_reload = stamp != self._refresh_stamp or self.task_active()
        if self.tasks:
            review = self.tasks.review()
            key = self.tasks.interested() or (review["id"] if review else None)
            if key != self.snapshot_task:
                self.snapshot_task = key
                self.dashboard.log.set_task_screenshot(self.tasks.engine.latest_failure_frame(key) if key else None)
            if key:
                task = self.tasks.store.get(key)
                if self.tasks.active_id == key:
                    active = task
                    operation = self.tasks.engine.operation(key)
                observation = self.history.latest(key) if self.history else None
                for event in self.tasks.store.events(key, after_id=self.event_ids.get(key, 0)):
                    self.event_ids[key] = event["id"]
                    kind = event["kind"]
                    if kind in {"recovery", "failure_evidence"} or (
                            kind == "quiz_vision" and self.settings["log_level"] != "debug"):
                        continue
                    if kind == "snapshot":
                        path = self.tasks.engine.snapshot_path(event["detail"])
                        self.dashboard.log.add("异常", "已保存异常现场", path if path.is_file() else None, event["at"])
                        if path.is_file():
                            self.dashboard.log.set_task_screenshot(path)
                        continue
                    self.dashboard.log.add(STATES.get(kind, "识别"), event["detail"], at=event["at"])
            pending = self.tasks.pending()
            recovery = self.tasks.recovery()
            if need_static_reload:
                self._cached_has_recent_tasks = bool(task or self.tasks.store.recent())
        else:
            self._cached_has_recent_tasks = False
        if need_static_reload:
            inventories = {}
            badges = {}
            unknown_progress = {}
            if self.history:
                for course in getattr(self, "course_records", ()):
                    items = self.history.chapter_inventory(course.path)
                    if items:
                        inventories[str(course.path)] = items
            if device and self.history:
                unknown_progress = self.history.unknown_course_progress(device.address)
                for course_path, chapter, completed in self.history.chapter_badges(device.address):
                    badges.setdefault(course_path, {})[chapter] = completed
            self._cached_inventories = inventories
            self._cached_badges = badges
            self._cached_unknown_progress = unknown_progress
            self._refresh_stamp = stamp
        inventories = self._cached_inventories
        badges = self._cached_badges
        unknown_progress = self._cached_unknown_progress
        while True:
            try:
                kind, message, screenshot = self.log.events.get_nowait()
            except Empty:
                break
            self.dashboard.log.add(kind, message, screenshot)
        self.dashboard.render(device, self.jobs.busy("device"), task, active, pending, recovery, review,
                              self.tasks.held if self.tasks else False, self.tasks is not None, observation,
                              badges, unknown_progress, operation, self.devices.environment, self.env_checking,
                              inventories, has_recent_tasks=self._cached_has_recent_tasks)
        self.footer_device.setText(f"ADB 已连接 · {device.address}" if device else "ADB 未连接")
        if self.history_window is not None:
            self.history_window.update_activity(bool(active) or self.jobs.busy("device"))

    def closeEvent(self, event):
        if not self.closing:
            self.closing = True
            self._closing_since = monotonic()
            self.centralWidget().setEnabled(False)
            if self.document_control is not None:
                self.document_control.stop()
            if self.chapter_sync_control is not None:
                self.chapter_sync_control.stop()
            if self.tasks:
                self.tasks.close()
        waited = monotonic() - (self._closing_since or monotonic())
        tasks_busy = bool(self.tasks and not self.tasks.engine.closed)
        jobs_busy = bool(self.jobs.pending)
        if (tasks_busy and waited < 8.0) or (jobs_busy and waited < 5.0):
            self.footer_device.setText("正在等待后台操作结束…")
            event.ignore()
            return
        self.timer.stop()
        self.jobs.close()
        self.devices.close()
        event.accept()


def run_gui(adb=None, serial=None, course_path=None):
    app = QApplication(sys.argv[:1])
    app.setApplicationName("MaaCourse")
    app.setFont(QFont("Microsoft YaHei UI" if sys.platform == "win32" else "Noto Sans CJK SC", 10))
    window = MainWindow(adb, serial, course_path)
    apply_theme(app, window.settings["theme"])
    app.styleHints().colorSchemeChanged.connect(lambda _: apply_theme(app, window.settings["theme"])
                                                if window.settings["theme"] == "system" else None)
    window.show()
    app.exec()
