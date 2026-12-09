from datetime import datetime

from PySide6.QtWidgets import QBoxLayout, QHBoxLayout, QWidget

from maacourse.tasks import QUIZ_WAIT_STATES

from ..components.device_card import DeviceCard
from ..components.log_panel import LogPanel
from ..components.progress_card import ProgressCard
from ..components.task_queue import TaskQueue
from ..widgets import button, card, heading, icon, page_layout, text


class Dashboard(QWidget):
    def __init__(self, window):
        super().__init__()
        self.setObjectName("pageBody")
        self.window = window
        layout = page_layout(self)
        header_actions = QHBoxLayout()
        header_actions.setSpacing(8)
        header_actions.addWidget(button("本次运行报告", window.show_run_report))
        header_actions.addWidget(button("学习记录", window.show_history))
        actions_widget = QWidget()
        actions_widget.setLayout(header_actions)
        layout.addLayout(heading("工作台", "连接模拟器、选择课程，按队列顺序运行。", actions_widget))
        self.device = DeviceCard(window.select_device, window.preview_device, window.run_environment_check)
        layout.addWidget(self.device.widget)
        self.hint_box, hint_layout = card(compact=True)
        hint_layout.setContentsMargins(13, 6, 13, 6)
        guide = QHBoxLayout()
        self.hint = text("", "muted", wrap=True)
        guide.addWidget(self.hint, 1)
        self.restore = button("恢复上次任务", window.restore_task, "link")
        guide.addWidget(self.restore)
        self.plan = button("查看计划", window.show_plan, "link")
        guide.addWidget(self.plan)
        self.quiz = button("解析测验截图", window.show_quiz_ai, "link")
        guide.addWidget(self.quiz)
        self.quiz_check = button("核对提交结果", window.continue_quiz, "link")
        guide.addWidget(self.quiz_check)
        self.documents = button("查看讲义和课件", window.view_documents, "link")
        self.documents.setToolTip("勾选一门课程。自动选择章节时，点击后可挑选章节。")
        guide.addWidget(self.documents)
        self.chapter_sync = button("同步章节进度", window.sync_chapters, "link")
        self.chapter_sync.setToolTip("勾选一门课程，并在学习通打开这门课的「章节」目录。")
        guide.addWidget(self.chapter_sync)
        hint_layout.addLayout(guide)
        layout.addWidget(self.hint_box)
        self.queue = TaskQueue(lambda: window.show_page(1), lambda: window.enqueue(scheduled=True))
        self.queue.changed.connect(window.save_queue)
        self.queue.mode.currentIndexChanged.connect(lambda _: window.refresh())
        self.queue.chapter.currentIndexChanged.connect(lambda _: window.refresh())
        self.progress = ProgressCard()
        self.references = button("参考答案", window.show_quiz_references, "link")
        self.progress.widget.layout().insertWidget(2, self.references)
        self.columns = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.columns.setSpacing(14)
        self.columns.addWidget(self.queue, 3)
        self.columns.addWidget(self.progress.widget, 2)
        layout.addLayout(self.columns, 1)
        controls = QHBoxLayout()
        controls.setSpacing(9)
        self.start = button("开始任务", window.start_or_continue, "primary")
        self.start.setIcon(icon("play", "white", 18))
        self.start.setMinimumHeight(43)
        self.pause = button("暂停", window.pause_or_resume)
        self.pause.setMinimumHeight(43)
        self.stop = button("停止", window.stop_tasks)
        self.stop.setMinimumHeight(43)
        controls.addWidget(self.start, 3)
        controls.addWidget(self.pause, 1)
        controls.addWidget(self.stop, 1)
        layout.addLayout(controls)
        self.log = LogPanel(window.preview_file)
        layout.addWidget(self.log.widget)

    def resizeEvent(self, event):
        direction = QBoxLayout.Direction.TopToBottom if event.size().width() < 764 else QBoxLayout.Direction.LeftToRight
        if self.columns.direction() != direction:
            self.columns.setDirection(direction)
        super().resizeEvent(event)

    def render(self, device, device_busy, task, active, pending, recovery, review, held, available, observation,
               badges, unknown_progress, operation=None, environment=None, env_checking=False, inventories=None,
               has_recent_tasks=None):
        self.device.update(device, device_busy or active is not None, environment, env_checking)
        self.queue.update_status(device, task, pending, badges, unknown_progress, inventories)
        self.progress.render(task, observation, len(pending), operation)
        has_refs = bool(task or has_recent_tasks) if has_recent_tasks is not None else bool(
            task or (self.window.tasks and self.window.tasks.store.recent())
        )
        self.references.setEnabled(has_refs)
        self.restore.setVisible(bool(recovery and not active))
        self.plan.setVisible(bool(pending))
        self.start.setText("继续队列" if held and pending else "开始任务")
        env_blocked = bool(environment is not None and environment.level() == "block")
        selected = len(self.queue.checked())
        allowed = bool(device and available and not active and not device_busy and not env_blocked)
        mode = self.queue.mode.currentData()
        mode_ok = mode == "watch" or selected == 1
        self.start.setEnabled(allowed and ((held and bool(pending)) or (selected > 0 and mode_ok)))
        self.queue.save_schedule.setEnabled(allowed and selected > 0 and mode_ok and mode != "monitor")
        self.queue.timer.setEnabled(mode != "monitor")
        if mode == "monitor":
            self.queue.timer.setChecked(False)
        self.queue.chapter.setEnabled(mode != "monitor")
        viewing_documents = self.window.document_control
        syncing_chapters = self.window.chapter_sync_control
        auxiliary = viewing_documents or syncing_chapters
        self.documents.setEnabled(bool(device and not device_busy and not active and selected == 1))
        self.chapter_sync.setEnabled(bool(device and self.window.history and not device_busy and not active
                                          and selected == 1))
        self.stop.setEnabled(bool(auxiliary and not auxiliary.cancel.is_set())
                             or bool(not auxiliary and (active or pending) and available))
        quiz = bool(active and active["state"] in QUIZ_WAIT_STATES)
        pipeline_confirm = bool(active and active["state"] == "awaiting_pipeline")
        retry_quiz = bool(quiz and active["state"] == "quiz_retry")
        self.quiz.setVisible(quiz)
        self.quiz.setEnabled(quiz and not device_busy)
        self.quiz_check.setVisible(retry_quiz)
        self.quiz_check.setEnabled(retry_quiz and not device_busy)
        paused = bool(active and active["state"] == "paused")
        self.pause.setEnabled(((quiz or pipeline_confirm) and not device_busy)
                              or bool(active and active["state"] in {"running", "paused"})
                              or bool(review and allowed))
        if pipeline_confirm:
            self.pause.setText("继续流程")
        elif retry_quiz:
            self.pause.setText("重试测验解析")
        elif quiz:
            self.pause.setText("核对提交结果")
        else:
            self.pause.setText("恢复任务" if paused or review else "暂停")
        if syncing_chapters:
            message = "正在扫描章节目录的绿勾和橙色任务点。可点击「停止」。"
        elif viewing_documents:
            message = "正在查看讲义和课件。可点击「停止」保留当前页面。"
        elif not available:
            message = "任务引擎暂不可用。请查看运行日志，确认是否有另一个 MaaCourse 窗口。"
        elif not device:
            message = "先连接模拟器。连接成功后，再勾选要运行的课程。"
        elif env_blocked:
            message = f"环境自检未通过，已阻止开始：{environment.blocking_summary()}"
        elif pipeline_confirm:
            message = "请按当前任务的提示操作。完成后点击「继续流程」。"
        elif retry_quiz:
            message = "回到原测验页面后可重试解析。若已在模拟器提交，请核对提交结果。"
        elif quiz:
            message = "请在模拟器填写并提交。看到「已完成」后点击「核对提交结果」。"
        elif active:
            message = "自动化正在运行。暂停和停止会保留学习通当前页面。"
        elif review:
            message = "请查看日志并确认学习通可用，再点击「恢复任务」重新检查原章节。"
        elif recovery:
            message = "上次任务中断，可从恢复入口重新识别学习通当前页面。"
        elif held:
            message = "队列已暂停。请根据日志处理异常，再继续队列或重新开始任务。"
        elif not selected:
            message = "在任务队列勾选课程。还没有配置课程时，可先添加或导入。"
        elif not mode_ok:
            message = "当前执行方式需要只勾选一门课程。"
        elif mode == "monitor":
            message = "请先在学习通打开所选课程的视频。结束后需手动核对原视频任务点。"
        else:
            message = "已就绪。请确认学习通已登录，并停在首页、「我学的课」或课程页面。"
        self.hint.setText(message)
        if pending:
            stamp = datetime.fromtimestamp(pending[0]["scheduled"]).strftime("%m-%d %H:%M")
            self.queue.scheduled.setText(f"等待执行 {len(pending)} 项 · 最早安排 {stamp} · 定时启动需保持窗口打开")
        self.queue.scheduled.setVisible(bool(pending))
