from time import monotonic, time

from PySide6.QtWidgets import QHBoxLayout, QProgressBar, QVBoxLayout

from maacourse.player import PROBE_INTERVAL, estimated_position, format_time
from maacourse.tasks import QUIZ_WAIT_STATES, STATES

from ..widgets import card, icon_tile, line, set_role, text


class ProgressCard:
    def __init__(self):
        self.widget, layout = card()
        row = QHBoxLayout()
        row.addWidget(icon_tile("play"))
        row.addWidget(text("当前任务", "cardTitle"), 1)
        self.badge = text("空闲", "pill")
        row.addWidget(self.badge)
        layout.addLayout(row)
        self.name = text("等待开始", "courseTitle", wrap=True)
        layout.addWidget(self.name)
        self.chapter = text("", "muted", wrap=True)
        layout.addWidget(self.chapter)
        self.detail = text("开始任务后，这里会显示当前步骤和播放器状态。", "muted", wrap=True)
        layout.addWidget(self.detail)
        layout.addSpacing(4)
        timeline = QHBoxLayout()
        self.times = text("", "muted")
        self.percent = text("—", "metric")
        timeline.addWidget(self.times, 1)
        timeline.addWidget(self.percent)
        layout.addLayout(timeline)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.progress.setAccessibleName("学习通播放器进度")
        layout.addWidget(self.progress)
        layout.addSpacing(6)
        layout.addWidget(line())
        metrics = QHBoxLayout()
        for title, attribute in (("任务时长", "elapsed"), ("等待任务", "waiting")):
            column = QVBoxLayout()
            column.setSpacing(3)
            column.addWidget(text(title, "muted"))
            metric = text("—", "fieldLabel")
            setattr(self, attribute, metric)
            column.addWidget(metric)
            metrics.addLayout(column, 1)
        layout.addLayout(metrics)
        layout.addStretch(1)

    def render(self, task, observation, count, operation=None):
        state = task["state"] if task else ""
        quiz = state in QUIZ_WAIT_STATES or bool(task and observation and observation[1] == "chapter_scanned"
                                                and state in {"running", "paused"})
        self.badge.setText(STATES.get(state, "空闲"))
        if quiz and state == "running":
            self.badge.setText("测验中")
        set_role(self.badge, {"running": "good", "failed": "error", "needs_review": "warning",
                              "paused": "warning", "awaiting_quiz": "warning", "quiz_retry": "warning",
                              "awaiting_pipeline": "warning",
                              "interrupted": "warning"}.get(state, "pill"))
        self.name.setText(task["course_name"] if task else "等待开始")
        chapter = (observation[0] if observation else None) or (task["chapter"] if task else None)
        self.chapter.setText(f"章节 {chapter}" if chapter else "尚未定位章节")
        self.chapter.setVisible(bool(task))
        detail = task["detail"] if task else "开始任务后，这里会显示当前步骤和播放器状态。"
        if operation is not None:
            elapsed = monotonic() - operation.started
            if state == "stopping" or elapsed >= 3:
                detail = f"{detail}\n{operation.name} · 等待 {elapsed:.0f} 秒，上限 {operation.timeout:g} 秒"
        self.detail.setText(detail)
        position, duration = observation[2:4] if observation else (None, None)
        known = position is not None and duration is not None and duration > 0
        estimated = bool(known and position < duration and state == "running"
                         and observation[1] in {"playing", "playing_estimated"})
        if estimated and observation[4] is not None:
            position = estimated_position(position, duration, min(PROBE_INTERVAL, time() - observation[4]))
        prefix = "约 " if estimated else ""
        self.times.setText(f"{prefix}{format_time(position)} / {format_time(duration)}" if known else "播放器时间未读取")
        value = min(99 if estimated else 100, max(0, round(100 * position / duration))) if known else 0
        self.progress.setValue(value)
        self.percent.setText(f"{value}%" if known else "—")
        self.times.setVisible(not quiz)
        self.progress.setVisible(not quiz)
        self.percent.setVisible(not quiz)
        self.waiting.setText(f"{count} 项")
        elapsed = int((task["finished"] or time()) - task["started"]) if task and task["started"] else None
        self.elapsed.setText(format_time(max(0, elapsed)) if elapsed is not None else "—")
