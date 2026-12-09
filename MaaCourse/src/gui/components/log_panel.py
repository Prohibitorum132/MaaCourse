from datetime import datetime
from html import escape
from pathlib import Path
from textwrap import wrap

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QHeaderView, QTreeWidget, QTreeWidgetItem

from ..widgets import button, card, text


class LogPanel:
    def __init__(self, open_image):
        self.widget, layout = card(compact=True)
        header = QHBoxLayout()
        header.addWidget(text("运行日志", "cardTitle"))
        self.summary = text("暂无事件", "muted")
        header.addWidget(self.summary, 1)
        self.view_image = button("查看异常截图", self.open_selected)
        self.task_screenshot = None
        self.view_image.setEnabled(False)
        header.addWidget(self.view_image)
        self.toggle = button("收起", self.toggle_body, "link")
        header.addWidget(self.toggle)
        layout.addLayout(header)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["时间", "类型", "详情"])
        self.tree.setRootIsDecorated(False)
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.tree.setColumnWidth(0, 76)
        self.tree.setColumnWidth(1, 65)
        self.tree.setFixedHeight(238)
        self.tree.currentItemChanged.connect(self.update_image_button)
        self.tree.itemDoubleClicked.connect(lambda *_: self.open_selected(use_fallback=False))
        layout.addWidget(self.tree)
        self.open_image = open_image

    def toggle_body(self):
        show = self.tree.isHidden()
        self.tree.setVisible(show)
        self.view_image.setVisible(show)
        self.toggle.setText("收起" if show else "展开")

    def selected_path(self):
        row = self.tree.currentItem()
        return row.data(0, Qt.ItemDataRole.UserRole) if row else None

    def set_task_screenshot(self, path):
        self.task_screenshot = path
        self.update_image_button()

    def screenshot_path(self, use_fallback=True):
        for path in (self.selected_path(), self.task_screenshot if use_fallback else None):
            if path and Path(path).is_file():
                return path
        return None

    def update_image_button(self, *_):
        self.view_image.setEnabled(self.screenshot_path() is not None)

    def open_selected(self, *, use_fallback=True):
        if path := self.screenshot_path(use_fallback):
            self.open_image(path)

    def add(self, kind, message, screenshot=None, at=None):
        stamp = (datetime.fromtimestamp(at) if at is not None else datetime.now()).strftime("%H:%M:%S")
        row = QTreeWidgetItem([stamp, kind, message])
        lines = [escape(line) for paragraph in message.splitlines() for line in wrap(paragraph, width=48)]
        row.setToolTip(2, "<qt>" + "<br>".join(lines) + "</qt>")
        if screenshot:
            row.setData(0, Qt.ItemDataRole.UserRole, str(screenshot))
            row.setToolTip(1, "双击打开对应截图")
        self.tree.insertTopLevelItem(0, row)
        self.summary.setText(f"{kind} · {message}"[:62])
        if self.tree.topLevelItemCount() > 180:
            self.tree.takeTopLevelItem(180)
