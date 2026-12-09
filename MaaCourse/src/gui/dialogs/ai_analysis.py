from PySide6.QtWidgets import QDialog, QHBoxLayout, QPlainTextEdit, QVBoxLayout

from maacourse.ai import PROVIDER_LABELS

from ...services import ai_service
from ..components.image_selector import ImageSelector, open_image
from ..widgets import button, heading, text


class AnalysisDialog(QDialog):
    def __init__(self, window, settings, *, quiz_task_id=None):
        super().__init__(window)
        self.window = window
        self.settings = settings
        self.quiz_task_id = quiz_task_id
        self.full_allowed = False
        self.image_revision = 0
        self.setWindowTitle("AI 学习解析 · MaaCourse")
        self.resize(880, 600)
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 20)
        provider = PROVIDER_LABELS[settings.provider]
        root.addLayout(heading("AI 学习解析", f"所选图片会在点击发送后交给 {provider}。截图时请框选题目区域。"))
        actions = QHBoxLayout()
        capture = button("截取模拟器画面", self.capture)
        capture.setEnabled(window.devices.current is not None and (quiz_task_id is not None or not window.task_active()))
        actions.addWidget(capture)
        actions.addWidget(button("导入练习题图片…", self.import_picture))
        actions.addStretch()
        root.addLayout(actions)
        body = QHBoxLayout()
        self.picture = ImageSelector()
        self.picture.selected.connect(lambda *_: self.update_send())
        body.addWidget(self.picture, 1)
        self.result = QPlainTextEdit()
        self.result.setReadOnly(True)
        self.result.setPlaceholderText("参考答案和解释会显示在这里，供你复核。")
        body.addWidget(self.result, 1)
        root.addLayout(body, 1)
        footer = QHBoxLayout()
        self.notice = text("", "muted", wrap=True)
        footer.addWidget(self.notice, 1)
        self.send_button = button("发送所选图片", self.send, "primary")
        footer.addWidget(self.send_button)
        footer.addWidget(button("关闭", self.reject))
        root.addLayout(footer)
        self.window.jobs.changed.connect(self.update_send)
        self.finished.connect(self._cleanup)
        self.update_send()

    def _cleanup(self):
        try:
            self.window.jobs.changed.disconnect(self.update_send)
        except (RuntimeError, TypeError):
            pass

    def update_send(self):
        ready = self.picture.source is not None and (self.full_allowed or self.picture.crop is not None)
        busy = self.window.jobs.busy("ai")
        self.picture.setEnabled(not busy)
        self.send_button.setEnabled(ready and not busy)

    def capture(self):
        self.notice.setText("正在获取模拟器画面…")
        self.window.capture_image(self.set_screenshot, self.finish, quiz_task_id=self.quiz_task_id,
                                  for_analysis=True, owner=self)

    def import_picture(self):
        try:
            if picture := open_image(self):
                self.set_image(picture, True)
        except (OSError, ValueError) as error:
            self.finish(str(error))

    def set_screenshot(self, screenshot):
        picture, selection = screenshot
        self.set_image(picture, False, selection=selection)

    def set_image(self, picture, full_allowed, *, selection=None):
        self.image_revision += 1
        self.full_allowed = full_allowed
        self.picture.set_image(picture, crop=selection)
        if selection:
            message = "已框选测验内容。可以拖动缩小到一题，并保留完整选项。"
        elif full_allowed:
            message = "可直接发送导入的图片，也可拖动框选其中的题目。"
        else:
            message = "在截图上按住鼠标左键拖动，框选题目和完整选项。"
        self.notice.setText(message)
        self.result.clear()
        self.update_send()

    def send(self):
        picture = self.picture.cropped(full=self.full_allowed)
        revision = self.image_revision

        def show_result(result):
            if revision == self.image_revision:
                self.show_result(result)

        def show_error(message):
            if revision == self.image_revision:
                self.finish(message)

        if picture is not None and self.window.jobs.submit("ai", lambda: ai_service.analyze(self.settings, picture),
                                                          show_result, show_error, owner=self):
            self.notice.setText("正在分析选中的图片…")
            self.update_send()

    def show_result(self, result):
        answers = "、".join(result.answer) or "需要补充题目信息"
        self.result.setPlainText(f"{result.question}\n\n参考答案  {answers}\n\n解析\n{result.explanation}")
        self.finish("解析已返回，请结合课程内容复核。")

    def finish(self, message):
        self.notice.setText(message)
        self.update_send()
