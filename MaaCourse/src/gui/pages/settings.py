from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QFileDialog, QHBoxLayout, QLineEdit, QStyledItemDelegate,
                               QVBoxLayout, QWidget)

from maacourse.ai import AISettings, DEEPSEEK_VISION_MODEL, KEY_NAMES, PROVIDER_LABELS
from maacourse.device import CourseError
from maacourse.diagnostics import LOG_DAYS, LOG_LEVELS, LOG_LIMITS, MIB, usage

from ...services import ai_service
from ..widgets import ComboBox, button, card, field, heading, icon_tile, line, page_layout, text


class LogOptionDelegate(QStyledItemDelegate):
    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.text = ("✓  " if index.row() == self.parent().currentIndex() else "    ") + option.text


class SettingsPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.setObjectName("pageBody")
        self.window = window
        values = window.settings
        layout = page_layout(self)
        layout.addLayout(heading("设置", "管理设备连接、任务恢复、软件外观与 AI 学习辅助。"))
        device, section = card(compact=True)
        section.addWidget(text("设备连接", "cardTitle"))
        inputs = QHBoxLayout()
        self.adb = QLineEdit(values["adb"])
        self.adb.setPlaceholderText("留空时自动发现")
        adb_layout = field("ADB 程序路径", self.adb)
        inputs.addLayout(adb_layout, 2)
        self.serial = QLineEdit(values["serial"])
        self.serial.setPlaceholderText("例如 127.0.0.1:5555")
        inputs.addLayout(field("默认连接地址", self.serial), 1)
        inputs.addWidget(button("浏览…", self.browse), 0, Qt.AlignmentFlag.AlignBottom)
        section.addLayout(inputs)
        self.reconnect = QCheckBox("ADB 断开时尝试重连")
        self.reconnect.setChecked(values["reconnect"])
        section.addWidget(self.reconnect)
        layout.addWidget(device)
        run, section = card(compact=True)
        section.addWidget(text("运行设置", "cardTitle"))
        self.restore = QCheckBox("保留中断任务，重启后可从工作台恢复")
        self.restore.setChecked(values["restore"])
        section.addWidget(self.restore)
        row = QHBoxLayout()
        self.on_error = ComboBox()
        for label, key in [
            ("暂停队列，等待处理", "pause"),
            ("尝试恢复，仍失败时跳过并继续", "continue"),
            ("取消本设备的等待任务", "stop"),
        ]:
            self.on_error.addItem(label, key)
        self.on_error.setCurrentIndex(self.on_error.findData(values["on_error"]))
        self.on_error.currentIndexChanged.connect(self.update_on_error_hint)
        row.addLayout(field("任务失败或待核对时", self.on_error), 2)
        self.theme = ComboBox()
        for label, key in [("跟随系统", "system"), ("浅色", "light"), ("深色", "dark")]:
            self.theme.addItem(label, key)
        self.theme.setCurrentIndex(self.theme.findData(values["theme"]))
        row.addLayout(field("外观", self.theme), 1)
        section.addLayout(row)
        self.on_error_hint = text("", "muted", wrap=True)
        section.addWidget(self.on_error_hint)
        self.update_on_error_hint()
        layout.addWidget(run)
        layout.addWidget(self.diagnostics_section(values))
        ai, section = card(compact=True)
        section.addWidget(text("AI 学习辅助", "cardTitle"))
        self.enable = QCheckBox("启用学习辅助，扫描到测验时逐题生成参考答案")
        self.enable.setToolTip("解析会将单题截图发送给已配置的 AI 服务商。请在学习通填写、核对并提交。")
        self.enable.setChecked(values["ai_enabled"])
        self.enable.toggled.connect(self.toggle_ai)
        quiz_options = QHBoxLayout()
        quiz_options.addWidget(self.enable)
        self.auto_submit = QCheckBox("自动填入并原地保存草稿")
        self.auto_submit.setChecked(values["quiz_auto_fill_submit"])
        self.auto_submit.setToolTip("开启后逐题填写全部题目并在当前页保存草稿，不退出章节循环。")
        quiz_options.addWidget(self.auto_submit)
        self.auto_commit = QCheckBox("整卷核实后自动提交")
        self.auto_commit.setChecked(values["quiz_submit_after_verify"])
        self.auto_commit.setToolTip("需先开启「自动填入并原地保存草稿」；仅在整卷全部题目核实无误时自动点击提交并确认，有未核实题时自动保留人工审核。")
        self.auto_commit.toggled.connect(lambda checked: self.auto_submit.setChecked(True) if checked else None)
        quiz_options.addWidget(self.auto_commit)
        quiz_options.addStretch()
        section.addLayout(quiz_options)
        bank_options = QHBoxLayout()
        self.enable_bank = QCheckBox("启用本地题库优先匹配")
        self.enable_bank.setChecked(values["question_bank_enabled"])
        self.enable_bank.toggled.connect(lambda _: self.toggle_ai(self.enable.isChecked()))
        bank_options.addWidget(self.enable_bank)
        self.enable_ocs = QCheckBox("未命中时查询 OCS 外部题库")
        self.enable_ocs.setChecked(values["ocs_bank_enabled"])
        self.enable_ocs.toggled.connect(lambda _: self.toggle_ai(self.enable.isChecked()))
        bank_options.addWidget(self.enable_ocs)
        bank_options.addStretch()
        section.addLayout(bank_options)
        section.addWidget(text("云端服务用于题目解析与答案建议；页面定位使用截图模板与 OCR。", "muted", wrap=True))
        self.ai_form = QWidget()
        form = QVBoxLayout(self.ai_form)
        form.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.provider = ComboBox()
        for provider, label in PROVIDER_LABELS.items():
            self.provider.addItem(label, provider)
        row.addLayout(field("服务商", self.provider), 1)
        self.model = QLineEdit()
        self.model_provider = self.provider.currentData()
        self.model_drafts = {}
        self.base_url_drafts = {}
        self.model.setPlaceholderText("填写支持图像输入的模型 ID")
        row.addLayout(field("视觉模型 ID", self.model), 2)
        form.addLayout(row)
        self.base_url = QLineEdit()
        self.base_url.setMaxLength(500)
        self.base_url.setPlaceholderText("留空使用官方默认地址；支持 OpenAI 兼容网关或本地服务（如 http://127.0.0.1:11434/v1）")
        form.addLayout(field("自定义接口地址（Base URL，可选）", self.base_url))
        key_row = QHBoxLayout()
        self.key_input = QLineEdit()
        self.key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_input.setMaxLength(4096)
        self.key_input.setPlaceholderText("粘贴所选服务商的 API Key")
        key_row.addLayout(field("API Key", self.key_input), 1)
        self.clear_key_button = button("清除已存 Key", self.clear_key)
        key_row.addWidget(self.clear_key_button, 0, Qt.AlignmentFlag.AlignBottom)
        form.addLayout(key_row)
        self.key = text("", "muted", wrap=True)
        form.addWidget(self.key)
        self.provider.currentIndexChanged.connect(self.change_provider)
        row = QHBoxLayout()
        self.test_button = button("测试连接", self.test)
        row.addWidget(self.test_button)
        row.addWidget(button("开始学习解析", self.open_analysis))
        row.addStretch()
        form.addLayout(row)
        section.addWidget(self.ai_form)
        layout.addWidget(ai)
        footer = QHBoxLayout()
        self.notice = text("", "muted", wrap=True)
        footer.addWidget(self.notice, 1)
        restore = button("保存设置", self.save, "primary")
        footer.addWidget(restore)
        layout.addLayout(footer)
        layout.addStretch()
        try:
            ai_settings = AISettings.load(values.path.parent)
            self.provider.setCurrentIndex(max(0, self.provider.findData(ai_settings.provider)))
            self.model.setText(ai_settings.model or "")
            self.base_url.setText(ai_settings.base_url or "")
            self.base_url_drafts[self.provider.currentData()] = ai_settings.base_url or ""
        except (OSError, CourseError) as error:
            self.notice.setText(str(error))
        self.toggle_ai(values["ai_enabled"])
        self.update_key()

    def diagnostics_section(self, values):
        panel, layout = card()
        title = QHBoxLayout()
        title.addWidget(icon_tile("document"))
        title.addWidget(text("日志与诊断", "cardTitle"), 1)
        layout.addLayout(title)
        layout.addWidget(line())
        self.log_options = {}
        self.log_hint = text("", "muted", wrap=True)
        options = (
            ("log_level", "日志记录等级", LOG_LEVELS.items()),
            ("log_days", "日志保留时间", ((days, f"{days}天") for days in LOG_DAYS)),
            ("log_limit", "日志容量上限", ((size, f"{size} MB") for size in LOG_LIMITS)),
            ("scan_recording", "扫描录像模式", (
                ("off", "关闭录像"),
                ("on_failure", "失败时保留（推荐）"),
                ("always", "总是录像"),
            )),
        )
        for key, title, choices in options:
            row = QHBoxLayout()
            label = text(title, "fieldLabel")
            if key == "log_level":
                labels = QVBoxLayout()
                labels.addWidget(label)
                labels.addWidget(self.log_hint)
                row.addLayout(labels, 1)
            else:
                row.addWidget(label, 1)
            combo = ComboBox()
            combo.setMinimumWidth(144)
            combo.setItemDelegate(LogOptionDelegate(combo))
            label.setBuddy(combo)
            for value, name in choices:
                combo.addItem(name, value)
            combo.setCurrentIndex(combo.findData(values[key]))
            row.addWidget(combo)
            layout.addLayout(row)
            self.log_options[key] = combo
        self.log_options["log_level"].currentIndexChanged.connect(self.update_log_hint)
        self.update_log_hint()
        self.save_screenshots = QCheckBox("保留任务失败时的异常截图")
        self.save_screenshots.setChecked(values["keep_failure_screenshots"])
        layout.addWidget(self.save_screenshots)
        layout.addWidget(line())
        footer = QHBoxLayout()
        self.log_usage = text("", "muted", wrap=True)
        footer.addWidget(self.log_usage, 1)
        footer.addWidget(button("复制配置方案", self.copy_log_settings))
        layout.addLayout(footer)
        self.update_log_usage()
        return panel

    def update_log_hint(self):
        descriptions = {
            "brief": "省略周期性播放进度日志，保留关键流程和错误",
            "standard": "记录关键流程、恢复过程和错误",
            "debug": "同时启用 MaaFramework 的调试模式",
        }
        self.log_hint.setText(descriptions[self.log_options["log_level"].currentData()])

    def update_log_usage(self):
        try:
            size = usage(self.window.settings.path.parent)
            self.log_usage.setText(f"当前日志及诊断文件占用  ·  {size / MIB:.2f} MB")
        except OSError as error:
            self.log_usage.setText(f"无法读取日志占用（{error}）")

    def copy_log_settings(self):
        options = [control.currentText() for control in self.log_options.values()]
        options.append("保留异常截图" if self.save_screenshots.isChecked() else "关闭异常截图")
        QApplication.clipboard().setText("日志与诊断\n" + " · ".join(options))

    def update_on_error_hint(self):
        hints = {
            "pause": "单门课程失败或待核对时立即暂停队列，等待人工处理。",
            "continue": (
                "单门课程出错时会先返回重进、重启学习通并尝试备用样本；仍无法恢复时跳过该课程，继续下一门。"
                "断网、设备异常、疑似服务异常、人脸识别或验证码出现时仍会暂停。"
            ),
            "stop": "当前任务失败或待核对时停止并取消本设备的其余等待任务。",
        }
        self.on_error_hint.setText(hints.get(self.on_error.currentData(), ""))

    def toggle_ai(self, enabled):
        any_solver = bool(
            enabled
            or (hasattr(self, "enable_bank") and self.enable_bank.isChecked())
            or (hasattr(self, "enable_ocs") and self.enable_ocs.isChecked())
        )
        self.auto_submit.setEnabled(any_solver)
        if hasattr(self, "auto_commit"):
            self.auto_commit.setEnabled(any_solver)

    def change_provider(self):
        self.model_drafts[self.model_provider] = self.model.text()
        self.base_url_drafts[self.model_provider] = self.base_url.text()
        self.model_provider = self.provider.currentData()
        default = DEEPSEEK_VISION_MODEL if self.model_provider == "deepseek" else ""
        self.model.setText(self.model_drafts.get(self.model_provider, default))
        self.base_url.setText(self.base_url_drafts.get(self.model_provider, ""))
        self.update_key()

    def update_key(self):
        self.key_input.clear()
        provider = self.provider.currentData()
        settings = AISettings(provider, "", runtime=self.window.settings.path.parent)
        has_saved_file = settings.key_path().exists()
        try:
            if settings.saved_key():
                message = "此服务商已有本机 Key。留空保留，输入新的可替换，或点右侧按钮清除。"
            elif settings.environment_key():
                message = f"已读取 {KEY_NAMES[provider]}，也可在上方输入新的 Key。"
            else:
                message = "Key 由当前 Windows 用户加密保存，保存后立即生效。"
        except CourseError:
            message = "无法读取已保存的 Key，请重新输入或点右侧按钮清除。"
        self.key.setText(message)
        self.clear_key_button.setEnabled(has_saved_file)

    def clear_key(self):
        provider = self.provider.currentData()
        settings = AISettings(provider, "", runtime=self.window.settings.path.parent)
        try:
            settings.delete_key()
            self.update_key()
            self.notice.setText(f"已清除 {PROVIDER_LABELS[provider]} 的本机已存 API Key。")
        except OSError as error:
            self.notice.setText(f"清除 Key 失败（{error}）")

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择模拟器的 adb.exe", self.adb.text(), "ADB 程序 (adb.exe)")
        if path:
            self.adb.setText(path)

    def ai_settings(self):
        settings = AISettings(
            self.provider.currentData(),
            self.model.text().strip(),
            self.key_input.text().strip(),
            self.window.settings.path.parent,
            base_url=self.base_url.text().strip(),
        )
        settings.validate()
        return settings

    def save(self):
        try:
            if (
                self.enable.isChecked()
                or self.key_input.text().strip()
                or self.model.text().strip()
                or self.base_url.text().strip()
            ):
                self.ai_settings().save()
            self.window.save_settings(adb=self.adb.text().strip(), serial=self.serial.text().strip(),
                                      reconnect=self.reconnect.isChecked(), restore=self.restore.isChecked(),
                                      on_error=self.on_error.currentData(),
                                      theme=self.theme.currentData(), ai_enabled=self.enable.isChecked(),
                                      question_bank_enabled=self.enable_bank.isChecked(),
                                      ocs_bank_enabled=self.enable_ocs.isChecked(),
                                      quiz_auto_fill_submit=self.auto_submit.isChecked(),
                                      quiz_submit_after_verify=self.auto_commit.isChecked(),
                                      keep_failure_screenshots=self.save_screenshots.isChecked(),
                                      **{key: control.currentData() for key, control in self.log_options.items()})
            self.update_key()
            self.notice.setText("设置已保存。默认 ADB 地址会在下次连接时使用。")
        except (CourseError, OSError, ValueError) as error:
            self.notice.setText(str(error))

    def open_analysis(self):
        try:
            self.window.show_ai(self.ai_settings())
        except CourseError as error:
            self.notice.setText(str(error))

    def test(self):
        try:
            settings = self.ai_settings()
        except CourseError as error:
            self.notice.setText(str(error))
            return
        if self.window.jobs.submit(
            "ai",
            lambda: ai_service.test_connection(settings),
            lambda _: self.finish_test("连接成功，已收到测试图片的解析结果。"),
            self.finish_test,
            owner=self,
        ):
            self.test_button.setEnabled(False)
            self.notice.setText("正在发送内置测试题图片…")
        else:
            self.notice.setText("AI 正在处理另一张图片，请稍后再试。")

    def finish_test(self, message):
        self.test_button.setEnabled(True)
        self.notice.setText(message)
