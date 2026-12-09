from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout

from ...services import maa_service
from ..widgets import button, card, field, heading, text


class DeviceSelector(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("连接模拟器 · MaaCourse")
        self.resize(640, 480)
        self.device = None
        self.manual = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(23, 22, 23, 20)
        outer.setSpacing(13)
        outer.addLayout(heading("连接模拟器", "先启动 Android 模拟器，并打开已登录的学习通。"))
        panel, layout = card()
        bar = QHBoxLayout()
        bar.addWidget(text("发现的设备", "cardTitle"), 1)
        self.refresh = button("重新检测", self.scan)
        bar.addWidget(self.refresh)
        layout.addLayout(bar)
        self.devices = QListWidget()
        self.devices.setAccessibleName("检测到的设备")
        self.devices.setMinimumHeight(100)
        self.devices.currentItemChanged.connect(self.device_selected)
        self.devices.itemDoubleClicked.connect(lambda *_: self.connect())
        layout.addWidget(self.devices, 1)
        self.manual_button = button("手动填写 ADB 连接", self.toggle_manual, "link")
        layout.addWidget(self.manual_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.manual_panel, fields = card(compact=True)
        adb_row = QHBoxLayout()
        self.adb = QLineEdit(window.adb_override or window.settings["adb"])
        self.adb.setPlaceholderText("自动查找")
        adb_row.addWidget(self.adb, 1)
        adb_row.addWidget(button("浏览…", self.browse))
        adb_label = text("ADB 程序", "fieldLabel")
        adb_label.setBuddy(self.adb)
        fields.addWidget(adb_label)
        fields.addLayout(adb_row)
        self.address = QLineEdit(window.serial_override or window.settings["serial"])
        self.address.setPlaceholderText("例如 127.0.0.1:5555")
        fields.addLayout(field("设备地址或序列号", self.address))
        layout.addWidget(self.manual_panel)
        self.manual_panel.hide()
        outer.addWidget(panel, 1)
        self.notice = text("", "muted", wrap=True)
        outer.addWidget(self.notice)
        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(button("取消", self.reject))
        self.submit = button("连接选中设备", self.connect, "primary")
        self.submit.setEnabled(False)
        footer.addWidget(self.submit)
        outer.addLayout(footer)
        self._closed = False
        self.finished.connect(self._mark_closed)
        QTimer.singleShot(0, self._initial_scan)

    def _mark_closed(self):
        self._closed = True

    def _initial_scan(self):
        if not self._closed:
            self.scan()

    def browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择模拟器的 adb.exe", self.adb.text(), "ADB 程序 (adb.exe)")
        if path:
            self.adb.setText(path)
            self.scan()

    def toggle_manual(self):
        self.manual = not self.manual
        self.manual_panel.setVisible(self.manual)
        self.manual_button.setText("收起手动连接" if self.manual else "手动填写 ADB 连接")
        self.update_buttons()

    def device_selected(self, item, _previous):
        if item and not self.manual:
            self.address.setText(item.data(Qt.ItemDataRole.UserRole)[0])
        self.update_buttons()

    def update_buttons(self, busy=False):
        self.refresh.setEnabled(not busy)
        self.manual_button.setEnabled(not busy)
        self.devices.setEnabled(not busy)
        self.manual_panel.setEnabled(not busy)
        self.submit.setText("连接此地址" if self.manual else "连接选中设备")
        self.submit.setEnabled(not busy and (self.manual or self.devices.currentItem() is not None))

    def scan(self):
        adb = self.adb.text().strip()
        preferred = self.address.text()
        self.update_buttons(True)
        self.notice.setText("正在查找已启动的模拟器…")
        self.window.jobs.submit("device", lambda: maa_service.discover(adb),
                                lambda devices: self.show_devices(devices, preferred), self.failed, owner=self)

    def show_devices(self, devices, preferred):
        self.devices.clear()
        for device in devices:
            row = QListWidgetItem(f"Android 模拟器   ·   {device.address}")
            row.setToolTip(str(device.adb_path))
            row.setData(Qt.ItemDataRole.UserRole, (device.address, str(device.adb_path)))
            self.devices.addItem(row)
            if device.address == preferred:
                self.devices.setCurrentItem(row)
        if self.devices.count() and self.devices.currentItem() is None:
            self.devices.setCurrentRow(0)
        self.notice.setText("选择要使用的模拟器，再点击连接。" if devices else
                            "没有发现设备。请确认模拟器已启动，也可以手动填写 ADB 路径和地址。")
        self.update_buttons()

    def connect(self):
        if self.window.jobs.busy("device"):
            return
        if self.manual:
            address, adb = self.address.text().strip(), self.adb.text().strip()
            if not address:
                self.notice.setText("请输入设备地址或序列号。")
                self.address.setFocus()
                return
            method = "手动连接"
        else:
            row = self.devices.currentItem()
            if row is None:
                return
            address, adb = row.data(Qt.ItemDataRole.UserRole)
            method = "自动发现"
        self.update_buttons(True)
        self.notice.setText("正在连接并读取设备画面…")
        self.window.jobs.submit(
            "device",
            lambda: self.window.devices.connect(adb, address, method),
            self.connected,
            self.failed,
            owner=self,
            on_abandoned=lambda dev: dev.handle.close(),
        )

    def connected(self, device):
        if self.isVisible():
            self.device = device
            self.accept()
        else:
            device.handle.close()

    def failed(self, message):
        self.notice.setText(message)
        self.update_buttons()
