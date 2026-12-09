from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ..widgets import button, card, icon_tile, line, set_role, text


_LEVEL_LABELS = {"ok": "正常", "warn": "警告", "block": "阻止"}
_LEVEL_ROLES = {"ok": "good", "warn": "warning", "block": "error"}


class DeviceCard:
    def __init__(self, select, screenshot, recheck=None):
        self.widget, layout = card(compact=True)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(icon_tile("device"))
        info = QVBoxLayout()
        info.setSpacing(3)
        self.title = text("Android 模拟器", "cardTitle")
        info.addWidget(self.title)
        self.detail = text("启动模拟器后，点击右侧按钮查找设备。", "muted", wrap=True)
        info.addWidget(self.detail)
        row.addLayout(info, 1)
        self.badge = text("未连接", "warning")
        row.addWidget(self.badge)
        self.capture = button("查看截图", screenshot)
        row.addWidget(self.capture)
        self.connect = button("连接模拟器", select, "primary")
        row.addWidget(self.connect)
        layout.addLayout(row)

        self.env_container = QWidget()
        env_layout = QVBoxLayout(self.env_container)
        env_layout.setContentsMargins(0, 4, 0, 0)
        env_layout.setSpacing(6)
        env_layout.addWidget(line())
        env_row = QHBoxLayout()
        env_row.setSpacing(8)
        self.env_badge = text("环境未检测", "pill")
        env_row.addWidget(self.env_badge)
        self.env_summary = text("", "muted", wrap=True)
        env_row.addWidget(self.env_summary, 1)
        self.env_toggle = button("查看明细", self.toggle_env_details, "link")
        env_row.addWidget(self.env_toggle)
        self.env_recheck = button("重新检测", recheck, "link") if recheck is not None else None
        if self.env_recheck is not None:
            env_row.addWidget(self.env_recheck)
        env_layout.addLayout(env_row)
        self.env_details = text("", "muted", wrap=True)
        self.env_details.hide()
        env_layout.addWidget(self.env_details)
        self.env_expanded = False
        self.env_container.hide()
        layout.addWidget(self.env_container)
        self.update(None, False)

    def toggle_env_details(self):
        self.env_expanded = not self.env_expanded
        self.env_details.setVisible(self.env_expanded)
        self.env_toggle.setText("收起明细" if self.env_expanded else "查看明细")

    def update(self, device, busy, environment=None, checking=False):
        self.capture.setVisible(device is not None)
        self.capture.setEnabled(not busy)
        self.connect.setEnabled(not busy)
        self.connect.setText("更换连接" if device else "连接模拟器")
        self.badge.setText("已连接" if device else "未连接")
        set_role(self.badge, "good" if device else "warning")
        if device:
            width, height = device.size
            self.detail.setText(f"{device.address}  ·  {width} × {height}  ·  {device.method}")
        else:
            self.detail.setText("启动模拟器后，点击右侧按钮查找设备。")

        self.env_container.setVisible(device is not None)
        if self.env_recheck is not None:
            self.env_recheck.setEnabled(device is not None and not busy)
        if device is None:
            self.env_expanded = False
            self.env_details.hide()
            return
        if checking and environment is None:
            self.env_badge.setText("环境检测中")
            set_role(self.env_badge, "pill")
            self.env_summary.setText("正在检查屏幕比例、深色模式、字体、版本与网络…")
            self.env_toggle.setVisible(False)
            self.env_details.hide()
            return
        if environment is None:
            self.env_badge.setText("未自检")
            set_role(self.env_badge, "pill")
            self.env_summary.setText("点击「重新检测」运行环境自检。")
            self.env_toggle.setVisible(False)
            self.env_details.hide()
            return
        level = environment.level()
        self.env_badge.setText({"ok": "环境正常", "warn": "环境警告", "block": "环境阻止"}[level])
        set_role(self.env_badge, _LEVEL_ROLES[level])
        blocks = environment.by_level("block")
        warns = environment.by_level("warn")
        if blocks:
            self.env_summary.setText(f"存在 {len(blocks)} 项阻止问题：{environment.blocking_summary()}")
        elif warns:
            self.env_summary.setText(f"通过基本检查，有 {len(warns)} 项警告（允许运行）")
        else:
            self.env_summary.setText("所有环境检查项均通过，可以运行。")
        lines = [f"[{_LEVEL_LABELS.get(c.level, c.level)}] {c.message}" for c in environment.checks]
        self.env_details.setText("\n".join(lines))
        self.env_toggle.setVisible(bool(lines))
        self.env_details.setVisible(self.env_expanded and bool(lines))
        self.env_toggle.setText("收起明细" if self.env_expanded else "查看明细")
