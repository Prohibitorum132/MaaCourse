"""MPE Recorder-style live action recorder dialog for MaaCourse Pipeline Studio.

Users can operate the connected emulator directly by clicking or swiping on the live screen
preview. While recording is active, each interaction captures the underlying UI tree node
(plus a small cropped template patch as fallback), executes the action on the device, refreshes
the screen, and converts the recorded sequence into a cleanly wired node chain on the canvas.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import time

from PIL import Image
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from maacourse.layouts import encode_template
from maacourse.page_preview import MAX_FRAME_PIXELS, preview_scale
from ..components.image_selector import open_image, to_qimage
from ..widgets import ComboBox, button, card, set_role, text


@dataclass
class RecordedStep:
    kind: str  # "tap" | "swipe" | "back" | "wait"
    x: float = 0.5
    y: float = 0.5
    px: int = 0
    py: int = 0
    ui_label: str = ""
    ui_id: str = ""
    ui_web: bool = False
    template_b64: str | None = None
    strategy: str = "ui_node"  # "ui_node" | "template" | "point"
    direction: str = "down"
    distance: float = 0.45
    lane: float = 0.50
    seconds: float = 1.5

    def summary(self) -> str:
        if self.kind == "tap":
            if self.strategy == "ui_node" and (self.ui_label or self.ui_id):
                target = self.ui_label or f"#{self.ui_id}"
                return f"点击控件「{target[:16]}」"
            if self.strategy == "template" and self.template_b64:
                return f"点击截取图标 ({self.px}, {self.py})"
            return f"点击坐标 ({self.x:.2f}, {self.y:.2f})"
        if self.kind == "swipe":
            dm = {"down": "向下滚动", "up": "向上滚动", "left": "向左滑动", "right": "向右滑动"}
            return f"{dm.get(self.direction, '滚动')} {round(self.distance * 100)}%"
        if self.kind == "back":
            return "返回上一页"
        if self.kind == "wait":
            return f"等待 {self.seconds:.1f} 秒"
        return self.kind

    def strategy_label(self) -> str:
        if self.kind != "tap":
            return ""
        return {"ui_node": "控件识别", "template": "图标模板", "point": "固定坐标"}.get(self.strategy, "")

    def to_pipeline_node(self) -> dict:
        if self.kind == "tap":
            if self.strategy == "ui_node" and (self.ui_label or self.ui_id):
                if self.ui_label:
                    mode, val = "contains", self.ui_label
                else:
                    mode, val = "id", self.ui_id
                title = f"点「{val[:10]}」"
                return {
                    "type": "find_ui_node",
                    "title": title,
                    "params": {
                        "mode": mode,
                        "value": val,
                        "exclude_text": "",
                        "relative_to_last": "none",
                        "web": bool(self.ui_web),
                        "region": None,
                        "click_after": True,
                    },
                }
            if self.strategy == "template" and self.template_b64:
                return {
                    "type": "find_template",
                    "title": "点图标模板",
                    "params": {
                        "value": self.template_b64,
                        "sample": None,
                        "relative_to_last": "none",
                        "threshold": 0.85,
                        "region": [0.0, 0.0, 1.0, 1.0],
                        "click_after": True,
                    },
                }
            return {
                "type": "click",
                "title": f"点击({self.x:.2f},{self.y:.2f})",
                "params": {
                    "target": "fixed_point",
                    "x": round(self.x, 4),
                    "y": round(self.y, 4),
                    "offset_x": 0,
                    "offset_y": 0,
                    "wait_after": 0.7,
                },
            }
        if self.kind == "swipe":
            dm = {"down": "向下翻页", "up": "向上翻页", "left": "向左滑", "right": "向右滑"}
            return {
                "type": "scroll",
                "title": dm.get(self.direction, "滚动翻页"),
                "params": {
                    "direction": self.direction,
                    "distance": round(min(0.85, max(0.10, self.distance)), 2),
                    "lane": round(min(0.85, max(0.15, self.lane)), 2),
                    "settle": 0.55,
                },
            }
        if self.kind == "back":
            return {
                "type": "back",
                "title": "返回上一页",
                "params": {"count": 1, "wait_after": 0.8},
            }
        return {
            "type": "wait",
            "title": f"等待 {self.seconds:.1f}s",
            "params": {"seconds": round(float(self.seconds), 1)},
        }


def crop_tap_template(image: Image.Image, px: int, py: int, radius: int = 34) -> str | None:
    """Crop a small template patch around (px, py) and encode it for find_template fallback."""
    if image is None:
        return None
    w, h = image.size
    left = max(0, px - radius)
    top = max(0, py - radius)
    right = min(w, px + radius)
    bottom = min(h, py + radius)
    if right - left < 12 or bottom - top < 12:
        return None
    patch = image.crop((left, top, right, bottom))
    scale = preview_scale(image.size)
    resized = patch.resize(tuple(max(6, round(s * scale)) for s in patch.size), Image.Resampling.LANCZOS)
    try:
        return encode_template(resized)
    except ValueError:
        return None


def hit_test_snapshot(snapshot, image_size: tuple[int, int], px: int, py: int):
    """Find the smallest visible labeled/ID UI node covering (px, py)."""
    if snapshot is None:
        return None, None
    hits = []
    for node in snapshot.nodes:
        if not node.visible or (not node.label and not node.resource_id):
            continue
        box = snapshot.box(node, image_size)
        if box and box[0] <= px <= box[0] + box[2] and box[1] <= py <= box[1] + box[3]:
            hits.append((box[2] * box[3], 0 if node.web else 1, node, box))
    if not hits:
        return None, None
    hits.sort(key=lambda item: (item[0], item[1]))
    _, _, best, box = hits[0]
    return best, box


class RecorderScreenCanvas(QWidget):
    """Interactive zoomed emulator viewport supporting direct tap, swipe, and live UI-node hover highlight."""

    tapped = Signal(int, int)
    swiped = Signal(int, int, int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(360, 420)
        self.source: Image.Image | None = None
        self.qimage = QImage()
        self.snapshot = None
        self.zoom = 1.0
        self.recording = False
        self.hover_box: tuple[int, int, int, int] | None = None
        self.hover_label = ""
        self._press_img_pt: tuple[int, int] | None = None
        self._drag_img_pt: tuple[int, int] | None = None
        self._last_tap_pt: tuple[int, int] | None = None

    def set_frame(self, image: Image.Image | None, snapshot=None):
        self.source = image
        self.qimage = to_qimage(image) if image is not None else QImage()
        self.snapshot = snapshot
        self.hover_box = None
        self.hover_label = ""
        self._update_canvas_size()
        self.update()

    def set_zoom(self, zoom: float):
        self.zoom = max(0.4, min(2.0, zoom))
        self._update_canvas_size()
        self.update()

    def _update_canvas_size(self):
        if self.source is None:
            self.setMinimumSize(480, 520)
            return
        # Fit nicely at 100% zoom to ~640px height on desktop screens
        base_scale = min(1.0, 640.0 / max(1, self.source.height))
        dw = round(self.source.width * base_scale * self.zoom) + 36
        dh = round(self.source.height * base_scale * self.zoom) + 36
        self.setMinimumSize(QSize(max(360, dw), max(420, dh)))

    def _image_rect(self) -> QRectF:
        if self.qimage.isNull():
            return QRectF()
        base_scale = min(1.0, 640.0 / max(1, self.qimage.height()))
        scale = base_scale * self.zoom
        # If widget is smaller than zoomed size, fit inside widget cleanly
        avail_w = max(40, self.width() - 28)
        avail_h = max(40, self.height() - 28)
        if self.zoom == 1.0:
            scale = min(avail_w / self.qimage.width(), avail_h / self.qimage.height())
        w = self.qimage.width() * scale
        h = self.qimage.height() * scale
        return QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h)

    def _to_image_coords(self, pos: QPointF) -> tuple[int, int] | None:
        rect = self._image_rect()
        if rect.isEmpty() or not rect.contains(pos):
            return None
        ix = round((pos.x() - rect.x()) * self.qimage.width() / rect.width())
        iy = round((pos.y() - rect.y()) * self.qimage.height() / rect.height())
        return max(0, min(self.qimage.width() - 1, ix)), max(0, min(self.qimage.height() - 1, iy))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        dark = self.palette().window().color().lightness() < 128
        painter.fillRect(self.rect(), QColor("#1A202B") if dark else QColor("#F1F5F9"))
        if self.source is None or self.qimage.isNull():
            painter.setPen(QColor("#94A3B8") if dark else QColor("#64748B"))
            painter.drawText(
                self.rect().adjusted(30, 30, -30, -30),
                int(Qt.AlignmentFlag.AlignCenter) | int(Qt.TextFlag.TextWordWrap),
                "连接设备后自动显示画面\n画面加载后即可直接点击或滑动操作设备\n（也可点右上角「导入截图…」进行离线草稿录制）",
            )
            return

        rect = self._image_rect()
        # Subtle frame shadow & recording indicator ring
        idle_ring = "#3B4758" if dark else "#CBD5E1"
        painter.setPen(QPen(QColor("#EF4444" if self.recording else idle_ring), 3 if self.recording else 1.5))
        painter.setBrush(QColor("#0F172A"))
        painter.drawRect(rect.adjusted(-2, -2, 2, 2))
        painter.drawImage(rect, self.qimage)

        sx = rect.width() / self.qimage.width()
        sy = rect.height() / self.qimage.height()

        if self.hover_box is not None:
            bx, by, bw, bh = self.hover_box
            hr = QRectF(rect.x() + bx * sx, rect.y() + by * sy, bw * sx, bh * sy)
            painter.setPen(QPen(QColor("#2563EB"), 2))
            painter.setBrush(QColor(37, 99, 235, 32))
            painter.drawRect(hr)

        if self._last_tap_pt is not None:
            tx, ty = self._last_tap_pt
            pt = QPointF(rect.x() + tx * sx, rect.y() + ty * sy)
            painter.setPen(QPen(QColor("#EF4444" if self.recording else "#16A34A"), 2.4))
            painter.setBrush(QColor(239, 68, 68, 45) if self.recording else QColor(22, 163, 74, 45))
            painter.drawEllipse(pt, 10, 10)

        if self._press_img_pt is not None and self._drag_img_pt is not None:
            p1 = QPointF(rect.x() + self._press_img_pt[0] * sx, rect.y() + self._press_img_pt[1] * sy)
            p2 = QPointF(rect.x() + self._drag_img_pt[0] * sx, rect.y() + self._drag_img_pt[1] * sy)
            if math.hypot(p2.x() - p1.x(), p2.y() - p1.y()) >= 14:
                painter.setPen(QPen(QColor("#F97316"), 3, Qt.PenStyle.DashLine))
                painter.drawLine(p1, p2)
                painter.setBrush(QColor("#F97316"))
                painter.drawEllipse(p2, 5, 5)

    def mouseMoveEvent(self, event):
        pt = self._to_image_coords(event.position())
        if self._press_img_pt is not None and pt is not None:
            self._drag_img_pt = pt
            self.update()
            return
        if pt is not None and self.source is not None and self.snapshot is not None:
            node, box = hit_test_snapshot(self.snapshot, self.source.size, pt[0], pt[1])
            if box != self.hover_box:
                self.hover_box = box
                self.hover_label = (node.label or node.resource_id.rsplit("/", 1)[-1]) if node else ""
                self.setToolTip(f"控件：{self.hover_label}" if self.hover_label else "")
                self.update()
        elif self.hover_box is not None:
            self.hover_box = None
            self.hover_label = ""
            self.setToolTip("")
            self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            pt = self._to_image_coords(event.position())
            if pt is not None:
                self._press_img_pt = pt
                self._drag_img_pt = pt
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._press_img_pt is not None:
            start = self._press_img_pt
            end = self._to_image_coords(event.position()) or self._drag_img_pt or start
            self._press_img_pt = None
            self._drag_img_pt = None
            dist = math.hypot(end[0] - start[0], end[1] - start[1])
            if dist >= 28:
                self._last_tap_pt = None
                self.swiped.emit(start[0], start[1], end[0], end[1])
            else:
                self._last_tap_pt = start
                self.tapped.emit(start[0], start[1])
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class PipelineRecorderDialog(QDialog):
    """MPE Recorder-style dialog for live operation recording into Pipeline Studio draft nodes."""

    def __init__(self, window, *, initial_image: Image.Image | None = None, initial_snapshot=None, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.steps: list[RecordedStep] = []
        self.recording = False
        self.busy = False
        self.current_image: Image.Image | None = initial_image
        self.current_snapshot = initial_snapshot
        self.generated_nodes: list[dict] = []
        self.generated_group_title: str = ""

        self.setWindowTitle("流程录制器 · Operation Recorder")
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
        )
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.resize(min(1380, int(avail.width() * 0.86)), min(860, int(avail.height() * 0.86)))
        else:
            self.resize(1240, 820)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        # ── Top Recorder Toolbar (MPE Recorder style) ────────────────────
        top = QHBoxLayout()
        top.setSpacing(8)
        self.record_btn = button("● 开始录制", self.toggle_recording, "primary")
        top.addWidget(self.record_btn)
        self.mode_pill = text("自由操作", "pill")
        top.addWidget(self.mode_pill)
        self.conn_label = text("", "muted")
        top.addWidget(self.conn_label)
        top.addSpacing(8)
        self.refresh_btn = button("刷新画面", self.refresh_device)
        top.addWidget(self.refresh_btn)
        top.addWidget(button("插入返回键", self.record_back))
        top.addWidget(button("插入等待 1.5s", self.record_wait))
        top.addWidget(button("撤销上步", self.undo_step))
        top.addWidget(button("清空", self.clear_steps))
        top.addStretch()

        self.step_count_label = text("0 个步骤", "fieldLabel")
        top.addWidget(self.step_count_label)
        self.group_name_edit = QLineEdit(f"录制流程 · {datetime.now().strftime('%H:%M')}")
        self.group_name_edit.setFixedWidth(160)
        self.group_name_edit.setPlaceholderText("生成分组名称")
        top.addWidget(self.group_name_edit)
        self.generate_btn = button("生成节点草稿", self.generate_draft, "primary")
        self.generate_btn.setEnabled(False)
        top.addWidget(self.generate_btn)
        outer.addLayout(top)

        # ── Main 2-Pane Body: Recorded Steps (Left) | Live Screen (Right) ─
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left Panel: Saved Steps List + Step Strategy Editor
        left_card, left_box = card(compact=True)
        left_card.setMinimumWidth(280)
        left_card.setMaximumWidth(400)
        lhdr = QHBoxLayout()
        self.left_header = text("已保存步骤  0", "fieldLabel")
        lhdr.addWidget(self.left_header)
        lhdr.addStretch()
        left_box.addLayout(lhdr)

        self.step_list = QListWidget()
        self.step_list.setSpacing(3)
        self.step_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.step_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.step_list.currentRowChanged.connect(self._on_step_selected)
        left_box.addWidget(self.step_list, 1)

        self.empty_hint = text(
            "点顶部「开始录制」后，在右侧画面直接点击或拖动操作。\n\n"
            "每次点击会自动识别控件并截取小图标候选，无需逐项手动填写。",
            "muted", wrap=True,
        )
        left_box.addWidget(self.empty_hint)

        # Selected Step Strategy Controls
        step_ctrl = QHBoxLayout()
        step_ctrl.setSpacing(6)
        self.strategy_cb = ComboBox()
        self.strategy_cb.addItem("优先控件文字/ID", "ui_node")
        self.strategy_cb.addItem("优先小图标模板", "template")
        self.strategy_cb.addItem("固定比例坐标", "point")
        self.strategy_cb.setEnabled(False)
        self.strategy_cb.currentIndexChanged.connect(self._on_strategy_changed)
        step_ctrl.addWidget(self.strategy_cb, 1)
        self.del_step_btn = button("删除此步", self.delete_selected_step)
        self.del_step_btn.setEnabled(False)
        step_ctrl.addWidget(self.del_step_btn)
        left_box.addLayout(step_ctrl)
        splitter.addWidget(left_card)

        # Right Panel: Live Interactive Device Screen
        right_card, right_box = card(compact=True)
        rhdr = QHBoxLayout()
        rhdr.setSpacing(6)
        rhdr.addWidget(text("设备画面 · 点击或拖动直接操作设备", "fieldLabel"))
        rhdr.addStretch()
        rhdr.addWidget(button("导入截图…", self.import_local_image, "link"))
        rhdr.addWidget(button("-", lambda: self._adjust_zoom(-0.15)))
        self.zoom_label = text("100%", "muted")
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_label.setFixedWidth(56)
        rhdr.addWidget(self.zoom_label)
        rhdr.addWidget(button("+", lambda: self._adjust_zoom(0.15)))
        right_box.addLayout(rhdr)

        self.screen_canvas = RecorderScreenCanvas()
        self.screen_canvas.tapped.connect(self._on_screen_tapped)
        self.screen_canvas.swiped.connect(self._on_screen_swiped)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self.screen_canvas)
        right_box.addWidget(scroll, 1)

        self.footer_hint = text(
            "点击画面立即发送到设备并刷新；拖动超过 28px 识别为滑动翻页。生成草稿后可在画布自由调整顺序与分支。",
            "muted", wrap=True,
        )
        right_box.addWidget(self.footer_hint)
        splitter.addWidget(right_card)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 3)
        splitter.setSizes([320, 920])
        outer.addWidget(splitter, 1)

        if self.current_image is not None:
            self.screen_canvas.set_frame(self.current_image, self.current_snapshot)
        self._update_ui_state()
        if self._device_connected() and self.current_image is None:
            self.refresh_device()

    def _device_connected(self) -> bool:
        return (
            hasattr(self.window, "devices")
            and self.window.devices.current is not None
            and not self.window.task_active()
        )

    def _update_ui_state(self):
        connected = self._device_connected()
        self.conn_label.setText("● 设备已连接" if connected else "○ 设备未连接（可导入图模拟录制）")
        self.refresh_btn.setEnabled(connected and not self.busy)
        self.record_btn.setText("■ 停止录制" if self.recording else "● 开始录制")
        set_role(self.record_btn, "error" if self.recording else "primary")
        self.mode_pill.setText("正在录制" if self.recording else "自由操作")
        set_role(self.mode_pill, "warning" if self.recording else "pill")
        self.screen_canvas.recording = self.recording
        self.screen_canvas.update()
        count = len(self.steps)
        self.step_count_label.setText(f"{count} 个步骤")
        self.left_header.setText(f"已保存步骤  {count}")
        self.empty_hint.setVisible(count == 0)
        self.generate_btn.setEnabled(count > 0 and not self.busy)

    def _adjust_zoom(self, delta: float):
        self.screen_canvas.set_zoom(self.screen_canvas.zoom + delta)
        self.zoom_label.setText(f"{round(self.screen_canvas.zoom * 100)}%")

    def toggle_recording(self):
        self.recording = not self.recording
        self._update_ui_state()
        if self.recording and self.current_image is None and self._device_connected():
            self.refresh_device()

    def refresh_device(self):
        if not self._device_connected() or self.busy:
            return
        self.busy = True
        self._update_ui_state()
        self.footer_hint.setText("正在获取设备最新画面与控件树…")

        def job():
            try:
                return self.window.devices.inspect_ui_tree()
            except Exception:
                return None, self.window.devices.capture_for_preview()

        def done(res):
            self.busy = False
            snap, img = res
            self.current_snapshot = snap
            self.current_image = img
            self.screen_canvas.set_frame(img, snap)
            self.footer_hint.setText(
                f"已刷新画面（{img.width}×{img.height}）" + (f"，识别到 {len(snap.nodes)} 个控件。" if snap else "。")
            )
            self._update_ui_state()

        def fail(err):
            self.busy = False
            self.footer_hint.setText(f"获取画面失败：{err}")
            self._update_ui_state()

        if not self.window.jobs.submit("device", job, done, fail, owner=self):
            self.busy = False
            self.footer_hint.setText("设备正忙，请稍候再试。")
            self._update_ui_state()

    def import_local_image(self):
        try:
            if img := open_image(self, max_pixels=MAX_FRAME_PIXELS):
                self.current_image = img
                self.current_snapshot = None
                self.screen_canvas.set_frame(img, None)
                self.footer_hint.setText(f"已导入本地画面（{img.width}×{img.height}），可离线点击模拟录制。")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.footer_hint.setText(str(error))

    def _append_step(self, step: RecordedStep):
        self.steps.append(step)
        self._rebuild_step_list(select_row=len(self.steps) - 1)
        self._update_ui_state()

    def _rebuild_step_list(self, *, select_row: int | None = None):
        self.step_list.blockSignals(True)
        self.step_list.clear()
        for idx, st in enumerate(self.steps, 1):
            tag = f"  [{st.strategy_label()}]" if st.strategy_label() else ""
            item = QListWidgetItem(f"{idx}. {st.summary()}{tag}")
            self.step_list.addItem(item)
        if select_row is not None and 0 <= select_row < len(self.steps):
            self.step_list.setCurrentRow(select_row)
        self.step_list.blockSignals(False)
        self._on_step_selected(self.step_list.currentRow())

    def _on_step_selected(self, row: int):
        valid = 0 <= row < len(self.steps)
        self.del_step_btn.setEnabled(valid)
        if not valid or self.steps[row].kind != "tap":
            self.strategy_cb.setEnabled(False)
            return
        st = self.steps[row]
        self.strategy_cb.blockSignals(True)
        self.strategy_cb.setCurrentIndex(max(0, self.strategy_cb.findData(st.strategy)))
        self.strategy_cb.setEnabled(True)
        self.strategy_cb.blockSignals(False)

    def _on_strategy_changed(self):
        row = self.step_list.currentRow()
        if not (0 <= row < len(self.steps)):
            return
        st = self.steps[row]
        if st.kind == "tap":
            st.strategy = str(self.strategy_cb.currentData() or "ui_node")
            self._rebuild_step_list(select_row=row)

    def record_back(self):
        if self.recording:
            self._append_step(RecordedStep(kind="back"))
        if self._device_connected() and not self.busy:
            self._exec_device_action(lambda dev: dev.esc(), "已发送返回键")

    def record_wait(self):
        self._append_step(RecordedStep(kind="wait", seconds=1.5))

    def undo_step(self):
        if self.steps:
            self.steps.pop()
            self._rebuild_step_list(select_row=len(self.steps) - 1 if self.steps else None)
            self._update_ui_state()

    def delete_selected_step(self):
        row = self.step_list.currentRow()
        if 0 <= row < len(self.steps):
            self.steps.pop(row)
            self._rebuild_step_list(select_row=min(row, len(self.steps) - 1) if self.steps else None)
            self._update_ui_state()

    def clear_steps(self):
        self.steps.clear()
        self._rebuild_step_list()
        self._update_ui_state()

    def _on_screen_tapped(self, px: int, py: int):
        if self.current_image is None or self.busy:
            return
        w, h = self.current_image.size
        if self.recording:
            node, _box = hit_test_snapshot(self.current_snapshot, (w, h), px, py)
            ui_label = (node.label or "").strip() if node else ""
            ui_id = node.resource_id.rsplit("/", 1)[-1] if (node and node.resource_id) else ""
            tpl = crop_tap_template(self.current_image, px, py)
            if ui_label or ui_id:
                strategy = "ui_node"
            elif tpl:
                strategy = "template"
            else:
                strategy = "point"
            self._append_step(RecordedStep(
                kind="tap",
                x=px / max(1, w),
                y=py / max(1, h),
                px=px,
                py=py,
                ui_label=ui_label,
                ui_id=ui_id,
                ui_web=bool(node.web) if node else False,
                template_b64=tpl,
                strategy=strategy,
            ))
        if self._device_connected():
            self._exec_device_action(lambda dev: dev.click((px, py)), f"已点击 ({px}, {py})")

    def _on_screen_swiped(self, x1: int, y1: int, x2: int, y2: int):
        if self.current_image is None or self.busy:
            return
        w, h = self.current_image.size
        dx, dy = x2 - x1, y2 - y1
        if abs(dy) >= abs(dx):
            # Dragging finger UP (dy < 0) scrolls page DOWN to view lower content
            direction = "down" if dy < 0 else "up"
            distance = min(0.85, max(0.15, abs(dy) / max(1, h)))
            lane = min(0.85, max(0.15, (x1 + x2) / (2 * max(1, w))))
        else:
            direction = "left" if dx < 0 else "right"
            distance = min(0.85, max(0.15, abs(dx) / max(1, w)))
            lane = min(0.85, max(0.15, (y1 + y2) / (2 * max(1, h))))
        if self.recording:
            self._append_step(RecordedStep(kind="swipe", direction=direction, distance=distance, lane=lane))
        if self._device_connected():
            self._exec_device_action(
                lambda dev: dev.checked_job(lambda: dev.controller.post_swipe(x1, y1, x2, y2, 420), "模拟器滑动失败", None),
                f"已滑动 ({x1},{y1}) → ({x2},{y2})",
            )

    def _exec_device_action(self, action, label: str):
        self.busy = True
        self._update_ui_state()
        self.footer_hint.setText(f"{label}，正在等待画面刷新…")

        def job():
            device = self.window.devices.require()
            with device.control_session():
                action(device)
                time.sleep(0.65)
            try:
                return self.window.devices.inspect_ui_tree()
            except Exception:
                return None, self.window.devices.capture_for_preview()

        def done(res):
            self.busy = False
            snap, img = res
            self.current_snapshot = snap
            self.current_image = img
            self.screen_canvas.set_frame(img, snap)
            self.footer_hint.setText(f"{label}，画面已更新。")
            self._update_ui_state()

        def fail(err):
            self.busy = False
            self.footer_hint.setText(f"设备操作失败：{err}")
            self._update_ui_state()

        if not self.window.jobs.submit("device", job, done, fail, owner=self):
            self.busy = False
            self.footer_hint.setText("设备正忙，请稍后再试。")
            self._update_ui_state()

    def generate_draft(self):
        if not self.steps:
            return
        self.generated_nodes = [step.to_pipeline_node() for step in self.steps]
        self.generated_group_title = self.group_name_edit.text().strip() or f"录制流程 · {datetime.now().strftime('%H:%M')}"
        self.accept()
