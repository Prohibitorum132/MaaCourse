"""MaaPipelineEditor-style visual drag-and-drop Pipeline Studio dialog."""

from __future__ import annotations

from copy import deepcopy
import json
from threading import Event

import numpy as np
from PIL import Image
import shiboken6
from PySide6.QtCore import QByteArray, QMimeData, Qt, Signal
from PySide6.QtGui import QColor, QDrag, QGuiApplication, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from maacourse.device import CourseError
from maacourse.layouts import COLOR_BADGES, encode_template
from maacourse.page_preview import MAX_FRAME_PIXELS, inspect_pipeline_node, preview_scale, recognize_pipeline_node
from maacourse.pipeline_runner import PipelineRunner
from maacourse.pipeline_schema import (
    BUILTIN_PIPELINES,
    DEFAULT_TIMEOUT,
    GROUP_COLORS,
    NODE_CATEGORIES,
    NODE_TYPES,
    PIPELINE_ID,
    pipeline_path_warnings,
    validate_pipeline,
)
from maacourse.rule_engine import suggest_generalizations
from ..components.image_selector import ImageSelector, open_image
from ..components.pipeline_canvas import MIME_NODE_TYPE, PipelineCanvas
from ..widgets import ComboBox, DecimalSpinBox, SpinBox, button, card, field, set_role, text
from .pipeline_recorder import PipelineRecorderDialog


class PaletteList(QListWidget):
    """Draggable categorized block palette on the left side of Pipeline Studio."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setDragEnabled(True)
        self.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSpacing(2)
        self._populate()

    def _populate(self):
        order = ("skill", "stage", "locate", "action", "control", "workbench", "external")
        by_cat: dict[str, list[tuple[str, dict]]] = {}
        for ntype, meta in NODE_TYPES.items():
            if ntype == "start":
                continue
            by_cat.setdefault(meta["category"], []).append((ntype, meta))

        for cat in order:
            cat_label, cat_hex = NODE_CATEGORIES[cat]
            hdr = QListWidgetItem(f"── {cat_label} ──")
            hdr.setFlags(Qt.ItemFlag.NoItemFlags)
            hdr.setForeground(QColor(cat_hex))
            self.addItem(hdr)
            for ntype, meta in by_cat.get(cat, ()):
                item = QListWidgetItem(f"  ●  {meta['title']}")
                item.setData(Qt.ItemDataRole.UserRole, ntype)
                item.setToolTip(meta["description"])
                self.addItem(item)

    def startDrag(self, supportedActions):
        item = self.currentItem()
        if item is None:
            return
        ntype = item.data(Qt.ItemDataRole.UserRole)
        if not ntype:
            return
        mime = QMimeData()
        mime.setData(MIME_NODE_TYPE, QByteArray(ntype.encode("utf-8")))
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)


class PipelineEditor(QDialog):
    """Four-pane MaaPipelineEditor-style Studio: Palette | Node Graph | Inspector | Live Preview."""

    debug_node_state = Signal(object, str, str, str, str)

    def __init__(self, window, *, initial_id: str | None = None, course_path=None, course_name=None):
        super().__init__(window)
        self.window = window
        self.store = window.pipelines
        self.course_path = course_path
        self.course_name = course_name
        self.cancel = Event()
        self._debug_cancel: Event | None = None
        self.current_doc: dict | None = None
        self._dirty = False
        self.selected_node: dict | None = None
        self.selected_group: dict | None = None
        self._nav_history: list[str] = []
        self.current_image: Image.Image | None = None
        self.current_snapshot = None
        self._last_test_box: tuple[int, int, int, int] | None = None
        self._last_test_image: Image.Image | None = None
        self._saved_preview_width = 390
        self._dirty = False
        self._building_inspector = False

        self.setWindowTitle("可视化拖拽流程工作室 · Pipeline Studio")
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
        )
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            init_w = min(1660, max(1240, int(avail.width() * 0.92)))
            init_h = min(920, max(760, int(avail.height() * 0.90)))
        else:
            init_w, init_h = 1580, 880
        self.resize(init_w, init_h)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        # ── Top Toolbar ──────────────────────────────────────────────────
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.back_file_button = button("← 返回上级", self._navigate_back_pipeline)
        self.back_file_button.setVisible(False)
        bar.addWidget(self.back_file_button)
        bar.addWidget(text("流程", "fieldLabel"))
        self.pipeline_picker = ComboBox()
        self.pipeline_picker.setMinimumWidth(195)
        bar.addWidget(self.pipeline_picker)
        bar.addWidget(button("+ 新建", self.new_pipeline))
        self.save_button = button("保存", self.save_pipeline)
        bar.addWidget(self.save_button)

        io_btn = button("导入/导出")
        io_menu = QMenu(io_btn)
        io_menu.addAction("导入流程或流程包 (JSON)…", self.import_pipeline)
        io_menu.addAction("导出当前流程（单文件 JSON）…", self.export_pipeline)
        io_menu.addAction("导出完整流程包（含外部子流程）…", self.export_pipeline_bundle)
        io_menu.addSeparator()
        io_menu.addAction("从剪贴板导入 JSON", self.import_from_clipboard)
        io_menu.addAction("复制当前流程 JSON 到剪贴板", self.export_to_clipboard)
        io_menu.addSeparator()
        io_menu.addAction("另存为新流程…", self.save_as_pipeline)
        io_menu.addAction("删除当前自定义流程", self.delete_pipeline)
        io_btn.setMenu(io_menu)
        bar.addWidget(io_btn)

        bar.addSpacing(4)
        self.record_button = button("● 录制操作", self.open_recorder)
        bar.addWidget(self.record_button)
        bar.addWidget(button("打组", self._group_selected))
        bar.addWidget(button("自动排版", lambda: self.canvas.auto_layout()))
        bar.addWidget(button("适应画布", lambda: self.canvas.fit_contents()))
        self.preview_toggle_button = button("收起右侧画面", self._toggle_preview_panel)
        bar.addWidget(self.preview_toggle_button)
        bar.addStretch()

        self.capture_button = button("获取画面", self.capture_screen)
        bar.addWidget(self.capture_button)
        self.test_node_button = button("试跑节点", self.test_selected_node)
        bar.addWidget(self.test_node_button)
        self.check_pipeline_button = button("检查连线", self.check_pipeline)
        bar.addWidget(self.check_pipeline_button)
        self.run_all_button = button("调试整条流程", self.run_full_pipeline, "primary")
        bar.addWidget(self.run_all_button)
        self.stop_debug_button = button("停止调试", self.stop_debug)
        bar.addWidget(self.stop_debug_button)
        outer.addLayout(bar)

        # ── 4-Pane Splitter: Palette | Canvas | Inspector | Live Preview ─
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)

        # Pane 1: Draggable Node Palette
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 4, 0)
        left_layout.setSpacing(6)
        left_layout.addWidget(text("积木箱（拖入画布或双击）", "fieldLabel"))
        self.palette = PaletteList()
        self.palette.itemDoubleClicked.connect(self._palette_double_clicked)
        left_layout.addWidget(self.palette, 1)
        left_layout.addWidget(text("连线：拖节点右侧绿/红圆点\n平移：左键拖空白处或中键拖动\n缩放：滚轮 · 框选：Shift+拖", "muted", wrap=True))
        left_panel.setMinimumWidth(185)
        left_panel.setMaximumWidth(235)
        self.splitter.addWidget(left_panel)

        # Pane 2: Infinite Node Graph Canvas
        self.canvas = PipelineCanvas()
        self.canvas.setMinimumWidth(420)
        self.canvas.node_selected.connect(self._on_node_selected)
        self.canvas.group_selected.connect(self._on_group_selected)
        self.canvas.open_external_requested.connect(self._jump_to_external_pipeline)
        self.canvas.graph_changed.connect(self._mark_dirty)
        self.splitter.addWidget(self.canvas)

        # Pane 3: Full-Height Node Property Inspector
        inspector_panel = QWidget()
        inspector_panel.setMinimumWidth(290)
        inspector_panel.setMaximumWidth(440)
        inspector_wrap = QVBoxLayout(inspector_panel)
        inspector_wrap.setContentsMargins(4, 0, 4, 0)
        inspector_wrap.setSpacing(6)
        self.inspector_container = QWidget()
        self.inspector_layout = QVBoxLayout(self.inspector_container)
        self.inspector_layout.setContentsMargins(4, 2, 4, 6)
        self.inspector_layout.setSpacing(8)
        insp_scroll = QScrollArea()
        insp_scroll.setWidgetResizable(True)
        insp_scroll.setFrameShape(QFrame.Shape.NoFrame)
        insp_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        insp_scroll.setWidget(self.inspector_container)
        inspector_wrap.addWidget(insp_scroll, 1)
        self.splitter.addWidget(inspector_panel)

        # Pane 4: Full-Height Right-Side Live Preview & Click-to-Pick Assistant
        self.preview_panel = QWidget()
        self.preview_panel.setMinimumWidth(300)
        self.preview_panel.setMaximumWidth(540)
        preview_wrap = QVBoxLayout(self.preview_panel)
        preview_wrap.setContentsMargins(4, 0, 0, 0)
        preview_wrap.setSpacing(6)

        preview_card, prev_box = card(compact=True)
        phdr = QHBoxLayout()
        phdr.setSpacing(6)
        phdr.addWidget(text("实时画面与点选辅助", "fieldLabel"))
        phdr.addStretch()
        phdr.addWidget(button("清除框选", self._clear_preview_marks, "link"))
        phdr.addWidget(button("导入图…", self.import_image, "link"))
        prev_box.addLayout(phdr)

        self.mini_preview = ImageSelector("点顶部「获取模拟器画面」或导入图\n单击画面自动填入控件/坐标\n按住拖蓝框可截取小图标")
        self.mini_preview.setMinimumSize(260, 420)
        self.mini_preview.clicked.connect(self._on_preview_clicked)
        prev_box.addWidget(self.mini_preview, 1)
        prev_box.addWidget(text("单击画面自动填入控件/坐标 · 拖蓝框截取小图标", "muted", wrap=True))
        preview_wrap.addWidget(preview_card, 1)
        self.splitter.addWidget(self.preview_panel)

        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 5)
        self.splitter.setStretchFactor(2, 0)
        self.splitter.setStretchFactor(3, 0)
        canvas_w = max(540, init_w - 200 - 320 - 390 - 40)
        self.splitter.setSizes([200, canvas_w, 320, 390])
        outer.addWidget(self.splitter, 1)

        # ── Footer ───────────────────────────────────────────────────────
        footer = QHBoxLayout()
        self.status_pill = text("就绪", "pill")
        footer.addWidget(self.status_pill)
        self.notice = text("拖拽左侧积木到画布自由组合，右侧圆点连线（绿=成功/继续，红=失败/跳出）。", "muted", wrap=True)
        footer.addWidget(self.notice, 1)
        footer.addWidget(button("关闭", self.accept, "primary"))
        outer.addLayout(footer)

        self.pipeline_picker.currentIndexChanged.connect(self._on_pipeline_changed)
        self._reload_picker(select_id=initial_id or "chaoxing_standard_flow")
        self._build_empty_inspector()
        self.update_buttons()
        self.window.jobs.changed.connect(self.update_buttons)
        self.debug_node_state.connect(self._show_debug_node_state)
        self.finished.connect(self._stopped)

    def _stopped(self):
        self.cancel.set()
        if self._debug_cancel is not None:
            self._debug_cancel.set()
        try:
            self.window.jobs.changed.disconnect(self.update_buttons)
        except (RuntimeError, TypeError):
            pass

    def _confirm_discard_dirty(self, action_label: str = "继续") -> bool:
        if not self._dirty or self.current_doc is None:
            return True
        ans = QMessageBox.question(
            self,
            "未保存的修改",
            f"流程「{self.current_doc['name']}」有未保存的修改，是否先保存再{action_label}？",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if ans == QMessageBox.StandardButton.Save:
            self.save_pipeline()
            return not self._dirty
        if ans == QMessageBox.StandardButton.Discard:
            self._dirty = False
            return True
        return False

    def _confirm_close(self) -> bool:
        if not self._dirty or not self.isVisible():
            return True
        return self._confirm_discard_dirty("关闭窗口")

    def closeEvent(self, event):
        if not self._confirm_close():
            event.ignore()
            return
        super().closeEvent(event)

    def done(self, result: int):
        if not self._confirm_close():
            return
        super().done(result)

    # ── Pipeline CRUD ────────────────────────────────────────────────────
    def _reload_picker(self, select_id: str | None = None):
        target = select_id or self.pipeline_picker.currentData()
        self.pipeline_picker.blockSignals(True)
        self.pipeline_picker.clear()
        for doc in self.store.list_pipelines():
            tag = "内置" if doc.get("builtin") or doc["id"] in BUILTIN_PIPELINES else "自定义"
            self.pipeline_picker.addItem(f"[{tag}] {doc['name']}", doc["id"])
        idx = self.pipeline_picker.findData(target)
        self.pipeline_picker.setCurrentIndex(max(0, idx))
        self.pipeline_picker.blockSignals(False)
        self._on_pipeline_changed()

    def _on_pipeline_changed(self):
        pid = self.pipeline_picker.currentData()
        if not pid:
            return
        if self._dirty and self.current_doc is not None and pid != self.current_doc.get("id"):
            if not self._confirm_discard_dirty("切换流程"):
                self.pipeline_picker.blockSignals(True)
                idx = self.pipeline_picker.findData(self.current_doc["id"])
                if idx >= 0:
                    self.pipeline_picker.setCurrentIndex(idx)
                self.pipeline_picker.blockSignals(False)
                return
        try:
            self.current_doc = deepcopy(self.store.load(pid, check_images=False))
            self._last_test_box = None
            self._dirty = False
            self.canvas.load_pipeline(self.current_doc)
            self._build_empty_inspector()
            self.notice.setToolTip("")
            self.notice.setText(self.current_doc.get("description") or f"已载入流程「{self.current_doc['name']}」。")
        except ValueError as error:
            self.notice.setText(str(error))
        self.update_buttons()

    def _mark_dirty(self):
        self._dirty = True
        self.update_buttons()

    def new_pipeline(self):
        if not self._confirm_discard_dirty("新建流程"):
            return
        choices = ["空白流程（从零搭积木）", *[f"复制预设 · {name}" for name in BUILTIN_PIPELINES.values()]]
        choice, ok = QInputDialog.getItem(self, "新建流程图", "选择起点：", choices, 1, False)
        if not ok:
            return
        name, ok = QInputDialog.getText(self, "新建流程图", "流程名称：", text="我的自定义流程")
        if not ok or not name.strip():
            return
        template_id = None
        for pid, pname in BUILTIN_PIPELINES.items():
            if choice.endswith(pname):
                template_id = pid
                break
        try:
            created = self.store.create(name.strip(), template_id=template_id)
            self._reload_picker(select_id=created["id"])
            self.notice.setText(f"已创建流程图「{created['name']}」，可自由拖拽修改节点。")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "新建失败", str(error))

    def save_pipeline(self):
        if self.current_doc is None:
            return
        if self.current_doc["id"] in BUILTIN_PIPELINES:
            self.save_as_pipeline()
            return
        try:
            saved = self.store.save(self.current_doc)
            self.current_doc = deepcopy(saved)
            self._dirty = False
            self._reload_picker(select_id=saved["id"])
            self.notice.setText(f"已保存流程「{saved['name']}」。")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "保存失败", str(error))

    def save_as_pipeline(self):
        if self.current_doc is None:
            return
        name, ok = QInputDialog.getText(self, "另存为新流程", "流程名称：", text=self.current_doc["name"] + "（自定义）")
        if not ok or not name.strip():
            return
        try:
            saved = self.store.save(self.current_doc, new_name=name.strip(), as_copy=True)
            self._dirty = False
            self._reload_picker(select_id=saved["id"])
            self.notice.setText(f"已另存为「{saved['name']}」，可在课程编辑器中绑定运行。")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "保存失败", str(error))

    def delete_pipeline(self):
        if self.current_doc is None or self.current_doc["id"] in BUILTIN_PIPELINES:
            QMessageBox.information(self, "提示", "内置预设流程图不可删除。")
            return
        if QMessageBox.question(self, "删除流程图", f"确定删除「{self.current_doc['name']}」吗？") != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.delete(self.current_doc["id"])
            self._reload_picker(select_id="chaoxing_standard_flow")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "删除失败", str(error))

    def import_pipeline(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入流程或流程包 JSON", filter="流程图 (*.json)")
        if not path:
            return
        try:
            entry, all_docs = self.store.import_bundle(path)
            self._reload_picker(select_id=entry["id"])
            if len(all_docs) > 1:
                self.notice.setText(f"已导入完整流程包「{entry['name']}」（共含 {len(all_docs)} 个关联流程文件）。")
            else:
                self.notice.setText(f"已导入流程「{entry['name']}」。")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "导入失败", str(error))

    def export_pipeline(self):
        if self.current_doc is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出当前流程（单文件）", f"{self.current_doc['name']}.json", "流程图 (*.json)")
        if path:
            try:
                from ...core.settings import write_json
                write_json(path, validate_pipeline(self.current_doc, check_images=False))
                self.notice.setText("已导出当前流程图单文件 JSON。")
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "导出失败", str(error))

    def export_pipeline_bundle(self):
        if self.current_doc is None:
            return
        if self._dirty and self.current_doc["id"] not in BUILTIN_PIPELINES:
            self.save_pipeline()
        path, _ = QFileDialog.getSaveFileName(
            self, "导出完整流程包（含调用的外部子流程）", f"{self.current_doc['name']}-bundle.json", "流程包 (*.json)"
        )
        if path:
            try:
                count = self.store.export_bundle(self.current_doc["id"], path)
                if count > 1:
                    self.notice.setText(f"已导出完整流程包（含主流程及 {count - 1} 个被调用的外部子流程文件）。")
                else:
                    self.notice.setText("已导出流程文件（当前流程未引用自定义外部子流程）。")
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "导出失败", str(error))

    def export_to_clipboard(self):
        if self.current_doc is None:
            return
        try:
            validated = validate_pipeline(self.current_doc, check_images=False)
            QGuiApplication.clipboard().setText(json.dumps(validated, ensure_ascii=False, indent=2))
            self.notice.setText("已复制当前流程图 JSON 到剪贴板。")
        except ValueError as error:
            QMessageBox.warning(self, "复制失败", str(error))

    def import_from_clipboard(self):
        raw = (QGuiApplication.clipboard().text() or "").strip()
        if not raw:
            self.notice.setText("剪贴板为空，请先复制流程图 JSON。")
            return
        try:
            payload = json.loads(raw)
            entry, all_docs = self.store.import_bundle_data(payload)
            self._reload_picker(select_id=entry["id"])
            self.notice.setText(f"已从剪贴板导入「{entry['name']}」（共 {len(all_docs)} 个文件）。")
        except (OSError, ValueError, json.JSONDecodeError) as error:
            QMessageBox.warning(self, "导入失败", f"剪贴板内容不是有效的流程图 JSON：{error}")

    def open_recorder(self):
        dlg = PipelineRecorderDialog(
            self.window,
            initial_image=self.current_image,
            initial_snapshot=self.current_snapshot,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.generated_nodes:
            anchor = self.selected_node["id"] if self.selected_node is not None else None
            created = self.canvas.insert_draft_chain(
                dlg.generated_nodes,
                group_title=dlg.generated_group_title,
                anchor_node_id=anchor,
            )
            if dlg.current_image is not None:
                self._set_preview_frame(dlg.current_image, dlg.current_snapshot)
            self.notice.setText(f"已从录制生成 {len(created)} 个节点并自动归入分组「{dlg.generated_group_title}」。")

    def _group_selected(self):
        grp = self.canvas.group_selected_nodes()
        if grp is None:
            self.notice.setText("请先在画布中选中至少 1 个节点（可按住 Shift 拖框多选），再点「打组」或按 Ctrl+G。")
        else:
            self.notice.setText(f"已创建分组「{grp['title']}」（含 {len(grp['node_ids'])} 个节点），拖动分组即可整体移动。")

    def _jump_to_external_pipeline(self, pipeline_id: str, target_node: str = "start"):
        if self.current_doc is None or not pipeline_id:
            return
        if self._dirty and self.current_doc["id"] not in BUILTIN_PIPELINES:
            ans = QMessageBox.question(
                self, "保存当前修改？", f"跳转到外部流程前，是否先保存「{self.current_doc['name']}」的修改？"
            )
            if ans == QMessageBox.StandardButton.Yes:
                self.save_pipeline()
        if self.current_doc["id"] != pipeline_id:
            self._nav_history.append(self.current_doc["id"])
            self.back_file_button.setVisible(True)
            self._reload_picker(select_id=pipeline_id)
        if target_node and target_node in self.canvas.node_items:
            self.canvas.scene.clearSelection()
            item = self.canvas.node_items[target_node]
            item.setSelected(True)
            self.canvas.centerOn(item)

    def _navigate_back_pipeline(self):
        if not self._nav_history:
            self.back_file_button.setVisible(False)
            return
        if not self._confirm_discard_dirty("返回上一流程"):
            return
        prev_id = self._nav_history.pop()
        self.back_file_button.setVisible(bool(self._nav_history))
        self._reload_picker(select_id=prev_id)

    def _create_external_sub_pipeline(self, caller_node: dict):
        name, ok = QInputDialog.getText(self, "新建外部子流程文件", "子流程文件名称：", text="公共子流程")
        if not ok or not name.strip():
            return
        try:
            created = self.store.create(name.strip())
            caller_node.setdefault("params", {})["pipeline_id"] = created["id"]
            caller_node["params"]["pipeline_name"] = created["name"]
            caller_node["params"]["target_node"] = "start"
            self.canvas.refresh_node(caller_node["id"])
            self._mark_dirty()
            self._on_node_selected(caller_node)
            self.notice.setText(f"已创建外部子流程「{created['name']}」并绑定到此节点，可点「打开目标文件编辑 →」进入编排。")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "新建失败", str(error))

    def _palette_double_clicked(self, item: QListWidgetItem):
        ntype = item.data(Qt.ItemDataRole.UserRole)
        if ntype:
            self.canvas.add_node_at(ntype)

    # ── Dynamic Right-Hand Property Inspector ────────────────────────────
    def _clear_inspector(self):
        while self.inspector_layout.count():
            child = self.inspector_layout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

    def _build_empty_inspector(self):
        self._clear_inspector()
        self.selected_node = None
        self.selected_group = None
        c, box = card(compact=True)
        box.addWidget(text("节点与分组属性", "cardTitle", wrap=True))
        box.addWidget(text("单击画布节点编辑参数；按住 Shift 拖框多选后点「打组」(Ctrl+G) 可将步骤归纳到一起。", "muted", wrap=True))
        self.inspector_layout.addWidget(c)

        if self.current_doc is not None:
            ref_card, rbox = card(compact=True)
            rbox.addWidget(text("跨文件引用与分组概览", "fieldLabel"))
            refs = self.store.referenced_pipeline_ids(self.current_doc)
            callers = self.store.find_callers(self.current_doc["id"])
            groups = self.current_doc.get("groups", [])
            rbox.addWidget(text(
                f"调用外部流程：{len(refs)} 个 · 被外部调用：{len(callers)} 处 · 分组：{len(groups)} 个",
                "muted", wrap=True,
            ))
            for ref_pid in refs[:5]:
                try:
                    rd = self.store.load(ref_pid, check_images=False)
                    rbox.addWidget(button(f"调用 → {rd['name']}", lambda _c=False, p=ref_pid: self._jump_to_external_pipeline(p), "link"))
                except ValueError:
                    continue
            for caller_doc, caller_node in callers[:5]:
                rbox.addWidget(button(
                    f"被调用 ← {caller_doc['name']} ({caller_node['title']})",
                    lambda _c=False, p=caller_doc["id"], n=caller_node["id"]: self._jump_to_external_pipeline(p, n),
                    "link",
                ))
            for grp in groups[:6]:
                rbox.addWidget(button(
                    f"分组 · {grp['title']} ({len(grp.get('node_ids', []))})",
                    lambda _c=False, gid=grp["id"]: self._focus_group(gid),
                    "link",
                ))
            self.inspector_layout.addWidget(ref_card)
        self.inspector_layout.addStretch()

    def _focus_group(self, group_id: str):
        g_item = self.canvas.group_items.get(group_id)
        if g_item is not None:
            self.canvas.scene.clearSelection()
            g_item.setSelected(True)
            self.canvas.centerOn(g_item)

    def _on_group_selected(self, grp: dict | None):
        self.selected_node = None
        self.selected_group = grp
        self.update_buttons()
        if grp is None:
            self._build_empty_inspector()
            return
        self._building_inspector = True
        self._clear_inspector()
        c, box = card(compact=True)
        box.addWidget(text("编辑分组", "cardTitle", wrap=True))
        box.addWidget(text(f"包含 {len(grp.get('node_ids', []))} 个节点；拖动分组框可整体移动组内所有节点。", "muted", wrap=True))

        t_edit = QLineEdit(str(grp.get("title") or "新建分组"))
        t_edit.setMaxLength(40)
        t_edit.textChanged.connect(lambda v: self._update_group_field(grp, "title", v.strip() or "分组"))
        box.addLayout(field("分组名称", t_edit))

        col_cb = ComboBox()
        for hex_val, cname in GROUP_COLORS.items():
            col_cb.addItem(f"{cname} ({hex_val})", hex_val)
        col_cb.setCurrentIndex(max(0, col_cb.findData(grp.get("color", "#2563EB"))))
        col_cb.currentIndexChanged.connect(lambda _i=0, cb=col_cb: self._update_group_field(grp, "color", cb.currentData()))
        box.addLayout(field("分组配色", col_cb))

        box.addWidget(button("解散此分组（保留节点）", lambda: self.canvas.ungroup(grp["id"])))
        self.inspector_layout.addWidget(c)
        self.inspector_layout.addStretch()
        self._building_inspector = False

    def _update_group_field(self, grp: dict, key: str, value):
        if self._building_inspector:
            return
        grp[key] = value
        self.canvas.refresh_group(grp["id"])
        self._mark_dirty()

    def _on_node_selected(self, node: dict | None):
        self.selected_node = node
        self.update_buttons()
        if node is None:
            self._build_empty_inspector()
            return
        self._building_inspector = True
        self._clear_inspector()

        meta = NODE_TYPES[node["type"]]
        params = node.setdefault("params", {})

        c, box = card(compact=True)
        box.addWidget(text(f"编辑节点 · {meta['title']}", "cardTitle", wrap=True))
        box.addWidget(text(meta["description"], "muted", wrap=True))

        def _make_combo():
            cb = ComboBox()
            cb.setSizeAdjustPolicy(ComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(6)
            return cb

        title_edit = QLineEdit(node.get("title", meta["title"]))
        title_edit.setMaxLength(40)
        title_edit.textChanged.connect(lambda v: self._update_node_field(node, "title", v))
        box.addLayout(field("节点名称", title_edit))

        ntype = node["type"]
        if ntype in {"find_ui_node", "find_ocr"}:
            mode_cb = _make_combo()
            modes = (
                (("contains", "包含文字（模糊）"), ("text", "精确文字"), ("wildcard", "通配符（如 *.pdf）"),
                 ("id_prefix", "同类控件 ID 前缀"), ("id", "精确控件 ID"), ("regex", "正则表达式"))
                if ntype == "find_ui_node"
                else (("contains", "包含文字（模糊）"), ("exact", "精确一致"), ("wildcard", "通配符（如 *.pdf）"), ("regex", "正则表达式"))
            )
            for k, lbl in modes:
                mode_cb.addItem(lbl, k)
            mode_cb.setCurrentIndex(max(0, mode_cb.findData(params.get("mode", "contains"))))
            mode_cb.currentIndexChanged.connect(lambda _i=0, cb=mode_cb: self._update_param(node, "mode", cb.currentData()))
            box.addLayout(field("匹配方式", mode_cb))

            val_edit = QLineEdit(str(params.get("value") or ""))
            val_edit.setPlaceholderText("如：投票问卷、*.pdf、ananas-editor-answer")
            val_edit.textChanged.connect(lambda v: self._update_param(node, "value", v))
            box.addLayout(field("匹配内容", val_edit))

            ex_edit = QLineEdit(str(params.get("exclude_text") or ""))
            ex_edit.setPlaceholderText("选填，如：已完成（避免匹配已完成的任务点）")
            ex_edit.textChanged.connect(lambda v: self._update_param(node, "exclude_text", v))
            box.addLayout(field("排除包含文字（选填）", ex_edit))

            rel_cb = _make_combo()
            for rk, rlbl in (
                ("none", "全屏查找（独立）"),
                ("below", "仅在上一步命中目标下方查找（推荐配对）"),
                ("above", "仅在上一步命中目标上方查找"),
                ("right", "仅在上一步命中目标同行右侧查找"),
                ("around", "仅在上一步命中目标附近查找"),
            ):
                rel_cb.addItem(rlbl, rk)
            rel_cb.setCurrentIndex(max(0, rel_cb.findData(params.get("relative_to_last", "none"))))
            rel_cb.currentIndexChanged.connect(lambda _i=0, cb=rel_cb: self._update_param(node, "relative_to_last", cb.currentData()))
            box.addLayout(field("相对查找范围", rel_cb))

            if ntype == "find_ui_node":
                web_cb = QCheckBox("仅匹配网页内控件")
                web_cb.setChecked(bool(params.get("web", True)))
                web_cb.toggled.connect(lambda v: self._update_param(node, "web", v))
                box.addWidget(web_cb)
            else:
                thr = DecimalSpinBox()
                thr.setRange(0.5, 1.0)
                thr.setSingleStep(0.02)
                thr.setValue(float(params.get("threshold", 0.80)))
                thr.valueChanged.connect(lambda v: self._update_param(node, "threshold", float(v)))
                box.addLayout(field("识别阈值", thr))

            click_cb = QCheckBox("命中后自动点击目标")
            click_cb.setChecked(bool(params.get("click_after", False)))
            click_cb.toggled.connect(lambda v: self._update_param(node, "click_after", v))
            box.addWidget(click_cb)

            # Smart generalization hints if concrete value present!
            suggs = suggest_generalizations(str(params.get("value") or ""))
            if suggs:
                box.addWidget(text("一键模糊泛化：", "muted"))
                for slbl, smode, sval in suggs[:2]:
                    box.addWidget(button(slbl, lambda _c=False, m=smode, v=sval: self._apply_node_generalize(node, m, v)))

        elif ntype == "find_color":
            col_cb = _make_combo()
            for k, lbl in COLOR_BADGES.items():
                col_cb.addItem(lbl, k)
            col_cb.setCurrentIndex(max(0, col_cb.findData(params.get("color", "orange"))))
            col_cb.currentIndexChanged.connect(lambda _i=0, cb=col_cb: self._update_param(node, "color", cb.currentData()))
            box.addLayout(field("颜色特征", col_cb))
            rel_cb = _make_combo()
            for rk, rlbl in (("none", "全屏/默认区域"), ("below", "仅在上一步目标下方"), ("above", "仅在上一步目标上方"), ("right", "仅在上一步同行右侧")):
                rel_cb.addItem(rlbl, rk)
            rel_cb.setCurrentIndex(max(0, rel_cb.findData(params.get("relative_to_last", "none"))))
            rel_cb.currentIndexChanged.connect(lambda _i=0, cb=rel_cb: self._update_param(node, "relative_to_last", cb.currentData()))
            box.addLayout(field("相对查找范围", rel_cb))

        elif ntype == "find_template":
            status_lbl = text("已截取小图标模板" if params.get("value") else "请先在右侧画面拖蓝框，再点截取按钮", "muted", wrap=True)
            box.addWidget(status_lbl)
            box.addWidget(button("采用右侧蓝框作为小图标", lambda: self._capture_node_template(node, status_lbl)))
            rel_cb = _make_combo()
            for rk, rlbl in (("none", "全屏查找"), ("below", "仅在上一步目标下方"), ("above", "仅在上一步目标上方"), ("right", "仅在上一步同行右侧")):
                rel_cb.addItem(rlbl, rk)
            rel_cb.setCurrentIndex(max(0, rel_cb.findData(params.get("relative_to_last", "none"))))
            rel_cb.currentIndexChanged.connect(lambda _i=0, cb=rel_cb: self._update_param(node, "relative_to_last", cb.currentData()))
            box.addLayout(field("相对查找范围", rel_cb))
            click_cb = QCheckBox("命中后自动点击目标")
            click_cb.setChecked(bool(params.get("click_after", False)))
            click_cb.toggled.connect(lambda v: self._update_param(node, "click_after", v))
            box.addWidget(click_cb)

        elif ntype == "click":
            tgt_cb = _make_combo()
            tgt_cb.addItem("点击上一步命中的目标", "last_match")
            tgt_cb.addItem("点击固定比例坐标", "fixed_point")
            tgt_cb.setCurrentIndex(max(0, tgt_cb.findData(params.get("target", "last_match"))))
            box.addLayout(field("点击方式", tgt_cb))

            point_box = QWidget()
            pt_layout = QHBoxLayout(point_box)
            pt_layout.setContentsMargins(0, 0, 0, 0)
            pt_layout.setSpacing(8)
            x_spin = DecimalSpinBox()
            x_spin.setRange(0.0, 1.0)
            x_spin.setDecimals(4)
            x_spin.setSingleStep(0.02)
            x_spin.setValue(float(params.get("x", 0.5)))
            x_spin.valueChanged.connect(lambda v: self._update_param(node, "x", round(float(v), 4)))
            y_spin = DecimalSpinBox()
            y_spin.setRange(0.0, 1.0)
            y_spin.setDecimals(4)
            y_spin.setSingleStep(0.02)
            y_spin.setValue(float(params.get("y", 0.5)))
            y_spin.valueChanged.connect(lambda v: self._update_param(node, "y", round(float(v), 4)))
            pt_layout.addLayout(field("横向比例 X", x_spin))
            pt_layout.addLayout(field("纵向比例 Y", y_spin))
            point_box.setVisible(tgt_cb.currentData() == "fixed_point")
            box.addWidget(point_box)

            def _on_click_target(_i=0, cb=tgt_cb, pbox=point_box, xs=x_spin, ys=y_spin):
                target = cb.currentData()
                if target == "fixed_point":
                    node.setdefault("params", {}).setdefault("x", round(float(xs.value()), 4))
                    node.setdefault("params", {}).setdefault("y", round(float(ys.value()), 4))
                self._update_param(node, "target", target)
                pbox.setVisible(target == "fixed_point")

            tgt_cb.currentIndexChanged.connect(_on_click_target)

            w_spin = DecimalSpinBox()
            w_spin.setRange(0.0, 10.0)
            w_spin.setSingleStep(0.2)
            w_spin.setValue(float(params.get("wait_after", 0.6)))
            w_spin.valueChanged.connect(lambda v: self._update_param(node, "wait_after", float(v)))
            box.addLayout(field("点击后等待（秒）", w_spin))

        elif ntype == "scroll":
            dir_cb = _make_combo()
            for k, lbl in (("down", "向下滚动（看下方内容）"), ("up", "向上滚动"), ("left", "向左横滑"), ("right", "向右横滑")):
                dir_cb.addItem(lbl, k)
            dir_cb.setCurrentIndex(max(0, dir_cb.findData(params.get("direction", "down"))))
            dir_cb.currentIndexChanged.connect(lambda _i=0, cb=dir_cb: self._update_param(node, "direction", cb.currentData()))
            box.addLayout(field("滚动方向", dir_cb))
            d_spin = DecimalSpinBox()
            d_spin.setRange(0.10, 0.85)
            d_spin.setSingleStep(0.05)
            d_spin.setValue(float(params.get("distance", 0.45)))
            d_spin.valueChanged.connect(lambda v: self._update_param(node, "distance", float(v)))
            box.addLayout(field("单次滑动比例", d_spin))

        elif ntype == "wait":
            s_spin = DecimalSpinBox()
            s_spin.setRange(0.2, 120.0)
            s_spin.setSingleStep(0.5)
            s_spin.setValue(float(params.get("seconds", 1.5)))
            s_spin.valueChanged.connect(lambda v: self._update_param(node, "seconds", float(v)))
            box.addLayout(field("等待秒数", s_spin))

        elif ntype == "back":
            c_spin = SpinBox()
            c_spin.setRange(1, 5)
            c_spin.setValue(int(params.get("count", 1)))
            c_spin.valueChanged.connect(lambda v: self._update_param(node, "count", int(v)))
            box.addLayout(field("返回次数", c_spin))

        elif ntype == "input_text":
            t_edit = QLineEdit(str(params.get("text") or ""))
            t_edit.textChanged.connect(lambda v: self._update_param(node, "text", v))
            box.addLayout(field("填入文字", t_edit))

        elif ntype == "loop":
            m_spin = SpinBox()
            m_spin.setRange(1, 200)
            m_spin.setValue(int(params.get("max_iterations", 20)))
            m_spin.valueChanged.connect(lambda v: self._update_param(node, "max_iterations", int(v)))
            box.addLayout(field("最大循环轮数", m_spin))

        elif ntype == "condition":
            chk_cb = _make_combo()
            for k, lbl in (("at_bottom", "是否已滚到页面底部"), ("has_last_match", "上一步是否命中目标"), ("in_app", "是否仍在目标应用内")):
                chk_cb.addItem(lbl, k)
            chk_cb.setCurrentIndex(max(0, chk_cb.findData(params.get("check", "at_bottom"))))
            chk_cb.currentIndexChanged.connect(lambda _i=0, cb=chk_cb: self._update_param(node, "check", cb.currentData()))
            box.addLayout(field("判断条件", chk_cb))

        elif ntype in {"play_video", "locate_video"}:
            pend_cb = QCheckBox("仅播放待完成（橙色）视频任务点")
            pend_cb.setChecked(bool(params.get("only_pending", True)))
            pend_cb.toggled.connect(lambda v: self._update_param(node, "only_pending", v))
            box.addWidget(pend_cb)
            if ntype == "play_video":
                watch_cb = QCheckBox("全程监测至播完返回（系统音频 + 视觉防弹窗）")
                watch_cb.setChecked(bool(params.get("watch_to_end", True)))
                watch_cb.toggled.connect(lambda v: self._update_param(node, "watch_to_end", v))
                box.addWidget(watch_cb)

        elif ntype in {"view_pdf", "locate_attachment"}:
            wc_edit = QLineEdit(str(params.get("wildcard") or "*.pdf"))
            wc_edit.textChanged.connect(lambda v: self._update_param(node, "wildcard", v))
            box.addLayout(field("文档通配符", wc_edit))
            if ntype == "view_pdf":
                ret_cb = QCheckBox("确认正文后自动返回章节")
                ret_cb.setChecked(bool(params.get("auto_return", True)))
                ret_cb.toggled.connect(lambda v: self._update_param(node, "auto_return", v))
                box.addWidget(ret_cb)

        elif ntype in {"auto_quiz", "locate_quiz"}:
            for key, label, placeholder in (
                ("chapter", "所属章节", "留空时使用当前章节"),
                ("quiz_key", "测验编号", "同一章节有多份测验时分别填写"),
            ):
                value = QLineEdit(params.get(key, ""))
                value.setMaxLength(120)
                value.setPlaceholderText(placeholder)
                value.textChanged.connect(lambda text_value, field_key=key: self._update_param(node, field_key, text_value))
                box.addLayout(field(label, value))
            if ntype == "auto_quiz":
                for key, label, default in (
                    ("use_bank", "优先使用本地题库", True),
                    ("use_ocs", "未命中时查询 OCS 外部题库", False),
                    ("use_ai", "未命中时回退 AI 解析", True),
                    ("auto_save", "自动填入并原地保存草稿", False),
                    ("submit_after_verify", "全部核实后自动提交测验", False),
                ):
                    cb = QCheckBox(label)
                    cb.setChecked(bool(params.get(key, default)))
                    cb.toggled.connect(lambda v, fk=key: self._update_param(node, fk, v))
                    box.addWidget(cb)
                box.addWidget(text("也可拆分为「定位测验表单 → 自动答题填入 → 保存测验草稿 / 自动提交测验」自由连线。", "muted", wrap=True))

        elif ntype == "fill_quiz":
            for key, label, default in (
                ("use_bank", "优先查询本地题库", True),
                ("use_ocs", "未命中时查询 OCS 题库", True),
                ("use_ai", "未命中时回退 AI 批量解析", True),
                ("fill_answers", "自动点击选项并填入填空", True),
            ):
                cb = QCheckBox(label)
                cb.setChecked(bool(params.get(key, default)))
                cb.toggled.connect(lambda v, fk=key: self._update_param(node, fk, v))
                box.addWidget(cb)
            box.addWidget(text("整卷全部核实走绿口（可连「自动提交测验」或「保存测验草稿」）；有待核对题走红口（建议连「保存测验草稿」）。", "muted", wrap=True))

        elif ntype == "save_quiz_draft":
            reopen_cb = QCheckBox("保存后退出并重进复核（默认关闭，避免循环）")
            reopen_cb.setChecked(bool(params.get("reopen_verify", False)))
            reopen_cb.toggled.connect(lambda v: self._update_param(node, "reopen_verify", v))
            box.addWidget(reopen_cb)
            box.addWidget(text("滚到测验底部点击「保存」并确认提示弹窗，原地完成不返回章节列表。", "muted", wrap=True))

        elif ntype == "submit_quiz":
            complete_cb = QCheckBox("仅在整卷全部核实无遗漏时才提交（推荐）")
            complete_cb.setChecked(bool(params.get("only_when_complete", True)))
            complete_cb.toggled.connect(lambda v: self._update_param(node, "only_when_complete", v))
            box.addWidget(complete_cb)
            verify_cb = QCheckBox("提交后核实学习通显示「已完成」")
            verify_cb.setChecked(bool(params.get("verify_finished", True)))
            verify_cb.toggled.connect(lambda v: self._update_param(node, "verify_finished", v))
            box.addWidget(verify_cb)
            box.addWidget(text("未全部核实时将走红口，可连到「保存测验草稿」或「核对测验提交」作为保底。", "muted", wrap=True))

        elif ntype in {"skip_manual", "locate_manual"}:
            kw_edit = QLineEdit(str(params.get("keywords") or "投票问卷|调查问卷|主题讨论"))
            kw_edit.textChanged.connect(lambda v: self._update_param(node, "keywords", v))
            box.addLayout(field("跳过关键词（竖线分隔）", kw_edit))
            if ntype == "skip_manual":
                rs_edit = QLineEdit(str(params.get("reason") or "需人工交互，已自动跳过"))
                rs_edit.textChanged.connect(lambda v: self._update_param(node, "reason", v))
                box.addLayout(field("日志说明", rs_edit))

        elif ntype == "record_skip":
            for key, label in (("label", "任务名称（选填）"), ("reason", "跳过原因")):
                value = QLineEdit(str(params.get(key, "")))
                value.textChanged.connect(lambda v, field_key=key: self._update_param(node, field_key, v))
                box.addLayout(field(label, value))

        elif ntype in {"workbench_log", "workbench_confirm"}:
            message = QLineEdit(str(params.get("message") or ""))
            message.textChanged.connect(lambda v: self._update_param(node, "message", v))
            box.addLayout(field("工作台显示的消息", message))

        elif ntype == "end":
            msg_edit = QLineEdit(str(params.get("message") or "流程完成"))
            msg_edit.textChanged.connect(lambda v: self._update_param(node, "message", v))
            box.addLayout(field("完成提示语", msg_edit))
            verified = QCheckBox("确认整门课程完成")
            verified.setChecked(bool(params.get("course_complete", False)))
            verified.toggled.connect(lambda v: self._update_param(node, "course_complete", v))
            box.addWidget(verified)
            box.addWidget(text("勾选时，从识别课程完成凭据的成功出口连入，识别节点须关闭自动点击。", "muted", wrap=True))

        elif ntype == "call_pipeline":
            file_cb = _make_combo()
            file_cb.addItem("请选择外部流程文件…", "")
            cur_pid = self.current_doc["id"] if self.current_doc else ""
            available = self.store.list_pipelines()
            for pdoc in available:
                if pdoc["id"] == cur_pid:
                    continue
                tag = "内置" if pdoc.get("builtin") or pdoc["id"] in BUILTIN_PIPELINES else "自定义"
                file_cb.addItem(f"[{tag}] {pdoc['name']}", pdoc["id"])
            saved_ref = str(params.get("pipeline_id") or "")
            file_cb.setCurrentIndex(max(0, file_cb.findData(saved_ref)))

            entry_cb = _make_combo()

            def _fill_entries(ref_id: str, selected_entry: str = "start"):
                entry_cb.blockSignals(True)
                entry_cb.clear()
                if not ref_id:
                    entry_cb.addItem("从头开始 (start)", "start")
                else:
                    for nid, nlbl in self.store.entry_nodes_for(ref_id):
                        entry_cb.addItem(nlbl, nid)
                entry_cb.setCurrentIndex(max(0, entry_cb.findData(selected_entry)))
                entry_cb.blockSignals(False)

            _fill_entries(saved_ref, str(params.get("target_node") or "start"))

            def _on_file_picked(_i=0):
                if self._building_inspector:
                    return
                pid = str(file_cb.currentData() or "")
                pname = ""
                for d in available:
                    if d["id"] == pid:
                        pname = d["name"]
                        break
                node.setdefault("params", {})["pipeline_id"] = pid
                node["params"]["pipeline_name"] = pname
                node["params"]["target_node"] = "start"
                _fill_entries(pid, "start")
                jump_btn.setEnabled(bool(pid))
                self.canvas.refresh_node(node["id"])
                self._mark_dirty()

            file_cb.currentIndexChanged.connect(_on_file_picked)
            entry_cb.currentIndexChanged.connect(lambda _i=0, cb=entry_cb: self._update_param(node, "target_node", str(cb.currentData() or "start")))
            box.addLayout(field("目标外部流程文件", file_cb))
            box.addLayout(field("调用入口节点", entry_cb))

            ctx_cb = QCheckBox("传递上下文（共享上次命中目标与画面）")
            ctx_cb.setChecked(bool(params.get("pass_context", True)))
            ctx_cb.toggled.connect(lambda v: self._update_param(node, "pass_context", v))
            box.addWidget(ctx_cb)

            jump_btn = button(
                "打开目标流程文件编辑 →",
                lambda: self._jump_to_external_pipeline(
                    str(node["params"].get("pipeline_id") or ""),
                    str(node["params"].get("target_node") or "start"),
                ),
            )
            jump_btn.setEnabled(bool(saved_ref))
            box.addWidget(jump_btn)
            box.addWidget(button("+ 新建外部子流程文件并绑定", lambda: self._create_external_sub_pipeline(node)))

        elif ntype == "sub_entry":
            en_edit = QLineEdit(str(params.get("entry_name") or "公共子入口"))
            en_edit.setMaxLength(40)
            en_edit.textChanged.connect(lambda v: self._update_param(node, "entry_name", v))
            box.addLayout(field("外部入口名称", en_edit))
            ed_edit = QLineEdit(str(params.get("description") or ""))
            ed_edit.setPlaceholderText("说明这个入口的功能，供其他流程选用")
            ed_edit.textChanged.connect(lambda v: self._update_param(node, "description", v))
            box.addLayout(field("入口说明（选填）", ed_edit))
            if self.current_doc is not None:
                callers = self.store.find_callers(self.current_doc["id"])
                if callers:
                    box.addWidget(text(f"当前文件已被 {len(callers)} 处外部调用：", "muted"))
                    for cdoc, cnode in callers[:4]:
                        box.addWidget(button(
                            f"← 查看调用方：{cdoc['name']} ({cnode['title']})",
                            lambda _c=False, p=cdoc["id"], n=cnode["id"]: self._jump_to_external_pipeline(p, n),
                            "link",
                        ))
                else:
                    box.addWidget(text("提示：其他流程拖入「调用外部流程」即可选择此入口。", "muted", wrap=True))

        if ntype in {"locate_video", "locate_attachment"}:
            anchor = QCheckBox("用上一步命中的区域指定目标")
            anchor.setChecked(bool(params.get("use_last_match", False)))
            anchor.toggled.connect(lambda v: self._update_param(node, "use_last_match", v))
            box.addWidget(anchor)

        if ntype not in {"start", "end"}:
            timeout = DecimalSpinBox()
            timeout.setRange(0.5, 3600)
            timeout.setValue(float(node.get("timeout", DEFAULT_TIMEOUT.get(ntype, 15.0))))
            timeout.valueChanged.connect(lambda v: self._update_node_field(node, "timeout", float(v)))
            box.addLayout(field("节点超时（秒，含重试）", timeout))
            r_spin = SpinBox()
            r_spin.setRange(0, 10)
            r_spin.setValue(int(node.get("max_retries", 0)))
            r_spin.valueChanged.connect(lambda v: self._update_node_field(node, "max_retries", int(v)))
            box.addLayout(field("失败自动重试次数", r_spin))

        self.inspector_layout.addWidget(c)
        self.inspector_layout.addStretch()
        self._building_inspector = False

    def _update_node_field(self, node: dict, key: str, value):
        if self._building_inspector:
            return
        node[key] = value
        self.canvas.refresh_node(node["id"])
        self._mark_dirty()

    def _update_param(self, node: dict, key: str, value):
        if self._building_inspector:
            return
        node.setdefault("params", {})[key] = value
        self.canvas.refresh_node(node["id"])
        self._mark_dirty()

    def _apply_node_generalize(self, node: dict, mode: str, value: str):
        node.setdefault("params", {})["mode"] = mode
        node["params"]["value"] = value
        self.canvas.refresh_node(node["id"])
        self._mark_dirty()
        self._on_node_selected(node)

    def _capture_node_template(self, node: dict, status_lbl: QLabel):
        crop = self.mini_preview.cropped()
        if crop is None or self.current_image is None:
            self.notice.setText("请先在右侧画面上拖蓝框选一个小图标。")
            return
        scale = preview_scale(self.current_image.size)
        sample = crop.resize(tuple(max(3, round(s * scale)) for s in crop.size), Image.Resampling.LANCZOS)
        try:
            node.setdefault("params", {})["value"] = encode_template(sample)
            status_lbl.setText(f"已截取小图标 ({sample.width}×{sample.height} px)")
            self.canvas.refresh_node(node["id"])
            self._mark_dirty()
        except ValueError as error:
            self.notice.setText(str(error))

    # ── Mini Preview + Live Node Debugging ───────────────────────────────
    def _toggle_preview_panel(self):
        visible = self.preview_panel.isVisible()
        if visible:
            sizes = self.splitter.sizes()
            if len(sizes) == 4 and sizes[3] >= 260:
                self._saved_preview_width = sizes[3]
            self.preview_panel.setVisible(False)
            self.preview_toggle_button.setText("显示右侧画面")
        else:
            self.preview_panel.setVisible(True)
            self.preview_toggle_button.setText("收起右侧画面")
            sizes = self.splitter.sizes()
            if len(sizes) == 4:
                pw = max(320, self._saved_preview_width)
                sizes[1] = max(360, sizes[1] - pw)
                sizes[3] = pw
                self.splitter.setSizes(sizes)

    def _clear_preview_marks(self):
        self.mini_preview.crop = None
        self.mini_preview.roi = None
        self.mini_preview.hit = None
        self.mini_preview.overlays = []
        self.mini_preview.update()

    def _set_preview_frame(self, image, snapshot):
        self.current_snapshot = snapshot
        self.current_image = image
        self._last_test_box = None
        self._last_test_image = None
        self.mini_preview.set_image(image)

    def capture_screen(self):
        if self.window.task_active():
            self.notice.setText("请先停止正在运行的任务再获取画面。")
            return
        self.notice.setText("正在获取模拟器画面与控件树…")

        def job():
            try:
                return self.window.devices.inspect_ui_tree()
            except Exception:
                return None, self.window.devices.capture_for_preview()

        def done(result):
            if self.cancel.is_set():
                return
            snap, img = result
            self._set_preview_frame(img, snap)
            self.notice.setText(f"已载入画面（{img.width}×{img.height}）" + (f"，含 {len(snap.nodes)} 个控件。" if snap else "。"))
            self.update_buttons()

        if not self.window.jobs.submit("device", job, done, lambda e: self.notice.setText(str(e)), owner=self):
            self.notice.setText("设备正忙，请稍后再试。")

    def import_image(self):
        try:
            if img := open_image(self, max_pixels=MAX_FRAME_PIXELS):
                self._set_preview_frame(img, None)
                self.update_buttons()
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.notice.setText(str(error))

    def _on_preview_clicked(self, point):
        if self.selected_node is None or self.current_image is None:
            return
        px, py = point
        ntype = self.selected_node["type"]
        if ntype == "click":
            w, h = self.current_image.size
            self.selected_node["params"]["target"] = "fixed_point"
            self.selected_node["params"]["x"] = round(px / w, 4)
            self.selected_node["params"]["y"] = round(py / h, 4)
            self.canvas.refresh_node(self.selected_node["id"])
            self._on_node_selected(self.selected_node)
            self._mark_dirty()
            return
        if ntype == "find_ui_node" and self.current_snapshot is not None:
            w, h = self.current_image.size
            hits = []
            for node in self.current_snapshot.nodes:
                if not node.visible or (not node.label and not node.resource_id):
                    continue
                box = self.current_snapshot.box(node, (w, h))
                if box and box[0] <= px <= box[0] + box[2] and box[1] <= py <= box[1] + box[3]:
                    hits.append((box[2] * box[3], 0 if node.web else 1, node, box))
            if hits:
                hits.sort(key=lambda item: (item[0], item[1]))
                _, _, best, box = hits[0]
                self.mini_preview.hit = box
                self.mini_preview.update()
                if best.label:
                    self.selected_node["params"]["mode"] = "contains"
                    self.selected_node["params"]["value"] = best.label
                elif best.resource_id:
                    self.selected_node["params"]["mode"] = "id"
                    self.selected_node["params"]["value"] = best.resource_id.rsplit("/", 1)[-1]
                self.selected_node["params"]["web"] = bool(best.web)
                self.canvas.refresh_node(self.selected_node["id"])
                self._on_node_selected(self.selected_node)
                self._mark_dirty()
                self.notice.setText(f"已从截图点选控件填入：{best.label or best.resource_id}")

    def test_selected_node(self):
        if self.selected_node is None or self.current_doc is None or self.current_image is None:
            self.notice.setText("请先选中一个节点，并获取或导入一张页面画面。")
            return
        node = self.selected_node
        image = self.current_image
        frame = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
        doc = deepcopy(self.current_doc)
        anchor = self._last_test_box if self._last_test_image is image else None
        _, course_name = self._debug_course(doc["id"])
        args = (doc, node["id"], frame, self.current_snapshot, anchor, course_name)
        self.canvas.clear_statuses()

        def done(payload):
            if self.cancel.is_set() or self.selected_node is not node or self.current_image is not image:
                return
            (ok, detail, box), new_anchor = payload
            self._last_test_image = image
            self._last_test_box = new_anchor
            self.canvas.set_node_status(node["id"], "success" if ok else "error", detail)
            self.mini_preview.overlays = [(box, "#51CC8A")] if box else []
            self.mini_preview.update()
            self.status_pill.setText("命中" if ok else "未命中")
            set_role(self.status_pill, "good" if ok else "warning")
            self.notice.setText(f"[{node['title']}] {detail}")

        def failed(error):
            if not self.cancel.is_set():
                self.status_pill.setText("试跑出错")
                set_role(self.status_pill, "error")
                self.notice.setText(f"节点试跑失败：{error}")

        if node["type"] in {"find_template", "find_ocr", "skip_manual", "locate_manual", "locate_attachment"}:
            if self.window.jobs.submit(
                "pipeline-preview",
                lambda: recognize_pipeline_node(*args, cancel=self.cancel),
                done,
                failed,
                owner=self,
            ):
                self.notice.setText(f"正在试跑「{node['title']}」…")
            return
        try:
            done(inspect_pipeline_node(*args))
        except (ValueError, CourseError) as error:
            failed(error)

    def _debug_course(self, pipeline_id):
        if self.course_path is not None or self.course_name is not None:
            return self.course_path, self.course_name
        courses = [
            course for course in self.window.courses.courses()
            if pipeline_id in (course.document.get("entry_pipeline"), course.document.get("pipeline"))
            and not course.block_reason
        ]
        if len(courses) == 1:
            return courses[0].path, courses[0].name
        return None, ""

    def check_pipeline(self):
        if self.current_doc is None:
            return
        try:
            warnings = pipeline_path_warnings(validate_pipeline(self.current_doc, check_images=False))
        except ValueError as error:
            warnings = [str(error)]
        self.notice.setToolTip("\n".join(warnings))
        if warnings:
            self.status_pill.setText("连线待检查")
            set_role(self.status_pill, "warning")
            first = warnings[0] + (f"。另有 {len(warnings) - 1} 项，可悬停查看" if len(warnings) > 1 else "")
            self.notice.setText(first)
        else:
            self.status_pill.setText("连线检查通过")
            set_role(self.status_pill, "good")
            self.notice.setText("开始节点可到达结束节点，所有可达节点的成功出口均已连接。")

    def stop_debug(self):
        if self._debug_cancel is not None:
            self._debug_cancel.set()
            self.status_pill.setText("正在停止")
            self.notice.setText("正在结束当前设备操作…")
            self.update_buttons()

    def _show_debug_node_state(self, cancel, pipeline_id, node_id, status, detail):
        if (cancel is not self._debug_cancel or cancel.is_set() or self.current_doc is None
                or self.current_doc["id"] != pipeline_id):
            return
        self.canvas.set_node_status(node_id, status, detail)
        if status == "running":
            self.notice.setText(f"正在调试「{detail}」")

    def run_full_pipeline(self):
        if self.current_doc is None or self._debug_cancel is not None:
            return
        if self.window.devices.current is None or self.window.task_active():
            self.notice.setText("请先连接模拟器且确保工作台无正在运行的任务。")
            return
        try:
            doc = validate_pipeline(deepcopy(self.current_doc), check_images=False)
        except ValueError as error:
            self.notice.setText(f"流程图校验失败：{error}")
            return
        course_path, course_name = self._debug_course(doc["id"])
        self.canvas.clear_statuses()
        self.notice.setToolTip("\n".join(pipeline_path_warnings(doc)))
        self.status_pill.setText("调试运行中")
        set_role(self.status_pill, "pill")
        self.notice.setText(f"正在模拟器上调试流程「{doc['name']}」…")

        debug_cancel = self._debug_cancel = Event()

        def job():
            from maacourse.navigation import CourseNavigation
            device = self.window.devices.require()
            with device.control_session():
                nav = CourseNavigation(
                    device,
                    course_path=course_path,
                    runtime=self.store.runtime,
                    report=lambda msg: self.window.log.add(msg, "流程调试"),
                    cancel=debug_cancel,
                )
                trace = []

                def node_state(node_id, status, detail, _box):
                    trace.append((node_id, status, detail))
                    if not self.cancel.is_set() and not debug_cancel.is_set() and shiboken6.isValid(self):
                        try:
                            self.debug_node_state.emit(debug_cancel, doc["id"], node_id, status, detail)
                        except RuntimeError:
                            pass

                runner = PipelineRunner(
                    nav, doc,
                    on_node_state=node_state,
                    course_name=course_name,
                    pipeline_loader=lambda pid: self.store.load(pid, check_images=False),
                )
                summary = runner.run()
                try:
                    final_frame = nav.capture()
                except (CourseError, OSError):
                    final_frame = None
                snapshot = nav.refresh_ui_tree(force=True, container="pipeline") if final_frame is not None else None
                return summary, trace, final_frame, snapshot

        def debug_finished():
            self._debug_cancel = None
            if self.cancel.is_set():
                return False
            if debug_cancel.is_set():
                self.current_snapshot = None
                self._last_test_box = None
                self.status_pill.setText("调试已停止")
                set_role(self.status_pill, "warning")
                self.notice.setText("调试已停止，可以继续编辑流程。")
                self.update_buttons()
                return False
            return True

        def done(payload):
            if not debug_finished():
                return
            summary, trace, final_frame, snapshot = payload
            ok = summary["status"] == "completed"
            self.status_pill.setText("调试完成" if ok else "中断")
            set_role(self.status_pill, "good" if ok else "warning")
            if self.current_doc is None or self.current_doc["id"] != doc["id"]:
                self.notice.setText(f"「{doc['name']}」调试结束：{summary['detail']}")
                self.update_buttons()
                return
            for nid, st, dt in trace:
                self.canvas.set_node_status(nid, st, dt)
            if isinstance(final_frame, np.ndarray) and final_frame.ndim == 3:
                img = Image.fromarray(np.ascontiguousarray(final_frame[:, :, ::-1]))
                self._set_preview_frame(img, snapshot)
            else:
                self.current_snapshot = None
                self._last_test_box = None
            self.notice.setText(f"调试结束（共 {summary['steps']} 步）：{summary['detail']}")
            self.update_buttons()

        def failed(error):
            if not debug_finished():
                return
            self.status_pill.setText("调试出错")
            set_role(self.status_pill, "error")
            self.notice.setText(f"调试出错：{error}")
            self.update_buttons()

        if not self.window.jobs.submit("device", job, done, failed, owner=self):
            self._debug_cancel = None
            self.status_pill.setText("设备正忙")
            set_role(self.status_pill, "warning")
            self.notice.setText("设备正忙，请稍后再试。")
            self.update_buttons()

    def update_buttons(self, *_args):
        busy = self.window.jobs.busy("device")
        device_ok = self.window.devices.current is not None and not self.window.task_active() and not busy
        self.capture_button.setEnabled(device_ok)
        self.run_all_button.setEnabled(device_ok and self.current_doc is not None)
        self.stop_debug_button.setVisible(self._debug_cancel is not None)
        self.stop_debug_button.setEnabled(self._debug_cancel is not None and not self._debug_cancel.is_set())
        self.check_pipeline_button.setEnabled(self.current_doc is not None and self._debug_cancel is None)
        can_test_node = (
            self.selected_node is not None
            and self.current_image is not None
            and self.selected_node["type"] in {
                "find_ui_node", "find_ocr", "find_color", "find_template", "skip_manual",
                "locate_manual", "locate_attachment",
            }
        )
        self.test_node_button.setEnabled(can_test_node and not busy and not self.window.jobs.busy("pipeline-preview"))
        is_user = bool(self.current_doc and PIPELINE_ID.fullmatch(str(self.current_doc.get("id", ""))))
        self.save_button.setText(("保存 *" if self._dirty else "保存") if is_user else "另存为…")
        set_role(self.save_button, "primary" if self._dirty else "secondary")
