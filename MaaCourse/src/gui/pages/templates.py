from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QMessageBox,
    QWidget,
)

from maacourse.pipeline_schema import BUILTIN_PIPELINES, make_edge, make_group, make_node
from ..widgets import ComboBox, button, card, field, heading, page_layout, text


class TemplatesPage(QWidget):
    """Streamlined Pipeline Studio hub replacing the legacy Base Layout clutter."""

    def __init__(self, window):
        super().__init__()
        self.window = window
        self.setObjectName("pageBody")
        layout = page_layout(self)
        layout.addLayout(
            heading(
                "流程工作室",
                "用可视化拖拽、录制操作与跨文件外部节点，自由编排「进入课程」和「章节学习」全流程。",
            )
        )

        # Primary Card: Visual Drag-and-Drop Pipeline Library
        frame, body = card()
        body.addWidget(text("拖拽流程图库（Pipeline Studio）", "cardTitle"))
        body.addWidget(
            text(
                "支持节点分组、实时录制操作、多文件流程包导入导出，以及跨文件调用外部子流程；"
                "内置「进入课程」与 3 套章节学习预设，可随时复制微调或从零搭建。",
                "muted",
                wrap=True,
            )
        )
        self.choice = ComboBox()
        self.choice.currentIndexChanged.connect(self._update_meta)
        body.addLayout(field("选择流程图", self.choice))
        self.meta_label = text("", "muted", wrap=True)
        body.addWidget(self.meta_label)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(button("打开拖拽流程编辑器", self.open_pipeline_editor, "primary"))
        row.addWidget(button("● 录制新流程", self.record_new_pipeline))
        row.addWidget(button("+ 新建流程…", self.new_pipeline))
        row.addWidget(button("导入流程/包…", self.import_pipeline))
        self.delete_button = button("删除", self.delete_pipeline)
        row.addWidget(self.delete_button)
        row.addStretch()
        row.addWidget(button("刷新", self.reload, "link"))
        body.addLayout(row)
        layout.addWidget(frame)

        # Compact 3-Step Guide
        guide_card, gbox = card()
        gbox.addWidget(text("三步上手", "cardTitle"))
        gbox.addWidget(
            text(
                "1. 点「● 录制新流程」直接在设备画面上点选生成节点，或点「打开拖拽流程编辑器」自由组合积木与分组。\n"
                "2. 可拆成多个流程文件，通过「调用外部流程 / 外部入口节点」互相复用；文字条件支持 {{course_name}} 自动适配不同课程名。\n"
                "3. 在「课程管理 → 编辑课程」中分别绑定「进入课程流程」和「章节学习流程」，即可按你的流程全自动运行。",
                "muted",
                wrap=True,
            )
        )
        layout.addWidget(guide_card)

        # Unobtrusive utility footer link
        util = QHBoxLayout()
        util.setSpacing(10)
        util.addWidget(text("调试辅助：", "muted"))
        util.addWidget(button("查看当前页面 UI 节点清单", self.open_ui_tree, "link"))
        util.addStretch()
        layout.addLayout(util)
        layout.addStretch()

        self._docs = {}
        self.reload()

    def reload(self, select_id=None):
        selected = select_id or self.choice.currentData()
        self.choice.blockSignals(True)
        self.choice.clear()
        self._docs.clear()
        if hasattr(self.window, "pipelines"):
            for doc in self.window.pipelines.list_pipelines():
                pid = doc["id"]
                tag = "内置" if doc.get("builtin") or pid in BUILTIN_PIPELINES else "自定义"
                self._docs[pid] = doc
                self.choice.addItem(f"[{tag}] {doc['name']}", pid)
        if selected:
            idx = self.choice.findData(selected)
            if idx >= 0:
                self.choice.setCurrentIndex(idx)
        self.choice.blockSignals(False)
        self._update_meta()

    def _update_meta(self):
        pid = self.choice.currentData()
        if not pid or pid not in self._docs:
            self.meta_label.setText("")
            self.delete_button.setEnabled(False)
            return
        doc = self._docs[pid]
        is_builtin = bool(doc.get("builtin") or pid in BUILTIN_PIPELINES)
        n_nodes = len(doc.get("nodes") or ())
        n_groups = len(doc.get("groups") or ())
        n_refs = len(self.window.pipelines.referenced_pipeline_ids(doc))
        n_callers = len(self.window.pipelines.find_callers(pid))
        desc = (doc.get("description") or "").strip()
        stats = f"节点 {n_nodes} 个 · 分组 {n_groups} 个 · 调用外部 {n_refs} 个 · 被外部调用 {n_callers} 处"
        self.meta_label.setText(f"{stats}\n{desc}" if desc else stats)
        self.delete_button.setEnabled(not is_builtin)

    def open_pipeline_editor(self, initial_id=None):
        from ..dialogs.pipeline_editor import PipelineEditor

        target = initial_id if isinstance(initial_id, str) and initial_id else self.choice.currentData()
        PipelineEditor(self.window, initial_id=target).exec()
        self.reload(select_id=target)

    def record_new_pipeline(self):
        from ..dialogs.pipeline_recorder import PipelineRecorderDialog

        dlg = PipelineRecorderDialog(self.window, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted or not dlg.generated_nodes:
            return
        default_name = dlg.generated_group_title or "录制的新流程"
        name, ok = QInputDialog.getText(self, "保存录制流程", "新流程名称：", text=default_name)
        if not ok or not name.strip():
            return
        try:
            doc = self.window.pipelines.create(name.strip(), description="由操作录制器自动生成")
            created_nodes = []
            for idx, spec in enumerate(dlg.generated_nodes):
                n = make_node(
                    spec["type"],
                    pos=(300.0 + (idx % 5) * 255.0, 180.0 + (idx // 5) * 135.0),
                    title=spec.get("title"),
                    params=spec.get("params"),
                )
                doc["nodes"].insert(-1, n)
                created_nodes.append(n)
            end_node = next(n for n in doc["nodes"] if n["type"] == "end")
            end_node["pos"] = [300.0 + (len(created_nodes) % 5) * 255.0, 180.0 + (len(created_nodes) // 5) * 135.0]
            edges = []
            prev_id = "start"
            for n in created_nodes:
                edges.append(make_edge(prev_id, n["id"], "next"))
                prev_id = n["id"]
            edges.append(make_edge(prev_id, end_node["id"], "next"))
            doc["edges"] = edges
            if created_nodes:
                doc["groups"] = [make_group(dlg.generated_group_title or "录制步骤", [n["id"] for n in created_nodes], color="#0D9488")]
            saved = self.window.pipelines.save(doc)
            self.reload(select_id=saved["id"])
            self.open_pipeline_editor(saved["id"])
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "保存录制流程失败", str(error))

    def new_pipeline(self):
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
            created = self.window.pipelines.create(name.strip(), template_id=template_id)
            self.reload(select_id=created["id"])
            self.open_pipeline_editor(created["id"])
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "新建失败", str(error))

    def import_pipeline(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入流程或流程包 JSON", filter="流程图 (*.json)")
        if not path:
            return
        try:
            entry, all_docs = self.window.pipelines.import_bundle(path)
            self.reload(select_id=entry["id"])
            if len(all_docs) > 1:
                self.meta_label.setText(f"已导入流程包「{entry['name']}」（共含 {len(all_docs)} 个关联流程文件）。")
            else:
                self.meta_label.setText(f"已导入流程「{entry['name']}」。")
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "导入失败", str(error))

    def delete_pipeline(self):
        pid = self.choice.currentData()
        if not pid or pid in BUILTIN_PIPELINES:
            return
        doc = self._docs.get(pid, {})
        if QMessageBox.question(self, "删除流程图", f"确定删除「{doc.get('name', pid)}」吗？") != QMessageBox.StandardButton.Yes:
            return
        try:
            self.window.pipelines.delete(pid)
            self.reload()
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "删除失败", str(error))

    def open_ui_tree(self):
        from ..dialogs.ui_tree_preview import UITreePreview

        UITreePreview(self.window).exec()
