"""Read-only UI tree inspection and comparison with current-frame vision."""
import json
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QHeaderView, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout

from maacourse.chapter_manifest import build_manifest
from maacourse.layouts import DIRECTORY, FLOW, TABS, builtin_layout
from maacourse.page_preview import recognize_page
from maacourse.ui_tree import MAX_XML_BYTES, parse_ui_tree
from ...core.settings import write_json
from ..components.image_selector import ImageSelector, open_image
from ..widgets import button, heading, text

TYPE_LABELS = {"video": "视频", "image": "图片课件", "attachment": "附件", "quiz": "测验",
               "embedded": "内嵌课件", "pending": "待完成标记", "done": "完成标记", "unknown": "未分类"}
STATE_LABELS = {"unknown": "未核实", "pending": "待完成", "done": "已完成标记"}
TREE_LABELS = {"available": "节点可读取", "empty_webview": "正文节点未暴露", "wrong_package": "当前不是学习通节点"}


class UITreePreview(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.snapshot = self.manifest = None
        self.visual = None
        self.cancel = Event()
        self.generation = 0
        self.setWindowTitle("UI 节点与视觉清单")
        self.resize(1180, 820)
        outer = QVBoxLayout(self)
        outer.addLayout(heading("UI 节点与视觉清单", "节点提供文本与结构；截图核对可见位置和图片内容。这里不会点击、答题或提交。"))
        bar = QHBoxLayout()
        self.capture_button = button("读取当前页面", self.capture, "primary")
        bar.addWidget(self.capture_button)
        bar.addWidget(button("导入 XML…", self.import_xml))
        bar.addWidget(button("导入对应截图…", self.import_image))
        self.compare_button = button("对比当前截图", self.compare)
        bar.addWidget(self.compare_button)
        self.export_button = button("导出清单与 XML…", self.export)
        bar.addWidget(self.export_button)
        outer.addLayout(bar)
        body = QHBoxLayout()
        self.picture = ImageSelector()
        body.addWidget(self.picture, 2)
        self.tabs = QTabWidget()
        self.nodes = self.table(["文本 / 描述", "类型", "可见", "可点击", "resource-id"], "节点")
        self.items = self.table(["内容类型", "名称", "状态", "坐标可见"], "内容清单")
        self.items.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.items.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.directory = self.table(["章节编号", "标题", "待完成徽标", "坐标可见"], "章节目录")
        self.questions = self.table(["题号", "题型", "题干", "选项", "含图片"], "文本题目")
        self.comparison = self.table(["类型", "UI 暴露数量", "当前截图数量", "差值"], "视觉对比")
        body.addWidget(self.tabs, 3)
        outer.addLayout(body, 1)
        self.notice = text("连接模拟器后读取，或导入已有 UIAutomator XML。屏外文本可以入清单，但零坐标不能用于点击。", "muted", wrap=True)
        outer.addWidget(self.notice)
        outer.addWidget(button("关闭", self.reject), 0, Qt.AlignmentFlag.AlignRight)
        self.nodes.currentItemChanged.connect(self.highlight)
        self.window.jobs.changed.connect(self.update_buttons)
        self.finished.connect(self.stopped)
        self.update_buttons()

    def table(self, columns, title):
        widget = QTreeWidget()
        widget.setRootIsDecorated(False)
        widget.setHeaderLabels(columns)
        widget.setAlternatingRowColors(True)
        widget.setColumnWidth(0, 170)
        self.tabs.addTab(widget, title)
        return widget

    def stopped(self):
        self.cancel.set()
        self.window.jobs.changed.disconnect(self.update_buttons)

    def update_buttons(self):
        busy = self.window.jobs.busy("device") or self.window.jobs.busy("uitree_compare")
        self.capture_button.setEnabled(not busy and not self.window.task_active() and self.window.devices.current is not None)
        self.compare_button.setEnabled(not busy and self.snapshot is not None and self.picture.source is not None)
        self.export_button.setEnabled(self.manifest is not None)

    def capture(self):
        if self.window.task_active():
            self.failed("请停止当前任务后再读取页面。")
            return
        self.notice.setText("正在读取节点与截图，空 WebView 最多重试一次…")
        generation = self.generation = self.generation + 1

        def done(result):
            if self.cancel.is_set() or generation != self.generation:
                return
            snapshot, image = result
            self.picture.set_image(image)
            self.loaded(snapshot)

        if not self.window.jobs.submit("device", self.window.devices.inspect_ui_tree, done, self.failed):
            self.failed("设备正忙，请稍后再试。")

    def loaded(self, snapshot):
        self.snapshot = snapshot
        self.manifest = build_manifest(snapshot)
        self.visual = None
        for table in (self.nodes, self.items, self.directory, self.questions, self.comparison):
            table.clear()
        self.picture.overlays = []
        self.picture.hit = None
        self.picture.update()
        for node in snapshot.nodes:
            if node.package != "com.chaoxing.mobile":
                continue
            row = QTreeWidgetItem([node.label, node.class_name.rsplit(".", 1)[-1], "是" if node.visible else "屏外/无坐标",
                                  "是" if node.clickable else "否", node.resource_id])
            row.setData(0, Qt.ItemDataRole.UserRole, node.index)
            self.nodes.addTopLevelItem(row)
        for item in self.manifest.items:
            row = QTreeWidgetItem([TYPE_LABELS.get(item.kind, item.kind), item.label, STATE_LABELS.get(item.state, item.state), "是" if item.visible else "否"])
            row.setToolTip(1, item.label)
            self.items.addTopLevelItem(row)
        for entry in self.manifest.directory:
            self.directory.addTopLevelItem(QTreeWidgetItem([entry.number, entry.title,
                str(entry.pending) if entry.pending is not None else "未知", "是" if entry.visible else "否"]))
        for question in self.manifest.questions:
            self.questions.addTopLevelItem(QTreeWidgetItem([str(question.number), question.kind, question.text,
                                                           " | ".join(question.options), "需视觉核对" if question.has_image else "未检测到图片节点"]))
        self.notice.setText(f"{len(snapshot.nodes)} 个节点 · {len(self.manifest.items)} 项内容 · {self.manifest.task_points} 个任务点 · "
                           f"{len(self.manifest.questions)} 道题 · {TREE_LABELS.get(snapshot.status, snapshot.status)}\n" + " ".join(self.manifest.notes))
        self.update_buttons()

    def import_xml(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入节点 XML", filter="UIAutomator XML (*.xml)")
        if not path:
            return
        try:
            with Path(path).open("rb") as handle:
                raw = handle.read(MAX_XML_BYTES + 1)
            # No guessed screen dimensions for imported XML. Import metadata if present.
            size = None
            metadata = Path(path).with_suffix(".json")
            if metadata.is_file() and metadata.stat().st_size < MAX_XML_BYTES:
                doc = json.loads(metadata.read_text(encoding="utf-8"))
                candidate = doc.get("display_size")
                if isinstance(candidate, list) and len(candidate) == 2 and all(type(v) is int and 0 < v <= 20000 for v in candidate):
                    size = tuple(candidate)
            self.generation += 1
            self.picture.set_image(None)
            self.loaded(parse_ui_tree(raw, size=size, scope="import:" + Path(path).stem))
        except (OSError, ValueError) as error:
            self.failed(error)

    def import_image(self):
        try:
            image = open_image(self)
            if image is not None:
                self.generation += 1
                self.picture.set_image(image)
                self.visual = None
                self.comparison.clear()
                self.notice.setText("请确认截图与 XML 来自同一页面。导入截图不证明节点坐标仍然有效。")
                self.update_buttons()
        except (OSError, ValueError) as error:
            self.failed(error)

    def compare(self):
        generation = self.generation
        image = self.picture.source.copy()
        self.notice.setText("正在用现有视觉识别器读取当前截图…")

        def done(result):
            if self.cancel.is_set() or generation != self.generation:
                return
            self.visual = result
            self.comparison.clear()
            comparison = self.manifest.compare(result.elements)
            for row in comparison["counts"]:
                self.comparison.addTopLevelItem(QTreeWidgetItem([TYPE_LABELS.get(row["kind"], row["kind"]), str(row["ui"]), str(row["vision"]), str(row["delta"])]))
            self.tabs.setCurrentWidget(self.comparison)
            self.notice.setText("差值仅供核对：UI 包含屏外内容，视觉只覆盖当前截图；数量一致也不能证明全章完整。图片节点与内嵌课件的分类口径不同。")

        if not self.window.jobs.submit("uitree_compare", lambda: recognize_page(image,
                [builtin_layout(kind) for kind in (DIRECTORY, FLOW, TABS)], cancel=self.cancel), done, self.failed):
            self.failed("已有对比正在运行。")

    def highlight(self, row):
        if row is None or self.snapshot is None or self.picture.source is None:
            return
        node = self.snapshot.nodes[row.data(0, Qt.ItemDataRole.UserRole)]
        self.picture.hit = self.snapshot.box(node, self.picture.source.size)
        self.picture.update()

    def export(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出节点清单", "ui-manifest.json", "JSON (*.json)")
        if path:
            try:
                if Path(path).suffix.lower() != ".json":
                    raise ValueError("请使用 .json 文件名；XML 会保存为同名文件。")
                doc = self.manifest.to_dict() | {"display_size": self.snapshot.size}
                if self.visual is not None:
                    doc["comparison"] = self.manifest.compare(self.visual.elements)
                write_json(path, doc)
                Path(path).with_suffix(".xml").write_text(self.snapshot.xml, encoding="utf-8")
                self.notice.setText("已导出清单和原始 XML；文本题目未自动作答或提交。")
            except (OSError, ValueError) as error:
                self.failed(error)

    def failed(self, error):
        if not self.cancel.is_set():
            self.notice.setText(str(error))
            self.update_buttons()
