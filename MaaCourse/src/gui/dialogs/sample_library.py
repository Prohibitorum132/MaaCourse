import json
import re
from pathlib import Path
from uuid import uuid4

from PIL import Image
from PySide6.QtWidgets import QDialog, QHBoxLayout, QInputDialog, QListWidget, QMessageBox, QVBoxLayout

from maacourse.device import ROOT, RUNTIME

from ...core.course_manager import CUSTOM_SAMPLES, IMAGE_ROOT, sample_metadata
from ..components.image_selector import PicturePreview
from ..widgets import button, heading, text
from .sample_editor import SampleEditor


class SampleLibrary(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("识别样本库 · MaaCourse")
        self.resize(760, 530)
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 20)
        root.addLayout(heading("识别样本库", "查看和维护手动采集的样本。课程编辑器可引用这里的样本。"))
        row = QHBoxLayout()
        self.samples = QListWidget()
        self.samples.currentItemChanged.connect(lambda *_: self.show_sample())
        row.addWidget(self.samples, 2)
        self.preview = PicturePreview("选择一张样本查看预览。")
        row.addWidget(self.preview, 3)
        root.addLayout(row, 1)
        self.notice = text("", "muted", wrap=True)
        root.addWidget(self.notice)
        actions = QHBoxLayout()
        actions.addWidget(button("新建样本", lambda: self.edit(), "primary"))
        self.edit_button = button("查看或测试", lambda: self.edit(self.selected()))
        actions.addWidget(self.edit_button)
        self.rename_button = button("重命名", self.rename)
        actions.addWidget(self.rename_button)
        self.archive = button("移到归档", self.move_to_archive)
        actions.addWidget(self.archive)
        actions.addStretch()
        actions.addWidget(button("关闭", self.reject))
        root.addLayout(actions)
        self.load()

    def load(self, select=None):
        self.samples.clear()
        for index, path in enumerate(sorted(CUSTOM_SAMPLES.glob("*.png"))):
            self.samples.addItem(path.name)
            if path == select:
                self.samples.setCurrentRow(index)
        if self.samples.count() and self.samples.currentItem() is None:
            self.samples.setCurrentRow(0)
        self.show_sample()

    def selected(self):
        item = self.samples.currentItem()
        return CUSTOM_SAMPLES / item.text() if item else None

    def show_sample(self):
        path = self.selected()
        for control in (self.edit_button, self.rename_button, self.archive):
            control.setEnabled(path is not None)
        if path is None:
            self.preview.set_image(None)
            self.notice.setText("样本库没有自定义图片。可在这里新建，也可从课程编辑器采集。")
            return
        try:
            with Image.open(path) as image:
                self.preview.set_image(image.convert("RGB"))
            metadata = sample_metadata(path.relative_to(IMAGE_ROOT).as_posix())
            self.notice.setText(f"{metadata.get('category', '未分类')}  ·  阈值 {metadata.get('threshold', '—')}  ·  搜索区 {metadata.get('roi', '—')}")
        except (OSError, ValueError, AttributeError) as error:
            self.notice.setText(str(error))

    def used_by(self, path):
        paths = {course.path for course in self.window.course_records}
        paths.update((ROOT / "config").rglob("*.json"))
        paths.update((RUNTIME / "courses").glob("*.json"))
        if self.window.tasks:
            paths.update(Path(path) for path in self.window.tasks.store.active_course_paths())
        for source in paths:
            try:
                doc = json.loads(source.read_text(encoding="utf-8"))
                directory = IMAGE_ROOT / doc["template_root"]
                samples = [doc["entry"], doc["title"], *doc["chapters"]]
                if any((directory / spec.get("template", "")).resolve() == path.resolve() for spec in samples):
                    return doc["name"]
            except (OSError, KeyError, TypeError, ValueError, AttributeError):
                continue
        return None

    def edit(self, path=None):
        try:
            spec = {}
            if path:
                template = path.relative_to(IMAGE_ROOT).as_posix()
                spec = sample_metadata(template) | {"template": template}
            in_use = path and self.used_by(path)
            editor = SampleEditor(self.window, "编辑识别样本" if path else "新建识别样本",
                                  "可通过 Maa 测试样本的搜索范围和相似度。", spec,
                                  category=spec.get("category", "公共样本"),
                                  library_path=spec.get("template") if path and not in_use else None)
            if editor.exec():
                self.load(IMAGE_ROOT / editor.result_spec["template"])
        except (OSError, ValueError, TypeError) as error:
            self.notice.setText(str(error))

    def rename(self):
        path = self.selected()
        if path is None:
            return
        if course := self.used_by(path):
            self.notice.setText(f"「{course}」正在引用这个样本。更新课程引用后才能重命名。")
            return
        name, confirmed = QInputDialog.getText(self, "重命名样本", "样本名称", text=path.stem)
        if not confirmed or name == path.stem:
            return
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", name):
            self.notice.setText("名称可使用字母、数字、下划线和连字符。")
            return
        try:
            target = CUSTOM_SAMPLES / f"{name}.png"
            if target.exists():
                raise ValueError("已有同名样本。")
            path.rename(target)
            self.load(target)
        except (OSError, ValueError) as error:
            self.notice.setText(str(error))

    def move_to_archive(self):
        path = self.selected()
        if path is None:
            return
        if course := self.used_by(path):
            self.notice.setText(f"「{course}」正在引用这个样本。更新课程引用后才能归档。")
            return
        if QMessageBox.question(self, "归档样本", f"将 {path.name} 移到本地归档？") != QMessageBox.StandardButton.Yes:
            return
        try:
            folder = RUNTIME / "archived-samples" / uuid4().hex[:8]
            folder.mkdir(parents=True)
            path.rename(folder / path.name)
            self.load()
            self.notice.setText(f"样本已归档至 {folder}")
        except OSError as error:
            self.notice.setText(str(error))
