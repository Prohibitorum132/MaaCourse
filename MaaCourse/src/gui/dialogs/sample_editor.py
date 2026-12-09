from pathlib import Path

from PIL import Image
from PySide6.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLineEdit, QVBoxLayout

from maacourse.course import valid_roi

from ...core.course_manager import IMAGE_ROOT, sample_metadata, save_sample
from ...services.maa_service import match_sample
from ..components.image_selector import ImageSelector, open_image
from ..widgets import ComboBox, DecimalSpinBox, button, card, field, heading, text


class SampleEditor(QDialog):
    def __init__(self, window, title, instruction, spec, *, category="课程专属", library_path=None, chapter=False,
                 source=None):
        super().__init__(window)
        self.window = window
        self.result_spec = None
        self.created_template = None
        self.library_path = library_path
        self.badge_offset = spec.get("badge_offset") if chapter else None
        self.template_path = spec.get("template")
        self.template = None
        self.setWindowTitle("识别样本 · MaaCourse")
        self.resize(890, 670)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 20)
        outer.addLayout(heading(title, instruction))
        row = QHBoxLayout()
        self.capture_button = button("截取模拟器画面", self.capture, "primary")
        self.capture_button.setEnabled(window.devices.current is not None and not window.task_active())
        row.addWidget(self.capture_button)
        row.addWidget(button("导入本地图片…", self.import_picture))
        row.addWidget(button("从样本库选择…", self.choose_existing))
        row.addStretch()
        outer.addLayout(row)
        body = QHBoxLayout()
        self.picture = ImageSelector()
        self.picture.selected.connect(self.selected)
        body.addWidget(self.picture, 3)
        panel, sidebar = card()
        body.addWidget(panel, 2)
        sidebar.addWidget(text("框选方式", "cardTitle"))
        mode = ComboBox()
        mode.addItem("蓝框 · 要识别的内容", "crop")
        mode.addItem("绿框 · 允许搜索的范围", "roi")
        if chapter:
            mode.addItem("橙色圆 · 标记任务点中心", "badge")
        mode.currentIndexChanged.connect(lambda: setattr(self.picture, "mode", mode.currentData()))
        sidebar.addWidget(mode)
        self.template_note = text("等待框选样本", "muted", wrap=True)
        sidebar.addWidget(self.template_note)
        if chapter:
            sidebar.addWidget(text("可先用蓝框选中章节标题，再用橙色圆点击该行任务点中心。", "muted", wrap=True))
        self.roi = QLineEdit()
        sidebar.addLayout(field("搜索范围 · x, y, 宽, 高", self.roi,
                                "使用 0–1 比例。章节会随页面滚动，搜索区建议覆盖整块章节列表。"))
        self.threshold = DecimalSpinBox()
        self.threshold.setRange(.05, 1)
        self.threshold.setSingleStep(.01)
        self.threshold.setDecimals(2)
        sidebar.addLayout(field("匹配阈值", self.threshold))
        self.category = ComboBox()
        self.category.addItems(["课程专属", "公共样本"])
        self.category.setCurrentText(category)
        sidebar.addLayout(field("样本分类", self.category))
        self.test_button = button("测试匹配", self.test)
        sidebar.addWidget(self.test_button)
        self.notice = text("", "muted", wrap=True)
        sidebar.addWidget(self.notice)
        sidebar.addStretch()
        outer.addLayout(body, 1)
        footer = QHBoxLayout()
        footer.addWidget(text("蓝框决定保存内容，绿框决定运行时去哪里找。", "muted"), 1)
        footer.addWidget(button("取消", self.reject))
        footer.addWidget(button("保存样本" if library_path else "使用此样本", self.save, "primary"))
        outer.addLayout(footer)
        self.load_spec(spec)
        if self.template_path:
            self.load_template(self.template_path, use_metadata=False)
        if source is not None:
            self.show_source(source)
        self.update_actions()

    def update_actions(self):
        device_ready = self.window.devices.current is not None and not self.window.task_active()
        idle = not self.window.jobs.busy("device")
        self.capture_button.setEnabled(device_ready and idle)
        self.test_button.setEnabled(device_ready and idle and self.template is not None and self.picture.source is not None)

    def load_spec(self, spec):
        self.roi.setText(", ".join(f"{part:.5g}" for part in spec.get("roi", [0, 0, 1, 1])))
        self.threshold.setValue(spec.get("threshold", .85))

    def settings(self):
        try:
            roi = tuple(float(part.strip()) for part in self.roi.text().replace("，", ",").split(","))
        except ValueError as error:
            raise ValueError("搜索范围需要填写 4 个 0–1 的数字") from error
        if len(roi) != 4 or not valid_roi(roi):
            raise ValueError("搜索范围必须位于截图内，并且宽、高都大于 0")
        return {"roi": roi, "threshold": self.threshold.value(), "category": self.category.currentText()}

    def set_source(self, image, *, local=False):
        if self.isVisible():
            self.show_source(image, local=local)

    def show_source(self, image, *, local=False):
        self.picture.set_image(image)
        if local:
            self.template = image.copy()
            self.template_path = None
            self.badge_offset = None
            self.template_note.setText(f"已载入整张图片 · {image.width} × {image.height}")
        try:
            roi = self.settings()["roi"]
            self.picture.roi = tuple(round(value * scale) for value, scale in zip(roi, image.size * 2))
            self.picture.update()
        except ValueError:
            pass
        self.notice.setText("可直接使用导入的图片，也可框选其中一部分。" if local else
                            "在画面上拖动蓝框，选取需要识别的文字或图标。")
        self.update_actions()

    def capture(self):
        self.notice.setText("正在获取模拟器画面…")
        self.window.capture_image(self.set_source, self.failed)
        self.update_actions()

    def import_picture(self):
        try:
            if image := open_image(self):
                self.set_source(image, local=True)
        except (OSError, ValueError) as error:
            self.failed(str(error))

    def choose_existing(self):
        path, _ = QFileDialog.getOpenFileName(self, "从识别资源选择", str(IMAGE_ROOT), "PNG (*.png)")
        if path:
            try:
                template = Path(path).resolve().relative_to(IMAGE_ROOT.resolve()).as_posix()
                self.load_template(template)
            except (OSError, ValueError) as error:
                self.failed(f"请选择识别资源目录中的 PNG（{error}）")

    def load_template(self, template, use_metadata=True):
        try:
            with Image.open(IMAGE_ROOT / template) as source:
                self.template = source.convert("RGB")
            if self.template_path and self.template_path != template:
                self.badge_offset = None
                self.picture.badge = None
            self.template_path = template
            self.template_note.setText(f"已选择 {Path(template).name} · {self.template.width} × {self.template.height}")
            if use_metadata:
                metadata = sample_metadata(template)
                if metadata:
                    self.load_spec(metadata)
                    self.category.setCurrentText(metadata.get("category", self.category.currentText()))
            if self.picture.source is None:
                self.picture.set_image(self.template)
            self.update_actions()
        except (OSError, ValueError, TypeError) as error:
            self.failed(str(error))

    def selected(self, mode, box):
        if mode == "badge":
            if not self.picture.crop:
                self.notice.setText("请先用蓝框选中同一行的章节标题，再点击橙色任务点中心。")
                return
            x, y = box
            self.picture.badge = box
            self.badge_offset = [x - self.picture.crop[0], y - self.picture.crop[1]]
            self.picture.update()
            self.notice.setText("已标记该章任务点位置。")
            return
        x, y, width, height = box
        if mode == "roi":
            size_x, size_y = self.picture.source.size
            values = x / size_x, y / size_y, width / size_x, height / size_y
            self.roi.setText(", ".join(f"{value:.7f}" for value in values))
        else:
            self.template = self.picture.cropped()
            self.template_path = None
            self.badge_offset = None
            self.picture.badge = None
            self.picture.update()
            self.template_note.setText(f"已框选样本 · {width} × {height}")
        self.update_actions()

    def test(self):
        try:
            spec = self.settings()
            source, template = self.picture.source, self.template
            device = self.window.devices.require()
            if source.width < template.width or source.height < template.height:
                raise ValueError("样本尺寸超过了测试画面，请重新截取模拟器画面。")
        except (RuntimeError, ValueError) as error:
            self.failed(str(error))
            return
        self.notice.setText("正在调用 Maa 匹配当前画面…")
        if not self.window.jobs.submit("device", lambda: match_sample(device, source, template, spec["roi"], spec["threshold"]),
                                       self.matched, self.failed):
            self.failed("设备正在忙，请稍后重试。")
        self.update_actions()

    def matched(self, hit):
        self.picture.hit = hit.box if hit else None
        self.picture.update()
        self.notice.setText(f"匹配成功 · 相似度 {hit.score:.3f}，黄色框标出识别位置。" if hit else
                            "这个搜索范围内未达到匹配阈值。可调整范围或重新采图。")
        self.update_actions()

    def failed(self, message):
        self.notice.setText(message)
        self.update_actions()

    def save(self):
        try:
            spec = self.settings()
            if self.template is None:
                raise ValueError("请先框选、导入或选择一个样本。")
            if self.library_path:
                self.result_spec = save_sample(self.template, spec, self.library_path)
            elif self.template_path:
                self.result_spec = {"template": self.template_path, "roi": spec["roi"], "threshold": spec["threshold"]}
            else:
                self.result_spec = save_sample(self.template, spec)
                self.created_template = self.result_spec["template"]
            if self.badge_offset is not None:
                self.result_spec["badge_offset"] = self.badge_offset
            self.accept()
        except (OSError, ValueError) as error:
            self.failed(str(error))
