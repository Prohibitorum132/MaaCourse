from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QScrollArea,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from maacourse.course import resolve_chapter_scope, validate_chapter_scope
from maacourse.device import CourseError
from maacourse.layouts import AUTO, CONTENT_TYPES, DEFAULT_LAYOUTS, LAYOUT_ID, layout_role

from ...core.course_manager import IMAGE_ROOT
from ..widgets import ComboBox, DecimalSpinBox, SpinBox, button, card, field, heading, icon_tile, text
from .layout_preview import LayoutPreview
from .sample_editor import SampleEditor


class CourseEditor(QDialog):
    def __init__(self, window, course=None):
        super().__init__(window)
        self.window = window
        self.course = course
        self.doc = window.courses.document(course)
        self.template_paths = set()
        self.chapter_image = None
        self.saved_id = None
        self.setWindowTitle("课程编辑 · MaaCourse")
        self.resize(760, 740)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 18, 20, 16)
        outer.setSpacing(12)
        outer.addLayout(heading("编辑课程" if course else "添加课程", "填好课程名、自定义运行流程与章节范围即可开始学习；旧版布局与备用样本收纳在第二页。"))

        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)
        self.make_main_tab()
        self.make_advanced_tab()

        self.notice = text("", "muted", wrap=True)
        outer.addWidget(self.notice)
        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(button("取消", self.reject))
        footer.addWidget(button("保存课程", self.save, "primary"))
        outer.addLayout(footer)

        self.render_samples()
        self.render_chapters()
        self.layout_changed(initial=True)
        self.name.setFocus()

    @staticmethod
    def _scrollable(page):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(page)
        return scroll

    # ── Tab 1: All everyday settings on one clean screen ─────────────────
    def make_main_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        # Card 1: Course identity
        c1, b1 = card(compact=True)
        b1.addWidget(text("1. 课程信息", "cardTitle"))
        name_row = QHBoxLayout()
        name_row.setSpacing(10)
        self.name = QLineEdit(self.doc["name"])
        self.name.setPlaceholderText("填写学习通中显示的完整课程名，如 计算机网络")
        self.aliases = QLineEdit("；".join(self.doc.get("title_aliases", [])))
        self.aliases.setPlaceholderText("选填，多个别名用分号隔开")
        name_row.addLayout(field("课程名称", self.name), 3)
        name_row.addLayout(field("课程别名（选填）", self.aliases), 2)
        b1.addLayout(name_row)
        layout.addWidget(c1)

        # Card 2: Custom Pipelines (Entry + Chapter) & Content Types
        c2, b2 = card(compact=True)
        b2.addWidget(text("2. 运行流程与处理内容", "cardTitle"))

        entry_row = QHBoxLayout()
        entry_row.setSpacing(8)
        self.entry_pipeline_choice = ComboBox()
        self.entry_pipeline_choice.currentIndexChanged.connect(self._sync_entry_pipeline_mode)
        entry_row.addLayout(field("进入课程流程（选填 · 自定义怎么进入这门课）", self.entry_pipeline_choice), 1)
        entry_btn_wrap = QVBoxLayout()
        entry_btn_wrap.addStretch()
        entry_btn_wrap.addWidget(button("编排/录制…", lambda: self.open_pipeline_editor(for_entry=True)))
        entry_row.addLayout(entry_btn_wrap)
        b2.addLayout(entry_row)

        self.entry_full_course = QCheckBox("由进入流程接管整门课")
        self.entry_full_course.setToolTip("整门课程的完成状态由流程中勾选「确认整门课程完成」的结束节点确认")
        self.entry_full_course.setChecked(bool(self.doc.get("entry_pipeline_full_course", False)))
        b2.addWidget(self.entry_full_course)

        pipe_row = QHBoxLayout()
        pipe_row.setSpacing(8)
        self.pipeline_choice = ComboBox()
        pipe_row.addLayout(field("章节学习流程（选填 · 自定义章节内怎么看视频/PDF/答题）", self.pipeline_choice), 1)
        pipe_btn_wrap = QVBoxLayout()
        pipe_btn_wrap.addStretch()
        pipe_btn_wrap.addWidget(button("拖拽编排…", lambda: self.open_pipeline_editor(for_entry=False)))
        pipe_row.addLayout(pipe_btn_wrap)
        b2.addLayout(pipe_row)

        self.reload_pipelines(self.doc.get("pipeline"), self.doc.get("entry_pipeline"))
        self._sync_entry_pipeline_mode()

        b2.addWidget(text("要自动处理的内容类型（使用系统默认策略时生效）", "fieldLabel"))
        grid = QGridLayout()
        grid.setContentsMargins(0, 2, 0, 2)
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        self.content_checks = {}
        enabled = set(self.doc.get("enabled_content", CONTENT_TYPES))
        for idx, (kind, label) in enumerate(CONTENT_TYPES.items()):
            check = QCheckBox(label)
            check.setChecked(kind in enabled)
            self.content_checks[kind] = check
            grid.addWidget(check, idx // 2, idx % 2)
        b2.addLayout(grid)
        layout.addWidget(c2)

        # Card 3: Chapter Scope
        c3, b3 = card(compact=True)
        b3.addWidget(text("3. 学习章节范围", "cardTitle"))
        self.scope_mode = ComboBox()
        self.scope_mode.addItem("全部章节（自动识别并按顺序学习）", "all")
        self.scope_mode.addItem("仅运行指定章节", "selected")
        resolved = resolve_chapter_scope(self.doc)
        self.scope_mode.setCurrentIndex(0 if resolved is None else 1)
        self.scope_mode.currentIndexChanged.connect(self.toggle_scope_mode)
        b3.addWidget(self.scope_mode)

        self.scope_box = QWidget()
        scope_layout = QVBoxLayout(self.scope_box)
        scope_layout.setContentsMargins(0, 4, 0, 0)
        scope_layout.setSpacing(6)
        self.scope_tree = QTreeWidget()
        self.scope_tree.setRootIsDecorated(False)
        self.scope_tree.setAlternatingRowColors(True)
        self.scope_tree.setHeaderLabels(["勾选 / 编号", "章节名称"])
        self.scope_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.scope_tree.setColumnWidth(0, 120)
        self.scope_tree.setMaximumHeight(130)
        scope_layout.addWidget(self.scope_tree)
        self.scope_manual = QLineEdit()
        self.scope_manual.setPlaceholderText("可手动填章节编号，逗号分隔，例如：1.1, 1.2, 2.1")
        scope_layout.addLayout(field("指定章节编号", self.scope_manual))
        b3.addWidget(self.scope_box)
        self.populate_scope_picker(resolved)
        self.toggle_scope_mode()
        layout.addWidget(c3)

        layout.addStretch()
        self.tabs.addTab(self._scrollable(page), "基本设置")

    # ── Tab 2: Optional Fallback Samples & Legacy Pixel Params ───────────
    def make_advanced_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        layout.addWidget(text("默认优先通过 OCR 和 UI 控件自动识别课程与章节，一般无需配置本页。", "muted", wrap=True))

        # Course entry/title fallback samples
        s_card, s_box = card(compact=True)
        s_box.addWidget(text("课程入口与标题备用样本（OCR 失败时兜底）", "cardTitle"))
        self.sample_labels = {}
        self.sample_images = {}
        details = (
            ("entry", "课程入口样本", "在「我学的课」列表框选课程名称。"),
            ("title", "课程标题样本", "打开课程详情页，在顶部框选标题。"),
        )
        for key, title, description in details:
            row = QHBoxLayout()
            row.setSpacing(10)
            preview = icon_tile("capture")
            preview.setFixedSize(64, 38)
            self.sample_images[key] = preview
            row.addWidget(preview)
            column = QVBoxLayout()
            column.setSpacing(2)
            column.addWidget(text(title, "fieldLabel"))
            current = text("", "muted")
            self.sample_labels[key] = current
            column.addWidget(current)
            row.addLayout(column, 1)
            row.addWidget(button("选择样本…", lambda _checked=False, k=key, t=title, d=description: self.choose_sample(k, t, d)))
            s_box.addLayout(row)
        layout.addWidget(s_card)

        # Chapter fallback samples
        ch_card, cs_layout = card(compact=True)
        hdr = QHBoxLayout()
        hdr.addWidget(text("章节列表备用样本（可选）", "cardTitle"))
        hdr.addStretch()
        hdr.addWidget(button("从页面识别采用章节…", self.preview_layout, "link"))
        cs_layout.addLayout(hdr)
        self.chapters = QTreeWidget()
        self.chapters.setRootIsDecorated(False)
        self.chapters.setAlternatingRowColors(True)
        self.chapters.setMinimumHeight(130)
        self.chapters.setMaximumHeight(190)
        self.chapters.setHeaderLabels(["启用 / 编号", "章节名称", "识别样本"])
        self.chapters.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.chapters.setColumnWidth(0, 110)
        self.chapters.setColumnWidth(2, 160)
        self.chapters.currentItemChanged.connect(self.load_chapter)
        self.chapters.itemChanged.connect(self.toggle_chapter)
        cs_layout.addWidget(self.chapters)
        form = QHBoxLayout()
        self.chapter_id = QLineEdit()
        self.chapter_id.setPlaceholderText("例如 1.1")
        self.chapter_name = QLineEdit()
        self.chapter_name.setPlaceholderText("例如 网络分层")
        form.addLayout(field("章节编号", self.chapter_id), 1)
        form.addLayout(field("章节名称（选填）", self.chapter_name), 2)
        cs_layout.addLayout(form)
        actions = QHBoxLayout()
        actions.addWidget(button("添加并采样本", self.add_chapter))
        self.edit_sample = button("重选样本", self.edit_chapter)
        actions.addWidget(self.edit_sample)
        self.save_text_chapter = button("保存文字项", self.update_text_chapter)
        actions.addWidget(self.save_text_chapter)
        self.up = button("上移", lambda: self.move_chapter(-1))
        self.down = button("下移", lambda: self.move_chapter(1))
        actions.addWidget(self.up)
        actions.addWidget(self.down)
        actions.addStretch()
        self.remove = button("移除", self.remove_chapter)
        actions.addWidget(self.remove)
        cs_layout.addLayout(actions)
        layout.addWidget(ch_card)

        # Collapsible legacy layout & pixel parameters (collapsed by default!)
        self.legacy_expanded = False
        self.legacy_toggle = button("▶ 旧版页面布局与像素参数（一般无需修改，推荐使用拖拽流程）", self._toggle_legacy, "link")
        layout.addWidget(self.legacy_toggle, 0, Qt.AlignmentFlag.AlignLeft)
        self.legacy_card, leg_box = card(compact=True)

        lay_row = QHBoxLayout()
        lay_row.setSpacing(10)
        self.layout_choices = {"directory": ComboBox(), "content": ComboBox()}
        lay_row.addLayout(field("旧版章节目录布局", self.layout_choices["directory"]), 1)
        lay_row.addLayout(field("旧版章节正文布局", self.layout_choices["content"]), 1)
        leg_box.addLayout(lay_row)
        self.reload_layouts(self.doc["layouts"])
        for combo in self.layout_choices.values():
            combo.currentIndexChanged.connect(lambda _idx=0: self.layout_changed(initial=False))

        self.custom_rules = QCheckBox("允许选中的旧版自定义布局驱动自动化运行")
        self.custom_rules.setChecked(bool(self.doc.get("run_custom_content_rules", False)))
        leg_box.addWidget(self.custom_rules)

        leg_form = QFormLayout()
        self.chapter_roi = QLineEdit(", ".join(str(value) for value in self.doc["chapter_roi"]))
        leg_form.addRow("默认章节搜索区", self.chapter_roi)
        self.chapter_threshold = DecimalSpinBox()
        self.chapter_threshold.setRange(0.05, 1.0)
        self.chapter_threshold.setValue(self.doc["chapter_threshold"])
        leg_form.addRow("默认章节阈值", self.chapter_threshold)
        self.offsets = []
        for axis, value in zip(("横向", "纵向"), self.doc["badge_offset"]):
            control = SpinBox()
            control.setRange(-500, 500)
            control.setValue(value)
            self.offsets.append(control)
            leg_form.addRow(f"任务点偏移 · {axis}像素", control)
        leg_box.addLayout(leg_form)
        leg_box.addWidget(text("仅用于旧版图片模板与基础布局兼容，一般无需修改。", "muted", wrap=True))
        self.legacy_card.setVisible(False)
        layout.addWidget(self.legacy_card)

        layout.addStretch()
        self.tabs.addTab(self._scrollable(page), "高级与旧版兼容（可选）")

    def _toggle_legacy(self):
        self.legacy_expanded = not self.legacy_expanded
        self.legacy_card.setVisible(self.legacy_expanded)
        prefix = "▼" if self.legacy_expanded else "▶"
        self.legacy_toggle.setText(f"{prefix} 旧版页面布局与像素参数（一般无需修改，推荐使用拖拽流程）")

    def reload_layouts(self, refs):
        for key, combo in self.layout_choices.items():
            combo.blockSignals(True)
            combo.clear()
            if key == "content":
                combo.addItem("自动判断（推荐）", AUTO)
            for layout_id, name in self.window.layouts.choices(key == "directory"):
                combo.addItem(name, layout_id)
            index = combo.findData(refs[key])
            if index < 0:
                combo.addItem("原布局文件缺失，请重新选择", refs[key])
                index = combo.count() - 1
            combo.setCurrentIndex(index)
            combo.blockSignals(False)

    def selected_layouts(self):
        return {key: combo.currentData() for key, combo in self.layout_choices.items()}

    def alias_values(self):
        return [part.strip() for part in self.aliases.text().replace("；", ";").split(";") if part.strip()]

    def layout_changed(self, *, initial=False):
        refs = self.selected_layouts()
        has_custom = bool(
            LAYOUT_ID.fullmatch(str(refs["directory"])) or LAYOUT_ID.fullmatch(str(refs["content"]))
        )
        self.custom_rules.setVisible(has_custom)
        self.custom_rules.setEnabled(has_custom)
        # Auto-enable when user explicitly switches to a custom layout so they don't forget!
        if has_custom and not initial and not self.custom_rules.isChecked():
            self.custom_rules.setChecked(True)
        self.save_text_chapter.setVisible(True)

    def _sync_entry_pipeline_mode(self):
        has_entry = bool(self.entry_pipeline_choice.currentData())
        self.entry_full_course.setVisible(has_entry)
        self.entry_full_course.setEnabled(has_entry)

    def reload_pipelines(self, current_id, current_entry_id=None):
        choices = self.window.pipelines.choices() if getattr(self.window, "pipelines", None) is not None else []

        self.entry_pipeline_choice.blockSignals(True)
        self.entry_pipeline_choice.clear()
        self.entry_pipeline_choice.addItem("使用系统默认方式进入学习通课程", None)
        for pid, pname in choices:
            self.entry_pipeline_choice.addItem(pname, pid)
        eidx = self.entry_pipeline_choice.findData(current_entry_id)
        self.entry_pipeline_choice.setCurrentIndex(max(0, eidx))
        self.entry_pipeline_choice.blockSignals(False)

        self.pipeline_choice.blockSignals(True)
        self.pipeline_choice.clear()
        self.pipeline_choice.addItem("使用系统默认章节学习策略（推荐）", None)
        for pid, pname in choices:
            self.pipeline_choice.addItem(pname, pid)
        idx = self.pipeline_choice.findData(current_id)
        self.pipeline_choice.setCurrentIndex(max(0, idx))
        self.pipeline_choice.blockSignals(False)

    def open_pipeline_editor(self, *, for_entry: bool = False):
        from .pipeline_editor import PipelineEditor

        initial = (
            self.entry_pipeline_choice.currentData() or "chaoxing_enter_course"
            if for_entry
            else self.pipeline_choice.currentData() or "chaoxing_standard_flow"
        )
        editor = PipelineEditor(
            self.window, initial_id=initial, course_path=self.course.path if self.course else None,
            course_name=self.name.text().strip(),
        )
        editor.exec()
        chosen = editor.current_doc["id"] if editor.current_doc else initial
        if for_entry:
            self.reload_pipelines(self.pipeline_choice.currentData(), chosen)
            self._sync_entry_pipeline_mode()
        else:
            self.reload_pipelines(chosen, self.entry_pipeline_choice.currentData())

    def create_base_layout(self):
        from ..pages.templates import NewBaseLayoutDialog

        wizard = NewBaseLayoutDialog(self.window, parent=self)
        if wizard.exec() and wizard.created_doc is not None:
            created = wizard.created_doc
            refs = self.selected_layouts()
            key = "directory" if layout_role(created) == "directory" else "content"
            refs[key] = created["id"]
            self.reload_layouts(refs)
            self.custom_rules.setChecked(True)
            self.layout_changed(initial=False)
            self.notice.setText(f"已新建并选中基础布局「{created['name']}」，可点「配置规则与识别测试…」补充规则。")

    def preview_layout(self):
        try:
            sample = None
            title = self.doc["title"]
            if template := title.get("template"):
                with Image.open(IMAGE_ROOT / template) as image:
                    if min(image.size) >= 3 and max(image.size) <= 512:
                        sample = (image.convert("RGB"), title["roi"], title["threshold"])
            dialog = LayoutPreview(
                self.window,
                refs=self.selected_layouts(),
                titles=(self.name.text().strip(), *self.alias_values()),
                title_sample=sample,
                adopt_chapters=True,
            )
            if dialog.exec():
                self.reload_layouts(dialog.refs)
                self.layout_changed(initial=False)
                existing = {chapter["id"]: chapter for chapter in self.doc["chapters"]}
                for chapter_id, title_text in dialog.candidates:
                    if chapter_id in existing:
                        existing[chapter_id]["name"] = title_text
                    else:
                        self.doc["chapters"].append({"id": chapter_id, "name": title_text, "enabled": True})
                if dialog.candidates:
                    self.chapter_image = dialog.chapter_image
                    self.render_chapters()
                    self.notice.setText(f"已采用 {len(dialog.candidates)} 条章节，请点右下角「保存课程」。")
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.notice.setText(str(error))

    def choose_sample(self, key, title, instruction):
        default = {"roi": [0.15, 0.10, 0.82, 0.88] if key == "entry" else [0.10, 0.035, 0.87, 0.085],
                   "threshold": 0.82 if key == "entry" else 0.88}
        spec = self.pick_sample(title, instruction, default | self.doc[key])
        if spec:
            self.doc[key] = spec
            self.render_samples()

    def pick_sample(self, title, instruction, spec, *, chapter=False):
        dialog = SampleEditor(self.window, title, instruction, spec, chapter=chapter,
                              source=self.chapter_image if chapter else None)
        if dialog.exec():
            if dialog.created_template:
                self.template_paths.add(dialog.created_template)
            return dialog.result_spec
        return None

    def render_samples(self):
        for key, label in self.sample_labels.items():
            template = self.doc[key].get("template")
            label.setText(f"已配置 · {Path(template).name}" if template else "未配置（默认使用 OCR）")
            if template:
                pixmap = QPixmap(str(IMAGE_ROOT / template))
                self.sample_images[key].setPixmap(pixmap.scaled(60, 34, Qt.AspectRatioMode.KeepAspectRatio,
                                                              Qt.TransformationMode.SmoothTransformation))

    def populate_scope_picker(self, resolved_scope):
        known = {}
        if self.course is not None and getattr(self.window, "history", None) is not None:
            for cid, name, _ordinal, _seen in self.window.history.chapter_inventory(self.course.path):
                known[cid] = name
        for chapter in self.doc.get("chapters", ()):
            cid = chapter["id"]
            if cid not in known or (not known[cid] and chapter.get("name")):
                known[cid] = chapter.get("name", "")
        self.scope_tree.clear()
        for cid, name in known.items():
            item = QTreeWidgetItem([cid, name or "—"])
            checked = resolved_scope is not None and cid in resolved_scope
            item.setCheckState(0, Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self.scope_tree.addTopLevelItem(item)
        self.scope_tree.setVisible(bool(known))
        if resolved_scope is not None:
            extras = [cid for cid in resolved_scope if cid not in known]
            if extras:
                self.scope_manual.setText(", ".join(sorted(extras)))

    def toggle_scope_mode(self):
        self.scope_box.setVisible(self.scope_mode.currentData() == "selected")

    def collect_chapter_scope(self):
        if self.scope_mode.currentData() == "all":
            return "all"
        selected = []
        seen = set()
        for idx in range(self.scope_tree.topLevelItemCount()):
            item = self.scope_tree.topLevelItem(idx)
            if item.checkState(0) == Qt.CheckState.Checked:
                cid = item.text(0).strip()
                if cid and cid not in seen:
                    selected.append(cid)
                    seen.add(cid)
        manual_raw = self.scope_manual.text().replace("，", ",").replace("；", ",").replace(";", ",")
        for part in manual_raw.split(","):
            cid = part.strip()
            if cid and cid not in seen:
                selected.append(cid)
                seen.add(cid)
        return validate_chapter_scope(selected)

    def render_chapters(self, selected=None):
        self.chapters.blockSignals(True)
        self.chapters.clear()
        for chapter in self.doc["chapters"]:
            row = QTreeWidgetItem([chapter["id"], chapter.get("name") or "—",
                                   Path(chapter.get("template", "")).name or "未设置"])
            row.setCheckState(0, Qt.CheckState.Checked if chapter.get("enabled", True) else Qt.CheckState.Unchecked)
            self.chapters.addTopLevelItem(row)
        self.chapters.blockSignals(False)
        if selected is not None:
            self.chapters.setCurrentItem(self.chapters.topLevelItem(selected))
        else:
            self.load_chapter(None)

    def index(self):
        return self.chapters.indexOfTopLevelItem(self.chapters.currentItem())

    def load_chapter(self, row, _previous=None):
        index = self.chapters.indexOfTopLevelItem(row)
        for widget in (self.edit_sample, self.remove):
            widget.setEnabled(index >= 0)
        self.up.setEnabled(index > 0)
        self.down.setEnabled(0 <= index < len(self.doc["chapters"]) - 1)
        if index != -1:
            chapter = self.doc["chapters"][index]
            self.chapter_id.setText(chapter["id"])
            self.chapter_name.setText(chapter.get("name", ""))
        else:
            self.chapter_id.clear()
            self.chapter_name.clear()

    def toggle_chapter(self, row, column):
        if column == 0:
            self.doc["chapters"][self.chapters.indexOfTopLevelItem(row)]["enabled"] = row.checkState(0) == Qt.CheckState.Checked

    def update_text_chapter(self):
        chapter_id = self.chapter_id.text().strip()
        name = self.chapter_name.text().strip()
        index = self.index()
        if not chapter_id or any(chapter["id"] == chapter_id for i, chapter in enumerate(self.doc["chapters"]) if i != index):
            self.notice.setText("请输入一个未使用的章节编号。")
            return
        if index < 0:
            self.doc["chapters"].append({"id": chapter_id, "name": name, "enabled": True})
            index = len(self.doc["chapters"]) - 1
        else:
            self.doc["chapters"][index].update(id=chapter_id, name=name)
        self.render_chapters(index)

    def chapter_defaults(self):
        return {"roi": [float(value) for value in self.chapter_roi.text().replace("，", ",").split(",")],
                "threshold": self.chapter_threshold.value()}

    def add_chapter(self):
        self.save_chapter()

    def edit_chapter(self):
        if self.index() >= 0:
            self.save_chapter(self.index())

    def save_chapter(self, index=None):
        chapter_id = self.chapter_id.text().strip()
        duplicates = {chapter["id"] for i, chapter in enumerate(self.doc["chapters"]) if i != index}
        if not chapter_id or chapter_id in duplicates:
            self.notice.setText("请输入一个未使用的章节编号。")
            self.chapter_id.setFocus()
            return
        try:
            defaults = self.chapter_defaults()
        except ValueError:
            self.notice.setText("旧版参数中的章节搜索区应使用 4 个数字。")
            return
        chapter = self.doc["chapters"][index] if index is not None else {"enabled": True}
        spec = self.pick_sample(f"章节 {chapter_id} 的样本", "框选稳定的章节编号和文字，避开变化的任务点数字。",
                                defaults | chapter, chapter=True)
        if spec:
            chapter.pop("badge_offset", None)
            chapter.update(spec, id=chapter_id, name=self.chapter_name.text().strip())
            if index is None:
                self.doc["chapters"].append(chapter)
            self.render_chapters(index)
            self.notice.setText(f"已更新章节 {chapter_id}。")

    def move_chapter(self, offset):
        index = self.index()
        target = index + offset
        if index >= 0 and 0 <= target < len(self.doc["chapters"]):
            self.doc["chapters"].insert(target, self.doc["chapters"].pop(index))
            self.render_chapters(target)

    def remove_chapter(self):
        index = self.index()
        if index >= 0:
            self.doc["chapters"].pop(index)
            self.render_chapters()

    def save(self):
        try:
            self.doc["name"] = self.name.text().strip()
            self.doc["layouts"] = self.selected_layouts()
            selected_entry_pipeline = self.entry_pipeline_choice.currentData()
            if selected_entry_pipeline:
                self.doc["entry_pipeline"] = selected_entry_pipeline
                if self.entry_full_course.isChecked():
                    self.doc["entry_pipeline_full_course"] = True
                else:
                    self.doc.pop("entry_pipeline_full_course", None)
            else:
                self.doc.pop("entry_pipeline", None)
                self.doc.pop("entry_pipeline_full_course", None)
            selected_pipeline = self.pipeline_choice.currentData()
            if selected_pipeline:
                self.doc["pipeline"] = selected_pipeline
            else:
                self.doc.pop("pipeline", None)
            self.doc["title_aliases"] = self.alias_values()
            selected = [kind for kind, check in self.content_checks.items() if check.isChecked()]
            selected += [rule["kind"] for rule in self.doc.get("content_rules", [])
                         if rule.get("kind") not in selected]
            if "enabled_content" in self.doc or selected != list(CONTENT_TYPES):
                self.doc["enabled_content"] = selected
            if self.custom_rules.isEnabled() and self.custom_rules.isChecked():
                self.doc["run_custom_content_rules"] = True
            else:
                self.doc.pop("run_custom_content_rules", None)
            if not self.doc["name"]:
                self.tabs.setCurrentIndex(0)
                self.name.setFocus()
                raise ValueError("请输入课程名称。")
            self.doc["chapter_scope"] = self.collect_chapter_scope()
            defaults = self.chapter_defaults()
            self.doc["chapter_roi"] = defaults["roi"]
            self.doc["chapter_threshold"] = defaults["threshold"]
            self.doc["badge_offset"] = [control.value() for control in self.offsets]
            self.saved_id = self.window.courses.save(self.doc, self.course)
            retained = {entry.get("template") for entry in (self.doc["entry"], self.doc["title"], *self.doc["chapters"])}
            self.clean_samples(self.template_paths - retained)
            self.accept()
        except (CourseError, OSError, ValueError) as error:
            self.notice.setText(str(error))

    def reject(self):
        self.clean_samples(self.template_paths)
        super().reject()

    def clean_samples(self, paths):
        for template in paths:
            try:
                (IMAGE_ROOT / template).unlink(missing_ok=True)
            except OSError as error:
                self.window.log.add(f"未能清理临时样本（{error}）", "课程")
