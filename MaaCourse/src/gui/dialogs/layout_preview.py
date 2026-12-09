from copy import deepcopy
import re
from threading import Event
from uuid import uuid4

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QMenu,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from maacourse.layouts import (
    ACTION_PRIMITIVES,
    AUTO,
    BUILTIN_LAYOUTS,
    COLOR_BADGES,
    DEFAULT_LAYOUTS,
    ELEMENTS,
    FLOW,
    LAYOUT_ID,
    MAX_ELEMENTS,
    PAGE_ROLES,
    TABS,
    TRAVERSAL_MODES,
    UTILITY_SLOTS,
    V2_RELATIONS,
    encode_template,
    layout_role,
    merge_blueprints,
    slot_display_name,
    upgrade_to_blueprint,
    validate_blueprint_v2,
)
from maacourse.page_preview import CHAPTER_NUMBER, MAX_FRAME_PIXELS, preview_scale, recognize_page, recognize_sequence
from maacourse.rule_engine import suggest_generalizations
from ..components.image_selector import ImageSelector, open_image, to_qimage
from ..widgets import ComboBox, DecimalSpinBox, button, card, field, set_role, text


PURPOSES = (
    ("element", "识别页面里的内容或按钮"),
    ("guard", "确认“这就是目标页面”"),
    ("boundary", "标记页面顶部 / 底部"),
    ("overlay", "屏蔽悬浮按钮或干扰遮罩"),
)

METHOD_OPTIONS = (
    ("ocr_text", "按文字找（OCR，最常用）"),
    ("ui_node", "按页面控件找（UI 节点，最稳定）"),
    ("template", "按小图标找（图片模板）"),
    ("color_badge", "按颜色点找（任务点 / 选中标签）"),
    ("region", "按固定位置区域找"),
)

ACTION_LABELS = (
    (None, "按默认方式处理"),
    ("generic:skip_with_reason", "自动跳过（人工交互，如投票 / 问卷 / 讨论）"),
    ("generic:open_and_verify", "点击打开并确认变化后返回"),
    ("generic:ignore", "直接忽略（不报未知内容）"),
    ("builtin:video", "按内置视频播放处理"),
    ("builtin:quiz", "按内置测验答题处理"),
    ("builtin:attachment", "按内置附件查看处理"),
    ("builtin:embedded", "按内置课件预览处理"),
    ("builtin:reading_probe", "按阅读任务点探针处理"),
)

FRIENDLY_ACTION = {key: label for key, label in ACTION_LABELS if key}

# Curated slot order so the most common targets appear first.
SLOT_ORDER = (
    "__custom__",
    "video",
    "quiz",
    "attachment",
    "embedded",
    "pending",
    "done",
    "chapter_row",
    "chapter_badge",
    "chapter_title",
    "course_title",
    "tab",
    "condition",
    "boundary",
    "error",
    "ignore",
    "question_single",
    "question_multiple",
    "question_judge",
    "question_blank",
)


def rect_tuple(box, size):
    return [value / scale for value, scale in zip(box, size * 2)]


def _matcher_summary(spec: dict) -> str:
    kind = spec.get("matcher", "")
    if kind == "ui_node":
        parts = []
        if spec.get("wildcard"):
            parts.append(f"通配符「{spec['wildcard']}」")
        elif spec.get("text_contains"):
            parts.append(f"含文字「{spec['text_contains']}」")
        elif spec.get("text"):
            parts.append(f"文字「{spec['text']}」")
        elif spec.get("text_regex"):
            parts.append(f"正则「{spec['text_regex']}」")
        if spec.get("resource_id_prefix"):
            parts.append(f"同类控件#{spec['resource_id_prefix']}*")
        elif spec.get("resource_id"):
            parts.append(f"控件#{spec['resource_id'].rsplit('/', 1)[-1]}")
        elif spec.get("resource_id_suffix"):
            parts.append(f"控件#{spec['resource_id_suffix'].rsplit('/', 1)[-1]}")
        return "控件 " + " ".join(parts) if parts else "页面控件"
    if kind == "ocr_text":
        if spec.get("wildcard"):
            return f"通配符「{spec['wildcard']}」"
        val = spec.get("value") or (f"正则:{spec['regex']}" if spec.get("regex") else "")
        prefix = "精确文字" if spec.get("exact") else "含文字"
        return f"{prefix}「{val}」" if val else "文字匹配"
    if kind == "template":
        return f"小图标({spec.get('name') or spec.get('sample') or '已截取'})"
    if kind == "color_badge":
        return f"颜色「{COLOR_BADGES.get(spec.get('color', ''), spec.get('color', ''))}」"
    if kind == "region":
        return "固定区域"
    return str(kind)


_NOISE_ID_PATTERNS = (
    "statusBarBackground",
    "navigationBarBackground",
    "toolBar",
    "toolbar_background",
    "toolbar_content",
    "toolbar_left_action_layout",
    "toolbar_title_layout",
    "decor_content_parent",
    "action_bar_root",
)
_CONTAINER_CLASSES = ("LinearLayout", "RelativeLayout", "FrameLayout", "ViewGroup", "ConstraintLayout")


def _is_noise_node(node) -> bool:
    rid = node.resource_id.rsplit("/", 1)[-1] if node.resource_id else ""
    if any(pat in rid for pat in _NOISE_ID_PATTERNS) and not node.label:
        return True
    if not node.label and not node.web and any(node.class_name.endswith(cls) for cls in _CONTAINER_CLASSES):
        return True
    return False


class LayoutPreview(QDialog):
    def __init__(self, window, *, refs=None, titles=(), title_sample=None, adopt_chapters=False, active_layout=None):
        super().__init__(window)
        self.window = window
        self.refs = dict(refs or DEFAULT_LAYOUTS)
        self.titles, self.title_sample = titles, title_sample
        self.cancel = Event()
        self.can_adopt = adopt_chapters
        self.candidates = []
        self.chapter_image = None
        self.result = None
        self.generation = 0
        self.profile_docs = {}
        self.frames = []
        self.frame_snapshots = []
        self.current_snapshot = None
        self.sequence_results = ()
        self._dirty = False

        self.setWindowTitle("页面规则与识别测试")
        self.resize(1220, 820)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(12)

        # ── Top clean toolbar ────────────────────────────────────────────
        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        toolbar.addWidget(text("当前布局", "fieldLabel"))
        self.profile = ComboBox()
        self.profile.setMinimumWidth(220)
        toolbar.addWidget(self.profile)
        self.save_button = button("保存修改", self.save_current_layout)
        toolbar.addWidget(self.save_button)

        self.more_button = button("更多")
        more_menu = QMenu(self.more_button)
        more_menu.addAction("另存为新基础布局…", self.save_layout)
        more_menu.addSeparator()
        more_menu.addAction("导入模板包…", self.import_package)
        more_menu.addAction("导出当前布局…", self.export_package)
        self.more_button.setMenu(more_menu)
        toolbar.addWidget(self.more_button)

        toolbar.addSpacing(12)
        self.capture_button = button("从模拟器获取画面", self.capture_smart)
        toolbar.addWidget(self.capture_button)
        toolbar.addWidget(button("导入截图…", self.import_image))
        self.frame_picker = ComboBox()
        self.frame_picker.currentIndexChanged.connect(self.select_frame)
        self.frame_picker.setVisible(False)
        toolbar.addWidget(self.frame_picker)
        toolbar.addStretch()

        self.seq_button = button("连续测试", self.test_sequence)
        self.seq_button.setVisible(False)
        toolbar.addWidget(self.seq_button)
        self.test_button = button("测试识别", self.test, "primary")
        toolbar.addWidget(self.test_button)
        outer.addLayout(toolbar)

        # ── Main split: Left Screenshot Canvas | Right 3-Tab Workspace ───
        body = QHBoxLayout()
        body.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(8)
        canvas_bar = QHBoxLayout()
        canvas_bar.setSpacing(8)
        self.canvas_hint = text("提示：点击上方「从模拟器获取画面」或「导入截图…」载入页面。", "muted", wrap=True)
        canvas_bar.addWidget(self.canvas_hint, 1)
        self.trim_button = button("裁掉外框", self.trim)
        self.trim_button.setToolTip("按当前蓝框裁剪画面，去掉模拟器黑边")
        self.trim_button.setVisible(False)
        canvas_bar.addWidget(self.trim_button)
        self.clear_box_button = button("清除框选", self.clear_selection)
        self.clear_box_button.setVisible(False)
        canvas_bar.addWidget(self.clear_box_button)
        left_col.addLayout(canvas_bar)

        self.picture = ImageSelector("点击上方「从模拟器获取画面」或「导入截图…」\n载入页面后，可直接单击点选控件，或拖动框选区域。")
        self.picture.selected.connect(self._on_canvas_selected)
        self.picture.clicked.connect(self._on_canvas_clicked)
        left_col.addWidget(self.picture, 1)
        body.addLayout(left_col, 11)

        # Right 3-tab panel
        self.tabs = QTabWidget()
        self._build_add_tab()
        self._build_rules_tab()
        self._build_results_tab()
        body.addWidget(self.tabs, 10)
        outer.addLayout(body, 1)

        # ── Bottom status bar & footer ───────────────────────────────────
        footer = QHBoxLayout()
        footer.setSpacing(10)
        self.page_pill = text("未测试", "pill")
        footer.addWidget(self.page_pill)
        self.notice = text("选择或新建布局后，可在右侧按 3 步添加规则并即时测试效果。", "muted", wrap=True)
        footer.addWidget(self.notice, 1)
        self.adopt_button = button("核对并采用章节…", self.adopt)
        self.adopt_button.setVisible(adopt_chapters)
        footer.addWidget(self.adopt_button)
        footer.addWidget(button("完成", self.accept, "primary"))
        outer.addLayout(footer)

        self.profile.currentIndexChanged.connect(self.show_rules)
        self.reload_choices(select=active_layout)
        self.show_rules()
        self._sync_form_visibility()
        self.update_buttons()
        self.window.jobs.changed.connect(self.update_buttons)
        self.finished.connect(self.stopped)

    # ── Build Tab 1: Guided Add Rule Form ────────────────────────────────
    def _build_add_tab(self):
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        # Step 1: Purpose
        step1_frame, step1 = card(compact=True)
        step1_frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        step1.addWidget(text("1. 这条规则用来做什么？", "cardTitle"))
        self.purpose_combo = ComboBox()
        for key, label in PURPOSES:
            self.purpose_combo.addItem(label, key)
        self.purpose_combo.currentIndexChanged.connect(self._sync_form_visibility)
        step1.addWidget(self.purpose_combo)

        self.guard_any_check = QCheckBox("可选锚点（满足任意一条即可；不勾选则必须同时命中）")
        step1.addWidget(self.guard_any_check)

        self.boundary_box = QWidget()
        b_layout = QVBoxLayout(self.boundary_box)
        b_layout.setContentsMargins(0, 2, 0, 0)
        self.boundary_combo = ComboBox()
        self.boundary_combo.addItem("页面底部标记（看到它表示已滚到底）", "end_markers")
        self.boundary_combo.addItem("页面顶部标记（看到它表示已在顶部）", "top_markers")
        b_layout.addWidget(self.boundary_combo)
        step1.addWidget(self.boundary_box)
        layout.addWidget(step1_frame)

        # Step 2: How to find it (dynamic widgets — hidden when unused!)
        self.step2_frame, step2 = card(compact=True)
        step2.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.step2_frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        step2.addWidget(text("2. 怎么找到它？", "cardTitle"))
        self.method = ComboBox()
        for key, label in METHOD_OPTIONS:
            self.method.addItem(label, key)
        self.method.currentIndexChanged.connect(self._on_method_changed)
        step2.addWidget(self.method)

        # 2a. OCR Text panel
        self.panel_ocr = QWidget()
        p_ocr = QVBoxLayout(self.panel_ocr)
        p_ocr.setContentsMargins(0, 4, 0, 0)
        p_ocr.setSpacing(8)
        ocr_row = QHBoxLayout()
        ocr_row.setSpacing(8)
        self.ocr_mode = ComboBox()
        self.ocr_mode.addItem("包含即可（模糊）", "contains")
        self.ocr_mode.addItem("通配符（如 *.pdf）", "wildcard")
        self.ocr_mode.addItem("精确一致", "exact")
        self.ocr_mode.addItem("正则表达式", "regex")
        self.expected = QLineEdit()
        self.expected.setMaxLength(160)
        self.expected.setPlaceholderText("输入关键词或通配符，如：投票问卷、*.pdf")
        self.expected.textChanged.connect(self._refresh_suggestions)
        ocr_row.addWidget(self.ocr_mode, 2)
        ocr_row.addWidget(self.expected, 3)
        p_ocr.addLayout(ocr_row)
        self.ocr_roi_hint = text("查找范围：全屏（可在左侧图上拖绿框缩小查找区域）", "muted", wrap=True)
        p_ocr.addWidget(self.ocr_roi_hint)
        step2.addWidget(self.panel_ocr)

        # 2b. UI Node panel
        self.panel_node = QWidget()
        self.panel_node.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        p_node = QVBoxLayout(self.panel_node)
        p_node.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        p_node.setContentsMargins(0, 4, 0, 0)
        p_node.setSpacing(8)
        self.node_picker = ComboBox()
        self.node_picker.addItem("尚未读取页面控件（可点顶部「从模拟器获取画面」获取）", None)
        self.node_picker.currentIndexChanged.connect(self._node_picked)
        p_node.addLayout(field("点左侧图直接选控件，或从下方列表选", self.node_picker))
        node_row = QHBoxLayout()
        node_row.setSpacing(8)
        self.node_mode = ComboBox()
        self.node_mode.addItem("包含文字（模糊）", "contains")
        self.node_mode.addItem("通配符（如 *.pdf）", "wildcard")
        self.node_mode.addItem("同类控件前缀", "id_prefix")
        self.node_mode.addItem("精确文字", "text")
        self.node_mode.addItem("精确控件 ID", "id")
        self.node_mode.addItem("正则表达式", "regex")
        self.node_value = QLineEdit()
        self.node_value.setMaxLength(160)
        self.node_value.setPlaceholderText("自动填入，或手动输入关键词 / *.pdf / 控件前缀")
        self.node_value.textChanged.connect(self._refresh_suggestions)
        node_row.addWidget(self.node_mode, 2)
        node_row.addWidget(self.node_value, 3)
        p_node.addLayout(node_row)
        node_opts = QHBoxLayout()
        self.node_web_check = QCheckBox("仅匹配网页内控件")
        self.show_all_nodes_check = QCheckBox("显示系统外壳控件")
        self.show_all_nodes_check.toggled.connect(lambda: self._populate_nodes(self.current_snapshot))
        node_opts.addWidget(self.node_web_check)
        node_opts.addWidget(self.show_all_nodes_check)
        node_opts.addStretch()
        p_node.addLayout(node_opts)
        step2.addWidget(self.panel_node)

        # Smart one-click fuzzy generalization suggestions bar (shared by OCR & UI Node!)
        self.suggest_box = QWidget()
        self.suggest_box.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.suggest_layout = QVBoxLayout(self.suggest_box)
        self.suggest_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        self.suggest_layout.setContentsMargins(0, 4, 0, 0)
        self.suggest_layout.setSpacing(4)
        self.suggest_box.setVisible(False)
        step2.addWidget(self.suggest_box)

        # 2c. Template Image panel
        self.panel_template = QWidget()
        p_tpl = QHBoxLayout(self.panel_template)
        p_tpl.setContentsMargins(0, 4, 0, 0)
        p_tpl.setSpacing(10)
        self.sample_thumb = QLabel("未框选")
        self.sample_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sample_thumb.setFixedSize(56, 56)
        self.sample_thumb.setProperty("role", "iconTile")
        p_tpl.addWidget(self.sample_thumb)
        self.sample_status = text("请在左侧图上拖动蓝框，紧贴框选要识别的小图标（3–512 px）。", "muted", wrap=True)
        p_tpl.addWidget(self.sample_status, 1)
        step2.addWidget(self.panel_template)

        # 2d. Color Badge panel
        self.panel_color = QWidget()
        p_col = QVBoxLayout(self.panel_color)
        p_col.setContentsMargins(0, 4, 0, 0)
        p_col.setSpacing(8)
        self.color_combo = ComboBox()
        for c_id, c_label in COLOR_BADGES.items():
            self.color_combo.addItem(c_label, c_id)
        p_col.addLayout(field("选择颜色特征", self.color_combo))
        self.color_roi_hint = text("建议在左侧图上拖绿框限定查找区域，减少误识别。", "muted", wrap=True)
        p_col.addWidget(self.color_roi_hint)
        step2.addWidget(self.panel_color)

        # 2e. Fixed Region panel
        self.panel_region = QWidget()
        p_reg = QVBoxLayout(self.panel_region)
        p_reg.setContentsMargins(0, 4, 0, 0)
        self.region_hint = text("请在左侧图上拖动绿框，框出固定的目标区域。", "muted", wrap=True)
        p_reg.addWidget(self.region_hint)
        step2.addWidget(self.panel_region)

        layout.addWidget(self.step2_frame)

        # Step 3: Element & Action (ONLY shown when purpose == "element")
        self.step3_frame, step3 = card(compact=True)
        self.step3_frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        step3.addWidget(text("3. 这是什么内容？找到后怎么办？", "cardTitle"))

        self.element = ComboBox()
        self.element.addItem("自定义新类型…（例如投票 / 问卷 / 签到）", "__custom__")
        for key in SLOT_ORDER[1:]:
            if key in ELEMENTS:
                self.element.addItem(ELEMENTS[key], key)
            elif key in UTILITY_SLOTS:
                self.element.addItem(f"辅助 · {UTILITY_SLOTS[key]}", key)
        self.element.setCurrentIndex(1)  # default to "视频"
        self.element.currentIndexChanged.connect(self._sync_form_visibility)
        step3.addLayout(field("内容类型", self.element))

        self.custom_slot_box = QWidget()
        cs_row = QHBoxLayout(self.custom_slot_box)
        cs_row.setContentsMargins(0, 0, 0, 0)
        cs_row.setSpacing(8)
        self.custom_slot = QLineEdit()
        self.custom_slot.setMaxLength(24)
        self.custom_slot.setPlaceholderText("英文代号，如 poll / survey")
        self.custom_label = QLineEdit()
        self.custom_label.setMaxLength(24)
        self.custom_label.setPlaceholderText("中文名称（选填），如 随堂投票")
        cs_row.addLayout(field("类型代号（英文）", self.custom_slot), 1)
        cs_row.addLayout(field("显示名称", self.custom_label), 1)
        step3.addWidget(self.custom_slot_box)

        self.action_combo = ComboBox()
        for act_id, act_label in ACTION_LABELS:
            self.action_combo.addItem(act_label, act_id)
        step3.addLayout(field("找到后的处理方式", self.action_combo))
        layout.addWidget(self.step3_frame)

        # Collapsible Advanced Options (hidden by default so UI stays super clean!)
        self.adv_expanded = False
        self.adv_toggle = button("▶ 高级设置（匹配阈值 / 位置关系 / 相对锚点）", self._toggle_advanced, "link")
        layout.addWidget(self.adv_toggle, 0, Qt.AlignmentFlag.AlignLeft)

        self.adv_box = QFrame()
        self.adv_box.setProperty("card", True)
        adv = QVBoxLayout(self.adv_box)
        adv.setContentsMargins(14, 12, 14, 12)
        adv.setSpacing(8)

        thr_rel = QHBoxLayout()
        self.threshold = DecimalSpinBox()
        self.threshold.setRange(0.50, 1.00)
        self.threshold.setSingleStep(0.01)
        self.threshold.setValue(0.85)
        self.relation = ComboBox()
        for key, label in V2_RELATIONS.items():
            self.relation.addItem(label, key)
        self.thr_wrap = QWidget()
        tw = QVBoxLayout(self.thr_wrap)
        tw.setContentsMargins(0, 0, 0, 0)
        tw.addLayout(field("匹配阈值（越低越宽松）", self.threshold))
        self.rel_wrap = QWidget()
        rw = QVBoxLayout(self.rel_wrap)
        rw.setContentsMargins(0, 0, 0, 0)
        rw.addLayout(field("位置关系", self.relation))
        thr_rel.addWidget(self.thr_wrap, 1)
        thr_rel.addWidget(self.rel_wrap, 1)
        adv.addLayout(thr_rel)

        self.anchor_wrap = QWidget()
        aw = QVBoxLayout(self.anchor_wrap)
        aw.setContentsMargins(0, 0, 0, 0)
        aw.setSpacing(6)
        self.anchor = ComboBox()
        self.anchor.addItem("不使用相对锚点（独立查找）", None)
        self.anchor.currentIndexChanged.connect(self._sync_form_visibility)
        aw.addLayout(field("相对已添加的元素定位", self.anchor))

        self.offsets_wrap = QWidget()
        off_row = QHBoxLayout(self.offsets_wrap)
        off_row.setContentsMargins(0, 0, 0, 0)
        off_row.setSpacing(6)
        self.offsets = []
        for label, initial in (("横向偏移", 0.0), ("纵向偏移", 0.0), ("搜索宽", 0.5), ("搜索高", 0.3)):
            spin = DecimalSpinBox()
            spin.setRange(-1.0 if len(self.offsets) < 2 else 0.01, 1.0)
            spin.setSingleStep(0.02)
            spin.setValue(initial)
            spin.setToolTip("按截图宽高比例计算，0.1 表示 10%")
            off_row.addLayout(field(label, spin))
            self.offsets.append(spin)
        aw.addWidget(self.offsets_wrap)
        adv.addWidget(self.anchor_wrap)
        self.adv_box.setVisible(False)
        layout.addWidget(self.adv_box)

        # Big clear CTA button
        self.add_button = button("+ 添加这条规则并测试", self.add_rule, "primary")
        self.add_button.setMinimumHeight(38)
        layout.addWidget(self.add_button)
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(container)
        self.tabs.addTab(scroll, "添加规则")

    # ── Build Tab 2: Configured Rules List ───────────────────────────────
    def _build_rules_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self.layout_summary = text("", "muted", wrap=True)
        layout.addWidget(self.layout_summary)

        self.rules = QTreeWidget()
        self.rules.setRootIsDecorated(False)
        self.rules.setAlternatingRowColors(True)
        self.rules.setHeaderLabels(["用途 / 类型", "识别条件", "处理方式"])
        self.rules.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.rules.setColumnWidth(0, 140)
        self.rules.setColumnWidth(2, 145)
        self.rules.currentItemChanged.connect(self.update_buttons)
        layout.addWidget(self.rules, 1)

        bar = QHBoxLayout()
        self.remove_button = button("删除选中规则", self.remove_rule)
        bar.addWidget(self.remove_button)
        bar.addStretch()
        bar.addWidget(button("继续添加规则", lambda: self.tabs.setCurrentIndex(0), "link"))
        layout.addLayout(bar)
        self.tabs.addTab(page, "已配置规则 (0)")

    # ── Build Tab 3: Recognition Results ─────────────────────────────────
    def _build_results_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self.result_summary = text("点击顶部「测试识别」后，这里会列出画面上命中的所有元素，点击任意行可在左侧高亮。", "muted", wrap=True)
        layout.addWidget(self.result_summary)

        self.results = QTreeWidget()
        self.results.setRootIsDecorated(False)
        self.results.setAlternatingRowColors(True)
        self.results.setHeaderLabels(["识别元素", "状态", "置信度", "命中说明"])
        self.results.header().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.results.setColumnWidth(0, 115)
        self.results.setColumnWidth(1, 58)
        self.results.setColumnWidth(2, 56)
        self.results.currentItemChanged.connect(self.highlight)
        layout.addWidget(self.results, 1)
        self.tabs.addTab(page, "识别结果 (0)")

    # ── Dynamic UI visibility & canvas sync ──────────────────────────────
    def _toggle_advanced(self):
        self.adv_expanded = not self.adv_expanded
        self.adv_box.setVisible(self.adv_expanded)
        prefix = "▼" if self.adv_expanded else "▶"
        self.adv_toggle.setText(f"{prefix} 高级设置（匹配阈值 / 位置关系 / 相对锚点）")

    def _on_method_changed(self):
        method = self.method.currentData()
        self.picture.mode = "crop" if method == "template" else "roi"
        self._sync_form_visibility()
        self._refresh_canvas_hints()

    def _sync_form_visibility(self):
        purpose = self.purpose_combo.currentData()
        method = self.method.currentData()
        is_element = purpose == "element"

        self.guard_any_check.setVisible(purpose == "guard")
        self.boundary_box.setVisible(purpose == "boundary")
        self.step3_frame.setVisible(is_element)
        self.custom_slot_box.setVisible(is_element and self.element.currentData() == "__custom__")

        self.panel_ocr.setVisible(method == "ocr_text")
        self.panel_node.setVisible(method == "ui_node")
        self.panel_template.setVisible(method == "template")
        self.panel_color.setVisible(method == "color_badge")
        self.panel_region.setVisible(method == "region")

        show_thr = method in {"ocr_text", "template"}
        self.thr_wrap.setVisible(show_thr)
        self.rel_wrap.setVisible(is_element)
        self.anchor_wrap.setVisible(is_element)
        self.offsets_wrap.setVisible(is_element and self.anchor.currentData() is not None)
        has_adv = show_thr or is_element
        self.adv_toggle.setVisible(has_adv)
        self.adv_box.setVisible(has_adv and self.adv_expanded)
        self._refresh_suggestions()
        self._refresh_canvas_hints()
        self.update_buttons()

    def _refresh_suggestions(self):
        method = self.method.currentData()
        if method not in {"ocr_text", "ui_node"}:
            self.suggest_box.setVisible(False)
            return
        if method == "ocr_text":
            sample_text, sample_rid = self.expected.text().strip(), ""
        else:
            node = self.node_picker.currentData()
            sample_text = self.node_value.text().strip() or (node.label if node else "")
            sample_rid = node.resource_id if node else ""
        suggestions = suggest_generalizations(sample_text, sample_rid)
        if method == "ocr_text":
            suggestions = [item for item in suggestions if item[1] != "id_prefix"]
        while self.suggest_layout.count():
            child = self.suggest_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
        if not suggestions:
            self.suggest_box.setVisible(False)
        else:
            self.suggest_layout.addWidget(text("一键模糊泛化（避免逐个手动添加）：", "muted"))
            for label, mode, value in suggestions[:3]:
                btn = button(label, lambda _checked=False, m=mode, v=value: self._apply_generalization(m, v))
                self.suggest_layout.addWidget(btn)
            self.suggest_box.setVisible(True)
        self.suggest_box.updateGeometry()
        self.step2_frame.updateGeometry()
        if hasattr(self, "tabs") and self.tabs.count() > 0:
            scroll_w = self.tabs.widget(0)
            if isinstance(scroll_w, QScrollArea) and scroll_w.widget() is not None:
                scroll_w.widget().adjustSize()

    def _apply_generalization(self, mode: str, value: str):
        method = self.method.currentData()
        if method == "ocr_text":
            idx = self.ocr_mode.findData(mode)
            if idx >= 0:
                self.ocr_mode.setCurrentIndex(idx)
            self.expected.setText(value)
        elif method == "ui_node":
            idx = self.node_mode.findData(mode)
            if idx >= 0:
                self.node_mode.setCurrentIndex(idx)
            self.node_value.setText(value)
        self.notice.setText(f"已自动泛化为「{value}」，可匹配所有同类项目，无需逐个添加。")

    def _on_canvas_clicked(self, point):
        """Click directly on the screenshot to pick the smallest visible UI node under the cursor."""
        if self.current_snapshot is None or self.picture.source is None:
            return
        px, py = point
        img_size = self.picture.source.size
        show_all = self.show_all_nodes_check.isChecked()
        matches = []
        for node in self.current_snapshot.nodes:
            if not node.visible or (not node.label and not node.resource_id):
                continue
            if not show_all and _is_noise_node(node):
                continue
            box = self.current_snapshot.box(node, img_size)
            if box is None:
                continue
            x, y, w, h = box
            if x <= px <= x + w and y <= py <= y + h:
                matches.append((w * h, 0 if node.web else 1, node, box))
        if not matches:
            return
        matches.sort(key=lambda item: (item[0], item[1]))
        _, _, best, box = matches[0]
        # Switch to UI node mode if currently on OCR/node, highlight & populate
        if self.method.currentData() != "ui_node":
            self.method.setCurrentIndex(self.method.findData("ui_node"))
        for idx in range(1, self.node_picker.count()):
            if self.node_picker.itemData(idx) == best:
                self.node_picker.setCurrentIndex(idx)
                break
        else:
            self.picture.hit = box
            self.picture.update()
            if best.label:
                self.node_mode.setCurrentIndex(self.node_mode.findData("contains"))
                self.node_value.setText(best.label)
            elif best.resource_id:
                self.node_mode.setCurrentIndex(self.node_mode.findData("id"))
                self.node_value.setText(best.resource_id.rsplit("/", 1)[-1])
            self.node_web_check.setChecked(bool(best.web))
            self._refresh_suggestions()
        self.notice.setText(f"已选中点击位置的控件：{best.label or best.resource_id}")

    def _refresh_canvas_hints(self):
        method = self.method.currentData()
        has_img = self.picture.source is not None
        has_roi = self.picture.roi is not None
        has_crop = self.picture.crop is not None
        self.clear_box_button.setVisible(has_img and (has_roi or has_crop))
        self.trim_button.setVisible(has_img and has_crop and method != "template")

        if not has_img:
            self.canvas_hint.setText("提示：先点顶部「从模拟器获取画面」或「导入截图…」载入页面。")
            return

        if method == "template":
            self.canvas_hint.setText("当前为蓝框截取模式：在图上拖出蓝框，紧贴框选要找的小图标。")
            if has_crop:
                crop_img = self.picture.cropped()
                if crop_img is not None:
                    pix = QPixmap.fromImage(to_qimage(crop_img)).scaled(
                        52, 52, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                    )
                    self.sample_thumb.setPixmap(pix)
                    self.sample_status.setText(f"已截取图标样本：{crop_img.width} × {crop_img.height} px（拖动可重选）")
            else:
                self.sample_thumb.setPixmap(QPixmap())
                self.sample_thumb.setText("未框选")
                self.sample_status.setText("请在左侧图上拖动蓝框，紧贴框选要识别的小图标（3–512 px）。")
        elif method == "region":
            self.canvas_hint.setText("当前为区域框选模式：在图上拖动绿框圈出固定区域。")
            if has_roi:
                x, y, w, h = self.picture.roi
                self.region_hint.setText(f"已选定区域：({x}, {y}) · {w} × {h} px")
            else:
                self.region_hint.setText("请在左侧图上拖动绿框，框出固定的目标区域。")
        else:
            self.canvas_hint.setText("可选：在图上拖绿框限定查找范围；不框选则默认全屏查找。")
            if has_roi:
                x, y, w, h = self.picture.roi
                desc = f"查找范围：已限定绿框区域（{w} × {h} px），点「清除框选」恢复全屏。"
            else:
                desc = "查找范围：全屏（可在左侧图上拖绿框缩小查找区域）。"
            self.ocr_roi_hint.setText(desc)
            self.color_roi_hint.setText(desc)

    def _on_canvas_selected(self, *_args):
        self._refresh_canvas_hints()
        self.update_buttons()

    def clear_selection(self):
        self.picture.roi = None
        self.picture.crop = None
        self.picture.update()
        self._refresh_canvas_hints()
        self.update_buttons()

    # ── Profile & Rules management ───────────────────────────────────────
    def stopped(self):
        self.cancel.set()
        try:
            self.window.jobs.changed.disconnect(self.update_buttons)
        except (RuntimeError, TypeError):
            pass

    def _confirm_discard_dirty(self, action_label: str = "关闭窗口") -> bool:
        if not self._dirty:
            return True
        ans = QMessageBox.question(
            self,
            "未保存的修改",
            f"当前页面布局有未保存的规则修改，是否先保存再{action_label}？",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if ans == QMessageBox.StandardButton.Save:
            self.save_current_layout()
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

    def reload_choices(self, select=None):
        previous = select or self.profile.currentData()
        active = previous[0] if previous else "content"
        target_id = previous[1] if previous else None
        self.profile.blockSignals(True)
        self.profile.clear()
        for doc in self.window.layouts.list_layouts():
            layout_id = doc["id"]
            role = layout_role(doc)
            key = "directory" if role == "directory" else "content"
            tag = "内置" if doc.get("builtin") or layout_id in BUILTIN_LAYOUTS else "自定义"
            self.profile.addItem(f"[{tag}] {doc['name']}", (key, layout_id))
        if self.refs["content"] == AUTO:
            self.profile.addItem("自动判断", ("content", AUTO))

        matched_index = -1
        for index in range(self.profile.count()):
            key, layout_id = self.profile.itemData(index)
            if target_id is not None and layout_id == target_id:
                matched_index = index
                break
            if target_id is None and self.refs[key] == layout_id and active == key:
                matched_index = index
                break
        if matched_index >= 0:
            self.profile.setCurrentIndex(matched_index)
        self.profile.blockSignals(False)

    def profile_doc(self):
        _, layout_id = self.profile.currentData()
        if layout_id == AUTO:
            return self.window.layouts.load_editable(FLOW, check_images=False)
        if layout_id not in self.profile_docs:
            self.profile_docs[layout_id] = self.window.layouts.load_editable(layout_id, check_images=False)
        return self.profile_docs[layout_id]

    def choose_profile(self):
        key, layout_id = self.profile.currentData()
        self.refs[key] = layout_id
        self.sequence_results = ()
        self.clear_result()

    def show_rules(self):
        if not hasattr(self, "rules"):
            return
        self.rules.clear()
        previous_anchor = self.anchor.currentData()
        self.anchor.blockSignals(True)
        self.anchor.clear()
        self.anchor.addItem("不使用相对锚点（独立查找）", None)
        total_rules = 0
        try:
            self.choose_profile()
            doc = self.profile_doc()
            role_name = PAGE_ROLES.get(layout_role(doc), "页面")
            traversal = (doc.get("container") or {}).get("traversal", "vertical_scroll")
            traversal_name = TRAVERSAL_MODES.get(traversal, traversal)
            parent = doc.get("extends")
            parent_name = BUILTIN_LAYOUTS.get(parent, parent) if parent else "独立基础布局"
            self.layout_summary.setText(f"角色：{role_name}  ·  滚动/翻页：{traversal_name}  ·  继承：{parent_name}")

            guard = doc.get("entry_guard") or {}
            for idx, m in enumerate(guard.get("all_of") or ()):
                row = QTreeWidgetItem(["页面确认 · 必选", _matcher_summary(m), "确认目标页面"])
                row.setData(0, Qt.ItemDataRole.UserRole, ("guard_all", idx))
                self.rules.addTopLevelItem(row)
                total_rules += 1
            for idx, m in enumerate(guard.get("any_of") or ()):
                row = QTreeWidgetItem(["页面确认 · 可选", _matcher_summary(m), "确认目标页面"])
                row.setData(0, Qt.ItemDataRole.UserRole, ("guard_any", idx))
                self.rules.addTopLevelItem(row)
                total_rules += 1
            cont = doc.get("container") or {}
            for sec, tag, desc in (
                ("top_markers", "顶部标记", "证明已在顶部"),
                ("end_markers", "底部标记", "滚到这里停止"),
                ("fixed_overlays", "干扰遮罩", "滚动时自动屏蔽"),
            ):
                for idx, m in enumerate(cont.get(sec) or ()):
                    row = QTreeWidgetItem([tag, _matcher_summary(m), desc])
                    row.setData(0, Qt.ItemDataRole.UserRole, (sec, idx))
                    self.rules.addTopLevelItem(row)
                    total_rules += 1
            behaviors = doc.get("behaviors") or {}
            for idx, el in enumerate(doc.get("elements") or ()):
                slot = el["slot"]
                m_desc = " 或 ".join(_matcher_summary(m) for m in el.get("matchers") or ())
                act = (behaviors.get(slot) or {}).get("action")
                act_desc = FRIENDLY_ACTION.get(act, ACTION_PRIMITIVES.get(act, "默认处理")) if act else "默认处理"
                title = el.get("label") or slot_display_name(slot)
                row = QTreeWidgetItem([f"内容 · {title}", m_desc, act_desc])
                row.setData(0, Qt.ItemDataRole.UserRole, ("elements", idx))
                self.rules.addTopLevelItem(row)
                total_rules += 1
                if not all(m.get("matcher") == "region" for m in el.get("matchers") or ()):
                    self.anchor.addItem(f"{idx + 1}. {title}", el["id"])
        except ValueError as error:
            self.failed(str(error))

        self.tabs.setTabText(1, f"已配置规则 ({total_rules})")
        self.anchor.setCurrentIndex(max(0, self.anchor.findData(previous_anchor)))
        self.anchor.blockSignals(False)
        self.update_buttons()

    def edit_doc(self):
        _, layout_id = self.profile.currentData()
        document = self.profile_doc()
        if layout_id in BUILTIN_LAYOUTS or layout_id == AUTO:
            if document.get("builtin"):
                draft = deepcopy(document)
                draft["id"] = f"layout_{uuid4().hex}"
                draft["builtin"] = False
                draft["extends"] = None
                self.profile_docs[layout_id] = draft
                return draft
        return document

    def _build_matcher(self, image) -> dict:
        method = self.method.currentData()
        region = self.picture.roi
        norm_region = rect_tuple(region, image.size) if (region and image is not None) else [0.0, 0.0, 1.0, 1.0]

        if method == "template":
            if image is None:
                raise ValueError("请先载入页面截图，再用蓝框截取小图标。")
            sample = self.picture.cropped()
            if sample is None:
                raise ValueError("请先在左侧截图上拖动蓝框，紧贴框选要找的小图标。")
            scale = preview_scale(image.size)
            sample = sample.resize(tuple(max(3, round(side * scale)) for side in sample.size), Image.Resampling.LANCZOS)
            return {
                "matcher": "template",
                "region": norm_region,
                "value": encode_template(sample),
                "threshold": self.threshold.value(),
            }

        if method == "ocr_text":
            raw = self.expected.text().strip()
            if not raw:
                raise ValueError("请输入要找的文字或通配符。")
            mode = self.ocr_mode.currentData()
            spec = {"matcher": "ocr_text", "region": norm_region, "threshold": self.threshold.value()}
            if mode == "regex":
                spec["regex"] = raw
            elif mode == "wildcard":
                spec["wildcard"] = raw
            elif mode == "exact":
                spec["value"] = raw
                spec["exact"] = True
            else:
                spec["value"] = raw
            return spec

        if method == "ui_node":
            raw = self.node_value.text().strip()
            mode = self.node_mode.currentData()
            node = self.node_picker.currentData()
            spec = {"matcher": "ui_node"}
            if region and image is not None:
                spec["region"] = norm_region
            if raw:
                if mode == "id":
                    if ":id/" in raw:
                        spec["resource_id_suffix"] = raw[raw.index(":id/"):]
                    else:
                        spec["resource_id_suffix"] = f":id/{raw}" if "/" not in raw else raw
                elif mode == "id_prefix":
                    spec["resource_id_prefix"] = raw.lstrip("#")
                elif mode == "regex":
                    spec["text_regex"] = raw
                elif mode == "wildcard":
                    spec["wildcard"] = raw
                elif mode == "contains":
                    spec["text_contains"] = raw
                else:
                    spec["text"] = raw
            elif node is not None:
                if node.resource_id:
                    spec["resource_id"] = node.resource_id
                if node.label:
                    spec["text_contains"] = node.label
            else:
                raise ValueError("请在左侧图上单击一个控件，或手动输入关键词 / 通配符。")
            if self.node_web_check.isChecked() or (node is not None and node.web):
                spec["web"] = True
            return spec

        if method == "color_badge":
            return {
                "matcher": "color_badge",
                "color": self.color_combo.currentData(),
                "region": norm_region,
            }

        # region
        chosen = region or self.picture.crop
        if chosen is None or image is None:
            raise ValueError("请先载入截图并在左侧拖出绿框选定区域。")
        return {"matcher": "region", "region": rect_tuple(chosen, image.size)}

    def _selected_slot(self) -> tuple[str, str]:
        slot = self.element.currentData()
        if slot == "__custom__":
            slug = self.custom_slot.text().strip().lower()
            if not re.fullmatch(r"[a-z][a-z0-9_]{1,24}", slug):
                raise ValueError("自定义类型代号需为 2–25 位小写英文/数字/下划线（例如 poll）。")
            label = self.custom_label.text().strip() or slug
            return f"block:{slug}", label
        return slot, slot_display_name(slot)

    def add_rule(self):
        try:
            image = self.picture.source
            matcher = self._build_matcher(image)
            document = self.edit_doc()
            candidate = deepcopy(document)
            purpose = self.purpose_combo.currentData()

            if purpose == "guard":
                clause = "any_of" if self.guard_any_check.isChecked() else "all_of"
                candidate.setdefault("entry_guard", {"all_of": [], "any_of": []})
                candidate["entry_guard"].setdefault(clause, []).append(matcher)
            elif purpose == "boundary":
                sec = self.boundary_combo.currentData()
                candidate.setdefault("container", {"traversal": "vertical_scroll"})
                candidate["container"].setdefault(sec, []).append(matcher)
            elif purpose == "overlay":
                candidate.setdefault("container", {"traversal": "vertical_scroll"})
                candidate["container"].setdefault("fixed_overlays", []).append(matcher)
            else:
                elements = candidate.setdefault("elements", [])
                if len(elements) >= MAX_ELEMENTS:
                    raise ValueError(f"一个布局最多配置 {MAX_ELEMENTS} 条内容规则。")
                slot, label = self._selected_slot()
                eid = f"el_{len(elements) + 1}_{uuid4().hex[:6]}"
                el = {
                    "id": eid,
                    "slot": slot,
                    "label": label,
                    "relation": self.relation.currentData(),
                    "matchers": [matcher],
                }
                if self.anchor.currentData() is not None:
                    el["anchor_id"] = self.anchor.currentData()
                    el["offset"] = [spin.value() for spin in self.offsets]
                elements.append(el)
                action = self.action_combo.currentData()
                if action:
                    candidate.setdefault("behaviors", {})[slot] = {"action": action, "params": {}}

            validate_blueprint_v2(candidate, check_images=True)
            document.clear()
            document.update(candidate)
            self._dirty = True
            self.show_rules()
            if self.picture.source is not None:
                self.notice.setText("已添加规则，正在自动测试当前画面…")
                self.test()
            else:
                self.notice.setText("规则已添加。请载入截图测试，或点顶部「保存修改」保存。")
                self.tabs.setCurrentIndex(1)
        except ValueError as error:
            self.failed(str(error))

    def remove_rule(self):
        item = self.rules.currentItem()
        if item is None:
            return
        section, index = item.data(0, Qt.ItemDataRole.UserRole)
        document = self.edit_doc()
        if section == "guard_all":
            document["entry_guard"]["all_of"].pop(index)
        elif section == "guard_any":
            document["entry_guard"]["any_of"].pop(index)
        elif section in {"top_markers", "end_markers", "fixed_overlays"}:
            document["container"][section].pop(index)
        elif section == "elements":
            elements = document["elements"]
            removed_id = elements[index]["id"]
            if any(el.get("anchor_id") == removed_id for el in elements):
                self.failed("这条规则仍被后面的规则用作相对锚点，请先删除依赖它的规则。")
                return
            elements.pop(index)
        self._dirty = True
        self.show_rules()
        self.notice.setText("已删除该规则，别忘了点顶部「保存修改」。")

    def import_package(self):
        path, _ = QFileDialog.getOpenFileName(self, "导入模板包", filter="模板包 (*.json)")
        if not path:
            return
        try:
            saved = self.window.layouts.import_package(path)
            key = "directory" if layout_role(saved) == "directory" else "content"
            self.refs[key] = saved["id"]
            self.profile_docs.pop(saved["id"], None)
            self.reload_choices(select=(key, saved["id"]))
            self.show_rules()
            self.notice.setText(f"已导入「{saved['name']}」。")
        except (OSError, ValueError) as error:
            self.failed(str(error))

    def export_package(self):
        from ...core.settings import write_json
        path, _ = QFileDialog.getSaveFileName(self, "导出当前布局", "course-layout.json", "模板包 (*.json)")
        if path:
            try:
                doc = validate_blueprint_v2(upgrade_to_blueprint(self.profile_doc()), check_images=True)
                write_json(path, doc)
                self.notice.setText("已导出当前布局及内嵌图片样本。")
            except (OSError, ValueError) as error:
                self.failed(str(error))

    def save_current_layout(self):
        try:
            key, layout_id = self.profile.currentData()
            if layout_id in BUILTIN_LAYOUTS or layout_id == AUTO:
                self.save_layout()
                return
            saved = self.window.layouts.save_blueprint(self.profile_doc())
            self.profile_docs[saved["id"]] = saved
            self.refs[key] = saved["id"]
            self._dirty = False
            self.reload_choices(select=(key, saved["id"]))
            self.show_rules()
            self.notice.setText(f"已保存「{saved['name']}」。可在课程编辑器中选中并启用运行。")
        except (OSError, ValueError) as error:
            self.failed(str(error))

    def save_layout(self):
        try:
            current = self.profile_doc()
            name, accepted = QInputDialog.getText(self, "另存为新基础布局", "布局名称", text=current["name"] + "（自定义）")
            if accepted and name.strip():
                saved = self.window.layouts.save_blueprint(current, new_name=name, as_copy=True)
                key = "directory" if layout_role(saved) == "directory" else "content"
                self.refs[key] = saved["id"]
                self.profile_docs[saved["id"]] = saved
                self._dirty = False
                self.reload_choices(select=(key, saved["id"]))
                self.show_rules()
                self.notice.setText(f"已另存为「{saved['name']}」，可在课程编辑器中选用。")
        except (OSError, ValueError) as error:
            self.failed(str(error))

    def update_buttons(self, *_args):
        busy = self.window.jobs.busy("layout_preview")
        device_ready = (
            self.window.devices.current is not None
            and not self.window.task_active()
            and not self.window.jobs.busy("device")
        )
        self.capture_button.setEnabled(device_ready)
        self.test_button.setEnabled(self.picture.source is not None and not busy)
        self.seq_button.setEnabled(len(self.frames) >= 2 and not busy)

        method = self.method.currentData()
        needs_image = method in {"template", "region"}
        self.add_button.setEnabled((not needs_image or self.picture.source is not None) and not busy)
        self.add_button.setText("+ 添加这条规则并测试" if self.picture.source is not None else "+ 添加这条规则")
        self.remove_button.setEnabled(self.rules.currentItem() is not None and not busy)

        data = self.profile.currentData()
        is_user_layout = bool(data and LAYOUT_ID.fullmatch(str(data[1])))
        if is_user_layout:
            self.save_button.setText("保存修改 *" if self._dirty else "保存修改")
        else:
            self.save_button.setText("另存为新布局…")
        set_role(self.save_button, "primary" if self._dirty else "secondary")
        self.save_button.setEnabled(not busy)
        self.adopt_button.setEnabled(self.can_adopt and bool(self.result and self.result.chapter_candidates))

    # ── UI Node picker ───────────────────────────────────────────────────
    def _node_picked(self):
        node = self.node_picker.currentData()
        if node is None:
            return
        if node.label:
            self.node_mode.setCurrentIndex(self.node_mode.findData("contains"))
            self.node_value.setText(node.label)
        elif node.resource_id:
            self.node_mode.setCurrentIndex(self.node_mode.findData("id"))
            self.node_value.setText(node.resource_id.rsplit("/", 1)[-1])
        self.node_web_check.setChecked(bool(node.web))
        if self.current_snapshot is not None and self.picture.source is not None:
            box = self.current_snapshot.box(node, self.picture.source.size)
            if box is not None:
                self.picture.hit = box
                self.picture.update()
        self._refresh_suggestions()

    def _populate_nodes(self, snapshot):
        self.node_picker.blockSignals(True)
        self.node_picker.clear()
        if snapshot is None:
            self.node_picker.addItem("尚未读取页面控件（可点顶部「从模拟器获取画面」获取）", None)
        else:
            self.node_picker.addItem("点左侧图直接选控件，或点此从列表选", None)
            show_all = self.show_all_nodes_check.isChecked()
            candidates = []
            for node in snapshot.nodes:
                if not node.visible or (not node.label and not node.resource_id):
                    continue
                if not show_all and _is_noise_node(node):
                    continue
                # Prioritize WebView and text-bearing nodes first!
                priority = (0 if node.web else 1, 0 if node.label else 1, node.index)
                candidates.append((priority, node))
            candidates.sort(key=lambda item: item[0])
            for _, node in candidates[:200]:
                rid = node.resource_id.rsplit("/", 1)[-1] if node.resource_id else ""
                tag = "[网页]" if node.web else ""
                desc = " ".join(filter(None, (tag, node.label[:28], f"#{rid}" if rid else "")))
                self.node_picker.addItem(desc, node)
        self.node_picker.blockSignals(False)

    # ── Capture / Import / Test ──────────────────────────────────────────
    def capture_smart(self):
        """One-click capture: tries UI tree + screenshot first, smoothly falls back to screenshot only."""
        if self.window.task_active():
            self.failed("请先停止正在运行的任务，再获取模拟器画面。")
            return
        self.notice.setText("正在获取模拟器画面与页面控件…")

        def job():
            try:
                return self.window.devices.inspect_ui_tree()
            except Exception:
                return None, self.window.devices.capture_for_preview()

        def done(result):
            if self.cancel.is_set():
                return
            snapshot, image = result
            self.set_image(image, snapshot=snapshot)
            if snapshot is not None:
                self.notice.setText(f"已获取画面（{image.width}×{image.height}）和 {len(snapshot.nodes)} 个页面控件。")
            else:
                self.notice.setText(f"已获取画面（{image.width}×{image.height}），未读取到控件树，可使用文字/图标匹配。")

        if not self.window.jobs.submit("device", job, done, self.failed, owner=self):
            self.failed("设备正忙，请稍后再试。")

    def import_image(self):
        try:
            if image := open_image(self, max_pixels=MAX_FRAME_PIXELS):
                self.set_image(image)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            self.failed(str(error))

    def trim(self):
        if image := self.picture.cropped():
            index = self.frame_picker.currentIndex()
            self.frames[index] = image
            self.frame_snapshots[index] = None
            self.sequence_results = ()
            self.select_frame(index)
            self.notice.setText("已裁掉外框，保留选中的应用画面。")
        else:
            self.failed("先拖蓝框选中要保留的应用画面。")

    def set_image(self, image, *, snapshot=None):
        if self.cancel.is_set():
            return
        self.frames.append(image)
        self.frame_snapshots.append(snapshot)
        self.sequence_results = ()
        tag = f"画面 {len(self.frames)}" + (" · 含控件" if snapshot is not None else "")
        self.frame_picker.addItem(tag)
        self.frame_picker.setCurrentIndex(len(self.frames) - 1)
        self.frame_picker.setVisible(len(self.frames) > 1)
        self.seq_button.setVisible(len(self.frames) >= 2)

    def select_frame(self, index):
        if self.cancel.is_set() or index < 0:
            return
        image = self.frames[index]
        self.current_snapshot = self.frame_snapshots[index] if index < len(self.frame_snapshots) else None
        self._populate_nodes(self.current_snapshot)
        self.picture.set_image(image)
        self.clear_result()
        self._refresh_canvas_hints()
        self.notice.setText(f"已载入 {image.width} × {image.height}，可添加规则或点「测试识别」。")
        if index < len(self.sequence_results):
            self.matched(self.generation, self.sequence_results[index])
        self.update_buttons()

    def clear_result(self):
        self.generation += 1
        self.result = None
        self.results.clear()
        self.tabs.setTabText(2, "识别结果 (0)")
        self.page_pill.setText("未测试")
        set_role(self.page_pill, "pill")
        self.picture.overlays = []
        self.picture.hit = None
        self.picture.update()

    def active_layouts(self):
        layout_ids = [
            layout_id for value in self.refs.values()
            for layout_id in ((TABS, FLOW) if value == AUTO else (value,))
        ]
        result = []
        for value in layout_ids:
            if value in self.profile_docs:
                doc = self.profile_docs[value]
                parent_id = doc.get("extends")
                if parent_id:
                    try:
                        parent = self.window.layouts.load_blueprint(parent_id, check_images=False)
                        doc = merge_blueprints(parent, doc)
                    except ValueError:
                        pass
                result.append(doc)
            else:
                result.append(self.window.layouts.load_blueprint(value, check_images=False))
        return result

    def test(self):
        source = self.picture.source
        snapshot = self.current_snapshot
        try:
            layouts = self.active_layouts()
        except ValueError as error:
            self.failed(str(error))
            return
        self.clear_result()
        generation = self.generation
        self.notice.setText("正在识别当前画面…")
        if not self.window.jobs.submit(
            "layout_preview",
            lambda: recognize_page(source, layouts, self.titles, self.title_sample, cancel=self.cancel, snapshot=snapshot),
            lambda result: self.matched(generation, result),
            lambda error: self.failed(error) if generation == self.generation else None,
            owner=self,
        ):
            self.failed("已有一张截图正在识别。")

    def test_sequence(self):
        if len(self.frames) < 2:
            self.failed("请先载入至少两张连续滚动截图。")
            return
        try:
            layouts = self.active_layouts()
        except ValueError as error:
            self.failed(error)
            return
        self.clear_result()
        self.sequence_results = ()
        generation = self.generation
        frames = tuple(self.frames)
        self.notice.setText("正在测试连续画面…")

        def show(results):
            if generation == self.generation and results:
                self.sequence_results = results
                self.matched(generation, results[self.frame_picker.currentIndex()])

        if not self.window.jobs.submit(
            "layout_preview",
            lambda: recognize_sequence(frames, layouts, self.titles, self.title_sample, cancel=self.cancel),
            show,
            lambda error: self.failed(error) if generation == self.generation else None,
            owner=self,
        ):
            self.failed("已有截图正在识别。")

    def matched(self, generation, result):
        if self.cancel.is_set() or generation != self.generation:
            return
        self.result = result
        for element in result.elements:
            row = QTreeWidgetItem([
                slot_display_name(element.kind),
                "确认" if element.confirmed else "候选",
                f"{element.score:.2f}" if element.score is not None else "—",
                " · ".join(filter(None, (element.chapter, element.label, element.evidence))),
            ])
            row.setData(0, Qt.ItemDataRole.UserRole, element.box)
            self.results.addTopLevelItem(row)
        self.picture.overlays = [
            (element.box, "#51CC8A" if element.confirmed else "#FFB45E")
            for element in result.elements
        ]
        self.picture.update()

        page = BUILTIN_LAYOUTS.get(result.page)
        if page is None:
            known = {doc["id"]: doc["name"] for doc in self.window.layouts.list_layouts()}
            known.update({k: v.get("name", k) for k, v in self.profile_docs.items() if isinstance(v, dict)})
            page = known.get(result.page, "未知页面")

        self.page_pill.setText(f"已识别：{page}" if page != "未知页面" else "未识别页面类型")
        set_role(self.page_pill, "good" if page != "未知页面" else "warning")
        count = len(result.elements)
        self.tabs.setTabText(2, f"识别结果 ({count})")
        self.result_summary.setText(f"页面类型：{page} · 共识别到 {count} 项元素（绿框=已确认，橙框=候选）。" + (
            f"\n{' · '.join(result.notes)}" if result.notes else ""
        ))
        self.notice.setText(" · ".join((page, *result.notes)))
        self.tabs.setCurrentIndex(2)
        self.update_buttons()

    def highlight(self, item):
        self.picture.hit = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        self.picture.update()

    def failed(self, error):
        if not self.cancel.is_set():
            self.notice.setText(str(error))
            self.update_buttons()

    def adopt(self):
        result = self.result
        dialog = QDialog(self)
        dialog.setWindowTitle("核对章节")
        dialog.resize(520, 420)
        layout = QVBoxLayout(dialog)
        message = f"截图页头「{result.course_title or '未识别'}」。请核对课程，修改编号或名称。清空编号可跳过该行。"
        layout.addWidget(text(message, "muted", wrap=True))
        table = QTableWidget(len(result.chapter_candidates), 2)
        table.setHorizontalHeaderLabels(["章节编号", "章节名称"])
        table.horizontalHeader().setStretchLastSection(True)
        for index, row in enumerate(result.chapter_candidates):
            table.setItem(index, 0, QTableWidgetItem(row.chapter))
            table.setItem(index, 1, QTableWidgetItem(row.label))
        layout.addWidget(table)
        notice = text("", "warning", wrap=True)
        layout.addWidget(notice)

        def apply():
            chapters = []
            for index in range(table.rowCount()):
                number = table.item(index, 0).text().strip()
                name = table.item(index, 1).text().strip()
                if not number:
                    continue
                match = CHAPTER_NUMBER.fullmatch(number)
                valid = match and not match[2] and "." in number and " " not in number
                if not valid or number in {key for key, _ in chapters}:
                    notice.setText("章节编号须唯一，格式如 1.1。")
                    return
                chapters.append((number, name))
            self.candidates = chapters
            dialog.accept()

        layout.addWidget(button("采用所列章节", apply, "primary"))
        if dialog.exec():
            self.chapter_image = self.picture.source
            self.accept()
