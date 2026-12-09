"""Local Question Bank & OCS answererWrappers management page and dialogs."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from maacourse.device import CourseError
from maacourse.question_bank import (
    KINDS,
    KIND_LABELS,
    OCSConfigStore,
    QuestionBankStore,
    STATUSES,
    STATUS_LABELS,
    query_ocs_wrapper,
    validate_ocs_wrappers,
)

from ..widgets import ComboBox, button, card, field, heading, page_layout, text

OCS_EXAMPLE_JSON = json.dumps(
    [
        {
            "name": "示例 OCS 题库",
            "url": "https://example.com/api/query",
            "method": "post",
            "contentType": "json",
            "headers": {},
            "data": {
                "title": "${title}",
                "type": "${type}",
                "options": "${options}",
            },
            "handler": "return (res) => res.code === 1 ? [res.data.question, res.data.answer] : undefined",
        }
    ],
    ensure_ascii=False,
    indent=2,
)


class ImportBankDialog(QDialog):
    """Preview and validate CSV / JSON / OCS JSON before bulk-importing into QuestionBankStore."""

    def __init__(self, store: QuestionBankStore, path: Path, parent=None):
        super().__init__(parent)
        self.store = store
        self.path = Path(path)
        self.records, self.errors = QuestionBankStore.parse_import_file(self.path)
        self.summary: dict[str, int] | None = None
        self.setWindowTitle(f"导入题库预览 · {self.path.name}")
        self.resize(860, 560)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        layout.addLayout(
            heading(
                "导入题库预览",
                f"文件：{self.path.name} · 解析成功 {len(self.records)} 条 · 格式错误 {len(self.errors)} 条（兼容 CSV / MaaCourse JSON / OCS JSON）",
            )
        )

        if self.errors:
            err_box = QPlainTextEdit()
            err_box.setReadOnly(True)
            err_box.setMaximumHeight(96)
            preview_errs = self.errors[:20]
            if len(self.errors) > 20:
                preview_errs.append(f"… 另有 {len(self.errors) - 20} 条错误")
            err_box.setPlainText("\n".join(preview_errs))
            layout.addWidget(text("格式校验警告（将自动跳过错误行）：", "warning"))
            layout.addWidget(err_box)

        preview_rows = self.records[:20]
        table = QTableWidget(len(preview_rows), 5)
        table.setHorizontalHeaderLabels(["题型", "题干", "选项数", "答案", "来源"])
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for i, rec in enumerate(preview_rows):
            table.setItem(i, 0, QTableWidgetItem(KIND_LABELS.get(rec["kind"], rec["kind"])))
            table.setItem(i, 1, QTableWidgetItem(rec["stem"][:120]))
            table.setItem(i, 2, QTableWidgetItem(str(len(rec.get("options") or ()))))
            table.setItem(i, 3, QTableWidgetItem(" # ".join(rec.get("answer") or ())))
            table.setItem(i, 4, QTableWidgetItem(rec.get("source", "import")))
        layout.addWidget(text(f"预览前 {len(preview_rows)} 条记录：", "muted"))
        layout.addWidget(table, 1)

        opts = QHBoxLayout()
        self.policy = ComboBox()
        self.policy.addItem("跳过重复题干（推荐）", "skip")
        self.policy.addItem("用新内容覆盖重复题干", "update")
        self.policy.addItem("保留全部（允许同题干多答案）", "keep")
        opts.addLayout(field("重复题目处理方式", self.policy), 1)
        opts.addStretch()
        layout.addLayout(opts)

        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(button("取消", self.reject))
        self.import_btn = button(f"确认导入（{len(self.records)} 条）", self._confirm, "primary")
        self.import_btn.setEnabled(bool(self.records))
        footer.addWidget(self.import_btn)
        layout.addLayout(footer)

    def _confirm(self):
        self.summary = self.store.import_records(
            self.records, duplicate_policy=self.policy.currentData()
        )
        self.accept()


class OCSConfigDialog(QDialog):
    """Configure and test OCS `answererWrappers` HTTP JSON endpoints."""

    def __init__(self, window, ocs_store: OCSConfigStore, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.ocs_store = ocs_store
        cfg = ocs_store.load()
        self.saved_config: dict | None = None
        self.setWindowTitle("OCS 题库接口配置（answererWrappers）")
        self.resize(820, 620)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        layout.addLayout(
            heading(
                "OCS 外部题库兼容配置",
                "直接粘贴 OCS 网课助手的 answererWrappers JSON 配置（支持 ${title} / ${type} / ${options} 占位符；不执行任意 JS，安全解析 JSON 响应）。",
            )
        )

        toggles = QHBoxLayout()
        self.enabled_cb = QCheckBox("启用 OCS 外部题库（本地题库未命中时查询）")
        self.enabled_cb.setChecked(bool(cfg.get("enabled", False)))
        toggles.addWidget(self.enabled_cb)
        self.cache_cb = QCheckBox("OCS 命中后自动缓存到本地题库")
        self.cache_cb.setChecked(bool(cfg.get("auto_cache", True)))
        toggles.addWidget(self.cache_cb)
        toggles.addStretch()
        toggles.addWidget(button("填入示例模板", self._fill_example))
        layout.addLayout(toggles)

        self.editor = QPlainTextEdit()
        self.editor.setPlaceholderText("在此粘贴 OCS answererWrappers JSON 数组…")
        if cfg.get("wrappers"):
            self.editor.setPlainText(json.dumps(cfg["wrappers"], ensure_ascii=False, indent=2))
        layout.addWidget(self.editor, 1)

        # Quick live query test bar
        test_card, test_box = card(compact=True)
        test_box.addWidget(text("接口测试（可选）", "fieldLabel"))
        test_row = QHBoxLayout()
        self.test_title = QLineEdit()
        self.test_title.setPlaceholderText("输入一道测试题干，如：马克思主义的创立者是？")
        self.test_kind = ComboBox()
        for k in KINDS:
            self.test_kind.addItem(KIND_LABELS[k], k)
        self.test_btn = button("测试查询", self._test_query)
        test_row.addWidget(self.test_title, 3)
        test_row.addWidget(self.test_kind, 1)
        test_row.addWidget(self.test_btn)
        test_box.addLayout(test_row)
        layout.addWidget(test_card)

        self.notice = text("", "muted", wrap=True)
        layout.addWidget(self.notice)

        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(button("取消", self.reject))
        footer.addWidget(button("保存配置", self._save, "primary"))
        layout.addLayout(footer)

    def _fill_example(self):
        self.editor.setPlainText(OCS_EXAMPLE_JSON)

    def _test_query(self):
        title = self.test_title.text().strip()
        if not title:
            self.notice.setText("请先输入测试题干。")
            return
        try:
            wrappers = validate_ocs_wrappers(self.editor.toPlainText())
        except CourseError as err:
            self.notice.setText(str(err))
            return
        enabled_wrappers = [w for w in wrappers if w.get("enabled", True)]
        if not enabled_wrappers:
            self.notice.setText("请先填写至少一个启用的 OCS 题库配置。")
            return
        kind = self.test_kind.currentData()

        def work():
            for w in enabled_wrappers:
                ans, err = query_ocs_wrapper(w, title=title, kind=kind)
                if ans:
                    return w["name"], ans, ""
            return enabled_wrappers[0]["name"], [], err

        def done(res):
            self.test_btn.setEnabled(True)
            name, ans, err = res
            if ans:
                self.notice.setText(f"[{name}] 查询成功，提取到答案：{' # '.join(ans)}")
            else:
                self.notice.setText(f"[{name}] 未命中答案" + (f"（{err}）" if err else "。"))

        def fail(err):
            self.test_btn.setEnabled(True)
            self.notice.setText(f"测试查询失败：{err}")

        jobs = getattr(self.window, "jobs", None)
        if jobs is not None:
            if jobs.submit("ocs-test", work, done, fail, owner=self):
                self.test_btn.setEnabled(False)
                self.notice.setText("正在请求 OCS 题库接口…")
            else:
                self.notice.setText("已有 OCS 测试请求正在进行，请稍候。")
        else:
            done(work())

    def _save(self):
        try:
            self.saved_config = self.ocs_store.save(
                enabled=self.enabled_cb.isChecked(),
                auto_cache=self.cache_cb.isChecked(),
                wrappers=self.editor.toPlainText(),
            )
            self.accept()
        except (CourseError, OSError) as err:
            self.notice.setText(str(err))


class MissedQuestionsDialog(QDialog):
    """Quick-add dialog for recent missed quiz questions."""

    def __init__(self, store: QuestionBankStore, parent=None):
        super().__init__(parent)
        self.store = store
        self.added_count = 0
        self.items = store.recent_missed(limit=100)
        self.setWindowTitle("未命中题目补录 · 本地题库")
        self.resize(840, 560)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)
        layout.addLayout(
            heading(
                "未命中题目补录",
                f"共找到 {len(self.items)} 道近期未命中题目。选中后填写正确答案即可一键加入本地题库。",
            )
        )

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["题型", "题干", "章节"])
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tree.setColumnWidth(0, 80)
        self.tree.setColumnWidth(2, 80)
        self.tree.currentItemChanged.connect(self._on_selected)
        for idx, item in enumerate(self.items):
            row = QTreeWidgetItem([
                KIND_LABELS.get(item["kind"], item["kind"]),
                item["stem"][:80],
                item["chapter"] or "—",
            ])
            row.setData(0, Qt.ItemDataRole.UserRole, idx)
            self.tree.addTopLevelItem(row)
        splitter.addWidget(self.tree)

        form_card, form = card(compact=True)
        self.stem_edit = QPlainTextEdit()
        self.stem_edit.setMaximumHeight(90)
        form.addLayout(field("题干", self.stem_edit))
        self.opts_edit = QPlainTextEdit()
        self.opts_edit.setMaximumHeight(96)
        form.addLayout(field("选项（每行一项）", self.opts_edit))
        self.ans_edit = QLineEdit()
        self.ans_edit.setPlaceholderText("单选/多选填字母或选项文字；判断填 对/错；多空用 # 分隔")
        form.addLayout(field("正确答案", self.ans_edit))
        self.expl_edit = QLineEdit()
        self.expl_edit.setPlaceholderText("解析（选填）")
        form.addLayout(field("解析", self.expl_edit))
        self.add_btn = button("加入本地题库（标记为已验证）", self._add_current, "primary")
        self.add_btn.setEnabled(False)
        form.addWidget(self.add_btn)
        form.addStretch()
        splitter.addWidget(form_card)
        splitter.setSizes([430, 370])
        layout.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self.notice = text("", "muted", wrap=True)
        footer.addWidget(self.notice, 1)
        footer.addWidget(button("关闭", self.accept))
        layout.addLayout(footer)

    def _on_selected(self, item, _prev=None):
        if item is None:
            self.add_btn.setEnabled(False)
            return
        idx = item.data(0, Qt.ItemDataRole.UserRole)
        rec = self.items[idx]
        self.stem_edit.setPlainText(rec["stem"])
        self.opts_edit.setPlainText("\n".join(rec.get("options") or ()))
        self.ans_edit.clear()
        self.expl_edit.clear()
        self.add_btn.setEnabled(True)

    def _add_current(self):
        item = self.tree.currentItem()
        if item is None:
            return
        idx = item.data(0, Qt.ItemDataRole.UserRole)
        rec = self.items[idx]
        try:
            self.store.add(
                stem=self.stem_edit.toPlainText(),
                kind=rec["kind"] or "single",
                options=self.opts_edit.toPlainText(),
                answer=self.ans_edit.text(),
                explanation=self.expl_edit.text(),
                source="capture",
                status="verified",
            )
            self.added_count += 1
            self.notice.setText(f"已加入本地题库（本次共补录 {self.added_count} 题）。")
            item.setDisabled(True)
            self.add_btn.setEnabled(False)
        except ValueError as err:
            self.notice.setText(str(err))


class QuestionBankPage(QWidget):
    """Main Question Bank management workspace (local SQLite + OCS compatible)."""

    def __init__(self, window):
        super().__init__()
        self.setObjectName("pageBody")
        self.window = window
        runtime = window.settings.path.parent
        self.store = QuestionBankStore(runtime / "question_bank.sqlite3")
        self.ocs_store = OCSConfigStore(runtime)
        self.current_id: str | None = None
        self._rows_by_id: dict[str, dict] = {}

        layout = page_layout(self)
        top_actions = QHBoxLayout()
        top_actions.setSpacing(8)
        top_actions.addWidget(button("+ 新增题目", self.new_question, "primary"))
        top_actions.addWidget(button("导入 CSV / JSON / OCS…", self.import_bank))
        top_actions.addWidget(button("导出…", self.export_bank))
        top_actions.addWidget(button("OCS 题库配置…", self.open_ocs_config))
        top_actions.addWidget(button("未命中补录…", self.open_missed))
        actions_w = QWidget()
        actions_w.setLayout(top_actions)
        layout.addLayout(
            heading("题库管理", "管理本地自定义题库与 OCS 兼容接口；测验时优先匹配题库，未命中再回退 AI 或人工。", actions_w)
        )

        # Stats & strategy toggles bar
        stats_card, stats_box = card(compact=True)
        self.stats_label = text("", "muted", wrap=True)
        stats_box.addWidget(self.stats_label)
        toggles = QHBoxLayout()
        self.enable_local_cb = QCheckBox("测验时优先匹配本地题库")
        self.enable_local_cb.setChecked(bool(window.settings["question_bank_enabled"]))
        self.enable_local_cb.toggled.connect(self._toggle_strategy)
        toggles.addWidget(self.enable_local_cb)
        self.enable_ocs_cb = QCheckBox("本地未命中时查询 OCS 外部题库")
        self.enable_ocs_cb.setChecked(bool(window.settings["ocs_bank_enabled"]))
        self.enable_ocs_cb.toggled.connect(self._toggle_strategy)
        toggles.addWidget(self.enable_ocs_cb)
        toggles.addStretch()
        toggles.addWidget(button("刷新", self.reload, "link"))
        stats_box.addLayout(toggles)
        layout.addWidget(stats_card)

        # Filter bar
        filters = QHBoxLayout()
        filters.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("按题干、解析或标签搜索…")
        self.search.textChanged.connect(self.reload)
        filters.addWidget(self.search, 3)

        self.filter_kind = ComboBox()
        self.filter_kind.addItem("全部题型", "")
        for k in KINDS:
            self.filter_kind.addItem(KIND_LABELS[k], k)
        self.filter_kind.currentIndexChanged.connect(self.reload)
        filters.addWidget(self.filter_kind, 1)

        self.filter_status = ComboBox()
        self.filter_status.addItem("全部状态", "")
        for st in STATUSES:
            self.filter_status.addItem(STATUS_LABELS[st], st)
        self.filter_status.currentIndexChanged.connect(self.reload)
        filters.addWidget(self.filter_status, 1)

        self.filter_source = ComboBox()
        for label, val in (
            ("全部来源", ""),
            ("手动录入", "manual"),
            ("批量导入", "import"),
            ("OCS 缓存", "ocs"),
            ("测验采集", "capture"),
        ):
            self.filter_source.addItem(label, val)
        self.filter_source.currentIndexChanged.connect(self.reload)
        filters.addWidget(self.filter_source, 1)
        layout.addLayout(filters)

        # Main 2-pane splitter: Question List | Detail Editor
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.tree = QTreeWidget()
        self.tree.setAlternatingRowColors(True)
        self.tree.setHeaderLabels(["题型", "题干", "答案", "状态", "来源", "命中"])
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tree.setColumnWidth(0, 72)
        self.tree.setColumnWidth(2, 110)
        self.tree.setColumnWidth(3, 68)
        self.tree.setColumnWidth(4, 68)
        self.tree.setColumnWidth(5, 48)
        self.tree.currentItemChanged.connect(self._on_selected)
        splitter.addWidget(self.tree)

        editor_card, ed = card(compact=True)
        self.editor_title = text("新增题目", "cardTitle")
        ed.addWidget(self.editor_title)

        meta_row = QHBoxLayout()
        self.kind_cb = ComboBox()
        for k in KINDS:
            self.kind_cb.addItem(KIND_LABELS[k], k)
        meta_row.addLayout(field("题型", self.kind_cb), 1)
        self.status_cb = ComboBox()
        for st in STATUSES:
            self.status_cb.addItem(STATUS_LABELS[st], st)
        self.status_cb.setCurrentIndex(self.status_cb.findData("verified"))
        meta_row.addLayout(field("状态", self.status_cb), 1)
        self.enabled_cb = QCheckBox("参与匹配")
        self.enabled_cb.setChecked(True)
        meta_row.addWidget(self.enabled_cb, 0, Qt.AlignmentFlag.AlignBottom)
        ed.addLayout(meta_row)

        self.stem_edit = QPlainTextEdit()
        self.stem_edit.setMaximumHeight(92)
        self.stem_edit.setPlaceholderText("输入题干原文（匹配时会自动忽略题号前缀和多余标点）")
        ed.addLayout(field("题干", self.stem_edit))

        self.options_edit = QPlainTextEdit()
        self.options_edit.setMaximumHeight(96)
        self.options_edit.setPlaceholderText("单选/多选每行一项，如：\nA. 选项一\nB. 选项二（留空也可按答案文本匹配乱序选项）")
        ed.addLayout(field("选项（每行一项，单选/多选建议填写）", self.options_edit))

        self.answer_edit = QLineEdit()
        self.answer_edit.setPlaceholderText("单选/多选填字母（如 A / AC）或选项文本（多选用 # 分隔）；判断填 对/错；多空用 # 分隔")
        ed.addLayout(field("正确答案", self.answer_edit))

        self.explanation_edit = QPlainTextEdit()
        self.explanation_edit.setMaximumHeight(64)
        self.explanation_edit.setPlaceholderText("可选解析或答案依据")
        ed.addLayout(field("解析 / 依据", self.explanation_edit))

        extra_row = QHBoxLayout()
        self.course_edit = QLineEdit()
        self.course_edit.setPlaceholderText("留空表示通用跨课程匹配")
        extra_row.addLayout(field("限定课程（选填）", self.course_edit), 1)
        self.source_edit = QLineEdit("manual")
        extra_row.addLayout(field("来源", self.source_edit), 1)
        self.tags_edit = QLineEdit()
        self.tags_edit.setPlaceholderText("逗号分隔，如：第一章,重点")
        extra_row.addLayout(field("标签", self.tags_edit), 1)
        ed.addLayout(extra_row)

        btn_row = QHBoxLayout()
        self.save_btn = button("保存题目", self.save_question, "primary")
        btn_row.addWidget(self.save_btn)
        self.delete_btn = button("删除题目", self.delete_question, "error")
        self.delete_btn.setEnabled(False)
        btn_row.addWidget(self.delete_btn)
        btn_row.addStretch()
        ed.addLayout(btn_row)

        self.notice = text("", "muted", wrap=True)
        ed.addWidget(self.notice)
        ed.addStretch()

        splitter.addWidget(editor_card)
        splitter.setSizes([520, 440])
        layout.addWidget(splitter, 1)

        self.reload()

    def _toggle_strategy(self):
        if hasattr(self.window, "save_settings"):
            self.window.save_settings(
                question_bank_enabled=self.enable_local_cb.isChecked(),
                ocs_bank_enabled=self.enable_ocs_cb.isChecked(),
            )

    def reload(self, select_id: str | None = None):
        target_id = select_id if isinstance(select_id, str) else self.current_id
        self.enable_local_cb.blockSignals(True)
        self.enable_ocs_cb.blockSignals(True)
        self.enable_local_cb.setChecked(bool(self.window.settings["question_bank_enabled"]))
        self.enable_ocs_cb.setChecked(bool(self.window.settings["ocs_bank_enabled"]))
        self.enable_local_cb.blockSignals(False)
        self.enable_ocs_cb.blockSignals(False)

        st = self.store.stats()
        ocs_cfg = self.ocs_store.load()
        ocs_count = len([w for w in ocs_cfg.get("wrappers", ()) if w.get("enabled", True)])
        self.stats_label.setText(
            f"本地题库 {st['total']} 题（已启用 {st['enabled']} · 已验证 {st['verified']} · 有争议 {st['disputed']}）"
            f" · 命中率 {st['hit_rate']:.0%}（本地 {st['local_hits']} / OCS {st['ocs_hits']} / 未命中 {st['misses']} / 冲突 {st['conflicts']}）"
            f" · 已配置 OCS 接口 {ocs_count} 个"
        )

        rows = self.store.list_questions(
            kind=self.filter_kind.currentData() or None,
            status=self.filter_status.currentData() or None,
            source=self.filter_source.currentData() or None,
            keyword=self.search.text(),
            include_disabled=True,
            limit=1000,
        )
        self._rows_by_id = {r["id"]: r for r in rows}
        self.tree.blockSignals(True)
        self.tree.clear()
        matched_item = None
        for r in rows:
            st_label = STATUS_LABELS.get(r["status"], r["status"]) + ("" if r["enabled"] else "·停")
            item = QTreeWidgetItem([
                KIND_LABELS.get(r["kind"], r["kind"]),
                r["stem"].replace("\n", " ")[:90],
                " / ".join(r["answer"])[:40],
                st_label,
                r["source"],
                str(r["hit_count"]),
            ])
            item.setData(0, Qt.ItemDataRole.UserRole, r["id"])
            self.tree.addTopLevelItem(item)
            if target_id and r["id"] == target_id:
                matched_item = item
        self.tree.blockSignals(False)
        if matched_item is not None:
            self.tree.setCurrentItem(matched_item)
            self._load_into_editor(self._rows_by_id[target_id])

    def _on_selected(self, item, _prev=None):
        if item is None:
            return
        qid = item.data(0, Qt.ItemDataRole.UserRole)
        doc = self._rows_by_id.get(qid)
        if doc is not None:
            self._load_into_editor(doc)

    def _load_into_editor(self, doc: dict):
        self.current_id = doc["id"]
        self.editor_title.setText(f"编辑题目 · {doc['id']}")
        self.kind_cb.setCurrentIndex(max(0, self.kind_cb.findData(doc["kind"])))
        self.status_cb.setCurrentIndex(max(0, self.status_cb.findData(doc["status"])))
        self.enabled_cb.setChecked(bool(doc["enabled"]))
        self.stem_edit.setPlainText(doc["stem"])
        self.options_edit.setPlainText("\n".join(doc.get("options") or ()))
        self.answer_edit.setText("#".join(doc.get("answer") or ()))
        self.explanation_edit.setPlainText(doc.get("explanation") or "")
        self.course_edit.setText(doc.get("course_key") or "")
        self.source_edit.setText(doc.get("source") or "manual")
        self.tags_edit.setText(",".join(doc.get("tags") or ()))
        self.delete_btn.setEnabled(True)

    def new_question(self):
        self.current_id = None
        self.tree.clearSelection()
        self.editor_title.setText("新增题目")
        self.kind_cb.setCurrentIndex(0)
        self.status_cb.setCurrentIndex(max(0, self.status_cb.findData("verified")))
        self.enabled_cb.setChecked(True)
        self.stem_edit.clear()
        self.options_edit.clear()
        self.answer_edit.clear()
        self.explanation_edit.clear()
        self.course_edit.clear()
        self.source_edit.setText("manual")
        self.tags_edit.clear()
        self.delete_btn.setEnabled(False)
        self.stem_edit.setFocus()

    def save_question(self):
        kind = self.kind_cb.currentData()
        stem = self.stem_edit.toPlainText().strip()
        options = self.options_edit.toPlainText()
        answer = self.answer_edit.text().strip()
        explanation = self.explanation_edit.toPlainText().strip()
        status = self.status_cb.currentData()
        enabled = self.enabled_cb.isChecked()
        course_key = self.course_edit.text().strip()
        source = self.source_edit.text().strip() or "manual"
        tags = [t.strip() for t in self.tags_edit.text().replace("，", ",").split(",") if t.strip()]

        try:
            if self.current_id is None:
                dups = self.store.find_duplicates(stem, kind)
                if dups:
                    dup_doc, sim = dups[0]
                    ans = QMessageBox.question(
                        self,
                        "发现相似题目",
                        f"题库中已存在高度相似题目（相似度 {sim:.0%}）：\n「{dup_doc['stem'][:60]}」\n\n是否直接更新原有记录？（点「否」将另存为新条目）",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No | QMessageBox.StandardButton.Cancel,
                    )
                    if ans == QMessageBox.StandardButton.Cancel:
                        return
                    if ans == QMessageBox.StandardButton.Yes:
                        saved = self.store.update(
                            dup_doc["id"],
                            stem=stem, kind=kind, options=options, answer=answer,
                            explanation=explanation, status=status, enabled=enabled,
                            course_key=course_key, source=source, tags=tags,
                        )
                        self.notice.setText("已合并更新原有题库记录。")
                        self.reload(select_id=saved["id"])
                        return
                saved = self.store.add(
                    stem=stem, kind=kind, options=options, answer=answer,
                    explanation=explanation, status=status, enabled=enabled,
                    course_key=course_key, source=source, tags=tags,
                )
                self.notice.setText("已新增题目到本地题库。")
                self.reload(select_id=saved["id"])
            else:
                saved = self.store.update(
                    self.current_id,
                    stem=stem, kind=kind, options=options, answer=answer,
                    explanation=explanation, status=status, enabled=enabled,
                    course_key=course_key, source=source, tags=tags,
                )
                if saved is not None:
                    self.notice.setText("题目修改已保存。")
                    self.reload(select_id=saved["id"])
        except ValueError as err:
            self.notice.setText(str(err))

    def delete_question(self):
        if not self.current_id:
            return
        if QMessageBox.question(self, "删除题目", "确定删除该题目吗？（软删除，停用并不再参与匹配）") != QMessageBox.StandardButton.Yes:
            return
        self.store.soft_delete(self.current_id)
        self.new_question()
        self.reload()
        self.notice.setText("题目已软删除。")

    def import_bank(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择要导入的题库文件", "", "题库文件 (*.json *.jsonl *.csv);;所有文件 (*.*)"
        )
        if not path:
            return
        dlg = ImportBankDialog(self.store, Path(path), self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.summary is not None:
            s = dlg.summary
            self.notice.setText(f"导入完成：新增 {s['added']} 条，更新 {s['updated']} 条，跳过 {s['skipped']} 条。")
            self.reload()

    def export_bank(self):
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "导出本地题库",
            "maacourse-question-bank.json",
            "MaaCourse JSON (*.json);;OCS 兼容 JSON (*.ocs.json);;CSV 表格 (*.csv)",
        )
        if not path:
            return
        try:
            target = Path(path)
            if target.suffix.casefold() == ".csv" or "CSV" in selected_filter:
                saved = self.store.export_csv(target)
            elif "OCS" in selected_filter or target.name.casefold().endswith(".ocs.json"):
                saved = self.store.export_json(target, ocs_format=True)
            else:
                saved = self.store.export_json(target, ocs_format=False)
            self.notice.setText(f"已导出题库：{saved}")
        except OSError as err:
            self.notice.setText(f"导出失败：{err}")

    def open_ocs_config(self):
        dlg = OCSConfigDialog(self.window, self.ocs_store, self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.saved_config is not None:
            if hasattr(self.window, "save_settings"):
                self.window.save_settings(ocs_bank_enabled=bool(dlg.saved_config["enabled"]))
            self.notice.setText(f"OCS 题库配置已保存（共 {len(dlg.saved_config['wrappers'])} 个接口）。")
            self.reload()

    def open_missed(self):
        dlg = MissedQuestionsDialog(self.store, self)
        dlg.exec()
        if dlg.added_count > 0:
            self.notice.setText(f"已从测验未命中清单补录 {dlg.added_count} 题。")
            self.reload()
