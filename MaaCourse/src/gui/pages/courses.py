from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QVBoxLayout, QWidget

from maacourse.layouts import FLOW, course_layouts

from ..widgets import button, card, heading, icon, icon_tile, page_layout, text


class CoursesPage(QWidget):
    def __init__(self, window):
        super().__init__()
        self.setObjectName("pageBody")
        self.window = window
        self.records = []
        layout = page_layout(self)
        add = button("添加课程", lambda: window.edit_course(), "primary")
        add.setIcon(icon("plus", "white", 16))
        layout.addLayout(heading("课程管理", "添加课程并维护识别样本。可从模拟器截图取样，也可导入本地图片。", add))
        bar = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("按课程名称搜索")
        self.search.setAccessibleName("搜索课程")
        self.search.textChanged.connect(self.render)
        bar.addWidget(self.search, 1)
        bar.addWidget(button("流程工作室", lambda: window.show_page(3)))
        bar.addWidget(button("识别样本库", window.show_samples))
        bar.addWidget(button("导入课程 JSON", window.import_course))
        layout.addLayout(bar)
        self.info = text("", "muted")
        layout.addWidget(self.info)
        self.list = QVBoxLayout()
        self.list.setSpacing(10)
        layout.addLayout(self.list)
        layout.addStretch()

    def load(self, records):
        self.records = records
        self.render()

    def render(self):
        while item := self.list.takeAt(0):
            widget = item.widget()
            widget.hide()
            widget.deleteLater()
        query = self.search.text().strip().casefold()
        visible = [course for course in self.records if query in course.name.casefold()]
        self.info.setText(f"显示 {len(visible)} 门课程" if query else f"共 {len(visible)} 门课程")
        if not visible:
            frame, body = card()
            body.addWidget(text("没有找到匹配的课程" if query else "添加第一门课程", "cardTitle"))
            body.addWidget(text("可换个关键词再搜索。" if query else "准备好课程入口、详情页标题和至少一个章节样本即可保存。", "muted", wrap=True))
            self.list.addWidget(frame)
        for course in visible:
            frame, box = card(compact=True)
            row = QHBoxLayout()
            row.setSpacing(12)
            row.addWidget(icon_tile("book"))
            details = QVBoxLayout()
            details.addWidget(text(course.name, "cardTitle", wrap=True))
            basic = sum(bool(course.document.get(key, {}).get("template")) for key in ("entry", "title"))
            count = len({chapter.get("template") for chapter in course.chapters if chapter.get("template")})
            hint = course.error or f"{len(course.chapters)} 个启用章节  ·  {basic + count} 份识别样本"
            if not course.block_reason and course_layouts(course.document)["content"] == FLOW:
                hint += "  ·  无标签正文"
            details.addWidget(text(hint, "muted", wrap=True))
            row.addLayout(details, 1)
            status = "配置异常" if course.error else "仅预览" if course.preview_only else "可运行"
            row.addWidget(text(status, "warning" if course.block_reason else "good"))
            edit = button("编辑", lambda _checked=False, entry=course: self.window.edit_course(entry))
            edit.setEnabled(not course.error)
            row.addWidget(edit)
            row.addWidget(button("移出", lambda _checked=False, entry=course: self.window.remove_course(entry), "link"))
            box.addLayout(row)
            self.list.addWidget(frame)
