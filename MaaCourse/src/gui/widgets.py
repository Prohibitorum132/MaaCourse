from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPalette, QPen, QPixmap, QTextCharFormat
from PySide6.QtWidgets import (QAbstractSpinBox, QComboBox, QDateTimeEdit, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel,
                               QListView, QPushButton, QScrollArea, QSpinBox, QStyle, QStyleOptionComboBox,
                               QStyleOptionSpinBox, QVBoxLayout)

from .theme import draw_chevron


def paint_dropdown_arrow(widget, option, expanded):
    rect = widget.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, option,
                                         QStyle.SubControl.SC_ComboBoxArrow, widget)
    painter = QPainter(widget)
    draw_chevron(painter, rect, option.palette.buttonText().color(), 0, -1 if expanded else 1)


class ComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("customChevron", True)
        options = QListView()
        options.setObjectName("comboOptions")
        options.setMouseTracking(True)
        options.setUniformItemSizes(True)
        self.setView(options)
        self.setMaxVisibleItems(8)

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        paint_dropdown_arrow(self, option, self.view().isVisible())


class CalendarDateTimeEdit(QDateTimeEdit):
    def __init__(self, value, parent=None):
        super().__init__(value, parent)
        self.setProperty("customChevron", True)
        self.setCalendarPopup(True)
        calendar = self.calendarWidget()
        calendar.setObjectName("scheduleCalendar")
        calendar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        calendar.setContentsMargins(5, 5, 5, 5)
        for day in (Qt.DayOfWeek.Saturday, Qt.DayOfWeek.Sunday):
            calendar.setWeekdayTextFormat(day, QTextCharFormat())

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionComboBox()
        option.initFrom(self)
        paint_dropdown_arrow(self, option, self.calendarWidget().isVisible())


class _SpinControls:
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("customStepper", True)
        self.setFixedHeight(max(34, self.fontMetrics().height() + 12))
        self.lineEdit().setTextMargins(10, 0, 4, 0)

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QStyleOptionSpinBox()
        self.initStyleOption(option)
        painter = QPainter(self)
        for control, step, direction in (
            (QStyle.SubControl.SC_SpinBoxUp, QAbstractSpinBox.StepEnabledFlag.StepUpEnabled, -1),
            (QStyle.SubControl.SC_SpinBoxDown, QAbstractSpinBox.StepEnabledFlag.StepDownEnabled, 1),
        ):
            if not option.subControls & control:
                continue
            rect = self.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, control, self)
            enabled = self.isEnabled() and bool(option.stepEnabled & step)
            color = option.palette.buttonText().color() if enabled else option.palette.color(QPalette.ColorRole.Mid)
            draw_chevron(painter, rect, color, 0, direction)


class SpinBox(_SpinControls, QSpinBox):
    pass


class DecimalSpinBox(_SpinControls, QDoubleSpinBox):
    pass


def text(value="", role="", parent=None, *, wrap=False):
    label = QLabel(value, parent)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(wrap)
    if role:
        label.setProperty("role", role)
    return label


def button(value, action=None, role="secondary", parent=None):
    widget = QPushButton(value, parent)
    widget.setProperty("role", role)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    widget.setAutoDefault(False)
    if action:
        widget.clicked.connect(action)
    return widget


def card(parent=None, *, compact=False):
    frame = QFrame(parent)
    frame.setProperty("card", True)
    layout = QVBoxLayout(frame)
    size = 14 if compact else 18
    layout.setContentsMargins(size, size, size, size)
    layout.setSpacing(10)
    return frame, layout


def line():
    frame = QFrame()
    frame.setFixedHeight(1)
    frame.setProperty("separator", True)
    return frame


def heading(title, description="", action=None):
    row = QHBoxLayout()
    row.setSpacing(18)
    column = QVBoxLayout()
    column.setSpacing(4)
    column.addWidget(text(title, "pageTitle"))
    if description:
        column.addWidget(text(description, "muted", wrap=True))
    row.addLayout(column, 1)
    if action:
        row.addWidget(action, 0, Qt.AlignmentFlag.AlignVCenter)
    return row


def scroll_page(widget):
    scroll = QScrollArea()
    scroll.setObjectName("pageScroll")
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(widget)
    return scroll


def set_role(widget, role):
    if widget.property("role") == role:
        return
    widget.setProperty("role", role)
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()


def icon(name, color="#527FCE", size=20):
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(size / 24, size / 24)
    painter.setPen(QPen(QColor(color), 1.75, Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))

    def draw_line(*points):
        for first, second in zip(points, points[1:]):
            painter.drawLine(QPointF(*first), QPointF(*second))

    if name == "grid":
        for x, y in [(3, 3), (13, 3), (3, 13), (13, 13)]:
            painter.drawRoundedRect(QRectF(x, y, 8, 8), 1.4, 1.4)
    elif name in {"book", "logo"}:
        draw_line((3, 17), (3, 8), (10, 10), (10, 20), (3, 17))
        draw_line((10, 10), (20, 5), (20, 15), (10, 20))
        draw_line((6, 5), (10, 6), (17, 2))
    elif name == "settings":
        for y, x in [(6, 9), (12, 16), (18, 7)]:
            draw_line((3, y), (x - 2.5, y))
            draw_line((x + 2.5, y), (21, y))
            painter.drawEllipse(QPointF(x, y), 2.4, 2.4)
    elif name == "device":
        painter.drawRoundedRect(QRectF(6, 2, 12, 20), 2.7, 2.7)
        draw_line((10, 5), (14, 5))
        painter.drawPoint(QPointF(12, 18.5))
    elif name == "play":
        painter.drawEllipse(QRectF(3, 3, 18, 18))
        draw_line((10, 8), (16, 12), (10, 16), (10, 8))
    elif name == "plus":
        draw_line((5, 12), (19, 12))
        draw_line((12, 5), (12, 19))
    elif name == "capture":
        draw_line((3, 8), (3, 3), (8, 3))
        draw_line((16, 3), (21, 3), (21, 8))
        draw_line((21, 16), (21, 21), (16, 21))
        draw_line((8, 21), (3, 21), (3, 16))
        draw_line((8, 12), (16, 12))
    elif name == "clock":
        painter.drawEllipse(QRectF(3, 3, 18, 18))
        draw_line((12, 7), (12, 12), (16, 14))
    elif name == "document":
        painter.drawRoundedRect(QRectF(5, 3, 14, 18), 3, 3)
        draw_line((8, 9), (16, 9))
        draw_line((8, 14), (14, 14))
    painter.end()
    return QIcon(pixmap)


def icon_tile(name, *, brand=False):
    tile = QLabel()
    tile.setProperty("role", "brandTile" if brand else "iconTile")
    tile.setFixedSize(40, 40)
    tile.setAlignment(Qt.AlignmentFlag.AlignCenter)
    tile.setPixmap(icon(name, "white" if brand else "#527FCE", 22).pixmap(22, 22))
    return tile


def field(title, widget, hint=None):
    layout = QVBoxLayout()
    layout.setSpacing(5)
    label = text(title, "fieldLabel")
    label.setBuddy(widget)
    layout.addWidget(label)
    layout.addWidget(widget)
    if hint:
        layout.addWidget(text(hint, "muted", wrap=True))
    return layout


def page_layout(widget):
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(30, 25, 30, 26)
    layout.setSpacing(13)
    return layout
