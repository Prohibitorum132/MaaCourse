from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPalette, QPen
from PySide6.QtWidgets import QApplication, QFrame, QProxyStyle, QStyle


LIGHT = dict(window="#F5F7FA", card="#FFFFFF", side="#FFFFFF", ink="#263241", strong="#182432",
             muted="#5F7085", border="#E1E7EF", soft="#F5F8FC", blue="#3F6FBF", accent="#527FCE",
             edge="#C9D5E4", control="#50647D", primary="#426FBD", primaryHover="#365EA5",
             hover="#E8F0FD", select="#EAF1FD", green="#20734A", greenbg="#E2F5EA",
             red="#A94141", redbg="#F9EAEA", amber="#80560E", amberbg="#FFF2D9")
DARK = dict(window="#141C28", card="#1C2736", side="#192332", ink="#EBF0F8", strong="#F5F8FE",
            muted="#AAB9CD", border="#344359", soft="#202E42", blue="#A6C3FF", accent="#527FCE",
            edge="#4C617C", control="#B9C9DE", primary="#426FBD", primaryHover="#4C7AC9",
            hover="#2D4160", select="#263C5A", green="#A3E2C0", greenbg="#243E35",
            red="#F6A9A9", redbg="#492E36", amber="#F6CE85", amberbg="#473A2C")


def draw_chevron(painter, rect, color, dx, dy):
    center = QRectF(rect).center()
    side = QPointF(dy * 3.5, -dx * 3.5)
    tip = QPointF(dx * 2, dy * 2)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(color, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.drawPolyline([center - tip + side, center + tip, center - tip - side])
    painter.restore()


class ControlStyle(QProxyStyle):
    primitive = QStyle.PrimitiveElement
    arrows = {primitive.PE_IndicatorArrowDown: (0, 1), primitive.PE_IndicatorSpinDown: (0, 1),
              primitive.PE_IndicatorArrowUp: (0, -1), primitive.PE_IndicatorSpinUp: (0, -1),
              primitive.PE_IndicatorArrowLeft: (-1, 0), primitive.PE_IndicatorArrowRight: (1, 0)}
    checks = {primitive.PE_IndicatorCheckBox, primitive.PE_IndicatorItemViewItemCheck}

    def styleHint(self, hint, option=None, widget=None, returnData=None):
        if hint in {QStyle.StyleHint.SH_ComboBox_Popup, QStyle.StyleHint.SH_ComboBox_UseNativePopup}:
            return 0
        if hint == QStyle.StyleHint.SH_ComboBox_PopupFrameStyle:
            return QFrame.Shape.NoFrame.value
        return super().styleHint(hint, option, widget, returnData)

    def drawPrimitive(self, element, option, painter, widget=None):
        if element in self.arrows:
            dx, dy = self.arrows[element]
            draw_chevron(painter, option.rect, option.palette.buttonText().color(), dx, dy)
            return
        if element in self.checks:
            self.draw_check(option, painter)
            return
        super().drawPrimitive(element, option, painter, widget)

    def draw_check(self, option, painter):
        state = option.state
        checked = bool(state & QStyle.StateFlag.State_On)
        mixed = bool(state & QStyle.StateFlag.State_NoChange)
        enabled = bool(state & QStyle.StateFlag.State_Enabled)
        highlighted = enabled and bool(state & QStyle.StateFlag.State_MouseOver)
        palette = QApplication.palette()
        palette.setCurrentColorGroup(QPalette.ColorGroup.Active if enabled else QPalette.ColorGroup.Disabled)
        outline = palette.highlight().color() if checked or mixed or highlighted else palette.mid().color()
        fill = outline if checked or mixed else (palette.base() if enabled else palette.alternateBase())
        rect = QRectF(option.rect).adjusted(1, 1, -1, -1)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(fill)
        painter.setPen(QPen(outline, 1.2))
        painter.drawRoundedRect(rect, 3, 3)
        if checked or mixed:
            center = rect.center()
            painter.setPen(QPen(palette.highlightedText().color(), 1.5, Qt.PenStyle.SolidLine,
                                Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            if mixed:
                painter.drawLine(center - QPointF(3, 0), center + QPointF(3, 0))
            else:
                painter.drawPolyline([center + QPointF(-3, 0), center + QPointF(-.8, 2.3), center + QPointF(3.4, -2.7)])
        painter.restore()


def apply_theme(app, choice):
    if not hasattr(app, "maacourse_style"):
        app.maacourse_style = ControlStyle("Fusion")
        app.setStyle(app.maacourse_style)
    dark = choice == "dark" or (choice == "system" and app.styleHints().colorScheme() == Qt.ColorScheme.Dark)
    t = DARK if dark else LIGHT
    palette = QPalette()
    for role, color in (("Window", "window"), ("Base", "card"), ("AlternateBase", "soft"),
                        ("WindowText", "ink"), ("Text", "ink"), ("Button", "card"), ("Mid", "edge"),
                        ("ButtonText", "control"), ("Highlight", "primary"), ("PlaceholderText", "muted")):
        palette.setColor(getattr(QPalette.ColorRole, role), QColor(t[color]))
    for role, color in (("ButtonText", "muted"), ("Text", "muted"), ("Mid", "border"), ("Highlight", "edge")):
        palette.setColor(QPalette.ColorGroup.Disabled, getattr(QPalette.ColorRole, role), QColor(t[color]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("white"))
    app.setPalette(palette)
    app.setStyleSheet("""
        QWidget { color: %(ink)s; }
        QMainWindow, QDialog, QStackedWidget, QScrollArea#pageScroll, QWidget#pageBody {
            background: %(window)s;
        }
        QFrame#sidebar, QFrame#statusBar {
            background: %(side)s;
        }
        QFrame#sidebar { border-right: 1px solid %(border)s; }
        QFrame#statusBar { border-top: 1px solid %(border)s; }
        QFrame[card="true"] { background: %(card)s; border: 1px solid %(border)s; border-radius: 14px; }
        QFrame[separator="true"] { background: %(border)s; border: none; }
        QLabel { background: transparent; }
        QLabel[role="pageTitle"] { font-size: 28px; font-weight: 700; color: %(strong)s; }
        QLabel[role="cardTitle"] { font-size: 16px; font-weight: 700; color: %(strong)s; }
        QLabel[role="courseTitle"] { font-size: 19px; font-weight: 700; color: %(strong)s; }
        QLabel[role="brand"] { font-size: 16px; font-weight: 700; color: %(strong)s; }
        QLabel[role="section"], QLabel[role="muted"] { color: %(muted)s; }
        QLabel[role="section"] { font-size: 11px; font-weight: 600; }
        QLabel[role="fieldLabel"] { font-weight: 600; }
        QLabel[role="metric"] { font-size: 22px; font-weight: 700; color: %(blue)s; }
        QLabel[role="learningMetric"] { font-size: 26px; font-weight: 700; color: %(strong)s; }
        QLabel[role="learningWarningMetric"] { font-size: 26px; font-weight: 700; color: %(amber)s; }
        QLabel[role="iconTile"], QLabel[role="brandTile"] { border-radius: 10px; }
        QLabel[role="iconTile"] { background: %(select)s; }
        QLabel[role="brandTile"] { background: %(accent)s; }
        QLabel[role="pill"], QLabel[role="good"], QLabel[role="warning"], QLabel[role="error"] {
            font-size: 12px; font-weight: 600; padding: 4px 9px; border-radius: 10px;
        }
        QLabel[role="pill"] { background: %(select)s; color: %(blue)s; }
        QLabel[role="good"] { background: %(greenbg)s; color: %(green)s; }
        QLabel[role="warning"] { background: %(amberbg)s; color: %(amber)s; }
        QLabel[role="error"] { background: %(redbg)s; color: %(red)s; }
        QPushButton {
            background: %(card)s; border: 1px solid %(border)s; border-radius: 8px;
            padding: 6px 12px; min-height: 20px;
        }
        QPushButton:hover { background: %(soft)s; border-color: %(accent)s; }
        QPushButton:focus, QLineEdit:focus, QComboBox:focus, QComboBox:on, QAbstractSpinBox:focus {
            border-color: %(accent)s;
        }
        QPushButton[role="primary"] { background: %(primary)s; border-color: %(primary)s; color: #FFFFFF; font-weight: 700; }
        QPushButton[role="primary"]:hover { background: %(primaryHover)s; }
        QPushButton[role="primary"]:focus { border: 2px solid %(blue)s; }
        QPushButton[role="error"] { background: %(redbg)s; border-color: %(red)s; color: %(red)s; font-weight: 700; }
        QPushButton[role="error"]:hover { background: %(red)s; color: #FFFFFF; }
        QPushButton[role="warning"] { background: %(amberbg)s; border-color: %(amber)s; color: %(amber)s; font-weight: 700; }
        QPushButton[role="warning"]:hover { background: %(amber)s; color: #FFFFFF; }
        QPushButton[role="link"] { background: transparent; border-color: transparent; color: %(blue)s; font-weight: 600; }
        QPushButton[role="link"]:hover, QPushButton[role="link"]:focus { background: %(select)s; }
        QPushButton[role="nav"], QPushButton[role="navActive"] {
            text-align: left; min-height: 28px; padding: 7px 12px; background: transparent; border: 1px solid transparent;
        }
        QPushButton[role="nav"]:hover, QPushButton[role="nav"]:focus { background: %(soft)s; border-color: %(border)s; }
        QPushButton[role="navActive"] { background: %(select)s; color: %(blue)s; font-weight: 700; }
        QPushButton:disabled, QPushButton[role="primary"]:disabled, QPushButton[role="error"]:disabled, QPushButton[role="warning"]:disabled, QPushButton[role="link"]:disabled {
            color: %(muted)s; background: %(soft)s; border-color: %(border)s;
        }
        QLineEdit, QComboBox, QAbstractSpinBox, QPlainTextEdit, QTextEdit {
            background: %(card)s; border: 1px solid %(edge)s; border-radius: 8px;
            padding: 5px 10px; min-height: 22px;
        }
        QLineEdit:disabled, QComboBox:disabled, QAbstractSpinBox:disabled {
            background: %(soft)s; border-color: %(border)s; color: %(muted)s;
        }
        QComboBox { padding-right: 30px; }
        QComboBox::drop-down, QDateTimeEdit::drop-down {
            subcontrol-origin: padding; subcontrol-position: center right;
            width: 28px; border: none; border-top-right-radius: 7px; border-bottom-right-radius: 7px;
        }
        QComboBox::drop-down:hover:enabled, QDateTimeEdit::drop-down:hover:enabled { background: %(hover)s; }
        QComboBox[customChevron="true"]::down-arrow, QDateTimeEdit[customChevron="true"]::down-arrow {
            width: 0; height: 0;
        }
        QListView#comboOptions {
            background: %(card)s; border: 1px solid %(edge)s; border-radius: 8px;
            padding: 4px; outline: none;
        }
        QListView#comboOptions::item {
            color: %(ink)s; min-height: 25px; padding: 4px 8px; border: none; border-radius: 5px;
        }
        QListView#comboOptions::item:selected { background: %(select)s; color: %(blue)s; }
        QListView#comboOptions::item:hover:enabled { background: %(hover)s; color: %(ink)s; }
        QListView#comboOptions::item:disabled { color: %(muted)s; }
        QAbstractSpinBox QLineEdit {
            background: transparent; border: none; border-radius: 0; padding: 0; min-height: 0;
        }
        QAbstractSpinBox[customStepper="true"]::up-button, QAbstractSpinBox[customStepper="true"]::down-button {
            subcontrol-origin: padding; width: 27px; border: none; border-left: 1px solid %(border)s;
            background: %(soft)s;
        }
        QAbstractSpinBox[customStepper="true"]::up-button {
            subcontrol-position: top right; border-top-right-radius: 7px;
        }
        QAbstractSpinBox[customStepper="true"]::down-button {
            subcontrol-position: bottom right; border-bottom-right-radius: 7px;
        }
        QAbstractSpinBox[customStepper="true"]::up-button:hover:enabled,
        QAbstractSpinBox[customStepper="true"]::down-button:hover:enabled { background: %(hover)s; }
        QAbstractSpinBox[customStepper="true"]::up-button:pressed,
        QAbstractSpinBox[customStepper="true"]::down-button:pressed { background: %(select)s; }
        QAbstractSpinBox[customStepper="true"]::up-arrow,
        QAbstractSpinBox[customStepper="true"]::down-arrow { width: 0; height: 0; }
        QCheckBox, QRadioButton { spacing: 8px; }
        QTreeWidget, QListWidget, QTableWidget {
            background: %(card)s; alternate-background-color: %(soft)s; border: 1px solid %(border)s;
            border-radius: 8px; outline: none; gridline-color: %(border)s;
            selection-background-color: %(select)s; selection-color: %(ink)s;
        }
        QHeaderView::section { background: %(soft)s; color: %(muted)s; border: none; padding: 5px 7px; }
        QTreeWidget::item { height: 30px; }
        QTreeWidget#learningChapterTable::item { height: 40px; border-bottom: 1px solid %(border)s; }
        QListWidget::item { padding: 7px 5px; }
        QProgressBar { background: %(select)s; border: none; border-radius: 3px; }
        QProgressBar::chunk { background: %(accent)s; border-radius: 3px; }
        QTabWidget::pane { border: 1px solid %(border)s; border-radius: 8px; background: %(card)s; }
        QTabBar::tab { padding: 9px 16px; color: %(muted)s; border: none; }
        QTabBar::tab:hover:!selected { background: %(hover)s; border-top-left-radius: 7px; border-top-right-radius: 7px; }
        QTabBar::tab:selected { color: %(blue)s; border-bottom: 2px solid %(accent)s; }
        QCalendarWidget#scheduleCalendar {
            background: %(card)s; border: 1px solid %(edge)s; border-radius: 8px;
        }
        QCalendarWidget QWidget#qt_calendar_navigationbar { background: %(soft)s; border-radius: 5px; }
        QCalendarWidget QToolButton {
            background: transparent; border: 1px solid transparent; border-radius: 6px;
            padding: 4px; color: %(ink)s;
        }
        QCalendarWidget QToolButton:hover, QCalendarWidget QToolButton:focus {
            background: %(hover)s; border-color: %(edge)s;
        }
        QCalendarWidget QMenu { background: %(card)s; border: 1px solid %(edge)s; padding: 4px; }
        QCalendarWidget QMenu::item { padding: 5px 10px; border-radius: 4px; }
        QCalendarWidget QMenu::item:selected { background: %(select)s; color: %(blue)s; }
        QCalendarWidget QAbstractItemView { background: %(card)s; border: none; }
        QToolTip { color: %(ink)s; background: %(card)s; border: 1px solid %(border)s; padding: 4px; }
        QScrollBar:vertical { background: %(window)s; border: none; width: 9px; margin: 2px; }
        QScrollBar::handle:vertical { border-radius: 3px; min-height: 20px; background: %(border)s; }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
    """ % t)
