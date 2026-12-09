"""MaaPipelineEditor-style interactive node graph canvas built natively on PySide6 QGraphicsView."""

from __future__ import annotations

from collections import deque
import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsScene,
    QGraphicsView,
    QMenu,
)

from maacourse.pipeline_schema import (
    GROUP_COLORS,
    NODE_CATEGORIES,
    NODE_TYPES,
    make_edge,
    make_group,
    make_node,
)

MIME_NODE_TYPE = "application/x-maacourse-pipeline-node"

NODE_W = 204
NODE_H = 88
HEADER_H = 26
PORT_R = 6.5

STATUS_COLORS = {
    "idle": "#CBD5E1",
    "running": "#3B82F6",
    "success": "#16A34A",
    "error": "#DC2626",
}


def _is_dark_theme() -> bool:
    app = QApplication.instance()
    return app is not None and app.palette().window().color().lightness() < 128


def summarize_node_params(node: dict) -> str:
    ntype = node["type"]
    p = node.get("params") or {}
    if ntype == "start":
        return "流程入口"
    if ntype == "end":
        if p.get("course_complete"):
            return "确认整门课程完成"
        return str(p.get("message") or "流程完成")[:22]
    if ntype == "loop":
        return f"最多 {p.get('max_iterations', 20)} 轮" + (" · 到底退出" if p.get("stop_on_bottom", True) else "")
    if ntype == "condition":
        labels = {"at_bottom": "是否已滚到底", "has_last_match": "上步是否命中", "in_app": "是否在应用内"}
        return labels.get(p.get("check", "at_bottom"), str(p.get("check")))
    if ntype in {"find_ui_node", "find_ocr"}:
        val = str(p.get("value") or "").strip() or "未设置条件"
        mode_tag = {"contains": "含", "wildcard": "通配", "id_prefix": "前缀#", "id": "ID#", "regex": "正则", "exact": "精确", "text": "精确"}.get(
            p.get("mode", "contains"), ""
        )
        rel_tag = {"below": "↓下方 ", "above": "↑上方 ", "right": "→右侧 ", "around": "◎附近 "}.get(p.get("relative_to_last", "none"), "")
        suffix = " · 点击" if p.get("click_after") else ""
        return f"{rel_tag}{mode_tag}「{val[:10]}」{suffix}"
    if ntype == "find_template":
        return ("已截小图标" if p.get("value") else (p.get("sample") or "未截取图标")) + (" · 点击" if p.get("click_after") else "")
    if ntype == "find_color":
        cm = {"orange": "橙色任务点", "green": "绿色已完成", "blue_tab": "蓝色选中标签"}
        return cm.get(p.get("color", "orange"), str(p.get("color")))
    if ntype == "click":
        return "点击上次命中" if p.get("target", "last_match") == "last_match" else f"点击 ({p.get('x', 0.5):.2f}, {p.get('y', 0.5):.2f})"
    if ntype == "scroll":
        dm = {"down": "向下", "up": "向上", "left": "向左", "right": "向右"}
        return f"{dm.get(p.get('direction', 'down'), '向下')}滚动 {round(float(p.get('distance', 0.45)) * 100)}%"
    if ntype == "input_text":
        return f"输入「{str(p.get('text') or '')[:14]}」"
    if ntype == "wait":
        return f"等待 {float(p.get('seconds', 1.5)):.1f} 秒"
    if ntype == "back":
        return f"返回 {int(p.get('count', 1))} 次"
    if ntype == "play_video":
        return "系统音频 + 视觉防弹窗"
    if ntype == "view_pdf":
        return f"{p.get('wildcard', '*.pdf')} · 控件树核实"
    if ntype == "auto_quiz":
        if p.get("submit_after_verify"):
            return "自动答题并提交"
        if p.get("auto_save"):
            return "自动答题并保存草稿"
        return "题库/AI 辅助 · 核对提交"
    if ntype == "fill_quiz":
        srcs = [lbl for k, lbl in (("use_bank", "题库"), ("use_ocs", "OCS"), ("use_ai", "AI")) if p.get(k, True)]
        return ("+".join(srcs) or "手动") + (" · 填入" if p.get("fill_answers", True) else " · 仅参考")
    if ntype == "save_quiz_draft":
        return "原地保存草稿" + (" · 重进复核" if p.get("reopen_verify") else "")
    if ntype == "submit_quiz":
        return "整卷完成才提交" if p.get("only_when_complete", True) else "直接点击提交"
    if ntype == "skip_manual":
        return f"跳过：{str(p.get('keywords') or '')[:14]}"
    if ntype == "locate_video":
        return "按上一步命中定位" if p.get("use_last_match") else "识别可见视频"
    if ntype == "locate_attachment":
        return str(p.get("wildcard") or "*.pdf")
    if ntype in {"workbench_log", "workbench_confirm"}:
        return str(p.get("message") or "")[:26]
    if ntype == "call_pipeline":
        pname = str(p.get("pipeline_name") or p.get("pipeline_id") or "").strip()
        if not pname:
            return "未选择外部流程"
        tn = str(p.get("target_node") or "start")
        suffix = f" · {tn}" if tn != "start" else ""
        return f"调用：{pname[:12]}{suffix}"
    if ntype == "sub_entry":
        return f"★ 入口：{str(p.get('entry_name') or '外部入口')[:14]}"
    return ""


class PipelineGroupItem(QGraphicsItem):
    """Visual translucent container grouping related nodes; dragging moves all member nodes together."""

    PAD_X = 24.0
    PAD_TOP = 42.0
    PAD_BOTTOM = 22.0

    def __init__(self, group_data: dict, canvas: "PipelineCanvas"):
        super().__init__()
        self.group_data = group_data
        self.canvas = canvas
        self._rect = QRectF(0, 0, 260, 150)
        self._last_pos = QPointF(0, 0)
        self._syncing = False
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(0)
        self.refresh_bounds()

    def boundingRect(self) -> QRectF:
        return self._rect.adjusted(-4, -4, 4, 4)

    def refresh_bounds(self):
        if self._syncing:
            return
        members = [self.canvas.node_items[nid] for nid in self.group_data.get("node_ids", []) if nid in self.canvas.node_items]
        if not members:
            return
        min_x = min(m.pos().x() for m in members) - self.PAD_X
        min_y = min(m.pos().y() for m in members) - self.PAD_TOP
        max_x = max(m.pos().x() + NODE_W for m in members) + self.PAD_X
        max_y = max(m.pos().y() + NODE_H for m in members) + self.PAD_BOTTOM
        self._syncing = True
        try:
            self.prepareGeometryChange()
            self.setPos(min_x, min_y)
            self._last_pos = QPointF(min_x, min_y)
            self._rect = QRectF(0, 0, max(180.0, max_x - min_x), max(120.0, max_y - min_y))
        finally:
            self._syncing = False
        self.update()

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and not self._syncing:
            new_pos = self.pos()
            delta = new_pos - self._last_pos
            self._last_pos = new_pos
            if delta.x() != 0 or delta.y() != 0:
                self._syncing = True
                try:
                    for nid in self.group_data.get("node_ids", []):
                        m = self.canvas.node_items.get(nid)
                        if m is not None and not m.isSelected():
                            m.setPos(m.pos() + delta)
                finally:
                    self._syncing = False
                self.canvas.graph_changed.emit()
        return super().itemChange(change, value)

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        base = QColor(self.group_data.get("color") or "#2563EB")
        fill = QColor(base.red(), base.green(), base.blue(), 22)
        border = QColor("#2563EB") if self.isSelected() else QColor(base.red(), base.green(), base.blue(), 155)
        pen = QPen(border, 2.4 if self.isSelected() else 1.5,
                   Qt.PenStyle.SolidLine if self.isSelected() else Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(fill)
        painter.drawRoundedRect(self._rect, 14, 14)

        # Header pill
        title = f"{self.group_data.get('title') or '分组'}  ({len(self.group_data.get('node_ids', []))})"
        font = QFont()
        font.setPointSize(8)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()
        pill_w = min(self._rect.width() - 20, fm.horizontalAdvance(title) + 22)
        pill_rect = QRectF(10, 8, max(84.0, pill_w), 24)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(base.red(), base.green(), base.blue(), 220))
        painter.drawRoundedRect(pill_rect, 8, 8)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(pill_rect.adjusted(9, 0, -9, 0), Qt.AlignmentFlag.AlignVCenter, title)


class PipelineEdgeItem(QGraphicsPathItem):
    """Smooth cubic Bezier wire connecting a source output port to a target input port."""

    def __init__(self, edge_data: dict, source_item: "PipelineNodeItem", target_item: "PipelineNodeItem"):
        super().__init__()
        self.edge_data = edge_data
        self.source_item = source_item
        self.target_item = target_item
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setZValue(1)
        self.update_path()

    def update_path(self):
        p1 = self.source_item.port_scene_pos(self.edge_data.get("source_port", "next"))
        p2 = self.target_item.port_scene_pos("in")
        dx = max(48.0, abs(p2.x() - p1.x()) * 0.48)
        c1 = QPointF(p1.x() + dx, p1.y())
        c2 = QPointF(p2.x() - dx, p2.y())
        path = QPainterPath(p1)
        path.cubicTo(c1, c2, p2)
        self.setPath(path)

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        is_error = self.edge_data.get("source_port") == "on_error"
        color = QColor("#2563EB") if self.isSelected() else QColor("#EF4444" if is_error else "#22C55E")
        width = 3.2 if self.isSelected() else 2.2
        pen = QPen(color, width, Qt.PenStyle.DashLine if (is_error and not self.isSelected()) else Qt.PenStyle.SolidLine)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(self.path())

        # Draw sleek directional arrowhead at destination
        p2 = self.target_item.port_scene_pos("in")
        arrow = QPolygonF([
            QPointF(p2.x() - 2, p2.y()),
            QPointF(p2.x() - 10, p2.y() - 4.5),
            QPointF(p2.x() - 10, p2.y() + 4.5),
        ])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(color))
        painter.drawPolygon(arrow)


class PipelineNodeItem(QGraphicsItem):
    """Draggable, wireable node card with colored category header and live debug LED."""

    def __init__(self, node_data: dict, canvas: "PipelineCanvas"):
        super().__init__()
        self.node_data = node_data
        self.canvas = canvas
        self.meta = NODE_TYPES[node_data["type"]]
        self.edges: list[PipelineEdgeItem] = []
        self.status = "idle"
        self.status_detail = ""
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setZValue(3)
        pos = node_data.get("pos", [0.0, 0.0])
        self.setPos(float(pos[0]), float(pos[1]))

    def boundingRect(self) -> QRectF:
        return QRectF(-PORT_R - 4, -4, NODE_W + 2 * PORT_R + 8, NODE_H + 8)

    def port_local_pos(self, port: str) -> QPointF:
        if port == "in":
            return QPointF(0, NODE_H / 2)
        if port == "next":
            y = NODE_H * 0.44 if self.meta.get("has_error") else NODE_H * 0.56
            return QPointF(NODE_W, y)
        return QPointF(NODE_W, NODE_H * 0.78)

    def port_scene_pos(self, port: str) -> QPointF:
        return self.mapToScene(self.port_local_pos(port))

    def hit_output_port(self, local_pos: QPointF) -> str | None:
        for port, enabled in (("next", self.meta.get("has_next")), ("on_error", self.meta.get("has_error"))):
            if not enabled:
                continue
            center = self.port_local_pos(port)
            if math.hypot(local_pos.x() - center.x(), local_pos.y() - center.y()) <= PORT_R + 6:
                return port
        return None

    def set_status(self, status: str, detail: str = ""):
        self.status = status
        self.status_detail = detail
        self.update()

    def refresh(self):
        self.meta = NODE_TYPES[self.node_data["type"]]
        self.update()

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            pt = self.pos()
            self.node_data["pos"] = [round(pt.x(), 1), round(pt.y(), 1)]
            for edge in list(self.edges):
                edge.update_path()
            self.canvas._refresh_groups_for_node(self.node_data["id"])
            self.canvas.graph_changed.emit()
        return super().itemChange(change, value)

    def mouseDoubleClickEvent(self, event):
        if self.node_data.get("type") == "call_pipeline":
            params = self.node_data.get("params") or {}
            pid = str(params.get("pipeline_id") or "").strip()
            if pid:
                self.canvas.open_external_requested.emit(pid, str(params.get("target_node") or "start"))
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def paint(self, painter: QPainter, option, widget=None):
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        dark = _is_dark_theme()
        cat_key = self.meta["category"]
        _, cat_hex = NODE_CATEGORIES[cat_key]
        cat_color = QColor(cat_hex)

        rect = QRectF(0, 0, NODE_W, NODE_H)
        # Subtle card shadow
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 56) if dark else QColor(15, 23, 42, 18))
        painter.drawRoundedRect(rect.translated(0, 3), 10, 10)

        # Card body
        idle_border = "#3B4758" if dark else "#CBD5E1"
        border_color = QColor("#3B82F6" if dark else "#2563EB") if self.isSelected() else QColor(
            idle_border if self.status == "idle" else STATUS_COLORS.get(self.status, idle_border)
        )
        border_w = 2.4 if (self.isSelected() or self.status != "idle") else 1.2
        painter.setPen(QPen(border_color, border_w))
        painter.setBrush(QColor("#252D3A") if dark else QColor("#FFFFFF"))
        painter.drawRoundedRect(rect, 10, 10)

        # Colored header strip clipped to rounded top corners
        header_path = QPainterPath()
        header_path.addRoundedRect(QRectF(0.6, 0.6, NODE_W - 1.2, HEADER_H), 9.5, 9.5)
        bottom_fill = QPainterPath()
        bottom_fill.addRect(QRectF(0.6, HEADER_H - 9, NODE_W - 1.2, 9.5))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(cat_color)
        painter.drawPath(header_path.united(bottom_fill))

        # Header title & status LED
        title_font = QFont()
        title_font.setPointSize(9)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(QColor("#FFFFFF"))
        title_text = self.node_data.get("title") or self.meta["title"]
        painter.drawText(QRectF(10, 2, NODE_W - 28, HEADER_H - 2), Qt.AlignmentFlag.AlignVCenter, title_text[:15])

        # Status dot on top right of header
        led_color = QColor("#FFFFFF") if self.status == "idle" else QColor(STATUS_COLORS[self.status])
        painter.setBrush(led_color)
        painter.setPen(QPen(QColor("#FFFFFF"), 1.2))
        painter.drawEllipse(QPointF(NODE_W - 13, HEADER_H / 2), 4.2, 4.2)

        # Body summary text
        body_font = QFont()
        body_font.setPointSize(8)
        painter.setFont(body_font)
        painter.setPen(QColor("#CBD5E1") if dark else QColor("#475569"))
        summary = self.status_detail[:18] if (self.status != "idle" and self.status_detail) else summarize_node_params(self.node_data)
        painter.drawText(QRectF(12, HEADER_H + 6, NODE_W - 56, 36), Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap, summary)

        # Port labels on right
        tiny_font = QFont()
        tiny_font.setPointSize(7)
        painter.setFont(tiny_font)
        port_ring = QColor("#1E242E") if dark else QColor("#FFFFFF")
        if self.meta.get("has_next"):
            p = self.port_local_pos("next")
            lbl = self.meta.get("next_label", "成功")
            painter.setPen(QColor("#4ADE80") if dark else QColor("#15803D"))
            painter.drawText(QRectF(NODE_W - 54, p.y() - 8, 44, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, lbl)
            painter.setBrush(QColor("#22C55E"))
            painter.setPen(QPen(port_ring, 1.6))
            painter.drawEllipse(p, PORT_R, PORT_R)

        if self.meta.get("has_error"):
            p = self.port_local_pos("on_error")
            lbl = self.meta.get("error_label", "失败")
            painter.setPen(QColor("#F87171") if dark else QColor("#B91C1C"))
            painter.drawText(QRectF(NODE_W - 54, p.y() - 8, 44, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, lbl)
            painter.setBrush(QColor("#EF4444"))
            painter.setPen(QPen(port_ring, 1.6))
            painter.drawEllipse(p, PORT_R, PORT_R)

        if self.meta.get("has_in"):
            p = self.port_local_pos("in")
            painter.setBrush(QColor("#64748B"))
            painter.setPen(QPen(port_ring, 1.6))
            painter.drawEllipse(p, PORT_R, PORT_R)


class PipelineCanvas(QGraphicsView):
    """Interactive infinite canvas supporting drag-drop nodes, groups, port wiring, zoom/pan, and auto-layout."""

    node_selected = Signal(object)  # emits node dict or None
    group_selected = Signal(object)  # emits group dict or None
    open_external_requested = Signal(str, str)  # emits (pipeline_id, target_node)
    graph_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.scene.setSceneRect(-2400, -1600, 8000, 5000)
        self.setScene(self.scene)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setAcceptDrops(True)

        self.document: dict | None = None
        self.node_items: dict[str, PipelineNodeItem] = {}
        self.edge_items: dict[str, PipelineEdgeItem] = {}
        self.group_items: dict[str, PipelineGroupItem] = {}

        self._wire_source: tuple[PipelineNodeItem, str] | None = None
        self._temp_wire: QGraphicsPathItem | None = None
        self._panning = False
        self._pan_start = None
        self._zoom = 1.0
        self._pending_fit = False

        self.scene.selectionChanged.connect(self._on_selection_changed)

    def _expand_scene_rect(self):
        """Keep generous infinite-like margin around all nodes in every direction."""
        if not self.node_items:
            return
        items_rect = self.scene.itemsBoundingRect().adjusted(-1800, -1200, 1800, 1200)
        self.scene.setSceneRect(self.scene.sceneRect().united(items_rect))

    def showEvent(self, event):
        super().showEvent(event)
        if self._pending_fit:
            self._pending_fit = False
            self.fit_contents()

    def drawBackground(self, painter: QPainter, rect: QRectF):
        dark = _is_dark_theme()
        painter.fillRect(rect, QColor("#1A202B") if dark else QColor("#F8FAFC"))
        step = 24
        left = int(math.floor(rect.left() / step)) * step
        top = int(math.floor(rect.top() / step)) * step
        painter.setPen(QPen(QColor("#334155") if dark else QColor("#CBD5E1"), 1.3))
        points = []
        x = left
        while x < rect.right():
            y = top
            while y < rect.bottom():
                points.append(QPointF(x, y))
                y += step
            x += step
        if points:
            painter.drawPoints(points)

    def load_pipeline(self, doc: dict):
        self.scene.clear()
        self.node_items.clear()
        self.edge_items.clear()
        self.group_items.clear()
        self._wire_source = None
        self._temp_wire = None
        self.document = doc
        self.document.setdefault("groups", [])

        for node in doc.get("nodes", []):
            item = PipelineNodeItem(node, self)
            self.scene.addItem(item)
            self.node_items[node["id"]] = item

        for edge in doc.get("edges", []):
            src = self.node_items.get(edge["source"])
            dst = self.node_items.get(edge["target"])
            if src and dst:
                e_item = PipelineEdgeItem(edge, src, dst)
                self.scene.addItem(e_item)
                src.edges.append(e_item)
                dst.edges.append(e_item)
                self.edge_items[edge["id"]] = e_item

        for grp in list(doc.get("groups", [])):
            valid_ids = [nid for nid in grp.get("node_ids", []) if nid in self.node_items]
            grp["node_ids"] = valid_ids
            if valid_ids:
                g_item = PipelineGroupItem(grp, self)
                self.scene.addItem(g_item)
                self.group_items[grp["id"]] = g_item

        self._expand_scene_rect()
        self.fit_contents(clamp_min=True)
        self.node_selected.emit(None)

    def _refresh_groups_for_node(self, node_id: str):
        for g_item in self.group_items.values():
            if node_id in g_item.group_data.get("node_ids", []):
                g_item.refresh_bounds()

    def group_selected_nodes(self, title: str | None = None, color: str = "#2563EB") -> dict | None:
        if self.document is None:
            return None
        selected_ids = [i.node_data["id"] for i in self.scene.selectedItems() if isinstance(i, PipelineNodeItem)]
        if not selected_ids:
            return None
        return self.create_group(title or f"分组 {len(self.group_items) + 1}", selected_ids, color=color)

    def create_group(self, title: str, node_ids: list[str], *, color: str = "#2563EB") -> dict | None:
        if self.document is None:
            return None
        clean_ids = [nid for nid in dict.fromkeys(node_ids) if nid in self.node_items]
        if not clean_ids:
            return None
        groups = self.document.setdefault("groups", [])
        # Remove nodes from any prior group so each node belongs to at most one group cleanly
        for existing in list(groups):
            before = existing.get("node_ids", [])
            after = [nid for nid in before if nid not in clean_ids]
            if len(after) != len(before):
                existing["node_ids"] = after
                if not after:
                    self._remove_group_item(existing["id"])
                elif existing["id"] in self.group_items:
                    self.group_items[existing["id"]].refresh_bounds()
        grp = make_group(title, clean_ids, color=color)
        groups.append(grp)
        g_item = PipelineGroupItem(grp, self)
        self.scene.addItem(g_item)
        self.group_items[grp["id"]] = g_item
        self.scene.clearSelection()
        g_item.setSelected(True)
        self._expand_scene_rect()
        self.graph_changed.emit()
        return grp

    def _remove_group_item(self, group_id: str):
        g_item = self.group_items.pop(group_id, None)
        if g_item is not None:
            self.scene.removeItem(g_item)
        if self.document is not None:
            self.document["groups"] = [g for g in self.document.get("groups", []) if g["id"] != group_id]

    def ungroup(self, group_id: str):
        if group_id not in self.group_items:
            return
        self._remove_group_item(group_id)
        self.group_selected.emit(None)
        self.graph_changed.emit()

    def refresh_group(self, group_id: str):
        g_item = self.group_items.get(group_id)
        if g_item is not None:
            g_item.refresh_bounds()
            g_item.update()

    def insert_draft_chain(self, nodes: list[dict], *, group_title: str | None = None,
                           group_color: str = "#0D9488", anchor_node_id: str | None = None) -> list[dict]:
        """Insert a chain of recorded nodes, wire them sequentially, and optionally wrap them in a group."""
        if self.document is None or not nodes:
            return []
        # Pick clean placement below existing content or to the right of anchor_node_id
        if anchor_node_id and anchor_node_id in self.node_items:
            ap = self.node_items[anchor_node_id].pos()
            base_x, base_y = ap.x() + 260.0, ap.y()
        elif self.node_items:
            bounds = self.scene.itemsBoundingRect()
            base_x, base_y = bounds.left() + 40.0, bounds.bottom() + 120.0
        else:
            base_x, base_y = 80.0, 140.0

        created: list[dict] = []
        for idx, spec in enumerate(nodes):
            col = idx % 5
            row = idx // 5
            node = make_node(
                spec["type"],
                pos=(base_x + col * 255.0, base_y + row * 135.0),
                title=spec.get("title"),
                params=spec.get("params"),
            )
            self.document["nodes"].append(node)
            item = PipelineNodeItem(node, self)
            self.scene.addItem(item)
            self.node_items[node["id"]] = item
            created.append(node)

        if anchor_node_id and anchor_node_id in self.node_items and created:
            self.connect_nodes(anchor_node_id, "next", created[0]["id"])
        for prev, nxt in zip(created, created[1:]):
            self.connect_nodes(prev["id"], "next", nxt["id"])

        if group_title and created:
            self.create_group(group_title, [n["id"] for n in created], color=group_color)
        self._expand_scene_rect()
        self.fit_contents(clamp_min=False)
        self.graph_changed.emit()
        return created

    def add_node_at(self, node_type: str, scene_pos: QPointF | None = None) -> dict | None:
        if self.document is None:
            return None
        if node_type == "start" and any(n["type"] == "start" for n in self.document["nodes"]):
            return None
        if scene_pos is None:
            center = self.mapToScene(self.viewport().rect().center())
            offset = (len(self.node_items) % 5) * 24
            scene_pos = QPointF(center.x() - NODE_W / 2 + offset, center.y() - NODE_H / 2 + offset)
        node = make_node(node_type, pos=(scene_pos.x(), scene_pos.y()))
        self.document["nodes"].append(node)
        item = PipelineNodeItem(node, self)
        self.scene.addItem(item)
        self.node_items[node["id"]] = item
        self.scene.clearSelection()
        item.setSelected(True)
        self._expand_scene_rect()
        self.graph_changed.emit()
        return node

    def connect_nodes(self, source_id: str, source_port: str, target_id: str) -> dict | None:
        if self.document is None or source_id == target_id:
            return None
        target_item = self.node_items.get(target_id)
        source_item = self.node_items.get(source_id)
        if not source_item or not target_item or not target_item.meta.get("has_in"):
            return None
        # Keep each output port clean: replace existing wire from the same (source_id, source_port).
        for existing in list(self.document["edges"]):
            if existing["source"] == source_id and existing.get("source_port", "next") == source_port:
                self._remove_edge(existing["id"])
        edge = make_edge(source_id, target_id, source_port)
        self.document["edges"].append(edge)
        e_item = PipelineEdgeItem(edge, source_item, target_item)
        self.scene.addItem(e_item)
        source_item.edges.append(e_item)
        target_item.edges.append(e_item)
        self.edge_items[edge["id"]] = e_item
        self.graph_changed.emit()
        return edge

    def _remove_edge(self, edge_id: str):
        e_item = self.edge_items.pop(edge_id, None)
        if e_item is not None:
            if e_item in e_item.source_item.edges:
                e_item.source_item.edges.remove(e_item)
            if e_item in e_item.target_item.edges:
                e_item.target_item.edges.remove(e_item)
            self.scene.removeItem(e_item)
        if self.document is not None:
            self.document["edges"] = [e for e in self.document["edges"] if e["id"] != edge_id]

    def delete_selected(self):
        if self.document is None:
            return
        changed = False
        for item in list(self.scene.selectedItems()):
            if isinstance(item, PipelineGroupItem):
                # Deleting a selected group frame ungroups it while preserving member nodes!
                self._remove_group_item(item.group_data["id"])
                changed = True
            elif isinstance(item, PipelineEdgeItem):
                self._remove_edge(item.edge_data["id"])
                changed = True
            elif isinstance(item, PipelineNodeItem):
                if item.node_data["type"] == "start":
                    continue  # Never delete the sole start node
                nid = item.node_data["id"]
                for e_item in list(item.edges):
                    self._remove_edge(e_item.edge_data["id"])
                self.node_items.pop(nid, None)
                self.scene.removeItem(item)
                self.document["nodes"] = [n for n in self.document["nodes"] if n["id"] != nid]
                for grp in list(self.document.get("groups", [])):
                    if nid in grp.get("node_ids", []):
                        grp["node_ids"] = [m for m in grp["node_ids"] if m != nid]
                        if not grp["node_ids"]:
                            self._remove_group_item(grp["id"])
                        elif grp["id"] in self.group_items:
                            self.group_items[grp["id"]].refresh_bounds()
                changed = True
        if changed:
            self.node_selected.emit(None)
            self.group_selected.emit(None)
            self.graph_changed.emit()

    def set_node_status(self, node_id: str, status: str, detail: str = ""):
        item = self.node_items.get(node_id)
        if item is not None:
            item.set_status(status, detail)

    def clear_statuses(self):
        for item in self.node_items.values():
            item.set_status("idle", "")

    def refresh_node(self, node_id: str):
        item = self.node_items.get(node_id)
        if item is not None:
            item.refresh()

    def auto_layout(self):
        """Neatly arrange nodes left-to-right by BFS depth from Start."""
        if not self.document or not self.node_items:
            return
        start_id = next((n["id"] for n in self.document["nodes"] if n["type"] == "start"), None)
        adj: dict[str, list[str]] = {}
        for e in self.document["edges"]:
            adj.setdefault(e["source"], []).append(e["target"])
        levels: dict[str, int] = {}
        if start_id:
            queue = deque([(start_id, 0)])
            levels[start_id] = 0
            while queue:
                cur, depth = queue.popleft()
                for nxt in adj.get(cur, ()):
                    if nxt not in levels:
                        levels[nxt] = depth + 1
                        queue.append((nxt, depth + 1))
        max_lvl = max(levels.values(), default=0)
        for n in self.document["nodes"]:
            if n["id"] not in levels:
                max_lvl += 1
                levels[n["id"]] = max_lvl

        cols: dict[int, list[str]] = {}
        for nid, lvl in levels.items():
            cols.setdefault(lvl, []).append(nid)
        for lvl, nids in sorted(cols.items()):
            for row_idx, nid in enumerate(nids):
                item = self.node_items.get(nid)
                if item is not None:
                    item.setPos(40 + lvl * 260, 80 + row_idx * 135)
        for g_item in self.group_items.values():
            g_item.refresh_bounds()
        self._expand_scene_rect()
        self.fit_contents(clamp_min=False)
        self.graph_changed.emit()

    def fit_contents(self, *, clamp_min: bool = False):
        if not self.node_items:
            return
        if self.viewport().width() < 200 or self.viewport().height() < 150:
            self._pending_fit = True
            return
        self._expand_scene_rect()
        bounds = self.scene.itemsBoundingRect().adjusted(-60, -60, 60, 60)
        self.resetTransform()
        self.fitInView(bounds, Qt.AspectRatioMode.KeepAspectRatio)
        scale = self.transform().m11()
        if scale > 1.05:
            self.resetTransform()
            self.centerOn(bounds.center())
            self._zoom = 1.0
        elif clamp_min and scale < 0.65:
            self.resetTransform()
            self.scale(0.68, 0.68)
            self.centerOn(bounds.center())
            self._zoom = 0.68
        elif scale < 0.22:
            self.resetTransform()
            self.scale(0.22, 0.22)
            self.centerOn(bounds.center())
            self._zoom = 0.22
        else:
            self._zoom = scale

    def _on_selection_changed(self):
        items = self.scene.selectedItems()
        sel_nodes = [i for i in items if isinstance(i, PipelineNodeItem)]
        sel_groups = [i for i in items if isinstance(i, PipelineGroupItem)]
        if len(sel_nodes) == 1:
            self.node_selected.emit(sel_nodes[0].node_data)
        elif len(sel_groups) == 1 and not sel_nodes:
            self.group_selected.emit(sel_groups[0].group_data)
        else:
            self.node_selected.emit(None)

    # ── Mouse / Keyboard / Drag-Drop Events ──────────────────────────────
    def wheelEvent(self, event):
        factor = 1.12 if event.angleDelta().y() > 0 else 1 / 1.12
        new_zoom = self._zoom * factor
        if 0.20 <= new_zoom <= 2.4:
            self._zoom = new_zoom
            self.scale(factor, factor)

    def keyPressEvent(self, event):
        mods = event.modifiers()
        if (mods & Qt.KeyboardModifier.ControlModifier) and event.key() == Qt.Key.Key_G:
            if mods & Qt.KeyboardModifier.ShiftModifier:
                for item in list(self.scene.selectedItems()):
                    if isinstance(item, PipelineGroupItem):
                        self.ungroup(item.group_data["id"])
            else:
                self.group_selected_nodes()
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selected()
            return
        super().keyPressEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            scene_pt = self.mapToScene(event.position().toPoint())
            hit_items = self.scene.items(scene_pt)
            for item in hit_items:
                if isinstance(item, PipelineNodeItem):
                    port = item.hit_output_port(item.mapFromScene(scene_pt))
                    if port is not None:
                        self._wire_source = (item, port)
                        self._temp_wire = QGraphicsPathItem()
                        color = QColor("#EF4444" if port == "on_error" else "#22C55E")
                        self._temp_wire.setPen(QPen(color, 2.5, Qt.PenStyle.DashLine))
                        self._temp_wire.setZValue(10)
                        self.scene.addItem(self._temp_wire)
                        self._update_temp_wire(scene_pt)
                        event.accept()
                        return
            # Left-dragging empty canvas background smoothly pans the canvas (Shift+drag for rubber-band).
            if not hit_items and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self.scene.clearSelection()
                self._panning = True
                self._pan_start = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
                return
            if not hit_items and (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
                self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_start is not None:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - round(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - round(delta.y()))
            event.accept()
            return
        if self._wire_source is not None and self._temp_wire is not None:
            self._update_temp_wire(self.mapToScene(event.position().toPoint()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._panning and event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton):
            self._panning = False
            self._pan_start = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        if self._wire_source is not None:
            src_item, port = self._wire_source
            scene_pt = self.mapToScene(event.position().toPoint())
            if self._temp_wire is not None:
                self.scene.removeItem(self._temp_wire)
                self._temp_wire = None
            self._wire_source = None
            for item in self.scene.items(scene_pt):
                if isinstance(item, PipelineNodeItem) and item is not src_item:
                    self.connect_nodes(src_item.node_data["id"], port, item.node_data["id"])
                    break
            event.accept()
            return
        self._expand_scene_rect()
        super().mouseReleaseEvent(event)

    def _update_temp_wire(self, end_pt: QPointF):
        src_item, port = self._wire_source
        p1 = src_item.port_scene_pos(port)
        dx = max(40.0, abs(end_pt.x() - p1.x()) * 0.45)
        path = QPainterPath(p1)
        path.cubicTo(QPointF(p1.x() + dx, p1.y()), QPointF(end_pt.x() - dx, end_pt.y()), end_pt)
        self._temp_wire.setPath(path)

    def contextMenuEvent(self, event):
        scene_pt = self.mapToScene(event.pos())
        menu = QMenu(self)
        by_cat: dict[str, list[tuple[str, dict]]] = {}
        for ntype, meta in NODE_TYPES.items():
            if ntype == "start":
                continue
            by_cat.setdefault(meta["category"], []).append((ntype, meta))
        for cat_key, (cat_label, _) in NODE_CATEGORIES.items():
            sub = menu.addMenu(f"+ 添加{cat_label}")
            for ntype, meta in by_cat.get(cat_key, ()):
                sub.addAction(meta["title"], lambda _c=False, t=ntype, p=scene_pt: self.add_node_at(t, p))
        menu.addSeparator()
        sel_nodes = [i for i in self.scene.selectedItems() if isinstance(i, PipelineNodeItem)]
        sel_groups = [i for i in self.scene.selectedItems() if isinstance(i, PipelineGroupItem)]
        if sel_nodes:
            menu.addAction(f"将选中的 {len(sel_nodes)} 个节点打组 (Ctrl+G)", lambda: self.group_selected_nodes())
        if len(sel_nodes) == 1 and sel_nodes[0].node_data.get("type") == "call_pipeline":
            ref_pid = str((sel_nodes[0].node_data.get("params") or {}).get("pipeline_id") or "")
            ref_tn = str((sel_nodes[0].node_data.get("params") or {}).get("target_node") or "start")
            if ref_pid:
                menu.addAction("跳转到目标外部流程 →", lambda p=ref_pid, t=ref_tn: self.open_external_requested.emit(p, t))
        if sel_groups:
            menu.addAction("解散选中分组（保留节点）", lambda gid=sel_groups[0].group_data["id"]: self.ungroup(gid))
        menu.addAction("自动排版", self.auto_layout)
        menu.addAction("适应画布", self.fit_contents)
        if self.scene.selectedItems():
            menu.addAction("删除选中项", self.delete_selected)
        menu.exec(event.globalPos())

    def dragEnterEvent(self, event):
        if event.mimeData().hasFormat(MIME_NODE_TYPE):
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasFormat(MIME_NODE_TYPE):
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasFormat(MIME_NODE_TYPE):
            ntype = bytes(event.mimeData().data(MIME_NODE_TYPE)).decode("utf-8")
            pt = self.mapToScene(event.position().toPoint())
            self.add_node_at(ntype, QPointF(pt.x() - NODE_W / 2, pt.y() - NODE_H / 2))
            event.acceptProposedAction()
        else:
            super().dropEvent(event)
