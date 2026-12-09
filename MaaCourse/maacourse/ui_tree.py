"""Bounded Android accessibility snapshots. This is not a WebView DOM API."""
from dataclasses import dataclass
from hashlib import sha256
from html import unescape
import re
from time import monotonic, sleep
import unicodedata
from xml.etree import ElementTree

from .control import Cancelled, CourseError

MAX_XML_BYTES = 4 * 1024 * 1024
MAX_NODES = 20000


def normalize_text(value):
    return " ".join(unicodedata.normalize("NFKC", unescape(value or "")).split())


@dataclass(frozen=True)
class UINode:
    index: int
    parent: int | None
    text: str
    description: str
    resource_id: str
    class_name: str
    package: str
    bounds: tuple[int, int, int, int]
    clickable: bool
    enabled: bool
    scrollable: bool
    checked: bool
    selected: bool
    web: bool

    @property
    def label(self):
        return self.text or self.description

    @property
    def visible(self):
        x1, y1, x2, y2 = self.bounds
        return x2 > x1 >= 0 and y2 > y1 >= 0


@dataclass(frozen=True)
class UISnapshot:
    nodes: tuple[UINode, ...]
    size: tuple[int, int] | None
    rotation: int
    captured_at: float
    scope: str
    fingerprint: str
    status: str
    xml: str

    def select(self, *, text=None, resource_id=None, class_name=None, visible=False, package=None):
        return tuple(n for n in self.nodes
                     if (text is None or n.label == normalize_text(text))
                     and (resource_id is None or n.resource_id == resource_id)
                     and (class_name is None or n.class_name == class_name)
                     and (package is None or n.package == package)
                     and (not visible or n.visible))

    def box(self, node, frame_size):
        """Scale only proven display geometry; zero/offscreen bounds never locate."""
        if not self.size or not node.visible or not 0 <= node.index < len(self.nodes):
            return None
        if self.nodes[node.index] != node:
            return None
        w, h = self.size
        fw, fh = frame_size
        if min(w, h, fw, fh) <= 0 or abs((w / h) / (fw / fh) - 1) > .02:
            return None
        left, top, right, bottom = node.bounds
        left, top = max(0, left), max(0, top)
        right, bottom = min(w, right), min(h, bottom)
        if right <= left or bottom <= top:
            return None
        x, y = round(left * fw / w), round(top * fh / h)
        bw, bh = round(right * fw / w) - x, round(bottom * fh / h) - y
        return (x, y, bw, bh) if bw > 0 and bh > 0 else None


def parse_ui_tree(xml, *, size=None, scope="", package="com.chaoxing.mobile", now=None):
    raw = xml.encode("utf-8") if isinstance(xml, str) else xml
    if len(raw) > MAX_XML_BYTES or b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise ValueError("UI 节点 XML 过大或包含不支持的声明")
    try:
        root = ElementTree.fromstring(raw)
    except ElementTree.ParseError as error:
        raise ValueError("UI 节点 XML 不完整") from error
    if root.tag != "hierarchy":
        raise ValueError("不是 UIAutomator hierarchy 文件")
    rotation = root.get("rotation", "0")
    if rotation not in {"0", "1", "2", "3"}:
        raise ValueError("UI 节点旋转信息无效")
    nodes = []
    pending = [(child, None, False, "", 0) for child in reversed(list(root))]
    while pending:
        element, parent, web, inherited_package, depth = pending.pop()
        if element.tag != "node":
            continue
        if len(nodes) >= MAX_NODES:
            raise ValueError("UI 节点数量超出限制")
        if depth > 128:
            raise ValueError("UI 节点嵌套过深")
        attr = element.attrib
        cls = attr.get("class", "")
        web = web or "WebView" in cls
        owner = attr.get("package") or inherited_package
        match = re.fullmatch(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]", attr.get("bounds", ""))
        bounds = tuple(map(int, match.groups())) if match else (0, 0, 0, 0)
        index = len(nodes)
        nodes.append(UINode(index, parent, normalize_text(attr.get("text")), normalize_text(attr.get("content-desc")),
                            attr.get("resource-id", ""), cls, owner, bounds,
                            attr.get("clickable") == "true", attr.get("enabled", "true") == "true",
                            attr.get("scrollable") == "true", attr.get("checked") == "true",
                            attr.get("selected") == "true", web))
        pending.extend((child, index, web, owner, depth + 1) for child in reversed(list(element)))
    owned = [n for n in nodes if n.package == package]
    web_nodes = [n for n in owned if n.web]
    status = "wrong_package" if not owned else "empty_webview" if web_nodes and not any(
        n.label and "WebView" not in n.class_name for n in web_nodes) else "available"
    return UISnapshot(tuple(nodes), size, int(rotation), monotonic() if now is None else now,
                      scope, sha256(raw).hexdigest(), status, raw.decode("utf-8"))


class UITreeProvider:
    def __init__(self, read, *, pause=sleep, clock=monotonic, package="com.chaoxing.mobile", ttl=3):
        self.read, self.pause, self.clock = read, pause, clock
        self.package, self.ttl = package, ttl
        self.cached = None
        self.last_error = ""

    def invalidate(self):
        self.cached = None

    def snapshot(self, scope, *, force=False):
        if not force and self.cached and self.cached.scope == scope and self.clock() - self.cached.captured_at <= self.ttl:
            return self.cached
        self.invalidate()
        self.last_error = ""
        for attempt in range(2):
            try:
                xml, size = self.read()
                snapshot = parse_ui_tree(xml, size=size, scope=scope, package=self.package, now=self.clock())
                if snapshot.status == "available":
                    self.cached = snapshot
                    return snapshot
                self.last_error = snapshot.status
                if snapshot.status == "wrong_package":
                    return None
            except Cancelled:
                raise
            except CourseError as error:
                if getattr(error, "category", None) in {"adb_disconnected", "hard_stop"}:
                    raise
                self.last_error = str(error)
            except (ValueError, OSError) as error:
                self.last_error = str(error)
            if attempt == 0:
                self.pause(1)
        return None

    def locate(self, scope, selector, frame_size):
        """Refresh before obtaining a coordinate; ambiguous matches are rejected."""
        snapshot = self.snapshot(scope, force=True)
        if snapshot is None:
            return None
        nodes = snapshot.select(**selector, visible=True, package=self.package)
        nodes = [n for n in nodes if n.enabled and n.clickable]
        return snapshot.box(nodes[0], frame_size) if len(nodes) == 1 else None
