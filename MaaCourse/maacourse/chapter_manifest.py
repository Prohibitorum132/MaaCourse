"""UI facts for comparison; observed nodes do not prove full chapter coverage."""
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import re

from .ui_tree import normalize_text

QUESTION = re.compile(r"^(\d{1,3})\s*[.．、]?\s*[\[【](单选题|多选题|判断题|填空题|简答题|单选|多选|判断|填空|简答)[\]】]\s*(.*)")
OPTION = re.compile(r"^([A-H])\s*[.．、:：]?\s+(.+)|^([A-H])[.．、:：](.+)")
BLANK_LABEL = re.compile(r"^第\s*(\d{1,2})\s*空\s*[:：]?$")
ATTACHMENT = re.compile(r"\.(?:pdf|docx?|pptx?|xlsx?|zip)(?:\s|$)", re.I)
IMAGE = re.compile(r"\.(?:png|jpe?g|gif|webp)(?:\s|$)", re.I)

_KIND_NORMALIZE = {
    "单选": "单选题", "单选题": "单选题",
    "多选": "多选题", "多选题": "多选题",
    "判断": "判断题", "判断题": "判断题",
    "填空": "填空题", "填空题": "填空题",
    "简答": "简答题", "简答题": "简答题",
}


@dataclass(frozen=True)
class ManifestItem:
    identity: str
    kind: str
    label: str
    node: int
    state: str
    visible: bool
    task: int | None


@dataclass(frozen=True)
class TreeQuestion:
    identity: str
    number: int
    kind: str
    text: str
    options: tuple[str, ...]
    nodes: tuple[int, ...]
    has_image: bool
    quiz: int
    option_nodes: tuple[tuple[str, int], ...] = ()
    blank_nodes: tuple[tuple[int, int], ...] = ()
    heading: str = ""


@dataclass(frozen=True)
class DirectoryEntry:
    number: str
    title: str
    pending: int | None
    node: int
    visible: bool


@dataclass(frozen=True)
class ChapterManifest:
    scope: str
    snapshot: str
    status: str
    items: tuple[ManifestItem, ...]
    questions: tuple[TreeQuestion, ...]
    task_points: int
    completed_markers: int
    pending_labels: int
    notes: tuple[str, ...]
    directory: tuple[DirectoryEntry, ...] = ()

    def to_dict(self):
        return asdict(self)

    def compare(self, visual):
        ui = Counter(item.kind for item in self.items)
        vision = Counter(row["kind"] if isinstance(row, dict) else row.kind for row in visual)
        return {"source": "uiautomator", "scope": self.scope, "status": self.status,
                "task_points": self.task_points, "completed_markers": self.completed_markers,
                "question_count": len(self.questions), "notes": list(self.notes),
                "counts": [{"kind": kind, "ui": ui[kind], "vision": vision[kind], "delta": ui[kind] - vision[kind]}
                           for kind in sorted(ui.keys() | vision.keys())],
                "coverage_proven": False}


def _identity(*parts):
    return sha256("\x1f".join(map(str, parts)).encode("utf-8")).hexdigest()[:24]


def _is_blank_editor_node(node) -> bool:
    if not node.web:
        return False
    rid = node.resource_id or ""
    if "ananas-editor-answer" in rid or "ans-inner-editor" in rid:
        return True
    return "EditText" in node.class_name


def semantic_nodes(snapshot, package):
    for node in snapshot.nodes:
        if node.package != package:
            continue
        if not node.label and "Image" not in node.class_name and not _is_blank_editor_node(node):
            continue
        # Android may repeat one accessible label on an ancestor and child.
        parent = node.parent
        duplicate = False
        while parent is not None:
            ancestor = snapshot.nodes[parent]
            if node.label and ancestor.label == node.label and ancestor.bounds == node.bounds:
                duplicate = True
                break
            parent = ancestor.parent
        if not duplicate:
            yield node


def directory_entries(snapshot, package):
    """Read stable native IDs only; never infer badge counts from arbitrary text."""
    entries = []
    for node in snapshot.nodes:
        if node.package != package or not node.resource_id.endswith(":id/tv_sub_index"):
            continue
        if not re.fullmatch(r"\d+(?:\.\d+)*", node.label):
            continue
        parent = node.parent
        while parent is not None and not snapshot.nodes[parent].clickable:
            parent = snapshot.nodes[parent].parent
        if parent is None:
            continue
        descendants = []
        for candidate in snapshot.nodes[parent + 1:]:
            ancestor = candidate.parent
            while ancestor is not None and ancestor != parent:
                ancestor = snapshot.nodes[ancestor].parent
            if ancestor == parent:
                descendants.append(candidate)
            else:
                break  # Flat nodes are in preorder: the row's subtree has ended.
        # A clickable ancestor spanning multiple rows is not a verified row.
        if sum(n.resource_id.endswith(":id/tv_sub_index") for n in descendants) != 1:
            continue
        badges = [n.label for n in descendants if n.resource_id.endswith(":id/tv_icon") and n.label.isdecimal()]
        titles = [n.label for n in descendants if n.label and n.index != node.index
                  and not n.resource_id.endswith(":id/tv_icon")]
        entries.append(DirectoryEntry(node.label, " ".join(titles), int(badges[0]) if len(badges) == 1 else None,
                                      parent, snapshot.nodes[parent].visible))
    return tuple(entries)


def build_manifest(snapshot, *, package="com.chaoxing.mobile"):
    items, questions, notes = [], [], []
    nodes = list(semantic_nodes(snapshot, package))
    task = None
    task_points = completed = pending = 0
    states = {}
    occurrences = Counter()
    quiz = 0
    current = None
    quiz_heading = ""
    expecting_heading = False

    def finish_question():
        if current:
            number, kind, fragments, options, indexes, image, quiz_id, opt_nodes, blank_map, heading = current
            text = normalize_text(" ".join(fragments))
            blanks_sorted = tuple(sorted(blank_map.items()))
            questions.append(TreeQuestion(
                _identity(snapshot.scope, quiz_id, number, kind, text, *options),
                number, kind, text, tuple(options), tuple(indexes), image, quiz_id,
                tuple(opt_nodes), blanks_sorted, heading,
            ))

    for node in nodes:
        label = node.label
        if label in {"任务点", "任务点已完成"}:
            finish_question(); current = None
            expecting_heading = False
            task = task_points
            task_points += 1
            states[task] = "done" if label == "任务点已完成" else "unknown"
            completed += label == "任务点已完成"
        if label == "待完成":
            pending += 1
            if task is not None:
                states[task] = "pending"
            continue
        kind = None
        if node.web and label == "播放" and node.clickable:
            kind = "video"
        elif node.web and label == "章节测验":
            finish_question(); current = None
            kind = "quiz"
            quiz += 1
            quiz_heading = ""
            expecting_heading = True
        elif node.web and ATTACHMENT.search(label):
            kind = "attachment"
        elif node.web and ("Image" in node.class_name or IMAGE.search(label)):
            kind = "image"
        if kind and not (kind == "image" and current):
            item_label = label or "图片（无文本）"
            occurrences[(kind, item_label)] += 1
            items.append(ManifestItem(_identity(snapshot.scope, kind, item_label, occurrences[(kind, item_label)]),
                                     kind, item_label, node.index, "unknown", node.visible, task))
        if expecting_heading and node.web and label and label not in {"章节测验", "待完成", "已完成", "由此作答"}:
            if not QUESTION.match(label):
                quiz_heading = label
            expecting_heading = False
        header = QUESTION.match(label) if node.web else None
        if header:
            finish_question()
            expecting_heading = False
            q_kind = _KIND_NORMALIZE.get(header[2], header[2])
            current = [int(header[1]), q_kind, [header[3]], [], [node.index], False, quiz, [], {}, quiz_heading]
        elif current:
            if label in {"提交", "保存", "由此作答", "章节测验", "任务点", "任务点已完成"}:
                finish_question(); current = None
            elif kind == "image":
                current[5] = True
                current[4].append(node.index)
            elif current[1] == "填空题":
                blank_m = BLANK_LABEL.match(label)
                if blank_m:
                    b_idx = int(blank_m[1])
                    current[8].setdefault(b_idx, node.index)
                elif _is_blank_editor_node(node):
                    # Bind editor box to the most recent 第N空 label, or next sequential blank index.
                    b_idx = max(current[8]) if current[8] else 1
                    # Prefer explicit ananas-editor-answer over ans-inner-editor if already bound to one.
                    existing_idx = current[8].get(b_idx)
                    if existing_idx is None or "ananas-editor-answer" not in snapshot.nodes[existing_idx].resource_id:
                        current[8][b_idx] = node.index
                elif label and not current[8]:
                    current[2].append(label)
                current[4].append(node.index)
            elif not label:
                continue
            else:
                option = OPTION.match(label)
                bare_letter = re.fullmatch(r"([A-H])", label)
                if option:
                    letter = (option[1] or option[3]).upper()
                    current[3].append(label)
                    current[7].append((letter, node.index))
                elif bare_letter:
                    letter = bare_letter[1].upper()
                    current[3].append(letter)
                    current[7].append((letter, node.index))
                elif not current[3]:
                    current[2].append(label)
                else:
                    current[3][-1] += " " + label
                current[4].append(node.index)
    finish_question()
    # State binding is deliberately conservative for mixed media in one task group.
    counts = Counter(item.task for item in items if item.task is not None)
    from dataclasses import replace
    items = [replace(item, state=states.get(item.task, "unknown") if counts[item.task] == 1 else "unknown") for item in items]
    notes.append("节点清单仅表示本次暴露的内容；不证明全章完整，也不代表已完成。")
    if any(not item.visible for item in items):
        notes.append("屏外节点只参与清单；点击前必须滚入视口并重新读取坐标。")
    if any(item.kind == "image" for item in items):
        notes.append("Image 节点不包含图片内文字、公式或背景，需视觉核对。")
    if any(count > 1 for count in occurrences.values()):
        notes.append("重复内容暂按同名出现顺序区分，顺序变化后须重新核对身份。")
    return ChapterManifest(snapshot.scope, snapshot.fingerprint, snapshot.status, tuple(items), tuple(questions),
                           task_points, completed, pending, tuple(notes), directory_entries(snapshot, package))
