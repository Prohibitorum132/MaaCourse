"""Versioned layout blueprints (v1 + v2) shared by Studio, Course Editor, and Runtime."""

from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import re

from PIL import Image

DIRECTORY = "chapter_directory"
TABS = "chapter_tabs"
FLOW = "chapter_content_flow"
AUTO = "auto"
CUSTOM_BASE = "custom_base"

CONTENT_TYPES = {"video": "视频", "attachment": "附件（PDF、Word、Excel、PowerPoint）", "embedded": "内嵌课件",
                 "quiz": "测验", "reading": "阅读任务点"}
# Reading probes are opt-in: existing courses keep their unknown task points on the default path.
DEFAULT_CONTENT_TYPES = tuple(kind for kind in CONTENT_TYPES if kind != "reading")
BUILTIN_LAYOUTS = {DIRECTORY: "学习通章节目录", TABS: "标签式正文", FLOW: "无标签正文"}
DEFAULT_LAYOUTS = {"directory": DIRECTORY, "content": TABS}
PREVIEW_ONLY = "该课程仅支持预览。请启用自定义布局运行开关或使用受支持的布局，并填写课程名称。"
LAYOUT_ID = re.compile(r"layout_[a-f0-9]{32}")
CUSTOM_SLOT = re.compile(r"^(?:block|custom):[a-z][a-z0-9_]{1,24}$")
ELEMENT_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$")
MAX_RULES = 12
MAX_ELEMENTS = 32
MAX_TEMPLATE_BYTES = 512 * 1024
MAX_EXTENDS_DEPTH = 8

ELEMENTS = {
    "course_title": "课程标题", "chapter_title": "章节标题", "chapter_row": "章节行",
    "chapter_badge": "章节徽标", "tab": "标签", "video": "视频", "pending": "待完成任务点",
    "done": "已完成任务点", "attachment": "附件", "embedded": "内嵌课件",
    "quiz": "测验", "error": "加载异常", "boundary": "内容块边界", "condition": "完成条件",
    "question_single": "单选题题头", "question_multiple": "多选题题头",
    "question_judge": "判断题题头", "question_blank": "填空题题头",
}
UTILITY_SLOTS = {
    "ignore": "忽略区域",
    "end_marker": "结束标记",
    "top_marker": "顶部标记",
    "scroll_area": "滚动区域",
    "tab_strip": "标签条区域",
    "done_marker": "完成标记",
    "entry": "课程入口",
}
METHODS = {"template": "图片匹配", "text": "文字匹配", "area": "区域标记"}
RELATIONS = {"fixed": "固定位置", "row": "章节同行", "block": "视频任务块"}
V2_RELATIONS = {**RELATIONS, "relative": "相对锚点"}
CONFIG_KIND = re.compile(r"^[a-z][a-z0-9_]{1,15}$")
MAX_CONTENT_RULES = 8

# Engine capability primitives for user-defined Base Layout Blueprints (v2).
PAGE_ROLES = {
    "directory": "章节目录",
    "content": "学习正文",
    "course_list": "课程列表",
    "quiz": "测验表单",
    "viewer": "预览/播放器",
    "overlay": "弹窗/必停页",
    "custom": "自定义页面",
}
TRAVERSAL_MODES = {
    "static": "单屏不滚动",
    "vertical_scroll": "纵向流式滚动",
    "horizontal_tabs": "横向标签 + 子容器滚动",
    "paged": "翻页器（上一页/下一页）",
    "expandable_list": "可折叠层级列表",
}
MATCHER_KINDS = {
    "ui_node": "UI 节点属性",
    "ocr_text": "文字匹配（OCR）",
    "template": "图片匹配",
    "color_badge": "色卡标记",
    "region": "固定/相对区域",
}
COLOR_BADGES = {
    "orange": "橙色任务点",
    "green": "绿色已完成",
    "blue_tab": "蓝色选中标签",
}
ACTION_PRIMITIVES = {
    "builtin:video": "内置视频播放",
    "builtin:quiz": "内置测验答题",
    "builtin:attachment": "内置附件查看",
    "builtin:embedded": "内置课件预览",
    "builtin:reading_probe": "阅读任务点探针",
    "generic:open_and_verify": "点击打开并校验变化",
    "generic:skip_with_reason": "标记跳过（人工交互）",
    "generic:ignore": "忽略元素/遮罩",
}

PRESET_DIR = Path(__file__).resolve().parents[1] / "resource" / "layouts"

_ALLOWED_V2_TOP_KEYS = frozenset({
    "version", "id", "name", "builtin", "role", "base", "extends",
    "entry_guard", "container", "elements", "behaviors", "rules", "package",
})
_ALLOWED_CONTAINER_KEYS = frozenset({
    "traversal", "sub_traversal", "scroll_area", "scroll_lane",
    "tab_strip", "fixed_overlays", "top_markers", "end_markers",
})
_ALLOWED_ELEMENT_KEYS = frozenset({
    "id", "slot", "label", "relation", "matchers", "anchor_id", "offset", "bind_task_marker",
})


def is_valid_slot(slot: str) -> bool:
    if not isinstance(slot, str):
        return False
    return (
        slot in ELEMENTS
        or slot in CONTENT_TYPES
        or slot in UTILITY_SLOTS
        or bool(CUSTOM_SLOT.fullmatch(slot))
    )


def slot_display_name(slot: str) -> str:
    if slot in ELEMENTS:
        return ELEMENTS[slot]
    if slot in CONTENT_TYPES:
        return CONTENT_TYPES[slot]
    if slot in UTILITY_SLOTS:
        return UTILITY_SLOTS[slot]
    if isinstance(slot, str) and ":" in slot:
        return f"自定义 · {slot.split(':', 1)[1]}"
    return str(slot)


def layout_role(document: dict) -> str:
    if document.get("version") == 2 and isinstance(document.get("role"), str):
        return document["role"]
    return "directory" if document.get("base") == DIRECTORY else "content"


def layout_base_mode(document: dict) -> str:
    """Map a v1 or v2 layout onto the runtime container mode (DIRECTORY / TABS / FLOW)."""
    role = layout_role(document)
    if role == "directory":
        return DIRECTORY
    if document.get("version") == 2:
        traversal = (document.get("container") or {}).get("traversal", "vertical_scroll")
        if traversal == "horizontal_tabs":
            return TABS
        return FLOW
    base = document.get("base")
    return base if base in {DIRECTORY, TABS, FLOW} else FLOW


def course_layouts(course):
    if not isinstance(course, dict):
        raise ValueError("课程配置必须为 JSON 对象")
    refs = course.get("layouts", DEFAULT_LAYOUTS)
    if not isinstance(refs, dict) or set(refs) != set(DEFAULT_LAYOUTS):
        raise ValueError("课程布局必须包含目录和正文")
    for key, allowed in (("directory", {DIRECTORY}), ("content", {TABS, FLOW, AUTO})):
        value = refs[key]
        if not isinstance(value, str) or not (value in allowed or LAYOUT_ID.fullmatch(value)):
            raise ValueError("课程布局引用无效")
    aliases = course.get("title_aliases", [])
    if not isinstance(aliases, list) or len(aliases) > 8 or any(
        not isinstance(value, str) or not value.strip() or len(value) > 120 for value in aliases
    ):
        raise ValueError("课程标题别名最多 8 个，每个不超过 120 字")
    return refs


def content_rules(course):
    """Course-declared recognition rules for content kinds without a built-in recognizer."""
    rules = course.get("content_rules", [])
    if not isinstance(rules, list) or len(rules) > MAX_CONTENT_RULES:
        raise ValueError(f"自定义内容规则最多 {MAX_CONTENT_RULES} 条")
    normalized = []
    seen = set()
    for rule in rules:
        if not isinstance(rule, dict) or set(rule) - {"kind", "label", "method", "region", "threshold", "value"}:
            raise ValueError("内容规则只能保存识别属性")
        kind = rule.get("kind")
        if (not isinstance(kind, str) or not CONFIG_KIND.fullmatch(kind) or kind in CONTENT_TYPES
                or kind == "unknown"):
            raise ValueError("内容规则类型需为 2–16 位小写标识，且不能与内置类型重复")
        if kind in seen:
            raise ValueError(f"内容规则类型 {kind} 重复")
        seen.add(kind)
        method = rule.get("method")
        if not isinstance(method, str) or method not in METHODS:
            raise ValueError("内容规则识别方式无效")
        if not valid_region(rule.get("region")) or type(rule.get("threshold")) not in (float, int) \
                or not .5 <= rule["threshold"] <= 1:
            raise ValueError("内容规则搜索区域或阈值无效")
        label = rule.get("label") or kind
        if not isinstance(label, str) or not label.strip() or len(label) > 20:
            raise ValueError("内容规则名称需为 1–20 字")
        value = rule.get("value")
        if method == "text" and (not isinstance(value, str) or not value.strip() or len(value) > 120):
            raise ValueError("请输入 1–120 字的匹配文字")
        if method == "area" and value is not None:
            raise ValueError("区域规则只需框选位置")
        if method == "template":
            decode_template(value)
        normalized.append({"kind": kind, "label": label.strip(), "method": method,
                           "region": list(rule["region"]), "threshold": rule["threshold"], "value": value})
    return normalized


def content_kinds(course):
    return tuple([*CONTENT_TYPES, *(rule["kind"] for rule in content_rules(course))])


def enabled_content(course):
    kinds = content_kinds(course)
    values = course.get("enabled_content", [kind for kind in kinds if kind != "reading"])
    allowed = set(kinds)
    if (not isinstance(values, list) or not values or any(
            not isinstance(value, str) or value not in allowed for value in values)
            or len(set(values)) != len(values)):
        raise ValueError("处理类型必须是非空且不重复的内容类型列表")
    return frozenset(values)


def load_preset_blueprint(layout_id: str) -> dict:
    """Load a system preset v2 blueprint from resource/layouts/, falling back to synthesized v2."""
    if layout_id not in BUILTIN_LAYOUTS:
        raise ValueError(f"未知的内置布局：{layout_id}")
    path = PRESET_DIR / f"{layout_id}.json"
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        return validate_blueprint_v2(doc, check_images=False)
    return upgrade_to_blueprint(builtin_layout(layout_id))


def load_profile(runtime, layout_id, *, check_images=True):
    if isinstance(layout_id, str) and layout_id in BUILTIN_LAYOUTS:
        return builtin_layout(layout_id)
    if not isinstance(layout_id, str) or not LAYOUT_ID.fullmatch(layout_id):
        raise ValueError("布局编号无效")
    runtime = Path(runtime).resolve()
    root = runtime / "layouts"
    path = root / f"{layout_id}.json"
    if not root.resolve().is_relative_to(runtime) or path.is_symlink():
        raise ValueError("布局文件位置无效")
    try:
        limit = 9 * 1024 * 1024
        with path.open("rb") as handle:
            contents = handle.read(limit + 1)
        if len(contents) > limit:
            raise ValueError("布局文件过大")
        doc = validate_layout(json.loads(contents), check_images=check_images)
        if doc["id"] != layout_id:
            raise ValueError("布局编号与文件名不一致")
        return doc
    except (OSError, ValueError, RecursionError) as error:
        raise ValueError(f"无法加载自定义布局 {layout_id}（{error}）") from error


def load_blueprint(runtime, layout_id, *, check_images=False) -> dict:
    """Load any builtin or custom layout and resolve it into a merged v2 blueprint."""
    visited: list[str] = []

    def _resolve(current_id: str) -> dict:
        if current_id in visited:
            raise ValueError(f"布局继承出现循环引用：{' -> '.join([*visited, current_id])}")
        if len(visited) >= MAX_EXTENDS_DEPTH:
            raise ValueError(f"布局继承层级超过上限（{MAX_EXTENDS_DEPTH}）")
        visited.append(current_id)
        if current_id in BUILTIN_LAYOUTS:
            doc = load_preset_blueprint(current_id)
        else:
            if runtime is None:
                raise ValueError(f"无法在无运行目录时加载自定义布局 {current_id}")
            raw = load_profile(runtime, current_id, check_images=check_images)
            doc = upgrade_to_blueprint(raw)
        parent_id = doc.get("extends")
        if not parent_id:
            return deepcopy(doc)
        parent = _resolve(parent_id)
        return merge_blueprints(parent, doc)

    return _resolve(layout_id)


def merge_blueprints(parent: dict, child: dict) -> dict:
    """Merge a child v2 blueprint on top of its resolved parent blueprint."""
    merged = deepcopy(parent)
    for key in ("version", "id", "name", "builtin", "role", "base", "extends", "package"):
        if key in child and child[key] is not None:
            merged[key] = deepcopy(child[key])

    # Guard: child overrides non-empty clauses, otherwise inherits parent guard.
    child_guard = child.get("entry_guard") or {}
    if child_guard.get("all_of") or child_guard.get("any_of"):
        merged["entry_guard"] = {
            "all_of": deepcopy(child_guard.get("all_of", [])),
            "any_of": deepcopy(child_guard.get("any_of", [])),
        }

    # Container: field-level override + append markers/overlays.
    p_cont = dict(merged.get("container") or {})
    c_cont = child.get("container") or {}
    for key in ("traversal", "sub_traversal", "scroll_area", "scroll_lane", "tab_strip"):
        if key in c_cont and c_cont[key] is not None:
            p_cont[key] = deepcopy(c_cont[key])
    for list_key in ("fixed_overlays", "top_markers", "end_markers"):
        if c_cont.get(list_key):
            p_cont[list_key] = [*p_cont.get(list_key, []), *deepcopy(c_cont[list_key])]
    merged["container"] = p_cont

    # Elements: merge by element id (child replaces same id, appends new ids).
    by_id: dict[str, dict] = {el["id"]: deepcopy(el) for el in merged.get("elements", [])}
    order: list[str] = [el["id"] for el in merged.get("elements", [])]
    for el in child.get("elements", []):
        eid = el["id"]
        if eid not in by_id:
            order.append(eid)
        by_id[eid] = deepcopy(el)
    merged["elements"] = [by_id[eid] for eid in order]

    # Behaviors: child overrides by slot.
    behaviors = dict(merged.get("behaviors") or {})
    behaviors.update(deepcopy(child.get("behaviors") or {}))
    merged["behaviors"] = behaviors

    # Keep v1 rules if present on child.
    if child.get("rules"):
        merged["rules"] = [*merged.get("rules", []), *deepcopy(child["rules"])]
    return merged


def upgrade_to_blueprint(document: dict) -> dict:
    """Convert any v1 layout dict (builtin or custom) losslessly into a v2 blueprint."""
    if document.get("version") == 2:
        return deepcopy(document)
    base = document.get("base", FLOW)
    role = "directory" if base == DIRECTORY else "content"
    traversal = {
        DIRECTORY: "expandable_list",
        TABS: "horizontal_tabs",
        FLOW: "vertical_scroll",
    }.get(base, "vertical_scroll")
    is_builtin = document.get("id") in BUILTIN_LAYOUTS
    elements = []
    for idx, rule in enumerate(document.get("rules") or ()):
        method = rule["method"]
        if method == "text":
            matcher = {"matcher": "ocr_text", "region": list(rule["region"]),
                       "value": rule["value"], "threshold": float(rule["threshold"])}
        elif method == "template":
            matcher = {"matcher": "template", "region": list(rule["region"]),
                       "value": rule["value"], "threshold": float(rule["threshold"])}
        else:
            matcher = {"matcher": "region", "region": list(rule["region"])}
        el = {
            "id": f"v1_rule_{idx}",
            "slot": rule["element"],
            "label": ELEMENTS.get(rule["element"], rule["element"]),
            "relation": rule.get("relation", "fixed"),
            "matchers": [matcher],
        }
        if "anchor" in rule:
            el["anchor_id"] = f"v1_rule_{rule['anchor']}"
            el["offset"] = list(rule["offset"])
        elements.append(el)
    return {
        "version": 2,
        "id": document.get("id", "inline"),
        "name": document.get("name", document.get("id", "自定义布局")),
        "builtin": is_builtin,
        "role": role,
        "base": base,
        "extends": None if is_builtin else base,
        "entry_guard": {"all_of": [], "any_of": []},
        "container": {
            "traversal": traversal,
            "fixed_overlays": [],
            "top_markers": [],
            "end_markers": [],
        },
        "elements": elements,
        "behaviors": {},
        "rules": deepcopy(document.get("rules") or []),
    }


def automation_layouts(course, runtime=None):
    """Resolve both directory and content layouts for runtime execution.

    Returns (directory_mode, directory_profile, content_mode, content_profile), or
    (None, None, None, None) when the course is preview-only.
    """
    refs = course_layouts(course)
    enabled_content(course)
    enabled = course.get("run_custom_content_rules", False)
    if type(enabled) is not bool:
        raise ValueError("自定义正文规则运行设置无效")
    full_pipeline = course.get("entry_pipeline_full_course") is True and bool(course.get("entry_pipeline"))

    dir_ref = refs["directory"]
    content_ref = refs["content"]
    dir_mode = dir_ref
    dir_profile = None
    content_mode = content_ref
    content_profile = None

    if dir_ref != DIRECTORY and runtime is not None:
        custom_dir = load_profile(runtime, dir_ref)
        if layout_role(custom_dir) != "directory":
            raise ValueError("目录布局和正文布局不能互换")
        if enabled or full_pipeline:
            dir_mode, dir_profile = DIRECTORY, custom_dir
        else:
            return None, None, None, None

    if content_ref not in {TABS, FLOW, AUTO} and runtime is not None:
        custom_content = load_profile(runtime, content_ref)
        if layout_role(custom_content) == "directory":
            raise ValueError("目录布局和正文布局不能互换")
        if enabled or full_pipeline:
            content_profile = custom_content
            content_mode = layout_base_mode(custom_content)
        else:
            return None, None, None, None

    if dir_mode != DIRECTORY or content_mode not in {TABS, FLOW, AUTO}:
        return None, None, None, None

    name = course.get("name")
    has_name = isinstance(name, str) and bool(name.strip())
    has_templates = bool((course.get("entry") or {}).get("template") and (course.get("title") or {}).get("template"))
    if not has_name and ("name" in course or not has_templates):
        return None, None, None, None
    return dir_mode, dir_profile, content_mode, content_profile


def automation_layout(course, runtime=None):
    _dir_mode, _dir_profile, content_mode, content_profile = automation_layouts(course, runtime)
    return content_mode, content_profile


def preview_only(course, runtime=None):
    return automation_layout(course, runtime)[0] is None


def builtin_layout(layout_id):
    return {"version": 1, "id": layout_id, "base": layout_id, "name": BUILTIN_LAYOUTS[layout_id], "rules": []}


def decode_template(encoded):
    if not isinstance(encoded, str) or len(encoded) > (MAX_TEMPLATE_BYTES + 2) // 3 * 4:
        raise ValueError("规则图片过大")
    try:
        data = b64decode(encoded, validate=True)
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if len(data) > MAX_TEMPLATE_BYTES or min(image.size) < 3 or max(image.size) > 512:
                raise ValueError("规则图片尺寸须为 3–512 像素")
            return image.convert("RGB")
    except (Base64Error, OSError, Image.DecompressionBombError) as error:
        raise ValueError("规则图片不是有效的 PNG") from error


def encode_template(image):
    if min(image.size) < 3 or max(image.size) > 512:
        raise ValueError("请让模板框的宽和高介于 3–512 像素，优先框选稳定的小元素")
    data = BytesIO()
    image.convert("RGB").save(data, format="PNG")
    if data.tell() > MAX_TEMPLATE_BYTES:
        raise ValueError("规则图片过大，请缩小模板框")
    return b64encode(data.getvalue()).decode("ascii")


def valid_region(region):
    if (not isinstance(region, list) or len(region) != 4
            or any(type(value) not in (float, int) or not 0 <= value <= 1 for value in region)):
        return False
    x, y, width, height = region
    return width > 0 and height > 0 and x + width <= 1.000001 and y + height <= 1.000001


def _valid_offset(offset) -> bool:
    return (
        isinstance(offset, list) and len(offset) == 4
        and all(type(v) in (int, float) and -1 <= v <= 1 for v in offset)
        and offset[2] > 0 and offset[3] > 0
    )


def validate_matcher(spec: dict, *, check_images: bool = True) -> dict:
    if not isinstance(spec, dict):
        raise ValueError("匹配规则必须为 JSON 对象")
    kind = spec.get("matcher")
    if not isinstance(kind, str) or kind not in MATCHER_KINDS:
        raise ValueError(f"不支持的匹配器类型：{kind!r}")
    if kind == "ui_node":
        allowed = {"matcher", "resource_id", "resource_id_suffix", "resource_id_prefix", "class_name", "class_contains",
                   "text", "text_contains", "text_regex", "wildcard", "web", "clickable", "scrollable", "visible_only", "region", "name"}
        if set(spec) - allowed:
            raise ValueError("UI 节点匹配器包含不支持的字段")
        if "region" in spec and spec["region"] is not None and not valid_region(spec["region"]):
            raise ValueError("UI 节点匹配器区域无效")
        if "text_regex" in spec and spec["text_regex"] is not None:
            if not isinstance(spec["text_regex"], str) or not spec["text_regex"].strip() or len(spec["text_regex"]) > 160:
                raise ValueError("UI 节点正则无效")
            try:
                re.compile(spec["text_regex"])
            except re.error as error:
                raise ValueError(f"UI 节点正则语法错误：{error}") from error
        for bk in ("web", "clickable", "scrollable", "visible_only"):
            if bk in spec and spec[bk] is not None and type(spec[bk]) is not bool:
                raise ValueError(f"UI 节点字段 {bk} 必须为布尔值")
        for sk in ("resource_id", "resource_id_suffix", "resource_id_prefix", "class_name", "class_contains",
                   "text", "text_contains", "wildcard", "name"):
            if sk in spec and spec[sk] is not None and (not isinstance(spec[sk], str) or len(spec[sk]) > 160):
                raise ValueError(f"UI 节点字段 {sk} 无效")
        selectors = ("resource_id", "resource_id_suffix", "resource_id_prefix", "class_name", "class_contains",
                     "text", "text_contains", "text_regex", "wildcard", "scrollable", "clickable")
        if not any(spec.get(k) is not None for k in selectors):
            raise ValueError("UI 节点匹配器至少需要一个节点筛选条件")
    elif kind == "ocr_text":
        allowed = {"matcher", "region", "value", "regex", "wildcard", "exact", "threshold", "name"}
        if set(spec) - allowed:
            raise ValueError("文字匹配器包含不支持的字段")
        if not valid_region(spec.get("region", [0, 0, 1, 1])):
            raise ValueError("文字匹配器搜索区域无效")
        thr = spec.get("threshold", 0.80)
        if type(thr) not in (int, float) or not 0.5 <= thr <= 1.0:
            raise ValueError("文字匹配器阈值须在 0.5–1.0 之间")
        val, rx, wc = spec.get("value"), spec.get("regex"), spec.get("wildcard")
        if val is None and rx is None and wc is None:
            raise ValueError("文字匹配器必须提供匹配文字、通配符或正则")
        if val is not None and (not isinstance(val, str) or not val.strip() or len(val) > 120):
            raise ValueError("匹配文字须为 1–120 字")
        if wc is not None and (not isinstance(wc, str) or not wc.strip() or len(wc) > 120):
            raise ValueError("通配符须为 1–120 字")
        if rx is not None:
            if not isinstance(rx, str) or not rx.strip() or len(rx) > 160:
                raise ValueError("文字匹配正则无效")
            try:
                re.compile(rx)
            except re.error as error:
                raise ValueError(f"文字匹配正则语法错误：{error}") from error
        if "exact" in spec and type(spec["exact"]) is not bool:
            raise ValueError("exact 必须为布尔值")
    elif kind == "template":
        allowed = {"matcher", "region", "value", "sample", "threshold", "name"}
        if set(spec) - allowed:
            raise ValueError("图片匹配器包含不支持的字段")
        if not valid_region(spec.get("region", [0, 0, 1, 1])):
            raise ValueError("图片匹配器搜索区域无效")
        thr = spec.get("threshold", 0.88)
        if type(thr) not in (int, float) or not 0.5 <= thr <= 1.0:
            raise ValueError("图片匹配器阈值须在 0.5–1.0 之间")
        if "value" in spec and spec["value"] is not None:
            if check_images:
                decode_template(spec["value"])
        elif "sample" in spec and isinstance(spec["sample"], str) and spec["sample"].endswith(".png"):
            if "\\" in spec["sample"] or ".." in spec["sample"] or ":" in spec["sample"]:
                raise ValueError("图片样本路径无效")
        else:
            raise ValueError("图片匹配器必须提供内嵌样本或有效样本路径")
    elif kind == "color_badge":
        allowed = {"matcher", "color", "region", "min_pixels", "name"}
        if set(spec) - allowed:
            raise ValueError("色卡匹配器包含不支持的字段")
        if spec.get("color") not in COLOR_BADGES:
            raise ValueError("色卡类型无效")
        if not valid_region(spec.get("region", [0, 0, 1, 1])):
            raise ValueError("色卡搜索区域无效")
        if "min_pixels" in spec and (type(spec["min_pixels"]) is not int or not 1 <= spec["min_pixels"] <= 50000):
            raise ValueError("色卡最小像素数无效")
    elif kind == "region":
        allowed = {"matcher", "region", "name"}
        if set(spec) - allowed:
            raise ValueError("区域标记包含不支持的字段")
        if not valid_region(spec.get("region")):
            raise ValueError("区域标记范围无效")
    return spec


def validate_blueprint_v2(document: dict, *, check_images: bool = True) -> dict:
    if not isinstance(document, dict) or type(document.get("version")) is not int or document["version"] != 2:
        raise ValueError("不支持的布局蓝图版本")
    unknown = set(document) - _ALLOWED_V2_TOP_KEYS
    if unknown:
        raise ValueError(f"布局蓝图包含不支持的字段：{', '.join(sorted(unknown))}")
    layout_id = document.get("id")
    if not isinstance(layout_id, str) or not (layout_id in BUILTIN_LAYOUTS or LAYOUT_ID.fullmatch(layout_id)):
        raise ValueError("布局编号无效")
    name = document.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 60:
        raise ValueError("布局名称需为 1–60 字")
    role = document.get("role")
    if not isinstance(role, str) or role not in PAGE_ROLES:
        raise ValueError("页面角色无效")
    extends = document.get("extends")
    if extends is not None:
        if not isinstance(extends, str) or extends == layout_id or not (
            extends in BUILTIN_LAYOUTS or LAYOUT_ID.fullmatch(extends)
        ):
            raise ValueError("继承的父布局编号无效")
    if "builtin" in document and type(document["builtin"]) is not bool:
        raise ValueError("builtin 字段必须为布尔值")
    if "package" in document and document["package"] is not None:
        pkg = document["package"]
        if not isinstance(pkg, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.]*", pkg) or len(pkg) > 100:
            raise ValueError("目标应用包名无效")

    # Entry guard
    guard = document.get("entry_guard", {})
    if not isinstance(guard, dict) or set(guard) - {"all_of", "any_of"}:
        raise ValueError("entry_guard 只能包含 all_of 和 any_of")
    for clause in ("all_of", "any_of"):
        items = guard.get(clause, [])
        if not isinstance(items, list) or len(items) > 12:
            raise ValueError(f"entry_guard.{clause} 最多 12 条")
        for item in items:
            validate_matcher(item, check_images=check_images)

    # Container
    container = document.get("container")
    if not isinstance(container, dict) or set(container) - _ALLOWED_CONTAINER_KEYS:
        raise ValueError("container 配置包含不支持的字段")
    traversal = container.get("traversal", "vertical_scroll")
    if not isinstance(traversal, str) or traversal not in TRAVERSAL_MODES:
        raise ValueError("容器遍历模式无效")
    if "sub_traversal" in container and container["sub_traversal"] is not None:
        if container["sub_traversal"] not in TRAVERSAL_MODES:
            raise ValueError("子容器遍历模式无效")
    for rkey in ("scroll_area", "tab_strip"):
        if rkey in container and container[rkey] is not None and not valid_region(container[rkey]):
            raise ValueError(f"container.{rkey} 区域无效")
    if "scroll_lane" in container and container["scroll_lane"] is not None:
        lane = container["scroll_lane"]
        if type(lane) not in (int, float) or not 0.0 <= float(lane) <= 1.0:
            raise ValueError("container.scroll_lane 须在 0–1 之间")
    for lkey in ("fixed_overlays", "top_markers", "end_markers"):
        items = container.get(lkey, [])
        if not isinstance(items, list) or len(items) > 12:
            raise ValueError(f"container.{lkey} 最多 12 条")
        for item in items:
            validate_matcher(item, check_images=check_images)

    # Elements
    elements = document.get("elements", [])
    if not isinstance(elements, list) or len(elements) > MAX_ELEMENTS:
        raise ValueError(f"布局蓝图最多包含 {MAX_ELEMENTS} 个元素规则")
    seen_ids: dict[str, dict] = {}
    for el in elements:
        if not isinstance(el, dict) or set(el) - _ALLOWED_ELEMENT_KEYS:
            raise ValueError("元素规则包含不支持的字段")
        eid = el.get("id")
        if not isinstance(eid, str) or not ELEMENT_ID.fullmatch(eid) or eid in seen_ids:
            raise ValueError(f"元素规则编号无效或重复：{eid!r}")
        slot = el.get("slot")
        if not is_valid_slot(slot):
            raise ValueError(f"元素槽位无效：{slot!r}")
        label = el.get("label", slot_display_name(slot))
        if not isinstance(label, str) or not label.strip() or len(label) > 40:
            raise ValueError("元素名称需为 1–40 字")
        relation = el.get("relation", "fixed")
        if relation not in V2_RELATIONS:
            raise ValueError("元素位置关系无效")
        matchers = el.get("matchers")
        if not isinstance(matchers, list) or not 1 <= len(matchers) <= 6:
            raise ValueError(f"元素 {eid} 需配置 1–6 条匹配器")
        for m in matchers:
            validate_matcher(m, check_images=check_images)
        if "anchor_id" in el or "offset" in el:
            anchor_id, offset = el.get("anchor_id"), el.get("offset")
            if not isinstance(anchor_id, str) or anchor_id not in seen_ids:
                raise ValueError("锚点必须引用前面定义的元素规则，不能引用自身或形成循环")
            if all(m.get("matcher") == "region" for m in seen_ids[anchor_id]["matchers"]):
                raise ValueError("锚点元素不能仅由手动区域构成")
            if not _valid_offset(offset):
                raise ValueError("锚点偏移须为四个比例值，宽和高必须大于零")
        if "bind_task_marker" in el and el["bind_task_marker"] is not None:
            if not isinstance(el["bind_task_marker"], (bool, str)):
                raise ValueError("bind_task_marker 必须为布尔值或定位策略名")
        seen_ids[eid] = el

    # Behaviors
    behaviors = document.get("behaviors", {})
    if not isinstance(behaviors, dict) or len(behaviors) > MAX_ELEMENTS:
        raise ValueError("behaviors 必须为 JSON 对象")
    for slot, spec in behaviors.items():
        if not is_valid_slot(slot):
            raise ValueError(f"动作绑定的槽位无效：{slot!r}")
        if not isinstance(spec, dict) or set(spec) - {"action", "params"}:
            raise ValueError("动作绑定只能包含 action 和 params")
        action = spec.get("action")
        if not isinstance(action, str) or action not in ACTION_PRIMITIVES:
            raise ValueError(f"不支持的动作原语：{action!r}")
        params = spec.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("动作参数必须为 JSON 对象")

    # Optional derived `base` field for backward compatibility with v1 consumers.
    if "base" in document and document["base"] is not None:
        if document["base"] not in ({*BUILTIN_LAYOUTS, CUSTOM_BASE}):
            raise ValueError("base 字段无效")
    return document


def validate_layout(document, *, check_images=True):
    if not isinstance(document, dict) or type(document.get("version")) is not int:
        raise ValueError("不支持的布局版本")
    if document["version"] == 2:
        return validate_blueprint_v2(document, check_images=check_images)
    if document["version"] != 1:
        raise ValueError("不支持的布局版本")
    if set(document) != {"version", "id", "base", "name", "rules"}:
        raise ValueError("布局只能包含版本、编号、名称、基础布局和识别规则")
    layout_id, base, name, rules = (document.get(key) for key in ("id", "base", "name", "rules"))
    if not isinstance(base, str) or base not in BUILTIN_LAYOUTS or not isinstance(layout_id, str):
        raise ValueError("布局类型无效")
    if layout_id != base and not LAYOUT_ID.fullmatch(layout_id):
        raise ValueError("布局编号无效")
    if not isinstance(name, str) or not name.strip() or len(name) > 60:
        raise ValueError("布局名称需为 1–60 字")
    if not isinstance(rules, list) or len(rules) > MAX_RULES or (layout_id == base and rules):
        raise ValueError(f"自定义布局最多可添加 {MAX_RULES} 条规则")
    for index, rule in enumerate(rules):
        if not isinstance(rule, dict) or set(rule) - {"element", "method", "region", "threshold", "value", "relation", "anchor", "offset"}:
            raise ValueError("布局规则只能保存识别属性")
        if "anchor" in rule or "offset" in rule:
            anchor, offset = rule.get("anchor"), rule.get("offset")
            if type(anchor) is not int or not 0 <= anchor < index:
                raise ValueError("锚点必须引用前面的规则，不能引用自身或形成循环")
            if rules[anchor]["method"] == "area":
                raise ValueError("锚点必须使用文字或图片识别，不能是手动区域")
            if not _valid_offset(offset):
                raise ValueError("锚点偏移须为四个比例值，宽和高必须大于零")
        for key, options in (("element", ELEMENTS), ("method", METHODS), ("relation", RELATIONS)):
            if not isinstance(rule.get(key), str) or rule[key] not in options:
                raise ValueError("布局规则类型无效")
        if ((rule["relation"] == "row" and rule["element"] != "chapter_badge")
                or (rule["relation"] == "block" and rule["element"] not in {"pending", "done"})):
            raise ValueError("同行用于章节徽标，同内容块用于视频任务点")
        threshold = rule.get("threshold")
        if not valid_region(rule.get("region")) or type(threshold) not in (float, int) or not .5 <= threshold <= 1:
            raise ValueError("规则搜索区域或阈值无效")
        value = rule.get("value")
        if rule["method"] == "text" and (not isinstance(value, str) or not value.strip() or len(value) > 120):
            raise ValueError("请输入 1–120 字的匹配文字")
        if rule["method"] == "area" and value is not None:
            raise ValueError("区域标记只需框选位置")
        if rule["method"] == "template" and check_images:
            decode_template(value)
    return document


def make_blueprint_v2(
    *,
    layout_id: str,
    name: str,
    role: str,
    traversal: str = "vertical_scroll",
    extends: str | None = None,
    entry_guard: dict | None = None,
    container: dict | None = None,
    elements: list | None = None,
    behaviors: dict | None = None,
    package: str | None = None,
) -> dict:
    """Construct and validate a fresh user-defined v2 Base Layout Blueprint."""
    base = DIRECTORY if role == "directory" else (TABS if traversal == "horizontal_tabs" else FLOW)
    cont = {
        "traversal": traversal,
        "fixed_overlays": [],
        "top_markers": [],
        "end_markers": [],
        **(container or {}),
    }
    doc = {
        "version": 2,
        "id": layout_id,
        "name": name.strip(),
        "builtin": False,
        "role": role,
        "base": base,
        "extends": extends,
        "entry_guard": entry_guard if entry_guard is not None else {"all_of": [], "any_of": []},
        "container": cont,
        "elements": list(elements or []),
        "behaviors": dict(behaviors or {}),
    }
    if package:
        doc["package"] = package
    return validate_blueprint_v2(doc, check_images=True)
