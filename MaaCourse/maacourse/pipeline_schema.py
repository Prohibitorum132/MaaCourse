"""Declarative visual pipeline graph schema (MaaPipelineEditor-style) for MaaCourse.

Graphs remain strictly declarative JSON: nodes describe recognition matchers, basic
device gestures, control flow, and built-in high-level skills (video/PDF/quiz) without
ever storing or executing arbitrary code.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from uuid import uuid4

from .layouts import COLOR_BADGES, decode_template, valid_region

PIPELINE_ID = re.compile(r"pipeline_[a-f0-9]{32}")
NODE_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$")
MAX_NODES = 120
MAX_EDGES = 300
MAX_GROUPS = 30
GROUP_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$")
HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")

GROUP_COLORS = {
    "#2563EB": "蓝色",
    "#0D9488": "青绿",
    "#7C3AED": "紫色",
    "#D97706": "橙黄",
    "#E11D48": "玫红",
    "#475569": "深灰",
}

BUILTIN_PIPELINES = {
    "chaoxing_enter_course": "学习通进入课程流程",
    "chaoxing_standard_flow": "学习通标准正文流",
    "chaoxing_tabs_flow": "标签式正文流",
    "chaoxing_media_fast": "纯视频与 PDF 速通流",
}

NODE_CATEGORIES = {
    "control": ("流程控制", "#D97706"),
    "locate": ("定位识别", "#2563EB"),
    "action": ("基础动作", "#0D9488"),
    "skill": ("高阶能力积木", "#7C3AED"),
    "stage": ("可组合能力步骤", "#6D28D9"),
    "workbench": ("工作台", "#0369A1"),
    "external": ("外部与子流程", "#0284C7"),
}

def _stage(title, description, params=None, *, category="stage"):
    return {
        "title": title, "description": description, "category": category,
        "has_in": True, "has_next": True, "has_error": True,
        "default_params": params or {},
    }


NODE_TYPES: dict[str, dict] = {
    # ── Control ──────────────────────────────────────────────────────────
    "start": {
        "title": "开始",
        "category": "control",
        "description": "流程执行起点（每张图仅一个）。",
        "has_in": False,
        "has_next": True,
        "has_error": False,
        "default_params": {},
    },
    "end": {
        "title": "结束",
        "category": "control",
        "description": "流程正常完成并退出。",
        "has_in": True,
        "has_next": False,
        "has_error": False,
        "default_params": {"message": "自定义流程执行完成", "course_complete": False},
    },
    "loop": {
        "title": "循环遍历",
        "category": "control",
        "description": "重复执行绿口分支直到达到上限或页面滚到底；结束后从红口跳出。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "next_label": "继续循环",
        "error_label": "循环结束",
        "default_params": {"max_iterations": 20, "stop_on_bottom": True},
    },
    "condition": {
        "title": "条件分支",
        "category": "control",
        "description": "检查当前页面状态，满足走绿口、否则走红口。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "next_label": "满足",
        "error_label": "不满足",
        "default_params": {"check": "at_bottom"},
    },
    # ── Locate (reuses RuleEngine with fuzzy/wildcard/id_prefix!) ────────
    "find_ui_node": {
        "title": "找控件 (UI节点)",
        "category": "locate",
        "description": "按控件文字、通配符(*.pdf)、同类控件前缀或正则定位页面元素。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {
            "mode": "contains",
            "value": "",
            "exclude_text": "",
            "relative_to_last": "none",
            "web": True,
            "region": None,
            "click_after": False,
        },
    },
    "find_ocr": {
        "title": "找文字 (OCR)",
        "category": "locate",
        "description": "通过 OCR 模糊包含、通配符或正则查找画面文字。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {
            "mode": "contains",
            "value": "",
            "exclude_text": "",
            "relative_to_last": "none",
            "threshold": 0.80,
            "region": [0.0, 0.0, 1.0, 1.0],
            "click_after": False,
        },
    },
    "find_template": {
        "title": "找图标 (模板)",
        "category": "locate",
        "description": "按截取的小图标模板匹配画面元素。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {
            "value": None,
            "sample": None,
            "relative_to_last": "none",
            "threshold": 0.86,
            "region": [0.0, 0.0, 1.0, 1.0],
            "click_after": False,
        },
    },
    "find_color": {
        "title": "找颜色点",
        "category": "locate",
        "description": "识别橙色任务点、绿色已完成点或蓝色选中标签。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {
            "color": "orange",
            "relative_to_last": "none",
            "region": [0.0, 0.16, 0.30, 0.82],
            "min_pixels": 40,
        },
    },
    # ── Basic Actions ────────────────────────────────────────────────────
    "click": {
        "title": "点击目标",
        "category": "action",
        "description": "点击上一个定位节点命中的位置，或点击指定相对坐标。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {
            "target": "last_match",
            "x": 0.5,
            "y": 0.5,
            "offset_x": 0,
            "offset_y": 0,
            "wait_after": 0.6,
        },
    },
    "scroll": {
        "title": "滚动翻页",
        "category": "action",
        "description": "按指定方向与步长滑动页面。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {
            "direction": "down",
            "distance": 0.45,
            "lane": 0.50,
            "settle": 0.55,
        },
    },
    "input_text": {
        "title": "输入文字",
        "category": "action",
        "description": "向当前或上一个命中的输入框填入文字。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {"text": "", "target": "last_match"},
    },
    "wait": {
        "title": "等待延时",
        "category": "action",
        "description": "等待页面加载或动画结束。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {"seconds": 1.5},
    },
    "back": {
        "title": "返回上一页",
        "category": "action",
        "description": "发送返回键退回上级页面。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {"count": 1, "wait_after": 0.8},
    },
    # ── High-Level Built-in Skills ───────────────────────────────────────
    "play_video": {
        "title": "播放视频",
        "category": "skill",
        "description": "打开可见待完成视频，结合系统音频信号与视觉弹窗检测播完返回。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {"only_pending": True, "watch_to_end": True},
    },
    "view_pdf": {
        "title": "查看 PDF / 附件",
        "category": "skill",
        "description": "打开附件卡片，按 UI 控件树与对比度核实正文后自动返回。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {"wildcard": "*.pdf", "wait_seconds": 20, "auto_return": True},
    },
    "auto_quiz": {
        "title": "测验审核",
        "category": "skill",
        "description": "按任务设置读取测验并生成参考答案或填写草稿，等待人工提交并核对结果。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {},
    },
    "skip_manual": {
        "title": "跳过人工任务",
        "category": "skill",
        "description": "遇到投票、问卷或主题讨论时自动记录原因并跳过。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "default_params": {"keywords": "投票问卷|调查问卷|主题讨论", "reason": "需人工交互，已自动跳过"},
    },
    "locate_video": _stage("定位视频任务点", "识别当前可见视频，可用上一步的定位结果指定目标。",
                           {"only_pending": True, "use_last_match": False}),
    "open_video": _stage("打开已定位视频", "重新核对原章节及播放按钮后打开播放器。"),
    "watch_video": _stage("监测并核对视频", "监测已打开的原视频，回读任务点完成状态。"),
    "locate_attachment": _stage("定位附件", "按文件名通配符定位附件，可用上一步的定位结果指定目标。",
                                {"wildcard": "*.pdf", "use_last_match": False}),
    "open_attachment": _stage("打开已定位附件", "复核附件卡片后打开阅读器。"),
    "verify_attachment": _stage("核对附件正文", "核实已打开的原附件正文。可自行连接返回节点。"),
    "locate_quiz": _stage("定位测验表单", "识别当前测验并保存章节和试卷身份。", {"chapter": "", "quiz_key": ""}),
    "prepare_quiz": _stage("生成测验参考答案", "按题库与工作台 AI 设置生成参考答案，供人工核对。"),
    "fill_quiz": _stage(
        "自动答题填入",
        "优先查本地/OCS 题库、未命中走 AI，逐题自动填入整卷（全对走绿口，有待核对题走红口）。",
        {"use_bank": True, "use_ocs": True, "use_ai": True, "fill_answers": True},
    ),
    "save_quiz_draft": _stage(
        "保存测验草稿",
        "滚至卷尾点击「保存」并确认保存提示（原地保存，不退回章节循环）。",
        {"reopen_verify": False},
    ),
    "submit_quiz": _stage(
        "自动提交测验",
        "滚至卷尾点击「提交」并确认交卷弹窗；默认仅在整卷全部核实时提交，否则走红口可接保存草稿。",
        {"only_when_complete": True, "verify_finished": True},
    ),
    "confirm_quiz": _stage("核对测验提交", "等待工作台确认并复核学习通显示的原卷提交状态。"),
    "locate_manual": _stage("识别人工任务", "按关键词定位问卷、讨论等人工任务。",
                            {"keywords": "投票问卷|调查问卷|主题讨论"}),
    "record_skip": _stage("记录跳过原因", "用上一个定位结果记录跳过对象，可连接任意识别节点。",
                          {"label": "", "reason": "需人工交互，已自动跳过"}),
    "workbench_log": _stage("发送工作台日志", "在课程任务的运行日志中显示消息。",
                            {"message": ""}, category="workbench"),
    "workbench_confirm": _stage("等待工作台确认", "暂停流程，由工作台的「继续流程」按钮确认后进入成功出口。",
                                {"message": "请在模拟器完成当前步骤后继续流程"}, category="workbench"),
    # ── External / Sub-Pipeline Cross-File Nodes ─────────────────────────
    "call_pipeline": {
        "title": "调用外部流程",
        "category": "external",
        "description": "调用其他流程文件（或其中指定入口节点），执行完成后返回当前节点继续。",
        "has_in": True,
        "has_next": True,
        "has_error": True,
        "next_label": "返回成功",
        "error_label": "调用失败",
        "default_params": {
            "pipeline_id": "",
            "pipeline_name": "",
            "target_node": "start",
            "pass_context": True,
        },
    },
    "sub_entry": {
        "title": "外部入口节点",
        "category": "external",
        "description": "标记当前文件中的可被其他流程文件直接调用的命名入口。",
        "has_in": True,
        "has_next": True,
        "has_error": False,
        "default_params": {
            "entry_name": "公共子入口",
            "description": "",
        },
    },
}

PRESET_PIPELINE_DIR = Path(__file__).resolve().parents[1] / "resource" / "pipelines"

_ALLOWED_TOP_KEYS = frozenset({"version", "id", "name", "builtin", "description", "package", "nodes", "edges", "groups"})
_ALLOWED_NODE_KEYS = frozenset({"id", "type", "title", "pos", "params", "timeout", "max_retries"})
DEFAULT_TIMEOUT = {
    "play_video": 1800.0, "auto_quiz": 300.0, "view_pdf": 30.0, "call_pipeline": 3600.0,
    "open_video": 45.0, "watch_video": 1800.0, "verify_attachment": 30.0,
    "prepare_quiz": 300.0, "fill_quiz": 300.0, "save_quiz_draft": 60.0, "submit_quiz": 60.0,
    "confirm_quiz": 300.0, "workbench_confirm": 300.0,
}
_ALLOWED_EDGE_KEYS = frozenset({"id", "source", "source_port", "target"})
_ALLOWED_GROUP_KEYS = frozenset({"id", "title", "color", "node_ids"})


def make_node(node_type: str, *, pos: tuple[float, float] = (0.0, 0.0), title: str | None = None,
              params: dict | None = None, node_id: str | None = None) -> dict:
    if node_type not in NODE_TYPES:
        raise ValueError(f"不支持的节点类型：{node_type!r}")
    meta = NODE_TYPES[node_type]
    merged_params = deepcopy(meta["default_params"])
    if params:
        merged_params.update(deepcopy(params))
    return {
        "id": node_id or f"{node_type}_{uuid4().hex[:6]}",
        "type": node_type,
        "title": (title or meta["title"]).strip(),
        "pos": [round(float(pos[0]), 1), round(float(pos[1]), 1)],
        "params": merged_params,
        "timeout": DEFAULT_TIMEOUT.get(node_type, 15.0),
        "max_retries": 0,
    }


def make_edge(source: str, target: str, source_port: str = "next", *, edge_id: str | None = None) -> dict:
    return {
        "id": edge_id or f"edge_{uuid4().hex[:8]}",
        "source": source,
        "source_port": source_port,
        "target": target,
    }


def make_group(title: str, node_ids: list[str] | None = None, *, color: str = "#2563EB",
               group_id: str | None = None) -> dict:
    return {
        "id": group_id or f"grp_{uuid4().hex[:8]}",
        "title": (title or "新建分组").strip()[:40],
        "color": color if HEX_COLOR.fullmatch(color) else "#2563EB",
        "node_ids": list(dict.fromkeys(node_ids or [])),
    }


def validate_pipeline(document: dict, *, check_images: bool = True) -> dict:
    if not isinstance(document, dict) or type(document.get("version")) is not int or document["version"] != 1:
        raise ValueError("不支持的流程图版本")
    unknown = set(document) - _ALLOWED_TOP_KEYS
    if unknown:
        raise ValueError(f"流程图包含不支持的字段：{', '.join(sorted(unknown))}")
    pid = document.get("id")
    if not isinstance(pid, str) or not (pid in BUILTIN_PIPELINES or PIPELINE_ID.fullmatch(pid)):
        raise ValueError("流程图编号无效")
    name = document.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 60:
        raise ValueError("流程图名称需为 1–60 字")
    if "builtin" in document and type(document["builtin"]) is not bool:
        raise ValueError("builtin 必须为布尔值")
    desc = document.get("description", "")
    if not isinstance(desc, str) or len(desc) > 240:
        raise ValueError("流程描述不能超过 240 字")
    pkg = document.get("package")
    if pkg is not None and (not isinstance(pkg, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_.]*", pkg) or len(pkg) > 100):
        raise ValueError("目标应用包名无效")

    nodes = document.get("nodes")
    edges = document.get("edges")
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= MAX_NODES:
        raise ValueError(f"流程图需包含 1–{MAX_NODES} 个节点")
    if not isinstance(edges, list) or len(edges) > MAX_EDGES:
        raise ValueError(f"流程图连线不能超过 {MAX_EDGES} 条")

    node_ids: dict[str, dict] = {}
    start_count = 0
    for node in nodes:
        if not isinstance(node, dict) or set(node) - _ALLOWED_NODE_KEYS:
            raise ValueError("节点包含不支持的字段")
        nid = node.get("id")
        if not isinstance(nid, str) or not NODE_ID.fullmatch(nid) or nid in node_ids:
            raise ValueError(f"节点编号无效或重复：{nid!r}")
        ntype = node.get("type")
        if not isinstance(ntype, str) or ntype not in NODE_TYPES:
            raise ValueError(f"不支持的节点类型：{ntype!r}")
        if ntype == "start":
            start_count += 1
        title = node.get("title", NODE_TYPES[ntype]["title"])
        if not isinstance(title, str) or not title.strip() or len(title) > 40:
            raise ValueError("节点名称需为 1–40 字")
        pos = node.get("pos", [0.0, 0.0])
        if not isinstance(pos, list) or len(pos) != 2 or any(type(v) not in (int, float) for v in pos):
            raise ValueError("节点坐标必须为 [x, y]")
        params = node.get("params", {})
        if not isinstance(params, dict):
            raise ValueError("节点参数必须为 JSON 对象")
        _validate_node_params(ntype, params, check_images=check_images)
        timeout = node.get("timeout", DEFAULT_TIMEOUT.get(ntype, 15.0))
        if type(timeout) not in (int, float) or not 0.5 <= float(timeout) <= 3600:
            raise ValueError("节点超时时间须在 0.5–3600 秒之间")
        retries = node.get("max_retries", 0)
        if type(retries) is not int or not 0 <= retries <= 10:
            raise ValueError("节点重试次数须在 0–10 之间")
        node_ids[nid] = node

    if start_count != 1:
        raise ValueError("流程图必须且只能包含 1 个「开始」节点")

    seen_edges: set[str] = set()
    linked_ports: set[tuple[str, str]] = set()
    for edge in edges:
        if not isinstance(edge, dict) or set(edge) - _ALLOWED_EDGE_KEYS:
            raise ValueError("连线包含不支持的字段")
        eid = edge.get("id")
        if not isinstance(eid, str) or not eid.strip() or eid in seen_edges:
            raise ValueError("连线编号无效或重复")
        src, dst = edge.get("source"), edge.get("target")
        port = edge.get("source_port", "next")
        if not isinstance(src, str) or not isinstance(dst, str) or src not in node_ids or dst not in node_ids or src == dst:
            raise ValueError("连线起点或终点无效")
        if port not in ("next", "on_error"):
            raise ValueError("连线端口必须为 next 或 on_error")
        if (src, port) in linked_ports:
            raise ValueError(f"节点 {src} 的同一个输出端口只能连接一个目标")
        linked_ports.add((src, port))
        source, target = node_ids[src], node_ids[dst]
        if target["type"] == "end" and target.get("params", {}).get("course_complete"):
            if (port != "next" or NODE_TYPES[source["type"]]["category"] != "locate"
                    or source.get("params", {}).get("click_after")):
                raise ValueError("确认课程完成的结束节点须连接定位节点的成功出口，且该定位节点不能点击")
        seen_edges.add(eid)

    groups = document.get("groups", [])
    if not isinstance(groups, list) or len(groups) > MAX_GROUPS:
        raise ValueError(f"分组数量不能超过 {MAX_GROUPS} 个")
    seen_groups: set[str] = set()
    for grp in groups:
        if not isinstance(grp, dict) or set(grp) - _ALLOWED_GROUP_KEYS:
            raise ValueError("分组包含不支持的字段")
        gid = grp.get("id")
        if not isinstance(gid, str) or not GROUP_ID.fullmatch(gid) or gid in seen_groups:
            raise ValueError("分组编号无效或重复")
        gtitle = grp.get("title", "")
        if not isinstance(gtitle, str) or not gtitle.strip() or len(gtitle) > 40:
            raise ValueError("分组名称需为 1–40 字")
        gcolor = grp.get("color", "#2563EB")
        if not isinstance(gcolor, str) or not HEX_COLOR.fullmatch(gcolor):
            raise ValueError("分组颜色必须为 #RRGGBB")
        members = grp.get("node_ids", [])
        if not isinstance(members, list) or any(not isinstance(m, str) or m not in node_ids for m in members):
            raise ValueError("分组包含无效的节点引用")
        seen_groups.add(gid)
    return document


def pipeline_path_warnings(document: dict) -> list[str]:
    """Describe missing paths in a validated graph without preventing draft saves."""
    outgoing = {(edge["source"], edge.get("source_port", "next")): edge["target"]
                for edge in document["edges"]}
    nodes = {node["id"]: node for node in document["nodes"]}
    start = next(node["id"] for node in nodes.values() if node["type"] == "start")
    reachable = set()
    pending = [start]
    while pending:
        node_id = pending.pop()
        if node_id in reachable:
            continue
        reachable.add(node_id)
        meta = NODE_TYPES[nodes[node_id]["type"]]
        for port, available in (("next", "has_next"), ("on_error", "has_error")):
            target = outgoing.get((node_id, port))
            if meta[available] and target is not None:
                pending.append(target)

    warnings = []
    if not any(nodes[node_id]["type"] == "end" for node_id in reachable):
        warnings.append("从开始节点出发无法到达结束节点")
    for node_id, node in nodes.items():
        if node_id in reachable and NODE_TYPES[node["type"]]["has_next"] and (node_id, "next") not in outgoing:
            title = node.get("title", NODE_TYPES[node["type"]]["title"])
            warnings.append(f"「{title}」的成功出口未连接")
    return warnings


def _validate_node_params(ntype: str, params: dict, *, check_images: bool) -> None:
    if ntype == "end" and type(params.get("course_complete", False)) is not bool:
        raise ValueError("结束节点的课程完成标记必须为布尔值")
    if ntype in {"auto_quiz", "locate_quiz"}:
        for field in ("chapter", "quiz_key"):
            if not isinstance(params.get(field, ""), str) or len(params.get(field, "")) > 120:
                raise ValueError("测验所属章节和编号须为不超过 120 字的文本")
    if ntype in {"find_ui_node", "find_ocr", "find_template", "find_color"}:
        region = params.get("region")
        if region is not None and not valid_region(region):
            raise ValueError(f"节点 {ntype} 的搜索区域无效")
    if ntype == "find_color" and params.get("color", "orange") not in COLOR_BADGES:
        raise ValueError("色卡颜色无效")
    if ntype == "find_template" and check_images and params.get("value"):
        decode_template(params["value"])
    if ntype == "scroll":
        if params.get("direction", "down") not in {"down", "up", "left", "right"}:
            raise ValueError("滚动方向无效")
        dist = params.get("distance", 0.45)
        if type(dist) not in (int, float) or not 0.05 <= float(dist) <= 0.90:
            raise ValueError("滚动步长须在 0.05–0.90 之间")
    if ntype == "wait":
        sec = params.get("seconds", 1.0)
        if type(sec) not in (int, float) or not 0.0 <= float(sec) <= 300:
            raise ValueError("等待时间须在 0–300 秒之间")
    if ntype == "loop":
        mi = params.get("max_iterations", 20)
        if type(mi) is not int or not 1 <= mi <= 200:
            raise ValueError("循环次数须在 1–200 之间")
    if ntype == "call_pipeline":
        ref = params.get("pipeline_id", "")
        if ref and (not isinstance(ref, str) or not (ref in BUILTIN_PIPELINES or PIPELINE_ID.fullmatch(ref))):
            raise ValueError("外部调用的目标流程编号无效")
        tn = params.get("target_node", "start")
        if tn and (not isinstance(tn, str) or not NODE_ID.fullmatch(tn)):
            raise ValueError("外部调用的目标节点编号无效")
    if ntype == "sub_entry":
        en = params.get("entry_name", "")
        if not isinstance(en, str) or len(en) > 40:
            raise ValueError("外部入口名称不能超过 40 字")


def make_blank_pipeline(name: str, *, pipeline_id: str | None = None, description: str = "", package: str | None = None) -> dict:
    n_start = make_node("start", pos=(60, 180), node_id="start")
    n_end = make_node("end", pos=(420, 180), node_id="end")
    doc = {
        "version": 1,
        "id": pipeline_id or f"pipeline_{uuid4().hex}",
        "name": name.strip(),
        "builtin": False,
        "description": description.strip(),
        "nodes": [n_start, n_end],
        "edges": [make_edge("start", "end", "next", edge_id="e_start_end")],
    }
    if package:
        doc["package"] = package
    return validate_pipeline(doc)


def load_preset_pipeline(pipeline_id: str) -> dict:
    if pipeline_id not in BUILTIN_PIPELINES:
        raise ValueError(f"未知的内置流程图：{pipeline_id}")
    path = PRESET_PIPELINE_DIR / f"{pipeline_id}.json"
    if path.is_file():
        doc = json.loads(path.read_text(encoding="utf-8"))
        return validate_pipeline(doc, check_images=False)
    return make_blank_pipeline(BUILTIN_PIPELINES[pipeline_id], pipeline_id=pipeline_id)


def load_pipeline_file(runtime: Path | str, pipeline_id: str, *, check_images: bool = False) -> dict:
    """Resolve and load either a built-in preset or a custom pipeline file under runtime/pipelines."""
    if pipeline_id in BUILTIN_PIPELINES:
        return load_preset_pipeline(pipeline_id)
    if not isinstance(pipeline_id, str) or not PIPELINE_ID.fullmatch(pipeline_id):
        raise ValueError(f"无效的流程编号：{pipeline_id!r}")
    root = (Path(runtime).resolve() / "pipelines").resolve()
    path = root / f"{pipeline_id}.json"
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError(f"找不到外部流程文件：{pipeline_id}")
    doc = validate_pipeline(json.loads(path.read_text(encoding="utf-8")), check_images=check_images)
    if doc["id"] != pipeline_id:
        raise ValueError("流程文件编号与文件名不一致")
    return doc
