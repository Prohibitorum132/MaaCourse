"""Unified declarative rule engine shared by Template Studio and Runtime.

Supports five declarative matcher kinds (ui_node, ocr_text, template, color_badge,
region) composed into prioritized fallback chains, page entry guards, and
anchor-relative element resolution without ever executing arbitrary code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import fnmatch
import re
import unicodedata

import numpy as np

from .device import pixel_roi
from .layouts import COLOR_BADGES, decode_template, upgrade_to_blueprint
from .ui_tree import normalize_text


MAX_HITS_PER_ELEMENT = 24


@dataclass(frozen=True)
class RuleHit:
    slot: str
    box: tuple[int, int, int, int]
    evidence: str
    label: str = ""
    score: float | None = None
    confirmed: bool = True
    source: str = "vision"
    element_id: str = ""
    relation: str = "fixed"
    action: str | None = None
    action_params: dict | None = None
    bind_task_marker: bool | str = False


def _center_inside(box: tuple[int, int, int, int], region: tuple[int, int, int, int]) -> bool:
    x, y, w, h = box
    left, top, width, height = region
    return left <= x + w / 2 <= left + width and top <= y + h / 2 <= top + height


def _same_spot(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> bool:
    return _center_inside(first, second) or _center_inside(second, first)


def _norm_key(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", text).casefold() if ch.isalnum())


def _wildcard_matches(pattern: str, text: str) -> bool:
    """Case-insensitive wildcard matching supporting `*` and `?` (e.g. `*.pdf`, `*问卷*`)."""
    p = unicodedata.normalize("NFKC", pattern).casefold().strip()
    t = unicodedata.normalize("NFKC", text).casefold().strip()
    if not p or not t:
        return False
    # If user didn't put explicit wildcards, treat as fuzzy substring match.
    if "*" not in p and "?" not in p:
        return p in t
    return fnmatch.fnmatchcase(t, p)


def suggest_generalizations(text: str = "", resource_id: str = "") -> list[tuple[str, str, str]]:
    """Return smart one-click fuzzy generalization suggestions as (label, mode, value).

    `mode` is one of: 'wildcard', 'contains', 'regex', 'id_prefix'.
    """
    suggestions: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(label: str, mode: str, value: str):
        key = (mode, value)
        if value and key not in seen:
            seen.add(key)
            suggestions.append((label, mode, value))

    cleaned = normalize_text(text)
    if cleaned:
        ext_match = re.search(r"\.(pdf|docx?|pptx?|xlsx?|zip)$", cleaned, re.I)
        if ext_match:
            ext = ext_match.group(1).lower()
            add(f"泛化：匹配所有 .{ext} 文件", "wildcard", f"*.{ext}")
            add("泛化：匹配所有文档附件 (.pdf/.doc/.ppt/.xls)", "regex", r"\.(pdf|docx?|pptx?|xlsx?)$")
        if re.match(r"^\d{1,3}\s*[.．、]\s*[\[【]?(单选题|多选题|判断题|填空题|简答题)", cleaned):
            add("泛化：匹配所有带题号题目", "regex", r"^\d{1,3}\s*[.．、]?\s*[\[【]?(单选|多选|判断|填空|简答)")
        elif re.match(r"^[A-H]\s*[.、:：]?\s+\S+", cleaned):
            add("泛化：匹配所有 A–H 选项行", "regex", r"^[A-H]\s*[.、:：]?\s+\S+")
        elif re.match(r"^第\s*\d+\s*空", cleaned):
            add("泛化：匹配所有“第N空”标签", "regex", r"^第\s*\d+\s*空")
        elif re.match(r"^\d+(?:\.\d+)+\s+\S+", cleaned):
            add("泛化：匹配所有数字章节标题（如 1.1 / 3.2）", "regex", r"^\d+(?:\.\d+)+")
        # Common short keywords inside longer strings
        for kw in ("任务点", "投票问卷", "调查问卷", "主题讨论", "章节测验", "由此作答", "讲义", "课件", "视频", "测验"):
            if kw in cleaned and cleaned != kw:
                add(f"泛化：包含「{kw}」即可", "contains", kw)

    if resource_id:
        short_id = resource_id.rsplit("/", 1)[-1]
        # Strip trailing dynamic numeric/hex suffixes like ananas-editor-answer31241231 -> ananas-editor-answer
        prefix = re.sub(r"[0-9a-fA-F_-]{3,}$", "", short_id)
        if prefix and prefix != short_id and len(prefix) >= 4:
            add(f"泛化：匹配同类控件前缀 #{prefix}*", "id_prefix", prefix)
    return suggestions


def _cluster_mask(mask: np.ndarray, x0: int, y0: int, *, min_pixels: int, split_x: bool = False) -> list[tuple[int, int, int, int]]:
    """Extract bounding boxes of disconnected color badge blobs inside a ROI mask."""
    h, w = mask.shape
    row_hits = np.flatnonzero(mask.sum(axis=1) >= 2)
    if not len(row_hits):
        return []
    row_gap = max(4, round(h * 0.015))
    bands = np.split(row_hits, np.flatnonzero(np.diff(row_hits) > row_gap) + 1)
    boxes: list[tuple[int, int, int, int]] = []
    for band in bands:
        if not len(band):
            continue
        r0, r1 = int(band[0]), int(band[-1]) + 1
        sub = mask[r0:r1]
        if split_x:
            col_hits = np.flatnonzero(sub.sum(axis=0) >= 2)
            if not len(col_hits):
                continue
            col_gap = max(6, round(w * 0.02))
            for col_span in np.split(col_hits, np.flatnonzero(np.diff(col_hits) > col_gap) + 1):
                if not len(col_span):
                    continue
                c0, c1 = int(col_span[0]), int(col_span[-1]) + 1
                block = sub[:, c0:c1]
                if int(block.sum()) < min_pixels:
                    continue
                ys, xs = np.nonzero(block)
                boxes.append((
                    int(x0 + c0 + xs.min()),
                    int(y0 + r0 + ys.min()),
                    int(xs.max() - xs.min() + 1),
                    int(ys.max() - ys.min() + 1),
                ))
        else:
            if int(sub.sum()) < min_pixels:
                continue
            ys, xs = np.nonzero(sub)
            boxes.append((
                int(x0 + xs.min()),
                int(y0 + r0 + ys.min()),
                int(xs.max() - xs.min() + 1),
                int(ys.max() - ys.min() + 1),
            ))
    return boxes


class RuleEngine:
    """Stateless evaluator for v2 Layout Blueprint matchers, guards, and elements."""

    @staticmethod
    def match_ui_node(
        spec: dict,
        frame: np.ndarray,
        snapshot,
        *,
        slot: str = "",
        package: str | None = None,
        roi_override: list[float] | None = None,
        relation: str = "fixed",
        element_id: str = "",
    ) -> list[RuleHit]:
        if snapshot is None or not getattr(snapshot, "nodes", None):
            return []
        fh, fw = frame.shape[:2]
        roi_region = roi_override if roi_override is not None else spec.get("region")
        roi_px = pixel_roi(frame, roi_region) if roi_region is not None else None
        visible_only = spec.get("visible_only", True)
        expected_text = normalize_text(spec["text"]) if spec.get("text") is not None else None
        contains_text = normalize_text(spec["text_contains"]).casefold() if spec.get("text_contains") is not None else None
        wildcard = spec.get("wildcard")
        regex = re.compile(spec["text_regex"], re.I) if spec.get("text_regex") is not None else None
        rid_name = spec.get("resource_id_name")
        rid_prefix = spec.get("resource_id_prefix")

        hits: list[RuleHit] = []
        for node in snapshot.nodes:
            if package and node.package and node.package != package:
                continue
            if visible_only and not node.visible:
                continue
            if spec.get("web") is not None and node.web != spec["web"]:
                continue
            if spec.get("clickable") is not None and node.clickable != spec["clickable"]:
                continue
            if spec.get("scrollable") is not None and node.scrollable != spec["scrollable"]:
                continue
            if spec.get("resource_id") is not None and node.resource_id != spec["resource_id"]:
                continue
            if spec.get("resource_id_suffix") is not None and not node.resource_id.endswith(spec["resource_id_suffix"]):
                continue
            if rid_name is not None and node.resource_id.rsplit("/", 1)[-1] != rid_name:
                continue
            if rid_prefix is not None:
                short_id = node.resource_id.rsplit("/", 1)[-1] if "/" in node.resource_id else node.resource_id
                if not (node.resource_id.startswith(rid_prefix) or short_id.startswith(rid_prefix)):
                    continue
            if spec.get("class_name") is not None and node.class_name != spec["class_name"]:
                continue
            if spec.get("class_contains") is not None and spec["class_contains"] not in node.class_name:
                continue
            label = normalize_text(node.label)
            if expected_text is not None:
                stripped = label.strip("（）() ")
                if label != expected_text and stripped != expected_text:
                    continue
            if contains_text is not None and contains_text not in label.casefold():
                continue
            if wildcard is not None and not _wildcard_matches(wildcard, label):
                continue
            if regex is not None and not regex.search(label):
                continue
            box = snapshot.box(node, (fw, fh))
            if box is None:
                continue
            if roi_px is not None and not _center_inside(box, roi_px):
                continue
            tag = (
                spec.get("name")
                or spec.get("resource_id")
                or rid_name
                or spec.get("resource_id_suffix")
                or spec.get("resource_id_prefix")
                or spec.get("wildcard")
                or spec.get("text_contains")
                or spec.get("text")
                or spec.get("text_regex")
                or "属性"
            )
            hits.append(RuleHit(
                slot=slot,
                box=tuple(box),
                evidence=f"自定义UI节点({tag})",
                label=label or spec.get("name", ""),
                score=1.0,
                confirmed=True,
                source="ui_node",
                element_id=element_id,
                relation=relation,
            ))
            if len(hits) >= MAX_HITS_PER_ELEMENT:
                break
        return hits

    @staticmethod
    def match_ocr_text(
        spec: dict,
        frame: np.ndarray,
        lines,
        *,
        slot: str = "",
        roi_override: list[float] | None = None,
        relation: str = "fixed",
        element_id: str = "",
    ) -> list[RuleHit]:
        from .page_preview import rule_text_matches

        region = roi_override if roi_override is not None else spec.get("region", [0.0, 0.0, 1.0, 1.0])
        roi = pixel_roi(frame, region)
        threshold = float(spec.get("threshold", 0.80))
        exact = bool(spec.get("exact", False))
        value = spec.get("value")
        wildcard = spec.get("wildcard")
        regex_text = spec.get("regex")
        pattern = re.compile(regex_text, re.I) if regex_text is not None else None
        hits: list[RuleHit] = []
        for line in lines or ():
            if float(line.score) < threshold or not _center_inside(line.box, roi):
                continue
            matched = True
            if value is not None:
                if exact:
                    matched = _norm_key(line.text) == _norm_key(value)
                else:
                    matched = rule_text_matches(value, line.text)
            if matched and wildcard is not None:
                matched = _wildcard_matches(wildcard, line.text)
            if matched and pattern is not None:
                text = unicodedata.normalize("NFKC", line.text).strip()
                matched = bool(pattern.search(text))
            if not matched:
                continue
            evidence = f"自定义文字规则({spec['name']})" if spec.get("name") else "自定义文字规则"
            hits.append(RuleHit(
                slot=slot,
                box=tuple(line.box),
                evidence=evidence,
                label=line.text,
                score=float(line.score),
                confirmed=True,
                source="ocr_text",
                element_id=element_id,
                relation=relation,
            ))
            if len(hits) >= MAX_HITS_PER_ELEMENT:
                break
        return hits

    @staticmethod
    def match_template(
        spec: dict,
        frame: np.ndarray,
        recognizer,
        *,
        slot: str = "",
        roi_override: list[float] | None = None,
        relation: str = "fixed",
        element_id: str = "",
        cache_key: str = "blueprint-tpl.png",
    ) -> list[RuleHit]:
        if recognizer is None:
            return []
        region = roi_override if roi_override is not None else spec.get("region", [0.0, 0.0, 1.0, 1.0])
        threshold = float(spec.get("threshold", 0.88))
        raw_hits = []
        if spec.get("value") is not None:
            image = decode_template(spec["value"])
            raw_hits = recognizer.custom_match(frame, image, region, threshold, cache_key)[:MAX_HITS_PER_ELEMENT]
        elif spec.get("sample"):
            device = getattr(recognizer, "device", None)
            if device is not None and hasattr(device, "match"):
                raw_hits = device.match(frame, spec["sample"], region, threshold)[:MAX_HITS_PER_ELEMENT]
        evidence = f"自定义模板规则({spec['name']})" if spec.get("name") else "自定义模板规则"
        return [
            RuleHit(
                slot=slot,
                box=tuple(hit.box),
                evidence=evidence,
                label=spec.get("name", ""),
                score=float(hit.score),
                confirmed=True,
                source="template",
                element_id=element_id,
                relation=relation,
            )
            for hit in raw_hits
        ]

    @staticmethod
    def match_color_badge(
        spec: dict,
        frame: np.ndarray,
        *,
        slot: str = "",
        roi_override: list[float] | None = None,
        relation: str = "fixed",
        element_id: str = "",
    ) -> list[RuleHit]:
        region = roi_override if roi_override is not None else spec.get("region", [0.0, 0.0, 1.0, 1.0])
        x0, y0, rw, rh = pixel_roi(frame, region)
        patch = frame[y0:y0 + rh, x0:x0 + rw]
        if not patch.size:
            return []
        blue, green, red = patch.astype(np.int16).transpose(2, 0, 1)
        color = spec["color"]
        if color == "orange":
            mask = (red >= 225) & (green >= 100) & (green <= 219) & (red - blue >= 75) & (green - blue >= 35)
            default_min, split_x = 40, False
        elif color == "green":
            mask = (green >= 130) & (green - red >= 50) & (green - blue >= 35)
            default_min, split_x = 40, False
        elif color == "blue_tab":
            mask = (blue >= 230) & (green >= 120) & (green <= 190) & (red <= 65)
            default_min, split_x = 120, True
        else:
            return []
        min_pixels = int(spec.get("min_pixels", default_min))
        boxes = _cluster_mask(mask, x0, y0, min_pixels=min_pixels, split_x=split_x)
        label = spec.get("name") or COLOR_BADGES.get(color, color)
        return [
            RuleHit(
                slot=slot,
                box=box,
                evidence=f"自定义色卡规则({label})",
                label=label,
                score=0.85,
                confirmed=True,
                source="color_badge",
                element_id=element_id,
                relation=relation,
            )
            for box in boxes[:MAX_HITS_PER_ELEMENT]
        ]

    @staticmethod
    def match_region(
        spec: dict,
        frame: np.ndarray,
        *,
        slot: str = "",
        roi_override: list[float] | None = None,
        relation: str = "fixed",
        element_id: str = "",
    ) -> list[RuleHit]:
        region = roi_override if roi_override is not None else spec["region"]
        roi = pixel_roi(frame, region)
        return [
            RuleHit(
                slot=slot,
                box=roi,
                evidence="手动框选区域",
                label=spec.get("name", ""),
                score=None,
                confirmed=False,
                source="region",
                element_id=element_id,
                relation=relation,
            )
        ]

    @classmethod
    def match_one(
        cls,
        spec: dict,
        frame: np.ndarray,
        *,
        slot: str = "",
        lines=(),
        snapshot=None,
        recognizer=None,
        package: str | None = None,
        roi_override: list[float] | None = None,
        relation: str = "fixed",
        element_id: str = "",
        cache_key: str = "blueprint-tpl.png",
    ) -> list[RuleHit]:
        kind = spec.get("matcher")
        if kind == "ui_node":
            return cls.match_ui_node(
                spec, frame, snapshot, slot=slot, package=package,
                roi_override=roi_override, relation=relation, element_id=element_id,
            )
        if kind == "ocr_text":
            return cls.match_ocr_text(
                spec, frame, lines, slot=slot, roi_override=roi_override,
                relation=relation, element_id=element_id,
            )
        if kind == "template":
            return cls.match_template(
                spec, frame, recognizer, slot=slot, roi_override=roi_override,
                relation=relation, element_id=element_id, cache_key=cache_key,
            )
        if kind == "color_badge":
            return cls.match_color_badge(
                spec, frame, slot=slot, roi_override=roi_override,
                relation=relation, element_id=element_id,
            )
        if kind == "region":
            return cls.match_region(
                spec, frame, slot=slot, roi_override=roi_override,
                relation=relation, element_id=element_id,
            )
        return []

    @classmethod
    def match_chain(
        cls,
        matchers: list[dict],
        frame: np.ndarray,
        *,
        slot: str = "",
        lines=(),
        snapshot=None,
        recognizer=None,
        package: str | None = None,
        roi_override: list[float] | None = None,
        relation: str = "fixed",
        element_id: str = "",
        cache_prefix: str = "bp",
    ) -> list[RuleHit]:
        """Execute prioritized fallback chain; first matcher yielding hits wins."""
        for idx, spec in enumerate(matchers):
            found = cls.match_one(
                spec, frame, slot=slot, lines=lines, snapshot=snapshot,
                recognizer=recognizer, package=package, roi_override=roi_override,
                relation=relation, element_id=element_id, cache_key=f"{cache_prefix}-{idx}.png",
            )
            if found:
                unique: list[RuleHit] = []
                for hit in found:
                    if not any(_same_spot(hit.box, prev.box) for prev in unique):
                        unique.append(hit)
                    if len(unique) >= MAX_HITS_PER_ELEMENT:
                        break
                return unique
        return []

    @classmethod
    def evaluate_guard(
        cls,
        guard: dict | None,
        frame: np.ndarray,
        *,
        lines=(),
        snapshot=None,
        recognizer=None,
        package: str | None = None,
        cache_prefix: str = "guard",
    ) -> tuple[bool, float, tuple[str, ...]]:
        """Evaluate a page entry_guard (all_of AND any_of). Empty guards never match."""
        if not guard:
            return False, 0.0, ()
        all_of = guard.get("all_of") or ()
        any_of = guard.get("any_of") or ()
        if not all_of and not any_of:
            return False, 0.0, ()

        scores: list[float] = []
        notes: list[str] = []
        for idx, spec in enumerate(all_of):
            hits = cls.match_one(
                spec, frame, lines=lines, snapshot=snapshot, recognizer=recognizer,
                package=package, cache_key=f"{cache_prefix}-all-{idx}.png",
            )
            if not hits:
                return False, 0.0, ()
            best_score = max((h.score for h in hits if h.score is not None), default=0.85)
            scores.append(best_score)
            notes.append(hits[0].evidence)

        if any_of:
            any_matched = False
            for idx, spec in enumerate(any_of):
                hits = cls.match_one(
                    spec, frame, lines=lines, snapshot=snapshot, recognizer=recognizer,
                    package=package, cache_key=f"{cache_prefix}-any-{idx}.png",
                )
                if hits:
                    any_matched = True
                    best_score = max((h.score for h in hits if h.score is not None), default=0.85)
                    scores.append(best_score)
                    notes.append(hits[0].evidence)
                    break
            if not any_matched:
                return False, 0.0, ()

        avg = sum(scores) / len(scores) if scores else 0.0
        return True, avg, tuple(notes)

    @classmethod
    def evaluate_blueprint(
        cls,
        blueprint: dict,
        frame: np.ndarray,
        *,
        lines=(),
        snapshot=None,
        recognizer=None,
        package: str | None = None,
    ) -> list[RuleHit]:
        """Resolve all declarative elements in a v1 or v2 blueprint."""
        bp = upgrade_to_blueprint(blueprint)
        effective_package = bp.get("package") or package
        behaviors = bp.get("behaviors") or {}
        height, width = frame.shape[:2]
        resolved_by_id: dict[str, list[RuleHit]] = {}
        all_hits: list[RuleHit] = []

        for idx, el in enumerate(bp.get("elements") or ()):
            eid = el["id"]
            slot = el["slot"]
            relation = el.get("relation", "fixed")
            behavior = behaviors.get(slot)
            action = behavior.get("action") if isinstance(behavior, dict) else None
            action_params = dict(behavior.get("params") or {}) if isinstance(behavior, dict) else None
            bind_marker = el.get("bind_task_marker", False)

            if "anchor_id" in el and "offset" in el:
                regions: list[list[float] | None] = []
                dx, dy, rw, rh = el["offset"]
                for anchor in resolved_by_id.get(el["anchor_id"], ()):
                    if not anchor.confirmed:
                        continue
                    x = anchor.box[0] / width + dx
                    y = anchor.box[1] / height + dy
                    right, bottom = min(1.0, x + rw), min(1.0, y + rh)
                    x, y = max(0.0, x), max(0.0, y)
                    if right > x and bottom > y:
                        regions.append([x, y, right - x, bottom - y])
                relative = True
            else:
                regions = [None]
                relative = False

            matches: list[RuleHit] = []
            for r_idx, roi_override in enumerate(regions):
                found = cls.match_chain(
                    el["matchers"], frame, slot=slot, lines=lines, snapshot=snapshot,
                    recognizer=recognizer, package=effective_package, roi_override=roi_override,
                    relation=relation, element_id=eid,
                    cache_prefix=f"{bp['id']}-{idx}-{r_idx}",
                )
                for hit in found:
                    if not any(_same_spot(hit.box, prev.box) for prev in matches):
                        updated = replace(
                            hit,
                            evidence=f"{hit.evidence} · 相对锚点" if relative else hit.evidence,
                            label=hit.label or el.get("label", ""),
                            action=action,
                            action_params=action_params,
                            bind_task_marker=bind_marker,
                        )
                        matches.append(updated)
                    if len(matches) >= MAX_HITS_PER_ELEMENT:
                        break
                if len(matches) >= MAX_HITS_PER_ELEMENT:
                    break
            resolved_by_id[eid] = matches
            all_hits.extend(matches)
        return all_hits

    @staticmethod
    def to_preview_elements(hits: list[RuleHit]):
        from .page_preview import Element

        return [
            Element(
                kind=hit.slot,
                box=hit.box,
                evidence=hit.evidence,
                label=hit.label,
                score=hit.score,
                confirmed=hit.confirmed,
                relation=hit.relation,
            )
            for hit in hits
        ]
