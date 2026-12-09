"""Decoupled LayoutRuntime bridging Blueprint v2, RuleEngine, and execution handlers.

Unifies:
- Built-in v2 presets (resource/layouts/*.json)
- User-defined Base Layout Blueprints (v2) with `extends` inheritance
- Legacy v1 custom layouts (losslessly upgraded via `upgrade_to_blueprint`)
"""

from __future__ import annotations

import numpy as np

from .device import Match, pixel_roi
from .layouts import (
    AUTO,
    BUILTIN_LAYOUTS,
    DIRECTORY,
    FLOW,
    TABS,
    automation_layouts,
    course_layouts,
    load_blueprint,
    load_preset_blueprint,
    slot_display_name,
    upgrade_to_blueprint,
)
from .rule_engine import RuleEngine, RuleHit


def _center_y(box: tuple[int, int, int, int]) -> float:
    return box[1] + box[3] / 2


def _same_y(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


class LayoutRuntime:
    """Runtime facade exposing blueprint rules, container geometry, and behavior dispatch."""

    def __init__(
        self,
        course: dict,
        *,
        runtime=None,
        package: str = "com.chaoxing.mobile",
        directory_blueprint: dict | None = None,
        content_blueprint: dict | None = None,
    ):
        self.course = course if isinstance(course, dict) else {}
        self.runtime = runtime
        self.package = package
        refs = course_layouts(self.course) if isinstance(self.course, dict) and "layouts" in self.course else {
            "directory": DIRECTORY,
            "content": TABS,
        }
        dir_ref = refs["directory"]
        content_ref = refs["content"]
        self.custom_directory = dir_ref not in BUILTIN_LAYOUTS
        self.custom_content = content_ref not in {*BUILTIN_LAYOUTS, AUTO}

        self.directory_blueprint = (
            upgrade_to_blueprint(directory_blueprint)
            if directory_blueprint is not None
            else self._load_safe(dir_ref, fallback=DIRECTORY)
        )
        if content_blueprint is not None:
            resolved_content = upgrade_to_blueprint(content_blueprint)
        elif content_ref == AUTO:
            resolved_content = load_preset_blueprint(FLOW)
        else:
            resolved_content = self._load_safe(content_ref, fallback=FLOW)
        self.content_blueprint = resolved_content

        # Keep track of custom executable slots declared on the content blueprint.
        self._custom_block_slots: set[str] = set()
        behaviors = self.content_blueprint.get("behaviors") or {}
        for el in self.content_blueprint.get("elements") or ():
            slot = el.get("slot", "")
            if slot.startswith(("block:", "custom:")):
                action = (behaviors.get(slot) or {}).get("action")
                if action != "generic:ignore":
                    self._custom_block_slots.add(slot)
        for slot, spec in behaviors.items():
            if slot.startswith(("block:", "custom:")) and (spec or {}).get("action") != "generic:ignore":
                self._custom_block_slots.add(slot)

        self._hits_cache: tuple[int, list[RuleHit]] | None = None

    def _load_safe(self, layout_id: str, *, fallback: str) -> dict:
        try:
            return load_blueprint(self.runtime, layout_id, check_images=False)
        except ValueError:
            return load_preset_blueprint(fallback)

    @property
    def declared_kinds(self) -> frozenset[str]:
        """Custom block slots that should be allowed through inventory and adapter dispatch."""
        kinds = set(self._custom_block_slots)
        for rule in self.course.get("content_rules") or ():
            if isinstance(rule, dict) and isinstance(rule.get("kind"), str):
                kinds.add(rule["kind"])
        return frozenset(kinds)

    def blueprint_for(self, role: str = "content") -> dict:
        return self.directory_blueprint if role == "directory" else self.content_blueprint

    def container_config(self, role: str = "content") -> dict:
        return dict(self.blueprint_for(role).get("container") or {})

    def scroll_area(self, role: str = "content") -> tuple[float, float, float, float] | None:
        """Return custom blueprint scroll_area when a user custom layout defines one."""
        is_custom = self.custom_directory if role == "directory" else self.custom_content
        if not is_custom:
            return None
        area = self.container_config(role).get("scroll_area")
        return tuple(float(v) for v in area) if area else None

    def scroll_lane(self, role: str = "content") -> float | None:
        lane = self.container_config(role).get("scroll_lane")
        return float(lane) if isinstance(lane, (int, float)) else None

    def tab_strip(self) -> tuple[float, float, float, float] | None:
        if not self.custom_content:
            return None
        strip = self.container_config("content").get("tab_strip")
        return tuple(float(v) for v in strip) if strip else None

    def behavior_for(self, kind: str) -> dict | None:
        behaviors = self.content_blueprint.get("behaviors") or {}
        if kind in behaviors:
            return behaviors[kind]
        prefixed = f"block:{kind}"
        if prefixed in behaviors:
            return behaviors[prefixed]
        return None

    def evaluate_content(
        self,
        frame: np.ndarray,
        *,
        lines=(),
        snapshot=None,
        recognizer=None,
    ) -> list[RuleHit]:
        if not isinstance(frame, np.ndarray):
            return []
        lines_key = tuple((getattr(line, "text", ""), getattr(line, "box", None)) for line in lines) if lines else ()
        snap_fp = getattr(snapshot, "fingerprint", None)
        has_rec = recognizer is not None
        if self._hits_cache is not None:
            c_frame, c_lines, c_snap, c_rec, c_hits = self._hits_cache
            if c_frame is frame and c_lines == lines_key and c_snap == snap_fp and c_rec == has_rec:
                return c_hits
        hits = RuleEngine.evaluate_blueprint(
            self.content_blueprint,
            frame,
            lines=lines,
            snapshot=snapshot,
            recognizer=recognizer,
            package=self.content_blueprint.get("package") or self.package,
        )
        self._hits_cache = (frame, lines_key, snap_fp, has_rec, hits)
        return hits

    def fixed_overlay_masks(
        self,
        frame: np.ndarray,
        *,
        lines=(),
        snapshot=None,
        recognizer=None,
        role: str = "content",
    ) -> list[tuple[int, int, int, int]]:
        """Evaluate container.fixed_overlays and return (x0, y0, x1, y1) exclusion boxes."""
        if not isinstance(frame, np.ndarray):
            return []
        overlays = self.container_config(role).get("fixed_overlays") or ()
        if not overlays:
            return []
        pkg = self.blueprint_for(role).get("package") or self.package
        masks: list[tuple[int, int, int, int]] = []
        for idx, spec in enumerate(overlays):
            for hit in RuleEngine.match_one(
                spec, frame, slot="ignore", lines=lines, snapshot=snapshot,
                recognizer=recognizer, package=pkg, cache_key=f"overlay-{idx}.png",
            ):
                x, y, w, h = hit.box
                masks.append((int(x), int(y), int(x + w), int(y + h)))
        return masks

    def matches_end_marker(
        self,
        frame: np.ndarray,
        *,
        lines=(),
        snapshot=None,
        recognizer=None,
        role: str = "content",
    ) -> bool:
        if not isinstance(frame, np.ndarray):
            return False
        bp = self.blueprint_for(role)
        pkg = bp.get("package") or self.package
        markers = self.container_config(role).get("end_markers") or ()
        for idx, spec in enumerate(markers):
            if RuleEngine.match_one(
                spec, frame, slot="end_marker", lines=lines, snapshot=snapshot,
                recognizer=recognizer, package=pkg, cache_key=f"end-{idx}.png",
            ):
                return True
        if role == "content" and self.custom_content:
            hits = self.evaluate_content(frame, lines=lines, snapshot=snapshot, recognizer=recognizer)
            if any(h.slot == "end_marker" and h.confirmed for h in hits):
                return True
        return False

    def matches_top_marker(
        self,
        frame: np.ndarray,
        *,
        lines=(),
        snapshot=None,
        recognizer=None,
        role: str = "content",
    ) -> bool:
        if not isinstance(frame, np.ndarray):
            return False
        bp = self.blueprint_for(role)
        pkg = bp.get("package") or self.package
        markers = self.container_config(role).get("top_markers") or ()
        for idx, spec in enumerate(markers):
            if RuleEngine.match_one(
                spec, frame, slot="top_marker", lines=lines, snapshot=snapshot,
                recognizer=recognizer, package=pkg, cache_key=f"top-{idx}.png",
            ):
                return True
        if role == "content" and self.custom_content:
            hits = self.evaluate_content(frame, lines=lines, snapshot=snapshot, recognizer=recognizer)
            if any(h.slot == "top_marker" and h.confirmed for h in hits):
                return True
        return False

    def ignored_regions(
        self,
        frame: np.ndarray,
        offset: int = 0,
        *,
        lines=(),
        snapshot=None,
        recognizer=None,
    ) -> list[tuple[int, int, int, int]]:
        if not isinstance(frame, np.ndarray):
            return []
        regions: list[tuple[int, int, int, int]] = []
        hits = self.evaluate_content(frame, lines=lines, snapshot=snapshot, recognizer=recognizer)
        for hit in hits:
            if hit.slot == "ignore" or hit.action == "generic:ignore":
                x, y, w, h = hit.box
                regions.append((int(x), int(offset + y), int(x + w), int(offset + y + h)))
        return regions

    def custom_blocks(
        self,
        nav,
        frame: np.ndarray,
        *,
        lines=(),
        snapshot=None,
        recognizer=None,
        markers=(),
        existing=(),
    ):
        """Emit ContentBlocks for user-defined blueprint `block:*` / `custom:*` slots."""
        from .flow_media import ContentBlock

        if not isinstance(frame, np.ndarray):
            return ()
        hits = self.evaluate_content(frame, lines=lines, snapshot=snapshot, recognizer=recognizer)
        if not hits:
            return ()
        height, width = frame.shape[:2]
        tol = max(12, round(width * 0.025))
        blocks = []
        for hit in hits:
            if not hit.slot.startswith(("block:", "custom:")):
                continue
            if hit.action == "generic:ignore":
                continue
            # Avoid duplicating a block already emitted by built-in recognizers (e.g. manual_task_blocks).
            cy = _center_y(hit.box)
            if any(
                (b.kind == hit.slot or (hit.slot == "block:manual" and b.kind == "manual"))
                and _same_y(b.y, cy, tol * 3)
                for b in existing
            ):
                continue

            status = "pending"
            block_y = cy
            anchor_top = hit.box[1]
            anchor_bottom = hit.box[1] + hit.box[3]
            if hit.bind_task_marker and markers:
                preceding = [
                    (m, pend) for m, pend in markers
                    if m.center[1] <= hit.box[1] + tol and hit.box[1] - m.center[1] <= height * 0.25
                ]
                if preceding:
                    m, pend = max(preceding, key=lambda pair: pair[0].center[1])
                    status = "pending" if pend else "done"
                    block_y = m.center[1]
                    anchor_top = min(anchor_top, m.box[1])

            kind = "manual" if hit.slot == "block:manual" else hit.slot
            label = hit.label or slot_display_name(hit.slot)
            blocks.append(ContentBlock(
                kind=kind,
                y=block_y,
                label=label,
                status=status,
                evidence=hit.evidence,
                target=Match(hit.box, float(hit.score or 1.0)),
                boundary_hint=True,
                target_confirmed=hit.confirmed,
                anchor_span=(anchor_top, anchor_bottom),
            ))
        return tuple(blocks)

    @classmethod
    def classify_page(
        cls,
        frame: np.ndarray,
        blueprints,
        *,
        lines=(),
        snapshot=None,
        recognizer=None,
        package: str | None = None,
    ) -> tuple[str | None, dict | None, tuple[str, ...]]:
        """Evaluate entry_guard across candidate blueprints and return the best match."""
        best: tuple[float, int, str, dict, tuple[str, ...]] | None = None
        for bp in blueprints:
            doc = upgrade_to_blueprint(bp)
            guard = doc.get("entry_guard")
            ok, score, notes = RuleEngine.evaluate_guard(
                guard, frame, lines=lines, snapshot=snapshot, recognizer=recognizer,
                package=doc.get("package") or package, cache_prefix=f"cls-{doc['id']}",
            )
            if not ok:
                continue
            # Prefer user-defined custom blueprints over generic presets when scores tie.
            priority = 0 if doc.get("builtin") else 1
            candidate = (score, priority, doc["id"], doc, notes)
            if best is None or candidate[:2] > best[:2]:
                best = candidate
        if best is None:
            return None, None, ()
        return best[2], best[3], best[4]

    def content_matches_guard(self, frame: np.ndarray, *, lines=(), snapshot=None, recognizer=None) -> bool:
        """Check whether the active custom content blueprint's entry_guard matches `frame`."""
        if not self.custom_content:
            return False
        guard = self.content_blueprint.get("entry_guard")
        ok, _, _ = RuleEngine.evaluate_guard(
            guard, frame, lines=lines, snapshot=snapshot, recognizer=recognizer,
            package=self.content_blueprint.get("package") or self.package,
            cache_prefix="custom-content-guard",
        )
        return ok

    def directory_matches_guard(self, frame: np.ndarray, *, lines=(), snapshot=None, recognizer=None) -> bool:
        if not self.custom_directory:
            return False
        guard = self.directory_blueprint.get("entry_guard")
        ok, _, _ = RuleEngine.evaluate_guard(
            guard, frame, lines=lines, snapshot=snapshot, recognizer=recognizer,
            package=self.directory_blueprint.get("package") or self.package,
            cache_prefix="custom-dir-guard",
        )
        return ok
