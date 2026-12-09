"""Persistence manager for built-in preset layouts and user-defined Blueprint v1/v2 layouts."""

from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

from maacourse.layouts import (
    BUILTIN_LAYOUTS,
    DIRECTORY,
    LAYOUT_ID,
    builtin_layout,
    layout_role,
    load_blueprint,
    load_preset_blueprint,
    load_profile,
    make_blueprint_v2,
    upgrade_to_blueprint,
    validate_blueprint_v2,
    validate_layout,
)

from .settings import write_json


class LayoutStore:
    def __init__(self, runtime):
        self.runtime = Path(runtime).resolve()
        self.root = self.runtime / "layouts"

    def custom_path(self, layout_id):
        if not isinstance(layout_id, str) or not LAYOUT_ID.fullmatch(layout_id):
            raise ValueError("布局编号无效")
        path = self.root / f"{layout_id}.json"
        if (not self.root.resolve().is_relative_to(self.runtime) or path.is_symlink()
                or not path.resolve().is_relative_to(self.root.resolve())):
            raise ValueError("布局文件位置无效")
        return path

    def load(self, layout_id, *, check_images=True):
        return load_profile(self.runtime, layout_id, check_images=check_images)

    def load_blueprint(self, layout_id, *, check_images=False):
        return load_blueprint(self.runtime, layout_id, check_images=check_images)

    def load_editable(self, layout_id, *, check_images=True):
        """Return a v2 blueprint suitable for editing in Template Studio."""
        if layout_id in BUILTIN_LAYOUTS:
            return load_preset_blueprint(layout_id)
        raw = self.load(layout_id, check_images=check_images)
        return upgrade_to_blueprint(raw)

    def list_layouts(self, *, role=None):
        """Return all built-in presets and user custom layouts (as v2 metadata dicts)."""
        entries = [load_preset_blueprint(layout_id) for layout_id in BUILTIN_LAYOUTS]
        if self.root.is_dir():
            custom = []
            for path in sorted(self.root.glob("layout_*.json")):
                try:
                    raw = self.load(path.stem, check_images=False)
                    custom.append(upgrade_to_blueprint(raw))
                except ValueError:
                    continue
            custom.sort(key=lambda item: item.get("name", ""))
            entries.extend(custom)
        if role is not None:
            entries = [item for item in entries if layout_role(item) == role]
        return entries

    def choices(self, directory):
        entries = [builtin_layout(layout_id) for layout_id in BUILTIN_LAYOUTS]
        if self.root.is_dir():
            for path in sorted(self.root.glob("layout_*.json")):
                try:
                    entries.append(self.load(path.stem, check_images=False))
                except ValueError:
                    continue
        return [
            (entry["id"], entry["name"])
            for entry in entries
            if (layout_role(entry) == "directory") == directory
        ]

    def save(self, name, base, rules):
        """Legacy v1 save API preserved for backward compatibility."""
        doc = validate_layout({
            "version": 1, "id": f"layout_{uuid4().hex}",
            "name": name.strip(), "base": base, "rules": rules,
        })
        write_json(self.custom_path(doc["id"]), doc)
        return doc

    def create_blueprint(
        self,
        name,
        role,
        traversal="vertical_scroll",
        *,
        extends=None,
        entry_guard=None,
        container=None,
        elements=None,
        behaviors=None,
        package=None,
    ):
        """Create and persist a new user-defined Base Layout Blueprint (v2)."""
        doc = make_blueprint_v2(
            layout_id=f"layout_{uuid4().hex}",
            name=name,
            role=role,
            traversal=traversal,
            extends=extends,
            entry_guard=entry_guard,
            container=container,
            elements=elements,
            behaviors=behaviors,
            package=package,
        )
        write_json(self.custom_path(doc["id"]), doc)
        return doc

    def save_blueprint(self, document, *, new_name=None, as_copy=False):
        """Persist a v2 blueprint (update in place for user layouts, or save as a new layout)."""
        doc = deepcopy(upgrade_to_blueprint(document))
        if new_name is not None:
            doc["name"] = new_name.strip()
        if as_copy or doc.get("id") in BUILTIN_LAYOUTS or not LAYOUT_ID.fullmatch(str(doc.get("id", ""))):
            old_id = doc.get("id")
            doc["id"] = f"layout_{uuid4().hex}"
            if doc.get("extends") == doc["id"]:
                doc["extends"] = None
            if old_id in BUILTIN_LAYOUTS and as_copy and doc.get("extends") is None:
                # Independent copy keeps its own rules and does not require parent link.
                pass
        doc["builtin"] = False
        doc.pop("rules", None)
        validated = validate_blueprint_v2(doc, check_images=True)
        write_json(self.custom_path(validated["id"]), validated)
        return validated

    def duplicate(self, layout_id, new_name=None, *, inherit=False):
        """Duplicate any built-in or user layout into a new editable user v2 blueprint."""
        source = self.load_editable(layout_id, check_images=False)
        target_name = (new_name or f"{source['name']}（副本）").strip()
        if inherit:
            return self.create_blueprint(
                name=target_name,
                role=layout_role(source),
                traversal=(source.get("container") or {}).get("traversal", "vertical_scroll"),
                extends=layout_id,
                package=source.get("package"),
            )
        return self.save_blueprint(source, new_name=target_name, as_copy=True)

    def delete(self, layout_id):
        """Delete a user-defined layout file; built-in presets are protected."""
        if layout_id in BUILTIN_LAYOUTS:
            raise ValueError("内置预设布局不可删除")
        path = self.custom_path(layout_id)
        if not path.exists():
            raise ValueError("指定的自定义布局不存在")
        path.unlink()

    def import_package(self, path):
        # Embedded PNG samples make packages portable without archive extraction.
        with Path(path).open("rb") as handle:
            raw = handle.read(9 * 1024 * 1024 + 1)
        if len(raw) > 9 * 1024 * 1024:
            raise ValueError("模板包过大")
        document = validate_layout(json.loads(raw))
        if document.get("version") == 2:
            doc = deepcopy(document)
            # Clear external parent reference if it does not exist locally.
            parent = doc.get("extends")
            if parent and parent not in BUILTIN_LAYOUTS:
                try:
                    self.load(parent, check_images=False)
                except ValueError:
                    doc["extends"] = None
            return self.save_blueprint(doc, as_copy=True)
        return self.save(document["name"], document["base"], document["rules"])

    def export_package(self, layout_id, path):
        doc = load_preset_blueprint(layout_id) if layout_id in BUILTIN_LAYOUTS else self.load(layout_id)
        write_json(path, doc)
