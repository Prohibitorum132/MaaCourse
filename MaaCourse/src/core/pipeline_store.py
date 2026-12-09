"""Persistence manager for built-in and user-defined visual Pipeline graphs."""

from copy import deepcopy
import json
from pathlib import Path
from uuid import uuid4

from maacourse.pipeline_schema import (
    BUILTIN_PIPELINES,
    PIPELINE_ID,
    load_preset_pipeline,
    make_blank_pipeline,
    validate_pipeline,
)

from .settings import write_json


class PipelineStore:
    def __init__(self, runtime):
        self.runtime = Path(runtime).resolve()
        self.root = self.runtime / "pipelines"

    def custom_path(self, pipeline_id: str) -> Path:
        if not isinstance(pipeline_id, str) or not PIPELINE_ID.fullmatch(pipeline_id):
            raise ValueError("流程图编号无效")
        path = self.root / f"{pipeline_id}.json"
        if (not self.root.resolve().is_relative_to(self.runtime) or path.is_symlink()
                or not path.resolve().is_relative_to(self.root.resolve())):
            raise ValueError("流程图文件位置无效")
        return path

    def load(self, pipeline_id: str, *, check_images: bool = False) -> dict:
        if pipeline_id in BUILTIN_PIPELINES:
            return load_preset_pipeline(pipeline_id)
        path = self.custom_path(pipeline_id)
        if not path.is_file():
            raise ValueError(f"找不到流程图 {pipeline_id}")
        doc = validate_pipeline(json.loads(path.read_text(encoding="utf-8")), check_images=check_images)
        if doc["id"] != pipeline_id:
            raise ValueError("流程图编号与文件名不一致")
        return doc

    def list_pipelines(self) -> list[dict]:
        entries = [load_preset_pipeline(pid) for pid in BUILTIN_PIPELINES]
        if self.root.is_dir():
            custom = []
            for path in sorted(self.root.glob("pipeline_*.json")):
                try:
                    custom.append(self.load(path.stem, check_images=False))
                except ValueError:
                    continue
            custom.sort(key=lambda item: item.get("name", ""))
            entries.extend(custom)
        return entries

    def choices(self) -> list[tuple[str, str]]:
        return [(doc["id"], doc["name"]) for doc in self.list_pipelines()]

    def create(self, name: str, *, template_id: str | None = None, description: str = "") -> dict:
        if template_id:
            source = self.load(template_id, check_images=False)
            return self.save(source, new_name=name, as_copy=True)
        doc = make_blank_pipeline(name, description=description)
        write_json(self.custom_path(doc["id"]), doc)
        return doc

    def save(self, document: dict, *, new_name: str | None = None, as_copy: bool = False) -> dict:
        doc = deepcopy(document)
        if new_name is not None:
            doc["name"] = new_name.strip()
        if as_copy or doc.get("id") in BUILTIN_PIPELINES or not PIPELINE_ID.fullmatch(str(doc.get("id", ""))):
            doc["id"] = f"pipeline_{uuid4().hex}"
        doc["builtin"] = False
        validated = validate_pipeline(doc, check_images=True)
        write_json(self.custom_path(validated["id"]), validated)
        return validated

    def delete(self, pipeline_id: str) -> None:
        if pipeline_id in BUILTIN_PIPELINES:
            raise ValueError("内置预设流程图不可删除")
        path = self.custom_path(pipeline_id)
        if not path.exists():
            raise ValueError("指定的流程图不存在")
        path.unlink()

    @staticmethod
    def referenced_pipeline_ids(document: dict) -> list[str]:
        refs: list[str] = []
        for node in document.get("nodes", []):
            if node.get("type") == "call_pipeline":
                ref = str((node.get("params") or {}).get("pipeline_id") or "").strip()
                if ref and ref not in refs:
                    refs.append(ref)
        return refs

    def find_callers(self, pipeline_id: str) -> list[tuple[dict, dict]]:
        """Find all saved pipelines that call `pipeline_id` via a call_pipeline node."""
        callers: list[tuple[dict, dict]] = []
        for doc in self.list_pipelines():
            if doc["id"] == pipeline_id:
                continue
            for node in doc.get("nodes", []):
                if node.get("type") == "call_pipeline":
                    if (node.get("params") or {}).get("pipeline_id") == pipeline_id:
                        callers.append((doc, node))
        return callers

    def entry_nodes_for(self, pipeline_id: str) -> list[tuple[str, str]]:
        """Return selectable entry nodes inside a target pipeline: start, sub_entry nodes first, then other nodes."""
        try:
            doc = self.load(pipeline_id, check_images=False)
        except ValueError:
            return [("start", "从头开始 (start)")]
        entries: list[tuple[str, str]] = []
        start_node = next((n for n in doc["nodes"] if n["type"] == "start"), None)
        if start_node is not None:
            entries.append((start_node["id"], f"从头开始 ({start_node['id']})"))
        for n in doc["nodes"]:
            if n["type"] == "sub_entry":
                ename = str((n.get("params") or {}).get("entry_name") or n["title"]).strip()
                entries.append((n["id"], f"★ 外部入口：{ename} ({n['id']})"))
        for n in doc["nodes"]:
            if n["type"] not in {"start", "sub_entry", "end"}:
                entries.append((n["id"], f"{n['title']} ({n['id']})"))
        return entries or [("start", "从头开始 (start)")]

    def _collect_bundle_docs(self, pipeline_id: str) -> list[dict]:
        """Collect the entry pipeline plus all transitively referenced custom pipelines."""
        visited: set[str] = set()
        ordered: list[dict] = []

        def visit(pid: str):
            if pid in visited:
                return
            visited.add(pid)
            doc = self.load(pid, check_images=False)
            ordered.append(doc)
            for ref in self.referenced_pipeline_ids(doc):
                if ref not in BUILTIN_PIPELINES:
                    try:
                        visit(ref)
                    except ValueError:
                        continue

        visit(pipeline_id)
        return ordered

    def export_package(self, pipeline_id: str, path) -> None:
        write_json(path, self.load(pipeline_id, check_images=False))

    def export_bundle(self, pipeline_id: str, path) -> int:
        """Export a pipeline and all referenced custom sub-pipelines into one portable bundle JSON."""
        docs = self._collect_bundle_docs(pipeline_id)
        if len(docs) == 1:
            write_json(path, docs[0])
            return 1
        bundle = {
            "bundle_version": 1,
            "entry_id": docs[0]["id"],
            "pipelines": docs,
        }
        write_json(path, bundle)
        return len(docs)

    def import_bundle_data(self, payload: dict) -> tuple[dict, list[dict]]:
        """Import either a single pipeline dict or a multi-file bundle dict, remapping cross-file IDs cleanly."""
        if not isinstance(payload, dict):
            raise ValueError("导入的 JSON 格式无效")
        if payload.get("bundle_version") == 1 and isinstance(payload.get("pipelines"), list):
            raw_docs = payload["pipelines"]
            if not raw_docs or len(raw_docs) > 30:
                raise ValueError("流程包需包含 1–30 个流程文件")
            validated = [validate_pipeline(deepcopy(d), check_images=True) for d in raw_docs]
            # Map every custom pipeline ID in the bundle to a fresh unique ID so imports never clobber existing files.
            id_map: dict[str, str] = {}
            for d in validated:
                old_id = d["id"]
                if old_id not in BUILTIN_PIPELINES:
                    id_map[old_id] = f"pipeline_{uuid4().hex}"
            saved_docs: list[dict] = []
            entry_old_id = str(payload.get("entry_id") or validated[0]["id"])
            entry_saved: dict | None = None
            for d in validated:
                old_id = d["id"]
                new_id = id_map.get(old_id)
                if new_id is None:
                    # Built-in preset included in bundle -> save as a fresh copy if it's the entry
                    new_id = f"pipeline_{uuid4().hex}"
                d["id"] = new_id
                d["builtin"] = False
                for node in d.get("nodes", []):
                    if node.get("type") == "call_pipeline":
                        ref = (node.get("params") or {}).get("pipeline_id")
                        if ref in id_map:
                            node["params"]["pipeline_id"] = id_map[ref]
                clean = validate_pipeline(d, check_images=True)
                write_json(self.custom_path(clean["id"]), clean)
                saved_docs.append(clean)
                if old_id == entry_old_id:
                    entry_saved = clean
            return entry_saved or saved_docs[0], saved_docs

        doc = validate_pipeline(payload, check_images=True)
        saved = self.save(doc, as_copy=True)
        return saved, [saved]

    def import_bundle(self, path) -> tuple[dict, list[dict]]:
        raw = Path(path).read_bytes()
        if len(raw) > 16 * 1024 * 1024:
            raise ValueError("流程图包过大")
        return self.import_bundle_data(json.loads(raw))

    def import_package(self, path) -> dict:
        entry, _all = self.import_bundle(path)
        return entry
