import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from PIL import Image, PngImagePlugin

from maacourse.adapters import get_adapter
from maacourse.course import save_course
from maacourse.device import CourseError, RESOURCES, ROOT, RUNTIME
from maacourse.layouts import DEFAULT_LAYOUTS, DIRECTORY, PREVIEW_ONLY, course_layouts, preview_only

from .layout_store import LayoutStore
from .settings import write_json


IMAGE_ROOT = RESOURCES / "image"
CUSTOM_SAMPLES = IMAGE_ROOT / "custom"


@dataclass(frozen=True)
class Course:
    id: str
    path: Path
    document: dict
    error: str = ""
    runtime: Path = RUNTIME
    _preview_only: bool | None = None

    @property
    def name(self):
        return self.document.get("name") or self.path.stem

    @property
    def chapters(self):
        return [chapter for chapter in self.document.get("chapters", []) if chapter.get("enabled", True)]

    @property
    def preview_only(self):
        if self._preview_only is not None:
            return self._preview_only
        return preview_only(self.document, self.runtime)

    @property
    def block_reason(self):
        return self.error or (PREVIEW_ONLY if self.preview_only else "")


class CourseManager:
    def __init__(self, runtime=RUNTIME):
        self.runtime = runtime
        self.index = runtime / "courses.json"
        self.layouts = LayoutStore(runtime)
        self.warning = None
        self.records = []
        sources = [self.index, ROOT / "config/courses.json"] if self.index.exists() else [ROOT / "config/courses.json"]
        for source in sources:
            try:
                records = json.loads(source.read_text(encoding="utf-8"))
                if not isinstance(records, list) or any(not isinstance(row, dict) or not isinstance(row.get("path"), str)
                                                         or not isinstance(row.get("id"), str) for row in records):
                    raise ValueError("课程索引格式无效")
                self.records = records
                break
            except (OSError, ValueError) as error:
                self.warning = f"读取课程库失败（{error}）"

    def courses(self):
        courses = []
        for row in self.records:
            path = (ROOT / row["path"]).resolve()
            try:
                document = get_adapter(path).load_course(path, include_disabled=True, runtime=self.runtime)
                is_preview = preview_only(document, self.runtime)
                courses.append(Course(row["id"], path, document, runtime=self.runtime, _preview_only=is_preview))
            except (CourseError, OSError, ValueError) as error:
                courses.append(Course(row["id"], path, {}, str(error), runtime=self.runtime, _preview_only=False))
        return courses

    def import_course(self, filename):
        path = Path(filename).resolve()
        existing = next((row for row in self.records if (ROOT / row["path"]).resolve() == path), None)
        if existing:
            return existing["id"]
        get_adapter(path).load_course(path, runtime=self.runtime)
        course_id = uuid4().hex
        self.commit([*self.records, {"id": course_id, "path": str(path)}])
        return course_id

    def save(self, document, existing=None):
        self.check_layouts(document)
        if existing:
            save_course(existing.path, document, runtime=self.runtime)
            return existing.id
        course_id = uuid4().hex
        path = self.runtime / "courses" / f"{course_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        save_course(path, document, runtime=self.runtime)
        try:
            self.commit([*self.records, {"id": course_id, "path": str(path)}])
        except OSError:
            path.unlink()
            raise
        return course_id

    def check_layouts(self, document):
        preview_only(document, self.runtime)

    def remove(self, course_id):
        self.commit([row for row in self.records if row["id"] != course_id])

    def commit(self, records):
        write_json(self.index, records)
        self.records = records

    @staticmethod
    def document(course=None):
        if not course:
            return {"name": "", "adapter": "chaoxing", "template_root": ".", "entry": {}, "title": {},
                    "layouts": dict(DEFAULT_LAYOUTS), "title_aliases": [], "chapter_scope": "all",
                    "chapter_roi": [0.119, 0.20, 0.51, 0.79], "chapter_threshold": 0.71,
                    "badge_offset": [-34, 17], "chapters": []}
        doc = json.loads(json.dumps(course.document))
        doc.setdefault("layouts", dict(DEFAULT_LAYOUTS))
        doc.setdefault("title_aliases", [])
        root = Path(doc["template_root"])
        for spec in (doc["entry"], doc["title"], *doc["chapters"]):
            if spec.get("template"):
                spec["template"] = (root / spec["template"]).as_posix()
        doc["template_root"] = "."
        return doc


def sample_metadata(template):
    with Image.open(IMAGE_ROOT / template) as image:
        return json.loads(image.info.get("MaaCourse", "{}"))


def save_sample(image, spec, template=None):
    template = template or f"custom/sample-{uuid4().hex[:12]}.png"
    path = IMAGE_ROOT / template
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("MaaCourse", json.dumps(spec, ensure_ascii=False))
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as file:
            temporary = Path(file.name)
            image.save(file, format="PNG", pnginfo=metadata)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {"template": template, "roi": spec["roi"], "threshold": spec["threshold"]}
