import json
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile

from .device import RESOURCES, ROOT, RUNTIME, CourseError
from .layouts import PREVIEW_ONLY, content_rules, preview_only
from .viewport import validate_scan_budget


DEFAULT_COURSE = ROOT / "config" / "course.json"
DEFAULT_CHAPTER_ROI = [0.119, 0.20, 0.51, 0.79]
DEFAULT_CHAPTER_THRESHOLD = 0.71
DEFAULT_BADGE_OFFSET = [-34, 17]
CHAPTER_ID_PATTERN = re.compile(r"^[0-9]{1,3}(?:\.[0-9]{1,3}){0,3}$")
MAX_CHAPTER_SCOPE = 500


def validate_chapter_scope(scope):
    if scope == "all":
        return "all"
    if not isinstance(scope, list):
        raise ValueError("chapter_scope 必须为 'all' 或章节编号列表")
    if not scope:
        raise ValueError("章节范围不能为空")
    if len(scope) > MAX_CHAPTER_SCOPE:
        raise ValueError(f"章节范围最多包含 {MAX_CHAPTER_SCOPE} 项")
    seen = set()
    for item in scope:
        if not isinstance(item, str) or not CHAPTER_ID_PATTERN.fullmatch(item):
            raise ValueError(f"章节范围包含无效编号 {item!r}")
        if item in seen:
            raise ValueError(f"章节范围包含重复编号 {item}")
        seen.add(item)
    return list(scope)


def resolve_chapter_scope(course):
    """Return None for 'all' (unrestricted), or a set of allowed chapter IDs."""
    scope = course.get("chapter_scope")
    if scope == "all":
        return None
    if isinstance(scope, list):
        return set(scope)
    enabled = [chapter["id"] for chapter in course.get("chapters", ()) if chapter.get("enabled", True)]
    return set(enabled) if enabled else None


def save_course(path, document, *, runtime=RUNTIME):
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, suffix=".json", delete=False) as file:
            temporary = Path(file.name)
            json.dump(document, file, ensure_ascii=False, indent=2)
            file.write("\n")
        course = load_course(temporary, runtime=runtime)
        temporary.replace(path)
        return course
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def valid_roi(roi):
    x, y, width, height = roi
    return (0 <= x < 1 and 0 <= y < 1 and 0 < width <= 1 and 0 < height <= 1
            and x + width <= 1.000001 and y + height <= 1.000001)


def load_course(path=None, *, include_disabled=False, runtime=RUNTIME):
    path = Path(path) if path else DEFAULT_COURSE
    image_root = (RESOURCES / "image").resolve()

    def safe_relative(value):
        if not isinstance(value, str) or not value or "\x00" in value:
            return False
        relative = PurePosixPath(value)
        return "\\" not in value and ":" not in value and not relative.is_absolute() and ".." not in relative.parts

    def check_template(root, value, *, required=True):
        if not safe_relative(value):
            raise ValueError("课程模板路径无效")
        template = (image_root / root / value).resolve()
        if not template.is_relative_to(image_root) or template.suffix.lower() != ".png":
            raise ValueError("课程模板路径无效")
        if required and not template.is_file():
            raise ValueError(f"未找到课程模板 {value}")

    try:
        course = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(course, dict):
            raise ValueError("课程配置必须为 JSON 对象")
        preview_only(course, runtime)
        if "content_rules" in course:
            # Normalized rules are what the runtime matches, so keep only validated fields.
            course["content_rules"] = content_rules(course)
        for pkey, plabel in (("pipeline", "章节学习流程图"), ("entry_pipeline", "进入课程流程图")):
            if pkey in course and course[pkey] is not None:
                from .pipeline_schema import BUILTIN_PIPELINES, PIPELINE_ID

                pid = course[pkey]
                if not isinstance(pid, str) or not (pid in BUILTIN_PIPELINES or PIPELINE_ID.fullmatch(pid)):
                    raise ValueError(f"课程绑定的{plabel}编号无效")
        if "entry_pipeline_full_course" in course and type(course["entry_pipeline_full_course"]) is not bool:
            raise ValueError("entry_pipeline_full_course 必须为布尔值")
        root = course.setdefault("template_root", ".")
        if not isinstance(course["name"], str) or not course["name"].strip() or not safe_relative(root):
            raise ValueError("课程名称或模板目录无效")
        for key in ("entry", "title"):
            spec = course.setdefault(key, {})
            if not isinstance(spec, dict):
                raise ValueError(f"{key} 配置无效")
            if spec == {}:
                continue
            check_template(root, spec["template"])
            if not valid_roi(spec["roi"]) or not 0 < spec["threshold"] <= 1:
                raise ValueError(f"{key} 的搜索区域或阈值无效")
        course.setdefault("chapter_roi", list(DEFAULT_CHAPTER_ROI))
        course.setdefault("chapter_threshold", DEFAULT_CHAPTER_THRESHOLD)
        course.setdefault("badge_offset", list(DEFAULT_BADGE_OFFSET))
        if not valid_roi(course["chapter_roi"]) or not 0 < course["chapter_threshold"] <= 1:
            raise ValueError("章节搜索区域或阈值无效")
        offsets = course["badge_offset"]
        if len(offsets) != 2 or not all(type(offset) is int for offset in offsets):
            raise ValueError("章节任务标记偏移量无效")
        chapters = course.setdefault("chapters", [])
        if not isinstance(chapters, list):
            raise ValueError("章节列表必须为数组")
        identifiers = set()
        for chapter in chapters:
            chapter_id = chapter["id"]
            if not isinstance(chapter_id, str) or not chapter_id.strip() or chapter_id in identifiers:
                raise ValueError("章节 ID 无效或重复")
            identifiers.add(chapter_id)
            if type(chapter.get("enabled", True)) is not bool:
                raise ValueError(f"章节 {chapter_id} 的 enabled 值必须为 true 或 false")
            if not isinstance(chapter.get("name", ""), str):
                raise ValueError(f"章节 {chapter_id} 的名称必须为文字")
            if "template" in chapter and chapter["template"] != "" and not safe_relative(chapter["template"]):
                raise ValueError(f"章节 {chapter_id} 的模板路径无效")
            if not chapter.get("enabled", True) and chapter.get("template"):
                check_template(root, chapter["template"], required=False)
            if chapter.get("enabled", True) and chapter.get("template"):
                check_template(root, chapter["template"])
                if not valid_roi(chapter.get("roi", course["chapter_roi"])) or not 0 < chapter.get("threshold", course["chapter_threshold"]) <= 1:
                    raise ValueError(f"章节 {chapter_id} 的搜索区域或阈值无效")
                selected_offsets = chapter.get("badge_offset", offsets)
                if len(selected_offsets) != 2 or not all(type(offset) is int for offset in selected_offsets):
                    raise ValueError(f"章节 {chapter_id} 的任务标记偏移量无效")
        if "chapter_scope" in course:
            course["chapter_scope"] = validate_chapter_scope(course["chapter_scope"])
        if "scan_budget" in course:
            course["scan_budget"] = validate_scan_budget(course)
        enabled = [chapter for chapter in chapters if chapter.get("enabled", True)]
        if not include_disabled:
            course["chapters"] = enabled
        return course
    except (ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise CourseError(f"无法读取课程配置 {path.name}（{error}）") from error


def require_automation(course, *, runtime=RUNTIME):
    if preview_only(course, runtime):
        raise CourseError(PREVIEW_ONLY)
    return course
