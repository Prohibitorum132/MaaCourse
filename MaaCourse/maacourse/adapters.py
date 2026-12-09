import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .course import DEFAULT_COURSE, load_course
from .device import RESOURCES, CourseError
from .navigation import CourseNavigation


@dataclass(frozen=True)
class AppAdapter:
    resources: Path
    load_course: Callable
    navigation: Callable


ADAPTERS = {"chaoxing": AppAdapter(RESOURCES, load_course, CourseNavigation)}


def get_adapter(course_path=None):
    path = Path(course_path) if course_path else DEFAULT_COURSE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        adapter_id = data.get("adapter", "chaoxing")
        if not isinstance(adapter_id, str) or adapter_id not in ADAPTERS:
            raise ValueError(f"未注册 App 适配器 {adapter_id}")
        return ADAPTERS[adapter_id]
    except (AttributeError, OSError, ValueError) as error:
        raise CourseError(f"无法加载 {path.name} 的课程适配器（{error}）") from error
