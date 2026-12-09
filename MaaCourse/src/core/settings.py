import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from maacourse.device import ROOT, RUNTIME
from maacourse.diagnostics import LOG_DAYS, LOG_LEVELS, LOG_LIMITS


def write_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(document, file, ensure_ascii=False, indent=2)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class Settings:
    def __init__(self, runtime=RUNTIME):
        self.path = runtime / "settings.json"
        self.defaults = json.loads((ROOT / "config/settings.json").read_text(encoding="utf-8"))
        self.values = dict(self.defaults)
        self.warning = None
        if self.path.exists():
            try:
                saved = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(saved, dict):
                    raise ValueError("设置格式无效")
                for key, default in self.defaults.items():
                    if type(saved.get(key)) is type(default):
                        self.values[key] = saved[key]
            except (OSError, ValueError) as error:
                self.warning = f"设置读取失败，已载入默认值（{error}）"
        if self["theme"] not in {"system", "light", "dark"}:
            self.values["theme"] = "system"
        if self["on_error"] not in {"pause", "continue", "stop"}:
            self.values["on_error"] = "pause"
        if self["scan_recording"] not in {"off", "on_failure", "always"}:
            self.values["scan_recording"] = "on_failure"
        for key, choices in (("log_level", LOG_LEVELS), ("log_days", LOG_DAYS), ("log_limit", LOG_LIMITS)):
            if self[key] not in choices:
                self.values[key] = self.defaults[key]

    def __getitem__(self, key):
        return self.values[key]

    def update(self, **values):
        updated = self.values | values
        if updated != self.values:
            write_json(self.path, updated)
            self.values = updated
