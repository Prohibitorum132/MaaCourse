"""Device and app environment self-check before running automation."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from time import time

import numpy as np

from .device import CourseError, ROOT, RecognitionError, android_network_state, read_config


APP_PACKAGE = "com.chaoxing.mobile"
ASPECT_MIN = 1.70
ASPECT_MAX = 1.80
DARK_BRIGHTNESS_THRESHOLD = 85.0
ANCHOR_WARN_DELTA = 0.05
SHELL_TIMEOUT_MS = 3000
ANCHOR_NAMES = ("my_courses", "course_list")
LEVEL_SEVERITY = {"ok": 0, "warn": 1, "block": 2}


@dataclass(frozen=True)
class Check:
    key: str            # "aspect" | "night_mode" | "font_scale" | "app_version" | "network" | "anchors"
    level: str          # "ok" | "warn" | "block"
    message: str
    value: str | None = None

    def to_json(self) -> dict:
        return {
            "key": self.key,
            "level": self.level,
            "message": self.message,
            "value": self.value,
        }

    @classmethod
    def from_json(cls, data: dict) -> "Check":
        return cls(
            key=str(data.get("key", "")),
            level=str(data.get("level", "warn")),
            message=str(data.get("message", "")),
            value=data.get("value"),
        )


@dataclass(frozen=True)
class EnvironmentReport:
    checks: tuple[Check, ...]
    captured_at: float

    def level(self) -> str:
        if not self.checks:
            return "ok"
        return max((check.level for check in self.checks), key=lambda item: LEVEL_SEVERITY.get(item, 0))

    def by_level(self, level: str) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if check.level == level)

    def blocking_summary(self) -> str:
        messages = [check.message for check in self.by_level("block")]
        return "；".join(messages)

    def to_json(self) -> dict:
        return {
            "level": self.level(),
            "captured_at": self.captured_at,
            "checks": [check.to_json() for check in self.checks],
        }

    @classmethod
    def from_json(cls, data: dict | str | None) -> "EnvironmentReport | None":
        if not data:
            return None
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError:
                return None
        if not isinstance(data, dict):
            return None
        checks = tuple(Check.from_json(item) for item in data.get("checks", ()) if isinstance(item, dict))
        captured_at = float(data.get("captured_at", 0.0))
        return cls(checks=checks, captured_at=captured_at)


def load_verified_versions(path: Path | None = None) -> dict[str, list[str]]:
    source = Path(path) if path is not None else ROOT / "config" / "verified_versions.json"
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {"chaoxing": []}


def _run_shell(device, command: str, *, dispatch=None) -> tuple[bool, str | None]:
    controller = getattr(device, "controller", None)
    if controller is None or not hasattr(controller, "post_shell"):
        return False, None
    try:
        if hasattr(device, "wait_job"):
            job = device.wait_job(lambda: controller.post_shell(command, timeout=SHELL_TIMEOUT_MS), dispatch)
        else:
            job = controller.post_shell(command, timeout=SHELL_TIMEOUT_MS).wait()
    except (TimeoutError, CourseError, OSError):
        return False, None
    if job is None or not getattr(job, "succeeded", False):
        return False, None
    output = job.get()
    return True, "" if output is None else str(output).strip()


def _check_aspect(frame) -> Check:
    if not isinstance(frame, np.ndarray) or frame.ndim < 2 or not frame.size:
        return Check("aspect", "warn", "未能获取有效截图尺寸", None)
    height, width = int(frame.shape[0]), int(frame.shape[1])
    if width <= 0 or height <= 0:
        return Check("aspect", "warn", f"截图尺寸异常（{width}×{height}）", f"{width}x{height}")
    if width > height:
        return Check("aspect", "block", f"当前为横屏（{width}×{height}），请将模拟器切换为竖屏（如 720×1280）",
                     f"{width}x{height}")
    ratio = height / width
    if ASPECT_MIN <= ratio <= ASPECT_MAX:
        return Check("aspect", "ok", f"竖屏比例正常（{width}×{height}，{ratio:.2f}）", f"{width}x{height}")
    return Check("aspect", "warn", f"竖屏比例为 {ratio:.2f}（推荐 1.70–1.80，接近 16:9）", f"{width}x{height}")


def _foreground_activity(device, *, dispatch=None) -> str | None:
    if hasattr(device, "foreground_activity"):
        try:
            act = device.foreground_activity(dispatch=dispatch) if dispatch is not None else device.foreground_activity()
            return act or None
        except (TimeoutError, CourseError, OSError, TypeError):
            pass
    ok, raw = _run_shell(device, "dumpsys activity activities", dispatch=dispatch)
    if not ok or not raw:
        return None
    match = re.search(r"(?:topResumedActivity|mResumedActivity)\s*[=:][^\n]*?\bu\d+\s+([\w.]+/[\w.$]+)", raw)
    return match.group(1) if match else None


def _foreground_package(device, *, dispatch=None) -> str | None:
    if hasattr(device, "foreground_package"):
        try:
            pkg = device.foreground_package(dispatch=dispatch) if dispatch is not None else device.foreground_package()
            return pkg or None
        except (TimeoutError, CourseError, OSError, TypeError):
            pass
    act = _foreground_activity(device, dispatch=dispatch)
    return act.split("/", 1)[0] if act else None


def _check_night_mode(device, frame, *, app_package: str = APP_PACKAGE, dispatch=None) -> Check:
    from .player import PLAYER_ACTIVITY

    ok, raw = _run_shell(device, "settings get secure ui_night_mode", dispatch=dispatch)
    brightness = None
    if isinstance(frame, np.ndarray) and frame.ndim == 3 and frame.size:
        brightness = float(frame[::4, ::4].mean())

    if ok and raw == "2":
        detail = f"ui_night_mode=2" + (f", brightness={brightness:.0f}" if brightness is not None else "")
        return Check("night_mode", "block", "检测到系统深色模式，请切换为浅色模式后再运行", detail)
    if brightness is not None and brightness < DARK_BRIGHTNESS_THRESHOLD:
        fg_act = _foreground_activity(device, dispatch=dispatch)
        fg_pkg = fg_act.split("/", 1)[0] if fg_act else _foreground_package(device, dispatch=dispatch)
        if fg_act and fg_act.endswith(PLAYER_ACTIVITY):
            if ok and raw in {"0", "1"}:
                return Check(
                    "night_mode",
                    "ok",
                    "浅色模式正常（当前处于视频播放界面，已忽略视频暗场亮度）",
                    f"ui_night_mode={raw}, fg={fg_act}",
                )
            return Check(
                "night_mode",
                "warn",
                "当前处于视频播放界面，已跳过暗色背景检测，请确认学习通为浅色模式",
                f"fg={fg_act}, brightness={brightness:.0f}",
            )
        if fg_pkg is not None and fg_pkg != app_package:
            if ok and raw in {"0", "1"}:
                return Check(
                    "night_mode",
                    "ok",
                    "浅色模式正常（当前停留在桌面或其他应用，已忽略壁纸亮度）",
                    f"ui_night_mode={raw}, fg={fg_pkg}",
                )
            return Check(
                "night_mode",
                "warn",
                "当前未处于学习通界面，已跳过暗色背景检测，请确认学习通为浅色模式",
                f"fg={fg_pkg}, brightness={brightness:.0f}",
            )
        return Check("night_mode", "block", f"检测到暗色背景（平均亮度 {brightness:.0f}），请关闭深色模式后再运行",
                     f"brightness={brightness:.0f}")
    if ok and raw in {"0", "1"}:
        return Check("night_mode", "ok", "浅色模式正常", f"ui_night_mode={raw}")
    return Check("night_mode", "warn", "未能读取系统深色模式设置，请确认学习通为浅色模式", raw if ok and raw else None)


def _check_font_scale(device, *, dispatch=None) -> Check:
    ok, raw = _run_shell(device, "settings get system font_scale", dispatch=dispatch)
    if not ok or not raw:
        return Check("font_scale", "warn", "未能读取系统字体缩放设置", None)
    try:
        scale = float(raw)
    except ValueError:
        return Check("font_scale", "warn", f"系统字体缩放为 {raw}（建议使用标准大小 1.0）", raw)
    if abs(scale - 1.0) < 1e-3:
        return Check("font_scale", "ok", "系统字体缩放正常（1.0）", raw)
    return Check("font_scale", "warn", f"系统字体缩放为 {raw}（建议设为 1.0），可能影响识别准确度", raw)


def _check_app_version(device, verified_versions, *, app_package: str = APP_PACKAGE, dispatch=None) -> Check:
    if not isinstance(app_package, str) or not re.fullmatch(r"[A-Za-z0-9_.]+", app_package):
        return Check("app_version", "block", "无效的应用包名配置", str(app_package))
    allowed = verified_versions.get("chaoxing", ()) if isinstance(verified_versions, dict) else (verified_versions or ())
    controller = getattr(device, "controller", None)
    if controller is not None and hasattr(controller, "post_shell"):
        ok, raw = _run_shell(device, f"dumpsys package {app_package}", dispatch=dispatch)
        if not ok:
            return Check("app_version", "warn", "读取学习通版本超时或失败", None)
        match = re.search(r"^\s*versionName=(\S+)", raw or "", re.MULTILINE)
        version = match.group(1) if match else None
    elif hasattr(device, "package_version"):
        try:
            version = device.package_version(app_package)
        except (TimeoutError, CourseError, OSError):
            return Check("app_version", "warn", "读取学习通版本超时或失败", None)
    else:
        return Check("app_version", "warn", "无法读取学习通版本", None)

    if not version:
        return Check("app_version", "block", "未检测到学习通（com.chaoxing.mobile），请先安装学习通", None)
    if version in allowed:
        return Check("app_version", "ok", f"学习通版本 {version}（已验证）", version)
    return Check("app_version", "warn", f"学习通版本 {version} 不在已验证列表中，页面识别可能存在差异", version)


def _check_network(device, *, dispatch=None) -> Check:
    controller = getattr(device, "controller", None)
    if controller is not None and hasattr(controller, "post_shell"):
        ok, raw = _run_shell(device, "dumpsys connectivity", dispatch=dispatch)
        if not ok:
            return Check("network", "warn", "读取模拟器网络状态超时或失败", None)
        state = android_network_state(raw or "")
    elif hasattr(device, "network_state"):
        try:
            state = device.network_state()
        except (TimeoutError, CourseError, OSError):
            return Check("network", "warn", "读取模拟器网络状态超时或失败", None)
    else:
        return Check("network", "warn", "无法读取模拟器网络状态", None)

    if state == "validated_default_network":
        return Check("network", "ok", "模拟器网络连接正常", state)
    if state == "no_default_network":
        return Check("network", "block", "模拟器没有默认网络连接，请检查网络后再运行", state)
    return Check("network", "warn", "模拟器网络连通性未确认（非 validated 状态）", state)


def _check_anchors(device, frame, *, common=None) -> Check:
    if not isinstance(frame, np.ndarray) or not frame.size or not hasattr(device, "match"):
        return Check("anchors", "ok", "未执行公共锚点检测", None)
    specs = common if common is not None else read_config("recognition.json")
    passed = []
    near_miss = []
    for name in ANCHOR_NAMES:
        spec = specs.get(name)
        if not spec:
            continue
        threshold = float(spec["threshold"])
        probe_threshold = max(0.0, round(threshold - ANCHOR_WARN_DELTA, 4))
        try:
            hits = device.match(
                frame,
                f"chaoxing/{name}.png",
                spec["roi"],
                probe_threshold,
                method=spec.get("method", 5),
                green_mask=spec.get("green_mask", False),
            )
        except (RecognitionError, CourseError, OSError):
            return Check("anchors", "warn", "公共锚点模板匹配失败", None)
        best = max(hits, key=lambda hit: hit.score, default=None)
        if best is None:
            continue
        if best.score >= threshold:
            passed.append((best.score, name, threshold))
        else:
            near_miss.append((best.score, name, threshold))

    if passed:
        score, name, _ = max(passed)
        return Check("anchors", "ok", f"公共锚点匹配正常（{name}: {score:.2f}）", f"{name}:{score:.3f}")
    if near_miss:
        score, name, threshold = max(near_miss)
        return Check(
            "anchors",
            "warn",
            f"公共锚点分数接近阈值下沿（{name}: {score:.2f} < {threshold:.2f}），学习通界面可能已改版",
            f"{name}:{score:.3f}",
        )
    return Check("anchors", "ok", "当前画面不在首页或「我学的课」，跳过公共锚点检查", None)


def inspect_environment(
    nav_or_device,
    *,
    verified_versions=None,
    frame=None,
    app_package: str = APP_PACKAGE,
    dispatch=None,
    common=None,
) -> EnvironmentReport:
    """Run non-invasive environment checks against a device or CourseNavigation."""
    if hasattr(nav_or_device, "device"):
        nav = nav_or_device
        device = nav.device
        common = common if common is not None else getattr(nav, "common", None)
        if frame is None:
            try:
                frame = nav.capture()
            except (CourseError, OSError):
                frame = None
    else:
        device = nav_or_device
        if frame is None and hasattr(device, "screenshot"):
            try:
                frame = device.screenshot(dispatch=dispatch) if dispatch is not None else device.screenshot()
            except (CourseError, OSError):
                frame = None

    versions = load_verified_versions() if verified_versions is None else verified_versions
    checks = (
        _check_aspect(frame),
        _check_night_mode(device, frame, app_package=app_package, dispatch=dispatch),
        _check_font_scale(device, dispatch=dispatch),
        _check_app_version(device, versions, app_package=app_package, dispatch=dispatch),
        _check_network(device, dispatch=dispatch),
        _check_anchors(device, frame, common=common),
    )
    return EnvironmentReport(checks=checks, captured_at=time())
