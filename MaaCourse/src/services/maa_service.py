from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path

import numpy as np
from PIL import Image

from maacourse.device import CourseError, MaaDevice, connect_adb_address, find_devices
from maacourse.navigation import CourseNavigation


def framework_version() -> str:
    try:
        ver = package_version("maafw").lstrip("vV").strip()
        return f"MaaFramework {ver}" if ver else "MaaFramework"
    except (PackageNotFoundError, OSError, ValueError):
        return "MaaFramework"


def discover(adb):
    return list({device.address: device for device in find_devices(adb or None)}.values())


def connect(adb, address, reconnect):
    adb = adb.strip() or None
    address = address.strip()
    candidates = discover(adb)
    selected = next((device for device in candidates if device.address == address), None)
    if not address and len(candidates) == 1:
        selected = candidates[0]
    if address and ":" in address and selected is None:
        executable = adb or next((str(device.adb_path) for device in candidates), None)
        if not executable or not Path(executable).is_file():
            raise CourseError("手动连接新地址需要先选择模拟器安装目录里的 adb.exe")
        if not connect_adb_address(executable, address):
            raise CourseError("未能连接该 ADB 地址，请检查端口并确认模拟器已启用 ADB")
        adb = executable
    device = MaaDevice.connect_discovered(selected) if selected else MaaDevice.connect(adb, address or None)
    device.auto_reconnect = reconnect
    return device, capture(device)


def capture(device):
    return Image.fromarray(np.ascontiguousarray(device.screenshot()[:, :, ::-1]))


def capture_for_analysis(device):
    frame = device.screenshot()
    picture = Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]))
    selection = None
    try:
        nav = CourseNavigation(device)
        if nav.quiz_ready(frame):
            tab = nav.common_best(frame, "quiz_active")
            _, top, _, height = tab.box
            left = round(picture.width * 0.035)
            start = top + height + 8
            selection = (left, start, picture.width - 2 * left, round(picture.height * 0.985) - start)
    except CourseError:
        pass  # Keep the screenshot available for manual selection.
    return picture, selection


def match_sample(device, screenshot, template, roi, threshold):
    key = "diagnostics/preview.png"
    if not device.resource.override_image(key, np.ascontiguousarray(np.asarray(template.convert("RGB"))[:, :, ::-1])):
        raise CourseError("Maa 无法加载当前样本")
    frame = np.ascontiguousarray(np.asarray(screenshot.convert("RGB"))[:, :, ::-1])
    hits = device.match(frame, key, roi, threshold)
    return max(hits, key=lambda item: item.score, default=None)
