import json
import os
import re
import sys
from base64 import b64encode
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from subprocess import TimeoutExpired, run
from threading import Lock
from time import sleep
from uuid import uuid4

from maa.controller import AdbController
from maa.define import LoggingLevelEnum, MaaAdbInputMethodEnum
from maa.pipeline import JOCR, JRecognitionType, JTemplateMatch
from maa.resource import Resource
from maa.tasker import Tasker
from maa.toolkit import Toolkit

from .control import CourseError, LeaseBusy, exclusive_file
from .device_worker import ControllerProxy, DeviceWorker, ResourceProxy
from .diagnostics import apply_log_level


ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "resource"
RUNTIME = ROOT / ".maacourse"
TEXT_IME_PACKAGE = "org.maacourse.editorlab"
TEXT_IME = TEXT_IME_PACKAGE + "/.EditorLabIme"
Box = tuple[int, int, int, int]
Roi = tuple[float, float, float, float]
_toolkit_lock = Lock()
_toolkit_ready = False


class AdbDisconnected(CourseError):
    category = "adb_disconnected"


class RecognitionError(CourseError):
    category = "page_recognition"


class TextInputError(CourseError):
    category = "text_input"
    messages = {
        "IME_UNAVAILABLE": "Editor Lab 输入法未响应，请检查是否已安装并启用",
        "IME_OUTDATED": "请安装当前版本的 Editor Lab APK 后重试",
        "IME_RESTORE_FAILED": "未能恢复模拟器原输入法，请在 Android 设置中检查",
        "WINDOW_NOT_READY": "Android 窗口尚未就绪",
        "NO_EDITOR": "指定应用没有可用的文本输入焦点",
        "FOCUS_CHANGED": "文本输入焦点已切换",
        "FOCUS_NOT_MOVED": "点击后未确认填空框取得新焦点",
        "UNREADABLE": "无法读取输入框的完整内容",
        "EXISTING": "输入框已有其他内容，请人工核对",
        "REJECTED": "Android 拒绝写入文本",
        "NOT_VERIFIED": "未能核实写入后的完整文本，请核对输入框",
        "BAD_TEXT": "当前输入通道不支持这段文本",
        "BAD_RESPONSE": "文本输入组件返回了无效结果",
    }

    def __init__(self, status):
        self.status = status
        super().__init__(self.messages.get(status, self.messages["BAD_RESPONSE"]))


def parse_android_playback_signals(dump: str, package: str = "com.chaoxing.mobile") -> dict:
    """Parse combined `dumpsys audio` + `dumpsys media_session` + `dumpsys power` output."""
    if not isinstance(dump, str) or not dump:
        return {"audio_active": False, "media_state": None, "position_sec": None, "wake_lock": False}

    parts = dump.split("===MS===", 1)
    audio_section = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    ms_parts = rest.split("===PW===", 1)
    media_section = ms_parts[0]
    power_section = ms_parts[1] if len(ms_parts) > 1 else ""

    audio_active = any(package in line and "state:started" in line for line in audio_section.splitlines())

    media_state = None
    position_sec = None
    state_map = {"3": "playing", "2": "paused", "6": "buffering", "1": "stopped"}
    in_pkg_block = False
    for line in media_section.splitlines():
        if package in line and ("package=" in line or "MediaSession" in line or line.strip().startswith(package)):
            in_pkg_block = True
        elif in_pkg_block and line and not line[0].isspace():
            in_pkg_block = False
        if in_pkg_block and "PlaybackState" in line:
            m_state = re.search(r"state=(\d+)", line)
            if m_state and m_state.group(1) in state_map:
                media_state = state_map[m_state.group(1)]
            m_pos = re.search(r"position=(\d+)", line)
            if m_pos:
                pos_ms = int(m_pos.group(1))
                if 0 <= pos_ms <= 24 * 3600 * 1000:
                    position_sec = pos_ms // 1000
            if media_state == "playing":
                break

    wake_lock = any(
        package in line and ("WAKE_LOCK" in line or "WakeLock" in line or "PARTIAL" in line or "SCREEN_BRIGHT" in line)
        for line in power_section.splitlines()
    )
    return {
        "audio_active": audio_active,
        "media_state": media_state,
        "position_sec": position_sec,
        "wake_lock": wake_lock,
    }


def android_network_state(dump):
    active = re.search(r"^\s*Active default network:\s*([^\r\n]+)", dump, re.MULTILINE)
    if not active:
        return "unknown"
    network = active[1].strip()
    if network.lower() in {"none", "null", "-1"}:
        return "no_default_network"
    if network.isdecimal():
        for line in dump.splitlines():
            if re.search(rf"\bnetwork\{{{network}\}}|\bni\{{{network}\}}|\bnetwork\s*\{{?{network}\b", line):
                if "Capabilities:" in line and re.search(r"\bVALIDATED\b", line):
                    return "validated_default_network"
    return "unknown"


def read_config(name):
    return json.loads((ROOT / "config" / name).read_text(encoding="utf-8"))


def pixel_roi(image, area: Roi) -> Box:
    height, width = image.shape[:2]
    x, y, w, h = area
    left, top = round(x * width), round(y * height)
    right, bottom = round((x + w) * width), round((y + h) * height)
    return left, top, right - left, bottom - top


@dataclass(frozen=True)
class Match:
    box: Box
    score: float

    @property
    def center(self):
        x, y, w, h = self.box
        return x + w // 2, y + h // 2


def initialize_toolkit():
    global _toolkit_ready
    with _toolkit_lock:
        if not _toolkit_ready:
            Tasker.set_stdout_level(LoggingLevelEnum.Off)
            RUNTIME.mkdir(exist_ok=True)
            Tasker.set_log_dir(RUNTIME)
            if not Toolkit.init_option(RUNTIME):
                raise CourseError("MaaToolkit 初始化失败")
            apply_saved_log_level()
            _toolkit_ready = True


def apply_saved_log_level():
    from .diagnostics import LOG_LEVELS

    settings = RUNTIME / "settings.json"
    level = "standard"
    try:
        data = json.loads(settings.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("log_level") in LOG_LEVELS:
            level = data["log_level"]
    except (OSError, ValueError):
        pass
    apply_log_level(level)
    Tasker.set_log_dir(RUNTIME / "debug" if level == "debug" else "")
    Tasker.set_save_on_error(level == "debug")


def find_devices_native(adb=None):
    initialize_toolkit()
    return Toolkit.find_adb_devices(adb)


def find_devices(adb=None):
    worker = DeviceWorker()
    try:
        return worker.call("discover", RUNTIME, adb, name="搜索 ADB 设备", limit=20)
    finally:
        worker.close()


def connect_adb_address(adb, address):
    worker = DeviceWorker()
    try:
        return worker.call("adb_connect", adb, address, name="连接手动指定的 ADB 地址", limit=8)
    finally:
        worker.close()


def select_device(devices, serial):
    choices = {device.address: device for device in devices}
    if serial and serial not in choices:
        raise AdbDisconnected(f"找不到 ADB 设备 {serial}")
    if not serial and not choices:
        raise AdbDisconnected("没有找到 ADB 设备。请启动模拟器并检查 adb.exe 路径")
    if not serial and len(choices) != 1:
        raise CourseError(f"请选择一个设备序列号（{'、'.join(choices)}）")
    return choices[serial] if serial else next(iter(choices.values()))


class MaaDevice:
    auto_reconnect = True
    _worker = None

    @classmethod
    def connect(cls, adb=None, serial=None, *, resources=RESOURCES, control=None):
        return cls.connect_worker((RUNTIME, adb, serial, None, resources), control)

    @classmethod
    def connect_discovered(cls, device, *, resources=RESOURCES):
        return cls.connect_worker((RUNTIME, None, device.address, device, resources))

    @classmethod
    def connect_worker(cls, specification, control=None):
        device = cls.__new__(cls)
        device._specification = specification
        device._session_active = False
        device.start_worker(control)
        return device

    def start_worker(self, control=None):
        worker = DeviceWorker(control)
        try:
            *connection, resources = self._specification
            self.address, self.adb_path = worker.call("connect", *connection, name="连接 ADB", limit=20)
            worker.call("load", resources, name="加载识别资源", limit=30)
        except BaseException:
            worker.close()
            raise
        self._worker = worker
        self.controller = ControllerProxy(worker)
        self.resource = ResourceProxy(worker)
        self.quiz_helper_path = self.quiz_screen_helper_path = None

    def bind_control(self, control, cancel=None):
        if self._worker is not None:
            self._worker.bind(control, cancel)

    def close(self):
        if self._worker is not None:
            self._worker.close()

    @classmethod
    def connect_controller(cls, device):
        controller = AdbController(
            adb_path=device.adb_path,
            address=device.address,
            screencap_methods=device.screencap_methods,
            input_methods=MaaAdbInputMethodEnum.AdbShell,
            config=device.config,
        )
        if not controller.set_screenshot_target_short_side(720):
            raise CourseError("无法将 Maa 截图短边设为样本使用的 720 像素")
        if not controller.post_connection().wait().succeeded:
            raise AdbDisconnected(f"连接 ADB 设备失败（{device.address}）")
        return controller

    def __init__(self, controller, address="local", *, resources=RESOURCES):
        self.controller = controller
        self.address = address
        self.adb_path = None
        self._session_active = False
        self._device_key = None
        self.quiz_helper_path = None
        self.quiz_screen_helper_path = None
        self.resource = Resource()
        if not self.resource.post_bundle(resources).wait().succeeded:
            raise CourseError("Maa 识别资源加载失败")
        self.tasker = Tasker()
        if not self.tasker.bind(self.resource, controller) or not self.tasker.inited:
            raise CourseError("Maa Tasker 初始化失败")

    @contextmanager
    def control_session(self):
        if self._worker is not None and self._worker.pipe is None:
            self.start_worker()
        job = self.controller.post_shell("cat /proc/sys/kernel/random/boot_id", timeout=3000).wait()
        identity = (job.get() or "").strip().lower() if job.succeeded else ""
        if not re.fullmatch(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", identity):
            raise AdbDisconnected("未能确认模拟器身份，请重新连接后再试")
        key = sha256(identity.encode()).hexdigest()[:24]
        self._device_key = key
        try:
            with exclusive_file(RUNTIME / "devices" / f"{key}.lock"):
                self._session_active = True
                try:
                    yield
                finally:
                    self._session_active = False
                    self.bind_control(None)
        except LeaseBusy as error:
            raise LeaseBusy(f"模拟器 {self.address} 正在执行其他任务") from error

    def screenshot(self, *, dispatch=None):
        if self._worker is not None and self._worker.pipe is None and not self._session_active:
            self.start_worker()
        job = self.read_job(self.controller.post_screencap, "Maa 截图失败，请检查模拟器画面", dispatch)
        frame = job.get()
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise RecognitionError("Maa 返回了无效截图，请检查模拟器画面")
        return frame

    def match(self, frame, template, area, threshold, *, method=5, green_mask=False):
        return self.match_templates(frame, [template], area, [threshold], method=method, green_mask=green_mask)

    def match_templates(self, frame, templates, area, thresholds, *, method=5, green_mask=False):
        roi = pixel_roi(frame, area)
        results = self.recognize(
            frame,
            JRecognitionType.TemplateMatch,
            JTemplateMatch(
                template=templates, roi=roi, threshold=thresholds,
                order_by="Vertical", method=method, green_mask=green_mask,
            ), "、".join(templates),
        )
        return [Match(tuple(result.box), result.score) for result in results]

    def read_text(self, frame, expected):
        results = self.recognize(frame, JRecognitionType.OCR,
                                 JOCR(expected=[expected], threshold=0.70, only_rec=True), "OCR")
        best = max(results, key=lambda result: result.score, default=None)
        return best.text if best else None

    def recognize(self, frame, kind, params, label):
        if self._worker is not None:
            return self._worker.call("recognize", frame, kind, params, label, name="OCR 识别" if label == "OCR" else "模板识别",
                                     limit=15 if label == "OCR" else 10)
        job = self.tasker.post_recognition(kind, params, frame).wait()
        detail = job.get()
        if detail is None or not detail.nodes or detail.nodes[0].recognition is None:
            raise RecognitionError(f"Maa 未能执行识别（{label}）")
        return detail.nodes[0].recognition.filtered_results

    def click(self, point, *, dispatch=None):
        self.checked_job(lambda: self.controller.post_click(*point), "模拟器点击失败", dispatch)

    def prepare_quiz_helper(self, dispatch, *, screen=False):
        cached = self.quiz_screen_helper_path if screen else self.quiz_helper_path
        if cached:
            return cached
        artifact = ROOT / "android" / ("quiz-input-screen.dex" if screen else "quiz-input.dex")
        digest = sha256(artifact.read_bytes()).hexdigest()
        destination = f"/data/local/tmp/maacourse-quiz-{digest[:16]}.dex"

        def digest_at_destination():
            return self.controller.post_shell(f"sha256sum {destination}", timeout=3000)

        check = self.wait_job(digest_at_destination, dispatch)
        if not check.succeeded or not (check.get() or "").startswith(digest + " "):
            staging = f"{destination}.{uuid4().hex}"
            if self._worker is not None:
                pushed = self._worker.call("push", str(artifact), staging, name="传送测验输入组件", limit=8)
            else:
                pushed = self.push_file(str(artifact), staging)
            if not pushed:
                raise CourseError("无法向模拟器传送测验输入组件")
            self.checked_job(
                lambda: self.controller.post_shell(f"chmod 0444 {staging} && mv -f {staging} {destination}", timeout=4000),
                "无法启用模拟器测验输入组件", dispatch,
            )
            check = self.wait_job(digest_at_destination, dispatch)
            if not check.succeeded or not (check.get() or "").startswith(digest + " "):
                raise CourseError("模拟器测验输入组件校验失败")
        if screen:
            self.quiz_screen_helper_path = destination
        else:
            self.quiz_helper_path = destination
        return destination

    def push_file(self, source, destination):
        try:
            result = run([self.adb_path, "-s", self.address, "push", source, destination],
                         capture_output=True, timeout=8, creationflags=0x08000000 if os.name == "nt" else 0)
        except (OSError, TimeoutExpired) as error:
            raise CourseError("无法向模拟器传送测验输入组件") from error
        return result.returncode == 0

    def quiz_accessibility(self, package, action, point=None, answer=None, *, dispatch=None):
        if not re.fullmatch(r"[\w.]+", package) or action not in {"fill", "fill_screen", "confirm"}:
            raise ValueError("无效的测验输入操作")
        parameters = f"{action} {package}"
        if action != "confirm":
            if point is None or not all(0 < coordinate < 1 for coordinate in point) or not answer:
                raise ValueError("无效的填空位置或内容")
            encoded = b64encode(answer.encode("utf-8")).decode("ascii")
            parameters += f" {point[0]:.8f} {point[1]:.8f} {encoded}"
        path = self.prepare_quiz_helper(dispatch, screen=action == "fill_screen")
        job = self.wait_job(
            lambda: self.controller.post_shell(
                f"CLASSPATH={path} app_process /system/bin QuizInput {parameters}", timeout=9000),
            dispatch,
        )
        if not job.succeeded:
            self.raise_operation_error("模拟器测验输入组件没有返回结果")
        return (job.get() or "").strip()

    def focused_text_editor(self, package, *, backend="adb", dispatch=None):
        """Return a token for the currently focused editor in the given application."""
        send, pattern = self._text_backend(backend)
        result = send(package, "focus", dispatch=dispatch)
        if result["status"] != "OK":
            raise TextInputError(result["status"])
        focus = result.get("focus")
        if not isinstance(focus, str) or not re.fullmatch(pattern, focus):
            raise TextInputError("BAD_RESPONSE")
        return focus

    def input_text(self, package, text, *, focus=None, backend="adb", wait=sleep, dispatch=None,
                   verify_existing=False, before_commit=None, verify_only=False):
        """Write to the focused empty field once, then confirm the full value twice."""
        send, pattern = self._text_backend(backend)
        encoded = text.encode("utf-8")
        if not encoded or len(encoded) > 4096 or "\0" in text:
            raise ValueError("输入文本须为 1–4096 字节的 UTF-8，且不能含空字符")
        if backend == "adb" and "%s" in text:
            raise TextInputError("BAD_TEXT")
        if focus is None:
            focus = self.focused_text_editor(package, backend=backend, dispatch=dispatch)
        if not re.fullmatch(pattern, focus):
            raise ValueError("无效的文本输入焦点")
        payload = b64encode(encoded).decode("ascii")
        if verify_existing or verify_only:
            for operation in ("verify", "verify_wrapped"):
                if send(package, operation, focus, payload, dispatch=dispatch)["status"] == "OK":
                    wait(0.35)
                    if send(package, operation, focus, payload, dispatch=dispatch)["status"] == "OK":
                        return
        if verify_only:
            raise TextInputError("NOT_VERIFIED")
        if before_commit is not None:
            before_commit()
        status = send(package, "commit", focus, payload, dispatch=dispatch)["status"]
        if status not in {"OK", "OK_WRAPPED"}:
            raise TextInputError(status)
        verify = "verify_wrapped" if status == "OK_WRAPPED" else "verify"

        matched = False
        # Android may process commitText asynchronously or rewrite the text after an input event.
        for delay in (0.35, 0.45, 0.35, 0.35):
            wait(delay)
            status = send(package, verify, focus, payload, dispatch=dispatch)["status"]
            if status not in {"OK", "UNREADABLE", "NOT_VERIFIED"}:
                raise TextInputError(status)
            if matched and status == "OK":
                return
            matched = status == "OK"
        raise TextInputError("UNREADABLE" if status == "UNREADABLE" else "NOT_VERIFIED")

    def _ime_restore_path(self):
        identity = getattr(self, "_device_key", None) or getattr(self, "address", None)
        if not identity:
            return None
        key = sha256(str(identity).encode("utf-8")).hexdigest()[:24]
        return RUNTIME / "devices" / f"ime-{key}.json"

    def _load_ime_restore(self):
        path = self._ime_restore_path()
        if path is None:
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        prev = data.get("previous")
        if isinstance(prev, str) and prev != TEXT_IME and re.fullmatch(r"[\w.]+/[\w.$]+", prev):
            return prev, bool(data.get("enabled", False))
        return None

    def _save_ime_restore(self, previous, enabled):
        path = self._ime_restore_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"previous": previous, "enabled": bool(enabled)}), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass

    def _clear_ime_restore(self):
        path = self._ime_restore_path()
        if path is None:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    @contextmanager
    def use_text_ime(self, *, dispatch=None):
        """Select Editor Lab temporarily and restore the previous Android keyboard."""
        def shell(command, gate=dispatch, *, cleanup=False):
            job = self.wait_job(lambda: self.controller.post_shell(command, timeout=6000), gate, cleanup=cleanup)
            if not job.succeeded:
                self.raise_operation_error("无法读取或更改模拟器输入法")
            return (job.get() or "").strip()

        setting = "settings get secure default_input_method"
        previous = shell(setting)
        if previous == TEXT_IME:
            recovered = self._load_ime_restore()
            if recovered is None or recovered[0] not in shell("ime list -a -s").splitlines():
                yield
                return
            previous, enabled = recovered
            already_selected = True
        else:
            if not re.fullmatch(r"[\w.]+/[\w.$]+", previous) or TEXT_IME not in shell("ime list -a -s").splitlines():
                raise TextInputError("IME_UNAVAILABLE")
            enabled = TEXT_IME in shell("ime list -s").splitlines()
            already_selected = False
        try:
            if not already_selected:
                self._save_ime_restore(previous, enabled)
                if not enabled:
                    shell(f"ime enable {TEXT_IME}")
                shell(f"ime set {TEXT_IME}")
                if shell(setting) != TEXT_IME:
                    raise TextInputError("IME_UNAVAILABLE")
            yield
        finally:
            active_exc = sys.exc_info()[0]
            # Restore the keyboard even when TaskControl has already stopped the task.
            if self._worker is None or self._worker.pipe is not None:
                restore_error = None
                try:
                    if shell(setting, None, cleanup=True) == TEXT_IME:
                        shell(f"ime set '{previous}'", None, cleanup=True)
                        if shell(setting, None, cleanup=True) != previous:
                            restore_error = TextInputError("IME_RESTORE_FAILED")
                        else:
                            self._clear_ime_restore()
                    else:
                        self._clear_ime_restore()
                except Exception as error:
                    restore_error = error
                try:
                    if not enabled:
                        shell(f"ime disable {TEXT_IME}", None, cleanup=True)
                except Exception as error:
                    if restore_error is None:
                        restore_error = error
                if restore_error is not None and active_exc is None:
                    raise restore_error

    def hide_text_keyboard(self, package, focus, *, dispatch=None):
        if not re.fullmatch(r"[0-9a-f-]{36}", focus):
            raise ValueError("无效的文本输入焦点")
        result = self._text_ime(package, "hide", focus, dispatch=dispatch)
        if result["status"] != "OK":
            raise TextInputError(result["status"])

    def _text_backend(self, backend):
        if backend == "adb":
            return self._text_adb, r"-?\d+:-?\d+"
        if backend == "ime":
            return self._text_ime, r"[0-9a-f-]{36}"
        raise ValueError("无效的文本输入通道")

    def _text_adb(self, package, operation, focus=None, payload=None, *, dispatch):
        if not re.fullmatch(r"[A-Za-z0-9_.]+", package):
            raise ValueError("无效的 Android 应用包名")
        path = self.prepare_quiz_helper(dispatch, screen=True)
        command = f"CLASSPATH={path} app_process /system/bin QuizInput text_{operation} {package}"
        if focus is not None:
            command += f" {focus} {payload}"
        job = self.wait_job(lambda: self.controller.post_shell(command, timeout=9000), dispatch)
        if not job.succeeded:
            self.raise_operation_error("无法取得 ADB 文本输入结果，请核对输入框")
        status, _, token = (job.get() or "").strip().partition(" ")
        if status not in {"OK", "OK_WRAPPED", *TextInputError.messages}:
            raise TextInputError("BAD_RESPONSE")
        return {"status": status, "focus": token}

    def _text_ime(self, package, operation, focus=None, payload=None, *, dispatch):
        if not re.fullmatch(r"[A-Za-z0-9_.]+", package):
            raise ValueError("无效的 Android 应用包名")
        command = (f"am broadcast --receiver-foreground -p {TEXT_IME_PACKAGE}"
                   f" -a {TEXT_IME_PACKAGE}.IME_DIAGNOSTIC"
                   f" --es package {package} --es operation {operation}")
        if focus is not None:
            command += f" --es focus {focus}"
        if payload is not None:
            command += f" --es text {payload}"
        job = self.wait_job(lambda: self.controller.post_shell(command, timeout=6000), dispatch)
        if not job.succeeded:
            self.raise_operation_error("无法取得输入法操作结果，请核对输入框")
        output = job.get() or ""
        response = re.search(r'^Broadcast completed: result=-1, data="(\{.*\})"\s*$',
                             output, re.MULTILINE)
        if response is None:
            status = "IME_UNAVAILABLE" if re.search(r"^Broadcast completed: result=0\s*$",
                                                    output, re.MULTILINE) else "BAD_RESPONSE"
            raise TextInputError(status)
        try:
            result = json.loads(response[1])
        except json.JSONDecodeError as error:
            raise TextInputError("BAD_RESPONSE") from error
        if not isinstance(result, dict) or not isinstance(result.get("status"), str):
            raise TextInputError("BAD_RESPONSE")
        if result.get("protocol") != 2:
            raise TextInputError("IME_OUTDATED")
        return result

    def scroll(self, frame, *, start=0.84, end=0.44, lane=.50, axis="vertical", dispatch=None):
        height, width = frame.shape[:2]
        if axis == "vertical":
            x = round(width * lane)
            points = (x, round(start * height), x, round(end * height))
        elif axis == "horizontal":
            y = round(height * lane)
            points = (round(start * width), y, round(end * width), y)
        else:
            raise ValueError("不支持的滚动方向")
        self.checked_job(lambda: self.controller.post_swipe(*points, 490), "模拟器滑动失败", dispatch)

    def esc(self, *, dispatch=None):
        self.checked_job(lambda: self.controller.post_click_key(4), "发送返回键失败", dispatch)

    def wait_job(self, post, dispatch, *, cleanup=False):
        job = dispatch(post) if dispatch is not None else post()
        return job.wait(cleanup=True) if cleanup and self._worker is not None else job.wait()

    def checked_job(self, post, message, dispatch):
        if not self.wait_job(post, dispatch).succeeded:
            self.raise_operation_error(message)

    def read_job(self, post, message, dispatch):
        if self._worker is not None and self._worker.pipe is None:
            if self._worker.cancel is not None and self._worker.cancel.is_set():
                from .control import Cancelled
                raise Cancelled()
            if not self.reconnect_after_read_failure(dispatch=dispatch):
                raise AdbDisconnected(f"设备执行进程已停止，{message}")
        job = self.wait_job(post, dispatch)
        if not job.succeeded and self.reconnect_after_read_failure(dispatch=dispatch):
            job = self.wait_job(post, dispatch)
        if not job.succeeded:
            self.raise_operation_error(message)
        return job

    def raise_operation_error(self, message):
        if self._worker is not None and self._worker.pipe is None:
            raise AdbDisconnected(f"设备执行进程已停止，{message}")
        if not self.controller.connected:
            raise AdbDisconnected(f"ADB 已断开，{message}")
        raise CourseError(message)

    def reconnect_after_read_failure(self, *, dispatch=None):
        if not self.auto_reconnect:
            return False
        if self._worker is not None and self._worker.pipe is None:
            if getattr(self, "_specification", None) is None:
                raise AdbDisconnected("设备执行进程已停止，无法自动重连")
            control = self._worker.control
            cancel = self._worker.cancel
            self.start_worker(control)
            self.bind_control(control, cancel)
            return True
        if not self.wait_job(self.controller.post_connection, dispatch).succeeded:
            raise AdbDisconnected("ADB 重新连接失败")
        return True

    def foreground_activity(self, *, dispatch=None):
        job = self.read_job(lambda: self.controller.post_shell("dumpsys activity activities", timeout=5000),
                            "无法读取模拟器的当前应用", dispatch)
        match = re.search(r"(?:topResumedActivity|mResumedActivity)\s*[=:][^\n]*?\bu\d+\s+([\w.]+/[\w.$]+)",
                          job.get() or "")
        return match.group(1) if match else None

    def read_ui_tree(self, *, dispatch=None):
        """Read accessibility XML through the same cancellable device worker."""
        from .ui_tree import MAX_XML_BYTES

        remote = "/data/local/tmp/maacourse-uitree.xml"
        # Some emulator builds crash while shutting down uiautomator *after*
        # writing valid XML. Remove any stale file first, then validate the newly
        # produced document rather than treating that process exit as data loss.
        command = f"rm -f {remote} && (uiautomator dump {remote}; cat {remote}; rm -f {remote})"
        job = self.wait_job(lambda: self.controller.post_shell(command, timeout=8000), dispatch)
        if not job.succeeded:
            self.raise_operation_error("UIAutomator 节点读取失败，将使用视觉识别")
        output = job.get() or ""
        start, end = output.find("<?xml"), output.rfind("</hierarchy>")
        if start < 0:
            start = output.find("<hierarchy")
        if start < 0 or end < start or len(output.encode("utf-8")) > MAX_XML_BYTES:
            raise CourseError("UIAutomator 未返回完整节点树")
        xml = output[start:end + len("</hierarchy>")]
        size_job = self.wait_job(lambda: self.controller.post_shell("wm size", timeout=3000), dispatch)
        sizes = re.findall(r"(?:Physical|Override) size:\s*(\d+)x(\d+)", size_job.get() or "") if size_job.succeeded else []
        size = tuple(map(int, sizes[-1])) if sizes else None
        rotation = re.search(r'<hierarchy\s[^>]*rotation="([0-3])"', xml)
        if size and rotation and int(rotation[1]) % 2:
            size = size[::-1]
        return xml, size

    def foreground_package(self, *, dispatch=None):
        activity = self.foreground_activity(dispatch=dispatch)
        return activity.split("/", 1)[0] if activity else None

    def app_exited_to_home(self, package, foreground, *, dispatch=None):
        if not re.fullmatch(r"[A-Za-z0-9_.]+", package):
            raise ValueError("无效的 Android 应用包名")
        command = f"pidof {package} || true"
        job = self.wait_job(lambda: self.controller.post_shell(command, timeout=3000), dispatch)
        if not job.succeeded or (job.get() or "").strip():
            return False
        command = "cmd package resolve-activity --brief -a android.intent.action.MAIN -c android.intent.category.HOME"
        job = self.wait_job(lambda: self.controller.post_shell(command, timeout=3000), dispatch)
        if not job.succeeded:
            return False
        launcher = re.findall(r"^([\w.]+)/[\w.$]+\s*$", job.get() or "", re.MULTILINE)
        return bool(launcher and launcher[-1] == foreground)

    def last_app_exit(self, package, *, dispatch=None):
        if not re.fullmatch(r"[A-Za-z0-9_.]+", package):
            raise ValueError("无效的 Android 应用包名")
        job = self.wait_job(lambda: self.controller.post_shell(f"dumpsys activity exit-info {package}", timeout=3000),
                            dispatch)
        if job.succeeded:
            pattern = rf"\bprocess={re.escape(package)}\s+reason=(.*?)\s+subreason=(.*?)(?=\s+status=|$)"
            exit_reason = re.search(pattern, job.get() or "")
            if exit_reason:
                return " · ".join(exit_reason.groups())
        return None

    def package_version(self, package, *, dispatch=None):
        if not re.fullmatch(r"[A-Za-z0-9_.]+", package):
            raise ValueError("无效的 Android 应用包名")
        job = self.wait_job(lambda: self.controller.post_shell(f"dumpsys package {package}", timeout=3000),
                            dispatch)
        match = re.search(r"^\s*versionName=(\S+)", job.get() or "", re.MULTILINE) if job.succeeded else None
        return match.group(1) if match else None

    def network_state(self, *, dispatch=None):
        # Only read Android's last connectivity assessment. No probe or request is sent.
        job = self.wait_job(lambda: self.controller.post_shell("dumpsys connectivity", timeout=3000), dispatch)
        if not job.succeeded:
            if not self.controller.connected:
                raise AdbDisconnected("检查模拟器网络状态时 ADB 已断开")
            return "unknown"
        return android_network_state(job.get() or "")

    def playback_signals(self, package="com.chaoxing.mobile", *, dispatch=None):
        """Query lightweight Android system playback signals (audio stream, media_session, wake_lock)."""
        cmd = "dumpsys audio; echo ===MS===; dumpsys media_session; echo ===PW===; dumpsys power"
        job = self.wait_job(lambda: self.controller.post_shell(cmd, timeout=3000), dispatch)
        if not job.succeeded:
            return None
        return parse_android_playback_signals(job.get() or "", package)

    def start_app(self, activity, *, dispatch=None):
        self.checked_job(lambda: self.controller.post_start_app(activity), "打开学习通失败", dispatch)

    def stop_app(self, package, *, dispatch=None):
        self.checked_job(lambda: self.controller.post_stop_app(package), "关闭学习通失败", dispatch)
