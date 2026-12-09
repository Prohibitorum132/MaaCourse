import os
import signal
import sys
from dataclasses import dataclass
from multiprocessing import get_context
from subprocess import run
from threading import Lock
from time import monotonic
from types import SimpleNamespace

from .control import Cancelled, CourseError, DeviceOperation


OPERATIONS = {
    "post_connection": ("ADB 连接", 20),
    "post_screencap": ("模拟器截图", 10),
    "post_click": ("ADB 点击", 5),
    "post_swipe": ("ADB 滑动", 8),
    "post_click_key": ("ADB 返回键", 5),
    "post_shell": ("ADB Shell", 10),
    "post_start_app": ("启动学习通", 15),
    "post_stop_app": ("关闭学习通", 15),
}
POLL_SECONDS = 0.05
STOP_GRACE_SECONDS = 0.35


class DeviceOperationError(CourseError):
    category = "device_operation"


@dataclass(frozen=True)
class RecognitionHit:
    box: tuple
    score: float
    text: str | None


def serve(pipe):
    if os.name != "nt":
        os.setsid()
    try:
        from . import device

        handle = controller = selected = None
        settings_stamp = None
        check_settings_after = 0
        while (request := pipe.recv()) is not None:
            action, args, options = request
            try:
                if handle is not None and monotonic() >= check_settings_after:
                    check_settings_after = monotonic() + 1
                    try:
                        stamp = (device.RUNTIME / "settings.json").stat().st_mtime_ns
                    except OSError:
                        stamp = 0
                    if stamp != settings_stamp:
                        device.apply_saved_log_level()
                        settings_stamp = stamp
                if action == "discover":
                    device.RUNTIME, adb = args
                    result = device.find_devices_native(adb)
                elif action == "adb_connect":
                    adb, address = args
                    connection = run([adb, "connect", address], capture_output=True, text=True, errors="replace",
                                     creationflags=0x08000000 if os.name == "nt" else 0)
                    result = connection.returncode == 0 and "connected to" in connection.stdout
                elif action == "connect":
                    device.RUNTIME, adb, serial, selected = args
                    if selected is None:
                        selected = device.select_device(device.find_devices_native(adb), serial)
                    else:
                        device.initialize_toolkit()
                    controller = device.MaaDevice.connect_controller(selected)
                    result = (selected.address, str(selected.adb_path))
                elif action == "load":
                    handle = device.MaaDevice(controller, selected.address, resources=args[0])
                    handle.adb_path = str(selected.adb_path)
                    result = None
                elif action == "connected":
                    result = handle.controller.connected
                elif action == "override_image":
                    result = handle.resource.override_image(*args)
                elif action == "push":
                    result = handle.push_file(*args)
                elif action == "recognize":
                    result = [RecognitionHit(tuple(hit.box), hit.score, getattr(hit, "text", None))
                              for hit in handle.recognize(*args)]
                elif action in OPERATIONS:
                    job = getattr(handle.controller, action)(*args, **options).wait()
                    value = job.get() if job.succeeded and action in {"post_screencap", "post_shell"} else None
                    result = (job.succeeded, value)
                else:
                    raise ValueError("未知设备操作")
            except Exception as error:
                pipe.send((False, (getattr(error, "category", None), str(error))))
            else:
                pipe.send((True, result))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


class DeviceWorker:
    def __init__(self, control=None, *, target=serve):
        self.control = control
        self.cancel = control.cancel if control is not None else None
        self.lock = Lock()
        self.group = None
        ctx = get_context("spawn")
        self.pipe, incoming = ctx.Pipe()
        self.process = ctx.Process(target=target, args=(incoming,), daemon=True)
        try:
            self.process.start()
            if os.name == "nt":
                from .windows_job import WindowsJob

                self.group = WindowsJob(self.process.sentinel)
        except BaseException:
            self.terminate()
            raise
        finally:
            incoming.close()

    def bind(self, control, cancel=None):
        self.control = control
        self.cancel = control.cancel if control is not None else cancel

    def call(self, action, *args, name, limit, cleanup=False, **options):
        with self.lock:
            cancel = None if cleanup else self.cancel
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            if self.pipe is None:
                raise DeviceOperationError("设备执行进程已停止，请重新连接模拟器")
            operation = DeviceOperation(name, monotonic(), limit)
            control = self.control
            if control is not None:
                control.device_operation = operation
            cancelled_at = None
            try:
                self.pipe.send((action, args, options))
                while True:
                    now = monotonic()
                    if self.pipe.poll(0):
                        success, result = self.pipe.recv()
                        break
                    if cancel is not None and cancel.is_set():
                        if cancelled_at is None:
                            cancelled_at = now
                        if now - cancelled_at >= STOP_GRACE_SECONDS:
                            self.terminate()
                            raise Cancelled(f"已停止自动化，等待中的「{name}」已隔离", isolated=True)
                    if now - operation.started >= limit:
                        self.terminate()
                        raise DeviceOperationError(f"{name}超过 {limit:g} 秒，已终止设备执行进程")
                    self.pipe.poll(POLL_SECONDS)
            except (EOFError, OSError) as error:
                self.terminate()
                raise DeviceOperationError(f"{name}时设备执行进程已退出") from error
            except KeyboardInterrupt:
                self.terminate()
                raise
            finally:
                if control is not None:
                    control.device_operation = None
            if success:
                return result
            category, message = result
            if category == "adb_disconnected":
                from .device import AdbDisconnected

                raise AdbDisconnected(message)
            raise CourseError(message)

    def terminate(self):
        if self.pipe is None:
            return
        group = self.group
        self.group = None
        if group is not None:
            try:
                group.stop()
            except OSError:
                if self.process.pid is not None and self.process.is_alive():
                    self.process.kill()
            finally:
                group.close()
        elif self.process.pid is not None:
            if os.name != "nt":
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if self.process.is_alive():
                self.process.kill()
        if self.process.pid is not None:
            self.process.join(3.0)
        self.dispose()

    def dispose(self):
        if self.process.pid is not None:
            try:
                self.process.close()
            except ValueError:
                pass
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None

    def close(self):
        with self.lock:
            if self.pipe is None:
                return
            try:
                self.pipe.send(None)
                self.process.join(STOP_GRACE_SECONDS)
                if self.process.exitcode == 0:
                    if self.group is not None:
                        self.group.release()
                        self.group = None
                    self.dispose()
            except (OSError, EOFError):
                pass
            finally:
                self.terminate()

    def __del__(self):
        if sys.is_finalizing() or getattr(self, "pipe", None) is None:
            return
        lock = getattr(self, "lock", None)
        if lock is not None and lock.acquire(blocking=False):
            try:
                if self.pipe is not None:
                    self.terminate()
            except Exception:
                pass
            finally:
                lock.release()


class ControllerProxy:
    def __init__(self, worker):
        self.worker = worker

    @property
    def connected(self):
        return self.worker.call("connected", name="检查 ADB 连接", limit=3)

    def __getattr__(self, action):
        if action not in OPERATIONS:
            raise AttributeError(action)
        name, timeout = OPERATIONS[action]

        def post(*args, **options):
            label = name
            budget = timeout
            if action == "post_shell":
                label = {"dumpsys activity activities": "读取当前应用",
                         "dumpsys connectivity": "读取模拟器网络状态"}.get(args[0], name)
                budget = options.get("timeout", 8000) / 1000 + 2

            def wait(*, cleanup=False):
                succeeded, value = self.worker.call(action, *args, name=label, limit=budget,
                                                    cleanup=cleanup, **options)
                return SimpleNamespace(succeeded=succeeded, get=lambda: value)

            return SimpleNamespace(wait=wait)

        return post


class ResourceProxy:
    def __init__(self, worker):
        self.worker = worker

    def override_image(self, path, image):
        return self.worker.call("override_image", path, image, name="加载识别样本", limit=10)
