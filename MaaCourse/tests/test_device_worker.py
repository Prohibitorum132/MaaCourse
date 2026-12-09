import os
import sys
from contextlib import closing
from pathlib import Path
from subprocess import Popen
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from unittest import TestCase, mock

from maacourse.control import Cancelled, TaskControl
from maacourse.device_worker import DeviceOperationError, DeviceWorker
from maacourse.navigation import AppUnexpectedExit, CourseNavigation, RecoveryFailed, VideoStateUnknown
from maacourse.tasks import TaskManager, TaskStore


def blocked_worker(pipe):
    if os.name != "nt":
        os.setsid()
    _, (ready_file,), _ = pipe.recv()
    child = Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    ready = Path(ready_file)
    temporary = ready.with_suffix(".tmp")
    temporary.write_text(str(child.pid), encoding="ascii")
    temporary.replace(ready)
    Event().wait(60)


def process_running(pid):
    if os.name == "nt":
        import ctypes as ct
        from ctypes import wintypes as wt
        kernel = ct.WinDLL("kernel32")
        kernel.OpenProcess.argtypes = (wt.DWORD, wt.BOOL, wt.DWORD)
        kernel.OpenProcess.restype = wt.HANDLE
        kernel.WaitForSingleObject.argtypes = (wt.HANDLE, wt.DWORD)
        kernel.WaitForSingleObject.restype = wt.DWORD
        kernel.CloseHandle.argtypes = (wt.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) == 0x102
        finally:
            kernel.CloseHandle(handle)
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        return stat.read_text().rsplit(") ", 1)[-1].split()[0] != "Z"
    return False


class DeviceWorkerTests(TestCase):
    def test_cancel_terminates_the_blocked_worker_and_its_child(self):
        control = TaskControl()
        with TemporaryDirectory() as directory, closing(DeviceWorker(control, target=blocked_worker)) as worker:
            ready = Path(directory) / "child"
            errors = []

            def run():
                try:
                    worker.call("block", ready, name="ADB 点击", limit=20)
                except Exception as error:
                    errors.append(error)

            thread = Thread(target=run)
            thread.start()
            try:
                deadline = monotonic() + 5
                while not ready.is_file() and monotonic() < deadline:
                    sleep(0.02)
                self.assertTrue(ready.is_file())
                pid = int(ready.read_text(encoding="ascii"))
                self.assertEqual(control.device_operation.name, "ADB 点击")
                self.assertTrue(process_running(pid))
            finally:
                control.stop()
                thread.join(5)
            self.assertFalse(thread.is_alive())
            self.assertIsInstance(errors[0], Cancelled)
            self.assertTrue(errors[0].isolated)
            self.assertFalse(process_running(pid))
            self.assertIsNone(worker.pipe)
            self.assertIsNone(control.device_operation)

    def test_timeout_identifies_the_operation_and_reaps_its_processes(self):
        with TemporaryDirectory() as directory, closing(DeviceWorker(target=blocked_worker)) as worker:
            ready = Path(directory) / "child"
            with self.assertRaisesRegex(DeviceOperationError, "ADB 点击超过 2 秒"):
                worker.call("block", ready, name="ADB 点击", limit=2)
            self.assertTrue(ready.is_file())
            self.assertFalse(process_running(int(ready.read_text(encoding="ascii"))))
            with self.assertRaises(DeviceOperationError):
                worker.call("connected", name="检查连接", limit=1)

    def test_queue_close_keeps_a_recoverable_record_after_stopping_blocked_device(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            ready = root / "child"
            store = TaskStore(root / "tasks.sqlite3")

            def runner(_task, control):
                with closing(DeviceWorker(control, target=blocked_worker)) as worker:
                    worker.call("block", ready, name="ADB 点击", limit=20)

            manager = TaskManager(store, workers=1, runner=runner)
            key = store.enqueue(adb=None, serial="blocked")
            try:
                manager.tick()
                deadline = monotonic() + 5
                while not ready.is_file() and monotonic() < deadline:
                    sleep(0.02)
                self.assertTrue(ready.is_file())
            finally:
                manager.close(preserve_running=True)
                deadline = monotonic() + 5
                while not manager.closed and monotonic() < deadline:
                    manager.tick()
                    sleep(0.02)
            self.assertTrue(manager.closed)
            self.assertEqual(store.get(key)["state"], "interrupted")
            self.assertFalse(process_running(int(ready.read_text(encoding="ascii"))))


class AppExitTests(TestCase):
    def test_background_switch_does_not_restart_learning_app(self):
        nav = CourseNavigation(mock.Mock(), report=mock.Mock())
        nav.device.app_exited_to_home.return_value = False
        with self.assertRaises(VideoStateUnknown):
            nav.check_player_departure("other.app/.Activity")
        nav.device.start_app.assert_not_called()
        nav.device.stop_app.assert_not_called()

    def test_app_exit_reopens_original_video_once_without_stopping_app(self):
        device = mock.Mock()
        device.app_exited_to_home.return_value = True
        device.last_app_exit.return_value = "4 (CRASH)"
        device.network_state.return_value = "validated_default_network"
        nav = CourseNavigation(device, report=mock.Mock(), diagnostics=mock.Mock())
        nav.active_chapter = "2.3"
        nav.active_video = original = mock.Mock()
        nav.launch_app = mock.Mock(return_value=("home", "home"))
        nav.load_course_chapters = mock.Mock(return_value="course")
        nav.reopen_video_chapter = mock.Mock(return_value="videos")
        nav.reenter_original_video = mock.Mock()
        with self.assertRaises(AppUnexpectedExit) as caught:
            nav.check_player_departure("launcher/.Home")
        nav.recover_video(caught.exception)
        nav.reopen_video_chapter.assert_called_once_with("course", "2.3")
        nav.reenter_original_video.assert_called_once_with("videos", target=original)
        self.assertTrue(any("4 (CRASH)" in call.args[0] for call in nav.diagnostics.call_args_list))
        with self.assertRaises(RecoveryFailed):
            nav.recover_video(caught.exception)
        nav.launch_app.assert_called_once_with()
        device.stop_app.assert_not_called()
