"""Exercise Android text input and Maa's pause/stop dispatch on the editor fixture."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import unpack_from
from subprocess import CalledProcessError, run
from threading import Event
from time import monotonic, sleep

from maacourse import device as device_module
from maacourse.control import TaskControl
from maacourse.device import MaaDevice
from maacourse.navigation import Cancelled, CourseNavigation


PACKAGE = "org.maacourse.editorlab"
VALUE = "调度验证，é e\u0301 🧪 𠮷"


class DispatchControl(TaskControl):
    def __init__(self):
        super().__init__()
        self.before_dispatch = Event()
        self.release_dispatch = Event()
        self.ready_while_paused = Event()

    def post_if_ready(self, revision, post):
        self.before_dispatch.set()
        if not self.release_dispatch.wait(5):
            raise TimeoutError("The dispatch test did not release the worker")
        return super().post_if_ready(revision, post)

    def ready(self):
        if self.paused_at is not None:
            self.ready_while_paused.set()
        return super().ready()


def check_dispatch(connection, fixture_point, *, action, stop, read_value):
    control = DispatchControl()
    navigation = CourseNavigation(connection, control=control)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(navigation.device_call, connection.quiz_accessibility,
                             PACKAGE, action, fixture_point, VALUE, coordinate=True)
        try:
            if not control.before_dispatch.wait(5):
                raise TimeoutError("Maa never reached the dispatch gate")
            control.pause()
            control.release_dispatch.set()
            if not control.ready_while_paused.wait(5):
                raise TimeoutError("Maa did not wait after the pause")
            if result.done() or read_value() != "":
                raise AssertionError("The operation advanced while paused")
            if stop:
                control.stop()
                try:
                    result.result(timeout=10)
                except Cancelled:
                    if read_value() != "":
                        raise AssertionError("Stopping changed the fixture's editor")
                    return "pause then stop: input stayed empty"
                raise AssertionError("Stopping did not cancel the operation")
            control.resume()
            if result.result(timeout=15) != "OK" or read_value() != VALUE:
                raise AssertionError("Resuming did not write and read back the exact Unicode text")
            return f"pause then resume: {action} wrote and read back the exact Unicode text"
        finally:
            control.stop()
            control.release_dispatch.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--screen-coordinates", action="store_true",
                        help="Use the new DEX in an inset editor window")
    args = parser.parse_args()

    def adb(*command):
        return run([args.adb, "-s", args.serial, *command], check=True, capture_output=True,
                   encoding="utf-8", timeout=18).stdout

    page = "files/native-state.json"

    def snapshot():
        deadline = monotonic() + 5
        while True:
            try:
                return json.loads(adb("shell", "run-as", PACKAGE, "cat", page))
            except CalledProcessError as error:
                if monotonic() >= deadline:
                    raise RuntimeError("The fixture did not record editor state") from error
                sleep(0.1)

    with tempfile.TemporaryDirectory(prefix="maacourse-dispatch-", ignore_cleanup_errors=True) as directory:
        device_module.RUNTIME = Path(directory)
        connection = MaaDevice.connect(args.adb, args.serial)
        with connection.control_session():
            try:
                adb("shell", "am", "force-stop", PACKAGE)
                adb("shell", "run-as", PACKAGE, "rm", "-f", page)
                launch = adb("shell", "am", "start", "-W", "-n", PACKAGE + "/.EditorActivity",
                             "--ez", "dispatch_probe", "true",
                             "--ez", "inset", str(args.screen_coordinates).lower())
                if "Status: ok" not in launch:
                    raise RuntimeError(launch)
                x, y = snapshot()["point"]
                screenshot = run([args.adb, "-s", args.serial, "exec-out", "screencap", "-p"],
                                 check=True, capture_output=True, timeout=12).stdout
                width, height = unpack_from(">II", screenshot, 16)
                fixture_point = (x / width, y / height)

                def read_value():
                    return snapshot()["text"]

                action = "fill_screen" if args.screen_coordinates else "fill"
                connection.prepare_quiz_helper(None, screen=args.screen_coordinates)
                print(check_dispatch(connection, fixture_point, action=action, stop=True, read_value=read_value))
                print(check_dispatch(connection, fixture_point, action=action, stop=False, read_value=read_value))
            finally:
                adb("shell", "am", "force-stop", PACKAGE)
                adb("shell", "run-as", PACKAGE, "rm", "-f", page)


if __name__ == "__main__":
    main()
