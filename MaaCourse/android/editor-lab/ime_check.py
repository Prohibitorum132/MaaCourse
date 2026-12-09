"""Verify MaaDevice text input against independent EditText and DOM values."""

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CalledProcessError, run
from time import monotonic, sleep
from unittest.mock import patch

from dispatch_check import DispatchControl, PACKAGE

from maacourse import device as device_module
from maacourse.control import TaskControl
from maacourse.device import MaaDevice, TextInputError
from maacourse.navigation import Cancelled, CourseNavigation
from maacourse.quiz import Fill, Question, QuizProgress, apply_answers


IME = PACKAGE + "/.EditorLabIme"
ACTIVITY = PACKAGE + "/.EditorActivity"
STATE = "files/ime-state.json"


def expect(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected!r}, got {actual!r}")
    print(f"{label}: {actual!r}", flush=True)


def expect_error(operation, status):
    try:
        operation()
    except TextInputError as error:
        expect(error.status, status, "input error")
    else:
        raise AssertionError(f"expected input error {status}")


def until(probe, label, timeout=7):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        value = probe()
        if value:
            return value
        sleep(0.1)
    raise AssertionError(f"timed out: {label}")


def dispatch_input(device, focus, read, *, backend, stop):
    control = DispatchControl()
    nav = CourseNavigation(device, control=control)
    text = "42 次, Pause/Resume!"
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(nav.device_call, device.input_text, PACKAGE, text,
                             backend=backend, focus=focus, wait=nav.pause)
        try:
            if not control.before_dispatch.wait(5):
                raise AssertionError("Maa did not reach the commit gate")
            control.pause()
            control.release_dispatch.set()
            if not control.ready_while_paused.wait(5) or result.done():
                raise AssertionError("Maa did not wait at the commit gate")
            expect(read(), "", "paused field value")
            if stop:
                control.stop()
                try:
                    result.result(timeout=8)
                except Cancelled:
                    expect(read(), "", "stopped field value")
                else:
                    raise AssertionError("stop did not cancel the command")
            else:
                control.resume()
                result.result(timeout=14)
                expect(until(lambda: read() or None, "resumed editor value"), text, "resumed field value")
        finally:
            control.stop()
            control.release_dispatch.set()


def run_checks(adb, device, backend, *, quiz_flow=False):
    def snapshot():
        try:
            return json.loads(adb("shell", "run-as", PACKAGE, "cat", STATE))
        except CalledProcessError:
            return None

    def state_matching(predicate, label):
        def check():
            state = snapshot()
            return state if state is not None and predicate(state) else None
        return until(check, label)

    def field(state, name):
        return state["web"][name] if name in state["web"] else state[name]

    def value(name):
        return field(snapshot(), name)["text"]

    nav = CourseNavigation(device, control=TaskControl())

    def current_focus():
        try:
            return nav.device_call(device.focused_text_editor, PACKAGE, backend=backend)
        except TextInputError as error:
            if error.status in {"IME_UNAVAILABLE", "NO_EDITOR", "WINDOW_NOT_READY"}:
                return None
            raise

    def open_page():
        adb("shell", "am", "force-stop", PACKAGE)
        adb("shell", "run-as", PACKAGE, "rm", "-f", STATE)
        launched = adb("shell", "am", "start", "-W", "-n", ACTIVITY, "--ez", "ime_probe", "true")
        if "Status: ok" not in launched:
            raise RuntimeError(launched)
        if backend == "ime" and not quiz_flow:
            adb("shell", "ime", "set", IME)
        return state_matching(lambda state: not state["keyboard"], "fixture opened, keyboard hidden")

    def focus(name, previous=None):
        x, y = field(snapshot(), name)["point"]
        adb("shell", "input", "tap", str(x), str(y))
        state_matching(lambda state: field(state, name)["focused"], f"{name} focused")

        def new_focus():
            token = current_focus()
            return token if token != previous else None
        return until(new_focus, f"{backend} focus token for {name}")

    def enter(text, token):
        return nav.device_call(device.input_text, PACKAGE, text, backend=backend, focus=token, wait=nav.pause)

    initial = open_page()
    if quiz_flow:
        nav.app_package = PACKAGE
        default = adb("shell", "settings", "get", "secure", "default_input_method")
        enabled = IME in adb("shell", "ime", "list", "-s").splitlines()
        cases = (
            ("native", "原生 Native 123，￥5.50！", True),
            ("single", "网页 Web input 2048，!? / \"引号\"", True),
            ("delayed", "延迟 42?", False),
        )
        point_list = tuple(tuple(field(initial, label)["point"]) for label, _, _ in cases)
        before = nav.capture()
        top = round(0.08 * before.shape[0])
        area = (0.06, top / before.shape[0], 0.88, 0.9)
        answers = {Fill(x, y - top, payload): number
                   for number, ((x, y), (_, payload, _)) in enumerate(zip(point_list, cases), 1)}
        progress = QuizProgress(questions=[Question(number, "blank", before, ())
                                           for number in range(1, len(cases) + 1)])
        # Editor Lab supplies independent field coordinates in place of the learning-app templates.
        with patch.object(nav, "common_best", return_value=True), \
                patch("maacourse.quiz.CHAPTER_BANNER", (0.03, 0.04, 0.93, 0.035)), \
                patch("maacourse.quiz.blank_fields", return_value=point_list):
            apply_answers(nav, before, before, 0, top, area, answers, progress, enabled=lambda: True)
        for number, (label, payload, accepted) in enumerate(cases, 1):
            expect(number in progress.verified, accepted, f"quiz flow {label} confirmed")
            expected = payload if accepted else payload + "!"
            expect(value(label), expected, f"quiz flow {label} independent value")
        expect(set(progress.issues), {3}, "quiz flow unverified question numbers")
        state_matching(lambda state: not state["keyboard"] and state["webHeight"] == initial["webHeight"],
                       "quiz flow restored layout")
        expect(adb("shell", "settings", "get", "secure", "default_input_method"), default,
               "quiz flow restored keyboard")
        expect(IME in adb("shell", "ime", "list", "-s").splitlines(), enabled,
               "quiz flow restored Editor Lab enabled state")
        return

    native = focus("native")
    shown = state_matching(lambda state: state["keyboard"] and (
        backend == "adb" or state["webHeight"] < initial["webHeight"]), "keyboard visible")
    print(f"keyboard shown, WebView height: {initial['webHeight']} -> {shown['webHeight']} px", flush=True)
    native = until(current_focus, "native focus after showing the keyboard")
    expect_error(lambda: nav.device_call(device.focused_text_editor, "org.maacourse.other", backend=backend),
                 "NO_EDITOR")
    common = """ 中文，English 123! ￥5.50；() [] {} ' " & + = % @ #。 """
    enter(common, None)
    expect(value("native"), common, "native mixed text")
    enter(common, native)
    expect(value("native"), common, "same text did not append")

    number = focus("number", native)
    expect_error(lambda: enter("误写", native), "FOCUS_CHANGED")
    expect(value("number"), "", "stale focus left number field empty")
    enter("-123.45", number)
    expect(value("number"), "-123.45", "signed decimal field")

    single = focus("single", number)
    enter("网页 Input 2048，!? / \"引号\"", single)
    expect(value("single"), "网页 Input 2048，!? / \"引号\"", "Web input DOM value")
    if backend == "ime":
        nav.device_call(device.hide_text_keyboard, PACKAGE, single)
    else:
        adb("shell", "input", "keyevent", "4")
    hidden = state_matching(lambda state: not state["keyboard"] and state["webHeight"] == initial["webHeight"],
                            "keyboard hidden and layout restored")
    print(f"keyboard hidden, WebView height: {shown['webHeight']} -> {hidden['webHeight']} px", flush=True)

    multi = focus("multi", single)
    enter("第一行 A-12。\n第二行: English 456!", multi)
    expect(value("multi"), "第一行 A-12。\n第二行: English 456!", "Web textarea DOM value")
    existing = focus("existing", multi)
    expect_error(lambda: enter("替换", existing), "EXISTING")
    expect(value("existing"), "保留文字", "pre-existing DOM value")

    delayed = focus("delayed", existing)
    expect_error(lambda: enter("延迟 42?", delayed), "NOT_VERIFIED")
    expect(value("delayed"), "延迟 42?!", "DOM value after delayed rewrite")
    rich = focus("rich", delayed)
    expect(value("rich"), "\u200b", "rich DOM placeholder before input")
    enter("富文本 Rich 7，完成!", rich)
    expect(value("rich").strip("\u200b"), "富文本 Rich 7，完成!", "rich DOM input")

    filtered = focus("filtered", rich)
    expect_error(lambda: enter("甲乙丙", filtered), "NOT_VERIFIED")
    expect(value("filtered"), "甲乙", "actual length-filtered text")
    expect(value("native"), common, "native value after switching fields")
    expect(value("single"), "网页 Input 2048，!? / \"引号\"", "Web input after switching fields")

    open_page()
    native = focus("native")
    state_matching(lambda state: state["keyboard"], "keyboard visible before dispatch checks")
    native = until(current_focus, "dispatch fixture focus after resize")
    if backend == "adb":
        expect_error(lambda: enter("保留字面量 %s", native), "BAD_TEXT")
        expect(value("native"), "", "unsupported text left field empty")
    dispatch_input(device, native, lambda: value("native"), backend=backend, stop=True)
    dispatch_input(device, native, lambda: value("native"), backend=backend, stop=False)

    next_field = focus("single", native)

    def switch_while_verifying(_):
        focus("number", next_field)

    expect_error(lambda: nav.device_call(device.input_text, PACKAGE, "确认前切换",
                                         backend=backend, focus=next_field, wait=switch_while_verifying),
                 "FOCUS_CHANGED")
    expect(value("single"), "确认前切换", "commit stayed in original field")
    expect(value("number"), "", "verification did not write to the new field")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", required=True)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--backend", choices=("adb", "ime"), default="adb")
    parser.add_argument("--quiz-flow", action="store_true",
                        help="Use the production fill path on the independent Editor Lab page")
    args = parser.parse_args()
    if args.quiz_flow and args.backend != "ime":
        parser.error("--quiz-flow requires --backend ime")

    def adb(*command):
        return run([args.adb, "-s", args.serial, *command], check=True, capture_output=True,
                   encoding="utf-8", timeout=18).stdout.strip()

    default = adb("shell", "settings", "get", "secure", "default_input_method")
    hardware = adb("shell", "settings", "get", "secure", "show_ime_with_hard_keyboard")
    enabled = args.backend == "ime" and IME in adb("shell", "ime", "list", "-s").splitlines()
    with tempfile.TemporaryDirectory(prefix="maacourse-ime-", ignore_cleanup_errors=True) as directory:
        device_module.RUNTIME = Path(directory)
        device = MaaDevice.connect(args.adb, args.serial)
        with device.control_session():
            try:
                if args.backend == "ime" and not args.quiz_flow:
                    adb("shell", "ime", "enable", IME)
                if not args.quiz_flow:
                    adb("shell", "settings", "put", "secure", "show_ime_with_hard_keyboard", "1")
                run_checks(adb, device, args.backend, quiz_flow=args.quiz_flow)
            finally:
                adb("shell", "am", "force-stop", PACKAGE)
                if args.backend == "ime":
                    if default not in {"", "null"}:
                        adb("shell", "ime", "set", default)
                    if not enabled:
                        adb("shell", "ime", "disable", IME)
                if hardware == "null":
                    adb("shell", "settings", "delete", "secure", "show_ime_with_hard_keyboard")
                else:
                    adb("shell", "settings", "put", "secure", "show_ime_with_hard_keyboard", hardware)
                adb("shell", "run-as", PACKAGE, "rm", "-f", STATE)
                expect(adb("shell", "settings", "get", "secure", "default_input_method"), default,
                       "original input method")


if __name__ == "__main__":
    main()
