from dataclasses import dataclass

from maacourse.adapters import get_adapter
from maacourse.device import CourseError
from maacourse.document import view_chapter_documents
from maacourse.environment import inspect_environment
from maacourse.navigation import CourseNavigation

from ..services import maa_service


@dataclass
class ConnectedDevice:
    handle: object
    address: str
    adb_path: str
    size: tuple[int, int]
    method: str


class DeviceManager:
    def __init__(self, settings):
        self.settings = settings
        self.current = None
        self.environment = None

    def connect(self, adb, address, method):
        handle, image = maa_service.connect(adb, address, self.settings["reconnect"])
        return ConnectedDevice(handle, handle.address, handle.adb_path, image.size, method)

    def require(self):
        if self.current is None:
            raise CourseError("请先在工作台连接模拟器")
        return self.current.handle

    def close(self):
        if self.current is not None:
            self.current.handle.close()
            self.current = None
        self.environment = None

    def inspect_environment(self):
        device = self.require()
        with device.control_session():
            report = inspect_environment(device)
        self.environment = report
        return report

    def capture(self):
        return maa_service.capture(self.require())

    def capture_for_analysis(self):
        return maa_service.capture_for_analysis(self.require())

    def capture_for_preview(self):
        device = self.require()
        with device.control_session():
            return maa_service.capture(device)

    def inspect_ui_tree(self):
        from maacourse.ui_tree import UITreeProvider
        device = self.require()
        with device.control_session():
            provider = UITreeProvider(device.read_ui_tree)
            snapshot = provider.snapshot("manual-inspection", force=True)
            if snapshot is None:
                raise CourseError(f"UI 节点暂不可用，可使用截图模板（{provider.last_error}）")
            return snapshot, maa_service.capture(device)

    def view_documents(self, course_path, chapter_id, *, control, report, history=None):
        device = self.require()
        adapter = get_adapter(course_path)
        with device.control_session():
            navigation = adapter.navigation(device, course_path=course_path, control=control, report=report)
            navigation.progress_history = history
            return view_chapter_documents(navigation, chapter_id)

    def sync_chapters(self, course_path, *, control, history):
        device = self.require()
        adapter = get_adapter(course_path)
        with device.control_session():
            navigation = adapter.navigation(device, course_path=course_path, control=control)
            navigation.progress_history = history
            return navigation.sync_chapter_badges()

    def back(self):
        device = self.require()
        with device.control_session():
            nav = CourseNavigation(device)
            activity = nav.foreground_activity()
            if activity and activity.endswith(CourseNavigation.player_activity):
                if nav.video_load_error(nav.capture()):
                    raise CourseError("当前是视频错误弹窗，请使用弹窗上的按钮")
            nav.send_back(settle=0)
            return maa_service.capture(device)
