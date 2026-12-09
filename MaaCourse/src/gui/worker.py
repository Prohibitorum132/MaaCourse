from concurrent.futures import ThreadPoolExecutor
import logging

from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtWidgets import QWidget
import shiboken6

from maacourse.control import Cancelled

_log = logging.getLogger(__name__)


def _owner_alive(owner):
    if owner is None:
        return True
    if not shiboken6.isValid(owner):
        return False
    cancel = getattr(owner, "cancel", None)
    if cancel is not None and callable(getattr(cancel, "is_set", None)) and cancel.is_set():
        return False
    if (
        isinstance(owner, QWidget)
        and owner.testAttribute(Qt.WidgetAttribute.WA_WState_ExplicitShowHide)
        and not owner.isVisible()
    ):
        return False
    return True


class Jobs(QObject):
    changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.executor = ThreadPoolExecutor(max_workers=3)
        self.pending = {}
        self._closed = False
        self.timer = QTimer(self, interval=80)
        self.timer.timeout.connect(self.poll)

    def busy(self, channel):
        return channel in self.pending

    def submit(self, channel, work, done, failed, *, owner=None, on_abandoned=None):
        if self._closed or self.busy(channel):
            return False
        self.pending[channel] = (self.executor.submit(work), done, failed, owner, on_abandoned)
        if not self.timer.isActive():
            self.timer.start()
        self.changed.emit()
        return True

    def poll(self):
        for channel, (future, done, failed, owner, on_abandoned) in list(self.pending.items()):
            if not future.done():
                continue
            del self.pending[channel]
            try:
                result = future.result()
            except Exception as error:
                if isinstance(error, Cancelled):
                    _log.info("Background job '%s' cancelled: %s", channel, error)
                else:
                    _log.exception("Background job '%s' failed", channel)
                if _owner_alive(owner):
                    failed(str(error))
            else:
                if _owner_alive(owner):
                    done(result)
                elif on_abandoned is not None:
                    try:
                        on_abandoned(result)
                    except Exception:
                        _log.exception("Failed cleaning up abandoned result for '%s'", channel)
            self.changed.emit()
        if not self.pending and self.timer.isActive():
            self.timer.stop()

    def close(self):
        self._closed = True
        self.timer.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
