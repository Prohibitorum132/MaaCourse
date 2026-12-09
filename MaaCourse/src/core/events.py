from queue import SimpleQueue


class ActivityLog:
    def __init__(self):
        self.events = SimpleQueue()

    def add(self, message, kind="系统", screenshot=None):
        self.events.put((kind, message, screenshot))
