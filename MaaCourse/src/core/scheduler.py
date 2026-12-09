from time import time

from maacourse.device import CourseError


def validate_schedule(when):
    if when is not None and when <= time():
        raise CourseError("请选择晚于当前时间的启动时刻")
