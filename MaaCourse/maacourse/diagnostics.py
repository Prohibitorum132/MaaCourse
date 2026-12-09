from time import time

from maa.tasker import Tasker


LOG_LEVELS = {"brief": "精简", "standard": "标准（推荐）", "debug": "详细调试"}
LOG_DAYS = (3, 7, 30)
LOG_LIMITS = (20, 50, 100, 500)
MIB = 1024 * 1024


def apply_log_level(level):
    Tasker.set_debug_mode(level == "debug")


def diagnostic_files(runtime):
    runtime = runtime.resolve()
    directories = (
        (runtime, "*.log", False),
        (runtime / "debug", "*.log", False),
        (runtime / "failures", "*.png", False),
        (runtime / "on_error", "*.png", False),
        (runtime / "vision", "*.jpg", False),
        (runtime / "judgments", "*.png", False),
        (runtime / "uitree", "*", False),
        (runtime / "recordings", "*", True),
    )
    for directory, pattern, recursive in directories:
        if not directory.is_dir() or directory.resolve() != directory:
            continue
        iterator = directory.rglob(pattern) if recursive else directory.glob(pattern)
        for path in iterator:
            if path.is_file() and not path.is_symlink():
                try:
                    yield path, path.stat()
                except FileNotFoundError:
                    continue


def usage(runtime):
    return sum(stat.st_size for _, stat in diagnostic_files(runtime))


def prune(runtime, days, limit, *, protected=(), now=None):
    cutoff = (time() if now is None else now) - days * 86400
    files = sorted(diagnostic_files(runtime), key=lambda item: item[1].st_mtime)
    total = sum(stat.st_size for _, stat in files)
    for path, stat in files:
        if path.name == "maafw.log" or path.name in protected:
            continue
        if stat.st_mtime >= cutoff and total <= limit * MIB:
            break
        try:
            path.unlink(missing_ok=True)
        except PermissionError:
            # A native logger may still have this file open during rotation.
            continue
        total -= stat.st_size
    recordings = runtime.resolve() / "recordings"
    if recordings.is_dir():
        for entry in sorted(recordings.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if entry.is_dir():
                try:
                    entry.rmdir()
                except OSError:
                    pass
    return cutoff
