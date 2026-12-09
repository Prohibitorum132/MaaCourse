import ctypes as ct
from ctypes import wintypes as wt
from time import monotonic, sleep


class BasicLimits(ct.Structure):
    _fields_ = [
        ("per_process_time", ct.c_longlong), ("per_job_time", ct.c_longlong),
        ("flags", wt.DWORD), ("min_working_set", ct.c_size_t), ("max_working_set", ct.c_size_t),
        ("active_process_limit", wt.DWORD), ("affinity", ct.c_size_t),
        ("priority", wt.DWORD), ("scheduling", wt.DWORD),
    ]


class ExtendedLimits(ct.Structure):
    _fields_ = [
        ("basic", BasicLimits), ("io_counters", ct.c_ulonglong * 6),
        ("process_memory", ct.c_size_t), ("job_memory", ct.c_size_t),
        ("peak_process_memory", ct.c_size_t), ("peak_job_memory", ct.c_size_t),
    ]


class Accounting(ct.Structure):
    _fields_ = [
        ("cpu_times", ct.c_longlong * 4), ("page_faults", wt.DWORD), ("total", wt.DWORD),
        ("active", wt.DWORD), ("terminated", wt.DWORD),
    ]


kernel = ct.WinDLL("kernel32", use_last_error=True)
kernel.CreateJobObjectW.argtypes = (ct.c_void_p, wt.LPCWSTR)
kernel.CreateJobObjectW.restype = wt.HANDLE
kernel.SetInformationJobObject.argtypes = (wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD)
kernel.SetInformationJobObject.restype = wt.BOOL
kernel.AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
kernel.AssignProcessToJobObject.restype = wt.BOOL
kernel.TerminateJobObject.argtypes = (wt.HANDLE, wt.UINT)
kernel.TerminateJobObject.restype = wt.BOOL
kernel.QueryInformationJobObject.argtypes = (wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD, ct.c_void_p)
kernel.QueryInformationJobObject.restype = wt.BOOL
kernel.CloseHandle.argtypes = (wt.HANDLE,)
kernel.CloseHandle.restype = wt.BOOL


class WindowsJob:
    def __init__(self, process_handle):
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ct.WinError(ct.get_last_error())
        limits = ExtendedLimits()
        limits.basic.flags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        try:
            if not kernel.SetInformationJobObject(self.handle, 9, ct.byref(limits), ct.sizeof(limits)):
                raise ct.WinError(ct.get_last_error())
            if not kernel.AssignProcessToJobObject(self.handle, process_handle):
                raise ct.WinError(ct.get_last_error())
        except OSError:
            self.close()
            raise

    def release(self):
        # A successful ADB invocation may have started the shared ADB server.
        # Keep it available after the worker has acknowledged all of its work.
        limits = ExtendedLimits()
        if not kernel.SetInformationJobObject(self.handle, 9, ct.byref(limits), ct.sizeof(limits)):
            raise ct.WinError(ct.get_last_error())
        self.close()

    def stop(self, timeout=5.0):
        if not self.handle:
            return
        if not kernel.TerminateJobObject(self.handle, 1):
            raise ct.WinError(ct.get_last_error())
        accounting = Accounting()
        deadline = monotonic() + max(0.1, float(timeout))
        while monotonic() < deadline:
            if not kernel.QueryInformationJobObject(self.handle, 1, ct.byref(accounting), ct.sizeof(accounting), None):
                raise ct.WinError(ct.get_last_error())
            if accounting.active == 0:
                return
            sleep(0.02)

    def close(self):
        if self.handle:
            kernel.CloseHandle(self.handle)
            self.handle = None
