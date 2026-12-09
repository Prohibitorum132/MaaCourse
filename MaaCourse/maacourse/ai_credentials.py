import ctypes
import os
from ctypes import wintypes
from pathlib import Path
from tempfile import NamedTemporaryFile

from .device import CourseError


class DataBlob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]


def protect_key(data, *, encrypt):
    if os.name != "nt":
        raise CourseError("保存 API Key 需要 Windows 用户加密，可使用服务商的环境变量")
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    protect = crypt32.CryptProtectData if encrypt else crypt32.CryptUnprotectData
    protect.argtypes = [ctypes.POINTER(DataBlob), ctypes.c_void_p, ctypes.c_void_p,
                        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(DataBlob)]
    protect.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    buffer = ctypes.create_string_buffer(data)
    source = DataBlob(len(data), ctypes.addressof(buffer))
    output = DataBlob()
    # Use the default current-user scope and suppress Windows prompts.
    if not protect(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(output)):
        raise CourseError("Windows 无法加密或读取 API Key，请重新输入")
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        kernel32.LocalFree(output.data)


def load_key(path):
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return ""
    try:
        return protect_key(data, encrypt=False).decode("ascii")
    except UnicodeError as error:
        raise CourseError("已保存的 API Key 无法读取，请重新输入") from error


def delete_key(path):
    Path(path).unlink(missing_ok=True)


def save_key(path, key):
    encrypted = protect_key(key.encode("ascii"), encrypt=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(encrypted)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
