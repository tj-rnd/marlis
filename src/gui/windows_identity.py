"""Match the Windows shell shortcut to the running MaRLIS window."""

import ctypes
from ctypes import wintypes
from pathlib import Path
from uuid import UUID


WINDOWS_APP_ID = "MaRLIS.Desktop.TXStreaming"
_GUID = ctypes.c_ubyte * 16


class _PropertyKey(ctypes.Structure):
    _fields_ = [("format_id", _GUID), ("property_id", wintypes.DWORD)]


class _PropVariant(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.USHORT),
        ("reserved", wintypes.USHORT * 3),
        ("value", ctypes.c_void_p * 2),
    ]


_PROPERTY_STORE_IID = _GUID.from_buffer_copy(UUID("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99").bytes_le)
_APP_ID_KEY = _PropertyKey(
    _GUID.from_buffer_copy(UUID("9f4c2855-9f79-4b39-a8d0-e1d42de1d5f3").bytes_le), 5,
)
_APARTMENT_THREADED = 2
_READ_WRITE_STORE = 2
_WIDE_STRING = 31


def _check_hresult(result: int) -> None:
    if result < 0:
        raise OSError(f"Windows shortcut property store failed with error 0x{result & 0xFFFFFFFF:08X}.")


def set_shortcut_app_id(path: Path) -> None:
    """Save the application ID to an existing .lnk file."""
    ole = ctypes.windll.ole32
    _check_hresult(ole.CoInitializeEx(None, _APARTMENT_THREADED))
    try:
        prop_store = ctypes.c_void_p()
        open_store = ctypes.windll.shell32.SHGetPropertyStoreFromParsingName
        open_store.argtypes = (
            wintypes.LPCWSTR, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        )
        open_store.restype = ctypes.c_long
        _check_hresult(open_store(
            str(path), None, _READ_WRITE_STORE, ctypes.byref(_PROPERTY_STORE_IID), ctypes.byref(prop_store),
        ))
        methods = ctypes.cast(prop_store, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        release = ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(methods[2])
        try:
            # IPropertyStore uses these vtable slots for SetValue and Commit.
            set_value = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_PropertyKey), ctypes.POINTER(_PropVariant),
            )(methods[6])
            commit = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(methods[7])
            app_id = ctypes.create_unicode_buffer(WINDOWS_APP_ID)
            value = _PropVariant()
            value.type = _WIDE_STRING
            value.value[0] = ctypes.addressof(app_id)
            _check_hresult(set_value(prop_store, ctypes.byref(_APP_ID_KEY), ctypes.byref(value)))
            _check_hresult(commit(prop_store))
        finally:
            release(prop_store)
    finally:
        ole.CoUninitialize()
