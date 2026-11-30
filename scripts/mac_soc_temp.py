"""Apple Silicon die temperatures through IOKit HID (no sudo; powermetrics only gives a pressure level, which stays
"Nominal" while the package heats up). `die_max()` = the hottest "PMU tdie*" sensor in degrees C. Used by
scripts/mac_wait_cool.py (E2E sessions: every engine block starts from the same thermal state, 2026-11-30)."""
import ctypes, ctypes.util
from ctypes import c_void_p, c_int, c_long, c_double, c_char_p
IOKit = ctypes.cdll.LoadLibrary(ctypes.util.find_library("IOKit"))
CF = ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
CF.CFStringCreateWithCString.restype = c_void_p; CF.CFStringCreateWithCString.argtypes = [c_void_p, c_char_p, ctypes.c_uint32]
CF.CFNumberCreate.restype = c_void_p; CF.CFNumberCreate.argtypes = [c_void_p, c_int, c_void_p]
CF.CFDictionaryCreate.restype = c_void_p
CF.CFDictionaryCreate.argtypes = [c_void_p, ctypes.POINTER(c_void_p), ctypes.POINTER(c_void_p), c_long, c_void_p, c_void_p]
CF.CFArrayGetCount.restype = c_long; CF.CFArrayGetCount.argtypes = [c_void_p]
CF.CFArrayGetValueAtIndex.restype = c_void_p; CF.CFArrayGetValueAtIndex.argtypes = [c_void_p, c_long]
CF.CFStringGetCString.argtypes = [c_void_p, c_char_p, c_long, ctypes.c_uint32]
IOKit.IOHIDEventSystemClientCreate.restype = c_void_p; IOKit.IOHIDEventSystemClientCreate.argtypes = [c_void_p]
IOKit.IOHIDEventSystemClientSetMatching.argtypes = [c_void_p, c_void_p]
IOKit.IOHIDEventSystemClientCopyServices.restype = c_void_p; IOKit.IOHIDEventSystemClientCopyServices.argtypes = [c_void_p]
IOKit.IOHIDServiceClientCopyProperty.restype = c_void_p; IOKit.IOHIDServiceClientCopyProperty.argtypes = [c_void_p, c_void_p]
IOKit.IOHIDServiceClientCopyEvent.restype = c_void_p; IOKit.IOHIDServiceClientCopyEvent.argtypes = [c_void_p, ctypes.c_int64, c_int, ctypes.c_int64]
IOKit.IOHIDEventGetFloatValue.restype = c_double; IOKit.IOHIDEventGetFloatValue.argtypes = [c_void_p, ctypes.c_int64]
s = lambda x: CF.CFStringCreateWithCString(None, x.encode(), 0x08000100)
def num(v):
    x = c_int(v); return CF.CFNumberCreate(None, 9, ctypes.byref(x))
kcb = c_void_p.in_dll(CF, "kCFTypeDictionaryKeyCallBacks"); vcb = c_void_p.in_dll(CF, "kCFTypeDictionaryValueCallBacks")
keys = (c_void_p * 2)(s("PrimaryUsagePage"), s("PrimaryUsage")); vals = (c_void_p * 2)(num(0xff00), num(5))
match = CF.CFDictionaryCreate(None, keys, vals, 2, ctypes.addressof(kcb), ctypes.addressof(vcb))
def read():
    cl = IOKit.IOHIDEventSystemClientCreate(None); IOKit.IOHIDEventSystemClientSetMatching(cl, match)
    sv = IOKit.IOHIDEventSystemClientCopyServices(cl); out = {}
    for i in range(CF.CFArrayGetCount(sv) if sv else 0):
        svc = CF.CFArrayGetValueAtIndex(sv, i); nm = IOKit.IOHIDServiceClientCopyProperty(svc, s("Product"))
        buf = ctypes.create_string_buffer(128)
        name = buf.value.decode() if nm and CF.CFStringGetCString(nm, buf, 128, 0x08000100) else "?"
        ev = IOKit.IOHIDServiceClientCopyEvent(svc, 15, 0, 0)
        if ev: out[name] = IOKit.IOHIDEventGetFloatValue(ev, 15 << 16)
    return out


def die_max() -> float:
    return max(v for k, v in read().items() if "tdie" in k)


if __name__ == "__main__":
    for k, v in sorted(read().items()):
        print(f"{k:30s} {v:6.1f}")
