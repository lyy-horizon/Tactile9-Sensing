"""Native Windows serial transport; adapted from the existing Tactile9 viewer."""
import ctypes as C
from ctypes import wintypes as W
import re
import winreg

def ports():
    result = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DEVICEMAP\SERIALCOMM') as key:
            for i in range(winreg.QueryInfoKey(key)[1]):
                result.append(winreg.EnumValue(key, i)[1])
    except FileNotFoundError:
        pass
    return sorted(set(result), key=lambda p: int(re.search(r'\d+', p)[0]))


def parse_frame(line):
    if len(line) > 160 or not re.fullmatch(rb'\d+(,\d+){10}', line.strip()):
        return None
    values = [int(v) for v in line.strip().split(b',')]
    if any(v > 0xffffffff for v in values[:2]) or any(v > 4095 for v in values[2:]):
        return None
    return values


class DCB(C.Structure):
    _fields_ = [('length', W.DWORD), ('baud', W.DWORD), ('flags', W.DWORD),
                ('reserved', W.WORD), ('xonlim', W.WORD), ('xofflim', W.WORD),
                ('bytesize', W.BYTE), ('parity', W.BYTE), ('stopbits', W.BYTE),
                ('xon', C.c_char), ('xoff', C.c_char), ('error', C.c_char),
                ('eof', C.c_char), ('evt', C.c_char), ('reserved1', W.WORD)]


class Timeouts(C.Structure):
    _fields_ = [(n, W.DWORD) for n in ['interval', 'read_mult', 'read_const', 'write_mult', 'write_const']]


class Serial:
    """Synchronous reads with bounded timeout; only the worker owns the handle."""
    def __init__(self, port, baud=115200, dtr=True):
        if not re.fullmatch(r'COM\d+', port, re.I):
            raise ValueError('请选择有效的 COM 端口')
        self.k = C.WinDLL('kernel32', use_last_error=True)
        signatures = {
            'CreateFileW': ([W.LPCWSTR, W.DWORD, W.DWORD, W.LPVOID, W.DWORD, W.DWORD, W.HANDLE], W.HANDLE),
            'GetCommState': ([W.HANDLE, C.POINTER(DCB)], W.BOOL),
            'BuildCommDCBW': ([W.LPCWSTR, C.POINTER(DCB)], W.BOOL),
            'SetCommState': ([W.HANDLE, C.POINTER(DCB)], W.BOOL),
            'SetCommTimeouts': ([W.HANDLE, C.POINTER(Timeouts)], W.BOOL),
            'EscapeCommFunction': ([W.HANDLE, W.DWORD], W.BOOL),
            'ReadFile': ([W.HANDLE, W.LPVOID, W.DWORD, C.POINTER(W.DWORD), W.LPVOID], W.BOOL),
            'CloseHandle': ([W.HANDLE], W.BOOL),
            'WriteFile': ([W.HANDLE, W.LPCVOID, W.DWORD, C.POINTER(W.DWORD), W.LPVOID], W.BOOL),
        }
        for name, (args, result) in signatures.items():
            func = getattr(self.k, name)
            func.argtypes, func.restype = args, result
        self.handle = self.k.CreateFileW('\\\\.\\' + port.upper(), 0xc0000000, 0, None, 3, 0, None)
        if self.handle == C.c_void_p(-1).value:
            raise C.WinError(C.get_last_error())
        try:
            dcb = DCB(); dcb.length = C.sizeof(dcb)
            self.check(self.k.GetCommState(self.handle, C.byref(dcb)))
            self.check(self.k.BuildCommDCBW(f'baud={int(baud)} parity=n data=8 stop=1 dtr={"on" if dtr else "off"} rts=off xon=off odsr=off octs=off idsr=off', C.byref(dcb)))
            self.check(self.k.SetCommState(self.handle, C.byref(dcb)))
            self.check(self.k.SetCommTimeouts(self.handle, C.byref(Timeouts(20, 0, 100, 0, 1000))))
            self.check(self.k.EscapeCommFunction(self.handle, 5 if dtr else 6))  # SETDTR
        except Exception:
            self.close()
            raise

    @staticmethod
    def check(ok):
        if not ok:
            raise C.WinError(C.get_last_error())

    def read(self):
        buf, n = C.create_string_buffer(2048), W.DWORD()
        self.check(self.k.ReadFile(self.handle, buf, len(buf), C.byref(n), None))
        return buf.raw[:n.value]

    def write(self, data):
        n = W.DWORD()
        buf = C.create_string_buffer(data)
        self.check(self.k.WriteFile(self.handle, buf, len(data), C.byref(n), None))
        if n.value != len(data):
            raise OSError('Incomplete serial write')

    def close(self):
        if self.handle is not None:
            self.k.EscapeCommFunction(self.handle, 6)  # CLRDTR
            self.k.CloseHandle(self.handle)
            self.handle = None


