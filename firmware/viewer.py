"""Tactile9 real hardware viewer. Windows + Python standard library only."""
import collections
import csv
import ctypes as C
from ctypes import wintypes as W
import datetime as dt
import pathlib
import queue
import re
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox
import winreg

ROOT = pathlib.Path(__file__).resolve().parent
PINS = ['PB0', 'PA7', 'PA6', 'PA5', 'PA4', 'PA3', 'PA2', 'PA1', 'PA0']
GRID = [6, 3, 0, 7, 4, 1, 8, 5, 2]
COLORS = ['#ef7854', '#e2af36', '#71b951', '#2dc7ac', '#29b6d9', '#5b91ed', '#9a81ee', '#e77fba', '#c3cddc']
BG, PANEL, TEXT, MUTED = '#101923', '#192633', '#edf4fb', '#9aafc3'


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
    def __init__(self, port):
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
            self.check(self.k.BuildCommDCBW('baud=115200 parity=n data=8 stop=1 dtr=on rts=off xon=off odsr=off octs=off idsr=off', C.byref(dcb)))
            self.check(self.k.SetCommState(self.handle, C.byref(dcb)))
            self.check(self.k.SetCommTimeouts(self.handle, C.byref(Timeouts(20, 0, 100, 0, 1000))))
            self.check(self.k.EscapeCommFunction(self.handle, 5))  # SETDTR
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

    def close(self):
        if self.handle is not None:
            self.k.EscapeCommFunction(self.handle, 6)  # CLRDTR
            self.k.CloseHandle(self.handle)
            self.handle = None


class Viewer:
    def __init__(self, root):
        self.root = root
        root.title('Tactile9 | 九路触觉实时采集')
        root.geometry('1180x940'); root.minsize(950, 920); root.configure(bg=BG)
        self.events = queue.Queue(maxsize=2000)
        self.stop = threading.Event()
        self.worker = None
        self.history = collections.deque(maxlen=1000)
        self.arrivals = collections.deque(maxlen=100)
        self.last_rx = 0; self.last_seq = None; self.frames = 0; self.lost = 0
        self.record_file = None; self.writer = None; self.last_flush = 0
        self.last_values = None
        style = ttk.Style(); style.theme_use('clam')
        style.configure('TButton', padding=7)
        top = tk.Frame(root, bg=BG); top.pack(fill='x', padx=24, pady=(20, 12))
        tk.Label(top, text='TACTILE / 09', fg=TEXT, bg=BG, font=('Segoe UI', 22, 'bold')).pack(side='left')
        self.port = ttk.Combobox(top, width=10, state='readonly'); self.port.pack(side='left', padx=(36, 8))
        ttk.Button(top, text='刷新端口', command=self.refresh).pack(side='left', padx=4)
        self.connect_button = ttk.Button(top, text='连接', command=self.toggle); self.connect_button.pack(side='left', padx=4)
        self.record_button = ttk.Button(top, text='开始记录 CSV', command=self.record); self.record_button.pack(side='right')
        self.status = tk.StringVar(value='未连接 · 请连接开发板 Type-C 数据线')
        tk.Label(root, textvariable=self.status, fg='#59d4c4', bg=BG, anchor='w', font=('Microsoft YaHei UI', 11)).pack(fill='x', padx=24)
        tk.Label(root, text='12 位 ADC 原始值  0–4095  |  目标 50 帧/秒  |  尚未标定为力值', fg=MUTED, bg=BG, anchor='w').pack(fill='x', padx=24, pady=(5, 12))
        middle = tk.Frame(root, bg=BG); middle.pack(fill='both', expand=True, padx=24)
        grid = tk.Frame(middle, bg=BG); grid.pack(side='left', fill='both', expand=True)
        self.cards = {}
        for pos, ch in enumerate(GRID):
            r, c = divmod(pos, 3)
            grid.rowconfigure(r, weight=1); grid.columnconfigure(c, weight=1)
            card = tk.Frame(grid, bg=PANEL, padx=15, pady=12, highlightthickness=1, highlightbackground='#2d4052')
            card.grid(row=r, column=c, sticky='nsew', padx=5, pady=5)
            tk.Label(card, text=f'S{ch+1}  /  {PINS[ch]}', bg=PANEL, fg=COLORS[ch], font=('Segoe UI', 12, 'bold')).pack(anchor='w')
            value = tk.Label(card, text='—', bg=PANEL, fg=TEXT, font=('Segoe UI', 30, 'bold')); value.pack(expand=True)
            voltage = tk.Label(card, text='等待数据', bg=PANEL, fg=MUTED, font=('Segoe UI', 10)); voltage.pack()
            self.cards[ch] = value, voltage
        side = tk.Frame(middle, bg=BG, padx=18); side.pack(side='right', fill='y')
        tk.Label(side, text='采集状态', bg=BG, fg=TEXT, font=('Microsoft YaHei UI', 12, 'bold')).pack(anchor='w', pady=8)
        self.metrics = tk.StringVar(value='接收帧数  0\n\n实测速率  —\n\n序号缺口  0')
        tk.Label(side, textvariable=self.metrics, bg=BG, fg=MUTED, justify='left', font=('Microsoft YaHei UI', 11)).pack(anchor='w')
        tk.Label(side, text='轻按各位置核对编号\n\n电压按 3.3 V 参考估算\n\n曲线显示最近 10 秒', bg=BG, fg=MUTED, justify='left').pack(anchor='w', pady=24)
        self.auto_y = tk.BooleanVar(value=False)
        tk.Checkbutton(side, text='曲线自动缩放', variable=self.auto_y, bg=BG, fg=TEXT, selectcolor=PANEL, activebackground=BG).pack(anchor='w')
        tk.Label(root, text='九路时间曲线 · ADC', fg=TEXT, bg=BG, anchor='w').pack(fill='x', padx=30, pady=(14, 5))
        self.plot = tk.Canvas(root, bg=PANEL, height=215, highlightthickness=0)
        self.plot.pack(fill='x', padx=29)
        legend = tk.Frame(root, bg=BG); legend.pack(fill='x', padx=29, pady=6)
        for i, color in enumerate(COLORS):
            tk.Label(legend, text=f'● S{i+1}', bg=BG, fg=color).pack(side='left', padx=9)
        self.file_status = tk.StringVar(value='未记录 · 开始记录后将原始数据保存到程序旁的 data 文件夹')
        tk.Label(root, textvariable=self.file_status, bg=BG, fg=MUTED, anchor='w').pack(fill='x', padx=29, pady=(0, 14))
        self.refresh(); root.after(50, self.tick); root.protocol('WM_DELETE_WINDOW', self.close)

    def refresh(self):
        try:
            available = ports(); self.port['values'] = available
            if self.port.get() not in available:
                self.port.set(available[0] if len(available) == 1 else '')
            if not available and not self.worker:
                self.status.set('未发现串口 · 请连接 STM32 板上的 Type-C 数据线，再刷新端口')
        except OSError as exc:
            self.status.set(f'无法枚举端口：{exc}')

    def emit(self, event):
        while not self.stop.is_set():
            try:
                self.events.put(event, timeout=.1); return
            except queue.Full:
                continue

    def receive(self, port):
        serial = None
        try:
            serial = Serial(port); self.emit(('connected', port))
            pending = b''
            while not self.stop.is_set():
                pending += serial.read()
                while b'\n' in pending:
                    line, pending = pending.split(b'\n', 1)
                    frame = parse_frame(line)
                    if frame is not None:
                        self.emit(('frame', (time.monotonic(), dt.datetime.now().isoformat(timespec='milliseconds'), frame)))
                if len(pending) > 4096:
                    pending = b''
        except Exception as exc:
            self.emit(('error', str(exc)))
        finally:
            if serial is not None:
                serial.close()

    def toggle(self):
        if self.worker:
            self.disconnect(); return
        if not self.port.get():
            self.refresh(); self.status.set('请选择开发板的 COM 端口后连接'); return
        self.stop.clear(); self.history.clear(); self.arrivals.clear()
        self.last_rx = 0; self.last_seq = None; self.frames = 0; self.lost = 0
        self.last_values = None
        for value, voltage in self.cards.values():
            value.config(text='—'); voltage.config(text='等待数据')
        self.worker = threading.Thread(target=self.receive, args=(self.port.get(),), daemon=True)
        self.worker.start(); self.connect_button.config(text='断开'); self.port.config(state='disabled')
        self.status.set('正在连接…')

    def disconnect(self):
        self.stop.set()
        if self.worker:
            self.worker.join(timeout=1.5)
            if self.worker.is_alive():
                self.status.set('正在等待串口读取结束…'); return
        self.worker = None
        while not self.events.empty():
            self.events.get_nowait()
        self.stop_record(); self.connect_button.config(text='连接'); self.port.config(state='readonly')
        self.status.set('已断开 · 下方保留最后一次读数')

    def record(self):
        if self.record_file:
            self.stop_record(); return
        if not self.worker or time.monotonic() - self.last_rx > 2:
            messagebox.showinfo('尚无数据', '先连接开发板，并确认九路数据正在更新。'); return
        try:
            folder = ROOT / 'data'; folder.mkdir(exist_ok=True)
            path = folder / ('tactile9_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.csv')
            self.record_file = path.open('x', encoding='utf-8', newline='')
            self.writer = csv.writer(self.record_file)
            self.writer.writerow(['pc_time', 'seq', 't_ms'] + [f's{i+1}' for i in range(9)])
            self.record_file.flush(); self.record_button.config(text='停止记录')
            self.file_status.set(f'正在记录：{path.name}  /  data 文件夹')
        except OSError as exc:
            self.stop_record(); messagebox.showerror('记录失败', str(exc))

    def stop_record(self):
        if self.record_file:
            filename = self.record_file.name
            try:
                self.record_file.close()
                self.file_status.set(f'已保存：{pathlib.Path(filename).name}')
            except OSError as exc:
                self.file_status.set(f'保存错误：{exc}')
            self.record_file = None; self.writer = None
        self.record_button.config(text='开始记录 CSV')

    def tick(self):
        for _ in range(1000):
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == 'connected':
                self.status.set(f'{payload} 已打开 · 等待开发板数据')
            elif kind == 'error':
                self.disconnect(); self.status.set('连接中断：' + payload)
            elif kind == 'frame':
                now, pc_time, data = payload
                if self.last_seq is not None:
                    delta = (data[0] - self.last_seq) & 0xffffffff
                    if delta < 0x80000000:
                        self.lost += max(0, delta - 1)
                    else:
                        self.history.clear()  # MCU restarted
                self.last_seq = data[0]; self.last_rx = now; self.frames += 1
                self.arrivals.append(now); self.history.append((now, data[2:])); self.last_values = data[2:]
                if self.writer:
                    try:
                        self.writer.writerow([pc_time] + data)
                        if now - self.last_flush > 1:
                            self.record_file.flush(); self.last_flush = now
                    except OSError as exc:
                        self.stop_record(); self.file_status.set(f'记录失败：{exc}')
        if self.last_values:
            for i, count in enumerate(self.last_values):
                value, voltage = self.cards[i]
                value.config(text=str(count))
                voltage.config(text=f'约 {count * 3.3 / 4095:.3f} V')
        if self.worker and self.last_rx:
            age = time.monotonic() - self.last_rx
            if age > 2:
                self.status.set(f'数据已停更 {age:.1f} 秒 · 检查 USB 连接（显示值为旧值）')
            else:
                self.status.set(f'{self.port.get()}  实时接收中 · 9 路有效数据')
        rate = 0
        if len(self.arrivals) > 1 and time.monotonic() - self.last_rx < 2:
            rate = (len(self.arrivals)-1) / max(.001, self.arrivals[-1]-self.arrivals[0])
        self.metrics.set(f'接收帧数  {self.frames:,}\n\n实测速率  {rate:.1f} Hz\n\n序号缺口  {self.lost:,}')
        self.draw(); self.root.after(50, self.tick)

    def draw(self):
        canvas = self.plot; canvas.delete('all')
        w, h = canvas.winfo_width(), canvas.winfo_height()
        left, right, top, bottom = 52, max(60, w-15), 15, h-28
        now = time.monotonic(); rows = [(t,v) for t,v in self.history if t >= now-10]
        ceiling = max(20, int(max((max(v) for _,v in rows), default=20)*1.2)) if self.auto_y.get() else 4095
        for fraction in (0, .25, .5, .75, 1):
            y = bottom - fraction*(bottom-top)
            canvas.create_line(left, y, right, y, fill='#2d4052')
            canvas.create_text(left-7, y, text=str(round(ceiling*fraction)), fill=MUTED, anchor='e')
        for sec in (10, 8, 6, 4, 2, 0):
            x = right - sec/10*(right-left)
            canvas.create_text(x, h-12, text=f'-{sec}s' if sec else '现在', fill=MUTED)
        for ch in range(9):
            points = []
            for t, values in rows:
                points.extend((right-(now-t)/10*(right-left), bottom-values[ch]/ceiling*(bottom-top)))
            if len(points) >= 4:
                canvas.create_line(*points, fill=COLORS[ch], width=1.5)

    def close(self):
        self.disconnect()
        if self.worker and self.worker.is_alive():
            self.root.after(200, self.close)
        else:
            self.root.destroy()


if __name__ == '__main__':
    root = tk.Tk(); Viewer(root); root.mainloop()
