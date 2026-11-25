"""Protocol/recording checks using test-only data; no hardware is opened."""
import csv
import ctypes
import pathlib
import tempfile
import time
import tkinter as tk
import viewer

assert ctypes.sizeof(viewer.DCB) == 28
assert viewer.parse_frame(b'seq,t_ms,s1,s2,s3,s4,s5,s6,s7,s8,s9') is None
assert viewer.parse_frame(b'1,20,0,0,0,0,0,0,0,0,4095\r')[-1] == 4095
for invalid in [b'1,20,0,0,0,0,0,0,0,0,4096', b'1,20,0,0', b'1,20,-1,0,0,0,0,0,0,0,0']:
    assert viewer.parse_frame(invalid) is None

# Exercise split USB reads, multiple lines per read and malformed records.
class FakeSerial:
    def __init__(self, port):
        self.parts = iter([b'1,20,0,0,0,0,', b'0,0,0,0,1\r\n2,40,0,0,0,0,0,0,0,0,2\n', b'bad\n'])
    def read(self):
        try:
            return next(self.parts)
        except StopIteration:
            v.stop.set(); return b''
    def close(self):
        pass

with tempfile.TemporaryDirectory(prefix='tactile9_test_') as directory:
    root = tk.Tk(); root.withdraw()
    v = viewer.Viewer(root)
    original_serial = viewer.Serial; viewer.Serial = FakeSerial
    v.receive('COM99'); viewer.Serial = original_serial
    v.tick()
    assert v.frames == 2 and v.last_values[-1] == 2
    v.stop.clear(); v.worker = object()
    viewer.ROOT = pathlib.Path(directory)
    v.record()
    v.events.put(('frame', (time.monotonic(), 'test-only', [5,100]+[100]*9)))
    v.tick(); assert v.lost == 2
    v.stop_record()
    recorded = list((viewer.ROOT/'data').glob('*.csv'))
    rows = list(csv.reader(recorded[0].open(encoding='utf-8')))
    assert len(rows) == 2 and rows[1][1:] == ['5','100']+['100']*9
    v.last_rx = time.monotonic()-3; v.tick()
    assert '停更' in v.status.get()
    v.worker = None; root.destroy()
print('PASS: framing, range checks, sequence gaps, CSV recording, stale status')
