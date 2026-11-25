"""XYZ tactile sampler. Standard library only; no commands run on import."""
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import statistics
import threading
import time
from dataclasses import dataclass, asdict

ROOT = Path(__file__).resolve().parent
CX, CY, SURFACE, SAFE = 160.90, 134.10, 18.10, 41.0
LIMIT = 18.0
MAX_POINTS = 10000
SAME_POINT_Z = 20.0
TRANSFER_Z = 25.0
MAX_DEPTH = 10.0  # User-requested displacement range; not a force calibration.


def finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('请输入有限数值')
    return value


def parse_position(line):
    # Ignore the step-count section of older Marlin M114 replies.
    line = re.split(r'\bCount\b', line, maxsplit=1, flags=re.I)[0].strip()
    # Legacy Rainbow I3 replies concatenate axes: X:160.90Y:134.10Z:18.70.
    # A word boundary fails between a digit and Y/Z because both are word chars.
    matches = re.findall(
        r'(?<![A-Za-z_])([XYZ]):\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))(?=\s|[XYZE]:|$)', line)
    found = dict(matches)
    if len(matches) == 3 and set(found) == set('XYZ'):
        return {k: finite(found[k]) for k in 'XYZ'}
    return None


def parse_frame(line):
    if len(line) > 160 or not re.fullmatch(rb'\d+(,\d+){10}', line.strip()):
        return None
    v = [int(x) for x in line.strip().split(b',')]
    if any(x > 0xffffffff for x in v[:2]) or any(x > 4095 for x in v[2:]):
        return None
    return v


@dataclass(frozen=True)
class Calibration:
    cx: float = CX
    cy: float = CY
    surface: float = SURFACE
    slope_x: float = 0.0
    slope_y: float = 0.0

    def height(self, x, y):
        return self.surface + self.slope_x*(x-self.cx) + self.slope_y*(y-self.cy)

    def xy_bounds(self):
        # Calibration may shift the origin, but cannot expand the confirmed fixture area.
        return {'X': (max(CX-LIMIT, self.cx-LIMIT), min(CX+LIMIT, self.cx+LIMIT)),
                'Y': (max(CY-LIMIT, self.cy-LIMIT), min(CY+LIMIT, self.cy+LIMIT))}

    def validate(self):
        for value in asdict(self).values():
            finite(value)
        if not CX-LIMIT <= self.cx <= CX+LIMIT or not CY-LIMIT <= self.cy <= CY+LIMIT:
            raise ValueError('新中心必须位于已确认的原实验区域内')
        bounds = self.xy_bounds()
        for x in bounds['X']:
            for y in bounds['Y']:
                z = self.height(x, y)
                if not MAX_DEPTH <= z <= SAME_POINT_Z-0.1:
                    raise ValueError('表面模型须满足：10 ≤ 表面 Z ≤ 19.90，以保留 Z=20 卸载间隙')
        return self

    def bounds(self, x, y):
        return self.xy_bounds() | {'Z': (self.height(x,y)-MAX_DEPTH, SAFE)}

    def check_position(self, pos, tolerance=0.0):
        bounds = self.bounds(pos['X'],pos['Y'])
        if any(not lo-tolerance <= finite(pos[k]) <= hi+tolerance for k,(lo,hi) in bounds.items()):
            raise ValueError('坐标超出当前校准与原实验区域的交集')


@dataclass(frozen=True)
class Plan:
    x_start: float = -15.0
    x_end: float = 15.0
    step: float = 3.0
    y_offset: float = 0.0
    depths: tuple = (0.0, 0.25, 0.5)
    settle: float = 0.5
    duration: float = 1.0
    calibration: Calibration = Calibration()

    def points(self):
        self.calibration.validate()
        values = [self.x_start, self.x_end, self.step, self.y_offset,
                  self.settle, self.duration, *self.depths]
        for x in values:
            finite(x)
        if not -LIMIT <= self.x_start <= self.x_end <= LIMIT:
            raise ValueError('X 偏移必须在 -18～18 mm 内，起点不能大于终点')
        if not -LIMIT <= self.y_offset <= LIMIT:
            raise ValueError('Y 偏移必须在 -18～18 mm 内')
        if self.step < 0.1 or self.step > 36:
            raise ValueError('X 步距应在 0.1～36 mm 内')
        if not self.depths or len(self.depths) > 101 or any(d < 0 or d > MAX_DEPTH for d in self.depths):
            raise ValueError('下压深度限定为 0～10 mm，最多 101 档')
        if tuple(sorted(set(self.depths))) != tuple(self.depths):
            raise ValueError('下压深度需从小到大排列且不能重复')
        if not 0.5 <= self.settle <= 30 or not 1 <= self.duration <= 30:
            raise ValueError('停稳时间 0.5～30 秒；采集时间 1～30 秒')
        n = math.floor((self.x_end - self.x_start) / self.step + 1e-8) + 1
        if n * len(self.depths) > MAX_POINTS:
            raise ValueError(f'单次最多 {MAX_POINTS} 个采样点')
        result = []
        for i in range(n):
            dx = round(self.x_start + self.step * i, 5)
            for depth in self.depths:
                x, y = round(self.calibration.cx+dx,5), round(self.calibration.cy+self.y_offset,5)
                surface = self.calibration.height(x,y)
                point = {'point_id': len(result)+1, 'dx': dx, 'dy': self.y_offset,
                         'depth': depth, 'X': x, 'Y': y, 'Z': round(surface-depth,5),
                         'surface_z': round(surface,5)}
                self.calibration.check_position({k:point[k] for k in 'XYZ'},1e-6)
                result.append(point)
        return result


class Printer:
    def __init__(self, serial, log=lambda s: None, calibration=Calibration()):
        self.calibration = calibration.validate()
        self.serial = serial
        self.log = log
        self.buffer = b''
        self.valid = True
        self.position = None
        self.estop = threading.Event()
        self.reference = {'method': 'not_confirmed'}
        self.event_hook = None
        self.health_check = None
        self.command_seq = 0
        self.firmware_info = []

    def emit(self, event, **fields):
        if self.event_hook:
            self.event_hook(event, time.monotonic(), **fields)

    def command(self, cmd, timeout=15):
        if not self.valid or self.estop.is_set():
            raise RuntimeError('通信状态不可靠，必须重新连接并核对坐标')
        self.log('> ' + cmd)
        deadline = time.monotonic() + timeout
        lines = []
        try:
            if self.health_check:
                self.health_check()
            self.command_seq += 1
            command_id = self.command_seq
            self.emit('command_send', command_id=command_id, command=cmd)
            self.serial.write((cmd + '\n').encode('ascii'))
            while time.monotonic() < deadline:
                if self.health_check:
                    self.health_check()
                if self.estop.is_set():
                    raise RuntimeError('已请求急停；需要断电/复位并重新校准')
                self.buffer += self.serial.read()
                if len(self.buffer) > 65536:
                    raise RuntimeError('打印机应答超过上限')
                while b'\n' in self.buffer:
                    b, self.buffer = self.buffer.split(b'\n', 1)
                    line = b.decode('ascii', 'replace').strip()
                    if not line:
                        continue
                    self.emit('reply_receive', command_id=command_id, command=cmd, response=line, reported=parse_position(line))
                    self.log('< ' + line)
                    lines.append(line)
                    if re.search(r'(^start$|error:|resend:|^rs\s|halted|killed|unknown command)', line, re.I):
                        raise RuntimeError('打印机错误或复位：' + line)
                    if re.match(r'^ok(?:\s|$)', line, re.I):
                        self.emit('planner_drained' if cmd == 'M400' else 'command_ack', command_id=command_id, command=cmd, response=line)
                        return lines
            raise TimeoutError('打印机应答超时：' + cmd)
        except Exception as exc:
            self.valid = False
            self.position = None
            self.emit('command_error', command=cmd, response=str(exc))
            raise

    def identify(self):
        lines = self.command('M115')
        self.firmware_info = list(lines)
        if not any('MARLIN' in x.upper() for x in lines):
            self.valid = False
            raise RuntimeError('未识别为 Marlin 打印机；请核对端口和波特率')
        self.command('M119')
        return self.get_position()

    def get_position(self):
        lines = self.command('M114')
        for line in lines:
            pos = parse_position(line)
            if pos is not None:
                self.position = pos
                return dict(pos)
        self.valid = False
        self.position = None
        raise RuntimeError('M114 坐标无法解析，已锁定运动。原始返回：' + ' | '.join(lines)[:400])

    def move(self, **axes):
        if not self.valid or self.estop.is_set() or self.position is None:
            raise RuntimeError('打印机状态或位置不可信，请重新连接并核对坐标')
        if not axes or any(k not in 'XYZ' for k in axes):
            raise ValueError('只允许 XYZ 运动')
        if 'Z' in axes and len(axes)>1:
            raise ValueError('Z 运动必须与 XY 横移分开')
        if ('X' in axes or 'Y' in axes) and self.position['Z'] < TRANSFER_Z - 0.02:
            raise ValueError('横移前必须先抬到 Z=25 mm')
        for k, v in axes.items():
            v = finite(v)
            location = dict(self.position or {}) | axes
            low, high = self.calibration.bounds(location['X'],location['Y'])[k]
            if not low-1e-6 <= v <= high+1e-6:
                raise ValueError(f'{k} 超出已确认的实验范围 {low:.2f}～{high:.2f}')
        self.command('G90')
        feed = 60 if 'Z' in axes else 600
        self.command('G1 ' + ' '.join(f'{k}{v:.3f}' for k,v in axes.items()) + f' F{feed}')
        self.command('M400', timeout=75)
        pos = self.get_position()
        if any(abs(pos[k]-v) > 0.03 for k,v in axes.items()):
            self.valid = False
            self.position = None
            raise RuntimeError('返回坐标与目标不符，停止后续动作')
        self.emit('motion_complete', reported=pos)
        return pos

    def restore_known_position(self, coordinates, *, operator_confirmed=False):
        """Assign a physically known current location; never a substitute for homing."""
        if not operator_confirmed:
            raise ValueError('须由操作者确认实际当前位置已知且没有移动或滑落')
        if set(coordinates) != set('XYZ'):
            raise ValueError('必须输入完整的实际当前位置 XYZ')
        target = {k: finite(coordinates[k]) for k in 'XYZ'}
        bounds = self.calibration.bounds(target['X'],target['Y'])
        if any(not bounds[k][0] <= target[k] <= bounds[k][1] for k in 'XYZ'):
            raise ValueError('已知位置必须处于已确认的实验范围内；位置未知时不能用此功能')
        self.command('M400', timeout=75)
        before = self.get_position()
        self.command('G92 ' + ' '.join(f'{k}{target[k]:.3f}' for k in 'XYZ'))
        after = self.get_position()
        if any(abs(after[k]-target[k]) > .03 for k in 'XYZ'):
            self.valid = False
            self.position = None
            self.reference = {'method':'failed_restore'}
            raise RuntimeError('坐标赋值后的返回不符，保持运动锁定')
        self.reference = {'method':'operator_confirmed_known_location_G92',
                          'before':before,'assigned':target,
                          'time':dt.datetime.now().astimezone().isoformat(),
                          'physical_homing_performed':False}
        self.log('恢复已知位置（未执行机械归零）：'+json.dumps(self.reference,ensure_ascii=False))
        return after

    def emergency(self):
        self.estop.set()
        self.valid = False
        self.position = None
        self.emit('emergency', command='M112')
        # Old firmware can queue M112. A physical power switch is still necessary.
        self.serial.write(b'M112\n')

    def close(self):
        self.valid = False
        self.position = None
        self.serial.close()


class Sensor:
    def __init__(self, serial):
        self.serial = serial
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.frames = []
        self.latest = None
        self.error = None
        self.sinks = []
        self.malformed_lines = 0
        self.thread = threading.Thread(target=self.read_loop, daemon=True)
        self.thread.start()

    def read_loop(self):
        buffer = b''
        try:
            while not self.stop.is_set():
                buffer += self.serial.read()
                if len(buffer) > 65536:
                    raise RuntimeError('传感器数据不符合协议')
                while b'\n' in buffer:
                    line, buffer = buffer.split(b'\n', 1)
                    v = parse_frame(line)
                    if v is not None:
                        with self.lock:
                            frame = (time.monotonic(), dt.datetime.now().astimezone().isoformat(timespec='milliseconds'), v)
                            self.latest = frame
                            self.frames.append(frame)
                            self.frames = self.frames[-5000:]
                            for sink in self.sinks:
                                sink(frame)  # Queue insertion only; no disk I/O.
                    elif line.strip() and not line.startswith(b'seq,t_ms,'):
                        self.malformed_lines += 1
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.serial.close()

    def check(self):
        if self.error:
            raise RuntimeError('传感器断连：' + self.error)
        with self.lock:
            latest = self.latest
        if not latest or time.monotonic()-latest[0] > 0.5:
            raise RuntimeError('传感器数据未更新；禁止开始下压采样')
        return latest

    def subscribe(self, sink):
        with self.lock:
            self.sinks.append(sink)

    def unsubscribe(self, sink):
        with self.lock:
            if sink in self.sinks:
                self.sinks.remove(sink)

    def window(self, start, end):
        with self.lock:
            return [f for f in self.frames if start <= f[0] <= end]

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)


def quality(frames, duration):
    if len(frames) < max(10, int(duration*10)):
        return 'insufficient_frames'
    if frames[-1][0]-frames[0][0] < duration*0.6:
        return 'short_time_span'
    for a,b in zip(frames, frames[1:]):
        if ((b[2][0]-a[2][0]) & 0xffffffff) != 1:
            return 'sequence_gap_or_reset'
        elapsed = (b[2][1]-a[2][1]) & 0xffffffff
        if elapsed == 0 or elapsed > 250 or b[0]-a[0] > 0.5:
            return 'timing_gap_or_reset'
    return 'valid'


class Recorder:
    def __init__(self, base, metadata, *, raw_name='raw.csv'):
        self.path = Path(base) / ('run_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        self.path.mkdir(parents=True, exist_ok=False)
        self.meta = metadata | {'coordinate_source':'Marlin M114 after M400; open-loop, not encoder measurement',
                                'timing':'host receive time after settle; no hardware trigger',
                                'surface_model':'center + slope_x*dx + slope_y*dy; operator-measured, not automatic contact detection', 'outcome':'running'}
        self.raw = (self.path/raw_name).open('x', newline='', encoding='utf-8-sig')
        self.summary = (self.path/'points.csv').open('x', newline='', encoding='utf-8-sig')
        self.rw, self.sw = csv.writer(self.raw), csv.writer(self.summary)
        self.rw.writerow(['point_id','host_time','host_monotonic_s','seq','t_ms','target_x_mm','target_y_mm','target_z_mm',
                          'reported_x_mm','reported_y_mm','reported_z_mm','dx_mm','dy_mm','depth_mm','quality']+[f's{i}' for i in range(1,10)]+['surface_z_mm','source_line','repeat_index'])
        self.sw.writerow(['point_id','x_mm','y_mm','z_mm','dx_mm','dy_mm','depth_mm','quality','frames','first_seq','last_seq']+
                         [f's{i}_mean' for i in range(1,10)]+[f's{i}_std' for i in range(1,10)]+['surface_z_mm','source_line','repeat_index'])
        self.save_meta()

    def save_plan(self, points):
        with (self.path/'resolved_plan.csv').open('x',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(points[0]));w.writeheader();w.writerows(points)

    def save_meta(self):
        (self.path/'session.json').write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding='utf-8')

    def point(self, point, pos, frames, status):
        for mono,wall,v in frames:
            self.rw.writerow([point['point_id'],wall,f'{mono:.6f}',*v[:2],point['X'],point['Y'],point['Z'],
                              pos['X'],pos['Y'],pos['Z'],point['dx'],point['dy'],point['depth'],status,*v[2:],point.get('surface_z',point['Z']+point['depth']),point.get('source_line',''),point.get('repeat_index',1)])
        means = [statistics.mean(f[2][i+2] for f in frames) for i in range(9)] if frames else ['']*9
        stds = [statistics.pstdev(f[2][i+2] for f in frames) for i in range(9)] if frames else ['']*9
        self.sw.writerow([point['point_id'],pos['X'],pos['Y'],pos['Z'],point['dx'],point['dy'],point['depth'],status,
                          len(frames),frames[0][2][0] if frames else '',frames[-1][2][0] if frames else '',*means,*stds,point.get('surface_z',point['Z']+point['depth']),point.get('source_line',''),point.get('repeat_index',1)])
        for f in (self.raw,self.summary):
            f.flush()
            os.fsync(f.fileno())

    def close(self, outcome):
        self.meta['outcome'] = outcome
        self.meta['finished_at'] = dt.datetime.now().astimezone().isoformat()
        try:
            self.save_meta()
        finally:
            self.raw.close()
            self.summary.close()


class Stopped(Exception):
    pass


def capture(sensor, stop, settle, duration):
    # Continue consuming USB data during settling; discard earlier frames by time.
    if stop.wait(settle):
        raise Stopped('已停止')
    sensor.check()
    start = time.monotonic()
    cancelled = stop.wait(duration)
    frames = sensor.window(start, time.monotonic())
    status = 'cancelled' if cancelled else quality(frames, duration)
    if sensor.error:
        status = 'sensor_error'
    return frames, status


def run_plan(printer, sensor, plan, recorder, stop, progress=lambda *args: None):
    try:
        points = plan.points()  # Reject ALL bad rows before any motion.
        if printer.calibration != plan.calibration:
            raise ValueError('采样计划与打印机校准不一致，请重新导入或预览计划')
        recorder.save_plan(points)
    except Exception as exc:
        recorder.close('validation_error: '+str(exc))
        raise
    outcome = 'aborted'
    previous_xy = None
    try:
        for p in points:
            if stop.is_set():
                raise Stopped('已停止')
            sensor.check()
            xy = (p['X'], p['Y'])
            if xy == previous_xy:
                # Same XY location: unload to Z=20, without issuing XY motion.
                printer.move(Z=SAME_POINT_Z)
            else:
                printer.move(Z=TRANSFER_Z)
                if stop.is_set():
                    raise Stopped('已停止')
                printer.move(X=p['X'], Y=p['Y'])
            if stop.is_set():
                raise Stopped('已停止')
            sensor.check()
            pos = printer.move(Z=p['Z'])
            frames, status = capture(sensor, stop, p.get('settle_s',plan.settle), p.get('duration_s',plan.duration))
            recorder.point(p, pos, frames, status)
            progress(p['point_id'], len(points), pos)
            if status != 'valid':
                raise RuntimeError('采样中止，数据质量：' + status)
            previous_xy = xy
        outcome = 'completed'
    except Stopped:
        outcome = 'stopped'
    except Exception as exc:
        outcome = 'error: ' + str(exc)
        raise
    finally:
        try:
            if printer.valid and not printer.estop.is_set():
                printer.move(Z=SAFE)
            elif outcome == 'completed':
                outcome = 'error: printer not valid at finish'
        except Exception as exc:
            outcome = 'retract_failed: ' + str(exc)
            raise
        finally:
            recorder.close(outcome)
    return outcome
