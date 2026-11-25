"""Continuous receive logging and fixed-XY staircase trials. No hardware on import."""
import bisect
import csv
import datetime as dt
import os
import queue
import threading
import time
from dataclasses import replace

from sampling_core import Calibration, Recorder, Stopped, SAFE, SAME_POINT_Z, TRANSFER_Z, quality
from sampling_plan import DiscretePlan

SETTLE_S, DURATION_S = 3.0, 6.0
RAW_FIELDS = ['session_id', 'trial_id', 'point_id', 'frame_seq',
              'pc_receive_timestamp', 'stm32_t_ms', *[f's{i}' for i in range(1, 10)],
              'phase', 'label_valid', 'nominal_depth_mm', 'target_depth_mm', 'planned_depth_mm',
              'target_x_mm', 'target_y_mm', 'target_z_mm',
              'reported_x_mm', 'reported_y_mm', 'reported_z_mm',
              'seq_delta', 'device_dt_ms', 'frame_quality']
EVENT_FIELDS = ['session_id', 'event_id', 'pc_timestamp', 'trial_id', 'point_id',
                'phase', 'event', 'command_id', 'command', 'response',
                'target_x_mm', 'target_y_mm', 'target_z_mm', 'target_depth_mm', 'planned_depth_mm',
                'reported_x_mm', 'reported_y_mm', 'reported_z_mm',
                'label_valid', 'nominal_depth_mm']


def timed_plan(plan):
    """Make the executed and previewed snapshot explicitly use 3 s + 6 s."""
    if isinstance(plan, DiscretePlan):
        return replace(plan, rows=tuple(replace(r, settle_s=SETTLE_S, duration_s=DURATION_S)
                                       for r in plan.rows), settle=SETTLE_S, duration=DURATION_S)
    return replace(plan, settle=SETTLE_S, duration=DURATION_S)


class TimeSeriesRecorder(Recorder):
    def __init__(self, base, metadata, *, queue_size=50000):
        self.origin = time.monotonic()
        wall = dt.datetime.now().astimezone().isoformat(timespec='microseconds')
        super().__init__(base, metadata, raw_name='hold_samples.csv')
        self.session_id = self.path.name
        self.calibration = Calibration(**metadata.get('calibration', {}))
        self.meta.update(session_id=self.session_id, session_start_datetime=wall,
                         host_monotonic_origin_s=self.origin,
                         timing='All new pc_* timestamps are time.monotonic() minus session origin, seconds. '
                                'Host receive/parse time, NOT ADC acquisition time; no device/host synchronization.',
                         stm32_time='Original uint32 t_ms: start of sequential nine-channel scan (HAL_GetTick). '
                                    'Independent board clock, no per-channel timestamp; firmware source inspected.',
                         sampling_mode='fixed_xy_staircase', settle_s=SETTLE_S, duration_s=DURATION_S,
                         label_semantics='Nominal geometric depth only during holding after M400, M114 target '
                                         'agreement and 3 s settling. Not measured displacement or force.',
                         completion_mechanism='G1 ack -> M400 ack (planner drained) -> M114 target match <=0.03 mm. '
                                              'Installed custom binary not independently verified on hardware.',
                         raw_file='raw.csv', legacy_hold_file='hold_samples.csv',
                         flush_fsync_interval_s=1.0)
        self.save_meta()
        self.q = queue.Queue(maxsize=queue_size)
        self.lock = threading.RLock()
        self.error = None
        self.closed = False
        self.finish = threading.Event()
        self.ready = threading.Event()
        self.event_id = 0
        self.frame_count = 0
        self.last_frame = None
        self.sequence_issues = 0
        self.hold_frames = {}
        self.history_times = [self.origin]
        self.history = [dict(trial_id=0, point_id=0, phase='baseline', label_valid=0,
                             nominal_depth_mm='')]
        self.writer = threading.Thread(target=self._write_loop, name='tactile-disk-writer', daemon=True)
        self.writer.start()
        if not self.ready.wait(5):
            self.error = 'Disk writer did not initialize within 5 seconds'
        try:
            self.check()
        except Exception:
            self.close('initialization_error')
            raise

    def _enqueue(self, kind, row):
        if self.error or self.closed:
            return
        try:
            self.q.put_nowait((kind, row))
        except queue.Full:
            self.error = 'Continuous log queue overflow: incomplete session; sampling aborted'

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    def context_at(self, stamp):
        # A sensor frame may be timestamped just before a phase changes and arrive here afterwards.
        i = bisect.bisect_right(self.history_times, stamp) - 1
        return dict(self.history[max(0, i)])

    def phase(self, name, *, point=None, trial_id=None, target=None, reported=None, valid=False):
        with self.lock:
            stamp = time.monotonic()
            ctx = dict(self.history[-1])
            if point is not None:
                ctx.update(point_id=point['point_id'], planned_depth_mm=point['depth'])
            if trial_id is not None:
                ctx['trial_id'] = trial_id
            for axis in 'XYZ':
                ctx['target_'+axis.lower()+'_mm'] = (target or {}).get(axis, '')
                ctx['reported_'+axis.lower()+'_mm'] = (reported or {}).get(axis, '')
            ctx['target_depth_mm'] = (self.calibration.height(target['X'], target['Y'])-target['Z']) if target else ''
            ctx.update(phase=name, label_valid=int(valid and name == 'holding'), nominal_depth_mm='')
            if ctx['label_valid']:
                ctx['nominal_depth_mm'] = ctx.get('planned_depth_mm', '')
            self.history_times.append(stamp)
            self.history.append(ctx)
            self.event('phase_change', stamp)
            return stamp

    def event(self, event, stamp=None, **fields):
        stamp = time.monotonic() if stamp is None else stamp
        with self.lock:
            if event in ('emergency', 'command_error'):
                self.phase('error')
            ctx = self.context_at(stamp)
            reported = fields.pop('reported', None)
            if reported:
                ctx.update({'reported_'+k.lower()+'_mm': v for k, v in reported.items()})
            self.event_id += 1
            row = dict(ctx, session_id=self.session_id, event_id=self.event_id,
                       pc_timestamp=stamp-self.origin, event=event, **fields)
            self._enqueue('event', row)

    def frame(self, frame):
        stamp, _, values = frame
        if stamp < self.origin:
            return
        with self.lock:
            ctx = self.context_at(stamp)
            seq, device_ms = values[:2]
            delta = '' if self.last_frame is None else (seq-self.last_frame[0]) & 0xffffffff
            device_dt = '' if self.last_frame is None else (device_ms-self.last_frame[1]) & 0xffffffff
            status = 'first_frame' if self.last_frame is None else 'valid'
            if delta != '' and delta != 1:
                status = 'sequence_gap_or_reset'
            elif device_dt != '' and (device_dt == 0 or device_dt > 250):
                status = 'device_timing_gap_or_reset'
            elif self.last_frame and stamp-self.last_frame[2] > .5:
                status = 'host_timing_gap'
            if status not in ('valid', 'first_frame'):
                self.sequence_issues += 1
                ctx.update(label_valid=0, nominal_depth_mm='')
            self.last_frame = (seq, device_ms, stamp)
            row = dict(ctx, session_id=self.session_id, frame_seq=seq,
                       pc_receive_timestamp=stamp-self.origin, stm32_t_ms=device_ms,
                       seq_delta=delta, device_dt_ms=device_dt, frame_quality=status,
                       **{f's{i+1}': v for i, v in enumerate(values[2:])})
            if ctx['phase'] == 'holding':
                self.hold_frames.setdefault(ctx['point_id'], []).append(frame)
            self._enqueue('frame', row)

    def take_hold(self, point_id):
        with self.lock:
            return self.hold_frames.pop(point_id, [])

    def _write_loop(self):
        try:
            with (self.path/'raw.csv').open('x', newline='', encoding='utf-8-sig') as raw, \
                 (self.path/'motion_events.csv').open('x', newline='', encoding='utf-8-sig') as events:
                rw = csv.DictWriter(raw, fieldnames=RAW_FIELDS, extrasaction='ignore')
                ew = csv.DictWriter(events, fieldnames=EVENT_FIELDS, extrasaction='ignore')
                rw.writeheader(); ew.writeheader()
                for f in (raw, events):
                    f.flush(); os.fsync(f.fileno())
                self.ready.set()
                last_sync = time.monotonic()
                while not self.finish.is_set() or not self.q.empty():
                    try:
                        kind, row = self.q.get(timeout=.1)
                    except queue.Empty:
                        kind = None
                    if kind == 'frame':
                        rw.writerow(row)
                        self.frame_count += 1
                    elif kind == 'event':
                        ew.writerow(row)
                    if time.monotonic()-last_sync >= 1:
                        for f in (raw, events):
                            f.flush(); os.fsync(f.fileno())
                        last_sync = time.monotonic()
                for f in (raw, events):
                    f.flush(); os.fsync(f.fileno())
        except Exception as exc:
            self.error = 'Continuous log write failed: '+repr(exc)
        finally:
            self.ready.set()

    def close(self, outcome):
        if self.closed:
            return
        self.closed = True
        self.finish.set()
        self.writer.join(timeout=10)
        if self.writer.is_alive():
            self.error = 'Disk writer did not drain within 10 s; file may be incomplete'
        self.meta.update(raw_frames_written=self.frame_count, sequence_issues=self.sequence_issues,
                         logger_error=self.error, pending_records=self.q.qsize(),
                         raw_complete=not self.error and not self.writer.is_alive())
        super().close('logging_error: '+self.error if self.error else outcome)
        if self.error:
            raise RuntimeError(self.error)


def wait_checked(seconds, sensor, recorder, stop, *, allow_stop=True):
    until = time.monotonic()+seconds
    while True:
        recorder.check()
        sensor.check()
        if allow_stop and stop.is_set():
            raise Stopped('Stopped by operator')
        remaining = until-time.monotonic()
        if remaining <= 0:
            return
        if allow_stop:
            stop.wait(min(.05, remaining))
        else:
            time.sleep(min(.05, remaining))


def run_stationary(printer, sensor, recorder, stop):
    """Record current position without commanding motion; same continuous log schema."""
    old_hook, old_health = printer.event_hook, printer.health_check
    attached = False
    outcome = 'error'
    try:
        sensor.check()
        sensor.subscribe(recorder.frame); attached = True
        printer.event_hook = recorder.event
        def health():
            recorder.check(); sensor.check()
        printer.health_check = health
        recorder.phase('baseline')
        printer.command('M400', timeout=75)
        pos = printer.get_position()
        surface = printer.calibration.height(pos['X'], pos['Y'])
        p = dict(point_id=1, **pos, dx=pos['X']-printer.calibration.cx,
                 dy=pos['Y']-printer.calibration.cy, depth=surface-pos['Z'], surface_z=surface)
        recorder.calibration = printer.calibration
        recorder.meta.update(sampling_mode='stationary', firmware_info=printer.firmware_info)
        recorder.save_plan([p])
        recorder.phase('settling', point=p, trial_id=1, target=pos, reported=pos)
        printer.emit('stationary_confirmed', reported=pos)
        wait_checked(SETTLE_S, sensor, recorder, stop)
        start = recorder.phase('holding', point=p, trial_id=1, target=pos, reported=pos,
                               valid=0 <= p['depth'] <= 10)
        status = 'valid'
        try:
            wait_checked(DURATION_S, sensor, recorder, stop)
        except Stopped:
            status = 'cancelled'; raise
        except Exception:
            status = 'sensor_or_logging_error'; raise
        finally:
            end = recorder.phase('transition', point=p, trial_id=1)
            sensor.window(start, end)
            frames = recorder.take_hold(1)
            if status == 'valid':status = quality(frames, DURATION_S)
            recorder.point(p, pos, frames, status)
        if status != 'valid':raise RuntimeError(status)
        outcome = 'completed'
    except Stopped:
        outcome = 'stopped'
    except Exception as exc:
        outcome = 'error: '+str(exc)
        recorder.event('run_error', response=str(exc))
        raise
    finally:
        recorder.phase('finished')
        recorder.event('session_end', response=outcome)
        if attached:sensor.unsubscribe(recorder.frame)
        printer.event_hook, printer.health_check = old_hook, old_health
        recorder.close(outcome)
    return outcome


def run_staircase(printer, sensor, plan, recorder, stop, progress=lambda *args: None):
    """Each strictly increasing same-XY block is one trial; equal/decreasing depth unloads."""
    attached = False
    old_hook, old_health = printer.event_hook, printer.health_check
    outcome = 'aborted'
    points = []
    trial_id = 0
    previous = None
    motion_started = False
    try:
        points = plan.points()
        if printer.calibration != plan.calibration:
            raise ValueError('Plan and printer calibration differ')
        if any(p.get('settle_s', plan.settle) != SETTLE_S or
               p.get('duration_s', plan.duration) != DURATION_S for p in points):
            raise ValueError('Staircase requires settle_s=3 and duration_s=6; preview the updated plan')
        recorder.save_plan(points)
        recorder.calibration = plan.calibration
        recorder.meta['firmware_info'] = printer.firmware_info
        recorder.save_meta()
        sensor.check()
        sensor.subscribe(recorder.frame)
        attached = True
        printer.event_hook = recorder.event
        def health():
            recorder.check()
            sensor.check()
        printer.health_check = health
        recorder.phase('baseline')
        wait_checked(3, sensor, recorder, stop)
        for p in points:
            health()
            if stop.is_set():
                raise Stopped()
            xy_changed = previous is None or any(p[k] != previous[k] for k in ('X', 'Y'))
            restart = xy_changed or p['depth'] <= previous['depth']
            if restart:
                trial_id += 1
                height = TRANSFER_Z if xy_changed else SAME_POINT_Z
                target = dict(printer.position, Z=height)
                recorder.phase('unloading', point=p, trial_id=trial_id, target=target)
                motion_started = True
                printer.move(Z=height)
                if stop.is_set():
                    raise Stopped()
                recorder.phase('recovery', point=p, trial_id=trial_id, target=target,
                               reported=printer.position)
                wait_checked(3, sensor, recorder, stop)
                if xy_changed:
                    target = dict(printer.position, X=p['X'], Y=p['Y'])
                    recorder.phase('positioning', point=p, trial_id=trial_id, target=target)
                    printer.move(X=p['X'], Y=p['Y'])
            if stop.is_set():
                raise Stopped()
            target = {k: p[k] for k in 'XYZ'}
            recorder.phase('loading', point=p, trial_id=trial_id, target=target)
            motion_started = True
            pos = printer.move(Z=p['Z'])
            recorder.phase('settling', point=p, trial_id=trial_id, target=target, reported=pos)
            wait_checked(SETTLE_S, sensor, recorder, stop)
            start = recorder.phase('holding', point=p, trial_id=trial_id, target=target, reported=pos, valid=True)
            status = 'valid'
            try:
                wait_checked(DURATION_S, sensor, recorder, stop)
            except Stopped:
                status = 'cancelled'
                raise
            except Exception:
                status = 'sensor_or_logging_error'
                raise
            finally:
                end = recorder.phase('transition', point=p, trial_id=trial_id, target=target, reported=pos)
                # Synchronize with any in-flight sensor callback, then use exactly the
                # frames classified as holding in raw.csv (including equal-clock ties).
                sensor.window(start, end)
                frames = recorder.take_hold(p['point_id'])
                if status == 'valid':
                    status = quality(frames, DURATION_S)
                recorder.point(p, pos, frames, status)
            if status != 'valid':
                raise RuntimeError('Hold data quality: '+status)
            progress(p['point_id'], len(points), pos)
            previous = p
        outcome = 'completed'
    except Stopped:
        outcome = 'stopped'
    except Exception as exc:
        outcome = 'error: '+str(exc)
        recorder.event('run_error', response=str(exc))
        raise
    finally:
        try:
            # Never retract on validation failure or before first movement.
            if attached and motion_started:
                if printer.valid and not printer.estop.is_set():
                    # A failed sensor prevents new presses; still allow a known-position safe retract.
                    printer.health_check = recorder.check
                    recorder.phase('unloading', target=dict(printer.position, Z=SAFE))
                    printer.move(Z=SAFE)
                    recorder.phase('recovery', target=printer.position, reported=printer.position)
                    if not sensor.error:
                        wait_checked(3, sensor, recorder, stop, allow_stop=False)
                else:
                    recorder.event('retract_skipped', response='Printer state unknown or emergency stop')
            recorder.phase('finished')
            recorder.event('session_end', response=outcome)
        except Exception as exc:
            outcome = 'cleanup_error: '+str(exc)
            raise
        finally:
            if attached:
                sensor.unsubscribe(recorder.frame)
            printer.event_hook, printer.health_check = old_hook, old_health
            recorder.meta['sensor_malformed_lines_total'] = getattr(sensor, 'malformed_lines', 0)
            recorder.close(outcome)
    return outcome
