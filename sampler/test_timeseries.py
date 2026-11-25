"""Offline acceptance tests; never import/use the real serial driver."""
import csv
import json
import queue
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from sampling_core import Printer, Sensor, Calibration
from sampling_plan import DiscretePlan, SampleRow
from timeseries import TimeSeriesRecorder, run_staircase, run_stationary, timed_plan
from check_session import audit


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


class VirtualSensor:
    def __init__(self):
        self.now = 1000.
        self.seq = 0
        self.sinks = []
        self.frames = []
        self.error = None

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    def subscribe(self, sink):
        self.sinks.append(sink)

    def unsubscribe(self, sink):
        self.sinks.remove(sink)

    def window(self, start, end):
        return [f for f in self.frames if start <= f[0] <= end]

    def advance(self, seconds):
        for _ in range(round(seconds*50)):
            self.now += .02
            self.seq += 1
            frame = (self.now, 'virtual', [self.seq, self.seq*20, *[self.seq % 100]*9])
            self.frames.append(frame)
            for sink in self.sinks:
                sink(frame)


class VirtualSerial:
    def __init__(self, sensor):
        self.sensor = sensor
        self.pos = dict(X=160.9, Y=134.1, Z=41.)
        self.pending = b''
        self.commands = []

    def write(self, data):
        cmd = data.decode().strip()
        self.commands.append(cmd)
        if cmd.startswith('G1 '):
            self.pos.update({k: float(v) for k,v in re.findall(r'([XYZ])(-?\d+\.\d+)', cmd)})
        self.pending = (('X:{X}Y:{Y}Z:{Z}\n'.format(**self.pos) if cmd == 'M114' else '')+'ok\n').encode()

    def read(self):
        # G1 is acknowledged immediately; only M400 drains virtual motion.
        if self.commands[-1] == 'M400':
            self.sensor.advance(.4)
        result, self.pending = self.pending, b''
        return result


class Tests(unittest.TestCase):
    def setUp(self):
        self.sensor = VirtualSensor()
        self.serial = VirtualSerial(self.sensor)
        self.printer = Printer(self.serial)
        self.printer.position = dict(self.serial.pos)
        self.stop = threading.Event()

    def run_virtual(self, directory, plan, progress=lambda *a: None):
        def wait(seconds, sensor, rec, stop, allow_stop=True):
            from sampling_core import Stopped
            if stop.is_set() and allow_stop:
                raise Stopped()
            sensor.advance(seconds)
            sensor.check(); rec.check()
        with patch('timeseries.time.monotonic', side_effect=lambda: self.sensor.now), \
             patch('timeseries.wait_checked', side_effect=wait):
            rec = TimeSeriesRecorder(directory, {})
            outcome = run_staircase(self.printer, self.sensor, timed_plan(plan), rec, self.stop, progress)
        return rec, outcome

    def test_full_staircase_labels_events_and_summary_correspond(self):
        plan = DiscretePlan(tuple(SampleRow(0,0,d) for d in (0,.5,1,0,.5,1)))
        with tempfile.TemporaryDirectory() as d:
            rec, outcome = self.run_virtual(d, plan)
            self.assertEqual(outcome, 'completed')
            raw = rows(rec.path/'raw.csv'); events = rows(rec.path/'motion_events.csv')
            summary = rows(rec.path/'points.csv')
            self.assertEqual(len(summary), 6)
            self.assertEqual(sum(c.startswith('G1 Z20.') for c in self.serial.commands), 1)
            self.assertEqual(sum(c.startswith('G1 X') for c in self.serial.commands), 1)
            self.assertEqual({r['trial_id'] for r in raw if r['phase']=='holding'}, {'1','2'})
            self.assertTrue(any(r['phase']=='loading' for r in raw))
            self.assertEqual(raw[0]['phase'], 'baseline')
            self.assertEqual(raw[-1]['phase'], 'recovery')
            self.assertTrue(all(r['nominal_depth_mm']=='' and r['label_valid']=='0'
                                for r in raw if r['phase']!='holding'))
            self.assertTrue(all(r['label_valid']=='1' for r in raw if r['phase']=='holding'))
            self.assertTrue(all(float(b['pc_receive_timestamp'])>float(a['pc_receive_timestamp'])
                                for a,b in zip(raw,raw[1:])))
            for s in summary:
                held = [r for r in raw if r['point_id']==s['point_id'] and r['phase']=='holding']
                self.assertEqual(int(s['frames']), len(held))
                self.assertEqual(s['first_seq'], held[0]['frame_seq'])
                self.assertAlmostEqual(float(s['s1_mean']), sum(int(r['s1']) for r in held)/len(held))
                hold_start = next(e for e in events if e['point_id']==s['point_id'] and e['event']=='phase_change' and e['phase']=='holding')
                complete = [e for e in events if e['point_id']==s['point_id'] and e['event']=='motion_complete' and e['phase']=='loading'][-1]
                self.assertGreaterEqual(float(hold_start['pc_timestamp'])-float(complete['pc_timestamp']), 2.999)
            meta = json.loads((rec.path/'session.json').read_text(encoding='utf-8'))
            self.assertTrue(meta['raw_complete'])
            self.assertEqual(meta['raw_frames_written'], len(raw))
            self.assertEqual(self.printer.event_hook, None)
            self.assertEqual(self.sensor.sinks, [])
            result=audit(rec.path,pilot=True)
            self.assertTrue(result['passed'],result)

    def test_stationary_recording_sends_no_motion_and_has_continuous_schema(self):
        self.printer.position['Z']=self.serial.pos['Z']=17.6
        def wait(seconds,*args,**kwargs):self.sensor.advance(seconds)
        with tempfile.TemporaryDirectory() as d:
            with patch('timeseries.time.monotonic',side_effect=lambda:self.sensor.now), \
                 patch('timeseries.wait_checked',side_effect=wait):
                rec=TimeSeriesRecorder(d,{})
                result=run_stationary(self.printer,self.sensor,rec,self.stop)
            self.assertEqual(result,'completed')
            self.assertEqual(self.serial.commands,['M400','M114'])
            self.assertTrue(audit(rec.path)['passed'])

    def test_queue_overflow_is_reported_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            rec=TimeSeriesRecorder(d,{})
            with patch.object(rec.q,'put_nowait',side_effect=queue.Full):
                rec.frame((time.monotonic(),'', [1,20,*[1]*9]))
            with self.assertRaisesRegex(RuntimeError,'overflow'):rec.check()
            with self.assertRaisesRegex(RuntimeError,'overflow'):rec.close('test')

    def test_failed_m400_never_gets_a_valid_depth_label(self):
        original=self.serial.read
        def failure():
            if self.serial.commands[-1]=='M400':return b'Error: halted\n'
            return original()
        self.serial.read=failure
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                self.run_virtual(d,DiscretePlan((SampleRow(0,0,.5),)))
            session=next(Path(d).glob('run_*'))
            self.assertTrue(all(r['label_valid']=='0' for r in rows(session/'raw.csv')))
            self.assertFalse(self.printer.valid)

    def test_stop_retains_unload_and_no_further_press(self):
        plan = DiscretePlan(tuple(SampleRow(0,0,d) for d in (0,.5,1)))
        with tempfile.TemporaryDirectory() as d:
            rec, outcome = self.run_virtual(d,plan,lambda *a:self.stop.set())
            self.assertEqual(outcome,'stopped')
            self.assertEqual(len(rows(rec.path/'points.csv')),1)
            self.assertEqual(self.printer.position['Z'],41)
            self.assertTrue(any(r['phase']=='unloading' for r in rows(rec.path/'raw.csv')))
            self.assertFalse(any('Z17.600' in c for c in self.serial.commands))

    def test_invalid_late_point_sends_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            rec=TimeSeriesRecorder(d,{})
            plan=DiscretePlan((SampleRow(0,0,1),SampleRow(19,0,1)))
            with self.assertRaises(ValueError):
                run_staircase(self.printer,self.sensor,plan,rec,self.stop)
            self.assertEqual(self.serial.commands,[])
            self.assertTrue(rec.closed)

    def test_device_wrap_gap_and_phase_timestamp_race(self):
        with tempfile.TemporaryDirectory() as d:
            with patch('timeseries.time.monotonic', side_effect=lambda:self.sensor.now):
                rec=TimeSeriesRecorder(d,{})
                before=self.sensor.now+.01
                self.sensor.now+=.02
                rec.phase('holding',point={'point_id':1,'depth':.5},trial_id=1,
                          target={'X':160.9,'Y':134.1,'Z':17.6},valid=True)
                rec.frame((before,'', [0xffffffff,0xfffffff0,*[1]*9]))
                rec.frame((self.sensor.now+.01,'',[0,4,*[2]*9]))
                rec.frame((self.sensor.now+.03,'',[2,44,*[3]*9]))
                rec.close('test')
            raw=rows(rec.path/'raw.csv')
            self.assertEqual(raw[0]['phase'],'baseline')
            self.assertEqual(raw[1]['seq_delta'],'1')
            self.assertEqual(raw[1]['device_dt_ms'],'20')
            self.assertEqual(raw[2]['label_valid'],'0')
            self.assertEqual(raw[2]['frame_quality'],'sequence_gap_or_reset')

    def test_disk_error_prevents_movement_and_closes(self):
        with tempfile.TemporaryDirectory() as d:
            rec=TimeSeriesRecorder(d,{})
            rec.error='simulated disk full'
            with self.assertRaisesRegex(RuntimeError,'disk full'):
                run_staircase(self.printer,self.sensor,timed_plan(DiscretePlan((SampleRow(0,0,.5),))),rec,self.stop)
            self.assertEqual(self.serial.commands,[])
            self.assertFalse(rec.writer.is_alive())

    def test_receiving_continues_while_printer_waits_for_m400(self):
        class Stream:
            def __init__(self):self.seq=0
            def read(self):
                time.sleep(.01);self.seq+=1
                return (','.join(map(str,[self.seq,self.seq*20,*[100]*9]))+'\n').encode()
            def close(self):pass
        class SlowPrinter:
            def write(self,data):self.cmd=data
            def read(self):time.sleep(.35);return b'ok\n'
        sensor=Sensor(Stream())
        with tempfile.TemporaryDirectory() as d:
            rec=TimeSeriesRecorder(d,{})
            try:
                sensor.subscribe(rec.frame)
                p=Printer(SlowPrinter());p.event_hook=rec.event
                p.command('M400')
            finally:
                sensor.unsubscribe(rec.frame);sensor.close();rec.close('test')
            self.assertGreater(len(rows(rec.path/'raw.csv')),15)
            events=rows(rec.path/'motion_events.csv')
            self.assertEqual(events[-1]['event'],'planner_drained')
            self.assertGreater(float(events[-1]['pc_timestamp'])-float(events[0]['pc_timestamp']),.3)


if __name__=='__main__':
    unittest.main()
