"""Offline safety/recording checks; fake serial only. Does not open COM ports."""
import csv
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from sampling_core import *


class FakeSerial:
    def __init__(self):
        self.commands=[];self.reply=b'';self.pos={'X':CX,'Y':CY,'Z':SURFACE}
        self.error_for=None
    def write(self,data):
        cmd=data.decode().strip();self.commands.append(cmd)
        if self.error_for==cmd:
            self.reply=b'Error:forced fault\n';return
        if cmd.startswith(('G1 ','G92 ')):
            for k,v in re.findall(r'([XYZ])(-?[\d.]+)',cmd):self.pos[k]=float(v)
        if cmd=='M114':
            self.reply=(' '.join(f'{k}:{v}' for k,v in self.pos.items())+' E:0 Count X:1 Y:2 Z:3\nok\n').encode()
        elif cmd=='M115':self.reply=b'FIRMWARE_NAME:Marlin 1.0.0\nok\n'
        else:self.reply=b'ok\n'
    def read(self):
        b,self.reply=self.reply[:7],self.reply[7:];return b
    def close(self):pass


class Tests(unittest.TestCase):
    def test_restore_known_position_no_motion(self):
        s=FakeSerial();s.pos=dict(X=0,Y=0,Z=0);p=Printer(s);p.identify()
        target=dict(X=CX,Y=CY,Z=18.7)
        self.assertEqual(p.restore_known_position(target,operator_confirmed=True),target)
        self.assertIn('G92 X160.900 Y134.100 Z18.700',s.commands)
        self.assertFalse(any(c.startswith(('G1 ','G0 ','G28')) for c in s.commands))
        self.assertFalse(p.reference['physical_homing_performed'])

    def test_restore_rejects_without_confirmation_or_invalid_coordinates(self):
        s=FakeSerial();p=Printer(s)
        for coords,confirm in [(dict(X=CX,Y=CY,Z=18.7),False),
                               (dict(X=CX,Y=CY),True),(dict(X=0,Y=0,Z=0),True),
                               (dict(X=CX,Y=CY,Z=float('nan')),True)]:
            with self.assertRaises(ValueError):p.restore_known_position(coords,operator_confirmed=confirm)
        self.assertEqual(s.commands,[])

    def test_restore_mismatch_locks_controller(self):
        s=FakeSerial();p=Printer(s);original=s.write
        def ignore_g92(data):
            if data.startswith(b'G92 '):s.commands.append(data.decode().strip());s.reply=b'ok\n'
            else:original(data)
        s.write=ignore_g92
        with self.assertRaises(RuntimeError):p.restore_known_position(dict(X=CX,Y=CY,Z=18.7),operator_confirmed=True)
        self.assertFalse(p.valid)

    def test_actual_rainbow_i3_compact_reply(self):
        actual='X:0.00Y:0.00Z:0.00E:0.00 Count X: 0.00Y:0.00Z:0.00'
        self.assertEqual(parse_position(actual),dict(X=0.0,Y=0.0,Z=0.0))
        self.assertEqual(parse_position('X:160.90Y:134.10Z:18.70E:0.00 Count X:999Y:888Z:777'),
                         dict(X=160.9,Y=134.1,Z=18.7))
        self.assertEqual(parse_position('X:-.5 Y:+1.25 Z:18.100 E:0'),dict(X=-.5,Y=1.25,Z=18.1))

    def test_reject_incomplete_or_malformed_position(self):
        for line in ['Count X:1 Y:2 Z:3','X:1 Y:2','X:1 Y:2 Z:3 X:4',
                     'X:1e3Y:2Z:3','X:NaNY:2Z:3','X:1.2.3Y:2Z:3','prefixX:1Y:2Z:3']:
            self.assertIsNone(parse_position(line),line)

    def test_compact_reply_through_serial_fragmentation(self):
        s=FakeSerial()
        original=s.write
        def compact(data):
            original(data)
            if data==b'M114\n':
                s.reply=b'X:160.90Y:134.10Z:18.70E:0.00 Count X:999Y:888Z:777\nok\n'
        s.write=compact
        p=Printer(s)
        self.assertEqual(p.identify(),dict(X=160.9,Y=134.1,Z=18.7))
        self.assertFalse(any(x.startswith(('G','M112')) for x in s.commands))

    def test_plan_bounds(self):
        pts=Plan().points();self.assertEqual(len(pts),33)
        self.assertEqual({p['Y'] for p in pts},{CY})
        self.assertEqual(pts[0]['X'],145.9);self.assertEqual(pts[-1]['X'],175.9)
        self.assertEqual(pts[-1]['Z'],17.6)
        for args in ({'x_start':-18.1},{'y_offset':18.1},{'depths':(10.01,)},{'depths':(-.01,)},{'step':0},{'depths':(float('nan'),)},{'step':float('inf')},{'depths':(.5,.25)}):
            with self.assertRaises(ValueError):Plan(**args).points()

    def test_no_diagonal_or_low_xy(self):
        s=FakeSerial();p=Printer(s);p.identify();count=len(s.commands)
        with self.assertRaises(ValueError):p.move(X=CX+1)
        with self.assertRaises(ValueError):p.move(Z=SAFE,X=CX+1)
        with self.assertRaises(ValueError):p.move(Z=8.09)
        self.assertEqual(len(s.commands),count)
        p.move(Z=SAFE);p.move(X=CX+1)
        self.assertEqual(p.position['X'],CX+1)
        self.assertEqual(s.commands[-2:],['M400','M114'])

    def test_serial_failure_blocks_followup(self):
        s=FakeSerial();p=Printer(s);p.identify();s.error_for='G90'
        with self.assertRaises(RuntimeError):p.move(Z=SAFE)
        n=len(s.commands)
        with self.assertRaises(RuntimeError):p.move(Z=SAFE)
        self.assertEqual(len(s.commands),n);self.assertFalse(p.valid)

    def test_write_failure_faults(self):
        s=FakeSerial();p=Printer(s);p.identify()
        with patch.object(s,'write',side_effect=OSError('unplugged')):
            with self.assertRaises(OSError):p.command('M114')
        self.assertFalse(p.valid)

    def test_timeout_and_emergency(self):
        s=FakeSerial();p=Printer(s)
        with patch.object(s,'read',return_value=b''):
            with self.assertRaises(TimeoutError):p.command('M114',timeout=.001)
        p=Printer(s);p.emergency();n=len(s.commands)
        with self.assertRaises(RuntimeError):p.command('G90')
        self.assertEqual(len(s.commands),n)

    def frames(self):
        return [(i*.02,'test', [100+i,i*20]+list(range(9))) for i in range(50)]

    def test_quality(self):
        f=self.frames();self.assertEqual(quality(f,1),'valid')
        self.assertEqual(quality([],1),'insufficient_frames')
        f[20][2][0]+=2;self.assertEqual(quality(f,1),'sequence_gap_or_reset')
        self.assertIsNone(parse_frame(b'0,1,5000,1,1,1,1,1,1,1,1'))

    def test_coordinates_match_raw_and_summary(self):
        with tempfile.TemporaryDirectory() as d:
            r=Recorder(d,{'test':True});pt=Plan().points()[1]
            r.point(pt,{k:pt[k] for k in 'XYZ'},self.frames(),'valid');r.close('completed')
            with (r.path/'raw.csv').open(encoding='utf-8-sig') as f:raw=list(csv.DictReader(f))
            with (r.path/'points.csv').open(encoding='utf-8-sig') as f:summary=list(csv.DictReader(f))
            self.assertEqual(len(raw),50);self.assertEqual(len(summary),1)
            self.assertEqual(float(raw[0]['depth_mm']),.25)
            self.assertEqual(float(raw[0]['reported_z_mm']),17.85)
            self.assertEqual(raw[0]['point_id'],summary[0]['point_id'])
            self.assertEqual(summary[0]['s9_mean'],'8')
            self.assertEqual(json.loads((r.path/'session.json').read_text(encoding='utf-8'))['outcome'],'completed')

    def test_path_and_stop(self):
        class S:
            def check(self):pass
        with tempfile.TemporaryDirectory() as d:
            ser=FakeSerial();p=Printer(ser);p.identify();stop=threading.Event()
            rec=Recorder(d,{})
            with patch('sampling_core.capture',return_value=(self.frames(),'valid')):
                result=run_plan(p,S(),Plan(x_start=0,x_end=0,depths=(.25,)),rec,stop)
            self.assertEqual(result,'completed')
            moves=[x for x in ser.commands if x.startswith('G1 ')]
            self.assertEqual(moves,['G1 Z25.000 F60','G1 X160.900 Y134.100 F600','G1 Z17.850 F60','G1 Z41.000 F60'])
            stop.set();rec=Recorder(d,{})
            self.assertEqual(run_plan(p,S(),Plan(),rec,stop),'stopped')
            self.assertEqual(p.position['Z'],SAFE)

    def test_sensor_error_retracts_and_marks_incomplete(self):
        class S:
            def check(self):raise RuntimeError('sensor stale')
        with tempfile.TemporaryDirectory() as d:
            p=Printer(FakeSerial());p.identify();rec=Recorder(d,{})
            with self.assertRaises(RuntimeError):run_plan(p,S(),Plan(),rec,threading.Event())
            self.assertEqual(p.position['Z'],SAFE)
            meta=json.loads((rec.path/'session.json').read_text(encoding='utf-8'))
            self.assertTrue(meta['outcome'].startswith('error:'))

    def test_depth_ten_and_gui_validation(self):
        import runpy, sys, types
        # GUI logic is testable on Linux without loading the Windows serial transport.
        transport=types.ModuleType('win_serial');transport.Serial=lambda *a,**k:None;transport.ports=lambda:[]
        with patch.dict(sys.modules,{'win_serial':transport}):
            module=runpy.run_path(str(Path(__file__).with_name('sampler.pyw')),run_name='validation_test')
        pts=Plan(x_start=0,x_end=0,depths=(0,1,2,3,5,10)).points()
        self.assertEqual([p['Z'] for p in pts],[18.1,17.1,16.1,15.1,13.1,8.1])
        p=Printer(FakeSerial());p.identify();p.move(Z=8.1)
        self.assertEqual(p.position['Z'],8.1)
        app=module['App'].__new__(module['App']);app.calibration=Calibration()
        app.validate_position(p.position)
        with self.assertRaises(RuntimeError):app.validate_position(dict(X=CX,Y=CY,Z=8.0))

    def test_same_xy_lifts_twenty_and_new_xy_lifts_twenty_five(self):
        class S:
            def check(self):pass
        with tempfile.TemporaryDirectory() as d:
            s=FakeSerial();p=Printer(s);p.identify();rec=Recorder(d,{})
            plan=Plan(x_start=0,x_end=3,step=3,depths=(0,1,5))
            with patch('sampling_core.capture',return_value=(self.frames(),'valid')):
                self.assertEqual(run_plan(p,S(),plan,rec,threading.Event()),'completed')
            moves=[c for c in s.commands if c.startswith('G1 ')]
            self.assertEqual(moves,[
                'G1 Z25.000 F60','G1 X160.900 Y134.100 F600','G1 Z18.100 F60',
                'G1 Z20.000 F60','G1 Z17.100 F60','G1 Z20.000 F60','G1 Z13.100 F60',
                'G1 Z25.000 F60','G1 X163.900 Y134.100 F600','G1 Z18.100 F60',
                'G1 Z20.000 F60','G1 Z17.100 F60','G1 Z20.000 F60','G1 Z13.100 F60',
                'G1 Z41.000 F60'])

    def test_stop_after_twenty_does_not_press_again(self):
        class S:
            def check(self):pass
        with tempfile.TemporaryDirectory() as d:
            s=FakeSerial();p=Printer(s);p.identify();stop=threading.Event();original=p.move
            def move(**axes):
                result=original(**axes)
                if axes=={'Z':20.0}:stop.set()
                return result
            p.move=move
            with patch('sampling_core.capture',return_value=(self.frames(),'valid')):
                result=run_plan(p,S(),Plan(x_start=0,x_end=0,depths=(0,5)),Recorder(d,{}),stop)
            self.assertEqual(result,'stopped')
            self.assertNotIn('G1 Z13.100 F60',s.commands)
            self.assertEqual(p.position['Z'],SAFE)


    def test_transfer_threshold(self):
        s=FakeSerial();p=Printer(s);p.identify()
        for z in (20,24.9):
            p.move(Z=z)
            with self.assertRaises(ValueError):p.move(X=CX+1)
        p.move(Z=TRANSFER_Z);p.move(X=CX+1)
        self.assertEqual(p.position['Z'],25)

    def test_calibrated_plane_coordinates_and_limits(self):
        c=Calibration(cx=161.4,cy=134.6,surface=18.4,slope_x=.01,slope_y=-.02).validate()
        points=Plan(x_start=-3,x_end=3,step=3,y_offset=1,depths=(0,6,10),calibration=c).points()
        self.assertEqual(points[0]['X'],158.4)
        self.assertEqual(points[0]['Y'],135.6)
        self.assertAlmostEqual(points[0]['surface_z'],18.35)
        self.assertAlmostEqual(points[2]['Z'],8.35)
        s=FakeSerial();p=Printer(s,calibration=c);p.identify()
        p.move(Z=25);p.move(X=158.4,Y=135.6);p.move(Z=8.35)
        with self.assertRaises(ValueError):p.move(Z=8.34)
        # New center must not extend the previously confirmed physical area.
        with self.assertRaises(ValueError):Plan(x_start=18,x_end=18,calibration=c).points()
        with self.assertRaises(ValueError):Calibration(surface=20).validate()
        with self.assertRaises(ValueError):Calibration(slope_x=float('nan')).validate()
        with self.assertRaises(ValueError):Calibration(slope_x=.2).validate()

    def test_calibration_mismatch_does_not_press(self):
        class S:
            def check(self):pass
        with tempfile.TemporaryDirectory() as d:
            s=FakeSerial();p=Printer(s);p.identify();rec=Recorder(d,{})
            with self.assertRaises(ValueError):
                run_plan(p,S(),Plan(calibration=Calibration(surface=18.2)),rec,threading.Event())
            self.assertEqual([c for c in s.commands if c.startswith('G1 ')],[])

    def test_zero_signal_is_kept_as_valid_measurement(self):
        frames=[(i*.02,'test',[i,i*20]+[0]*9) for i in range(50)]
        self.assertEqual(quality(frames,1),'valid')
        c=Calibration(surface=18.3,slope_x=.01)
        pt=Plan(x_start=3,x_end=3,depths=(.1,),calibration=c).points()[0]
        with tempfile.TemporaryDirectory() as d:
            rec=Recorder(d,{'calibration':asdict(c)})
            rec.point(pt,{k:pt[k] for k in 'XYZ'},frames,'valid');rec.close('completed')
            with (rec.path/'points.csv').open(encoding='utf-8-sig') as f:row=next(csv.DictReader(f))
            self.assertEqual(row['quality'],'valid')
            self.assertEqual(float(row['s1_mean']),0)
            self.assertAlmostEqual(float(row['surface_z_mm']),18.33)
            meta=json.loads((rec.path/'session.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['calibration'],asdict(c))

    def test_depth_dense_transition_sweep(self):
        pts=Plan(x_start=0,x_end=0,depths=tuple(i/10 for i in range(61))).points()
        self.assertEqual(len(pts),61)
        self.assertAlmostEqual(pts[-1]['Z'],12.1)

if __name__=='__main__':unittest.main(verbosity=2)
