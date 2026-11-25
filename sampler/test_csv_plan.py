import csv
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from sampling_core import Calibration, Plan, Printer, Recorder, run_plan, Stopped, MAX_POINTS
from sampling_plan import DiscretePlan, SampleRow, read_csv_plan, write_csv_plan
from test_sampler import FakeSerial


class Tests(unittest.TestCase):
    def load(self, text, calibration=Calibration(), **kwargs):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.csv';p.write_text(text,encoding='utf-8-sig')
            return read_csv_plan(p,calibration,**kwargs)

    def test_relative_order_duplicates_repeats_and_defaults(self):
        p=self.load('dx_mm,dy_mm,depth_mm,repeats\n3,1,1,2\n-2,4,.5,1\n3,1,1,1\n',
                    default_settle=2,default_duration=4)
        pts=p.points()
        self.assertEqual([(x['dx'],x['dy']) for x in pts],[(3,1),(3,1),(-2,4),(3,1)])
        self.assertEqual([x['point_id'] for x in pts],[1,2,3,4])
        self.assertEqual([x['source_line'] for x in pts],[2,2,3,4])
        self.assertEqual([x['repeat_index'] for x in pts],[1,2,1,1])
        self.assertEqual(pts[0]['X'],163.9);self.assertEqual(pts[0]['Z'],17.1)
        self.assertEqual(pts[0]['settle_s'],2);self.assertEqual(pts[0]['duration_s'],4)
        self.assertEqual(len(p.source_sha256),64)

    def test_tilted_calibration_changes_target(self):
        pts=self.load('dx_mm,dy_mm,depth_mm\n3,2,1\n',Calibration(surface=18.3,slope_x=.01,slope_y=-.02)).points()
        self.assertAlmostEqual(pts[0]['Z'],17.29)

    def test_rejects_invalid_fields_without_partial_plan(self):
        for text in ('', 'dx_mm,dy_mm\n1,2\n', 'dx_mm,dy_mm,depth_mm,Z\n0,0,0,18.1\n',
                     'dx_mm,dy_mm,depth_mm,depth_mm\n0,0,0,0\n',
                     'dx_mm,dy_mm,depth_mm\n0,0\n', 'dx_mm,dy_mm,depth_mm\n0,0,0,1\n',
                     'dx_mm,dy_mm,depth_mm\n0,0,=1+2\n', 'dx_mm,dy_mm,depth_mm\n0,0,NaN\n',
                     'dx_mm,dy_mm,depth_mm\n0,0,0\n0,0,10.01\n',
                     'dx_mm,dy_mm,depth_mm\n0,18.1,1\n',
                     'dx_mm,dy_mm,depth_mm\n0,0,-.1\n',
                     'dx_mm,dy_mm,depth_mm,repeats\n0,0,0,1.5\n',
                     'dx_mm,dy_mm,depth_mm,repeats\n0,0,0,0\n',
                     'dx_mm,dy_mm,depth_mm,duration_s\n0,0,0,.5\n',
                     'dx_mm,dy_mm,depth_mm,settle_s\n0,0,0,31\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):self.load(text)

    def test_error_identifies_source_line(self):
        with self.assertRaisesRegex(ValueError,'第 3 行'):
            self.load('dx_mm,dy_mm,depth_mm\n0,0,1\n19,0,1\n')

    def test_old_export_accepted_only_with_matching_coordinates(self):
        pt=Plan(x_start=0,x_end=0,depths=(1,)).points()[0]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'old.csv'
            with path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(pt));w.writeheader();w.writerow(pt)
            p=read_csv_plan(path,Calibration());self.assertEqual(p.points()[0]['Z'],17.1)
            with self.assertRaisesRegex(ValueError,'绝对坐标与当前校准不一致'):
                read_csv_plan(path,Calibration(surface=18.2))

    def test_export_import_round_trip(self):
        for original in [Plan(),DiscretePlan((SampleRow(1,2,.5,2,4,3),SampleRow(-1,2,0)),Calibration())]:
            with tempfile.TemporaryDirectory() as d:
                path=Path(d)/'export.csv';write_csv_plan(path,original)
                restored=read_csv_plan(path,original.calibration)
                self.assertEqual([(p['X'],p['Y'],p['Z']) for p in original.points()],
                                 [(p['X'],p['Y'],p['Z']) for p in restored.points()])

    def test_size_and_expansion_limit(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'big.csv';path.write_bytes(b'0'*2_000_001)
            with self.assertRaisesRegex(ValueError,'2 MB'):read_csv_plan(path,Calibration())
        p=DiscretePlan((SampleRow(0,0,0,repeats=1000),)*10)
        self.assertEqual(len(p.points()),10000)
        with self.assertRaisesRegex(ValueError,'10000'):DiscretePlan(p.rows+(SampleRow(0,0,0),)).points()

    def test_large_fixed_plan_matches_limit_message(self):
        self.assertGreater(len(Plan(step=.1,depths=tuple(range(11))).points()),1000)
        with self.assertRaisesRegex(ValueError,str(MAX_POINTS)):
            Plan(step=.1,depths=tuple(i/10 for i in range(101))).points()

    def test_motion_timings_data_ids_and_snapshot(self):
        class Sensor:
            def check(self):pass
        frames=[(i*.02,'test',[i,i*20]+[10]*9) for i in range(50)]
        plan=self.load('dx_mm,dy_mm,depth_mm,settle_s,duration_s,repeats\n0,0,1,1,2,2\n3,2,.5,2,3,1\n')
        with tempfile.TemporaryDirectory() as d:
            s=FakeSerial();printer=Printer(s);printer.identify();rec=Recorder(d,{})
            with patch('sampling_core.capture',return_value=(frames,'valid')) as capture:
                self.assertEqual(run_plan(printer,Sensor(),plan,rec,threading.Event()),'completed')
            self.assertEqual([(c.args[2],c.args[3]) for c in capture.call_args_list],[(1,2),(1,2),(2,3)])
            self.assertEqual([c for c in s.commands if c.startswith('G1 ')],[
                'G1 Z25.000 F60','G1 X160.900 Y134.100 F600','G1 Z17.100 F60',
                'G1 Z20.000 F60','G1 Z17.100 F60','G1 Z25.000 F60',
                'G1 X163.900 Y136.100 F600','G1 Z17.600 F60','G1 Z41.000 F60'])
            def rows(name):
                with (rec.path/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
            points=rows('points.csv');raw=rows('raw.csv');snapshot=rows('resolved_plan.csv')
            self.assertEqual([p['source_line'] for p in points],['2','2','3'])
            self.assertEqual([p['repeat_index'] for p in points],['1','2','1'])
            for p,r in zip(points,snapshot):self.assertEqual(p['point_id'],r['point_id'])
            self.assertEqual(raw[-1]['reported_y_mm'],'136.1')
            self.assertEqual(len(raw),150)

    def test_bad_late_row_sends_no_motion_and_closes_files(self):
        s=FakeSerial();printer=Printer(s);printer.identify()
        with tempfile.TemporaryDirectory() as d:
            rec=Recorder(d,{})
            with self.assertRaises(ValueError):
                run_plan(printer,None,DiscretePlan((SampleRow(0,0,1),SampleRow(19,0,1))),rec,threading.Event())
            self.assertFalse(any(c.startswith('G1 ') for c in s.commands))
            self.assertTrue(rec.raw.closed)
            self.assertTrue(json.loads((rec.path/'session.json').read_text())['outcome'].startswith('validation_error'))

    def test_stop_between_repeats_never_presses_again(self):
        class Sensor:
            def check(self):pass
        stop=threading.Event();s=FakeSerial();printer=Printer(s);printer.identify()
        original=printer.move
        def move(**axes):
            pos=original(**axes)
            if axes=={'Z':20.0}:stop.set()
            return pos
        printer.move=move
        with tempfile.TemporaryDirectory() as d:
            with patch('sampling_core.capture',return_value=([],'valid')):
                result=run_plan(printer,Sensor(),DiscretePlan((SampleRow(0,0,1,repeats=3),)),Recorder(d,{}),stop)
            self.assertEqual(result,'stopped')
            self.assertEqual(s.commands.count('G1 Z17.100 F60'),1)
            self.assertEqual(printer.position['Z'],41)

if __name__=='__main__':unittest.main()
