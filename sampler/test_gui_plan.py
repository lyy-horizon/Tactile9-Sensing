"""Headless tests of GUI plan state. No Tk windows and no serial connection."""
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from sampling_core import Calibration
from sampling_plan import DiscretePlan, SampleRow


class Var:
    def __init__(self,value):self.value=value
    def get(self):return self.value
    def set(self,value):self.value=value


class Tests(unittest.TestCase):
    def setUp(self):
        serial=types.ModuleType('win_serial');serial.ports=lambda:[]
        def forbidden(*args,**kwargs):raise AssertionError('No serial access in UI plan tests')
        serial.Serial=forbidden
        with patch.dict(sys.modules,{'win_serial':serial}):
            module=runpy.run_path(str(Path(__file__).with_name('sampler.pyw')),run_name='test_gui')
        self.app=module['App'].__new__(module['App'])
        a=self.app;a.busy=False;a.calibration=Calibration();a.imported_plan=None;a.reviewed_plan=None
        a.plan_mode=Var('fixed_y');a.active_mode='fixed_y';a.source_text=Var('');a.field_entries=[]
        a.fields={k:Var(v) for k,v in dict(x_start='-15',x_end='15',step='3',y_offset='0',depths='0,.5',settle='1',duration='3').items()}
        self.globals=module['App'].import_plan.__globals__

    def test_import_no_motion_and_preview_then_edit_reimport(self):
        a=self.app
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'a.csv';path.write_text('dx_mm,dy_mm,depth_mm\n0,0,.5\n')
            with patch.object(self.globals['filedialog'],'askopenfilename',return_value=str(path)),patch.object(a,'preview') as preview:
                a.import_plan();preview.assert_called_once()
                self.assertEqual(a.get_plan().points()[0]['Z'],17.6)
                path.write_text('dx_mm,dy_mm,depth_mm\n0,0,1\n')
                self.assertEqual(a.get_plan().points()[0]['Z'],17.6)  # Snapshot, not a live file.
                a.import_plan();self.assertEqual(a.get_plan().points()[0]['Z'],17.1)

    def test_failed_import_clears_old_csv_never_falls_back(self):
        a=self.app;a.imported_plan=DiscretePlan((SampleRow(0,0,1),))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'bad.csv';path.write_text('dx_mm,dy_mm,depth_mm\n19,0,1\n')
            with patch.object(self.globals['filedialog'],'askopenfilename',return_value=str(path)),patch.object(self.globals['messagebox'],'showerror') as error:
                a.import_plan();error.assert_called_once()
                self.assertIsNone(a.imported_plan);self.assertEqual(a.plan_mode.get(),'csv')
                with self.assertRaises(ValueError):a.get_plan()

    def test_calibration_change_rejects_old_import(self):
        a=self.app;a.plan_mode.set('csv');a.imported_plan=DiscretePlan((SampleRow(0,0,1),))
        a.calibration=Calibration(surface=18.3)
        with self.assertRaisesRegex(ValueError,'重新导入'):a.get_plan()

    def test_start_requires_preview_and_busy_mode_cannot_change(self):
        a=self.app;a.require=lambda **kwargs:None
        with patch.object(self.globals['messagebox'],'showerror') as error,patch.object(self.globals['messagebox'],'askokcancel') as confirm:
            a.start();error.assert_called_once();confirm.assert_not_called()
        a.busy=True;a.active_mode='fixed_y';a.plan_mode.set('csv');a.mode_changed()
        self.assertEqual(a.plan_mode.get(),'fixed_y')

if __name__=='__main__':unittest.main()
