import unittest,tempfile,time,torch,numpy as np,ast
from pathlib import Path
from inference import Predictor
from offline_predict import predict_raw
from pipeline import Average,Contact,Engine,Recorder
from viewer import Trajectory,screen
ROOT=Path(__file__).resolve().parent
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.p=Predictor(ROOT/'augmented_seed44.pt')
    def test_average_channels_and_warmup(self):
        for n in (3,5,10):
            a=Average(n)
            for j in range(n-1):self.assertIsNone(a.push(np.arange(9)+j))
            np.testing.assert_allclose(a.push(np.arange(9)+n-1),np.arange(9)+(n-1)/2)
            np.testing.assert_allclose(a.push(np.arange(9)+n),np.arange(9)+(n+1)/2)
            a.reset(3);self.assertIsNone(a.push(np.ones(9)))
    def test_offline_prediction_parity(self):
        s=self.p.saved;rng=np.random.default_rng(12)
        for _ in range(50):
            raw=np.array(s['baseline'])+rng.uniform(2,5,9)*s['signal_threshold']
            ref,mask=predict_raw(s,self.p.model,[raw]);self.assertTrue(mask[0]);np.testing.assert_allclose(self.p.predict(raw),ref[0],atol=1e-6)
        self.assertIsNone(self.p.predict(s['baseline']))
    def test_reject_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'bad.pt';torch.save({'version':'v01'},f)
            with self.assertRaises(ValueError):Predictor(f)
            s=dict(self.p.saved);s['feature_cols']=s['feature_cols'][::-1];torch.save(s,f)
            with self.assertRaises(ValueError):Predictor(f)
    def test_hysteresis_release_segments(self):
        c=Contact()
        self.assertFalse(c.update(1.2)[1]);self.assertFalse(c.update(1.2)[1]);self.assertTrue(c.update(1.2)[1]);first=c.segment
        self.assertEqual(c.update(.9),('释放中',False))
        for _ in range(3):c.update(.6)
        self.assertEqual(c.state,'未接触')
        for _ in range(3):c.update(1.2)
        self.assertGreater(c.segment,first)
    def test_trajectory_and_equal_axes(self):
        t=Trajectory()
        for key,x in [('1',0),('1',1),('',2),('2',3)]:t.add(dict(segment_id=key,contact_state='接触中' if key else '释放中',pred_x_mm=x,pred_y_mm=x))
        self.assertEqual([len(p) for k,p in t.segments()],[2,1])
        a,b,s=screen(0,0,800,400);x,y,_=screen(1,1,800,400);self.assertAlmostEqual(x-a,b-y)
        t.clear();self.assertEqual(t.rows,[])
    def test_serial_failure_disconnect(self):
        class Broken:
            def __init__(self,p):pass
            def read(self):raise OSError('USB removed')
            def close(self):pass
        e=Engine(self.p,Broken);e.start('fake')
        e.reader.join(2);e.processor.join(2)
        self.assertFalse(e.alive());self.assertIn('USB removed',e.error)
    def test_stale_stream(self):
        class Silent:
            def __init__(self,p):pass
            def read(self):time.sleep(.02);return b''
            def close(self):pass
        e=Engine(self.p,Silent);e.start('fake');e.reader.join(2);e.processor.join(2)
        self.assertFalse(e.alive());self.assertIn('停更',e.error)
    def test_pipeline_recording_and_no_duplicate_prediction(self):
        import csv
        class Stream:
            def __init__(self,p):self.n=0
            def read(self):
                time.sleep(.01);self.n+=1
                seq=self.n if self.n!=20 else 19
                values=[1000]*9 if self.n<30 or self.n>45 else [0]*9
                return (','.join(map(str,[seq,self.n*20]+values))+'\n').encode()
            def close(self):pass
        with tempfile.TemporaryDirectory() as d:
            e=Engine(self.p,Stream);e.commands.put(('record',d));e.start('fake')
            time.sleep(.7);e.disconnect();e.reader.join(2);e.processor.join(2)
            self.assertFalse(e.alive());self.assertIsNone(e.error)
            folder=next(Path(d).iterdir())
            with (folder/'predictions.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
            with (folder/'raw.csv').open(encoding='utf-8') as f:raw=list(csv.DictReader(f))
            self.assertEqual(len(raw),len(rows));self.assertGreater(len(rows),40)
            predictions=[r for r in rows if r['segment_id']]
            keys=[r['seq'] for r in predictions];self.assertEqual(len(keys),len(set(keys)))
            self.assertGreaterEqual(len({r['segment_id'] for r in predictions}),2)

    def test_original_functions_verbatim(self):
        original=ROOT.parent/'training'/'train_multitask_v02.py'
        if not original.exists():self.skipTest('原训练源码未在此电脑安装')
        def funcs(s):return {n.name:ast.dump(n) for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name in ('predict_raw','make_model')}
        self.assertEqual(funcs(original.read_text(encoding='utf-8')),funcs((ROOT/'offline_predict.py').read_text(encoding='utf-8')))
if __name__=='__main__':unittest.main()
