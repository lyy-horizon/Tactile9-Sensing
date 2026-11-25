import hashlib
from pathlib import Path
import numpy as np
import torch
from offline_predict import make_model, predict_raw

class Predictor:
    def __init__(self,path):
        self.path=Path(path)
        self.saved=torch.load(path,map_location='cpu',weights_only=True)
        s=self.saved
        if s.get('version')!='multitask_v02':raise ValueError('仅支持已核实的 multitask_v02/v03 三输出 checkpoint；拒绝旧 XY 或 TCN 折内模型')
        if s.get('feature_cols')!=[f's{i}_mean' for i in range(1,10)] or s.get('target_cols')!=['dx_mm','dy_mm','depth_mm']:raise ValueError('模型特征/目标顺序不符')
        if s.get('activation','ReLU')!='ReLU' or s.get('architecture',[9,64,32,3])!=[9,64,32,3]:raise ValueError('网络结构不兼容')
        for key,n in [('baseline',9),('signal_threshold',9),('input_mean',9),('input_scale',9),('target_mean',3),('target_scale',3)]:
            a=np.asarray(s[key],dtype=float)
            if a.shape!=(n,) or not np.isfinite(a).all():raise ValueError('无效参数 '+key)
            if ('scale' in key or key=='signal_threshold') and (a<=0).any():raise ValueError('参数必须大于零 '+key)
        torch.set_num_threads(1)
        self.model=make_model();self.model.load_state_dict(s['model_state_dict'],strict=True);self.model.eval()
        self.sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
    def strength(self,values):
        return float(np.max((np.asarray(values)-self.saved['baseline'])/self.saved['signal_threshold']))
    def predict(self,values):
        result,mask=predict_raw(self.saved,self.model,[values])
        if not mask[0]:return None
        if not np.isfinite(result).all():raise ValueError('模型返回非有限坐标')
        return result[0].tolist()
