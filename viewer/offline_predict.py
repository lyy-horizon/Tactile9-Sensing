# Functions copied verbatim from train_multitask_v02.py; no training imports.
import numpy as np
import torch
from torch import nn

def make_model():
    # 前两层共享特征；最后三个神经元分别输出标准化后的 x、y、depth。
    return nn.Sequential(nn.Linear(9, 64), nn.ReLU(),
                         nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3))

def predict_raw(saved, model, raw):
    """批量预测；弱信号行返回 NaN，mask 表示信号门槛是否通过。"""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 9 or not np.isfinite(raw).all():
        raise ValueError("输入必须是有限数值组成的 N×9 数组，顺序为 S1~S9。")
    delta = raw - np.asarray(saved["baseline"])
    mask = (delta > np.asarray(saved["signal_threshold"])).any(axis=1)
    result = np.full((len(raw), 3), np.nan)
    if mask.any():
        x = (delta[mask] - np.asarray(saved["input_mean"])) / np.asarray(saved["input_scale"])
        with torch.no_grad():
            normalized = model(torch.tensor(x, dtype=torch.float32)).numpy()
        result[mask] = normalized * np.asarray(saved["target_scale"]) + np.asarray(saved["target_mean"])
    return result, mask
