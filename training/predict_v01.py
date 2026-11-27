from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

project_dir = Path(__file__).resolve().parent

# 1. 读取保存的模型文件
model_path = project_dir / "outputs" / "tactile_mlp_v01.pt"

checkpoint = torch.load(
    model_path,
    map_location="cpu",
    weights_only=True
)

# 2. 创建相同结构，再加载已经学好的参数
model = nn.Sequential(
    nn.Linear(9, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 2)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("模型加载成功，没有执行训练。")

# 3. 读取保存的预处理参数
feature_cols = checkpoint["feature_cols"]
target_cols = checkpoint["target_cols"]

baseline = np.array(checkpoint["baseline"], dtype=np.float64)
threshold = np.array(checkpoint["signal_threshold"], dtype=np.float64)

scaler_mean = np.array(checkpoint["scaler_mean"], dtype=np.float64)
scaler_scale = np.array(checkpoint["scaler_scale"], dtype=np.float64)

# 4. 按保存的位置名单，取回原测试集
random_data = pd.read_csv(project_dir / "data" / "points6.csv")

test_positions = pd.DataFrame(
    checkpoint["split_positions"]["test"],
    columns=target_cols
)

test_data = random_data.merge(
    test_positions,
    on=target_cols,
    how="inner",
    validate="many_to_one"
)

# 5. 应用原来的信号筛选规则
raw = test_data[feature_cols].to_numpy(dtype=np.float64)
delta = raw - baseline

keep = (
    (delta > threshold).any(axis=1)
    & (test_data["depth_mm"].to_numpy() > 0)
)

selected = test_data.loc[keep].copy()

if selected.empty:
    raise ValueError("没有通过信号筛选的记录")

# 使用保存的均值和标准差，不重新计算
X = ((delta[keep] - scaler_mean) / scaler_scale).astype(np.float32)

# 6. 直接预测，没有损失反传或参数更新
with torch.no_grad():
    predictions = model(torch.from_numpy(X)).numpy()

# 7. 与之前的测试结果核对
true_xy = selected[target_cols].to_numpy(dtype=np.float32)
errors = np.linalg.norm(predictions - true_xy, axis=1)

print(f"参与预测的记录数：{len(selected)}")
print(f"加载后平均定位误差：{errors.mean():.3f} mm")
print(
    "保存时平均定位误差："
    f"{checkpoint['test_metrics']['mean_error_mm']:.3f} mm"
)

selected["pred_x_mm"] = predictions[:, 0]
selected["pred_y_mm"] = predictions[:, 1]
selected["error_mm"] = errors

print("\n前 5 条预测：")
print(
    selected[
        target_cols + ["pred_x_mm", "pred_y_mm", "error_mm"]
    ].head().round(3).to_string(index=False)
)