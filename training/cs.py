from pathlib import Path
import pandas as pd

# 找到当前 Python 文件所在的文件夹
project_dir = Path(__file__).resolve().parent

# data 文件夹与当前 Python 文件放在一起
data_dir = project_dir / "data"

print("程序所在位置：", project_dir)
print("数据所在位置：", data_dir)

# 逐个读取六份文件
tables = []

for i in range(1, 7):
    file_path = data_dir / f"points{i}.csv"

    if not file_path.is_file():
        raise FileNotFoundError(f"请检查文件是否放在这里：{file_path}")

    df = pd.read_csv(file_path)
    df["source_file"] = file_path.name
    tables.append(df)

    # 同一个位置的不同深度，只计为一个 XY 位置
    position_count = len(
        df[["dx_mm", "dy_mm"]].drop_duplicates()
    )

    print(
        f"{file_path.name}："
        f"{len(df)} 组数据，{position_count} 个 XY 位置"
    )

# 前五份合并为规则点数据，第六份为随机点数据
regular = pd.concat(tables[:5], ignore_index=True)
random_data = tables[5]

# 后面训练时使用的列
feature_cols = [f"s{i}_mean" for i in range(1, 10)]
target_cols = ["dx_mm", "dy_mm"]

print("\n规则点合计：", len(regular))
print("随机点合计：", len(random_data))

print("\n前五组数据的九路输入和位置标签：")
print(regular[feature_cols + target_cols].head())

import numpy as np
import matplotlib.pyplot as plt

# 1. 检查训练数据中后续会用到的列
check_cols = feature_cols + target_cols + ["depth_mm"]

print("\n各列缺失值数量：")
print(regular[check_cols].isna().sum())

print("\n九路输入中的无穷值数量：")
print(np.isinf(regular[feature_cols].to_numpy(dtype=float)).sum())

print("\n规则数据的下压深度范围：")
print(regular["depth_mm"].min(), "至",
      regular["depth_mm"].max(), "mm")

# 2. 取出中心位置（x=0、y=0）的所有深度
# isclose 用于判断浮点数是否接近指定值
center_mask = (
    np.isclose(regular["dx_mm"], 0.0)
    & np.isclose(regular["dy_mm"], 0.0)
)

center = regular.loc[center_mask].copy()

# 按下压深度由小到大排列，确保画线顺序正确
center = center.sort_values("depth_mm")

print("\n中心位置的数据组数：", len(center))

if center.empty:
    raise ValueError("没有找到中心位置，请检查 dx_mm、dy_mm。")

# 3. 创建 3×3 个小图，每个图显示一路传感器
fig, axes = plt.subplots(
    3, 3,
    figsize=(12, 8),
    sharex=True
)

for i, ax in enumerate(axes.flat):
    column = feature_cols[i]

    ax.plot(
        center["depth_mm"],
        center[column],
        marker=".",
        markersize=4,
        linewidth=1
    )

    ax.set_title(f"Sensor {i + 1}")
    ax.set_xlabel("Depth (mm)")
    ax.set_ylabel("Sensor reading")
    ax.grid(True, alpha=0.3)

fig.suptitle("Nine sensor responses at x=0, y=0")
fig.tight_layout(rect=[0, 0, 1, 0.95])

# 4. 将图片保存到脚本旁边的 outputs 文件夹
from datetime import datetime
output_dir = project_dir / "outputs" / "baseline_v01" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
output_dir.mkdir(parents=True, exist_ok=False)

figure_path = output_dir / "center_response_v01.png"
fig.savefig(figure_path, dpi=150)
print("\n图片已保存到：", figure_path)

plt.show()

# 比较中心、偏移位置、对角偏移位置
positions = [
    (0.0, 0.0),
    (4.8, 0.0),
    (4.8, 4.8),
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 4.5),
    sharex=True,
    sharey=True
)

for ax, (x, y) in zip(axes, positions):
    # 筛选指定位置的数据
    mask = (
        np.isclose(regular["dx_mm"], x)
        & np.isclose(regular["dy_mm"], y)
    )
    point_data = regular.loc[mask].sort_values("depth_mm")

    if point_data.empty:
        raise ValueError(f"没有找到位置：({x}, {y})")

    # 在同一张图中画出九路读数
    for i, column in enumerate(feature_cols):
        ax.plot(
            point_data["depth_mm"],
            point_data[column],
            label=f"S{i + 1}",
            linewidth=1.5
        )

    ax.set_title(f"x={x}, y={y} mm")
    ax.set_xlabel("Depth (mm)")
    ax.grid(True, alpha=0.3)

    # 打印深度最大那一行，便于比较九路读数
    deepest = point_data.iloc[-1]
    print(f"\n位置 ({x}, {y})，深度 {deepest['depth_mm']} mm：")
    print(deepest[feature_cols].round(1).to_string())

axes[0].set_ylabel("Sensor reading")
axes[-1].legend(loc="best", fontsize=8)

fig.tight_layout()

figure_path = output_dir / "position_comparison_v01.png"
fig.savefig(figure_path, dpi=150)
print("\n对比图已保存到：", figure_path)

plt.show()

# ===== 第 2 步：按 XY 位置划分数据集 =====

# 1. 全部规则位置作为训练数据
train_data = regular.copy()

# 2. 获取随机数据中不重复的 XY 位置
random_positions = (
    random_data[target_cols]
    .drop_duplicates()
    .reset_index(drop=True)
)

assert len(random_positions) == 200, "随机位置数量不是预期的 200"

# 3. 打乱的是“位置表”，不是 2000 行采样记录
shuffled_positions = random_positions.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# 前 50 个位置用于验证，其余位置用于测试
val_positions = shuffled_positions.iloc[:50]
test_positions = shuffled_positions.iloc[50:]

# 4. 根据坐标取回每个位置对应的全部深度记录
val_data = random_data.merge(
    val_positions,
    on=target_cols,
    how="inner",
    validate="many_to_one"
)

test_data = random_data.merge(
    test_positions,
    on=target_cols,
    how="inner",
    validate="many_to_one"
)

# 5. 检查三组数据的位置是否重叠
def get_position_set(df):
    return set(
        df[target_cols].itertuples(index=False, name=None)
    )

train_xy = get_position_set(train_data)
val_xy = get_position_set(val_data)
test_xy = get_position_set(test_data)

assert train_xy.isdisjoint(val_xy), "训练与验证位置重叠"
assert train_xy.isdisjoint(test_xy), "训练与测试位置重叠"
assert val_xy.isdisjoint(test_xy), "验证与测试位置重叠"

assert len(val_data) + len(test_data) == len(random_data)

print("\n划分结果（尚未筛选有效接触）：")
for name, df in [
    ("训练集", train_data),
    ("验证集", val_data),
    ("测试集", test_data)
]:
    print(
        f"{name}：{len(df)} 行，"
        f"{len(get_position_set(df))} 个 XY 位置"
    )

print("检查通过：三个集合的 XY 位置互不重叠。")

# ===== 第 3A 步：估计基线，筛选明显响应 =====

# 1. 检查后续需要的数值，遇到缺失或无穷值先停止
required_cols = feature_cols + target_cols + ["depth_mm"]

for name, df in [
    ("训练集", train_data),
    ("验证集", val_data),
    ("测试集", test_data)
]:
    values = df[required_cols].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"{name}存在缺失值或无穷值，需要先处理")

# 2. 只用训练集的零深度记录估计空载
zero_mask = np.isclose(train_data["depth_mm"], 0.0)
zero_data = train_data.loc[zero_mask, feature_cols]

if len(zero_data) < 2:
    raise ValueError("零深度记录不足，无法估计背景波动")

baseline = zero_data.mean()
noise_std = zero_data.std(ddof=1)

# 每一路需要超过基线的增量
# 最小设为 1 个读数单位，避免背景标准差接近 0 时门槛过小
signal_threshold = (6.0 * noise_std).clip(lower=1.0)

print("\n用于估计基线的记录数：", len(zero_data))

print("\n各通道的基线与筛选门槛：")
print(pd.DataFrame({
    "baseline": baseline,
    "noise_std": noise_std,
    "required_increase": signal_threshold
}).round(2))

# 3. 对三个集合应用相同规则，保留原始数据不覆盖
def select_contact_samples(df):
    # 按列名对齐，每一路减去自己的基线
    delta = df[feature_cols] - baseline

    # any(axis=1)：每行只要有一路超过门槛就为 True
    has_signal = (delta > signal_threshold).any(axis=1)
    has_depth = df["depth_mm"] > 0

    return df.loc[has_signal & has_depth].copy()

train_contact = select_contact_samples(train_data)
val_contact = select_contact_samples(val_data)
test_contact = select_contact_samples(test_data)

# 4. 仅检查筛选后的数量，不评价测试集预测效果
print("\n筛选结果：")

for name, before, after in [
    ("训练集", train_data, train_contact),
    ("验证集", val_data, val_contact),
    ("测试集", test_data, test_contact)
]:
    print(
        f"{name}：原有 {len(before)} 行，"
        f"保留 {len(after)} 行，"
        f"剔除 {len(before) - len(after)} 行；"
        f"剩余 {len(get_position_set(after))} 个 XY 位置"
    )

from sklearn.preprocessing import StandardScaler

# ===== 第 3B 步：标准化输入 =====

# 1. 提取九路输入，并扣除之前估计的基线
X_train_raw = train_contact[feature_cols] - baseline
X_val_raw = val_contact[feature_cols] - baseline

# 2. 创建标准化工具
scaler = StandardScaler()

# fit_transform：从训练集计算均值、标准差，再完成转换
X_train = scaler.fit_transform(X_train_raw)

# transform：直接使用训练集得到的参数
X_val = scaler.transform(X_val_raw)

# 转为 float32，方便后续传给 PyTorch
X_train = X_train.astype(np.float32)
X_val = X_val.astype(np.float32)

# 3. 提取预测目标，仍然使用毫米单位
y_train = train_contact[target_cols].to_numpy(dtype=np.float32)
y_val = val_contact[target_cols].to_numpy(dtype=np.float32)

# 测试集留到最终评估时，再用同一个 scaler.transform 处理

# 4. 检查形状
print("\n输入与标签形状：")
print("X_train：", X_train.shape)
print("y_train：", y_train.shape)
print("X_val：  ", X_val.shape)
print("y_val：  ", y_val.shape)

# 5. 检查标准化结果
print("\n标准化后，训练集各通道均值：")
print(np.round(X_train.mean(axis=0), 4))

print("\n标准化后，训练集各通道标准差：")
print(np.round(X_train.std(axis=0), 4))

print("\n第一条训练输入：")
print(np.round(X_train[0], 3))

print("对应的位置标签（mm）：")
print(y_train[0])

import torch
from torch import nn

# ===== 第 4 步：搭建神经网络 =====

# 1. 固定随机种子，便于重复实验
torch.manual_seed(42)

# 2. 将 NumPy 数组转换为 PyTorch 张量
X_train_tensor = torch.from_numpy(X_train.copy())
y_train_tensor = torch.from_numpy(y_train.copy())

X_val_tensor = torch.from_numpy(X_val.copy())
y_val_tensor = torch.from_numpy(y_val.copy())

# 3. 按顺序搭建网络
model = nn.Sequential(
    nn.Linear(9, 64),
    nn.ReLU(),

    nn.Linear(64, 32),
    nn.ReLU(),

    nn.Linear(32, 2)
)

print("\n神经网络结构：")
print(model)

# 4. 统计需要通过训练调整的参数数量
parameter_count = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
print("\n可训练参数数量：", parameter_count)

# 5. 取前 5 条输入，让数据通过网络一次
# 这里只检查计算过程，不需要记录梯度
with torch.no_grad():
    prediction = model(X_train_tensor[:5])

print("\n输入形状：", X_train_tensor[:5].shape)
print("输出形状：", prediction.shape)

print("\n尚未训练的预测坐标：")
print(prediction)

print("\n对应的真实坐标：")
print(y_train_tensor[:5])

import copy
from torch.utils.data import TensorDataset, DataLoader

# ===== 第 5 步：训练神经网络 =====

# 1. 将输入与标签配对，分批读取
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

generator = torch.Generator().manual_seed(42)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    generator=generator,
    num_workers=0
)

# 2. 定义损失函数与优化器
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

max_epochs = 500
patience = 60

best_val_error = float("inf")
best_epoch = 0
best_state = None
wait_epochs = 0

train_losses = []
val_losses = []

# 3. 开始训练
for epoch in range(1, max_epochs + 1):
    model.train()
    total_loss = 0.0

    for batch_x, batch_y in train_loader:
        # 清除上一批的梯度
        optimizer.zero_grad()

        # 前向传播，计算预测与损失
        predicted_xy = model(batch_x)
        loss = criterion(predicted_xy, batch_y)

        if not torch.isfinite(loss).item():
            raise ValueError("训练损失出现 NaN 或无穷值")

        # 反向传播并更新参数
        loss.backward()
        optimizer.step()

        # 按实际批大小累计，兼顾最后不足 32 条的一批
        total_loss += loss.item() * len(batch_x)

    train_mse = total_loss / len(train_dataset)

    # 4. 验证：只评估，不更新参数
    model.eval()

    with torch.no_grad():
        val_prediction = model(X_val_tensor)
        val_mse = criterion(val_prediction, y_val_tensor).item()

        # 每个预测点到真实点的二维直线距离
        distances = torch.linalg.vector_norm(
            val_prediction - y_val_tensor,
            dim=1
        )
        val_error = distances.mean().item()

    if not np.isfinite(val_error):
        raise ValueError("验证误差出现 NaN 或无穷值")

    train_losses.append(train_mse)
    val_losses.append(val_mse)

    # 5. 保留验证集平均定位误差最小的参数
    if val_error < best_val_error:
        best_val_error = val_error
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        wait_epochs = 0
    else:
        wait_epochs += 1

    if epoch == 1 or epoch % 20 == 0:
        print(
            f"第 {epoch:3d} 轮 | "
            f"训练 MSE={train_mse:.4f} | "
            f"验证 MSE={val_mse:.4f} | "
            f"验证平均定位误差={val_error:.3f} mm"
        )

    if wait_epochs >= patience:
        print(f"\n连续 {patience} 轮未刷新最佳验证误差，提前停止。")
        break

# 6. 恢复最佳参数，而不是直接使用最后一轮参数
model.load_state_dict(best_state)
model.eval()

print(f"\n训练结束，实际完成 {len(train_losses)} 轮。")
print(f"已恢复第 {best_epoch} 轮的最佳参数。")
print(f"最佳验证平均定位误差：{best_val_error:.3f} mm")

# 7. 绘制训练曲线
fig, ax = plt.subplots(figsize=(8, 5))

epochs = range(1, len(train_losses) + 1)
ax.plot(epochs, train_losses, label="Train MSE")
ax.plot(epochs, val_losses, label="Validation MSE")
ax.axvline(
    best_epoch,
    color="gray",
    linestyle="--",
    label=f"Best position error: epoch {best_epoch}"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("MSE (mm²)")
ax.set_title("Training and validation loss")
ax.legend()
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(output_dir / "training_curve_v01.png", dpi=150)
plt.show()

# ===== 第 6 步：独立测试 =====

# 1. 使用已有的基线和标准化参数
# 注意：这里只能 transform，不能重新 fit
X_test_raw = test_contact[feature_cols] - baseline
X_test = scaler.transform(X_test_raw).astype(np.float32)

y_test = test_contact[target_cols].to_numpy(
    dtype=np.float32,
    copy=True
)

X_test_tensor = torch.from_numpy(X_test.copy())

# 2. 使用前面恢复的最佳模型进行预测
model.eval()

with torch.no_grad():
    test_prediction = model(X_test_tensor).cpu().numpy()

# 3. 计算每条记录的二维直线距离误差
difference = test_prediction - y_test
errors = np.linalg.norm(difference, axis=1)

mean_error = errors.mean()
median_error = np.median(errors)
p95_error = np.percentile(errors, 95)

# 二维距离的均方根；不等于平均距离
distance_rmse = np.sqrt(np.mean(errors ** 2))

print("\n===== 独立测试结果 =====")
print(f"参与定位评估：{len(errors)} / {len(test_data)} 条记录")
print(f"信号筛选保留率：{len(errors) / len(test_data):.1%}")
print(f"平均定位误差：{mean_error:.3f} mm")
print(f"中位定位误差：{median_error:.3f} mm")
print(f"95% 分位误差：{p95_error:.3f} mm")
print(f"二维距离 RMSE：{distance_rmse:.3f} mm")
print(f"误差不超过 1 mm 的比例：{np.mean(errors <= 1):.1%}")
print(f"误差不超过 2 mm 的比例：{np.mean(errors <= 2):.1%}")

# 4. 保存逐条预测，方便后续检查
test_results = test_contact[
    ["dx_mm", "dy_mm", "depth_mm"]
].copy()

test_results["pred_x_mm"] = test_prediction[:, 0]
test_results["pred_y_mm"] = test_prediction[:, 1]
test_results["error_mm"] = errors

# 各位置保留的深度数可能不同：
# 先求每个位置的平均误差，再让所有位置等权平均
position_errors = test_results.groupby(
    ["dx_mm", "dy_mm"]
)["error_mm"].mean()

print(f"位置等权平均误差：{position_errors.mean():.3f} mm")

result_path = output_dir / "test_predictions_v01.csv"
test_results.to_csv(result_path, index=False, encoding="utf-8-sig")
print("逐条预测已保存到：", result_path)

# 5. 分别比较 x、y 的真实值和预测值
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

for i, ax in enumerate(axes):
    ax.scatter(
        y_test[:, i],
        test_prediction[:, i],
        s=10,
        alpha=0.35
    )

    lower = min(y_test[:, i].min(), test_prediction[:, i].min()) - 0.5
    upper = max(y_test[:, i].max(), test_prediction[:, i].max()) + 0.5

    ax.plot(
        [lower, upper], [lower, upper],
        "r--", label="Perfect prediction"
    )

    coordinate = ["X", "Y"][i]
    ax.set_title(f"{coordinate} coordinate")
    ax.set_xlabel("True position (mm)")
    ax.set_ylabel("Predicted position (mm)")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()

fig.tight_layout()
fig.savefig(output_dir / "test_coordinates_v01.png", dpi=150)
plt.show()

# ===== 保存第一版模型与预处理参数 =====

checkpoint = {
    "version": "v01",
    "architecture": [9, 64, 32, 2],
    "activation": "ReLU",
    "model_state_dict": model.state_dict(),

    # 输入顺序与输出含义
    "feature_cols": feature_cols,
    "target_cols": target_cols,
    "target_unit": "mm",

    # 预处理：先扣基线，再按训练集参数标准化
    "baseline": baseline.to_list(),
    "scaler_mean": scaler.mean_.tolist(),
    "scaler_scale": scaler.scale_.tolist(),

    # 当前离线评估使用的信号筛选规则
    "signal_threshold": signal_threshold.to_list(),
    "contact_rule": "any(raw - baseline > threshold) and depth_mm > 0",

    # 模型选择记录
    "best_epoch": int(best_epoch),
    "best_val_error_mm": float(best_val_error),

    # 保存位置划分，便于复现实验
    "split_positions": {
        "train": train_data[target_cols].drop_duplicates().values.tolist(),
        "validation": val_data[target_cols].drop_duplicates().values.tolist(),
        "test": test_data[target_cols].drop_duplicates().values.tolist(),
    },

    # 第一版测试结果
    "test_metrics": {
        "mean_error_mm": float(mean_error),
        "median_error_mm": float(median_error),
        "p95_error_mm": float(p95_error),
        "distance_rmse_mm": float(distance_rmse),
        "retained_samples": int(len(errors)),
        "total_samples": int(len(test_data)),
    },
}

model_path = output_dir / "tactile_mlp_v01.pt"
torch.save(checkpoint, model_path)

print("\n模型和预处理参数已保存到：", model_path)