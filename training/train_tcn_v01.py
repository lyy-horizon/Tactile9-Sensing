# -*- coding: utf-8 -*-
"""TCN-v01: continuous 9-channel tactile sequence -> dx, dy, depth regression.

Expected input: raw.csv in the same directory as this script, or pass --raw-csv.
The script builds 300 sequences from each point_id:
    settling: 3 s -> 150 frames
    holding : 6 s -> 300 frames
    input   : [9, 450]

Evaluation protocol:
    25 XY positions are divided into 5 spatially distributed groups.
    In fold k: group k is test, group (k+1)%5 is validation, remaining 3 groups train.
    Every XY position is test exactly once and validation exactly once.
    All 12 depth samples belonging to one XY position stay in the same split.

The MLP-Mean baseline and TCN receive the same samples/splits/seeds.
Regression metrics are conditional on the pre-defined signal-detectability filter.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


VERSION = "tcn_v01"
SENSOR_COLS = [f"s{i}" for i in range(1, 10)]
TARGET_COLS = ["dx_mm", "dy_mm", "depth_mm"]
SETTLING_FRAMES = 150
HOLDING_FRAMES = 300
TOTAL_FRAMES = SETTLING_FRAMES + HOLDING_FRAMES
EXPECTED_DEPTHS = np.round(np.arange(0.0, 5.5 + 0.001, 0.5), 3)


# ----------------------------- reproducibility -----------------------------
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_safe(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, (Path,)):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def resolve_raw_path(arg_path: Path | None, root: Path) -> Path:
    if arg_path is not None:
        path = arg_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"找不到 raw.csv：{path}")
        return path
    candidates = [root / "raw.csv", root / "data" / "raw.csv"]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "找不到 raw.csv。请把 raw.csv 放在 train_tcn_v01.py 同目录，"
        "或放入 data 文件夹，或使用 --raw-csv 指定完整路径。"
    )


# ------------------------------- data audit ---------------------------------
def load_and_validate(raw_path: Path):
    df = pd.read_csv(raw_path, encoding="utf-8-sig")
    required = {
        "session_id", "trial_id", "point_id", "frame_seq", "stm32_t_ms",
        "phase", "label_valid", "target_depth_mm", "target_x_mm", "target_y_mm",
        "frame_quality", *SENSOR_COLS,
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"raw.csv 缺少必要字段：{missing}")

    if df["session_id"].nunique(dropna=False) != 1:
        raise ValueError(
            "当前版本要求 raw.csv 是单次 session。检测到多个 session_id，"
            "请先分开会话或联系我修改分组逻辑。"
        )

    seq_data = df[df["phase"].isin(["settling", "holding"])].copy()
    if seq_data.empty:
        raise ValueError("没有找到 settling / holding 阶段。")
    if not seq_data["frame_quality"].eq("valid").all():
        bad = seq_data.loc[~seq_data["frame_quality"].eq("valid"), "frame_quality"].value_counts().to_dict()
        raise ValueError(f"settling/holding 阶段存在非 valid 帧：{bad}")
    if not np.isfinite(seq_data[SENSOR_COLS].to_numpy(dtype=np.float64)).all():
        raise ValueError("settling/holding 阶段传感器数据存在缺失或非有限值。")

    # Check the pre-experiment baseline is present and usable.
    baseline_rows = df[df["phase"].eq("baseline")]
    if len(baseline_rows) < 20:
        raise ValueError(f"baseline 阶段只有 {len(baseline_rows)} 帧，至少需要 20 帧。")
    if not np.isfinite(baseline_rows[SENSOR_COLS].to_numpy(dtype=np.float64)).all():
        raise ValueError("baseline 阶段传感器数据存在缺失或非有限值。")

    # Validate point_id-level labels and phase coverage.
    records = []
    for point_id, g in seq_data.groupby("point_id", sort=True):
        labels = g[["trial_id", "target_x_mm", "target_y_mm", "target_depth_mm"]].drop_duplicates()
        if len(labels) != 1:
            raise ValueError(f"point_id={point_id} 的 trial/目标标签不唯一：\n{labels}")
        phase_counts = g["phase"].value_counts().to_dict()
        if phase_counts.get("settling", 0) < 100 or phase_counts.get("holding", 0) < 200:
            raise ValueError(
                f"point_id={point_id} 的阶段帧数异常：settling={phase_counts.get('settling', 0)}, "
                f"holding={phase_counts.get('holding', 0)}"
            )
        row = labels.iloc[0].to_dict()
        row["point_id"] = int(point_id)
        records.append(row)

    meta = pd.DataFrame(records).sort_values("point_id").reset_index(drop=True)
    if len(meta) != 300:
        raise ValueError(f"预期 300 个保持段，实际识别到 {len(meta)} 个 point_id。")
    if meta["point_id"].nunique() != 300:
        raise ValueError("point_id 不唯一，无法可靠构造 300 个序列。")

    xs = np.sort(meta["target_x_mm"].unique().astype(float))
    ys = np.sort(meta["target_y_mm"].unique().astype(float))
    depths = np.sort(meta["target_depth_mm"].unique().astype(float))
    if len(xs) != 5 or len(ys) != 5 or not np.allclose(np.diff(xs), 4.8, atol=1e-3):
        raise ValueError(f"XY 网格不符合 5×5、4.8 mm 间距：X={xs}, Y={ys}")
    if not np.allclose(np.diff(ys), 4.8, atol=1e-3):
        raise ValueError(f"Y 网格间距不是 4.8 mm：{ys}")
    if len(depths) != len(EXPECTED_DEPTHS) or not np.allclose(depths, EXPECTED_DEPTHS, atol=1e-3):
        raise ValueError(f"深度等级不符合 0～5.5 mm、0.5 mm 步长：{depths}")
    if meta.groupby(["target_x_mm", "target_y_mm"]).size().ne(12).any():
        raise ValueError("并非每个 XY 位置都恰好包含 12 个深度保持段。")
    if meta.groupby("trial_id").size().ne(12).any() or meta["trial_id"].nunique() != 25:
        raise ValueError("trial_id 与 25 个位置、每位置 12 个深度的对应关系异常。")

    # The original tactile coordinate convention uses the center of the 5x5 grid as (0,0).
    center_x = float(np.median(xs))
    center_y = float(np.median(ys))
    meta["dx_mm"] = meta["target_x_mm"].astype(float) - center_x
    meta["dy_mm"] = meta["target_y_mm"].astype(float) - center_y
    meta["depth_mm"] = meta["target_depth_mm"].astype(float)

    return df, meta, baseline_rows, {
        "session_id": str(df["session_id"].iloc[0]),
        "raw_rows": int(len(df)),
        "raw_sha256": sha256_file(raw_path),
        "point_segments": int(len(meta)),
        "positions": int(meta[["target_x_mm", "target_y_mm"]].drop_duplicates().shape[0]),
        "x_values_mm": xs.tolist(),
        "y_values_mm": ys.tolist(),
        "depth_values_mm": depths.tolist(),
        "center_x_mm": center_x,
        "center_y_mm": center_y,
        "phase_counts": df["phase"].value_counts().to_dict(),
        "frame_quality_counts": df["frame_quality"].value_counts().to_dict(),
    }


def resample_phase(phase_df: pd.DataFrame, out_frames: int) -> np.ndarray:
    """Resample one phase to a fixed length using STM32 timestamps.

    Normalized phase time [0,1] is used so small real duration/count variations
    do not alter the tensor shape. Sensor values are linearly interpolated.
    """
    p = phase_df.sort_values("stm32_t_ms").copy()
    p = p.drop_duplicates(subset=["stm32_t_ms"], keep="first")
    if len(p) < 2:
        raise ValueError("某个阶段去重后不足 2 帧，无法插值。")
    t = p["stm32_t_ms"].to_numpy(dtype=np.float64)
    if np.any(np.diff(t) <= 0):
        raise ValueError("stm32_t_ms 在阶段内部不是严格递增。")
    duration_ms = float(t[-1] - t[0])
    if duration_ms <= 0:
        raise ValueError("阶段持续时间非正。")
    u = (t - t[0]) / duration_ms
    target_u = np.linspace(0.0, 1.0, out_frames, dtype=np.float64)
    values = p[SENSOR_COLS].to_numpy(dtype=np.float64)
    out = np.stack([np.interp(target_u, u, values[:, j]) for j in range(9)], axis=0)
    return out.astype(np.float32)


def build_sequences(df: pd.DataFrame, meta: pd.DataFrame, baseline_rows: pd.DataFrame):
    baseline = baseline_rows[SENSOR_COLS].mean().to_numpy(dtype=np.float64)
    baseline_std = baseline_rows[SENSOR_COLS].std(ddof=1).to_numpy(dtype=np.float64)
    threshold = np.maximum(6.0 * baseline_std, 1.0)

    sequences = []
    hold_means = []
    diagnostics = []
    indexed_meta = meta.set_index("point_id")

    for point_id in sorted(meta["point_id"].astype(int).tolist()):
        g = df[df["point_id"].eq(point_id)]
        settling = g[g["phase"].eq("settling")]
        holding = g[g["phase"].eq("holding")]
        x_settle = resample_phase(settling, SETTLING_FRAMES)
        x_hold = resample_phase(holding, HOLDING_FRAMES)
        sequence = np.concatenate([x_settle, x_hold], axis=1)
        if sequence.shape != (9, TOTAL_FRAMES):
            raise RuntimeError(f"point_id={point_id} 的序列形状异常：{sequence.shape}")
        sequences.append(sequence)
        hold_mean = holding[SENSOR_COLS].mean().to_numpy(dtype=np.float64)
        hold_means.append(hold_mean)
        diagnostics.append({
            "point_id": int(point_id),
            "settling_frames_raw": int(len(settling)),
            "holding_frames_raw": int(len(holding)),
            "settling_duration_s": float((settling["stm32_t_ms"].max() - settling["stm32_t_ms"].min()) / 1000.0),
            "holding_duration_s": float((holding["stm32_t_ms"].max() - holding["stm32_t_ms"].min()) / 1000.0),
        })

    X_seq_raw = np.stack(sequences).astype(np.float32)  # [N, 9, 450]
    X_mean_raw = np.stack(hold_means).astype(np.float64)  # [N, 9]
    meta = meta.sort_values("point_id").reset_index(drop=True).copy()
    if not np.array_equal(meta["point_id"].to_numpy(), np.array(sorted(meta["point_id"].astype(int)))):
        raise RuntimeError("meta 排序异常。")

    # Same signal-detectability convention as the existing v02 pipeline:
    # at least one holding-channel mean must exceed baseline + max(6*SD, 1),
    # and nominal platform depth must be > 0.
    delta_hold = X_mean_raw - baseline
    detectable = (delta_hold > threshold).any(axis=1) & (meta["depth_mm"].to_numpy() > 0)
    meta["signal_detectable"] = detectable.astype(int)
    meta["signal_excess_max"] = np.maximum(delta_hold - threshold, 0.0).max(axis=1)
    meta["hold_mean_max_delta"] = delta_hold.max(axis=1)

    # Raw sequence and mean features are baseline-corrected, but not standardized yet.
    X_seq = X_seq_raw - baseline.astype(np.float32)[None, :, None]
    X_mean = X_mean_raw - baseline[None, :]
    diag = pd.DataFrame(diagnostics)
    return X_seq.astype(np.float32), X_mean.astype(np.float32), meta, baseline, baseline_std, threshold, diag


# ---------------------------- spatial fold split ----------------------------
def make_spatial_folds(meta: pd.DataFrame):
    pos = meta[["target_x_mm", "target_y_mm", "dx_mm", "dy_mm"]].drop_duplicates().copy()
    xs = np.sort(pos["target_x_mm"].unique())
    ys = np.sort(pos["target_y_mm"].unique())
    if len(pos) != 25:
        raise ValueError(f"分组前应有 25 个唯一位置，实际 {len(pos)}。")

    # A diagonal/Latin-style 5-colouring: every group has one point in each row and column.
    group_map = {}
    for _, row in pos.iterrows():
        ix = int(np.where(np.isclose(xs, float(row["target_x_mm"])))[0][0])
        iy = int(np.where(np.isclose(ys, float(row["target_y_mm"])))[0][0])
        group_map[(float(row["target_x_mm"]), float(row["target_y_mm"]))] = int((ix + 2 * iy) % 5)

    pos["spatial_group"] = [group_map[(float(x), float(y))] for x, y in zip(pos.target_x_mm, pos.target_y_mm)]
    counts = pos["spatial_group"].value_counts().sort_index().to_dict()
    if counts != {0: 5, 1: 5, 2: 5, 3: 5, 4: 5}:
        raise RuntimeError(f"空间分组不均衡：{counts}")

    meta = meta.merge(
        pos[["target_x_mm", "target_y_mm", "spatial_group"]],
        on=["target_x_mm", "target_y_mm"], how="left", validate="many_to_one"
    )
    folds = []
    for fold in range(5):
        test_group = fold
        val_group = (fold + 1) % 5
        train_groups = [g for g in range(5) if g not in (test_group, val_group)]
        train_mask = meta["spatial_group"].isin(train_groups).to_numpy()
        val_mask = meta["spatial_group"].eq(val_group).to_numpy()
        test_mask = meta["spatial_group"].eq(test_group).to_numpy()
        if (train_mask & val_mask).any() or (train_mask & test_mask).any() or (val_mask & test_mask).any():
            raise RuntimeError("训练/验证/测试位置发生重叠。")
        if [int(train_mask.sum()), int(val_mask.sum()), int(test_mask.sum())] != [180, 60, 60]:
            raise RuntimeError("每折样本数不符合 180/60/60。")
        folds.append({
            "fold": fold + 1,
            "train_mask": train_mask,
            "validation_mask": val_mask,
            "test_mask": test_mask,
            "train_groups": train_groups,
            "validation_group": val_group,
            "test_group": test_group,
        })
    return meta, pos.sort_values(["target_y_mm", "target_x_mm"]).reset_index(drop=True), folds


# --------------------------------- models ------------------------------------
class MLPMean(nn.Module):
    """Static baseline: 9 holding means -> 3 regression targets."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.net(x)


class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.left_padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left_padding, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.15):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.conv2 = CausalConv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        y = self.dropout(F.relu(self.norm1(self.conv1(x))))
        y = self.dropout(F.relu(self.norm2(self.conv2(y))))
        return F.relu(x + y)


class TCNRegressor(nn.Module):
    def __init__(self, dropout: float = 0.15):
        super().__init__()
        channels = 32
        self.stem = nn.Sequential(
            nn.Conv1d(9, channels, kernel_size=1),
            nn.GroupNorm(num_groups=8, num_channels=channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[
            TemporalBlock(channels, dilation=d, dropout=dropout)
            for d in [1, 2, 4, 8, 16, 32, 64]
        ])
        self.pool = nn.AdaptiveAvgPool1d(15)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 15, 64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        return self.head(self.pool(self.blocks(self.stem(x))))


def build_model(name: str):
    if name == "tcn":
        return TCNRegressor()
    if name == "mlp_mean":
        return MLPMean()
    raise ValueError(f"未知模型：{name}")


# ------------------------------ preprocessing -------------------------------
def fit_channel_scaler(x: np.ndarray):
    """For [N,C,T] sequences, fit per-channel stats on training samples only."""
    mean = x.mean(axis=(0, 2), keepdims=True)
    scale = x.std(axis=(0, 2), keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


def fit_vector_scaler(x: np.ndarray):
    mean = x.mean(axis=0, keepdims=True)
    scale = x.std(axis=0, keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


def fit_target_scaler(y: np.ndarray):
    mean = y.mean(axis=0, keepdims=True)
    scale = y.std(axis=0, keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


def joint_loss(prediction, truth, depth_weight: float):
    xy_loss = ((prediction[:, :2] - truth[:, :2]) ** 2).mean()
    depth_loss = ((prediction[:, 2] - truth[:, 2]) ** 2).mean()
    return xy_loss + depth_weight * depth_loss


def physical_metrics(truth: np.ndarray, prediction: np.ndarray, meta_part: pd.DataFrame):
    if len(truth) == 0:
        return {"xy_mean_mm": math.nan, "xy_median_mm": math.nan, "xy_p95_mm": math.nan,
                "xy_rmse_mm": math.nan, "within_2mm_pct": math.nan,
                "depth_mae_mm": math.nan, "depth_rmse_mm": math.nan, "depth_p95_mm": math.nan,
                "position_equal_mean_mm": math.nan}
    xy_error = np.linalg.norm(prediction[:, :2] - truth[:, :2], axis=1)
    depth_error = np.abs(prediction[:, 2] - truth[:, 2])
    detail = meta_part[["target_x_mm", "target_y_mm"]].copy()
    detail["xy_error_mm"] = xy_error
    return {
        "xy_mean_mm": float(xy_error.mean()),
        "xy_median_mm": float(np.median(xy_error)),
        "xy_p95_mm": float(np.percentile(xy_error, 95)),
        "xy_rmse_mm": float(np.sqrt(np.mean(xy_error ** 2))),
        "within_2mm_pct": float(100.0 * np.mean(xy_error <= 2.0)),
        "depth_mae_mm": float(depth_error.mean()),
        "depth_rmse_mm": float(np.sqrt(np.mean(depth_error ** 2))),
        "depth_p95_mm": float(np.percentile(depth_error, 95)),
        "position_equal_mean_mm": float(
            detail.groupby(["target_x_mm", "target_y_mm"])["xy_error_mm"].mean().mean()
        ),
    }


def train_one(
    model_name: str,
    seed: int,
    fold_number: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
):
    seed_everything(seed)
    model = build_model(model_name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed + fold_number * 1000),
        drop_last=False,
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    waiting = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = joint_loss(pred, yb, depth_weight=1.0)
            if not torch.isfinite(loss):
                raise ValueError(f"{model_name} fold={fold_number} seed={seed} 出现非有限训练损失。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            val_pred = model(torch.from_numpy(x_val).to(device))
            val_loss = float(joint_loss(val_pred, torch.from_numpy(y_val).to(device), 1.0).cpu())
        train_loss = float(np.mean(train_losses))
        history.append({"epoch": epoch, "train_joint_loss": train_loss, "validation_joint_loss": val_loss})

        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            waiting = 0
        else:
            waiting += 1

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"{model_name:8s} fold={fold_number} seed={seed} epoch={epoch:03d} "
                f"train={train_loss:.4f} val={val_loss:.4f} best={best_loss:.4f}",
                flush=True,
            )
        if waiting >= patience:
            break

    if best_state is None:
        raise RuntimeError("训练未产生有效模型权重。")
    model.load_state_dict(best_state)
    model.eval()
    return model, best_state, best_epoch, best_loss, pd.DataFrame(history)


def predict_numpy(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(x).to(device)).cpu().numpy()
    return pred


# ---------------------------------- main -------------------------------------
def run(args):
    root = Path(__file__).resolve().parent
    raw_path = resolve_raw_path(args.raw_csv, root)
    output_root = args.output_dir.expanduser().resolve() if args.output_dir else root / "outputs" / VERSION
    output_root.mkdir(parents=True, exist_ok=True)
    output = output_root / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)

    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("epochs、patience、batch-size、learning-rate 必须为正数。")
    if len(args.seeds) < 1:
        raise ValueError("至少指定一个随机种子。")

    torch.set_num_threads(max(1, args.torch_threads))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("指定了 CUDA，但当前 PyTorch 未检测到可用 CUDA。")

    print("=" * 72)
    print("TCN-v01 连续触觉时序回归实验")
    print(f"raw.csv: {raw_path}")
    print(f"device : {device}")
    print(f"output : {output}")
    print("=" * 72)

    df, meta, baseline_rows, audit = load_and_validate(raw_path)
    X_seq, X_mean, meta, baseline, baseline_std, threshold, diag = build_sequences(df, meta, baseline_rows)
    meta, fold_positions, folds = make_spatial_folds(meta)

    active_counts = meta.groupby("depth_mm")["signal_detectable"].agg(["sum", "count"]).reset_index()
    active_counts["retention_pct"] = 100.0 * active_counts["sum"] / active_counts["count"]
    active_counts.to_csv(output / "signal_detectability_by_depth.csv", index=False, encoding="utf-8-sig")
    meta.to_csv(output / "sample_manifest.csv", index=False, encoding="utf-8-sig")
    diag.to_csv(output / "sequence_diagnostics.csv", index=False, encoding="utf-8-sig")
    fold_positions.to_csv(output / "spatial_fold_groups.csv", index=False, encoding="utf-8-sig")

    # Verify every position is held out once and validated once across five folds.
    test_seen, val_seen = {}, {}
    for fold in folds:
        for _, row in meta.loc[fold["test_mask"]].drop_duplicates(["target_x_mm", "target_y_mm"]).iterrows():
            key = (float(row.target_x_mm), float(row.target_y_mm))
            test_seen[key] = test_seen.get(key, 0) + 1
        for _, row in meta.loc[fold["validation_mask"]].drop_duplicates(["target_x_mm", "target_y_mm"]).iterrows():
            key = (float(row.target_x_mm), float(row.target_y_mm))
            val_seen[key] = val_seen.get(key, 0) + 1
    if len(test_seen) != 25 or set(test_seen.values()) != {1} or len(val_seen) != 25 or set(val_seen.values()) != {1}:
        raise RuntimeError("五折位置分组未满足每个位置恰好测试一次、验证一次。")

    y_all = meta[TARGET_COLS].to_numpy(dtype=np.float32)
    active_all = meta["signal_detectable"].to_numpy(dtype=bool)
    model_names = args.models
    fold_metric_rows = []
    histories = []
    all_predictions = {name: {seed: [] for seed in args.seeds} for name in model_names}

    print(f"\n数据张量：TCN={X_seq.shape}，MLP={X_mean.shape}，标签={y_all.shape}")
    print(f"可检测信号样本：{int(active_all.sum())}/{len(active_all)}")
    print("五折划分：每折 15 个训练位置 / 5 个验证位置 / 5 个测试位置")
    print("深度分布与信号筛选：")
    print(active_counts.to_string(index=False))

    for fold in folds:
        fold_no = fold["fold"]
        train_idx_all = np.where(fold["train_mask"])[0]
        val_idx_all = np.where(fold["validation_mask"])[0]
        test_idx_all = np.where(fold["test_mask"])[0]
        train_idx = train_idx_all[active_all[train_idx_all]]
        val_idx = val_idx_all[active_all[val_idx_all]]
        test_idx = test_idx_all[active_all[test_idx_all]]
        if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
            raise ValueError(f"fold={fold_no} 的可检测信号样本为空，无法训练/评价。")

        print("\n" + "-" * 72)
        print(
            f"FOLD {fold_no}/5 | train={len(train_idx_all)}({len(train_idx)} active) "
            f"val={len(val_idx_all)}({len(val_idx)} active) "
            f"test={len(test_idx_all)}({len(test_idx)} active)"
        )

        # Scalers are fitted on active TRAIN samples only, independently per fold.
        seq_mean, seq_scale = fit_channel_scaler(X_seq[train_idx])
        mean_mean, mean_scale = fit_vector_scaler(X_mean[train_idx])
        target_mean, target_scale = fit_target_scaler(y_all[train_idx])

        X_seq_scaled = ((X_seq - seq_mean) / seq_scale).astype(np.float32)
        X_mean_scaled = ((X_mean - mean_mean) / mean_scale).astype(np.float32)
        y_scaled = ((y_all - target_mean) / target_scale).astype(np.float32)

        fold_split_info = {
            "train_positions": meta.loc[fold["train_mask"], ["dx_mm", "dy_mm"]].drop_duplicates().values.tolist(),
            "validation_positions": meta.loc[fold["validation_mask"], ["dx_mm", "dy_mm"]].drop_duplicates().values.tolist(),
            "test_positions": meta.loc[fold["test_mask"], ["dx_mm", "dy_mm"]].drop_duplicates().values.tolist(),
        }

        for seed in args.seeds:
            for model_name in model_names:
                x_source = X_seq_scaled if model_name == "tcn" else X_mean_scaled
                model, best_state, best_epoch, best_val_loss, history = train_one(
                    model_name=model_name,
                    seed=seed,
                    fold_number=fold_no,
                    x_train=x_source[train_idx],
                    y_train=y_scaled[train_idx],
                    x_val=x_source[val_idx],
                    y_val=y_scaled[val_idx],
                    epochs=args.epochs,
                    patience=args.patience,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    device=device,
                )
                history.insert(0, "model", model_name)
                history.insert(1, "fold", fold_no)
                history.insert(2, "seed", seed)
                history_path = output / f"history_{model_name}_fold{fold_no}_seed{seed}.csv"
                history.to_csv(history_path, index=False, encoding="utf-8-sig")
                histories.append(history)

                # Evaluate the held-out position group only after early stopping is complete.
                pred_scaled = predict_numpy(model, x_source[test_idx], device)
                pred = pred_scaled * target_scale + target_mean
                truth = y_all[test_idx]
                test_meta = meta.iloc[test_idx].copy().reset_index(drop=True)
                metrics = physical_metrics(truth, pred, test_meta)
                row = {
                    "model": model_name,
                    "fold": fold_no,
                    "seed": seed,
                    "best_epoch": best_epoch,
                    "best_validation_joint_loss": best_val_loss,
                    "train_total": int(len(train_idx_all)),
                    "train_active": int(len(train_idx)),
                    "validation_total": int(len(val_idx_all)),
                    "validation_active": int(len(val_idx)),
                    "test_total": int(len(test_idx_all)),
                    "test_active": int(len(test_idx)),
                    "test_signal_coverage_pct": float(100.0 * len(test_idx) / len(test_idx_all)),
                    **metrics,
                }
                fold_metric_rows.append(row)

                # Save fold checkpoint with the fold-specific scalers and exact split.
                ckpt = {
                    "version": VERSION,
                    "model_name": model_name,
                    "seed": int(seed),
                    "fold": int(fold_no),
                    "model_state_dict": best_state,
                    "sensor_cols": SENSOR_COLS,
                    "target_cols": TARGET_COLS,
                    "sequence_shape": [9, TOTAL_FRAMES],
                    "settling_frames": SETTLING_FRAMES,
                    "holding_frames": HOLDING_FRAMES,
                    "resampling": "linear_interpolation_on_normalized_stm32_phase_time",
                    "baseline": baseline.tolist(),
                    "baseline_std": baseline_std.tolist(),
                    "signal_threshold": threshold.tolist(),
                    "input_mean": (seq_mean if model_name == "tcn" else mean_mean).reshape(-1).tolist(),
                    "input_scale": (seq_scale if model_name == "tcn" else mean_scale).reshape(-1).tolist(),
                    "target_mean": target_mean.reshape(-1).tolist(),
                    "target_scale": target_scale.reshape(-1).tolist(),
                    "center_x_mm": audit["center_x_mm"],
                    "center_y_mm": audit["center_y_mm"],
                    "split_positions": fold_split_info,
                    "best_epoch": int(best_epoch),
                    "best_validation_joint_loss": float(best_val_loss),
                    "label_note": "depth_mm is platform nominal downward travel, not force or necessarily local silicone indentation",
                    "signal_filter_note": "holding mean; any channel > baseline + max(6*baseline_SD, 1), and nominal depth > 0",
                }
                ckpt_path = output / f"{model_name}_fold{fold_no}_seed{seed}.pt"
                torch.save(ckpt, ckpt_path)

                # Keep all 60 test rows per fold; predictions are NaN for signal-undetectable samples.
                fold_test_all_idx = test_idx_all
                fold_test_active_lookup = {int(idx): pred[i] for i, idx in enumerate(test_idx)}
                for idx in fold_test_all_idx:
                    m = meta.iloc[int(idx)]
                    pred_row = {
                        "model": model_name,
                        "seed": int(seed),
                        "fold": int(fold_no),
                        "point_id": int(m["point_id"]),
                        "trial_id": int(m["trial_id"]),
                        "spatial_group": int(m["spatial_group"]),
                        "dx_mm": float(m["dx_mm"]),
                        "dy_mm": float(m["dy_mm"]),
                        "depth_mm": float(m["depth_mm"]),
                        "signal_detectable": int(m["signal_detectable"]),
                        "pred_dx_mm": math.nan,
                        "pred_dy_mm": math.nan,
                        "pred_depth_mm": math.nan,
                        "xy_error_mm": math.nan,
                        "depth_abs_error_mm": math.nan,
                    }
                    if int(idx) in fold_test_active_lookup:
                        p = fold_test_active_lookup[int(idx)]
                        pred_row.update({
                            "pred_dx_mm": float(p[0]),
                            "pred_dy_mm": float(p[1]),
                            "pred_depth_mm": float(p[2]),
                            "xy_error_mm": float(np.linalg.norm(p[:2] - np.array([m["dx_mm"], m["dy_mm"]]))),
                            "depth_abs_error_mm": float(abs(p[2] - m["depth_mm"])),
                        })
                    all_predictions[model_name][seed].append(pred_row)

                print(
                    f"DONE {model_name} fold={fold_no} seed={seed}: "
                    f"XY={metrics['xy_mean_mm']:.3f} mm, P95={metrics['xy_p95_mm']:.3f} mm, "
                    f"depth MAE={metrics['depth_mae_mm']:.3f} mm, best_epoch={best_epoch}"
                )

    # Fold-level metrics.
    fold_metrics = pd.DataFrame(fold_metric_rows)
    fold_metrics.to_csv(output / "metrics_by_fold_seed_model.csv", index=False, encoding="utf-8-sig")

    # Aggregate each seed's out-of-fold predictions: each of the 25 positions appears in test once.
    crossval_rows = []
    for model_name in model_names:
        for seed in args.seeds:
            pred_df = pd.DataFrame(all_predictions[model_name][seed]).sort_values("point_id")
            pred_df.to_csv(output / f"test_predictions_{model_name}_seed{seed}.csv", index=False, encoding="utf-8-sig")
            active_df = pred_df[pred_df["signal_detectable"].eq(1)].copy()
            truth = active_df[["dx_mm", "dy_mm", "depth_mm"]].to_numpy(dtype=np.float64)
            prediction = active_df[["pred_dx_mm", "pred_dy_mm", "pred_depth_mm"]].to_numpy(dtype=np.float64)
            # Reconstruct position columns for position-equal weighting.
            active_meta = active_df.copy()
            active_meta["target_x_mm"] = active_meta["dx_mm"]
            active_meta["target_y_mm"] = active_meta["dy_mm"]
            metrics = physical_metrics(truth, prediction, active_meta)
            crossval_rows.append({
                "model": model_name,
                "seed": int(seed),
                "test_positions": int(pred_df[["dx_mm", "dy_mm"]].drop_duplicates().shape[0]),
                "test_segments": int(len(pred_df)),
                "test_active_segments": int(len(active_df)),
                "signal_coverage_pct": float(100.0 * len(active_df) / len(pred_df)),
                **metrics,
            })

    crossval = pd.DataFrame(crossval_rows)
    crossval.to_csv(output / "crossval_summary_by_seed.csv", index=False, encoding="utf-8-sig")
    metric_cols = [
        "signal_coverage_pct", "xy_mean_mm", "xy_median_mm", "xy_p95_mm", "xy_rmse_mm",
        "within_2mm_pct", "depth_mae_mm", "depth_rmse_mm", "depth_p95_mm", "position_equal_mean_mm",
    ]
    summary = crossval.groupby("model")[metric_cols].agg(["mean", "std"])
    summary.to_csv(output / "crossval_summary_mean_std.csv", encoding="utf-8-sig")

    if {"tcn", "mlp_mean"}.issubset(set(model_names)):
        paired = crossval.pivot(index="seed", columns="model", values="xy_mean_mm")
        paired["tcn_xy_improvement_pct_vs_mlp"] = 100.0 * (paired["mlp_mean"] - paired["tcn"]) / paired["mlp_mean"]
        paired["tcn_depth_mae_improvement_mm_vs_mlp"] = (
            crossval.pivot(index="seed", columns="model", values="depth_mae_mm")["mlp_mean"]
            - crossval.pivot(index="seed", columns="model", values="depth_mae_mm")["tcn"]
        )
        paired.to_csv(output / "paired_tcn_vs_mlp.csv", encoding="utf-8-sig")

    config = {
        "version": VERSION,
        "raw_csv": str(raw_path),
        "raw_sha256": audit["raw_sha256"],
        "device": str(device),
        "models": model_names,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "depth_weight": 1.0,
        "sequence_shape": [9, TOTAL_FRAMES],
        "settling_frames": SETTLING_FRAMES,
        "holding_frames": HOLDING_FRAMES,
        "fold_protocol": "5 groups; fold k test=group k, validation=group (k+1)%5, train=remaining 3 groups",
        "split_sample_counts_before_signal_filter": {"train": 180, "validation": 60, "test": 60},
        "signal_filter": "holding mean; any channel > baseline + max(6*baseline_SD, 1), and depth > 0",
        "baseline_source": "raw.csv phase == baseline; pre-experiment calibration frames",
        "target_note": "depth_mm is nominal platform downward travel, not force or necessarily local silicone indentation",
        "audit": audit,
        "baseline_mean": baseline.tolist(),
        "baseline_std": baseline_std.tolist(),
        "signal_threshold": threshold.tolist(),
        "signal_detectable_total": int(active_all.sum()),
    }
    (output / "config_and_audit.json").write_text(
        json.dumps(json_safe(config), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Optional compact plot; training and CSV outputs do not depend on matplotlib.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if len(crossval):
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for ax, metric, title in [
                (axes[0], "xy_mean_mm", "Out-of-fold XY mean error (mm)"),
                (axes[1], "depth_mae_mm", "Out-of-fold depth MAE (mm)"),
            ]:
                for model_name in model_names:
                    sub = crossval[crossval["model"].eq(model_name)]
                    ax.plot(sub["seed"].astype(str), sub[metric], marker="o", label=model_name)
                ax.set_title(title)
                ax.set_xlabel("Seed")
                ax.grid(alpha=0.3)
                ax.legend()
            fig.tight_layout()
            fig.savefig(output / "crossval_comparison.png", dpi=160)
            plt.close(fig)
    except Exception as exc:
        print(f"提示：未生成对比图（不影响训练结果）：{exc}")

    print("\n" + "=" * 72)
    print("TCN-v01 完成")
    print("每个 XY 位置已在测试集中出现恰好一次；所有结果为五折 out-of-fold 结果。")
    print("回归误差仅针对通过信号可检测阈值的样本；覆盖率已单独报告。")
    print("\n按模型汇总（跨随机种子 mean/std）：")
    print(summary.round(4).to_string())
    print(f"\n结果目录：{output}")
    print("重点文件：crossval_summary_mean_std.csv、crossval_summary_by_seed.csv、paired_tcn_vs_mlp.csv")


def parse_args():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-csv", type=Path, default=None, help="raw.csv 路径；默认在脚本目录或 data/ 中查找")
    parser.add_argument("--output-dir", type=Path, default=None, help="输出根目录；默认 outputs/tcn_v01")
    parser.add_argument("--models", nargs="+", choices=["tcn", "mlp_mean"], default=["tcn", "mlp_mean"],
                        help="训练模型，默认同时训练 TCN 和 MLP-Mean 对照")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44], help="随机种子，默认 42 43 44")
    parser.add_argument("--epochs", type=int, default=300, help="每次训练最大 epoch，默认 300")
    parser.add_argument("--patience", type=int, default=40, help="验证集早停 patience，默认 40")
    parser.add_argument("--batch-size", type=int, default=16, help="batch size，默认 16")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Adam 学习率，默认 0.001")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="默认自动选择 CUDA/CPU")
    parser.add_argument("--torch-threads", type=int, default=1, help="CPU PyTorch 线程数，默认 1")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
