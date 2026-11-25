"""电子皮肤 v02：九路均值 -> 同时预测 x、y、下压深度（均为 mm）。

把本文件放在 data 文件夹旁；使用已经装好 PyTorch 的环境运行：
    python train_multitask_v02.py
    python train_multitask_v02.py --evaluate-test

默认只训练并查看验证集；--evaluate-test 才评价原测试位置。
原测试集已经查看过，后续结果是同一留出集上的对照，不能视为全新盲测。
加载预测（九个数必须按 S1~S9 排列，使用与采集过程一致的平均读数）：
    python train_multitask_v02.py --checkpoint MODEL.pt --predict S1 S2 S3 S4 S5 S6 S7 S8 S9

标签 depth_mm 是平台相对参考面的下压量，不是压力/力，也不必等于局部硅胶形变。
有效信号筛选规则与 v01 一致：至少一路高于基线加门槛，且采样 depth_mm > 0。
在线预测只有信号门槛可用；不能仅凭门槛保证真实接触或高精度定位。
模型同时学习两个任务不保证位置误差一定下降；优先比较验证结果。
"""

import argparse
import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 图片保存到文件，训练不弹出阻塞窗口
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FEATURES = [f"s{i}_mean" for i in range(1, 10)]
XY = ["dx_mm", "dy_mm"]
TARGETS = XY + ["depth_mm"]
VERSION = "multitask_v02"


def make_model():
    # 前两层共享特征；最后三个神经元分别输出标准化后的 x、y、depth。
    return nn.Sequential(nn.Linear(9, 64), nn.ReLU(),
                         nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 3))


def position_set(frame):
    return set(frame[XY].itertuples(index=False, name=None))


def get_splits(regular, random_data, reference):
    if reference is not None:
        saved = reference["split_positions"]
        if position_set(regular) != set(map(tuple, saved["train"])):
            raise ValueError("当前规则坐标与 v01 不一致，请检查数据来源。")
        val_positions = pd.DataFrame(saved["validation"], columns=XY)
        test_positions = pd.DataFrame(saved["test"], columns=XY)
        print("已复用 v01 保存的验证/测试位置名单。")
    else:
        positions = random_data[XY].drop_duplicates().reset_index(drop=True)
        if len(positions) != 200:
            raise ValueError("本实验要求 200 个随机位置，请检查 points6.csv。")
        positions = positions.sample(frac=1, random_state=42).reset_index(drop=True)
        val_positions, test_positions = positions.iloc[:50], positions.iloc[50:]
        print("未发现 v01 模型，按原先 random_state=42、50/150 位置规则划分。")
    val = random_data.merge(val_positions, on=XY, how="inner", validate="many_to_one")
    test = random_data.merge(test_positions, on=XY, how="inner", validate="many_to_one")
    sets = [position_set(d) for d in [regular, val, test]]
    if any(sets[i] & sets[j] for i, j in [(0, 1), (0, 2), (1, 2)]):
        raise ValueError("训练、验证、测试位置出现重叠。")
    if len(sets[0]) != 25 or len(sets[1]) != 50 or len(sets[2]) != 150:
        raise ValueError("位置数不符合 25/50/150 的实验设置。")
    if len(val) + len(test) != len(random_data):
        raise ValueError("随机数据未被完整划分，请检查保存的名单。")
    return {"train": regular.copy(), "validation": val, "test": test}


def joint_loss(prediction, truth, depth_weight):
    # 各标签已用训练集统计量标准化；位置任务平均两维，深度任务单独平均。
    xy_loss = ((prediction[:, :2] - truth[:, :2]) ** 2).mean()
    depth_loss = ((prediction[:, 2] - truth[:, 2]) ** 2).mean()
    return xy_loss + depth_weight * depth_loss


def physical_metrics(truth, prediction):
    xy_error = np.linalg.norm(prediction[:, :2] - truth[:, :2], axis=1)
    d_error = np.abs(prediction[:, 2] - truth[:, 2])
    return {
        "xy_mean_mm": float(xy_error.mean()),
        "xy_median_mm": float(np.median(xy_error)),
        "xy_p95_mm": float(np.percentile(xy_error, 95)),
        "xy_rmse_mm": float(np.sqrt(np.mean(xy_error ** 2))),
        "depth_mae_mm": float(d_error.mean()),
        "depth_rmse_mm": float(np.sqrt(np.mean(d_error ** 2))),
        "depth_p95_mm": float(np.percentile(d_error, 95)),
    }


def load_predictor(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("version") != VERSION:
        raise ValueError("请使用本程序保存的 multitask_v02 模型，不是 v01 两输出模型。")
    model = make_model()
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    return saved, model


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


def evaluate_and_save(name, frame, raw_count, model, x, target_scaler, output):
    with torch.no_grad():
        prediction = target_scaler.inverse_transform(model(x).numpy())
    truth = frame[TARGETS].to_numpy(dtype=np.float32, copy=True)
    report = physical_metrics(truth, prediction)
    result = frame[["source_file", "source_row", *TARGETS]].copy()
    result[["pred_x_mm", "pred_y_mm", "pred_depth_mm"]] = prediction
    result["xy_error_mm"] = np.linalg.norm(prediction[:, :2] - truth[:, :2], axis=1)
    result["depth_abs_error_mm"] = np.abs(prediction[:, 2] - truth[:, 2])
    report.update({"retained_samples": len(frame), "total_samples": raw_count,
                   "retention_ratio": len(frame) / raw_count,
                   "positions": len(position_set(frame)),
                   "xy_position_equal_mean_mm": float(result.groupby(XY)["xy_error_mm"].mean().mean())})
    result.to_csv(output / f"{name}_predictions_v02.csv", index=False, encoding="utf-8-sig")
    print(f"\n{name}：保留 {len(frame)}/{raw_count} 条，位置数 {report['positions']}")
    print(f"位置平均误差={report['xy_mean_mm']:.3f} mm；位置 P95={report['xy_p95_mm']:.3f} mm")
    print(f"深度 MAE={report['depth_mae_mm']:.3f} mm；深度 P95={report['depth_p95_mm']:.3f} mm")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, ax in enumerate(axes):
        ax.scatter(truth[:, i], prediction[:, i], s=8, alpha=0.35)
        lo = min(truth[:, i].min(), prediction[:, i].min()) - 0.2
        hi = max(truth[:, i].max(), prediction[:, i].max()) + 0.2
        ax.plot([lo, hi], [lo, hi], "r--")
        ax.set(xlabel="True (mm)", ylabel="Predicted (mm)", title=["X", "Y", "Depth"][i],
               xlim=(lo, hi), ylim=(lo, hi))
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / f"{name}_predictions_v02.png", dpi=150)
    plt.close(fig)
    return report, prediction


def train(args):
    if args.epochs < 1 or args.patience < 1 or args.depth_weight <= 0 or not np.isfinite(args.depth_weight):
        raise ValueError("epochs、patience 必须为正整数，depth-weight 必须是正的有限数值。")
    torch.manual_seed(42)
    # 小型 CPU 网络减少线程开销；此设置不写入用户环境。
    torch.set_num_threads(1)
    data_dir = args.data_dir.resolve()
    parts, hashes = [], {}
    for i in range(1, 7):
        path = data_dir / f"points{i}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"找不到数据：{path}")
        frame = pd.read_csv(path)
        needed = FEATURES + TARGETS
        if not set(needed).issubset(frame.columns):
            raise ValueError(f"{path.name} 缺少列：{set(needed) - set(frame.columns)}")
        if not np.isfinite(frame[needed].to_numpy(dtype=float)).all():
            raise ValueError(f"{path.name} 存在缺失/无穷/非数值输入，请先处理。")
        frame["source_file"], frame["source_row"] = path.name, np.arange(len(frame))
        parts.append(frame)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    regular = pd.concat(parts[:5], ignore_index=True)
    v01_path = args.v01_checkpoint or (data_dir.parent / "outputs" / "tactile_mlp_v01.pt")
    if args.v01_checkpoint is not None and not v01_path.is_file():
        raise FileNotFoundError(f"指定的 v01 模型不存在：{v01_path}")
    reference = torch.load(v01_path, map_location="cpu", weights_only=True) if v01_path.is_file() else None
    splits = get_splits(regular, parts[5], reference)

    # 空载基线、门槛和全部标准化参数只从训练数据估计。
    zero = regular.loc[np.isclose(regular["depth_mm"], 0), FEATURES]
    if len(zero) < 2:
        raise ValueError("至少需要两条训练集零深度记录来估计基线。")
    baseline = zero.mean().to_numpy(dtype=float)
    threshold = np.maximum(6.0 * zero.std(ddof=1).to_numpy(dtype=float), 1.0)
    contact = {}
    for name, frame in splits.items():
        delta = frame[FEATURES].to_numpy(dtype=float) - baseline
        mask = (delta > threshold).any(axis=1) & (frame["depth_mm"].to_numpy() > 0)
        contact[name] = frame.loc[mask].copy()
        print(f"{name}: {len(frame)} -> {mask.sum()} 条；保留 {len(position_set(contact[name]))} 个位置")
        if not mask.any():
            raise ValueError(f"{name} 无有效记录，请检查传感器信号。")
    input_scaler = StandardScaler().fit(contact["train"][FEATURES].to_numpy() - baseline)
    target_scaler = StandardScaler().fit(contact["train"][TARGETS].to_numpy())
    if np.any(target_scaler.var_ <= 0):
        raise ValueError("训练标签必须在 x、y、depth 三个维度都有变化。")
    x, y = {}, {}
    # 默认不做测试集推理；其标签/信号不会参与参数估计、早停或模型选择。
    active_names = ["train", "validation"] + (["test"] if args.evaluate_test else [])
    for name in active_names:
        x[name] = torch.tensor(input_scaler.transform(contact[name][FEATURES].to_numpy() - baseline), dtype=torch.float32)
        y[name] = torch.tensor(target_scaler.transform(contact[name][TARGETS].to_numpy()), dtype=torch.float32)
    loader = DataLoader(TensorDataset(x["train"], y["train"]), batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(42), num_workers=0)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_loss, best_epoch, best_state, waiting = float("inf"), 0, None, 0
    history = []
    print("\n联合损失 = 标准化 XY 的 MSE + depth_weight × 标准化深度的 MSE")
    print(f"depth_weight={args.depth_weight:g}，根据验证联合损失早停/保存，网络参数 {sum(p.numel() for p in model.parameters())}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = joint_loss(model(batch_x), batch_y, args.depth_weight)
            if not torch.isfinite(loss).item():
                raise ValueError("训练损失非有限，请检查数据。")
            loss.backward()
            optimizer.step()
        # 每轮结束，用同一组当前权重评价完整训练/验证集，使两条曲线口径一致。
        model.eval()
        with torch.no_grad():
            train_loss = joint_loss(model(x["train"]), y["train"], args.depth_weight).item()
            val_normalized = model(x["validation"])
            val_loss = joint_loss(val_normalized, y["validation"], args.depth_weight).item()
            val_physical = target_scaler.inverse_transform(val_normalized.numpy())
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError("评估损失非有限。")
        metrics = physical_metrics(contact["validation"][TARGETS].to_numpy(), val_physical)
        history.append({"epoch": epoch, "train_joint_loss": train_loss, "validation_joint_loss": val_loss, **metrics})
        if val_loss < best_loss:
            best_loss, best_epoch, waiting = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            waiting += 1
        if epoch == 1 or epoch % 20 == 0:
            print(f"第 {epoch:3d} 轮 | 训练联合损失={train_loss:.4f} | 验证联合损失={val_loss:.4f} | "
                  f"验证位置误差={metrics['xy_mean_mm']:.3f} mm | 深度 MAE={metrics['depth_mae_mm']:.3f} mm")
        if waiting >= args.patience:
            print(f"连续 {args.patience} 轮验证联合损失未改善，停止。")
            break
    model.load_state_dict(best_state)
    model.eval()
    output = args.output_dir.resolve() / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"\n已恢复联合损失最佳的第 {best_epoch} 轮；本次输出：{output}")
    reports, predictions = {}, {}
    for name in ["validation"] + (["test"] if args.evaluate_test else []):
        reports[name], predictions[name] = evaluate_and_save(name, contact[name], len(splits[name]), model,
                                                           x[name], target_scaler, output)
    if not args.evaluate_test:
        print("未评价测试集。若后续需要，同一留出集对照需显式加 --evaluate-test。")
    checkpoint = {
        "version": VERSION, "architecture": [9, 64, 32, 3], "activation": "ReLU",
        "model_state_dict": model.state_dict(), "feature_cols": FEATURES, "target_cols": TARGETS,
        "target_unit": "mm", "baseline": baseline.tolist(), "signal_threshold": threshold.tolist(),
        "input_mean": input_scaler.mean_.tolist(), "input_scale": input_scaler.scale_.tolist(),
        "target_mean": target_scaler.mean_.tolist(), "target_scale": target_scaler.scale_.tolist(),
        "signal_rule": "any(raw-baseline > signal_threshold)",
        "offline_extra_rule": "depth_mm > 0", "depth_weight": args.depth_weight,
        "best_epoch": best_epoch, "selection_metric": "validation_joint_standardized_loss",
        "best_joint_loss": best_loss, "seed": 42,
        "split_positions": {name: frame[XY].drop_duplicates().values.tolist() for name, frame in splits.items()},
        "data_sha256": hashes, "reports": reports,
        "label_note": "depth_mm is platform downward travel, not force or necessarily local indentation",
    }
    model_path = output / "tactile_multitask_v02.pt"
    torch.save(checkpoint, model_path)
    loaded, loaded_model = load_predictor(model_path)
    restored, mask = predict_raw(loaded, loaded_model, contact["validation"][FEATURES].to_numpy())
    if not mask.all():
        raise RuntimeError("保存/加载后的筛选规则不一致。")
    np.testing.assert_allclose(restored, predictions["validation"], rtol=1e-5, atol=1e-5)
    print("模型保存及加载复算检查通过。")
    history_df = pd.DataFrame(history)
    history_df.to_csv(output / "training_history_v02.csv", index=False, encoding="utf-8-sig")
    summary = {"best_epoch": best_epoch, "epochs_run": len(history), "depth_weight": args.depth_weight,
               "selection_metric": checkpoint["selection_metric"], "best_joint_loss": best_loss,
               "reports": reports, "data_sha256": hashes,
               "scope": "Errors are conditional on retained signal samples; original holdout was previously inspected."}
    (output / "metrics_v02.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(history_df.epoch, history_df.train_joint_loss, label="Train")
    axes[0].plot(history_df.epoch, history_df.validation_joint_loss, label="Validation")
    axes[0].set(title="Joint loss (standardized)", xlabel="Epoch")
    axes[0].legend()
    for ax, key, title in [(axes[1], "xy_mean_mm", "Validation XY mean error (mm)"),
                           (axes[2], "depth_mae_mm", "Validation depth MAE (mm)")]:
        ax.plot(history_df.epoch, history_df[key])
        ax.set(title=title, xlabel="Epoch")
    for ax in axes:
        ax.axvline(best_epoch, color="gray", linestyle="--")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "training_curves_v02.png", dpi=150)
    plt.close(fig)
    print(f"模型文件：{model_path}")
    print("图表已保存，不需要关闭图窗。")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=root / "data")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs" / VERSION)
    parser.add_argument("--v01-checkpoint", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--depth-weight", type=float, default=1.0)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--predict", type=float, nargs=9, metavar="S")
    args = parser.parse_args()
    if args.predict is not None:
        if args.checkpoint is None:
            parser.error("--predict 需要同时指定 --checkpoint 模型文件")
        saved, model = load_predictor(args.checkpoint)
        prediction, mask = predict_raw(saved, model, [args.predict])
        if not mask[0]:
            print("信号未超过门槛，不输出位置或深度。")
        else:
            x, y, depth = prediction[0]
            print(f"预测：x={x:.3f} mm，y={y:.3f} mm，下压深度={depth:.3f} mm")
        return
    if args.checkpoint is not None:
        parser.error("--checkpoint 用于加载预测，需要同时提供 --predict 九路读数")
    train(args)


if __name__ == "__main__":
    main()
