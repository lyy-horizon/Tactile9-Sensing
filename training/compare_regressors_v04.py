
from pathlib import Path
from datetime import datetime
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

import train_multitask_v02 as old


# ============================================================
# KNN 对照实验 v04
# 九路触觉输入 -> dx, dy, depth
# 训练数据：原训练集 + 新增训练集
# 只使用验证集选择超参数，不评价测试集
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

F = old.FEATURES
Y = old.TARGETS
XY = old.XY

DEPTH_WEIGHT = 1.0

# 预先确定的12组参数
GRID = [
    {"n_neighbors": k, "weights": w}
    for w in ["uniform", "distance"]
    for k in [3, 5, 7, 11, 15, 21]
]

MLP_REFERENCE = {
    "xy_mean_mm": 1.528,
    "xy_p95_mm": 3.454,
    "within_2mm_pct": 76.27,
    "depth_mae_mm": 0.245,
    "position_equal_mean_mm": 1.524,
    "ring_4.8_7.2_mean_mm": 1.310
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_data(number):
    path = DATA / f"points{number}.csv"
    df = pd.read_csv(path)

    values = df[F + Y].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: 存在缺失或非有限值")

    if "quality" in df and not df["quality"].eq("valid").all():
        raise ValueError(f"{path.name}: 存在非 valid 记录")

    df["source_file"] = path.name
    df["source_row"] = np.arange(len(df))

    return df


def position_keys(df):
    return set(
        df[XY].round(4).itertuples(index=False, name=None)
    )


def validation_metrics(frame, truth, prediction, raw_count):
    # 二维定位误差
    errors = np.linalg.norm(
        prediction[:, :2] - truth[:, :2],
        axis=1
    )

    report = old.physical_metrics(truth, prediction)

    # 按位置等权计算
    position_df = pd.DataFrame({
        "dx_mm": truth[:, 0],
        "dy_mm": truth[:, 1],
        "xy_error_mm": errors
    })

    position_equal = (
        position_df.groupby(XY)["xy_error_mm"]
        .mean()
        .mean()
    )

    # 方形距离环带
    square_distance = np.max(
        np.abs(truth[:, :2]), axis=1
    )

    ring = (
        (square_distance > 4.8)
        & (square_distance <= 7.2)
    )

    report.update({
        "within_1mm_pct": float(
            100 * np.mean(errors <= 1.0)
        ),
        "within_2mm_pct": float(
            100 * np.mean(errors <= 2.0)
        ),
        "position_equal_mean_mm": float(position_equal),
        "ring_4.8_7.2_mean_mm": float(
            errors[ring].mean()
        ) if ring.any() else float("nan"),
        "retained_samples": len(frame),
        "raw_validation_samples": raw_count,
        "retention_ratio": len(frame) / raw_count,
        "positions": len(old.position_set(frame))
    })

    return report, errors, square_distance, ring


def main():

    print("=" * 60)
    print("KNN 传统回归模型实验 v04")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. 读取数据
    # --------------------------------------------------------

    regular = pd.concat(
        [read_data(i) for i in range(1, 6)],
        ignore_index=True
    )

    random_data = read_data(6)
    extra = read_data(7)

    print(f"Original train: {len(regular)}")
    print(f"Random pool:    {len(random_data)}")
    print(f"New data:       {len(extra)}")

    # --------------------------------------------------------
    # 2. 必须复用 v01 位置划分
    # --------------------------------------------------------

    reference_path = (
        ROOT / "outputs" / "tactile_mlp_v01.pt"
    )

    if not reference_path.is_file():
        raise FileNotFoundError(
            f"找不到原始划分模型：{reference_path}\n"
            "请勿重新随机划分，先检查 v01 模型文件。"
        )

    reference = torch.load(
        reference_path,
        map_location="cpu",
        weights_only=True
    )

    splits = old.get_splits(
        regular,
        random_data,
        reference
    )

    # 检查新增位置没有进入验证/测试位置池
    overlap = position_keys(extra) & position_keys(random_data)

    if overlap:
        raise ValueError(
            f"新增数据与留出位置重叠：{sorted(overlap)}"
        )

    # --------------------------------------------------------
    # 3. 完全复用 v03 基线和接触筛选
    # --------------------------------------------------------

    zero = regular.loc[
        np.isclose(regular["depth_mm"], 0),
        F
    ]

    if len(zero) < 2:
        raise ValueError("零深度记录不足")

    baseline = zero.mean().to_numpy(dtype=float)

    threshold = np.maximum(
        6 * zero.std(ddof=1).to_numpy(dtype=float),
        1.0
    )

    def filter_contact(df):
        delta = (
            df[F].to_numpy(dtype=float) - baseline
        )

        mask = (delta > threshold).any(axis=1)
        mask &= df["depth_mm"].to_numpy() > 0

        return df.loc[mask].copy().reset_index(drop=True)

    base = filter_contact(regular)
    added = filter_contact(extra)
    val = filter_contact(splits["validation"])

    augmented = pd.concat(
        [base, added],
        ignore_index=True
    )

    print("\n接触筛选结果：")
    print(f"Original train: {len(regular)} -> {len(base)}")
    print(f"New data:       {len(extra)} -> {len(added)}")
    print(f"Augmented:      {len(augmented)}")
    print(
        f"Validation:     {len(splits['validation'])}"
        f" -> {len(val)}"
    )

    # 检查是否与 v03 使用相同数据
    expected = (1049, 814, 361)
    actual = (len(base), len(added), len(val))

    if actual != expected:
        raise ValueError(
            f"筛选数量与 v03 不一致："
            f"实际 {actual}，预期 {expected}。"
            "请先检查数据和位置划分。"
        )

    # --------------------------------------------------------
    # 4. 复用 v03 标准化方式
    # --------------------------------------------------------

    # 注意：两个 scaler 只在原训练集 base 上拟合
    sx = StandardScaler().fit(
        base[F].to_numpy() - baseline
    )

    sy = StandardScaler().fit(
        base[Y].to_numpy()
    )

    X_train = sx.transform(
        augmented[F].to_numpy() - baseline
    )

    Y_train = sy.transform(
        augmented[Y].to_numpy()
    )

    X_val = sx.transform(
        val[F].to_numpy() - baseline
    )

    Y_val = sy.transform(
        val[Y].to_numpy()
    )

    truth = val[Y].to_numpy(dtype=float)

    print("\n标准化完成：")
    print("X_train:", X_train.shape)
    print("Y_train:", Y_train.shape)
    print("X_val:", X_val.shape)
    print("Y_val:", Y_val.shape)

    # --------------------------------------------------------
    # 5. KNN 参数搜索
    # --------------------------------------------------------

    results = []

    best_score = float("inf")
    best_model = None
    best_prediction = None
    best_result = None

    print("\n开始 KNN 参数搜索")
    print("-" * 60)

    for index, params in enumerate(GRID, start=1):

        model = KNeighborsRegressor(
            n_neighbors=params["n_neighbors"],
            weights=params["weights"],
            metric="euclidean",
            n_jobs=1
        )

        # 训练计时
        t0 = time.perf_counter()

        model.fit(X_train, Y_train)

        fit_seconds = time.perf_counter() - t0

        # 预测计时
        t0 = time.perf_counter()

        prediction_normalized = model.predict(X_val)

        predict_seconds = time.perf_counter() - t0

        # 与 v03 完全相同的联合验证损失
        xy_loss = np.mean(
            (
                prediction_normalized[:, :2]
                - Y_val[:, :2]
            ) ** 2
        )

        depth_loss = np.mean(
            (
                prediction_normalized[:, 2]
                - Y_val[:, 2]
            ) ** 2
        )

        joint_loss = (
            xy_loss + DEPTH_WEIGHT * depth_loss
        )

        # 恢复为毫米
        prediction = sy.inverse_transform(
            prediction_normalized
        )

        metrics, errors, square_distance, ring = (
            validation_metrics(
                val,
                truth,
                prediction,
                len(splits["validation"])
            )
        )

        result = {
            **params,
            "metric": "euclidean",
            "validation_joint_loss": float(joint_loss),
            **metrics,
            "train_samples": len(augmented),
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds
        }

        results.append(result)

        print(
            f"[{index:02d}/{len(GRID)}] "
            f"k={params['n_neighbors']:2d} "
            f"weights={params['weights']:8s} "
            f"loss={joint_loss:.5f} "
            f"XY={metrics['xy_mean_mm']:.3f} mm "
            f"P95={metrics['xy_p95_mm']:.3f} mm "
            f"depth={metrics['depth_mae_mm']:.3f} mm",
            flush=True
        )

        # 按标准化联合验证损失选择模型
        if joint_loss < best_score:

            best_score = joint_loss
            best_model = model
            best_prediction = prediction.copy()
            best_result = result.copy()

    # --------------------------------------------------------
    # 6. 保存结果
    # --------------------------------------------------------

    output_root = ROOT / "outputs" / "regressors_v04"

    output = output_root / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    output.mkdir(parents=True, exist_ok=False)

    # 全部参数搜索结果
    grid_df = pd.DataFrame(results).sort_values(
        "validation_joint_loss"
    )

    grid_df.to_csv(
        output / "knn_grid_search.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 最佳模型逐条验证预测
    detail = val[
        ["source_file", "source_row", *Y]
    ].copy()

    detail[
        ["pred_x_mm", "pred_y_mm", "pred_depth_mm"]
    ] = best_prediction

    detail["xy_error_mm"] = np.linalg.norm(
        best_prediction[:, :2] - truth[:, :2],
        axis=1
    )

    detail["depth_abs_error_mm"] = np.abs(
        best_prediction[:, 2] - truth[:, 2]
    )

    detail["square_distance_mm"] = np.max(
        np.abs(truth[:, :2]), axis=1
    )

    detail["ring_4.8_7.2"] = (
        (detail["square_distance_mm"] > 4.8)
        & (detail["square_distance_mm"] <= 7.2)
    )

    detail.to_csv(
        output / "knn_validation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 保存模型及完整预处理参数
    bundle = {
        "version": "knn_regressor_v04",
        "model": best_model,
        "baseline": baseline,
        "signal_threshold": threshold,
        "input_scaler": sx,
        "target_scaler": sy,
        "feature_cols": F,
        "target_cols": Y,
        "best_parameters": {
            "n_neighbors": best_result["n_neighbors"],
            "weights": best_result["weights"],
            "metric": "euclidean"
        }
    }

    joblib.dump(
        bundle,
        output / "knn_model.joblib",
        compress=3
    )

    # 最佳参数
    best_parameters = {
        "parameters": bundle["best_parameters"],
        "validation_joint_loss": best_score,
        "selection_metric": (
            "standardized_xy_mse + standardized_depth_mse"
        )
    }

    (output / "best_parameters.json").write_text(
        json.dumps(
            best_parameters,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # 与 v03 MLP 增强组进行汇总对照
    knn_summary = {
        "model": "KNN",
        **best_result
    }

    mlp_summary = {
        "model": "MLP_v03_augmented_3_seed_mean",
        **MLP_REFERENCE
    }

    comparison = pd.DataFrame([
        knn_summary,
        mlp_summary
    ])

    comparison.to_csv(
        output / "comparison_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 实验配置与数据哈希
    data_hashes = {
        f"points{i}.csv": sha256(
            DATA / f"points{i}.csv"
        )
        for i in range(1, 8)
    }

    config = {
        "experiment": "knn_regression_v04",
        "training_samples": len(augmented),
        "original_training_samples": len(base),
        "new_training_samples": len(added),
        "validation_samples": len(val),
        "validation_raw_samples": len(splits["validation"]),
        "validation_retention": len(val) / len(splits["validation"]),
        "test_evaluated": False,
        "depth_weight": DEPTH_WEIGHT,
        "input_features": F,
        "target_columns": Y,
        "scaler_fit_on": "filtered_original_training_only",
        "baseline": baseline.tolist(),
        "threshold": threshold.tolist(),
        "grid": GRID,
        "best_parameters": bundle["best_parameters"],
        "best_validation_joint_loss": best_score,
        "v01_checkpoint": str(reference_path),
        "v01_checkpoint_sha256": sha256(reference_path),
        "data_sha256": data_hashes,
        "mlp_v03_augmented_reference": MLP_REFERENCE,
        "split_positions": {
            name: frame[XY].drop_duplicates().values.tolist()
            for name, frame in splits.items()
        }
    }

    (output / "config.json").write_text(
        json.dumps(
            config,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 7. 输出最终报告
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("KNN 最佳模型")
    print("=" * 60)

    print("最佳参数：", bundle["best_parameters"])
    print(f"联合验证损失：{best_score:.6f}")

    print("\n主要定位指标：")

    for key in [
        "xy_mean_mm",
        "xy_median_mm",
        "xy_p95_mm",
        "xy_rmse_mm",
        "within_1mm_pct",
        "within_2mm_pct",
        "position_equal_mean_mm",
        "ring_4.8_7.2_mean_mm",
        "depth_mae_mm",
        "depth_rmse_mm"
    ]:
        print(f"{key}: {best_result[key]:.4f}")

    print("\n模型选择耗时：")
    print(f"训练：{best_result['fit_seconds']:.4f} s")
    print(f"预测：{best_result['predict_seconds']:.4f} s")

    print("\nMLP 与 KNN 对照：")
    print(
        comparison[
            [
                "model",
                "xy_mean_mm",
                "xy_p95_mm",
                "depth_mae_mm",
                "position_equal_mean_mm",
                "ring_4.8_7.2_mean_mm"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n全部文件保存至：")
    print(output)

    print("\n测试集没有参与本轮实验。")


if __name__ == "__main__":
    main()
