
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
from sklearn.kernel_ridge import KernelRidge

import train_multitask_v02 as old


# ============================================================
# RBF-KRR 对照实验 v05
# 九路触觉输入 -> dx, dy, depth
# 训练数据：增强训练集1863条
# 验证数据：361条
# 不使用测试集
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

F = old.FEATURES
Y = old.TARGETS
XY = old.XY

DEPTH_WEIGHT = 1.0

ALPHAS = [0.001, 0.01, 0.1, 1.0]
GAMMAS = [0.01, 0.1, 1.0]

GRID = [
    {"alpha": a, "gamma": g}
    for a in ALPHAS
    for g in GAMMAS
]

MLP_REFERENCE = {
    "xy_mean_mm": 1.528,
    "xy_median_mm": np.nan,
    "xy_p95_mm": 3.454,
    "xy_rmse_mm": np.nan,
    "within_1mm_pct": np.nan,
    "within_2mm_pct": 76.27,
    "depth_mae_mm": 0.245,
    "depth_rmse_mm": np.nan,
    "position_equal_mean_mm": 1.524,
    "ring_4.8_7.2_mean_mm": 1.310
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)
    return h.hexdigest()


def read_data(number):
    path = DATA / f"points{number}.csv"
    df = pd.read_csv(path)

    values = df[F + Y].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{path.name}: 存在缺失或非有限值"
        )

    if "quality" in df:
        if not df["quality"].eq("valid").all():
            raise ValueError(
                f"{path.name}: 存在非valid记录"
            )

    df["source_file"] = path.name
    df["source_row"] = np.arange(len(df))

    return df


def position_keys(df):
    return set(
        df[XY].round(4).itertuples(
            index=False, name=None
        )
    )


def load_knn_reference():

    root = ROOT / "outputs" / "regressors_v04"

    if not root.exists():
        return None, None

    runs = [
        p for p in root.glob("run_*")
        if (p / "comparison_summary.csv").is_file()
    ]

    if not runs:
        return None, None

    run = max(
        runs,
        key=lambda p: p.stat().st_mtime
    )

    df = pd.read_csv(
        run / "comparison_summary.csv"
    )

    selected = df[df["model"] == "KNN"]

    if selected.empty:
        return None, run

    return selected.iloc[0].to_dict(), run


def calculate_metrics(frame, truth, prediction, raw_count):

    errors = np.linalg.norm(
        prediction[:, :2] - truth[:, :2],
        axis=1
    )

    report = old.physical_metrics(
        truth, prediction
    )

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

    square_distance = np.max(
        np.abs(truth[:, :2]),
        axis=1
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

        "position_equal_mean_mm": float(
            position_equal
        ),

        "ring_4.8_7.2_mean_mm": float(
            errors[ring].mean()
        ) if ring.any() else np.nan,

        "retained_samples": len(frame),

        "raw_validation_samples": raw_count,

        "retention_ratio": (
            len(frame) / raw_count
        ),

        "positions": len(
            old.position_set(frame)
        )
    })

    return report, errors, square_distance, ring


def main():

    print("=" * 65)
    print("RBF-KRR 传统回归模型实验 v05")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. 读取数据
    # --------------------------------------------------------

    regular = pd.concat(
        [read_data(i) for i in range(1, 6)],
        ignore_index=True
    )

    random_data = read_data(6)
    extra = read_data(7)

    print("Original train:", len(regular))
    print("Random pool:   ", len(random_data))
    print("New data:      ", len(extra))

    # --------------------------------------------------------
    # 2. 复用v01的位置划分
    # --------------------------------------------------------

    reference_path = (
        ROOT / "outputs" / "tactile_mlp_v01.pt"
    )

    if not reference_path.is_file():
        raise FileNotFoundError(
            f"找不到v01模型：{reference_path}"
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

    overlap = (
        position_keys(extra)
        & position_keys(random_data)
    )

    if overlap:
        raise ValueError(
            f"新增数据与留出位置重叠：{sorted(overlap)}"
        )

    # --------------------------------------------------------
    # 3. 复用v03接触筛选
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
            df[F].to_numpy(dtype=float)
            - baseline
        )

        mask = (delta > threshold).any(axis=1)
        mask &= df["depth_mm"].to_numpy() > 0

        return (
            df.loc[mask]
            .copy()
            .reset_index(drop=True)
        )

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

    expected = (1049, 814, 361)
    actual = (
        len(base),
        len(added),
        len(val)
    )

    if actual != expected:
        raise ValueError(
            f"数据数量不一致：{actual}，预期{expected}"
        )

    # --------------------------------------------------------
    # 4. 复用v03标准化
    # --------------------------------------------------------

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
    # 5. RBF-KRR参数搜索
    # --------------------------------------------------------

    results = []

    best_score = float("inf")
    best_model = None
    best_prediction = None
    best_result = None

    print("\n开始RBF-KRR参数搜索")
    print("-" * 65)

    for index, params in enumerate(GRID, start=1):

        alpha = params["alpha"]
        gamma = params["gamma"]

        model = KernelRidge(
            alpha=alpha,
            kernel="rbf",
            gamma=gamma
        )

        # 训练耗时
        t0 = time.perf_counter()

        model.fit(
            X_train,
            Y_train
        )

        fit_seconds = (
            time.perf_counter() - t0
        )

        # 预测耗时
        t0 = time.perf_counter()

        prediction_normalized = model.predict(
            X_val
        )

        predict_seconds = (
            time.perf_counter() - t0
        )

        # 标准化联合损失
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
            xy_loss
            + DEPTH_WEIGHT * depth_loss
        )

        # 恢复毫米单位
        prediction = sy.inverse_transform(
            prediction_normalized
        )

        metrics, errors, square_distance, ring = (
            calculate_metrics(
                val,
                truth,
                prediction,
                len(splits["validation"])
            )
        )

        result = {
            "alpha": alpha,
            "gamma": gamma,
            "kernel": "rbf",
            "validation_joint_loss": float(joint_loss),
            **metrics,
            "train_samples": len(augmented),
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds
        }

        results.append(result)

        print(
            f"[{index:02d}/{len(GRID)}] "
            f"alpha={alpha:<7g} "
            f"gamma={gamma:<5g} "
            f"loss={joint_loss:.6f} "
            f"XY={metrics['xy_mean_mm']:.3f} mm "
            f"P95={metrics['xy_p95_mm']:.3f} mm "
            f"depth={metrics['depth_mae_mm']:.3f} mm",
            flush=True
        )

        if joint_loss < best_score:

            best_score = joint_loss
            best_model = model
            best_prediction = prediction.copy()
            best_result = result.copy()

    # --------------------------------------------------------
    # 6. 创建独立结果目录
    # --------------------------------------------------------

    output_root = (
        ROOT / "outputs" / "regressors_v05"
    )

    output = output_root / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    # --------------------------------------------------------
    # 7. 保存全部参数结果
    # --------------------------------------------------------

    grid_df = pd.DataFrame(results).sort_values(
        "validation_joint_loss"
    )

    grid_df.to_csv(
        output / "krr_grid_search.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 8. 保存最佳模型的逐条预测
    # --------------------------------------------------------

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
        np.abs(truth[:, :2]),
        axis=1
    )

    detail["ring_4.8_7.2"] = (
        (detail["square_distance_mm"] > 4.8)
        & (detail["square_distance_mm"] <= 7.2)
    )

    detail.to_csv(
        output / "krr_validation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 9. 保存模型及预处理器
    # --------------------------------------------------------

    bundle = {
        "version": "rbf_krr_v05",
        "model": best_model,
        "baseline": baseline,
        "signal_threshold": threshold,
        "input_scaler": sx,
        "target_scaler": sy,
        "feature_cols": F,
        "target_cols": Y,
        "best_parameters": {
            "alpha": best_result["alpha"],
            "gamma": best_result["gamma"],
            "kernel": "rbf"
        }
    }

    joblib.dump(
        bundle,
        output / "rbf_krr_model.joblib",
        compress=3
    )

    # 保存最佳参数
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

    # --------------------------------------------------------
    # 10. 读取KNN结果并与MLP比较
    # --------------------------------------------------------

    knn_reference, knn_run = load_knn_reference()

    comparison_rows = []

    comparison_rows.append({
        "model": "RBF-KRR",
        **best_result
    })

    if knn_reference is not None:

        knn_metrics = {
            key: knn_reference.get(key, np.nan)
            for key in [
                "xy_mean_mm",
                "xy_median_mm",
                "xy_p95_mm",
                "xy_rmse_mm",
                "within_1mm_pct",
                "within_2mm_pct",
                "depth_mae_mm",
                "depth_rmse_mm",
                "position_equal_mean_mm",
                "ring_4.8_7.2_mean_mm"
            ]
        }

        comparison_rows.append({
            "model": "KNN_v04",
            **knn_metrics
        })

    comparison_rows.append({
        "model": "MLP_v03_augmented",
        **MLP_REFERENCE
    })

    comparison = pd.DataFrame(comparison_rows)

    comparison.to_csv(
        output / "comparison_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 11. 保存实验配置和数据哈希
    # --------------------------------------------------------

    data_hashes = {
        f"points{i}.csv": sha256(
            DATA / f"points{i}.csv"
        )
        for i in range(1, 8)
    }

    config = {
        "experiment": "rbf_krr_v05",
        "training_samples": len(augmented),
        "original_training_samples": len(base),
        "new_training_samples": len(added),
        "validation_samples": len(val),
        "validation_raw_samples": len(splits["validation"]),
        "validation_retention": (
            len(val) / len(splits["validation"])
        ),
        "test_evaluated": False,
        "depth_weight": DEPTH_WEIGHT,
        "input_features": F,
        "target_columns": Y,
        "scaler_fit_on": "filtered_original_training_only",
        "baseline": baseline.tolist(),
        "threshold": threshold.tolist(),
        "alphas": ALPHAS,
        "gammas": GAMMAS,
        "grid": GRID,
        "best_parameters": bundle["best_parameters"],
        "best_validation_joint_loss": best_score,
        "v01_checkpoint": str(reference_path),
        "v01_checkpoint_sha256": sha256(reference_path),
        "data_sha256": data_hashes,
        "knn_reference_run": (
            str(knn_run) if knn_run is not None else None
        ),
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
    # 12. 输出报告
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("RBF-KRR 最佳模型")
    print("=" * 65)

    print("最佳参数：", bundle["best_parameters"])
    print(f"联合验证损失：{best_score:.6f}")

    print("\n定位与深度指标：")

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
        print(
            f"{key}: {best_result[key]:.4f}"
        )

    print("\n训练与预测耗时：")
    print(
        f"训练：{best_result['fit_seconds']:.4f} s"
    )
    print(
        f"预测：{best_result['predict_seconds']:.4f} s"
    )

    print("\nKNN / RBF-KRR / MLP 对照：")

    columns = [
        "model",
        "xy_mean_mm",
        "xy_p95_mm",
        "within_2mm_pct",
        "depth_mae_mm",
        "position_equal_mean_mm",
        "ring_4.8_7.2_mean_mm"
    ]

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n全部结果保存至：")
    print(output)

    print("\n测试集没有参与本轮实验。")


if __name__ == "__main__":
    main()
