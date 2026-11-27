
from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil
import time

import numpy as np
import pandas as pd
import torch
import joblib

from sklearn.preprocessing import StandardScaler

import train_multitask_v02 as old


# ============================================================
# 最终模型评价 v07
#
# 只加载已训练模型，不重新训练、不调参。
# 四种模型使用完全相同的原留出测试记录。
#
# MLP: v03 augmented, seeds 42/43/44
# KNN: k=21, distance
# KRR: alpha=0.01, gamma=0.1
# SVR: C=100, gamma=0.1, epsilon=0.05
#
# 注意：该测试位置池曾被 v01 查看，不是全新盲测。
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

F = old.FEATURES
Y = old.TARGETS
XY = old.XY

EXPECTED = {
    "base": 1049,
    "added": 814,
    "augmented": 1863,
    "validation": 361,
    "test_raw": 1500,
    "test_retained": 1079,
    "test_positions": 150
}

FROZEN_PARAMS = {
    "KNN": {
        "n_neighbors": 21,
        "weights": "distance",
        "metric": "euclidean"
    },
    "RBF-KRR": {
        "alpha": 0.01,
        "gamma": 0.1,
        "kernel": "rbf"
    },
    "RBF-SVR": {
        "C": 100,
        "gamma": 0.1,
        "epsilon_standardized": 0.05,
        "kernel": "rbf"
    }
}

METRIC_COLUMNS = [
    "xy_mean_mm",
    "xy_median_mm",
    "xy_p95_mm",
    "xy_rmse_mm",
    "within_1mm_pct",
    "within_2mm_pct",
    "position_equal_mean_mm",
    "ring_4.8_7.2_mean_mm",
    "depth_mae_mm",
    "depth_rmse_mm",
    "depth_p95_mm"
]


# ------------------------------------------------------------
# 基础工具
# ------------------------------------------------------------

def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, Path):
        return str(obj)

    return str(obj)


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


def canonical_positions(values):

    return set(
        tuple(round(float(x), 4) for x in row)
        for row in values
    )


def check_array(name, actual, expected):

    if not np.allclose(
        np.asarray(actual, dtype=float),
        np.asarray(expected, dtype=float),
        rtol=1e-7,
        atol=1e-8
    ):
        raise ValueError(
            f"{name} 与本轮固定预处理参数不一致，停止评价。"
        )


def latest_run(folder, required_files):

    root = ROOT / "outputs" / folder

    if not root.is_dir():
        raise FileNotFoundError(
            f"找不到历史结果目录：{root}"
        )

    candidates = []

    for path in root.glob("run_*"):

        if all(
            (path / name).is_file()
            for name in required_files
        ):
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"{root} 中没有完整的历史实验结果。"
        )

    return max(
        candidates,
        key=lambda p: p.stat().st_mtime
    )


# ------------------------------------------------------------
# 历史模型结果检查
# ------------------------------------------------------------

def verify_data_hashes(run, current_hashes):

    config_path = run / "config.json"

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    saved_hashes = config.get("data_sha256")

    if saved_hashes is None:
        raise ValueError(
            f"{run} 缺少数据哈希，不能确认模型训练数据一致。"
        )

    if saved_hashes != current_hashes:
        raise ValueError(
            f"{run} 的数据哈希与当前数据不一致。"
            "请检查是否修改过 CSV。"
        )

    if config.get("test_evaluated", False):
        raise ValueError(
            f"{run} 的实验配置显示测试集曾参与评价。"
        )

    if config.get("training_samples") != EXPECTED["augmented"]:
        raise ValueError(
            f"{run} 的训练样本数量不正确。"
        )

    return config


def check_scaler_bundle(bundle, baseline, threshold, sx, sy):

    check_array(
        "baseline",
        bundle["baseline"],
        baseline
    )

    check_array(
        "signal_threshold",
        bundle["signal_threshold"],
        threshold
    )

    check_array(
        "input scaler mean",
        bundle["input_scaler"].mean_,
        sx.mean_
    )

    check_array(
        "input scaler scale",
        bundle["input_scaler"].scale_,
        sx.scale_
    )

    check_array(
        "target scaler mean",
        bundle["target_scaler"].mean_,
        sy.mean_
    )

    check_array(
        "target scaler scale",
        bundle["target_scaler"].scale_,
        sy.scale_
    )

    if bundle["feature_cols"] != F:
        raise ValueError("模型输入字段不一致。")

    if bundle["target_cols"] != Y:
        raise ValueError("模型输出字段不一致。")


def check_mlp_checkpoint(saved, baseline, threshold, sx, sy, splits):

    check_array(
        "MLP baseline",
        saved["baseline"],
        baseline
    )

    check_array(
        "MLP threshold",
        saved["signal_threshold"],
        threshold
    )

    check_array(
        "MLP input mean",
        saved["input_mean"],
        sx.mean_
    )

    check_array(
        "MLP input scale",
        saved["input_scale"],
        sx.scale_
    )

    check_array(
        "MLP target mean",
        saved["target_mean"],
        sy.mean_
    )

    check_array(
        "MLP target scale",
        saved["target_scale"],
        sy.scale_
    )

    if saved["feature_cols"] != F:
        raise ValueError("MLP输入字段不一致。")

    if saved["target_cols"] != Y:
        raise ValueError("MLP输出字段不一致。")

    # 验证MLP保存的位置名单与v01一致
    stored = saved.get("split_positions", {})

    for name in ["validation", "test"]:

        if name not in stored:
            raise ValueError(
                f"MLP checkpoint 缺少{name}位置名单。"
            )

        actual = canonical_positions(stored[name])

        expected = canonical_positions(
            splits[name][XY].drop_duplicates().values
        )

        if actual != expected:
            raise ValueError(
                f"MLP checkpoint 的{name}位置名单不一致。"
            )


# ------------------------------------------------------------
# 数据指标
# ------------------------------------------------------------

def calculate_metrics(frame, truth, prediction, raw_count):

    xy_error = np.linalg.norm(
        prediction[:, :2] - truth[:, :2],
        axis=1
    )

    depth_error = np.abs(
        prediction[:, 2] - truth[:, 2]
    )

    report = old.physical_metrics(
        truth,
        prediction
    )

    position_df = pd.DataFrame({
        XY[0]: truth[:, 0],
        XY[1]: truth[:, 1],
        "xy_error_mm": xy_error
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
            100 * np.mean(xy_error <= 1)
        ),

        "within_2mm_pct": float(
            100 * np.mean(xy_error <= 2)
        ),

        "position_equal_mean_mm": float(
            position_equal
        ),

        "ring_4.8_7.2_mean_mm": float(
            xy_error[ring].mean()
        ) if ring.any() else float("nan"),

        "retained_samples": len(frame),

        "raw_samples": raw_count,

        "retention_ratio": (
            len(frame) / raw_count
        ),

        "positions": len(old.position_set(frame)),

        "ring_samples": int(ring.sum()),

        "ring_positions": len(
            old.position_set(
                frame.loc[ring]
            )
        )
    })

    return report, xy_error, depth_error, square_distance, ring


def make_prediction_frame(frame, prediction, model_name, seed=None):

    result = frame[
        ["source_file", "source_row", *Y]
    ].copy()

    result[
        ["pred_x_mm", "pred_y_mm", "pred_depth_mm"]
    ] = prediction

    truth = frame[Y].to_numpy(dtype=float)

    result["xy_error_mm"] = np.linalg.norm(
        prediction[:, :2] - truth[:, :2],
        axis=1
    )

    result["depth_abs_error_mm"] = np.abs(
        prediction[:, 2] - truth[:, 2]
    )

    result["square_distance_mm"] = np.max(
        np.abs(truth[:, :2]),
        axis=1
    )

    result["ring_4.8_7.2"] = (
        (result["square_distance_mm"] > 4.8)
        & (result["square_distance_mm"] <= 7.2)
    )

    result["model"] = model_name
    result["seed"] = seed

    return result


# ------------------------------------------------------------
# 历史拟合时间：从已保存的参数搜索记录读取
# 不重新训练
# ------------------------------------------------------------

def historical_fit_time(run, grid_file, selector):

    path = run / grid_file

    if not path.is_file():
        return float("nan")

    df = pd.read_csv(path)

    mask = np.ones(len(df), dtype=bool)

    for key, value in selector.items():

        if key not in df.columns:
            return float("nan")

        if isinstance(value, str):
            mask &= df[key].astype(str).eq(value).to_numpy()
        else:
            mask &= np.isclose(
                pd.to_numeric(df[key]).to_numpy(),
                float(value)
            )

    matched = df.loc[mask]

    if matched.empty or "fit_seconds" not in matched:
        return float("nan")

    return float(matched.iloc[0]["fit_seconds"])


# ------------------------------------------------------------
# 主流程
# ------------------------------------------------------------

def main():

    torch.set_num_threads(1)

    print("=" * 68)
    print("四种模型最终评价 v07")
    print("冻结参数；不重新训练；不使用测试集调参")
    print("=" * 68)

    # --------------------------------------------------------
    # 1. 读取原始数据
    # --------------------------------------------------------

    regular = pd.concat(
        [read_data(i) for i in range(1, 6)],
        ignore_index=True
    )

    random_data = read_data(6)
    extra = read_data(7)

    data_hashes = {
        f"points{i}.csv": sha256(
            DATA / f"points{i}.csv"
        )
        for i in range(1, 8)
    }

    print("Original train:", len(regular))
    print("Random pool:   ", len(random_data))
    print("New data:      ", len(extra))

    # --------------------------------------------------------
    # 2. 复用v01位置划分
    # --------------------------------------------------------

    v01_path = (
        ROOT / "outputs" / "tactile_mlp_v01.pt"
    )

    if not v01_path.is_file():
        raise FileNotFoundError(v01_path)

    v01 = torch.load(
        v01_path,
        map_location="cpu",
        weights_only=True
    )

    splits = old.get_splits(
        regular,
        random_data,
        v01
    )

    overlap = (
        position_keys(extra)
        & position_keys(random_data)
    )

    if overlap:
        raise ValueError(
            "新增训练数据与原验证/测试位置发生重叠。"
        )

    # --------------------------------------------------------
    # 3. 固定基线与接触筛选
    # --------------------------------------------------------

    zero = regular.loc[
        np.isclose(regular["depth_mm"], 0),
        F
    ]

    if len(zero) < 2:
        raise ValueError("零深度记录不足。")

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
    test = filter_contact(splits["test"])

    augmented = pd.concat(
        [base, added],
        ignore_index=True
    )

    print("\n接触筛选结果：")
    print(f"Original train: {len(regular)} -> {len(base)}")
    print(f"New data:       {len(extra)} -> {len(added)}")
    print(f"Augmented:      {len(augmented)}")
    print(f"Validation:     {len(splits['validation'])} -> {len(val)}")
    print(f"Test:           {len(splits['test'])} -> {len(test)}")

    actual = {
        "base": len(base),
        "added": len(added),
        "augmented": len(augmented),
        "validation": len(val),
        "test_raw": len(splits["test"]),
        "test_retained": len(test),
        "test_positions": len(old.position_set(test))
    }

    for key, expected in EXPECTED.items():

        if actual[key] != expected:
            raise ValueError(
                f"{key}数量不一致：实际{actual[key]}，"
                f"预期{expected}。停止评价。"
            )

    # 确保测试位置没有进入训练集
    train_positions = (
        position_keys(base) | position_keys(added)
    )

    val_positions = position_keys(val)
    test_positions = position_keys(test)

    if train_positions & val_positions:
        raise ValueError("训练与验证位置重叠。")

    if train_positions & test_positions:
        raise ValueError("训练与测试位置重叠。")

    if val_positions & test_positions:
        raise ValueError("验证与测试位置重叠。")

    # --------------------------------------------------------
    # 4. 只使用原训练集拟合预处理器
    # 用于核验历史模型的预处理参数
    # --------------------------------------------------------

    sx = StandardScaler().fit(
        base[F].to_numpy() - baseline
    )

    sy = StandardScaler().fit(
        base[Y].to_numpy()
    )

    X_test = sx.transform(
        test[F].to_numpy() - baseline
    )

    truth = test[Y].to_numpy(dtype=float)

    print("\n测试集预处理完成：")
    print("X_test:", X_test.shape)
    print("Y_test:", truth.shape)
    print("测试位置数:", len(test_positions))

    # --------------------------------------------------------
    # 5. 找到此前冻结的模型文件
    # --------------------------------------------------------

    knn_run = latest_run(
        "regressors_v04",
        ["knn_model.joblib", "knn_grid_search.csv", "config.json"]
    )

    krr_run = latest_run(
        "regressors_v05",
        ["rbf_krr_model.joblib", "krr_grid_search.csv", "config.json"]
    )

    svr_run = latest_run(
        "regressors_v06",
        ["rbf_svr_model.joblib", "svr_grid_search.csv", "config.json"]
    )

    mlp_run = latest_run(
        "multitask_v03",
        [
            "augmented_seed42.pt",
            "augmented_seed43.pt",
            "augmented_seed44.pt",
            "config.json"
        ]
    )

    print("\n模型来源：")
    print("KNN:", knn_run)
    print("KRR:", krr_run)
    print("SVR:", svr_run)
    print("MLP:", mlp_run)

    # 检查历史模型训练数据哈希
    for run in [knn_run, krr_run, svr_run]:
        verify_data_hashes(run, data_hashes)

    # 检查v03配置
    mlp_config = json.loads(
        (mlp_run / "config.json").read_text(
            encoding="utf-8"
        )
    )

    if mlp_config.get("validation_retained") != 361:
        raise ValueError("MLP验证记录数量不一致。")

    if mlp_config.get("new_retained") != 814:
        raise ValueError("MLP新增训练记录数量不一致。")

    # --------------------------------------------------------
    # 6. 加载传统模型并检查固定参数
    # --------------------------------------------------------

    model_specs = [
        {
            "name": "KNN",
            "run": knn_run,
            "artifact": "knn_model.joblib",
            "grid": "knn_grid_search.csv",
            "expected": FROZEN_PARAMS["KNN"]
        },
        {
            "name": "RBF-KRR",
            "run": krr_run,
            "artifact": "rbf_krr_model.joblib",
            "grid": "krr_grid_search.csv",
            "expected": FROZEN_PARAMS["RBF-KRR"]
        },
        {
            "name": "RBF-SVR",
            "run": svr_run,
            "artifact": "rbf_svr_model.joblib",
            "grid": "svr_grid_search.csv",
            "expected": FROZEN_PARAMS["RBF-SVR"]
        }
    ]

    loaded_models = []

    for spec in model_specs:

        print(f"\n加载 {spec['name']} ...")

        t0 = time.perf_counter()

        bundle = joblib.load(
            spec["run"] / spec["artifact"]
        )

        load_seconds = time.perf_counter() - t0

        check_scaler_bundle(
            bundle,
            baseline,
            threshold,
            sx,
            sy
        )

        if bundle["best_parameters"] != spec["expected"]:
            raise ValueError(
                f"{spec['name']} 保存的最佳参数与冻结参数不一致。"
            )

        config_path = spec["run"] / "config.json"
        config = json.loads(
            config_path.read_text(encoding="utf-8")
        )

        if config["best_parameters"] != spec["expected"]:
            raise ValueError(
                f"{spec['name']} 配置文件参数不一致。"
            )

        selector = {
            k: v for k, v in spec["expected"].items()
            if k in pd.read_csv(
                spec["run"] / spec["grid"]
            ).columns
        }

        fit_seconds = historical_fit_time(
            spec["run"],
            spec["grid"],
            selector
        )

        loaded_models.append({
            **spec,
            "bundle": bundle,
            "model": bundle["model"],
            "load_seconds": load_seconds,
            "historical_fit_seconds": fit_seconds
        })

        print("参数核验通过：", spec["expected"])

    # --------------------------------------------------------
    # 7. 创建独立输出目录
    # --------------------------------------------------------

    output_root = (
        ROOT / "outputs" / "evaluation_v07"
    )

    output = output_root / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )

    prediction_dir = output / "predictions"
    model_dir = output / "models"

    prediction_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    # --------------------------------------------------------
    # 8. 评价KNN、KRR、SVR
    # --------------------------------------------------------

    summary_rows = []
    all_predictions = []
    prediction_records = []

    for item in loaded_models:

        name = item["name"]
        model = item["model"]

        print(f"\n评价 {name} ...")

        t0 = time.perf_counter()

        normalized = model.predict(X_test)

        prediction_seconds = (
            time.perf_counter() - t0
        )

        prediction = sy.inverse_transform(
            normalized
        )

        if not np.isfinite(prediction).all():
            raise ValueError(
                f"{name} 出现非有限预测值。"
            )

        metrics, _, _, _, _ = calculate_metrics(
            test,
            truth,
            prediction,
            len(splits["test"])
        )

        detail = make_prediction_frame(
            test,
            prediction,
            name
        )

        detail.to_csv(
            prediction_dir / f"{name}_test.csv",
            index=False,
            encoding="utf-8-sig"
        )

        all_predictions.append(detail)

        summary_rows.append({
            "model": name,
            "seed": np.nan,
            **metrics,
            "historical_fit_seconds": item["historical_fit_seconds"],
            "artifact_load_seconds": item["load_seconds"],
            "test_inference_seconds": prediction_seconds,
            "parameters": json.dumps(
                item["expected"],
                ensure_ascii=False
            )
        })

        # 复制冻结模型，保证v07结果可独立追溯
        shutil.copy2(
            item["run"] / item["artifact"],
            model_dir / item["artifact"]
        )

        prediction_records.append({
            "model": name,
            "seed": None,
            "prediction": prediction,
            "detail": detail
        })

        print(
            f"{name}: XY={metrics['xy_mean_mm']:.4f} mm, "
            f"P95={metrics['xy_p95_mm']:.4f} mm, "
            f"Depth MAE={metrics['depth_mae_mm']:.4f} mm"
        )

    # --------------------------------------------------------
    # 9. 评价MLP三个固定种子
    # --------------------------------------------------------

    mlp_metric_rows = []

    for seed in [42, 43, 44]:

        name = f"MLP_seed{seed}"
        path = mlp_run / f"augmented_seed{seed}.pt"

        print(f"\n加载 {name} ...")

        t0 = time.perf_counter()

        saved, model = old.load_predictor(path)

        load_seconds = time.perf_counter() - t0

        if saved.get("seed") != seed:
            raise ValueError(
                f"{name} checkpoint seed字段不正确。"
            )

        check_mlp_checkpoint(
            saved,
            baseline,
            threshold,
            sx,
            sy,
            splits
        )

        # 使用v02原预测函数，保持与训练时完全一致的输入变换
        t0 = time.perf_counter()

        prediction, mask = old.predict_raw(
            saved,
            model,
            test[F].to_numpy(dtype=float)
        )

        prediction_seconds = (
            time.perf_counter() - t0
        )

        if not mask.all():
            raise ValueError(
                f"{name} 的部分测试记录没有通过信号门槛。"
            )

        if not np.isfinite(prediction).all():
            raise ValueError(
                f"{name} 出现非有限预测值。"
            )

        metrics, _, _, _, _ = calculate_metrics(
            test,
            truth,
            prediction,
            len(splits["test"])
        )

        detail = make_prediction_frame(
            test,
            prediction,
            name,
            seed
        )

        detail.to_csv(
            prediction_dir / f"{name}_test.csv",
            index=False,
            encoding="utf-8-sig"
        )

        all_predictions.append(detail)

        row = {
            "model": name,
            "seed": seed,
            **metrics,
            "historical_fit_seconds": np.nan,
            "artifact_load_seconds": load_seconds,
            "test_inference_seconds": prediction_seconds,
            "parameters": json.dumps({
                "seed": seed,
                "architecture": [9, 64, 32, 3]
            })
        }

        summary_rows.append(row)
        mlp_metric_rows.append(row)

        shutil.copy2(
            path,
            model_dir / f"augmented_seed{seed}.pt"
        )

        prediction_records.append({
            "model": "MLP",
            "seed": seed,
            "prediction": prediction,
            "detail": detail
        })

        print(
            f"{name}: XY={metrics['xy_mean_mm']:.4f} mm, "
            f"P95={metrics['xy_p95_mm']:.4f} mm, "
            f"Depth MAE={metrics['depth_mae_mm']:.4f} mm"
        )

    # --------------------------------------------------------
    # 10. 计算MLP三个种子的指标均值
    # 不混合预测，不构造新集成模型
    # --------------------------------------------------------

    mean_row = {
        "model": "MLP_v03_augmented_seed_mean",
        "seed": "mean"
    }

    for key in METRIC_COLUMNS:
        mean_row[key] = float(
            np.mean([
                row[key]
                for row in mlp_metric_rows
            ])
        )

    for key in [
        "retained_samples",
        "raw_samples",
        "positions",
        "ring_samples",
        "ring_positions"
    ]:
        mean_row[key] = int(round(np.mean([
            row[key] for row in mlp_metric_rows
        ])))

    mean_row["retention_ratio"] = (
        EXPECTED["test_retained"] / EXPECTED["test_raw"]
    )

    mean_row["historical_fit_seconds"] = np.nan

    mean_row["artifact_load_seconds"] = float(
        np.mean([
            row["artifact_load_seconds"]
            for row in mlp_metric_rows
        ])
    )

    mean_row["test_inference_seconds"] = float(
        np.mean([
            row["test_inference_seconds"]
            for row in mlp_metric_rows
        ])
    )

    mean_row["parameters"] = (
        "Arithmetic mean of three seed metrics; "
        "not an ensemble prediction"
    )

    summary_rows.append(mean_row)

    # --------------------------------------------------------
    # 11. 保存汇总表
    # --------------------------------------------------------

    summary = pd.DataFrame(summary_rows)

    summary = summary.sort_values(
        "xy_mean_mm"
    ).reset_index(drop=True)

    summary.to_csv(
        output / "test_metrics_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 合并逐条预测
    combined = pd.concat(
        all_predictions,
        ignore_index=True
    )

    combined.to_csv(
        output / "all_test_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 12. 位置级误差汇总
    # --------------------------------------------------------

    position_frames = []

    for record in prediction_records:

        detail = record["detail"]

        grouped = (
            detail.groupby(XY)["xy_error_mm"]
            .agg(["mean", "max", "count"])
            .reset_index()
        )

        grouped = grouped.rename(columns={
            "mean": "position_mean_xy_error_mm",
            "max": "position_max_xy_error_mm",
            "count": "retained_records"
        })

        grouped["model"] = record["model"]
        grouped["seed"] = record["seed"]

        position_frames.append(grouped)

    position_summary = pd.concat(
        position_frames,
        ignore_index=True
    )

    position_summary.to_csv(
        output / "test_position_errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 13. 保存完整实验配置
    # --------------------------------------------------------

    config = {
        "experiment": "final_frozen_evaluation_v07",
        "test_evaluated": True,
        "test_used_for_model_selection": False,
        "parameters_changed": False,
        "models_retrained": False,
        "scalers_refit_on_test": False,

        "scope": (
            "Evaluation on the original 150-position holdout. "
            "This holdout was previously inspected in v01; "
            "it is not a new blind test."
        ),

        "training_samples": EXPECTED["augmented"],
        "original_training_samples": EXPECTED["base"],
        "new_training_samples": EXPECTED["added"],
        "validation_retained": EXPECTED["validation"],
        "test_raw_samples": len(splits["test"]),
        "test_retained_samples": len(test),
        "test_retention_ratio": (
            len(test) / len(splits["test"])
        ),
        "test_positions": len(test_positions),

        "baseline": baseline.tolist(),
        "signal_threshold": threshold.tolist(),

        "input_scaler_fit_on": (
            "filtered original training data only"
        ),

        "target_scaler_fit_on": (
            "filtered original training data only"
        ),

        "frozen_parameters": FROZEN_PARAMS,

        "mlp_seeds": [42, 43, 44],

        "model_runs": {
            "KNN": str(knn_run),
            "RBF-KRR": str(krr_run),
            "RBF-SVR": str(svr_run),
            "MLP": str(mlp_run)
        },

        "model_artifact_sha256": {
            "knn_model.joblib": sha256(
                knn_run / "knn_model.joblib"
            ),
            "rbf_krr_model.joblib": sha256(
                krr_run / "rbf_krr_model.joblib"
            ),
            "rbf_svr_model.joblib": sha256(
                svr_run / "rbf_svr_model.joblib"
            ),
            **{
                f"augmented_seed{s}.pt": sha256(
                    mlp_run / f"augmented_seed{s}.pt"
                )
                for s in [42, 43, 44]
            }
        },

        "v01_checkpoint_sha256": sha256(v01_path),

        "data_sha256": data_hashes,

        "split_positions": {
            name: frame[XY].drop_duplicates().values.tolist()
            for name, frame in splits.items()
        },

        "metric_definitions": {
            "xy_error": "sqrt((pred_x-true_x)^2+(pred_y-true_y)^2)",
            "ring": "4.8 < max(abs(true_x),abs(true_y)) <= 7.2",
            "position_equal_mean": (
                "Mean of per-position mean XY errors"
            )
        }
    }

    (output / "config.json").write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
            default=json_default
        ),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 14. 最终报告
    # --------------------------------------------------------

    print("\n" + "=" * 68)
    print("最终测试集评价完成")
    print("=" * 68)

    print(
        f"测试记录：{len(test)}/{len(splits['test'])}"
    )

    print(
        f"保留率：{100 * len(test) / len(splits['test']):.2f}%"
    )

    print(
        f"测试位置：{len(test_positions)}"
    )

    columns = [
        "model",
        "xy_mean_mm",
        "xy_median_mm",
        "xy_p95_mm",
        "within_2mm_pct",
        "position_equal_mean_mm",
        "ring_4.8_7.2_mean_mm",
        "depth_mae_mm"
    ]

    print("\n模型测试集指标排名：")

    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n结果保存位置：")
    print(output)

    print("\n注意：该测试集曾被v01查看，不属于全新盲测。")
    print("本轮没有调参，没有重新训练模型。")


if __name__ == "__main__":
    main()
