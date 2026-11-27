from pathlib import Path
from datetime import datetime
import hashlib
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 九通道触觉定位误差分析 v08
#
# 数据来源：evaluation_v07 的冻结测试预测
# 分析内容：
# 1. 150个XY位置的定位误差分布
# 2. 空间误差散点图
# 3. 不同下压深度区间的定位误差
# 4. 九个传感器通道与定位/深度误差的探索性相关分析
#
# 不重新训练、不调参、不进行模型选择、不采样。
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EVAL_ROOT = ROOT / "outputs" / "evaluation_v07"

EXPECTED_ROWS = 1079
EXPECTED_POSITIONS = 150
FEATURES = [f"s{i}_mean" for i in range(1, 10)]
TARGETS = ["dx_mm", "dy_mm", "depth_mm"]
KEYS = ["source_file", "source_row"]

MODEL_FILES = {
    "KNN": "KNN_test.csv",
    "RBF-KRR": "RBF-KRR_test.csv",
    "RBF-SVR": "RBF-SVR_test.csv",
    "MLP_seed42": "MLP_seed42_test.csv",
    "MLP_seed43": "MLP_seed43_test.csv",
    "MLP_seed44": "MLP_seed44_test.csv",
}

DEPTH_BINS = [1.0, 2.0, 3.0, 4.0, 5.5000001]
DEPTH_LABELS = ["1–2 mm", "2–3 mm", "3–4 mm", "4–5.5 mm"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def latest_v07_run():
    if not EVAL_ROOT.is_dir():
        raise FileNotFoundError(f"找不到 v07 结果目录：{EVAL_ROOT}")

    candidates = []
    for run in EVAL_ROOT.glob("run_*"):
        pred_dir = run / "predictions"
        required = [run / "config.json"] + [
            pred_dir / name for name in MODEL_FILES.values()
        ]
        if all(p.is_file() for p in required):
            candidates.append(run)

    if not candidates:
        raise FileNotFoundError(
            "没有找到包含六份逐条测试预测和 config.json 的 v07 结果目录。"
        )

    return max(candidates, key=lambda p: p.stat().st_mtime)


def load_predictions(run):
    pred_dir = run / "predictions"
    frames = {}

    for model, filename in MODEL_FILES.items():
        path = pred_dir / filename
        df = pd.read_csv(path)

        required = set(
            KEYS + TARGETS +
            ["pred_x_mm", "pred_y_mm", "pred_depth_mm",
             "xy_error_mm", "depth_abs_error_mm"]
        )
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"{filename} 缺少字段：{sorted(missing)}"
            )

        if len(df) != EXPECTED_ROWS:
            raise ValueError(
                f"{filename} 有 {len(df)} 条记录，预期 {EXPECTED_ROWS}。"
            )

        if df[KEYS].duplicated().any():
            raise ValueError(f"{filename} 存在重复 source_file/source_row。")

        frames[model] = df.sort_values(KEYS).reset_index(drop=True)

    # 检查所有模型预测的是完全相同的测试记录和真实标签
    reference = frames["KNN"]

    for model, current in frames.items():

        if not reference[KEYS].equals(current[KEYS]):
            raise ValueError(f"{model} 的测试记录与 KNN 不一致。")

        for col in TARGETS:
            if not np.allclose(
                reference[col].to_numpy(dtype=float),
                current[col].to_numpy(dtype=float),
                rtol=0,
                atol=1e-9
            ):
                raise ValueError(f"{model} 的真实标签 {col} 不一致。")

    return frames


def add_error_columns(df):
    out = df.copy()

    true_xy = out[TARGETS[:2]].to_numpy(dtype=float)
    pred_xy = out[["pred_x_mm", "pred_y_mm"]].to_numpy(dtype=float)
    out["xy_error_mm"] = np.linalg.norm(pred_xy - true_xy, axis=1)

    out["depth_abs_error_mm"] = np.abs(
        out["pred_depth_mm"].to_numpy(dtype=float)
        - out["depth_mm"].to_numpy(dtype=float)
    )

    out["square_distance_mm"] = np.max(
        np.abs(true_xy), axis=1
    )

    out["ring_4.8_7.2"] = (
        (out["square_distance_mm"] > 4.8)
        & (out["square_distance_mm"] <= 7.2)
    )

    out["depth_bin"] = pd.cut(
        out["depth_mm"],
        bins=DEPTH_BINS,
        labels=DEPTH_LABELS,
        right=False,
        include_lowest=True
    )

    return out


def position_table(df, model_name, seed=None):
    grouped = (
        df.groupby(TARGETS[:2], observed=True)
        .agg(
            position_mean_xy_error_mm=("xy_error_mm", "mean"),
            position_max_xy_error_mm=("xy_error_mm", "max"),
            position_mean_depth_error_mm=("depth_abs_error_mm", "mean"),
            retained_records=("xy_error_mm", "size")
        )
        .reset_index()
    )

    grouped["model"] = model_name
    grouped["seed"] = seed
    return grouped


def metric_row(df, model, depth_bin):
    n = len(df)

    if n == 0:
        return {
            "model": model,
            "depth_bin": depth_bin,
            "samples": 0,
            "positions": 0,
            "xy_mean_mm": np.nan,
            "xy_median_mm": np.nan,
            "xy_p95_mm": np.nan,
            "xy_rmse_mm": np.nan,
            "within_2mm_pct": np.nan,
            "position_equal_mean_mm": np.nan,
            "depth_mae_mm": np.nan,
            "depth_rmse_mm": np.nan,
            "depth_p95_mm": np.nan,
        }

    e = df["xy_error_mm"].to_numpy(dtype=float)
    de = df["depth_abs_error_mm"].to_numpy(dtype=float)

    per_position = (
        df.groupby(TARGETS[:2], observed=True)["xy_error_mm"]
        .mean()
    )

    return {
        "model": model,
        "depth_bin": depth_bin,
        "samples": n,
        "positions": len(per_position),
        "xy_mean_mm": float(np.mean(e)),
        "xy_median_mm": float(np.median(e)),
        "xy_p95_mm": float(np.percentile(e, 95)),
        "xy_rmse_mm": float(np.sqrt(np.mean(e ** 2))),
        "within_2mm_pct": float(100 * np.mean(e <= 2.0)),
        "position_equal_mean_mm": float(per_position.mean()),
        "depth_mae_mm": float(np.mean(de)),
        "depth_rmse_mm": float(np.sqrt(np.mean(de ** 2))),
        "depth_p95_mm": float(np.percentile(de, 95)),
    }


def build_depth_metrics(analysis_frames):
    rows = []

    for model, df in analysis_frames.items():
        for label in DEPTH_LABELS:
            part = df[df["depth_bin"] == label]
            rows.append(metric_row(part, model, label))

    # MLP三个种子的指标均值：逐指标求均值，不混合预测值
    mlp_names = ["MLP_seed42", "MLP_seed43", "MLP_seed44"]
    mlp_rows = pd.DataFrame(rows)
    metrics = [
        "xy_mean_mm", "xy_median_mm", "xy_p95_mm", "xy_rmse_mm",
        "within_2mm_pct", "position_equal_mean_mm",
        "depth_mae_mm", "depth_rmse_mm", "depth_p95_mm"
    ]

    for label in DEPTH_LABELS:
        selected = mlp_rows[
            (mlp_rows["model"].isin(mlp_names))
            & (mlp_rows["depth_bin"] == label)
        ]

        if selected.empty:
            continue

        row = {
            "model": "MLP_seed_mean",
            "depth_bin": label,
            "samples": int(selected["samples"].iloc[0]),
            "positions": int(selected["positions"].iloc[0]),
        }
        for col in metrics:
            row[col] = float(selected[col].mean())

        rows.append(row)

    return pd.DataFrame(rows)


def plot_spatial(position_df, title, path):
    fig, ax = plt.subplots(figsize=(8, 7))

    sc = ax.scatter(
        position_df["dx_mm"],
        position_df["dy_mm"],
        c=position_df["position_mean_xy_error_mm"],
        s=65
    )

    fig.colorbar(sc, ax=ax, label="Mean XY localization error (mm)")
    ax.set_xlabel("True dx (mm)")
    ax.set_ylabel("True dy (mm)")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_depth_bins(depth_metrics, path):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    selected_models = [
        "MLP_seed_mean", "RBF-KRR", "RBF-SVR", "KNN"
    ]

    for model in selected_models:
        part = (
            depth_metrics[depth_metrics["model"] == model]
            .set_index("depth_bin")
            .reindex(DEPTH_LABELS)
        )

        if part.empty:
            continue

        ax.plot(
            DEPTH_LABELS,
            part["xy_mean_mm"],
            marker="o",
            linewidth=1.8,
            label=model
        )

    ax.set_xlabel("True pressing depth")
    ax.set_ylabel("Mean XY localization error (mm)")
    ax.set_title("Localization error by pressing-depth bin")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def load_raw_test_and_baseline():
    original = pd.concat(
        [pd.read_csv(DATA / f"points{i}.csv") for i in range(1, 6)],
        ignore_index=True
    )

    missing = set(FEATURES + ["depth_mm"]) - set(original.columns)
    if missing:
        raise ValueError(f"原训练 CSV 缺少字段：{sorted(missing)}")

    zero = original.loc[
        np.isclose(original["depth_mm"].to_numpy(dtype=float), 0),
        FEATURES
    ]

    if len(zero) < 2:
        raise ValueError("原训练集中零深度记录不足，无法重建基线。")

    baseline = zero.mean().to_numpy(dtype=float)

    raw_test = pd.read_csv(DATA / "points6.csv")
    missing = set(FEATURES + TARGETS) - set(raw_test.columns)
    if missing:
        raise ValueError(f"points6.csv 缺少字段：{sorted(missing)}")

    raw_test = raw_test.copy()
    raw_test["source_file"] = "points6.csv"
    raw_test["source_row"] = np.arange(len(raw_test))

    return raw_test, baseline


def sensor_correlations(frames, raw_test, baseline):
    # MLP seed mean：对三个模型的逐条误差取平均，不平均预测坐标
    mlp_parts = [
        add_error_columns(frames[name])
        for name in ["MLP_seed42", "MLP_seed43", "MLP_seed44"]
    ]

    mlp_mean_error = mlp_parts[0][KEYS + TARGETS].copy()
    mlp_mean_error["xy_error_mm"] = np.mean(
        np.stack([x["xy_error_mm"].to_numpy() for x in mlp_parts]),
        axis=0
    )
    mlp_mean_error["depth_abs_error_mm"] = np.mean(
        np.stack([x["depth_abs_error_mm"].to_numpy() for x in mlp_parts]),
        axis=0
    )

    error_frames = {
        "MLP_seed_mean": mlp_mean_error,
        "RBF-KRR": add_error_columns(frames["RBF-KRR"]),
        "RBF-SVR": add_error_columns(frames["RBF-SVR"]),
        "KNN": add_error_columns(frames["KNN"]),
    }

    rows = []

    for model, errors in error_frames.items():
        merged = errors.merge(
            raw_test[KEYS + FEATURES],
            on=KEYS,
            how="left",
            validate="one_to_one"
        )

        if merged[FEATURES].isna().any().any():
            raise ValueError(
                f"{model} 的测试预测无法与 points6.csv 原始九通道记录完整匹配。"
            )

        for i, feature in enumerate(FEATURES):
            response = (
                merged[feature].to_numpy(dtype=float) - baseline[i]
            )

            for target in [
                "xy_error_mm",
                "depth_abs_error_mm",
                "dx_mm",
                "dy_mm",
                "depth_mm"
            ]:
                pair = pd.DataFrame({
                    "response": response,
                    "target": merged[target].to_numpy(dtype=float)
                }).dropna()

                pearson = pair["response"].corr(
                    pair["target"], method="pearson"
                )
                spearman = pair["response"].corr(
                    pair["target"], method="spearman"
                )

                rows.append({
                    "model": model,
                    "channel": feature,
                    "association_target": target,
                    "n": len(pair),
                    "pearson_r": pearson,
                    "spearman_r": spearman,
                    "mean_baseline_corrected_response": float(
                        np.mean(response)
                    ),
                    "std_baseline_corrected_response": float(
                        np.std(response, ddof=1)
                    )
                })

    return pd.DataFrame(rows)


def plot_channel_correlations(correlations, path):
    selected = correlations[
        correlations["association_target"].isin(
            ["xy_error_mm", "depth_abs_error_mm"]
        )
    ].copy()

    selected["column"] = (
        selected["model"] + "\n" + selected["association_target"]
    )

    pivot = selected.pivot(
        index="channel",
        columns="column",
        values="pearson_r"
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    values = pivot.to_numpy(dtype=float)

    image = ax.imshow(
        values,
        aspect="auto",
        vmin=-1,
        vmax=1
    )

    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(
        pivot.columns,
        rotation=45,
        ha="right"
    )

    fig.colorbar(image, ax=ax, label="Pearson correlation")
    ax.set_title(
        "Exploratory association: sensor response vs prediction error"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    print("=" * 68)
    print("九通道触觉定位误差分析 v08")
    print("=" * 68)

    run = latest_v07_run()
    print("v07来源：", run)

    config_path = run / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    if config.get("test_retained_samples") != EXPECTED_ROWS:
        raise ValueError("v07 config 中的测试保留记录数不符合预期。")

    if config.get("test_positions") != EXPECTED_POSITIONS:
        raise ValueError("v07 config 中的测试位置数不符合预期。")

    # 检查 points1-7 是否仍与 v07 评价时一致
    current_hashes = {
        f"points{i}.csv": sha256(DATA / f"points{i}.csv")
        for i in range(1, 8)
    }

    if config.get("data_sha256") != current_hashes:
        raise ValueError(
            "当前 points1-7.csv 与 v07 评价时的数据哈希不一致，停止分析。"
        )

    frames = load_predictions(run)

    actual_positions = frames["KNN"][TARGETS[:2]].drop_duplicates().shape[0]
    if actual_positions != EXPECTED_POSITIONS:
        raise ValueError(
            f"预测文件中实际有 {actual_positions} 个 XY 位置，"
            f"预期 {EXPECTED_POSITIONS}。"
        )

    analysis_frames = {
        name: add_error_columns(df)
        for name, df in frames.items()
    }

    # 创建独立输出目录
    output_root = ROOT / "outputs" / "error_analysis_v08"
    output = output_root / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )
    output.mkdir(parents=True, exist_ok=False)

    # --------------------------------------------------------
    # 1. 每个位置的误差
    # --------------------------------------------------------
    position_tables = []

    for model, df in analysis_frames.items():
        seed = None
        if model.startswith("MLP_seed"):
            seed = int(model.replace("MLP_seed", ""))

        position_tables.append(
            position_table(df, model, seed)
        )

    per_position = pd.concat(
        position_tables,
        ignore_index=True
    )

    # MLP 三种子的逐位置误差均值；不是预测集成
    mlp_position = per_position[
        per_position["model"].isin(
            ["MLP_seed42", "MLP_seed43", "MLP_seed44"]
        )
    ]

    mlp_mean_position = (
        mlp_position.groupby(TARGETS[:2], as_index=False)
        .agg(
            position_mean_xy_error_mm=(
                "position_mean_xy_error_mm", "mean"
            ),
            position_max_xy_error_mm=(
                "position_max_xy_error_mm", "mean"
            ),
            position_mean_depth_error_mm=(
                "position_mean_depth_error_mm", "mean"
            ),
            retained_records=("retained_records", "mean")
        )
    )

    mlp_mean_position["model"] = "MLP_seed_mean"
    mlp_mean_position["seed"] = "mean"

    per_position = pd.concat(
        [per_position, mlp_mean_position],
        ignore_index=True
    )

    per_position.to_csv(
        output / "per_position_errors.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 每个模型最差的20个位置
    worst = (
        per_position.sort_values(
            ["model", "position_mean_xy_error_mm"],
            ascending=[True, False]
        )
        .groupby("model", group_keys=False)
        .head(20)
        .copy()
    )

    worst["worst_rank"] = (
        worst.groupby("model")[
            "position_mean_xy_error_mm"
        ]
        .rank(method="first", ascending=False)
        .astype(int)
    )

    worst.to_csv(
        output / "worst_positions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 2. 空间误差图
    # --------------------------------------------------------
    plot_models = {
        "MLP_seed_mean": "MLP_seed_mean",
        "RBF-KRR": "RBF-KRR",
        "RBF-SVR": "RBF-SVR",
        "KNN": "KNN",
    }

    for model, filename in plot_models.items():
        part = per_position[per_position["model"] == model]
        safe_filename = filename.replace("-", "_")

        plot_spatial(
            part,
            f"Spatial localization error: {model}",
            output / f"spatial_error_{safe_filename}.png"
        )

    # --------------------------------------------------------
    # 3. 深度分组误差
    # --------------------------------------------------------
    depth_metrics = build_depth_metrics(analysis_frames)

    depth_metrics.to_csv(
        output / "depth_bin_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    plot_depth_bins(
        depth_metrics,
        output / "depth_bin_error.png"
    )

    # --------------------------------------------------------
    # 4. 九通道探索性相关分析
    # --------------------------------------------------------
    channel_status = "not_available"
    channel_note = ""

    try:
        raw_test, baseline = load_raw_test_and_baseline()

        if "baseline" in config and not np.allclose(
            baseline,
            np.asarray(config["baseline"], dtype=float),
            rtol=1e-7,
            atol=1e-8
        ):
            raise ValueError(
                "从 points1-5.csv 重建的传感器基线与 v07 保存值不一致。"
            )

        # 预测文件必须来自 points6.csv，且 source_row 可准确回溯
        source_names = set(
            frames["KNN"]["source_file"].astype(str).unique()
        )

        if source_names != {"points6.csv"}:
            raise ValueError(
                f"测试预测 source_file 不是预期的 points6.csv：{source_names}"
            )

        correlations = sensor_correlations(
            frames,
            raw_test,
            baseline
        )

        correlations.to_csv(
            output / "sensor_error_correlations.csv",
            index=False,
            encoding="utf-8-sig"
        )

        plot_channel_correlations(
            correlations,
            output / "channel_correlations.png"
        )

        channel_status = "completed"
        channel_note = (
            "使用 points6.csv 的 source_row 回溯原始九通道均值；"
            "以 points1-5.csv 的零深度记录均值作为基线。"
            "相关性仅表示统计关联，不代表因果贡献。"
        )

    except Exception as exc:
        channel_note = (
            "未能可靠完成通道关联分析：" + repr(exc)
        )
        print("\n通道分析未完成：", channel_note)

    # --------------------------------------------------------
    # 5. 保存配置和限制说明
    # --------------------------------------------------------
    config_out = {
        "experiment": "error_analysis_v08",
        "source_v07_run": str(run),
        "source_v07_config_sha256": sha256(config_path),
        "source_prediction_files": {
            name: sha256(run / "predictions" / filename)
            for name, filename in MODEL_FILES.items()
        },
        "data_sha256": current_hashes,
        "test_rows": EXPECTED_ROWS,
        "test_positions": EXPECTED_POSITIONS,
        "models_analyzed": list(MODEL_FILES.keys()),
        "depth_bins_mm": DEPTH_LABELS,
        "mlp_seed_mean_definition": (
            "Per-position and per-depth-bin error metrics are averaged "
            "across seeds 42, 43, 44. Predictions are not averaged."
        ),
        "sensor_analysis_status": channel_status,
        "sensor_analysis_note": channel_note,
        "limitations": [
            "本分析使用 v07 原留出测试集；该位置池曾被 v01 查看，不是全新盲测。",
            "通道与误差的相关性属于探索性统计关联，不可解释为因果贡献。",
            "深度分组基于真实 depth_mm，属于事后误差分层分析。",
            "未重新训练模型、未调整超参数、未进行新采样。"
        ]
    }

    (output / "config.json").write_text(
        json.dumps(config_out, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    # --------------------------------------------------------
    # 6. 控制台摘要
    # --------------------------------------------------------
    print("\n" + "=" * 68)
    print("v08 分析完成")
    print("=" * 68)

    print("\nMLP seed mean 最差的10个位置：")
    print(
        worst[worst["model"] == "MLP_seed_mean"][
            TARGETS[:2] + [
                "position_mean_xy_error_mm",
                "position_max_xy_error_mm",
                "retained_records",
                "worst_rank"
            ]
        ]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\n深度分组：MLP seed mean 与 RBF-KRR")
    selected = depth_metrics[
        depth_metrics["model"].isin(
            ["MLP_seed_mean", "RBF-KRR"]
        )
    ][
        ["model", "depth_bin", "samples", "positions",
         "xy_mean_mm", "xy_p95_mm", "within_2mm_pct",
         "depth_mae_mm"]
    ]

    print(
        selected.round(4).to_string(index=False)
    )

    print("\n九通道分析状态：", channel_status)
    print(channel_note)

    print("\n结果保存位置：")
    print(output)


if __name__ == "__main__":
    main()
