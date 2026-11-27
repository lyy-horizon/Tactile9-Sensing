from pathlib import Path
from datetime import datetime
import hashlib
import json

import numpy as np
import pandas as pd
import torch

import train_multitask_v02 as old


ROOT = Path(__file__).resolve().parent
RUN = (
    ROOT / "outputs" / "multitask_v11"
    / "run_20261121_130541_140350"
)
SEEDS = [42, 43, 44]
GROUPS = ["baseline", "augmented"]
F = old.FEATURES
Y = old.TARGETS
XY = old.XY


def position_set(values):
    return {
        tuple(round(float(v), 4) for v in row)
        for row in values
    }


def main():
    torch.set_num_threads(1)

    reference = torch.load(
        ROOT / "outputs" / "tactile_mlp_v01.pt",
        map_location="cpu",
        weights_only=True,
    )
    test_positions = reference["split_positions"]["test"]
    protected = position_set(test_positions)

    pool_path = ROOT / "data" / "points6.csv"
    pool = pd.read_csv(pool_path)
    pool["source_row"] = np.arange(len(pool))

    test = pool.merge(
        pd.DataFrame(test_positions, columns=XY),
        on=XY,
        how="inner",
        validate="many_to_one",
    ).sort_values("source_row").reset_index(drop=True)

    if len(test) != 1500 or len(test[XY].drop_duplicates()) != 150:
        raise ValueError("Unexpected test size or position count")

    if not np.isfinite(test[F + Y].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite test data")

    raw = test[F].to_numpy(dtype=float)
    truth = test[Y].to_numpy(dtype=float)

    # Load and check all models before calculating test metrics.
    loaded = []
    anchor = None
    actual_hash = hashlib.sha256(pool_path.read_bytes()).hexdigest()
    preprocess_keys = [
        "baseline", "signal_threshold", "input_mean",
        "input_scale", "target_mean", "target_scale",
    ]

    for group in GROUPS:
        for seed in SEEDS:
            path = RUN / f"{group}_seed{seed}.pt"
            saved, model = old.load_predictor(path)

            if saved["feature_cols"] != F or saved["target_cols"] != Y:
                raise ValueError(f"Column order mismatch: {path.name}")

            if position_set(saved["split_positions"]["test"]) != protected:
                raise ValueError(f"Test split mismatch: {path.name}")

            train_positions = position_set(saved["split_positions"]["train"])
            if train_positions & protected:
                raise ValueError(f"Train/test position overlap: {path.name}")

            if saved.get("data_sha256", {}).get("points6.csv") != actual_hash:
                raise ValueError(f"points6.csv hash mismatch: {path.name}")

            if anchor is None:
                anchor = saved
            else:
                for key in preprocess_keys:
                    np.testing.assert_allclose(
                        saved[key], anchor[key], rtol=0, atol=0,
                        err_msg=f"Preprocessing mismatch: {key}",
                    )

            loaded.append((group, seed, path, saved, model))

    # One identical evaluation mask for every model.
    mask = (
        (raw - np.asarray(anchor["baseline"]))
        > np.asarray(anchor["signal_threshold"])
    ).any(axis=1)
    mask &= truth[:, 2] > 0

    if not mask.any():
        raise ValueError("No retained test records")

    retained = test.loc[mask].reset_index(drop=True)
    target = truth[mask]

    output = ROOT / "outputs" / "holdout_v12" / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )
    output.mkdir(parents=True, exist_ok=False)

    rows = []
    model_hashes = {}

    print("Models loaded. No training.")
    print(f"Test records: {len(test)}")
    print(f"Retained: {mask.sum()} ({mask.mean() * 100:.2f}%)")
    print(f"Retained XY positions: {len(retained[XY].drop_duplicates())}")

    for group, seed, path, saved, model in loaded:
        prediction, signal_mask = old.predict_raw(saved, model, raw)

        expected_signal = (
            (raw - np.asarray(saved["baseline"]))
            > np.asarray(saved["signal_threshold"])
        ).any(axis=1)
        np.testing.assert_array_equal(signal_mask, expected_signal)

        pred = prediction[mask]
        if not np.isfinite(pred).all():
            raise ValueError("Invalid retained predictions")

        error = np.linalg.norm(pred[:, :2] - target[:, :2], axis=1)
        detail = retained[["source_row", *Y]].copy()
        detail["source_file"] = "points6.csv"
        detail[["pred_x_mm", "pred_y_mm", "pred_depth_mm"]] = pred
        detail["xy_error_mm"] = error
        detail["depth_abs_error_mm"] = np.abs(pred[:, 2] - target[:, 2])
        detail["square_distance_mm"] = np.max(np.abs(target[:, :2]), axis=1)

        ring = (
            (detail["square_distance_mm"] > 4.8)
            & (detail["square_distance_mm"] <= 7.2)
        )

        row = {
            "group": group,
            "seed": seed,
            **old.physical_metrics(target, pred),
            "within_1mm_pct": float(100 * np.mean(error <= 1)),
            "within_2mm_pct": float(100 * np.mean(error <= 2)),
            "position_equal_mean_mm": float(
                detail.groupby(XY)["xy_error_mm"].mean().mean()
            ),
            "ring_4.8_7.2_mean_mm": float(
                detail.loc[ring, "xy_error_mm"].mean()
            ),
            "retained_records": int(mask.sum()),
            "total_records": len(test),
            "retention_pct": float(100 * mask.mean()),
        }
        rows.append(row)
        detail.to_csv(
            output / f"{group}_seed{seed}_test_predictions.csv",
            index=False, encoding="utf-8-sig",
        )
        model_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

        print(
            f"{group} seed={seed}: "
            f"XY={row['xy_mean_mm']:.3f} mm | "
            f"P95={row['xy_p95_mm']:.3f} mm | "
            f"within2mm={row['within_2mm_pct']:.2f}% | "
            f"depth={row['depth_mae_mm']:.3f} mm"
        )

    results = pd.DataFrame(rows)
    results.to_csv(output / "test_all_models.csv", index=False)

    metrics = [
        "xy_mean_mm", "xy_median_mm", "xy_p95_mm", "xy_rmse_mm",
        "within_1mm_pct", "within_2mm_pct", "depth_mae_mm",
        "position_equal_mean_mm", "ring_4.8_7.2_mean_mm",
    ]
    summary = results.groupby("group")[metrics].agg(["mean", "std"])
    summary.to_csv(output / "test_summary.csv")

    paired = results.pivot(
        index="seed", columns="group", values="xy_mean_mm"
    )
    paired["improvement_mm"] = paired["baseline"] - paired["augmented"]
    paired["improvement_pct"] = (
        100 * paired["improvement_mm"] / paired["baseline"]
    )
    paired.to_csv(output / "test_paired_improvement.csv")

    metadata = {
        "model_directory": str(RUN),
        "model_sha256": model_hashes,
        "test_data_sha256": actual_hash,
        "test_positions": test_positions,
        "retained_records": int(mask.sum()),
        "total_records": len(test),
        "scope": "Previously inspected fixed holdout; not a new blind test.",
        "aggregation": "Mean/std of three model metrics, not an ensemble.",
    }
    (output / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\n=== TEST SUMMARY: mean / std across seeds ===")
    print(summary.round(3).to_string())
    print("\n=== PAIRED XY IMPROVEMENT: positive means better ===")
    print(paired.round(3).to_string())
    print("\nSaved to:", output)


if __name__ == "__main__":
    main()