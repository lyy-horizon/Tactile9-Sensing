from pathlib import Path
from datetime import datetime
import copy
import json
import hashlib

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

import train_multitask_v02 as old


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SEEDS = [42, 43, 44]
DEPTH_WEIGHT = 1.0
EPOCHS = 500
PATIENCE = 60

F = old.FEATURES
Y = old.TARGETS
XY = old.XY


def read_data(number):
    path = DATA / f"points{number}.csv"
    df = pd.read_csv(path)
    values = df[F + Y].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path.name}: missing or nonfinite values")
    if "quality" in df and not df["quality"].eq("valid").all():
        raise ValueError(f"{path.name}: non-valid quality records")
    df["source_file"] = path.name
    df["source_row"] = np.arange(len(df))
    return df


def keys(df):
    return set(df[XY].round(4).itertuples(index=False, name=None))


def main():
    torch.set_num_threads(1)

    regular = pd.concat(
        [read_data(i) for i in range(1, 6)], ignore_index=True
    )
    random_data = read_data(6)
    previous = read_data(7)
    extra = read_data(8)
    data_hashes = {
        f"points{i}.csv": hashlib.sha256(
            (DATA / f"points{i}.csv").read_bytes()
        ).hexdigest()
        for i in range(1, 9)
    }

    # Require the original split: do not silently create a new validation set.
    reference_path = ROOT / "outputs" / "tactile_mlp_v01.pt"
    reference = torch.load(
        reference_path, map_location="cpu", weights_only=True
    )
    splits = old.get_splits(regular, random_data, reference)

    protected = keys(random_data)
    overlap = (keys(previous) | keys(extra)) & protected
    if overlap:
        raise ValueError(f"New data overlaps holdout positions: {sorted(overlap)}")

    # Fixed preprocessing, estimated exclusively from the original train set.
    zero = regular.loc[np.isclose(regular["depth_mm"], 0), F]
    if len(zero) < 2:
        raise ValueError("Insufficient zero-depth training records")
    baseline = zero.mean().to_numpy(dtype=float)
    threshold = np.maximum(
        6 * zero.std(ddof=1).to_numpy(dtype=float), 1.0
    )

    def filter_contact(df):
        delta = df[F].to_numpy(dtype=float) - baseline
        mask = (delta > threshold).any(axis=1)
        mask &= df["depth_mm"].to_numpy() > 0
        return df.loc[mask].copy().reset_index(drop=True)

    base = filter_contact(regular)
    previous_contact = filter_contact(previous)
    added = filter_contact(extra)
    val = filter_contact(splits["validation"])
    if min(len(base), len(added), len(val)) == 0:
        raise ValueError("An active dataset has no retained samples")

    prior_train = pd.concat(
        [base, previous_contact], ignore_index=True
    )
    augmented = pd.concat([prior_train, added], ignore_index=True)
    print(f"Baseline train including points7: {len(prior_train)}")
    print(f"Points8 retained: {len(added)}")

    print(f"Original train: {len(regular)} -> {len(base)}")
    print(f"New data:       {len(extra)} -> {len(added)}")
    print(f"Augmented:      {len(augmented)}")
    print(f"Validation:     {len(splits['validation'])} -> {len(val)}")

    sx = StandardScaler().fit(base[F].to_numpy() - baseline)
    sy = StandardScaler().fit(base[Y].to_numpy())

    def tensors(df):
        x = torch.tensor(
            sx.transform(df[F].to_numpy() - baseline),
            dtype=torch.float32,
        )
        y = torch.tensor(
            sy.transform(df[Y].to_numpy()), dtype=torch.float32
        )
        return x, y

    xv, yv = tensors(val)
    truth = val[Y].to_numpy(dtype=float)

    output = ROOT / "outputs" / "multitask_v10" / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )
    output.mkdir(parents=True, exist_ok=False)
    summaries = []

    for seed in SEEDS:
        for name, frame in [("baseline", prior_train), ("augmented", augmented)]:
            torch.manual_seed(seed)
            model = old.make_model()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
            xt, yt = tensors(frame)
            loader = DataLoader(
                TensorDataset(xt, yt),
                batch_size=32,
                shuffle=True,
                generator=torch.Generator().manual_seed(seed),
                num_workers=0,
            )

            best = float("inf")
            best_state = None
            best_epoch = 0
            waiting = 0
            history = []

            for epoch in range(1, EPOCHS + 1):
                model.train()
                for xb, yb in loader:
                    optimizer.zero_grad()
                    loss = old.joint_loss(model(xb), yb, DEPTH_WEIGHT)
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    train_score = old.joint_loss(
                        model(xt), yt, DEPTH_WEIGHT
                    ).item()
                    normalized = model(xv)
                    score = old.joint_loss(
                        normalized, yv, DEPTH_WEIGHT
                    ).item()
                    prediction = sy.inverse_transform(normalized.numpy())

                if not np.isfinite(score):
                    raise ValueError("Nonfinite validation loss")
                metrics = old.physical_metrics(truth, prediction)
                history.append({
                    "epoch": epoch,
                    "validation_joint_loss": score,
                    "train_joint_loss": train_score,
                    "optimizer_steps": epoch * len(loader),
                    **metrics,
                })

                if score < best:
                    best = score
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                    waiting = 0
                else:
                    waiting += 1

                if epoch == 1 or epoch % 50 == 0:
                    print(
                        f"{name} seed={seed} epoch={epoch} "
                        f"XY={metrics['xy_mean_mm']:.3f} mm "
                        f"depth={metrics['depth_mae_mm']:.3f} mm",
                        flush=True,
                    )

                if waiting >= PATIENCE:
                    break

            model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                prediction = sy.inverse_transform(model(xv).numpy())

            errors = np.linalg.norm(prediction[:, :2] - truth[:, :2], axis=1)
            detail = val[["source_file", "source_row", *Y]].copy()
            detail[["pred_x_mm", "pred_y_mm", "pred_depth_mm"]] = prediction
            detail["xy_error_mm"] = errors
            detail["depth_abs_error_mm"] = abs(prediction[:, 2] - truth[:, 2])
            detail["square_distance_mm"] = np.max(abs(truth[:, :2]), axis=1)

            ring = (
                (detail["square_distance_mm"] > 4.8)
                & (detail["square_distance_mm"] <= 7.2)
            )
            result = {
                "group": name,
                "seed": seed,
                "train_samples": len(frame),
                "best_epoch": best_epoch,
                **old.physical_metrics(truth, prediction),
                "within_2mm_pct": float(100 * np.mean(errors <= 2)),
                "position_equal_mean_mm": float(
                    detail.groupby(XY)["xy_error_mm"].mean().mean()
                ),
                "ring_4.8_7.2_mean_mm": float(
                    detail.loc[ring, "xy_error_mm"].mean()
                ),
            }
            summaries.append(result)
            prefix = f"{name}_seed{seed}"

            detail.to_csv(
                output / f"{prefix}_validation.csv",
                index=False, encoding="utf-8-sig"
            )
            pd.DataFrame(history).to_csv(
                output / f"{prefix}_history.csv", index=False
            )

            # Compatible with the v02 prediction loader.
            checkpoint = {
                "version": old.VERSION,
                "experiment": "data_comparison_v10",
                "data_sha256": data_hashes,
                "training_group": name,
                "train_samples": len(frame),
                "architecture": [9, 64, 32, 3],
                "selection_metric": "validation_joint_standardized_loss",
                "model_state_dict": best_state,
                "baseline": baseline.tolist(),
                "signal_threshold": threshold.tolist(),
                "input_mean": sx.mean_.tolist(),
                "input_scale": sx.scale_.tolist(),
                "target_mean": sy.mean_.tolist(),
                "target_scale": sy.scale_.tolist(),
                "feature_cols": F,
                "target_cols": Y,
                "seed": seed,
                "depth_weight": DEPTH_WEIGHT,
                "best_epoch": best_epoch,
                "preprocessing": "fixed_original_training_set",
                "split_positions": {
                    "train": frame[XY].drop_duplicates().values.tolist(),
                    "validation": splits["validation"][XY].drop_duplicates().values.tolist(),
                    "test": splits["test"][XY].drop_duplicates().values.tolist(),
                },
            }
            path = output / f"{prefix}.pt"
            torch.save(checkpoint, path)
            saved, restored_model = old.load_predictor(path)
            restored, mask = old.predict_raw(
                saved, restored_model, val[F].to_numpy()
            )
            assert mask.all()
            np.testing.assert_allclose(
                restored, prediction, rtol=1e-5, atol=1e-5
            )
            print(
                f"DONE {prefix}: XY={result['xy_mean_mm']:.3f} mm, "
                f"P95={result['xy_p95_mm']:.3f} mm"
            )

    results = pd.DataFrame(summaries)
    results.to_csv(output / "comparison_all_runs.csv", index=False)

    columns = [
        "xy_mean_mm", "xy_p95_mm", "within_2mm_pct",
        "depth_mae_mm", "position_equal_mean_mm",
        "ring_4.8_7.2_mean_mm",
    ]
    summary = results.groupby("group")[columns].agg(["mean", "std"])
    summary.to_csv(output / "comparison_summary.csv")

    paired = results.pivot(index="seed", columns="group", values="xy_mean_mm")
    paired["improvement_pct"] = (
        100 * (paired["baseline"] - paired["augmented"]) / paired["baseline"]
    )
    paired.to_csv(output / "paired_improvement.csv")

    config = {
        "seeds": SEEDS,
        "depth_weight": DEPTH_WEIGHT,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "test_evaluated": False,
        "validation_retained": len(val),
        "new_retained": len(added),
        "previous_retained": len(previous_contact),
        "baseline_train_samples": len(prior_train),
        "augmented_train_samples": len(augmented),
        "data_sha256": data_hashes,
        "groups": {
            "baseline": "points1-5 + points7",
            "augmented": "points1-5 + points7 + points8"
        },
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    print("\n=== VALIDATION SUMMARY: mean / std across seeds ===")
    print(summary.round(3).to_string())
    print("\n=== PAIRED XY IMPROVEMENT: positive means better ===")
    print(paired.round(3).to_string())
    print("\nSaved to:", output)
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()