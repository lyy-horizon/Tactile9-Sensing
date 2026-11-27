from pathlib import Path
from datetime import datetime
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

import train_multitask_v02 as old


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REFERENCE_RUN = (
    ROOT / "outputs" / "multitask_v11"
    / "run_20261121_130541_140350"
)
SEED = 42
F = old.FEATURES
Y = old.TARGETS


def main():
    torch.set_num_threads(1)

    # Only reuse preprocessing/configuration, never the old network weights.
    reference = torch.load(
        REFERENCE_RUN / "augmented_seed42.pt",
        map_location="cpu",
        weights_only=True,
    )
    if reference["feature_cols"] != F or reference["target_cols"] != Y:
        raise ValueError("Feature or target order mismatch")

    best_epochs = []
    history_hashes = {}
    for seed in [42, 43, 44]:
        path = REFERENCE_RUN / f"augmented_seed{seed}_history.csv"
        history = pd.read_csv(path)
        losses = history["validation_joint_loss"].to_numpy(dtype=float)
        if not len(losses) or not np.isfinite(losses).all():
            raise ValueError(f"Invalid validation history: {path}")
        best_epochs.append(
            int(history.loc[history["validation_joint_loss"].idxmin(), "epoch"])
        )
        history_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    epochs = int(np.median(best_epochs))
    if epochs < 1:
        raise ValueError("Invalid training budget")

    baseline = np.asarray(reference["baseline"], dtype=float)
    threshold = np.asarray(reference["signal_threshold"], dtype=float)
    input_mean = np.asarray(reference["input_mean"], dtype=float)
    input_scale = np.asarray(reference["input_scale"], dtype=float)
    target_mean = np.asarray(reference["target_mean"], dtype=float)
    target_scale = np.asarray(reference["target_scale"], dtype=float)
    depth_weight = float(reference["depth_weight"])

    parts = []
    hashes = {}
    for i in range(1, 9):
        path = DATA / f"points{i}.csv"
        df = pd.read_csv(path)
        if not set(F + Y).issubset(df.columns):
            raise ValueError(f"Missing columns: {path.name}")
        if not np.isfinite(df[F + Y].to_numpy(dtype=float)).all():
            raise ValueError(f"Nonfinite values: {path.name}")
        if "quality" in df and not df["quality"].eq("valid").all():
            raise ValueError(f"Invalid quality records: {path.name}")

        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if reference.get("data_sha256", {}).get(path.name) != digest:
            raise ValueError(f"Data changed since v11: {path.name}")

        hashes[path.name] = digest
        df["source_file"] = path.name
        df["source_row"] = np.arange(len(df))
        parts.append(df)

    data = pd.concat(parts, ignore_index=True)
    raw = data[F].to_numpy(dtype=float)
    keep = ((raw - baseline) > threshold).any(axis=1)
    keep &= data["depth_mm"].to_numpy() > 0

    train = data.loc[keep].copy().reset_index(drop=True)
    if train.empty:
        raise ValueError("No retained training data")

    audit = data[["source_file", "source_row", *Y]].copy()
    audit["retained"] = keep

    x = torch.tensor(
        (train[F].to_numpy() - baseline - input_mean) / input_scale,
        dtype=torch.float32,
    )
    truth = train[Y].to_numpy(dtype=float)
    y = torch.tensor(
        (truth - target_mean) / target_scale,
        dtype=torch.float32,
    )

    output = ROOT / "outputs" / "full_v13" / datetime.now().strftime(
        "run_%Y%m%d_%H%M%S_%f"
    )
    output.mkdir(parents=True, exist_ok=False)
    audit.to_csv(output / "data_selection.csv", index=False)

    config = {
        "experiment": "full_data_deployment_v13",
        "seed": SEED,
        "epochs": epochs,
        "budget_rule": "median of v11 augmented best validation epochs",
        "reference_best_epochs": best_epochs,
        "reference_history_sha256": history_hashes,
        "raw_records": len(data),
        "retained_records": len(train),
        "retained_positions": len(train[old.XY].drop_duplicates()),
        "depth_weight": depth_weight,
        "preprocessing": "frozen v11 original-training preprocessing",
        "data_sha256": hashes,
        "has_holdout": False,
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    print("All points1-8 data used; no validation/test split.")
    print(f"Records: {len(data)} -> {len(train)}")
    print(f"XY positions: {config['retained_positions']}")
    print(f"Reference best epochs: {best_epochs}")
    print(f"Fixed training epochs: {epochs}")
    print(f"Seed: {SEED}")
    print("Starting with randomly initialized weights.", flush=True)

    torch.manual_seed(SEED)
    model = old.make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
    )
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = old.joint_loss(model(xb), yb, depth_weight)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            normalized = model(x)
            train_loss = old.joint_loss(normalized, y, depth_weight).item()
            prediction = normalized.numpy() * target_scale + target_mean

        if not np.isfinite(prediction).all() or not np.isfinite(train_loss):
            raise ValueError("Nonfinite training evaluation")

        metrics = old.physical_metrics(truth, prediction)
        history.append({
            "epoch": epoch,
            "optimizer_steps": epoch * len(loader),
            "train_joint_loss": train_loss,
            **{f"train_{k}": v for k, v in metrics.items()},
        })

        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch}/{epochs} | "
                f"Train loss={train_loss:.4f} | "
                f"Train XY={metrics['xy_mean_mm']:.3f} mm | "
                f"Train depth={metrics['depth_mae_mm']:.3f} mm",
                flush=True,
            )

    # Final fixed-epoch model: no selection using training error.
    saved = {
        "version": old.VERSION,
        "experiment": "full_data_deployment_v13",
        "model_state_dict": model.state_dict(),
        "architecture": [9, 64, 32, 3],
        "feature_cols": F,
        "target_cols": Y,
        "target_unit": "mm",
        "baseline": baseline.tolist(),
        "signal_threshold": threshold.tolist(),
        "input_mean": input_mean.tolist(),
        "input_scale": input_scale.tolist(),
        "target_mean": target_mean.tolist(),
        "target_scale": target_scale.tolist(),
        "seed": SEED,
        "depth_weight": depth_weight,
        "epochs_trained": epochs,
        "selection_metric": "fixed_training_budget_no_validation",
        "has_holdout": False,
        "train_samples": len(train),
        "data_sha256": hashes,
        "split_positions": {
            "train": train[old.XY].drop_duplicates().values.tolist(),
            "validation": [],
            "test": [],
        },
        "train_metrics": metrics,
        "note": "Training metrics are not independent test performance.",
    }
    model_path = output / "tactile_full_v13_seed42.pt"
    torch.save(saved, model_path)

    loaded, restored_model = old.load_predictor(model_path)
    restored, mask = old.predict_raw(
        loaded, restored_model, train[F].to_numpy()
    )
    if not mask.all():
        raise RuntimeError("Reload signal mask mismatch")
    np.testing.assert_allclose(
        restored, prediction, rtol=1e-5, atol=1e-5
    )

    pd.DataFrame(history).to_csv(
        output / "training_history.csv", index=False
    )
    detail = train[["source_file", "source_row", *Y]].copy()
    detail[["pred_x_mm", "pred_y_mm", "pred_depth_mm"]] = restored
    detail["xy_error_mm"] = np.linalg.norm(
        restored[:, :2] - truth[:, :2], axis=1
    )
    detail.to_csv(
        output / "training_predictions.csv",
        index=False, encoding="utf-8-sig",
    )

    print("\nSave/load verification passed.")
    print("Model:", model_path)
    print("All reported errors are TRAINING errors.")
    print("Independent generalization performance is not yet measured.")


if __name__ == "__main__":
    main()