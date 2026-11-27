"""Verify the archived raw frames and replay the reference checkpoints on CPU."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT.parent / "viewer"))
from inference import Predictor
from offline_predict import predict_raw


def verify():
    for row in pd.read_csv(DATA / "manifest.csv").itertuples():
        path = ROOT / row.path_from_training
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.stored_sha256, path
        if path.suffix == ".gz":
            with gzip.open(path, "rb") as stream:
                assert hashlib.sha256(stream.read()).hexdigest() == row.csv_sha256, path
    channels = [f"s{i}" for i in range(1, 10)]
    means = [f"{c}_mean" for c in channels]
    tables = {}
    for i in range(1, 9):
        name = f"points{i}"
        summary = pd.read_csv(DATA / f"{name}.csv").set_index("point_id")
        raw = pd.read_csv(DATA / "static_sessions" / name / "raw.csv.gz", usecols=["point_id", *channels])
        groups = raw.groupby("point_id")
        np.testing.assert_array_equal(groups.size().loc[summary.index], summary.frames)
        np.testing.assert_allclose(groups[channels].mean().loc[summary.index], summary[means], atol=1e-8)
        tables[name] = summary.reset_index()
    splits = pd.read_csv(DATA / "static_split.csv")
    xy = ["dx_mm", "dy_mm"]
    assert splits.groupby(xy).v11_split.nunique().max() == 1
    assert not splits.duplicated(xy + ["depth_mm"]).any()
    assert splits.retained.sum() == 4123 and len(splits) == 5400
    v11 = OUT / "multitask_v11/run_20261121_130541_140350"
    v12 = OUT / "holdout_v12/run_20261121_131011_576758"
    v13 = OUT / "full_v13/run_20261121_133705_054016"
    config = json.loads((v13 / "config.json").read_text())
    for name, expected in config["data_sha256"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == expected
    held = splits[splits.retained & splits.v11_split.eq("test")]
    for name in sorted(v11.glob("*.pt")):
        model = Predictor(name)
        expected = pd.read_csv(v12 / (name.stem + "_test_predictions.csv"))
        np.testing.assert_array_equal(expected.source_row, held.source_row)
        rows = tables["points6"].iloc[expected.source_row]
        prediction, valid = predict_raw(model.saved, model.model, rows[means])
        assert valid.all() and len(rows) == 1079
        np.testing.assert_allclose(prediction, expected[["pred_x_mm","pred_y_mm","pred_depth_mm"]], atol=1e-5)
        err = np.linalg.norm(prediction[:, :2] - rows[xy].to_numpy(), axis=1)
        print(f"{name.stem}: XY {err.mean():.6f} mm")
    model = Predictor(v13 / "tactile_full_v13_seed42.pt")
    frames = pd.concat(tables.values(), ignore_index=True)
    prediction, valid = predict_raw(model.saved, model.model, frames[means])
    keep = valid & frames.depth_mm.gt(0).to_numpy()
    np.testing.assert_array_equal(keep, splits.retained)
    expected = pd.read_csv(v13 / "training_predictions.csv")
    np.testing.assert_allclose(prediction[keep], expected[["pred_x_mm","pred_y_mm","pred_depth_mm"]], atol=1e-5)
    print("Raw frames, window means, split and seven checkpoints verified.")


if __name__ == "__main__":
    verify()
