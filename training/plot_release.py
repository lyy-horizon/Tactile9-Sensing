"""Render figures from the released measurements and held-out predictions."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "assets/figures"
DATA = ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
colors = ["#134b66", "#dc7137", "#379584", "#785ba2"]


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    samples = pd.read_csv(DATA / "static_split.csv").drop_duplicates(["dx_mm","dy_mm"])
    fig, ax = plt.subplots(figsize=(6,5))
    pool = samples.source_file.replace({f"points{i}.csv": "Grid" for i in range(1,6)})
    for (name, group), color in zip(samples.groupby(pool, sort=False), colors):
        ax.scatter(group.dx_mm, group.dy_mm, s=15, color=color, label=f"{name} ({len(group)})", alpha=.8)
    ax.set(xlabel="X offset (mm)", ylabel="Y offset (mm)", aspect="equal", title="Measured contact positions")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.14), ncol=2)
    save(fig,"sampling.png")
    models = pd.read_csv(next((ROOT/"outputs/evaluation_v07").glob("*/test_metrics_summary.csv")))
    models = models[models.model.isin(["MLP_v03_augmented_seed_mean","KNN","RBF-SVR","RBF-KRR"])].sort_values("xy_mean_mm")
    fig, ax = plt.subplots(figsize=(6,3))
    bars = ax.barh(models.model.replace({"MLP_v03_augmented_seed_mean":"MLP (3 seeds)"}),models.xy_mean_mm,color=colors)
    ax.bar_label(bars, fmt="%.3f",padding=4)
    ax.set(xlim=(0,2.12), xlabel="Mean XY error (mm)", title="Matched comparison · 1,079 retained test windows")
    ax.invert_yaxis()
    save(fig,"models.png")
    pred = pd.read_csv(next((ROOT/"outputs/holdout_v12").glob("*/augmented_seed42_test_predictions.csv")))
    fig, axes = plt.subplots(1,2,figsize=(9,3.7),layout="constrained")
    axes[0].hist(pred.xy_error_mm,bins=28,color=colors[0])
    axes[0].set(xlabel="XY error (mm)",ylabel="Windows",title="Held-out position error")
    bins=pd.cut(pred.depth_mm,[0,1,2,3,4,5,6])
    by_depth=pred.groupby(bins,observed=True).depth_abs_error_mm.mean()
    axes[1].bar([str(x) for x in by_depth.index],by_depth,color=colors[2])
    axes[1].tick_params(axis="x",rotation=35)
    axes[1].set(xlabel="Nominal depth interval (mm)",ylabel="Depth MAE (mm)",title="Held-out depth error")
    fig.suptitle("v11 augmented · seed 42 · accepted test windows")
    save(fig,"errors.png")
    points=pd.read_csv(DATA/"staircase/points.csv")
    selected=points[(points.dx_mm==0)&(points.dy_mm==0)].sort_values("depth_mm")
    assert len(selected)==12
    fig,ax=plt.subplots(figsize=(7,4))
    for i in range(1,10):
        ax.plot(selected.depth_mm,selected[f"s{i}_mean"],marker=".",label=f"S{i}")
    ax.set(xlabel="Nominal depth (mm)",ylabel="Window mean (ADC counts)",title="Centre position · nine-channel staircase response")
    ax.legend(ncol=3)
    save(fig,"staircase.png")


if __name__ == "__main__":
    main()
