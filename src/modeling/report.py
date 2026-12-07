"""Export a test PR curve and quarterly errors for the fixed overall top-20% list."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.modeling.evaluation import top_indices


def make_report(dest):
    data = pd.read_parquet(dest / "test_scores.parquet")
    label = data["label"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(7.8, 4.8), layout="constrained")
    for col, name, color in [("risk_score", "FLAML", "#216687"), ("baseline_score", "Age + condition", "#ac582c")]:
        precision, recall, _ = precision_recall_curve(label, data[col])
        ap = average_precision_score(label, data[col])
        ax.step(recall, precision, where="post", label=f"{name} (AP {ap:.3f})", color=color, linewidth=2)
    ax.axhline(label.mean(), color="#555555", linestyle=":", label=f"Positive rate ({label.mean():.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Long shelter stays on held-out legacy dog intakes",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend()
    fig.savefig(dest / "test_pr_curve.png", dpi=170)
    plt.close(fig)

    selected = np.zeros(len(data), dtype=bool)
    selected[top_indices(data, data["risk_score"].to_numpy())] = True
    flagged = data.assign(quarter=data.intake_time.dt.to_period("Q").astype(str),
                          true_positive=selected & (label == 1), missed=~selected & (label == 1),
                          false_positive=selected & (label == 0), selected=selected)
    grouped = flagged.groupby("quarter").agg(episodes=("label", "size"), positives=("label", "sum"),
                                              selected=("selected", "sum"), caught=("true_positive", "sum"),
                                              missed=("missed", "sum"), false_positives=("false_positive", "sum"))
    grouped["recall_at_overall_budget"] = grouped["caught"] / grouped["positives"]
    grouped.to_csv(dest / "quarterly_errors.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    make_report(parser.parse_args().directory)
