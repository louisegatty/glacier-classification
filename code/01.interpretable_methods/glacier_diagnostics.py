#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Diagnostics for the glacier logistic regression.

Adapted from the LightGBM regression diagnostics: the regression panels
(predicted-vs-actual, residuals, error CDF) are replaced by their
classification equivalents, and two panels are added that are specific to
a raster task: a spatial error map and per-glacier recall.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import ListedColormap

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    jaccard_score,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve


def _get_coefficients(model, feature_cols):
    """Pull signed coefficients out of a bare estimator or a Pipeline."""
    estimator = model
    names = list(feature_cols)

    if hasattr(model, "named_steps"):
        estimator = model[-1]
        try:
            names = list(model[:-1].get_feature_names_out(feature_cols))
        except Exception:
            names = list(feature_cols)

    coefs = np.ravel(estimator.coef_)
    if len(coefs) != len(names):
        names = ["f{}".format(i) for i in range(len(coefs))]
    return pd.Series(coefs, index=names)


def _to_grid(values, col, row, shape):
    grid = np.full(shape, np.nan)
    grid[row, col] = values
    return grid


def plot_all_diagnostics(
    model,
    test_df,
    feature_cols,
    target_col="y",
    threshold=0.5,
    full_df=None,
    glacier_col="GLACIER_NR",
    x_col="x",
    y_col="y_coord",
    pixel=10,
    save_path="glacier_diagnostics.png",
):
    """Nine-panel diagnostic figure for a binary glacier classifier.

    threshold must be the value chosen on the cross-validation folds, not
    one read off panel 6 of this figure.
    """
    y_true = test_df[target_col].to_numpy().astype(int)
    proba = model.predict_proba(test_df[feature_cols])[:, 1]
    y_pred = (proba >= threshold).astype(int)

    bal_acc = balanced_accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    iou = jaccard_score(y_true, y_pred)
    brier = brier_score_loss(y_true, proba)
    prevalence = y_true.mean()

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(
        "Logistic regression, glacier / not glacier - test set diagnostics\n"
        "IoU: {:.4f}  |  F1: {:.4f}  |  Balanced accuracy: {:.4f}  |  "
        "Brier: {:.4f}  |  threshold: {:.2f}".format(
            iou, f1, bal_acc, brier, threshold
        ),
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.38, wspace=0.30)

    # 1. Confusion matrix, row-normalised
    ax1 = fig.add_subplot(gs[0, 0])
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    ax1.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax1.text(
                j,
                i,
                "{:,}\n{:.1%}".format(cm[i, j], cm_norm[i, j]),
                ha="center",
                va="center",
                fontsize=11,
                color="white" if cm_norm[i, j] > 0.5 else "black",
            )
    ax1.set_xticks([0, 1], ["pred. not glacier", "pred. glacier"])
    ax1.set_yticks([0, 1], ["not glacier", "glacier"])
    ax1.set_title("Confusion matrix (row-normalised)")

    # 2. ROC
    ax2 = fig.add_subplot(gs[0, 1])
    fpr, tpr, _ = roc_curve(y_true, proba)
    ax2.plot(fpr, tpr, color="#1a6bb0", linewidth=2,
             label="AUC = {:.4f}".format(auc(fpr, tpr)))
    ax2.plot([0, 1], [0, 1], "r--", linewidth=1.2, label="Chance")
    ax2.set_xlabel("False positive rate")
    ax2.set_ylabel("True positive rate")
    ax2.set_title("ROC curve")
    ax2.legend(fontsize=9, loc="lower right")

    # 3. Precision-recall
    ax3 = fig.add_subplot(gs[0, 2])
    prec, rec, _ = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    ax3.plot(rec, prec, color="#5b8a3c", linewidth=2,
             label="AP = {:.4f}".format(ap))
    ax3.axhline(prevalence, color="red", linestyle="--", linewidth=1.2,
                label="Prevalence = {:.1%}".format(prevalence))
    ax3.set_xlabel("Recall")
    ax3.set_ylabel("Precision")
    ax3.set_title("Precision-recall curve")
    ax3.legend(fontsize=9, loc="lower left")

    # 4. Calibration
    ax4 = fig.add_subplot(gs[1, 0])
    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=20,
                                            strategy="quantile")
    ax4.plot(mean_pred, frac_pos, "o-", color="#1a6bb0", linewidth=1.5,
             markersize=4, label="Model")
    ax4.plot([0, 1], [0, 1], "r--", linewidth=1.2, label="Perfect calibration")
    ax4.set_xlabel("Mean predicted probability")
    ax4.set_ylabel("Observed frequency of glacier")
    ax4.set_title("Calibration (reliability diagram)")
    ax4.legend(fontsize=9)

    # 5. Predicted probability by true class
    ax5 = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0, 1, 61)
    ax5.hist(proba[y_true == 0], bins=bins, alpha=0.55, color="#e07b39",
             density=True, label="not glacier")
    ax5.hist(proba[y_true == 1], bins=bins, alpha=0.55, color="#1a6bb0",
             density=True, label="glacier")
    ax5.axvline(threshold, color="red", linestyle="--", linewidth=1.5,
                label="threshold = {:.2f}".format(threshold))
    ax5.set_xlabel("Predicted probability of glacier")
    ax5.set_ylabel("Density")
    ax5.set_title("Predicted probability by true class")
    ax5.legend(fontsize=9)

    # 6. Threshold sweep
    ax6 = fig.add_subplot(gs[1, 2])
    grid = np.linspace(0.02, 0.98, 97)
    sweep = []
    for t in grid:
        pred_t = (proba >= t).astype(int)
        sweep.append(
            (
                jaccard_score(y_true, pred_t, zero_division=0),
                f1_score(y_true, pred_t, zero_division=0),
                balanced_accuracy_score(y_true, pred_t),
            )
        )
    sweep = np.array(sweep)
    ax6.plot(grid, sweep[:, 0], color="#1a6bb0", linewidth=2, label="IoU")
    ax6.plot(grid, sweep[:, 1], color="#5b8a3c", linewidth=1.5, label="F1")
    ax6.plot(grid, sweep[:, 2], color="#e07b39", linewidth=1.5,
             label="Balanced accuracy")
    ax6.axvline(threshold, color="red", linestyle="--", linewidth=1.5,
                label="threshold chosen on CV")
    ax6.set_xlabel("Decision threshold")
    ax6.set_ylabel("Score")
    ax6.set_title("Metrics vs threshold (diagnostic only)")
    ax6.legend(fontsize=9)

    # 7. Standardised coefficients
    ax7 = fig.add_subplot(gs[2, 0])
    coefs = _get_coefficients(model, feature_cols)
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(20)
    top = top.iloc[::-1]
    ax7.barh(
        np.arange(len(top)),
        top.to_numpy(),
        color=["#1a6bb0" if v > 0 else "#e07b39" for v in top],
        alpha=0.85,
    )
    ax7.set_yticks(np.arange(len(top)), top.index, fontsize=8)
    ax7.axvline(0, color="black", linewidth=0.8)
    ax7.set_xlabel("Coefficient (log-odds per 1 SD)")
    ax7.set_title("Top 20 coefficients by absolute size")

    # 8. Per-glacier recall
    ax8 = fig.add_subplot(gs[2, 1])
    if glacier_col in test_df.columns:
        gl = test_df.loc[y_true == 1, [glacier_col]].copy()
        gl["correct"] = y_pred[y_true == 1]
        per_glacier = gl.groupby(glacier_col)["correct"].agg(["mean", "size"])
        per_glacier = per_glacier.sort_values("mean")
        labels = [
            "{:.0f} (n={:,})".format(idx, int(r["size"]))
            for idx, r in per_glacier.iterrows()
        ]
        ax8.barh(np.arange(len(per_glacier)), per_glacier["mean"].to_numpy(),
                 color="#e07b39", alpha=0.85)
        ax8.set_yticks(np.arange(len(per_glacier)), labels, fontsize=8)
        ax8.axvline(
            (y_pred[y_true == 1]).mean(),
            color="darkred",
            linestyle="--",
            linewidth=1.2,
            label="Overall recall",
        )
        ax8.set_xlim(0, 1)
        ax8.set_xlabel("Recall (share of glacier pixels found)")
        ax8.set_title("Recall by glacier, worst first")
        ax8.legend(fontsize=9, loc="lower right")
    else:
        ax8.set_axis_off()

    # 9. Spatial error map
    ax9 = fig.add_subplot(gs[2, 2])
    extent_df = full_df if full_df is not None else test_df
    x0 = extent_df[x_col].min()
    y1 = extent_df[y_col].max()
    n_cols = int(round((extent_df[x_col].max() - x0) / pixel)) + 1
    n_rows = int(round((y1 - extent_df[y_col].min()) / pixel)) + 1

    col = ((test_df[x_col] - x0) / pixel).round().astype(int).to_numpy()
    row = ((y1 - test_df[y_col]) / pixel).round().astype(int).to_numpy()

    code = np.where(
        (y_true == 1) & (y_pred == 1), 3,
        np.where((y_true == 0) & (y_pred == 1), 2,
                 np.where((y_true == 1) & (y_pred == 0), 1, 0)),
    )
    err_grid = _to_grid(code.astype(float), col, row, (n_rows, n_cols))
    cmap = ListedColormap(["#d9d9d9", "#e07b39", "#c0392b", "#1a6bb0"])
    ax9.imshow(err_grid, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    ax9.set_title("Spatial errors on test blocks")
    ax9.set_axis_off()
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=c)
        for c in ["#1a6bb0", "#c0392b", "#e07b39", "#d9d9d9"]
    ]
    ax9.legend(
        handles,
        ["true positive", "false positive", "false negative", "true negative"],
        fontsize=8,
        loc="lower right",
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print("Saved to {}".format(save_path))
    plt.close(fig)

    return {
        "iou": iou,
        "f1": f1,
        "balanced_accuracy": bal_acc,
        "brier": brier,
        "roc_auc": auc(fpr, tpr),
        "average_precision": ap,
        "confusion_matrix": cm,
        "coefficients": coefs,
    }