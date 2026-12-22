"""Common diagnostics for the glacier classification project.

Every model in the team report goes through this file, so the numbers are
computed the same way for all of them. The only thing a model has to supply
is a vector of predicted probabilities, one per row of the dataframe, plus a
decision threshold. That keeps the module independent of whether the model is
a logistic regression, a U-Net, a random forest or anything else.

What it produces:

    metrics_table(results)        the summary table, one row per model
    metrics_comparison(table)     the same table as grouped bars
    roc_comparison(results)       every model's ROC curve on one axes
    plot_maps(...)                the three maps for one model
    plot_diagnostics(...)         ROC, confusion matrix and importances
    importance_table(...)         permutation importance, tabular models
    importance_grid(...)          permutation importance, the U-Net

Typical use:

    results = {
        "Logistic regression": (proba_lr, 0.28),
        "U-Net":               (proba_un, 0.44),
    }
    table = metrics_table(df, results)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib import gridspec
from matplotlib.colors import ListedColormap

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    jaccard_score,
    average_precision_score,
)

PIXEL = 10

# every figure goes to <repo>/outputs/<model folder>/, whatever path the caller gives
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs"
MODEL_DIRS = {"logistic regression": "01.logistic_regression", "decision tree": "02.decision_tree",
              "xgboost": "03.xgboost", "mlp": "04.MLP", "u-net": "05.U_Net", "ensemble": "06.ensemble"}

def output_path(save_path, model_name=None):
    folder = OUTPUT_DIR
    for key, sub in MODEL_DIRS.items():
        if model_name and model_name.lower().startswith(key):
            folder = OUTPUT_DIR / sub
            break
    folder.mkdir(parents=True, exist_ok=True)
    return folder / Path(save_path).name

# =====================================================================
# 1. The metrics
# =====================================================================

def compute_metrics(y_true, proba, threshold):
    """Every agreed statistic for one model, as a dictionary.

    Precision, recall, F1 and IoU all depend on the threshold. Balanced
    accuracy does too. ROC AUC and average precision do not: they summarise
    the ranking across every possible threshold, which makes them the right
    numbers to compare models that were thresholded differently.
    """
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    y_pred = (proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": threshold,
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "iou": jaccard_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc(*roc_curve(y_true, proba)[:2]),
        "average_precision": average_precision_score(y_true, proba),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def metrics_table(df, results, target_col="y", split_col="split",
                  split_value="test", decimals=4):
    """One row per model, scored on the test pixels only.

    results maps a model name to (probabilities, threshold), where the
    probabilities are aligned to the rows of df.
    """
    test = (df[split_col] == split_value).to_numpy()
    y_true = df[target_col].to_numpy()[test]

    rows = {}
    for name, (proba, threshold) in results.items():
        rows[name] = compute_metrics(y_true, np.asarray(proba)[test], threshold)

    table = pd.DataFrame(rows).T
    counts = ["true_negative", "false_positive", "false_negative", "true_positive"]
    table[counts] = table[counts].astype(int)
    return table.round(decimals)


# =====================================================================
# 2. Comparison figures, across models
# =====================================================================

def metrics_comparison(table, metrics=("balanced_accuracy", "precision",
                                       "recall", "f1", "iou", "roc_auc"),
                       save_path="metrics_comparison.png"):
    """The summary table as grouped bars, one group per metric."""
    models = list(table.index)
    x = np.arange(len(metrics))
    width = 0.8 / len(models)

    fig, ax = plt.subplots(figsize=(1.6 * len(metrics) + 2, 4.5))
    for i, model in enumerate(models):
        values = [table.loc[model, m] for m in metrics]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, values, width,
                      label=model)
        ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ") for m in metrics], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("score on the test blocks")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title("Model comparison", fontweight="bold")

    fig.tight_layout()
    save_path = output_path(save_path)
    fig.savefig(save_path, dpi=150)
    return fig


def roc_comparison(df, results, target_col="y", split_col="split",
                   split_value="test", save_path="roc_comparison.png"):
    """Every model's ROC curve on one axes.

    A point on the curve is one threshold: how many glacier pixels the model
    finds against how many non-glacier pixels it wrongly flags. A model whose
    curve sits above another's ranks pixels better at every operating point,
    whatever threshold either one ends up using.
    """
    test = (df[split_col] == split_value).to_numpy()
    y_true = df[target_col].to_numpy()[test].astype(int)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, (proba, _) in results.items():
        fpr, tpr, _ = roc_curve(y_true, np.asarray(proba)[test])
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc(fpr, tpr):.4f})")

    ax.plot([0, 1], [0, 1], "r--", linewidth=1.2, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves", fontweight="bold")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    save_path = output_path(save_path)
    fig.savefig(save_path, dpi=150)
    return fig


# =====================================================================
# 3. The six-panel report for one model
# =====================================================================

def plot_maps(df, proba, threshold, model_name, save_path=None):
    """The three agreed maps: inventory, prediction, errors.

    This is the team's map code. The only changes are the ones needed to make
    it a function: the row and column lookup is built from df inside here
    rather than at module level, y_pred is derived from the probabilities and
    the threshold, the middle title takes the model name, and the figure is
    saved and returned instead of shown.
    """
    PIXEL = 10
    col = ((df["x"] - df["x"].min()) / PIXEL).round().astype(int).to_numpy()
    row = ((df["y_coord"].max() - df["y_coord"]) / PIXEL).round().astype(int).to_numpy()
    n_rows, n_cols = row.max() + 1, col.max() + 1

    def to_grid(values):
        # puts a column of the table back into image form
        grid = np.full((n_rows, n_cols), np.nan)
        grid[row, col] = values
        return grid

    # 0 = correct, 1 = false positive, 2 = false negative, only for test pixels (NaN elsewhere)
    is_test = (df["split"] == "test").to_numpy()
    y_true = df.loc[is_test, "y"].to_numpy()
    y_pred = (np.asarray(proba)[is_test] >= threshold).astype(int)
    error = np.full(len(df), np.nan)
    error[is_test] = np.where(y_pred == y_true, 0, np.where(y_pred == 1, 1, 2))

    true_label = np.where(is_test, df["y"], np.nan)
    predicted = np.full(len(df), np.nan)
    predicted[is_test] = y_pred

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(to_grid(true_label), cmap="Blues", vmin=-0.3, vmax=1)
    axes[0].set_title("Inventory (test pixels)")
    axes[1].imshow(to_grid(predicted), cmap="Blues", vmin=-0.3, vmax=1)
    axes[1].set_title(model_name)
    axes[2].imshow(to_grid(error), cmap=ListedColormap(["whitesmoke", "orange", "purple"]), vmin=0, vmax=2)
    axes[2].set_title("Errors: false positive (orange), false negative (purple)")
    for ax in axes:
        ax.contour(to_grid(df["y"].to_numpy()), levels=[0.5], colors="red", linewidths=0.6)
        ax.set_axis_off()
    plt.tight_layout()

    save_path = save_path or f"maps_{model_name.lower().replace(' ', '_')}.png"
    save_path = output_path(save_path, model_name)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"saved {save_path}")
    return fig


def plot_diagnostics(df, proba, threshold, model_name, importances=None,
                     target_col="y", split_col="split", split_value="test",
                     save_path=None):
    """ROC curve, confusion matrix and feature importances for one model."""
    test = (df[split_col] == split_value).to_numpy()
    y_true = df[target_col].to_numpy()[test].astype(int)
    p = np.asarray(proba)[test]
    y_pred = (p >= threshold).astype(int)

    m = compute_metrics(y_true, p, threshold)
    save_path = save_path or f"diagnostics_{model_name.lower().replace(' ', '_')}.png"
    save_path = output_path(save_path, model_name)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        f"{model_name} - test set diagnostics\n"
        f"Balanced accuracy: {m['balanced_accuracy']:.4f}  |  "
        f"IoU: {m['iou']:.4f}  |  F1: {m['f1']:.4f}  |  "
        f"AUC: {m['roc_auc']:.4f}  |  threshold: {threshold:.2f}",
        fontsize=13, fontweight="bold",
    )

    # --- ROC
    ax = axes[0]
    fpr, tpr, _ = roc_curve(y_true, p)
    ax.plot(fpr, tpr, color="#1a6bb0", linewidth=2,
            label=f"AUC = {m['roc_auc']:.4f}")
    ax.plot([0, 1], [0, 1], "r--", linewidth=1.2, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)

    # --- confusion matrix
    ax = axes[1]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{cm_norm[i, j]:.1%}",
                    ha="center", va="center", fontsize=11,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1], ["pred. not glacier", "pred. glacier"])
    ax.set_yticks([0, 1], ["not glacier", "glacier"])
    ax.set_title("Confusion matrix (row-normalised)")

    # --- feature importances
    ax = axes[2]
    if importances is None or len(importances) == 0:
        ax.text(0.5, 0.5, "no importances supplied", ha="center", va="center",
                fontsize=10, transform=ax.transAxes)
        ax.set_axis_off()
    else:
        top = importances.reindex(
            importances.abs().sort_values(ascending=False).index).head(15)
        top = top.iloc[::-1]
        ax.barh(np.arange(len(top)), top.to_numpy(),
                color=["#1a6bb0" if v > 0 else "#e07b39" for v in top],
                alpha=0.85)
        ax.set_yticks(np.arange(len(top)), top.index, fontsize=8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("importance")
        ax.set_title("Top 15 features")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"saved {save_path}")
    return fig, m


# =====================================================================
# 4. Feature importance, the same way for every model
# =====================================================================
#
# Coefficients only exist for a linear model, so they cannot be the common
# measure. Permutation importance can: shuffle one feature, see how much the
# score falls, put it back. A large drop means the model was relying on that
# feature. It works for any model that can make a prediction, which is the
# point.

def _score(y_true, proba, threshold, metric):
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y_true, (proba >= threshold).astype(int))
    if metric == "iou":
        return jaccard_score(y_true, (proba >= threshold).astype(int),
                             zero_division=0)
    if metric == "roc_auc":
        return auc(*roc_curve(y_true, proba)[:2])
    raise ValueError("metric must be balanced_accuracy, iou or roc_auc")


def importance_table(model, df, features, threshold, target_col="y",
                     split_col="split", split_value="test",
                     metric="balanced_accuracy", n_repeats=3, seed=0):
    """Permutation importance for a model that predicts from a dataframe.

    Works for the logistic regression and for anything else with the same
    predict_proba interface, such as a random forest or a boosting model.
    """
    rng = np.random.default_rng(seed)
    test = df[df[split_col] == split_value].copy()
    y_true = test[target_col].to_numpy().astype(int)

    base = _score(y_true, model.predict_proba(test[features])[:, 1],
                  threshold, metric)

    drops = {}
    for name in features:
        original = test[name].to_numpy().copy()
        scores = []
        for _ in range(n_repeats):
            test[name] = rng.permutation(original)
            scores.append(_score(y_true,
                                 model.predict_proba(test[features])[:, 1],
                                 threshold, metric))
        test[name] = original
        drops[name] = base - np.mean(scores)

    return pd.Series(drops).sort_values(ascending=False)


def importance_grid(net, X, y, split, features, threshold, device="cpu",
                    stride=16, metric="balanced_accuracy", seed=0):
    """Permutation importance for the U-Net, on the image stack.

    One channel is shuffled across the whole scene at a time, which breaks
    both its values and its spatial structure, then the scene is predicted
    again. A larger stride makes this bearable: a full pass per feature at
    stride 8 is slow, and the ranking is stable at 16.
    """
    from UNet import predict_full

    rng = np.random.default_rng(seed)
    test = split == "test"
    y_true = y[test].astype(int)

    base = _score(y_true, predict_full(net, X, stride=stride, device=device)[test],
                  threshold, metric)

    drops = {}
    for i, name in enumerate(features):
        original = X[i].copy()
        flat = original.ravel().copy()
        rng.shuffle(flat)
        X[i] = flat.reshape(original.shape)

        proba = predict_full(net, X, stride=stride, device=device)
        drops[name] = base - _score(y_true, proba[test], threshold, metric)

        X[i] = original        # always put the channel back

    return pd.Series(drops).sort_values(ascending=False)
