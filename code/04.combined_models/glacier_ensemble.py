#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combine the logistic regression and the U-Net into one glacier mask.

The two models make different mistakes. On the test blocks the U-Net is
conservative (few false positives, many false negatives) and the logistic
regression is generous (the reverse), so a mix of the two can beat both.

Two ways of mixing are tried:

    1. Weighted average   p = w * p_lr + (1 - w) * p_unet, then p >= t
    2. Stacking           a small logistic regression on
                          [logit(p_lr), logit(p_unet)], then p >= t

Every choice (w, t, the stacking coefficients, and which of the two to keep)
is made on the U-Net's VALIDATION blocks, never on the test blocks:

    - the U-Net never trained on those blocks (they only decided early
      stopping and its threshold), so its probabilities there are honest;
    - the logistic regression DID train on them, so for those pixels we use
      its out-of-fold probabilities (oof_logreg.npy), where each pixel was
      predicted by a model that had not seen its block.

The test blocks are scored once, at the end.

Run order (Spyder):
    1. 01.interpretable_methods/glacier_logistic.py  -> proba_logreg.npy, oof_logreg.npy
    2. 03.neural_nets/Run-NN.py                      -> proba_unet.npy
    3. this file

@author: antonioraphael
"""

import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

ROOT = "/Users/antonioraphael/Documents/PROJECT-CLONES/glacier-classification/"
LR_DIR = ROOT + "code/01.interpretable_methods/"
NN_DIR = ROOT + "code/03.neural_nets/"
OUT = ROOT + "code/04.combined_models/"
CSV = ROOT + "data/processed/Glaciers-NN-Features.csv"

sys.path.append(NN_DIR)
import glacier_eval as ev                                   # noqa: E402
from UNet import build_grids, add_validation_blocks         # noqa: E402

GRID = np.linspace(0.05, 0.95, 181)     # thresholds tried, steps of 0.005
WEIGHTS = np.round(np.linspace(0, 1, 21), 2)   # w = share of the LR, steps of 0.05


# =====================================================================
# Data and the two models' probabilities
# =====================================================================

df = pd.read_csv(CSV, sep="\t")

proba_lr = np.load(LR_DIR + "proba_logreg.npy")
proba_un = np.load(NN_DIR + "proba_unet.npy").astype(float)
oof_lr_train = np.load(LR_DIR + "oof_logreg.npy")

# Both scripts read Glaciers-NN-Features.csv and keep every row in file order,
# so the arrays should line up with df row for row. Check rather than assume.
is_train = (df["split"] == "train").to_numpy()
is_test = (df["split"] == "test").to_numpy()
assert len(proba_lr) == len(df), f"LR: {len(proba_lr)} rows, df: {len(df)}"
assert len(proba_un) == len(df), f"U-Net: {len(proba_un)} rows, df: {len(df)}"
assert len(oof_lr_train) == is_train.sum(), "oof_logreg.npy is not one value per training row"
assert not np.isnan(proba_un).any(), "U-Net probabilities contain NaN"

# A sanity check on the order: the two models should broadly agree.
r = np.corrcoef(proba_lr, proba_un)[0, 1]
print(f"correlation LR vs U-Net probabilities: {r:.3f}")
if r < 0.5:
    print("WARNING: low agreement, check that both .npy files come from the same CSV")

y = df["y"].to_numpy().astype(int)

# out-of-fold LR probabilities, put back onto every row (NaN off the training rows)
oof_lr = np.full(len(df), np.nan)
oof_lr[is_train] = oof_lr_train


# =====================================================================
# The tuning pixels: the U-Net's validation blocks
# =====================================================================

# Rebuild the split exactly as Run-NN.py did (same function, same seed).
_, _, split_grid = build_grids(df, [])
split_grid, val_blocks = add_validation_blocks(df, split_grid, val_frac=0.25, seed=0)

col = ((df["x"] - df["x"].min()) / 10).round().astype(int).to_numpy()
row = ((df["y_coord"].max() - df["y_coord"]) / 10).round().astype(int).to_numpy()
is_val = split_grid[row, col] == "val"

print(f"validation blocks: {val_blocks}")
print(f"tuning pixels: {is_val.sum()} (glacier share {y[is_val].mean():.3f})")
print(f"test pixels:   {is_test.sum()}")

y_val = y[is_val]
p_lr_val = oof_lr[is_val]
p_un_val = proba_un[is_val]
groups_val = df.loc[is_val, "block"].to_numpy()
assert not np.isnan(p_lr_val).any()


def iou_curve(y_true, p, grid=GRID):
    """IoU at every threshold in grid, in one pass."""
    pred = p[None, :] >= grid[:, None]
    truth = y_true[None, :].astype(bool)
    inter = (pred & truth).sum(axis=1)
    union = (pred | truth).sum(axis=1)
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def best_t(y_true, p):
    curve = iou_curve(y_true, p)
    i = int(np.argmax(curve))
    return float(GRID[i]), float(curve[i])


# =====================================================================
# 1. Weighted average
# =====================================================================

surface = np.array([iou_curve(y_val, w * p_lr_val + (1 - w) * p_un_val)
                    for w in WEIGHTS])          # (weights, thresholds)
wi, ti = np.unravel_index(np.argmax(surface), surface.shape)
w_best, t_avg, iou_avg_val = float(WEIGHTS[wi]), float(GRID[ti]), float(surface[wi, ti])

print("\nvalidation IoU of the weighted average, best threshold for each w")
for w, curve in zip(WEIGHTS, surface):
    print(f"  w = {w:.2f}  IoU {curve.max():.4f}  at t = {GRID[np.argmax(curve)]:.3f}")
print(f"chosen: w = {w_best:.2f}, t = {t_avg:.3f}, validation IoU {iou_avg_val:.4f}")

proba_avg = w_best * proba_lr + (1 - w_best) * proba_un


# =====================================================================
# 2. Stacking
# =====================================================================

def logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def stack_inputs(p_lr, p_un):
    return np.column_stack([logit(p_lr), logit(p_un)])


Z_val = stack_inputs(p_lr_val, p_un_val)
stacker = LogisticRegression(max_iter=1000)

# The threshold for the stacker is picked on its own out-of-fold predictions,
# grouped by block, so the validation IoU below is not flattered by refitting.
n_folds = min(5, len(np.unique(groups_val)))
if n_folds >= 2:
    oof_stack = cross_val_predict(stacker, Z_val, y_val, groups=groups_val,
                                  cv=GroupKFold(n_splits=n_folds),
                                  method="predict_proba")[:, 1]
    t_stack, iou_stack_val = best_t(y_val, oof_stack)
else:
    print("only one validation block, stacking threshold chosen in-sample")
    t_stack, iou_stack_val = None, None

stacker.fit(Z_val, y_val)
if t_stack is None:
    t_stack, iou_stack_val = best_t(y_val, stacker.predict_proba(Z_val)[:, 1])

a, b = stacker.coef_[0]
print(f"\nstacking: logit p = {stacker.intercept_[0]:.2f} "
      f"+ {a:.2f} * logit(p_lr) + {b:.2f} * logit(p_unet)")
print(f"stacking: t = {t_stack:.3f}, validation IoU {iou_stack_val:.4f} (out-of-fold)")

proba_stack = stacker.predict_proba(stack_inputs(proba_lr, proba_un))[:, 1]


# =====================================================================
# Reference points on the same validation pixels
# =====================================================================

t_lr_val, iou_lr_val = best_t(y_val, p_lr_val)
t_un_val, iou_un_val = best_t(y_val, p_un_val)
print("\nvalidation IoU, each at its best threshold on these pixels")
print(f"  LR alone      {iou_lr_val:.4f}  (t = {t_lr_val:.3f})")
print(f"  U-Net alone   {iou_un_val:.4f}  (t = {t_un_val:.3f})")
print(f"  average       {iou_avg_val:.4f}")
print(f"  stacking      {iou_stack_val:.4f}")

# the winner is decided here, on validation, before the test set is looked at
if iou_stack_val > iou_avg_val:
    chosen_name, chosen = "Ensemble (stacking)", (proba_stack, t_stack)
else:
    chosen_name, chosen = "Ensemble (average)", (proba_avg, t_avg)
print(f"kept for the report: {chosen_name}")


# =====================================================================
# Test set, scored once
# =====================================================================

# each single model at the threshold its own script chose
t_lr_own = float(GRID[int(np.argmax(iou_curve(y[is_train], oof_lr_train)))])
t_un_own = float(np.linspace(0.05, 0.95, 91)[
    int(np.argmax(iou_curve(y_val, p_un_val, np.linspace(0.05, 0.95, 91))))])

results = {
    "Logistic regression": (proba_lr, t_lr_own),
    "U-Net": (proba_un, t_un_own),
    f"Average (w={w_best:.2f})": (proba_avg, t_avg),
    "Stacking": (proba_stack, t_stack),
}
table = ev.metrics_table(df, results)
table["chosen_on_validation"] = [
    name.startswith("Average") and chosen_name.endswith("(average)")
    or name == "Stacking" and chosen_name.endswith("(stacking)")
    for name in table.index]
print("\n", table[["threshold", "precision", "recall", "iou",
                   "false_positive", "false_negative"]].to_string())
table.to_csv(ev.output_path("metrics_ensemble.csv", "Ensemble"))
print(f"saved {ev.output_path('metrics_ensemble.csv', 'Ensemble')}")

ev.plot_maps(df, chosen[0], chosen[1], chosen_name,
             save_path=OUT + "maps_ensemble.png")
fig, metrics = ev.plot_diagnostics(df, chosen[0], chosen[1], chosen_name,
                                   None, save_path=OUT + "diagnostics_ensemble.png")

np.save(OUT + "proba_ensemble.npy", chosen[0])


# =====================================================================
# Validation IoU against the weight on the LR
# =====================================================================

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(WEIGHTS, surface.max(axis=1), marker="o", ms=3)
ax.axvline(w_best, color="grey", ls="--", lw=1)
ax.set_xlabel("w, weight on the logistic regression  (0 = U-Net only, 1 = LR only)")
ax.set_ylabel("validation IoU at the best threshold")
ax.set_title("Weighted average of LR and U-Net", fontweight="bold")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT + "ensemble_weight_curve.png", dpi=150)
print(f"saved {OUT}ensemble_weight_curve.png")
