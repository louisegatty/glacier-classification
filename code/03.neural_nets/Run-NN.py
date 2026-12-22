#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train the U-Net on the glacier data and produce the test-set diagnostics.

@author: antonioraphael
"""

import copy

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from UNet import (feature_columns, build_grids, normalise,
                  add_validation_blocks, patch_origins, GlacierPatches,
                  UNet, BCEDiceLoss, train, validation,
                  predict_full, best_threshold)
import glacier_eval as ev

CSV = ("/Users/antonioraphael/Documents/PROJECT-CLONES/"
       "glacier-classification/data/processed/Glaciers-NN-Features.csv")


# =====================================================================
# Data
# =====================================================================

df = pd.read_csv(CSV, sep="\t")
FEATURES = feature_columns(df)
print(f"{len(FEATURES)} features")

# the long table becomes one image per feature
X, y, split = build_grids(df, FEATURES)

# take a quarter of the training blocks for validation, then standardise on
# what is left, so the validation pixels stay out of the scaler
split, val_blocks = add_validation_blocks(df, split, val_frac=0.25, seed=0)
print(f"validation blocks: {val_blocks}")

X, mean, sd = normalise(X, split)

# corners of every patch lying entirely inside the training / validation blocks
train_origins = patch_origins(split, "train", stride=8)
val_origins = patch_origins(split, "val", stride=8)
print(f"{len(train_origins)} training patches / {len(val_origins)} validation patches")


# =====================================================================
# Net + training parameters
# =====================================================================

num_epochs = 120        # maximum passes over the training data
batch_size = 32         # patches per mini batch
lr = 0.001              # learning rate
weight_decay = 1e-4     # L2 penalty on the weights
patience = 15           # stop if validation has not improved for this many epochs

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"training on {device}")

trainset = GlacierPatches(X, y, train_origins)
valset = GlacierPatches(X, y, val_origins)
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
valloader = DataLoader(valset, batch_size=batch_size)


# =====================================================================
# Model, loss, optimizer
# =====================================================================

net = UNet(in_channels=len(FEATURES)).to(device)
criterion = BCEDiceLoss()
optimizer = optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

# the learning rate follows a cosine from lr down to 0 over num_epochs, which
# takes large steps early and small ones once the model is close
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

n_params = sum(p.numel() for p in net.parameters())
print(f"{n_params:,} parameters")


# =====================================================================
# Training loop
# =====================================================================

# The validation loss is what decides when to stop and which weights to keep.
# Without this the model would be served from its last epoch, which on this
# data is well past the point where it starts memorising the training patches.
history = {"train": [], "val": []}
best_loss = float("inf")
best_state = None
best_epoch = None
epochs_since_best = 0

for epoch in range(num_epochs):
    train_loss = train(net, trainloader, criterion, optimizer,
                       epoch, num_epochs, device)
    val_loss = validation(net, valloader, criterion, device)
    scheduler.step()

    history["train"].append(train_loss)
    history["val"].append(val_loss)

    if val_loss < best_loss:
        best_loss = val_loss
        best_state = copy.deepcopy(net.state_dict())
        best_epoch = epoch + 1
        epochs_since_best = 0
        marker = " *"
    else:
        epochs_since_best += 1
        marker = ""

    print(f"epoch {epoch + 1:3d}/{num_epochs}  "
          f"train {train_loss:.4f}  val {val_loss:.4f}{marker}")

    if epochs_since_best >= patience:
        print(f"no improvement for {patience} epochs, stopping")
        break

net.load_state_dict(best_state)
print(f"restored epoch {best_epoch} (val loss {best_loss:.4f})")


# =====================================================================
# Prediction and evaluation
# =====================================================================

# slide the network over the whole scene and average the overlaps
proba = predict_full(net, X, stride=8, device=device)

# the cut-off is chosen on the validation blocks, never on the test blocks
threshold, val_iou = best_threshold(proba, y, split, which="val")
print(f"threshold {threshold:.2f} | validation IoU {val_iou:.4f}")

# the probability grid, put back onto the rows of df
col = ((df["x"] - df["x"].min()) / 10).round().astype(int).to_numpy()
row = ((df["y_coord"].max() - df["y_coord"]) / 10).round().astype(int).to_numpy()
proba_rows = proba[row, col]

# permutation importance: shuffle one channel at a time and see what breaks
importances = ev.importance_grid(net, X, y, split, FEATURES, threshold,
                                 device=device, stride=16)

ev.plot_maps(df, proba_rows, threshold, "U-Net")
fig, metrics = ev.plot_diagnostics(df, proba_rows, threshold, "U-Net",
                                   importances)
print({k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})

# save what the joint comparison needs
np.save("proba_unet.npy", proba_rows)
print(f"threshold for the shared table: {threshold:.2f}")

ev.metrics_table(df, {"U-Net": (proba_rows, threshold)}).to_csv(ev.output_path("metrics_unet.csv", "U-Net"))