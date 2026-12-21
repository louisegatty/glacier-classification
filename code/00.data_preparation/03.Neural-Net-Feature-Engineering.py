#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 14:24:21 2026

@author: antonioraphael
"""

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter, sobel

df = pd.read_csv("/Users/antonioraphael/Documents/PROJECT-CLONES/glacier-classification/data/processed/glaciers_2015_split.csv")


# Map each row back to its (row, col) position in the 340 x 351 image
col = ((df["x"] - df["x"].min()) / 10).round().astype(int).to_numpy()
row = ((df["y_coord"].max() - df["y_coord"]) / 10).round().astype(int).to_numpy()
shape = (row.max() + 1, col.max() + 1)


def to_grid(v):
    """Rebuild a column as a 2D image, filling the dropped pixel with the mean."""
    g = np.full(shape, np.nan)
    g[row, col] = v
    return np.where(np.isnan(g), np.nanmean(g), g)


for var in ["NDSI", "elevation", "ratio_red_swir", "B02", "B11", "B12", "slope", "hillshade"]:
    g = to_grid(df[var].to_numpy())

    for size in [3, 9]:
        # Local mean and local mean of squares, via a moving-average filter
        m = uniform_filter(g, size=size, mode="reflect")
        m2 = uniform_filter(g ** 2, size=size, mode="reflect")

        # SD = sqrt(E[X^2] - E[X]^2); clip guards against tiny negatives
        sd = np.sqrt(np.clip(m2 - m ** 2, 0, None))

        df[f"{var}_mean_{size}"] = m[row, col]        # smoothed neighbourhood value
        df[f"{var}_sd_{size}"] = sd[row, col]         # local heterogeneity
        df[f"{var}_dev_{size}"] = g[row, col] - m[row, col]   # boundary detector

# Edge strength of NDSI: magnitude of the horizontal and vertical gradients
g = to_grid(df["NDSI"].to_numpy())
df["NDSI_grad"] = np.hypot(sobel(g, axis=0), sobel(g, axis=1))[row, col]

# Source - https://stackoverflow.com/a/16923367
# Posted by Andy Hayden, modified by community. See post 'Timeline' for change history
# Retrieved 2026-12-08, License - CC BY-SA 4.0

df.to_csv("/Users/antonioraphael/Documents/PROJECT-CLONES/glacier-classification/data/processed/Glaciers-NN-Features.csv", sep='\t', encoding='utf-8', index=False, header=True)
