#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  1 17:34:55 2026

@author: antonioraphael
"""
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.metrics import jaccard_score
import sys
sys.path.append("/Users/antonioraphael/Documents/PROJECT-CLONES/glacier-classification/code/01.interpretable_methods/")
import glacier_eval as ev

OUT = "/Users/antonioraphael/Documents/PROJECT-CLONES/glacier-classification/code/01.interpretable_methods/"

df = pd.read_csv("/Users/antonioraphael/Documents/PROJECT-CLONES/glacier-classification/data/processed/Glaciers-NN-Features.csv", sep = '\t')

df = df.drop(columns = ["GLACIER_NR", "SCL", "brightness_vis", "brightness_all"])

df = df[['y'] + [c for c in df.columns if c != 'y']]

df.ratio_red_swir = df['ratio_red_swir'].astype(int) + .001
df.ratio_nir_swir = df['ratio_nir_swir'].astype(int) + .001

df.ratio_red_swir = np.log2(df['ratio_red_swir'])
df.ratio_nir_swir = np.log2(df['ratio_nir_swir'])

df["ndsi_hillshare"] = df.NDSI * df.hillshade

train = df[df['split'] == "train"]
test = df[df['split'] == "test"]

#features = (
#    ["B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12"]
#    + ["NDSI","NDVI","NDWI","NDGI","ratio_red_swir","ratio_nir_swir"]
#    + ["texture_B08","texture_NDSI","is_shadow"]
#    + ["elevation","slope","aspect_cos","aspect_sin",
#       "northness","eastness","hillshade","roughness"]
#)

# features = (
#     ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
#     + ["NDSI", "NDVI", "NDWI", "NDGI", "ratio_red_swir", "ratio_nir_swir"]
#     + ["texture_B08", "texture_NDSI", "is_shadow"]
#     + ["elevation", "slope", "aspect_cos", "aspect_sin",
#        "northness", "eastness", "hillshade", "roughness"]
#     + ["NDSI_dev_3", "NDSI_dev_9", "NDSI_sd_9"]
#     + ["B11_dev_3", "B11_dev_9", "B11_sd_3", "B11_sd_9"]
#     + ["elevation_dev_3", "elevation_dev_9",
#        "elevation_sd_3", "elevation_sd_9"]
#     + ["ratio_red_swir_dev_3", "ratio_red_swir_dev_9",
#        "ratio_red_swir_sd_3", "ratio_red_swir_sd_9"]
#     + ["B12_dev_3", "B12_dev_9", "B12_sd_3", "B12_sd_9"]
#     + ["B02_dev_3", "B02_dev_9", "B02_sd_3", "B02_sd_9"]
#     + ["slope_dev_3", "slope_dev_9", "slope_sd_3", "slope_sd_9"]
#     + ["hillshade_dev_3", "hillshade_dev_9",
#        "hillshade_sd_3", "hillshade_sd_9"]
#     + ["NDSI_grad"]
# ) Tried but made model perform worse, feature ablation

features = (
    ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
    + ["NDSI", "NDVI", "NDWI", "NDGI", "ratio_red_swir", "ratio_nir_swir"]
    + ["texture_B08", "texture_NDSI", "is_shadow"]
    + ["elevation", "slope", "aspect_cos", "aspect_sin",
       "northness", "eastness", "hillshade", "roughness"]
    + ["NDSI_dev_3", "NDSI_dev_9", "NDSI_sd_9"]
    + ["B11_dev_3", "B11_dev_9", "B11_sd_3", "B11_sd_9"]
    + ["elevation_dev_3", "elevation_dev_9",
       "elevation_sd_3", "elevation_sd_9"]
    + ["NDSI_grad"]
)                                    # 39, plus the interaction = 40



X_train, y_train, groups = train[features], train["y"], train["block"]


def add_interaction(X):
    X = X.copy()
    X["NDSI_x_hillshade"] = X["NDSI"] * X["hillshade"]
    return X


pipe = Pipeline([
    ("scale", StandardScaler().set_output(transform="pandas")),
    ("inter", FunctionTransformer(
        add_interaction,
        feature_names_out=lambda _, names: list(names) + ["NDSI_x_hillshade"])),
    ("lr", LogisticRegression(l1_ratio=0.0, solver="lbfgs", max_iter=2000)),
])

cv = GroupKFold(n_splits=7)

search = GridSearchCV(pipe, {"lr__C": np.logspace(-3, 2, 11)},
                      scoring="average_precision", cv=cv, n_jobs=-1)

search.fit(X_train, y_train, groups=groups)

oof = cross_val_predict(search.best_estimator_, X_train, y_train,
                        groups=groups, cv=cv, method="predict_proba")[:, 1]
grid = np.linspace(0.05, 0.95, 181)
ious = [jaccard_score(y_train, (oof >= t).astype(int), zero_division=0)
        for t in grid]
best_threshold = float(grid[int(np.argmax(ious))])

print(search.best_params_, round(best_threshold, 3))


# ---------------------------------------------------------------- diagnostics

# probabilities for every row of df, which is what glacier_eval expects
proba = search.best_estimator_.predict_proba(df[features])[:, 1]

# permutation importance, the measure every model in the team report shares
importances = ev.importance_table(search.best_estimator_, df, features,
                                  best_threshold)

ev.plot_maps(df, proba, best_threshold, "Logistic regression",
             save_path=OUT + "maps_logistic_regression.png")

fig, results = ev.plot_diagnostics(df, proba, best_threshold,
                                   "Logistic regression", importances,
                                   save_path=OUT + "diagnostics_logistic_regression.png")

print({k: round(v, 4) for k, v in results.items()
       if isinstance(v, float)})
ev.metrics_table(df, {"Logistic regression": (proba, best_threshold)}).to_csv(
    ev.output_path("metrics_logistic_regression.csv", "Logistic regression"))

# save what the joint comparison table needs
np.save(OUT + "proba_logreg.npy", proba)
print(f"threshold for the shared table: {best_threshold:.3f}")
np.save(OUT + "oof_logreg.npy", oof)
