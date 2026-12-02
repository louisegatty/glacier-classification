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
from glacier_diagnostics import plot_all_diagnostics

df = pd.read_csv("/Users/antonioraphael/Documents/PROJECT-CLONES/glacier-classification/data/processed/glaciers_2015_split.csv")

df = df.drop(columns = ["GLACIER_NR", "SCL", "brightness_vis", "brightness_all"])

df = df[['y'] + [c for c in df.columns if c != 'y']]

df.ratio_red_swir = df['ratio_red_swir'].astype(int) + .001
df.ratio_nir_swir = df['ratio_nir_swir'].astype(int) + .001

df.ratio_red_swir = np.log2(df['ratio_red_swir'])
df.ratio_nir_swir = np.log2(df['ratio_nir_swir'])

df["ndsi_hillshare"] = df.NDSI * df.hillshade

train = df[df['split'] == "train"]
test = df[df['split'] == "test"]

features = (
    ["B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12"]
    + ["NDSI","NDVI","NDWI","NDGI","ratio_red_swir","ratio_nir_swir"]
    + ["texture_B08","texture_NDSI","is_shadow"]
    + ["elevation","slope","aspect_cos","aspect_sin",
       "northness","eastness","hillshade","roughness"]
)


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


results = plot_all_diagnostics(
    model=search.best_estimator_,
    test_df=test,
    feature_cols=features,
    target_col="y",
    threshold=best_threshold,
    full_df=df,
    save_path="/Users/antonioraphael/Documents/PROJECT-CLONES/glacier-classification/code/01.interpretable_methods/logreg_diagnostics.png",
)

print({k: round(v, 4) for k, v in results.items()
       if isinstance(v, float)})
