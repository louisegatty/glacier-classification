# Glacier Mapping in the Aosta Valley

Pixel-level classification of glacier ice from Sentinel-2 imagery and terrain data, comparing interpretable, ensemble and neural network methods.

**Authors:** Louise Gatty, Antonio Raphael, Anne Thébaud

Final project for the Applied Statistical Learning module, December 2026.

## Overview

Each observation is one 10 m x 10 m pixel of a Sentinel-2 image taken on 29 August 2015. The task is to predict whether that pixel is glacier, using the outlines of a published glacier inventory as ground truth.

Clean ice is easy to detect: it is bright in visible light and dark in the shortwave infrared, so a threshold on a spectral index finds most of it. The hard part is ice in shadow or under debris. In this scene, 61% of glacier pixels are classed as shadow by the European Space Agency's own scene classification. We test how much machine learning improves on the simple thresholds.

![MLP predictions on the test blocks](outputs/04.MLP/maps_mlp.png)

*Test blocks only: inventory labels, MLP predictions and errors. Red lines are the inventory outlines.*

## Results

All scores are computed on the same 29,550 held-out test pixels, 18% of which are glacier.

| Method | Threshold | Balanced accuracy | Precision | Recall | F1 | IoU | ROC AUC |
|---|---|---|---|---|---|---|---|
| Red / SWIR > 3 | n/a | 0.784 | 0.895 | 0.584 | 0.706 | 0.546 | n/a |
| NDSI > 0.4 | n/a | 0.813 | 0.864 | 0.648 | 0.741 | 0.588 | n/a |
| Decision tree (depth 3) | 0.500 | 0.894 | 0.640 | 0.899 | 0.748 | 0.597 | 0.955 |
| U-Net | 0.210 | 0.860 | 0.851 | 0.749 | 0.797 | 0.662 | 0.961 |
| XGBoost | 0.500 | 0.916 | 0.716 | 0.912 | 0.802 | 0.670 | 0.976 |
| Logistic regression | 0.280 | 0.915 | 0.785 | 0.884 | 0.832 | 0.712 | 0.977 |
| Ensemble (logistic regression + U-Net)* | 0.315 | 0.910 | 0.807 | 0.865 | 0.835 | 0.716 | 0.978 |
| **MLP** | 0.285 | **0.917** | 0.811 | 0.880 | **0.844** | **0.730** | **0.980** |

IoU (intersection over union) is the overlap between predicted and true glacier area, divided by the total area covered by either. The two tree models use class weights and a fixed threshold of 0.5. The other models use a threshold chosen on validation data to maximise IoU.

\* Computed with an earlier version of the U-Net than the one in the U-Net row.

- **The MLP performs best**, with a single hidden layer of 32 neurons. Across five random seeds its IoU ranges from 0.727 to 0.742.
- **Its advantage over the logistic regression comes from shaded pixels**, where IoU is 0.781 against 0.750. Outside shadow, the logistic regression does better (0.600 against 0.573).
- **The U-Net is the most conservative trained model**: it has the highest precision and the lowest recall.
- **Remaining errors** fall mostly along glacier margins, and on one patch south-east of the central glacier, probably remaining snow.

## Data

| Source | Use |
|---|---|
| Sentinel-2 L2A, tile T32TLR, 29 August 2015 | Ten spectral bands |
| Copernicus DEM (GLO-30) | Elevation, slope, aspect, hillshade, roughness |
| Paul et al. (2020) glacier inventory | Glacier labels |

The layers were combined in QGIS. The study area covers about 3.5 km x 3.4 km in the Aosta Valley, Italy (around 45.57° N, 7.08° E). It contains 119,339 usable pixels and ten glaciers.

The prepared dataset has 29 explanatory variables: the ten bands, spectral indices and ratios, brightness, texture, a shadow indicator and topography. A second step adds neighbourhood features, which measure how a pixel differs from its surroundings in 3 x 3 and 9 x 9 windows.

## Method

**Spatial split.** Neighbouring pixels are near-copies of each other, so a random split would leak information into the test set. We cut the area into 49 blocks of about 500 m x 500 m and hold out 12 of them. Training pixels within 90 m of a test block are dropped.

| Split | Pixels | Glacier share |
|---|---|---|
| Train | 76,208 | 17.8% |
| Buffer (unused) | 13,581 | 23.3% |
| Test | 29,550 | 18.0% |

**Tuning.** Hyperparameters of the pixel-level models are chosen by cross-validation on whole blocks. The U-Net sets aside a quarter of the training blocks for early stopping and threshold selection.

| Model | Input |
|---|---|
| Decision tree | 29 base features |
| Logistic regression | 39 features, plus an NDSI x hillshade interaction |
| XGBoost | 39 features |
| MLP | 39 features |
| U-Net | 32 x 32 pixel patches, 45 channels |
| Ensemble | Weighted average of the logistic regression and U-Net probabilities |

## Repository structure

```
glacier-classification/
├── README.md
├── code/
│   ├── 00.data_preparation/
│   │   ├── 01.glacier_data_preparation.ipynb        # Checks, cleaning, base features
│   │   ├── 02.glacier_train_test_split.ipynb        # Spatial blocks and buffer
│   │   └── 03.Neural-Net-Feature-Engineering.py     # Neighbourhood features
│   ├── 01.interpretable_methods/
│   │   ├── glacier_decision_tree.ipynb
│   │   ├── glacier_logistic.py
│   │   ├── glacier_eval.py                          # Shared metrics and figures
│   │   ├── diagnostics_logistic_regression-Ablation.png
│   │   ├── oof_logreg.npy                           # Out-of-fold probabilities
│   │   └── proba_logreg.npy                         # Predicted probabilities
│   ├── 02.ensemble_methods/
│   │   └── glacier_xgboost.ipynb
│   ├── 03.neural_nets/
│   │   ├── glacier_mlp.ipynb
│   │   ├── UNet.py                                  # Network, patches, loss, prediction
│   │   ├── Run-NN.py                                # Trains and evaluates the U-Net
│   │   ├── glacier_eval.py                          # Copy of the shared module
│   │   └── proba_unet.npy
│   ├── 04.combined_models/
│   │   ├── glacier_ensemble.py                      # Logistic regression + U-Net
│   │   ├── diagnostics_ensemble.png
│   │   ├── ensemble_weight_curve.png
│   │   ├── maps_ensemble.png
│   │   ├── metrics_ensemble.csv
│   │   └── proba_ensemble.npy
│   └── 05. Expert_thresholds_comparison/
│       └── Expert_thresholds_models.ipynb           # Simple threshold baselines
├── data/
│   ├── raw/
│   │   └── Data_sentinel2_Copernicus_Pauletal.csv   # Pixel table exported from QGIS
│   ├── intermediary/
│   │   └── glaciers_2015_features.csv               # Cleaned, 29 features
│   └── processed/
│       └── glaciers_2015_split.csv                  # With block and split columns
├── doc/
│   └── Project guidelines.pdf
├── final-report/
│   └── Glacier_Classification_Report.pdf
└── outputs/                                         # Maps, diagnostics and metrics by model
    ├── 01.logistic_regression/
    ├── 02.decision_tree/
    ├── 03.xgboost/
    ├── 04.MLP/                                      # Also holds the MLP probabilities
    └── 05.U_Net/
```

## Running the code

Requires Python 3.11 or later.

```bash
git clone https://github.com/louisegatty/glacier-classification.git
cd glacier-classification
pip install numpy pandas scipy matplotlib scikit-learn xgboost torch tqdm jupyter
```

**Set the paths first.** The `.py` scripts and `glacier_xgboost.ipynb` contain absolute paths, which need to point to your local clone. The other notebooks find the repository root themselves.

Run each file from its own folder, in this order:

1. `01.glacier_data_preparation.ipynb`
2. `02.glacier_train_test_split.ipynb`
3. `03.Neural-Net-Feature-Engineering.py`, which writes `data/processed/Glaciers-NN-Features.csv`. This file is not in the repository because of its size, and the logistic regression, XGBoost, U-Net and ensemble all need it.
4. `glacier_logistic.py`
5. `glacier_decision_tree.ipynb`, `glacier_xgboost.ipynb`, `glacier_mlp.ipynb` and `Run-NN.py`, in any order
6. `glacier_ensemble.py`, which needs the saved logistic regression and U-Net probabilities
7. `Expert_thresholds_models.ipynb`, which only needs step 2

The output of steps 1 and 2 is already in the repository, so you can start from step 3. Results can differ slightly from the table above depending on library versions and, for the U-Net, on random initialisation.

## Limitations

- The data cover one small area on one date, so the scores say little about other regions or seasons.
- Three glaciers hold most of the glacier pixels, and the largest ones are split between the training and test blocks.
- The cross-validation folds have no buffer between them, so validation scores may be slightly optimistic. The test set does have one.

## Reference

Paul, F., et al. (2020). Glacier shrinkage in the Alps continues unabated as revealed by a new glacier inventory from Sentinel-2. *Earth System Science Data*, 12, 1805-1821. https://doi.org/10.5194/essd-12-1805-2020
