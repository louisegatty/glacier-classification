"""U-Net for glacier segmentation on a 340 x 351 Sentinel-2 window.

The network takes a 32 x 32 patch with one channel per feature and returns a
32 x 32 map of logits, one per pixel. A patch is 320 m on the ground, which
is what fits inside a single 500 m spatial block.

Structure of this file:
    1. turning the pixel table into image stacks
    2. cutting patches out of those stacks
    3. the network itself
    4. the loss
    5. the training and validation passes
    6. prediction over the whole scene
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from scipy.ndimage import maximum_filter
from tqdm import tqdm

PIXEL = 10      # ground resolution in metres
PATCH = 32      # patch side in pixels, so 320 m

# Columns that are never features: the target, identifiers, bookkeeping.
NON_FEATURES = ["y", "GLACIER_NR", "SCL", "x", "y_coord", "block", "split"]

# brightness_vis and brightness_all are exact linear combinations of the
# bands, which makes the logistic regression singular, and NDSI_sd_3
# duplicates information already carried by the dev terms. The U-Net would
# tolerate all three, but dropping them everywhere keeps the comparison
# between methods on one feature set.
REDUNDANT = ["brightness_vis", "brightness_all", "NDSI_sd_3"]


# =====================================================================
# 1. From the pixel table to image stacks
# =====================================================================

def feature_columns(df, drop_redundant=True):
    """Every column of df that is a model feature, in column order."""
    drop = set(NON_FEATURES)
    if drop_redundant:
        drop |= set(REDUNDANT)
    return [c for c in df.columns if c not in drop]


def build_grids(df, features):
    """Fold the long table back into images.

    Each row of df is one pixel and carries its projected coordinates, so the
    row and column of that pixel in the image are just the coordinates divided
    by the 10 m resolution. The result has the same shape convention PyTorch
    uses for images, (channels, height, width), with one channel per feature.
    """
    col = ((df["x"] - df["x"].min()) / PIXEL).round().astype(int).to_numpy()
    row = ((df["y_coord"].max() - df["y_coord"]) / PIXEL).round().astype(int).to_numpy()
    height, width = row.max() + 1, col.max() + 1

    X = np.zeros((len(features), height, width), dtype=np.float32)
    for i, name in enumerate(features):
        channel = np.full((height, width), np.nan, dtype=np.float32)
        channel[row, col] = df[name].to_numpy()
        # a handful of pixels can be missing; fill them with the channel mean
        X[i] = np.where(np.isnan(channel), np.nanmean(channel), channel)

    y = np.zeros((height, width), dtype=np.float32)
    y[row, col] = df["y"].to_numpy()

    split = np.full((height, width), "buffer", dtype=object)
    split[row, col] = df["split"].to_numpy()

    return X, y, split


def normalise(X, split, fit_on="train"):
    """Standardise each channel to mean 0 and standard deviation 1.

    The mean and standard deviation are computed on the training pixels only.
    Using every pixel would leak information about the test blocks into the
    scaling applied to the training data.
    """
    mask = split == fit_on
    mean = X[:, mask].mean(axis=1)[:, None, None]
    sd = X[:, mask].std(axis=1)[:, None, None] + 1e-6
    return (X - mean) / sd, mean, sd


def add_validation_blocks(df, split, val_frac=0.25, seed=0, buffer=9):
    """Carve a validation set out of the TRAINING blocks.

    The validation set is used to decide when to stop training and where to
    put the decision threshold. Both of those are choices, so making them on
    the test blocks would be leakage. The blocks are taken from the training
    side instead, and a buffer of 9 pixels (90 m) is left around them for the
    same reason it exists between train and test: the 3x3 window on the 30 m
    DEM reaches 45 m, so two pixels closer than 90 m can share inputs.
    """
    rng = np.random.default_rng(seed)
    is_train = (df["split"] == "train").to_numpy()
    blocks = np.sort(df.loc[is_train, "block"].unique())
    n_val = max(1, int(round(val_frac * len(blocks))))
    val_blocks = rng.choice(blocks, size=n_val, replace=False)

    col = ((df["x"] - df["x"].min()) / PIXEL).round().astype(int).to_numpy()
    row = ((df["y_coord"].max() - df["y_coord"]) / PIXEL).round().astype(int).to_numpy()

    out = split.copy()
    is_val = is_train & df["block"].isin(val_blocks).to_numpy()
    out[row[is_val], col[is_val]] = "val"

    # any training pixel within `buffer` of a validation pixel becomes buffer
    near_val = maximum_filter((out == "val").astype(float),
                              size=2 * buffer + 1, mode="constant", cval=0) == 1
    out[near_val & (out == "train")] = "buffer"

    return out, np.sort(val_blocks)


# =====================================================================
# 2. Cutting patches
# =====================================================================

def patch_origins(split, want="train", patch=PATCH, stride=8):
    """Top-left corners of every patch lying entirely inside one split.

    A patch that straddled the train / test line would put test pixels into
    the training data, so a corner is kept only if all 32 x 32 pixels under it
    carry the same split label. The stride controls the overlap: 32 would give
    patches that do not overlap at all, 8 means each patch shares three
    quarters of its area with its neighbour.
    """
    height, width = split.shape
    origins = []
    for r in range(0, height - patch + 1, stride):
        for c in range(0, width - patch + 1, stride):
            if (split[r:r + patch, c:c + patch] == want).all():
                origins.append((r, c))
    return origins


class GlacierPatches(Dataset):
    """Serves one (features, label) patch pair at a time.

    A Dataset only has to answer two questions for PyTorch: how many items
    there are, and what item number i is. Everything else, batching and
    shuffling, is handled by the DataLoader built around it.

    There is no augmentation here. Flips and rotations are standard for image
    data, but five of our channels (aspect_cos, aspect_sin, northness,
    eastness, hillshade) are defined against a fixed compass and sun position,
    so rotating a patch would leave them describing a terrain that does not
    exist.
    """

    def __init__(self, X, y, origins, patch=PATCH):
        self.X = X
        self.y = y
        self.origins = origins
        self.patch = patch

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, i):
        r, c = self.origins[i]
        p = self.patch
        # (channels, 32, 32) for the features
        inputs = self.X[:, r:r + p, c:c + p].copy()
        # (1, 32, 32) for the label: one channel, because the network returns
        # one channel of logits and the two have to line up
        target = self.y[None, r:r + p, c:c + p].copy()
        return torch.from_numpy(inputs), torch.from_numpy(target)


# =====================================================================
# 3. The network
# =====================================================================

def double_conv(in_channels, out_channels):
    """Two 3x3 convolutions, each followed by batch norm and ReLU.

    This is the block the U-Net repeats at every level. With kernel_size=3 and
    padding=1 the image size does not change:

        S_out = (S_in - S_kernel + 2 * S_padding) / S_stride + 1
              = (32 - 3 + 2) / 1 + 1
              = 32

    so the only thing that changes the resolution in this network is the
    pooling. Batch norm keeps the activations on a comparable scale between
    layers, which makes training with a single learning rate much easier.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class UNet(nn.Module):
    """A two-level U-Net.

    The name is the shape of the data flow. The encoder goes down, halving
    the resolution and doubling the channels at each step, so later layers see
    a larger piece of ground per pixel but in less detail. The decoder comes
    back up. The skip connections hand each decoder level the encoder output
    at the same resolution, so the fine detail that pooling threw away is
    available again when the output is reassembled.

    With 45 input channels the sizes are:

        input                      (N, 45, 32, 32)
        enc1                       (N, 16, 32, 32)   <- kept for the skip
          pool                     (N, 16, 16, 16)
        enc2                       (N, 32, 16, 16)   <- kept for the skip
          pool                     (N, 32,  8,  8)
        bottom                     (N, 64,  8,  8)
          up2 (transposed conv)    (N, 32, 16, 16)
          concatenate with enc2    (N, 64, 16, 16)
        dec2                       (N, 32, 16, 16)
          up1 (transposed conv)    (N, 16, 32, 32)
          concatenate with enc1    (N, 32, 32, 32)
        dec1                       (N, 16, 32, 32)
        head (1x1 convolution)     (N,  1, 32, 32)

    N is the batch size. The 1x1 convolution at the end is a per-pixel linear
    map from 16 channels to a single number, the logit for that pixel.

    Note that the input channel count is 45 features, not 3 colours. A pixel
    here is not a colour, it is a vector of reflectances, indices and terrain
    terms, and the convolution learns combinations of all of them at once.
    """

    def __init__(self, in_channels=45):
        super().__init__()

        # pooling has no weights, so one instance can be reused everywhere
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # going down
        self.enc1 = double_conv(in_channels, 16)
        self.enc2 = double_conv(16, 32)

        # the bottom of the U
        self.bottom = double_conv(32, 64)

        # coming back up. ConvTranspose2d is the inverse of a strided
        # convolution: it doubles the resolution and learns how to do it,
        # unlike a fixed interpolation.
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = double_conv(64, 32)     # 32 from up2 + 32 from the skip

        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = double_conv(32, 16)     # 16 from up1 + 16 from the skip

        # one logit per pixel
        self.head = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        skip1 = self.enc1(x)                            # (N, 16, 32, 32)
        skip2 = self.enc2(self.pool(skip1))             # (N, 32, 16, 16)

        bottom = self.bottom(self.pool(skip2))          # (N, 64,  8,  8)

        # dim=1 is the channel axis, so concatenating stacks the skip and the
        # upsampled feature maps on top of each other rather than adding them
        up2 = torch.cat([skip2, self.up2(bottom)], dim=1)   # (N, 64, 16, 16)
        dec2 = self.dec2(up2)                               # (N, 32, 16, 16)

        up1 = torch.cat([skip1, self.up1(dec2)], dim=1)     # (N, 32, 32, 32)
        dec1 = self.dec1(up1)                               # (N, 16, 32, 32)

        return self.head(dec1)                              # (N,  1, 32, 32)


# =====================================================================
# 4. The loss
# =====================================================================

class BCEDiceLoss(nn.Module):
    """Binary cross entropy plus a Dice term, as one criterion.

    Cross entropy scores each pixel on its own and is what you would use for
    ordinary classification. Dice scores the predicted mask against the true
    mask as a whole:

        Dice = 2 * |prediction and truth| / (|prediction| + |truth|)

    so it cares about how much the two shapes overlap rather than how many
    individual pixels are right. Since the glacier covers 18 percent of the
    scene, a model optimising cross entropy alone can score well by being
    cautious; the Dice term pushes back on that.

    eps keeps the ratio defined when a patch contains no glacier at all. That
    makes an empty patch expensive to get wrong, which is deliberate: it is
    what holds the false positive rate near 2 percent. Excluding empty patches
    was tried and cost 0.06 of average precision.
    """

    def __init__(self, eps=1.0):
        super().__init__()
        self.eps = eps

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets)

        probs = torch.sigmoid(logits)
        # sum over (channel, height, width), leaving one number per patch
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        totals = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice = (2 * intersection + self.eps) / (totals + self.eps)

        return bce + (1 - dice).mean()


# =====================================================================
# 5. Training and validation
# =====================================================================

def train(model, trainloader, criterion, optimizer, epoch, num_epochs,
          device="cpu"):
    """One pass over the training data, updating the weights."""
    # train mode matters here: batch norm uses the batch statistics while
    # training and the running averages at evaluation time
    model.train()

    loop = tqdm(trainloader, leave=False)
    loop.set_description(f"Training epoch [{epoch + 1}/{num_epochs}]")

    total = 0
    running_loss = 0.0

    for inputs, targets in loop:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()           # erase the gradients from last batch

        outputs = model(inputs)         # forward pass
        loss = criterion(outputs, targets)

        loss.backward()                 # backward pass, fills .grad
        optimizer.step()                # one gradient step

        total += inputs.shape[0]
        # multiply by the batch size to undo the averaging inside the loss
        running_loss += inputs.shape[0] * loss.item()
        loop.set_postfix(train_loss=(running_loss / total))

    return running_loss / total


def validation(model, valloader, criterion, device="cpu"):
    """One pass over the validation data, changing nothing."""
    with torch.no_grad():               # no gradients needed, so do not store
        model.eval()

        total = 0
        running_loss = 0.0

        loop = tqdm(valloader, leave=False)
        loop.set_description("Validation in progress")

        for inputs, targets in loop:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            total += inputs.shape[0]
            running_loss += inputs.shape[0] * criterion(outputs, targets).item()
            loop.set_postfix(val_loss=(running_loss / total))

        return running_loss / total


def best_weights(model):
    """A detached copy of the current weights, for keeping the best epoch."""
    return copy.deepcopy(model.state_dict())


# =====================================================================
# 6. Prediction over the whole scene, and evaluation
# =====================================================================

def predict_full(model, X, patch=PATCH, stride=8, device="cpu"):
    """Predict a probability for every pixel in the scene.

    The network only ever sees 32 x 32 patches, so the full image is covered
    by sliding a window across it. With stride 8 the windows overlap, and a
    pixel is predicted several times; the predictions are averaged. That is
    better than tiling without overlap, where pixels near a tile edge are
    classified from a patch that barely contains their surroundings.
    """
    with torch.no_grad():
        model.eval()
        model.to(device)

        _, height, width = X.shape
        total = np.zeros((height, width), dtype=np.float32)
        count = np.zeros((height, width), dtype=np.float32)

        # the extra final position makes sure the right and bottom edges are
        # covered even when the stride does not divide the image size
        rows = list(range(0, height - patch + 1, stride)) + [height - patch]
        cols = list(range(0, width - patch + 1, stride)) + [width - patch]

        for r in rows:
            for c in cols:
                window = X[None, :, r:r + patch, c:c + patch]
                inputs = torch.from_numpy(window).to(device)
                probs = torch.sigmoid(model(inputs))[0, 0].cpu().numpy()

                total[r:r + patch, c:c + patch] += probs
                count[r:r + patch, c:c + patch] += 1

        return total / np.maximum(count, 1)


def best_threshold(proba, y, split, which="val"):
    """The decision threshold that maximises IoU on one split.

    The network returns probabilities, and turning those into a mask needs a
    cut-off. Choosing it on the validation blocks and applying it to the test
    blocks keeps the test set out of every decision.
    """
    mask = split == which
    p = proba[mask]
    t = y[mask].astype(int)

    best_score, best_t = -1.0, 0.5
    for threshold in np.linspace(0.05, 0.95, 91):
        pred = (p >= threshold).astype(int)
        union = int((pred | t).sum())
        score = int((pred & t).sum()) / union if union else 0.0
        if score > best_score:
            best_score, best_t = score, float(threshold)

    return best_t, best_score