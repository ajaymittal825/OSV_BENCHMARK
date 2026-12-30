"""Handcrafted features for baseline B1: HOG and uniform LBP histograms on a 2x4 grid."""

import numpy as np
from skimage.feature import hog, local_binary_pattern
from sklearn.preprocessing import StandardScaler


def handcrafted(X):
    out = []
    for im in X:
        h = hog(im, orientations=9, pixels_per_cell=(10, 16), cells_per_block=(2, 2), feature_vector=True)
        lbp = local_binary_pattern(im, 8, 1, "uniform")
        hs = [np.bincount(b.astype(int).ravel(), minlength=10) / b.size
              for a in np.array_split(lbp, 2, 0) for b in np.array_split(a, 4, 1)]
        out.append(np.r_[h, np.concatenate(hs)])
    return np.array(out, np.float32)


def handcrafted_scaled(X):
    """Features standardised over all images of the test dataset (as in the paper)."""
    return StandardScaler().fit_transform(handcrafted(X))
