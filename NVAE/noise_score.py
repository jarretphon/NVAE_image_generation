"""Impulse-noise artifact score: share of pixels differing from their 3x3 median by >100 (any channel)."""
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter
def score(path):
    x = np.asarray(Image.open(path).convert("RGB")).astype(np.int16)
    m = median_filter(x, size=(3, 3, 1), mode="nearest")
    return float((np.abs(x - m).max(-1) > 100).mean())
