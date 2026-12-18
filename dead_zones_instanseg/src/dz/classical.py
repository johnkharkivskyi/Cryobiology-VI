"""Classical baseline without training: a dead zone = a hole enclosed by live (green) tissue.

green channel -> Gaussian smoothing -> live-tissue mask (Otsu threshold, at least `min_level`) -> morphological
closing (joins the ring) -> fill holes -> holes = filled - closed -> connected components >= min area.
All parameters are fixed in advance (not tuned on the evaluation slices).
"""
import numpy as np
from scipy import ndimage as ndi

from . import common as C
from .infer import keep_big


def otsu(values, bins=256):
    hist, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    return float(centers[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def zones(stem, sigma_um=2.0, close_um=12.0, min_level=10.0):
    stack = stem[:7]
    dx = C.vox()[stack][0]
    g = ndi.gaussian_filter(C.channel(stem, "green").astype(np.float32), sigma_um / dx)
    live = g > max(otsu(g), min_level)
    r = max(1, int(round(close_um / dx)))
    pad = r + 1
    closed = ndi.binary_closing(np.pad(live, pad), structure=disk(r))[pad:-pad, pad:-pad]
    holes = ndi.binary_fill_holes(closed) & ~closed
    return keep_big(ndi.label(holes)[0].astype(np.int32), dx * dx)
