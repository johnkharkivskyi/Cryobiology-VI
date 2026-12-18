"""Post-processing of dead-zone instance masks (no retraining).

Steps (each can be switched on separately):
  votes_to_labels  - TTA / ensemble: pixel kept if at least `thr` variants mark it, then connected components;
  clean_shape      - per object: largest connected component, fill holes, drop objects touching the image border,
                     re-apply the minimum area;
  filter_3d        - link objects of neighbouring slices by overlap into 3D objects, drop 3D objects seen on
                     fewer than `min_slices` slices;
  grow             - move the boundary by k um (positive = dilate, negative = erode).
"""
import fastremap
import numpy as np
from scipy import ndimage as ndi

from .common import MIN_AREA_UM2


def relabel(lab):
    return fastremap.renumber(np.asarray(lab, np.int32))[0].astype(np.int32)


def votes_to_labels(votes, thr):
    lab, _ = ndi.label(votes >= thr)
    return lab.astype(np.int32)


def border_band(shape, width):
    b = np.zeros(shape, bool)
    b[:width], b[-width:], b[:, :width], b[:, -width:] = True, True, True, True
    return b


def clean_shape(lab, px_area, min_area=MIN_AREA_UM2, border=8, largest=True, fill=True, drop_border=True):
    out = np.zeros(lab.shape, np.int32)
    band = border_band(lab.shape, border) if drop_border else None
    n = 0
    for k in np.unique(lab[lab > 0]):
        m = lab == k
        if largest:
            cc, nc = ndi.label(m)
            if nc > 1:
                m = cc == (np.argmax(np.bincount(cc.ravel())[1:]) + 1)
        if fill:
            m = ndi.binary_fill_holes(m)
        if drop_border and (m & band).any():
            continue
        m &= out == 0
        if m.sum() * px_area < min_area:
            continue
        n += 1
        out[m] = n
    return out


def grow(lab, k_px):
    if k_px == 0 or lab.max() == 0:
        return lab
    if k_px > 0:
        dist, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        return np.where(dist <= k_px, lab[iy, ix], 0).astype(np.int32)
    out = np.zeros_like(lab)
    for k in np.unique(lab[lab > 0]):
        m = lab == k
        out[ndi.distance_transform_edt(m) > -k_px] = k
    return out


def filter_3d(labs, min_slices=2, min_overlap=0.1):
    """labs: list of 2D label arrays of one stack in z order. Returns (filtered labs, list of 3D objects),
    each object = dict(slices={z_index: label}, nodes=[(z_index, label), ...]). Overlap = intersection / smaller area."""
    parent = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for z, lab in enumerate(labs):
        for k in np.unique(lab[lab > 0]):
            parent[(z, int(k))] = (z, int(k))
    for z in range(len(labs) - 1):
        a, b = labs[z], labs[z + 1]
        both = (a > 0) & (b > 0)
        if not both.any():
            continue
        pairs, inter = np.unique(np.stack([a[both], b[both]]), axis=1, return_counts=True)
        area_a = dict(zip(*np.unique(a[a > 0], return_counts=True)))
        area_b = dict(zip(*np.unique(b[b > 0], return_counts=True)))
        for (ka, kb), n in zip(pairs.T, inter):
            if n / min(area_a[ka], area_b[kb]) >= min_overlap:
                parent[find((z, int(ka)))] = find((z + 1, int(kb)))
    groups = {}
    for node in parent:
        groups.setdefault(find(node), []).append(node)
    keep = {node for g in groups.values() if len({z for z, _ in g}) >= min_slices for node in g}
    out = [np.where(np.isin(lab, [k for (z2, k) in keep if z2 == z]), lab, 0).astype(np.int32)
           for z, lab in enumerate(labs)]
    objects = [dict(slices={z: k for z, k in g}, nodes=sorted(g)) for g in groups.values() if g[0] in keep]
    return out, objects
