"""
================================================================================
link_zones_masks — 3D dead-zone linking & volumetric quantification from .lsm
                   z-stacks and pre-made 2D masks / YOLO polygon labels
================================================================================

FILE STRUCTURE:
  [1] CONFIG & SETTINGS          — paths, stack filter, linking parameters.
  [2] LSM & MASK I/O             — load .lsm stack + voxel size (µm) and
                                   pre-made 2D masks (.txt YOLO or .tif/.png).
  [3] CORE LOGIC: GRAPH LINKING  — 2D zone graph + DSU connected components.
  [4] VOLUME & MORPHOMETRY       — dead-zone volumes & % of total cell volume.
  [5] VISUALIZATION & EXPORT     — slice overlays, montage.png, CSV tables.
  [6] PIPELINE & CLI             — main entry point & CLI.
================================================================================
"""
from __future__ import annotations

import argparse
import csv
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
import tifffile
from scipy import ndimage


# ============================================================================ #
# [1] CONFIG & SETTINGS
# ============================================================================ #

CONFIG: Dict[str, Any] = {
    # --- Paths ---
    # Directory containing .lsm z-stack files (e.g. zst_001.lsm).
    "lsm_dir": "data/raw_data",

    # Directory containing pre-made 2D dead-zone annotations per slice:
    #   - YOLO polygon labels: <stack>_<slice>.txt
    #   - or 2D mask images:   <stack>_<slice>*.tif / .png
    "masks_dir": "masks",

    # Output directory for results.
    "out_dir": "data/results_linking",

    # --- Stack filter ---
    # List of stack numbers/names to process (empty list [] = process all).
    # Examples: [1], [1, 6, 7], ["zst_001"]
    "files": [],

    # --- LSM channel mapping ---
    "green_channel": 0,          # dead-zone fluorescence channel index
    "brightfield_channel": 1,    # brightfield / greyscale channel index
    # Fluorescence channels used to estimate total cell/spheroid volume:
    "cell_fluo_channels": (0, 2),

    # --- Mask options ---
    # Set True if input .tif/.png masks are binary (0/255) and need
    # connected-component splitting within each slice.
    "binary_input": False,

    # --- Graph linking parameters ---
    "max_gap": 1,                # max slice gap (1 checks z->z+1 and z->z+2)
    "min_overlap_px": 1,         # minimum pixel overlap to link across slices
    "min_overlap_frac": 0.0,     # minimum relative overlap (0.0 = any >= min_px)

    # --- Visualization ---
    "all_slices": False,         # True = export all slices; False = active only
    "montage_cols": 5,           # columns in montage.png
}


# ============================================================================ #
# [2] LSM & MASK I/O
# ============================================================================ #

def normalize_stack_name(item: Union[int, str]) -> str:
    """Normalize stack identifiers: 1 -> 'zst_001', 'zst_1' -> 'zst_001'."""
    if isinstance(item, int):
        return f"zst_{item:03d}"
    s = str(item).strip()
    m = re.match(r"^zst_?(\d+)$", s, re.IGNORECASE)
    if m:
        return f"zst_{int(m.group(1)):03d}"
    return s


def parse_files_filter(files_config: Any) -> Optional[Set[str]]:
    """Parse the 'files' config parameter into a set of normalised stack names."""
    if files_config is None:
        return None
    if isinstance(files_config, (int, str)):
        files_config = [files_config]
    if not isinstance(files_config, (list, tuple, set)):
        return None
    res = {normalize_stack_name(x) for x in files_config}
    return res if res else None


def list_lsm_stacks(lsm_dir: Union[str, Path],
                    filter_stacks: Optional[Set[str]] = None) -> List[Path]:
    """Return a sorted list of .lsm file paths matching the optional filter."""
    p = Path(lsm_dir)
    if not p.exists():
        return []
    lsm_files = sorted(p.glob("*.lsm"))
    if filter_stacks is not None:
        lsm_files = [
            f for f in lsm_files
            if normalize_stack_name(f.stem) in filter_stacks
        ]
    return lsm_files


def load_lsm_stack(
        lsm_path: Path,
) -> Tuple[np.ndarray, Optional[Tuple[float, float, float]]]:
    """
    Load an .lsm z-stack as (Z, C, H, W) array and extract voxel size
    (vx, vy, vz) in micrometers from LSM metadata.
    """
    with tifffile.TiffFile(str(lsm_path)) as tif:
        arr = tif.asarray()
        axes = tif.series[0].axes.upper() if tif.series else ""

        voxel_size: Optional[Tuple[float, float, float]] = None
        if tif.lsm_metadata:
            meta = tif.lsm_metadata
            vx = meta.get("VoxelSizeX")
            vy = meta.get("VoxelSizeY")
            vz = meta.get("VoxelSizeZ")
            if vx and vy and vz:
                voxel_size = (float(vx) * 1e6, float(vy) * 1e6, float(vz) * 1e6)

    if arr.ndim == 3:
        arr = arr[:, np.newaxis, :, :]
    elif arr.ndim == 4:
        if axes == "ZCYX":
            pass
        elif axes == "ZYXC":
            arr = np.transpose(arr, (0, 3, 1, 2))
        elif axes == "CZYX":
            arr = np.transpose(arr, (1, 0, 2, 3))
        elif arr.shape[-1] <= 4 and arr.shape[1] > 4:
            arr = np.transpose(arr, (0, 3, 1, 2))
    else:
        raise ValueError(f"{lsm_path.name}: unsupported array shape {arr.shape}")

    return arr, voxel_size


def _parse_yolo_label(txt_path: Path, img_h: int, img_w: int) -> np.ndarray:
    """Parse a YOLO polygon label (.txt) into a 2D int32 instance mask."""
    mask = np.zeros((img_h, img_w), dtype=np.int32)
    if not txt_path.exists():
        return mask
    text = txt_path.read_text(encoding="utf-8").strip()
    if not text:
        return mask

    label_id = 0
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        coords = list(map(float, parts[1:]))
        if len(coords) % 2 != 0:
            coords = coords[:-1]
        pts_px = np.array(coords, dtype=np.float64).reshape(-1, 2)
        pts_px[:, 0] *= img_w
        pts_px[:, 1] *= img_h
        label_id += 1
        cv2.fillPoly(mask, [np.round(pts_px).astype(np.int32)], int(label_id))

    return mask


def _read_mask_image(path: Path, binary_input: bool = False) -> np.ndarray:
    """Read a 2D mask image (.tif/.tiff/.png) as int32 instance mask."""
    if path.suffix.lower() in (".tif", ".tiff"):
        arr = np.squeeze(tifffile.imread(str(path)))
    else:
        arr = np.squeeze(cv2.imread(str(path), cv2.IMREAD_UNCHANGED))
    if arr is None or arr.ndim != 2:
        raise ValueError(f"{path.name}: expected 2D mask")
    if binary_input:
        arr = cv2.connectedComponents((arr > 0).astype(np.uint8), connectivity=8)[1]
    return arr.astype(np.int32)


def load_masks_for_stack(masks_dir: Union[str, Path],
                         stack: str,
                         num_slices: int,
                         img_h: int,
                         img_w: int,
                         binary_input: bool = False) -> List[np.ndarray]:
    """
    Load pre-made 2D masks (YOLO .txt or .tif/.png) for each slice 1..num_slices.
    Missing slice files are treated as empty (all-zero) masks.
    """
    m_dir = Path(masks_dir)
    if not m_dir.exists():
        raise FileNotFoundError(f"Masks directory not found: {m_dir}")

    pattern = re.compile(rf"^{re.escape(stack)}_(\d+)")
    slice_files: Dict[int, Path] = {}
    for item in m_dir.iterdir():
        m = pattern.match(item.stem)
        if m and item.suffix.lower() in (".txt", ".tif", ".tiff", ".png"):
            slice_files[int(m.group(1))] = item

    if not slice_files:
        raise FileNotFoundError(
            f"No mask/label files found for stack '{stack}' in {masks_dir}"
        )

    masks: List[np.ndarray] = []
    for s_no in range(1, num_slices + 1):
        f_path = slice_files.get(s_no)
        if f_path is None:
            masks.append(np.zeros((img_h, img_w), dtype=np.int32))
        elif f_path.suffix.lower() == ".txt":
            masks.append(_parse_yolo_label(f_path, img_h, img_w))
        else:
            mask = _read_mask_image(f_path, binary_input=binary_input)
            if mask.shape != (img_h, img_w):
                mask = cv2.resize(
                    mask, (img_w, img_h), interpolation=cv2.INTER_NEAREST
                )
            masks.append(mask)

    return masks


def estimate_cell_mask_3d(lsm_zcyx: np.ndarray,
                           fluo_channels: Sequence[int] = (0, 2)) -> np.ndarray:
    """
    Estimate the 3D binary mask of the whole spheroid / cell aggregate from
    the fluorescence channels using global 3D Otsu thresholding + morphological
    closing and hole filling.
    """
    Z, C, H, W = lsm_zcyx.shape
    valid_chs = [ch for ch in fluo_channels if ch < C]
    if not valid_chs:
        valid_chs = [0]

    fluor = np.max(lsm_zcyx[:, valid_chs, :, :], axis=1)
    if fluor.dtype != np.uint8:
        p99 = max(float(np.percentile(fluor, 99.5)), 1.0)
        fluor_u8 = np.clip(fluor.astype(np.float32) / p99 * 255.0, 0, 255).astype(
            np.uint8
        )
    else:
        fluor_u8 = fluor

    thr_val, _ = cv2.threshold(
        fluor_u8.ravel(), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    cell_mask = np.zeros((Z, H, W), dtype=bool)
    for z in range(Z):
        bw = (fluor_u8[z] > thr_val).astype(np.uint8) * 255
        bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
        bw = ndimage.binary_fill_holes(bw > 0)
        cell_mask[z] = bw

    return cell_mask


# ============================================================================ #
# [3] CORE LOGIC: GRAPH LINKING
# ============================================================================ #

class DisjointSetUnion:
    """Union-Find (DSU) with path compression and union by rank."""
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: int, y: int):
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            if self.rank[rx] < self.rank[ry]:
                self.parent[rx] = ry
            elif self.rank[rx] > self.rank[ry]:
                self.parent[ry] = rx
            else:
                self.parent[ry] = rx
                self.rank[rx] += 1


@dataclass
class ZoneNode2D:
    """Graph vertex — a single 2D dead zone on slice z."""
    node_id: int
    z: int
    slice_no: int
    label_in_slice: int
    area_px: int


def compute_pair_overlaps(mask_a: np.ndarray,
                          mask_b: np.ndarray) -> List[Tuple[int, int, int]]:
    """Fast pairwise overlap between two 2D masks: (lab_A, lab_B, count_px)."""
    overlap = (mask_a > 0) & (mask_b > 0)
    if not overlap.any():
        return []
    max_b = int(mask_b.max()) + 1
    encoded = mask_a[overlap].astype(np.int64) * max_b + mask_b[overlap]
    unique_vals, counts = np.unique(encoded, return_counts=True)
    return [(int(val // max_b), int(val % max_b), int(cnt))
            for val, cnt in zip(unique_vals, counts)]


def link_zones_graph(masks: Sequence[np.ndarray],
                     slice_numbers: Sequence[int],
                     max_gap: int = 1,
                     min_overlap_px: int = 1,
                     min_overlap_frac: float = 0.0) -> Dict[str, Any]:
    """
    Build a connectivity graph of 2D dead zones and extract 3D connected
    components.
    """
    Z = len(masks)
    nodes: List[ZoneNode2D] = []
    index_map: Dict[Tuple[int, int], int] = {}

    for z, mask in enumerate(masks):
        counts = np.bincount(mask.ravel())
        for lab in np.nonzero(counts)[0]:
            if lab == 0:
                continue
            idx = len(nodes)
            nodes.append(ZoneNode2D(
                node_id=idx,
                z=z,
                slice_no=slice_numbers[z],
                label_in_slice=int(lab),
                area_px=int(counts[lab]),
            ))
            index_map[(z, int(lab))] = idx

    num_nodes = len(nodes)
    if num_nodes == 0:
        return {
            "labels3d": np.zeros((Z, *masks[0].shape), dtype=np.int32),
            "n_objects": 0,
            "components": [],
            "nodes": [],
            "edges_count": 0,
        }

    dsu = DisjointSetUnion(num_nodes)
    edges_count = 0

    for z1 in range(Z):
        for d in range(1, max_gap + 2):
            z2 = z1 + d
            if z2 >= Z:
                continue
            overlaps = compute_pair_overlaps(masks[z1], masks[z2])
            for la, lb, inter in overlaps:
                if (z1, la) not in index_map or (z2, lb) not in index_map:
                    continue
                u = index_map[(z1, la)]
                v = index_map[(z2, lb)]

                if inter < min_overlap_px:
                    continue
                if min_overlap_frac > 0.0:
                    frac = inter / min(nodes[u].area_px, nodes[v].area_px)
                    if frac < min_overlap_frac:
                        continue

                dsu.union(u, v)
                edges_count += 1

    comp_map: Dict[int, List[int]] = {}
    for i in range(num_nodes):
        root = dsu.find(i)
        comp_map.setdefault(root, []).append(i)

    def _comp_sort_key(member_indices: List[int]):
        first_z = min(nodes[i].z for i in member_indices)
        total_px = sum(nodes[i].area_px for i in member_indices)
        return (first_z, -total_px)

    ordered_components = sorted(comp_map.values(), key=_comp_sort_key)

    node_to_object: Dict[int, int] = {}
    for obj_id, members in enumerate(ordered_components, start=1):
        for member_idx in members:
            node_to_object[member_idx] = obj_id

    H, W = masks[0].shape
    labels3d = np.zeros((Z, H, W), dtype=np.int32)
    for z, m in enumerate(masks):
        if not m.any():
            continue
        lut = np.zeros(int(m.max()) + 1, dtype=np.int32)
        for lab in np.unique(m):
            if lab == 0:
                continue
            idx = index_map.get((z, int(lab)))
            if idx is not None:
                lut[lab] = node_to_object[idx]
        labels3d[z] = lut[m]

    return {
        "labels3d": labels3d,
        "n_objects": len(ordered_components),
        "components": ordered_components,
        "nodes": nodes,
        "edges_count": edges_count,
    }


# ============================================================================ #
# [4] VOLUME & MORPHOMETRY
# ============================================================================ #

def measure_deadzone_volumes(
        labels3d: np.ndarray,
        cell_mask_3d: np.ndarray,
        stack: str,
        voxel_size: Optional[Tuple[float, float, float]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Measure per-zone and total dead-zone volume as well as percentage relative
    to total cell/spheroid volume.
    """
    vx, vy, vz = voxel_size if voxel_size else (1.0, 1.0, 1.0)
    voxel_vol = vx * vy * vz
    unit = "um" if voxel_size else "px"
    vol_col = f"volume_{unit}3"

    combined_cell = cell_mask_3d | (labels3d > 0)
    total_cell_voxels = int(np.sum(combined_cell))
    total_cell_volume = float(total_cell_voxels * voxel_vol)

    num_zones = int(labels3d.max())

    total_dz_voxels = int(np.sum(labels3d > 0))
    total_dz_volume = float(total_dz_voxels * voxel_vol)
    total_pct_of_cell = (
        (total_dz_volume / total_cell_volume * 100.0)
        if total_cell_volume > 0 else 0.0
    )

    zone_rows: List[Dict[str, Any]] = []
    for k in range(1, num_zones + 1):
        zone_mask = labels3d == k
        voxels_k = int(np.sum(zone_mask))
        if voxels_k == 0:
            continue
        vol_k = float(voxels_k * voxel_vol)
        n_slices_k = int(np.sum(np.any(zone_mask, axis=(1, 2))))
        pct_of_cell = (
            (vol_k / total_cell_volume * 100.0)
            if total_cell_volume > 0 else 0.0
        )
        zone_rows.append({
            "stack": stack,
            "zone_id": k,
            vol_col: round(vol_k, 3),
            "cell_volume_percent": round(pct_of_cell, 4),
            "n_slices": n_slices_k,
        })

    slices_with_zones = int(np.sum(np.any(labels3d > 0, axis=(1, 2))))

    summary_row = {
        "stack": stack,
        "n_deadzones": len(zone_rows),
        f"total_deadzone_volume_{unit}3": round(total_dz_volume, 3),
        "deadzone_percent_of_cell": round(total_pct_of_cell, 4),
    }
    extra_meta = {
        "unit": unit,
        "slices_with_deadzones": slices_with_zones,
        "total_cell_volume": round(total_cell_volume, 3),
    }

    return zone_rows, {"summary": summary_row, "meta": extra_meta}


# ============================================================================ #
# [5] VISUALIZATION & EXPORT
# ============================================================================ #

_COLOR_CACHE: Dict[int, Tuple[int, int, int]] = {}


def get_color_for_zone(zone_id: int) -> Tuple[int, int, int]:
    """Generate a stable, contrasting BGR colour for a given zone ID."""
    if zone_id not in _COLOR_CACHE:
        hue = (zone_id * 0.61803398875) % 1.0
        hsv_pixel = np.uint8([[[int(hue * 179), 230, 255]]])
        bgr = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0, 0]
        _COLOR_CACHE[zone_id] = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return _COLOR_CACHE[zone_id]


def make_composite_slice(slice_cyx: np.ndarray,
                         green_ch: int = 0,
                         bf_ch: int = 1) -> np.ndarray:
    """Build 3-channel composite [BF, max(G, BF), BF] for visualization."""
    C = slice_cyx.shape[0]
    if C == 1:
        ch = slice_cyx[0]
        return np.stack([ch, ch, ch], axis=0)
    bf = slice_cyx[bf_ch] if bf_ch < C else slice_cyx[0]
    gr = slice_cyx[green_ch] if green_ch < C else slice_cyx[0]
    return np.stack([bf, np.maximum(gr, bf), bf], axis=0)


def render_slice_overlay(comp_chw: np.ndarray,
                         label_2d: np.ndarray,
                         title: str,
                         alpha: float = 0.45) -> np.ndarray:
    """Overlay coloured dead-zone masks and contours onto a composite slice."""
    rgb = np.transpose(comp_chw, (1, 2, 0))
    bgr = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p99 = max(float(np.percentile(gray, 99.5)), 1.0)
    base = np.clip(bgr.astype(np.float32) * (255.0 / p99), 0, 255).astype(np.uint8)

    out = base.copy()
    zone_ids = np.unique(label_2d)[1:]

    for zid in zone_ids:
        mask = label_2d == zid
        col = get_color_for_zone(int(zid))

        out[mask] = (alpha * np.array(col) + (1.0 - alpha) * base[mask]).astype(
            np.uint8
        )

        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, contours, -1, col, 1)

        pts = np.argwhere(mask)
        if len(pts) > 0:
            cy, cx = pts.mean(axis=0)
            text = f"#{int(zid)}"
            cv2.putText(out, text, (int(cx) + 4, int(cy) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(out, text, (int(cx) + 4, int(cy) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    cv2.putText(out, title, (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return out


def export_stack_results(out_dir: Union[str, Path],
                         stack: str,
                         lsm_zcyx: np.ndarray,
                         slice_numbers: Sequence[int],
                         labels3d: np.ndarray,
                         zone_rows: List[Dict[str, Any]],
                         stats: Dict[str, Any],
                         green_ch: int = 0,
                         bf_ch: int = 1,
                         all_slices: bool = False,
                         montage_cols: int = 5) -> Path:
    """
    Save results for a stack:
      1) overlays/   — individual slice PNGs
      2) montage.png — all active slices on one image
      3) zones.csv   — per-zone volume & % of cell volume + TOTAL row
    """
    stack_out = Path(out_dir) / stack
    overlays_dir = stack_out / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    tiles: List[np.ndarray] = []
    for z, s_no in enumerate(slice_numbers):
        has_zones = bool(np.any(labels3d[z] > 0))
        if not all_slices and not has_zones:
            continue

        comp = make_composite_slice(lsm_zcyx[z], green_ch=green_ch, bf_ch=bf_ch)
        overlay = render_slice_overlay(comp, labels3d[z], title=f"{stack}_{s_no:03d}")

        cv2.imwrite(str(overlays_dir / f"slice_{s_no:03d}.png"), overlay)
        tiles.append(cv2.resize(overlay, (320, 320), interpolation=cv2.INTER_AREA))

    if tiles:
        while len(tiles) % montage_cols != 0:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [
            np.concatenate(tiles[i:i + montage_cols], axis=1)
            for i in range(0, len(tiles), montage_cols)
        ]
        montage = np.concatenate(rows, axis=0)
        cv2.imwrite(str(stack_out / "montage.png"), montage)

    summary_row = stats["summary"]
    meta = stats["meta"]
    unit = meta["unit"]
    vol_col = f"volume_{unit}3"

    csv_rows = list(zone_rows)
    csv_rows.append({
        "stack": stack,
        "zone_id": "TOTAL",
        vol_col: summary_row[f"total_deadzone_volume_{unit}3"],
        "cell_volume_percent": summary_row["deadzone_percent_of_cell"],
        "n_slices": meta["slices_with_deadzones"],
    })

    with open(stack_out / "zones.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    return stack_out


# ============================================================================ #
# [6] PIPELINE & CLI
# ============================================================================ #

def run_pipeline(config_dict: Optional[Dict[str, Any]] = None,
                 **kwargs) -> List[Dict[str, Any]]:
    """
    Main pipeline: load .lsm z-stacks and pre-made 2D masks/labels, link 2D
    dead zones into 3D objects, measure volumes & % of cell volume, and export
    overlays, montage, and CSV tables.
    """
    cfg = dict(CONFIG)
    if config_dict:
        cfg.update(config_dict)
    cfg.update(kwargs)

    out_path = Path(cfg["out_dir"])
    out_path.mkdir(parents=True, exist_ok=True)

    filter_set = parse_files_filter(cfg.get("files"))
    lsm_files = list_lsm_stacks(cfg["lsm_dir"], filter_stacks=filter_set)

    if not lsm_files:
        warnings.warn(
            f"No .lsm files found in {cfg['lsm_dir']} "
            f"with filter files={cfg.get('files')}"
        )
        return []

    print(f"Processing {len(lsm_files)} .lsm stack(s)...")
    summary_list: List[Dict[str, Any]] = []

    for lsm_path in lsm_files:
        stack = normalize_stack_name(lsm_path.stem)
        lsm_zcyx, voxel_size = load_lsm_stack(lsm_path)
        Z, _, H, W = lsm_zcyx.shape
        slice_numbers = list(range(1, Z + 1))

        # 1. Load pre-made 2D masks/labels
        masks = load_masks_for_stack(
            masks_dir=cfg["masks_dir"],
            stack=stack,
            num_slices=Z,
            img_h=H,
            img_w=W,
            binary_input=bool(cfg.get("binary_input", False)),
        )

        # Skip stacks with no dead zones
        if not any(np.any(m > 0) for m in masks):
            print(f"[{stack}] Zones: 0 — skipped")
            continue

        # 2. 3D graph linking
        graph_res = link_zones_graph(
            masks=masks,
            slice_numbers=slice_numbers,
            max_gap=int(cfg.get("max_gap", 1)),
            min_overlap_px=int(cfg.get("min_overlap_px", 1)),
            min_overlap_frac=float(cfg.get("min_overlap_frac", 0.0)),
        )

        if graph_res["n_objects"] == 0:
            print(f"[{stack}] Zones: 0 — skipped")
            continue

        # 3. Estimate total cell/spheroid volume from fluorescence channels
        cell_mask_3d = estimate_cell_mask_3d(
            lsm_zcyx,
            fluo_channels=cfg.get("cell_fluo_channels", (0, 2)),
        )

        # 4. Measure volumes and % of cell volume
        zone_rows, stats = measure_deadzone_volumes(
            labels3d=graph_res["labels3d"],
            cell_mask_3d=cell_mask_3d,
            stack=stack,
            voxel_size=voxel_size,
        )

        # 5. Export overlays, montage.png, and zones.csv
        export_stack_results(
            out_dir=cfg["out_dir"],
            stack=stack,
            lsm_zcyx=lsm_zcyx,
            slice_numbers=slice_numbers,
            labels3d=graph_res["labels3d"],
            zone_rows=zone_rows,
            stats=stats,
            green_ch=int(cfg.get("green_channel", 0)),
            bf_ch=int(cfg.get("brightfield_channel", 1)),
            all_slices=bool(cfg.get("all_slices", False)),
            montage_cols=int(cfg.get("montage_cols", 5)),
        )

        s_row = stats["summary"]
        unit = stats["meta"]["unit"]
        summary_list.append(s_row)

        print(
            f"[{stack}] Zones: {s_row['n_deadzones']} | "
            f"Total dead-zone volume: "
            f"{s_row[f'total_deadzone_volume_{unit}3']:,.1f} {unit}^3 "
            f"({s_row['deadzone_percent_of_cell']:.2f}% of cell) | "
            f"Edges: {graph_res['edges_count']}"
        )

    # Save global summary.csv
    if summary_list:
        summary_csv = out_path / "summary.csv"
        fieldnames: List[str] = []
        for row in summary_list:
            for k in row.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_list)
        print(f"\nSummary saved: {summary_csv}")
    else:
        print("\nNo summary created: no dead zones found in any stack.")

    return summary_list


# ============================================================================ #
# CLI ENTRY POINT
# ============================================================================ #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--files", nargs="*", default=None,
        help="Stack numbers or names to process (e.g. 1 or zst_001)",
    )
    parser.add_argument(
        "--lsm", dest="lsm_dir", default=None,
        help="Folder containing .lsm z-stack files",
    )
    parser.add_argument(
        "--masks", dest="masks_dir", default=None,
        help="Folder containing 2D masks (.tif/.png) or YOLO polygon .txt labels",
    )
    parser.add_argument(
        "--out", dest="out_dir", default=None,
        help="Output directory for results",
    )
    parser.add_argument(
        "--gap", dest="max_gap", type=int, default=None,
        help="Maximum slice gap for 3D linking (default: 1)",
    )
    parser.add_argument(
        "--binary", dest="binary_input", action="store_true", default=None,
        help="Split binary 0/255 mask images into connected components per slice",
    )
    args = parser.parse_args()

    cli_kwargs = {k: v for k, v in vars(args).items() if v is not None}
    if "files" in cli_kwargs and cli_kwargs["files"]:
        parsed_files = []
        for x in cli_kwargs["files"]:
            try:
                parsed_files.append(int(x))
            except ValueError:
                parsed_files.append(x)
        cli_kwargs["files"] = parsed_files

    run_pipeline(**cli_kwargs)
