"""Per-slice figure of the U-Net dead-zone stage (unet_dead_zones.py): one JPEG per Z-slice, for checking the result by eye.

Layout:
    title bar      stack, slice number, z position, pixel size
    left panel     the composite the model sees (R = B = grey, G = max(green, grey)) with the spheroid outline (cyan)
                   and the outline of every dead zone (magenta), each with its number; scale bar
    right panel    the U-Net probability map (viridis, 0 -> 1) with the same outlines and numbers
    info area      spheroid area, zones, their area and share of the spheroid, probability-sum area; a table of the
                   zones of the slice (area, equivalent diameter, mean probability, 3D zone); the model and setting

The zone number on the figure is the value of that zone in deadzones/unet/zst_<id>/labels/<slice>.tif and the `zone`
column of deadzones/unet/zst_<id>/zones.csv. The stage computes all numbers; this module only draws them.
"""
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCALE = 1.5                      # display scale of the native slice (512 px -> 768 px)
SPHEROID_RGB = (0, 225, 255)     # cyan
ZONE_RGB = (255, 0, 255)         # magenta
BG_RGB = (24, 24, 28)
TEXT_RGB = (235, 235, 235)
DIM_RGB = (165, 165, 175)
WARN_RGB = (255, 120, 90)
MAX_TABLE_ROWS = 14


@dataclass
class ZoneRow:
    number: int                  # value in the instance mask (1..n)
    area_um2: float
    diameter_um: float           # diameter of the circle of the same area
    mean_prob: float
    zone_3d: int                 # number of the 3D zone of the stack this zone belongs to


@dataclass
class SliceInfo:
    stack: str                   # "zst_002"
    z_index: int                 # 1-based slice number
    n_slices: int
    z_um: float                  # position of the slice above the first one
    dx_um: float
    spheroid_area_um2: float | None   # None: no spheroid mask for this slice
    zone_area_um2: float
    soft_area_um2: float
    max_prob: float
    thresh: float
    min_area_um2: float | None
    model_text: str              # e.g. "U-Net (resnet34), one network, TTA 1"
    zones: list[ZoneRow] = field(default_factory=list)
    objects_csv: str = ""        # file name of the per-zone table, quoted when the table is cut
    warning: str = ""
    link_rule: str = "overlap ≥ 1 px with a zone on slice z+1 or z+2 (team repository linking)"   # how 3D zones form


@lru_cache(maxsize=None)
def _font(size: int, bold: bool = False):
    """DejaVu Sans from matplotlib (a pipeline dependency), else a system font, else Pillow's default."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    candidates = []
    try:
        import matplotlib
        candidates.append(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name)
    except ImportError:
        pass
    candidates += [name, "arialbd.ttf" if bold else "arial.ttf"]
    for c in candidates:
        try:
            return ImageFont.truetype(str(c), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _fmt(x: float, digits: int = 0) -> str:
    """Thousands separated by a thin space: 12 345.6"""
    return f"{x:,.{digits}f}".replace(",", " ")


def _up(mask: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)


def _outline(img: np.ndarray, mask: np.ndarray, rgb, thickness: int = 2) -> None:
    contours, _ = cv2.findContours(_up(mask > 0, img.shape[0]), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, rgb, thickness, lineType=cv2.LINE_AA)


def _label_positions(labels: np.ndarray, k: float, P: int, size: int) -> dict[int, tuple[float, float]]:
    """zone -> centre of its number on the panel (display px). A zone wide enough gets its number inside, at the
    point deepest inside it; otherwise the number goes beside the zone, at the first free place around it, so that
    numbers do not overlap each other."""
    font = _font(size, True)
    placed, out = [], {}

    def free(cx, cy, w, h):
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        if box[0] < 2 or box[1] < 36 or box[2] > P - 2 or box[3] > P - 2:   # keep clear of the panel caption
            return None
        if any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
            return None
        return box

    for z in (int(v) for v in np.unique(labels[labels > 0])):
        m = labels == z
        d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        y, x = np.unravel_index(int(np.argmax(d)), d.shape)
        l, t, r, b = font.getbbox(str(z), stroke_width=3)
        w, h = r - l + 2, b - t + 2
        cands = []
        if d[y, x] * k >= 10:
            cands.append(((x + 0.5) * k, (y + 0.5) * k))
        ys, xs = np.nonzero(m)
        cx, cy = (xs.mean() + 0.5) * k, (ys.mean() + 0.5) * k
        R = 0.5 * k * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) + max(w, h) / 2 + 2
        for extra in (0, 14, 28):
            for a in (-45, 45, -135, 135, -90, 90, 0, 180):
                cands.append((cx + (R + extra) * np.cos(np.radians(a)), cy + (R + extra) * np.sin(np.radians(a))))
        for c in cands:
            box = free(*c, w, h)
            if box is not None:
                break
        else:
            c = cands[0]
            box = (c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)
        placed.append(box)
        out[z] = c
    return out


def _scale_bar_um(field_um: float) -> int:
    fits = [b for b in (20, 50, 100, 200, 500, 1000) if b <= 0.25 * field_um]
    return fits[-1] if fits else 10


def _text(draw: ImageDraw.ImageDraw, xy, s: str, size: int, rgb=TEXT_RGB, bold=False, stroke=0, anchor="la"):
    draw.text(xy, s, font=_font(size, bold), fill=rgb, anchor=anchor,
              stroke_width=stroke, stroke_fill=(0, 0, 0) if stroke else None)


def _panel_caption(draw, x0: int, s: str) -> None:
    f = _font(15)
    w = draw.textlength(s, font=f)
    draw.rectangle([x0 + 6, 6, x0 + 18 + w, 30], fill=(0, 0, 0))
    draw.text((x0 + 12, 9), s, font=f, fill=TEXT_RGB)


def slice_figure(composite: np.ndarray, prob: np.ndarray, labels: np.ndarray, spheroid: np.ndarray | None,
                 info: SliceInfo) -> Image.Image:
    """composite HxWx3 uint8 RGB, prob HxW float in [0, 1], labels HxW int (0 = background, 1..n zones),
    spheroid HxW mask (filled outline) or None -> RGB figure."""
    H, W = labels.shape
    P = int(round(max(H, W) * SCALE))
    k = P / max(H, W)

    left = cv2.resize(composite, (P, P), interpolation=cv2.INTER_LINEAR)
    pm = np.round(np.clip(prob, 0, 1) * 255).astype(np.uint8)
    right = cv2.cvtColor(cv2.applyColorMap(cv2.resize(pm, (P, P), interpolation=cv2.INTER_LINEAR),
                                           cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    for img in (left, right):
        if spheroid is not None:
            _outline(img, spheroid, SPHEROID_RGB)
        _outline(img, labels, ZONE_RGB)

    # info area height: the longer of the two columns
    line = 24
    n_rows = min(len(info.zones), MAX_TABLE_ROWS) + (len(info.zones) > MAX_TABLE_ROWS)
    left_lines = 8 + bool(info.warning)
    info_h = 20 + line * max(left_lines, n_rows + 2) + 16
    title_h = 46
    canvas = np.full((title_h + P + info_h, 2 * P, 3), BG_RGB, np.uint8)
    canvas[title_h:title_h + P, :P] = left
    canvas[title_h:title_h + P, P:] = right
    im = Image.fromarray(canvas)
    d = ImageDraw.Draw(im)

    # title
    title = (f"{info.stack}  ·  slice {info.z_index} of {info.n_slices}  ·  z = {_fmt(info.z_um, 1)} µm  ·  "
             f"pixel {info.dx_um:.3f} µm")
    _text(d, (12, title_h // 2), title, 21, bold=True, anchor="lm")

    # panels: captions, zone numbers, scale bar
    top = title_h
    positions = _label_positions(labels, k, P, 18)
    for x0, cap in ((0, "Composite: green = live cells, grey = transmitted light"),
                    (P, "U-Net probability of a dead zone (0 → 1)")):
        sub = im.crop((x0, top, x0 + P, top + P))
        sd = ImageDraw.Draw(sub)
        _panel_caption(sd, 0, cap)
        for z, (X, Y) in positions.items():
            _text(sd, (X, Y), str(z), 18, bold=True, stroke=3, anchor="mm")
        if x0 == 0:
            bar = _scale_bar_um(W * info.dx_um)
            L = bar / info.dx_um * k
            x1, y1 = 18, P - 22
            sd.rectangle([x1, y1, x1 + L, y1 + 6], fill=(255, 255, 255), outline=(0, 0, 0))
            _text(sd, (x1 + L / 2, y1 - 6), f"{bar} µm", 16, bold=True, stroke=3, anchor="ms")
        im.paste(sub, (x0, top))

    # info area, left column
    y = title_h + P + 16
    x = 14
    sph = info.spheroid_area_um2
    rows = [
        ("Spheroid (cyan: outline of the green-channel mask)", TEXT_RGB, True),
        (f"area {_fmt(sph)} µm²" if sph is not None else "no spheroid mask for this slice", DIM_RGB, False),
        (f"Dead zones (magenta): {len(info.zones)}", TEXT_RGB, True),
        (f"area {_fmt(info.zone_area_um2)} µm²" + (f" = {100 * info.zone_area_um2 / sph:.1f}% of the spheroid"
                                                    if sph else ""), DIM_RGB, False),
        (f"probability-sum area {_fmt(info.soft_area_um2)} µm²  ·  max probability {info.max_prob:.2f}",
         DIM_RGB, False),
    ]
    for s, rgb, bold in rows:
        _text(d, (x, y), s, 17, rgb, bold)
        y += line
    y += 4
    # colour bar of the probability map with the threshold
    cb_w, cb_h = 300, 12
    grad = cv2.applyColorMap(np.tile(np.linspace(0, 255, cb_w).astype(np.uint8), (cb_h, 1)), cv2.COLORMAP_VIRIDIS)
    im.paste(Image.fromarray(cv2.cvtColor(grad, cv2.COLOR_BGR2RGB)), (x, y + 4))
    tx = x + info.thresh * cb_w
    d.line([tx, y, tx, y + cb_h + 8], fill=(255, 255, 255), width=2)
    _text(d, (x, y + cb_h + 8), "0", 14, DIM_RGB)
    _text(d, (tx, y + cb_h + 8), f"threshold {info.thresh:g}", 14, DIM_RGB, anchor="ma")
    _text(d, (x + cb_w, y + cb_h + 8), "1", 14, DIM_RGB, anchor="ra")
    _text(d, (x + cb_w + 14, y + 2), "probability", 14, DIM_RGB)
    y += cb_h + 8 + line
    area_rule = f", area ≥ {info.min_area_um2:g} µm²" if info.min_area_um2 else ""
    _text(d, (x, y), f"{info.model_text}; zone = probability ≥ {info.thresh:g}{area_rule}", 14, DIM_RGB)
    y += line - 4
    _text(d, (x, y), f"3D zone: {info.link_rule}", 14, DIM_RGB)
    if info.warning:
        y += line - 4
        _text(d, (x, y), info.warning, 15, WARN_RGB, bold=True)

    # info area, right column: zone table
    x0 = P + 14
    y = title_h + P + 16
    cols = [("#", 0, "la"), ("area, µm²", 170, "ra"), ("Ø, µm", 270, "ra"), ("mean p", 370, "ra"),
            ("3D zone", 470, "ra")]
    if not info.zones:
        _text(d, (x0, y), "No dead zones on this slice.", 17, DIM_RGB)
    else:
        for name, cx, anchor in cols:
            _text(d, (x0 + cx, y), name, 16, TEXT_RGB, True, anchor=anchor)
        y += line
        shown = info.zones if len(info.zones) <= MAX_TABLE_ROWS else info.zones[:MAX_TABLE_ROWS - 1]
        for z in shown:
            vals = [str(z.number), _fmt(z.area_um2), f"{z.diameter_um:.1f}", f"{z.mean_prob:.2f}", str(z.zone_3d)]
            for (_, cx, anchor), v in zip(cols, vals):
                _text(d, (x0 + cx, y), v, 16, DIM_RGB, anchor=anchor)
            y += line
        if len(shown) < len(info.zones):
            _text(d, (x0, y), f"… {len(info.zones) - len(shown)} more zones: see {info.objects_csv}", 16, DIM_RGB)
    return im


def save_slice_figure(path: Path, *args, **kwargs) -> None:
    im = slice_figure(*args, **kwargs)
    try:
        im.save(path, quality=90, subsampling=0)
    except OSError as e:
        raise OSError(f"Could not write the slice figure {path}: {e}") from e
