"""Image-circle geometry: detection, and which metering-grid cells to use.

All geometry is in normalized frame coordinates (see shared.models).
"""

from __future__ import annotations

import numpy as np

from mothracams.shared.models import Ellipse

# --------------------------------------------------------------------------
# Metering-grid cell selections
# --------------------------------------------------------------------------


def cell_centers(grid: int) -> tuple[np.ndarray, np.ndarray]:
    """(x, y) normalized centres of a grid x grid metering array, shape (g, g)."""
    c = (np.arange(grid) + 0.5) / grid
    xx, yy = np.meshgrid(c, c)
    return xx, yy


def _ellipse_r(grid: int, e: Ellipse) -> np.ndarray:
    xx, yy = cell_centers(grid)
    return np.sqrt(((xx - e.cx) / e.rx) ** 2 + ((yy - e.cy) / e.ry) ** 2)


def inside_cells(grid: int, e: Ellipse | None, shrink: float = 0.95) -> np.ndarray:
    """Cells safely inside the image circle (all cells if no circle known)."""
    if e is None:
        return np.ones((grid, grid), bool)
    return _ellipse_r(grid, e) <= shrink


def outside_cells(grid: int, e: Ellipse | None, margin: float = 1.10) -> np.ndarray:
    """Cells clearly in the black vignette: a direct read of the bias pedestal."""
    if e is None:
        return np.zeros((grid, grid), bool)
    return _ellipse_r(grid, e) >= margin


def sky_cells(grid: int, e: Ellipse | None, band_frac: float = 0.35) -> np.ndarray:
    """The upper band of the image circle: sky (roof open) or roof (closed).

    ``band_frac`` is the fraction of the circle's full height, measured from the
    top of the circle. If the circle's top is cropped off (wide sensors) the
    band still starts at the circle's notional top, so it just gets shorter.
    """
    _, yy = cell_centers(grid)
    if e is None:
        xx, _ = cell_centers(grid)
        return (yy < 0.30) & (xx > 0.2) & (xx < 0.8)
    inside = inside_cells(grid, e)
    top = e.cy - e.ry
    band = inside & (yy < top + band_frac * 2 * e.ry)
    if band.sum() < 4:  # degenerate: fall back to the top 30% of the circle's cells
        rows = np.where(inside.any(axis=1))[0]
        if len(rows):
            cut = rows[0] + max(1, int(0.3 * len(rows)))
            band = inside & (np.arange(grid)[:, None] < cut)
    return band


# --------------------------------------------------------------------------
# Image-circle detection
# --------------------------------------------------------------------------


def _fit_axis_aligned_ellipse(x: np.ndarray, y: np.ndarray):
    """Least-squares A x^2 + C y^2 + D x + E y = 1 -> (cx, cy, rx, ry) or None.

    Points are centred first so the origin is inside the ellipse (otherwise the
    "= 1" normalisation flips the sign of A and C).
    """
    mx, my = x.mean(), y.mean()
    x, y = x - mx, y - my
    M = np.column_stack([x * x, y * y, x, y])
    try:
        (A, C, D, E), *_ = np.linalg.lstsq(M, np.ones_like(x), rcond=None)
    except np.linalg.LinAlgError:
        return None
    if A <= 0 or C <= 0:
        return None
    cx, cy = -D / (2 * A), -E / (2 * C)
    k = 1 + D * D / (4 * A) + E * E / (4 * C)
    if k <= 0:
        return None
    return cx + mx, cy + my, np.sqrt(k / A), np.sqrt(k / C)


def detect_circle(img: np.ndarray, work_max: int = 480) -> tuple[Ellipse | None, str]:
    """Find the fisheye image circle in a display frame (uint8 or uint16, 2-D).

    Works best on a reasonably bright frame (day, or lit interior). Strategy:
    downscale, threshold just above the vignette black level, collect the
    left/right edge of the lit region on every row and top/bottom on every
    column, drop edge points that sit on the frame border (cropped circles),
    then fit an axis-aligned ellipse, iteratively discarding points that fall
    inside the fit (dark structures touching the circle edge).

    Returns (ellipse or None, human-readable note).
    """
    a = img.astype(np.float32)
    h0, w0 = a.shape
    step = max(1, int(np.ceil(max(h0, w0) / work_max)))
    if step > 1:
        hh, ww = h0 // step * step, w0 // step * step
        a = a[:hh, :ww].reshape(hh // step, step, ww // step, step).mean(axis=(1, 3))
    h, w = a.shape

    lo, hi = np.percentile(a, [3, 90])
    if hi - lo < 10 * (1 if img.dtype == np.uint8 else 256) * 0.5:
        return None, "frame too dark/flat to find the image circle"
    lit = a > lo + 0.12 * (hi - lo)

    xs, ys = [], []
    border = 2
    for r in range(h):
        cols = np.flatnonzero(lit[r])
        if len(cols) < 3:
            continue
        for c in (cols[0], cols[-1]):
            if border <= c < w - border:
                xs.append(c)
                ys.append(r)
    for c in range(w):
        rows = np.flatnonzero(lit[:, c])
        if len(rows) < 3:
            continue
        for r in (rows[0], rows[-1]):
            if border <= r < h - border:
                xs.append(c)
                ys.append(r)
    if len(xs) < 30:
        return None, f"only {len(xs)} edge points found"

    x = np.asarray(xs, float) + 0.5
    y = np.asarray(ys, float) + 0.5
    keep = np.ones(len(x), bool)
    fit = None
    for _ in range(6):
        fit = _fit_axis_aligned_ellipse(x[keep], y[keep])
        if fit is None:
            return None, "ellipse fit failed"
        cx, cy, rx, ry = fit
        r = np.sqrt(((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2)
        new_keep = (r > 0.97) & (r < 1.04)
        if new_keep.sum() < 20 or np.array_equal(new_keep, keep):
            break
        keep = new_keep

    cx, cy, rx, ry = fit
    e = Ellipse(
        cx=float(np.clip(cx / w, 0, 1)),
        cy=float(np.clip(cy / h, 0, 1)),
        rx=float(np.clip(rx / w, 0.05, 1.5)),
        ry=float(np.clip(ry / h, 0.05, 1.5)),
    )
    return e, f"fit to {int(keep.sum())}/{len(x)} edge points"
