"""Change detection for static scenes (roof closed).

Compares two metering grids (block medians, so sensor noise mostly cancels)
after removing the bias and any overall brightness change caused by
auto-exposure moving between the frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ChangeResult:
    changed: bool
    frac_changed: float
    n_cells: int


def grid_change(
    ref_grid: list[list[int]],
    cur_grid: list[list[int]],
    cells: np.ndarray,
    bias: float,
    threshold: float = 0.15,
    frac: float = 0.01,
    floor_adu: float = 150.0,
    scale: float | None = None,
) -> ChangeResult:
    """Has the scene changed?

    threshold: per-cell change in |log ratio| (0.15 ~ 16% brighter/darker).
    frac: fraction of the selected cells that must change (0.01 = 1%).
    floor_adu: softening added to both sides so near-black cells don't
        flip on noise.
    scale: expected brightness ratio cur/ref from the exposure settings
        (exposure x gain). Pass it so a light switching on still counts as a
        change; if None, the median cell ratio is used instead.
    """
    a = np.asarray(ref_grid, float) - bias
    b = np.asarray(cur_grid, float) - bias
    if a.shape != b.shape:
        return ChangeResult(True, 1.0, int(cells.sum()))
    sel = cells & np.isfinite(a) & np.isfinite(b)
    n = int(sel.sum())
    if n == 0:
        return ChangeResult(False, 0.0, 0)
    a, b = np.clip(a[sel], 0, None), np.clip(b[sel], 0, None)
    if scale is None:
        bright = (a > floor_adu) & (b > floor_adu)
        scale = float(np.median(b[bright] / a[bright])) if bright.sum() >= 5 else 1.0
    d = np.abs(np.log((b + floor_adu) / (a * scale + floor_adu)))
    f = float((d > threshold).mean())
    return ChangeResult(f > frac, f, n)
