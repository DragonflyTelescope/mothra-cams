"""Image-based auto-exposure from the Pi's metering grid.

Model: signal (above bias) is proportional to ``exposure * 10**(gain/200)``
(ZWO gain is in 0.1 dB of amplitude). Each frame we measure the median of the
sky-band cells, compare with the phase's target, and scale the exposure
product toward it, split back into (exposure, gain) by filling exposure first
at the phase's minimum gain, then raising gain.

The black vignette outside the image circle gives the bias pedestal for free,
so the target doesn't drift with bias.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mothracams.central.geometry import inside_cells, outside_cells, sky_cells
from mothracams.central.policy import PhaseSpec
from mothracams.shared.models import Ellipse, FrameStats

FULL_SCALE = 65535.0
MAX_STEP = 8.0  # max change in exposure product per frame (either direction)
DEADBAND = 1.15  # ignore corrections smaller than this ratio (avoids flicker)


@dataclass
class Metering:
    bias: float
    sky_level: float  # bias-subtracted sky-band median, ADU
    sky_frac: float  # sky_level / usable full scale
    bright_frac: float  # brightest in-circle cell, fraction of usable full scale


def meter(stats: FrameStats, circle: Ellipse | None, band_frac: float) -> Metering:
    grid = np.asarray(stats.grid, dtype=float)
    g = grid.shape[0]
    out = outside_cells(g, circle)
    bias = (
        float(np.median(grid[out]))
        if out.sum() >= 4
        else float(min(stats.p01, grid.min()))
    )
    usable = max(FULL_SCALE - bias, 1.0)
    sky = sky_cells(g, circle, band_frac)
    sky_level = float(np.median(grid[sky])) - bias if sky.any() else stats.p50 - bias
    sky_level = max(sky_level, 0.0)
    ins = inside_cells(g, circle)
    bright = float(grid[ins].max()) - bias if ins.any() else stats.p99 - bias
    return Metering(
        bias=bias,
        sky_level=sky_level,
        sky_frac=sky_level / usable,
        bright_frac=max(bright, 0.0) / usable,
    )


def exposure_product(exposure_s: float, gain: int) -> float:
    return exposure_s * 10 ** (gain / 200)


def split_product(
    product: float, spec: PhaseSpec, gain_limits: tuple[int, int] | None = None
) -> tuple[float, int]:
    """Turn an exposure product into (exposure_s, gain) inside the envelope."""
    gmin, gmax = spec.gain_min, spec.gain_max
    if gain_limits:
        gmin, gmax = max(gmin, gain_limits[0]), min(gmax, gain_limits[1])
        gmin = min(gmin, gmax)
    exp = product / 10 ** (gmin / 200)
    gain = gmin
    if exp > spec.exp_max_s:
        exp = spec.exp_max_s
        gain = int(round(200 * math.log10(product / exp)))
        gain = int(min(max(gain, gmin), gmax))
    exp = float(min(max(exp, spec.exp_min_s), spec.exp_max_s))
    return round(exp, 6), int(gain)


def next_settings(
    stats: FrameStats,
    exposure_s: float,
    gain: int,
    spec: PhaseSpec,
    circle: Ellipse | None,
    band_frac: float = 0.35,
    target: float | None = None,
    gain_limits: tuple[int, int] | None = None,
) -> tuple[float, int, Metering]:
    """Exposure/gain for the next frame given the last frame's stats."""
    m = meter(stats, circle, band_frac)
    tgt = target if target is not None else spec.sky_target

    measured = max(m.sky_frac, 1e-4)
    ratio = tgt / measured
    # Highlight guard: if the brightest in-circle region is clipping, never
    # brighten, and pull down hard when the sky band itself is near saturation.
    if m.bright_frac > 0.97:
        ratio = min(ratio, 1.0)
    if m.sky_frac > 0.85 or stats.saturated_frac > 0.05:
        ratio = min(ratio, 0.25)
    ratio = min(max(ratio, 1 / MAX_STEP), MAX_STEP)
    if 1 / DEADBAND < ratio < DEADBAND:
        ratio = 1.0

    product = exposure_product(exposure_s, gain) * ratio
    exp, g = split_product(product, spec, gain_limits)
    return exp, g, m
