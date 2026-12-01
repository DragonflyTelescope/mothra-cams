"""Image processing on the Pi: mono conversion, metering stats, stretch, webp.

Everything here is pure numpy/OpenCV/Pillow and hardware-free, so it can be
exercised with the simulator or saved raw frames.
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

from mothracams.shared.models import Box, Ellipse, ExposeRequest, FrameStats

try:
    import cv2
except ImportError:  # pragma: no cover - cv2 is in the Pi image
    cv2 = None

SATURATION_ADU = int(0.98 * 65535)

# ZWO names the Bayer pattern from the top-left 2x2; OpenCV names it from the
# second row/column, so the codes are "shifted" relative to ZWO's names.
_CV_BAYER_TO_GRAY = {
    "RG": "COLOR_BayerBG2GRAY",
    "BG": "COLOR_BayerRG2GRAY",
    "GR": "COLOR_BayerGB2GRAY",
    "GB": "COLOR_BayerGR2GRAY",
}


# --------------------------------------------------------------------------
# Mono conversion
# --------------------------------------------------------------------------


def to_mono(raw: np.ndarray, is_color: bool, bayer: str | None) -> np.ndarray:
    """Return a full-resolution uint16 mono frame.

    Colour sensors are demosaiced straight to luminance (OpenCV handles
    16-bit). Without OpenCV, fall back to 2x2 superpixel averaging upsampled
    back to full size: blurrier, but no checkerboard.
    """
    if not is_color:
        return raw
    if cv2 is not None:
        code = getattr(cv2, _CV_BAYER_TO_GRAY.get(bayer or "RG", "COLOR_BayerBG2GRAY"))
        return cv2.cvtColor(raw, code)
    h, w = raw.shape[0] // 2 * 2, raw.shape[1] // 2 * 2
    r = raw[:h, :w].astype(np.uint32)
    sp = (r[0::2, 0::2] + r[0::2, 1::2] + r[1::2, 0::2] + r[1::2, 1::2]) // 4
    return np.repeat(np.repeat(sp, 2, axis=0), 2, axis=1).astype(np.uint16)


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------


def ellipse_mask(shape: tuple[int, int], e: Ellipse) -> np.ndarray:
    h, w = shape
    yy, xx = np.ogrid[0:h, 0:w]
    return ((xx - e.cx * w) / (e.rx * w)) ** 2 + (
        (yy - e.cy * h) / (e.ry * h)
    ) ** 2 <= 1


def box_slices(shape: tuple[int, int], b: Box) -> tuple[slice, slice]:
    h, w = shape
    y0, y1 = sorted((int(round(b.y0 * h)), int(round(b.y1 * h))))
    x0, x1 = sorted((int(round(b.x0 * w)), int(round(b.x1 * w))))
    if y1 - y0 < 2 or x1 - x0 < 2:
        return slice(0, h), slice(0, w)
    return slice(y0, y1), slice(x0, x1)


# --------------------------------------------------------------------------
# Metering stats
# --------------------------------------------------------------------------


def block_medians(mono: np.ndarray, grid: int, subsample: int = 2) -> np.ndarray:
    """grid x grid array of block medians (raw ADU), top row first."""
    h, w = mono.shape
    bh, bw = h // grid, w // grid
    a = mono[: bh * grid : subsample, : bw * grid : subsample]
    sbh, sbw = a.shape[0] // grid, a.shape[1] // grid
    a = a[: sbh * grid, : sbw * grid]
    blocks = (
        a.reshape(grid, sbh, grid, sbw).transpose(0, 2, 1, 3).reshape(grid, grid, -1)
    )
    return np.median(blocks, axis=2)


def frame_stats(mono: np.ndarray, grid: int = 32) -> FrameStats:
    sub = mono[::4, ::4]
    p01, p50, p99, p999 = np.percentile(sub, [1, 50, 99, 99.9])
    return FrameStats(
        p01=float(p01),
        p50=float(p50),
        p99=float(p99),
        p999=float(p999),
        mean=float(sub.mean()),
        saturated_frac=float((sub >= SATURATION_ADU).mean()),
        grid=block_medians(mono, grid).astype(int).tolist(),
    )


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def render_webp(mono: np.ndarray, req: ExposeRequest) -> tuple[bytes, tuple[int, int]]:
    """Stretch -> blank outside circle -> crop -> downscale -> webp."""
    mask = ellipse_mask(mono.shape, req.circle) if req.circle else None

    # Stretch limits from pixels inside the circle (subsampled for speed).
    if mask is not None and mask[::4, ::4].any():
        sample = mono[::4, ::4][mask[::4, ::4]]
    else:
        sample = mono[::4, ::4].ravel()
    s = req.stretch
    lo, hi = np.percentile(sample, [s.lo_pct, s.hi_pct])
    if hi <= lo:
        hi = lo + 1.0

    f = (mono.astype(np.float32) - lo) / (hi - lo)
    np.clip(f, 0.0, 1.0, out=f)
    if s.gamma != 1.0:
        np.power(f, 1.0 / s.gamma, out=f)
    img = (f * 255.0 + 0.5).astype(np.uint8)

    if mask is not None and req.blank_outside_circle:
        img[~mask] = 0
    if req.crop is not None:
        ys, xs = box_slices(img.shape, req.crop)
        img = img[ys, xs]
    if req.max_dim is not None and max(img.shape) > req.max_dim:
        scale = req.max_dim / max(img.shape)
        new_wh = (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale)))
        if cv2 is not None:
            img = cv2.resize(img, new_wh, interpolation=cv2.INTER_AREA)
        else:
            img = np.asarray(Image.fromarray(img).resize(new_wh, Image.Resampling.BOX))

    buf = io.BytesIO()
    Image.fromarray(img).save(
        buf, format="WEBP", quality=req.webp_quality, method=req.webp_method
    )
    return buf.getvalue(), (int(img.shape[0]), int(img.shape[1]))


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")
