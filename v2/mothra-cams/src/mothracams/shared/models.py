"""Pydantic models shared by the Pi image server and the central server.

Geometry convention: everything spatial is in *normalized* frame coordinates
(0..1 in x and y, origin top-left), so the central server never needs to know
a sensor's pixel dimensions to describe a crop or an image-circle mask.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------


class Ellipse(BaseModel):
    """Fisheye image circle (an ellipse in normalized coords)."""

    cx: float = Field(0.5, ge=0, le=1)
    cy: float = Field(0.5, ge=0, le=1)
    rx: float = Field(0.5, gt=0, le=1.5)  # fraction of frame width
    ry: float = Field(0.5, gt=0, le=1.5)  # fraction of frame height


class Box(BaseModel):
    """Axis-aligned box in normalized coords."""

    x0: float = Field(0.0, ge=0, le=1)
    y0: float = Field(0.0, ge=0, le=1)
    x1: float = Field(1.0, ge=0, le=1)
    y1: float = Field(1.0, ge=0, le=1)


# --------------------------------------------------------------------------
# /expose
# --------------------------------------------------------------------------


class StretchParams(BaseModel):
    """Display stretch: linear between two percentiles, then gamma.

    Percentiles are computed inside ``ExposeRequest.circle`` when one is given,
    so the black vignette and the bright vents don't dominate.
    """

    lo_pct: float = Field(0.5, ge=0, le=100)
    hi_pct: float = Field(99.8, ge=0, le=100)
    gamma: float = Field(1.0, gt=0, le=5)


class ExposeRequest(BaseModel):
    exposure_s: float = Field(..., gt=0, le=600, description="Exposure time, seconds")
    gain: int = Field(..., ge=0, le=1000)
    bin: Literal[1, 2] = Field(
        1, description="On-camera binning. 2 = 4x less data, faster readout (live mode)"
    )

    # Optional geometry (normalized). The Pi is told these by central; it never
    # stores them.
    circle: Ellipse | None = Field(
        None, description="Image circle: stretch stats inside it, blank outside"
    )
    blank_outside_circle: bool = True
    crop: Box | None = Field(None, description="Crop applied after stretch")

    stretch: StretchParams = StretchParams()
    max_dim: int | None = Field(
        None,
        ge=64,
        le=8192,
        description="Downscale so the long side <= this (live mode)",
    )
    webp_quality: int = Field(60, ge=1, le=100)
    webp_method: int = Field(4, ge=0, le=6, description="0 fast .. 6 small/slow")

    grid: int = Field(32, ge=4, le=128, description="Metering grid cells per side")
    wait_s: float = Field(
        30.0, ge=0, le=600, description="How long to wait if the camera is busy"
    )


class FrameStats(BaseModel):
    """Raw-ADU statistics on the full mono frame (before stretch/crop/blanking).

    ADU is 16-bit full scale (ZWO left-justifies RAW16), i.e. 0..65535
    regardless of the sensor's native bit depth.
    """

    p01: float
    p50: float
    p99: float
    p999: float
    mean: float
    saturated_frac: float = Field(..., description="Fraction of pixels >= saturation")
    # grid x grid block medians (row-major, top row first), raw ADU.
    grid: list[list[int]]


class ExposeResponse(BaseModel):
    camera_model: str
    is_color: bool
    exposure_s: float
    gain: int
    bin: int = 1
    # Pi wall clock (UTC, epoch seconds). Central also records receive time.
    t_start: float
    t_end: float
    sensor_temp_c: float | None
    raw_shape: tuple[int, int]  # (height, width) of the mono frame
    out_shape: tuple[int, int]  # (height, width) of the encoded webp
    stats: FrameStats
    webp_b64: str
    timings_ms: dict[str, float] = {}


# --------------------------------------------------------------------------
# /health
# --------------------------------------------------------------------------

CameraState = Literal["ok", "busy", "error", "absent"]


class ControlRange(BaseModel):
    min: int
    max: int
    default: int


class CameraHealth(BaseModel):
    state: CameraState
    error: str | None = None
    model: str | None = None
    is_color: bool | None = None
    bayer_pattern: str | None = None
    max_width: int | None = None
    max_height: int | None = None
    bit_depth: int | None = None
    pixel_size_um: float | None = None
    sensor_temp_c: float | None = None
    gain_range: ControlRange | None = None
    exposure_range_us: ControlRange | None = None
    frames_captured: int = 0
    consecutive_failures: int = 0
    last_frame_t: float | None = None
    simulated: bool = False


class PiHealth(BaseModel):
    hostname: str
    version: str
    uptime_s: float
    time_utc: float
    camera: CameraHealth
