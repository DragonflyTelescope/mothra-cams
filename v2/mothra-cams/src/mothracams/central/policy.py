"""Phases, cadence and exposure envelopes.

A camera's *phase* combines the sun altitude band with the roof state of its
building. The phase decides:

* how often to take a frame (``interval_s``; 0 = back-to-back),
* how frames are archived: "timed" (one every archive_every_s, plus any frame
  where the mount has moved) or "on_change" (only when the scene changes,
  plus a heartbeat),
* the starting exposure/gain (``prior``) when auto-exposure has nothing better,
* the envelope auto-exposure must stay inside.

These are defaults; per-camera overrides (from "save as auto defaults") live
in cameras.yaml and are applied by ``CameraSettings``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SunBand = Literal["day", "twilight", "dark_twilight", "night"]
Roof = Literal["open", "closed", "unknown"]


def sun_band(alt_deg: float) -> SunBand:
    if alt_deg > 0:
        return "day"
    if alt_deg > -12:
        return "twilight"
    if alt_deg > -18:
        return "dark_twilight"
    return "night"


@dataclass(frozen=True)
class PhaseSpec:
    name: str
    interval_s: float
    archive: Literal["timed", "on_change"]
    prior_exposure_s: float
    prior_gain: int
    exp_min_s: float
    exp_max_s: float
    gain_min: int
    gain_max: int
    # Target for the sky band's bias-subtracted median, as a fraction of full scale.
    sky_target: float


# Open roof (or roof state unknown: treated as open). Capture cadence here is for
# the live tile; archiving is sampled separately (see CentralConfig.archive_every_s).
_OPEN = {
    "day": PhaseSpec("day_open", 60, "timed", 0.000658, 100, 32e-6, 1.0, 0, 300, 0.30),
    "twilight": PhaseSpec("twilight_open", 90, "timed", 0.05, 200, 32e-6, 10.0, 0, 420, 0.30),
    "dark_twilight": PhaseSpec("dark_twilight_open", 30, "timed", 5.0, 300, 1e-3, 10.0, 200, 420, 0.30),
    "night": PhaseSpec("night_open", 0, "timed", 10.0, 420, 1e-3, 10.0, 300, 420, 0.30),
}  # fmt: skip

# Closed roof: steady cadence, archive only on change (heartbeat in worker).
_CLOSED = {
    "day": PhaseSpec("day_closed", 45, "on_change", 0.05, 200, 32e-6, 10.0, 0, 420, 0.25),
    "twilight": PhaseSpec("twilight_closed", 45, "on_change", 1.0, 300, 1e-3, 30.0, 100, 420, 0.25),
    "dark_twilight": PhaseSpec("dark_twilight_closed", 45, "on_change", 30.0, 420, 1e-3, 60.0, 200, 420, 0.25),
    "night": PhaseSpec("night_closed", 45, "on_change", 30.0, 420, 1e-3, 60.0, 200, 420, 0.25),
}  # fmt: skip


def phase_for(alt_deg: float, roof: Roof) -> PhaseSpec:
    band = sun_band(alt_deg)
    return (_CLOSED if roof == "closed" else _OPEN)[band]


ALL_PHASES = {p.name: p for p in [*_OPEN.values(), *_CLOSED.values()]}

# Heartbeat for on_change archiving: always keep at least one frame this often.
HEARTBEAT_S = 15 * 60
