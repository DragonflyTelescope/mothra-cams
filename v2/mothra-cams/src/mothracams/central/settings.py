"""Per-camera persisted settings (cameras.yaml).

Everything that should survive a restart and that you might tune per camera:

    b14m11:
      mode: auto            # auto | manual
      manual: {exposure_s: 2.0, gain: 300}
      paused: false
      circle: {cx: 0.5, cy: 0.52, rx: 0.47, ry: 0.70}   # null = not yet known
      sky_band_frac: 0.35
      change_threshold: 0.15
      change_frac: 0.01
      phase_overrides:      # written by "save as auto defaults"
        night_open: {exposure_s: 8.0, gain: 400, sky_target: 0.12}

The file is rewritten atomically on every change; hand edits while the server
is running will be overwritten, so edit with the server stopped (or via API).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from mothracams.shared.models import Ellipse


class ManualSettings(BaseModel):
    exposure_s: float = Field(1.0, gt=0, le=600)
    gain: int = Field(200, ge=0, le=1000)


class PhaseOverride(BaseModel):
    exposure_s: float | None = None
    gain: int | None = None
    sky_target: float | None = Field(None, gt=0, lt=1)


class CameraSettings(BaseModel):
    mode: Literal["auto", "manual"] = "auto"
    manual: ManualSettings = ManualSettings()
    paused: bool = False
    circle: Ellipse | None = None
    sky_band_frac: float = Field(0.35, gt=0.05, le=1.0)
    change_threshold: float = Field(0.15, gt=0)
    change_frac: float = Field(0.01, gt=0, le=1)
    phase_overrides: dict[str, PhaseOverride] = {}


class SettingsStore:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        self._data: dict[str, CameraSettings] = {}
        if path.exists():
            raw = yaml.safe_load(path.read_text()) or {}
            for name, d in raw.items():
                self._data[name] = CameraSettings.model_validate(d or {})

    def get(self, camera: str) -> CameraSettings:
        with self._lock:
            return self._data.setdefault(camera, CameraSettings()).model_copy(deep=True)

    def update(self, camera: str, **changes) -> CameraSettings:
        with self._lock:
            cur = self._data.setdefault(camera, CameraSettings())
            new = cur.model_copy(update=changes, deep=True)
            new = CameraSettings.model_validate(new.model_dump())  # re-validate
            self._data[camera] = new
            self._write()
            return new.model_copy(deep=True)

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        out = {k: v.model_dump(mode="json") for k, v in sorted(self._data.items())}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(yaml.safe_dump(out, sort_keys=False))
        os.replace(tmp, self.path)
