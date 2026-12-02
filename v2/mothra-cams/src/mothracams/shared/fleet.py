"""Static definition of the camera fleet.

The camera Pis are deliberately NOT in mothraconf; this module is the single
source of truth for which cameras exist and where they live. mcli and the
central server both import it.

IP pattern
----------
* mount ``bXXmYY`` -> ``10.1XX.YY.200``   (b14m11 -> 10.114.11.200)
* all-sky ``bXXallsky`` -> ``10.1XX.0.100``
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

PI_API_PORT = 5010

CameraKind = Literal["mount", "allsky"]

# Mounts that currently have a camera.
MOUNT_CAMERAS: list[str] = [
    "b14m11", "b14m14", "b14m15",
    "b14m23", "b14m24", "b14m25",
    "b14m33", "b14m34", "b14m35",
    "b15m11", "b15m12","b15m13","b15m14",
    "b15m21", "b15m22", "b15m23","b15m24",
    "b15m31", "b15m32", "b15m33","b15m34"
]  # fmt: skip

ALLSKY_CAMERAS: list[str] = ["b14allsky", "b15allsky"]

_MOUNT_RE = re.compile(r"^b(\d{2})m(\d)(\d)$")
_ALLSKY_RE = re.compile(r"^b(\d{2})allsky$")


@dataclass(frozen=True)
class CameraSpec:
    name: str
    kind: CameraKind
    building: int
    # Grid position within the building (mount 23 -> col 2, row 3); None for all-skys.
    col: int | None
    row: int | None
    ip: str

    @property
    def mount(self) -> str | None:
        return self.name if self.kind == "mount" else None

    @property
    def api_url(self) -> str:
        return f"http://{self.ip}:{PI_API_PORT}"

    @property
    def mount_api_port(self) -> int | None:
        """Port of this mount's server on elytron (b14m11 -> 51411)."""
        if self.kind != "mount":
            return None
        return int(f"5{self.building}{self.col}{self.row}")


def parse_camera(name: str) -> CameraSpec:
    if m := _MOUNT_RE.match(name):
        building, col, row = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return CameraSpec(
            name=name,
            kind="mount",
            building=building,
            col=col,
            row=row,
            ip=f"10.1{building:02d}.{col}{row}.200",
        )
    if m := _ALLSKY_RE.match(name):
        building = int(m.group(1))
        return CameraSpec(
            name=name,
            kind="allsky",
            building=building,
            col=None,
            row=None,
            ip=f"10.1{building:02d}.0.100",
        )
    raise ValueError(f"Unrecognised camera name {name!r} (want bXXmYY or bXXallsky)")


def all_cameras() -> list[CameraSpec]:
    return [parse_camera(n) for n in ALLSKY_CAMERAS + MOUNT_CAMERAS]


def cameras_by_name() -> dict[str, CameraSpec]:
    return {c.name: c for c in all_cameras()}


def camera_for_ip(ip: str) -> CameraSpec | None:
    for c in all_cameras():
        if c.ip == ip:
            return c
    return None
