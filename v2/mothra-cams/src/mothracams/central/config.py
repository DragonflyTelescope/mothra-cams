"""Central server configuration (env / .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class CentralConfig:
    port: int = int(_env("MOTHRACAMS_PORT", "8087"))
    data_dir: Path = Path(_env("MOTHRACAMS_DATA_DIR", "/home/mothra/mothracams-data"))

    # Shared-password UI auth (same pattern as the other elytron apps).
    ui_password: str = _env("MOTHRACAMS_UI_PASSWORD", "")
    ui_secret: str = _env("MOTHRACAMS_UI_SECRET", "")

    # Services on elytron.
    enclosure_url: str = _env("MOTHRACAMS_ENCLOSURE_URL", "http://10.14.11.220:8010")
    mount_host: str = _env("MOTHRACAMS_MOUNT_HOST", "10.14.11.220")
    enclosure_poll_s: float = float(_env("MOTHRACAMS_ENCLOSURE_POLL_S", "30"))
    mount_poll_s: float = float(_env("MOTHRACAMS_MOUNT_POLL_S", "10"))

    retention_days: float = float(_env("MOTHRACAMS_RETENTION_DAYS", "7"))
    # Archive sampling (roof open): at most one saved frame per camera this
    # often, plus any frame where the mount moved by more than mount_move_deg
    # since the last saved one (catches slews). Live view covers real time.
    archive_every_s: float = float(_env("MOTHRACAMS_ARCHIVE_EVERY_S", "60"))
    mount_move_deg: float = float(_env("MOTHRACAMS_MOUNT_MOVE_DEG", "1.0"))
    # Saved frames are downscaled to this long side (the live/latest view keeps
    # the Pi's full 2000 px). 1600 px is ~1/3 the bytes of 2000 on noisy night frames.
    archive_max_dim: int = int(_env("MOTHRACAMS_ARCHIVE_MAX_DIM", "1600"))
    archive_quality: int = int(_env("MOTHRACAMS_ARCHIVE_QUALITY", "60"))
    # Comma-separated subset of cameras to run (default: whole fleet). Handy for
    # testing against one or two Pis.
    only_cameras: list[str] = field(
        default_factory=lambda: [
            c.strip() for c in _env("MOTHRACAMS_ONLY", "").split(",") if c.strip()
        ]
    )

    @property
    def frames_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "frames.sqlite"

    @property
    def cameras_file(self) -> Path:
        """Per-camera persisted settings (circle, auto defaults, thresholds)."""
        return self.data_dir / "cameras.yaml"
