"""Site context polled directly from the elytron services.

* Enclosure (roof) state per building: ``GET {enclosure_url}/building/{N}/status``
  -> ``{"status": "Open" | "Closed" | ...}``
* Mount pointing per mount: ``GET http://{mount_host}:5{B}{C}{R}/mount/cached-pointing``
  -> ``{mount_alt, mount_az, mount_ra, mount_dec, connected, tracking}``

Values go stale after 3 missed polls; stale roof state reads as "unknown"
(which the scheduler treats like open: archive everything).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

import httpx

from mothracams.central.config import CentralConfig
from mothracams.central.policy import Roof
from mothracams.shared.fleet import CameraSpec

log = logging.getLogger(__name__)


@dataclass
class Reading:
    value: dict | None = None
    t: float = 0.0
    error: str | None = None

    def fresh(self, max_age: float) -> bool:
        return self.value is not None and time.time() - self.t < max_age


@dataclass
class SiteContext:
    cfg: CentralConfig
    cameras: list[CameraSpec]
    enclosures: dict[int, Reading] = field(default_factory=dict)
    mounts: dict[str, Reading] = field(default_factory=dict)

    def roof(self, building: int) -> Roof:
        r = self.enclosures.get(building)
        if not r or not r.fresh(3 * self.cfg.enclosure_poll_s):
            return "unknown"
        status = str(r.value.get("status", "")).lower()
        if status == "open":
            return "open"
        if status in ("closed", "close"):
            return "closed"
        return "unknown"  # opening/closing/error: archive everything

    def mount(self, name: str) -> dict | None:
        r = self.mounts.get(name)
        if not r or not r.fresh(3 * self.cfg.mount_poll_s):
            return None
        return r.value

    async def run(self) -> None:
        buildings = sorted({c.building for c in self.cameras})
        mounts = [c for c in self.cameras if c.kind == "mount"]
        async with httpx.AsyncClient(timeout=5.0) as client:
            await asyncio.gather(
                self._poll_loop(
                    self.cfg.enclosure_poll_s,
                    lambda: asyncio.gather(
                        *(self._enclosure(client, b) for b in buildings)
                    ),
                ),
                self._poll_loop(
                    self.cfg.mount_poll_s,
                    lambda: asyncio.gather(*(self._mount(client, m) for m in mounts)),
                ),
            )

    @staticmethod
    async def _poll_loop(interval: float, fn) -> None:
        while True:
            try:
                await fn()
            except Exception as e:  # noqa: BLE001 - never let polling die
                log.warning("poll error: %s", e)
            await asyncio.sleep(interval)

    async def _enclosure(self, client: httpx.AsyncClient, building: int) -> None:
        r = self.enclosures.setdefault(building, Reading())
        try:
            resp = await client.get(
                f"{self.cfg.enclosure_url}/building/{building}/status"
            )
            resp.raise_for_status()
            r.value, r.t, r.error = resp.json(), time.time(), None
        except Exception as e:  # noqa: BLE001
            r.error = f"{type(e).__name__}: {e}"

    async def _mount(self, client: httpx.AsyncClient, cam: CameraSpec) -> None:
        r = self.mounts.setdefault(cam.name, Reading())
        try:
            resp = await client.get(
                f"http://{self.cfg.mount_host}:{cam.mount_api_port}/mount/cached-pointing"
            )
            resp.raise_for_status()
            p = resp.json()
            if isinstance(p.get("payload"), dict):  # some elytron servers wrap replies
                p = p["payload"]
            r.value = {
                k: p.get(k)
                for k in (
                    "mount_alt",
                    "mount_az",
                    "mount_ra",
                    "mount_dec",
                    "connected",
                    "tracking",
                )
            }
            r.t, r.error = time.time(), None
        except Exception as e:  # noqa: BLE001
            r.error = f"{type(e).__name__}: {e}"
