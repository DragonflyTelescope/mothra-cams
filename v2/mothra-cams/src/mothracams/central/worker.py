"""One asyncio worker per camera: decides when and how to expose, talks to the
Pi, runs auto-exposure, decides what to archive, keeps the latest frame.

States
------
* normal  scheduled capture per the phase (sun altitude x roof state)
* paused  no scheduled capture (``snap`` still works)
* live    fast stills with user-set exposure/gain; nothing archived; ends
          after LIVE_IDLE_S without a client fetching a live frame

Mode (auto/manual) only affects normal capture: manual uses the stored manual
exposure/gain until switched back to auto.
"""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import math
import time
from dataclasses import dataclass, field

import httpx
import numpy as np
from PIL import Image

from mothracams.central import exposure as ae
from mothracams.central.changes import grid_change
from mothracams.central.config import CentralConfig
from mothracams.central.context import SiteContext
from mothracams.central.geometry import detect_circle, inside_cells
from mothracams.central.policy import HEARTBEAT_S, PhaseSpec, phase_for
from mothracams.central.settings import CameraSettings, SettingsStore
from mothracams.central.store import FrameRecord, FrameStore
from mothracams.central.sun import sun_altitude
from mothracams.shared.fleet import CameraSpec
from mothracams.shared.models import Box, Ellipse, ExposeRequest, ExposeResponse

log = logging.getLogger(__name__)

LIVE_IDLE_S = 15 * 60
# If a Pi's clock disagrees with elytron by more than this, frame timestamps
# are moved onto elytron's clock (Pis have no RTC; without NTP they can be
# months off after a reboot).
CLOCK_TOL_S = 2.0
HEALTH_EVERY_S = 60
CIRCLE_RETRY_S = 10 * 60

ARCHIVE_RENDER = {"max_dim": 2000, "webp_quality": 60, "webp_method": 4}
LIVE_RENDER = {"bin": 2, "max_dim": 1000, "webp_quality": 50, "webp_method": 1}


@dataclass
class LiveState:
    exposure_s: float
    gain: int
    started: float = field(default_factory=time.time)
    last_touch: float = field(default_factory=time.time)
    frames: int = 0


@dataclass
class Latest:
    webp: bytes
    t: float
    exposure_s: float
    gain: int
    width: int
    height: int
    kind: str  # archive | live
    phase: str | None = None
    mode: str | None = None
    archived: bool = False
    reason: str | None = None
    frame_id: int | None = None
    sky_frac: float | None = None
    thumb: bytes | None = None  # small webp for the home-page tiles


THUMB_MAX_W = 560  # ~2x a tile's on-screen width, so it stays sharp on HiDPI


def shrink_webp(webp: bytes, max_dim: int, quality: int = 60) -> tuple[bytes, int, int]:
    """Downscale a webp so its long side is <= max_dim; returns (bytes, w, h).
    Returns the input untouched if it is already small enough."""
    im = Image.open(io.BytesIO(webp))
    w, h = im.size
    if max(w, h) <= max_dim:
        return webp, w, h
    k = max_dim / max(w, h)
    im = im.resize(
        (max(1, round(w * k)), max(1, round(h * k))), Image.Resampling.LANCZOS
    )
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue(), im.width, im.height


def make_thumb(webp: bytes, max_w: int = THUMB_MAX_W) -> bytes:
    im = Image.open(io.BytesIO(webp))
    if im.width > max_w:
        im = im.resize(
            (max_w, max(1, round(im.height * max_w / im.width))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=60, method=4)
    return buf.getvalue()


def altaz_sep_deg(a: dict, b: dict) -> float | None:
    """Angular separation between two mount alt/az readings, degrees."""
    try:
        alt1, az1 = math.radians(a["mount_alt"]), math.radians(a["mount_az"])
        alt2, az2 = math.radians(b["mount_alt"]), math.radians(b["mount_az"])
    except (KeyError, TypeError):
        return None
    c = math.sin(alt1) * math.sin(alt2) + math.cos(alt1) * math.cos(alt2) * math.cos(
        az1 - az2
    )
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def circle_crop(c: Ellipse, pad: float = 0.01) -> Box:
    return Box(
        x0=max(0.0, c.cx - c.rx - pad),
        y0=max(0.0, c.cy - c.ry - pad),
        x1=min(1.0, c.cx + c.rx + pad),
        y1=min(1.0, c.cy + c.ry + pad),
    )


class CameraWorker:
    def __init__(
        self,
        spec: CameraSpec,
        cfg: CentralConfig,
        settings: SettingsStore,
        store: FrameStore,
        ctx: SiteContext,
        client: httpx.AsyncClient,
    ):
        self.spec = spec
        self.cfg = cfg
        self.settings = settings
        self.store = store
        self.ctx = ctx
        self.client = client

        self.state = "starting"  # starting | ok | down | paused | live
        self.error: str | None = None
        self.failures = 0
        self.last_ok_t: float | None = None
        self.health: dict | None = None
        self._health_t = 0.0
        self.clock_skew: float | None = None  # elytron time - Pi time, seconds

        self.latest: Latest | None = None  # newest normal frame (archived or not)
        self.latest_live: Latest | None = None
        self.live: LiveState | None = None

        # auto-exposure state
        self.ae_exp: float | None = None
        self.ae_gain: int | None = None
        self.ae_phase: str | None = None
        self.phase: PhaseSpec | None = None
        self.bias: float | None = None

        # change detection state
        self._ref_grid: list[list[int]] | None = None
        self._ref_product: float | None = None
        self._last_archived_t = 0.0
        self._last_archived_phase: str | None = None
        self._last_archived_mount: dict | None = None
        self.last_change_t: float | None = None

        self._last_capture_start = 0.0
        self._circle_try_t = 0.0
        self._wake = asyncio.Event()
        self._snaps: list[asyncio.Future] = []

    # ------------------------------------------------------------------
    # External controls (called from the API)
    # ------------------------------------------------------------------

    def wake(self) -> None:
        self._wake.set()

    async def snap(self, timeout: float = 180) -> int | None:
        """Take (and archive) a frame now with the current settings."""
        fut = asyncio.get_running_loop().create_future()
        self._snaps.append(fut)
        self.wake()
        return await asyncio.wait_for(fut, timeout)

    def start_live(
        self, exposure_s: float | None = None, gain: int | None = None
    ) -> LiveState:
        if exposure_s is None or gain is None:
            exposure_s, gain = self._current_normal_settings(
                self.settings.get(self.spec.name)
            )
            # live frames are binned 2x2 in software: same per-pixel signal, so
            # the normal settings are a sensible start (capped for responsiveness)
            exposure_s = min(exposure_s, 2.0)
        self.live = LiveState(exposure_s=exposure_s, gain=gain)
        self.state = "live"
        self.wake()
        return self.live

    def set_live(self, exposure_s: float, gain: int) -> LiveState:
        if self.live is None:
            return self.start_live(exposure_s, gain)
        self.live.exposure_s, self.live.gain = exposure_s, gain
        self.live.last_touch = time.time()
        return self.live

    def touch_live(self) -> None:
        if self.live:
            self.live.last_touch = time.time()

    def stop_live(self) -> None:
        self.live = None
        self.latest_live = None
        if self.state == "live":
            self.state = "ok"
        self._last_capture_start = 0.0  # resume normal capture straight away
        self.wake()

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self) -> dict:
        s = self.settings.get(self.spec.name)
        lt = self.latest
        cam_health = (self.health or {}).get("camera") or {}
        return {
            "name": self.spec.name,
            "kind": self.spec.kind,
            "building": self.spec.building,
            "col": self.spec.col,
            "row": self.spec.row,
            "ip": self.spec.ip,
            "state": "paused"
            if s.paused and self.state not in ("live", "down")
            else self.state,
            "error": self.error,
            "failures": self.failures,
            "last_ok_t": self.last_ok_t,
            "mode": s.mode,
            "manual": s.manual.model_dump(),
            "paused": s.paused,
            "phase": self.phase.name if self.phase else None,
            "interval_s": self.phase.interval_s if self.phase else None,
            "roof": self.ctx.roof(self.spec.building),
            "roof_applied": self.roof(),
            "mount": self.ctx.mount(self.spec.name)
            if self.spec.kind == "mount"
            else None,
            "ae": {"exposure_s": self.ae_exp, "gain": self.ae_gain},
            "circle": s.circle.model_dump() if s.circle else None,
            "camera_model": cam_health.get("model"),
            "sensor_temp_c": cam_health.get("sensor_temp_c"),
            "clock_skew_s": self.clock_skew,
            "latest": None
            if lt is None
            else {
                "t": lt.t,
                "exposure_s": lt.exposure_s,
                "gain": lt.gain,
                "phase": lt.phase,
                "mode": lt.mode,
                "archived": lt.archived,
                "reason": lt.reason,
                "frame_id": lt.frame_id,
                "sky_frac": lt.sky_frac,
                "width": lt.width,
                "height": lt.height,
            },
            "last_change_t": self.last_change_t,
            "live": None
            if self.live is None
            else {
                "exposure_s": self.live.exposure_s,
                "gain": self.live.gain,
                "started": self.live.started,
                "frames": self.live.frames,
                "expires_in_s": max(
                    0, LIVE_IDLE_S - (time.time() - self.live.last_touch)
                ),
            },
        }

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        while True:
            try:
                await self._step()
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - a worker must never die
                log.exception("%s: unexpected error", self.spec.name)
                self.error = f"{type(e).__name__}: {e}"
                await self._sleep(10)

    async def _sleep(self, seconds: float) -> None:
        """Sleep, but wake early on a control event."""
        self._wake.clear()
        try:
            await asyncio.wait_for(self._wake.wait(), timeout=max(0.0, seconds))
        except TimeoutError:
            pass

    async def _step(self) -> None:
        now = time.time()
        if now - self._health_t > HEALTH_EVERY_S:
            await self._refresh_health()

        # ---- live mode ----
        if self.live is not None:
            if now - self.live.last_touch > LIVE_IDLE_S:
                log.info(
                    "%s: live mode idle for %ds, ending", self.spec.name, LIVE_IDLE_S
                )
                self.stop_live()
                return
            await self._live_frame()
            return

        s = self.settings.get(self.spec.name)
        self.phase = phase_for(sun_altitude(now), self.roof())

        snap = bool(self._snaps)
        if s.paused and not snap:
            if self.state != "down":
                self.state = "paused"
            await self._sleep(30)
            return

        due = self._last_capture_start + self.phase.interval_s
        if not snap and now < due:
            await self._sleep(due - now)
            return

        await self._normal_frame(s, snap)

    # ------------------------------------------------------------------
    # Frames
    # ------------------------------------------------------------------

    def roof(self):
        """Roof state that applies to this camera. All-skys look at the open sky
        whatever the building's roof is doing, so they always use open phases."""
        if self.spec.kind == "allsky":
            return "open"
        return self.ctx.roof(self.spec.building)

    def _gain_limits(self) -> tuple[int, int] | None:
        gr = ((self.health or {}).get("camera") or {}).get("gain_range")
        return (gr["min"], gr["max"]) if gr else None

    def _current_normal_settings(self, s: CameraSettings) -> tuple[float, int]:
        if s.mode == "manual":
            return s.manual.exposure_s, s.manual.gain
        phase = self.phase or phase_for(sun_altitude(), self.roof())
        if self.ae_phase != phase.name or self.ae_exp is None:
            # New phase (or first frame): start from the override or the prior.
            ov = s.phase_overrides.get(phase.name)
            self.ae_exp = (
                ov.exposure_s if ov and ov.exposure_s else None
            ) or phase.prior_exposure_s
            self.ae_gain = (
                ov.gain if ov and ov.gain is not None else None
            ) or phase.prior_gain
            self.ae_phase = phase.name
            self._ref_grid = None  # change reference is per phase
        return self.ae_exp, self.ae_gain

    def _request(
        self, s: CameraSettings, exposure_s: float, gain: int, live: bool
    ) -> ExposeRequest:
        render = LIVE_RENDER if live else ARCHIVE_RENDER
        grid = (
            64
            if (self.phase and self.phase.archive == "on_change" and not live)
            else 32
        )
        return ExposeRequest(
            exposure_s=exposure_s,
            gain=gain,
            circle=s.circle,
            crop=circle_crop(s.circle) if s.circle else None,
            grid=grid,
            wait_s=exposure_s + 30,
            **render,
        )

    async def _expose(self, req: ExposeRequest) -> tuple[ExposeResponse, bytes, float]:
        t_req = time.time()
        resp = await self.client.post(
            f"{self.spec.api_url}/expose",
            content=req.model_dump_json(),
            headers={"Content-Type": "application/json"},
            timeout=httpx.Timeout(req.exposure_s + 60, connect=5),
        )
        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail")
            except Exception:  # noqa: BLE001
                detail = resp.text[:200]
            raise RuntimeError(f"Pi HTTP {resp.status_code}: {detail}")
        r = ExposeResponse.model_validate_json(resp.content)
        webp = base64.b64decode(r.webp_b64)
        r.webp_b64 = ""
        self._ok()
        return r, webp, t_req

    def _ok(self) -> None:
        if self.failures:
            log.info("%s: back online after %d failures", self.spec.name, self.failures)
        self.failures = 0
        self.error = None
        self.last_ok_t = time.time()
        if self.state in ("starting", "down", "paused"):
            self.state = "ok"

    async def _fail(self, e: Exception) -> None:
        self.failures += 1
        self.error = f"{type(e).__name__}: {e}"
        self.state = "down"
        backoff = min(5 * 2 ** min(self.failures - 1, 5), 120)
        # Log the first failure and then every 20th, so a camera that's simply
        # not deployed yet doesn't flood the log (state/error are in /api/cameras).
        level = (
            logging.WARNING
            if self.failures == 1 or self.failures % 20 == 0
            else logging.DEBUG
        )
        log.log(
            level,
            "%s: %s (failure %d, retry in %ds)",
            self.spec.name,
            self.error,
            self.failures,
            backoff,
        )
        for fut in self._snaps:
            if not fut.done():
                fut.set_exception(RuntimeError(self.error))
        self._snaps.clear()
        await self._sleep(backoff)

    async def _live_frame(self) -> None:
        live = self.live
        s = self.settings.get(self.spec.name)
        req = self._request(s, live.exposure_s, live.gain, live=True)
        try:
            r, webp, _ = await self._expose(req)
        except Exception as e:  # noqa: BLE001
            await self._fail(e)
            return
        if self.live is None:  # stopped while exposing
            return
        self.live.frames += 1
        self.state = "live"
        t_live, _ = self._to_central_time(r, time.time())
        self.latest_live = Latest(
            webp=webp,
            t=t_live,
            exposure_s=r.exposure_s,
            gain=r.gain,
            width=r.out_shape[1],
            height=r.out_shape[0],
            kind="live",
        )

    async def _normal_frame(self, s: CameraSettings, snap: bool) -> None:
        phase = self.phase
        exp, gain = self._current_normal_settings(s)
        req = self._request(s, exp, gain, live=False)
        self._last_capture_start = time.time()
        snaps, self._snaps = self._snaps, []
        try:
            r, webp, t_req = await self._expose(req)
        except Exception as e:  # noqa: BLE001
            self._snaps = snaps + self._snaps
            await self._fail(e)
            return
        t_recv = time.time()
        t_cap, skew = self._to_central_time(r, t_recv)

        # ---- metering + auto-exposure ----
        m = ae.meter(r.stats, s.circle, s.sky_band_frac)
        self.bias = m.bias
        if s.mode == "auto":
            ov = s.phase_overrides.get(phase.name)
            self.ae_exp, self.ae_gain, _ = ae.next_settings(
                r.stats,
                r.exposure_s,
                r.gain,
                phase,
                s.circle,
                s.sky_band_frac,
                target=ov.sky_target if ov and ov.sky_target else None,
                gain_limits=self._gain_limits(),
            )

        # ---- archive decision ----
        product = ae.exposure_product(r.exposure_s, r.gain)
        change_frac = None
        reason: str | None
        if snap:
            reason = "snap"
        elif phase.archive == "timed":
            reason = self._timed_reason(phase.name, t_recv)
        elif self._ref_grid is None:
            reason = "first"
        else:
            g = len(r.stats.grid)
            ch = grid_change(
                self._ref_grid,
                r.stats.grid,
                inside_cells(g, s.circle),
                m.bias,
                threshold=s.change_threshold,
                frac=s.change_frac,
                scale=product / self._ref_product if self._ref_product else None,
            )
            change_frac = ch.frac_changed
            if ch.changed:
                reason = "changed"
                self.last_change_t = t_cap
            elif t_recv - self._last_archived_t > HEARTBEAT_S:
                reason = "heartbeat"
            else:
                reason = None

        frame_id = None
        if reason is not None:
            save_bytes, save_w, save_h = webp, r.out_shape[1], r.out_shape[0]
            if not snap:  # snaps are deliberate: keep them full size
                try:
                    save_bytes, save_w, save_h = await asyncio.to_thread(
                        shrink_webp,
                        webp,
                        self.cfg.archive_max_dim,
                        self.cfg.archive_quality,
                    )
                except Exception as e:  # noqa: BLE001
                    log.warning("%s: archive downscale failed: %s", self.spec.name, e)
            rec = FrameRecord(
                camera=self.spec.name,
                t_capture=t_cap,
                t_received=t_recv,
                exposure_s=r.exposure_s,
                gain=r.gain,
                mode="snap" if snap else s.mode,
                phase=phase.name,
                reason=reason,
                width=save_w,
                height=save_h,
                sky_frac=m.sky_frac,
                change_frac=change_frac,
                sensor_temp_c=r.sensor_temp_c,
                clock_skew_s=round(skew, 3),
            )
            try:
                frame_id = await asyncio.to_thread(self.store.save, rec, save_bytes)
            except Exception as e:  # noqa: BLE001
                log.error("%s: failed to save frame: %s", self.spec.name, e)
            self._last_archived_t = t_recv
            self._last_archived_phase = phase.name
            self._last_archived_mount = self.ctx.mount(self.spec.name)
            if phase.archive == "on_change":
                self._ref_grid, self._ref_product = r.stats.grid, product

        try:
            thumb = await asyncio.to_thread(make_thumb, webp)
        except Exception as e:  # noqa: BLE001
            log.warning("%s: thumbnail failed: %s", self.spec.name, e)
            thumb = None
        self.latest = Latest(
            webp=webp,
            thumb=thumb,
            t=t_cap,
            exposure_s=r.exposure_s,
            gain=r.gain,
            width=r.out_shape[1],
            height=r.out_shape[0],
            kind="archive",
            phase=phase.name,
            mode=s.mode,
            archived=frame_id is not None,
            reason=reason,
            frame_id=frame_id,
            sky_frac=m.sky_frac,
        )
        for fut in snaps:
            if not fut.done():
                fut.set_result(frame_id)

        if s.circle is None:
            await self._maybe_detect_circle(webp, r)

    def _timed_reason(self, phase_name: str, now: float) -> str | None:
        """Roof-open archiving: sample every archive_every_s, but always keep
        the first frame of a new phase and frames where the mount has moved."""
        if self._last_archived_phase != phase_name:
            return "phase"
        if now - self._last_archived_t >= self.cfg.archive_every_s:
            return "interval"
        if self.spec.kind == "mount":
            cur = self.ctx.mount(self.spec.name)
            if cur and self._last_archived_mount:
                sep = altaz_sep_deg(cur, self._last_archived_mount)
                if sep is not None and sep > self.cfg.mount_move_deg:
                    return "mount_moved"
        return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _refresh_health(self) -> None:
        self._health_t = time.time()
        try:
            t0 = time.time()
            resp = await self.client.get(f"{self.spec.api_url}/health", timeout=5)
            t1 = time.time()
            resp.raise_for_status()
            self.health = resp.json()
            pi_t = self.health.get("time_utc")
            if pi_t:
                # midpoint of the request vs the Pi's clock: good to a few ms on the LAN
                self.clock_skew = round((t0 + t1) / 2 - float(pi_t), 3)
        except Exception as e:  # noqa: BLE001
            if self.state == "starting":
                self.state = "down"
                self.error = f"health: {type(e).__name__}: {e}"

    def _to_central_time(self, r: ExposeResponse, t_recv: float) -> tuple[float, float]:
        """(exposure start on elytron's clock, skew used). Prefers the skew
        measured via /health; falls back to estimating it from this reply."""
        skew = self.clock_skew
        if skew is None:
            proc_s = sum(v for k, v in r.timings_ms.items() if k != "capture") / 1000
            skew = t_recv - (r.t_end + proc_s)
        t = r.t_start + skew if abs(skew) > CLOCK_TOL_S else r.t_start
        return t, skew

    async def _maybe_detect_circle(self, webp: bytes, r: ExposeResponse) -> None:
        now = time.time()
        if now - self._circle_try_t < CIRCLE_RETRY_S:
            return
        # Only worth trying when the frame has some contrast; detect_circle does
        # its own flatness check on the stretched image, which also works on a
        # starry night sky against the black vignette.
        if r.stats.p99 - r.stats.p01 < 1000:
            return
        self._circle_try_t = now
        e, note = await self.detect_circle_from(webp)
        log.info("%s: circle auto-detect: %s (%s)", self.spec.name, e, note)
        if e is not None:
            self.settings.update(self.spec.name, circle=e)

    async def take_uncropped(self, max_dim: int = 1200) -> bytes:
        """A full-frame, unmasked frame with the current settings (circle editing)."""
        s = self.settings.get(self.spec.name)
        exp, gain = (
            (self.live.exposure_s, self.live.gain)
            if self.live
            else self._current_normal_settings(s)
        )
        req = ExposeRequest(
            exposure_s=exp, gain=gain, wait_s=exp + 60, max_dim=max_dim, webp_quality=80
        )
        _, webp, _ = await self._expose(req)
        return webp

    async def detect_circle_now(self, save: bool = True) -> tuple[Ellipse | None, str]:
        """Take an uncropped, unmasked frame and fit the image circle to it."""
        webp = await self.take_uncropped(max_dim=1000)
        e, note = await self.detect_circle_from(webp)
        if e is not None and save:
            self.settings.update(self.spec.name, circle=e)
        return e, note

    @staticmethod
    async def detect_circle_from(webp: bytes) -> tuple[Ellipse | None, str]:
        def _run():
            img = np.asarray(Image.open(io.BytesIO(webp)).convert("L"))
            return detect_circle(img)

        return await asyncio.to_thread(_run)
