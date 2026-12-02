"""Central mothra-cams server (elytron, port 8087).

Runs one worker per camera, polls roof/mount state, archives frames, prunes
the archive, and serves the API + web UI.

Auth follows the other elytron apps: browser data endpoints (``/api/ui/*``:
images, frame history, keep flags) need the shared-password session cookie;
control endpoints (``/api/cameras/...`` mode/pause/snap/live, ``/api/fleet``)
are open on the LAN so mcli can drive them.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from mothracams import __version__
from mothracams.central.auth import SESSION_COOKIE, SESSION_TTL_S, UIAuth
from mothracams.central.config import CentralConfig
from mothracams.central.context import SiteContext
from mothracams.central.policy import ALL_PHASES
from mothracams.central.settings import ManualSettings, PhaseOverride, SettingsStore
from mothracams.central.store import FrameStore
from mothracams.central.sun import sun_altitude
from mothracams.central.worker import CameraWorker
from mothracams.shared.fleet import all_cameras
from mothracams.shared.models import Ellipse

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
log = logging.getLogger("mothracams.central")
# httpx logs every request at INFO (dozens of polls a minute); keep only problems.
logging.getLogger("httpx").setLevel(logging.WARNING)

STATIC_DIR = Path(__file__).parent / "static"

cfg = CentralConfig()
cfg.data_dir.mkdir(parents=True, exist_ok=True)
store = FrameStore(cfg.frames_dir, cfg.db_path)
settings = SettingsStore(cfg.cameras_file)
auth = UIAuth(cfg.ui_password, cfg.ui_secret)

cameras = [
    c for c in all_cameras() if not cfg.only_cameras or c.name in cfg.only_cameras
]
ctx = SiteContext(cfg, cameras)
workers: dict[str, CameraWorker] = {}
STARTED = time.time()


async def _retention_loop() -> None:
    while True:
        try:
            n = await asyncio.to_thread(store.prune, cfg.retention_days)
            if n:
                log.info(
                    "Retention: pruned %d frames older than %.1f d",
                    n,
                    cfg.retention_days,
                )
        except Exception as e:  # noqa: BLE001
            log.error("Retention error: %s", e)
        await asyncio.sleep(3600)


@asynccontextmanager
async def lifespan(app: FastAPI):
    client = httpx.AsyncClient(limits=httpx.Limits(max_connections=100))
    for spec in cameras:
        workers[spec.name] = CameraWorker(spec, cfg, settings, store, ctx, client)
    tasks = [asyncio.create_task(ctx.run(), name="context")]
    tasks.append(asyncio.create_task(_retention_loop(), name="retention"))
    tasks += [asyncio.create_task(w.run(), name=n) for n, w in workers.items()]
    log.info("Started %d camera workers; data in %s", len(workers), cfg.data_dir)
    yield
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await client.aclose()


app = FastAPI(title="mothra-cams central", version=__version__, lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1024)


def W(name: str) -> CameraWorker:
    w = workers.get(name)
    if w is None:
        raise HTTPException(status_code=404, detail=f"Unknown camera {name!r}")
    return w


# ===========================================================================
# Request models
# ===========================================================================


class ModeRequest(BaseModel):
    mode: Literal["auto", "manual"]
    exposure_s: float | None = Field(None, gt=0, le=600)
    gain: int | None = Field(None, ge=0, le=1000)


class LiveRequest(BaseModel):
    exposure_s: float | None = Field(None, gt=0, le=60)
    gain: int | None = Field(None, ge=0, le=1000)


class TuningRequest(BaseModel):
    sky_band_frac: float | None = Field(None, gt=0.05, le=1)
    change_threshold: float | None = Field(None, gt=0)
    change_frac: float | None = Field(None, gt=0, le=1)


class FleetRequest(BaseModel):
    cameras: list[str] | None = None
    building: int | None = None


class LoginRequest(BaseModel):
    password: str


class KeepRequest(BaseModel):
    keep: bool = True


class KeepNightRequest(BaseModel):
    night: str
    camera: str | None = None
    keep: bool = True


# ===========================================================================
# Open endpoints (LAN): health, status, control
# ===========================================================================


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": __version__,
        "uptime_s": time.time() - STARTED,
        "cameras": len(workers),
        "sun_alt": round(sun_altitude(), 2),
    }


@app.get("/api/cameras")
def list_cameras():
    return {
        "time": time.time(),
        "sun_alt": round(sun_altitude(), 2),
        "roofs": {b: ctx.roof(b) for b in sorted({c.building for c in cameras})},
        "cameras": [w.status() for w in workers.values()],
    }


@app.get("/api/cameras/{name}")
def camera_status(name: str):
    w = W(name)
    return {
        **w.status(),
        "health": w.health,
        "settings": settings.get(name).model_dump(),
    }


@app.post("/api/cameras/{name}/mode")
def set_mode(name: str, req: ModeRequest):
    w = W(name)
    changes: dict = {"mode": req.mode}
    if req.mode == "manual":
        cur = settings.get(name)
        if req.exposure_s is None and req.gain is None and cur.mode == "auto":
            # Switching to manual with no values: freeze the current auto settings.
            exp, gain = w.ae_exp or cur.manual.exposure_s, w.ae_gain or cur.manual.gain
        else:
            exp = (
                req.exposure_s if req.exposure_s is not None else cur.manual.exposure_s
            )
            gain = req.gain if req.gain is not None else cur.manual.gain
        changes["manual"] = ManualSettings(exposure_s=exp, gain=gain)
    s = settings.update(name, **changes)
    w._last_capture_start = 0.0  # apply on the next frame
    w.wake()
    return {"name": name, "mode": s.mode, "manual": s.manual.model_dump()}


@app.post("/api/cameras/{name}/save-defaults")
def save_defaults(name: str, phase: str | None = None):
    """Make the current manual look the auto default for a phase.

    Stores the manual exposure/gain as the phase's starting point and the sky
    brightness they produced (from the latest frame) as the phase's target, so
    auto-exposure reproduces the look you chose. Defaults to the current phase.
    """
    w = W(name)
    s = settings.get(name)
    if s.mode != "manual":
        raise HTTPException(
            400, "Camera is in auto mode; switch to manual and tune first"
        )
    ph = phase or (w.phase.name if w.phase else None)
    if ph not in ALL_PHASES:
        raise HTTPException(400, f"Unknown phase {ph!r}; one of {sorted(ALL_PHASES)}")
    lt = w.latest
    target = None
    if (
        lt
        and lt.mode == "manual"
        and lt.sky_frac
        and abs(lt.exposure_s - s.manual.exposure_s) < 1e-6
        and lt.gain == s.manual.gain
    ):
        target = round(min(max(lt.sky_frac, 0.005), 0.9), 4)
    ov = PhaseOverride(
        exposure_s=s.manual.exposure_s, gain=s.manual.gain, sky_target=target
    )
    overrides = {**s.phase_overrides, ph: ov}
    settings.update(name, phase_overrides=overrides)
    return {"name": name, "phase": ph, "override": ov.model_dump(), "note": None
            if target else "no matching manual frame yet: saved exposure/gain only"}  # fmt: skip


@app.delete("/api/cameras/{name}/defaults/{phase}")
def clear_defaults(name: str, phase: str):
    W(name)
    s = settings.get(name)
    overrides = {k: v for k, v in s.phase_overrides.items() if k != phase}
    settings.update(name, phase_overrides=overrides)
    return {"name": name, "phase_overrides": overrides}


@app.post("/api/cameras/{name}/pause")
def pause(name: str):
    W(name)
    settings.update(name, paused=True)
    W(name).wake()
    return {"name": name, "paused": True}


@app.post("/api/cameras/{name}/resume")
def resume(name: str):
    w = W(name)
    settings.update(name, paused=False)
    w._last_capture_start = 0.0
    w.wake()
    return {"name": name, "paused": False}


@app.post("/api/cameras/{name}/snap")
async def snap(name: str):
    w = W(name)
    if w.live is not None:
        raise HTTPException(409, "Camera is in live mode")
    try:
        frame_id = await w.snap()
    except TimeoutError as e:
        raise HTTPException(504, "Snap timed out") from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, str(e)) from e
    return {"name": name, "frame_id": frame_id}


@app.post("/api/cameras/{name}/live/start")
def live_start(name: str, req: LiveRequest | None = None):
    w = W(name)
    req = req or LiveRequest()
    live = w.start_live(req.exposure_s, req.gain)
    return {"name": name, "live": w.status()["live"], "exposure_s": live.exposure_s}


@app.post("/api/cameras/{name}/live/settings")
def live_settings(name: str, req: LiveRequest):
    w = W(name)
    if req.exposure_s is None or req.gain is None:
        raise HTTPException(422, "exposure_s and gain are both required")
    w.set_live(req.exposure_s, req.gain)
    return {"name": name, "live": w.status()["live"]}


@app.post("/api/cameras/{name}/live/stop")
def live_stop(name: str):
    W(name).stop_live()
    return {"name": name, "live": None}


@app.post("/api/cameras/{name}/circle/detect")
async def circle_detect(name: str, save: bool = True):
    try:
        e, note = await W(name).detect_circle_now(save=save)
    except Exception as ex:  # noqa: BLE001
        raise HTTPException(502, f"{type(ex).__name__}: {ex}") from ex
    return {
        "name": name,
        "circle": e.model_dump() if e else None,
        "note": note,
        "saved": bool(e and save),
    }


@app.put("/api/cameras/{name}/circle")
def circle_set(name: str, circle: Ellipse | None = None):
    W(name)
    s = settings.update(name, circle=circle)
    return {"name": name, "circle": s.circle.model_dump() if s.circle else None}


@app.put("/api/cameras/{name}/tuning")
def tuning(name: str, req: TuningRequest):
    W(name)
    s = settings.update(name, **req.model_dump(exclude_none=True))
    return {"name": name, "settings": s.model_dump()}


def _fleet_targets(req: FleetRequest) -> list[CameraWorker]:
    ws = list(workers.values())
    if req.cameras:
        missing = [c for c in req.cameras if c not in workers]
        if missing:
            raise HTTPException(404, f"Unknown cameras: {missing}")
        ws = [workers[c] for c in req.cameras]
    if req.building is not None:
        ws = [w for w in ws if w.spec.building == req.building]
    return ws


@app.post("/api/fleet/{action}")
def fleet(action: Literal["pause", "resume", "auto"], req: FleetRequest | None = None):
    ws = _fleet_targets(req or FleetRequest())
    for w in ws:
        if action == "pause":
            settings.update(w.spec.name, paused=True)
        elif action == "resume":
            settings.update(w.spec.name, paused=False)
            w._last_capture_start = 0.0
        elif action == "auto":
            settings.update(w.spec.name, mode="auto")
            if w.live:
                w.stop_live()
        w.wake()
    return {"action": action, "cameras": [w.spec.name for w in ws]}


# ===========================================================================
# UI (auth-protected data + login)
# ===========================================================================

ui = APIRouter(prefix="/api/ui", tags=["ui"])
protected = [Depends(auth.require)]


@ui.post("/login")
def login(req: LoginRequest):
    if not auth.enabled:
        return {"ok": True, "auth_enabled": False}
    if not auth.check_password(req.password):
        raise HTTPException(status_code=401, detail="Invalid password")
    resp = JSONResponse({"ok": True, "auth_enabled": True})
    resp.set_cookie(
        SESSION_COOKIE,
        auth.make_token(),
        httponly=True,
        samesite="strict",
        max_age=SESSION_TTL_S,
    )
    return resp


@ui.post("/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE)
    return resp


@ui.get("/check-auth")
def check_auth(request: Request):
    return {
        "auth_enabled": auth.enabled,
        "authenticated": (not auth.enabled)
        or auth.verify(request.cookies.get(SESSION_COOKIE)),
    }


NO_CACHE = {"Cache-Control": "no-store"}


@ui.get("/cameras/{name}/latest.webp", dependencies=protected)
def latest_webp(name: str, live: bool = True, size: Literal["full", "thumb"] = "full"):
    """Newest frame: the live frame while in live mode (and ``live`` is true),
    else the newest normal frame. Fetching a live frame keeps live mode alive;
    the home-page tiles pass ``live=0`` so they never do. ``size=thumb`` returns
    the small tile version of the normal frame."""
    w = W(name)
    use_live = live and w.live is not None and w.latest_live is not None
    lt = w.latest_live if use_live else w.latest
    if live and w.live:
        w.touch_live()
    if lt is None:
        raise HTTPException(404, "No frame yet")
    data = lt.thumb if (size == "thumb" and lt.thumb) else lt.webp
    # Normal frames are requested with ?t=<frame time>, so a URL maps to one
    # frame: let the browser cache those. Live frames must never be cached.
    cache = NO_CACHE if use_live else {"Cache-Control": "private, max-age=600"}
    return Response(
        data,
        media_type="image/webp",
        headers={**cache, "X-Frame-Time": str(lt.t), "X-Frame-Kind": lt.kind},
    )


@ui.post("/cameras/{name}/preview.webp", dependencies=protected)
async def preview_uncropped(name: str):
    """Take a full-frame, unmasked frame now (for the image-circle editor)."""
    try:
        webp = await W(name).take_uncropped()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(502, f"{type(e).__name__}: {e}") from e
    return Response(webp, media_type="image/webp", headers=NO_CACHE)


@ui.get("/cameras/{name}/frames", dependencies=protected)
def frames(
    name: str, start: float | None = None, end: float | None = None, limit: int = 5000
):
    W(name)
    return {"name": name, "frames": store.list(name, start, end, min(limit, 20000))}


@ui.get("/cameras/{name}/nearest", dependencies=protected)
def nearest(name: str, t: float):
    W(name)
    r = store.nearest(name, t)
    if r is None:
        raise HTTPException(404, "No frames")
    return r


@ui.get("/frames/{frame_id}.webp", dependencies=protected)
def frame_webp(frame_id: int):
    r = store.get(frame_id)
    if r is None:
        raise HTTPException(404, "No such frame")
    p = store.path_for(r)
    if not p.exists():
        raise HTTPException(410, "Frame file missing")
    # Archived frames never change: let the browser cache them hard.
    return FileResponse(
        p, media_type="image/webp", headers={"Cache-Control": "max-age=604800"}
    )


@ui.post("/frames/{frame_id}/keep", dependencies=protected)
def frame_keep(frame_id: int, req: KeepRequest):
    if not store.set_keep(frame_id, req.keep):
        raise HTTPException(404, "No such frame")
    return {"id": frame_id, "keep": req.keep}


@ui.post("/nights/keep", dependencies=protected)
def night_keep(req: KeepNightRequest):
    n = store.set_keep_night(req.camera, req.night, req.keep)
    return {"night": req.night, "camera": req.camera, "keep": req.keep, "frames": n}


@ui.get("/nights", dependencies=protected)
def nights(camera: str | None = None):
    return store.nights(camera)


@ui.get("/summary", dependencies=protected)
def summary():
    return {**store.summary(), "retention_days": cfg.retention_days}


app.include_router(ui)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui")


@app.get("/ui", include_in_schema=False)
def ui_page():
    index = STATIC_DIR / "index.html"
    if not index.exists():
        return JSONResponse(
            {"detail": "UI not built yet; API is at /docs"}, status_code=503
        )
    return FileResponse(index, headers=NO_CACHE)


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
