"""Pi image server: a thin HTTP wrapper around one ZWO camera.

Runs no schedule of its own. The central server on elytron asks for every
frame via ``POST /expose`` and gets the finished webp plus metering stats in
the reply.

Env vars
--------
CAMERA_INDEX     ZWO camera index (default 0; always one camera per Pi)
SIMULATE_CAMERA  "1" to use synthetic frames instead of hardware
PI_API_PORT      listen port (default 5010)
LOG_LEVEL        default INFO
"""

from __future__ import annotations

import logging
import os
import socket
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException

from mothracams import __version__
from mothracams.pi import imaging
from mothracams.pi.camera import Camera, CameraBusy, CameraUnavailable
from mothracams.shared.fleet import PI_API_PORT
from mothracams.shared.models import (
    CameraHealth,
    ExposeRequest,
    ExposeResponse,
    PiHealth,
)

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("mothracams.pi")

STARTED = time.time()
camera = Camera(
    index=int(os.environ.get("CAMERA_INDEX", "0")),
    simulate=os.environ.get("SIMULATE_CAMERA", "0") == "1",
)


def ensure_usbfs_memory(mb: int) -> None:
    """Raise the kernel's USB buffer limit (default 16 MB), as ZWO's asi.rules does.

    udev rules don't run inside the container, but a privileged container can
    write the sysfs knob directly. Harmless if it fails (non-privileged/dev box).
    """
    path = "/sys/module/usbcore/parameters/usbfs_memory_mb"
    try:
        with open(path) as f:
            current = int(f.read().strip())
        if current == 0 or current >= mb:  # 0 = unlimited
            return
        with open(path, "w") as f:
            f.write(str(mb))
        log.info("usbfs_memory_mb %d -> %d", current, mb)
    except OSError as e:
        log.warning("Could not set usbfs_memory_mb: %s", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_usbfs_memory(int(os.environ.get("USBFS_MEMORY_MB", "200")))
    try:
        camera.open()
    except Exception as e:  # noqa: BLE001 - server must come up regardless
        log.error("Camera not available at startup: %s", e)
        camera._mark_error(e)
    yield
    camera.close()


app = FastAPI(
    title="mothra-cams Pi image server", version=__version__, lifespan=lifespan
)


@app.get("/health", response_model=PiHealth)
def health() -> PiHealth:
    return PiHealth(
        hostname=socket.gethostname(),
        version=__version__,
        uptime_s=time.time() - STARTED,
        time_utc=time.time(),
        camera=camera.health(),
    )


@app.post("/expose", response_model=ExposeResponse)
def expose(req: ExposeRequest) -> ExposeResponse:
    # Sync endpoint: FastAPI runs it in a worker thread, so a 10 s exposure
    # doesn't block /health.
    try:
        frame = camera.expose(req.exposure_s, req.gain, bins=req.bin, wait_s=req.wait_s)
    except CameraBusy as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except CameraUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}") from e

    timings = {"capture": (frame.t_end - frame.t_start) * 1000}

    t = time.perf_counter()
    mono = imaging.to_mono(frame.data, frame.is_color, frame.bayer)
    timings["mono"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    stats = imaging.frame_stats(mono, grid=req.grid)
    timings["stats"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    img = imaging.render_image(mono, req)
    timings["render"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    webp = imaging.encode_webp(img, req.webp_quality, req.webp_method)
    timings["encode"] = (time.perf_counter() - t) * 1000
    out_shape = (int(img.shape[0]), int(img.shape[1]))

    return ExposeResponse(
        camera_model=frame.model,
        is_color=frame.is_color,
        exposure_s=frame.exposure_s,
        gain=frame.gain,
        bin=frame.bins,
        t_start=frame.t_start,
        t_end=frame.t_end,
        sensor_temp_c=frame.sensor_temp_c,
        raw_shape=(int(mono.shape[0]), int(mono.shape[1])),
        out_shape=out_shape,
        stats=stats,
        webp_b64=imaging.b64(webp),
        timings_ms={k: round(v, 1) for k, v in timings.items()},
    )


@app.post("/camera/reopen", response_model=CameraHealth)
def reopen() -> CameraHealth:
    """Close and reopen the camera (USB hiccup recovery without a restart)."""
    return camera.reopen()


def main() -> None:
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PI_API_PORT", PI_API_PORT)),
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
    )


if __name__ == "__main__":
    main()
