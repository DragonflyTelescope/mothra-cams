"""ZWO ASI camera wrapper for the Pi image server.

Owns exactly one camera. Thread-safe: every hardware call happens under
``self._lock``. Captures RAW16 at full resolution, bin 1; colour handling
(debayering) happens in ``imaging.py``.

Failure handling: any capture failure closes the camera and marks it
``error``; the next ``expose()`` transparently tries to reopen it. A
``reopen()`` is also exposed over HTTP for manual recovery.

Set ``SIMULATE_CAMERA=1`` to run without hardware (synthetic fisheye frames),
for developing the server and central side off the mountain.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

from mothracams.shared.models import CameraHealth, ControlRange

log = logging.getLogger(__name__)

SDK_PATHS = [
    os.environ.get("ZWO_SDK_PATH", ""),
    "/usr/local/lib/libASICamera2.so",
    "/usr/lib/libASICamera2.so",
    "libASICamera2.so",
]

BAYER_NAMES = {0: "RG", 1: "BG", 2: "GR", 3: "GB"}

# Extra time allowed beyond the exposure before declaring the frame lost.
READOUT_MARGIN_S = 15.0


class CameraBusy(Exception):
    pass


class CameraUnavailable(Exception):
    pass


@dataclass
class RawFrame:
    data: np.ndarray  # uint16, (h, w); Bayer mosaic if colour
    is_color: bool
    bayer: str | None
    model: str
    exposure_s: float
    gain: int
    bins: int
    t_start: float
    t_end: float
    sensor_temp_c: float | None


class Camera:
    def __init__(self, index: int = 0, simulate: bool = False):
        self.index = index
        self.simulate = simulate
        self._lock = threading.Lock()
        self._asi = None  # zwoasi module, once initialised
        self._cam = None  # zwoasi.Camera
        self._props: dict = {}
        self._controls: dict = {}
        self._state = "absent"
        self._error: str | None = None
        self._busy = False
        self._bins = 1
        self.frames_captured = 0
        self.consecutive_failures = 0
        self.last_frame_t: float | None = None

    # ------------------------------------------------------------------
    # Open / close
    # ------------------------------------------------------------------

    def _init_sdk(self):
        if self._asi is not None:
            return self._asi
        import zwoasi as asi

        last_err = None
        for path in SDK_PATHS:
            if not path:
                continue
            try:
                asi.init(path)
                log.info("ZWO SDK initialised from %s", path)
                self._asi = asi
                return asi
            except Exception as e:  # noqa: BLE001 - try the next path
                # zwoasi raises if init() is called twice; treat as success
                if "already" in str(e).lower():
                    self._asi = asi
                    return asi
                last_err = e
        raise CameraUnavailable(f"Could not load ZWO SDK: {last_err}")

    def open(self) -> None:
        """Open the camera (caller should hold the lock, or call at startup)."""
        if self.simulate:
            self._props = {
                "Name": "SIMULATED ASI",
                "IsColorCam": False,
                "BayerPattern": 0,
                "MaxWidth": 1936,
                "MaxHeight": 1096,
                "BitDepth": 12,
                "PixelSize": 5.86,
            }
            self._state, self._error = "ok", None
            return

        self.close()
        asi = self._init_sdk()
        n = asi.get_num_cameras()
        if n == 0:
            self._state, self._error = "absent", "No ZWO camera detected on USB"
            raise CameraUnavailable(self._error)
        if self.index >= n:
            self._state = "absent"
            self._error = f"Camera index {self.index} requested but only {n} found"
            raise CameraUnavailable(self._error)

        cam = asi.Camera(self.index)
        props = cam.get_camera_property()
        controls = cam.get_controls()

        # Full frame, bin 1, RAW16.
        cam.set_roi(bins=1, image_type=asi.ASI_IMG_RAW16)
        self._bins = 1
        # Pi USB is happiest with modest bandwidth.
        if "BandWidth" in controls:
            bw = controls["BandWidth"]
            cam.set_control_value(asi.ASI_BANDWIDTHOVERLOAD, bw["MinValue"])
        if "HighSpeedMode" in controls:
            cam.set_control_value(asi.ASI_HIGH_SPEED_MODE, 0)
        try:
            cam.disable_dark_subtract()
        except Exception:  # noqa: BLE001 - not supported on all models
            pass
        # Make sure no stale exposure is in flight.
        try:
            cam.stop_exposure()
        except Exception:  # noqa: BLE001
            pass

        self._cam, self._props, self._controls = cam, props, controls
        self._state, self._error = "ok", None
        self.consecutive_failures = 0
        log.info(
            "Opened %s (%sx%s, colour=%s)",
            props["Name"],
            props["MaxWidth"],
            props["MaxHeight"],
            props["IsColorCam"],
        )

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            except Exception:  # noqa: BLE001
                pass
        self._cam = None

    def reopen(self) -> CameraHealth:
        with self._lock:
            try:
                self.open()
            except Exception as e:  # noqa: BLE001
                self._mark_error(e)
        return self.health()

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    def expose(
        self, exposure_s: float, gain: int, bins: int = 1, wait_s: float = 30.0
    ) -> RawFrame:
        if not self._lock.acquire(timeout=wait_s):
            raise CameraBusy("Camera busy with another exposure")
        try:
            self._busy = True
            if self.simulate:
                return self._expose_simulated(exposure_s, gain, bins)
            try:
                if self._cam is None or self._state != "ok":
                    self.open()
                frame = self._expose_hw(exposure_s, gain, bins)
            except ValueError:
                raise  # bad request (e.g. unsupported bin), camera is fine
            except Exception as e:
                self._mark_error(e)
                self.close()
                raise
            self.frames_captured += 1
            self.consecutive_failures = 0
            self.last_frame_t = frame.t_end
            return frame
        finally:
            self._busy = False
            self._lock.release()

    def _set_bins(self, bins: int) -> None:
        if bins == self._bins:
            return
        supported = self._props.get("SupportedBins") or [1]
        if bins not in supported:
            raise ValueError(f"bin {bins} not supported (camera supports {supported})")
        # Full sensor at the new binning.
        self._cam.set_roi(bins=bins, image_type=self._asi.ASI_IMG_RAW16)
        self._bins = bins

    def _expose_hw(self, exposure_s: float, gain: int, bins: int) -> RawFrame:
        asi, cam = self._asi, self._cam
        self._set_bins(bins)
        gain = int(np.clip(gain, *self._gain_limits()))
        exposure_us = int(round(exposure_s * 1e6))
        cam.set_control_value(asi.ASI_GAIN, gain)
        cam.set_control_value(asi.ASI_EXPOSURE, exposure_us)

        t_start = time.time()
        cam.start_exposure()
        # Sleep most of the exposure, then poll.
        if exposure_s > 0.2:
            time.sleep(exposure_s - 0.1)
        deadline = t_start + exposure_s + READOUT_MARGIN_S
        while True:
            status = cam.get_exposure_status()
            if status == asi.ASI_EXP_SUCCESS:
                break
            if status == asi.ASI_EXP_FAILED:
                raise RuntimeError("Camera reported exposure FAILED")
            if time.time() > deadline:
                try:
                    cam.stop_exposure()
                except Exception:  # noqa: BLE001
                    pass
                raise TimeoutError(
                    f"Exposure did not complete within {exposure_s + READOUT_MARGIN_S:.1f}s"
                )
            time.sleep(0.02)

        buf = cam.get_data_after_exposure()
        t_end = time.time()
        w, h, _bins, _itype = cam.get_roi_format()
        data = np.frombuffer(buf, dtype=np.uint16)
        if data.size != w * h:
            raise RuntimeError(f"Frame size mismatch: got {data.size} px, want {w}x{h}")
        data = data.reshape(h, w)

        is_color = bool(self._props.get("IsColorCam"))
        return RawFrame(
            data=data,
            is_color=is_color,
            bayer=BAYER_NAMES.get(self._props.get("BayerPattern"))
            if is_color
            else None,
            model=self._props.get("Name", "?"),
            exposure_s=exposure_us / 1e6,
            gain=gain,
            bins=self._bins,
            t_start=t_start,
            t_end=t_end,
            sensor_temp_c=self._read_temp(),
        )

    def _expose_simulated(self, exposure_s: float, gain: int, bins: int) -> RawFrame:
        """Synthetic fisheye: bright sky band on top, dark array blob, black vignette."""
        t_start = time.time()
        time.sleep(min(exposure_s, 2.0))
        h, w = self._props["MaxHeight"] // bins, self._props["MaxWidth"] // bins
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.hypot((xx - w / 2) / (0.55 * w), (yy - h / 2) / (0.55 * h))
        scene = np.where(yy < 0.45 * h, 1.0, 0.25)  # sky vs interior
        array = np.hypot((xx - w / 2) / (0.18 * w), (yy - 0.6 * h) / (0.25 * h)) < 1
        scene = np.where(array, 0.05, scene)
        scene = np.where(r < 1, scene, 0.0)
        flux = 2000.0 * exposure_s * (10 ** (gain / 200))  # ADU at scene=1
        rng = np.random.default_rng()
        img = scene * flux + rng.normal(800, 60, (h, w))
        data = np.clip(img, 0, 65535).astype(np.uint16)
        self.frames_captured += 1
        self.last_frame_t = time.time()
        return RawFrame(
            data=data,
            is_color=False,
            bayer=None,
            model=self._props["Name"],
            exposure_s=exposure_s,
            gain=gain,
            bins=bins,
            t_start=t_start,
            t_end=self.last_frame_t,
            sensor_temp_c=25.0,
        )

    # ------------------------------------------------------------------
    # Helpers / health
    # ------------------------------------------------------------------

    def _gain_limits(self) -> tuple[int, int]:
        g = self._controls.get("Gain")
        if not g:
            return 0, 1000
        return g["MinValue"], g["MaxValue"]

    def _read_temp(self) -> float | None:
        if self.simulate:
            return 25.0
        try:
            return self._cam.get_control_value(self._asi.ASI_TEMPERATURE)[0] / 10.0
        except Exception:  # noqa: BLE001
            return None

    def _mark_error(self, e: Exception) -> None:
        self.consecutive_failures += 1
        if not isinstance(e, CameraUnavailable):
            self._state = "error"
        self._error = f"{type(e).__name__}: {e}"
        log.error(
            "Camera error (%d in a row): %s", self.consecutive_failures, self._error
        )

    def health(self) -> CameraHealth:
        p, c = self._props, self._controls

        def rng(name: str) -> ControlRange | None:
            if name not in c:
                return None
            return ControlRange(
                min=c[name]["MinValue"],
                max=c[name]["MaxValue"],
                default=c[name]["DefaultValue"],
            )

        temp = None
        if (
            self._state == "ok"
            and not self._busy
            and self._lock.acquire(blocking=False)
        ):
            try:
                temp = self._read_temp() if (self._cam or self.simulate) else None
            finally:
                self._lock.release()

        return CameraHealth(
            state="busy" if self._busy else self._state,
            error=self._error,
            model=p.get("Name"),
            is_color=bool(p["IsColorCam"]) if "IsColorCam" in p else None,
            bayer_pattern=BAYER_NAMES.get(p.get("BayerPattern"))
            if p.get("IsColorCam")
            else None,
            max_width=p.get("MaxWidth"),
            max_height=p.get("MaxHeight"),
            bit_depth=p.get("BitDepth"),
            pixel_size_um=p.get("PixelSize"),
            sensor_temp_c=temp,
            gain_range=rng("Gain"),
            exposure_range_us=rng("Exposure"),
            frames_captured=self.frames_captured,
            consecutive_failures=self.consecutive_failures,
            last_frame_t=self.last_frame_t,
            simulated=self.simulate,
        )
