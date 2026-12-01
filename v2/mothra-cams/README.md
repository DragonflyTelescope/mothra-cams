# mothra-cams

Mount and all-sky cameras for MOTHRA (El Sauce). Thin image servers on the camera Pis; a central
scheduler + web app on elytron drives them. See `CLAUDE.md` for the full design context.

```
src/mothracams/
  shared/   pydantic models (Pi <-> central contract), static fleet definition
  pi/       Pi image server: camera wrapper, imaging, FastAPI app      (built)
  central/  scheduler, auto-exposure, storage, web app                 (next)
docker/pi.Dockerfile          Pi image (arm64)
deploy/pi/docker-compose.yml  identical on every camera Pi
scripts/build_pi_image.sh     run on the build Pi: build + push to 10.14.11.220:5000
scripts/expose.py             hand-test a Pi (health, single frames, crude live loop)
vendor/zwo/armv8/             put libASICamera2.so* here (from ASI SDK lib/armv8/)
```

## Pi image server

One camera per Pi, no schedule, no state worth keeping. Port **5010**.

| Endpoint | |
|---|---|
| `GET /health` | camera model, colour/Bayer, sensor size, gain/exposure ranges, temp, frame/failure counters |
| `POST /expose` | `ExposeRequest` → `ExposeResponse`: webp (base64) + raw-ADU stats + 32×32 metering grid |
| `POST /camera/reopen` | close/reopen after a USB fault, without restarting the container |

Pipeline per frame: RAW16 full-res capture → (MC: OpenCV demosaic to luminance) → stats on the
raw mono frame → percentile stretch (computed inside the image circle, if given) → blank outside
circle → crop → optional downscale → webp. Colour vs mono comes from the SDK; nothing is configured
per camera on the Pi.

Failures: a failed exposure closes the camera and marks it `error`; the next `/expose` reopens it
automatically. `409` = busy (another exposure in flight past `wait_s`), `503` = no camera on USB,
`500` = capture failure.

### First test on one Pi

```bash
# on the build Pi (once the SDK libs are in vendor/zwo/armv8/)
scripts/build_pi_image.sh

# on the camera Pi (registry already trusted via the mcli daemon.json command)
mkdir -p ~/mothracams_yml && cp deploy/pi/docker-compose.yml ~/mothracams_yml/
cd ~/mothracams_yml && docker compose pull && docker compose up -d

# from elytron
python scripts/expose.py b14m11 --health
python scripts/expose.py b14m11 -e 0.01 -g 200 -o b14m11.webp
python scripts/expose.py b14m11 --loop 2 -e 0.5 -g 250 --max-dim 800 -o live.webp
```

Off-hardware: `SIMULATE_CAMERA=1 python -m mothracams.pi.server` serves synthetic fisheye frames.
