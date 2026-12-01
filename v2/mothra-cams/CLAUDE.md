# mothra-cams — project context

Living context file for Claude (and humans). Keep it current as decisions are made.

## The facility

- **MOTHRA**: autonomous telescope array, ~30 mounts, at **El Sauce Observatory (Obstech), Río Hurtado, Chile**.
  - Site: lat −30.471153, lon −70.765382, elevation 1540 m. Timezone `America/Santiago`.
  - `location="Obstech"` in mcli/mothraconf.
- **Naming**: `bXXmYY` = building XX, mount YY. Mounts in each building are laid out in a
  column/row grid: 11–15, 21–25, 31–35. Science units on a mount are `bXXmYYuNN`.
- The fleet has ~1,140 other Raspberry Pis (science/guider units running `dfserver`), managed by mcli
  through mothraconf. **The camera Pis are NOT in mothraconf, and won't be.** They are defined
  statically in mcli instead.

## Camera fleet

- One Raspberry Pi 4 (ARM64, **Bookworm**) + one ZWO ASI camera per mount, plus **2 all-skys** (ASI676MC).
- Mount cameras are a mix of ZWO **MM** (mono) and **MC** (colour). All output is mono.
- Mount cameras look **at the mount** (shows where the telescope points). About 40% of the frame is sky.
- **IP pattern**: mount `bXXmYY` → `10.1XX.YY.200` (b14m11 → 10.114.11.200).
  All-skys: `b14allsky` → 10.114.0.100, `b15allsky` → 10.115.0.100.
- Mounts with cameras today (from the legacy `mothracams_app.ALL_MOUNTS`):
  b14: m11 m14 m15 m23 m24 m25 m33 m34 m35 · b15: m11 m12 m21 m22 m23 m31 m32 m33
- ZWO ASI SDK v1.38 (`lib/armv8`), Python `zwoasi`.

## Network & central computer

- **elytron** = `10.14.11.220`, the central computer. All orchestration originates here.
  - Ubuntu, very beefy. Frames go under `/home` (10.3 TB); `/storage` is also available.
  - Hosts: building/enclosure API `:8010/building/{N}/status`; per-mount API on port
    `5` + building + mount (b14m11 → `:51411`), e.g. `/mount/cached-pointing`; mothraconf (:8001);
    **Docker registry** `registry:2` on `:5000` (shared with dfserver).
- Everything is on the local subnet or VPN: **the Pi API has no auth**.
- Passwordless SSH from elytron to every Pi (user `pi`); mcli drives fleets through Ansible.

## Standard tech conventions (match these)

- Python **3.12**, **ruff**. No test suite planned.
- **Servers**: FastAPI + pydantic.
- **Web apps**: FastAPI backend + **Alpine.js** frontend; password auth matching the other elytron apps (examples to come).
- **Central app runs in Docker with `network_mode: host`** (port TBD).
- **CLI**: `mcli`, cyclopts. One `App` per subsystem; `FilterSpec` / `FleetManager` / `DockerOps`
  patterns; commands shipped base64 through Ansible `raw`. The legacy `mothracams_app` (per-mount
  compose files, plain SSH, never used) gets replaced.
- **Images**: built on a build Pi → pushed to `10.14.11.220:5000` → `mcli … pull` on the Pis.
  **One image tag** for mothra-cams. One identical compose file on every camera Pi.
- **Config pattern**: as with the science Pis, a server asks elytron for its config when it starts.
  Auto defaults and per-camera config live **centrally**.

## Architecture (decided direction)

- **The Pi is a thin image server**: owns the camera, exposes it, debayers/bins, stretches, encodes
  webp and computes statistics. No scheduling, no knowledge of mount/enclosure/S3.
- **The central server (elytron) does everything else**: per-camera scheduling, auto-exposure, the
  auto/manual mode, live mode, polling mount and enclosure APIs directly, storage and the frame index
  (**SQLite**), the 7-day retention, and the web app.
- **Central-driven (confirmed)**: central requests each exposure (`POST /expose` on the Pi; the
  response carries webp + metering data). The Pi runs no loop and needs no camera name.
- **Ports**: central app **8087** (host network); Pi API **5010**.
- **Registry ref**: `10.14.11.220:5000/mothra-cams:<tag>` (dfserver uses a `dragonflytelescope/`
  name that falls back to Docker Hub; the explicit registry ref also works). Registry trust on the
  camera Pis is handled by an existing mcli daemon.json command.

## What the cameras see (drives metering)

- Fisheye lenses: a circular/elliptical image circle with **black vignette outside it**. The crop
  differs by sensor: roughly square, 3:2, or wide 16:9 with the circle cut off top and bottom.
- The telescope array sits in the centre/bottom. **The top of the image circle is always "sky"** —
  real sky when the roof is open, the inside of the roof when closed.
- Hard cases: sunlight through roof gaps or vents, twilight gradient on the sun side, bright lamps.
- So meter **inside the image-circle mask only**, on the upper "sky band" with percentiles (not the
  mean), and cap highlights so the array stays readable. Enclosure state (from the central server)
  says whether we're metering sky or roof.

## Capture behaviour (decided)

- **Modes**: `auto` and `manual`. Manual settings stick until manual is toggled off. Values found in
  manual can be saved as the new auto defaults.
- **Auto exposure**: image-based, with time-of-day / sun altitude as the prior. Meter the sky part of the frame.
- **Cadence**: night = back-to-back (~10 s exposures). Day = every ~10 min. Twilight as before.
- **Capture format**: RAW16 → bin/debayer → mono → display stretch → **smallest reasonable webp** at
  the current resolution. MC vs MM is detected from the SDK (`IsColorCam`), not configured.
- **Live mode**: per mount, from the web app. Pauses scheduled capture, fast stills, adjustable
  exp/gain. **Live frames are not saved** (only latest kept in memory/overwritten).
  **Auto-exits after 15 min idle.**
- **Timelapses**: on demand, later.
- **Time**: record the Pi capture time and the central receive time; flag large disagreement.

## Web app UI (decided)

- Home: the all-sky row at the top, then one section per building with mount tiles in the
  11–15 / 21–25 / 31–35 grid. Dead/down cameras highlighted. Green/grey dot = tracking / not.
- Mount page: latest image, coordinates and mount details, scrubber, live mode.
- Single user. Frames can be flagged to survive the 7-day delete.

## Known bugs in the legacy code (fix in rewrite)

- Crash for non-`b14`/`b15` names; port parsing assumes `bXXmYY`.
- `pytz` `.replace(tzinfo=…)` → LMT offset (−4:43); use `zoneinfo`.
- No HTTP timeouts → hung loop.
- MC cameras in mono mode capture RAW8 Bayer data (checkerboard).
- `b14enclosure.html` reads the wrong status / missing DOM ids.

## Camera models & crops

- **MC** (colour): full circle fisheye in a roughly square frame.
- **MM, standard** (all mounts except b14m11): wide/short crop, the circle cut off top and bottom.
- **MM, one-off on b14m11**: taller ~3:2 crop.

## Build status

- [x] Pi image server (`src/mothracams/pi`): camera wrapper + simulator, imaging, FastAPI, Dockerfile,
      compose, build script, `scripts/expose.py` test client. Verified on simulator; untested on hardware.
- [ ] Central scheduler / auto-exposure / storage
- [ ] Web app
- [ ] `mcli cams` (replaces legacy `mothracams_app`)
- Open: night + roof closed behaviour (keep 90 s interior frames, or sparse frames?). Default for now: sparse.

## Rollout

- Test on 1–2 Pis first.
