"""Solar altitude for El Sauce, no ephemeris library needed.

NOAA's simplified solar position algorithm: good to ~0.1 deg, which is plenty
for choosing camera phases. Refraction ignored (it only matters right at the
horizon and the phase thresholds aren't that sharp).
"""

from __future__ import annotations

import math
import time

SITE_LAT = -30.471153
SITE_LON = -70.765382


def sun_altitude(
    t: float | None = None, lat: float = SITE_LAT, lon: float = SITE_LON
) -> float:
    """Sun altitude in degrees at unix time ``t`` (default now)."""
    if t is None:
        t = time.time()
    jd = t / 86400.0 + 2440587.5
    n = jd - 2451545.0  # days since J2000.0

    L = math.radians((280.460 + 0.9856474 * n) % 360)  # mean longitude
    g = math.radians((357.528 + 0.9856003 * n) % 360)  # mean anomaly
    lam = L + math.radians(1.915) * math.sin(g) + math.radians(0.020) * math.sin(2 * g)
    eps = math.radians(23.439 - 0.0000004 * n)

    ra = math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))
    dec = math.asin(math.sin(eps) * math.sin(lam))

    gmst_h = (18.697374558 + 24.06570982441908 * n) % 24
    lst = math.radians(gmst_h * 15 + lon)
    ha = lst - ra

    phi = math.radians(lat)
    alt = math.asin(
        math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * math.cos(ha)
    )
    return math.degrees(alt)
