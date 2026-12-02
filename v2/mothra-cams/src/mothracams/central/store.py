"""Frame archive: webp files on disk + an SQLite index.

Layout::

    <data>/frames/<camera>/<YYYY-MM-DD>/<camera>-<YYYYmmddTHHMMSS.fff>Z.webp

The date folder is the *observing night* in America/Santiago (noon-to-noon),
so one night's frames sit together for timelapses. File names are UTC.

Thread-safety: one connection per call (SQLite handles the locking); callers
run these from worker threads, never on the event loop.
"""

from __future__ import annotations

import os
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

SANTIAGO = ZoneInfo("America/Santiago")

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    camera        TEXT    NOT NULL,
    t_capture     REAL    NOT NULL,   -- Pi clock, UTC epoch (exposure start)
    t_received    REAL    NOT NULL,   -- central clock, UTC epoch
    night         TEXT    NOT NULL,   -- observing night, YYYY-MM-DD (Santiago)
    path          TEXT    NOT NULL,   -- relative to frames dir
    bytes         INTEGER NOT NULL,
    width         INTEGER NOT NULL,
    height        INTEGER NOT NULL,
    exposure_s    REAL    NOT NULL,
    gain          INTEGER NOT NULL,
    mode          TEXT    NOT NULL,   -- auto | manual | snap
    phase         TEXT    NOT NULL,
    reason        TEXT    NOT NULL,   -- interval | mount_moved | phase | changed | heartbeat | first | snap
    sky_frac      REAL,
    change_frac   REAL,
    sensor_temp_c REAL,
    clock_skew_s  REAL,               -- t_received - t_end(Pi): large = Pi clock off
    keep          INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS frames_cam_t ON frames (camera, t_capture);
CREATE INDEX IF NOT EXISTS frames_t ON frames (t_capture);
"""


def observing_night(t: float) -> str:
    local = datetime.fromtimestamp(t, SANTIAGO)
    if local.hour < 12:
        local -= timedelta(days=1)
    return local.strftime("%Y-%m-%d")


@dataclass
class FrameRecord:
    camera: str
    t_capture: float
    t_received: float
    exposure_s: float
    gain: int
    mode: str
    phase: str
    reason: str
    width: int
    height: int
    sky_frac: float | None = None
    change_frac: float | None = None
    sensor_temp_c: float | None = None
    clock_skew_s: float | None = None
    keep: bool = False


class FrameStore:
    def __init__(self, frames_dir: Path, db_path: Path):
        self.frames_dir = frames_dir
        self.db_path = db_path
        frames_dir.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=30)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        return c

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def save(self, rec: FrameRecord, webp: bytes) -> int:
        night = observing_night(rec.t_capture)
        stamp = datetime.fromtimestamp(rec.t_capture, UTC).strftime("%Y%m%dT%H%M%S.%f")[
            :-3
        ]
        rel = Path(rec.camera) / night / f"{rec.camera}-{stamp}Z.webp"
        path = self.frames_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(webp)
        os.replace(tmp, path)
        with closing(self._conn()) as c, c:
            cur = c.execute(
                """INSERT INTO frames (camera, t_capture, t_received, night, path, bytes,
                   width, height, exposure_s, gain, mode, phase, reason, sky_frac,
                   change_frac, sensor_temp_c, clock_skew_s, keep)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    rec.camera, rec.t_capture, rec.t_received, night, str(rel),
                    len(webp), rec.width, rec.height, rec.exposure_s, rec.gain,
                    rec.mode, rec.phase, rec.reason, rec.sky_frac, rec.change_frac,
                    rec.sensor_temp_c, rec.clock_skew_s, int(rec.keep),
                ),
            )  # fmt: skip
            return int(cur.lastrowid)

    def set_keep(self, frame_id: int, keep: bool) -> bool:
        with closing(self._conn()) as c, c:
            return (
                c.execute(
                    "UPDATE frames SET keep=? WHERE id=?", (int(keep), frame_id)
                ).rowcount
                > 0
            )

    def set_keep_night(self, camera: str | None, night: str, keep: bool) -> int:
        q, args = "UPDATE frames SET keep=? WHERE night=?", [int(keep), night]
        if camera:
            q += " AND camera=?"
            args.append(camera)
        with closing(self._conn()) as c, c:
            return c.execute(q, args).rowcount

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get(self, frame_id: int) -> dict | None:
        with closing(self._conn()) as c:
            r = c.execute("SELECT * FROM frames WHERE id=?", (frame_id,)).fetchone()
            return dict(r) if r else None

    def path_for(self, row: dict) -> Path:
        return self.frames_dir / row["path"]

    def list(
        self,
        camera: str,
        start: float | None = None,
        end: float | None = None,
        limit: int = 5000,
        newest_first: bool = False,
    ) -> list[dict]:
        q = (
            "SELECT id, t_capture, exposure_s, gain, mode, phase, reason, sky_frac, "
            "change_frac, keep, width, height, bytes FROM frames WHERE camera=?"
        )
        args: list = [camera]
        if start is not None:
            q += " AND t_capture >= ?"
            args.append(start)
        if end is not None:
            q += " AND t_capture <= ?"
            args.append(end)
        q += f" ORDER BY t_capture {'DESC' if newest_first else 'ASC'} LIMIT ?"
        args.append(int(limit))
        with closing(self._conn()) as c:
            return [dict(r) for r in c.execute(q, args)]

    def nearest(self, camera: str, t: float) -> dict | None:
        with closing(self._conn()) as c:
            r = c.execute(
                "SELECT * FROM frames WHERE camera=? ORDER BY ABS(t_capture - ?) LIMIT 1",
                (camera, t),
            ).fetchone()
            return dict(r) if r else None

    def nights(self, camera: str | None = None) -> list[dict]:
        q = "SELECT night, camera, COUNT(*) n, MIN(t_capture) t0, MAX(t_capture) t1, SUM(keep) kept FROM frames"
        args: list = []
        if camera:
            q += " WHERE camera=?"
            args.append(camera)
        q += " GROUP BY night, camera ORDER BY night DESC, camera"
        with closing(self._conn()) as c:
            return [dict(r) for r in c.execute(q, args)]

    def summary(self) -> dict:
        with closing(self._conn()) as c:
            r = c.execute(
                "SELECT COUNT(*) n, COALESCE(SUM(bytes),0) b, SUM(keep) k FROM frames"
            ).fetchone()
            return {"frames": r["n"], "bytes": r["b"], "kept": r["k"] or 0}

    # ------------------------------------------------------------------
    # Retention
    # ------------------------------------------------------------------

    def prune(self, retention_days: float) -> int:
        cutoff = time.time() - retention_days * 86400
        with closing(self._conn()) as c:
            rows = c.execute(
                "SELECT id, path FROM frames WHERE t_capture < ? AND keep = 0",
                (cutoff,),
            ).fetchall()
        dirs = set()
        for r in rows:
            p = self.frames_dir / r["path"]
            try:
                p.unlink()
            except FileNotFoundError:
                pass
            dirs.add(p.parent)
        if rows:
            with closing(self._conn()) as c, c:
                c.executemany(
                    "DELETE FROM frames WHERE id=?", [(r["id"],) for r in rows]
                )
        for d in dirs:
            try:
                d.rmdir()  # only succeeds if empty
            except OSError:
                pass
        return len(rows)
