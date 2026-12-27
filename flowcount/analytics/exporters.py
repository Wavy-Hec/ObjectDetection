"""Saves every vehicle and every event, as CSV files or in a SQLite database.

Times are in seconds: from the start of the video for files, since 1970 for
cameras. The speeds of the vehicles in every frame are in pixels per frame. A zone with a
known length adds the real one in km/h to its zone_exit events.
"""

from __future__ import annotations

import csv
import json
import logging
import sqlite3
import time
from pathlib import Path

from ..files import check_writable
from .base import Event, FrameContext

logger = logging.getLogger(__name__)

TRACK_COLUMNS = {
    "frame_index": "INTEGER",
    "timestamp": "REAL",
    "track_id": "INTEGER",
    "class_label": "TEXT",
    "x1": "REAL",
    "y1": "REAL",
    "x2": "REAL",
    "y2": "REAL",
    "speed_px_per_frame": "REAL",
    "confidence": "REAL",
    "predicted": "INTEGER",  # 1: not detected in this frame, the position is a guess
}


def _track_rows(ctx: FrameContext) -> list[tuple]:
    return [
        (
            ctx.frame_index,
            ctx.timestamp,
            t.id,
            t.class_label,
            *t.bbox,
            t.get_speed(),
            t.confidence,
            int(t.time_since_update > 0),
        )
        for t in ctx.tracks
    ]


class CSVExporter:
    """Two files: one row per vehicle per frame, and one row per event.

    ``runs/traffic.csv`` gets the vehicles, ``runs/traffic_events.csv`` the events.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.events_path = self.path.with_name(f"{self.path.name.removesuffix('.csv')}_events.csv")
        for file in self.files:  # check both, because opening one empties it
            check_writable(file)
        self._tracks_file = open(self.path, "w", newline="", encoding="utf-8")  # noqa: SIM115
        self._events_file = open(self.events_path, "w", newline="", encoding="utf-8")  # noqa: SIM115
        self._tracks = csv.writer(self._tracks_file)
        self._events = csv.writer(self._events_file)
        self._tracks.writerow(TRACK_COLUMNS)
        self._events.writerow(
            ["timestamp", "frame_index", "kind", "track_id", "class_label"]
            + ["where", "direction", "dwell_s", "speed_kmh"]
        )

    @property
    def files(self) -> list[Path]:
        return [self.path, self.events_path]

    def write_tracks(self, ctx: FrameContext) -> None:
        for frame, seconds, track_id, label, *box, speed, confidence, predicted in _track_rows(ctx):
            self._tracks.writerow(
                [frame, f"{seconds:.3f}", track_id, label, *(f"{v:.1f}" for v in box)]
                + [f"{speed:.2f}", f"{confidence:.2f}", predicted]
            )

    def write_events(self, events: list[Event]) -> None:
        for e in events:
            where = e.data.get("line") or e.data.get("zone")
            self._events.writerow(
                [f"{e.timestamp:.3f}", e.frame_index, e.kind, e.track_id, e.class_label]
                + [where, e.data.get("direction"), e.data.get("dwell_s"), e.data.get("speed_kmh")]
            )
        self._events_file.flush()  # write to disk now, in case the program crashes

    def close(self) -> None:
        self._tracks_file.close()
        self._events_file.close()

    discard = close  # the next run with this name replaces the files


class SQLiteExporter:
    """One database that can hold many runs: tables ``runs``, ``tracks`` and ``events``.

    Every row carries the ``run_id`` of the run it came from, so counting the
    same video twice doesn't double its totals. Several runs can write to it at
    the same time.

    A fourth table, ``watched``, says from when to when there was a picture. Without it, a
    camera that was lost for an hour would look like an hour without traffic.
    """

    # Frames between two writes to the database. Events are written at once, in case the
    # program crashes.
    SAVE_EVERY = 50

    # Seconds to wait while another program is writing to the database. After that the rows
    # are kept, and written the next time.
    PATIENCE_S = 5.0

    # After this many seconds without a picture, a new row starts in ``watched``.
    GAP_S = 5.0

    EVENT_COLUMNS = {
        "frame_index": "INTEGER",
        "timestamp": "REAL",
        "kind": "TEXT",
        "track_id": "INTEGER",
        "class_label": "TEXT",
        "data": "TEXT",  # JSON: line, direction, zone, dwell_s, speed_kmh, vehicles, box
    }

    def __init__(self, path: str | Path, source: str = ""):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # The dashboard opens this on one thread and writes from another.
        self.conn = sqlite3.connect(self.path, timeout=self.PATIENCE_S, check_same_thread=False)
        try:
            self.run_id = self._start_run(source)
        except sqlite3.Error:  # not a database, for example
            self.conn.close()
            raise
        self._waiting: list[tuple[str, list[tuple]]] = []  # (table, rows), not yet written
        self._watched: list[list[float]] = []  # [since, until]. Only the last one still grows
        self._frames = 0

    def _start_run(self, source: str) -> int | None:
        """Create what is missing in the database, and add this run. Returns its id."""
        with self.conn:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS runs "
                "(run_id INTEGER PRIMARY KEY, source TEXT, started REAL)"
            )
            self._prepare("tracks", TRACK_COLUMNS)
            self._prepare("events", self.EVENT_COLUMNS)
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS watched "
                "(run_id INTEGER, since REAL, until REAL, PRIMARY KEY (run_id, since))"
            )
            run = self.conn.execute(
                "INSERT INTO runs (source, started) VALUES (?, ?)", (source, time.time())
            )
        return run.lastrowid

    def _prepare(self, table: str, columns: dict[str, str]) -> None:
        """Create a table, or add the columns that a database from an older version lacks."""
        wanted = {"run_id": "INTEGER", **columns}
        declared = ", ".join(f"{name} {kind}" for name, kind in wanted.items())
        self.conn.execute(f"CREATE TABLE IF NOT EXISTS {table} ({declared})")
        present = {row[1] for row in self.conn.execute(f"PRAGMA table_info({table})")}
        for name in wanted.keys() - present:
            self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {wanted[name]}")

    @property
    def files(self) -> list[Path]:
        return [self.path]

    def write_tracks(self, ctx: FrameContext) -> None:
        # A new row starts after a gap, and also if the computer's clock was set back.
        if not self._watched or not 0 <= ctx.timestamp - self._watched[-1][1] <= self.GAP_S:
            self._watched.append([ctx.timestamp, ctx.timestamp])
        self._watched[-1][1] = ctx.timestamp
        self._waiting.append(("tracks", _track_rows(ctx)))
        self._frames += 1
        if self._frames % self.SAVE_EVERY == 0:
            self._save_or_wait()

    def write_events(self, events: list[Event]) -> None:
        rows = [
            (e.frame_index, e.timestamp, e.kind, e.track_id, e.class_label, json.dumps(e.data))
            for e in events
        ]
        self._waiting.append(("events", rows))
        self._save_or_wait()

    def _save_or_wait(self) -> None:
        try:
            self._save()
            self._set_patience(self.PATIENCE_S)
        except sqlite3.OperationalError as problem:
            if "locked" not in str(problem):  # a full disk, for example
                raise
            logger.warning("Another program is writing to %s. Trying again later", self.path)
            self._set_patience(0)  # waiting holds up the counting, so do that only once

    def _set_patience(self, seconds: float) -> None:
        """How long SQLite waits when another program is writing."""
        self.conn.execute(f"PRAGMA busy_timeout = {seconds * 1000:.0f}")

    def _save(self) -> None:
        """Write all waiting rows in one transaction, so others are locked out only briefly."""
        columns = {"tracks": TRACK_COLUMNS, "events": self.EVENT_COLUMNS}
        with self.conn:
            for table, rows in self._waiting:
                names = ", ".join(columns[table])
                marks = ", ".join(["?"] * len(columns[table]))
                self.conn.executemany(
                    f"INSERT INTO {table} (run_id, {names}) VALUES ({self.run_id}, {marks})", rows
                )
            self.conn.executemany(
                f"INSERT OR REPLACE INTO watched VALUES ({self.run_id}, ?, ?)", self._watched
            )
        self._waiting.clear()
        del self._watched[:-1]

    def close(self) -> None:
        self._set_patience(self.PATIENCE_S)
        self._save()
        self.conn.close()

    def discard(self) -> None:
        """Close, and delete this run from the database."""
        with self.conn:
            for table in ("tracks", "events", "watched", "runs"):
                self.conn.execute(f"DELETE FROM {table} WHERE run_id = ?", (self.run_id,))
        self.conn.close()
