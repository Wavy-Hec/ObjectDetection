"""Saving to CSV and SQLite."""

import csv
import gc
import json
import sqlite3
import time
from contextlib import closing

import pytest
from helpers import track

from flowcount.analytics import CSVExporter, Event, FrameContext, SQLiteExporter

SEEN = track(7, [1, 2, 3, 4], velocity=(3.0, 4.0), confidence=0.8)
PREDICTED = track(8, [5, 6, 7, 8], "bus", time_since_update=1)
CONTEXT = FrameContext([SEEN, PREDICTED], 5, 0.2)
CROSSING = Event("line_cross", 7, "car", 5, 0.2, {"line": "north", "direction": "in"})
EXIT = Event(
    "zone_exit", 7, "car", 5, 0.2, {"zone": "bus stop", "dwell_s": 12.5, "speed_kmh": 48.2}
)


def rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def query(path, sql):
    with closing(sqlite3.connect(path)) as db:
        return db.execute(sql).fetchall()


@pytest.fixture
def database(tmp_path):
    return tmp_path / "traffic.db"


# CSV


def test_csv(tmp_path):
    exporter = CSVExporter(tmp_path / "run.csv")
    exporter.write_tracks(CONTEXT)
    exporter.write_events([CROSSING, EXIT])
    exporter.close()

    seen, predicted = rows(tmp_path / "run.csv")
    assert seen == {
        "frame_index": "5",
        "timestamp": "0.200",
        "track_id": "7",
        "class_label": "car",
        "x1": "1.0",
        "y1": "2.0",
        "x2": "3.0",
        "y2": "4.0",
        "speed_px_per_frame": "5.00",
        "confidence": "0.80",
        "predicted": "0",
    }
    assert predicted["predicted"] == "1"
    crossing, stay = rows(tmp_path / "run_events.csv")
    assert (crossing["kind"], crossing["where"], crossing["direction"]) == (
        "line_cross",
        "north",
        "in",
    )
    assert (stay["where"], stay["dwell_s"], stay["speed_kmh"]) == ("bus stop", "12.5", "48.2")


@pytest.mark.parametrize(
    ("name", "events_name"),
    [
        ("traffic", "traffic_events.csv"),
        ("traffic.csv", "traffic_events.csv"),
        ("v1.2/traffic", "v1.2/traffic_events.csv"),
        ("counts.monday", "counts.monday_events.csv"),
    ],
)
def test_name_of_the_events_file(tmp_path, name, events_name):
    exporter = CSVExporter(tmp_path / name)
    exporter.close()
    assert exporter.events_path == tmp_path / events_name
    assert exporter.events_path.exists()


def test_csv_events_are_written_at_once(tmp_path):
    exporter = CSVExporter(tmp_path / "run.csv")
    exporter.write_events([CROSSING])
    assert len(rows(tmp_path / "run_events.csv")) == 1  # before close()
    exporter.close()


def test_csv_files_are_checked_before_emptying_them(tmp_path):
    (tmp_path / "t.csv").write_text("yesterday's counts")
    (tmp_path / "t_events.csv").mkdir()  # can't be opened, like a file that Excel is showing
    with pytest.raises(OSError):
        CSVExporter(tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text() == "yesterday's counts"


# SQLite


def test_sqlite_keeps_runs_apart(database):
    for source in ("monday.mp4", "tuesday.mp4"):
        exporter = SQLiteExporter(database, source=source)
        exporter.write_tracks(CONTEXT)
        exporter.write_events([CROSSING])
        exporter.close()

    per_run = "SELECT source, count(*) FROM {} JOIN runs USING (run_id) GROUP BY run_id"
    assert query(database, per_run.format("tracks")) == [("monday.mp4", 2), ("tuesday.mp4", 2)]
    assert query(database, per_run.format("events")) == [("monday.mp4", 1), ("tuesday.mp4", 1)]
    kind, data = query(database, "SELECT kind, data FROM events")[0]
    assert kind == "line_cross" and json.loads(data)["direction"] == "in"


def test_sqlite_events_are_written_at_once(database):
    exporter = SQLiteExporter(database)
    exporter.write_events([CROSSING])
    assert query(database, "SELECT count(*) FROM events") == [(1,)]
    exporter.close()


def test_sqlite_tracks_are_written_every_50_frames(database):
    exporter = SQLiteExporter(database)
    for _ in range(SQLiteExporter.SAVE_EVERY):
        exporter.write_tracks(CONTEXT)
    assert query(database, "SELECT count(*) FROM tracks") == [(2 * SQLiteExporter.SAVE_EVERY,)]
    exporter.close()


def test_when_there_was_a_picture(database):
    """The camera is lost for 6 seconds. Then the program crashes."""
    exporter = SQLiteExporter(database)
    for seconds in (*range(100, 150), *range(155, 200)):  # one frame a second
        exporter.write_tracks(FrameContext([], 0, seconds))
    exporter.write_events([CROSSING])
    exporter.write_tracks(FrameContext([], 0, 200))
    assert query(database, "SELECT * FROM watched") == [(1, 100, 149), (1, 155, 199)]
    exporter.close()
    assert query(database, "SELECT * FROM watched") == [(1, 100, 149), (1, 155, 200)]


def test_clock_is_set_back(database):
    exporter = SQLiteExporter(database)
    for seconds in (500, 501, 100, 101, 102):
        exporter.write_tracks(FrameContext([], 0, seconds))
    exporter.close()
    assert query(database, "SELECT since, until FROM watched") == [(500, 501), (100, 102)]


def test_discard(database):
    exporter = SQLiteExporter(database)
    exporter.write_tracks(CONTEXT)
    exporter.write_events([CROSSING])
    exporter.discard()
    for table in ("runs", "tracks", "events", "watched"):
        assert query(database, f"SELECT count(*) FROM {table}") == [(0,)]


def test_database_from_an_older_version(database):
    with closing(sqlite3.connect(database)) as db:
        db.execute("CREATE TABLE tracks (frame_index INTEGER, timestamp REAL, track_id INTEGER)")
        db.execute(
            "CREATE TABLE events (frame_index INTEGER, timestamp REAL, kind TEXT, "
            "track_id INTEGER, class_label TEXT, data TEXT)"
        )
        db.execute("INSERT INTO events VALUES (1, 0.1, 'line_cross', 1, 'car', '{}')")
        db.commit()

    exporter = SQLiteExporter(database)
    exporter.write_tracks(CONTEXT)
    exporter.write_events([CROSSING])
    exporter.close()
    assert query(database, "SELECT run_id FROM events ORDER BY rowid") == [(None,), (1,)]


@pytest.mark.filterwarnings("error")  # Python warns about a connection that is left open
def test_file_that_is_no_database(tmp_path):
    (tmp_path / "notes.txt").write_text("This is a text file, and it is no database. " * 20)
    with pytest.raises(sqlite3.DatabaseError, match="not a database"):
        SQLiteExporter(tmp_path / "notes.txt")
    gc.collect()


# A database that others use at the same time


def test_two_runs_at_the_same_time(database):
    runs = [SQLiteExporter(database, source=name) for name in ("north", "south")]
    for _ in range(3 * SQLiteExporter.SAVE_EVERY):
        for run in runs:
            run.write_tracks(CONTEXT)
    for run in runs:
        run.close()
    per_run = "SELECT count(*) FROM tracks GROUP BY run_id"
    assert query(database, per_run) == [(2 * 3 * SQLiteExporter.SAVE_EVERY,)] * 2


def test_database_locked_by_another_program(database, monkeypatch):
    monkeypatch.setattr(SQLiteExporter, "PATIENCE_S", 0.4)
    exporter = SQLiteExporter(database)
    with closing(sqlite3.connect(database, isolation_level=None)) as other:
        other.execute("BEGIN IMMEDIATE")
        started = time.monotonic()
        for _ in range(10):
            exporter.write_events([CROSSING])
        assert time.monotonic() - started < 1.2  # it waited only once
        other.execute("ROLLBACK")
    exporter.close()
    assert query(database, "SELECT count(*) FROM events") == [(10,)]


def test_full_disk(database):
    exporter = SQLiteExporter(database)
    ((pages,),) = exporter.conn.execute("PRAGMA page_count")
    exporter.conn.execute(f"PRAGMA max_page_count = {pages}")
    with pytest.raises(sqlite3.OperationalError, match="full"):
        for _ in range(500):
            exporter.write_events([CROSSING])
    exporter.conn.close()
