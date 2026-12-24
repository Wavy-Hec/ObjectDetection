"""Saving to CSV and SQLite."""

import csv
import json
import sqlite3
import time

import pytest

from flowcount.analytics import CSVExporter, Event, SQLiteExporter


@pytest.fixture
def one_frame(make_track, make_ctx):
    track = make_track(7, [1, 2, 3, 4], "car", velocity=(3.0, 4.0))
    track.confidence, track.time_since_update = 0.8, 2
    crossing = Event("line_cross", 7, "car", 5, 0.2, {"line": "north", "direction": "in"})
    return make_ctx([track], frame_index=5, timestamp=0.2), [crossing]


def rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def test_csv_has_tracks_and_events(tmp_path, one_frame):
    ctx, events = one_frame
    exporter = CSVExporter(tmp_path / "run.csv")
    exporter.write_tracks(ctx)
    exporter.write_events(events)
    exporter.close()

    (track,) = rows(tmp_path / "run.csv")
    assert (track["track_id"], track["class_label"]) == ("7", "car")
    assert track["speed_px_per_frame"] == "5.00"
    assert (track["confidence"], track["predicted"]) == ("0.80", "1")  # not seen this frame

    (event,) = rows(tmp_path / "run_events.csv")
    assert (event["kind"], event["where"], event["direction"]) == ("line_cross", "north", "in")


@pytest.mark.parametrize("name", ["traffic", "v1.2/traffic", "traffic.csv"])
def test_events_file_sits_next_to_the_tracks(tmp_path, name):
    exporter = CSVExporter(tmp_path / name)
    exporter.close()
    assert exporter.events_path == (tmp_path / name).parent / "traffic_events.csv"
    assert exporter.events_path.exists()


def test_events_are_on_disk_at_once(tmp_path, one_frame):
    """A crash or a power cut must not lose the counts."""
    exporter = CSVExporter(tmp_path / "run.csv")
    exporter.write_events(one_frame[1])
    assert len(rows(tmp_path / "run_events.csv")) == 1  # before close()
    exporter.close()

    exporter = SQLiteExporter(tmp_path / "run.db")
    exporter.write_events(one_frame[1])
    db = sqlite3.connect(tmp_path / "run.db")
    assert db.execute("SELECT count(*) FROM events").fetchone() == (1,)
    db.close()
    exporter.close()


def test_sqlite_keeps_runs_apart(tmp_path, one_frame):
    """Running the same video twice must not double its counts."""
    ctx, events = one_frame
    for source in ("monday.mp4", "tuesday.mp4"):
        exporter = SQLiteExporter(tmp_path / "traffic.db", source=source)
        exporter.write_tracks(ctx)
        exporter.write_events(events)
        exporter.close()

    db = sqlite3.connect(tmp_path / "traffic.db")
    per_run = "SELECT source, count(*) FROM events JOIN runs USING (run_id) GROUP BY run_id"
    assert db.execute(per_run).fetchall() == [("monday.mp4", 1), ("tuesday.mp4", 1)]
    kind, data = db.execute("SELECT kind, data FROM events").fetchone()
    assert kind == "line_cross" and json.loads(data)["direction"] == "in"
    db.close()


def test_two_runs_can_share_a_database_at_the_same_time(tmp_path, one_frame, make_ctx):
    ctx, events = one_frame
    runs = [SQLiteExporter(tmp_path / "traffic.db", source=name) for name in ("north", "south")]
    for _ in range(3 * SQLiteExporter.SAVE_EVERY):
        for run in runs:
            run.write_tracks(ctx)
    for run in runs:
        run.write_events(events)
        run.close()
    db = sqlite3.connect(tmp_path / "traffic.db")
    per_run = "SELECT count(*) FROM tracks GROUP BY run_id"
    assert db.execute(per_run).fetchall() == [(3 * SQLiteExporter.SAVE_EVERY,)] * 2
    db.close()


def test_a_database_in_use_elsewhere_does_not_end_the_count(tmp_path, one_frame, monkeypatch):
    monkeypatch.setattr(SQLiteExporter, "PATIENCE_S", 0.05)
    exporter = SQLiteExporter(tmp_path / "traffic.db")
    other = sqlite3.connect(tmp_path / "traffic.db", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")  # another program is writing
    exporter.write_events(one_frame[1])
    other.execute("COMMIT")
    exporter.write_events(one_frame[1])
    assert other.execute("SELECT count(*) FROM events").fetchone() == (2,)
    other.close()
    exporter.close()


def test_a_full_disk_is_not_mistaken_for_a_busy_one(tmp_path, one_frame):
    exporter = SQLiteExporter(tmp_path / "traffic.db")
    pages = exporter.conn.execute("PRAGMA page_count").fetchone()[0]
    exporter.conn.execute(f"PRAGMA max_page_count = {pages}")
    with pytest.raises(sqlite3.OperationalError, match="full"):
        for _ in range(500):
            exporter.write_events(one_frame[1])


def test_a_run_that_was_cut_short_can_be_taken_back(tmp_path, one_frame):
    ctx, events = one_frame
    exporter = SQLiteExporter(tmp_path / "traffic.db")
    exporter.write_tracks(ctx)
    exporter.write_events(events)
    exporter.discard()
    db = sqlite3.connect(tmp_path / "traffic.db")
    for table in ("runs", "tracks", "events"):
        assert db.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)
    db.close()


def test_sqlite_from_an_older_version_still_works(tmp_path, one_frame):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE tracks (frame_index INTEGER, timestamp REAL, track_id INTEGER, "
        "class_label TEXT, x1 REAL, y1 REAL, x2 REAL, y2 REAL, speed REAL)"
    )
    db.execute(
        "CREATE TABLE events (frame_index INTEGER, timestamp REAL, kind TEXT, "
        "track_id INTEGER, class_label TEXT, data TEXT)"
    )
    db.execute("INSERT INTO events VALUES (1, 0.1, 'line_cross', 1, 'car', '{}')")
    db.commit()
    db.close()

    exporter = SQLiteExporter(path)
    exporter.write_tracks(one_frame[0])
    exporter.write_events(one_frame[1])
    exporter.close()
    db = sqlite3.connect(path)
    assert db.execute("SELECT run_id FROM events ORDER BY rowid").fetchall() == [(None,), (1,)]
    db.close()


def test_every_value_is_under_its_own_heading(tmp_path, one_frame):
    exporter = CSVExporter(tmp_path / "run.csv")
    exporter.write_tracks(one_frame[0])
    exporter.close()
    (track,) = rows(tmp_path / "run.csv")
    assert (track["frame_index"], track["timestamp"]) == ("5", "0.200")
    assert [track[side] for side in ("x1", "y1", "x2", "y2")] == ["1.0", "2.0", "3.0", "4.0"]


def test_zone_events_say_where_and_how_long(tmp_path):
    exporter = CSVExporter(tmp_path / "run.csv")
    stay = {"zone": "bus stop", "dwell_s": 12.5}
    exporter.write_events([Event("zone_exit", 7, "car", 5, 0.2, stay)])
    exporter.close()
    (event,) = rows(tmp_path / "run_events.csv")
    assert (event["where"], event["dwell_s"]) == ("bus stop", "12.5")


def test_the_database_is_saved_along_the_way(tmp_path, one_frame):
    exporter = SQLiteExporter(tmp_path / "traffic.db")
    for _ in range(SQLiteExporter.SAVE_EVERY):
        exporter.write_tracks(one_frame[0])
    on_disk = sqlite3.connect(tmp_path / "traffic.db")  # what a crash would leave
    assert on_disk.execute("SELECT count(*) FROM tracks").fetchone() == (SQLiteExporter.SAVE_EVERY,)
    on_disk.close()
    exporter.close()


def test_a_database_in_use_holds_up_the_count_only_once(tmp_path, one_frame, monkeypatch):
    monkeypatch.setattr(SQLiteExporter, "PATIENCE_S", 0.4)
    exporter = SQLiteExporter(tmp_path / "traffic.db")
    other = sqlite3.connect(tmp_path / "traffic.db", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    started = time.monotonic()
    for _ in range(10):
        exporter.write_events(one_frame[1])
    assert time.monotonic() - started < 1.2  # and not 10 x 0.4 seconds
    other.execute("ROLLBACK")
    exporter.close()
    assert other.execute("SELECT count(*) FROM events").fetchone() == (10 * len(one_frame[1]),)


def test_the_events_of_two_runs_never_share_a_file(tmp_path):
    names = [CSVExporter(tmp_path / f"counts.{day}").events_path for day in ("monday", "tuesday")]
    assert names[0] != names[1]


def test_closing_the_database_saves_the_last_rows(tmp_path, one_frame):
    exporter = SQLiteExporter(tmp_path / "traffic.db")
    exporter.write_tracks(one_frame[0])  # not yet written: that happens every 50 frames
    exporter.close()
    db = sqlite3.connect(tmp_path / "traffic.db")
    assert db.execute("SELECT count(*) FROM tracks").fetchone() == (1,)
    db.close()


def test_neither_file_is_emptied_unless_both_can_be_written(tmp_path):
    (tmp_path / "t.csv").write_text("yesterday's counts")
    (tmp_path / "t_events.csv").mkdir()  # can't be opened, like a file that Excel is showing
    with pytest.raises(OSError):
        CSVExporter(tmp_path / "t.csv")
    assert (tmp_path / "t.csv").read_text() == "yesterday's counts"
