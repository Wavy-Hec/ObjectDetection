"""flowcount-report, on databases that the exporter has written."""

import csv
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest

from flowcount import report
from flowcount.analytics import Event, FrameContext, SQLiteExporter

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def in_new_york(monkeypatch):
    """The times in a report are those of the computer."""
    if not hasattr(time, "tzset"):
        pytest.skip("Windows can't change the time zone of a program")
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def at(clock, day="2026-12-27"):
    return datetime.fromisoformat(f"{day} {clock}").timestamp()


def crossing(seconds, line="south", direction="in", label="car"):
    return Event("line_cross", 1, label, 0, seconds, {"line": line, "direction": direction})


def leaving(seconds, **speed):
    return Event("zone_exit", 1, "car", 0, seconds, {"zone": "road", "dwell_s": 2, **speed})


@pytest.fixture
def record(tmp_path):
    """Writes a run to the database: its events, and when there was a picture."""

    def write(*events, watched=(), source="camera"):
        exporter = SQLiteExporter(tmp_path / "runs.db", source)
        for since, until in watched:
            for second in (*range(int(since), int(until), 5), until):
                exporter.write_tracks(FrameContext([], 0, second))
        exporter.write_events(events)
        exporter.close()

    return write


@pytest.fixture
def printed(tmp_path, capsys):
    """Runs the command and returns what it printed."""

    def run(*options):
        report.main([str(tmp_path / "runs.db"), *map(str, options)])
        return capsys.readouterr().out

    return run


def cells(text, start):
    """The numbers in a row of the printed table."""
    return next(line.split()[1:] for line in text.splitlines() if line.split()[:1] == [start])


# The table


def test_table(record, printed):
    record(
        crossing(at("07:01")),
        crossing(at("07:14:59"), label="truck"),
        crossing(at("07:15"), label="bus"),
        crossing(at("07:20"), "north", "out"),
        leaving(at("07:20"), speed_kmh=50),
        leaving(at("07:29"), speed_kmh=61),
        leaving(at("07:46")),  # YOLO saw too little of it for a speed
        crossing(at("07:46")),
        watched=[(at("07:00"), at("07:50"))],
    )
    assert (
        printed()
        == """camera
Sunday, December 27, 2026

       north  south                         road  minutes
         out     in  car  truck/bus  total  km/h     seen
07:00      0      2    1          1      2           15.0
07:15      1      1    1          1      2    56     15.0
07:30      0      0    0          0      0           15.0
07:45      0      1    1          0      1            5.0
total      1      4    3          2      5    56     50.0

Busiest hour: 07:00 to 08:00 with 5 crossings in the 50 minutes that were seen

"""
    )


def test_outage(record, printed):
    """The camera is lost twice, and then FlowCount is started again."""
    record(crossing(at("08:00")), watched=[(at("08:00"), at("08:04")), (at("08:14"), at("08:15"))])
    record(crossing(at("08:50")), watched=[(at("08:40"), at("08:55"))])
    text = printed()
    assert cells(text, "08:00") == ["1", "1", "1", "5.0"]
    assert cells(text, "08:15") == ["0.0"]  # nobody knows how many came
    assert cells(text, "08:30") == ["0", "0", "0", "5.0"]
    assert cells(text, "08:45") == ["1", "1", "1", "10.0"]


def test_start_in_the_middle_of_a_minute(record, printed):
    record(watched=[(at("07:14:30"), at("07:16"))])
    text = printed()
    assert cells(text, "07:00")[-1] == "0.5" and cells(text, "07:15")[-1] == "1.0"


def test_a_table_for_every_day(record, printed):
    record(crossing(at("23:59")), crossing(at("00:00", "2026-12-28")))
    text = printed()
    assert text.index("December 27") < text.index("23:45") < text.index("December 28")
    assert text.index("December 28") < text.index("00:00")
    assert "23:45" not in printed("--day", "2026-12-28")


def test_hour_that_comes_twice(record, printed):
    """On November 1, 2026, the clocks go back from 2:00 to 1:00."""
    first = at("01:30", "2026-11-01")
    record(crossing(first), crossing(first + 3600), crossing(first + 3600))
    starts = [line.split() for line in printed().splitlines() if line.startswith("01:30")]
    assert [row[-1] for row in starts] == ["1", "2"]


def test_time_zone_with_half_an_hour(record, printed, monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    time.tzset()
    record(crossing(at("00:10")), crossing(at("01:40")))
    text = printed("--minutes", 60)
    assert cells(text, "00:00") == cells(text, "01:00") == ["1", "1", "1"]
    assert "23:30" not in text


def test_other_intervals(record, printed):
    record(crossing(at("07:09")), crossing(at("07:10")), crossing(at("07:59")))
    assert cells(printed("--minutes", 5), "07:10") == ["1", "1", "1"]
    assert cells(printed("--minutes", 60), "07:00") == ["3", "3", "3"]


# The busiest hour


def test_busiest_hour(record, printed):
    quarters = {"07:00": 9, "07:15": 1, "07:30": 2, "07:45": 4, "08:00": 3, "08:15": 1}
    crossings = [crossing(at(start) + i) for start, n in quarters.items() for i in range(n)]
    record(*crossings, watched=[(at("07:00"), at("08:30"))])
    # 7:00 to 8:00 has 16 and 7:15 to 8:15 has 10
    expected = "Busiest hour: 07:00 to 08:00 with 16 crossings, peak hour factor 0.44\n"
    assert expected in printed()
    assert "with 16 crossings\n" in printed("--minutes", 30)


def test_busiest_hour_with_an_outage(record, printed):
    record(crossing(at("07:00")), watched=[(at("07:00"), at("07:40")), (at("07:50"), at("08:00"))])
    assert "with 1 crossings in the 50 minutes that were seen\n" in printed()


def test_less_than_an_hour(record, printed):
    record(crossing(at("07:00")), crossing(at("07:44")))
    assert "Busiest hour" not in printed()


def test_nobody_came(record, printed):
    record(watched=[(at("03:00"), at("04:00"))])
    text = printed()
    assert cells(text, "03:45") == ["15.0"] and "Busiest hour" not in text


# Videos


def test_video(record, printed):
    record(crossing(5), crossing(3700), source="a.mp4")
    text = printed()
    assert text.startswith("a.mp4, run 1\n\n")
    assert cells(text, "0:00") == cells(text, "1:00") == ["1", "1", "1"]

    text = printed("--start", "2026-12-24 07:10", "--title", "Main Street")
    assert text.startswith("Main Street\nThursday, December 24, 2026\n")
    assert cells(text, "07:00") == cells(text, "08:00") == ["1", "1", "1"]


def test_every_run_of_a_video_has_a_table(record, printed):
    for _ in range(10):
        record(crossing(5), source="a.mp4")
    titles = [line for line in printed().splitlines() if "run" in line]
    assert titles == [f"a.mp4, run {n}" for n in range(1, 11)]
    assert printed("--only", "run 1", "--title", "First").count("total") == 2
    with pytest.raises(
        SystemExit, match="--start is for one of these. Choose with --only: a.mp4, r"
    ):
        printed("--start", "2026-12-24 07:00")


def test_csv_of_a_video(record, printed, tmp_path):
    record(crossing(5), crossing(1000), watched=[(0, 3600)], source="a.mp4")
    path = tmp_path / "report.csv"
    assert "with 2 crossings, peak hour factor 0.50\n" in printed("--csv", path)
    assert '"a.mp4, run 1",0:15,1,1,1,15.0,1' in path.read_text(encoding="utf-8-sig")


# Files


def test_csv(record, printed, tmp_path):
    record(crossing(at("07:00")), source="A")
    record(crossing(at("07:20"), "north"), leaving(at("07:21"), speed_kmh=50.26), source="B")
    path = tmp_path / "new" / "report.csv"
    assert f"Saved {path}" in printed("--csv", path)
    with open(path, encoding="utf-8-sig", newline="") as file:
        header, *rows = csv.reader(file)
    assert header[:7] == ["source", "start", "north in", "south in", "car", "total", "road km/h"]
    assert header[7:] == ["north in car", "south in car"]
    assert rows == [
        ["A", "2026-12-27 07:00", "", "1", "1", "1", "", "", "1"],
        ["B", "2026-12-27 07:15", "1", "", "1", "1", "50.3", "1", ""],
    ]


def test_csv_of_two_days(record, printed, tmp_path):
    """0 means that none came, and an empty cell that nobody knows."""
    record(crossing(at("07:00"), label="bus"), watched=[(at("07:00"), at("07:01"))])
    record(crossing(at("07:00", "2026-12-28")))
    path = tmp_path / "report.csv"
    printed("--csv", path)
    with open(path, encoding="utf-8-sig", newline="") as file:
        first, second = csv.DictReader(file)
    assert (first["car"], first["minutes seen"]) == ("0", "1.0")
    assert (second["truck/bus"], second["minutes seen"]) == ("0", "")


def test_page(record, printed, tmp_path):
    record(
        *(crossing(at("07:00") + i, "<b>") for i in range(3)),
        *(crossing(at("08:00") + i, "<b>") for i in range(6)),
        crossing(at("08:46"), "<b>"),
        watched=[(at("07:00"), at("08:55"))],
        source="Main & 5th",
    )
    path = tmp_path / "report.html"
    printed("--html", path)
    page = path.read_text(encoding="utf-8")
    assert "<h1>Main &amp; 5th</h1><p>Sunday, December 27, 2026</p>" in page
    assert '<th class="line">&lt;b&gt; in</th>' in page
    assert "$" not in page
    assert '<tr class="" style="--bar: 0.500"><th>07:00</th>' in page
    assert '<tr class="busiest " style="--bar: 1.000"><th>08:00</th>' in page
    assert '<tr class="busiest missed" style="--bar: 0.167"><th>08:45</th>' in page
    assert "Main &amp; 5th. The times are in EST. In and out are" in page
    assert "Speeds" not in page and "vehicles are missing" in page


# Problems


def test_large_database(record, printed, monkeypatch):
    """It is read in portions, so that a running count can save in between."""
    monkeypatch.setattr(report, "PORTION", 3)
    record(*(crossing(at("07:00") + i) for i in range(10)))
    assert cells(printed(), "total") == ["10", "10", "10"]


def test_characters_that_the_terminal_does_not_know(record, tmp_path):
    record(crossing(at("07:00")), source="улица")
    run = [sys.executable, "-m", "flowcount.report", str(tmp_path / "runs.db")]
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONPATH": str(ROOT)}
    printed = subprocess.run(run, env=env, capture_output=True, timeout=60).stdout
    assert printed.startswith(b"?????")


def test_database_from_an_older_version(record, printed, tmp_path):
    record(crossing(at("07:00")))
    with closing(sqlite3.connect(tmp_path / "runs.db")) as db:
        db.execute("DROP TABLE watched")
        # from before every row had the run it belongs to
        db.execute("INSERT INTO events (timestamp, kind, data) VALUES (5, 'line_cross', '{}')")
        db.commit()
    text = printed("--html", tmp_path / "x.html")
    assert "seen" not in text and cells(text, "total") == ["1", "1", "1"]
    assert "It isn't known whether" in (tmp_path / "x.html").read_text().replace("&#x27;", "'")


def test_two_versions_on_one_day(record, printed, tmp_path):
    record(crossing(at("07:00")))  # from before version 0.9: without the time of a picture
    with closing(sqlite3.connect(tmp_path / "runs.db")) as db:
        db.execute("DELETE FROM watched")
        db.commit()
    record(crossing(at("08:00")), watched=[(at("08:00"), at("08:15"))])
    text = printed()
    assert "seen" not in text and "with 1 crossings\n" in text


def test_run_that_starts_while_reading(record, printed, monkeypatch):
    record(crossing(at("07:00")), watched=[(at("07:00"), at("07:01"))])
    in_portions = report.in_portions

    def slowly(db):
        yield from in_portions(db)
        record(crossing(at("07:00")), watched=[(at("07:00"), at("07:01"))], source="new")

    monkeypatch.setattr(report, "in_portions", slowly)
    assert cells(printed("--only", "camera"), "07:00") == ["1", "1", "1", "1.0"]


@pytest.mark.parametrize(
    ("first", "last", "zones"),
    [("2026-11-01 00:30", "2026-11-01 05:00", "EDT and EST"), ("2026-11-02 00:30", None, "EST")],
)
def test_time_zone_on_the_page(record, printed, tmp_path, first, last, zones):
    record(*(crossing(at(clock.split()[1], clock.split()[0])) for clock in (first, last) if clock))
    printed("--html", tmp_path / "x.html")
    assert f"The times are in {zones}." in (tmp_path / "x.html").read_text(encoding="utf-8")


def test_two_cameras(record, printed):
    record(crossing(at("07:00")), source="A")
    record(crossing(at("07:00")), source="B")
    with pytest.raises(SystemExit, match="--title is for one of these. Choose with --only: A; B"):
        printed("--title", "Main Street")
    text = printed("--title", "Main Street", "--only", "B")
    assert text.startswith("Main Street\n") and text.count("total") == 2


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--day", "2026-12-26"], "nothing like that was counted in"),
        (["--only", "other"], "nothing like that was counted in"),
        (["--html", "runs.db/report.html"], "runs.db"),
    ],
)
def test_problems(record, printed, tmp_path, monkeypatch, options, message):
    monkeypatch.chdir(tmp_path)
    record(crossing(at("07:00")))
    with pytest.raises(SystemExit, match=message):
        printed(*options)


def test_not_a_database(printed, tmp_path):
    with pytest.raises(SystemExit, match=r"there is no file .*runs\.db"):
        printed()
    assert not (tmp_path / "runs.db").exists()
    (tmp_path / "runs.db").write_text("something else" * 100)
    with pytest.raises(SystemExit, match="file is not a database"):
        printed()


@pytest.mark.parametrize(
    ("option", "value", "message"),
    [
        ("--day", "sunday", "write it like 2026-12-27"),
        ("--start", "2026-12-27", 'write it like "2026-12-27 07:00"'),
        ("--csv", "runs.db", "use a name ending in .csv"),  # this would replace the database
    ],
)
def test_wrong_options(printed, capsys, option, value, message):
    with pytest.raises(SystemExit):
        printed(option, value)
    assert f"argument {option}: {message}" in capsys.readouterr().err
