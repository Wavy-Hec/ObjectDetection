"""flowcount-report: what was counted every 15 minutes, and when the busiest hour was.

It reads the database that ``--export-db`` writes, also while a camera is still being counted.
A crossing adds 1 to cells of a table: in the row of its 15 minutes, and in the columns of its
line, its type and the total. The table is printed, and it can be saved for Excel or as a page
to print.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from datetime import date, datetime
from functools import cached_property
from html import escape
from pathlib import Path
from string import Template

from . import __version__

# YOLO often takes a truck for a bus, so they share a column.
TOGETHER = {"truck": "truck/bus", "bus": "truck/bus"}

# No video is this many seconds long. So a higher time is from a camera and counts from 1970.
LONGEST_VIDEO_S = 1e8

# Events that are read at once. In between, a camera that is being counted can save its own.
PORTION = 10_000

PAGE = Path(__file__).with_name("report.html")

# The kinds of columns, in the order in which they are shown. The last kind is only in the CSV.
KINDS = ("line", "type", "total", "speed", "seen", "line and type")
Column = tuple[str, str]  # kind and name
CROSSINGS = ("total", "total")
MINUTES_SEEN = ("seen", "minutes seen")

Row = int | str  # the second in which it begins, or "total"


class Table:
    """The numbers of one camera or video. A camera has a table for every day."""

    def __init__(self, source: str, day: date | None, minutes: int, is_video: bool):
        self.source, self.day, self.minutes, self.is_video = source, day, minutes, is_video
        self.title = source
        self.runs: set[int] = set()  # those that have something in this table
        self.cells: dict[tuple[Row, Column], tuple[float, int]] = {}  # the sum, and of how many

    def add(self, seconds: float, column: Column, value: float) -> None:
        minute = datetime.fromtimestamp(seconds).minute if self.day else int(seconds // 60)
        start = int(seconds // 60 - minute % self.minutes) * 60
        for row in (start, "total"):
            total, n = self.cells.get((row, column), (0, 0))
            self.cells[row, column] = (total + value, n + 1)

    # These two are only used when everything has been added.

    @cached_property
    def columns(self) -> list[Column]:
        return in_order({column for _, column in self.cells})

    @cached_property
    def starts(self) -> list[int]:
        """When the rows begin. Between the first and the last one, every time has a row."""
        known = {row for row, _ in self.cells if isinstance(row, int)}
        return sorted(known | set(range(min(known), max(known), 60 * self.minutes)))

    def total(self, row: Row, column: Column) -> float:
        return self.cells.get((row, column), (0, 0))[0]

    def minutes_seen(self, row: Row) -> float:
        """How long there was a picture. If that isn't known, the length of the row."""
        return self.total(row, MINUTES_SEEN) if MINUTES_SEEN in self.columns else self.minutes

    def has_gap(self, start: int) -> bool:
        """True if there was no picture for more than 3 seconds of a row."""
        return self.minutes_seen(start) < self.minutes - 0.05

    def value(self, row: Row, column: Column) -> float | None:
        """What a cell shows: a total or, for speeds, an average. None if nobody knows it."""
        total, n = self.cells.get((row, column), (0, 0))
        if column[0] == "speed":
            return total / n if n else None
        if not self.minutes_seen(row) and not self.total(row, CROSSINGS) and column != MINUTES_SEEN:
            return None  # without a camera, 0 would be wrong
        return total

    def texts(self, row: Row) -> list[str]:
        """The time of a row and its values, as they are shown."""
        texts = [row if isinstance(row, str) else self.clock(row)]
        for column in self.shown_columns():
            value = self.value(row, column)
            digits = 1 if column == MINUTES_SEEN else 0
            texts.append("" if value is None else f"{value:,.{digits}f}")
        return texts

    def shown_columns(self) -> list[Column]:
        return [column for column in self.columns if column[0] != "line and type"]

    def clock(self, seconds: int) -> str:
        """The time of day. For a video, the time since its beginning."""
        if self.day:
            return f"{datetime.fromtimestamp(seconds):%H:%M}"
        return f"{seconds // 3600}:{seconds // 60 % 60:02}"

    def day_in_words(self) -> str:
        return f"{self.day:%A, %B} {self.day.day}, {self.day.year}" if self.day else ""

    def busiest_hour(self) -> list[int]:
        """The rows of the 60 minutes with the most crossings, if there are 60 minutes."""
        starts, n = self.starts, 60 // self.minutes
        hours = [starts[i : i + n] for i in range(len(starts) - n + 1)]
        busiest = max(hours, key=lambda hour: sum(self.crossings(hour)), default=[])
        return busiest if sum(self.crossings(busiest)) else []

    def crossings(self, starts: list[int]) -> list[float]:
        return [self.total(start, CROSSINGS) for start in starts]

    def about_busiest_hour(self) -> str:
        hour = self.busiest_hour()
        if not hour:
            return ""
        crossings = self.crossings(hour)
        text = f"Busiest hour: {self.clock(hour[0])} to {self.clock(hour[0] + 3600)}"
        text += f" with {sum(crossings):,} crossings"
        seen = sum(self.minutes_seen(start) for start in hour)
        if seen < 59.5:
            text += f" in the {seen:.0f} minutes that were seen"
        elif self.minutes == 15 and MINUTES_SEEN in self.columns:
            text += f", peak hour factor {sum(crossings) / (4 * max(crossings)):.2f}"
        return text


def in_order(columns: Iterable[Column]) -> list[Column]:
    return sorted(columns, key=lambda column: (KINDS.index(column[0]), column[1]))


def read(database: Path, minutes: int, start: datetime | None) -> list[Table]:
    """The tables of all cameras and videos. ``start`` is the minute in which a video begins."""
    tables: dict[tuple[str, date | None], Table] = {}

    def add(run: int, source: str, seconds: float, column: Column, value: float = 1) -> None:
        is_video = seconds < LONGEST_VIDEO_S
        if is_video:  # each run of a video gets a table of its own
            source = f"{source}, run {run}"
            if start:
                seconds += start.timestamp()
        day = datetime.fromtimestamp(seconds).date() if seconds > LONGEST_VIDEO_S else None
        if (source, day) not in tables:
            tables[source, day] = Table(source, day, minutes, is_video)
        tables[source, day].runs.add(run)
        tables[source, day].add(seconds, column, value)

    with closing(sqlite3.connect(database)) as db:
        for _, run, source, seconds, kind, label, data in in_portions(db):
            event = json.loads(data)
            if kind == "line_cross":
                line = f"{event['line']} {event['direction']}"
                label = TOGETHER.get(label, label)
                add(run, source, seconds, ("line", line))
                add(run, source, seconds, ("type", label))
                add(run, source, seconds, ("line and type", f"{line} {label}"))
                add(run, source, seconds, CROSSINGS)
            elif "speed_kmh" in event:  # some vehicles leave a zone without a speed
                add(run, source, seconds, ("speed", f"{event['zone']} km/h"), event["speed_kmh"])
        watched = []
        if db.execute("SELECT 1 FROM sqlite_master WHERE name = 'watched'").fetchone():
            watched = db.execute(
                "SELECT run_id, source, since, until FROM watched JOIN runs USING (run_id)"
            ).fetchall()
    for run, source, since, until in watched:
        while since < until:  # cut at every full minute, so that each piece is in one row
            cut = min(until, since // 60 * 60 + 60)
            add(run, source, since, MINUTES_SEEN, (cut - since) / 60)
            since = cut
    noted = {run for run, *_ in watched}
    for table in tables.values():
        if not table.runs <= noted:
            # A run of a version before 0.9, which didn't note when there was a picture.
            table.cells = {key: cell for key, cell in table.cells.items() if key[1] != MINUTES_SEEN}
    sources = [table.source for table in tables.values()]
    return sorted(tables.values(), key=lambda t: (sources.index(t.source), t.day or date.min))


def in_portions(db: sqlite3.Connection) -> Iterator[tuple]:
    """All crossings, and all vehicles that left a zone."""
    last = 0
    while events := db.execute(
        "SELECT events.rowid, run_id, source, timestamp, kind, class_label, data "
        "FROM events JOIN runs USING (run_id) "
        "WHERE events.rowid > ? AND kind IN ('line_cross', 'zone_exit') "
        "ORDER BY events.rowid LIMIT ?",
        (last, PORTION),
    ).fetchall():
        yield from events
        last = events[-1][0]


def as_text(table: Table) -> str:
    """For the terminal. Long column names are on two lines."""
    names = [name.rpartition(" ") for _, name in table.shown_columns()]
    rows = [["", *(name[0] for name in names)], ["", *(name[2] for name in names)]]
    rows += [table.texts(start) for start in table.starts]
    rows.append(table.texts("total"))
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    lines = [table.title]
    if table.day:
        lines.append(table.day_in_words())
    lines.append("")
    for row in rows:
        texts = [text.rjust(width) for text, width in zip(row, widths, strict=True)]
        lines.append("  ".join(texts))
    lines += ["", table.about_busiest_hour()]
    return "\n".join(lines)


def as_html(table: Table) -> str:
    """A section of the page. The total is also drawn as a bar."""
    columns = table.shown_columns()

    def cells(row: Row) -> str:
        time, *values = table.texts(row)
        html = f"<th>{time}</th>"
        for (kind, _), value in zip(columns, values, strict=True):
            html += f'<td class="{kind}">{value}</td>'
        return html

    head = "".join(f'<th class="{kind}">{escape(name)}</th>' for kind, name in columns)
    busiest = table.busiest_hour()
    most = max(table.crossings(table.starts)) or 1
    rows = ""
    for start in table.starts:
        look = "busiest " if start in busiest else ""
        look += "missed" if table.has_gap(start) else ""
        bar = table.total(start, CROSSINGS) / most
        rows += f'<tr class="{look}" style="--bar: {bar:.3f}">{cells(start)}</tr>\n'
    return f"""<section>
<header><div><h1>{escape(table.title)}</h1><p>{table.day_in_words()}</p></div></header>
<p><span class="busiest">{table.about_busiest_hour()}</span></p>
<div class="table"><table>
<thead><tr><th></th>{head}</tr></thead>
<tbody>
{rows}</tbody>
<tfoot><tr>{cells("total")}</tr></tfoot>
</table></div>
<footer>{escape(notes(table))}</footer>
</section>
"""


def notes(table: Table) -> str:
    """What somebody has to know who only gets the page."""
    kinds = {kind for kind, _ in table.columns}
    text = [f"Counted from video by FlowCount {__version__}: {table.source}."]
    if not table.is_video:
        ends = [datetime.fromtimestamp(table.starts[i]).astimezone() for i in (0, -1)]
        zones = dict.fromkeys(f"{end:%Z}" for end in ends)  # two when the clocks change
        text.append(f"The times are in {' and '.join(zones)}.")
    if "line" in kinds:
        text.append("In and out are the two ways across a line.")
        text.append("A vehicle that crosses two lines is counted at both.")
    if "speed" in kinds:
        text.append("Speeds are averages of the vehicles that left the zone.")
    if "seen" not in kinds:
        text.append("It isn't known whether the camera was on all the time.")
    elif any(table.has_gap(start) for start in table.starts):
        text.append("Where the minutes seen are red, there wasn't always a picture,")
        text.append("so vehicles are missing.")
    return " ".join(text)


def save_csv(path: Path, tables: list[Table]) -> None:
    """All tables in one file, with a column that says where each row is from."""
    columns = in_order({column for table in tables for column in table.columns})
    with path.open("w", newline="", encoding="utf-8-sig") as file:  # Excel needs the -sig
        writer = csv.writer(file)
        writer.writerow(["source", "start", *(name for _, name in columns)])
        for table in tables:
            # What this camera has counted on other days is 0 here. The rest is empty.
            own: set[Column] = set()
            for other in tables:
                if other.source == table.source:
                    own.update(other.columns)
            if MINUTES_SEEN not in table.columns:
                own.discard(MINUTES_SEEN)
            for start in table.starts:
                time = f"{table.day} {table.clock(start)}" if table.day else table.clock(start)
                values = [table.value(start, c) if c in own else None for c in columns]
                cells = ["" if value is None else round(value, 1) for value in values]
                writer.writerow([table.title, time, *cells])


def save_html(path: Path, tables: list[Table]) -> None:
    page = Template(PAGE.read_text(encoding="utf-8"))
    text = page.substitute(tables="".join(map(as_html, tables)))
    path.write_text(text, encoding="utf-8")


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="flowcount-report",
        description="What was counted every 15 minutes, and when the busiest hour was.",
    )
    parser.add_argument("database", type=Path, help="the file from --export-db")
    parser.add_argument(
        "--minutes", type=int, default=15, choices=(1, 5, 10, 15, 30, 60), help="for each row"
    )
    day, time = "2026-12-27", '"2026-12-27 07:00"'
    parser.add_argument("--day", type=moment("%Y-%m-%d", day), metavar=day, help="only this day")
    parser.add_argument(
        "--start",
        type=moment("%Y-%m-%d %H:%M", time),
        metavar=time,
        help="when a video was filmed. Then the report has the time of day",
    )
    parser.add_argument(
        "--only", metavar="TEXT", help="only cameras and videos with this in their name"
    )
    parser.add_argument("--title", help="another name for the camera or video")
    parser.add_argument("--csv", type=ending(".csv"), metavar="FILE", help="save it for Excel")
    parser.add_argument("--html", type=ending(".html"), metavar="FILE", help="save a page to print")
    return parser.parse_args(argv)


def moment(form: str, example: str) -> Callable[[str], datetime]:
    """The type of an option that needs a date."""

    def read_date(text: str) -> datetime:
        try:
            return datetime.strptime(text, form)
        except ValueError:
            raise argparse.ArgumentTypeError(f"write it like {example}") from None

    return read_date


def ending(suffix: str) -> Callable[[str], Path]:
    """The type of an option that names a file. This also protects the database."""

    def file_name(text: str) -> Path:
        if not text.lower().endswith(suffix):
            raise argparse.ArgumentTypeError(f"use a name ending in {suffix}")
        return Path(text)

    return file_name


def main(argv: list[str] | None = None) -> None:
    args = parse_arguments(argv)
    if hasattr(sys.stdout, "reconfigure"):
        # Windows terminals can't print every character. Print "?" for those.
        sys.stdout.reconfigure(errors="replace")
    if not args.database.is_file():  # SQLite would make an empty one
        sys.exit(f"flowcount-report: there is no file {args.database}")
    try:
        tables = choose(read(args.database, args.minutes, args.start), args)
        for table in tables:
            print(as_text(table), end="\n\n")
        for path, save in ((args.csv, save_csv), (args.html, save_html)):
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                save(path, tables)
                print(f"Saved {path}")
    except sqlite3.Error as problem:
        sys.exit(f"flowcount-report: can't read {args.database}: {problem}")
    except (OSError, ValueError) as problem:
        sys.exit(f"flowcount-report: {problem}")


def choose(tables: list[Table], args: argparse.Namespace) -> list[Table]:
    """The tables that were asked for, with their title."""
    if args.only:  # "run 1" is not "run 10"
        last = [table for table in tables if table.source.endswith(args.only)]
        tables = last or [table for table in tables if args.only in table.source]
    if args.day:
        tables = [table for table in tables if table.day == args.day.date()]
    if not tables:
        raise ValueError(f"nothing like that was counted in {args.database}")
    names = dict.fromkeys(table.source for table in tables)
    videos = dict.fromkeys(table.source for table in tables if table.is_video)
    for option, value, found in (("--title", args.title, names), ("--start", args.start, videos)):
        if value and len(found) > 1:
            raise ValueError(
                f"{option} is for one of these. Choose with --only: {'; '.join(found)}"
            )
    if args.title:
        for table in tables:
            table.title = args.title
    return tables


if __name__ == "__main__":
    main()
