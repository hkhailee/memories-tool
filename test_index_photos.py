"""
Unit tests for index_photos.py.

The indexer reads the Photos library through osxphotos, but these tests don't
touch your real library. They hand index_library() fake photo objects with the
same attributes as osxphotos's PhotoInfo, so they run anywhere, in under a
second, without osxphotos installed. Only the standard library is used.

Each test prints a table of every value it checked:

    test_connection_reads_data_from_file
      measure            expected               actual                 result
      ─────────────────  ─────────────────────  ─────────────────────  ──────
      taken_at           2019-03-03T14:22:05    2019-03-03T14:22:05    PASS

Run from the folder that holds both files:
    python -m unittest test_index_photos          # tables + summary
    python -m unittest test_index_photos -q       # summary only (no tables)
"""

import math
import sqlite3
import sys
import tempfile
import unittest
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import index_photos  # the module under test; must be in the same folder


# --- Fake osxphotos objects --------------------------------------------------
@dataclass
class FakePlace:
    name: str


@dataclass
class FakePhoto:
    """Stand-in for osxphotos.PhotoInfo with only the attributes we read."""
    uuid: str
    date: datetime
    path: str | None = "/Library/originals/A/IMG.HEIC"
    original_filename: str = "IMG.HEIC"
    ismovie: bool = False
    location: tuple = (None, None)
    place: FakePlace | None = None
    width: int = 4032
    height: int = 3024
    live_photo: bool = False
    favorite: bool = False
    intrash: bool = False
    labels: list = field(default_factory=list)
    persons: list = field(default_factory=list)
    screenshot: bool = False
    shared: bool = False
    syndicated: bool = False


PDT = timezone(timedelta(hours=-7))
CET = timezone(timedelta(hours=1))


def sample_library():
    """4 library items + 1 in Recently Deleted."""
    return [
        FakePhoto("beach", datetime(2019, 3, 3, 14, 22, 5, tzinfo=PDT),
                  path="/lib/originals/1/IMG_0001.HEIC", original_filename="IMG_0001.HEIC",
                  location=(37.775, -122.4194), place=FakePlace("San Francisco"),
                  live_photo=True, favorite=True,
                  labels=["Beach", "Sky", "Ocean"], persons=["Sam", "_UNKNOWN_"]),
        FakePhoto("paris", datetime(2023, 7, 4, 9, 0, 0, tzinfo=CET),
                  labels=["Tower"], persons=["Sam", "Alex"]),
        FakePhoto("clip", datetime(2023, 7, 5, 18, 30, 0, tzinfo=PDT),
                  ismovie=True, original_filename="IMG_0003.MOV", width=1920, height=1080),
        FakePhoto("not_downloaded", datetime(2016, 8, 1, 12, 0, 0, tzinfo=PDT), path=None,
                  shared=True, screenshot=True),
        FakePhoto("trashed", datetime(2020, 1, 1, tzinfo=PDT), intrash=True),
    ]


# --- Readable output ---------------------------------------------------------
def _fmt(value, width):
    text = "None" if value is None else str(value)
    return text if len(text) <= width else text[: width - 1] + "…"


RESULT_TEXT = {True: "PASS", False: "FAIL", None: "INFO"}  # None = reported, not checked


def print_table(title, checks):
    """checks: list of (measure, expected, actual, passed)."""
    w_name = max([len("measure")] + [len(c[0]) for c in checks])
    w_val = 26
    out = sys.stderr  # unittest writes its own output to stderr; keep them together
    print(f"\n{title}", file=out)
    print(f"  {'measure':<{w_name}}  {'expected':<{w_val}}  {'actual':<{w_val}}  result", file=out)
    print(f"  {'─' * w_name}  {'─' * w_val}  {'─' * w_val}  ──────", file=out)
    for name, expected, actual, passed in checks:
        print(f"  {name:<{w_name}}  {_fmt(expected, w_val):<{w_val}}  "
              f"{_fmt(actual, w_val):<{w_val}}  {RESULT_TEXT[passed]}", file=out)


class IndexPhotosTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "memories.db"
        self.library = sample_library()
        self.expected_rows = 4  # everything except the trashed one
        self.checks = []

    def tearDown(self):
        # Printed even when a check fails, so you see which value was wrong.
        # Pass -q to unittest to hide the tables.
        if self.checks and "-q" not in sys.argv:
            print_table(self._testMethodName, self.checks)
        self._tmp.cleanup()

    def check(self, measure, actual, expected, places=None):
        """Record one measured value, then assert it. places=N compares floats
        to N decimal places."""
        if places is not None and actual is not None and expected is not None:
            passed = math.isclose(actual, expected, abs_tol=10 ** -places)
        else:
            passed = actual == expected
        self.checks.append((measure, expected, actual, passed))
        if not passed:
            self.fail(f"{measure}: expected {expected!r}, got {actual!r}")

    # Helpers: read the database the way later steps will.
    def index(self, photos=None):
        return index_photos.index_library(
            self.library if photos is None else photos, self.db, verbose=False)

    def connect(self):
        conn = sqlite3.connect(self.db)
        conn.row_factory = sqlite3.Row  # rows behave like dicts: row["taken_at"]
        self.addCleanup(conn.close)
        return conn

    def count(self, table="photos"):
        return self.connect().execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def row(self, uuid):
        return self.connect().execute("SELECT * FROM photos WHERE uuid = ?", (uuid,)).fetchone()

    def labels(self, uuid):
        return sorted(r[0] for r in self.connect().execute(
            "SELECT label FROM photo_labels WHERE uuid = ?", (uuid,)))

    def persons(self, uuid):
        return sorted(r[0] for r in self.connect().execute(
            "SELECT person FROM photo_persons WHERE uuid = ?", (uuid,)))

    # --- Requested tests ----------------------------------------------------
    def test_connection_reads_data_from_file(self):
        """Open the .db file with a fresh connection and read a row back."""
        self.index()
        self.check("db file exists", self.db.exists(), True)

        row = self.row("beach")
        self.check("row found", row is not None, True)
        self.check("media_type", row["media_type"], "image")
        self.check("taken_at", row["taken_at"], "2019-03-03T14:22:05")
        self.check("tz_offset", row["tz_offset"], "-07:00")
        self.check("year", row["year"], 2019)
        self.check("lat", row["lat"], 37.775, places=4)
        self.check("lon", row["lon"], -122.4194, places=4)
        self.check("place", row["place"], "San Francisco")
        self.check("path", row["path"], "/lib/originals/1/IMG_0001.HEIC")
        self.check("original_filename", row["original_filename"], "IMG_0001.HEIC")
        self.check("width x height", (row["width"], row["height"]), (4032, 3024))
        self.check("is_live_photo", row["is_live_photo"], 1)
        self.check("is_favorite", row["is_favorite"], 1)
        self.check("is_missing", row["is_missing"], 0)

    def test_row_count_matches_library(self):
        """One row per library item; Recently Deleted is excluded."""
        counts = self.index()
        self.check("rows in photos", self.count(), self.expected_rows)
        self.check("reported added", counts["added"], self.expected_rows)
        self.check("skipped (trash)", counts["skipped_trash"], 1)
        self.check("trashed row absent", self.row("trashed"), None)

    # --- Edge cases -----------------------------------------------------------
    def test_local_time_and_offset_kept_separately(self):
        """Decision 1: wall-clock time where it was taken, offset alongside."""
        self.index()
        row = self.row("paris")
        self.check("taken_at (9am Paris)", row["taken_at"], "2023-07-04T09:00:00")
        self.check("tz_offset", row["tz_offset"], "+01:00")

    def test_video_row(self):
        self.index()
        row = self.row("clip")
        self.check("media_type", row["media_type"], "video")
        self.check("width x height", (row["width"], row["height"]), (1920, 1080))

    def test_missing_original_is_kept_and_flagged(self):
        counts = self.index()
        row = self.row("not_downloaded")
        self.check("path", row["path"], None)
        self.check("is_missing", row["is_missing"], 1)
        self.check("reported missing", counts["missing"], 1)

    def test_no_location_is_null(self):
        self.index()
        row = self.row("clip")
        self.check("lat", row["lat"], None)
        self.check("lon", row["lon"], None)
        self.check("place", row["place"], None)

    def test_labels_and_named_persons_stored(self):
        self.index()
        self.check("labels (beach)", self.labels("beach"), ["Beach", "Ocean", "Sky"])
        self.check("persons (beach, _UNKNOWN_ dropped)", self.persons("beach"), ["Sam"])
        with_sam = self.connect().execute(
            "SELECT COUNT(*) FROM photo_persons WHERE person = 'Sam'").fetchone()[0]
        self.check("photos with Sam", with_sam, 2)

    def test_rerun_is_idempotent(self):
        self.index()
        counts = self.index()
        self.check("added on 2nd run", counts["added"], 0)
        self.check("updated on 2nd run", counts["updated"], self.expected_rows)
        self.check("rows in photos", self.count(), self.expected_rows)
        self.check("rows in photo_labels", self.count("photo_labels"), 4)
        self.check("rows in photo_persons", self.count("photo_persons"), 3)

    def test_changes_in_photos_are_picked_up(self):
        """Naming a face or downloading the original shows up on the next run."""
        self.index()
        self.library[0].persons = ["Sam", "Jordan"]
        self.library[0].labels = ["Beach"]
        self.library[3].path = "/lib/originals/4/IMG_0004.HEIC"
        self.index()
        self.check("persons (beach)", self.persons("beach"), ["Jordan", "Sam"])
        self.check("labels (beach)", self.labels("beach"), ["Beach"])
        self.check("is_missing after download", self.row("not_downloaded")["is_missing"], 0)

    def test_deleted_from_library_is_removed(self):
        self.index()
        counts = self.index([p for p in self.library if p.uuid != "beach"])
        self.check("reported removed", counts["removed"], 1)
        self.check("beach row", self.row("beach"), None)
        self.check("rows in photos", self.count(), self.expected_rows - 1)
        self.check("labels cascaded", self.labels("beach"), [])
        self.check("persons cascaded", self.persons("beach"), [])

    def test_date_range_query_sorts_as_time(self):
        """Decision 1: ISO TEXT dates sort and range-query correctly."""
        self.index()
        dates = [r[0] for r in self.connect().execute(
            "SELECT taken_at FROM photos ORDER BY taken_at")]
        self.check("ORDER BY is chronological", dates == sorted(dates), True)
        self.check("earliest", dates[0], "2016-08-01T12:00:00")
        self.check("latest", dates[-1], "2023-07-05T18:30:00")
        july = self.connect().execute(
            "SELECT COUNT(*) FROM photos WHERE taken_at BETWEEN '2023-07-01' AND '2023-07-31'"
        ).fetchone()[0]
        self.check("photos in July 2023", july, 2)

    def test_flags_stored(self):
        """Flags used to filter later steps, e.g. screenshots out of SCAN."""
        self.index()
        row = self.row("not_downloaded")
        self.check("is_screenshot", row["is_screenshot"], 1)
        self.check("is_shared", row["is_shared"], 1)
        self.check("is_syndicated", row["is_syndicated"], 0)
        self.check("is_burst (attr absent -> 0)", row["is_burst"], 0)
        self.check("screenshots in library", self.connect().execute(
            "SELECT COUNT(*) FROM photos WHERE is_screenshot = 1").fetchone()[0], 1)

    def test_old_database_is_migrated(self):
        """A memories.db created before the flag columns existed gets them added."""
        conn = sqlite3.connect(self.db)
        conn.execute("CREATE TABLE photos (uuid TEXT PRIMARY KEY, path TEXT, "
                     "original_filename TEXT, media_type TEXT NOT NULL, taken_at TEXT NOT NULL, "
                     "tz_offset TEXT, year INTEGER NOT NULL, lat REAL, lon REAL, place TEXT, "
                     "width INTEGER, height INTEGER, is_live_photo INTEGER NOT NULL DEFAULT 0, "
                     "is_favorite INTEGER NOT NULL DEFAULT 0, is_missing INTEGER NOT NULL DEFAULT 0)")
        conn.commit()
        conn.close()
        self.index()
        cols = {r[1] for r in self.connect().execute("PRAGMA table_info(photos)")}
        self.check("is_screenshot column added", "is_screenshot" in cols, True)
        self.check("is_syndicated column added", "is_syndicated" in cols, True)
        self.check("rows in photos", self.count(), self.expected_rows)

    def test_format_offset(self):
        f = index_photos.format_offset
        self.check("-7h", f(timedelta(hours=-7)), "-07:00")
        self.check("+5h30m", f(timedelta(hours=5, minutes=30)), "+05:30")
        self.check("0", f(timedelta(0)), "+00:00")
        self.check("None", f(None), None)


if __name__ == "__main__":
    unittest.main()
