"""
Sanity checks against your REAL Photos library.

test_index_photos.py checks the logic with fake photos and exact expected
values. Real data has no answer key, so this file checks things that must be
true of any correct index instead: counts match the library, every date is
present and plausible, coordinates are in range, every path points to a real
file. It also prints a few random photos so you can spot-check them in the
Photos app.

It only READS the library. The index is written to a temporary database that
is deleted afterwards, so your memories.db is untouched.

Needs osxphotos (pip install osxphotos) and a Mac. Run from this folder:
    python -m unittest test_real_library
Loading the library takes roughly 10-60 seconds.
"""

import os
import random
import sqlite3
import sys
import tempfile
import unittest
import warnings
from datetime import date
from pathlib import Path

import index_photos
from test_index_photos import print_table  # same table format as the unit tests

try:
    import osxphotos  # noqa: F401  (only checking that it's installed)
    HAVE_OSXPHOTOS = sys.platform == "darwin"
except ImportError:
    HAVE_OSXPHOTOS = False

FIRST_YEAR = 2014  # your library starts here; earlier dates are suspicious
SPOT_CHECK_COUNT = 5


@unittest.skipUnless(HAVE_OSXPHOTOS, "needs osxphotos on macOS")
class RealLibraryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # osxphotos leaves some SQLite connections open; that's harmless but
        # noisy under unittest, which shows ResourceWarnings by default.
        warnings.simplefilter("ignore", ResourceWarning)
        # Load and index once; every test below reads the same database.
        cls._tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls._tmp.name) / "real.db"
        cls.photos = [p for p in index_photos.load_library() if not p.intrash]
        cls.counts = index_photos.index_library(cls.photos, cls.db, verbose=False)
        cls.conn = sqlite3.connect(cls.db)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()
        cls._tmp.cleanup()

    def setUp(self):
        self.checks = []

    def tearDown(self):
        if self.checks and "-q" not in sys.argv:
            print_table(self._testMethodName, self.checks)

    # check() asserts; info() only reports (shown as INFO in the table).
    def check(self, measure, actual, expected):
        passed = actual == expected
        self.checks.append((measure, expected, actual, passed))
        if not passed:
            self.fail(f"{measure}: expected {expected!r}, got {actual!r}")

    def info(self, measure, value):
        self.checks.append((measure, "", value, None))

    def scalar(self, sql, *params):
        return self.conn.execute(sql, params).fetchone()[0]

    # --- Checks ---------------------------------------------------------------
    def test_counts_match_library(self):
        lib_images = sum(not p.ismovie for p in self.photos)
        lib_videos = sum(bool(p.ismovie) for p in self.photos)
        self.check("rows = library items", self.scalar("SELECT COUNT(*) FROM photos"),
                   len(self.photos))
        self.check("images", self.scalar(
            "SELECT COUNT(*) FROM photos WHERE media_type='image'"), lib_images)
        self.check("videos", self.scalar(
            "SELECT COUNT(*) FROM photos WHERE media_type='video'"), lib_videos)
        self.info("live photos", self.scalar("SELECT SUM(is_live_photo) FROM photos"))
        self.info("favorites", self.scalar("SELECT SUM(is_favorite) FROM photos"))
        for col in index_photos.FLAG_COLUMNS:
            self.info(col, self.scalar(f"SELECT SUM({col}) FROM photos"))

    def test_originals_are_on_disk(self):
        paths = [r[0] for r in self.conn.execute(
            "SELECT path FROM photos WHERE path IS NOT NULL")]
        broken = [p for p in paths if not os.path.exists(p)]
        self.info("paths checked", len(paths))
        for media_type, n in self.conn.execute(
                "SELECT media_type, COUNT(*) FROM photos WHERE is_missing = 1 GROUP BY media_type"):
            self.info(f"  missing {media_type}s", n)
        self.info("  missing + shared album", self.scalar(
            "SELECT COUNT(*) FROM photos WHERE is_missing = 1 AND is_shared = 1"))
        self.info("  missing + Shared with You", self.scalar(
            "SELECT COUNT(*) FROM photos WHERE is_missing = 1 AND is_syndicated = 1"))
        self.check("paths that don't exist", len(broken), 0)
        self.check("originals not downloaded", self.counts["missing"], 0)

    def test_dates_are_present_and_plausible(self):
        self.check("rows with no taken_at", self.scalar(
            "SELECT COUNT(*) FROM photos WHERE taken_at IS NULL OR taken_at = ''"), 0)
        self.check("dates in the future", self.scalar(
            "SELECT COUNT(*) FROM photos WHERE taken_at > ?", date.today().isoformat() + "T23:59:59"), 0)
        before = self.scalar("SELECT COUNT(*) FROM photos WHERE year < ?", FIRST_YEAR)
        self.info(f"dated before {FIRST_YEAR} (check these)", before)
        self.info("earliest", self.scalar("SELECT MIN(taken_at) FROM photos"))
        self.info("latest", self.scalar("SELECT MAX(taken_at) FROM photos"))
        self.info("with tz_offset", self.scalar(
            "SELECT COUNT(*) FROM photos WHERE tz_offset IS NOT NULL"))

    def test_photos_per_year(self):
        for year, n in self.conn.execute(
                "SELECT year, COUNT(*) FROM photos GROUP BY year ORDER BY year"):
            self.info(str(year), n)
        self.check("rows with no year", self.scalar("SELECT COUNT(*) FROM photos WHERE year IS NULL"), 0)

    def test_locations_in_range(self):
        self.check("invalid lat/lon", self.scalar(
            "SELECT COUNT(*) FROM photos WHERE lat NOT BETWEEN -90 AND 90 "
            "OR lon NOT BETWEEN -180 AND 180"), 0)
        self.info("with GPS", self.scalar("SELECT COUNT(*) FROM photos WHERE lat IS NOT NULL"))
        self.info("with place name", self.scalar(
            "SELECT COUNT(*) FROM photos WHERE place IS NOT NULL"))

    def test_labels_and_people(self):
        self.info("label rows", self.scalar("SELECT COUNT(*) FROM photo_labels"))
        self.info("distinct labels", self.scalar("SELECT COUNT(DISTINCT label) FROM photo_labels"))
        for label, n in self.conn.execute(
                "SELECT label, COUNT(*) n FROM photo_labels GROUP BY label ORDER BY n DESC LIMIT 5"):
            self.info(f"  top label: {label}", n)
        for person, n in self.conn.execute(
                "SELECT person, COUNT(*) n FROM photo_persons GROUP BY person ORDER BY n DESC LIMIT 5"):
            self.info(f"  top person: {person}", n)
        self.check("orphan label rows", self.scalar(
            "SELECT COUNT(*) FROM photo_labels WHERE uuid NOT IN (SELECT uuid FROM photos)"), 0)

    def test_spot_check_random_photos(self):
        """Look these up in Photos (search the filename) and compare by eye."""
        rows = self.conn.execute(
            "SELECT original_filename, taken_at, tz_offset, place FROM photos").fetchall()
        for name, taken, tz, place in random.sample(rows, min(SPOT_CHECK_COUNT, len(rows))):
            self.info(name, f"{taken} {tz or ''}  {place or '(no place)'}")
        self.check("sampled", min(SPOT_CHECK_COUNT, len(rows)) > 0, True)


if __name__ == "__main__":
    unittest.main()
