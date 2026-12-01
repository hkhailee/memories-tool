"""
Step 1: index the Apple Photos library into SQLite, without copying any photos.

Reads your Photos library through osxphotos's PhotosDB (read-only) and keeps
one row per photo/video in a `photos` table, plus `photo_labels` (Apple's scene
labels) and `photo_persons` (named people). Later steps open the original
files through the `path` column. See design document, decision 4.

Safe to re-run: every run brings the database in line with the library.
New photos are added, changed ones are updated, and ones you deleted from
Photos are removed.

Setup (once):
    python3 -m venv .venv
    source .venv/bin/activate
    pip install osxphotos

In Photos > Settings > iCloud, keep "Download Originals to this Mac" on.
With "Optimize Mac Storage", originals aren't on disk and `path` is empty.
The first run may ask to let Terminal access Photos; allow it. If you get a
permission error, add Terminal under System Settings > Privacy & Security >
Full Disk Access.

Run:
    python index_photos.py --db memories.db
    python index_photos.py --library "/path/to/Other.photoslibrary" --db memories.db
"""

# --- Imports -----------------------------------------------------------------
# Standard library: ships with Python, nothing to install.
import argparse
import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

# osxphotos (pip package "osxphotos", import name "osxphotos": they match) is
# imported inside load_library() rather than here. That keeps this module
# importable without it, so the unit tests can run on fake photos alone.


# Design decisions 1 and 2: SQLite storage, dates as ISO 8601 TEXT.
SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    uuid              TEXT PRIMARY KEY,  -- Photos' own id; stable across edits
    path              TEXT,              -- original file inside the library; NULL if not downloaded
    original_filename TEXT,              -- e.g. IMG_1234.HEIC
    media_type        TEXT NOT NULL,     -- 'image' or 'video'
    taken_at          TEXT NOT NULL,     -- ISO 8601, local wall-clock time where it was taken
    tz_offset         TEXT,              -- UTC offset there, e.g. '-07:00'
    year              INTEGER NOT NULL,
    lat               REAL,
    lon               REAL,
    place             TEXT,              -- Photos' place name, e.g. 'Golden Gate Park, San Francisco'
    width             INTEGER,
    height            INTEGER,
    is_live_photo     INTEGER NOT NULL DEFAULT 0,
    is_favorite       INTEGER NOT NULL DEFAULT 0,
    is_missing        INTEGER NOT NULL DEFAULT 0, -- 1 = original not on this Mac
    -- Flags for filtering later steps (e.g. keep screenshots out of SCAN):
    is_screenshot     INTEGER NOT NULL DEFAULT 0,
    is_screen_recording INTEGER NOT NULL DEFAULT 0,
    is_selfie         INTEGER NOT NULL DEFAULT 0,
    is_burst          INTEGER NOT NULL DEFAULT 0,  -- one frame of a burst; near-duplicates
    is_hidden         INTEGER NOT NULL DEFAULT 0,  -- in Photos' Hidden album
    is_shared         INTEGER NOT NULL DEFAULT 0,  -- from a shared iCloud album
    is_syndicated     INTEGER NOT NULL DEFAULT 0   -- "Shared with You" (Messages etc.)
);
CREATE INDEX IF NOT EXISTS idx_photos_taken_at ON photos(taken_at);

-- One row per (photo, label) / (photo, person), so queries like
-- "all photos with Sam" or "all photos labeled Beach" are a simple join.
CREATE TABLE IF NOT EXISTS photo_labels (
    uuid  TEXT NOT NULL REFERENCES photos(uuid) ON DELETE CASCADE,
    label TEXT NOT NULL,
    PRIMARY KEY (uuid, label)
);
CREATE TABLE IF NOT EXISTS photo_persons (
    uuid   TEXT NOT NULL REFERENCES photos(uuid) ON DELETE CASCADE,
    person TEXT NOT NULL,
    PRIMARY KEY (uuid, person)
);
"""

DEFAULT_LIBRARY = Path.home() / "Pictures" / "Photos Library.photoslibrary"
UNKNOWN_PERSON = "_UNKNOWN_"  # osxphotos's name for a detected but unnamed face

# column name -> PhotoInfo attribute. Read with getattr(..., False) so older
# osxphotos versions (or fake photos in tests) without an attribute still work.
FLAG_COLUMNS = {
    "is_screenshot": "screenshot",
    "is_screen_recording": "screen_recording",
    "is_selfie": "selfie",
    "is_burst": "burst",
    "is_hidden": "hidden",
    "is_shared": "shared",
    "is_syndicated": "syndicated",
}


# --- Helpers -----------------------------------------------------------------
def format_offset(offset: timedelta | None) -> str | None:
    """timedelta(hours=-7) -> '-07:00'."""
    if offset is None:
        return None
    total_minutes = int(offset.total_seconds() // 60)
    sign = "-" if total_minutes < 0 else "+"
    hours, minutes = divmod(abs(total_minutes), 60)
    return f"{sign}{hours:02d}:{minutes:02d}"


def photo_to_row(p) -> dict:
    """Turn one osxphotos PhotoInfo (or anything with the same attributes)
    into a dict matching the photos table."""
    date: datetime = p.date  # timezone-aware, in the zone where it was taken
    lat, lon = p.location if p.location else (None, None)
    place = p.place.name if getattr(p, "place", None) else None
    return {
        "uuid": p.uuid,
        "path": p.path,
        "original_filename": p.original_filename,
        "media_type": "video" if p.ismovie else "image",
        # Decision 1: store the local wall-clock time, offset kept separately.
        "taken_at": date.replace(tzinfo=None).isoformat(timespec="seconds"),
        "tz_offset": format_offset(date.utcoffset()),
        "year": date.year,
        "lat": lat,
        "lon": lon,
        "place": place,
        "width": p.width,
        "height": p.height,
        "is_live_photo": int(bool(p.live_photo)),
        "is_favorite": int(bool(p.favorite)),
        "is_missing": int(p.path is None),
        **{col: int(bool(getattr(p, attr, False))) for col, attr in FLAG_COLUMNS.items()},
    }


def migrate(conn: sqlite3.Connection) -> None:
    """Add columns introduced after a database was first created.
    CREATE TABLE IF NOT EXISTS never changes an existing table, so without this
    an older memories.db would be missing the new flag columns."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(photos)")}
    for col in FLAG_COLUMNS:
        if col not in existing:
            conn.execute(f"ALTER TABLE photos ADD COLUMN {col} INTEGER NOT NULL DEFAULT 0")


def load_library(library_path: Path | None = None) -> list:
    """Open the Photos library read-only and return its photos and videos.
    With no path, osxphotos finds your System Photo Library itself."""
    import osxphotos  # see the note at the top of the file
    from osxphotos.utils import get_last_library_path

    if library_path is None and os.environ.get("MEMORIES_PHOTOS_LIBRARY"):
        library_path = Path(os.environ["MEMORIES_PHOTOS_LIBRARY"])
    if library_path is None:
        # osxphotos finds the library through a Photos settings file that macOS
        # protects. Without Full Disk Access that lookup fails, so fall back to
        # the default library location.
        if get_last_library_path() is None and DEFAULT_LIBRARY.exists():
            library_path = DEFAULT_LIBRARY
    try:
        db = osxphotos.PhotosDB(dbfile=str(library_path.expanduser()) if library_path else None)
    except (FileNotFoundError, PermissionError) as e:
        raise SystemExit(
            f"Couldn't open the Photos library ({e}).\n"
            "Give the app you're running this from (Terminal, iTerm or VS Code) Full Disk Access:\n"
            "  System Settings > Privacy & Security > Full Disk Access, then quit and reopen that app.\n"
            "Or pass the library explicitly: --library \"~/Pictures/Photos Library.photoslibrary\""
        ) from e
    print(f"Reading library: {db.library_path}")
    return db.photos(images=True, movies=True)


# --- Main --------------------------------------------------------------------
def index_library(photos: Iterable, db_path: Path, verbose: bool = True) -> dict:
    """Make db_path match the given photos. Returns run counts."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")  # needed for ON DELETE CASCADE
    conn.executescript(SCHEMA)
    migrate(conn)

    before = {row[0] for row in conn.execute("SELECT uuid FROM photos")}
    counts = {"added": 0, "updated": 0, "removed": 0, "missing": 0, "skipped_trash": 0}
    seen: set[str] = set()

    for p in photos:
        if getattr(p, "intrash", False):  # in Recently Deleted
            counts["skipped_trash"] += 1
            continue
        row = photo_to_row(p)
        seen.add(row["uuid"])
        counts["missing"] += row["is_missing"]
        counts["updated" if row["uuid"] in before else "added"] += 1

        columns = ", ".join(row)
        placeholders = ", ".join("?" for _ in row)
        updates = ", ".join(f"{c} = excluded.{c}" for c in row if c != "uuid")
        conn.execute(
            f"INSERT INTO photos ({columns}) VALUES ({placeholders}) "
            f"ON CONFLICT(uuid) DO UPDATE SET {updates}",
            tuple(row.values()),
        )

        # Labels and people can change (you name a face, Photos re-analyzes),
        # so replace this photo's set each run rather than merging.
        conn.execute("DELETE FROM photo_labels WHERE uuid = ?", (row["uuid"],))
        conn.executemany("INSERT OR IGNORE INTO photo_labels VALUES (?, ?)",
                         [(row["uuid"], label) for label in (p.labels or [])])
        conn.execute("DELETE FROM photo_persons WHERE uuid = ?", (row["uuid"],))
        conn.executemany("INSERT OR IGNORE INTO photo_persons VALUES (?, ?)",
                         [(row["uuid"], name) for name in (p.persons or [])
                          if name != UNKNOWN_PERSON])

    # Anything in the database but no longer in the library was deleted in
    # Photos. Its labels and persons go with it via ON DELETE CASCADE.
    gone = before - seen
    conn.executemany("DELETE FROM photos WHERE uuid = ?", [(u,) for u in gone])
    counts["removed"] = len(gone)

    conn.commit()
    conn.close()
    if verbose:
        print(f"Done. {counts['added']} added, {counts['updated']} updated, "
              f"{counts['removed']} removed.")
        if counts["missing"]:
            print(f"Warning: {counts['missing']} originals aren't on this Mac yet. "
                  f"Turn on 'Download Originals to this Mac' in Photos and re-run.")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index the Apple Photos library into SQLite.")
    parser.add_argument("--library", type=Path, default=None,
                        help="Path to a .photoslibrary (default: your System Photo Library)")
    parser.add_argument("--db", type=Path, default=Path("memories.db"))
    args = parser.parse_args()
    index_library(load_library(args.library), args.db.expanduser())
