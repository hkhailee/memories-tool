# Memories

A personal, local-only tool that sorts my photo library into categories and, later, lets me chat about what I was doing on a given day. Nothing leaves the Mac.

## One-time setup

```
cd ~/Desktop/memories
python3 -m venv .venv
source .venv/bin/activate
pip install osxphotos pillow pillow-heif torch torchvision transformers numpy
```

- In **Photos > Settings > iCloud**, turn on **Download Originals to this Mac**.
- Steps marked **[FDA]** need **Full Disk Access** for the app you run them from (System Settings > Privacy & Security > Full Disk Access, using plain Terminal is best). Quit and reopen the app after changing it, and turn it back off when you're done.

Every command below runs from `memories-coding/` with the venv active:

```
cd ~/Desktop/memories/memories-coding
source ../.venv/bin/activate
```

## Step 1: Index the Photos library [FDA]

```
python index_photos.py --db memories.db
```

Reads the Photos library in place (read-only) and writes `memories.db`. Safe to re-run any time: it adds, updates and removes rows to match Photos.

## Step 2: Group photos into categories

```
python cluster_photos.py features               # [FDA] DINOv2 features, ~20-40 min, resumable
python cluster_photos.py sweep                  # compare settings (k x entropy weight), saves nothing
python cluster_photos.py cluster --k 40 --entropy-weight 2   # SCAN clustering with the best setting
python cluster_photos.py evaluate               # score vs Apple's labels
python cluster_photos.py autoname               # name clusters from Apple's labels
python cluster_photos.py review                 # [FDA] writes review.html
open review.html
python cluster_photos.py name 3 "Hiking"        # name a cluster
python cluster_photos.py browse --min-confidence 0.5   # browse/2023/03 Hiking/...; unsure photos in "zz unsure"
open browse
```

- The first `features` run downloads the DINOv2 model once (~350 MB). After that it works offline.
- Videos, screenshots, photos not yet downloaded, and "Shared with You" photos are skipped. Change this in `SELECT_SQL` in `cluster_photos.py`.
- Re-running `cluster` replaces the clusters and clears their names; run `autoname` again after.
- `--entropy-weight` controls how hard SCAN pushes clusters to equal sizes. SCAN's paper used 5, which splits big themes (people) and lumps small ones together; 2 is the default here. `sweep` and `evaluate` score settings against Apple's own labels (NMI and purity: higher is better) so you can compare them with numbers.
- `autoname` names unnamed clusters from their most distinctive Apple labels; your own `name`s are kept unless you pass `--overwrite`.
- `browse` makes folders of **shortcuts (symlinks)** to the originals inside the Photos library: no copies, almost no disk space, Photos untouched. Use `--by cluster` for category folders first. Re-run it after naming clusters. Deleting the `browse` folder never deletes photos.

## Tests

```
python -m unittest test_index_photos            # step 1 logic, fake photos
python -m unittest test_cluster_photos          # step 2 logic, synthetic data
python -m unittest test_real_library            # [FDA] sanity checks on the real library
```

Add `-q` to hide the result tables. Leave off `.py` when using `-m unittest`.

## Files

| File | What it is |
|---|---|
| `index_photos.py` | Step 1: Photos library → `memories.db` |
| `cluster_photos.py` | Step 2: features, SCAN clustering, review page, naming |
| `memories.db` | SQLite index: `photos`, `photo_labels`, `photo_persons`, `clusters`, `photo_clusters` |
| `features.npz` | DINOv2 features, one 768-number vector per photo |
| `review.html` | Sample photos per cluster, for naming |
| `browse/` | Year / category folders of shortcuts to the originals |

## Private data

`memories.db`, `features.npz` and `review.html` contain faces, names and places. Keep them out of any public git repo. If iCloud "Desktop & Documents" is on, they sync to iCloud because this folder is on the Desktop.

## Troubleshooting

- **"Could not get path to photo library database"**: the app needs Full Disk Access. Grant it, then restart the app.
- **`can't open file .../unittest`**: use `python -m unittest ...`, with `-m`.
- **Files land in the wrong folder**: check `pwd` and run commands from `memories-coding/`.
- **"originals aren't on this Mac yet"**: let Photos finish downloading originals, then re-run step 1.
