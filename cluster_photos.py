"""
Step 2: sort photos into categories with DINOv2 features + SCAN clustering.

Four subcommands, run in order:

    python cluster_photos.py features            # DINOv2 features for each photo (20-40 min)
    python cluster_photos.py cluster --k 25      # SCAN clustering on those features (minutes)
    python cluster_photos.py review              # writes review.html: sample photos per cluster
    python cluster_photos.py autoname            # name clusters from Apple's labels
    python cluster_photos.py name 3 "Hiking"     # give cluster 3 a name
    python cluster_photos.py browse              # browse/2023/03 Hiking/... shortcuts, no copies
    python cluster_photos.py evaluate            # score the clustering against Apple's labels
    python cluster_photos.py sweep               # compare k / entropy-weight settings

`features` and `review` read the photo files inside your Photos library, so the
app you run them from needs Full Disk Access while they run. `cluster` and
`name` only touch memories.db and features.npz.

Setup (once, in the same venv as step 1):
    pip install torch torchvision transformers numpy

How this follows SCAN (Van Gansbeke et al., "SCAN: Learning to Classify Images
without Labels", ECCV 2020, github.com/wvangansbeke/Unsupervised-Classification):
  1. Pretext features. SCAN trains SimCLR itself; we use frozen DINOv2 features
     instead (design document, decision 5).
  2. Mine each photo's nearest neighbors in feature space (SCAN step 2a).
  3. Train cluster heads with the SCAN loss, so a photo and its neighbors get
     the same cluster while all clusters stay in use (SCAN step 2b). Like
     SCAN's `update_cluster_head_only` option, only the head is trained.
     Several heads train at once and the one with the lowest loss wins, as in
     the original code.
  SCAN's self-labeling step is skipped for now: it needs augmented images,
  and our features are frozen. 

Privacy: nothing is uploaded. The only network access is a one-time download
of the DINOv2 weights from Hugging Face. See the security notes in thedesign document.
"""

# --- Imports -----------------------------------------------------------------
import argparse
import base64
from contextlib import closing
import io
import os
import sqlite3
from collections import Counter
from pathlib import Path

# Hugging Face: never send usage telemetry. Set before importing transformers.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np                    # pip "numpy"  -> import "numpy"
import torch                          # pip "torch"  -> import "torch"
import torch.nn as nn
import torch.nn.functional as F

# transformers, PIL and pillow_heif are imported inside the functions that need
# them, so the unit tests can run without downloading a model or reading photos.


DEFAULT_MODEL = "facebook/dinov2-base"   # ViT-B/14, 768-dim features, ~350 MB
EPS = 1e-8

# Which photos to cluster. Edit here to change the selection.
SELECT_SQL = """
SELECT uuid, path FROM photos
WHERE media_type = 'image'
  AND is_missing = 0 AND path IS NOT NULL
  AND is_screenshot = 0      -- screenshots/documents would take over clusters
  AND is_hidden = 0
  AND is_syndicated = 0      -- "Shared with You": other people's photos
ORDER BY taken_at
"""

CLUSTER_SCHEMA = """
CREATE TABLE IF NOT EXISTS clusters (
    cluster_id INTEGER PRIMARY KEY,   -- 0 = largest cluster
    name       TEXT,                  -- set with: cluster_photos.py name ID "Name"
    size       INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS photo_clusters (
    uuid       TEXT PRIMARY KEY REFERENCES photos(uuid) ON DELETE CASCADE,
    cluster_id INTEGER NOT NULL REFERENCES clusters(cluster_id),
    confidence REAL NOT NULL          -- softmax probability of the chosen cluster
);
CREATE INDEX IF NOT EXISTS idx_photo_clusters_cluster ON photo_clusters(cluster_id);
"""


def pick_device() -> str:
    """Apple Silicon GPU ('mps') if available, else CUDA, else CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def select_photos(db_path: Path) -> list[tuple[str, str]]:
    # closing(): sqlite3's own "with" only commits; it doesn't close the file.
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(SELECT_SQL).fetchall()


# --- Features (pretext stage) ------------------------------------------------
def load_image(path: str):
    """Open any photo (incl. HEIC), apply its rotation, return an RGB image."""
    from PIL import Image, ImageOps
    from pillow_heif import register_heif_opener
    register_heif_opener()
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def make_dinov2_embedder(model_name: str = DEFAULT_MODEL, device: str | None = None):
    """Return a function: list of PIL images -> (n, 768) float32 numpy array."""
    from transformers import AutoImageProcessor, AutoModel

    device = device or pick_device()

    def load(local_only: bool):
        # use_safetensors: refuse pickle-format weights, which can run code.
        processor = AutoImageProcessor.from_pretrained(model_name, local_files_only=local_only)
        model = AutoModel.from_pretrained(model_name, local_files_only=local_only,
                                          use_safetensors=True)
        return processor, model

    try:
        processor, model = load(local_only=True)   # cached: no network at all
    except OSError:
        print(f"Downloading {model_name} once from Hugging Face (~350 MB)...")
        processor, model = load(local_only=False)
    model = model.to(device).eval()
    print(f"Model {model_name} on {device}")

    def embed(images) -> np.ndarray:
        inputs = processor(images=images, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = model(**inputs)
        # pooler_output = the layer-normed [CLS] token: one vector per image.
        return out.pooler_output.float().cpu().numpy()

    return embed


def save_features(path: Path, uuids: list[str], feats: np.ndarray) -> None:
    """Write atomically (temp file, then rename) so a crash never leaves a
    half-written file. Plain arrays only, no pickle."""
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, uuids=np.array(uuids, dtype=str), feats=feats.astype(np.float32))
    os.replace(tmp, path)


def load_features(path: Path) -> tuple[list[str], np.ndarray]:
    with np.load(path, allow_pickle=False) as data:   # allow_pickle=False: data only
        return [str(u) for u in data["uuids"]], data["feats"]


def extract_features(db_path: Path, out_path: Path, embed_fn, batch_size: int = 16,
                     save_every: int = 20, verbose: bool = True) -> dict:
    """Compute features for every selected photo not already in out_path.
    Resumable: stop it any time and re-run to continue."""
    rows = select_photos(db_path)
    wanted = {u for u, _ in rows}

    done: dict[str, np.ndarray] = {}
    if out_path.exists():
        for u, f in zip(*load_features(out_path)):
            if u in wanted:            # drop photos no longer selected/in library
                done[u] = f
    todo = [(u, p) for u, p in rows if u not in done]
    counts = {"selected": len(rows), "already_done": len(done), "added": 0, "failed": 0}
    if verbose:
        print(f"{len(rows)} photos selected, {len(done)} already have features, "
              f"{len(todo)} to go.")

    def flush():
        if done:
            save_features(out_path, list(done), np.stack(list(done.values())))

    for b, start in enumerate(range(0, len(todo), batch_size), 1):
        batch_uuids, images = [], []
        for uuid, path in todo[start:start + batch_size]:
            try:
                images.append(load_image(path))
                batch_uuids.append(uuid)
            except Exception as e:
                counts["failed"] += 1
                if verbose:
                    print(f"  ! could not open {path}: {e}")
        if images:
            for uuid, vec in zip(batch_uuids, embed_fn(images)):
                done[uuid] = vec
            counts["added"] += len(images)
        if b % save_every == 0:
            flush()
            if verbose:
                print(f"  {counts['already_done'] + counts['added']}/{len(rows)} done")
    flush()
    if verbose:
        print(f"Done. {counts['added']} added, {counts['failed']} failed. Saved {out_path}")
    return counts


# --- SCAN: neighbors + clustering --------------------------------------------
def mine_neighbors(feats: np.ndarray, k: int, chunk: int = 2048) -> np.ndarray:
    """(n, k) indices of each row's k most similar rows (cosine), excluding itself."""
    x = F.normalize(torch.from_numpy(np.asarray(feats, dtype=np.float32)), dim=1)
    out = []
    for start in range(0, len(x), chunk):
        sims = x[start:start + chunk] @ x.T
        rows = torch.arange(start, min(start + chunk, len(x)))
        sims[rows - start, rows] = -float("inf")       # not your own neighbor
        out.append(sims.topk(k, dim=1).indices)
    return torch.cat(out).numpy()


def entropy(probs: torch.Tensor) -> torch.Tensor:
    p = probs.clamp(min=EPS)
    return -(p * p.log()).sum()


def scan_loss(anchor_logits, neighbor_logits, entropy_weight: float = 2.0):
    """The SCAN loss (losses.py in the SCAN repo).
    consistency: a photo and its neighbor should get the same cluster
                 (-log of the dot product of their cluster probabilities);
    entropy:     the average assignment should spread over all clusters,
                 which stops everything collapsing into one cluster.
    Returns (total, consistency, entropy)."""
    anchor_p = F.softmax(anchor_logits, dim=1)
    neighbor_p = F.softmax(neighbor_logits, dim=1)
    similarity = (anchor_p * neighbor_p).sum(dim=1)
    consistency = F.binary_cross_entropy(similarity.clamp(EPS, 1.0), torch.ones_like(similarity))
    ent = entropy(anchor_p.mean(dim=0))
    return consistency - entropy_weight * ent, consistency, ent


class ClusterHeads(nn.Module):
    """num_heads independent linear heads: feature -> k cluster logits."""
    def __init__(self, dim: int, k: int, num_heads: int):
        super().__init__()
        self.heads = nn.ModuleList(nn.Linear(dim, k) for _ in range(num_heads))

    def forward(self, x):
        return [head(x) for head in self.heads]


def train_scan(feats: np.ndarray, neighbors: np.ndarray, k: int, num_heads: int = 10,
               epochs: int = 100, batch_size: int = 256, lr: float = 1e-3,
               entropy_weight: float = 2.0, seed: int = 0, verbose: bool = True):
    """Train SCAN heads on frozen features. Returns (probs (n, k), info dict)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    x = F.normalize(torch.from_numpy(np.asarray(feats, dtype=np.float32)), dim=1)
    nbrs = torch.from_numpy(neighbors)
    n, n_nbrs = nbrs.shape
    model = ClusterHeads(x.shape[1], k, num_heads)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            # one random neighbor per anchor, re-drawn every epoch
            pick = torch.randint(n_nbrs, (len(idx),), generator=gen)
            anchors, nbr = x[idx], x[nbrs[idx, pick]]
            loss = sum(scan_loss(a, b, entropy_weight)[0]
                       for a, b in zip(model(anchors), model(nbr)))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if verbose and (epoch + 1) % 20 == 0:
            print(f"  epoch {epoch + 1}/{epochs}  loss {loss.item() / num_heads:.4f}")

    # Pick the head with the lowest loss over all photos and all their neighbors.
    with torch.no_grad():
        logits = model(x)
        losses = []
        for h in logits:
            total = sum(scan_loss(h, h[nbrs[:, j]], entropy_weight)[0] for j in range(n_nbrs))
            losses.append((total / n_nbrs).item())
        best = int(np.argmin(losses))
        probs = F.softmax(logits[best], dim=1).numpy()
    return probs, {"best_head": best, "head_losses": losses}


def write_clusters(db_path: Path, uuids: list[str], probs: np.ndarray) -> list[int]:
    """Store assignments. Clusters are renumbered by size (0 = largest) and
    empty ones dropped. Replaces any previous clustering. Returns sizes."""
    assign, conf = probs.argmax(axis=1), probs.max(axis=1)
    labels, sizes = np.unique(assign, return_counts=True)
    order = labels[np.argsort(-sizes, kind="stable")]
    remap = {int(old): new for new, old in enumerate(order)}

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(CLUSTER_SCHEMA)
    named = conn.execute("SELECT COUNT(*) FROM clusters WHERE name IS NOT NULL").fetchone()[0]
    if named:
        print(f"Note: replacing a previous clustering; its {named} cluster names are cleared.")
    conn.execute("DELETE FROM photo_clusters")
    conn.execute("DELETE FROM clusters")
    new_sizes = [int(s) for s in sorted(sizes, reverse=True)]
    conn.executemany("INSERT INTO clusters (cluster_id, size) VALUES (?, ?)",
                     list(enumerate(new_sizes)))
    conn.executemany("INSERT INTO photo_clusters VALUES (?, ?, ?)",
                     [(u, remap[int(a)], float(c)) for u, a, c in zip(uuids, assign, conf)])
    conn.commit()
    conn.close()
    return new_sizes


def load_live_features(db_path: Path, features_path: Path):
    """Features for photos that are still in the index."""
    uuids, feats = load_features(features_path)
    with closing(sqlite3.connect(db_path)) as conn:
        live = {r[0] for r in conn.execute("SELECT uuid FROM photos")}
    keep = [i for i, u in enumerate(uuids) if u in live]
    return [uuids[i] for i in keep], feats[keep]


def run_clustering(db_path: Path, features_path: Path, k: int, n_neighbors: int = 20,
                   epochs: int = 100, seed: int = 0, entropy_weight: float = 2.0,
                   verbose: bool = True) -> list[int]:
    uuids, feats = load_live_features(db_path, features_path)
    if verbose:
        print(f"Clustering {len(uuids)} photos into up to {k} clusters "
              f"(entropy weight {entropy_weight})...")
    neighbors = mine_neighbors(feats, n_neighbors)
    probs, info = train_scan(feats, neighbors, k, epochs=epochs, seed=seed,
                             entropy_weight=entropy_weight, verbose=verbose)
    sizes = write_clusters(db_path, uuids, probs)
    if verbose:
        print(f"Done. Best head {info['best_head']}. {len(sizes)} non-empty clusters, "
              f"sizes: {sizes}")
        print_scores(score_clustering(db_path, uuids, probs.argmax(1), probs.max(1)))
    return sizes


# --- Evaluation against Apple's labels ---------------------------------------
# There's no answer key for your photos, but Photos has already tagged most of
# them with scene labels ("Beach", "Dog", "Food"...). They're imperfect, but
# good enough to compare one clustering setting against another.

def reference_labels(db_path: Path, uuids: list[str], min_count: int = 20) -> dict[str, str]:
    """One reference label per photo: its most *specific* Apple label, meaning
    the least common one in the library that still appears on at least
    min_count photos. "Beach" beats "Outdoor"; one-off labels are ignored."""
    with closing(sqlite3.connect(db_path)) as conn:
        freq = dict(conn.execute("SELECT label, COUNT(*) FROM photo_labels GROUP BY label"))
        wanted = set(uuids)
        per_photo: dict[str, list[str]] = {}
        for uuid, label in conn.execute("SELECT uuid, label FROM photo_labels"):
            if uuid in wanted and freq[label] >= min_count:
                per_photo.setdefault(uuid, []).append(label)
    return {u: min(ls, key=lambda l: (freq[l], l)) for u, ls in per_photo.items()}


def nmi(a, b) -> float:
    """Normalized mutual information between two labelings (0 = unrelated,
    1 = identical up to renaming)."""
    _, ai = np.unique(np.asarray(a), return_inverse=True)
    _, bi = np.unique(np.asarray(b), return_inverse=True)
    table = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(table, (ai, bi), 1)
    p = table / table.sum()
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum()
    h = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum()
    denom = h(pa) + h(pb)
    return float(2 * mi / denom) if denom > 0 else 1.0


def score_clustering(db_path: Path, uuids: list[str], assign, conf,
                     min_label_count: int = 20) -> dict:
    """Compare a clustering with Apple's labels. Higher nmi/purity is better."""
    ref = reference_labels(db_path, uuids, min_label_count)
    idx = [i for i, u in enumerate(uuids) if u in ref]
    assign, conf = np.asarray(assign), np.asarray(conf)
    if not idx:  # no Apple labels to compare against
        sizes = np.bincount(assign)
        sizes = sizes[sizes > 0]
        return {"nmi_vs_apple_labels": None, "purity_vs_apple_labels": None,
                "clusters": int(len(sizes)), "smallest": int(sizes.min()),
                "largest": int(sizes.max()), "unsure_share": round(float((conf < 0.5).mean()), 3),
                "photos_with_labels": 0}
    a, r = assign[idx], [ref[uuids[i]] for i in idx]
    by_cluster: dict[int, Counter] = {}
    for c, lab in zip(a, r):
        by_cluster.setdefault(int(c), Counter())[lab] += 1
    purity = sum(cnt.most_common(1)[0][1] for cnt in by_cluster.values()) / max(len(a), 1)
    sizes = np.bincount(assign)
    sizes = sizes[sizes > 0]
    return {"nmi_vs_apple_labels": round(nmi(a, r), 3),
            "purity_vs_apple_labels": round(purity, 3),
            "clusters": int(len(sizes)),
            "smallest": int(sizes.min()), "largest": int(sizes.max()),
            "unsure_share": round(float((conf < 0.5).mean()), 3),
            "photos_with_labels": len(idx)}


def print_scores(scores: dict) -> None:
    for key, value in scores.items():
        print(f"  {key:<24} {value}")


def evaluate_saved(db_path: Path) -> dict:
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute("SELECT uuid, cluster_id, confidence FROM photo_clusters").fetchall()
    if not rows:
        raise SystemExit("No clustering saved yet. Run: python cluster_photos.py cluster")
    uuids, assign, conf = zip(*rows)
    return score_clustering(db_path, list(uuids), assign, conf)


def sweep(db_path: Path, features_path: Path, ks: list[int], weights: list[float],
          n_neighbors: int = 20, epochs: int = 100, seed: int = 0, verbose: bool = True):
    """Try every k x entropy-weight combination and print a comparison table.
    Nothing is saved; run `cluster` afterwards with the setting you like."""
    uuids, feats = load_live_features(db_path, features_path)
    neighbors = mine_neighbors(feats, n_neighbors)
    results = []
    for k in ks:
        for w in weights:
            probs, _ = train_scan(feats, neighbors, k, epochs=epochs, seed=seed,
                                  entropy_weight=w, verbose=False)
            sc = score_clustering(db_path, uuids, probs.argmax(1), probs.max(1))
            results.append({"k": k, "entropy_weight": w, **sc})
            if verbose:
                print(f"  k={k:<3} weight={w:<4} nmi={sc['nmi_vs_apple_labels']} "
                      f"purity={sc['purity_vs_apple_labels']} "
                      f"sizes={sc['smallest']}-{sc['largest']} unsure={sc['unsure_share']:.2f}")
    return results


# --- Review and naming -------------------------------------------------------
def thumbnail_data_uri(path: str, size: int = 200) -> str | None:
    from PIL import Image, ImageOps
    from pillow_heif import register_heif_opener
    register_heif_opener()
    try:
        with Image.open(path) as img:
            img.draft("RGB", (size * 2, size * 2))  # JPEG: decode at reduced size (fast)
            img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        return None
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def build_review(db_path: Path, out_path: Path, per_cluster: int = 24,
                 thumb_fn=thumbnail_data_uri, verbose: bool = True) -> int:
    """Write a self-contained HTML page: per cluster, its size, photos per year,
    and its most confident photos. Thumbnails are embedded in the file, so it
    contains your photos: keep it local. Returns number of clusters."""
    import html
    from concurrent.futures import ThreadPoolExecutor

    conn = sqlite3.connect(db_path)
    clusters = conn.execute("SELECT cluster_id, name, size FROM clusters ORDER BY cluster_id").fetchall()
    per = {}
    for cid, _, _ in clusters:
        years = conn.execute(
            "SELECT p.year, COUNT(*) FROM photo_clusters pc JOIN photos p USING (uuid) "
            "WHERE pc.cluster_id = ? GROUP BY p.year ORDER BY p.year", (cid,)).fetchall()
        photos = conn.execute(
            "SELECT p.path, p.taken_at, p.place, pc.confidence FROM photo_clusters pc "
            "JOIN photos p USING (uuid) WHERE pc.cluster_id = ? "
            "ORDER BY pc.confidence DESC LIMIT ?", (cid, per_cluster)).fetchall()
        per[cid] = (years, photos)
    conn.close()

    # Decoding full-size photos (especially HEIC) is the slow part, so make all
    # thumbnails up front, in parallel, with progress.
    paths = list(dict.fromkeys(row[0] for _, photos in per.values() for row in photos))
    thumbs = {}
    if verbose:
        print(f"Making {len(paths)} thumbnails for {len(clusters)} clusters...")
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        for i, (path, uri) in enumerate(zip(paths, pool.map(thumb_fn, paths)), 1):
            thumbs[path] = uri
            if verbose and (i % 50 == 0 or i == len(paths)):
                print(f"  {i}/{len(paths)}")

    sections = []
    for cid, name, size in clusters:
        years, photos = per[cid]
        tiles = []
        for path, taken, place, conf in photos:
            uri = thumbs.get(path)
            caption = html.escape(f"{taken[:10]} · {place or ''} · {conf:.2f}")
            img = f'<img src="{uri}" alt="">' if uri else '<div class="none">unreadable</div>'
            tiles.append(f'<figure>{img}<figcaption>{caption}</figcaption></figure>')
        year_text = " · ".join(f"{y}: {n}" for y, n in years)
        title = html.escape(name) if name else "unnamed"
        sections.append(
            f'<section><h2>Cluster {cid} <span>{title} · {size} photos</span></h2>'
            f'<p class="years">{year_text}</p><div class="grid">{"".join(tiles)}</div></section>')
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Photo clusters</title><style>
:root {{ --bg:#fafaf8; --fg:#1d1d1f; --muted:#6e6e73; --card:#fff; --line:#e5e5ea; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#161617; --fg:#f5f5f7; --muted:#a1a1a6; --card:#1f1f21; --line:#2c2c2e; }} }}
body {{ margin:0; padding:24px 16px; background:var(--bg); color:var(--fg); font:15px/1.4 -apple-system, system-ui, sans-serif; }}
h1 {{ font-size:22px; margin:0 0 4px; }} .lede {{ color:var(--muted); margin:0 0 24px; }}
section {{ margin:0 0 36px; padding-top:12px; border-top:1px solid var(--line); }}
h2 {{ font-size:18px; margin:0; }} h2 span {{ color:var(--muted); font-weight:400; }}
.years {{ color:var(--muted); font-size:13px; margin:4px 0 12px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(140px, 1fr)); gap:8px; }}
figure {{ margin:0; background:var(--card); border-radius:8px; overflow:hidden; }}
img {{ width:100%; aspect-ratio:1; object-fit:cover; display:block; }}
.none {{ aspect-ratio:1; display:grid; place-items:center; color:var(--muted); }}
figcaption {{ font-size:11px; color:var(--muted); padding:4px 6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
</style></head><body>
<h1>Photo clusters</h1>
<p class="lede">{len(clusters)} clusters, most confident photos first (date · place · confidence).
Name one with: <code>python cluster_photos.py name ID "Name"</code></p>
{"".join(sections)}
</body></html>"""
    out_path.write_text(page, encoding="utf-8")
    return len(clusters)


def safe_name(text: str) -> str:
    """Make text usable as a folder name: no slashes or colons, no leading dot."""
    cleaned = "".join("-" if ch in '/:\\' else ch for ch in text).strip().lstrip(".")
    return cleaned or "untitled"


def clear_browse_folder(root: Path) -> None:
    """Remove a previous browse tree. Only symlinks and the then-empty folders
    are removed; if a real file is found, stop and touch nothing else."""
    # Finder drops hidden .DS_Store files into folders you open; those are safe to remove.
    for p in root.rglob(".DS_Store"):
        if p.is_file() and not p.is_symlink():
            p.unlink()
    real = [p for p in root.rglob("*") if p.is_file() and not p.is_symlink()]
    if real:
        raise SystemExit(f"{root} contains real files (e.g. {real[0]}), not just shortcuts. "
                         "Choose another --out folder.")
    for p in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if p.is_symlink():
            p.unlink()
        elif p.is_dir():
            p.rmdir()


def build_browse(db_path: Path, out_dir: Path, by: str = "year", min_confidence: float = 0.0,
                 verbose: bool = True) -> int:
    """Make folders of symlinks to the original photos: out/2023/03 Hiking/...
    (or out/03 Hiking/2023/... with by="cluster"). Nothing is copied: each entry
    is a shortcut to the original inside the Photos library, so the tree takes
    almost no space and Photos is untouched. Re-running rebuilds it.
    Returns the number of shortcuts made."""
    out_dir = out_dir.expanduser()
    if out_dir.exists():
        clear_browse_folder(out_dir)
    # (photos below min_confidence go to a "zz unsure" folder instead)
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT p.path, p.taken_at, p.year, p.original_filename, c.cluster_id, c.name, "
            "pc.confidence "
            "FROM photo_clusters pc JOIN photos p USING (uuid) "
            "JOIN clusters c ON c.cluster_id = pc.cluster_id "
            "WHERE p.path IS NOT NULL ORDER BY p.taken_at").fetchall()
    made = 0
    for path, taken, year, filename, cid, name, conf in rows:
        if conf < min_confidence:
            cluster_dir = "zz unsure"   # sorts last; the model wasn't confident
        else:
            cluster_dir = f"{cid:02d} {safe_name(name)}" if name else f"{cid:02d} unnamed"
        parts = (str(year), cluster_dir) if by == "year" else (cluster_dir, str(year))
        folder = out_dir.joinpath(*parts)
        folder.mkdir(parents=True, exist_ok=True)
        # Date first so Finder sorts by time; also keeps names unique.
        stamp = taken.replace("T", " ").replace(":", "")
        link = folder / f"{stamp} {filename or Path(path).name}"
        n = 2
        while link.is_symlink() or link.exists():
            link = folder / f"{stamp} ({n}) {filename or Path(path).name}"
            n += 1
        link.symlink_to(path)
        made += 1
    if verbose:
        print(f"Made {made} shortcuts in {out_dir}. Open it with: open {out_dir}")
    return made


def suggest_names(db_path: Path, top: int = 2, min_share: float = 0.2) -> dict[int, str]:
    """Name each cluster after the Apple labels most distinctive for it: labels
    on at least min_share of its photos, ranked by lift (how much more common
    the label is in this cluster than in the whole clustered library)."""
    with closing(sqlite3.connect(db_path)) as conn:
        total = conn.execute("SELECT COUNT(*) FROM photo_clusters").fetchone()[0]
        overall = dict(conn.execute(
            "SELECT l.label, COUNT(*) FROM photo_labels l JOIN photo_clusters USING (uuid) "
            "GROUP BY l.label"))
        sizes = dict(conn.execute("SELECT cluster_id, size FROM clusters"))
        counts: dict[int, dict[str, int]] = {}
        for cid, label, n in conn.execute(
                "SELECT pc.cluster_id, l.label, COUNT(*) FROM photo_clusters pc "
                "JOIN photo_labels l USING (uuid) GROUP BY pc.cluster_id, l.label"):
            counts.setdefault(cid, {})[label] = n
    names = {}
    for cid, size in sizes.items():
        scored = []
        for label, n in counts.get(cid, {}).items():
            share = n / size
            if share >= min_share:
                lift = share / (overall[label] / total)
                scored.append((lift * share, label))   # distinctive AND common here
        picked = [label for _, label in sorted(scored, reverse=True)[:top]]
        names[cid] = " · ".join(picked) if picked else "Misc"
    return names


def autoname(db_path: Path, overwrite: bool = False, verbose: bool = True) -> dict[int, str]:
    """Fill in names for unnamed clusters (all clusters with overwrite=True)."""
    names = suggest_names(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        current = dict(conn.execute("SELECT cluster_id, name FROM clusters"))
        applied = {cid: name for cid, name in names.items()
                   if overwrite or not current.get(cid)}
        conn.executemany("UPDATE clusters SET name = ? WHERE cluster_id = ?",
                         [(n, c) for c, n in applied.items()])
        conn.commit()
    if verbose:
        for cid in sorted(names):
            mark = "" if cid in applied else "   (kept your name: " + str(current[cid]) + ")"
            print(f"  {cid:>2}  {names[cid]}{mark}")
    return applied


def name_cluster(db_path: Path, cluster_id: int, name: str) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        cur = conn.execute("UPDATE clusters SET name = ? WHERE cluster_id = ?", (name, cluster_id))
        if cur.rowcount == 0:
            raise SystemExit(f"No cluster {cluster_id}.")
        conn.commit()


# --- Command line ------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="Step 2: cluster photos with DINOv2 + SCAN.")
    parser.add_argument("--db", type=Path, default=Path("memories.db"))
    parser.add_argument("--features", type=Path, default=Path("features.npz"))
    sub = parser.add_subparsers(dest="command", required=True)

    f = sub.add_parser("features", help="compute DINOv2 features (needs Full Disk Access)")
    f.add_argument("--model", default=DEFAULT_MODEL)
    f.add_argument("--batch-size", type=int, default=16)

    c = sub.add_parser("cluster", help="run SCAN clustering on the features")
    c.add_argument("--k", type=int, default=25, help="number of clusters (default 25)")
    c.add_argument("--neighbors", type=int, default=20)
    c.add_argument("--epochs", type=int, default=100)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--entropy-weight", type=float, default=2.0,
                   help="push toward equal-size clusters; lower allows uneven sizes "
                        "(default 2; SCAN's paper used 5, which forces near-equal sizes)")

    sub.add_parser("evaluate", help="score the saved clustering against Apple's labels")

    sw = sub.add_parser("sweep", help="compare settings; saves nothing")
    sw.add_argument("--k", type=int, nargs="+", default=[25, 40])
    sw.add_argument("--entropy-weight", type=float, nargs="+", default=[5.0, 2.0, 1.0])
    sw.add_argument("--epochs", type=int, default=100)

    r = sub.add_parser("review", help="write an HTML page of each cluster (needs Full Disk Access)")
    r.add_argument("--out", type=Path, default=Path("review.html"))
    r.add_argument("--per-cluster", type=int, default=24)

    b = sub.add_parser("browse", help="folders of shortcuts by year and category (no copies)")
    b.add_argument("--out", type=Path, default=Path("browse"))
    b.add_argument("--by", choices=["year", "cluster"], default="year",
                   help="top-level folders: year (default) or cluster")
    b.add_argument("--min-confidence", type=float, default=0.0,
                   help="photos below this go to a 'zz unsure' folder (e.g. 0.5)")

    a = sub.add_parser("autoname", help="name clusters from Apple's labels")
    a.add_argument("--overwrite", action="store_true", help="also replace names you set")

    n = sub.add_parser("name", help="name a cluster")
    n.add_argument("cluster_id", type=int)
    n.add_argument("name")

    args = parser.parse_args(argv)
    if args.command == "features":
        extract_features(args.db, args.features, make_dinov2_embedder(args.model),
                         batch_size=args.batch_size)
    elif args.command == "cluster":
        run_clustering(args.db, args.features, args.k, args.neighbors, args.epochs, args.seed,
                       args.entropy_weight)
    elif args.command == "evaluate":
        print_scores(evaluate_saved(args.db))
    elif args.command == "sweep":
        sweep(args.db, args.features, args.k, args.entropy_weight, epochs=args.epochs)
    elif args.command == "review":
        count = build_review(args.db, args.out, args.per_cluster)  # [FDA]
        print(f"Wrote {args.out} ({count} clusters). Open it with: open {args.out}")
    elif args.command == "browse":
        build_browse(args.db, args.out, args.by, args.min_confidence)
    elif args.command == "autoname":
        autoname(args.db, args.overwrite)
    elif args.command == "name":
        name_cluster(args.db, args.cluster_id, args.name)
        print(f"Cluster {args.cluster_id} is now '{args.name}'.")


if __name__ == "__main__":
    main()
