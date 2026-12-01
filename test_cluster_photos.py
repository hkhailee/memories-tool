"""
Unit tests for cluster_photos.py (step 2).

No model download and no real photos: feature extraction is tested with a fake
embedder and fake image loader, and SCAN is tested on synthetic clusters with
a known answer. Needs the step 2 packages (torch, numpy) installed; transformers is not used.

Run from the folder with all the files:
    python -m unittest test_cluster_photos          # tables + summary
    python -m unittest test_cluster_photos -q       # summary only
"""

import contextlib
import io
import math
import sqlite3
import sys
import tempfile
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import cluster_photos as cp
import index_photos
from test_index_photos import PDT, FakePhoto, print_table


def blobs(k=4, per=80, dim=64, spread=2.0, seed=0):
    """k well-separated groups of points: a clustering problem with a known answer."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, dim)) * 3
    labels = np.repeat(np.arange(k), per)
    return (centers[labels] + rng.normal(scale=spread, size=(k * per, dim))).astype(np.float32), labels


def purity(pred, truth):
    """Share of points whose cluster's majority true label matches theirs."""
    return sum(Counter(truth[pred == c]).most_common(1)[0][1] for c in set(pred)) / len(truth)


class ClusterTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.db = self.dir / "memories.db"
        self.features = self.dir / "features.npz"
        self.checks = []

    def tearDown(self):
        if self.checks and "-q" not in sys.argv:
            print_table(self._testMethodName, self.checks)
        self._tmp.cleanup()

    def check(self, measure, actual, expected):
        passed = actual == expected
        self.checks.append((measure, expected, actual, passed))
        if not passed:
            self.fail(f"{measure}: expected {expected!r}, got {actual!r}")

    def check_at_least(self, measure, actual, minimum):
        passed = actual >= minimum
        self.checks.append((measure, f">= {minimum}", round(actual, 4), passed))
        if not passed:
            self.fail(f"{measure}: expected >= {minimum}, got {actual}")

    def make_library(self, n=12, screenshots=2, missing=1):
        """Index n fake photos; the first `screenshots` are screenshots and the
        next `missing` aren't downloaded. Returns uuids that should be selected."""
        photos = []
        for i in range(n):
            photos.append(FakePhoto(
                f"p{i:02d}", datetime(2020 + i % 4, 1 + i % 12, 1, tzinfo=PDT),
                path=None if screenshots <= i < screenshots + missing else f"/lib/{i}.HEIC",
                screenshot=i < screenshots))
        index_photos.index_library(photos, self.db, verbose=False)
        return [p.uuid for p in photos][screenshots + missing:]


class ScanMathTest(ClusterTestBase):
    def test_scan_loss_rewards_agreeing_neighbors(self):
        confident = torch.tensor([[10.0, 0, 0], [0, 10.0, 0]])
        disagree = torch.tensor([[0, 10.0, 0], [10.0, 0, 0]])
        _, agree_c, _ = cp.scan_loss(confident, confident)
        _, disagree_c, _ = cp.scan_loss(confident, disagree)
        self.check("consistency, neighbors agree (≈0)", round(agree_c.item(), 3), 0.0)
        self.check_at_least("consistency, neighbors disagree", disagree_c.item(), 5.0)

    def test_entropy_term_penalizes_collapse(self):
        collapsed = torch.tensor([[30.0, 0, 0]] * 3)
        spread = torch.tensor([[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
        _, _, ent_collapsed = cp.scan_loss(collapsed, collapsed)
        _, _, ent_spread = cp.scan_loss(spread, spread)
        self.check("entropy, all in one cluster (≈0)", round(ent_collapsed.item(), 3), 0.0)
        self.check("entropy, spread evenly (= ln 3)", round(ent_spread.item(), 3), round(math.log(3), 3))

    def test_mine_neighbors(self):
        pts = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9]], dtype=np.float32)
        nb = cp.mine_neighbors(pts, k=1)
        self.check("nearest neighbors", nb[:, 0].tolist(), [1, 0, 3, 2])
        nb3 = cp.mine_neighbors(pts, k=3)
        self.check("never its own neighbor", any(i in nb3[i] for i in range(4)), False)

    def test_neighbors_chunked_matches_unchunked(self):
        x, _ = blobs()
        self.check("chunked == unchunked",
                   np.array_equal(cp.mine_neighbors(x, 5, chunk=37), cp.mine_neighbors(x, 5)), True)

    def test_scan_recovers_known_clusters(self):
        x, truth = blobs(k=4)
        nb = cp.mine_neighbors(x, 10)
        probs, info = cp.train_scan(x, nb, k=4, verbose=False)   # default settings
        pred = probs.argmax(axis=1)
        self.check_at_least("neighbor purity", float((truth[nb] == truth[:, None]).mean()), 0.95)
        self.check("clusters found", len(set(pred)), 4)
        self.check_at_least("cluster purity", purity(pred, truth), 0.95)
        self.check("probabilities sum to 1", bool(np.allclose(probs.sum(axis=1), 1, atol=1e-5)), True)
        self.check("head losses reported", len(info["head_losses"]), 10)

    def test_uneven_cluster_sizes_recovered(self):
        """Real libraries are unbalanced; SCAN's paper weight (5) forces equal
        sizes and splits big groups. The default weight (2) handles them better."""
        rng = np.random.default_rng(1)
        sizes = [600, 200, 100, 50, 50]
        centers = rng.normal(size=(5, 128))
        truth = np.concatenate([np.full(s, i) for i, s in enumerate(sizes)])
        x = (centers[truth] + rng.normal(scale=1.2, size=(len(truth), 128))).astype(np.float32)
        nb = cp.mine_neighbors(x, 20)
        equalized, _ = cp.train_scan(x, nb, k=5, entropy_weight=5.0, epochs=60, verbose=False)
        default, _ = cp.train_scan(x, nb, k=5, epochs=60, verbose=False)
        nmi_eq = cp.nmi(equalized.argmax(1), truth)
        nmi_def = cp.nmi(default.argmax(1), truth)
        self.checks.append(("nmi, weight 5 (SCAN paper)", "", round(nmi_eq, 3), None))
        self.check_at_least("nmi, default weight", nmi_def, 0.8)
        self.check("default beats weight 5", nmi_def > nmi_eq, True)

    def test_training_is_reproducible(self):
        x, _ = blobs(k=3, per=40)
        nb = cp.mine_neighbors(x, 5)
        a, _ = cp.train_scan(x, nb, k=3, num_heads=2, epochs=10, seed=7, verbose=False)
        b, _ = cp.train_scan(x, nb, k=3, num_heads=2, epochs=10, seed=7, verbose=False)
        self.check("same seed, same result", bool(np.allclose(a, b)), True)


class FeaturesTest(ClusterTestBase):
    def setUp(self):
        super().setUp()
        self.calls = []

        def fake_embed(images):
            self.calls.append(len(images))
            return np.stack([np.full(768, float(img), dtype=np.float32) for img in images])
        self.embed = fake_embed
        # load_image would open the file; return the photo number instead.
        patcher = mock.patch.object(cp, "load_image", side_effect=lambda path: int(Path(path).stem))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_selection_and_file_format(self):
        expected = self.make_library(n=12, screenshots=2, missing=1)
        counts = cp.extract_features(self.db, self.features, self.embed, batch_size=4, verbose=False)
        uuids, feats = cp.load_features(self.features)   # allow_pickle=False inside
        self.check("selected (no screenshots/missing)", counts["selected"], 9)
        self.check("selected uuids", sorted(uuids), sorted(expected))
        self.check("feature shape", feats.shape, (9, 768))
        self.check("dtype", str(feats.dtype), "float32")
        self.check("vector matches its photo", float(feats[uuids.index("p05")][0]), 5.0)
        self.check("batches of 4", self.calls, [4, 4, 1])

    def test_resumes_without_recomputing(self):
        self.make_library()
        cp.extract_features(self.db, self.features, self.embed, verbose=False)
        self.calls.clear()
        counts = cp.extract_features(self.db, self.features, self.embed, verbose=False)
        self.check("added on 2nd run", counts["added"], 0)
        self.check("already done", counts["already_done"], 9)
        self.check("embedder calls", self.calls, [])

    def test_unreadable_photo_is_skipped(self):
        self.make_library()

        def flaky(path):
            if path.endswith("/5.HEIC"):
                raise OSError("corrupt")
            return int(Path(path).stem)
        with mock.patch.object(cp, "load_image", side_effect=flaky):
            counts = cp.extract_features(self.db, self.features, self.embed, verbose=False)
        self.check("failed", counts["failed"], 1)
        self.check("saved", len(cp.load_features(self.features)[0]), 8)


class DatabaseTest(ClusterTestBase):
    def test_write_clusters_orders_by_size(self):
        self.make_library(n=6, screenshots=0, missing=0)
        uuids = [f"p{i:02d}" for i in range(6)]
        # cluster 2 gets 3 photos, cluster 0 gets 2, cluster 1 gets 1
        probs = np.eye(3)[[2, 2, 2, 0, 0, 1]] * 0.8 + 0.2 / 3
        sizes = cp.write_clusters(self.db, uuids, probs)
        conn = sqlite3.connect(self.db)
        self.addCleanup(conn.close)
        self.check("sizes, largest first", sizes, [3, 2, 1])
        self.check("p00 in cluster 0 (largest)", conn.execute(
            "SELECT cluster_id FROM photo_clusters WHERE uuid='p00'").fetchone()[0], 0)
        self.check("p05 in cluster 2 (smallest)", conn.execute(
            "SELECT cluster_id FROM photo_clusters WHERE uuid='p05'").fetchone()[0], 2)
        self.check("confidence stored", round(conn.execute(
            "SELECT confidence FROM photo_clusters WHERE uuid='p00'").fetchone()[0], 4),
            round(0.8 + 0.2 / 3, 4))

    def test_naming_and_rerun(self):
        self.make_library(n=4, screenshots=0, missing=0)
        uuids = [f"p{i:02d}" for i in range(4)]
        cp.write_clusters(self.db, uuids, np.eye(2)[[0, 0, 1, 1]])
        cp.name_cluster(self.db, 1, "Hiking")
        conn = sqlite3.connect(self.db)
        self.addCleanup(conn.close)
        self.check("name saved", conn.execute(
            "SELECT name FROM clusters WHERE cluster_id=1").fetchone()[0], "Hiking")
        with self.assertRaises(SystemExit):
            cp.name_cluster(self.db, 99, "Nope")
        self.checks.append(("unknown cluster id rejected", "SystemExit", "SystemExit", True))
        cp.write_clusters(self.db, uuids, np.eye(2)[[0, 1, 1, 1]])
        self.check("rerun replaces rows", conn.execute(
            "SELECT COUNT(*) FROM photo_clusters").fetchone()[0], 4)
        self.check("rerun clears old names", conn.execute(
            "SELECT COUNT(*) FROM clusters WHERE name IS NOT NULL").fetchone()[0], 0)

    def test_end_to_end_cluster_command(self):
        self.make_library(n=40, screenshots=0, missing=0)
        x, truth = blobs(k=2, per=20, dim=32)
        cp.save_features(self.features, [f"p{i:02d}" for i in range(40)], x)
        with contextlib.redirect_stdout(io.StringIO()):  # hide progress output
            cp.main(["--db", str(self.db), "--features", str(self.features),
                     "cluster", "--k", "2", "--neighbors", "5", "--epochs", "40"])
        conn = sqlite3.connect(self.db)
        self.addCleanup(conn.close)
        pred = np.array([r[0] for r in conn.execute(
            "SELECT cluster_id FROM photo_clusters ORDER BY uuid")])
        self.check("every photo assigned", len(pred), 40)
        self.check_at_least("cluster purity", purity(pred, truth), 0.95)
        per_year = conn.execute(
            "SELECT COUNT(DISTINCT p.year) FROM photo_clusters pc JOIN photos p USING (uuid)"
        ).fetchone()[0]
        self.check("joins to photos by year", per_year, 4)

    def test_review_page(self):
        self.make_library(n=4, screenshots=0, missing=0)
        uuids = [f"p{i:02d}" for i in range(4)]
        cp.write_clusters(self.db, uuids, np.eye(2)[[0, 0, 1, 1]])
        cp.name_cluster(self.db, 0, "Beach <3")
        out = self.dir / "review.html"
        n = cp.build_review(self.db, out, thumb_fn=lambda path: "data:image/jpeg;base64,AAAA",
                            verbose=False)
        page = out.read_text()
        self.check("clusters on page", n, 2)
        self.check("one image per photo", page.count('<img src="data:image/jpeg'), 4)
        self.check("name is HTML-escaped", "Beach &lt;3" in page, True)
        self.check("no external resources", "http" in page.replace("http-equiv", ""), False)



class BrowseTest(ClusterTestBase):
    def setUp(self):
        super().setUp()
        # Real files standing in for originals inside the Photos library.
        self.lib = self.dir / "lib"
        self.lib.mkdir()
        photos = [FakePhoto(f"p{i}", datetime(2022 + i % 2, 5, 1 + i, 10, 0, 0, tzinfo=PDT),
                            path=str(self.lib / f"IMG_{i}.HEIC"), original_filename=f"IMG_{i}.HEIC")
                  for i in range(6)]
        for p in photos:
            Path(p.path).write_bytes(b"photo")
        index_photos.index_library(photos, self.db, verbose=False)
        cp.write_clusters(self.db, [p.uuid for p in photos], np.eye(2)[[0, 0, 0, 0, 1, 1]])
        cp.name_cluster(self.db, 0, "Hiking/Outdoors")
        self.out = self.dir / "browse"

    def links(self):
        return sorted(str(p.relative_to(self.out)) for p in self.out.rglob("*") if p.is_symlink())

    def test_year_then_cluster_folders(self):
        made = cp.build_browse(self.db, self.out, verbose=False)
        links = self.links()
        self.check("shortcuts made", made, 6)
        self.check("year folders", sorted(p.name for p in self.out.iterdir()), ["2022", "2023"])
        self.check("named cluster folder (slash made safe)",
                   (self.out / "2022" / "00 Hiking-Outdoors").is_dir(), True)
        self.check("unnamed cluster folder", (self.out / "2022" / "01 unnamed").is_dir(), True)
        self.check("example shortcut", links[0], "2022/00 Hiking-Outdoors/2022-05-01 100000 IMG_0.HEIC")
        target = (self.out / links[0]).resolve()
        self.check("points at the original", target, (self.lib / "IMG_0.HEIC").resolve())
        self.check("no file copied", any(p.is_file() and not p.is_symlink()
                                         for p in self.out.rglob("*")), False)

    def test_by_cluster(self):
        cp.build_browse(self.db, self.out, by="cluster", verbose=False)
        self.check("cluster folders on top", sorted(p.name for p in self.out.iterdir()),
                   ["00 Hiking-Outdoors", "01 unnamed"])

    def test_rebuild_reflects_new_names(self):
        cp.build_browse(self.db, self.out, verbose=False)
        cp.name_cluster(self.db, 1, "Concerts")
        cp.build_browse(self.db, self.out, verbose=False)
        self.check("old folder gone", (self.out / "2022" / "01 unnamed").exists(), False)
        self.check("new folder", (self.out / "2022" / "01 Concerts").is_dir(), True)
        self.check("still 6 shortcuts", len(self.links()), 6)
        self.check("originals untouched", sorted(p.name for p in self.lib.iterdir()),
                   [f"IMG_{i}.HEIC" for i in range(6)])

    def test_finder_ds_store_does_not_block_rebuild(self):
        cp.build_browse(self.db, self.out, verbose=False)
        (self.out / ".DS_Store").write_bytes(b"finder")
        (self.out / "2022" / ".DS_Store").write_bytes(b"finder")
        made = cp.build_browse(self.db, self.out, verbose=False)
        self.check("rebuilt despite .DS_Store", made, 6)

    def test_refuses_folder_with_real_files(self):
        self.out.mkdir()
        (self.out / "keep_me.txt").write_text("important")
        with self.assertRaises(SystemExit):
            cp.build_browse(self.db, self.out, verbose=False)
        self.check("real file kept", (self.out / "keep_me.txt").exists(), True)



class EvaluateAndNamingTest(ClusterTestBase):
    def setUp(self):
        super().setUp()
        # 30 photos: 10 beach, 10 dog, 10 food. Everyone also has "Outdoor"/"People".
        kinds = [("Beach", "Water"), ("Dog", "Animal"), ("Food", "Plate")]
        photos = []
        for i in range(30):
            a, b = kinds[i // 10]
            photos.append(FakePhoto(f"p{i:02d}", datetime(2023, 1, 1 + i % 28, tzinfo=PDT),
                                    labels=[a, b, "Outdoor"]))
        index_photos.index_library(photos, self.db, verbose=False)
        self.uuids = [p.uuid for p in photos]
        self.truth = np.repeat([0, 1, 2], 10)

    def test_nmi(self):
        self.check("identical labelings", round(cp.nmi([0, 0, 1, 1], [5, 5, 9, 9]), 3), 1.0)
        self.check("unrelated labelings", round(cp.nmi([0, 1, 0, 1], [0, 0, 1, 1]), 3), 0.0)

    def test_reference_label_is_most_specific(self):
        ref = cp.reference_labels(self.db, self.uuids, min_count=5)
        self.check("beach photo -> 'Beach' (not 'Outdoor')", ref["p00"], "Beach")
        self.check("dog photo -> 'Animal' or 'Dog'", ref["p10"] in ("Animal", "Dog"), True)

    def test_score_good_vs_bad_clustering(self):
        good = cp.score_clustering(self.db, self.uuids, self.truth, np.ones(30), min_label_count=5)
        bad = cp.score_clustering(self.db, self.uuids, np.arange(30) % 3, np.ones(30),
                                  min_label_count=5)
        self.check("perfect clustering nmi", good["nmi_vs_apple_labels"], 1.0)
        self.check("perfect clustering purity", good["purity_vs_apple_labels"], 1.0)
        self.check("shuffled clustering scores lower",
                   bad["nmi_vs_apple_labels"] < good["nmi_vs_apple_labels"], True)

    def test_autoname_uses_distinctive_labels(self):
        cp.write_clusters(self.db, self.uuids, np.eye(3)[self.truth])
        cp.name_cluster(self.db, 2, "Dinners")
        applied = cp.autoname(self.db, verbose=False)
        names = dict(sqlite3.connect(self.db).execute("SELECT cluster_id, name FROM clusters"))
        self.check("cluster 0 named from its labels", "Outdoor" not in names[0], True)
        self.check("cluster 0 mentions Beach or Water",
                   "Beach" in names[0] or "Water" in names[0], True)
        self.check("your name kept", names[2], "Dinners")
        self.check("names applied", sorted(applied), [0, 1])
        cp.autoname(self.db, overwrite=True, verbose=False)
        names = dict(sqlite3.connect(self.db).execute("SELECT cluster_id, name FROM clusters"))
        self.check("--overwrite replaces yours", names[2] != "Dinners", True)

    def test_browse_unsure_folder(self):
        lib = self.dir / "lib"
        lib.mkdir()
        conn = sqlite3.connect(self.db)
        for u in self.uuids:
            conn.execute("UPDATE photos SET path = ? WHERE uuid = ?", (str(lib / f"{u}.jpg"), u))
            (lib / f"{u}.jpg").write_bytes(b"x")
        conn.commit()
        conn.close()
        probs = np.eye(3)[self.truth] * 0.9 + 0.1 / 3
        probs[0] = [0.4, 0.3, 0.3]   # one unsure photo
        cp.write_clusters(self.db, self.uuids, probs)
        cp.build_browse(self.db, self.dir / "browse", min_confidence=0.5, verbose=False)
        unsure = list((self.dir / "browse" / "2023" / "zz unsure").iterdir())
        self.check("unsure photos in their own folder", len(unsure), 1)


if __name__ == "__main__":
    unittest.main()
