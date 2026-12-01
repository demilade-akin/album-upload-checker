"""
Check one uploaded image: predict its packaging part and, optionally, verify it against a claimed album.

  python scripts/predict.py IMAGE [--album FOLDER]

  IMAGE    any image file (JPEG, PNG, ...), inside the dataset or not
  FOLDER   an album folder name from data/metadata/albums_all.csv, e.g. michael_jackson__thriller

What it does
  1. Extracts frozen ResNet-50 features with exactly the preprocessing of 07_extract_features.py
     (RGB, squashed to 224x224, Keras resnet50.preprocess_input). load_image is imported from 07 itself.
  2. Part: the trained part classifier (results/part_classifier/model.joblib) prints all four probabilities.
  3. Album (with --album): embeds the image with the trained projection (results/verifier/projection.keras) and
     takes the top-1 cosine similarity against the claimed album's gallery. Compares it with the threshold
     chosen on validation albums (results/verifier/metrics.json) and prints match or no match.

Gallery rules (same as experiment 2, so a scan cannot match itself)
  - Gallery = every image of the claimed album in data/manifest_all.csv.
  - If IMAGE is a dataset file (its path is in the manifest), its release is left out, as in 09_verifier.py.
    Otherwise, if its bytes equal a dataset image (same SHA-256), every release holding that file is left out.
  - Images within pHash distance 2 of IMAGE (near-duplicate scans, data/phash.csv) are left out.
Gallery features come from data/features_resnet50.npz. If the cache is missing, they are computed from the images
in data/images/ (slower). One of the two must exist.

The Checker class loads every model and table once, so 15_demo_app.py reuses it for many checks.
"""
import argparse, csv, hashlib, importlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DATA = ROOT / "data"
RES = ROOT / "results"
PARTS = ["front", "back", "medium", "booklet"]
NEAR_DUP = 2

fx = importlib.import_module("07_extract_features")     # same load_image as the feature cache


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Checker:
    """Loads ResNet-50, both trained models, the manifest, pHashes and the feature cache once."""

    def __init__(self):
        import joblib, keras
        from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
        self._preprocess = preprocess_input
        self.resnet = ResNet50(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
        self.part_model = joblib.load(RES / "part_classifier" / "model.joblib")
        self.projection = keras.saving.load_model(RES / "verifier" / "projection.keras")
        self.settings = json.load(open(RES / "verifier" / "metrics.json"))["settings"]["trained"]
        if self.settings["scorer"] != "top1":
            raise SystemExit(f"predict.py implements top-1 only, metrics.json says {self.settings['scorer']}")
        self.threshold = self.settings["threshold"]

        self.rows = read_csv(DATA / "manifest_all.csv")
        self.albums = {r["folder"]: r for r in read_csv(DATA / "metadata" / "albums_all.csv")}
        self.split = {r["album"]: r["split"] for r in read_csv(DATA / "split_albums.csv")}
        self.phash = {(r["file"], r["sha256"]): int(r["phash"], 16) for r in read_csv(DATA / "phash.csv")}
        self.by_album, self.by_path, self.by_sha = {}, {}, {}
        for r in self.rows:
            self.by_album.setdefault(r["album"], []).append(r)
            self.by_path[str((DATA / r["file"]).resolve())] = r
            self.by_sha.setdefault(r["sha256"], set()).add(r["release_id"])

        cache_path = DATA / "features_resnet50.npz"
        self.cache = None
        if cache_path.exists():
            cached = np.load(cache_path, allow_pickle=False)
            self.cache = (cached["X"], {(f, h): i for i, (f, h) in enumerate(zip(cached["files"], cached["sha256"]))})
        self._emb = {}                                   # album folder -> projected gallery embeddings

    # ---- features and type
    def features_many(self, paths):
        """(n, 2048) frozen ResNet-50 features for a list of image paths."""
        out = []
        for start in range(0, len(paths), 32):
            x = self._preprocess(np.stack([fx.load_image(p) for p in paths[start:start + 32]]))
            out.append(self.resnet.predict(x, verbose=0))
        return np.concatenate(out).astype(np.float32)

    def features(self, path):
        return self.features_many([path])[0]

    def type_probs(self, feat):
        proba = self.part_model.predict_proba(feat[None])[0]
        return {p: float(v) for p, v in zip(self.part_model.classes_, proba)}

    # ---- album check
    def album_embeddings(self, folder):
        """Projected embeddings of every image of an album, manifest order. Computed once per album."""
        if folder not in self._emb:
            rows = self.by_album[folder]
            if self.cache is not None:
                X, index = self.cache
                G = X[[index[(r["file"], r["sha256"])] for r in rows]]
            else:
                missing = [r["file"] for r in rows if not (DATA / r["file"]).exists()]
                if missing:
                    raise SystemExit("Need data/features_resnet50.npz or the album's images in data/images/ "
                                     "(run 04_download_project.py all, then 07_extract_features.py)")
                G = self.features_many([DATA / r["file"] for r in rows])
            self._emb[folder] = self.projection.predict(G, verbose=0)
        return self._emb[folder]

    def own_releases(self, image):
        """Releases to leave out: the manifest row's release for a dataset file, else releases with the same bytes."""
        row = self.by_path.get(str(Path(image).resolve()))
        if row is not None:
            return {row["release_id"]}
        return self.by_sha.get(sha256(image), set())

    def album_check(self, image, feat, folder):
        """Top-1 cosine score of the image against the claimed album's gallery, with the exclusions above."""
        import imagehash
        from PIL import Image
        if folder not in self.albums:
            raise SystemExit(f"Unknown album folder '{folder}'. See the folder column of data/metadata/albums_all.csv")
        rows = self.by_album.get(folder, [])
        keep = np.ones(len(rows), bool)
        notes = []
        own = self.own_releases(image)
        out_own = np.array([r["release_id"] in own for r in rows], bool)
        if out_own.any():                               # only when the query's release belongs to this album
            notes.append(f"query is a dataset image: left out its release ({out_own.sum()} images)")
        keep &= ~out_own
        with Image.open(image) as img:
            q_hash = int(str(imagehash.phash(img)), 16)
        near = np.array([bin(self.phash[(r["file"], r["sha256"])] ^ q_hash).count("1") <= NEAR_DUP for r in rows], bool)
        if (near & keep).any():
            notes.append(f"left out {(near & keep).sum()} near-duplicate scan(s) of the query")
        keep &= ~near
        if not keep.any():
            raise SystemExit("The claimed album has no gallery images left after the exclusions")

        G = self.album_embeddings(folder)[keep]
        q = self.projection.predict(feat[None], verbose=0)[0]           # L2-normalised by the model
        sims = G @ q
        best = int(np.argmax(sims))
        gallery = [r for r, k in zip(rows, keep) if k]
        score = float(sims[best])
        return {"score": score, "threshold": self.threshold, "match": score >= self.threshold,
                "best": gallery[best], "gallery_size": len(gallery), "notes": notes,
                "split": self.split.get(folder, "")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("--album", help="claimed album folder, e.g. michael_jackson__thriller")
    args = ap.parse_args()
    if not args.image.is_file():
        raise SystemExit(f"No such file: {args.image}")
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(args.image) as img:
            img.verify()                                # fail early and clearly on non-image files
    except UnidentifiedImageError:
        raise SystemExit(f"Not an image file: {args.image}")

    checker = Checker()
    feat = checker.features(args.image)
    print(f"Image: {args.image}")
    probs = checker.type_probs(feat)
    best = max(probs, key=probs.get)
    print("\nPart classifier")
    for p in PARTS:
        print(f"  {p:<8} {probs[p]:6.1%}{'  <- predicted' if p == best else ''}")
    if args.album:
        res = checker.album_check(args.image, feat, args.album)
        a = checker.albums[args.album]
        print(f"\nAlbum verifier: claimed album {a['artist']}: {a['album']} ({args.album}, a {res['split']} album)")
        for n in res["notes"]:
            print(f"  note: {n}")
        if res["split"] == "train":
            print("  note: the projection was trained on this album, so this is not an unseen-album check")
        print(f"  gallery    {res['gallery_size']} images")
        print(f"  score      {res['score']:.4f}  (top-1 cosine, best match {res['best']['file']})")
        print(f"  threshold  {res['threshold']:.4f}  (chosen on validation albums)")
        print(f"  decision   {'MATCH' if res['match'] else 'NO MATCH: flag for review'}")


if __name__ == "__main__":
    main()
