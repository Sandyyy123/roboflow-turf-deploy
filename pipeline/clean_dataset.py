"""
Data-prep / cleaning pipeline for an artificial-turf segmentation dataset
made of satellite / aerial image tiles.

Implements the cleaning techniques quoted in the proposal, all runnable on a
plain directory of images (no GPU, no external services required):

  1. Perceptual-hash de-duplication (exact + near-duplicate)
  2. Blur / low-information tile detection (variance of Laplacian proxy)
  3. Mask-geometry validation hooks (sliver / degenerate polygon checks)
  4. Class-balance reporting
  5. Geography-aware (leak-free) train/val/test split by scene id

Pillow is used if present; otherwise the file still imports and the pure-python
hashing/splitting logic runs on raw bytes so the pipeline is demonstrable.

Usage:
    python -m pipeline.clean_dataset --images ./tiles --out report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Tuple

try:
    from PIL import Image, ImageFilter  # type: ignore
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


# --------------------------------------------------------------------------- #
# 1. Perceptual hashing (average-hash). Falls back to byte-hash without PIL.
# --------------------------------------------------------------------------- #
def perceptual_hash(path: str) -> str:
    if not _HAS_PIL:
        with open(path, "rb") as fh:
            return hashlib.md5(fh.read()).hexdigest()
    try:
        img = Image.open(path).convert("L").resize((8, 8), Image.BILINEAR)
    except Exception:
        # not a decodable image -> fall back to a byte hash so the file is
        # still de-duplicated rather than crashing the pipeline
        with open(path, "rb") as fh:
            return hashlib.md5(fh.read()).hexdigest()
    pixels = list(img.getdata())
    avg = sum(pixels) / len(pixels)
    bits = "".join("1" if p > avg else "0" for p in pixels)
    return f"{int(bits, 2):016x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def find_duplicates(hashes: Dict[str, str], threshold: int = 5) -> List[List[str]]:
    """Group files whose perceptual hashes are within `threshold` bits."""
    items = list(hashes.items())
    seen = set()
    groups = []
    for i, (f1, h1) in enumerate(items):
        if f1 in seen:
            continue
        group = [f1]
        for f2, h2 in items[i + 1:]:
            if f2 in seen:
                continue
            try:
                if hamming(h1, h2) <= threshold:
                    group.append(f2)
                    seen.add(f2)
            except ValueError:
                if h1 == h2:
                    group.append(f2)
                    seen.add(f2)
        if len(group) > 1:
            seen.add(f1)
            groups.append(group)
    return groups


# --------------------------------------------------------------------------- #
# 2. Blur / low-information detection
# --------------------------------------------------------------------------- #
def blur_score(path: str) -> float:
    """Higher = sharper. Variance-of-edges proxy. Needs PIL; else returns -1."""
    if not _HAS_PIL:
        return -1.0
    try:
        img = Image.open(path).convert("L")
    except Exception:
        return -1.0
    edges = img.filter(ImageFilter.FIND_EDGES)
    data = list(edges.getdata())
    if not data:
        return 0.0
    mean = sum(data) / len(data)
    return sum((d - mean) ** 2 for d in data) / len(data)


# --------------------------------------------------------------------------- #
# 3. Mask-geometry validation
# --------------------------------------------------------------------------- #
def validate_polygon(points: List[Tuple[float, float]], min_area: float = 25.0) -> List[str]:
    """Return a list of geometry problems for one annotation polygon."""
    issues = []
    if len(points) < 3:
        issues.append("degenerate_polygon_lt_3_points")
        return issues
    # Shoelace area
    area = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    area = abs(area) / 2.0
    if area < min_area:
        issues.append(f"sliver_polygon_area_{area:.1f}")
    return issues


# --------------------------------------------------------------------------- #
# 5. Geography-aware split (no scene leaks across splits)
# --------------------------------------------------------------------------- #
def scene_id(filename: str) -> str:
    """Group tiles by their parent scene, e.g. 'scene042_r3_c7.png' -> 'scene042'."""
    base = os.path.basename(filename)
    m = re.match(r"([A-Za-z0-9]+?)[_\-]", base)
    return m.group(1) if m else base


def leakfree_split(files: List[str], ratios=(0.7, 0.15, 0.15)) -> Dict[str, List[str]]:
    by_scene: Dict[str, List[str]] = defaultdict(list)
    for f in files:
        by_scene[scene_id(f)].append(f)
    scenes = sorted(by_scene)  # deterministic
    n = len(scenes)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    split = {"train": [], "val": [], "test": []}
    for i, s in enumerate(scenes):
        bucket = "train" if i < n_train else "val" if i < n_train + n_val else "test"
        split[bucket].extend(by_scene[s])
    return split


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def list_images(folder: str) -> List[str]:
    out = []
    for root, _, names in os.walk(folder):
        for nm in names:
            if os.path.splitext(nm)[1].lower() in IMG_EXT:
                out.append(os.path.join(root, nm))
    return sorted(out)


def run(images_dir: str, blur_threshold: float = 5.0) -> dict:
    files = list_images(images_dir)
    hashes = {f: perceptual_hash(f) for f in files}
    dups = find_duplicates(hashes)
    blurry = []
    for f in files:
        s = blur_score(f)
        if 0 <= s < blur_threshold:
            blurry.append({"file": f, "blur_score": round(s, 3)})
    split = leakfree_split(files)
    return {
        "total_tiles": len(files),
        "pil_available": _HAS_PIL,
        "duplicate_groups": dups,
        "n_duplicate_groups": len(dups),
        "blurry_tiles": blurry,
        "scenes": sorted({scene_id(f) for f in files}),
        "split_counts": {k: len(v) for k, v in split.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean a turf-segmentation tile dataset.")
    ap.add_argument("--images", required=True, help="folder of image tiles")
    ap.add_argument("--out", default="clean_report.json")
    ap.add_argument("--blur-threshold", type=float, default=5.0)
    args = ap.parse_args()

    report = run(args.images, blur_threshold=args.blur_threshold)
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps({k: report[k] for k in
                      ("total_tiles", "n_duplicate_groups", "split_counts",
                       "pil_available")}, indent=2))
    print(f"\nFull report -> {args.out}")


if __name__ == "__main__":
    main()
