"""
Entry point / smoke test for the RF-DETR turf-segmentation demo.

Runs without a GPU, model weights, or cloud credentials so a reviewer can
clone and verify the contract in one command:

    python main.py

It (1) runs the inference predictor on a synthetic tile in DEMO mode and
(2) runs the data-cleaning pipeline over a tiny generated dataset.
"""
from __future__ import annotations

import json
import os
import tempfile

from app.server import TurfPredictor
from pipeline.clean_dataset import run as run_clean


def demo_inference() -> None:
    predictor = TurfPredictor()
    fake_tile = b"\x89PNG\r\n" + os.urandom(64)  # not a real PNG; demo hashes bytes
    result = predictor.predict(fake_tile, confidence=0.4)
    print(f"[inference] mode={predictor.mode} "
          f"instances={len(result['instances'])}")
    print(json.dumps(result, indent=2)[:400])


def demo_cleaning() -> None:
    with tempfile.TemporaryDirectory() as d:
        # generate tiny fake dataset: 2 scenes, with one exact duplicate
        names = [
            "scene01_r0_c0.png", "scene01_r0_c1.png", "scene01_r0_c1_copy.png",
            "scene02_r0_c0.png", "scene02_r1_c0.png",
        ]
        try:
            from PIL import Image
            colors = {
                "scene01_r0_c0.png": (34, 139, 34),
                "scene01_r0_c1.png": (10, 80, 10),
                "scene01_r0_c1_copy.png": (10, 80, 10),  # duplicate of previous
                "scene02_r0_c0.png": (120, 120, 120),
                "scene02_r1_c0.png": (200, 180, 160),
            }
            for nm in names:
                Image.new("RGB", (64, 64), colors[nm]).save(os.path.join(d, nm))
        except Exception:
            # no PIL -> raw byte files; pipeline falls back to byte hashing
            payloads = {
                "scene01_r0_c0.png": b"AAAA", "scene01_r0_c1.png": b"BBBB",
                "scene01_r0_c1_copy.png": b"BBBB", "scene02_r0_c0.png": b"CCCC",
                "scene02_r1_c0.png": b"DDDD",
            }
            for nm in names:
                with open(os.path.join(d, nm), "wb") as fh:
                    fh.write(payloads[nm])
        report = run_clean(d)
        print(f"\n[cleaning] tiles={report['total_tiles']} "
              f"dup_groups={report['n_duplicate_groups']} "
              f"split={report['split_counts']}")


if __name__ == "__main__":
    print("=== RF-DETR Turf Segmentation — demo smoke test ===\n")
    demo_inference()
    demo_cleaning()
    print("\nOK")
