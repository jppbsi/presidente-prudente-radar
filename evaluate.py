"""Verify the Presidente Prudente study subset or score one set of predictions."""
import argparse
import csv
import hashlib
import io
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
SPLITS = {"train": (128, 32, 4), "val": (64, 16, 4), "test": (192, 24, 8)}
TEST_VISIBLE = 4_347_300


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def manifest():
    with (ROOT / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for key in ("file", "png_sha256", "rgba_sha256", "luma_sha256"):
        require(len({r[key] for r in rows}) == len(rows) == 384, f"Duplicate or missing {key}")
    previous = ""
    for split, (n, days, frames) in SPLITS.items():
        subset = [r for r in rows if r["split"] == split]
        counts = Counter(r["timestamp"][:10] for r in subset)
        require(len(subset) == n and len(counts) == days, f"Invalid {split} split")
        require(set(counts.values()) == {frames} and min(counts) > previous,
                f"Invalid dates in {split}")
        previous = max(counts)
    for row in rows:
        t = datetime.strptime(row["file"], "prudente_%Y%m%d_%H%M%S.%f.png")
        require(t.isoformat(timespec="milliseconds") == row["timestamp"], "Timestamp mismatch")
        require([int(row[k]) for k in ("x0", "y0", "x1", "y1")] == [192, 192, 832, 832],
                "Unexpected crop coordinates")
    return rows


def target(archive, row):
    name = row["split"] + "/" + row["file"]
    blob = archive.read(name)
    require(digest(blob) == row["png_sha256"], f"Checksum mismatch for {name}")
    with Image.open(io.BytesIO(blob)) as img:
        require(img.size == (640, 640) and img.mode == "RGBA", f"Unexpected format for {name}")
        require(digest(img.tobytes()) == row["rgba_sha256"], f"Wrong pixels in {name}")
        mask = np.asarray(img.getchannel("A")) > 0
        require(int(mask.sum()) == int(row["visible_pixels"]), f"Wrong mask for {name}")
        rgb = Image.alpha_composite(Image.new("RGBA", img.size, "black"), img).convert("RGB")
        y = rgb.convert("YCbCr").getchannel(0)
        require(digest(y.tobytes()) == row["luma_sha256"], f"Wrong luminance for {name}")
        return np.asarray(y, dtype=np.float32) / np.float32(255), mask


def score(predictions=None):
    rows = manifest()
    errors = {"visible": [], "transparent": [], "full": []}
    visible = 0
    if predictions is not None:
        expected = {Path(r["file"]).with_suffix(".npy").name for r in rows if r["split"] == "test"}
        require({p.name for p in predictions.glob("*.npy")} == expected,
                "Expected exactly one .npy file for each of the 192 test crops")
    with ZipFile(ROOT / "PP-Radar-PNG.zip") as archive:
        members = {r["split"] + "/" + r["file"] for r in rows}
        require(len(archive.namelist()) == len(members) and set(archive.namelist()) == members,
                "ZIP contents differ from the manifest")
        for r in rows:
            if predictions is not None and r["split"] != "test":
                continue
            y, mask = target(archive, r)
            if r["split"] != "test":
                continue
            visible += int(mask.sum())
            if predictions is None:
                continue
            path = predictions / Path(r["file"]).with_suffix(".npy")
            pred = np.load(path, allow_pickle=False)
            require(pred.shape == y.shape and pred.dtype.kind == "f",
                    f"Expected a 640 x 640 floating-point array in {path.name}")
            require(np.isfinite(pred).all() and pred.min() >= 0 and pred.max() <= 1,
                    f"Expected finite predictions in [0, 1] in {path.name}")
            sq = (pred.astype(np.float64) - y.astype(np.float64)) ** 2
            errors["visible"].append(float(sq[mask].sum()))
            errors["transparent"].append(float(sq[~mask].sum()))
            errors["full"].append(float(sq.sum()))
    require(visible == TEST_VISIBLE, "Unexpected test mask size")
    if predictions is None:
        print(f"Verified 384 images on 72 dates, including {visible:,} visible test pixels.")
        return
    total = SPLITS["test"][0] * 640 * 640
    counts = {"visible": visible, "transparent": total - visible, "full": total}
    for key, sums in errors.items():
        print(f"{key:12s} RMSE = {math.sqrt(math.fsum(sums) / counts[key]):.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true", help="Check all 384 images and their splits")
    mode.add_argument("--predictions", type=Path, help="Directory of 192 test luminance arrays")
    score(parser.parse_args().predictions)
