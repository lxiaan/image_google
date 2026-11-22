"""
Resize all images in RAW_DIR to IMG_SIZE and write metadata.json.

Usage:
    python scripts/preprocess.py [--raw data/raw] [--out data/processed]
"""
import argparse
import json
import os
from pathlib import Path

from PIL import Image
from tqdm import tqdm

import config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def preprocess_image(src: str, dst: str, size=config.IMG_SIZE) -> bool:
    try:
        with Image.open(src) as img:
            img = img.convert("RGB")
            img = img.resize(size, Image.LANCZOS)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            img.save(dst, "JPEG", quality=90)
        return True
    except Exception as e:
        print(f"  Skipping {src}: {e}")
        return False


def build_metadata(raw_dir: str, processed_dir: str, out_path: str) -> dict:
    paths = sorted(
        p for p in Path(raw_dir).rglob("*") if p.suffix.lower() in IMG_EXTS
    )
    metadata = {}
    img_id = 0

    for src in tqdm(paths, desc="Preprocessing"):
        rel = src.relative_to(raw_dir)
        dst = os.path.join(processed_dir, str(rel).replace(os.sep, "_"))
        # flatten to single dir, avoid subdir collisions
        dst_jpg = os.path.splitext(dst)[0] + ".jpg"

        if preprocess_image(str(src), dst_jpg):
            label = src.parent.name if src.parent.name != Path(raw_dir).name else ""
            metadata[str(img_id)] = {
                "path": os.path.relpath(dst_jpg, config.BASE_DIR),
                "filename": os.path.basename(dst_jpg),
                "label": label,
            }
            img_id += 1

    with open(out_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{img_id} images → {out_path}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=config.RAW_DIR)
    parser.add_argument("--out", default=config.PROCESSED_DIR)
    args = parser.parse_args()
    build_metadata(args.raw, args.out, config.METADATA_PATH)
