"""
Downloads the Oxford Buildings 5k dataset (or Paris Buildings as fallback).

Usage:
    python scripts/download_dataset.py --dataset oxford
    python scripts/download_dataset.py --dataset paris
"""
import argparse
import os
import tarfile
import urllib.request

import config

DATASETS = {
    "oxford": {
        "url": "https://www.robots.ox.ac.uk/~vgg/data/oxbuildings/oxbuild_images.tgz",
        "filename": "oxbuild_images.tgz",
        "desc": "Oxford Buildings 5k",
    },
    "paris": {
        "url": "https://www.robots.ox.ac.uk/~vgg/data/parisbuildings/paris_1.tgz",
        "filename": "paris_1.tgz",
        "desc": "Paris Buildings 6k (part 1)",
    },
}


def _progress_hook(count, block_size, total_size):
    if total_size > 0:
        pct = min(100, count * block_size * 100 // total_size)
        print(f"\r  {pct}%", end="", flush=True)


def download(dataset: str, dest_dir: str) -> None:
    info = DATASETS[dataset]
    os.makedirs(dest_dir, exist_ok=True)
    archive_path = os.path.join(dest_dir, info["filename"])

    if not os.path.exists(archive_path):
        print(f"Downloading {info['desc']} …")
        urllib.request.urlretrieve(info["url"], archive_path, _progress_hook)
        print()
    else:
        print(f"Archive already present: {archive_path}")

    print("Extracting …")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(dest_dir)
    print(f"Done — images in {dest_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(DATASETS), default="oxford")
    parser.add_argument("--dest", default=config.RAW_DIR)
    args = parser.parse_args()
    download(args.dataset, args.dest)
