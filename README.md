# ImageGoogle

Content-based image retrieval system for the Northwestern University EE332 Digital Image Processing final project.

## Overview

ImageGoogle retrieves visually similar images from an image database using five feature extraction methods, exposed through a Flask web interface with drag-and-drop upload and bounding-box region selection.

**Retrieval methods:**

1. Global HSV Color Histogram
2. Block-Based HSV Color Histogram
3. SIFT keypoint matching + RANSAC geometric verification
4. VLAD (Vector of Locally Aggregated Descriptors)
5. DINOv2-small pretrained Vision Transformer embeddings

**Extensions:**

- **Fusion** — multi-method rank fusion via Reciprocal Rank Fusion (RRF) with per-method weights
- **Region-based search** — user draws a bounding box; SIFT + RANSAC matches just that region and projects the homography back as a polygon overlay on each result

## Dataset

**Oxford Buildings 5k** — the canonical image retrieval benchmark from Philbin et al. (2007). 5,062 images collected from Flickr. Not included in this repository; download separately.

## Installation

```bash
pip install -r requirements.txt
```

Tested on macOS with Python 3.11.

## Usage

Run all commands from the project root directory.

### 1. Download and preprocess the dataset

```bash
PYTHONPATH=. python scripts/download_dataset.py --dataset oxford
PYTHONPATH=. python scripts/preprocess.py
```

This downloads the Oxford archive into `data/raw/`, resizes everything to 256×256 in `data/processed/`, and writes `data/metadata.json`.

### 2. Build the retrieval indexes

```bash
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=. python scripts/build_index.py \
    --methods dino color_global color_block sift vlad
```

On a Mac without GPU this takes ~5 minutes total. DINOv2 dominates the build time (~3.5 min for 5,000 images); VLAD and color histograms finish in seconds.

### 3. Launch the web app

```bash
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=. python webapp/app.py
```

Open http://localhost:5000, drag in an image, pick a method (or combine methods via fusion), optionally enable "Region-based search" and drag a bounding box, then submit.

## Project Structure

```
image_google/
├── config.py                   # paths, hyperparameters
├── requirements.txt
├── src/
│   └── extract_features.py       # color histogram feature functions
│
├── indexing/                   # offline index builders
│   ├── color_indexer.py          builds global + block histogram indexes
│   ├── sift_indexer.py           stores SIFT keypoints + descriptors
│   ├── vlad_indexer.py           k-means vocab + VLAD aggregation + PCA
│   └── dino_indexer.py           DINOv2 CLS tokens → FAISS
│
├── retrieval/                  # query-time retrievers
│   ├── base.py                   BaseRetriever + RetrievalResult
│   ├── color_histogram.py        wraps color feature functions
│   ├── sift.py                   SIFT + Lowe + RANSAC
│   ├── vlad.py                   VLAD with cosine ranking
│   ├── dino.py                   DINOv2 + FAISS cosine
│   ├── region_sift.py            SIFT + RANSAC + localization polygon
│   └── fusion.py                 Reciprocal Rank Fusion
│
├── webapp/                     # Flask application
│   ├── app.py, routes.py
│   ├── templates/                index, results
│   └── static/                   CSS + JS (region selector, localization overlay)
│
└── scripts/
    ├── download_dataset.py       Oxford Buildings download
    ├── preprocess.py             resize to 256×256, write metadata.json
    └── build_index.py            master index builder
```

## Retrieval Methods — Summary

| Method | Feature | Similarity | Query time (5k images, CPU) |
|---|---|---|---:|
| `color_global` | 2D H-S histogram, 30×32 bins → 960-dim | `cv2.HISTCMP_CORREL` | ~15 ms |
| `color_block` | 2×2 grid × 960 = 3840-dim | `cv2.HISTCMP_CORREL` | ~20 ms |
| `vlad` | SIFT aggregated via K=64 visual words + PCA to 256-dim | cosine (matrix multiply) | ~15 ms |
| `sift` | 500 SIFT keypoints + Lowe ratio + RANSAC | RANSAC inlier count | ~5 s |
| `dino` | DINOv2-small CLS token (384-dim) | cosine via FAISS `IndexFlatIP` | ~200 ms |
| `region_sift` | SIFT from cropped region + RANSAC homography + polygon | RANSAC inlier count | ~1 s |
| `fusion` | Any subset of the above | Reciprocal Rank Fusion, `k=60` | max of subset |

## Results

Averaged Precision@10 across five Oxford landmark queries (filename-prefix matching):

| Method | P@10 |
|---|---:|
| Global HSV | 14% |
| Block HSV | 16% |
| VLAD | 18% |
| SIFT + RANSAC | 34% |
| DINOv2-Small | 80% |
| RRF (DINOv2 weighted 3×) | 82% |

See the project report for full discussion of failure modes and the fusion sweep.

## Future Work

- Batch evaluation on Oxford5k's official 55-query ground-truth set (mAP computation)
- Scale beyond 10k images via FAISS IVF / HNSW
- Replace handcrafted SIFT with learned local features (SuperPoint, DISK, LoFTR)
- Vision-language queries via CLIP embedding space
