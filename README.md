# ImageGoogle

Content-based image retrieval system for the Northwestern University EE332 Digital Image Processing final project.

## Overview

ImageGoogle retrieves visually similar images from an image database using multiple feature extraction methods, exposed through both CLI tools and a Flask web interface.

**Retrieval methods:**

1. Global HSV Color Histogram
2. Block-Based HSV Color Histogram
3. DINOv2-Small pretrained visual embeddings
4. ORB keypoint matching
5. SIFT keypoint matching
6. Region-Based SIFT with RANSAC (localizes the matched object)
7. Rank-fusion across any combination of the above

**Additional features:**

- Automatic clustering (K=50 MiniBatchKMeans over DINOv2 embeddings)
- FAISS indexing for dense embeddings
- Color-histogram pre-filter for keypoint methods
- Web UI with drag-and-drop upload, bounding-box region selection, cluster context panel, and polygon overlays marking localized matches

## Dataset

Two datasets are supported:

- **Oxford Buildings 5k** (5,062 images, 11 landmarks) — classical image retrieval benchmark with ground truth queries. Downloaded via `scripts/download_dataset.py`.
- **Caltech-101** (300 sampled images in current experiments; 9,000+ available) — object category dataset. Downloaded via `src/prepare_dataset.py`.

Neither dataset is included in this repository.

## Installation

```bash
pip install -r requirements.txt
```

Tested on macOS and Linux with Python 3.11.

## Usage

Run all commands from the project root directory.

### Option A — CLI (standalone scripts in `src/`)

Prepare the Caltech-101 sample (300 images):

```bash
python src/prepare_dataset.py
```

Query with global color histogram:

```bash
python src/search.py --query data/images/example.jpg --method global
```

Block-based histogram:

```bash
python src/search.py --query data/images/example.jpg --method block
```

DINOv2-Small:

```bash
python src/dinov2_search.py --query data/images/example.jpg
```

### Option B — Web application

Download Oxford Buildings 5k:

```bash
PYTHONPATH=. python scripts/download_dataset.py --dataset oxford
```

Resize images and build `metadata.json`:

```bash
PYTHONPATH=. python scripts/preprocess.py
```

Build all indexes (DINOv2 + clusters + color histograms + ORB/SIFT):

```bash
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=. python scripts/build_index.py \
    --methods dino cluster color_global color_block orb
```

On a Mac without GPU this takes ~5 minutes total. The DINOv2 pass dominates (~3.5 min for 5,000 images).

Launch the web app:

```bash
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false PYTHONPATH=. python webapp/app.py
```

Open http://localhost:5000, drag in an image, pick a method, optionally enable "region selection" and drag a bounding box on the uploaded image, submit.

## Project Structure

```
image_google/
├── src/                        # standalone CLI tools (Jason)
│   ├── prepare_dataset.py        Caltech-101 download
│   ├── extract_features.py       color histogram feature functions
│   ├── search.py                 CLI search (color methods)
│   └── dinov2_search.py          CLI search (DINOv2)
│
├── indexing/                   # offline index builders
│   ├── color_indexer.py          builds global + block histogram indexes
│   ├── dino_indexer.py           DINOv2 CLS tokens → FAISS
│   ├── orb_sift_indexer.py       ORB + SIFT descriptors per image
│   ├── cluster_indexer.py        K-means over DINOv2 embeddings
│   └── rag_indexer.py            (optional) BLIP captions + sentence embeddings
│
├── retrieval/                  # query-time retrievers
│   ├── base.py                   BaseRetriever + RetrievalResult dataclass
│   ├── color_histogram.py        wraps src/extract_features.py
│   ├── dino.py                   DINOv2 + FAISS cosine
│   ├── orb_sift.py               keypoint matching with color pre-filter
│   ├── region_sift.py            SIFT + RANSAC + localization polygon
│   ├── fusion.py                 reciprocal rank fusion
│   └── rag.py                    (optional) caption similarity
│
├── webapp/                     # Flask application
│   ├── app.py, routes.py
│   ├── templates/                index, results
│   └── static/                   CSS + JS (region selector, localization overlay)
│
├── scripts/
│   ├── download_dataset.py       Oxford/Paris Buildings
│   ├── preprocess.py             resize to 256×256, write metadata.json
│   └── build_index.py            master index builder
│
├── config.py                   # paths, hyperparameters
└── requirements.txt
```

## Retrieval Methods — Summary

| Method | Feature | Similarity | Speed (5k images, CPU) |
|---|---|---|---:|
| `color_global` | 2D HS histogram, 30×32 bins → 960-dim | `cv2.HISTCMP_CORREL` | ~50 ms |
| `color_block` | 2×2 grid × 960 = 3840-dim | `cv2.HISTCMP_CORREL` | ~70 ms |
| `dino` | DINOv2-small CLS token (384-dim) | cosine via FAISS `IndexFlatIP` | ~200 ms |
| `orb` | 500 ORB keypoints, 32-byte descriptors | Hamming + color pre-filter | ~500 ms |
| `sift` | 500 SIFT keypoints, 128-dim descriptors | FLANN + Lowe ratio + pre-filter | ~800 ms |
| `region_sift` | SIFT from cropped region + RANSAC homography | RANSAC inlier count | ~1.2 s |
| `fusion` | Combines any subset of the above | Reciprocal rank fusion (k=60) | max of subset |

## Preliminary Results

Single motorcycle query on Caltech-101 (300 images), Precision@10:

| Method | Precision@10 |
|---|---:|
| Global Histogram | 90% |
| Block Histogram | 50% |
| DINOv2-Small | 100% |

Preliminary single-query results; full dataset mAP evaluation on Oxford5k ground-truth queries is pending.

## Future Work

- Batch evaluation on Oxford5k ground-truth query set (mAP computation)
- Bag-of-Visual-Words with inverted index (classical IR-style indexing)
- Learned local features (SuperPoint, DISK)
- Scale beyond 10k images using FAISS IVF / HNSW
