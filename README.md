# ImageGoogle

Content-based image retrieval system for the Northwestern University EE332 Digital Image Processing final project.

## Overview

ImageGoogle retrieves visually similar images from an image database using three different feature extraction methods:

1. Global HSV Color Histogram
2. Block-Based HSV Color Histogram
3. DINOv2-Small pretrained visual embeddings

## Dataset

This project uses the **Caltech-101** image dataset, which contains 9,000+ images across 101 object categories and a background category.

- **Dataset:** Caltech-101
- **Source:** California Institute of Technology
- **Official Website:** https://data.caltech.edu/records/mzrjq-6wc02
- **Current Experiment:** 300 sampled images
- **Dataset Access:** Downloaded using `torchvision.datasets.Caltech101`

The dataset is not included in this repository. Users can download it from the official source or prepare it using `src/prepare_dataset.py`.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run from the project root directory.

Prepare the dataset:

```bash
python src/prepare_dataset.py
```

Global color histogram:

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

Replace example.jpg with an existing image filename.

## Preliminary Results

Single motorcycle query, Precision@10:

| Method | Precision@10 |
|---|---:|
| Global Histogram | 90% |
| Block Histogram | 50% |
| DINOv2-Small | 100% |

These are preliminary single-query results, not dataset-wide averages.

## Future Work

- Batch evaluation
- ORB/SIFT feature matching
- Region-based image retrieval
- Automatic image clustering
- Efficient indexing
- Web interface
- Larger image database
