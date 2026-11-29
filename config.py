import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR        = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR  = os.path.join(BASE_DIR, "data", "processed")
METADATA_PATH  = os.path.join(BASE_DIR, "data", "metadata.json")
INDEX_DIR      = os.path.join(BASE_DIR, "indexes")

IMG_SIZE       = (256, 256)
CROP_SIZE      = (224, 224)

DINO_MODEL     = "facebook/dinov2-small"
DINO_DIM       = 384
DINO_BATCH     = 16

BOVW_K         = 1000
BOVW_MAX_SIFT  = 500

COLOR_BINS     = 32
COLOR_BLOCKS   = 4   # grid is COLOR_BLOCKS × COLOR_BLOCKS

VLAD_K         = 64
VLAD_DIM_FINAL = 256
VLAD_SAMPLE_PER_IMG = 100  # SIFT descriptors sampled per image for center training

FAISS_NLIST    = 100
FAISS_NPROBE   = 10

CLUSTER_K      = 50

RAG_MODEL      = "Salesforce/blip-image-captioning-base"
RAG_EMBED_MODEL = "all-MiniLM-L6-v2"

UPLOAD_FOLDER  = os.path.join("/tmp", "image_google_uploads")
TOP_K          = 20
