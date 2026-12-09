import json
import os
import uuid

import cv2
import numpy as np
from flask import Blueprint, current_app, render_template, request, url_for, send_from_directory

import config
from retrieval.fusion import FusionRetriever

bp = Blueprint("main", __name__)

ALLOWED_EXT = {"png", "jpg", "jpeg", "webp", "bmp"}


def _allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def _dhash(path, size=8):
    """Perceptual difference hash. Returns 64-bit boolean array or None."""
    try:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        img = cv2.resize(img, (size + 1, size), interpolation=cv2.INTER_AREA)
        return (img[:, 1:] > img[:, :-1]).flatten()
    except Exception:
        return None


def _filter_self_matches(results, query_path, threshold=5):
    """Drop results whose dHash is within `threshold` bits of the query's dHash."""
    q_hash = _dhash(query_path)
    if q_hash is None:
        return results
    out = []
    for r in results:
        db_path = os.path.join(config.BASE_DIR, r.path)
        r_hash = _dhash(db_path)
        if r_hash is not None and int(np.sum(q_hash != r_hash)) <= threshold:
            continue
        out.append(r)
    return out


def _parse_region(raw):
    if not raw:
        return None
    try:
        x1, y1, x2, y2 = (int(v) for v in json.loads(raw))
        if x2 > x1 and y2 > y1:
            return (x1, y1, x2, y2)
    except Exception:
        pass
    return None


@bp.route("/")
def index():
    retrievers = current_app.config["RETRIEVERS"]
    return render_template("index.html", methods=list(retrievers.keys()))


@bp.route("/search", methods=["POST"])
def search():
    retrievers = current_app.config["RETRIEVERS"]

    if "image" not in request.files or request.files["image"].filename == "":
        return render_template("index.html", methods=list(retrievers.keys()),
                               error="No image uploaded.")

    file = request.files["image"]
    if not _allowed(file.filename):
        return render_template("index.html", methods=list(retrievers.keys()),
                               error="Unsupported file type.")

    ext = file.filename.rsplit(".", 1)[1].lower()
    fname = f"{uuid.uuid4().hex}.{ext}"
    save_path = os.path.join(config.UPLOAD_FOLDER, fname)
    file.save(save_path)

    method = request.form.get("method", "color_global")
    top_k = min(50, max(1, int(request.form.get("top_k", config.TOP_K))))
    region = _parse_region(request.form.get("region", ""))
    fusion_methods = request.form.getlist("fusion_methods")

    # A drawn region implies region-based search, regardless of dropdown
    if region is not None and "region_sift" in retrievers:
        retriever = retrievers["region_sift"]
        method = "region_sift"
    elif method == "fusion" and fusion_methods:
        sub = [retrievers[m] for m in fusion_methods if m in retrievers]
        if not sub:
            return render_template("index.html", methods=list(retrievers.keys()),
                                   error="No valid methods selected for fusion.")
        retriever = FusionRetriever(sub)
    elif method in retrievers:
        retriever = retrievers[method]
    else:
        return render_template("index.html", methods=list(retrievers.keys()),
                               error=f"Method '{method}' not available.")

    # Fetch extra so we can drop self-matches and still return top_k
    results = retriever.query(save_path, top_k=top_k + 5, region=region)
    results = _filter_self_matches(results, save_path)[:top_k]
    for new_rank, r in enumerate(results):
        r.rank = new_rank

    return render_template(
        "results.html",
        results=results,
        method=method,
        top_k=top_k,
        region=region,
        query_img_url=url_for("main.serve_uploaded", filename=fname),
        methods=list(retrievers.keys()),
    )


@bp.route("/uploads/<filename>")
def serve_uploaded(filename):
    return send_from_directory(config.UPLOAD_FOLDER, filename)
