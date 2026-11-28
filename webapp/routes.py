import json
import os
import uuid
from typing import Optional

from flask import Blueprint, current_app, jsonify, render_template, request, url_for

import config
from retrieval.fusion import FusionRetriever

bp = Blueprint("main", __name__)

ALLOWED_EXT = {"png", "jpg", "jpeg", "webp", "bmp"}


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def _parse_region(raw: str) -> Optional[tuple]:
    if not raw:
        return None
    try:
        parts = json.loads(raw)
        x1, y1, x2, y2 = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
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

    method      = request.form.get("method", "color_global")
    top_k       = min(50, max(1, int(request.form.get("top_k", config.TOP_K))))
    region_raw  = request.form.get("region", "")
    region      = _parse_region(region_raw)
    fusion_methods = request.form.getlist("fusion_methods")

    # pick retriever
    if method == "fusion" and fusion_methods:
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

    results = retriever.query(save_path, top_k=top_k, region=region)

    # cluster context
    cluster_payload = None
    metadata = None
    cluster_members_imgs = []
    query_cluster_id = results[0].cluster_id if results else -1

    try:
        import pickle
        with open(os.path.join(config.INDEX_DIR, "clusters_kmeans.pkl"), "rb") as f:
            cluster_payload = pickle.load(f)
        with open(config.METADATA_PATH) as f:
            metadata = json.load(f)
        members = cluster_payload["cluster_members"].get(query_cluster_id, [])[:6]
        cluster_members_imgs = [metadata[str(m)]["path"] for m in members]
    except Exception:
        pass

    return render_template(
        "results.html",
        results=results,
        method=method,
        top_k=top_k,
        region=region,
        query_img_url=url_for("main.serve_uploaded", filename=fname),
        query_cluster_id=query_cluster_id,
        cluster_members_imgs=cluster_members_imgs,
        methods=list(retrievers.keys()),
    )


@bp.route("/api/search", methods=["POST"])
def api_search():
    retrievers = current_app.config["RETRIEVERS"]
    data = request.get_json(force=True)
    # expects: {method, img_path, top_k, region}
    method = data.get("method", "color_global")
    img_path = data.get("img_path")
    top_k = int(data.get("top_k", config.TOP_K))
    region = data.get("region")
    if region:
        region = tuple(region)

    if method not in retrievers:
        return jsonify({"error": f"Method '{method}' not available"}), 400

    results = retrievers[method].query(img_path, top_k=top_k, region=region)
    return jsonify([
        {"img_id": r.img_id, "score": r.score, "path": r.path,
         "cluster_id": r.cluster_id, "rank": r.rank}
        for r in results
    ])


@bp.route("/api/clusters")
def api_clusters():
    try:
        import pickle
        with open(os.path.join(config.INDEX_DIR, "clusters_kmeans.pkl"), "rb") as f:
            cp = pickle.load(f)
        with open(config.METADATA_PATH) as f:
            meta = json.load(f)
        out = {}
        for c_id, rep_id in cp["cluster_representatives"].items():
            out[str(c_id)] = {
                "representative": meta[str(rep_id)]["path"],
                "count": len(cp["cluster_members"].get(c_id, [])),
            }
        return jsonify(out)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@bp.route("/uploads/<filename>")
def serve_uploaded(filename):
    from flask import send_from_directory
    return send_from_directory(config.UPLOAD_FOLDER, filename)
