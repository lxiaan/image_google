import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from flask import Flask

import config


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = "dev-secret-change-in-prod"
    app.config["UPLOAD_FOLDER"] = config.UPLOAD_FOLDER
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB

    os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)

    # Load indexes and retrievers once at startup
    retrievers = {}
    index_dir = config.INDEX_DIR

    def _try_load(name, cls, *args):
        try:
            r = cls(*args) if args else cls()
            r.load()
            retrievers[name] = r
            print(f"  [{name}] loaded")
        except Exception as e:
            print(f"  [{name}] skipped: {e}")

    print("Loading retrievers …")
    if os.path.exists(os.path.join(index_dir, "color_global.pkl")):
        from retrieval.color_histogram import ColorHistogramRetriever
        _try_load("color_global", ColorHistogramRetriever, "global")

    if os.path.exists(os.path.join(index_dir, "color_block.pkl")):
        from retrieval.color_histogram import ColorHistogramRetriever
        _try_load("color_block", ColorHistogramRetriever, "block")

    if os.path.exists(os.path.join(index_dir, "rag_descriptions.pkl")):
        from retrieval.rag import RAGRetriever
        _try_load("rag", RAGRetriever)

    if os.path.exists(os.path.join(index_dir, "orb_descriptors.pkl")):
        from retrieval.orb_sift import ORBSIFTRetriever
        _try_load("orb",  ORBSIFTRetriever, "orb")
        _try_load("sift", ORBSIFTRetriever, "sift")
        from retrieval.region_sift import RegionSIFTRetriever
        _try_load("region_sift", RegionSIFTRetriever)

    if os.path.exists(os.path.join(index_dir, "vlad.pkl")):
        from retrieval.vlad import VLADRetriever
        _try_load("vlad", VLADRetriever)

    if os.path.exists(os.path.join(index_dir, "faiss_dino.index")):
        from retrieval.dino import DINOv2Retriever
        _try_load("dino", DINOv2Retriever)

    app.config["RETRIEVERS"] = retrievers

    # Serve processed images
    from flask import send_from_directory

    @app.route("/images/<path:filename>")
    def serve_image(filename):
        return send_from_directory(config.PROCESSED_DIR, filename)

    from webapp.routes import bp
    app.register_blueprint(bp)

    return app


if __name__ == "__main__":
    create_app().run(debug=True, port=5000)
