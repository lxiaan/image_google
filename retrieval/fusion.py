from concurrent.futures import ThreadPoolExecutor

import config
from retrieval.base import BaseRetriever, RetrievalResult


def reciprocal_rank_fusion(ranked_lists, k=60):
    scores = {}
    best = {}

    for ranked in ranked_lists:
        for result in ranked:
            scores[result.img_id] = scores.get(result.img_id, 0.0) + 1.0 / (k + result.rank + 1)
            if result.img_id not in best:
                best[result.img_id] = result

    ordered = sorted(scores, key=lambda x: -scores[x])
    return [
        RetrievalResult(
            img_id=img_id,
            score=scores[img_id],
            path=best[img_id].path,
            rank=rank,
        )
        for rank, img_id in enumerate(ordered)
    ]


class FusionRetriever(BaseRetriever):
    def __init__(self, retrievers):
        self.retrievers = retrievers

    def query(self, query_img_path, top_k=config.TOP_K, region=None):
        fetch_k = top_k * 3

        def run(r):
            return r.query(query_img_path, top_k=fetch_k, region=region)

        with ThreadPoolExecutor(max_workers=len(self.retrievers)) as ex:
            ranked_lists = list(ex.map(run, self.retrievers))

        return reciprocal_rank_fusion(ranked_lists)[:top_k]
