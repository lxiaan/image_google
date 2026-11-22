from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import config
from retrieval.base import BaseRetriever, RetrievalResult


def reciprocal_rank_fusion(
    ranked_lists: List[List[RetrievalResult]],
    k: int = 60,
) -> List[RetrievalResult]:
    scores: Dict[int, float] = {}
    best: Dict[int, RetrievalResult] = {}

    for ranked in ranked_lists:
        for result in ranked:
            scores[result.img_id] = scores.get(result.img_id, 0.0) + 1.0 / (k + result.rank + 1)
            if result.img_id not in best:
                best[result.img_id] = result

    ordered = sorted(scores, key=lambda x: -scores[x])
    out = []
    for rank, img_id in enumerate(ordered):
        r = best[img_id]
        out.append(RetrievalResult(
            img_id=img_id,
            score=scores[img_id],
            path=r.path,
            cluster_id=r.cluster_id,
            rank=rank,
        ))
    return out


class FusionRetriever(BaseRetriever):
    name = "fusion"

    def __init__(self, retrievers: List[BaseRetriever], strategy: str = "rrf"):
        assert strategy in ("rrf",)
        self.retrievers = retrievers
        self.strategy = strategy

    def load(self) -> None:
        for r in self.retrievers:
            r.load()

    def query(
        self,
        query_img_path: str,
        top_k: int = config.TOP_K,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[RetrievalResult]:
        fetch_k = top_k * 3  # fetch more from each so fusion has candidates

        def run(r):
            return r.query(query_img_path, top_k=fetch_k, region=region)

        with ThreadPoolExecutor(max_workers=len(self.retrievers)) as ex:
            ranked_lists = list(ex.map(run, self.retrievers))

        return reciprocal_rank_fusion(ranked_lists)[:top_k]
