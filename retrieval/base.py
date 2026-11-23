from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class RetrievalResult:
    img_id: int
    score: float          # higher = more similar
    path: str             # relative path from project root
    cluster_id: int
    rank: int
    localization: Optional[list] = None  # [[x,y]×4] normalized [0,1] in DB image coords


class BaseRetriever:
    name: str = ""

    def load(self) -> None:
        raise NotImplementedError

    def query(
        self,
        query_img_path: str,
        top_k: int = 20,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[RetrievalResult]:
        """
        region: (x1, y1, x2, y2) pixel coords into the original image, or None.
        Returns top_k results sorted by descending score.
        """
        raise NotImplementedError

    def _crop(self, img_path: str, region: Optional[Tuple[int, int, int, int]]):
        """Return PIL Image, cropped to region if provided."""
        from PIL import Image
        img = Image.open(img_path).convert("RGB")
        if region is not None:
            x1, y1, x2, y2 = region
            img = img.crop((x1, y1, x2, y2))
        return img
