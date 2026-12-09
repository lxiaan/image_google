class RetrievalResult:
    def __init__(self, img_id, score, path, rank, localization=None):
        self.img_id = img_id
        self.score = score            # higher = more similar
        self.path = path              # relative path from project root
        self.rank = rank
        self.localization = localization  # [[x,y]×4] normalized [0,1] in DB image coords


class BaseRetriever:
    def load(self):
        raise NotImplementedError

    def query(self, query_img_path, top_k=20, region=None):
        """
        region: (x1, y1, x2, y2) pixel coords into the original image, or None.
        Returns top_k results sorted by descending score.
        """
        raise NotImplementedError

    def _crop(self, img_path, region):
        """Return PIL Image, cropped to region if provided."""
        from PIL import Image
        img = Image.open(img_path).convert("RGB")
        if region is not None:
            x1, y1, x2, y2 = region
            img = img.crop((x1, y1, x2, y2))
        return img
