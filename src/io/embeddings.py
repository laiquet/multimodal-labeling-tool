"""
Image embeddings for "find similar images" and near-duplicate detection.

Backends:
    clip    OpenAI CLIP ViT-B/32 (pip package `clip`, torch). The first use
            downloads the model (~340 MB) to ~/.cache/clip.
    basic   no download, no GPU: colour histogram + a small grey thumbnail.
            Good for near-duplicates and similar framing, not for content.

Vectors are L2-normalised, so cosine similarity is a dot product. A cache
file (npz) keeps vectors per (path, size, mtime) so only new or changed
images are embedded again.
"""
import logging
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

BACKENDS = ("clip", "basic")


def clip_available() -> bool:
    try:
        import clip  # noqa: F401
        import torch  # noqa: F401
        return True
    except ImportError:
        return False
    except Exception as e:  # e.g. OSError: a torch DLL is blocked or broken
        log.warning(f"CLIP unavailable: {e}")
        return False


def _file_key(path: str) -> str:
    try:
        st = os.stat(path)
        return f"{path}|{st.st_size}|{int(st.st_mtime)}"
    except OSError:
        return f"{path}|missing"


def _basic_vector(image: np.ndarray) -> np.ndarray:
    import cv2
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = image[..., :3]
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    hist = hist / (hist.sum() or 1)
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(grey, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    vec = np.concatenate([np.sqrt(hist) * 4.0, thumb / 16.0]).astype(np.float32)
    return vec / (np.linalg.norm(vec) or 1.0)


class Embedder:
    def __init__(self, backend: str = "clip", device: Optional[str] = None, cache_file: Optional[str] = None):
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}")
        if backend == "clip" and not clip_available():
            raise RuntimeError("CLIP is not installed (pip install git+https://github.com/openai/CLIP)")
        self.backend = backend
        self.device = device
        self.cache_file = cache_file
        self._model = None
        self._preprocess = None
        self._cache: Dict[str, np.ndarray] = {}
        self._load_cache()

    # -- cache ---------------------------------------------------------------------
    def _load_cache(self):
        if not self.cache_file or not Path(self.cache_file).exists():
            return
        try:
            data = np.load(self.cache_file, allow_pickle=False)
            keys, vecs = data["keys"], data["vectors"]
            if str(data["backend"]) == self.backend:
                self._cache = {str(k): v for k, v in zip(keys, vecs)}
        except Exception as e:
            log.warning("Embedding cache unreadable (%s); starting fresh", e)

    def save_cache(self):
        if not self.cache_file or not self._cache:
            return
        Path(self.cache_file).parent.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self._cache), dtype=str)
        vecs = np.stack(list(self._cache.values()))
        tmp = self.cache_file + ".tmp.npz"
        np.savez_compressed(tmp, keys=keys, vectors=vecs, backend=np.array(self.backend))
        os.replace(tmp, self.cache_file)

    # -- model -----------------------------------------------------------------------
    def _ensure_model(self):
        if self.backend != "clip" or self._model is not None:
            return
        import clip
        import torch
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self._model, self._preprocess = clip.load("ViT-B/32", device=device)
        self._model.eval()

    def _embed_images(self, images: List[np.ndarray]) -> np.ndarray:
        if self.backend == "basic":
            return np.stack([_basic_vector(img) for img in images])
        import torch
        from PIL import Image
        import cv2
        batch = []
        for img in images:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if img.dtype != np.uint8:
                img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            batch.append(self._preprocess(Image.fromarray(cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB))))
        with torch.no_grad():
            feats = self._model.encode_image(torch.stack(batch).to(self.device)).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats.cpu().numpy().astype(np.float32)

    def embed_paths(self, paths: Sequence[str], progress: Optional[Callable[[int, int], bool]] = None,
                    batch: int = 16) -> Dict[str, np.ndarray]:
        """path -> vector for every readable image (cached ones are not recomputed)."""
        from .image_io import imread
        out: Dict[str, np.ndarray] = {}
        todo: List[Tuple[str, str]] = []
        for path in paths:
            key = _file_key(path)
            if key in self._cache:
                out[path] = self._cache[key]
            else:
                todo.append((path, key))
        if todo:
            self._ensure_model()
        done = len(paths) - len(todo)
        for start in range(0, len(todo), batch):
            if progress and not progress(done, len(paths)):
                break
            chunk = todo[start:start + batch]
            images, keep = [], []
            for path, key in chunk:
                img = imread(path)
                if img is None:
                    log.warning("Embeddings: could not read %s", path)
                    continue
                images.append(img)
                keep.append((path, key))
            if images:
                for (path, key), vec in zip(keep, self._embed_images(images)):
                    self._cache[key] = vec
                    out[path] = vec
            done += len(chunk)
        if progress:
            progress(len(paths), len(paths))
        return out


def similar(vectors: Dict[str, np.ndarray], query: str, k: int = 20) -> List[Tuple[str, float]]:
    """The k images most similar to `query` (itself excluded), best first."""
    if query not in vectors:
        return []
    paths = [p for p in vectors if p != query]
    if not paths:
        return []
    mat = np.stack([vectors[p] for p in paths])
    scores = mat @ vectors[query]
    order = np.argsort(-scores)[:k]
    return [(paths[i], float(scores[i])) for i in order]


def near_duplicates(vectors: Dict[str, np.ndarray], threshold: float = 0.95,
                    limit: int = 5000) -> List[Tuple[str, str, float]]:
    """Pairs with cosine similarity >= threshold, most similar first."""
    paths = list(vectors)
    if len(paths) < 2:
        return []
    mat = np.stack([vectors[p] for p in paths])
    pairs = []
    block = 512
    for start in range(0, len(paths), block):
        sims = mat[start:start + block] @ mat.T
        rows, cols = np.nonzero(sims >= threshold)
        for r, c in zip(rows, cols):
            i = start + r
            if c > i:
                pairs.append((paths[i], paths[c], float(sims[r, c])))
        if len(pairs) > limit * 2:
            break
    pairs.sort(key=lambda t: -t[2])
    return pairs[:limit]


def duplicate_groups(pairs: List[Tuple[str, str, float]]) -> List[List[str]]:
    """Connected groups of near-duplicates (union-find over the pairs)."""
    parent: Dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b, _ in pairs:
        parent[find(a)] = find(b)
    groups: Dict[str, List[str]] = {}
    for x in parent:
        groups.setdefault(find(x), []).append(x)
    return sorted((sorted(g) for g in groups.values() if len(g) > 1), key=len, reverse=True)
