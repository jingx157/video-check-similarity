import numpy as np

try:
    import faiss
except ImportError:
    faiss = None
    print("⚠️ FAISS not found — using NumPy fallback (slower).")

from collections import defaultdict
from .db_ops import load_all_scenes, get_video_name


class GlobalIndex:
    """Holds FAISS or NumPy indices for scene matching."""

    def __init__(self):
        self.has_faiss = faiss is not None
        if self.has_faiss:
            self.bin_index = faiss.IndexBinaryFlat(64)
            self.l2_index = faiss.IndexFlatL2(512)
        else:
            self.phashes = []
            self.hists = []
        self.scene_ids = []
        self.video_ids = []

    def build_from_db(self):
        rows = load_all_scenes()
        if not rows:
            return
        self.scene_ids.clear()
        self.video_ids.clear()

        bin_vecs = []
        l2_vecs = []

        for scene_id, vid, sidx, s, e, ph_bytes, hist in rows:
            bin_vecs.append(np.frombuffer(ph_bytes, dtype=np.uint8)[None, :])
            l2_vecs.append(hist.astype("float32")[None, :])
            self.scene_ids.append(scene_id)
            self.video_ids.append(vid)

        bin_arr = np.concatenate(bin_vecs, axis=0)
        l2_arr = np.concatenate(l2_vecs, axis=0)

        if self.has_faiss:
            self.bin_index.reset()
            self.l2_index.reset()
            self.bin_index.add(bin_arr)
            self.l2_index.add(l2_arr)
        else:
            self.phashes = bin_arr
            self.hists = l2_arr

    def add_batch(self, scene_ids, video_ids, phashes_packed, hists):
        self.scene_ids.extend(scene_ids)
        self.video_ids.extend(video_ids)
        if self.has_faiss:
            self.bin_index.add(phashes_packed)
            self.l2_index.add(hists.astype("float32"))
        else:
            if len(phashes_packed.shape) == 1:
                phashes_packed = phashes_packed[None, :]
            self.phashes = np.vstack([self.phashes, phashes_packed]) if len(self.phashes) else phashes_packed
            self.hists = np.vstack([self.hists, hists]) if len(self.hists) else hists

    def search_scene(self, phash_packed: np.ndarray, hist_vec: np.ndarray, k=1):
        if self.has_faiss:
            Dbin, Ibin = self.bin_index.search(phash_packed.reshape(1, -1), k)
            Dl2, Il2 = self.l2_index.search(hist_vec.reshape(1, -1).astype("float32"), k)
            return Dbin[0][0], Ibin[0][0], Dl2[0][0], Il2[0][0]
        else:
            # NumPy fallback
            xor = np.bitwise_xor(self.phashes, phash_packed)
            hammings = np.sum(np.unpackbits(xor, axis=1), axis=1)
            Dbin = hammings.min()
            Ibin = hammings.argmin()

            dists = np.linalg.norm(self.hists - hist_vec[None, :], axis=1)
            Dl2 = dists.min()
            Il2 = dists.argmin()
            return Dbin, Ibin, Dl2, Il2

    def idx_to_meta(self, idx):
        if idx < 0 or idx >= len(self.scene_ids):
            return None
        return {
            "scene_id": self.scene_ids[idx],
            "video_id": self.video_ids[idx],
            "video_name": get_video_name(self.video_ids[idx]),
            "row_index": idx,
        }
