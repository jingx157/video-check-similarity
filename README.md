# Video Similarity Checker (Scenes + FAISS)

A Flask web app that:
- Detects **scenes** using PySceneDetect (content-aware shot detection)
- Extracts a **pHash** (64-bit perceptual hash) and a **color histogram vector** (512 dims) from each scene's keyframe
- Indexes the vectors with **FAISS** for **fast similarity search**
- On upload, compares the incoming video's scenes against the database to detect **duplicates or scene overlaps**

## Stack
- Flask, OpenCV, Pillow, ImageHash
- PySceneDetect for scene/shot boundaries
- FAISS (binary index for pHash, L2 index for histograms)
- SQLite for metadata + fingerprints

## Install
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

## How it works
1. **Startup**: loads all stored scene fingerprints from SQLite and (re)builds FAISS indices.
2. **Upload**: runs scene detection on the video, extracts a middle-frame from each scene, computes pHash + 8×8×8 RGB histogram (normalized).
3. **Match**:
   - Binary Hamming search on pHash (FAISS IndexBinaryFlat(64), threshold=10 bits).
   - L2 search on color histogram (IndexFlatL2(512), threshold ~0.6 distance).
   - A scene is considered matched if **either** measure is within threshold (OR) *and* the other is not wildly off.
4. **Decision**: If enough scenes have matches to the same existing video (e.g., ≥70%), it's flagged as **duplicate/overlap**.
5. **Insert**: If not duplicate, inserts video + scene fingerprints into SQLite and updates FAISS in-memory indices.

## Tuning
- `SCENE_THRESHOLD`: PySceneDetect content detector threshold (default 27.0).
- `PHASH_HAMMING_MAX`: max allowed Hamming distance for pHash to count as a match (default 10).
- `HIST_L2_MAX`: max allowed L2 distance between histograms to count as a match (default 0.6).
- `DUPLICATE_RATIO`: fraction of matched scenes indicating duplication/overlap (default 0.7).
- `SCENE_MIN_LEN_SEC`: ignore overly short scenes (default 0.6s).

Edit these in `app.py` under CONFIG.

## Notes
- This project avoids deep models to stay lightweight and offline-friendly.
- For even better robustness (logos/watermarks/crops), you can add ORB/SIFT keypoint matching or CLIP embeddings.
- FAISS indices are **rebuilt at startup** from DB to keep code simple. For very large datasets, persist the index to disk.

## CLI Preprocessing (optional)
You can pre-index an existing folder of videos:
```bash
python utils/cli_preindex.py --folder /path/to/videos
```
