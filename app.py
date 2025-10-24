from flask import Flask, render_template, request, jsonify
import os, tempfile, cv2, numpy as np
from utils.db_ops import init_db, add_video, add_scene, load_all_scenes, get_scene_counts_by_video, get_video_name
from utils.video_hash import video_to_scene_features
from utils.indexer import GlobalIndex
import hashlib
import shutil
import sqlite3



def md5sum(path: str) -> str:
    """Compute MD5 checksum of a file in chunks (safe for large videos)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- CONFIG ----------
SCENE_THRESHOLD = 10.0      # PySceneDetect content detector threshold
SCENE_MIN_LEN_SEC = 0.3     # ignore ultra-short scenes
PHASH_HAMMING_MAX = 5      # <=10 bits considered close
HIST_L2_MAX = 0.1           # <=0.6 L2 considered close (tune for your data)
DUPLICATE_RATIO = 0.9     # >=70% of scenes match to same video -> duplicate

app = Flask(__name__)
init_db()

# Global in-memory FAISS indices
INDEX = GlobalIndex()
INDEX.build_from_db()
print(f"✅ Index built with {len(INDEX.scene_ids)} scenes from DB")


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/videos")
def videos():
    con = sqlite3.connect("data/fingerprints.sqlite")
    cur = con.cursor()
    cur.execute("SELECT id, name, created_at FROM videos ORDER BY id ASC")
    rows = cur.fetchall()
    con.close()

    counts = get_scene_counts_by_video()
    vids = []
    for vid, name, created_at in rows:
        vids.append({
            "id": vid,
            "name": name,
            "created_at": created_at,
            "scenes": counts.get(vid, 0)
        })
    return jsonify({"videos": vids})


def hamming_from_faiss_bin(Dbin_value: int) -> int:
    # For IndexBinaryFlat, D is an int count of differing bits (Hamming distance).
    return int(Dbin_value)

def l2_from_faiss(D_value: float) -> float:
    return float(D_value)

def evaluate_matches(scene_feats):
    """
    For each scene in the upload, find nearest neighbor in both indices.
    Returns per-scene best matches and a summary dict.
    """
    per_scene = []
    votes = {}  # video_id -> matched_scene_count

    for sc in scene_feats:
        ph = sc["phash"]
        hist = sc["hist"]
        Dbin, Ibin, Dl2, Il2 = INDEX.search_scene(ph, hist, k=1)

        best = {}
        # Binary match meta
        best_bin = INDEX.idx_to_meta(Ibin)
        best_l2 = INDEX.idx_to_meta(Il2)

        ham = hamming_from_faiss_bin(Dbin) if best_bin else 999
        l2 = l2_from_faiss(Dl2) if best_l2 else 999.0

        bin_ok = ham <= PHASH_HAMMING_MAX
        l2_ok = l2 <= HIST_L2_MAX

        chosen_meta = None
        if bin_ok and l2_ok and best_bin and best_l2 and (best_bin["video_id"] == best_l2["video_id"]):
            chosen_meta = best_bin  # both cues agree on the same video


        if chosen_meta:
            vid = chosen_meta["video_id"]
            votes[vid] = votes.get(vid, 0) + 1

        per_scene.append({
            "scene_idx": sc["scene_idx"],
            "best_hamming": ham,
            "best_l2": l2,
            "bin_match_video": best_bin["video_name"] if best_bin else None,
            "l2_match_video": best_l2["video_name"] if best_l2 else None,
            "accepted_video": chosen_meta["video_name"] if chosen_meta else None
        })

    # Compute winner & ratio
    total_scenes = max(1, len(scene_feats))
    top_vid = None
    top_count = 0
    for vid, c in votes.items():
        if c > top_count:
            top_vid, top_count = vid, c

    ratio = top_count / total_scenes if total_scenes else 0.0
    summary = {
        "total_scenes": total_scenes,
        "top_video_id": top_vid,
        "top_video_name": get_video_name(top_vid) if top_vid else None,
        "matched_scenes": int(top_count),
        "match_ratio": round(ratio, 3)
    }
    return per_scene, summary

@app.route("/upload", methods=["POST"])
def upload_video():
    file = request.files.get("video")
    if not file:
        return jsonify({"status": "error", "message": "No file provided"}), 400

    check_duplicate = request.form.get("check_duplicate", "true").lower() == "true"

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    # ✅ MD5-based duplicate check
    md5 = md5sum(tmp_path)
    con = sqlite3.connect("data/fingerprints.sqlite")
    cur = con.cursor()
    cur.execute("SELECT id, name, file_path FROM videos WHERE md5=?", (md5,))
    existing = cur.fetchone()
    con.close()

    if existing:
        os.remove(tmp_path)
        return jsonify({
            "status": "duplicate",
            "message": f"⚠️ Exact same file already exists in DB as '{existing[1]}'",
            "file_path": existing[2]
        })

    # Extract scene fingerprints
    scenes = video_to_scene_features(tmp_path, threshold=SCENE_THRESHOLD, min_scene_len_sec=SCENE_MIN_LEN_SEC)

    # Determine if index empty
    if getattr(INDEX, "has_faiss", False):
        need_bootstrap = getattr(INDEX, "bin_index", None) is None or INDEX.bin_index.ntotal == 0
    else:
        need_bootstrap = len(getattr(INDEX, "scene_ids", [])) == 0

    # Compare to existing
    matches_detail, summary = ([], {"match_ratio": 0.0})
    if check_duplicate and not need_bootstrap:
        matches_detail, summary = evaluate_matches(scenes)

    # Scene-level duplicate
    is_dup = check_duplicate and summary.get("match_ratio", 0.0) >= DUPLICATE_RATIO
    if is_dup:
        top_vid_id = summary["top_video_id"]
        con = sqlite3.connect("data/fingerprints.sqlite")
        cur = con.cursor()
        cur.execute("SELECT file_path, name FROM videos WHERE id=?", (top_vid_id,))
        row = cur.fetchone()
        con.close()

        os.remove(tmp_path)
        if row:
            return jsonify({
                "status": "duplicate",
                "message": f"⚠️ Similar/overlapping with: {row[1]} "
                           f"({summary['matched_scenes']}/{summary['total_scenes']} scenes, ratio={summary['match_ratio']})",
                "file_path": row[0],
                "matches": {"summary": summary, "details": matches_detail}
            })

    # ✅ Unique video: move to permanent folder
    save_dir = "data/videos"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, file.filename)
    shutil.move(tmp_path, save_path)

    # Save video info
    cap = cv2.VideoCapture(save_path)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()
    vid = add_video(file.filename, frames)

    # Update md5 + file_path
    con = sqlite3.connect("data/fingerprints.sqlite")
    cur = con.cursor()
    cur.execute("UPDATE videos SET md5=?, file_path=? WHERE id=?", (md5, save_path, vid))
    con.commit()
    con.close()

    # Add scenes to DB and index
    scene_ids, video_ids, ph_batch, hist_batch = [], [], [], []
    for sc in scenes:
        ph_bytes = sc["phash"].tobytes()
        add_scene(vid, sc["scene_idx"], sc["start"], sc["end"], ph_bytes, sc["hist"])
        scene_ids.append(-1)
        video_ids.append(vid)
        ph_batch.append(sc["phash"][None, :])
        hist_batch.append(sc["hist"][None, :])

    if ph_batch:
        ph_np = np.concatenate(ph_batch, axis=0)
        hist_np = np.concatenate(hist_batch, axis=0).astype("float32")
        INDEX.add_batch(scene_ids, video_ids, ph_np, hist_np)

    return jsonify({
        "status": "new",
        "message": f"✅ Unique video. Added with {len(scenes)} scenes.",
        "file_path": save_path,
        "matches": {"summary": summary, "details": matches_detail}
    })


if __name__ == "__main__":
    # Flask run
    app.run(port=5000, debug=True)
