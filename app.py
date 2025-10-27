from flask import Flask, request, jsonify, render_template
import os, tempfile, glob, sqlite3, cv2
from utils.db_ops import init_db, add_video, add_scene, load_all_scenes, get_video_name
from utils.video_hash import video_to_scene_features, md5sum
from utils.indexer import GlobalIndex
import subprocess, platform
from utils.config_helper import load_config, save_config


def hamming_from_faiss_bin(Dbin_value: int) -> int:
    return int(Dbin_value)

def l2_from_faiss(D_value: float) -> float:
    return float(D_value)

def evaluate_matches(scene_feats):
    """
    Compare a new video's scenes against DB index
    and summarize similarity ratio.
    """
    per_scene = []
    votes = {}

    for sc in scene_feats:
        ph = sc["phash"]
        hist = sc["hist"]

        Dbin, Ibin, Dl2, Il2 = INDEX.search_scene(ph, hist, k=1)
        best_bin = INDEX.idx_to_meta(Ibin)
        best_l2 = INDEX.idx_to_meta(Il2)

        ham = hamming_from_faiss_bin(Dbin) if best_bin else 999
        l2 = l2_from_faiss(Dl2) if best_l2 else 999.0

        bin_ok = ham <= PHASH_HAMMING_MAX
        l2_ok = l2 <= HIST_L2_MAX

        chosen_meta = None
        if bin_ok and l2_ok and best_bin and best_l2 and (best_bin["video_id"] == best_l2["video_id"]):
            chosen_meta = best_bin

        if chosen_meta:
            vid = chosen_meta["video_id"]
            votes[vid] = votes.get(vid, 0) + 1

        per_scene.append({
            "scene_idx": sc["scene_idx"],
            "best_hamming": ham,
            "best_l2": l2,
            "bin_match_video": best_bin["video_name"] if best_bin else None,
            "l2_match_video": best_l2["video_name"] if best_l2 else None,
            "accepted_video": chosen_meta["video_name"] if chosen_meta else None,
        })

    # Summarize results
    total_scenes = max(1, len(scene_feats))
    top_vid, top_count = None, 0
    for vid, c in votes.items():
        if c > top_count:
            top_vid, top_count = vid, c

    ratio = top_count / total_scenes if total_scenes else 0.0
    summary = {
        "total_scenes": total_scenes,
        "top_video_id": top_vid,
        "top_video_name": get_video_name(top_vid) if top_vid else None,
        "matched_scenes": int(top_count),
        "match_ratio": round(ratio, 3),
    }
    return per_scene, summary


# ---------- CONFIG ----------
SCENE_THRESHOLD = 10.0
SCENE_MIN_LEN_SEC = 0.3
PHASH_HAMMING_MAX = 5
HIST_L2_MAX = 0.1
DUPLICATE_RATIO = 0.9

app = Flask(__name__)
init_db()

INDEX = GlobalIndex()
INDEX.build_from_db()
print(f"✅ Index built with {len(INDEX.scene_ids)} scenes from DB")

# ----------- ROUTES -----------

@app.route("/")
def index():
    return render_template("index.html")


# ---------- LOAD DIRECTORY ----------
@app.route("/load_dir", methods=["POST"])
def load_directory():
    data = request.get_json()
    video_dir = data.get("path")
    if not video_dir or not os.path.isdir(video_dir):
        return jsonify({"status": "error", "message": "Invalid directory path"}), 400

    # Save last loaded path
    cfg = load_config()
    cfg["last_dir"] = video_dir
    save_config(cfg)

    import glob
    video_paths = []
    for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv"):
        video_paths.extend(glob.glob(os.path.join(video_dir, ext)))

    if not video_paths:
        return jsonify({"status": "error", "message": "No videos found"}), 400

    results = []
    for path in video_paths:
        name = os.path.basename(path)
        md5 = md5sum(path)
        con = sqlite3.connect("data/fingerprints.sqlite")
        cur = con.cursor()
        cur.execute("SELECT id FROM videos WHERE md5=?", (md5,))
        existing = cur.fetchone()
        con.close()
        if existing:
            results.append({"file": name, "status": "already in DB"})
            continue

        # Extract scene fingerprints
        scenes = video_to_scene_features(path, threshold=SCENE_THRESHOLD, min_scene_len_sec=SCENE_MIN_LEN_SEC)
        cap = cv2.VideoCapture(path)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()

        vid = add_video(name, frames)
        con = sqlite3.connect("data/fingerprints.sqlite")
        cur = con.cursor()
        cur.execute("UPDATE videos SET md5=?, file_path=? WHERE id=?", (md5, path, vid))
        con.commit()
        con.close()

        for sc in scenes:
            ph_bytes = sc["phash"].tobytes()
            add_scene(vid, sc["scene_idx"], sc["start"], sc["end"], ph_bytes, sc["hist"])

        results.append({"file": name, "status": f"stored {len(scenes)} scenes"})

    INDEX.build_from_db()
    return jsonify({"status": "done", "videos": results})

# ---------- OPEN LOCAL FILE EXPLORER ----------
@app.route("/open_local", methods=["GET"])
def open_local():
    path = request.args.get("path")
    if not path or not os.path.exists(path):
        return jsonify({"status": "error", "message": "Invalid file path"}), 400

    abs_path = os.path.abspath(path)
    try:
        if platform.system() == "Darwin":  # macOS
            subprocess.run(["open", abs_path])
        elif platform.system() == "Windows":
            subprocess.run(["explorer", abs_path])
        else:  # Linux
            subprocess.run(["xdg-open", abs_path])
        return jsonify({"status": "ok", "message": f"Opened {abs_path}"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


# ---------- CHECK NEW VIDEO ----------
@app.route("/check_video", methods=["POST"])
def check_video():
    file = request.files.get("video")
    if not file:
        return jsonify({"status": "error", "message": "No file provided"}), 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    scenes = video_to_scene_features(tmp_path, threshold=SCENE_THRESHOLD, min_scene_len_sec=SCENE_MIN_LEN_SEC)
    os.remove(tmp_path)

    if not scenes:
        return jsonify({"status": "error", "message": "No scenes extracted"}), 400

    matches_detail, summary = evaluate_matches(scenes)
    if summary["match_ratio"] >= DUPLICATE_RATIO:
        # find full path of matched video
        con = sqlite3.connect("data/fingerprints.sqlite")
        cur = con.cursor()
        cur.execute("SELECT file_path FROM videos WHERE id=?", (summary["top_video_id"],))
        row = cur.fetchone()
        con.close()

        match_path = row[0] if row else None

        return jsonify({
            "status": "duplicate",
            "message": f"⚠️ Similar to {summary['top_video_name']} "
                    f"({summary['matched_scenes']}/{summary['total_scenes']} scenes, ratio={summary['match_ratio']})",
            "match_path": match_path
        })
    else:
        return jsonify({
            "status": "unique",
            "message": f"✅ Unique video. No close match found in DB.",
            "matches": {"summary": summary, "details": matches_detail}
        })

@app.route("/config")
def get_config():
    return jsonify(load_config())

# ---------- ADD UNIQUE VIDEO TO DB ----------
@app.route("/add_checked", methods=["POST"])
def add_checked():
    file = request.files.get("video")
    if not file:
        return jsonify({"status": "error", "message": "No file provided"}), 400

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    md5 = md5sum(tmp_path)
    name = file.filename
    save_path = os.path.join("data/videos", name)
    os.makedirs("data/videos", exist_ok=True)
    os.replace(tmp_path, save_path)

    scenes = video_to_scene_features(save_path, threshold=SCENE_THRESHOLD, min_scene_len_sec=SCENE_MIN_LEN_SEC)
    cap = cv2.VideoCapture(save_path)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cap.release()

    vid = add_video(name, frames)
    con = sqlite3.connect("data/fingerprints.sqlite")
    cur = con.cursor()
    cur.execute("UPDATE videos SET md5=?, file_path=? WHERE id=?", (md5, save_path, vid))
    con.commit()
    con.close()

    for sc in scenes:
        ph_bytes = sc["phash"].tobytes()
        add_scene(vid, sc["scene_idx"], sc["start"], sc["end"], ph_bytes, sc["hist"])

    INDEX.build_from_db()
    return jsonify({"status": "added", "message": f"✅ Added {name} to DB with {len(scenes)} scenes."})


if __name__ == "__main__":
    app.run(port=5000, debug=True)
