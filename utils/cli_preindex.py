import argparse, os, cv2
from tqdm import tqdm
import numpy as np

from .db_ops import init_db, add_video, add_scene
from .video_hash import video_to_scene_features

def preindex_folder(folder):
    files = [f for f in os.listdir(folder) if f.lower().endswith(('.mp4','.mkv','.mov','.avi','.webm'))]
    for f in tqdm(files, desc="Indexing"):
        path = os.path.join(folder, f)
        cap = cv2.VideoCapture(path)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()

        scenes = video_to_scene_features(path)
        vid = add_video(f, frames)
        for sc in scenes:
            add_scene(
                vid, sc['scene_idx'], sc['start'], sc['end'],
                sc['phash'].tobytes(), sc['hist']
            )
    print("Done. Restart server to rebuild FAISS indices.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, help="Folder with videos to pre-index")
    args = parser.parse_args()
    init_db()
    preindex_folder(args.folder)
