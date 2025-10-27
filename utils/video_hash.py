import cv2
import numpy as np
from PIL import Image
import imagehash
import hashlib

def md5sum(path: str) -> str:
    """Compute MD5 hash of a file in chunks to avoid loading large files fully."""
    hash_md5 = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def compute_phash(img_bgr) -> np.ndarray:
    """Return packed 64-bit pHash as uint8 array of length 8."""
    img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    ph = imagehash.phash(img)  # 8x8 boolean matrix
    bits = np.array(ph.hash, dtype=np.uint8).reshape(-1)  # 64 bools
    packed = np.packbits(bits, bitorder='big')  # shape (8,)
    return packed

def compute_color_hist(img_bgr) -> np.ndarray:
    """
    Compute HSV histogram (16×16×4 = 1024 bins), normalized.
    More robust to lighting than RGB.
    """
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([img_hsv], [0, 1, 2], None,
                        [16, 16, 4], [0, 180, 0, 256, 0, 256])
    hist = hist.flatten().astype('float32')
    s = hist.sum()
    if s > 0:
        hist /= s
    return hist


def extract_middle_frame(cap, start_frame, end_frame):
    """Seek to the middle frame of the [start, end) interval and return frame (BGR) or None."""
    mid = (start_frame + end_frame) // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
    ok, frame = cap.read()
    return frame if ok else None

def scenedetect_intervals(video_path, threshold=27.0, min_scene_len_sec=0.6):
    """
    Return a list of (start_frame, end_frame) for scenes using content-aware detection.
    """
    from scenedetect import VideoManager, SceneManager
    from scenedetect.detectors import ContentDetector

    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=threshold))

    video_manager.set_downscale_factor()
    video_manager.start()
    scene_manager.detect_scenes(frame_source=video_manager)

    scene_list = scene_manager.get_scene_list()
    fps = video_manager.get_framerate()
    intervals = []
    for start, end in scene_list:
        s = start.get_frames()
        e = end.get_frames()
        dur_sec = (e - s) / fps
        if dur_sec >= min_scene_len_sec:
            intervals.append((s, e))
    video_manager.release()
    return intervals

def video_to_scene_features(video_path, threshold=27.0, min_scene_len_sec=0.6):
    """
    Returns:
      scenes: list of dict { 'scene_idx', 'start', 'end', 'phash' (uint8[8]), 'hist' (float32[512]) }
    """
    intervals = scenedetect_intervals(video_path, threshold, min_scene_len_sec)

    # ✅ guarantee at least one scene (whole video)
    if not intervals:
        cap_tmp = cv2.VideoCapture(video_path)
        total_frames = int(cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap_tmp.release()
        intervals = [(0, total_frames)]

    cap = cv2.VideoCapture(video_path)
    scenes = []

    for i, (s, e) in enumerate(intervals):
        frame = extract_middle_frame(cap, s, e)
        if frame is None:
            continue
        ph = compute_phash(frame)
        hist = compute_color_hist(frame)
        scenes.append({
            'scene_idx': i,
            'start': int(s),
            'end': int(e),
            'phash': ph,
            'hist': hist,
        })

    cap.release()
    return scenes

