import sqlite3
import os
import numpy as np

DB_PATH = os.environ.get("VS_DB_PATH", "data/fingerprints.sqlite")

def connect():
    return sqlite3.connect(DB_PATH)

def init_db():
    con = connect()
    cur = con.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS videos (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        duration_frames INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        file_path TEXT,
        md5 TEXT
    );
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS scenes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        video_id INTEGER NOT NULL,
        scene_idx INTEGER NOT NULL,
        start_frame INTEGER,
        end_frame INTEGER,
        phash BLOB,             -- 8 bytes (64 bits packed)
        hist BLOB,              -- 512 float32s
        FOREIGN KEY(video_id) REFERENCES videos(id)
    );
    """)
    con.commit()
    con.close()

def add_video(name, duration_frames):
    con = connect()
    cur = con.cursor()
    cur.execute("INSERT INTO videos (name, duration_frames) VALUES (?,?)", (name, duration_frames))
    vid = cur.lastrowid
    con.commit()
    con.close()
    return vid

def add_scene(video_id, scene_idx, start_frame, end_frame, phash_bytes: bytes, hist_vec: np.ndarray):
    con = connect()
    cur = con.cursor()
    cur.execute("""
      INSERT INTO scenes (video_id, scene_idx, start_frame, end_frame, phash, hist)
      VALUES (?,?,?,?,?,?)
    """, (video_id, scene_idx, start_frame, end_frame, phash_bytes, hist_vec.tobytes(order='C')))
    con.commit()
    con.close()

def load_all_scenes():
    """
    Returns tuples list:
      (scene_id, video_id, scene_idx, start_frame, end_frame, phash_bytes, hist_vec_float32)
    """
    con = connect()
    cur = con.cursor()
    cur.execute("SELECT id, video_id, scene_idx, start_frame, end_frame, phash, hist FROM scenes")
    rows = cur.fetchall()
    con.close()
    out = []
    for r in rows:
        scene_id, vid, sidx, s, e, ph_bytes, hist_bytes = r
        hist = np.frombuffer(hist_bytes, dtype=np.float32)
        out.append((scene_id, vid, sidx, s, e, ph_bytes, hist))
    return out

def get_video_name(video_id: int) -> str:
    con = connect()
    cur = con.cursor()
    cur.execute("SELECT name FROM videos WHERE id=?", (video_id,))
    row = cur.fetchone()
    con.close()
    return row[0] if row else str(video_id)

def get_scene_counts_by_video():
    con = connect()
    cur = con.cursor()
    cur.execute("SELECT video_id, COUNT(*) FROM scenes GROUP BY video_id")
    rows = cur.fetchall()
    con.close()
    return dict(rows)
