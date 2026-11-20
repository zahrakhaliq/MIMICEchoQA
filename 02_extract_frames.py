"""
02_extract_frames.py  --  Step 2 of the MIMICEchoQA analysis plan
Extracts the visual inputs from every video.

For each record:
  - Condition B (single frame): the temporal midpoint frame.
  - Condition C (eight frames): 8 equally spaced, time-ordered frames. The
    positions are j/8 of the clip for j = 0..7, so the midpoint frame (j = 4)
    is always included, as the plan asks "where feasible".
  Frames are cached as JPEG with a SHA-256 hash, so every run is reproducible.

Outputs:
  frames/<messages_id>/f0.jpg ... f7.jpg    (f4 is the midpoint = condition B)
  sampling_manifest.csv   per-record video stats, chosen frame indices, hashes, status
  frame_read_failures.csv records that could not be decoded

Run (from your project folder, venv active):
  python 02_extract_frames.py --index results/dataset_index.parquet --out_dir results --frames_dir frames
  python 02_extract_frames.py ... --limit 5      # quick test on the first 5 videos
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import pandas as pd

N_FRAMES = 8


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_frames(video_path):
    """Count frames by decoding (the header value can be wrong)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, None, None, None
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    return n, fps, w, h


def frame_indices(n):
    """Eight time-ordered positions j/8 of the clip (j=0..7); index 4 is the midpoint."""
    return [int(round(j / N_FRAMES * (n - 1))) for j in range(N_FRAMES)]


def grab_frames(video_path, wanted):
    """Return {frame_index: BGR image} for the wanted indices (one pass, sequential)."""
    wanted_set = set(wanted)
    found = {}
    cap = cv2.VideoCapture(str(video_path))
    i = 0
    last = max(wanted)
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted_set:
            found[i] = frame
        i += 1
    cap.release()
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="results/dataset_index.parquet")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--frames_dir", default="frames")
    ap.add_argument("--limit", type=int, default=None, help="only process the first N records (testing)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    frames_dir = Path(args.frames_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.index)
    df = df[df["video_exists"]].reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    print(f"Processing {len(df)} videos...")

    rows, failures = [], []
    for k, r in df.iterrows():
        mid = r["messages_id"]
        vp = r["video_path"]
        n, fps, w, h = count_frames(vp)
        row = {"messages_id": mid, "video_path": vp, "n_frames": n, "fps": fps,
               "duration_s": (n / fps) if (fps and fps > 0) else None,
               "width": w, "height": h, "status": "ok", "note": ""}
        if n == 0:
            row["status"] = "read_failure"
            failures.append({"messages_id": mid, "video_path": vp, "reason": "no frames decoded"})
            rows.append(row)
            continue
        if n < N_FRAMES:
            row["note"] = f"fewer than {N_FRAMES} frames; some sampled frames repeat"

        idx = frame_indices(n)
        got = grab_frames(vp, idx)
        if len(got) < len(set(idx)):
            row["status"] = "read_failure"
            failures.append({"messages_id": mid, "video_path": vp, "reason": "could not read all sampled frames"})
            rows.append(row)
            continue

        d = frames_dir / str(mid)
        d.mkdir(parents=True, exist_ok=True)
        for j, fi in enumerate(idx):
            p = d / f"f{j}.jpg"
            cv2.imwrite(str(p), got[fi], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            row[f"idx_f{j}"] = fi
            row[f"sha256_f{j}"] = sha256_file(p)
        row["midpoint_frame_file"] = str(d / "f4.jpg")      # condition B
        rows.append(row)

        if (k + 1) % 25 == 0 or k + 1 == len(df):
            print(f"  {k + 1}/{len(df)}")

    pd.DataFrame(rows).to_csv(out_dir / "sampling_manifest.csv", index=False)
    pd.DataFrame(failures, columns=["messages_id", "video_path", "reason"]).to_csv(
        out_dir / "frame_read_failures.csv", index=False)

    m = pd.DataFrame(rows)
    print("\n--- SUMMARY ---")
    print(f"Videos processed: {len(m)}")
    print(f"OK: {(m['status'] == 'ok').sum()}   read failures: {(m['status'] != 'ok').sum()}")
    print(f"Frames per video: min {m['n_frames'].min()}, median {m['n_frames'].median()}, max {m['n_frames'].max()}")
    print(f"Videos with fewer than {N_FRAMES} frames: {(m['n_frames'] < N_FRAMES).sum()}")
    print("Saved sampling_manifest.csv and frame_read_failures.csv")


if __name__ == "__main__":
    main()
