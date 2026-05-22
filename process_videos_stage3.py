"""
Process raw videos in `dataset/` through Stage 3 canonicalization.

- Extract MediaPipe Holistic landmarks frame-by-frame
- Save raw skeleton sequences as .npy under `dataset_skeletons/` (sign subfolders)
- Apply deterministic normalization pipeline from `canon_sign.normalization`
- Save canonicalized sequences to `canonical_sequences/` and metadata to `results/canonicalization_videos_metadata.csv`

Requires: mediapipe, opencv-python, torch, numpy
If `mediapipe` is not installed the script will print install instructions.
"""
import os
from pathlib import Path
import sys

try:
    import cv2
    import mediapipe as mp
except Exception:
    print("Missing dependencies: please install 'mediapipe' and 'opencv-python' first.")
    print("Run: pip install mediapipe opencv-python")
    sys.exit(1)

import numpy as np
import torch
from canon_sign.config import get_default_config
from canon_sign.normalization import DeterministicNormalizationPipeline
import pandas as pd
from tqdm import tqdm

DATA_ROOT = Path("dataset")
OUT_RAW = Path("dataset_skeletons")
OUT_CANON = Path("canonical_sequences")
RESULTS = Path("results")
OUT_RAW.mkdir(exist_ok=True)
OUT_CANON.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# MediaPipe utils
mp_holistic = mp.solutions.holistic

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv")

config = get_default_config()
SKEL_CFG = config.skeleton
TOTAL_J = SKEL_CFG.total_joints
BODY_J = SKEL_CFG.num_body_joints
HAND_J = SKEL_CFG.num_hand_joints

pipeline = DeterministicNormalizationPipeline(config)
# run on CPU
pipeline.eval()

records = []

def extract_landmarks_from_video(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    with mp_holistic.Holistic(static_image_mode=False, model_complexity=1, enable_segmentation=False) as holistic:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # convert to RGB
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(img)

            # initialize per-frame array
            pts = np.zeros((TOTAL_J, 3), dtype=np.float32)

            # body landmarks
            if results.pose_landmarks:
                for i, lm in enumerate(results.pose_landmarks.landmark):
                    if i >= BODY_J:
                        break
                    pts[i, 0] = lm.x
                    pts[i, 1] = lm.y
                    pts[i, 2] = lm.z

            # left hand
            lh_start = BODY_J
            if results.left_hand_landmarks:
                for i, lm in enumerate(results.left_hand_landmarks.landmark):
                    if i >= HAND_J:
                        break
                    pts[lh_start + i, 0] = lm.x
                    pts[lh_start + i, 1] = lm.y
                    pts[lh_start + i, 2] = lm.z

            # right hand
            rh_start = BODY_J + HAND_J
            if results.right_hand_landmarks:
                for i, lm in enumerate(results.right_hand_landmarks.landmark):
                    if i >= HAND_J:
                        break
                    pts[rh_start + i, 0] = lm.x
                    pts[rh_start + i, 1] = lm.y
                    pts[rh_start + i, 2] = lm.z

            frames.append(pts)
    cap.release()
    if len(frames) == 0:
        return None
    return np.stack(frames, axis=0)  # [T, J, 3]


# Walk dataset root
if not DATA_ROOT.exists():
    print(f"Dataset folder not found: {DATA_ROOT.resolve()}")
    sys.exit(1)

sign_dirs = sorted([p for p in DATA_ROOT.iterdir() if p.is_dir()])
if not sign_dirs:
    # maybe videos are directly in DATA_ROOT
    sign_dirs = [DATA_ROOT]

for sign_dir in sign_dirs:
    sign_name = sign_dir.name
    video_files = sorted([p for p in sign_dir.glob("**/*") if p.suffix.lower() in VIDEO_EXTS])
    if not video_files:
        print(f"No videos found under {sign_dir}")
        continue

    for video in tqdm(video_files, desc=f"Processing {sign_name}"):
        try:
            skel = extract_landmarks_from_video(video)
            if skel is None:
                print(f"No landmarks for {video}")
                continue

            # Save raw skeletons
            out_raw_dir = OUT_RAW / sign_name
            out_raw_dir.mkdir(parents=True, exist_ok=True)
            out_raw_file = out_raw_dir / (video.stem + ".npy")
            np.save(out_raw_file, skel)

            # Apply deterministic normalization
            x = torch.from_numpy(skel.astype(np.float32))[None, ...]  # [1, T, J, 3]
            with torch.no_grad():
                x_norm = pipeline(x)  # [1, T, J, 3]
            x_norm_np = x_norm.squeeze(0).cpu().numpy()

            out_canon_dir = OUT_CANON / sign_name
            out_canon_dir.mkdir(parents=True, exist_ok=True)
            out_canon_file = out_canon_dir / (video.stem + ".npy")
            np.save(out_canon_file, x_norm_np)

            records.append({
                "sign": sign_name,
                "video": str(video),
                "raw_npy": str(out_raw_file),
                "canon_npy": str(out_canon_file),
                "T": int(skel.shape[0]),
                "J": int(skel.shape[1])
            })
        except Exception as e:
            print(f"Error processing {video}: {e}")

# Save metadata
if records:
    df = pd.DataFrame(records)
    df.to_csv(RESULTS / "canonicalization_videos_metadata.csv", index=False)
    print(f"Saved metadata to {RESULTS / 'canonicalization_videos_metadata.csv'}")
    print(f"Saved raw npy under {OUT_RAW}")
    print(f"Saved canonical npy under {OUT_CANON}")
else:
    print("No sequences processed.")
