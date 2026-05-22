"""
Apply Stage 3 canonicalization to `.npz`/.npy skeleton feature files under `dataset/`.

Saves canonicalized .npy files to `canonical_sequences_from_dataset/<sign>/` and
writes metadata CSV to `results/canonicalization_dataset_metadata.csv`.

This script uses the canonicalization functions from `stage3_canonicalization.py`.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).parent
DATASET = ROOT / "dataset"
OUT_DIR = ROOT / "canonical_sequences_from_dataset"
RESULTS = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# Import canonicalization functions
from stage3_canonicalization import canonicalize_sequence


def load_npz_any(path: Path):
    """Load an .npz or .npy returning an ndarray.
    Works for .npz (takes first array) or .npy."""
    if path.suffix == '.npy':
        return np.load(path)
    if path.suffix == '.npz':
        data = np.load(path)
        # choose first array entry
        try:
            key = list(data.keys())[0]
            return data[key]
        except Exception:
            # fallback: load as object
            return data
    raise ValueError(f"Unsupported file: {path}")


def process():
    records = []
    signs = [p for p in sorted(DATASET.iterdir()) if p.is_dir()]
    if not signs:
        print(f"No sign subfolders found in {DATASET}")
        return

    for sign in signs:
        sign_out = OUT_DIR / sign.name
        sign_out.mkdir(parents=True, exist_ok=True)
        files = sorted([p for p in sign.glob("*.npz")] + [p for p in sign.glob("*.npy")])
        for f in tqdm(files, desc=sign.name):
            try:
                arr = load_npz_any(f)
                # Expect arr shape [T, J, 3] or [J, 3] (single-frame)
                if arr.ndim == 2 and arr.shape[1] == 3:
                    # single frame => add time dim
                    arr = arr[None, ...]
                if arr.ndim != 3:
                    print(f"Skipping {f}: unexpected shape {arr.shape}")
                    continue

                canon, mirrored = canonicalize_sequence(arr)
                out_file = sign_out / (f.stem + '.npy')
                np.save(out_file, canon)

                records.append({
                    'sign': sign.name,
                    'input_file': str(f),
                    'output_file': str(out_file),
                    'T': int(canon.shape[0]),
                    'J': int(canon.shape[1]),
                    'was_mirrored': bool(mirrored)
                })
            except Exception as e:
                print(f"Error processing {f}: {e}")

    df = pd.DataFrame(records)
    meta_file = RESULTS / 'canonicalization_dataset_metadata.csv'
    df.to_csv(meta_file, index=False)
    print(f"Saved {len(df)} canonicalized sequences to {OUT_DIR}")
    print(f"Metadata: {meta_file}")


if __name__ == '__main__':
    process()
