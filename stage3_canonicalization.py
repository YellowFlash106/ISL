"""
Stage 3: Spatial Canonicalization

Implements deterministic geometric normalization to transform signer-specific
skeletal motion into a unified canonical representation.

Pipeline:
1. Root-Centered Coordinate Transformation
2. Scale Normalization
3. Orientation Alignment
4. Handedness Canonicalization
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from scipy.spatial.transform import Rotation

# ============================================================================
# CONFIGURATION
# ============================================================================

# Local paths
DATASET_ROOT = Path(__file__).parent / "dataset_dummy"
OUTPUT_ROOT = Path(__file__).parent / "canonical_sequences"
RESULTS_ROOT = Path(__file__).parent / "results"

OUTPUT_ROOT.mkdir(exist_ok=True)
RESULTS_ROOT.mkdir(exist_ok=True)

# Joint indices (MediaPipe Holistic format - body joints)
IDX_NOSE = 0
IDX_LSHOULDER = 1
IDX_RSHOULDER = 2
IDX_LELBOW = 3
IDX_RELBOW = 4
IDX_LWRIST = 5
IDX_RWRIST = 6
IDX_LHIP = 7
IDX_RHIP = 8

N_POSE_JOINTS = 9
N_HAND_JOINTS = 21

LH_START = N_POSE_JOINTS
LH_END = N_POSE_JOINTS + N_HAND_JOINTS
RH_START = LH_END
RH_END = RH_START + N_HAND_JOINTS

# Note: Dataset format is [T, J, 3] where J may include only body + left hand
# Adjust based on actual number of joints in data

# ============================================================================
# STAGE 3: CANONICALIZATION FUNCTIONS
# ============================================================================

def root_center(coords: np.ndarray) -> np.ndarray:
    """
    Root-Centered Coordinate Transformation.
    
    Translates all joints relative to shoulder midpoint.
    
    Args:
        coords: [T, J, 3] - temporal sequence of joint coordinates
        
    Returns:
        centered: [T, J, 3] - root-centered coordinates
    """
    l_shoulder = coords[:, IDX_LSHOULDER, :]  # [T, 3]
    r_shoulder = coords[:, IDX_RSHOULDER, :]  # [T, 3]
    root = (l_shoulder + r_shoulder) / 2.0     # [T, 3] - shoulder midpoint
    return coords - root[:, np.newaxis, :]     # broadcast over joints


def scale_normalize(coords: np.ndarray) -> np.ndarray:
    """
    Scale Normalization.
    
    Normalizes skeleton by shoulder width to remove anatomical scale variation.
    
    Args:
        coords: [T, J, 3] - coordinate sequence
        
    Returns:
        scaled: [T, J, 3] - scale-normalized coordinates
    """
    l_shoulder = coords[:, IDX_LSHOULDER, :]
    r_shoulder = coords[:, IDX_RSHOULDER, :]
    
    # Compute shoulder width (scale reference)
    shoulder_w = np.linalg.norm(r_shoulder - l_shoulder, axis=-1)  # [T]
    
    # Replace near-zero scales with median for stability
    valid_scales = shoulder_w[shoulder_w > 1e-4]
    median_w = np.median(valid_scales) if len(valid_scales) > 0 else 1.0
    if np.isnan(median_w) or median_w < 1e-4:
        median_w = 1.0
    
    shoulder_w = np.where(shoulder_w > 1e-4, shoulder_w, median_w)
    
    return coords / shoulder_w[:, np.newaxis, np.newaxis]


def align_orientation(coords: np.ndarray) -> np.ndarray:
    """
    Orientation Alignment.
    
    Rotates skeleton so shoulder axis aligns with +X at each frame.
    Removes viewpoint-dependent rotation artifacts.
    
    Args:
        coords: [T, J, 3] - coordinate sequence
        
    Returns:
        aligned: [T, J, 3] - orientation-aligned coordinates
    """
    aligned = coords.copy()
    
    for t in range(len(coords)):
        l_sh = coords[t, IDX_LSHOULDER, :2]  # [2] - x, y only (2D rotation)
        r_sh = coords[t, IDX_RSHOULDER, :2]
        vec = r_sh - l_sh
        norm = np.linalg.norm(vec)
        
        if norm < 1e-6:
            continue
        
        # Compute rotation angle to align with +X
        angle = -np.arctan2(vec[1], vec[0])
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        
        R2d = np.array([[cos_a, -sin_a],
                        [sin_a, cos_a]])
        
        # Apply 2D rotation to x,y; leave z unchanged
        aligned[t, :, :2] = coords[t, :, :2] @ R2d.T
    
    return aligned


def detect_dominant_hand(coords: np.ndarray) -> str:
    """
    Detect dominant hand based on motion magnitude.
    
    Args:
        coords: [T, J, 3] - coordinate sequence
        
    Returns:
        'left' or 'right'
    """
    lw_motion = np.sum(np.linalg.norm(np.diff(coords[:, IDX_LWRIST, :], axis=0), axis=-1))
    rw_motion = np.sum(np.linalg.norm(np.diff(coords[:, IDX_RWRIST, :], axis=0), axis=-1))
    return 'left' if lw_motion > rw_motion else 'right'


def canonicalize_handedness(coords: np.ndarray) -> tuple:
    """
    Handedness Canonicalization.
    
    If signer is left-handed, mirror skeleton and swap hand sections.
    
    Args:
        coords: [T, J, 3] - coordinate sequence
        
    Returns:
        coords_canon: [T, J, 3] - handedness-canonicalized coordinates
        was_mirrored: bool - whether mirroring was applied
    """
    # Only apply if we have right hand joints
    if RH_START >= coords.shape[1]:
        return coords, False
    
    if detect_dominant_hand(coords) == 'left':
        flipped = coords.copy()
        flipped[:, :, 0] = -flipped[:, :, 0]  # mirror X axis
        
        # Swap left/right hand sections if both exist
        if RH_END <= coords.shape[1]:
            lh = flipped[:, LH_START:LH_END, :].copy()
            rh = flipped[:, RH_START:RH_END, :].copy()
            flipped[:, LH_START:LH_END, :] = rh
            flipped[:, RH_START:RH_END, :] = lh
        
        return flipped, True
    
    return coords, False


def canonicalize_sequence(coords: np.ndarray) -> tuple:
    """
    Apply all 4 canonicalization steps in sequence.
    
    Args:
        coords: [T, J, 3] - raw skeleton coordinates
        
    Returns:
        canonical: [T, J, 3] - canonicalized coordinates
        was_mirrored: bool - whether handedness canonicalization applied
    """
    c = root_center(coords)
    c = scale_normalize(c)
    c = align_orientation(c)
    c, was_mirrored = canonicalize_handedness(c)
    return c, was_mirrored


def process_dataset():
    """
    Process entire dataset through Stage 3 canonicalization.
    
    Loads .npy files from dataset_dummy, applies canonicalization,
    saves results to canonical_sequences directory.
    """
    records = []
    
    # Iterate through all sign directories
    for sign_dir in sorted(DATASET_ROOT.glob("sign_*")):
        if not sign_dir.is_dir():
            continue
        
        sign_name = sign_dir.name
        
        # Iterate through signer directories
        for signer_dir in sorted(sign_dir.glob("signer_*")):
            if not signer_dir.is_dir():
                continue
            
            signer_name = signer_dir.name
            
            # Create output structure
            output_sign_dir = OUTPUT_ROOT / sign_name / signer_name
            output_sign_dir.mkdir(parents=True, exist_ok=True)
            
            # Process each sample
            for sample_file in sorted(signer_dir.glob("sample_*.npy")):
                try:
                    # Load raw coordinates
                    raw_coords = np.load(sample_file)  # [T, J, 3]
                    
                    # Apply canonicalization
                    canonical_coords, was_mirrored = canonicalize_sequence(raw_coords)
                    
                    # Save both raw and canonical
                    output_file = output_sign_dir / sample_file.name
                    np.save(output_file, canonical_coords)
                    
                    # Record metadata
                    records.append({
                        'sign': sign_name,
                        'signer': signer_name,
                        'sample': sample_file.stem,
                        'sequence_length': len(canonical_coords),
                        'was_mirrored': was_mirrored,
                        'input_file': str(sample_file),
                        'output_file': str(output_file)
                    })
                    
                except Exception as e:
                    print(f"❌ Error processing {sample_file}: {e}")
    
    # Save metadata
    df = pd.DataFrame(records)
    metadata_file = RESULTS_ROOT / "canonicalization_metadata.csv"
    df.to_csv(metadata_file, index=False)
    
    print(f"\n✅ Stage 3 Complete!")
    print(f"   Processed: {len(records)} sequences")
    print(f"   Saved to: {OUTPUT_ROOT}")
    print(f"   Metadata: {metadata_file}")
    
    return df


if __name__ == "__main__":
    df = process_dataset()
    print("\n📊 Canonicalization Summary:")
    print(f"   Total sequences: {len(df)}")
    print(f"   Mirrored (left-handed): {df['was_mirrored'].sum()}")
    print(f"   Sequence length range: {df['sequence_length'].min()}-{df['sequence_length'].max()}")
    print("\n" + df.groupby('sign')[['sign']].size().to_string(header=False))
