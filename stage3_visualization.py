"""
Stage 3 Visualization: Canonicalization Validation

Generates comparison visualizations showing raw vs canonicalized skeletons
for different signers performing the same sign.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from typing import List, Tuple

# Configuration
DATASET_ROOT = Path(__file__).parent / "canonical_sequences"
RESULTS_ROOT = Path(__file__).parent / "results"
RESULTS_ROOT.mkdir(exist_ok=True)

# Joint indices
N_POSE_JOINTS = 9
N_HAND_JOINTS = 21
LH_START = N_POSE_JOINTS
LH_END = N_POSE_JOINTS + N_HAND_JOINTS
RH_START = LH_END
RH_END = RH_START + N_HAND_JOINTS

# Skeleton edges (MediaPipe Holistic body)
BODY_EDGES = [
    (0, 1), (0, 2),           # nose to shoulders
    (1, 3), (2, 4),           # shoulders to elbows
    (3, 5), (4, 6),           # elbows to wrists
    (1, 7), (2, 8),           # shoulders to hips
]

# Color scheme (dark mode)
COLORS = ['#3fb950', '#f85149', '#ff8c00', '#79c0ff']
BG_COLOR = '#0d1117'
GRID_COLOR = '#161b22'
TEXT_COLOR = '#c9d1d9'
EDGE_COLOR = '#388bfd'


def plot_skeleton_2d(ax, pts: np.ndarray, color: str = '#3fb950', title: str = "", alpha: float = 0.8):
    """
    Plot 2D skeleton projection on a matplotlib axis.
    
    Args:
        ax: matplotlib axis
        pts: [J, 3] joint coordinates (uses x,y only)
        color: line/point color
        title: axis title
        alpha: transparency
    """
    ax.set_xlim(-3, 3)
    ax.set_ylim(3, -3)
    ax.set_aspect('equal')
    ax.set_facecolor(GRID_COLOR)
    ax.set_title(title, color=color, fontsize=11, fontweight='bold')
    
    # Draw body skeleton edges
    for i, j in BODY_EDGES:
        ax.plot(
            [pts[i, 0], pts[j, 0]], 
            [pts[i, 1], pts[j, 1]],
            '-', color=EDGE_COLOR, linewidth=1.5, alpha=0.6
        )
    
    # Draw body joints
    ax.scatter(
        pts[:N_POSE_JOINTS, 0], 
        pts[:N_POSE_JOINTS, 1],
        s=60, c=color, zorder=5, alpha=alpha, edgecolors='white', linewidth=0.5
    )
    
    # Draw left hand joints (smaller)
    if LH_START < len(pts):
        ax.scatter(
            pts[LH_START:LH_END, 0], 
            pts[LH_START:LH_END, 1],
            s=20, c='#f85149', zorder=4, alpha=alpha * 0.8
        )
    
    # Draw right hand joints (smaller)
    if RH_START < len(pts):
        ax.scatter(
            pts[RH_START:RH_END, 0], 
            pts[RH_START:RH_END, 1],
            s=20, c='#ff8c00', zorder=4, alpha=alpha * 0.8
        )
    
    # Grid and axes
    ax.axhline(0, color='#30363d', linewidth=0.5)
    ax.axvline(0, color='#30363d', linewidth=0.5)
    ax.grid(True, color='#21262d', alpha=0.3, linestyle='--')
    
    # Style spines
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
        spine.set_linewidth(0.5)
    
    ax.set_xlabel('X', fontsize=9, color=TEXT_COLOR)
    ax.set_ylabel('Y', fontsize=9, color=TEXT_COLOR)


def visualize_sign_canonicalization(sign_name: str, max_signers: int = 4):
    """
    Visualize canonicalization for a specific sign across multiple signers.
    
    Args:
        sign_name: name of sign directory (e.g., "sign_000")
        max_signers: maximum number of signers to display
    """
    sign_dir = DATASET_ROOT / sign_name
    if not sign_dir.exists():
        print(f"⚠️  Sign directory not found: {sign_dir}")
        return
    
    # Collect all sample files from different signers
    signer_samples = {}
    for signer_dir in sorted(sign_dir.glob("signer_*")):
        samples = sorted(signer_dir.glob("sample_*.npy"))
        if samples:
            signer_samples[signer_dir.name] = samples[0]  # First sample
    
    if len(signer_samples) < 1:
        print(f"⚠️  No samples found in {sign_dir}")
        return
    
    n_signers = min(len(signer_samples), max_signers)
    signer_list = sorted(signer_samples.keys())[:n_signers]
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 8), facecolor=BG_COLOR)
    gs = gridspec.GridSpec(2, n_signers, figure=fig, hspace=0.35, wspace=0.3)
    
    fig.suptitle(
        f"Stage 3 — Canonicalization Validation  |  Sign: '{sign_name}'\n"
        f"Top row: CANONICAL  |  Bottom row: OVERLAY (different signers)\n"
        f"After canonicalization, different signers should show similar geometry",
        color='#58a6ff', fontsize=13, fontweight='bold', y=0.98
    )
    
    # Load and plot data for each signer
    canonical_frames = []
    
    for col, signer_name in enumerate(signer_list):
        sample_file = signer_samples[signer_name]
        
        try:
            # Load canonical coordinates
            canonical_coords = np.load(sample_file)  # [T, J, 3]
            
            # Use first frame for visualization
            frame_idx = min(5, len(canonical_coords) - 1)  # Use middle frame if available
            canonical_frame = canonical_coords[frame_idx]  # [J, 3]
            canonical_frames.append(canonical_frame)
            
            color = COLORS[col % len(COLORS)]
            
            # Plot individual signer
            ax = fig.add_subplot(gs[0, col])
            plot_skeleton_2d(
                ax, canonical_frame, 
                color=color, 
                title=f"CANONICAL\n{signer_name}\n(Frame {frame_idx})"
            )
            
        except Exception as e:
            print(f"❌ Error loading {sample_file}: {e}")
    
    # Overlay plot - all signers together
    ax_overlay = fig.add_subplot(gs[1, :])
    ax_overlay.set_xlim(-3, 3)
    ax_overlay.set_ylim(3, -3)
    ax_overlay.set_aspect('equal')
    ax_overlay.set_facecolor(GRID_COLOR)
    ax_overlay.set_title(
        "Overlay: All Signers Canonicalized (should overlap)",
        color='#58a6ff', fontsize=12, fontweight='bold'
    )
    
    # Plot all frames on one axis
    for col, frame in enumerate(canonical_frames):
        color = COLORS[col % len(COLORS)]
        signer_name = signer_list[col]
        
        # Draw skeleton edges
        for i, j in BODY_EDGES:
            ax_overlay.plot(
                [frame[i, 0], frame[j, 0]],
                [frame[i, 1], frame[j, 1]],
                '-', color=EDGE_COLOR, linewidth=1.2, alpha=0.5
            )
        
        # Draw joints
        ax_overlay.scatter(
            frame[:N_POSE_JOINTS, 0],
            frame[:N_POSE_JOINTS, 1],
            s=70, c=color, zorder=5, alpha=0.7, label=signer_name,
            edgecolors='white', linewidth=0.8
        )
    
    # Grid and axes
    ax_overlay.axhline(0, color='#30363d', linewidth=0.8, linestyle='-', alpha=0.5)
    ax_overlay.axvline(0, color='#30363d', linewidth=0.8, linestyle='-', alpha=0.5)
    ax_overlay.grid(True, color='#21262d', alpha=0.3, linestyle='--')
    ax_overlay.legend(loc='upper right', facecolor=GRID_COLOR, edgecolor='#30363d')
    
    for spine in ax_overlay.spines.values():
        spine.set_edgecolor('#30363d')
    
    ax_overlay.set_xlabel('X', fontsize=10, color=TEXT_COLOR)
    ax_overlay.set_ylabel('Y', fontsize=10, color=TEXT_COLOR)
    
    # Save figure
    output_file = RESULTS_ROOT / f"stage3_validation_{sign_name}.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor=BG_COLOR)
    print(f"✅ Saved: {output_file}")
    
    plt.close()


def create_full_validation_report():
    """
    Create validation report for multiple signs.
    """
    if not DATASET_ROOT.exists():
        print(f"⚠️  Canonical sequences directory not found: {DATASET_ROOT}")
        return
    
    sign_dirs = sorted([d for d in DATASET_ROOT.glob("sign_*") if d.is_dir()])
    
    if not sign_dirs:
        print(f"⚠️  No sign directories found in {DATASET_ROOT}")
        return
    
    print(f"\n📊 Generating visualizations for {len(sign_dirs)} signs...")
    
    for i, sign_dir in enumerate(sign_dirs[:5], 1):  # Visualize first 5 signs
        print(f"  [{i}/{min(5, len(sign_dirs))}] {sign_dir.name}...")
        visualize_sign_canonicalization(sign_dir.name)
    
    print("\n✅ Validation visualizations complete!")


if __name__ == "__main__":
    create_full_validation_report()
