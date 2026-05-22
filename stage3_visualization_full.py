"""
Stage 3 Visualization (Full): Raw vs Canonicalized Skeletons

Creates a 2x4 grid per sign showing top row = RAW frames (first frame)
and bottom row = CANONICALIZED frames (same frame index), with skeleton
edges drawn and the sign word displayed prominently.
"""
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Paths
DATASET_ROOT = Path(__file__).parent / "dataset_dummy"
CANON_ROOT = Path(__file__).parent / "canonical_sequences"
RESULTS_ROOT = Path(__file__).parent / "results"
RESULTS_ROOT.mkdir(exist_ok=True)

# Joint layout (assumes dataset has body + hands)
N_POSE_JOINTS = 9
N_HAND_JOINTS = 21
LH_START = N_POSE_JOINTS
LH_END = N_POSE_JOINTS + N_HAND_JOINTS
RH_START = LH_END
RH_END = RH_START + N_HAND_JOINTS

# Edges for body skeleton (pairs of joint indices)
BODY_EDGES = [(0,1),(0,2),(1,3),(2,4),(3,5),(4,6),(1,7),(2,8)]

# Simple hand edges (chain) for visualization (assumes 21 hand keypoints per hand)
# indices are relative to hand start index; we'll offset when plotting
HAND_EDGES = [(0,1),(1,2),(2,3),(3,4),    # thumb
              (5,6),(6,7),(7,8),            # index
              (9,10),(10,11),(11,12),       # middle
              (13,14),(14,15),(15,16),      # ring
              (17,18),(18,19),(19,20)]      # pinky

COLORS = ['#3fb950','#f85149','#ff8c00','#79c0ff']
BG_COLOR = '#0d1117'
GRID_COLOR = '#161b22'
TEXT_COLOR = '#c9d1d9'
EDGE_COLOR = '#388bfd'


def plot_skel(ax, pts, color, title):
    ax.set_xlim(-3,3)
    ax.set_ylim(3,-3)
    ax.set_aspect('equal')
    ax.set_facecolor(GRID_COLOR)
    ax.set_title(title, color=color, fontsize=10, fontweight='bold')

    # draw body edges as stronger lines
    for (i,j) in BODY_EDGES:
        x = [pts[i,0], pts[j,0]]
        y = [pts[i,1], pts[j,1]]
        ax.plot(x, y, '-', color=color, lw=3.0, alpha=0.9, solid_capstyle='round')

    # plot body joints (larger)
    ax.scatter(pts[:N_POSE_JOINTS,0], pts[:N_POSE_JOINTS,1], s=90, c=color, zorder=6, edgecolors='k', linewidth=0.6)

    # draw left hand if present
    if LH_START < pts.shape[0]:
        lh = pts[LH_START: min(LH_END, pts.shape[0]), :]
        for (a,b) in HAND_EDGES:
            if a < lh.shape[0] and b < lh.shape[0]:
                ax.plot([lh[a,0], lh[b,0]], [lh[a,1], lh[b,1]], '-', color='#f85149', lw=1.5, alpha=0.9)
        ax.scatter(lh[:,0], lh[:,1], s=18, c='#f85149', zorder=5)

    # draw right hand if present
    if RH_START < pts.shape[0]:
        rh = pts[RH_START: min(RH_END, pts.shape[0]), :]
        for (a,b) in HAND_EDGES:
            if a < rh.shape[0] and b < rh.shape[0]:
                ax.plot([rh[a,0], rh[b,0]], [rh[a,1], rh[b,1]], '-', color='#ff8c00', lw=1.5, alpha=0.9)
        ax.scatter(rh[:,0], rh[:,1], s=18, c='#ff8c00', zorder=5)

    # axes, grid and styling
    ax.axhline(0, color='#30363d', lw=0.6)
    ax.axvline(0, color='#30363d', lw=0.6)
    ax.grid(True, color='#21262d', alpha=0.25)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')


def visualize_sign(word: str, max_cols: int = 4):
    data_dir = DATASET_ROOT / word
    canon_dir = CANON_ROOT / word
    if not data_dir.exists() or not canon_dir.exists():
        print(f"⚠️ Missing data for {word}")
        return

    # collect first sample per signer
    files = []
    for signer in sorted(data_dir.glob('signer_*')):
        sample_files = sorted(signer.glob('sample_*.npy'))
        if sample_files:
            files.append((signer.name, sample_files[0]))
    if not files:
        print(f"No samples for {word}")
        return

    n = min(len(files), max_cols)
    fig = plt.figure(figsize=(18,6), facecolor=BG_COLOR)
    gs = gridspec.GridSpec(2, n, figure=fig, hspace=0.25, wspace=0.25)
    fig.suptitle(f"Stage 3 — Canonicalization Validation  |  Word: '{word}'\nTop row: RAW | Bottom row: CANONICALIZED",
                 color='#58a6ff', fontsize=14, fontweight='bold')

    for col in range(n):
        signer_name, raw_file = files[col]
        # load raw
        raw_coords = np.load(raw_file)
        # try to load canonical counterpart
        canon_file = CANON_ROOT / word / signer_name / raw_file.name
        if canon_file.exists():
            canon_coords = np.load(canon_file)
        else:
            canon_coords = None

        T = raw_coords.shape[0]
        # choose representative frame (center)
        frame_idx = T // 2
        raw_frame = raw_coords[frame_idx]
        canon_frame = canon_coords[frame_idx] if (canon_coords is not None and canon_coords.shape[0]>frame_idx) else None

        color = COLORS[col % len(COLORS)]

        # select a set of frames to plot motion cloud (e.g., up to 30 samples)
        n_samples = min(30, T)
        indices = np.linspace(0, T-1, n_samples).astype(int)

        # Top: RAW — plot small dots for many frames (motion cloud), then overlay skeleton for center frame
        ax_raw = fig.add_subplot(gs[0, col])
        ax_raw.set_xlim(-3,3); ax_raw.set_ylim(3,-3); ax_raw.set_facecolor(GRID_COLOR)
        ax_raw.set_title(f"Raw\n{signer_name}", color=color, fontsize=10)

        # motion cloud: plot small points for all pose joints across selected frames
        for idx in indices:
            pts = raw_coords[idx]
            ax_raw.scatter(pts[:N_POSE_JOINTS,0], pts[:N_POSE_JOINTS,1], s=8, c=color, alpha=0.25, zorder=3)
            if LH_START < pts.shape[0]:
                ax_raw.scatter(pts[LH_START:LH_START+5,0], pts[LH_START:LH_START+5,1], s=5, c='#f85149', alpha=0.2)
            if RH_START < pts.shape[0]:
                ax_raw.scatter(pts[RH_START:RH_START+5,0], pts[RH_START:RH_START+5,1], s=5, c='#ff8c00', alpha=0.2)

        # overlay bold skeleton for representative frame
        # draw bones in blue and joint markers larger
        rep = raw_frame
        for (i,j) in BODY_EDGES:
            ax_raw.plot([rep[i,0], rep[j,0]], [rep[i,1], rep[j,1]], '-', color='#79c0ff', lw=2.5, solid_capstyle='round')
        ax_raw.scatter(rep[:N_POSE_JOINTS,0], rep[:N_POSE_JOINTS,1], s=80, c='#79c0ff', zorder=6, edgecolors='k')
        ax_raw.axhline(0, color='#30363d', lw=0.6); ax_raw.axvline(0, color='#30363d', lw=0.6)
        ax_raw.grid(True, color='#21262d', alpha=0.25)

        # Bottom: CANONICALIZED — same layout
        ax_c = fig.add_subplot(gs[1, col])
        ax_c.set_xlim(-3,3); ax_c.set_ylim(3,-3); ax_c.set_facecolor(GRID_COLOR)
        ax_c.set_title(f"Canonicalized\n{signer_name}", color=color, fontsize=10)

        if canon_coords is not None:
            for idx in indices:
                pts = canon_coords[idx]
                ax_c.scatter(pts[:N_POSE_JOINTS,0], pts[:N_POSE_JOINTS,1], s=8, c=color, alpha=0.25, zorder=3)
                if LH_START < pts.shape[0]:
                    ax_c.scatter(pts[LH_START:LH_START+5,0], pts[LH_START:LH_START+5,1], s=5, c='#f85149', alpha=0.2)
                if RH_START < pts.shape[0]:
                    ax_c.scatter(pts[RH_START:RH_START+5,0], pts[RH_START:RH_START+5,1], s=5, c='#ff8c00', alpha=0.2)

            # overlay representative skeleton
            repc = canon_frame
            for (i,j) in BODY_EDGES:
                ax_c.plot([repc[i,0], repc[j,0]], [repc[i,1], repc[j,1]], '-', color='#79c0ff', lw=2.5, solid_capstyle='round')
            ax_c.scatter(repc[:N_POSE_JOINTS,0], repc[:N_POSE_JOINTS,1], s=80, c='#79c0ff', zorder=6, edgecolors='k')
            ax_c.axhline(0, color='#30363d', lw=0.6); ax_c.axvline(0, color='#30363d', lw=0.6)
            ax_c.grid(True, color='#21262d', alpha=0.25)
        else:
            ax_c.text(0.5, 0.5, 'No canonical file', color=color, ha='center', va='center', transform=ax_c.transAxes)

    out = RESULTS_ROOT / f"stage3_validation_full_{word}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()
    print(f"✅ Saved: {out}")


if __name__ == '__main__':
    # visualize all signs found in dataset
    words = sorted([p.name for p in (DATASET_ROOT).glob('sign_*')])
    for w in words:
        visualize_sign(w)
