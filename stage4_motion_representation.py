"""
Stage 4: Hierarchical Multi-Stream Motion Representation
=========================================================

This script converts canonical skeletal trajectories into a richer research-style
motion representation that captures:

* global gesture flow
* regional articulation dynamics
* local finger motion saliency
* micro-temporal motion transitions
* multi-scale temporal pyramid features

Inputs
------
Canonical skeletons stored as `.npy` or `.npz` files under:

* `canonical_sequences_from_dataset/`
* fallback: `canonical_sequences/`

Outputs
-------
Written under `stage4_outputs/`:

* `feature_tensors/<sign>/<sample>.npz` - multi-stream tensors per sample
* `figures/<sign>/<sample>_stage4.png` - research-style diagnostic plots
* `manifest.csv` - one row per processed sample
* `summary.json` - dataset-level report and sign prototypes

The implementation is deterministic and does not require model training.
It creates an explicit hierarchical motion representation suitable for
analysis, ablation studies, and prototype construction.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).parent
DEFAULT_INPUTS = [ROOT / "canonical_sequences_from_dataset", ROOT / "canonical_sequences"]
OUTPUT_ROOT = ROOT / "stage4_outputs"
FEATURE_ROOT = OUTPUT_ROOT / "feature_tensors"
FIGURE_ROOT = OUTPUT_ROOT / "figures"

BG_COLOR = "#0d1117"
PANEL_COLOR = "#161b22"
TEXT_COLOR = "#c9d1d9"
ACCENT = "#58a6ff"
PALETTE = ["#3fb950", "#f85149", "#ff8c00", "#79c0ff", "#a371f7", "#ff7b72"]

HAND_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


@dataclass
class Layout:
    total_joints: int
    body_joints: int
    hand_joints: int
    left_hand_start: int
    right_hand_start: int


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def ensure_dirs() -> None:
    OUTPUT_ROOT.mkdir(exist_ok=True)
    FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)


def find_input_root() -> Path:
    for candidate in DEFAULT_INPUTS:
        if candidate.exists() and any(candidate.glob("*/*.npy")):
            return candidate
    raise FileNotFoundError(
        "No canonical sequence folder found. Expected canonical_sequences_from_dataset/ or canonical_sequences/."
    )


def load_array(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path)

    if path.suffix.lower() == ".npz":
        data = np.load(path)
        keys = list(data.keys())
        if not keys:
            raise ValueError(f"Empty npz file: {path}")
        return data[keys[0]]

    raise ValueError(f"Unsupported file type: {path}")


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or x.shape[0] < 2:
        return x.copy()

    kernel = np.ones(window, dtype=np.float32) / float(window)
    pad = window // 2

    if x.ndim == 1:
        padded = np.pad(x, (pad, pad), mode="edge")
        return np.convolve(padded, kernel, mode="valid")[: x.shape[0]]

    smoothed = np.zeros_like(x, dtype=np.float32)
    for idx in range(x.shape[1]):
        padded = np.pad(x[:, idx], (pad, pad), mode="edge")
        smoothed[:, idx] = np.convolve(padded, kernel, mode="valid")[: x.shape[0]]
    return smoothed


def safe_normalize(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def finite_difference(x: np.ndarray) -> np.ndarray:
    diff = np.diff(x, axis=0, prepend=x[:1])
    diff[0] = 0.0
    return diff


def infer_layout(num_joints: int) -> Layout:
    if num_joints == 75:
        return Layout(total_joints=75, body_joints=33, hand_joints=21, left_hand_start=33, right_hand_start=54)

    if num_joints == 56:
        return Layout(total_joints=56, body_joints=14, hand_joints=21, left_hand_start=14, right_hand_start=35)

    if num_joints > 42:
        body = num_joints - 42
        return Layout(total_joints=num_joints, body_joints=body, hand_joints=21, left_hand_start=body, right_hand_start=body + 21)

    body = max(1, num_joints)
    return Layout(total_joints=num_joints, body_joints=body, hand_joints=0, left_hand_start=body, right_hand_start=body)


def body_edges(body_joints: int) -> List[Tuple[int, int]]:
    if body_joints >= 14:
        return [
            (0, 1), (0, 2),
            (1, 3), (2, 4),
            (3, 5), (4, 6),
            (1, 7), (2, 8),
            (7, 9), (8, 10),
            (9, 11), (10, 12),
            (7, 13), (8, 13),
        ]

    return [(i, i + 1) for i in range(max(0, body_joints - 1))]


def body_angle_chains(body_joints: int) -> List[List[int]]:
    if body_joints >= 14:
        return [
            [0, 1, 3, 5],
            [0, 2, 4, 6],
            [1, 7, 9, 11],
            [2, 8, 10, 12],
            [1, 7, 13],
            [2, 8, 13],
        ]
    if body_joints >= 3:
        return [list(range(body_joints))]
    return []


def hand_angle_chains(start: int) -> List[List[int]]:
    return [
        [start + 0, start + 1, start + 2, start + 3, start + 4],
        [start + 0, start + 5, start + 6, start + 7, start + 8],
        [start + 0, start + 9, start + 10, start + 11, start + 12],
        [start + 0, start + 13, start + 14, start + 15, start + 16],
        [start + 0, start + 17, start + 18, start + 19, start + 20],
    ]


def valid_indices(indices: Sequence[int], total: int) -> bool:
    return all(0 <= idx < total for idx in indices)


def zscore_safe(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return (x - mean) / np.maximum(std, eps)


def triplet_angles(coords: np.ndarray, chains: List[List[int]]) -> np.ndarray:
    """Return joint-angle dynamics as degrees for each valid triplet in the chains."""
    features: List[np.ndarray] = []
    total_joints = coords.shape[1]

    for chain in chains:
        if len(chain) < 3 or not valid_indices(chain, total_joints):
            continue
        for i in range(len(chain) - 2):
            a, b, c = chain[i], chain[i + 1], chain[i + 2]
            v1 = coords[:, a, :] - coords[:, b, :]
            v2 = coords[:, c, :] - coords[:, b, :]
            v1 = safe_normalize(v1)
            v2 = safe_normalize(v2)
            cos_angle = np.clip(np.sum(v1 * v2, axis=-1), -1.0, 1.0)
            angle = np.degrees(np.arccos(cos_angle))
            features.append(angle)

    if not features:
        return np.zeros((coords.shape[0], 0), dtype=np.float32)

    return np.stack(features, axis=1).astype(np.float32)


def edge_vectors(coords: np.ndarray, edges: List[Tuple[int, int]]) -> np.ndarray:
    if not edges:
        return np.zeros((coords.shape[0], 0, 3), dtype=np.float32)

    vectors = [coords[:, j, :] - coords[:, i, :] for i, j in edges]
    return np.stack(vectors, axis=1).astype(np.float32)


def group_slice(layout: Layout) -> Dict[str, slice]:
    body = slice(0, layout.body_joints)
    if layout.hand_joints > 0:
        left = slice(layout.left_hand_start, layout.left_hand_start + layout.hand_joints)
        right = slice(layout.right_hand_start, layout.right_hand_start + layout.hand_joints)
    else:
        left = slice(layout.body_joints, layout.body_joints)
        right = slice(layout.body_joints, layout.body_joints)
    return {"body": body, "left_hand": left, "right_hand": right}


def region_stats(magnitude: np.ndarray, region: slice) -> np.ndarray:
    region_mag = magnitude[:, region]
    mean = region_mag.mean(axis=1)
    std = region_mag.std(axis=1)
    maximum = region_mag.max(axis=1)
    return np.stack([mean, std, maximum], axis=1)


def compute_motion_features(coords: np.ndarray, layout: Layout) -> Dict[str, np.ndarray]:
    """Compute the complete hierarchical motion representation for one sample."""
    pos = coords.astype(np.float32)
    vel = finite_difference(pos)
    acc = finite_difference(vel)

    pos_mag = np.linalg.norm(pos, axis=-1)
    vel_mag = np.linalg.norm(vel, axis=-1)
    acc_mag = np.linalg.norm(acc, axis=-1)

    body_sl, left_sl, right_sl = group_slice(layout).values()

    # Global body flow = the most compact summary of whole-skeleton motion.
    global_flow = np.stack(
        [
            pos_mag.mean(axis=1),
            pos_mag.std(axis=1),
            vel_mag.mean(axis=1),
            vel_mag.std(axis=1),
            acc_mag.mean(axis=1),
            acc_mag.std(axis=1),
        ],
        axis=1,
    ).astype(np.float32)

    # Regional articulation = body + left hand + right hand.
    region_list = [region_stats(pos_mag, body_sl)]
    if layout.hand_joints > 0:
        region_list.extend([region_stats(pos_mag, left_sl), region_stats(pos_mag, right_sl)])
    regional_position = np.concatenate(region_list, axis=1).astype(np.float32)

    region_list = [region_stats(vel_mag, body_sl)]
    if layout.hand_joints > 0:
        region_list.extend([region_stats(vel_mag, left_sl), region_stats(vel_mag, right_sl)])
    regional_velocity = np.concatenate(region_list, axis=1).astype(np.float32)

    region_list = [region_stats(acc_mag, body_sl)]
    if layout.hand_joints > 0:
        region_list.extend([region_stats(acc_mag, left_sl), region_stats(acc_mag, right_sl)])
    regional_acceleration = np.concatenate(region_list, axis=1).astype(np.float32)

    # Local articulation saliency = weighted blend of velocity and acceleration.
    local_saliency = 0.65 * zscore_safe(vel_mag) + 0.35 * zscore_safe(acc_mag)
    local_saliency = np.clip(local_saliency, 0.0, None).astype(np.float32)

    # Bone vectors over a hand-crafted hierarchical graph.
    edges = body_edges(layout.body_joints)
    if layout.hand_joints > 0:
        edges.extend([(layout.left_hand_start + i, layout.left_hand_start + j) for i, j in HAND_EDGES])
        edges.extend([(layout.right_hand_start + i, layout.right_hand_start + j) for i, j in HAND_EDGES])
    bones = edge_vectors(pos, edges)
    bone_mag = np.linalg.norm(bones, axis=-1).astype(np.float32)

    # Joint angle dynamics. A compact local articulation descriptor.
    chains = body_angle_chains(layout.body_joints)
    if layout.hand_joints > 0:
        chains.extend(hand_angle_chains(layout.left_hand_start))
        chains.extend(hand_angle_chains(layout.right_hand_start))
    angles = triplet_angles(pos, chains)

    # Temporal pyramid = smoothed energy at multiple scales.
    energy = 0.5 * vel_mag.mean(axis=1) + 0.5 * acc_mag.mean(axis=1)
    scales = [1, 3, 5, 9]
    pyramid = np.stack([moving_average(energy, scale) for scale in scales], axis=1).astype(np.float32)

    # Micro-temporal transition signal = derivative of the pyramid.
    pyramid_delta = finite_difference(pyramid).astype(np.float32)

    # Semantic motion representation = concatenated compact descriptor.
    semantic_representation = np.concatenate(
        [
            global_flow,
            regional_position,
            regional_velocity,
            regional_acceleration,
            pyramid,
            pyramid_delta,
            local_saliency.mean(axis=1, keepdims=True),
        ],
        axis=1,
    ).astype(np.float32)

    motion_vector_field = np.stack(
        [
            pos[:, :, 0],
            pos[:, :, 1],
            pos[:, :, 2],
            vel[:, :, 0],
            vel[:, :, 1],
            vel[:, :, 2],
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "positions": pos,
        "velocities": vel,
        "accelerations": acc,
        "pos_mag": pos_mag.astype(np.float32),
        "vel_mag": vel_mag.astype(np.float32),
        "acc_mag": acc_mag.astype(np.float32),
        "local_saliency": local_saliency,
        "bone_vectors": bones,
        "bone_magnitude": bone_mag,
        "joint_angles": angles,
        "global_flow": global_flow,
        "regional_position": regional_position,
        "regional_velocity": regional_velocity,
        "regional_acceleration": regional_acceleration,
        "motion_pyramid": pyramid,
        "motion_pyramid_delta": pyramid_delta,
        "semantic_representation": semantic_representation,
        "motion_vector_field": motion_vector_field,
        "energy": energy.astype(np.float32),
        "peak_frame": np.array([int(np.argmax(energy))], dtype=np.int32),
    }


def plot_sample(
    coords: np.ndarray,
    features: Dict[str, np.ndarray],
    layout: Layout,
    sign: str,
    sample_name: str,
    figure_path: Path,
) -> None:
    fig = plt.figure(figsize=(18, 12), facecolor=BG_COLOR)
    gs = gridspec.GridSpec(3, 2, figure=fig, height_ratios=[1.2, 1.0, 1.0], hspace=0.28, wspace=0.18)
    fig.suptitle(
        f"Stage 4 - Multi-Stream Feature Heatmaps | '{sign}' / '{sample_name}'\n"
        f"Hierarchical motion representation: global flow, regional articulation, local saliency, temporal pyramid",
        color=ACCENT,
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    ax_pos = fig.add_subplot(gs[0, :])
    im0 = ax_pos.imshow(features["pos_mag"].T, aspect="auto", cmap="inferno", origin="lower")
    ax_pos.set_title("Position Stream (spatial articulation)", color=ACCENT, fontsize=11)
    ax_pos.set_xlabel("Frame", color=TEXT_COLOR)
    ax_pos.set_ylabel("Joint", color=TEXT_COLOR)
    ax_pos.tick_params(colors=TEXT_COLOR, labelsize=8)
    ax_pos.set_facecolor(PANEL_COLOR)
    fig.colorbar(im0, ax=ax_pos, fraction=0.014, pad=0.02, label="Magnitude")

    ax_vel = fig.add_subplot(gs[1, 0])
    im1 = ax_vel.imshow(features["vel_mag"].T, aspect="auto", cmap="plasma", origin="lower")
    ax_vel.set_title("Velocity Stream (motion direction and speed)", color=ACCENT, fontsize=11)
    ax_vel.set_xlabel("Frame", color=TEXT_COLOR)
    ax_vel.set_ylabel("Joint", color=TEXT_COLOR)
    ax_vel.tick_params(colors=TEXT_COLOR, labelsize=8)
    ax_vel.set_facecolor(PANEL_COLOR)
    fig.colorbar(im1, ax=ax_vel, fraction=0.025, pad=0.02, label="Magnitude")

    ax_acc = fig.add_subplot(gs[1, 1])
    im2 = ax_acc.imshow(features["acc_mag"].T, aspect="auto", cmap="magma", origin="lower")
    ax_acc.set_title("Acceleration Stream (rhythm and emphasis)", color=ACCENT, fontsize=11)
    ax_acc.set_xlabel("Frame", color=TEXT_COLOR)
    ax_acc.set_ylabel("Joint", color=TEXT_COLOR)
    ax_acc.tick_params(colors=TEXT_COLOR, labelsize=8)
    ax_acc.set_facecolor(PANEL_COLOR)
    fig.colorbar(im2, ax=ax_acc, fraction=0.025, pad=0.02, label="Magnitude")

    ax_field = fig.add_subplot(gs[2, 0])
    peak = int(features["peak_frame"][0])
    frame = coords[peak]
    vel_frame = features["velocities"][peak]
    body_end = layout.body_joints
    left_end = layout.left_hand_start + layout.hand_joints if layout.hand_joints > 0 else layout.body_joints
    ax_field.set_title(f"Velocity Field at t={peak}", color=ACCENT, fontsize=11)
    ax_field.set_facecolor(PANEL_COLOR)
    ax_field.axhline(0, color="#30363d", lw=0.6)
    ax_field.axvline(0, color="#30363d", lw=0.6)
    ax_field.grid(True, color="#21262d", alpha=0.2)
    ax_field.set_xlim(np.percentile(frame[:, 0], 1) - 0.8, np.percentile(frame[:, 0], 99) + 0.8)
    ax_field.set_ylim(np.percentile(frame[:, 1], 1) - 0.8, np.percentile(frame[:, 1], 99) + 0.8)
    ax_field.invert_yaxis()

    def scatter_group(j_slice: slice, color: str, label: str) -> None:
        pts = frame[j_slice]
        vec = vel_frame[j_slice]
        if pts.size == 0:
            return
        ax_field.scatter(pts[:, 0], pts[:, 1], s=28, c=color, alpha=0.9, label=label, zorder=4)
        ax_field.quiver(
            pts[:, 0], pts[:, 1], vec[:, 0], vec[:, 1],
            angles="xy", scale_units="xy", scale=1.0,
            color=color, alpha=0.9, width=0.004, zorder=5,
        )

    scatter_group(slice(0, body_end), PALETTE[0], "Body")
    if layout.hand_joints > 0:
        scatter_group(slice(layout.left_hand_start, left_end), PALETTE[1], "Left Hand")
        scatter_group(slice(layout.right_hand_start, layout.right_hand_start + layout.hand_joints), PALETTE[2], "Right Hand")
    ax_field.legend(loc="upper right", fontsize=8, facecolor="#11161c", edgecolor="#30363d", labelcolor=TEXT_COLOR)
    ax_field.tick_params(colors=TEXT_COLOR, labelsize=8)

    ax_angle = fig.add_subplot(gs[2, 1])
    ax_angle.set_title("Joint Angle Dynamics (hierarchical articulation)", color=ACCENT, fontsize=11)
    ax_angle.set_facecolor(PANEL_COLOR)
    ax_angle.set_xlabel("Frame", color=TEXT_COLOR)
    ax_angle.set_ylabel("Angle (degrees)", color=TEXT_COLOR)
    ax_angle.grid(True, color="#21262d", alpha=0.2)
    ax_angle.tick_params(colors=TEXT_COLOR, labelsize=8)

    angles = features["joint_angles"]
    if angles.shape[1] == 0:
        ax_angle.text(0.5, 0.5, "No angle features available", transform=ax_angle.transAxes, color=TEXT_COLOR, ha="center", va="center")
    else:
        active = np.argsort(np.std(angles, axis=0))[::-1][:min(12, angles.shape[1])]
        for idx, column in enumerate(active):
            color = PALETTE[idx % len(PALETTE)]
            ax_angle.plot(angles[:, column], color=color, lw=1.4, alpha=0.85)
        ax_angle.set_ylim(0, max(180.0, float(np.nanmax(angles)) + 5.0))

    summary_lines = [
        f"Input shape: {coords.shape}",
        f"Global flow: {features['global_flow'].shape}",
        f"Regional position: {features['regional_position'].shape}",
        f"Regional velocity: {features['regional_velocity'].shape}",
        f"Regional acceleration: {features['regional_acceleration'].shape}",
        f"Bone vectors: {features['bone_vectors'].shape}",
        f"Joint angles: {features['joint_angles'].shape}",
        f"Semantic representation: {features['semantic_representation'].shape}",
        f"Peak motion frame: {peak}",
    ]
    fig.text(
        0.5,
        0.02,
        " | ".join(summary_lines),
        color=TEXT_COLOR,
        ha="center",
        va="bottom",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#11161c", edgecolor="#30363d", alpha=0.95),
    )

    for ax in [ax_pos, ax_vel, ax_acc, ax_field, ax_angle]:
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")

    plt.savefig(figure_path, dpi=160, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)


def process_dataset(input_root: Path, limit: int | None = None, generate_plots: bool = True) -> Dict:
    ensure_dirs()

    manifest_rows: List[Dict[str, object]] = []
    sign_prototypes: Dict[str, List[np.ndarray]] = {}
    processed = 0

    for sign_dir in sorted([p for p in input_root.iterdir() if p.is_dir()]):
        sign = sign_dir.name
        files = sorted(list(sign_dir.glob("*.npy")) + list(sign_dir.glob("*.npz")))
        if not files:
            continue

        for sample_file in files:
            if limit is not None and processed >= limit:
                break

            coords = load_array(sample_file)
            if coords.ndim == 2 and coords.shape[-1] == 3:
                coords = coords[None, ...]

            if coords.ndim != 3 or coords.shape[-1] != 3:
                print(f"Skipping {sample_file}: expected [T, J, 3], got {coords.shape}")
                continue

            layout = infer_layout(coords.shape[1])
            if layout.total_joints != coords.shape[1]:
                layout = Layout(
                    total_joints=coords.shape[1],
                    body_joints=min(layout.body_joints, coords.shape[1]),
                    hand_joints=layout.hand_joints if coords.shape[1] > layout.body_joints else 0,
                    left_hand_start=layout.body_joints,
                    right_hand_start=min(coords.shape[1], layout.body_joints + layout.hand_joints),
                )

            features = compute_motion_features(coords, layout)

            sign_feature_dir = FEATURE_ROOT / sign
            sign_figure_dir = FIGURE_ROOT / sign
            sign_feature_dir.mkdir(parents=True, exist_ok=True)
            sign_figure_dir.mkdir(parents=True, exist_ok=True)

            feature_path = sign_feature_dir / f"{sample_file.stem}.npz"
            figure_path = sign_figure_dir / f"{sample_file.stem}_stage4.png"

            np.savez_compressed(feature_path, **features)
            if generate_plots:
                plot_sample(coords, features, layout, sign, sample_file.stem, figure_path)

            sign_prototypes.setdefault(sign, []).append(features["semantic_representation"].mean(axis=0))

            manifest_rows.append(
                {
                    "sign": sign,
                    "sample": sample_file.stem,
                    "input_file": str(sample_file),
                    "feature_file": str(feature_path),
                    "figure_file": str(figure_path) if generate_plots else "",
                    "frames": int(coords.shape[0]),
                    "joints": int(coords.shape[1]),
                    "body_joints": int(layout.body_joints),
                    "hand_joints": int(layout.hand_joints),
                    "semantic_dim": int(features["semantic_representation"].shape[1]),
                    "angle_count": int(features["joint_angles"].shape[1]),
                    "peak_frame": int(features["peak_frame"][0]),
                }
            )
            processed += 1

        if limit is not None and processed >= limit:
            break

    manifest_path = OUTPUT_ROOT / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()) if manifest_rows else ["sign"])
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(row)

    prototype_payload = {}
    for sign, vectors in sign_prototypes.items():
        stacked = np.stack(vectors, axis=0)
        prototype_payload[sign] = {
            "count": int(stacked.shape[0]),
            "prototype": stacked.mean(axis=0).astype(np.float32),
            "prototype_std": stacked.std(axis=0).astype(np.float32),
        }

    prototype_path = OUTPUT_ROOT / "sign_prototypes.npz"
    np.savez_compressed(
        prototype_path,
        **{f"{sign}_prototype": value["prototype"] for sign, value in prototype_payload.items()},
        **{f"{sign}_prototype_std": value["prototype_std"] for sign, value in prototype_payload.items()},
    )

    summary = {
        "input_root": str(input_root),
        "output_root": str(OUTPUT_ROOT),
        "feature_root": str(FEATURE_ROOT),
        "figure_root": str(FIGURE_ROOT),
        "processed_samples": int(len(manifest_rows)),
        "sign_count": int(len(prototype_payload)),
        "per_sign": {sign: {"samples": int(v["count"]), "prototype_dim": int(v["prototype"].shape[0])} for sign, v in prototype_payload.items()},
        "representation_components": {
            "global_flow": 6,
            "regional_position": 9,
            "regional_velocity": 9,
            "regional_acceleration": 9,
            "motion_pyramid": 4,
            "motion_pyramid_delta": 4,
            "local_saliency_mean": 1,
        },
        "prototype_file": str(prototype_path),
        "manifest_file": str(manifest_path),
    }
    save_json(OUTPUT_ROOT / "summary.json", summary)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 hierarchical motion representation pipeline")
    parser.add_argument("--input-root", type=str, default=None, help="Input root containing canonical trajectories")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of samples to process")
    parser.add_argument("--no-plots", action="store_true", help="Skip rendering diagnostic plots")
    args = parser.parse_args()

    input_root = Path(args.input_root) if args.input_root else find_input_root()
    summary = process_dataset(input_root=input_root, limit=args.limit, generate_plots=not args.no_plots)

    print("\nStage 4 complete")
    print(f"  Input root: {summary['input_root']}")
    print(f"  Output root: {summary['output_root']}")
    print(f"  Processed samples: {summary['processed_samples']}")
    print(f"  Signs: {summary['sign_count']}")
    print(f"  Manifest: {summary['manifest_file']}")
    print(f"  Prototypes: {summary['prototype_file']}")


if __name__ == "__main__":
    main()