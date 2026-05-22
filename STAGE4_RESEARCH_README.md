# Stage 4 Hierarchical Motion Representation

This stage converts canonical skeletal trajectories into a multi-stream motion representation.

## What it produces

* `stage4_outputs/feature_tensors/<sign>/<sample>.npz`
* `stage4_outputs/figures/<sign>/<sample>_stage4.png`
* `stage4_outputs/manifest.csv`
* `stage4_outputs/summary.json`
* `stage4_outputs/sign_prototypes.npz`

## Run

```powershell
python stage4_motion_representation.py
```

## Optional controls

```powershell
python stage4_motion_representation.py --limit 10
python stage4_motion_representation.py --no-plots
python stage4_motion_representation.py --input-root canonical_sequences_from_dataset
```

## Representation components

* Global flow: compact gesture-level motion summary
* Regional articulation: body, left hand, right hand statistics
* Local saliency: joint-wise motion emphasis
* Bone vectors: graph edge geometry
* Joint angle dynamics: articulation change over time
* Temporal pyramid: multi-scale smoothed motion energy
* Semantic prototype: sign-level mean embedding