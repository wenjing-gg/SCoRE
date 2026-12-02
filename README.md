<h1 align="center">SCoRE</h1>

<p align="center">
  <strong>Segmentation-Conditioned Regional Reasoning for Preoperative Metastatic<br>
  Assessment of Wilms Tumor via Asymmetric Multi-Task Learning</strong>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#implementation">Implementation</a> ·
  <a href="#equation-reference">Equations</a>
</p>

<p align="center">
  <a href="assets/SCoRE.png">
    <img src="assets/SCoRE.png" width="100%" alt="SCoRE framework: tri-planar tumor localization, inter-slice context reweighting, a hierarchical 3D Transformer, and segmentation-conditioned regional reasoning with WRT-FPN and KV-MoE.">
  </a>
</p>

<p align="center">
  <em>Segmentation logits connect tumor delineation to regional evidence aggregation for metastatic assessment.</em><br>
  <a href="assets/SCoRE.png">View the full-resolution framework</a>
</p>

## Overview

SCoRE jointly predicts a volumetric tumor mask and patient-level metastatic
status from contrast-enhanced CT. Its forward path connects four components.

| Component | Role |
| --- | --- |
| **Tri-planar localization** | Three ResNet-50 detectors define a tumor-centered volume with peritumoral context, normalized to **64 × 64 × 64**. |
| **Volumetric representation** | Inter-slice context reweighting and a four-stage 3D Transformer encode local detail and anatomical context. |
| **Segmentation-conditioned reasoning** | An ECA decoder supplies two-channel logits to WRT-FPN features. **64 regional blocks** are routed to **8 KAN experts**, with **top-2 selection** and confidence-weighted aggregation. |
| **Joint optimization** | AUFLoss, four intermediate classification heads, self-distillation, and learned task uncertainties supervise the two outputs. |

## Quick start

### Installation

Use **Python 3.10+** with **PyTorch 2.4.0**, **torchvision 0.19.0**, and
**MONAI 1.4.0**. Install the dependencies from the repository root.

```bash
pip install -r requirements.txt
```

### Forward pass and objective

`V` is a batch of localized volumes. `y_seg` contains voxel-wise class indices,
and `y_cls` contains patient-level class indices. Both target tensors use
`torch.long`. Input tensors and model parameters must be on the same device.

```python
from models import SCoRE, MultiTaskLoss

model = SCoRE()
criterion = MultiTaskLoss()

prediction = model(V)
L_joint, terms = criterion(
    prediction["S"],
    prediction["z_met"],
    prediction["z_aux"],
    y_seg,
    y_cls,
    prediction["L_bal"],
)
L_joint.backward()
```

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `V` | `[B, 1, 64, 64, 64]` | Localized CT volumes |
| `y_seg` | `[B, 64, 64, 64]` | Background/WT segmentation targets |
| `y_cls` | `[B]` | Metastatic-status targets |
| `prediction["S"]` | `[B, 2, 64, 64, 64]` | Background/WT segmentation logits |
| `prediction["p_seg"]` | `[B, 2, 64, 64, 64]` | Segmentation probabilities |
| `prediction["z_met"]` | `[B, 2]` | Patient-level classification logits |
| `prediction["p_met"]` | `[B, 2]` | Patient-level class probabilities |
| `prediction["z_aux"]` | Four tensors of shape `[B, 2]` | Intermediate classification logits |
| `prediction["L_bal"]` | Scalar | Expert-balancing objective |

`TriPlanarVOI` applies the three detectors and geometric normalization to a
full volume and, optionally, its training mask. `SCoREPipeline` combines this
localization stage with the joint model. Trained parameters are loaded through
`load_state_dict`, and inference uses `eval()` mode.

## Implementation

| Source | Main components |
| --- | --- |
| [models/localization.py](models/localization.py) | `SliceClassifier`, `TriPlanarVOI`, `SCoREPipeline` |
| [models/attention.py](models/attention.py) | 3D window attention, shifted windows, patch merging, four-stage encoder |
| [models/score.py](models/score.py) | ICR, ECA decoder, auxiliary heads, `SCoRE` |
| [models/FPN.py](models/FPN.py) | Channel/spatial attention, SAF, WRT-FPN |
| [models/regional.py](models/regional.py) | Segmentation conditioning, top-2 routing, block aggregation |
| [models/kan.py](models/kan.py) | B-spline KAN layers |
| [models/loss.py](models/loss.py) | AUFLoss, soft Dice, self-distillation, joint objective |
| [data_augmentation.py](data_augmentation.py) | Paired image/mask augmentation |
| [train.py](train.py) | Detector training, joint optimization, learning-rate schedule |

### Training configuration

| Setting | Default |
| --- | --- |
| Optimizer | AdamW |
| Epochs / batch size | 150 / 2 |
| Weight decay | `1e-4` |
| Warm-up | 10 epochs, learning rate `1e-5 → 2e-5` |
| Decay | Cosine schedule to zero |
| Augmentation | 3 transforms sampled per volume from 6 geometric, 5 intensity, and 3 artifact transforms |

<details>
<summary><strong>Architecture and numerical parameters</strong></summary>

- The encoder uses width 48, window size 7, and attention heads `(3, 6, 12, 24)`.
- The regional path uses a `4 × 4 × 4` grid, eight experts, top-two assignments,
  and routing temperature 1. Expert capacity is `floor(1.25 * M * k / E) + 1`,
  where `M` is the number of block descriptors in a minibatch.
- Overflow retains assignments in minibatch/block order. Accepted loads are
  normalized by the total accepted assignment count.
- KAN layers use cubic B-splines with five grid intervals. Expert dropout is 0.5.
- Soft Dice uses squared normalization with smoothing `1e-5`.
- VOI construction uses the finest input voxel spacing for isotropic resampling,
  expands each side of the detected extent by 20%, preserves aspect ratio when
  resizing, and symmetrically zero-pads to the input shape.
- `freeze_stages` selects the early encoder stages to freeze, with a default of two.

</details>

## Equation reference

Code identifiers use ASCII equivalents of the manuscript symbols. Volumetric
tensors follow `[B, C, D, H, W]`, adding a minibatch axis to the paper's notation.

<details>
<summary><strong>Expand the correspondence between equations and code</strong></summary>

| Manuscript | Code | Computation |
| --- | --- | --- |
| Section III-B | `TriPlanarVOI` | Three-plane detections → expanded crop → isotropic resampling → aspect-preserving resize → zero padding |
| (1)–(2) | `InterSliceContextReweighting` | `V_prime = V + P_d + P_hw`, `q = MP_hw(V_prime)`, `U = w * V` |
| (3) | `WindowTransformerBlock`, `FourStageEncoder` | Window attention and shifted-window attention with residual MLP updates across four scales |
| Section III-C3 | `WRTFPN`, `SAF` | Channel alignment, adjacent-scale attention fusion, pyramid aggregation |
| Section III-D1 | `SegmentationDecoder` | ECA residual skips, upsampling, concatenation, residual convolutions, and two-channel logits `S` |
| (4)–(5) | `KV_MoE` | `Z = Concat_c(F, Resize(S))`, 64 blocks, GAP descriptors `x_b` |
| (6)–(7) | `KV_MoE` | Independent `LN_r` and `LN_h`, top-two routing, capacity-limited expert aggregation, block logits `h_b` |
| (8) | `KANLinear` | `a_ji * SiLU(x_i)` plus B-spline terms `c_jim * B_im(x_i)`, summed over input channels |
| (9)–(10) | `KV_MoE` | Maximum router scores `c_b`, block weights `alpha_b`, `z_met`, `p_met`, and `L_bal` |
| (11)–(13) | `AdaptiveUncertaintyFocalLoss` | Confidence-dependent target smoothing and focal weighting |
| (14) | `self_distillation_loss` | Mean auxiliary AUFLoss plus mean `KL(p_l ∥ p_met)` over four levels |
| (15) | `CEDiceLoss3D` | Voxel-wise cross-entropy plus per-sample, per-class soft Dice |
| (16) | `MultiTaskLoss` | Three uncertainty-weighted tasks, half the sum of log uncertainties, and `0.01 * L_bal` |

`z_aux[l]` denotes the four intermediate encoder predictions. The final
regional prediction `z_met` provides the teacher distribution denoted `p^(L)`
in equation (14). `S` denotes the raw background/WT logits, and `p_seg` is the
corresponding channel-wise softmax. The joint objective applies the balancing
coefficient once.

</details>
