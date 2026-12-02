# SCoRE

Segmentation-Conditioned Regional Reasoning for Preoperative Metastatic
Assessment of Wilms Tumor via Asymmetric Multi-Task Learning.

## Algorithm

Three plane-specific ResNet-50 classifiers localize a tumor-centered volume.
The crop is expanded by 20% in each direction, resampled isotropically,
resized with its aspect ratio preserved, and zero-padded to 64 × 64 × 64.
Inter-slice context reweighting supplies a four-stage hierarchical encoder.
Its outputs feed the ECA segmentation decoder and WRT-FPN. The two-channel
segmentation logits condition regional descriptors, which are routed to KAN
experts and aggregated into the patient-level prediction.

## Equations and symbols

Code identifiers use ASCII equivalents of the manuscript symbols. Tensor
layouts are `[B, C, D, H, W]`, with the minibatch axis added to the manuscript's
per-volume notation.

| Manuscript | Code | Computation |
| --- | --- | --- |
| Section III-B | `TriPlanarVOI` | Three-plane detections → expanded crop → isotropic resampling → aspect-preserving resize → zero padding |
| (1)–(2) | `InterSliceContextReweighting` | `V_prime = V + P_d + P_hw`, `q = MP_hw(V_prime)`, `U = w * V` |
| (3) | `WindowTransformerBlock`, `FourStageEncoder` | Window attention and shifted-window attention with residual MLP updates, over four scales |
| Section III-C3 | `WRTFPN`, `SAF` | Channel alignment, adjacent-scale attention fusion, pyramid aggregation |
| Section III-D1 | `SegmentationDecoder` | ECA residual skips, upsampling and concatenation, residual convolutions, two-channel logits `S` |
| (4)–(5) | `KV_MoE` | `Z = Concat_c(F, Resize(S))`, 64 blocks, GAP descriptors `x_b` |
| (6)–(7) | `KV_MoE` | Independent `LN_r` and `LN_h`, top-two routing, capacity-limited expert aggregation, block logits `h_b` |
| (8) | `KANLinear` | `a_ji * SiLU(x_i)` plus B-spline terms `c_jim * B_im(x_i)`, summed over input channels |
| (9)–(10) | `KV_MoE` | Maximum router scores `c_b`, block weights `alpha_b`, `z_met`, `p_met`, and `L_bal` |
| (11)–(13) | `AdaptiveUncertaintyFocalLoss` | Confidence-dependent target smoothing and focal weighting |
| (14) | `self_distillation_loss` | Mean auxiliary AUFLoss plus mean `KL(p_l || p_met)` over four levels |
| (15) | `CEDiceLoss3D` | Voxel-wise cross-entropy plus per-sample, per-class soft Dice |
| (16) | `MultiTaskLoss` | Three uncertainty-weighted tasks, half the sum of log uncertainties, and `0.01 * L_bal` |

`z_aux[l]` denotes the four intermediate encoder predictions. The final
regional prediction `z_met` provides the teacher distribution denoted `p^(L)`
in equation (14). `S` always denotes the raw background/WT logits. `p_seg` is
the corresponding channel-wise softmax.

## Model interface

```python
from models import SCoRE, MultiTaskLoss

model = SCoRE()
criterion = MultiTaskLoss()
prediction = model(V)  # V: [B, 1, 64, 64, 64]
L_joint, terms = criterion(
    prediction["S"], prediction["z_met"], prediction["z_aux"],
    y_seg, y_cls, prediction["L_bal"],
)
```

`SCoRE()` constructs the inter-slice weighting, four-stage window Transformer,
ECA decoder, WRT-FPN, regional KAN experts, and auxiliary heads. `SCoREPipeline`
adds the three ResNet-50 localizers for full-volume inference. Each localizer
uses binary slice-presence supervision. `train_localizer_epoch` implements
this detector-training step, and `TriPlanarVOI` applies the geometric crop and
normalization to images and optional training masks.

The regional path uses a 4 × 4 × 4 grid, eight experts, top-two assignments,
and routing temperature 1. Expert capacity is `floor(1.25 * M * k / E) + 1`,
where `M` is the number of block descriptors in a minibatch. Overflow retains
assignments in minibatch/block order. Accepted loads are normalized by the
total accepted assignment count. The joint objective applies the balancing
coefficient once.

The configurable numerical defaults include encoder width 48, window size 7,
attention heads (3, 6, 12, 24), cubic B-splines with five grid intervals,
expert dropout 0.5, and squared soft-Dice normalization with smoothing 1e-5.
VOI extraction uses the finest input voxel spacing for isotropic resampling,
expands each side of the detected extent by 20%, and symmetrically zero-pads
the aspect-preserving resize to the input shape.

`train.py` provides in-memory optimization using AdamW, 150 epochs, batch size
two, weight decay 1e-4, ten warm-up epochs from 1e-5 to 2e-5, and cosine
decay to zero. `freeze_stages` selects early encoder stages to freeze, with a
default of two. Pretrained backbone tensors can be loaded with the standard
`load_state_dict` method. `PairedAugmentation` samples three transforms per
volume from six geometric, five intensity, and three artifact transforms.
Geometric transforms share their parameters between images and masks.

## Dependencies

Python 3.10 or later, PyTorch 2.4.0, torchvision 0.19.0, and MONAI 1.4.0.
