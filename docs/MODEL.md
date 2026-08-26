# Model, training methodology, and preprocessing

Reference for what this system is, how it was built, and what its numbers do
and do not support. Read alongside [`README.md`](../README.md) (results and
caveats) and [`vertex/DEPLOY.md`](../vertex/DEPLOY.md) (deployment).

---

## 1. Task

**New-lesion segmentation on longitudinal FLAIR** — the MSSEG-2 / MICCAI-2021
task. The input is a pair of FLAIR scans of the same patient at two
timepoints; the output is a voxel mask of lesions that are *new at the second
timepoint*, not of the total lesion burden.

That framing matters: a model that segments every hyperintensity beautifully
would score near zero here. The signal is the difference between two scans,
which is why both timepoints enter the network as channels of one input rather
than being processed separately and subtracted.

```mermaid
flowchart LR
    A["FLAIR t1<br/>NIfTI"] --> P
    B["FLAIR t2<br/>NIfTI"] --> P
    P["preprocess<br/>RAS · 1mm · z-score"] --> M["3D Attention U-Net<br/>sliding window"]
    M --> MASK["new-lesion mask<br/>NIfTI, 1mm RAS"]
    M --> UNC["uncertainty map<br/>MC-dropout std"]
    MASK --> V["review tool<br/>or Vertex endpoint"]
    UNC --> V
```

---

## 2. Data

| | |
|---|---|
| Dataset | MSSEG-2 (MICCAI 2021), research-use-only under a data use agreement |
| Cases | 40 patients, each with two co-registered FLAIR timepoints |
| Label | `ground_truth.nii.gz` — the challenge's consensus reference, not an individual rater |
| Split | 32 train / 8 validation |
| Validation cases | 013, 015, 016, 018, 019, 020, 021, 024 |

Two important properties of the split, stated plainly because they bound every
number this project reports:

- **The split is not random.** `build_loaders()` takes the first 8 cases in
  filesystem glob order as validation. It is deterministic and reproducible,
  but arbitrary — and `seed: 42` in the config is declared and never used for
  splitting. There is no cross-validation.
- **There is no test set.** Those same 8 cases were used to select the best
  checkpoint, so every number below is optimistically biased. The official
  60-case MSSEG-2 test set is not public.

**The timepoints are already co-registered by the dataset** (the files are
`flair_time01_on_middle_space` / `flair_time02_on_middle_space` — both scans
resampled into a common middle space). This pipeline performs **no
registration of its own**. Feeding it two unregistered clinical scans means
the network sees anatomy that moved between timepoints as change, which is
exactly the signal it was trained to call a lesion. Any real deployment has to
co-register the pair first.

---

## 3. Preprocessing

Identical in training, local inference, and the Vertex endpoint —
`src/data.py`'s `val_transforms` and `src/infer.py`'s `preprocess()` are kept
mirror images on purpose. A mismatch here is silent: the model still returns a
plausible-looking mask, it is just wrong.

| Step | Transform | Detail |
|---|---|---|
| 1 | `LoadImaged` | tp1 + tp2 stacked into one 2-channel volume |
| 2 | `AsDiscreted(threshold=0.5)` | labels forced to binary (training only) |
| 3 | `Orientationd(axcodes="RAS")` | consistent anatomical axes |
| 4 | `Spacingd(pixdim=(1,1,1))` | 1mm isotropic; bilinear for image, nearest for label |
| 5 | `NormalizeIntensityd(nonzero=True, channel_wise=True)` | per-channel z-score over non-zero (in-brain) voxels |

No skull-stripping, no bias-field correction, no histogram matching between
timepoints. Per-channel z-scoring over non-zero voxels is what carries the
intensity normalisation, and it is why the background stays at exactly zero.

**On spacing and geometry.** Because everything is resampled to 1mm before
inference, a predicted voxel is always exactly 1mm³ and the mask must be saved
with the *resampled* affine, not the input file's. Tagging 1mm output with a
0.5mm input affine puts the lesion at the wrong anatomical location in any
viewer — see `resampled_affine()` in `src/infer.py`.

**Caching.** `scripts/cache_resampled.py` writes a one-time RAS/1mm copy of
the dataset to `data_1mm/`, and `data_root` points there. The in-pipeline
`Orientationd`/`Spacingd` stay in place and become near no-ops, so this changes
nothing numerically — it removes a full-resolution load-and-resample from every
epoch, which was both the dominant per-epoch cost and the peak-memory event.

---

## 4. Architecture

**MONAI `AttentionUnet`**, 3D, 5.86M parameters — a U-Net with attention gates
on the skip connections (Oktay et al., 2018). The gates learn to suppress
skip-connection features that the decoder does not need, which for a sparse
target like new lesions is the relevant inductive bias.

```mermaid
flowchart TD
    IN["input · 2 ch · 64^3<br/>FLAIR tp1 + FLAIR tp2"] --> C0

    C0["conv block · 32 ch · 64^3"] -->|stride 2| C1["conv block · 64 ch · 32^3"]
    C1 -->|stride 2| C2["conv block · 128 ch · 16^3"]
    C2 -->|stride 2| C3["bottleneck · 256 ch · 8^3"]

    C3 --> U2["up-conv · 16^3"]
    C2 -. skip .-> G2{{"attention gate"}}
    U2 --> G2 --> D2["conv block · 128 ch · 16^3"]

    D2 --> U1["up-conv · 32^3"]
    C1 -. skip .-> G1{{"attention gate"}}
    U1 --> G1 --> D1["conv block · 64 ch · 32^3"]

    D1 --> U0["up-conv · 64^3"]
    C0 -. skip .-> G0{{"attention gate"}}
    U0 --> G0 --> D0["conv block · 32 ch · 64^3"]

    D0 --> OUT["1x1x1 conv<br/>2 ch · 64^3<br/>background / lesion"]
```

| | |
|---|---|
| Levels | 4 — channels `[32, 64, 128, 256]`, strides `[2, 2, 2]` |
| Attention gates | 3, one per skip connection |
| Dropout | `p = 0.1`, 14 dropout layers — also what makes MC-dropout possible at inference |
| Normalisation | BatchNorm3d (20 layers) |
| Parameters | 5,861,598 (all trainable) |
| Output | 2 logit channels at full patch resolution; softmax, channel 1 = lesion |

A `segresnet` alternative is wired into `build_model()` but was not used for
the shipped model.

---

## 5. Training methodology

```
python -m src.train --config configs/config.yaml
```

| | |
|---|---|
| Patches | 64³, sampled from the full volume |
| Batch | `batch_size 2` × `samples_per_volume 2` = 4 patches per step |
| Sampling | `RandCropByPosNegLabeld`, `pos:neg = 9:1` |
| Loss | `DiceFocalLoss(sigmoid, to_onehot_y)`, `weight=[1.0, 25.0]` |
| Optimiser | AdamW, lr 1e-4, weight decay 1e-5 |
| Schedule | Cosine annealing to 1e-6 |
| Precision | AMP (mixed precision) |
| Epochs | 460, validating every 5 |
| Selection | `best.pt` = highest validation Dice (shipped model: **epoch 439**) |
| Hardware | Single 10GB consumer GPU (Windows) |

### The two decisions that made it work

**Class weighting in the loss.** Some patients have fewer than 100 lesion
voxels in over 10 million. Unweighted, both the Dice and focal terms are
minimised by predicting all-background, and the model did exactly that —
validation Dice sat at 0.0 for six consecutive checkpoints. Upweighting the
lesion channel 25:1 makes a missed lesion voxel cost far more than a missed
background voxel. Even 25:1 is conservative against the true imbalance.

**Lesion-focused patch sampling.** With `pos:neg = 9:1`, nine of every ten
sampled patches are centred on a lesion voxel. Random 64³ crops from these
volumes are overwhelmingly empty, so this is what gives the minority class
enough signal density per step to learn from.

### Augmentation

Applied **after** cropping, so it runs on cheap 64³ patches rather than full
volumes:

| Transform | Probability | Applies to |
|---|---|---|
| `RandFlipd` (axes 0, 1, 2) | 0.5 each | image + label |
| `RandRotate90d` (max_k 3) | 0.3 | image + label |
| `RandScaleIntensityd` (±15%) | 0.5 | image only |
| `RandShiftIntensityd` (±0.15) | 0.5 | image only |
| `RandGaussianNoised` (σ 0.02) | 0.2 | image only |

Geometric transforms move image and label together; intensity transforms are
image-only, since perturbing a label with intensity noise is meaningless. The
pipeline originally had **no augmentation at all**, which with 32 training
cases is a large part of why the first model generalised poorly (per-case
validation Dice ranged 0.12–0.76, and it invented 151 lesion voxels on a case
with no lesions).

### Validation metric

Sliding-window inference over the full validation volume, then MONAI
`DiceMetric(include_background=False)`. Predictions and labels are
**decollated before `AsDiscrete`** — `argmax` operates per-sample on the
channel axis, so applying it to a batched `[B,C,H,W,D]` tensor argmaxes over
the batch axis instead and reports 0.0 regardless of prediction quality.

---

## 6. Inference

| | |
|---|---|
| Method | `sliding_window_inference`, ROI 64³, `sw_batch_size 4`, overlap 0.5 |
| Threshold | `softmax(logits)[lesion] > 0.5` |
| Uncertainty | MC-dropout, 10 stochastic passes, voxel-wise standard deviation |
| Output geometry | 1mm isotropic RAS, resampled affine |

**MC-dropout enables dropout layers only** — never `model.train()`. Putting the
whole model in train mode also re-enables BatchNorm's running-statistics
updates, so a single inference pass drifts `running_mean`/`running_var` away
from the trained values. In a CLI process that exits immediately this is
invisible; in a long-lived server that loads the model once and reuses it
(`webapp/app.py`, `vertex/serve.py`) it permanently corrupts every subsequent
prediction. This was confirmed empirically before being fixed: one
`mc_dropout=True` request changed the plain mask output of every later request
in the same process.

Uncertainty is the voxel-wise std across passes, on an absolute [0, 0.5] scale.
On a real case ~99.9% of voxels sit near 1e-6 with a handful of genuine values
reaching ~0.43, so it must never be percentile-normalised for display —
stretching that distribution renders the numerical noise floor as if it were
signal. `UNC_MIN_SHOW = 0.02` in `src/infer.py` is the shared floor below which
nothing is drawn or counted.

---

## 7. Results

Measured on the 8 validation cases, epoch-439 checkpoint:

| metric | value |
|---|---|
| Voxel Dice (mean) | **0.41** |
| Lesion-detection F1 | **0.62** |
| Lesion recall | 16 / 20 detected |
| False-positive lesion clusters | 16 |

Published state of the art on this task is **Dice ≈ 0.56, F1 ≈ 0.57**
([MICCAI 2024](https://papers.miccai.org/miccai-2024/288-Paper0920.html),
self-supervised pre-training plus synthetic lesion augmentation). **This model
is materially below SOTA on Dice.** Its F1 must not be compared with the
published 0.567: that was computed on the official 60-case test set under the
organisers' protocol, while this is 8 non-held-out cases used for checkpoint
selection.

Retraining (baseline epoch 314 → epoch 439) traded voxel overlap for detection
quality, which is the trade worth making for this task:

| | baseline (ep. 314) | shipped (ep. 439) |
|---|---|---|
| Voxel Dice | 0.4519 | 0.4108 |
| Lesion F1 | 0.4051 | **0.6154** |
| False-positive clusters | 43 | **16** |
| Lesion TP / FN | 16 / 4 | 16 / 4 |

Detection is what MSSEG-2 ranked on, and it is what a reader actually needs:
the same 16 lesions are found with 27 fewer spurious clusters to dismiss.

Reproduce with `python eval_compare.py runs/baseline_epoch314_dice0.527.pt runs/best.pt`.

### Per case

| case | GT voxels | predicted | Dice | lesions | found | missed | spurious clusters | voxel precision |
|---|---|---|---|---|---|---|---|---|
| 024 | 358 | 349 | **0.775** | 6 | 6 | 0 | 0 | 79% |
| 016 | 369 | 307 | 0.681 | 6 | 5 | 1 | 2 | 75% |
| 020 | 55 | 37 | 0.609 | 1 | 1 | 0 | 0 | 76% |
| 021 | 1066 | 1125 | 0.433 | 4 | 3 | 1 | 3 | 42% |
| 018 | 242 | 233 | 0.379 | 2 | 1 | 1 | 8 | 39% |
| 013 | 20 | 21 | **0.000** | 1 | 0 | 1 | 1 | 0% |
| 019 | **0** | **311** | 0.000 | 0 | 0 | 0 | 2 | 0% |
| 015 | 0 | 0 | n/a | 0 | 0 | 0 | 0 | n/a |

Read the two ends of that table together, because they are the honest summary
of this model:

- **024 and 020 are what it looks like working**: every lesion found, nothing
  invented — including 020's single 55-voxel lesion, which is small.
- **013 and 019 are the two failure modes.** 013 misses a 20-voxel lesion
  outright, and the 21 voxels it does predict sit somewhere else entirely, so
  the matching counts are a coincidence rather than a near miss. 019 is worse
  and more instructive: the ground truth contains **no new lesions at all**,
  and the model draws 311 voxels across two clusters on a clean scan.
- **018 carries the false-positive burden**: 8 spurious clusters against 1
  correctly found lesion.

Half of what this model flags is not a lesion (lesion-level precision 0.500).
That is the number to quote when someone asks what is wrong with it, and it is
why the tool is positioned as a reader aid rather than anything that stands
alone.

Predicted volume can also look accurate while being wrong: on case 021 the
predicted 1.125 mL matched ground truth (1.066 mL) within 6%, yet only 42% of
predicted voxels were on lesion — the false positives and false negatives
happened to cancel. Volume is a size cue, not a measurement.

---

## 8. Interpretability: what was tried and what ships

`src/interpret.py` implements **Grad-CAM++** and **attention-gate maps**, and
both still run on request. Neither is shown in the clinical view, and neither
should be presented as "why the model decided this":

- **Grad-CAM++** is dominated by convolution boundary-padding artifacts,
  including outside the brain, even after correcting the scoring function to
  the summed positive lesion logit.
- **Attention-gate maps** trace the skull boundary rather than
  lesion-relevant tissue. That is a real property of how these gates behave in
  this architecture, not a bug to chase.

What survived review, and what the tool and endpoint actually show, is the
**mask plus the MC-dropout uncertainty map**. Uncertainty is the honest
interpretability signal here: it marks where the model itself disagrees across
stochastic passes, which is directly actionable for a reader deciding where to
look harder.

The Vertex endpoint therefore defaults `explain` to `false`. Setting it `true`
returns the maps for research use and roughly doubles the request's GPU time.

---

## 9. Limitations and intended use

**Research prototype and screening aid. Not an FDA-cleared diagnostic device.**
Every output requires physician review and radiologist confirmation.

- Trained on 32 patients from a single challenge dataset. No external
  validation, no multi-scanner or multi-site evaluation.
- No held-out test set; reported numbers are optimistically biased.
- Below published SOTA on voxel Dice.
- **Requires co-registered FLAIR timepoints.** No registration is performed.
- Trained on 1mm-resampled data; inputs at other resolutions are resampled,
  and very anisotropic acquisitions are outside what it has seen.
- Misses small lesions: a 20-voxel lesion scored 0.00.
- Predicted volume is not a validated volumetric measurement.

Known routes to close the SOTA gap, both from the current best method:
self-supervised pre-training, and synthetic lesion augmentation.

---

## 10. Reproducing

```bash
pip install -r requirements.txt
python scripts/prepare_msseg.py <extracted_dataset_dir> --out ./data   # DUA required
python scripts/cache_resampled.py --src ./data --out ./data_1mm
python -m src.train --config configs/config.yaml
python eval_compare.py runs/baseline_epoch314_dice0.527.pt runs/best.pt
uvicorn webapp.app:app --port 8000
```

Environment the shipped model was trained and evaluated in: MONAI 1.6.0,
PyTorch 2.5.1+cu121, Python 3.12, single 10GB NVIDIA GPU. The serving
container pins `monai==1.6.0` for state_dict compatibility.
