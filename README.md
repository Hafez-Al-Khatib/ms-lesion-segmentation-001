# MS Lesion Segmentation — MONAI + Vertex AI

3D Attention U-Net for **new** multiple-sclerosis lesion segmentation on
longitudinal FLAIR pairs (MSSEG-2 / MICCAI-2021 task), with a browser tool for
review and a Vertex AI serving path.

**[`docs/MODEL.md`](docs/MODEL.md)** — architecture diagram, training
methodology, preprocessing, and the full limitations list.
**[`vertex/DEPLOY.md`](vertex/DEPLOY.md)** — deployment runbook.

---

## ⚠️ Data is not in this repository

The MSSEG / MSSEG-2 dataset is **research-use-only**, released under a data use
agreement after registration. It is not redistributed here, and `.gitignore`
excludes the scans, every resampled copy, and any rendered overlay (those are
still patient brain images). Request access at the
[challenge portal](https://portal.fli-iam.irisa.fr/msseg-challenge/data) or via
[Shanoir](https://shanoir.irisa.fr/shanoir-ng/challenge-request).

Trained checkpoints are also excluded (size); the deployment path uploads them
straight to GCS — see `vertex/DEPLOY.md`.

---

## Performance — read this before quoting any number

Measured on 8 validation cases held out from training (epoch-439 checkpoint):

| metric | value |
|---|---|
| Voxel Dice (mean) | **0.41** |
| Lesion-detection F1 | **0.62** |
| Lesion recall | 16 / 20 detected |

Published state of the art on this task is **Dice ≈ 0.56, F1 ≈ 0.57**
([MICCAI 2024](https://papers.miccai.org/miccai-2024/288-Paper0920.html), using
self-supervised pre-training plus synthetic lesion augmentation).

**This model is below SOTA on Dice and should not be presented as competitive
with it.** Three caveats matter:

1. **n = 8** validation cases, two of which contain no lesions. Confidence
   intervals are wide; single cases move the mean substantially.
2. Those same 8 cases were used for checkpoint selection, so the numbers are
   **optimistically biased**. There is no held-out test set — the official
   60-case MSSEG-2 test set is not public.
3. Published results were computed on that official test set under the
   organisers' protocol, so **these numbers are not directly comparable**.

Known routes to close the gap: self-supervised pre-training and synthetic
lesion augmentation (what the current SOTA method adds over this architecture).

Per-case behaviour is uneven — best case Dice 0.78 (all 6 lesions found, no
false positives), worst 0.00. Two failures matter more than the mean: one case
misses a 20-voxel lesion entirely, and on one of the two lesion-free scans the
model invents 311 voxels across 2 clusters. Lesion-level precision is **0.500**
— half of what it flags is not a lesion. Full per-case table in
[`docs/MODEL.md`](docs/MODEL.md#per-case).

Total predicted volume can look accurate while being wrong: on one case
predicted volume matched ground truth within 6%, but only 42% of the predicted
voxels were actually on lesion (false positives and false negatives cancelled).
**Do not read the volume figure as a reliable volumetric estimate.**

---

## Layout

```
docs/MODEL.md              model card: architecture, training, preprocessing
configs/config.yaml        one config for local, Colab and Vertex AI
src/data.py                NIfTI loading, lesion-focused patch sampling, augmentation
src/model.py               Attention U-Net / SegResNet factory, weighted DiceFocal loss
src/train.py               training loop (AMP, cosine LR, val dice, checkpoints)
src/infer.py               sliding-window inference (+ MC-dropout uncertainty)
src/interpret.py           Grad-CAM++, attention maps (research use — see note below)
src/render.py              slice rendering shared by the web tool and CLI
webapp/                    browser tool (FastAPI): mask + uncertainty review.
                           Runs the model locally, or set MS_WEBAPP_BACKEND=vertex
                           to delegate to a deployed endpoint
vertex/serve.py            Vertex AI online-prediction server
vertex/DEPLOY.md           full deployment runbook
scripts/prepare_msseg.py   arrange the downloaded dataset into images/ + labels/
scripts/cache_resampled.py one-time RAS/1mm cache (large speed + memory win)
scripts/strip_checkpoint.py serving-only checkpoint (70.5MB -> 23.5MB)
scripts/make_smoketest_pair.py synthetic pair for testing a deployment
eval_compare.py            honest A/B evaluation of two checkpoints
```

## Quick start

```bash
pip install -r requirements.txt

# 1. arrange the dataset (after obtaining it under the DUA)
python scripts/prepare_msseg.py <extracted_dataset_dir> --out ./data

# 2. cache at RAS/1mm — avoids re-resampling full volumes every epoch
python scripts/cache_resampled.py --src ./data --out ./data_1mm

# 3. train
python -m src.train --config configs/config.yaml

# 4. review in the browser
uvicorn webapp.app:app --port 8000     # then open http://localhost:8000
```

Useful env vars for the web tool:

- `MS_WEBAPP_DEVICE=cpu` — run inference on CPU so it can coexist with a GPU
  training job
- `MS_WEBAPP_CHECKPOINT=runs/<file>.pt` — serve a specific checkpoint

## Deployment

See **`vertex/DEPLOY.md`** for the full runbook (billing → APIs → GPU quota →
bucket → build → deploy → test → teardown). Check GPU quota early: a fresh GCP
project often has zero, and approval can take days.

The endpoint returns the mask, the uncertainty map, and lesion statistics.
Grad-CAM++/attention maps are opt-in (`"explain": true`) and research-only —
see below. The checkpoint is not in this repo; DEPLOY.md step 5 uploads it to
GCS from the training machine.

## On the interpretability outputs

Grad-CAM++ and attention-gate maps are computed by `src/interpret.py` but are
**deliberately not shown in the clinical view**. Under review neither held up:
Grad-CAM was dominated by convolution boundary-padding artifacts, and the
attention gates trace the skull boundary rather than lesion-relevant tissue (a
property of how they behave in this architecture, not a bug). Presenting either
to a clinician as "why the model decided this" would be misleading. The mask and
the MC-dropout uncertainty map are what survived review, and are what the tool
shows.

## Intended use

Research prototype and screening aid. **Not an FDA-cleared diagnostic device.**
Outputs require physician review, clinical correlation, and radiologist
confirmation before any clinical decision.
