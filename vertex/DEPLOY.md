# Deploying the MS lesion segmentation model to Vertex AI

This deploys a **live, always-on prediction endpoint** on Vertex AI. Because
the model works on large 3D volumes (not small JSON payloads), requests
reference input files already in Google Cloud Storage (GCS) and the endpoint
writes its outputs back to GCS - see `vertex/serve.py` for the exact
request/response format.

**Outputs per request:** the segmentation mask and the MC-dropout uncertainty
map, plus lesion statistics in the JSON response. Grad-CAM++ / attention maps
are still available behind `"explain": true`, but they are **off by default**
and are not for clinical presentation - see
[Interpretability](../docs/MODEL.md#8-interpretability-what-was-tried-and-what-ships).

For what the model is, how it was trained, and what its numbers actually mean,
read **[`docs/MODEL.md`](../docs/MODEL.md)** before presenting this to anyone.

Run every command below on the machine where you're authenticated into the
target GCP project (not necessarily the machine training ran on).

**Cost warning:** step 8 deploys a GPU-backed instance that bills
continuously while it's up, whether or not it's actively serving requests.
Step 10 shows how to tear it down when you're done testing.

## What you have to bring from the training machine

The trained checkpoint is **not in this repository** (`.gitignore` excludes
`runs/` - it is a ~70MB derived work of DUA-restricted data). Cloning the repo
gets you the code only. Step 5 uploads the checkpoint to GCS directly from the
machine that trained it; everything else can be done from anywhere.

The current model is **epoch 439** (`runs/best.pt`, 70,469,726 bytes). Confirm
you are shipping that one and not an older checkpoint still sitting in `runs/`:

```bash
python -c "import torch; c=torch.load('runs/best.pt', map_location='cpu'); print(c['epoch'], c['best_dice'])"
# expect: 439 0.4790521562099457
```

## 0. One-time setup

```bash
gcloud auth login
gcloud config set project PROJECT_ID          # replace with your actual project ID
```

## 1. Enable billing

Vertex AI, Cloud Build, and GPU-backed compute all require an active billing
account. Go to https://console.cloud.google.com/billing, link (or create) a
billing account, then attach it to PROJECT_ID. This is the one step that
can't be done from the CLI without a payment method already on file - do it
in the console.

Verify it took effect:
```bash
gcloud billing projects describe PROJECT_ID
# billingEnabled should read: true
```

## 2. Enable required APIs

```bash
gcloud services enable \
    aiplatform.googleapis.com \
    storage.googleapis.com \
    cloudbuild.googleapis.com \
    artifactregistry.googleapis.com \
    --project PROJECT_ID
```

## 3. Check GPU quota (do this before building anything)

New/unused projects often start with **zero** quota for GPU-backed Vertex AI
custom prediction, which silently blocks deployment at the very last step
(step 8) after everything else has already worked. Check now:

```bash
gcloud compute regions describe us-central1 --project=PROJECT_ID
```

Look for a quota named something like `NVIDIA_T4_GPUS` (or whichever
accelerator you plan to use - see step 8's `--gpu` flag) under that region's
quota list. If it's 0, request an increase in the console:
IAM & Admin > Quotas > filter by the GPU type > Edit Quotas. This can take
anywhere from minutes to a day or two to approve for a new project - plan
accordingly, and don't be surprised if step 8 fails on quota alone.

## 4. Create a GCS bucket

```bash
gsutil mb -l us-central1 gs://YOUR_BUCKET_NAME
```

This bucket will hold patient scans and predictions derived from them. Keep it
private (uniform bucket-level access, no `allUsers`), and in a region your data
agreement allows.

## 5. Upload the trained checkpoint

From the machine that has `runs/best.pt` (the training machine):
```bash
gsutil cp runs/best.pt gs://YOUR_BUCKET_NAME/ms-lesion/runs/best.pt
```

## 6. Create an Artifact Registry repo and build the serving container

```bash
gcloud artifacts repositories create ms-lesion-repo \
    --repository-format=docker --location=us-central1 --project=PROJECT_ID

gcloud builds submit \
    --tag us-central1-docker.pkg.dev/PROJECT_ID/ms-lesion-repo/ms-lesion-server \
    -f vertex/Dockerfile.serve .
```

This takes a few minutes (it's building a PyTorch+CUDA base image plus our
deps). Run it from the project root (the directory containing `src/`,
`configs/`, `vertex/`), not from inside `vertex/`.

MONAI is pinned to `1.6.0` in `Dockerfile.serve` deliberately: the checkpoint
is a state_dict against MONAI's `AttentionUnet`, so a newer MONAI that
restructures that network becomes a `load_state_dict` key error at container
startup - an endpoint that deploys and then fails its health check. Don't
relax that pin without re-testing a real prediction.

## 7. Install the Python deps this deploy script needs

```bash
pip install google-cloud-aiplatform google-cloud-storage
```

## 8. Deploy to an endpoint

```bash
python vertex/deploy_endpoint.py \
    --project PROJECT_ID \
    --bucket YOUR_BUCKET_NAME \
    --image us-central1-docker.pkg.dev/PROJECT_ID/ms-lesion-repo/ms-lesion-server \
    --checkpoint-gcs-uri gs://YOUR_BUCKET_NAME/ms-lesion/runs/best.pt \
    --gpu NVIDIA_TESLA_T4
```

This takes 10-20 minutes (Vertex provisions a GPU-backed serving instance).
It prints an endpoint ID at the end - save it, you'll need it for the next
step and for tearing it down later.

## 9. Test it

You need one real test case: two FLAIR NIfTI files (same patient, two
timepoints). If you don't have your own, use a pair from the dataset
(`data/images/<case>_tp1.nii.gz` / `_tp2.nii.gz`).

```bash
python vertex/test_endpoint.py \
    --project PROJECT_ID \
    --bucket YOUR_BUCKET_NAME \
    --endpoint-id ENDPOINT_ID \
    --case-id 021 \
    --tp1 /path/to/021_tp1.nii.gz \
    --tp2 /path/to/021_tp2.nii.gz
```

A healthy response looks like this (real numbers for case 021):

```json
{"predictions": [{
  "case_id": "021",
  "lesion_voxel_count": 1125,
  "lesion_volume_ml": 1.125,
  "max_uncertainty": 0.368,
  "uncertain_voxels": 472,
  "model_epoch": 439,
  "mask_uri": "gs://YOUR_BUCKET/ms-lesion/predictions/021/021_pred.nii.gz",
  "uncertainty_uri": "gs://YOUR_BUCKET/ms-lesion/predictions/021/021_uncertainty.nii.gz",
  "disclaimer": "Research prototype, not an FDA-cleared diagnostic device. ..."
}]}
```

**Check `model_epoch` in the response.** It is read from the checkpoint the
container actually loaded, so it's the one reliable way to catch having
deployed a stale `best.pt` from the bucket. It should read `439`.

`uncertain_voxels` moves by a few percent between identical requests. That is
expected, not a fault: MC-dropout is stochastic by construction.

Download and view the outputs:

```bash
gsutil cp gs://YOUR_BUCKET_NAME/ms-lesion/predictions/021/021_pred.nii.gz .
```

The `.nii.gz` files open in any NIfTI viewer (ITK-SNAP, 3D Slicer, or
`nibabel` + `matplotlib`) overlaid on the FLAIR. They are written at **1mm
isotropic RAS with the resampled affine**, not the input file's geometry -
which is what makes them land in the correct anatomical place when overlaid
(see `resampled_affine` in `src/infer.py`).

Add `--explain` to also request Grad-CAM++ and attention maps. Research use
only: on review, Grad-CAM was dominated by convolution boundary-padding
artifacts and the attention gates trace the skull boundary rather than lesion
tissue. Do not put them in front of a clinician as "why the model decided
this". They also roughly double the GPU time of the request.

## 10. Tear down when you're done (stop the GPU billing)

```bash
python -c "
from google.cloud import aiplatform
aiplatform.init(project='PROJECT_ID', location='us-central1')
endpoint = aiplatform.Endpoint('ENDPOINT_ID')
for deployed in endpoint.list_models():
    endpoint.undeploy(deployed_model_id=deployed.id)
endpoint.delete()
"
```

Or via console: Vertex AI > Online prediction > Endpoints > select it >
Undeploy model, then delete the endpoint.

## If something fails

| Symptom | Cause |
|---|---|
| Deploy fails at step 8 with a quota message | GPU quota is 0 for that accelerator/region - see step 3 |
| Endpoint deploys but never becomes healthy | The container returns 503 from `/health` until the model finishes loading. Check Cloud Logging for the `[serve] model loaded ...` line; if it never appears, the checkpoint download or `load_state_dict` failed |
| `load_state_dict` key errors in the logs | Container MONAI differs from the training version - keep the `monai==1.6.0` pin (step 6) |
| `no output_uri_prefix in the request and OUTPUT_GCS_PREFIX not set` | Pass `output_uri_prefix` per instance, or set `--output-gcs-prefix` at deploy time |
| Prediction fails with a GCS 403 | The endpoint's service account needs read/write on the bucket |
| `model_epoch` is not 439 | The bucket holds an older `best.pt` - re-run step 5 |

## Request / response reference

See the docstring at the top of `vertex/serve.py` for the full request and
response JSON shape, and what each field means.
