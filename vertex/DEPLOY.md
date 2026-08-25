# Deploying the MS lesion segmentation model to Vertex AI

This deploys a **live, always-on prediction endpoint** on Vertex AI. Because
the model works on large 3D volumes (not small JSON payloads), requests
reference input files already in Google Cloud Storage (GCS) and the endpoint
writes its outputs (segmentation mask, Grad-CAM++ heatmap, attention maps,
uncertainty map, PNG overlay) back to GCS too - see `vertex/serve.py` for the
exact request/response format.

Run every command below on the machine where you're authenticated into the
target GCP project (not necessarily the machine training ran on).

**Cost warning:** step 8 deploys a GPU-backed instance that bills
continuously while it's up, whether or not it's actively serving requests.
Step 10 shows how to tear it down when you're done testing.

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
timepoints). If you don't have your own, ask for a sample pair from the
training dataset (`data/images/<case>_tp1.nii.gz` / `_tp2.nii.gz`).

```bash
python vertex/test_endpoint.py \
    --project PROJECT_ID \
    --bucket YOUR_BUCKET_NAME \
    --endpoint-id ENDPOINT_ID \
    --case-id 013 \
    --tp1 /path/to/013_tp1.nii.gz \
    --tp2 /path/to/013_tp2.nii.gz
```

It prints a JSON response with GCS URIs for the mask and explainability
outputs. Download and view them:

```bash
gsutil cp gs://YOUR_BUCKET_NAME/ms-lesion/predictions/013/013_overlay.png .
gsutil cp gs://YOUR_BUCKET_NAME/ms-lesion/predictions/013/013_pred.nii.gz .
```

The PNG opens in any image viewer. The `.nii.gz` mask/heatmap files open in
a NIfTI viewer (ITK-SNAP, 3D Slicer, or `nibabel` + `matplotlib` in Python)
overlaid on the original FLAIR.

**Known limitation, not a bug to chase:** the Grad-CAM++ heatmap uses a
whole-volume mean-pooled score, which tends to produce a diffuse signal
rather than tight lesion-specific localization - a known characteristic of
this scoring approach on such a sparse target, not a defect in the
deployment itself.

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

## Request / response reference

See the docstring at the top of `vertex/serve.py` for the full request and
response JSON shape, and what each field means.
