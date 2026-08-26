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

The current model is **epoch 439**. Confirm you are shipping that one and not
an older checkpoint still sitting in `runs/`:

```bash
python -c "import torch; c=torch.load('runs/best.pt', map_location='cpu'); print(c['epoch'], c['best_dice'])"
# expect: 439 0.4790521562099457
```

### Ship the serving checkpoint, not the training one

A training checkpoint carries AdamW's optimizer state, which is two extra
tensors per parameter - **twice the size of the weights themselves**. Of
`best.pt`'s 70.5MB, 47MB is resume state that inference never reads.

```bash
python scripts/strip_checkpoint.py runs/best.pt --out runs/best_serving.pt
# 70.5MB -> 23.5MB (67% smaller)
```

The weight tensors are copied unchanged and the fields the server reads
(`epoch`, `best_dice`, `config`) are kept, so predictions are bit-identical -
verified on case 021: same 1125 lesion voxels, identical probability map. Keep
the full checkpoint locally if you might train further; the slim one cannot
resume training.

Upload whichever you use as `runs/best.pt` in step 5 so the rest of the
commands read the same.

### Nothing else goes to GCS

Only the checkpoint, and later one test case. **The dataset is never
uploaded** - not `data/` (5.3GB), not `data_1mm/` (1.8GB), not the raw case
folders. The endpoint receives one pair of scans per request; there is no
training or batch job in this deployment that would need the corpus.

## Deploying from the packaged ZIP (e.g. in Cloud Shell)

If you were handed `ms-lesion-deploy-package-ep439.zip`, the checkpoint is
already inside it and there is nothing to fetch from the training machine.

```bash
unzip -q ms-lesion-deploy-package-ep439.zip -d ms-lesion
cd ms-lesion
ls runs/best.pt configs/config.yaml vertex/serve.py    # sanity check
```

Cloud Shell specifics worth knowing before you start:

- Its home directory persists (5GB) but **the VM itself is ephemeral** and is
  reclaimed after ~20 minutes idle. Step 8 waits synchronously for 10-20
  minutes; run it inside `tmux` (preinstalled) so a dropped tab doesn't kill
  the wait. The Vertex operation continues server-side either way, but you'd
  lose the printed endpoint ID.
- `gcloud`, `gsutil` and `unzip` are preinstalled and already authenticated as
  your console login, so step 0's `gcloud auth login` is unnecessary there -
  just set the project.
- Cloud Shell's system Python is externally managed, so a bare `pip install`
  (step 7) may refuse with `externally-managed-environment`. Use a venv:
  `python3 -m venv ~/venv && source ~/venv/bin/activate` first.

## 0. One-time setup

```bash
gcloud auth login                             # not needed in Cloud Shell
gcloud config set project PROJECT_ID          # replace with your actual project ID

PROJECT=$(gcloud config get-value project)    # later steps use $PROJECT and $BUCKET
```

Set `PROJECT` (and `BUCKET`, in step 4) once and the rest of the commands can
be pasted as written. Both are plain shell variables, so re-export them if
your session drops - a stale placeholder is the most common way these steps
fail.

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
online prediction, which silently blocks deployment at the very last step
(step 8) after everything else has already worked.

Check the **Vertex AI** quota, not Compute Engine. Vertex-managed serving
runs on Google-managed infrastructure and consumes
`aiplatform.googleapis.com` quota; a healthy Compute Engine GPU quota tells
you nothing about whether step 8 will succeed.

Console > IAM & Admin > Quotas & System Limits, filter the service to
**Vertex AI API** and the metric to **custom model serving**, then find the
row for your accelerator and region (e.g. NVIDIA T4, us-central1).

If it reads 0, select the row > Edit Quotas > request an increase. This takes
anywhere from minutes to a day or two on a new project - plan accordingly,
and don't be surprised if step 8 fails on quota alone.

## 4. Create a GCS bucket

```bash
BUCKET=your-bucket-name        # globally unique, lowercase
gsutil mb -l us-central1 gs://$BUCKET
```

This bucket will hold patient scans and predictions derived from them. Keep it
private (uniform bucket-level access, no `allUsers`), and in a region your data
agreement allows.

## 5. Upload the trained checkpoint

This is the only large file the deployment needs - ~23.5MB if you stripped it,
70.5MB if not.

```bash
gsutil cp runs/best.pt gs://$BUCKET/ms-lesion/runs/best.pt
```

## 6. Create an Artifact Registry repo and build the serving container

```bash
PROJECT=$(gcloud config get-value project)

gcloud artifacts repositories create ms-lesion-repo \
    --repository-format=docker --location=us-central1

gcloud builds submit --config vertex/cloudbuild.yaml \
    --substitutions=_IMAGE=us-central1-docker.pkg.dev/$PROJECT/ms-lesion-repo/ms-lesion-server
```

`$PROJECT` rather than a `PROJECT_ID` placeholder on purpose. Leaving the
placeholder in fails with `could not parse reference`, not a helpful
not-found: **Docker image references must be lowercase**, so the capitals in
`PROJECT_ID` make the name invalid before anything is even looked up.

Create the Artifact Registry repo *first*. If it doesn't exist, the build
runs to completion and only then fails on push - about 12 minutes wasted.

The source argument is omitted because `gcloud builds submit` already
defaults it to `.`. A trailing `\` followed by a space is a common way to lose
it silently: the backslash escapes the space instead of continuing the line.

Run it from the project root (the directory containing `src/`, `configs/`,
`vertex/`), not from inside `vertex/`.

**Use the config file, not `--tag`.** `gcloud builds submit --tag IMAGE .`
runs a remote `docker build -t IMAGE .` and requires the Dockerfile to sit at
the source root - and `gcloud builds submit` has **no `-f`/`--file` flag** to
point at `vertex/Dockerfile.serve` (that flag belongs to `docker build`).
Passing one fails with `unrecognized arguments: -f`. `vertex/cloudbuild.yaml`
does the `-f` inside a build step instead. The quick alternative, if you
prefer `--tag`, is `cp vertex/Dockerfile.serve Dockerfile` first.

The build takes roughly 10-15 minutes: it pulls a multi-GB PyTorch/CUDA base
image and pip-installs MONAI on top. `cloudbuild.yaml` raises the build
timeout to 30 minutes for that reason - the Cloud Build default is 10, and
this build can exceed it.

`.gcloudignore` keeps patient data and the 70MB checkpoint out of the upload;
the image never needs the checkpoint, it fetches it from GCS at startup.

MONAI is pinned to `1.6.0` in `Dockerfile.serve` deliberately: the checkpoint
is a state_dict against MONAI's `AttentionUnet`, so a newer MONAI that
restructures that network becomes a `load_state_dict` key error at container
startup - an endpoint that deploys and then fails its health check. Don't
relax that pin without re-testing a real prediction.

## 7. Install the Python deps this deploy script needs

```bash
python3 -m venv ~/venv && source ~/venv/bin/activate     # skip if you have your own env
pip install google-cloud-aiplatform google-cloud-storage
```

The venv is not optional on Cloud Shell and other Debian-based images: their
system Python is marked externally managed, and a bare `pip install` there
fails with `error: externally-managed-environment`.

## 8. Deploy to an endpoint

```bash
python vertex/deploy_endpoint.py \
    --project $PROJECT \
    --bucket $BUCKET \
    --image us-central1-docker.pkg.dev/$PROJECT/ms-lesion-repo/ms-lesion-server \
    --checkpoint-gcs-uri gs://$BUCKET/ms-lesion/runs/best.pt \
    --gpu NVIDIA_TESLA_T4
```

This takes 10-20 minutes (Vertex provisions a GPU-backed serving instance).
It prints an endpoint ID at the end - save it, you'll need it for the next
step and for tearing it down later.

## 9. Test it

### First, a smoke test with no patient data

The MSSEG-2 data is DUA-restricted, so putting real scans into a cloud project
- especially someone else's - is a data-sharing decision. Verify the
deployment works before you have to make it:

```bash
python scripts/make_smoketest_pair.py --out smoketest      # 2 x 3.1MB, synthetic

python vertex/test_endpoint.py \
    --project $PROJECT --bucket $BUCKET --endpoint-id ENDPOINT_ID \
    --case-id smoketest \
    --tp1 smoketest/synthetic_tp1.nii.gz --tp2 smoketest/synthetic_tp2.nii.gz
```

A 200 with a sane body proves the whole chain: GCS download, preprocessing,
sliding-window inference, MC-dropout, NIfTI writing, GCS upload, response
shape. It proves **nothing about model quality** - these are ellipsoids with
bright blobs, not brains, and the mask that comes back is not a clinical
result. Model quality lives in `docs/MODEL.md`.

### Then, a real case

Two FLAIR NIfTI files, same patient, two timepoints, already co-registered
(the model does no registration - see docs/MODEL.md). From the dataset that is
`data/images/<case>_tp1.nii.gz` / `_tp2.nii.gz`.

```bash
python vertex/test_endpoint.py \
    --project $PROJECT \
    --bucket $BUCKET \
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
gsutil cp gs://$BUCKET/ms-lesion/predictions/021/021_pred.nii.gz .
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

## 9b. Point the review UI at the endpoint

The browser tool in `webapp/` normally loads `runs/best.pt` and runs inference
itself. Set `MS_WEBAPP_BACKEND=vertex` and it instead delegates every request
to your deployed endpoint - same interface, no model loaded locally, no GPU
needed on whatever machine serves the page:

```bash
MS_WEBAPP_BACKEND=vertex GCP_PROJECT=$PROJECT GCP_REGION=us-central1 GCS_BUCKET=$BUCKET VERTEX_ENDPOINT_ID=1234567890     uvicorn webapp.app:app --port 8000
```

Open http://localhost:8000. Confirm which backend is live at
`/api/health` - it reports `"backend": "vertex"`.

Per request the gateway uploads the two scans to
`gs://$BUCKET/ms-lesion/webapp-inputs/<run-id>/`, calls the endpoint, pulls
the mask and uncertainty NIfTI back, renders the slice previews, and
**deletes the uploaded scans** (set `MS_WEBAPP_KEEP_UPLOADS=1` to retain them
for debugging). Predictions are kept under `ms-lesion/predictions/<run-id>/`.

Rendering happens in the gateway rather than the endpoint on purpose: slice
previews for one case measure ~2.5MB, and Vertex caps responses at
[1.5MB](https://cloud.google.com/vertex-ai/docs/predictions/custom-container-requirements)
on a shared public endpoint - `rawPredict` included. Returning them inline
would fail at runtime, not merely waste bandwidth.

### Why a server has to sit in the middle

A Vertex endpoint needs a Google OAuth token on every request and serves no
CORS headers, so a browser cannot call it directly. Something server-side has
to hold the credentials; this gateway is that thing. Static hosting for the
page alone is not an option.

### Giving it a shareable URL (Cloud Run)

Running the gateway locally is enough for a demo you drive yourself. For a
URL someone else can open, Cloud Run is the right host: it scales to zero, so
it costs nothing while idle - unlike the endpoint, which bills continuously.

```bash
UI_IMAGE=us-central1-docker.pkg.dev/$PROJECT/ms-lesion-repo/ms-lesion-ui

gcloud builds submit --config webapp/cloudbuild.yaml \
    --substitutions=_IMAGE=$UI_IMAGE

gcloud run deploy ms-lesion-ui \
    --image $UI_IMAGE --region us-central1 \
    --memory 4Gi --cpu 2 --timeout 900 \
    --allow-unauthenticated \
    --set-env-vars MS_WEBAPP_BACKEND=vertex,GCP_PROJECT=$PROJECT,GCP_REGION=us-central1,GCS_BUCKET=$BUCKET,VERTEX_ENDPOINT_ID=ENDPOINT_ID,MS_WEBAPP_USER=clinician,MS_WEBAPP_PASSWORD=pick-a-real-password
```

`--memory 4Gi --timeout 900` are both needed, not padding: the gateway loads
and resamples a full-resolution volume to draw the backdrop, and a request
with MC-dropout runs eleven passes on the endpoint - well past Cloud Run's
300s default.

The Cloud Run service account needs `roles/aiplatform.user` on the project
and read/write on the bucket:

```bash
SA=$(gcloud run services describe ms-lesion-ui --region us-central1 \
     --format='value(spec.template.spec.serviceAccountName)')
gcloud projects add-iam-policy-binding $PROJECT \
    --member=serviceAccount:$SA --role=roles/aiplatform.user
gsutil iam ch serviceAccount:$SA:objectAdmin gs://$BUCKET
```

#### About that password

`MS_WEBAPP_PASSWORD` puts HTTP Basic auth in front of every route. It is set
here because `--allow-unauthenticated` is what makes the URL clickable, and
an open URL to this page means anyone who finds it can upload scans and spend
your GPU budget.

Basic auth over HTTPS is a **demo-grade** control: one shared credential, no
audit trail, visible in the service's env vars to anyone with project access.
It is appropriate for showing the tool to colleagues. It is not appropriate
for real patient data - for that, drop `--allow-unauthenticated` and use
Cloud Run IAM (`--member=user:someone@example.com --role=roles/run.invoker`)
or put IAP in front, and move the password into Secret Manager
(`--set-secrets MS_WEBAPP_PASSWORD=ms-lesion-ui-password:latest`).

Leaving `MS_WEBAPP_PASSWORD` unset disables the gate entirely, which is the
right default for localhost and the wrong one for anything public.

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
| `misconfigured, "traffic_split" not set` | That endpoint exists but has no model deployed to it. A re-run of `deploy_endpoint.py` creates a *new* endpoint each time unless you pass `--endpoint-id`, so it is easy to end up with several empty ones - `gcloud ai endpoints list` then `describe` each to find the one with a `deployedModels` entry |

## Request / response reference

See the docstring at the top of `vertex/serve.py` for the full request and
response JSON shape, and what each field means.
