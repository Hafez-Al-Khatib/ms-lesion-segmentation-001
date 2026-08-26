"""Browser review tool: upload paired FLAIR timepoints (or pick a sample
case), get back a lesion segmentation mask + uncertainty map rendered for
browser viewing, plus lesion volume stats and general workflow reference
notes.

Run:
    uvicorn webapp.app:app --reload --port 8000
Then open http://localhost:8000

Two backends, chosen with MS_WEBAPP_BACKEND:

  local  (default)  Loads runs/best.pt and runs inference in this process.
                    Needs a GPU (or patience) on whatever machine serves the
                    UI. No cloud resources involved.

  vertex            Delegates inference to a deployed Vertex AI endpoint:
                    uploads the scans to GCS, calls the endpoint, and renders
                    the returned mask. No model is loaded here at all, so the
                    UI can run anywhere - and the GPU exists in exactly one
                    place, the endpoint you already pay for.

    MS_WEBAPP_BACKEND=vertex \
    GCP_PROJECT=my-project GCP_REGION=us-central1 \
    GCS_BUCKET=my-bucket VERTEX_ENDPOINT_ID=1234567890 \
        uvicorn webapp.app:app --port 8000

The frontend is identical either way - it only ever talks to /api/analyze on
this server. That indirection is not optional for the Vertex case: a Vertex
endpoint requires a Google OAuth token per request and does not serve CORS
headers, so a browser cannot call it directly. Something server-side has to
hold the credentials, and this is it.
"""
import json
import os
import secrets
import shutil
import tempfile
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles

APP_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(APP_DIR)

# "local" runs the model here; "vertex" calls a deployed endpoint.
BACKEND = os.environ.get("MS_WEBAPP_BACKEND", "local").lower()

# Optional HTTP Basic gate. Unset (the default) means no authentication,
# which is correct for localhost. Set MS_WEBAPP_PASSWORD whenever the UI is
# reachable from anywhere else: this page accepts brain MRI uploads and drives
# a GPU that bills by the second, so an open URL is both a data-exposure and a
# spend problem. Basic auth over HTTPS is a demo-grade control - for anything
# carrying real patient data, put a proper identity layer (IAP, or Cloud Run
# IAM with per-user invoker bindings) in front instead.
UI_USER = os.environ.get("MS_WEBAPP_USER", "clinician")
UI_PASSWORD = os.environ.get("MS_WEBAPP_PASSWORD")
_basic = HTTPBasic(auto_error=False)


def require_auth(creds: HTTPBasicCredentials = Depends(_basic)):
    if not UI_PASSWORD:
        return
    # compare_digest on bytes, and both fields always compared, so a wrong
    # username doesn't return faster than a wrong password.
    ok = creds is not None and (
        secrets.compare_digest(creds.username.encode(), UI_USER.encode())
        & secrets.compare_digest(creds.password.encode(), UI_PASSWORD.encode()))
    if not ok:
        raise HTTPException(status_code=401, detail="authentication required",
                             headers={"WWW-Authenticate": "Basic"})


app = FastAPI(title="MS Lesion Analysis", dependencies=[Depends(require_auth)])
app.mount("/static", StaticFiles(directory=os.path.join(APP_DIR, "static")), name="static")

_state = {}

NEXT_STEPS = [
    "Correlate findings with clinical presentation and neurological exam - "
    "this tool flags candidate regions, it does not diagnose.",
    "For new-diagnosis workup, consider dissemination in space/time per the "
    "McDonald criteria alongside these findings.",
    "Compare against prior imaging where available to distinguish new/enlarging "
    "lesions from stable chronic findings.",
    "Regions with high uncertainty (uncertainty map) warrant closer manual "
    "review before being treated as confirmed findings.",
    "If clinically indicated, schedule follow-up FLAIR/T2 imaging per your "
    "institution's standard MS surveillance interval.",
]


# ---------------------------------------------------------------------------
# startup
# ---------------------------------------------------------------------------

@app.on_event("startup")
def startup():
    if BACKEND == "vertex":
        _init_vertex()
    else:
        _load_local_model()


def _load_local_model():
    # Imported here, not at module scope: in vertex mode this process never
    # touches torch/MONAI, which is what lets the UI run on a small CPU-only
    # host next to a GPU endpoint.
    import torch
    from src.config import load_config
    from src.model import build_model

    cfg = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
    # MS_WEBAPP_DEVICE=cpu lets this run alongside a GPU training job without
    # competing for VRAM (inference is ~50s on CPU vs ~30s on GPU - slower but
    # it keeps the tool usable while a long training run holds the GPU).
    # MS_WEBAPP_CHECKPOINT points at a specific checkpoint, so a training run
    # rewriting runs/best.pt underneath doesn't silently swap the served model.
    forced = os.environ.get("MS_WEBAPP_DEVICE")
    device = torch.device(forced) if forced else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    ckpt_path = os.environ.get("MS_WEBAPP_CHECKPOINT",
                                os.path.join(PROJECT_ROOT, "runs", "best.pt"))
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    _state.update(cfg=cfg, device=device, model=model,
                   epoch=ckpt.get("epoch"), best_dice=ckpt.get("best_dice"))
    print(f"[webapp] local backend: model loaded (epoch {ckpt.get('epoch')}, "
          f"val dice {ckpt.get('best_dice'):.4f}) on {device}")


def _init_vertex():
    from google.cloud import aiplatform, storage

    missing = [k for k in ("GCP_PROJECT", "GCS_BUCKET", "VERTEX_ENDPOINT_ID")
               if not os.environ.get(k)]
    if missing:
        raise RuntimeError(
            f"MS_WEBAPP_BACKEND=vertex needs these env vars: {', '.join(missing)}")

    project = os.environ["GCP_PROJECT"]
    region = os.environ.get("GCP_REGION", "us-central1")
    aiplatform.init(project=project, location=region)

    # Warm the heavy imports now instead of inside the first request. This
    # mode still needs MONAI to reproduce the endpoint's RAS/1mm resample for
    # the display backdrop, and that import chain takes tens of seconds - on
    # Cloud Run it would otherwise land entirely on whoever loads the page
    # first. Importing here also fails fast at startup if the image is missing
    # them, rather than 502-ing on a real request.
    from src.infer import preprocess  # noqa: F401
    from src.render import render_result_images  # noqa: F401

    _state.update(
        vertex_endpoint=aiplatform.Endpoint(os.environ["VERTEX_ENDPOINT_ID"]),
        gcs=storage.Client(project=project),
        bucket=os.environ["GCS_BUCKET"],
        # Scans uploaded through the browser are deleted from GCS once the
        # prediction returns. They are patient images and the endpoint has no
        # further use for them; set MS_WEBAPP_KEEP_UPLOADS=1 to retain them
        # for debugging.
        keep_uploads=os.environ.get("MS_WEBAPP_KEEP_UPLOADS", "").lower()
                     in ("1", "true", "yes"),
    )
    print(f"[webapp] vertex backend: endpoint {os.environ['VERTEX_ENDPOINT_ID']} "
          f"in {region}, staging via gs://{os.environ['GCS_BUCKET']}")


# ---------------------------------------------------------------------------
# routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(APP_DIR, "static", "index.html")) as f:
        return f.read()


@app.get("/api/health")
def health():
    ready = "model" in _state or "vertex_endpoint" in _state
    return {"status": "ok" if ready else "loading",
            "backend": BACKEND,
            "model_epoch": _state.get("epoch"),
            "model_val_dice": _state.get("best_dice")}


@app.get("/api/cases")
def list_cases():
    # Sample cases come from a local copy of the dataset. In vertex mode that
    # copy usually isn't present (and shouldn't need to be), so the picker
    # just comes back empty and the UI falls back to upload.
    img_dir = os.path.join(PROJECT_ROOT, "data", "images")
    if not os.path.isdir(img_dir):
        return {"cases": []}
    ids = sorted({f.split("_tp1")[0] for f in os.listdir(img_dir) if "_tp1" in f})
    return {"cases": ids}


@app.post("/api/analyze")
async def analyze(case_id: str = Form(default=None),
                   tp1_file: UploadFile = File(default=None),
                   tp2_file: UploadFile = File(default=None),
                   mc_dropout: bool = Form(default=True)):
    with tempfile.TemporaryDirectory() as tmp:
        if case_id:
            img_dir = os.path.join(PROJECT_ROOT, "data", "images")
            tp1_path = os.path.join(img_dir, f"{case_id}_tp1.nii.gz")
            tp2_path = os.path.join(img_dir, f"{case_id}_tp2.nii.gz")
            if not (os.path.exists(tp1_path) and os.path.exists(tp2_path)):
                return JSONResponse({"error": f"unknown case_id: {case_id}"}, status_code=404)
        elif tp1_file and tp2_file:
            case_id = "upload"
            tp1_path = os.path.join(tmp, "tp1.nii.gz")
            tp2_path = os.path.join(tmp, "tp2.nii.gz")
            with open(tp1_path, "wb") as f:
                shutil.copyfileobj(tp1_file.file, f)
            with open(tp2_path, "wb") as f:
                shutil.copyfileobj(tp2_file.file, f)
        else:
            return JSONResponse({"error": "provide case_id or both tp1_file and tp2_file"},
                                 status_code=400)

        try:
            if BACKEND == "vertex":
                return _analyze_vertex(case_id, tp1_path, tp2_path, mc_dropout, tmp)
            return _analyze_local(case_id, tp1_path, tp2_path, mc_dropout)
        except FileNotFoundError as e:
            return JSONResponse({"error": str(e)}, status_code=400)


# ---------------------------------------------------------------------------
# local backend
# ---------------------------------------------------------------------------

def _analyze_local(case_id, tp1_path, tp2_path, mc_dropout):
    import numpy as np
    from src.infer import preprocess, predict_volume
    from src.render import render_result_images, UNC_MIN_SHOW

    cfg, device, model = _state["cfg"], _state["device"], _state["model"]

    try:
        image = preprocess([tp1_path, tp2_path], cfg)
    except Exception as e:
        return JSONResponse({"error": f"failed to load/preprocess input: {e}"}, status_code=400)

    prob, unc = predict_volume(model, image, cfg, device, mc_dropout=mc_dropout)
    thr = cfg["inference"]["threshold"]
    mask = (prob > thr).numpy()[0].astype(np.uint8)  # (H,W,D), already at 1mm spacing
    uncertainty = unc.numpy()[0].astype(np.float32) if unc is not None else None

    # Grad-CAM++/attention maps are computed but deliberately not shown
    # here: neither held up under visual review (Grad-CAM was dominated
    # by conv boundary-padding artifacts outside the brain even after
    # fixing the scoring function; the attention gates trace the skull
    # boundary rather than lesion-relevant regions - a real property of
    # how they function in this architecture, not a bug). Shipping
    # either as a labeled "explainability" feature for physicians would
    # risk being actively misleading. The mask and uncertainty map are
    # the two outputs that held up under review, so those are what's
    # shown. See src/interpret.py's run_explain if you want the raw
    # Grad-CAM/attention NIfTI files for research use anyway.
    images = render_result_images(image[0].numpy(), mask, uncertainty)

    lesion_voxels = int(mask.sum())
    return _response(
        case_id, lesion_voxels, images,
        max_unc=round(float(uncertainty.max()), 3) if uncertainty is not None else None,
        unc_voxels=int((uncertainty >= UNC_MIN_SHOW).sum()) if uncertainty is not None else None,
        epoch=_state.get("epoch"), val_dice=_state.get("best_dice"))


# ---------------------------------------------------------------------------
# vertex backend
# ---------------------------------------------------------------------------

def _gcs_upload(local_path, blob_path):
    bucket = _state["gcs"].bucket(_state["bucket"])
    bucket.blob(blob_path).upload_from_filename(local_path)
    return f"gs://{_state['bucket']}/{blob_path}"


def _gcs_download(gcs_uri, local_path):
    blob_path = gcs_uri[len(f"gs://{_state['bucket']}/"):]
    _state["gcs"].bucket(_state["bucket"]).blob(blob_path).download_to_filename(local_path)


def _analyze_vertex(case_id, tp1_path, tp2_path, mc_dropout, tmp):
    run_id = uuid.uuid4().hex[:12]
    in_prefix = f"ms-lesion/webapp-inputs/{run_id}"
    tp1_uri = _gcs_upload(tp1_path, f"{in_prefix}/tp1.nii.gz")
    tp2_uri = _gcs_upload(tp2_path, f"{in_prefix}/tp2.nii.gz")

    instance = {
        "case_id": case_id,
        "tp1_uri": tp1_uri,
        "tp2_uri": tp2_uri,
        "output_uri_prefix": f"gs://{_state['bucket']}/ms-lesion/predictions/{run_id}",
        "mc_dropout": mc_dropout,
        "explain": False,
    }

    try:
        raw = _state["vertex_endpoint"].raw_predict(
            body=json.dumps({"instances": [instance]}).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        body = raw.text if hasattr(raw, "text") else raw.data.decode("utf-8")
        pred = json.loads(body)["predictions"][0]
    except Exception as e:
        return JSONResponse({"error": f"Vertex endpoint call failed: {e}"}, status_code=502)
    finally:
        if not _state["keep_uploads"]:
            _delete_blobs(in_prefix)

    if "error" in pred:
        return JSONResponse({"error": f"endpoint returned an error: {pred['error']}"},
                             status_code=502)

    images = _render_from_gcs(pred, tp1_path, tp2_path, tmp)

    return _response(
        case_id, pred.get("lesion_voxel_count", 0), images,
        max_unc=pred.get("max_uncertainty"),
        unc_voxels=pred.get("uncertain_voxels"),
        epoch=pred.get("model_epoch"), val_dice=_state.get("best_dice"))


def _render_from_gcs(pred, tp1_path, tp2_path, tmp):
    """Draw the slice previews here, from the NIfTI the endpoint wrote.

    The endpoint does not return rendered images, and cannot: one case's
    previews measured 2.46MB against Vertex's 1.5MB response cap (which
    applies to rawPredict too). So the mask and uncertainty volumes come back
    from GCS and are rendered client-side.

    The FLAIR backdrop is re-derived locally with the same preprocess() the
    endpoint ran, because the mask lives on the 1mm resampled grid rather
    than the input file's - anything else would overlay the mask on a
    differently-shaped volume. That costs a CPU resample of the input
    (seconds, no GPU) plus the download.
    """
    import nibabel as nib
    import numpy as np
    from src.config import load_config
    from src.infer import preprocess
    from src.render import render_result_images

    if "cfg" not in _state:
        _state["cfg"] = load_config(os.path.join(PROJECT_ROOT, "configs", "config.yaml"))
    cfg = _state["cfg"]

    mask_local = os.path.join(tmp, "pred.nii.gz")
    _gcs_download(pred["mask_uri"], mask_local)
    mask = np.asanyarray(nib.load(mask_local).dataobj).astype(np.uint8)

    uncertainty = None
    if pred.get("uncertainty_uri"):
        unc_local = os.path.join(tmp, "unc.nii.gz")
        _gcs_download(pred["uncertainty_uri"], unc_local)
        uncertainty = np.asanyarray(nib.load(unc_local).dataobj).astype(np.float32)

    image = preprocess([tp1_path, tp2_path], cfg)
    return render_result_images(image[0].numpy(), mask, uncertainty)


def _delete_blobs(prefix):
    try:
        bucket = _state["gcs"].bucket(_state["bucket"])
        for blob in bucket.list_blobs(prefix=prefix):
            blob.delete()
    except Exception as e:  # never fail a prediction over cleanup
        print(f"[webapp] warning: could not delete {prefix}: {e}")


# ---------------------------------------------------------------------------

def _response(case_id, lesion_voxels, images, max_unc, unc_voxels, epoch, val_dice):
    # Every voxel is 1mm^3 - preprocess() resamples to 1mm isotropic before
    # inference regardless of the input scan's native spacing - so the count
    # converts straight to millilitres.
    #
    # Uncertainty is reported as PEAK plus a count of genuinely uncertain
    # voxels, never the volume mean: the mean is taken over a volume that is
    # >99.9% confident background, so it always rounds to 0.0000 and told the
    # reader nothing.
    return {
        "case_id": case_id,
        "lesion_voxel_count": lesion_voxels,
        "lesion_volume_ml": round(lesion_voxels / 1000.0, 3),
        "max_uncertainty": max_unc,
        "uncertain_voxels": unc_voxels,
        "images": images,
        "next_steps": NEXT_STEPS,
        "model_info": {"epoch": epoch, "validation_dice": val_dice},
    }
