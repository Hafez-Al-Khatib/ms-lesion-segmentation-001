"""Vertex AI online-prediction server for MS lesion segmentation.

Wraps the trained Attention U-Net in a FastAPI app matching Vertex AI's
custom-container serving contract (health route + predict route, both
configurable via the AIP_HEALTH_ROUTE / AIP_PREDICT_ROUTE env vars Vertex
sets automatically when it starts the container).

Inputs (paired FLAIR timepoints) and outputs (segmentation mask + Grad-CAM++
/ attention / uncertainty maps) are large 3D volumes, so - unlike typical
JSON-array Vertex predictions - requests reference GCS URIs rather than
embedding data in the body: the server downloads inputs, runs inference +
explainability, uploads outputs, and returns the result URIs.

Request body:
    {"instances": [
        {"case_id": "013",
         "tp1_uri": "gs://bucket/.../tp1.nii.gz",
         "tp2_uri": "gs://bucket/.../tp2.nii.gz",
         "output_uri_prefix": "gs://bucket/predictions/013",
         "mc_dropout": true,
         "explain": true}
    ]}

Response body:
    {"predictions": [
        {"case_id": "013",
         "lesion_voxel_count": 8613,
         "mask_uri": "gs://.../013_pred.nii.gz",
         "uncertainty_uri": "gs://.../013_uncertainty.nii.gz",
         "gradcam_uri": "gs://.../013_gradcam.nii.gz",
         "attention_uris": ["gs://.../013_attention_L0.nii.gz", ...],
         "overlay_png_uri": "gs://.../013_overlay.png"}
    ]}

On a per-instance error, that instance's entry is {"case_id": ..., "error": ...}
rather than failing the whole request, so a bad case in a batch doesn't take
down the others.
"""
import os
import tempfile
import traceback

import numpy as np
import nibabel as nib
import torch
from fastapi import FastAPI, Request, Response
from google.cloud import storage

from src.config import load_config
from src.model import build_model
from src.infer import preprocess, predict_volume, resampled_affine
from src.interpret import run_explain

CONFIG_PATH = os.environ.get("MODEL_CONFIG", "configs/config.yaml")
# Either bake a checkpoint into the image at this path, or set
# MODEL_CHECKPOINT_GCS_URI to have it fetched at startup (decouples
# rebuilding the serving image from swapping in a newer trained checkpoint).
LOCAL_CHECKPOINT_PATH = os.environ.get("MODEL_CHECKPOINT", "runs/best.pt")
CHECKPOINT_GCS_URI = os.environ.get("MODEL_CHECKPOINT_GCS_URI")
OUTPUT_GCS_PREFIX = os.environ.get("OUTPUT_GCS_PREFIX")  # fallback default output location

app = FastAPI()
_state = {}


def _gcs_client():
    if "gcs" not in _state:
        _state["gcs"] = storage.Client()
    return _state["gcs"]


def _split_gcs_uri(gcs_uri):
    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"expected a gs:// URI, got: {gcs_uri}")
    bucket_name, blob_path = gcs_uri[5:].split("/", 1)
    return bucket_name, blob_path


def _download(gcs_uri, local_path):
    bucket_name, blob_path = _split_gcs_uri(gcs_uri)
    _gcs_client().bucket(bucket_name).blob(blob_path).download_to_filename(local_path)


def _upload(local_path, gcs_uri):
    bucket_name, blob_path = _split_gcs_uri(gcs_uri)
    _gcs_client().bucket(bucket_name).blob(blob_path).upload_from_filename(local_path)


@app.on_event("startup")
def load_model():
    checkpoint_path = LOCAL_CHECKPOINT_PATH
    if CHECKPOINT_GCS_URI:
        checkpoint_path = "/tmp/model_checkpoint.pt"
        print(f"[serve] downloading checkpoint from {CHECKPOINT_GCS_URI}")
        _download(CHECKPOINT_GCS_URI, checkpoint_path)

    cfg = load_config(CONFIG_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    _state["cfg"] = cfg
    _state["device"] = device
    _state["model"] = model
    print(f"[serve] model loaded from {checkpoint_path} "
          f"(epoch {ckpt.get('epoch')}, best_dice {ckpt.get('best_dice')}) on {device}")


@app.get(os.environ.get("AIP_HEALTH_ROUTE", "/health"))
def health(response: Response):
    ready = "model" in _state
    # Vertex AI's readiness check looks at the HTTP status, not the body -
    # a 200 here before the model has actually loaded would let it start
    # routing prediction traffic to a replica that isn't ready yet.
    response.status_code = 200 if ready else 503
    return {"status": "ok" if ready else "loading"}


@app.post(os.environ.get("AIP_PREDICT_ROUTE", "/predict"))
async def predict(request: Request):
    body = await request.json()
    predictions = [_run_one(inst) for inst in body["instances"]]
    return {"predictions": predictions}


def _run_one(inst):
    case_id = inst.get("case_id", "case")
    try:
        return _predict_case(inst)
    except Exception as e:
        return {"case_id": case_id, "error": str(e), "traceback": traceback.format_exc()}


def _predict_case(inst):
    cfg, device, model = _state["cfg"], _state["device"], _state["model"]
    case_id = inst["case_id"]
    mc_dropout = inst.get("mc_dropout", True)
    explain = inst.get("explain", True)
    out_prefix = inst.get("output_uri_prefix", OUTPUT_GCS_PREFIX)
    if not out_prefix:
        raise ValueError("no output_uri_prefix in the request and OUTPUT_GCS_PREFIX not set")
    out_prefix = out_prefix.rstrip("/")

    with tempfile.TemporaryDirectory() as tmp:
        tp1_path = os.path.join(tmp, "tp1.nii.gz")
        tp2_path = os.path.join(tmp, "tp2.nii.gz")
        _download(inst["tp1_uri"], tp1_path)
        _download(inst["tp2_uri"], tp2_path)

        image = preprocess([tp1_path, tp2_path], cfg)
        x = image.unsqueeze(0).to(device).float()
        # Geometry of the resampled array we actually predict on. Using the
        # input file's own affine here would tag 1mm output data with the
        # source scan's spacing, so a viewer would place the lesion at the
        # wrong anatomical location - see resampled_affine in src/infer.py.
        affine = resampled_affine(image)

        prob, unc = predict_volume(model, image, cfg, device, mc_dropout=mc_dropout)
        thr = cfg["inference"]["threshold"]
        mask = (prob > thr).numpy().astype(np.uint8)

        result = {"case_id": case_id, "lesion_voxel_count": int(mask.sum())}

        mask_local = os.path.join(tmp, f"{case_id}_pred.nii.gz")
        nib.save(nib.Nifti1Image(mask[0], affine), mask_local)
        result["mask_uri"] = f"{out_prefix}/{case_id}_pred.nii.gz"
        _upload(mask_local, result["mask_uri"])

        if unc is not None:
            unc_local = os.path.join(tmp, f"{case_id}_uncertainty.nii.gz")
            nib.save(nib.Nifti1Image(unc.numpy()[0].astype(np.float32), affine), unc_local)
            result["uncertainty_uri"] = f"{out_prefix}/{case_id}_uncertainty.nii.gz"
            _upload(unc_local, result["uncertainty_uri"])

        if explain:
            paths = run_explain(model, cfg, device, image, x, affine, tmp, case_id,
                                 mc_dropout=mc_dropout)
            if "gradcam" in paths:
                result["gradcam_uri"] = f"{out_prefix}/{case_id}_gradcam.nii.gz"
                _upload(paths["gradcam"], result["gradcam_uri"])
            if paths.get("attention"):
                result["attention_uris"] = []
                for i, local_path in enumerate(paths["attention"]):
                    uri = f"{out_prefix}/{case_id}_attention_L{i}.nii.gz"
                    _upload(local_path, uri)
                    result["attention_uris"].append(uri)
            if "overlay" in paths:
                result["overlay_png_uri"] = f"{out_prefix}/{case_id}_overlay.png"
                _upload(paths["overlay"], result["overlay_png_uri"])

        return result
