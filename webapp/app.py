"""Local web tool: upload paired FLAIR timepoints (or pick a sample case),
get back a lesion segmentation mask + Grad-CAM++ / uncertainty maps rendered
for browser viewing, plus lesion volume stats and general workflow reference
notes.

Run:
    uvicorn webapp.app:app --reload --port 8000
Then open http://localhost:8000

This is a *local* companion to vertex/serve.py, not a replacement for it -
same core prediction logic (src.infer / src.interpret), but built for
interactive browser use (file upload, in-browser image display) rather than
the GCS-URI-based Vertex AI serving contract. Point ANALYZE_URL in the
frontend at a deployed Vertex endpoint later if you want this same UI to
call the live service instead of running inference locally.
"""
import os
import shutil
import tempfile

import numpy as np
import nibabel as nib
import torch
from fastapi import FastAPI, UploadFile, Form, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import load_config
from src.model import build_model
from src.infer import preprocess, predict_volume
from webapp.render import render_result_images, UNC_MIN_SHOW

APP_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.dirname(APP_DIR)

app = FastAPI(title="MS Lesion Analysis")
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


@app.on_event("startup")
def load_model():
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
    print(f"[webapp] model loaded (epoch {ckpt.get('epoch')}, "
          f"val dice {ckpt.get('best_dice'):.4f}) on {device}")


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(APP_DIR, "static", "index.html")) as f:
        return f.read()


@app.get("/api/health")
def health():
    return {"status": "ok" if "model" in _state else "loading",
            "model_epoch": _state.get("epoch"),
            "model_val_dice": _state.get("best_dice")}


@app.get("/api/cases")
def list_cases():
    img_dir = os.path.join(PROJECT_ROOT, "data", "images")
    ids = sorted({f.split("_tp1")[0] for f in os.listdir(img_dir) if "_tp1" in f})
    return {"cases": ids}


@app.post("/api/analyze")
async def analyze(case_id: str = Form(default=None),
                   tp1_file: UploadFile = File(default=None),
                   tp2_file: UploadFile = File(default=None),
                   mc_dropout: bool = Form(default=True)):
    cfg, device, model = _state["cfg"], _state["device"], _state["model"]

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
            image = preprocess([tp1_path, tp2_path], cfg)
        except Exception as e:
            return JSONResponse({"error": f"failed to load/preprocess input: {e}"}, status_code=400)

        x = image.unsqueeze(0).to(device).float()
        ref = nib.load(tp1_path)
        # NOT ref.header.get_zooms() - that's the *original* file's spacing.
        # The Spacingd transform in preprocess() always resamples to 1mm
        # isotropic before the mask is computed, so every voxel in `mask`
        # below is exactly 1mm^3 regardless of the input scan's native
        # resolution.
        voxel_vol_mm3 = 1.0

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
        flair_tp1 = image[0].numpy()  # channel 0 = timepoint 1, post-normalization
        images = render_result_images(flair_tp1, mask, uncertainty)

        lesion_voxels = int(mask.sum())
        # Report PEAK uncertainty and how many voxels are genuinely uncertain,
        # not the volume mean. The mean is taken over a volume that is
        # >99.9% confident background, so it always rounds to 0.0000 and told
        # the reader nothing (it displayed a flat "0" even on cases carrying
        # hundreds of high-uncertainty voxels). Peak + count is the actionable
        # form: "there are N voxels the model is unsure about".
        return {
            "case_id": case_id,
            "lesion_voxel_count": lesion_voxels,
            "lesion_volume_ml": round(lesion_voxels * voxel_vol_mm3 / 1000.0, 3),
            "max_uncertainty": (round(float(uncertainty.max()), 3)
                                 if uncertainty is not None else None),
            "uncertain_voxels": (int((uncertainty >= UNC_MIN_SHOW).sum())
                                  if uncertainty is not None else None),
            "images": images,
            "next_steps": NEXT_STEPS,
            "model_info": {"epoch": _state.get("epoch"),
                            "validation_dice": _state.get("best_dice")},
        }
