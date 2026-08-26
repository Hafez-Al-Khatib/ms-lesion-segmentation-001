"""Clean slice-image rendering of a prediction.

Shared by the local review tool (webapp/app.py) and the Vertex AI endpoint
(vertex/serve.py, when a request asks for rendered previews), so a mask looks
the same wherever it is displayed. Lives in src/ rather than webapp/ for that
reason: vertex/ must not have to import the local web tool to draw a slice.

Deliberately does not use matplotlib figures (no axes, borders, titles baked
into the image) - just composes FLAIR + overlay slices via PIL/numpy, so the
frontend controls all text/labeling/layout in crisp HTML instead of
rasterized plot text.
"""
import base64
import io

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
import matplotlib

from .infer import UNC_MIN_SHOW  # noqa: F401  (re-exported for callers)

# Uncertainty is the voxel-wise std of the lesion probability across MC-dropout
# passes, so it lives on an absolute [0, 0.5] scale (0.5 being the max possible
# std of a value in [0,1]). It must NOT be percentile-normalized like an
# ordinary image: measured distribution on a real case is ~1e-6 for 99.9% of
# voxels with a handful of genuine values up to ~0.43, so percentile(1,99)
# stretching maps the *numerical noise floor* to full colour saturation and
# renders pure speckle that looks like meaningful signal. Absolute bounds keep
# the display honest: nothing below UNC_MIN_SHOW is drawn at all.
UNC_VMAX = 0.35


def _normalize(sl: np.ndarray, pct=(1, 99)) -> np.ndarray:
    """Percentile contrast stretch - correct for anatomical greyscale, which
    has genuinely wide dynamic range. Not for near-constant maps (see above)."""
    lo, hi = np.percentile(sl, pct)
    if hi - lo < 1e-6:
        return np.zeros_like(sl, dtype=np.float32)
    return np.clip((sl - lo) / (hi - lo), 0, 1).astype(np.float32)


def _gray_rgb(sl: np.ndarray) -> np.ndarray:
    g = (_normalize(sl) * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def _overlay_mask(rgb: np.ndarray, mask_sl: np.ndarray, color=(230, 66, 52), alpha=0.65):
    """Paint the predicted mask at its TRUE extent - never dilated, so the
    displayed lesion size is the real one. Findability for small lesions is
    handled separately by _draw_locators, which marks position without
    misrepresenting size."""
    out = rgb.copy()
    m = mask_sl > 0
    if m.any():
        out[m] = (out[m] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
    return out


def _overlay_heat_absolute(rgb: np.ndarray, heat_sl: np.ndarray,
                            vmax: float, vmin_show: float,
                            cmap_name="magma", alpha=0.75):
    """Colour-map on a fixed absolute scale, showing only voxels at or above
    vmin_show. No percentile stretching - see the module note on why."""
    out = rgb.copy()
    m = heat_sl >= vmin_show
    if m.any():
        norm = np.clip(heat_sl / max(vmax, 1e-8), 0, 1)
        colored = (matplotlib.colormaps[cmap_name](norm)[..., :3] * 255).astype(np.uint8)
        out[m] = (out[m] * (1 - alpha) + colored[m] * alpha).astype(np.uint8)
    return out


def pick_slices(mask: np.ndarray, n=5):
    """Prefer slices with the most predicted lesion voxels (what a clinician
    actually wants to see); fall back to evenly-spaced slices through the
    brain when nothing is detected."""
    d = mask.shape[-1]
    counts = mask.reshape(-1, d).sum(axis=0)
    # Only slices that actually contain a prediction. Taking argsort's top-n
    # unconditionally padded the row with zero-count slices whose order was
    # an arbitrary tie-break, which surfaced empty slices from the very edge
    # of the volume (rendered as solid black panels) whenever a case had
    # fewer than n lesion-bearing slices.
    hit = np.where(counts > 0)[0]
    picked = sorted(hit[np.argsort(counts[hit])[::-1][:n]].tolist())

    if len(picked) < n:
        # Top up with evenly spaced slices through the middle of the volume,
        # skipping ones already chosen, so the row still gives anatomical
        # context instead of black padding.
        lo, hi = int(d * 0.25), int(d * 0.75)
        for c in np.linspace(lo, hi, n).astype(int).tolist():
            if len(picked) >= n:
                break
            if c not in picked:
                picked.append(c)
        picked = sorted(picked)
    # plain Python ints (.tolist(), not list()): numpy.int64 is not
    # JSON-encodable by FastAPI and previously made the endpoint return
    # HTTP 500 for any scan where the model predicted no lesions at all.
    return [int(i) for i in picked]


def _draw_locators(pil: Image.Image, mask_sl: np.ndarray, scale: int,
                    color=(255, 214, 64), min_radius=9):
    """Ring each predicted lesion component so small findings are findable.

    A 38-voxel lesion is a couple of pixels on screen and is effectively
    invisible; the alternative (dilating the mask) would misstate lesion
    extent, which is unacceptable for a clinical read. A ring drawn *around*
    the finding leaves the mask itself at true size.
    """
    if not mask_sl.any():
        return pil
    rot = np.rot90(mask_sl)  # match the orientation used for display
    lab, n = ndimage.label(rot > 0)
    if n == 0:
        return pil
    draw = ImageDraw.Draw(pil)
    objs = ndimage.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        ys, xs = sl
        cy = (ys.start + ys.stop - 1) / 2.0 * scale
        cx = (xs.start + xs.stop - 1) / 2.0 * scale
        extent = max(ys.stop - ys.start, xs.stop - xs.start) * scale
        r = max(min_radius, extent * 0.5 + 6)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=2)
    return pil


def _to_png_b64(img: np.ndarray, scale=2, locator_mask=None) -> str:
    pil = Image.fromarray(np.rot90(img))
    if scale != 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.LANCZOS)
    if locator_mask is not None:
        pil = _draw_locators(pil, locator_mask, scale)
    return base64.b64encode(_png_bytes(pil)).decode("ascii")


def _png_bytes(pil: Image.Image) -> bytes:
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()


def render_row(flair, overlay_fn, slice_idxs, locator=None) -> list[str]:
    out = []
    for i in slice_idxs:
        rgb = _gray_rgb(flair[:, :, i])
        rgb = overlay_fn(rgb, i)
        lm = locator[:, :, i] if locator is not None else None
        out.append(_to_png_b64(rgb, locator_mask=lm))
    return out


def render_result_images(flair: np.ndarray, mask: np.ndarray,
                          uncertainty: np.ndarray | None, n_slices=5) -> dict:
    """All arrays are (H,W,D) numpy on the same grid. Returns lists of base64
    PNGs for a common set of slice indices.

    No Grad-CAM here deliberately - see the note in webapp/app.py analyze()."""
    idxs = pick_slices(mask, n=n_slices)
    result = {
        "slice_indices": idxs,
        "plain": render_row(flair, lambda rgb, i: rgb, idxs),
        "mask": render_row(flair, lambda rgb, i: _overlay_mask(rgb, mask[:, :, i]), idxs,
                            locator=mask),
    }
    if uncertainty is not None:
        result["uncertainty"] = render_row(
            flair,
            lambda rgb, i: _overlay_heat_absolute(
                rgb, uncertainty[:, :, i], UNC_VMAX, UNC_MIN_SHOW),
            idxs)
    return result
