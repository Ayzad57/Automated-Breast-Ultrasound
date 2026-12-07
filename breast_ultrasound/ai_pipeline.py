"""Thin adapter exposing the Hybrid C pipeline (Breast_Cancer_AI_Hybrid_Finetuned)
to the desktop app.

Every pipeline function — double percentile normalisation, sliding-window 3D
U-Net segmentation with softmax probabilities, probability-threshold +
top-8/centroid-clustering postprocessing, margin box generation, fine-tuned
ResNet classification — is imported from breast_cancer_v2.pipeline unchanged.
This module only adapts inputs/outputs to the desktop app and manages model
loading / device selection, mirroring the package's BreastCancerPredictor.
"""
import os
import sys

import numpy as np
import torch

from breast_ultrasound.compat import install_all, BASE_DIR

install_all()

from breast_cancer_v2 import pipeline  # noqa: E402  (Hybrid Finetuned package)
from breast_cancer_v2.config import PIPELINE_NAME, POSTPROCESS  # noqa: E402

MODELS_DIR = os.path.join(BASE_DIR, "Breast_Cancer_AI_Hybrid_Finetuned", "models")

CLASS_NAMES = {0: "Benign", 1: "Malignant"}

_state = {"seg": None, "cls": None, "device": None, "amp": False, "error": None}


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_models():
    """Load both .pth weights onto the best available device (strict state-dict
    loading; CUDA -> amp on, CPU -> float32). Safe to call twice."""
    if _state["seg"] is not None:
        return _state
    device = _device()
    use_amp = device.type == "cuda"

    def load(builder, weights):
        model = builder()
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        return model.to(device).eval()

    seg_path = os.path.join(MODELS_DIR, "segmentation_best.pth")
    cls_path = os.path.join(MODELS_DIR, "classification_best.pth")
    _state.update(seg=load(pipeline.build_seg_unet, seg_path),
                  cls=load(pipeline.build_cls_resnet, cls_path),
                  device=device, amp=use_amp, error=None)
    return _state


def is_ready():
    return _state["seg"] is not None


def get_error():
    return _state["error"]


def load_scan(path):
    """3D ultrasound NRRD -> normalised (z,y,x) float32 array.

    Same checks as the package's load_volume (scalar 3D, nonempty, finite),
    then the Hybrid C preprocess(): double percentile (1st/99th) normalisation.
    """
    image_nrrd = __import__("SimpleITK").ReadImage(str(path))
    if image_nrrd.GetDimension() != 3 or image_nrrd.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Select a scalar 3D ultrasound NRRD.")
    raw = pipeline.to_array(image_nrrd)
    if not raw.size or not np.isfinite(raw).all():
        raise ValueError("Input voxels must be nonempty and finite.")
    return pipeline.preprocess(raw)


def predict(image):
    """Full Hybrid C pipeline on a preprocessed (z,y,x) array, in the same
    order as BreastCancerPredictor.predict: preprocess -> segment_probability ->
    clean_predictions -> mask_to_box -> classify (skipped when box is None).

    Returns dict(mask, box, label, prob, probs, postproc, message).
    """
    st = load_models()
    try:
        probability_map = pipeline.segment_probability(st["seg"], image, st["device"], st["amp"])
        mask, info = pipeline.clean_predictions(probability_map)
        box, warnings = pipeline.mask_to_box(mask)
        kept = info["kept"]
        removed = info["n_raw_components"] - kept
        del probability_map
        probs = None
        if box is not None:
            probs = pipeline.classify(st["cls"], image, box, st["device"], st["amp"])
            if probs is not None and not np.isfinite(probs).all():
                raise ValueError("Classification returned nonfinite probabilities.")
        postproc = dict(n_kept=kept, n_removed=removed, box_warnings=warnings,
                        pipeline=PIPELINE_NAME, threshold=info.get("threshold"),
                        mode=info.get("mode"))
        if box is None:
            return dict(mask=mask, box=None, label=None, prob=None, probs=None,
                        postproc=postproc, message="No lesion detected")
        label = int(probs.argmax())
        return dict(mask=mask, box=box, label=label, prob=float(probs[label]),
                    probs=probs, postproc=postproc, message="")
    except Exception as e:
        _state["error"] = str(e)
        raise


def display_slice(image, mask, box):
    """Axial slice with the most predicted tumour voxels (centre slice if
    empty) — same selection rule as the package's inference notebook."""
    if mask is not None and box is not None:
        return int(np.count_nonzero(mask, axis=(1, 2)).argmax())
    return image.shape[0] // 2
