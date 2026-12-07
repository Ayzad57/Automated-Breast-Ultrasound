"""Run Hybrid C segmentation and fine-tuned classification on 3D NRRDs."""
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk
import torch

from breast_cancer_v2 import pipeline as v2
from breast_cancer_v2.config import PIPELINE_NAME

PACKAGE_DIR = Path(__file__).resolve().parent


class InferenceError(RuntimeError):
    """A model could not be loaded or a prediction stage failed."""


def load_volume(path):
    """Read a scalar 3D NRRD and return its spatial reference and float32 array."""
    path = Path(path)
    if path.suffix.lower() != ".nrrd":
        raise ValueError(f"Expected a .nrrd input file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"NRRD input was not found: {path}")
    try:
        image = sitk.ReadImage(str(path), imageIO="NrrdImageIO")
    except RuntimeError as exc:
        raise ValueError(f"Could not read NRRD file: {path}") from exc
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"Expected a scalar 3D volume: {path}")
    array = v2.to_array(image)
    if not array.size or not np.isfinite(array).all():
        raise ValueError(f"Input voxels must be nonempty and finite: {path}")
    return image, array


@dataclass
class Prediction:
    """An in-memory mask and JSON-compatible prediction metadata."""

    mask: np.ndarray
    metadata: dict
    reference_image: sitk.Image
    source_path: Path

    @classmethod
    def from_stages(cls, path, reference_image, mask, box, probabilities, postprocess,
                    device, processing_seconds):
        if probabilities is not None and not np.isfinite(probabilities).all():
            raise InferenceError("Classification returned nonfinite probabilities.")
        label_id = None if probabilities is None else int(probabilities.argmax())
        metadata = {
            "input_file": Path(path).name,
            "detected": box is not None,
            "bounding_box": None if box is None else list(box),
            "bounding_box_order": ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"],
            "label_id": label_id,
            "label": None if label_id is None else v2.CLASS_NAMES[label_id],
            "confidence": None if label_id is None else float(probabilities[label_id]),
            "probabilities": None if probabilities is None else dict(
                zip(v2.CLASS_NAMES, map(float, probabilities), strict=True)
            ),
            "message": "No lesion detected" if box is None else "",
            "postprocess": dict(zip(("components_kept", "components_removed"), postprocess)),
            "device": str(device),
            "processing_seconds": processing_seconds,
            "pipeline": PIPELINE_NAME,
            "status": "no_detection" if box is None else "detected",
            "tumour_voxel_count": int(np.count_nonzero(mask)),
            "geometry": {
                "shape_zyx": list(mask.shape),
                "spacing_xyz": list(reference_image.GetSpacing()),
                "origin_xyz": list(reference_image.GetOrigin()),
                "direction_xyz_row_major": list(reference_image.GetDirection()),
            },
        }
        return cls(mask, metadata, reference_image, Path(path).resolve())

    def save(self, output_dir, *, visualisation=True):
        """Write a spatially aligned NRRD mask, JSON metadata and optional PNG."""
        output_dir = Path(output_dir)
        paths = {
            "mask": output_dir / "segmentation_mask.nrrd",
            "metadata": output_dir / "prediction.json",
        }
        if visualisation:
            paths["visualisation"] = output_dir / "prediction.png"
        if paths["mask"].resolve() == self.source_path:
            raise ValueError("Choose a different output directory to protect the input image.")
        output_dir.mkdir(parents=True, exist_ok=True)
        mask_image = sitk.GetImageFromArray(self.mask)
        mask_image.CopyInformation(self.reference_image)
        sitk.WriteImage(mask_image, str(paths["mask"]), useCompression=True)
        if visualisation:
            from breast_cancer_v2.visualization import show_prediction

            show_prediction(v2.to_array(self.reference_image), self, save=paths["visualisation"])
        saved_metadata = {**self.metadata, "mask_file": paths["mask"].name}
        if visualisation:
            saved_metadata["visualisation_file"] = paths["visualisation"].name
        paths["metadata"].write_text(
            json.dumps(saved_metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        return paths

    def evaluate(self, *, mask_path=None, label=None):
        """Optionally score an existing prediction against a mask and/or label."""
        scores = {}
        if mask_path is not None:
            reference, truth = load_volume(mask_path)
            if not self.reference_image.IsSameImageGeometryAs(reference):
                raise ValueError("Ground-truth mask must have the input image's voxel grid and geometry.")
            scores["dice"], scores["iou"] = v2.dice_iou_np(self.mask, truth > 0)
        if label is not None:
            if label not in v2.CLASS_NAMES:
                raise ValueError("Ground-truth label must be 'Benign' or 'Malignant'.")
            scores["true_label"] = label
            predicted = self.metadata["label"]
            scores["classification_correct"] = None if predicted is None else predicted == label
        return scores


class BreastCancerPredictor:
    """Reusable image-only predictor. Device defaults to CUDA when available."""

    def __init__(self, device="auto", *, model_dir=None):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type not in {"cuda", "cpu"}:
            raise ValueError("Use 'auto', 'cpu', or a CUDA device such as 'cuda:0'.")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise InferenceError("CUDA was requested but is unavailable. Use device='cpu' or 'auto'.")
        self.amp = self.device.type == "cuda"
        model_dir = PACKAGE_DIR / "models" if model_dir is None else Path(model_dir)
        self.seg_model = self._load_model(v2.build_seg_unet, model_dir / "segmentation_best.pth")
        self.cls_model = self._load_model(v2.build_cls_resnet, model_dir / "classification_best.pth")

    def _load_model(self, builder, path):
        if not path.is_file():
            raise FileNotFoundError(f"Model weights were not found: {path}")
        try:
            weights = torch.load(path, map_location="cpu", weights_only=True)
            model = builder()
            model.load_state_dict(weights, strict=True)
            return model.to(self.device).eval()
        except Exception as exc:
            raise InferenceError(f"Could not load {path.name} on {self.device}: {exc}") from exc

    def predict(self, nrrd_path):
        """Run the Hybrid C pipeline using the ultrasound image alone."""
        started = perf_counter()
        reference, raw = load_volume(nrrd_path)
        stage = "preprocessing"
        try:
            image = v2.preprocess(raw)
            stage = "segmentation"
            probability_map = v2.segment_probability(self.seg_model, image, self.device, self.amp)
            stage = "postprocessing and bounding box generation"
            mask, info = v2.clean_predictions(probability_map)
            box, warnings = v2.mask_to_box(mask)
            kept = info["kept"]
            removed = info["n_raw_components"] - kept
            del probability_map
            stage = "classification"
            probabilities = None
            if box is not None:
                probabilities = v2.classify(self.cls_model, image, box, self.device, self.amp)
        except (RuntimeError, ValueError, MemoryError) as exc:
            raise InferenceError(f"{stage.capitalize()} failed on {self.device}: {exc}") from exc
        result = Prediction.from_stages(
            nrrd_path, reference, mask, box, probabilities, (kept, removed), self.device,
            processing_seconds=perf_counter() - started,
        )
        result.metadata["postprocess"]["box_warnings"] = warnings
        return result
