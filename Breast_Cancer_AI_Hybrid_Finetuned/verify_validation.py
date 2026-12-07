"""Optional evaluation on the original validation inputs supplied by the user."""

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path
from statistics import mean

from breast_cancer_v2 import config, pipeline
from inference import PACKAGE_DIR, BreastCancerPredictor, load_volume


def read_rows(path, id_column):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            case_id = int(row[id_column])
            if case_id in rows:
                raise ValueError(f"Duplicate case ID {case_id} in {path.name}")
            rows[case_id] = row
    return rows


def corrected_box(row):
    bounds = []
    for axis in "xyz":
        center = float(row[f"c_{axis}"])
        half = float(row[f"len_{axis}"]) / 2
        bounds.extend((center - half, center + half))
    return tuple(bounds)


def box_iou(predicted, truth):
    if predicted is None:
        return 0.0
    intersection = predicted_volume = true_volume = 1.0
    for i in (0, 2, 4):
        a0, a1 = predicted[i:i + 2]
        b0, b1 = truth[i:i + 2]
        intersection *= max(0, min(a1, b1) - max(a0, b0))
        predicted_volume *= a1 - a0
        true_volume *= b1 - b0
    # Use the original project's box IoU convention for scoring.
    return intersection / (predicted_volume + true_volume - intersection) if intersection else 0.0


def verify_weights():
    expected = {
        "segmentation_best.pth": config.SEGMENTATION_SHA256,
        "classification_best.pth": config.CLASSIFICATION_SHA256,
    }
    for filename, digest in expected.items():
        with (PACKAGE_DIR / "models" / filename).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {filename}")


def score_cases(predictor, args, labels, boxes, case_ids):
    rows = []
    for case_id in case_ids:
        image_path = args.images / f"DATA_{case_id:03d}.nrrd"
        result = predictor.predict(image_path)
        _, truth = load_volume(args.masks / f"MASK_{case_id:03d}.nrrd")
        if truth.shape != result.mask.shape:
            raise ValueError(f"Image and reference mask shapes differ for case {case_id}")
        label = {"B": 0, "M": 1}[labels[case_id]["label"]]
        reference_box = corrected_box(boxes[case_id])
        dice, iou = pipeline.dice_iou_np(result.mask, truth > 0)
        # Standalone validation uses the true box. Symmetric 16-voxel widening
        # preserves its centre, and the crop uses the evaluated fixed shape.
        _, raw = load_volume(image_path)
        standalone = pipeline.classify(
            predictor.cls_model, pipeline.preprocess(raw), reference_box,
            predictor.device, predictor.amp,
        )
        probability = result.metadata["probabilities"]
        rows.append({
            "case_id": case_id,
            "dice": round(dice, 4),
            "seg_iou": round(iou, 4),
            "box_iou": round(box_iou(result.metadata["bounding_box"], reference_box), 4),
            "pred_voxels": result.metadata["tumour_voxel_count"],
            "y_true": label,
            "y_pred": result.metadata["label_id"],
            "prob_malignant": None if probability is None else probability["Malignant"],
            "standalone_match": int(standalone[1] >= 0.5) == label,
        })
    return rows


def summarize(rows):
    confusion = [[0, 0], [0, 0]]
    unclassified = [0, 0]
    for row in rows:
        actual, predicted = row["y_true"], row["y_pred"]
        if predicted is None:
            unclassified[actual] += 1
        else:
            confusion[actual][predicted] += 1
    tn, fp = confusion[0]
    fn, tp = confusion[1]
    def ratio(num, den):
        return num / den if den else 0.0

    return {
        "n_cases": len(rows),
        "dice": mean(row["dice"] for row in rows),
        "seg_iou": mean(row["seg_iou"] for row in rows),
        "box_iou": mean(row["box_iou"] for row in rows),
        "detection_recall_at_0_1": mean(row["box_iou"] >= 0.1 for row in rows),
        "combined_accuracy_all_cases": (tn + tp) / len(rows),
        "combined_macro_f1_classified": mean((ratio(2 * tn, 2 * tn + fn + fp),
                                               ratio(2 * tp, 2 * tp + fn + fp))),
        "benign_recall_classified": ratio(tn, tn + fp),
        "malignant_recall_classified": ratio(tp, tp + fn),
        "false_negatives_classified": fn,
        "false_positives_classified": fp,
        "standalone_accuracy": mean(row["standalone_match"] for row in rows),
        "confusion_benign_malignant": confusion,
        "unclassified_by_true_class": unclassified,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("images", "masks", "labels", "boxes"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--case", dest="cases", action="append", type=int,
                        help="Evaluate only this case ID. Repeat for additional cases.")
    args = parser.parse_args()
    labels = read_rows(args.labels, "case_id")
    boxes = read_rows(args.boxes, "id")
    case_ids = sorted(set(args.cases) if args.cases else labels)
    if args.cases is None and len(case_ids) != 30:
        parser.error("Expected 30 validation labels for full verification. Use --case for a subset.")
    if any(case_id not in labels or case_id not in boxes for case_id in case_ids):
        parser.error("Missing labels or corrected boxes for the requested cases.")
    verify_weights()
    predictor = BreastCancerPredictor(args.device)
    rows = score_cases(predictor, args, labels, boxes, case_ids)
    print(json.dumps({"device": str(predictor.device), **summarize(rows)}, indent=2))


if __name__ == "__main__":
    main()
