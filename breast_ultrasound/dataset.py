"""Load a case from the TDSC 'spaced' dataset: volume slice, ground-truth label,
and bounding-box focus region."""
import csv
import os

import numpy as np

from breast_ultrasound.nrrd_reader import read_nrrd

DATASET_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "spaced")
LABEL_MAP = {"M": "Malignant", "B": "Benign", "N": "Normal"}


def _load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


SPLIT_DIRS = {
    "test": {"images": "Test_Images", "masks": "Test_Masks"},
    "val": {"images": "Validation_Image", "masks": "Validation_Masks"},
    "train": {"images": "Train_images", "masks": "Train_Masks"},
}


def list_cases(split="test"):
    root = os.path.join(DATASET_ROOT, split)
    labels = {r["case_id"]: r for r in _load_csv(os.path.join(root, "labels.csv"))}
    bbx = {r["id"]: r for r in _load_csv(os.path.join(root, "bbx_labels.csv"))}
    img_dir = SPLIT_DIRS[split]["images"]
    mask_dir = SPLIT_DIRS[split]["masks"]
    cases = []
    for cid, row in labels.items():
        img_path = os.path.join(root, img_dir, os.path.basename(row["data_path"]))
        mask_path = os.path.join(root, mask_dir, os.path.basename(row["mask_path"]))
        cases.append({
            "case_id": cid,
            "label": row["label"],
            "label_name": LABEL_MAP.get(row["label"], row["label"]),
            "image_path": img_path,
            "mask_path": mask_path,
            "bbox": bbx.get(cid),
        })
    return cases


def load_case(case_id, split="test"):
    """Return dict with 2D uint8 slice centered on the lesion, plus metadata."""
    cases = {c["case_id"]: c for c in list_cases(split)}
    case = cases.get(str(case_id))
    if not case:
        raise KeyError(f"Case {case_id} not found in {split} split")

    img_file = case["image_path"]
    if not os.path.exists(img_file):
        raise FileNotFoundError(f"Image file not found for case {case_id}: {img_file}")
    vol, header = read_nrrd(img_file)  # (z, y, x)

    bbox = case["bbox"]
    slice_img = None
    focus = None

    # Prefer the mask: pick the slice with the most lesion pixels and derive
    # the focus rect from the mask footprint on that slice (most reliable).
    try:
        mask, _ = read_nrrd(case["mask_path"])
        occ = mask > 0
        counts = occ.sum(axis=(1, 2))
        zi = int(np.argmax(counts))
        if counts[zi] > 0:
            layer = occ[zi]
            ys, xs = np.where(layer)
            slice_img = vol[zi]
            focus = (int(xs.min()), int(ys.min()),
                     int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            slice_index = zi
    except Exception:
        pass

    if slice_img is None:
        # fallback: bbox from CSV (c_z clamped to volume depth)
        if bbox:
            cz = min(max(int(float(bbox["c_z"])), 0), vol.shape[0] - 1)
            cx = int(float(bbox["c_x"]))
            cy = int(float(bbox["c_y"]))
            slice_img = vol[cz]
            focus = (max(cx - int(float(bbox["len_x"])) // 2, 0),
                     max(cy - int(float(bbox["len_y"])) // 2, 0),
                     int(float(bbox["len_x"])), int(float(bbox["len_y"])))
            slice_index = cz
        else:
            slice_img = vol[vol.shape[0] // 2]
            slice_index = vol.shape[0] // 2

    # normalize to uint8 full range for display
    s = slice_img.astype(np.float32)
    lo, hi = float(s.min()), float(s.max())
    if hi > lo:
        s = (s - lo) / (hi - lo) * 255.0
    disp = s.astype(np.uint8)

    return {
        "case_id": case["case_id"],
        "ground_truth": case["label_name"],
        "slice": disp,
        "focus_rect": focus,
        "slice_index": slice_index,
        "volume_shape": vol.shape,
        "image_path": img_file,
    }


if __name__ == "__main__":
    for cid in ("130", "134"):
        info = load_case(cid)
        print(cid, info["ground_truth"], info["slice"].shape, "focus:", info["focus_rect"])
