"""Model builders, preprocessing and Hybrid C inference, with no dataset dependency."""
import numpy as np
import SimpleITK as sitk
import torch
from monai.inferers import sliding_window_inference
from monai.networks.layers import Norm
from monai.networks.nets import ResNet, UNet
from scipy import ndimage

from .config import CLASS_NAMES, CROP_SIZE, PATCH_SIZE, PERCENTILES, POSTPROCESS


# Model builders from src/models.py.
def build_seg_unet(in_channels=1, out_channels=2, channels=(8, 16, 32)):
    return UNet(
        spatial_dims=3, in_channels=in_channels, out_channels=out_channels,
        channels=channels, strides=(2,) * (len(channels) - 1), num_res_units=2, norm=Norm.BATCH,
    )


def build_cls_resnet(in_channels=1, n_classes=2, channels=(16, 32, 64, 128)):
    return ResNet(
        block="basic", layers=[2, 2, 2, 2], block_inplanes=list(channels),
        spatial_dims=3, n_input_channels=in_channels, num_classes=n_classes,
        conv1_t_size=5, conv1_t_stride=(2, 2, 2),
    )


# Image conversion, scaling and padding from src/dataset.py.
def to_array(img):
    return sitk.GetArrayFromImage(img).astype(np.float32)


def normalise(arr):
    p1, p99 = np.percentile(arr, PERCENTILES)
    if p99 <= p1:
        return np.zeros_like(arr)
    return np.clip((arr - p1) / (p99 - p1), 0, 1).astype(np.float32)


def preprocess(arr):
    # The evaluated loader applies T2 normalisation, then the same percentile
    # pass again via src_v3.dataset.load_case_v3. Keep both passes for parity.
    return normalise(normalise(arr))


def pad_to_shape(arr, target_dhw):
    tz, ty, tx = target_dhw
    az, ay, ax = arr.shape
    pad = [(0, max(0, tz - az)), (0, max(0, ty - ay)), (0, max(0, tx - ax))]
    return np.pad(arr, pad)

def components(mask_bool, min_size=1, min_slices=1):
    """Label once and compute metadata within each qualifying component's bounds."""
    lab, n = ndimage.label(mask_bool)
    comps = []
    for label, bounds in enumerate(ndimage.find_objects(lab), 1):
        z, y, x = bounds
        depth = z.stop - z.start
        if depth < min_slices or depth * (y.stop - y.start) * (x.stop - x.start) < min_size:
            continue
        coords = np.argwhere(lab[bounds] == label)
        if len(coords) < min_size:
            continue
        coords += (z.start, y.start, x.start)
        # With 6-connected labels, every slice between the z bounds is occupied.
        comps.append(dict(
            label=label, size=len(coords),
            centroid=tuple(coords.mean(0)),
            box=(x.start, x.stop - 1, y.start, y.stop - 1, z.start, z.stop - 1),
            n_slices=depth,
        ))
    return sorted(comps, key=lambda c: -c["size"]), lab, n

def clean_predictions(prob, cfg=POSTPROCESS):
    """Apply the evaluated Hybrid C probability threshold and clustering."""
    raw = prob >= cfg["threshold"]
    info = dict(threshold=cfg["threshold"], n_raw_components=0, kept=0,
                mode=cfg["candidate_mode"], n_valid_components=0)
    if not raw.any():
        return raw.astype(np.uint8), info
    comps, lab, n = components(raw, cfg["min_volume"], cfg["min_slices"])
    info["n_raw_components"] = n
    info["n_valid_components"] = len(comps)

    # cluster mode: seed = best size x probability-mass trade-off
    top = comps[:cfg.get("top_k", 8)]
    if not top:
        return np.zeros_like(raw, dtype=np.uint8), info
    scores = []
    for c in top:
        x0, x1, y0, y1, z0, z1 = c["box"]
        bounds = np.s_[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1]
        p_in = prob[bounds][lab[bounds] == c["label"]]
        scores.append(c["size"] * float(p_in.mean()))
    seed = top[int(np.argmax(scores))]
    centroids = np.array([c["centroid"] for c in top])
    dist = np.linalg.norm(centroids - np.array(seed["centroid"]), axis=1)
    keep = [top[i]["label"] for i in range(len(top)) if dist[i] <= cfg["cluster_distance"]]
    info.update(seed_size=seed["size"], kept=len(keep))
    keep_labels = np.zeros(n + 1, dtype=bool)
    keep_labels[keep] = True
    return keep_labels[lab].astype(np.uint8), info

def mask_to_box(mask, cfg=POSTPROCESS):
    """Box from a binary mask with margin, clamped to image bounds, with
    plausibility checks. Returns (box, warnings) — box or None + reasons."""
    m = mask > 0.5
    warnings = []
    if m.sum() == 0:
        return None, ["empty mask"]
    zs, ys, xs = np.where(m)
    margin = cfg.get("margin", 8)
    az, ay, ax = m.shape
    x0 = max(0, int(xs.min()) - margin); x1 = min(ax - 1, int(xs.max()) + margin)
    y0 = max(0, int(ys.min()) - margin); y1 = min(ay - 1, int(ys.max()) + margin)
    z0 = max(0, int(zs.min()) - margin); z1 = min(az - 1, int(zs.max()) + margin)
    if x0 > x1 or y0 > y1 or z0 > z1:
        return None, ["invalid coordinate order after clamping"]
    # reject implausibly huge boxes (leftover scattered FPs)
    maxf = cfg.get("max_box_fraction", 0.9)
    if (x1 - x0) > maxf * ax or (y1 - y0) > maxf * ay or (z1 - z0) > maxf * az:
        warnings.append("box exceeds max fraction of volume")
    box = (x0, x1, y0, y1, z0, z1)
    return box, warnings


def crop_from_box(img_arr, box, crop_size=CROP_SIZE):
    """Centre the crop on the box centre; clamp so the crop stays in-bounds;
    zero-pad if the volume is smaller than the crop."""
    x0, x1, y0, y1, z0, z1 = box
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    cd, ch, cw = crop_size
    az, ay, ax = img_arr.shape
    zs = int(np.clip(cz - cd / 2, 0, max(0, az - cd)))
    ys = int(np.clip(cy - ch / 2, 0, max(0, ay - ch)))
    xs = int(np.clip(cx - cw / 2, 0, max(0, ax - cw)))
    crop = img_arr[zs:zs+cd, ys:ys+ch, xs:xs+cw]
    pad = [(0, max(0, cd - crop.shape[0])), (0, max(0, ch - crop.shape[1])),
           (0, max(0, cw - crop.shape[2]))]
    if any(p[1] for p in pad):
        crop = np.pad(crop, pad)
    return np.ascontiguousarray(crop)

def segment_probability(model, img_arr, device, amp):
    """Produce probabilities with the same precision as the evaluated cache."""
    depth, height, width = img_arr.shape
    img = pad_to_shape(img_arr, PATCH_SIZE)
    tensor = torch.from_numpy(np.ascontiguousarray(img)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad(), torch.autocast("cuda", enabled=amp):
        output = sliding_window_inference(tensor, PATCH_SIZE, 1, model)
    prob = torch.softmax(output.float(), 1)[0, 1].cpu().numpy()[:depth, :height, :width]
    if not np.isfinite(prob).all():
        raise ValueError("Segmentation returned nonfinite probabilities.")
    return prob.astype(np.float16).astype(np.float32)


def classify(model, img_arr, box, device, amp):
    if box is None:
        return None
    crop = crop_from_box(img_arr, box)
    tensor = torch.from_numpy(crop).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad(), torch.autocast("cuda", enabled=amp):
        logits = model(tensor)
    return torch.softmax(logits.float(), 1)[0].cpu().numpy()

def dice_iou_np(pred, gt):
    p, t = pred > 0.5, gt > 0.5
    inter = (p & t).sum()
    union = (p | t).sum()
    dice = 2 * inter / (p.sum() + t.sum()) if (p.sum() + t.sum()) else 1.0
    iou = inter / union if union else 1.0
    return float(dice), float(iou)
