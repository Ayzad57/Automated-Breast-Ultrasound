"""Settings from the evaluated T2 segmentation and Hybrid C pipeline."""

PIPELINE_NAME = "hybrid_c_finetuned"
CLASS_NAMES = ("Benign", "Malignant")
PATCH_SIZE = (16, 256, 256)
CROP_SIZE = (16, 256, 256)
PERCENTILES = (1.0, 99.0)
POSTPROCESS = {
    "threshold": 0.5,
    "min_volume": 30,
    "min_slices": 3,
    "candidate_mode": "cluster",
    "cluster_distance": 60,
    "top_k": 8,
    "margin": 8,
    "max_box_fraction": 0.9,
}
SEGMENTATION_SHA256 = "1df82c87866fc0142a7a6dd9b33d2f767bb6d35ae2df8f96c7a021bdfb91fe26"
CLASSIFICATION_SHA256 = "272391761f91aa77b75a46f0f2272996618b5f55d1264f95f260eea5f0c7bb17"
