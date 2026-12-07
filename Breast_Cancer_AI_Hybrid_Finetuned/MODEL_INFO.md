# Model information

## Selected checkpoints

| Stage | Selected source | Architecture |
| --- | --- | --- |
| Segmentation | `models_v2/segmentation_best.pth`, Training 2 epoch 81 of 100, selected by postprocessed validation Dice | MONAI 3D U-Net, 1 input channel, 2 output channels, widths 8/16/32, two stride-2 stages, 2 residual units and batch normalisation |
| Classification | `models_cls_finetune/classification_best.pth`, fine-tune epoch 1 of 11, selected by combined validation Macro F1 | MONAI 3D ResNet-18, 1 input channel, 2 classes, widths 16/32/64/128 and two basic blocks at each stage |

The source segmentation checkpoint recorded best epoch 81 and Dice 0.3827567603. The fine-tune checkpoint recorded best epoch 1, combined Macro F1 0.7846889952 and combined malignant recall 0.9411764706. The two bundled best-model state dictionaries differ from their respective final-epoch checkpoint weights. The archive contains inference weights only.

| Packaged file | SHA-256 |
| --- | --- |
| `models/segmentation_best.pth` | `1df82c87866fc0142a7a6dd9b33d2f767bb6d35ae2df8f96c7a021bdfb91fe26` |
| `models/classification_best.pth` | `272391761f91aa77b75a46f0f2272996618b5f55d1264f95f260eea5f0c7bb17` |

## Inference configuration

1. SimpleITK loads the NRRD as a float32 array in z, y, x order. Training 2 preprocessing clips the 1st and 99th percentiles and scales to [0, 1]. The evaluated Hybrid C loader repeats the same percentile scaling on the first pass output. Both passes are preserved. Contrast enhancement and despeckling are disabled.
2. Segmentation uses MONAI sliding-window inference with ROI (16, 256, 256), batch size 1, and high-end zero padding for dimensions smaller than the ROI. It removes that padding and uses the foreground softmax probability. An in-memory float16 round trip matches the evaluated cache precision before clustering. No cache is loaded or shipped.
3. Hybrid C thresholds the probability at ≥0.5. A 6-connected component must contain at least 30 voxels and span at least 3 z slices. Of the eight largest qualifying components, the one with maximum summed probability seeds the cluster. The algorithm keeps candidates from those eight within a Euclidean centroid distance of 60 voxels. Hole filling and morphology are disabled.
4. Detection creates the inclusive box around the retained mask, adds 8 voxels per side, clamps it to image bounds and reports a warning when a box extent exceeds 90% of the corresponding image dimension.
5. Classification centres a (16, 256, 256) z, y, x crop on that box, clips the crop start and pads the high end where needed. The successful fine-tuned evaluation uses this crop directly, with no additional margin, resampling, jitter or augmentation. Classification uses float32 softmax after the model forward. It skips inference when no box exists.

## Recorded validation results

| Metric | Previous T2 package | Hybrid C with fine-tuned classifier |
| --- | ---: | ---: |
| Segmentation Dice | 38.28% | 44.28% |
| Segmentation IoU | 26.31% | 32.92% |
| Mean bounding-box IoU | 8.38% | 28.83% |
| Detection recall at box IoU ≥0.1 | 20.00% | 73.33% |
| Combined accuracy | 63.33% | 80.00% |
| Combined Macro F1 | 63.29% | 78.47% |
| Combined malignant recall | 52.94% | 94.12% |
| Combined benign recall | 76.92% | 61.54% |
| Standalone classification accuracy | 80.00% | 73.33% |
| Combined false negatives | 8 | 1 |
| Combined false positives | 3 | 5 |

The saved Hybrid C segmentation and detection comparisons provide the segmentation IoU, Dice and box figures. The fine-tune combined CSV confirms the rounded Dice and box figures, and its per-case labels reproduce the recorded classification confusion matrix. The standalone CSV uses crops centred on the reference boxes. All 30 combined cases were classified in both saved evaluations.

Confusion matrices use actual classes as rows and predictions as columns, in `[Benign, Malignant]` order.

| Evaluation | Previous T2 package | Fine-tuned release |
| --- | --- | --- |
| Combined | `[[10, 3], [8, 9]]` | `[[8, 5], [1, 16]]` |
| Standalone | `[[11, 2], [4, 13]]` | `[[6, 7], [1, 16]]` |

The training notebook's comparison and selection sections used different model-selection criteria. This release explicitly selects epoch 1 as the provisional competition model because it had the highest combined Macro F1. Compared with the previous T2 package, combined accuracy and malignant recall rose, with two more false positives and lower benign recall. Standalone accuracy fell from 80.00% to 73.33%. These results describe the original 30 validation cases and were verified against saved evaluation outputs. This release did not rerun the full evaluation.

## Package verification

The package was tested after extraction on Windows with Python 3.12.10 and PyTorch 2.11.0. CPU inference and exports passed on the synthetic sample. On an NVIDIA RTX 5050 Laptop GPU, three authorised validation cases matched the evaluated pipeline's masks, boxes, crops, labels and saved malignant probabilities. The test used the original cache only to establish the reference outputs. The packaged predictor recomputed probabilities from the input images.

## Limitations

The project used 120 training cases and 30 validation cases. The same validation cases guided checkpoint selection and supplied the reported metrics. There is no independent test set. Softmax confidence is a model score and has no established clinical calibration. This is a research and competition prototype, with no evidence of clinical readiness. Its outputs require review by a professional radiologist.
