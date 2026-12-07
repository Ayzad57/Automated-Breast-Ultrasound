# Changes from Training 2 integration

- Kept the epoch 81 Training 2 segmentation weights and the (16, 256, 256) inference window. Matched the percentile preprocessing and foreground probability precision used in the successful Hybrid C evaluation.
- Replaced the original connected-component filter and raw bounding box with Hybrid C candidate clustering and an 8-voxel, clamped box margin.
- Replaced the original classifier with the fine-tuned epoch 1 model selected by combined validation Macro F1. Classification uses the evaluated fixed crop from the Hybrid C prediction.
- Preserved the predictor constructor, `predict()`, `result.mask`, existing metadata fields, output filenames and optional evaluation and export methods. Added a pipeline name, detection status, tumour voxel count and box warnings.
- Added a synthetic demo and an optional validation runner. The ZIP includes no patient images, labels, caches or optimiser checkpoints.

The previous Training 2 package can still be used by restoring its path in your application and restarting the process.
