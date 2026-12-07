# Breast Cancer AI Hybrid Fine-Tuned

This standalone package takes a scalar 3D ultrasound NRRD and exports a tumour mask, a bounding box and class scores. It uses epoch 81 of Training 2 segmentation, Hybrid C clustering and detection, and the epoch 1 classifier selected by combined validation Macro F1. [Model details and recorded results](MODEL_INFO.md)

**Research and competition prototype.** Results require professional radiologist review. The models have no independent test set or clinical validation and should not be used to make diagnostic or treatment decisions. A no-detection result does not rule out disease.

## Install and run the demo

Extract the entire ZIP and open a terminal in the extracted folder. Use 64-bit Python 3.12. The PowerShell example uses the Windows Python launcher. If you installed Python without the launcher, use your Python 3.12 executable in its place.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# Choose one PyTorch wheel.
# CPU
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
# NVIDIA CUDA 12.8
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128

# After installing the chosen wheel
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The dependencies are PyTorch, MONAI, NumPy, SciPy, SimpleITK, Matplotlib and IPython Kernel. On macOS or Linux use your Python 3.12 executable, the compatible PyTorch wheel for your platform, and `.venv/bin/python`. The predictor uses CUDA automatically when available and otherwise uses CPU. Pass `device="cpu"` to force CPU or `device="cuda:0"` to select an NVIDIA GPU. CUDA uses mixed precision, and CPU uses float32 model inference.

Open `01_inference_demo.ipynb` in VS Code or Jupyter, select the environment you created as the kernel, and run the cells in order with the package as the working directory. The bundled `sample_data/ultrasound.nrrd` is a synthetic test volume. The demo writes to `outputs/case_001`.

## Integrate or upgrade from Training 2

1. Extract the new package to a separate directory. Keep `Breast_Cancer_AI_V2_100Epochs` for rollback.
2. Replace the old package root on your application's Python module search path with the new root. Keep `inference.py`, `breast_cancer_v2/` and `models/` together. Point any explicit `model_dir` at the new `models/` folder, or omit it to use the bundled weights.
3. Use the existing Python environment if it matches `requirements.txt`, or create the environment above. Restart the app or notebook kernel so it imports the package from the new path.
4. Keep the same predictor and export calls. Run the synthetic example below from the new root. In your app, provide your usual input and output paths and reuse the predictor across requests.
5. To roll back, restore the previous package path and restart the app or kernel.

```python
from inference import BreastCancerPredictor

predictor = BreastCancerPredictor()
result = predictor.predict("sample_data/ultrasound.nrrd")
print(result.metadata)
files = result.save("outputs/case_001")
```

`predict()` is synchronous. Use your existing worker mechanism for interactive software. Each export uses fixed filenames, so use a separate output folder for each case. `result.save(output_dir, visualisation=False)` writes just the JSON and mask. `result.evaluate(mask_path=..., label="Benign")` remains available for research scoring with an aligned reference mask or a known label.

## Inputs and outputs

- Provide a readable `.nrrd` containing one finite scalar 3D volume. The predictor preserves the original voxel grid without reorientation, resizing or spacing resampling.
- `result.mask` is a binary uint8 NumPy array indexed `[z, y, x]`. The exported NRRD preserves size, spacing, origin and direction according to SimpleITK.
- `bounding_box` uses inclusive, zero-based voxel bounds in `[x_min, x_max, y_min, y_max, z_min, z_max]` order. To index the array, slice as `mask[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]`. Use `result.reference_image.TransformIndexToPhysicalPoint((x, y, z))` for physical coordinates.
- `label_id` is 0 for Benign and 1 for Malignant. `probabilities` holds both softmax scores. `confidence` is the score of the selected class and should not be interpreted as diagnostic accuracy.
- `geometry` provides `shape_zyx`, `spacing_xyz`, `origin_xyz` and `direction_xyz_row_major`. `processing_seconds` measures image reading and inference, excluding model loading and export.
- The release adds `pipeline`, `status`, `tumour_voxel_count` and `postprocess.box_warnings`. The existing `detected` flag and component counts remain available. With no valid region, `status` is `no_detection`, the mask is empty, and box, label and probability fields are null.
- `save()` returns paths keyed by `mask`, `metadata` and, when requested, `visualisation`. The files are `segmentation_mask.nrrd`, `prediction.json` and `prediction.png`.

## Optional validation

If you have the 30 authorised validation images, reference masks, class labels and corrected bounding boxes, run `verify_validation.py` from the extracted root. It checks the packaged weight hashes, runs inference and prints aggregate metrics. It expects `DATA_###.nrrd`, `MASK_###.nrrd`, a label CSV with `case_id,label` and a corrected box CSV with `id,c_x,c_y,c_z,len_x,len_y,len_z`. The labels are `B` and `M`. Supply the corrected boxes used in the original evaluation.

```powershell
.\.venv\Scripts\python.exe verify_validation.py --images "path/to/Validation_Image" --masks "path/to/Validation_Masks" --labels "path/to/Validation_labels.csv" --boxes "path/to/validation_bbox_corrected.csv"
```

The command above evaluates all 30 cases. Add `--case 100 --case 102` for a subset or `--device cpu` to force CPU. Small differences across devices, driver versions and library versions are possible. The release checks used a representative subset. The full 30-case evaluation was not rerun.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Import fails or loads the old predictor | Select the environment where you installed the dependencies. Run from the extracted root and restart the process after changing its import path. |
| Missing or incompatible weights | Re-extract the ZIP and keep both files in `models/` beside `inference.py`. Check the SHA-256 values in MODEL_INFO.md. |
| CUDA unavailable or out of memory | Verify the NVIDIA driver and PyTorch CUDA wheel. Set `device="cpu"` if needed. |
| NRRD rejected | Check the file path, extension and contents. The input must be a readable scalar 3D volume with finite voxels. |
| No classified result | Check `status` and `detected`. An empty result has no class scores and requires the same professional review as a detected result. |
