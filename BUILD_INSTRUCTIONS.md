# Building the standalone Windows executable (single file)

This produces **one file**: `dist\BreastUltrasound.exe` — a self-contained
Windows application containing the Python runtime, every library (PyTorch,
MONAI, PySide6, NumPy, SciPy), and both trained model weights. Copy that one
file to any Windows 10/11 x64 PC and double-click it. No Python, no pip, no
CUDA required (CPU inference is automatic; GPU mixed precision is used when
CUDA is available).

## Prerequisites (build machine only)

1. Windows with Python 3.12 (64-bit) — the same environment used to develop the app.
2. The runtime AI stack installed: `torch`, `monai`, `numpy`, `scipy`, `PySide6`
   (see `Breast_Cancer_AI_Hybrid_Finetuned/requirements.txt`).
3. The project folder must contain:
   - `breast_ultrasound/` (the application)
   - `Breast_Cancer_AI_Hybrid_Finetuned/` (pipeline + `models/*.pth` weights)

## Build

Double-click **`build.bat`**, or from a terminal in the project root:

```
build.bat
```

What it does:

1. Checks PyInstaller is installed (`pip install -r requirements-build.txt` if not).
2. Runs `pyinstaller BreastUltrasound.spec --noconfirm` in **onefile** mode.

Output:

```
dist\BreastUltrasound.exe   <- the entire application in one file (~300 MB)
```

## Run

Copy `BreastUltrasound.exe` to any Windows 10/11 x64 machine and double-click it.

Notes:

- **First launch is slow (30-60 s or more).** A onefile exe unpacks its
  contents to a temp folder before the window appears — this is normal.
  Subsequent launches are faster while Windows caches the files.
- **Free temp space:** the unpacking needs a few GB in `%TEMP%`.
- The app finds the model weights inside its own bundle automatically
  (frozen path logic in `breast_ultrasound/compat.py` and `main_qt.py`) —
  no external model folder is needed.
- **Slow every launch on some machines:** if startup stays too slow for your
  lecturer, the alternative is onedir mode (a folder with an exe + `_internal`),
  which starts much faster. Switch by changing the spec's EXE section back to
  `exclude_binaries=True` + a `COLLECT` block (see git history or ask), then
  copy the whole folder instead of a single file.

## Troubleshooting

- **Antivirus / SmartScreen warning** — unsigned PyInstaller exes sometimes
  trigger a prompt; choose "More info → Run anyway".
- **App window takes a long time to appear** — wait for the one-time
  unpacking; do not click the exe repeatedly.
- **"Model weights were not found"** — should not happen (weights are inside
  the exe); if it does, rebuild with `build.bat`.
- **Rebuild after code changes** — run `build.bat` again (`--noconfirm`
  overwrites the previous exe).
