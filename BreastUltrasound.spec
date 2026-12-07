# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Automated Breast Ultrasound (ONEFILE).

Build from the project root:
    pyinstaller BreastUltrasound.spec --noconfirm

Produces a single dist/BreastUltrasound.exe containing the Python runtime,
all libraries and the AI model weights. First launch is slower (the bundle
unpacks to a temp folder); every launch needs a few GB of free temp space.
"""
import os

ROOT = os.path.abspath(SPECPATH)

datas = [
    # AI package: pipeline code, config and trained weights
    (os.path.join(ROOT, "Breast_Cancer_AI_Hybrid_Finetuned", "breast_cancer_v2"),
     "Breast_Cancer_AI_Hybrid_Finetuned/breast_cancer_v2"),
    (os.path.join(ROOT, "Breast_Cancer_AI_Hybrid_Finetuned", "models"),
     "Breast_Cancer_AI_Hybrid_Finetuned/models"),
]

hiddenimports = [
    "breast_ultrasound.main_qt",
    "breast_ultrasound.ai_pipeline",
    "breast_ultrasound.compat",
    "breast_ultrasound.dataset",
    "breast_ultrasound.nrrd_reader",
    "breast_ultrasound.report_pdf",
    "breast_cancer_v2.pipeline",
    "breast_cancer_v2.config",
    "breast_cancer_v2",
    "monai",
    "monai.inferers",
    "monai.networks",
    "monai.networks.nets",
    "monai.networks.layers",
    "torch",
    "scipy",
    "scipy.ndimage",
    "numpy",
]

a = Analysis(
    [os.path.join(ROOT, "breast_ultrasound", "main_qt.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "matplotlib", "tkinter", "IPython", "jupyter", "pytest",
        "PyQt5", "PyQt6", "tkinterdnd2",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="BreastUltrasound",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # windowed app; no console
    icon=None,
    exclude_binaries=False, # ONEFILE: embed everything in the exe
)
