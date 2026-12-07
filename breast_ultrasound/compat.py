"""Compatibility shim that lets the AI package run on machines where the
SimpleITK DLL is blocked by Application Control.

Only the I/O layer is shimmed (NRRD reading). All pipeline math —
normalisation, sliding-window inference, postprocessing, crop geometry —
comes from the new package (breast_cancer_v2/pipeline.py) unchanged.
"""
import os
import sys
import types


def _app_base():
    """Project root in source runs; the _MEIPASS bundle root when frozen
    (PyInstaller onedir) so AI_ROOT resolves inside the distribution."""
    if getattr(sys, "frozen", False):
        return sys._MEIPASS
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


BASE_DIR = _app_base()
AI_ROOT = os.path.join(BASE_DIR, "Breast_Cancer_AI_Hybrid_Finetuned")

from breast_ultrasound.nrrd_reader import read_nrrd as _read_nrrd_raw


# ---------------------------------------------------------------- SimpleITK shim
class _SitkImage:
    def __init__(self, arr, header=None):
        self._arr = arr
        self._header = header or {}

    def GetDimension(self):
        return self._arr.ndim

    def GetNumberOfComponentsPerPixel(self):
        return 1

    def GetSize(self):
        # sitk order is (x, y, z)
        return tuple(int(v) for v in reversed(self._arr.shape))

    def GetSpacing(self):
        """Parse NRRD 'space directions' — per-axis magnitudes. Handles both
        plain lists ("0.5 0.5 0.5") and vector rows ("(a,b,c) (d,e,f) (g,h,i)")."""
        raw = self._header.get("space directions", "").strip()
        if not raw:
            return (1.0,) * self._arr.ndim
        spacing = []
        for part in raw.split()[:self._arr.ndim]:
            if part.startswith("("):
                inner = [float(v) for v in part.strip("()").split(",") if v]
                spacing.append(sum(v * v for v in inner) ** 0.5)
            else:
                spacing.append(float(part))
        while len(spacing) < self._arr.ndim:
            spacing.append(1.0)
        return tuple(spacing[:self._arr.ndim])

    def GetOrigin(self):
        """Parse NRRD 'space origin' — handles "(a,b,c)" and "a b c" formats."""
        raw = self._header.get("space origin", "").strip().strip("()")
        if not raw:
            return (0.0,) * self._arr.ndim
        origin = [float(v) for v in raw.replace(")(", ",").replace("(", ",").replace(")", ",").split(",") if v]
        while len(origin) < self._arr.ndim:
            origin.append(0.0)
        return tuple(origin[:self._arr.ndim])

    def GetDirection(self):
        n = self._arr.ndim
        return tuple(1.0 if i == j else 0.0 for i in range(n) for j in range(n))


def _sitk_read_image(path, imageIO=None):
    arr, header = _read_nrrd_raw(str(path))
    return _SitkImage(arr, header)


def _sitk_get_array_from_image(img):
    import numpy as np
    return np.asarray(img._arr)


def install_sitk_shim():
    if "SimpleITK" in sys.modules:
        return
    sitk = types.ModuleType("SimpleITK")
    sitk.ReadImage = _sitk_read_image
    sitk.GetArrayFromImage = _sitk_get_array_from_image
    sitk.Image = _SitkImage
    sys.modules["SimpleITK"] = sitk


def install_all():
    """Install shims and make the AI package importable. Call once, before any
    `from breast_cancer_v2 ...` import."""
    install_sitk_shim()
    if AI_ROOT not in sys.path:
        sys.path.insert(0, AI_ROOT)
