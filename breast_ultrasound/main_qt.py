"""
MammoScan AI - 3D breast ultrasound tumour detection desktop app.

Built with PySide6 (Qt 6). AI: Hybrid C pipeline (Breast_Cancer_AI_Hybrid_Finetuned)
- double percentile normalisation, sliding-window 3D U-Net with softmax
probabilities, probability-threshold + clustering postprocessing, margin box,
fine-tuned 3D ResNet classification.
"""
import os
import sys
from datetime import datetime

import numpy as np

# Allow running as a module, directly (python breast_ultrasound\main_qt.py),
# or frozen (PyInstaller onedir): make the bundle root importable.
if getattr(sys, "frozen", False):
    _PROJECT_ROOT = sys._MEIPASS
else:
    _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from PySide6.QtCore import Qt, QTimer, QRectF, QPointF, Signal, QObject, QSize
from PySide6.QtGui import (QColor, QFont, QPainter, QPen, QBrush, QPalette, QImage, QPixmap,
                           QLinearGradient, QPainterPath, QKeySequence, QShortcut)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QVBoxLayout,
    QHBoxLayout, QGridLayout, QFrame, QFileDialog, QMessageBox, QSizePolicy,
    QGraphicsDropShadowEffect, QSlider, QStackedWidget,
)

APP_TITLE = "Automated Breast Ultrasound - tumour detection"

# ------------------------------------------------------------- light theme
BG = "#f6f3f8"
BG_TOP = "#fbfafc"
CARD = "#ffffff"
CARD_2 = "#f4f0f7"
BORDER = "#e9e3f0"
TEXT = "#2b2436"
MUTED = "#8b8499"
ROSE = "#e0246f"
ROSE_2 = "#d6337f"
ROSE_SOFT = "#14e0246f"   # Qt QSS is #AARRGGBB
ROSE_LIGHT = "#fbe7ef"
GREEN = "#12a97a"
GREEN_SOFT = "#1a12a97a"
AMBER = "#e8a20c"
PURPLE = "#7a5cd6"
PURPLE_SOFT = "#1a7a5cd6"
PURPLE_LIGHT = "#efeafc"
RED = "#ff2d55"
DARK = "#ece6f2"
VIEWER_BG = "#15121d"
PANEL_BG = "#12101a"

STATUS_STYLE = {
    "Needs review": ("#fbe0eb", "#b03a62"),
    "Cleared": ("#1d3229", "#4ade80"),
    "In analysis": ("#241f3a", "#a5b4fc"),
}

QSS = f"""
QWidget {{ background: transparent; color: {TEXT}; font-size: 13px; }}
QMainWindow, QWidget#central {{ background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
    stop:0 {BG_TOP}, stop:1 {BG}); }}
QFrame#card {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-radius: 16px;
}}
QLabel#brandTitle {{ font-size: 20px; font-weight: 800; color: {TEXT}; }}
QLabel#brandAI {{ font-size: 20px; font-weight: 800; color: {ROSE}; }}
QLabel#brandSub {{ font-size: 11px; font-weight: 700; color: {MUTED}; letter-spacing: 1px; }}
QLabel#sectionTitle {{ color: {ROSE}; font-size: 11px; font-weight: 800; letter-spacing: 2px; }}
QLabel#muted {{ color: {MUTED}; font-size: 12px; }}
QLabel#cardTitle {{ color: {TEXT}; font-size: 18px; font-weight: 800; }}
QLabel#bigClass {{ font-size: 24px; font-weight: 800; }}
QLabel#openLink {{ color: {ROSE_2}; font-weight: 700; font-size: 12px; }}
QLabel#statusPill {{
    background: {GREEN_SOFT}; border: 1px solid #5512a97a; border-radius: 17px;
    color: {GREEN}; font-size: 12px; font-weight: 700; padding: 8px 16px;
}}
QLabel#chip {{
    background: {CARD_2}; border: 1px solid {BORDER}; border-radius: 15px;
    color: {MUTED}; font-size: 12px; font-weight: 700; padding: 7px 14px;
}}
QLabel#chipOn {{
    background: {ROSE_SOFT}; border: 1px solid {ROSE}; border-radius: 15px;
    color: {ROSE_2}; font-size: 12px; font-weight: 700; padding: 7px 14px;
}}
QLabel#planeCaption {{
    color: {MUTED}; font-size: 11px; font-weight: 700; letter-spacing: 2px;
    background: transparent;
}}
QPushButton {{
    border: none; border-radius: 12px; padding: 11px 18px;
    font-weight: 700; font-size: 13px; color: {TEXT};
}}
QPushButton#primary {{
    background: {ROSE};
    color: white;
}}
QPushButton#primary:hover {{ background: #c81e63; }}
QPushButton#primary:disabled {{ background: {DARK}; color: #b6b0c2; }}
QPushButton#dark {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; }}
QPushButton#dark:hover {{ background: {CARD_2}; }}
QPushButton#ghost {{ background: {CARD}; color: {TEXT}; border: 1px solid {BORDER}; }}
QPushButton#ghost:hover {{ background: {CARD_2}; }}
QPushButton#tab {{
    background: {CARD_2}; color: {MUTED}; border: 1px solid {BORDER};
    border-radius: 16px; padding: 7px 16px; font-size: 12px; font-weight: 700;
}}
QPushButton#tab:checked {{ background: {ROSE_LIGHT}; color: {ROSE}; border: 1px solid {ROSE}; }}
QPushButton#tab:disabled {{ color: #b6b0c2; background: {CARD_2}; border-color: {BORDER}; }}
QPushButton#chipBtn {{
    background: {CARD_2}; color: {MUTED}; border: 1px solid {BORDER};
    border-radius: 15px; padding: 6px 14px; font-size: 12px; font-weight: 700;
}}
QPushButton#chipBtn:checked {{ background: {ROSE_LIGHT}; color: {ROSE}; border: 1px solid {ROSE}; }}
QPushButton#chipBtn:disabled {{ color: #b6b0c2; }}
QPushButton#linkBtn {{
    background: {ROSE_LIGHT}; color: {ROSE}; border: 1px solid #40e0246f;
    border-radius: 12px; padding: 8px 14px; font-size: 12px; font-weight: 700;
}}
QPushButton#linkBtn:disabled {{ color: #b6b0c2; background: {CARD_2}; border-color: {BORDER}; }}
QSlider::groove:horizontal {{
    height: 6px; background: {DARK}; border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -5px 0; border-radius: 8px;
    background: white; border: 3px solid {ROSE};
}}
QSlider::sub-page:horizontal {{ background: {ROSE}; border-radius: 3px; }}
QSlider:disabled::groove:horizontal {{ background: {DARK}; }}
QSlider:disabled::handle:horizontal {{ background: {CARD_2}; border: 3px solid #c9c3d4; }}
QSlider:disabled::sub-page:horizontal {{ background: {DARK}; }}
QLabel#sliderLabel {{ color: {MUTED}; font-size: 11px; background: transparent; }}
QLabel#findKey {{ color: {MUTED}; font-size: 12px; }}
QLabel#findVal {{ color: {TEXT}; font-size: 12px; font-weight: 700; }}
QLabel#footer {{ color: {MUTED}; font-size: 11px; }}
QLabel#hint {{ color: {MUTED}; font-size: 11px; }}
QLabel#titleLine {{ color: {TEXT}; font-size: 12px; font-weight: 700; background: transparent; }}
QLabel#noScan {{ color: {MUTED}; font-size: 13px; background: transparent; }}
QLabel#skeleton {{
    background: {CARD_2}; border-radius: 6px; min-height: 10px;
}}
QMessageBox, QMessageBox QWidget {{
    background-color: {CARD};
    color: {TEXT};
}}
QMessageBox QLabel {{
    background-color: {CARD};
    color: {TEXT};
    font-size: 13px;
}}
QMessageBox QPushButton {{
    background-color: {CARD_2};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 8px 16px;
    min-width: 80px;
    font-weight: 700;
}}
QMessageBox QPushButton:hover {{
    background-color: {ROSE_LIGHT};
    color: {ROSE};
    border: 1px solid {ROSE};
}}
"""


# ------------------------------------------------------------------ helpers
def contours_of(mask2d):
    """Binary 2D mask -> list of (N,2) float contours (x, y). Uses skimage when
    available, otherwise mask minus its 1-pixel erosion (scipy)."""
    m = np.asarray(mask2d).astype(bool)
    try:
        from skimage import measure
        return [c[:, ::-1] for c in measure.find_contours(m.astype(float), 0.5)]
    except ImportError:
        from scipy import ndimage
        inner = ndimage.binary_erosion(m)
        edge = m & ~inner
        contours = []
        labels, n = ndimage.label(edge)
        for lab in range(1, n + 1):
            ys, xs = np.where(labels == lab)
            contours.append(np.stack([xs, ys], axis=1).astype(float))
        return contours


def mask_centroid(mask3d):
    zs, ys, xs = np.where(mask3d > 0)
    if len(zs) == 0:
        return None
    return int(np.median(zs)), int(np.median(ys)), int(np.median(xs))


def volume_to_uint8(img2d):
    """Copy-based rescale of a (0..1) float slice for display."""
    a = np.clip(np.asarray(img2d, dtype=np.float32), 0, 1)
    return (a * 255).astype(np.uint8)


class PlaneCanvas(QWidget):
    """One orthogonal plane: grayscale image + red mask outline + crosshair."""

    clicked = Signal(float, float)   # normalised (0..1) click position
    wheelUp = Signal()
    wheelDown = Signal()

    def __init__(self, caption, parent=None):
        super().__init__(parent)
        self.caption = caption
        self.pm = None            # cached QPixmap (image + overlay)
        self.crosshair = None     # (fx, fy) normalised; either component may be None
        self.setMinimumSize(120, 90)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.StrongFocus)

    def set_pixmap(self, pm):
        self.pm = pm
        self.update()

    def clear(self):
        self.pm = None
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(PANEL_BG))
        if self.pm is None:
            p.setPen(QPen(QColor("#cbb8d6"), 1, Qt.DashLine))
            p.drawRect(self.rect().adjusted(0, 0, -1, -1))
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, self.caption)
            p.end()
            return
        pm = self.pm
        # fit keeping aspect
        scale = min(w / pm.width(), h / pm.height())
        dw, dh = int(pm.width() * scale), int(pm.height() * scale)
        x0, y0 = (w - dw) // 2, (h - dh) // 2
        p.drawPixmap(x0, y0, dw, dh, pm)
        # crosshair: vertical line at fx, horizontal at fy (either may be None)
        if self.crosshair:
            fx, fy = self.crosshair
            pen = QPen(QColor(255, 255, 255, 51), 1, Qt.DashLine)
            p.setPen(pen)
            if fx is not None:
                cx = int(x0 + fx * dw)
                p.drawLine(cx, y0, cx, y0 + dh)
            if fy is not None:
                cy = int(y0 + fy * dh)
                p.drawLine(x0, cy, x0 + dw, cy)
        p.end()

    def mousePressEvent(self, event):
        if self.pm is None:
            return
        pos = event.position()
        pm = self.pm
        w, h = self.width(), self.height()
        scale = min(w / pm.width(), h / pm.height())
        dw, dh = pm.width() * scale, pm.height() * scale
        x0, y0 = (w - dw) / 2, (h - dh) / 2
        fx = (pos.x() - x0) / dw
        fy = (pos.y() - y0) / dh
        if 0 <= fx <= 1 and 0 <= fy <= 1:
            self.clicked.emit(fx, fy)

    def wheelEvent(self, event):
        if self.pm is None:
            return
        if event.angleDelta().y() > 0:
            self.wheelUp.emit()
        else:
            self.wheelDown.emit()


class PlaneController(QWidget):
    """Caption + canvas + slider + slice label for one plane."""

    def __init__(self, caption, orientation, parent=None):
        super().__init__(parent)
        self.orientation = orientation  # 'axial' | 'coronal' | 'sagittal'
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        cap = QLabel(caption.upper())
        cap.setObjectName("planeCaption")
        cap.setAlignment(Qt.AlignCenter)
        lay.addWidget(cap)
        self.canvas = PlaneCanvas(caption)
        lay.addWidget(self.canvas, stretch=1)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setEnabled(False)
        lay.addWidget(self.slider)
        self.lbl = QLabel("Slice - / -")
        self.lbl.setObjectName("sliderLabel")
        self.lbl.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.lbl)


class ScanViewer(QFrame):
    """3-plane orthographic viewer with red mask outlines and view selector.

    Layout (All 3): left column stacks Axial above Sagittal — both landscape,
    same width; the right column is Coronal, larger, full height. The sagittal
    slice (z, y) is transposed to (y, z) so it is landscape like the axial
    slice: rows = y (top = skin side, same as axial), columns = z.
    """

    last_shape = None  # most recently loaded volume shape, for placeholder labels

    # display orientation of each plane's 2D slice (width_dim, height_dim)
    ORIENTATION = {
        "axial": ("x", "y"),       # vol[z]        -> (y, x) rows x cols
        "coronal": ("z", "x"),     # vol[:, y, :]  -> (z, x)
        "sagittal": ("z", "y"),    # vol[:, :, x].T -> (y, z) rows x cols
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.volume = None      # normalised (z,y,x) float array
        self.mask = None        # (z,y,x) binary mask
        self.centroid = None
        self.slices = {"axial": 0, "coronal": 0, "sagittal": 0}
        self.loaded = False
        self.show_mask = True
        self.case_title = ""
        self.active_plane = "axial"

        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 16, 20, 16)
        outer.setSpacing(10)

        # header row: title, selector chips, mask chip, case title
        head = QHBoxLayout()
        head.setSpacing(8)
        t = QLabel("SCAN VIEWER")
        t.setObjectName("sectionTitle")
        head.addWidget(t)
        head.addSpacing(6)
        self.btn_all = QPushButton("All 3")
        self.btn_all.setObjectName("tab")
        self.btn_all.setCheckable(True)
        self.btn_all.setChecked(True)
        self.btn_ax = QPushButton("Axial")
        self.btn_ax.setObjectName("tab")
        self.btn_ax.setCheckable(True)
        self.btn_co = QPushButton("Coronal")
        self.btn_co.setObjectName("tab")
        self.btn_co.setCheckable(True)
        self.btn_sa = QPushButton("Sagittal")
        self.btn_sa.setObjectName("tab")
        self.btn_sa.setCheckable(True)
        for i, b in enumerate((self.btn_all, self.btn_ax, self.btn_co, self.btn_sa)):
            b.setEnabled(False)
            b.clicked.connect(lambda checked=False, idx=i: self.set_view(idx))
            head.addWidget(b)
        self.btn_mask = QPushButton("● Mask")
        self.btn_mask.setObjectName("chipBtn")
        self.btn_mask.setCheckable(True)
        self.btn_mask.setChecked(True)
        self.btn_mask.setEnabled(False)
        self.btn_mask.clicked.connect(self.toggle_mask)
        head.addWidget(self.btn_mask)
        head.addStretch()
        self.lbl_case = QLabel("No scan loaded")
        self.lbl_case.setObjectName("noScan")
        head.addWidget(self.lbl_case)
        outer.addLayout(head)

        # planes area: left column = Axial above Sagittal (landscape, equal
        # width); right column = Coronal, larger, full height
        body = QHBoxLayout()
        body.setSpacing(10)
        left = QVBoxLayout()
        left.setSpacing(10)
        self.plane_ax = PlaneController("Axial", "axial")
        self.plane_sa = PlaneController("Sagittal", "sagittal")
        left.addWidget(self.plane_ax, stretch=1)
        left.addWidget(self.plane_sa, stretch=1)
        self.left_col = QWidget()
        self.left_col.setLayout(left)
        body.addWidget(self.left_col, stretch=5)
        self.plane_co = PlaneController("Coronal", "coronal")
        body.addWidget(self.plane_co, stretch=6)
        outer.addLayout(body, stretch=1)
        self.planes = {"axial": self.plane_ax, "coronal": self.plane_co, "sagittal": self.plane_sa}

        # crosshair linking
        self.plane_ax.canvas.clicked.connect(lambda fx, fy: self.on_plane_click("axial", fx, fy))
        self.plane_co.canvas.clicked.connect(lambda fx, fy: self.on_plane_click("coronal", fx, fy))
        self.plane_sa.canvas.clicked.connect(lambda fx, fy: self.on_plane_click("sagittal", fx, fy))
        for pl in self.planes.values():
            pl.canvas.wheelUp.connect(lambda o=pl.orientation: self.nudge_slice(o, +1))
            pl.canvas.wheelDown.connect(lambda o=pl.orientation: self.nudge_slice(o, -1))
            pl.slider.valueChanged.connect(self._on_slider, Qt.UniqueConnection)

        # footer: hint + jump button
        foot = QHBoxLayout()
        self.lbl_hint = QLabel("Drop a scan to begin.")
        self.lbl_hint.setObjectName("hint")
        foot.addWidget(self.lbl_hint)
        foot.addStretch()
        self.btn_jump = QPushButton("◎ Jump to tumour")
        self.btn_jump.setObjectName("linkBtn")
        self.btn_jump.setEnabled(False)
        self.btn_jump.clicked.connect(self.jump_to_tumour)
        foot.addWidget(self.btn_jump)
        outer.addLayout(foot)

        self.set_view(0)
        self._refresh_placeholders()

        # keyboard shortcuts: 0-3 switch views, arrows slice the active plane
        for key, idx in (("0", 0), ("1", 1), ("2", 2), ("3", 3)):
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(lambda i=idx: self.set_view(i))
        QShortcut(QKeySequence(Qt.Key_Up), self, lambda: self.nudge_slice(self.active_plane, +1))
        QShortcut(QKeySequence(Qt.Key_Down), self, lambda: self.nudge_slice(self.active_plane, -1))

    # ------------------------------------------------------------ public API
    def load_volume(self, volume, case_title):
        """Volume (z,y,x) normalised float; no mask yet."""
        self.volume = volume
        self.mask = None
        self.centroid = None
        self.case_title = case_title
        self.loaded = True
        ScanViewer.last_shape = volume.shape
        az, ay, ax = volume.shape
        self.slices = {"axial": az // 2, "coronal": ay // 2, "sagittal": ax // 2}
        self._after_load(f"Case {case_title}")
        self.lbl_hint.setText("0-3 switch view · arrows / wheel change slice · click to move crosshair")

    def set_result(self, mask, pred=None, prob=None):
        """Attach predicted mask; re-centre on its centroid."""
        self.mask = mask
        self.centroid = mask_centroid(mask)
        if self.centroid:
            z, y, x = self.centroid
            self.slices = {"axial": z, "coronal": y, "sagittal": x}
        title = f"Case {self.case_title}"
        if pred:
            title += f" - Pred: {pred} p={prob:.2f}"
        self._after_load(title)

    def jump_to_tumour(self):
        if self.centroid:
            z, y, x = self.centroid
            self.slices = {"axial": z, "coronal": y, "sagittal": x}
            self._render_all()

    def reset_all(self):
        self.volume = None
        self.mask = None
        self.centroid = None
        self.loaded = False
        self.case_title = ""
        self.lbl_case.setText("No scan loaded")
        self.lbl_hint.setText("Drop a scan to begin.")
        for b in (self.btn_all, self.btn_ax, self.btn_co, self.btn_sa, self.btn_mask, self.btn_jump):
            b.setEnabled(False)
        self.btn_mask.setChecked(True)
        self.show_mask = True
        self.set_view(0)
        self._refresh_placeholders()

    def toggle_mask(self):
        self.show_mask = self.btn_mask.isChecked()
        self._render_all()

    def set_view(self, idx):
        for b in (self.btn_all, self.btn_ax, self.btn_co, self.btn_sa):
            b.setChecked(False)
        btns = [self.btn_all, self.btn_ax, self.btn_co, self.btn_sa]
        btns[idx].setChecked(True)
        self.active_plane = ("axial", "axial", "coronal", "sagittal")[idx]
        self._relayout(idx)

    # ------------------------------------------------------------ internals
    def _after_load(self, title):
        self.lbl_case.setText(title)
        for pl in self.planes.values():
            pl.slider.setEnabled(True)
        for b in (self.btn_all, self.btn_ax, self.btn_co, self.btn_sa):
            b.setEnabled(True)
        self.btn_mask.setEnabled(True)
        self.btn_jump.setEnabled(self.centroid is not None)
        self._render_all()

    def _on_slider(self, val):
        sender = self.sender()
        for pl in self.planes.values():
            if pl.slider is sender:
                self.slices[pl.orientation] = val
                self._render_all()
                break

    def nudge_slice(self, orientation, delta):
        if not self.loaded:
            return
        dim = {"axial": 0, "coronal": 1, "sagittal": 2}[orientation]
        n = self.volume.shape[dim]
        self.slices[orientation] = int(np.clip(self.slices[orientation] + delta, 0, n - 1))
        self._render_all()

    def on_plane_click(self, plane, fx, fy):
        """Click on a plane moves the crosshair and updates the other planes.

        Display axes per plane (normalised fx -> width dim, fy -> height dim):
        axial (x, y) · coronal (x, z) · sagittal rotated (z, y).
        """
        if not self.loaded:
            return
        vol = self.volume
        az, ay, ax = vol.shape
        if plane == "axial":
            y = int(np.clip(fy * ay, 0, ay - 1))
            x = int(np.clip(fx * ax, 0, ax - 1))
            self.slices["coronal"], self.slices["sagittal"] = y, x
        elif plane == "coronal":
            z = int(np.clip(fy * az, 0, az - 1))
            x = int(np.clip(fx * ax, 0, ax - 1))
            self.slices["axial"], self.slices["sagittal"] = z, x
        else:  # sagittal, rotated landscape: fx -> z, fy -> y
            z = int(np.clip(fx * az, 0, az - 1))
            y = int(np.clip(fy * ay, 0, ay - 1))
            self.slices["axial"], self.slices["coronal"] = z, y
        self.active_plane = plane
        self._render_all()

    def _relayout(self, idx):
        """0 = All 3 (left: axial over sagittal, right: coronal), 1-3 single
        view enlarged. All planes keep their own aspect via the canvas fit."""
        # left_col holds both axial and sagittal; keep it visible whenever
        # either is shown so single-sagittal mode is not orphaned
        self.left_col.setVisible(True)
        self.plane_ax.setVisible(idx in (0, 1))
        self.plane_sa.setVisible(idx in (0, 3))
        self.plane_co.setVisible(idx in (0, 2))
        lay = self.layout().itemAt(1)
        if idx == 0:
            lay.setStretch(0, 5)
            lay.setStretch(1, 6)
        elif idx == 1:
            lay.setStretch(0, 1)
            lay.setStretch(1, 0)
        elif idx == 2:
            lay.setStretch(0, 0)
            lay.setStretch(1, 1)
        else:
            lay.setStretch(0, 1)
            lay.setStretch(1, 0)
        self._render_all()

    def _refresh_placeholders(self):
        """Empty-panel captions. Size labels follow the displayed orientation
        (width × height for the landscape axial/sagittal panels, native
        (z, x) for coronal) computed from the last loaded volume — no
        hardcoded numbers."""
        shape = ScanViewer.last_shape
        labels = {}
        if shape is not None:
            az, ay, ax = shape
            labels = {"axial": f"{ax} × {ay}", "sagittal": f"{az} × {ay}",
                      "coronal": f"{az} × {ax}"}
        for key, pl in self.planes.items():
            cap = key.capitalize()
            if key in labels:
                cap += f"\n{labels[key]}"
            pl.canvas.pm = None
            pl.canvas.caption = cap
            pl.canvas.crosshair = None
            pl.canvas.update()
            pl.slider.setEnabled(False)
            pl.slider.setRange(0, 0)
            pl.lbl.setText("Slice - / -")

    def _slice_2d(self, orientation):
        """2D slice for a plane, in display orientation. Sagittal is transposed
        (z, y) -> (y, z) so it is landscape like axial: rows = y (top = skin
        side, matching axial), columns = z. No flip needed."""
        z, y, x = self.slices["axial"], self.slices["coronal"], self.slices["sagittal"]
        vol = self.volume
        if orientation == "axial":
            return vol[z], self.mask[z] if self.mask is not None else None
        if orientation == "coronal":
            return vol[:, y, :], self.mask[:, y, :] if self.mask is not None else None
        sa_img = vol[:, :, x].T
        sa_mask = self.mask[:, :, x].T if self.mask is not None else None
        return sa_img, sa_mask

    def _render_all(self):
        if not self.loaded:
            return
        az, ay, ax = self.volume.shape
        z, y, x = self.slices["axial"], self.slices["coronal"], self.slices["sagittal"]
        # crosshair position of the other planes' slices, per display orientation
        cross = {"axial": (x / ax, y / ay),
                 "coronal": (x / ax, z / az),
                 "sagittal": (z / az, y / ay)}
        for key, pl in self.planes.items():
            img, m = self._slice_2d(key)
            has_tumour = m is not None and m.any()
            pl.canvas.crosshair = cross[key]
            pm = self._plane_pixmap(key, img, m if (self.show_mask and has_tumour) else None)
            pl.canvas.set_pixmap(pm)
            dim = {"axial": 0, "coronal": 1, "sagittal": 2}[key]
            n = self.volume.shape[dim]
            pl.slider.blockSignals(True)
            pl.slider.setRange(0, n - 1)
            pl.slider.setValue(self.slices[key])
            pl.slider.blockSignals(False)
            pl.lbl.setText(f"Slice {self.slices[key]} / {n}")

    _pm_cache = {}

    def _plane_pixmap(self, key, img2d, mask2d):
        mask2d = None if mask2d is None else np.ascontiguousarray(np.asarray(mask2d)).astype(bool)
        img2d = np.ascontiguousarray(img2d)
        cache_key = (key, self.slices[key], id(self.volume),
                     mask2d is not None, img2d.shape, self.show_mask)
        cached = ScanViewer._pm_cache.get(cache_key)
        if cached is not None:
            return cached
        base = volume_to_uint8(img2d)
        # draw overlay at native resolution on a copy
        if mask2d is not None:
            overlay = np.stack([base, base, base], axis=-1)
            from scipy import ndimage
            inner = ndimage.binary_erosion(mask2d)
            edge = mask2d & ~inner  # bool & bool -> bool; 1px outline only
            overlay[edge] = (255, 45, 85)
            overlay_qi = QImage(overlay.tobytes(), overlay.shape[1], overlay.shape[0],
                                overlay.shape[1] * 3, QImage.Format_RGB888)
            pm = QPixmap.fromImage(overlay_qi)
        else:
            qi = QImage(base.data, base.shape[1], base.shape[0], base.strides[0],
                        QImage.Format_Grayscale8)
            pm = QPixmap.fromImage(qi)
        ScanViewer._pm_cache[cache_key] = pm
        if len(ScanViewer._pm_cache) > 200:
            ScanViewer._pm_cache.clear()
        return pm

    def export_report_images(self):
        """Unmasked and masked pixmaps for each plane at the current slices."""
        out = {}
        if not self.loaded or self.volume is None:
            return out
        for key in ("axial", "coronal", "sagittal"):
            img, m = self._slice_2d(key)
            overlay = m if (m is not None and np.any(m)) else None
            dim = {"axial": 0, "coronal": 1, "sagittal": 2}[key]
            out[key] = {
                "unmasked": QPixmap(self._plane_pixmap(key, img, None)),
                "masked": QPixmap(self._plane_pixmap(key, img, overlay)),
                "slice": int(self.slices[key]),
                "n": int(self.volume.shape[dim]),
            }
        return out

# ------------------------------------------------------------------ widgets
class DonutWidget(QWidget):
    """Confidence donut with percentage in the middle."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(104, 104)
        self.pct = 0
        self.show_placeholder = True

    def set_value(self, pct):
        self.pct = pct
        self.show_placeholder = False
        self.update()

    def reset(self):
        self.pct = 0
        self.show_placeholder = True
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        side = min(self.width(), self.height())
        inset = 8
        rect = QRectF(inset, inset, side - 2 * inset, side - 2 * inset)
        pen = QPen(QColor(ROSE), 9)
        pen.setCapStyle(Qt.FlatCap)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        if self.show_placeholder:
            p.setPen(QPen(QColor("#3a3348"), 9))
            p.drawArc(rect, 0, 360 * 16)
        else:
            p.setPen(QPen(QColor("#3a3348"), 9))
            p.drawArc(rect, 0, 360 * 16)
            p.setPen(QPen(QColor(ROSE), 9))
            p.drawArc(rect, 90 * 16, -int(360 * 16 * self.pct / 100))
        p.setPen(QColor(TEXT))
        f = QFont(self.font())
        f.setPointSize(12)
        f.setBold(True)
        p.setFont(f)
        txt = "--%" if self.show_placeholder else f"{self.pct}%"
        p.drawText(rect.adjusted(0, -6, 0, -6), Qt.AlignCenter, txt)
        p.setPen(QColor(MUTED))
        f2 = QFont(self.font())
        f2.setPointSize(6)
        p.setFont(f2)
        p.drawText(rect.adjusted(0, 16, 0, 16), Qt.AlignCenter, "CONFIDENCE")
        p.end()


class BarsWidget(QWidget):
    """Benign / Malignant probability bars."""

    ITEMS = [("Benign", AMBER), ("Malignant", ROSE)]
    BAR_H = 11

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(112)
        self.probs = {"Benign": 0.0, "Malignant": 0.0}

    def set_probs(self, probs):
        self.probs = {k: probs.get(k, 0.0) for k in ("Benign", "Malignant")}
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        row_h = h / 2.0
        f = QFont(self.font())
        f.setPointSize(11)
        f.setBold(True)
        p.setFont(f)
        for i, (label, color) in enumerate(self.ITEMS):
            top = i * row_h
            p.setPen(QColor(TEXT))
            p.drawText(QRectF(0, top, w * 0.6, 22), Qt.AlignLeft | Qt.AlignVCenter, label)
            val = self.probs[label]
            p.setPen(QColor(TEXT))
            fnum = QFont(self.font())
            fnum.setBold(False)
            p.setFont(fnum)
            p.drawText(QRectF(0, top, w - 2, 22), Qt.AlignRight | Qt.AlignVCenter, f"{int(val * 100)}%")
            p.setFont(f)
            y = top + 30
            track = QPainterPath()
            track.addRoundedRect(QRectF(0, y, w, self.BAR_H), 6, 6)
            p.fillPath(track, QColor("#2c2538"))
            fill_w = max(14, w * val)
            fill = QPainterPath()
            fill.addRoundedRect(QRectF(0, y, fill_w, self.BAR_H), 6, 6)
            p.fillPath(fill, QColor(color))
        p.end()


class AIWorker(QObject):
    """Runs the Training 2 pipeline (preproc -> seg -> postproc ->
    localisation -> classification) on a background thread."""
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(self, image_path):
        super().__init__()
        self.image_path = image_path

    def run(self):
        try:
            from breast_ultrasound import ai_pipeline
            image = ai_pipeline.load_scan(self.image_path)
            r = ai_pipeline.predict(image)
            mask, box = r["mask"], r["box"]
            slice_idx = ai_pipeline.display_slice(image, mask, box)
            probs = {"Benign": 0.0, "Malignant": 0.0}
            pred = None
            if r["probs"] is not None:
                probs["Benign"] = float(r["probs"][0])
                probs["Malignant"] = float(r["probs"][1])
                pred = ai_pipeline.CLASS_NAMES[int(r["probs"].argmax())]
            vox = int((mask > 0).sum())
            pp = r["postproc"]
            if box is not None:
                x0, x1, y0, y1, z0, z1 = box
                box_size = (x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1)
            else:
                box_size = None
            if pred is None:
                findings = (f"No lesion detected by the segmentation model "
                            f"({pp['n_removed']} false-positive regions removed). "
                            f"Classification skipped.")
            else:
                findings = (f"Tumour voxels: {vox:,} ({pp['n_removed']} FP regions removed). "
                            f"Bounding box x:{box[0]}-{box[1]} y:{box[2]}-{box[3]} "
                            f"z:{box[4]}-{box[5]}.")
            self.finished.emit({
                "pred": pred,
                "probs": probs,
                "findings": findings,
                "mask": mask,
                "box": box,
                "box_size": box_size,
                "voxels": vox,
                "pp_removed": pp["n_removed"],
            })
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")


class DropZone(QFrame):
    """Upload strip: click opens a file dialog."""
    fileChosen = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("dropZone")
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(76)
        self._filename = None
        self._loaded = False
        row = QHBoxLayout(self)
        row.setContentsMargins(16, 8, 16, 8)
        row.setSpacing(12)
        self.icon = QLabel("↑")
        self.icon.setFixedWidth(34)
        self.icon.setAlignment(Qt.AlignCenter)
        text_col = QVBoxLayout()
        text_col.setSpacing(2)
        text_col.addStretch()
        self.title = QLabel("Drop a 3D breast ultrasound here")
        self.title.setObjectName("dropTitle")
        self.sub = QLabel(".nrrd volume - or click to browse")
        self.sub.setObjectName("dropSub")
        text_col.addWidget(self.title)
        text_col.addWidget(self.sub)
        text_col.addStretch()
        row.addWidget(self.icon)
        row.addSpacing(6)
        row.addLayout(text_col, stretch=1)
        self._set_style(False)

    def _set_style(self, hovered):
        if self._loaded:
            # loaded state: white strip with a thin light-green border
            border = "#bfe8d8" if not hovered else "#8fd9bd"
            bg = CARD
        else:
            border = ROSE
            bg = ROSE_LIGHT if hovered else "#fdeff5"
        icon = "✓" if self._loaded else "↑"
        color = GREEN if self._loaded else ROSE
        self.setStyleSheet(
            f"QFrame#dropZone {{ background:{bg}; border:1px {'solid' if self._loaded else 'dashed'} {border};"
            f" border-radius:14px; }}"
            f"QLabel#dropTitle {{ color:{TEXT}; font-size:15px; font-weight:800; border:none; background:transparent; }}"
            f"QLabel#dropSub {{ color:{MUTED}; font-size:12px; border:none; background:transparent; }}")
        self.icon.setText(icon)
        if self._loaded:
            self.icon.setStyleSheet(
                f"color:{GREEN}; font-size:18px; font-weight:800; background:#eefaf5;"
                f"border:1px solid #bfe8d8; border-radius:8px;")
        else:
            self.icon.setStyleSheet(f"color:{color}; font-size:22px; font-weight:800; background:transparent;")

    def mousePressEvent(self, event):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select 3D breast ultrasound", "",
            "Ultrasound volume (*.nrrd);;All files (*)")
        if path:
            self.set_file(path, emit=True)

    def set_file(self, path, emit=False, volume_shape=None):
        self._filename = path
        self._loaded = True
        name = os.path.basename(path)
        self.title.setText(name if len(name) <= 32 else name[:29] + "...")
        if volume_shape:
            self.sub.setText(f"Volume {volume_shape[2]} × {volume_shape[1]} × {volume_shape[0]} · loaded")
        else:
            self.sub.setText("Loaded - click to change file")
        self._set_style(False)
        if emit:
            self.fileChosen.emit(path)

    def enterEvent(self, event):
        self._set_style(True)

    def leaveEvent(self, event):
        self._set_style(False)

    def reset(self):
        self._filename = None
        self._loaded = False
        self.title.setText("Drop a 3D breast ultrasound here")
        self.sub.setText(".nrrd volume - or click to browse")
        self._set_style(False)


def QThread_msleep(ms):
    import time
    time.sleep(ms / 1000.0)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1500, 1000)
        self.setMinimumSize(1200, 800)

        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(32, 20, 32, 12)
        root.setSpacing(14)

        root.addWidget(self._build_header())
        root.addWidget(self._build_upload_strip())

        row = QHBoxLayout()
        row.setSpacing(14)
        row.addWidget(self._build_viewer(), stretch=7)
        right = QVBoxLayout()
        right.setSpacing(14)
        right.addWidget(self._build_result_card(), stretch=5)
        right.addWidget(self._build_findings_card(), stretch=3)
        right.addWidget(self._build_report_card(), stretch=3)
        rightw = QWidget()
        rightw.setLayout(right)
        rightw.setFixedWidth(360)
        row.addWidget(rightw, stretch=0)
        root.addLayout(row, stretch=1)

        footer = QLabel("AI results are decision support only and must be confirmed by a qualified radiologist.")
        footer.setObjectName("footer")
        footer.setAlignment(Qt.AlignCenter)
        root.addWidget(footer)

        self.case_name = None
        self.analysis = None
        self.case_no = 0

        # keyboard shortcuts
        QShortcut(QKeySequence("0"), self, lambda: self.viewer.set_view(0))
        QShortcut(QKeySequence("1"), self, lambda: self.viewer.set_view(1))
        QShortcut(QKeySequence("2"), self, lambda: self.viewer.set_view(2))
        QShortcut(QKeySequence("3"), self, lambda: self.viewer.set_view(3))

    # ------------------------------------------------------------------ utils
    def _card(self):
        f = QFrame()
        f.setObjectName("card")
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(30)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 120))
        f.setGraphicsEffect(shadow)
        return f

    @staticmethod
    def _section(title):
        lbl = QLabel(title)
        lbl.setObjectName("sectionTitle")
        return lbl

    # ------------------------------------------------------------------ header
    def _build_header(self):
        bar = QWidget()
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(0, 0, 0, 0)
        logo = QLabel("U")
        logo.setFixedSize(46, 46)
        logo.setAlignment(Qt.AlignCenter)
        logo.setStyleSheet(
            f"background: {ROSE};"
            f"color:white; border-radius:14px; font-size:20px; font-weight:800;")
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        t = QLabel()
        t.setTextFormat(Qt.RichText)
        t.setStyleSheet(f"font-size:20px; font-weight:800;")
        t.setText(f"<span style='color:{TEXT};'>Automated Breast </span>"
                  f"<span style='color:{ROSE};'>Ultrasound</span>")
        sub = QLabel("3D BREAST ULTRASOUND · TUMOUR DETECTION")
        sub.setObjectName("brandSub")
        title_col.addWidget(t)
        title_col.addWidget(sub)
        lay.addWidget(logo)
        lay.addSpacing(12)
        lay.addLayout(title_col)
        lay.addStretch()
        pill = QLabel("● Model online - v[0.0.1]")
        pill.setObjectName("statusPill")
        lay.addWidget(pill)
        return bar

    # ------------------------------------------------------------ upload strip
    def _build_upload_strip(self):
        card = self._card()
        lay = QHBoxLayout(card)
        lay.setContentsMargins(20, 14, 20, 14)
        lay.setSpacing(14)
        self.drop_zone = DropZone()
        self.drop_zone.fileChosen.connect(self._on_file_chosen)
        lay.addWidget(self.drop_zone, stretch=1)

        self.badge_done = QLabel("● ANALYSIS COMPLETE")
        self.badge_done.setObjectName("muted")
        self.badge_done.setStyleSheet(
            f"color:{MUTED}; font-size:11px; font-weight:800; letter-spacing:1px; background:transparent;")
        self.badge_done.hide()
        lay.addWidget(self.badge_done)

        self.btn_run = QPushButton("Run analysis")
        self.btn_run.setObjectName("primary")
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self.run_analysis)
        lay.addWidget(self.btn_run)

        self.btn_new = QPushButton("New scan")
        self.btn_new.setObjectName("dark")
        self.btn_new.setCursor(Qt.PointingHandCursor)
        self.btn_new.clicked.connect(self.new_scan)
        lay.addWidget(self.btn_new)
        return card

    # ------------------------------------------------------------------ viewer
    def _build_viewer(self):
        self.viewer = ScanViewer()
        return self.viewer

    # ------------------------------------------------------------- result card
    def _build_result_card(self):
        card = self._card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(24, 22, 24, 20)
        lay.setSpacing(10)
        lay.addWidget(self._section("AI RESULT"))

        self.lbl_case_name = QLabel("No case yet")
        self.lbl_case_name.setObjectName("cardTitle")
        lay.addWidget(self.lbl_case_name)

        top = QHBoxLayout()
        self.donut = DonutWidget()
        top.addWidget(self.donut)
        col = QVBoxLayout()
        col.setSpacing(4)
        col.addStretch()
        lbl_pc = QLabel("PREDICTED CLASS")
        lbl_pc.setObjectName("muted")
        self.lbl_class = QLabel("--")
        self.lbl_class.setObjectName("bigClass")
        self.lbl_badge = QLabel("Needs review")
        self.lbl_badge.setStyleSheet(
            f"background:{STATUS_STYLE['Needs review'][0]}; color:{STATUS_STYLE['Needs review'][1]};"
            f"border-radius:13px; padding:4px 14px; font-size:11px; font-weight:800;")
        self.lbl_badge.setAlignment(Qt.AlignCenter)
        self.lbl_badge.setFixedHeight(26)
        col.addWidget(lbl_pc)
        col.addWidget(self.lbl_class)
        col.addWidget(self.lbl_badge)
        col.addStretch()
        top.addLayout(col)
        lay.addLayout(top)
        lay.addSpacing(4)

        self.bars = BarsWidget()
        lay.addWidget(self.bars)
        lay.addStretch(1)

        # skeleton lines for the empty state
        self.skeleton = QVBoxLayout()
        self.skeleton.setSpacing(8)
        for h in (26, 14, 14):
            sk = QLabel()
            sk.setFixedHeight(h)
            sk.setStyleSheet(f"background:{CARD_2}; border-radius:6px;")
            self.skeleton.addWidget(sk)
        self.skeleton_w = QWidget()
        self.skeleton_w.setLayout(self.skeleton)
        self.skeleton_msg = QLabel("Upload a volume and press Run analysis to see the prediction.")
        self.skeleton_msg.setObjectName("muted")
        self.skeleton_msg.setWordWrap(True)
        self.skeleton_msg.setAlignment(Qt.AlignCenter)
        self._empty_state_widget = QWidget()
        es = QVBoxLayout(self._empty_state_widget)
        es.setContentsMargins(0, 0, 0, 0)
        es.setSpacing(14)
        es.addWidget(self.skeleton_msg)
        es.addLayout(self.skeleton)
        lay.addWidget(self._empty_state_widget)
        return card

    # ------------------------------------------------------------ findings card
    def _build_findings_card(self):
        card = self._card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(24, 20, 24, 18)
        lay.setSpacing(8)
        lay.addWidget(self._section("FINDINGS"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        self.find_labels = {}
        for i, key in enumerate(("Tumour voxels", "Box size", "Slices z / y / x")):
            k = QLabel(key)
            k.setObjectName("findKey")
            v = QLabel("-")
            v.setObjectName("findVal")
            v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(k, i, 0)
            grid.addWidget(v, i, 1)
            self.find_labels[key] = v
        lay.addLayout(grid)
        lay.addStretch(1)
        return card

    # ------------------------------------------------------------- report card
    def _build_report_card(self):
        card = self._card()
        lay = QVBoxLayout(card)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(10)
        self.btn_pdf = QPushButton("Download PDF")
        self.btn_pdf.setObjectName("primary")
        self.btn_pdf.setEnabled(False)
        self.btn_pdf.setCursor(Qt.PointingHandCursor)
        self.btn_pdf.clicked.connect(self.download_pdf)
        lay.addWidget(self.btn_pdf)
        self.btn_send = QPushButton("Send to radiologist")
        self.btn_send.setObjectName("ghost")
        self.btn_send.setEnabled(False)
        self.btn_send.setCursor(Qt.PointingHandCursor)
        self.btn_send.clicked.connect(self.send_radiologist)
        lay.addWidget(self.btn_send)
        return card

    # ------------------------------------------------------------------ logic
    def _on_file_chosen(self, path):
        try:
            from breast_ultrasound import ai_pipeline
            image = ai_pipeline.load_scan(path)
        except Exception as e:
            QMessageBox.warning(self, "MammoScan", f"Could not load scan:\n{e}")
            return
        self.case_name = os.path.splitext(os.path.basename(path))[0]
        self.analysis = None
        self._ai_image = image
        self.drop_zone.set_file(path, volume_shape=image.shape)
        self.viewer.load_volume(image, self.case_name)
        self.badge_done.hide()
        self.btn_run.setEnabled(True)
        self.btn_pdf.setEnabled(False)
        self.btn_send.setEnabled(False)
        self.lbl_case_name.setText("No case yet")
        self._empty_state_widget.show()
        self.donut.reset()
        self.lbl_class.setText("--")
        self.lbl_class.setStyleSheet("")
        self.bars.set_probs({"Benign": 0.0, "Malignant": 0.0})
        self._empty_state_widget.hide()
        for v in self.find_labels.values():
            v.setText("-")

    def run_analysis(self):
        if not (self.case_name and getattr(self, "_ai_image", None) is not None):
            return
        self.btn_run.setEnabled(False)
        self.btn_run.setText("Analyzing...")
        self.worker = AIWorker(os.path.abspath(self.drop_zone._filename))
        self.worker.finished.connect(self._on_analysis_done)
        self.worker.failed.connect(self._on_ai_failed)
        QTimer.singleShot(50, self.worker.run)

    def _on_ai_failed(self, msg):
        self.btn_run.setEnabled(True)
        self.btn_run.setText("Run analysis")
        QMessageBox.critical(self, "MammoScan AI", f"Prediction failed:\n{msg}")

    def _on_analysis_done(self, result):
        self.btn_run.setEnabled(True)
        self.btn_run.setText("Run analysis")
        self.case_no += 1
        self.analysis = result
        self.viewer.set_result(result["mask"], result["pred"],
                               result["probs"].get(result["pred"], 0.0))
        self.badge_done.show()
        self.lbl_case_name.setText(f"Case {self.case_name}")
        self._empty_state_widget.hide()

        conf = max(result["probs"].values())
        self.donut.set_value(int(round(conf * 100)))
        self.lbl_class.setText(result["pred"] or "No lesion")
        self.lbl_class.setStyleSheet(f"color: {ROSE if result['pred'] == 'Malignant' else AMBER};")
        self.bars.set_probs(result["probs"])

        self.find_labels["Tumour voxels"].setText(f"{result['voxels']:,}")
        bs = result["box_size"]
        self.find_labels["Box size"].setText(f"{bs[0]} · {bs[1]} · {bs[2]}" if bs else "-")
        box = result["box"]
        if box:
            self.find_labels["Slices z / y / x"].setText(
                f"{box[4]} · {box[2]} · {box[0]}")
        self.btn_pdf.setEnabled(True)
        self.btn_send.setEnabled(True)
        result["generated_at"] = datetime.now()
        result["slices"] = dict(self.viewer.slices)

    def download_pdf(self):
        if not self.analysis:
            QMessageBox.information(self, "MammoScan", "Run an analysis first to generate a report.")
            return
        default = (self.case_name or "ultrasound") + "_report.pdf"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save report", default, "PDF report (*.pdf)")
        if not path:
            return
        if not path.lower().endswith(".pdf"):
            path += ".pdf"
        try:
            from breast_ultrasound.report_pdf import write_analysis_pdf
            vol = getattr(self, "_ai_image", None)
            write_analysis_pdf(
                path,
                case_name=self.case_name,
                source_path=getattr(self.drop_zone, "_filename", None),
                volume_shape=None if vol is None else tuple(vol.shape),
                analysis=self.analysis,
                plane_images=self.viewer.export_report_images(),
                generated_at=self.analysis.get("generated_at"),
            )
        except Exception as e:
            QMessageBox.critical(self, "MammoScan", f"Could not save PDF:\n{e}")
            return
        QMessageBox.information(self, "MammoScan", f"Report saved to:\n{path}")

    def send_radiologist(self):
        if not self.analysis:
            QMessageBox.information(self, "MammoScan", "Run an analysis first.")
            return
        QMessageBox.information(self, "MammoScan",
                                f"Case {self.case_name} sent to radiologist for review.")

    def new_scan(self):
        self.case_name = None
        self.analysis = None
        self._ai_image = None
        self.drop_zone.reset()
        self.viewer.reset_all()
        self.btn_run.setEnabled(False)
        self.badge_done.hide()
        self.lbl_case_name.setText("No case yet")
        self.donut.reset()
        self.lbl_class.setText("--")
        self.lbl_class.setStyleSheet("")
        self.bars.set_probs({"Benign": 0.0, "Malignant": 0.0})
        for v in self.find_labels.values():
            v.setText("-")
        self.btn_pdf.setEnabled(False)
        self.btn_send.setEnabled(False)


def apply_light_palette(app):
    """Dark palette matching the mockup."""
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in (
        (QPalette.Window, BG), (QPalette.WindowText, TEXT),
        (QPalette.Base, CARD), (QPalette.AlternateBase, BG),
        (QPalette.Text, TEXT), (QPalette.PlaceholderText, MUTED),
        (QPalette.Button, CARD), (QPalette.ButtonText, TEXT),
        (QPalette.ToolTipBase, CARD), (QPalette.ToolTipText, TEXT),
        (QPalette.Highlight, ROSE), (QPalette.HighlightedText, CARD),
        (QPalette.Light, CARD), (QPalette.Midlight, CARD_2),
        (QPalette.Mid, BORDER), (QPalette.Dark, MUTED),
        (QPalette.Shadow, TEXT),
    ):
        pal.setColor(role, QColor(color))
    app.setPalette(pal)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    apply_light_palette(app)
    app.setStyleSheet(QSS)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
