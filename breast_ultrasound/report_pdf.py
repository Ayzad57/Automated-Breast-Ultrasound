"""Build the Automated Breast Ultrasound Analysis Report PDF."""
from datetime import datetime

from PySide6.QtCore import Qt, QRectF, QMarginsF
from PySide6.QtGui import (
    QPdfWriter, QPageSize, QPageLayout, QPainter, QFont, QColor, QPen,
)

ROSE = QColor("#e0246f")
TEXT = QColor("#2b2436")
MUTED = QColor("#6d657a")
LINE = QColor("#e4dcec")
CARD = QColor("#f7f4f9")
WHITE = QColor("#ffffff")
VIEWER_BG = QColor("#15121d")


def write_analysis_pdf(path, *, case_name, source_path, volume_shape, analysis,
                       plane_images, generated_at=None):
    """Write a multi-page A4 PDF report. plane_images maps plane name to
    dict(unmasked=QPixmap, masked=QPixmap, slice=int, n=int)."""
    generated_at = generated_at or datetime.now()
    writer = QPdfWriter(path)
    writer.setResolution(150)
    layout = QPageLayout(
        QPageSize(QPageSize.A4),
        QPageLayout.Portrait,
        QMarginsF(16, 14, 16, 16),
        QPageLayout.Millimeter,
    )
    writer.setPageLayout(layout)
    writer.setTitle("Automated Breast Ultrasound Analysis Report")
    writer.setCreator("Automated Breast Ultrasound")

    painter = QPainter(writer)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)
    page = _Page(painter, writer)

    page.hero_title("Automated Breast Ultrasound Analysis Report")
    page.muted_line("Decision support only  ·  Confirm findings with a qualified radiologist")
    page.gap(10)

    page.section("Examination Information")
    shape = volume_shape or ("-", "-", "-")
    try:
        z, y, x = shape
        shape_txt = f"{x} × {y} × {z} voxels  (x · y · z)"
    except Exception:
        shape_txt = str(shape)
    page.kv_table([
        ("Case", case_name or "—"),
        ("Source file", source_path or "—"),
        ("Modality", "3D breast ultrasound (NRRD)"),
        ("Volume size", shape_txt),
        ("Analysis time", generated_at.strftime("%Y-%m-%d  %H:%M:%S")),
        ("Software", "Automated Breast Ultrasound"),
        ("AI pipeline", "Hybrid C  ·  3D U-Net segmentation + 3D ResNet-18 classification"),
    ])
    page.gap(12)

    page.section("AI Classification Results")
    pred = analysis.get("pred") or "No lesion detected"
    probs = analysis.get("probs") or {"Benign": 0.0, "Malignant": 0.0}
    conf = max(probs.values()) if probs else 0.0
    page.kv_table([
        ("Predicted class", pred),
        ("Confidence (selected class)", f"{int(round(conf * 100))}%"),
        ("Benign probability", f"{probs.get('Benign', 0.0) * 100:.1f}%"),
        ("Malignant probability", f"{probs.get('Malignant', 0.0) * 100:.1f}%"),
        ("Review status", "Needs radiologist review"),
    ])
    page.note("Softmax scores are model outputs, not calibrated diagnostic accuracy.")

    page.new_page()
    page.section("Ultrasound Images  ·  Unmasked and Masked")
    page.body("Orthogonal slices at the tumour centroid (or volume centre if none). "
              "Left: original ultrasound. Right: predicted tumour outline in red.")
    page.gap(6)
    _draw_image_grid(page, plane_images)

    page.new_page()
    page.section("Tumour Detection Findings")
    box = analysis.get("box")
    box_size = analysis.get("box_size")
    if box:
        box_txt = (f"x {box[0]}–{box[1]}   y {box[2]}–{box[3]}   z {box[4]}–{box[5]}  "
                   f"(inclusive voxel bounds)")
    else:
        box_txt = "None — no valid tumour region"
    if box_size:
        size_txt = f"{box_size[0]} × {box_size[1]} × {box_size[2]}  (x · y · z voxels)"
    else:
        size_txt = "—"
    slices = analysis.get("slices") or {}
    if slices:
        slice_txt = (f"axial {slices.get('axial', '—')}   "
                     f"coronal {slices.get('coronal', '—')}   "
                     f"sagittal {slices.get('sagittal', '—')}")
    else:
        slice_txt = "—"
    page.kv_table([
        ("Lesion detected", "Yes" if analysis.get("pred") else "No"),
        ("Tumour voxels", f"{analysis.get('voxels', 0):,}"),
        ("Bounding box", box_txt),
        ("Box size", size_txt),
        ("Displayed slices", slice_txt),
        ("False-positive regions removed", str(analysis.get("pp_removed", "—"))),
    ])
    page.gap(6)
    page.subhead("Summary")
    page.body(analysis.get("findings") or "No findings recorded.")
    page.gap(16)

    page.section("Radiologist Review")
    page.body("Complete this section after reviewing the images and AI output. "
              "The AI result is not a diagnosis and must not be used alone for "
              "treatment decisions. A no-detection result does not rule out disease.")
    page.gap(8)
    page.subhead("Agreement with AI")
    page.check_row(["Agree", "Disagree", "Indeterminate"])
    page.gap(10)
    page.subhead("Impression")
    page.write_lines(4)
    page.gap(8)
    page.subhead("Recommendation")
    page.write_lines(3)
    page.gap(12)
    page.subhead("Sign-off")
    page.kv_table([
        ("Radiologist name", ""),
        ("Signature", ""),
        ("Date", ""),
    ], blanks=True)
    page.footer_disclaimer()
    painter.end()


class _Page:
    def __init__(self, painter, writer):
        self.p = painter
        self.w = writer
        self.y = 0
        self.page_no = 1
        self.width = painter.device().width()
        self.height = painter.device().height()
        self.s = max(1.0, painter.device().logicalDpiY() / 72.0)
        self._header()

    def u(self, n):
        return n * self.s

    def _header(self):
        self.p.fillRect(QRectF(0, 0, self.width, self.height), WHITE)
        self.p.fillRect(QRectF(0, 0, self.width, self.u(6)), ROSE)
        self.y = self.u(20)
        if self.page_no > 1:
            self.p.setPen(MUTED)
            self.p.setFont(_font(8, False))
            self.p.drawText(QRectF(0, self.u(10), self.width, self.u(14)),
                            Qt.AlignRight, f"Page {self.page_no}")

    def new_page(self):
        self.w.newPage()
        self.page_no += 1
        self.width = self.p.device().width()
        self.height = self.p.device().height()
        self._header()

    def ensure(self, h):
        if self.y + h > self.height - self.u(36):
            self.new_page()

    def gap(self, h):
        self.y += self.u(h)

    def hero_title(self, text):
        self.p.setPen(TEXT)
        self.p.setFont(_font(18, True))
        rect = QRectF(0, self.y, self.width, self.u(52))
        br = self.p.boundingRect(rect, Qt.TextWordWrap, text)
        self.p.drawText(rect, Qt.TextWordWrap, text)
        self.y += br.height() + self.u(4)

    def muted_line(self, text):
        self.p.setPen(MUTED)
        self.p.setFont(_font(8, False))
        self.p.drawText(QRectF(0, self.y, self.width, self.u(16)), Qt.AlignLeft, text)
        self.y += self.u(18)
        self.p.setPen(QPen(LINE, max(1, self.u(1))))
        self.p.drawLine(0, self.y, self.width, self.y)
        self.y += self.u(10)

    def section(self, title):
        self.ensure(self.u(36))
        self.p.setPen(ROSE)
        self.p.setFont(_font(11, True))
        self.p.drawText(QRectF(0, self.y, self.width, self.u(20)), Qt.AlignLeft, title.upper())
        self.y += self.u(18)
        self.p.setPen(QPen(ROSE, max(2, self.u(2))))
        self.p.drawLine(0, self.y, self.u(72), self.y)
        self.p.setPen(QPen(LINE, max(1, self.u(1))))
        self.p.drawLine(self.u(76), self.y, self.width, self.y)
        self.y += self.u(12)

    def subhead(self, title):
        self.ensure(self.u(24))
        self.p.setPen(TEXT)
        self.p.setFont(_font(10, True))
        self.p.drawText(QRectF(0, self.y, self.width, self.u(16)), Qt.AlignLeft, title)
        self.y += self.u(20)

    def body(self, text):
        self.p.setPen(TEXT)
        self.p.setFont(_font(9, False))
        rect = QRectF(0, self.y, self.width, self.u(400))
        br = self.p.boundingRect(rect, Qt.TextWordWrap, text)
        self.ensure(br.height() + self.u(4))
        self.p.drawText(QRectF(0, self.y, self.width, br.height() + self.u(4)),
                        Qt.TextWordWrap, text)
        self.y += br.height() + self.u(6)

    def note(self, text):
        self.p.setPen(MUTED)
        self.p.setFont(_font(8, False))
        rect = QRectF(0, self.y, self.width, self.u(40))
        br = self.p.boundingRect(rect, Qt.TextWordWrap, text)
        self.p.drawText(rect, Qt.TextWordWrap, text)
        self.y += br.height() + self.u(6)

    def kv_table(self, rows, blanks=False):
        row_h = self.u(28 if blanks else 22)
        label_w = self.width * 0.34
        pad = self.u(8)
        for key, val in rows:
            self.ensure(row_h + self.u(2))
            bg = QRectF(0, self.y, self.width, row_h)
            self.p.fillRect(bg, CARD)
            self.p.setPen(MUTED)
            self.p.setFont(_font(8, True))
            self.p.drawText(QRectF(pad, self.y, label_w - pad * 1.5, row_h),
                            Qt.AlignVCenter | Qt.AlignLeft, key)
            self.p.setPen(TEXT)
            self.p.setFont(_font(8, False))
            if blanks:
                self.p.setPen(QPen(LINE, max(1, self.u(1))))
                yline = self.y + row_h - self.u(6)
                self.p.drawLine(label_w, yline, self.width - pad, yline)
            else:
                self.p.drawText(QRectF(label_w, self.y, self.width - label_w - pad, row_h),
                                Qt.AlignVCenter | Qt.AlignLeft | Qt.TextWordWrap, str(val))
            self.y += row_h + self.u(3)

    def check_row(self, labels):
        self.ensure(self.u(28))
        box = self.u(11)
        col_w = self.width / max(1, len(labels))
        self.p.setFont(_font(9, False))
        for i, lab in enumerate(labels):
            x = i * col_w
            self.p.setPen(QPen(TEXT, max(1.2, self.u(1.2))))
            self.p.setBrush(WHITE)
            self.p.drawRect(x, self.y, box, box)
            self.p.setPen(TEXT)
            self.p.drawText(QRectF(x + box + self.u(6), self.y - self.u(2),
                                   col_w - box - self.u(10), self.u(16)),
                            Qt.AlignVCenter | Qt.AlignLeft, lab)
        self.y += self.u(26)

    def write_lines(self, n):
        for _ in range(n):
            self.ensure(self.u(22))
            self.p.setPen(QPen(LINE, max(1, self.u(1))))
            self.p.drawLine(0, self.y + self.u(16), self.width, self.y + self.u(16))
            self.y += self.u(20)

    def footer_disclaimer(self):
        y = self.height - self.u(22)
        self.p.setPen(QPen(LINE, max(1, self.u(1))))
        self.p.drawLine(0, y - self.u(6), self.width, y - self.u(6))
        self.p.setPen(MUTED)
        self.p.setFont(_font(7, False))
        self.p.drawText(QRectF(0, y - self.u(4), self.width, self.u(20)),
                        Qt.AlignLeft | Qt.TextWordWrap,
                        "Research / competition prototype. Not clinically validated. "
                        "Not for diagnostic or treatment decisions.")


def _font(pt, bold):
    f = QFont("Segoe UI")
    if not f.exactMatch():
        f = QFont("Arial")
    f.setPointSize(pt)
    f.setBold(bold)
    return f


def _draw_image_grid(page, plane_images):
    planes = [("axial", "Axial"), ("coronal", "Coronal"), ("sagittal", "Sagittal")]
    gap = page.u(10)
    col_w = (page.width - gap) / 2
    caption_h = page.u(16)
    row_gap = page.u(8)
    usable = page.height - page.y - page.u(40)
    img_h = max(page.u(110), (usable / 3) - caption_h - row_gap)

    for key, title in planes:
        info = (plane_images or {}).get(key) or {}
        slice_n = info.get("slice")
        n = info.get("n")
        caption = title
        if slice_n is not None and n:
            caption += f"   ·   slice {slice_n} / {n}"
        page.p.setPen(TEXT)
        page.p.setFont(_font(9, True))
        page.p.drawText(QRectF(0, page.y, page.width, caption_h), Qt.AlignLeft, caption)
        page.y += caption_h

        left = QRectF(0, page.y, col_w, img_h)
        right = QRectF(col_w + gap, page.y, col_w, img_h)
        _draw_scan(page, left, info.get("unmasked"), "Unmasked")
        _draw_scan(page, right, info.get("masked"), "Masked")
        page.y += img_h + row_gap


def _draw_scan(page, rect, pixmap, label):
    painter = page.p
    painter.fillRect(rect, VIEWER_BG)
    painter.setPen(QPen(LINE, max(1, page.u(1))))
    painter.drawRect(rect)
    label_h = page.u(16)
    inner = rect.adjusted(page.u(4), label_h, -page.u(4), -page.u(4))
    if pixmap and not pixmap.isNull():
        scaled = pixmap.scaled(inner.size().toSize(), Qt.KeepAspectRatio,
                               Qt.SmoothTransformation)
        x = inner.x() + (inner.width() - scaled.width()) / 2
        y = inner.y() + (inner.height() - scaled.height()) / 2
        painter.drawPixmap(int(x), int(y), scaled)
    else:
        painter.setPen(MUTED)
        painter.setFont(_font(8, False))
        painter.drawText(inner, Qt.AlignCenter, "No image")
    painter.setPen(QColor("#f3eef7"))
    painter.setFont(_font(7, True))
    painter.drawText(QRectF(rect.x(), rect.y() + page.u(2), rect.width(), label_h),
                     Qt.AlignCenter, label.upper())
