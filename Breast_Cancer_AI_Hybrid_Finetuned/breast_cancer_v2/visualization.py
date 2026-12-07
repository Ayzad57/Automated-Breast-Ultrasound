"""Draw image-only axial views of Training 2 predictions."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def show_slice(array, *, title, z=None, cmap="gray", ax=None):
    """Display an axial array in voxel coordinates."""
    if ax is None:
        _, ax = plt.subplots()
    z = array.shape[0] // 2 if z is None else z
    ax.imshow(array[z], cmap=cmap)
    ax.set_title(f"{title} (z={z})")
    ax.set_xlabel("x voxel")
    ax.set_ylabel("y voxel")
    return ax


def draw_box(ax, box, z):
    """Outline the inclusive voxel bounds when the slice intersects the box."""
    if box is not None:
        x0, x1, y0, y1, z0, z1 = box
        if z0 <= z <= z1:
            ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1,
                                   fill=False, edgecolor="cyan", linewidth=1.5))


def show_prediction(raw_image, prediction, *, save=None):
    """Show the source slice, cleaned mask and predicted box in one figure."""
    meta = prediction.metadata
    box = meta["bounding_box"]
    z = raw_image.shape[0] // 2 if box is None else (box[4] + box[5]) // 2
    fig, (source_ax, overlay_ax) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    show_slice(raw_image, title="Ultrasound", z=z, ax=source_ax)
    show_slice(raw_image, title="Mask and predicted box", z=z, ax=overlay_ax)
    overlay = np.ma.masked_equal(prediction.mask[z], 0)
    overlay_ax.imshow(overlay, cmap="autumn", vmin=0, vmax=1, alpha=0.45)
    draw_box(overlay_ax, box, z)
    title = meta["message"] if box is None else f"{meta['label']} ({meta['confidence']:.1%})"
    fig.suptitle(title)
    if save is not None:
        try:
            fig.savefig(save, dpi=140)
        finally:
            plt.close(fig)
    return fig
