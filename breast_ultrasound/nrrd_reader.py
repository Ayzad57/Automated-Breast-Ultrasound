"""Minimal NRRD reader for the dataset's .nrrd files (no external deps)."""
import struct

import numpy as np


def read_nrrd(path):
    """Return (data ndarray, header dict). Supports raw-encoded .nrrd."""
    with open(path, "rb") as f:
        raw = f.read()
    sep = raw.find(b"\n\n")
    if sep < 0:
        sep = raw.find(b"\r\n\r\n")
        eol = 4
    else:
        eol = 2
    header_bytes = raw[:sep]
    data_bytes = raw[sep + eol:]

    header = {}
    for line in header_bytes.decode("ascii", errors="replace").splitlines():
        if ":" not in line or line.startswith("#"):
            continue
        k, v = line.split(":", 1)
        header[k.strip()] = v.strip()

    fields = [f.strip() for f in header.get("sizes", "").split()]
    sizes = [int(x) for x in fields]
    space_dirs = header.get("space directions", "")
    dtype_map = {
        "int8": np.int8, "uchar": np.uint8, "unsigned char": np.uint8,
        "uint8": np.uint8, "int16": np.int16, "short": np.int16,
        "uint16": np.uint16, "ushort": np.uint16, "int32": np.int32,
        "int": np.int32, "uint32": np.uint32, "uint": np.uint32,
        "float32": np.float32, "float": np.float32, "double": np.float64,
        "float64": np.float64,
    }
    np_dtype = dtype_map[header.get("type", "uint8")]
    encoding = header.get("encoding", "raw")
    if encoding == "gzip":
        import gzip
        data_bytes = gzip.decompress(data_bytes)
    elif encoding != "raw":
        raise ValueError(f"Unsupported NRRD encoding: {encoding}")
    n_dims = len(sizes)

    # dimension order: fastest-varying last for column-major ('legacy'/detected)
    order = header.get("space", "left-posterior-superior")
    data = np.frombuffer(data_bytes, dtype=np_dtype, count=int(np.prod(sizes)))
    if header.get("endian", "little") == "little":
        data = data.astype("<" + np_dtype().dtype.str[1:], copy=False)
    kind = header.get("kinds", "")
    # NRRD stores fastest-varying axis first in memory; numpy wants it last
    if n_dims == 3:
        data = data.reshape((sizes[2], sizes[1], sizes[0]))  # slow-to-fast -> z,y,x fine
    elif n_dims == 2:
        data = data.reshape((sizes[1], sizes[0]))
    else:
        data = data.reshape(tuple(reversed(sizes)))
    return data, header


if __name__ == "__main__":
    d, h = read_nrrd(r"spaced\test\Test_Images\DATA_130.nrrd")
    print("shape:", d.shape, "dtype:", d.dtype, "min:", d.min(), "max:", d.max())
    print("sizes header:", h.get("sizes"), "space:", h.get("space"), "kinds:", h.get("kinds"))
