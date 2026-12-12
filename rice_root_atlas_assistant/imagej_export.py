"""Export an independent, calibrated ImageJ grayscale volume, never edit raw data."""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import tifffile

from .tiff_properties import voxel_size_um


def export_imagej(source, destination):
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    sizes = voxel_size_um(source)
    if len(sizes) != 3:
        raise ValueError("A complete and unambiguous XYZ calibration is required.")
    with tifffile.TiffFile(source) as tif:
        s = tif.series[0]
        if (len(tif.series) != 1 or s.axes not in ("ZYX", "QYX", "IYX") or s.is_multifile
                or s.dtype.name not in ("uint8", "uint16", "int16", "float32")):
            raise ValueError("Expected one grayscale volume with an ImageJ-compatible pixel type.")
        try:
            data = tifffile.memmap(source, mode="r")
        except ValueError:
            if len(s.pages) != s.shape[0] or s.pages[0].shape != s.shape[1:]:
                raise ValueError("Cannot stream this TIFF layout one slice at a time.") from None
            data = (page.asarray() for page in s.pages)
        with NamedTemporaryFile(dir=destination.parent, suffix=".tif") as tmp:
            tifffile.imwrite(tmp.name, data, shape=s.shape, dtype=s.dtype, imagej=True,
                             photometric="minisblack", resolution=(1/sizes["x"], 1/sizes["y"]),
                             metadata={"axes": "ZYX", "unit": "um", "spacing": sizes["z"]})
            os.fchmod(tmp.fileno(), 0o660)
            os.fsync(tmp.fileno())
            os.link(tmp.name, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        export_imagej(args.source, args.destination)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Export failed: {exc}\n")
