"""Export an aligned XY stack comparing grain labels, heatmaps and wizard output."""
import argparse
import csv
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from scipy.ndimage import affine_transform, binary_erosion
import tifffile

from . import neural_tracker as net
from .grain_inference import load_predictor, model_path, scan_heatmap, surface_proposal
from .grain_training import (PATCH, PITCH_UM, acquisitions, mesh_mask, patch_origin, prepare)


def overlap(predicted, reference, valid):
    p, r = predicted & valid, reference & valid
    intersection = np.count_nonzero(p & r)
    return {
        "dice": 2*intersection/max(1, np.count_nonzero(p)+np.count_nonzero(r)),
        "volume_ratio": np.count_nonzero(p)/max(1, np.count_nonzero(r)),
        "recall": intersection/max(1, np.count_nonzero(r)),
    }


def write_target_review(path, image, target, reference, valid):
    """Write side-by-side XY slices without displaying the soft target halo."""
    if not np.array_equal(target >= .5, reference):
        raise ValueError("The target at 0.5 does not match the rasterized grain mesh.")
    gray = np.rint(255*np.clip(image, 0, 1)).astype(np.uint8)
    review = np.repeat(gray[..., None], 3, axis=-1)
    edge = reference & ~binary_erosion(reference, structure=np.ones((1, 3, 3)))
    review[edge & valid] = (0, 255, 255)
    review[edge & ~valid] = (255, 190, 0)
    side_by_side = np.concatenate((np.repeat(gray[..., None], 3, axis=-1), review), axis=2)
    tifffile.imwrite(path, side_by_side, imagej=True, photometric="rgb",
                     resolution=(1/PITCH_UM, 1/PITCH_UM),
                     metadata={"axes": "ZYXS", "spacing": PITCH_UM, "unit": "um"})


def export_scan(source, state, scorer, destination):
    ann = state["grain_surface"]
    t0, pitch = ann["t0_zyx"], ann["voxel_um"]
    step = PITCH_UM/pitch
    origin = patch_origin(np.asarray(ann["vertices_zyx"]), step, PATCH)
    image, target, valid, vertices = prepare(source, state, None, lambda: None)
    centered = scorer(image)
    try:
        volume = tifffile.memmap(source, mode="r")
    except ValueError:
        volume = tifffile.imread(source, out="memmap")
    heat, lo, hi = scan_heatmap(volume, t0, pitch, state.get("tuteurs", []),
                                state.get("background_noise"), scorer,
                                check=lambda: None, advance=lambda _: None, progress=print)
    proposal = surface_proposal(heat, lo, hi, volume.shape, t0, pitch)
    tiled = affine_transform(heat, np.eye(3), offset=(origin-lo)/step,
                             output_shape=image.shape, order=1, cval=np.nan, prefilter=False)
    reference = mesh_mask(vertices, np.asarray(ann["faces"]), PATCH)
    result = np.zeros_like(reference)
    data = {"proposal": proposal is not None, "centre_error_mm": None}
    if proposal is not None:
        record, _ = proposal
        data["centre_error_mm"] = np.linalg.norm(np.asarray(record["center_zyx"])-ann["center_zyx"])*pitch/1000
        result = mesh_mask((np.asarray(record["vertices_zyx"])-origin)/step,
                           np.asarray(record["faces"]), PATCH)
    for label, prediction, evaluated in (
            ("centered", centered >= .5, valid),
            ("tiled", tiled >= .5, valid & np.isfinite(tiled)),
            ("wizard", result, valid & np.isfinite(tiled))):
        data.update({f"{label}_{key}": value for key, value in overlap(prediction, reference, evaluated).items()})
    # One Z slider for all channels; the contour channel uses exact 2D outlines.
    contour = lambda mask: mask & ~binary_erosion(mask, structure=np.ones((1, 3, 3)))
    stack = np.stack((image, target, valid, centered, tiled, reference, result,
                      contour(reference), contour(result)), axis=1).astype(np.float32)
    labels = ["CT réseau", "Cible", "Supervision valide", "Heatmap centrée",
              "Heatmap balayée", "Masque validé", "Masque wizard", "Contour validé", "Contour wizard"]
    tifffile.imwrite(destination, stack, imagej=True, photometric="minisblack",
                     resolution=(1/PITCH_UM, 1/PITCH_UM),
                     metadata={"axes": "ZCYX", "spacing": PITCH_UM, "unit": "um",
                               "Labels": labels*PATCH})
    with tifffile.TiffFile(destination) as saved:
        if saved.series[0].shape != stack.shape or saved.series[0].axes != "ZCYX":
            raise ValueError(f"Unexpected diagnostic TIFF layout: {destination}")
    write_target_review(destination.with_name(destination.stem+"_contour_XY.tif"),
                        image, target, reference, valid)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("populations", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path.home()/"Data"/"Tests"/"Trash")
    parser.add_argument("--checkpoint", type=Path, default=model_path())
    args = parser.parse_args()
    records = list(acquisitions(args.populations, print, lambda: None))
    if not records:
        parser.error("No eligible grain annotations in the selected populations.")
    held = net._torch().load(args.checkpoint, weights_only=True, map_location="cpu").get("validation_plant")
    scorer = load_predictor(args.checkpoint)
    folder = Path(mkdtemp(prefix="diagnostic-grain-", dir=args.output))
    print(folder, flush=True)
    rows = []
    for i, (group, source, state) in enumerate(records, 1):
        filename = f"{i:02d}_{group[1]}_{source.stem}.tif"
        row = dict(file=filename, plant=group[1], held_out=bool(held and tuple(held) == group))
        row.update(export_scan(source, state, scorer, folder/filename))
        rows.append(row)
        print(row, flush=True)
    with (folder/"mesures.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
