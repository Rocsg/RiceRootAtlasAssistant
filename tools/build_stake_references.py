"""Build the bundled 97px reference patches: script fiber.png bamboo.png output.npz."""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter


def patch(path, center, radius):
    a = np.asarray(Image.open(path).convert("L"), dtype=float)
    step = 3 * radius / 97
    axis = (np.arange(97)-48)*step
    y, x = np.meshgrid(axis, axis, indexing="ij")
    cy, cx = center
    # Mirror only missing observations across the centre, not across the image edge.
    y = np.where((cy+y < 0) | (cy+y >= a.shape[0]), -y, y)
    x = np.where((cx+x < 0) | (cx+x >= a.shape[1]), -x, x)
    values = map_coordinates(gaussian_filter(a, step*.35), [cy+y, cx+x], order=1)
    # Do not teach the detector the position of the neighbouring plant.
    bg = np.median(a[:40, :80])
    return np.rint(np.where(np.hypot(y, x) <= radius*1.05, values, bg)).astype(np.uint8)


if __name__ == "__main__":
    fiber, bamboo, output = sys.argv[1:]
    np.savez_compressed(output, carbon=patch(fiber, (168., 414.), 85.),
                        bamboo=patch(bamboo, (396., 141.), 143.))
