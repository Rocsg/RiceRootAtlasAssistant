"""Small starter library built from the two labelled transverse reference images."""
from pathlib import Path

import numpy as np


def starter_templates():
    with np.load(Path(__file__).with_name("stake_references.npz"), allow_pickle=False) as data:
        return [dict(material=name, radius_um=radius, patch=data[name])
                for name, radius in (("carbon", 2000.), ("bamboo", 2500.))]
