"""Sparse manual leaf-transition observations in native acquisition coordinates.

Group IDs are local to this annotation, not indices into the project's T0/root
landmarks. Neither a boundary Z nor any tissue labels are inferred from them.
"""
from numbers import Integral

FIELD = "tiller_transition_points"


def validate_groups(groups, shape):
    if (shape is None or not hasattr(shape, "__len__") or len(shape) != 3 or
            any(isinstance(n, bool) or not isinstance(n, Integral) or n < 3 for n in shape)):
        raise ValueError("Invalid acquisition shape for tiller transition points.")
    if not isinstance(groups, list):
        raise ValueError("Expected a list of tiller transition groups.")
    ids = set()
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"tiller_id", "points_zyx"}:
            raise ValueError("Invalid tiller transition group.")
        number, points = group["tiller_id"], group["points_zyx"]
        if type(number) is not int or number < 1 or number in ids:
            raise ValueError("Tiller group IDs must be distinct positive integers.")
        ids.add(number)
        if not isinstance(points, list) or not points:
            raise ValueError("A saved tiller group needs at least one transition point.")
        seen = set()
        for point in points:
            if (not isinstance(point, list) or len(point) != 3 or
                    any(type(v) is not int or not 0 <= v < n for v, n in zip(point, shape))):
                raise ValueError("Invalid native ZYX tiller transition point.")
            if tuple(point) in seen:
                raise ValueError("Duplicate transition point in the same tiller group.")
            seen.add(tuple(point))
