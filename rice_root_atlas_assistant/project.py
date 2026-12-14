import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .anatomy import calibration_midpoint
from .core import root_names
from . import shoot_points, shoot_brush
from .annotation_history import HISTORY, updated_history, validate_history
from .observations import append_event
from .stake import absence_from_marks


MANIFEST = "projet-racines.json"
ANNOTATION_FIELDS = (
    "background_noise", "tuteurs", "talles", "junction_slot", "racines",
    "anatomy_threshold", "anatomy_references", "shoot_transition", shoot_points.FIELD,
    "grain_surface", "stone_mask", "junction_mask", shoot_brush.FIELD,
    shoot_brush.JOINT_FIELD, shoot_brush.SEGMENTATION, "junction_tiller_map", "joint_region_map",
)


def apply_pending_refit(folder,state,volume):
    from .center_flow import root_id
    from .spline import fit_preview
    from .tiff_properties import DEFAULT_SETTINGS_UM
    from uuid import uuid4
    folder = Path(folder)
    request = folder/"recalcul-splines.json"
    if not request.is_file():
        return []
    ids = json.loads(request.read_text())
    roots = state["racines"]
    selected = [(i,r) for i,r in enumerate(roots) if root_id(r) in ids]
    if not selected and set(ids)=={r.get("refit_from") for r in roots if r.get("refit_from") in ids}:
        request.unlink()
        return []
    if len(selected)!=len(ids):
        raise ValueError("Recalculation cancelled: the requested roots have changed since the request.")
    updated = list(roots)
    for i,r in selected:
        line,info = fit_preview(r["raw_path"],*state.get("spline_settings_um",DEFAULT_SETTINGS_UM),
                                anchors=r.get("anchor_indices",()),volume=volume,shape=volume.shape)
        updated[i] = dict(r,path=line.tolist(),spline=info,refit_from=root_id(r))
        if not np.array_equal(line, r["path"]):
            updated[i].pop("anatomy", None)  # Section indices belong to the old path.
            updated[i].pop("review", None)
    os.link(folder/MANIFEST,folder/f"projet-racines.avant-splines-{uuid4().hex[:8]}.json")
    write_project(folder,dict(state,racines=updated))
    state["racines"] = updated
    request.unlink()
    names = root_names(updated, state.get("junction_slot"))
    return [names[i] for i,_ in selected]


def write_project(folder, state, *, create=False, annotation_modes=None):
    if shoot_brush.JOINT_FIELD in state:
        shoot_brush.validate(state[shoot_brush.JOINT_FIELD], state["shape"], joint=True)
    if shoot_brush.SEGMENTATION in state:
        shoot_brush.validate(state[shoot_brush.SEGMENTATION], state["shape"], segmentation=True)
    if shoot_brush.FIELD in state:
        shoot_brush.validate(state[shoot_brush.FIELD],state["shape"])
    if shoot_points.FIELD in state:
        shoot_points.validate_groups(state[shoot_points.FIELD], state.get("shape"))
    dest = Path(folder) / MANIFEST
    previous = None if create or not dest.is_file() else json.loads(dest.read_text(encoding="utf-8"))
    if previous is not None:
        history = updated_history(previous, state, annotation_modes or {})
        if history:
            state = dict(state, **{HISTORY: history})
    elif annotation_modes or create:
        history = updated_history({}, state, annotation_modes or {})
        if history:
            state = dict(state, **{HISTORY: {**history, **state.get(HISTORY, {})}})
    if HISTORY in state:
        validate_history(state[HISTORY])
    _write_json(dest, state, create=create)
    changes = []
    for field in ANNOTATION_FIELDS:
        default = [] if field in ("tuteurs", "talles", "racines") else None
        if (previous or {}).get(field, default) != state.get(field, default):
            changes.append(field)
    if previous is None or changes:
        action = "project_created" if previous is None else "annotations_saved"
        try:
            append_event(folder, action, fields=changes)
        except (OSError, ValueError):
            logging.getLogger(__name__).exception("Project saved, but its journal could not be updated: %s", folder)


def _write_json(dest, state, *, create=False):
    with NamedTemporaryFile(dir=dest.parent, mode="w", encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            if "ProjDirAtlasAssistant" in dest.parent.parts:
                os.fchmod(stream.fileno(), 0o660)
            json.dump(state, stream, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            if create:
                os.link(tmp, dest)
            else:
                os.replace(tmp, dest)
        finally:
            tmp.unlink(missing_ok=True)


def read_project(folder, *, preserve_legacy=False):
    data = json.loads((Path(folder)/MANIFEST).read_text(encoding="utf-8"))
    try:
        if HISTORY in data:
            validate_history(data[HISTORY])
        if (type(data["version"]) is not int or data["version"] not in (1, 2)
                or not isinstance(data["source"], str) or not data["source"]):
            raise ValueError("Format de projet inconnu.")
        shape = np.asarray(data["shape"])
        threshold = data.get("anatomy_threshold")
        if threshold is not None and (type(threshold) not in (float, int) or not np.isfinite(threshold)):
            raise ValueError("Seuil anatomique d’acquisition invalide.")
        if data.get("anatomy_references") is not None:
            calibration_midpoint(data["anatomy_references"])
            if threshold is None:
                raise ValueError("Anatomical references saved without a locked threshold.")
        noise = data.get("background_noise")
        if noise is not None and (not isinstance(noise, list) or len(noise) != 2 or
                any(type(v) not in (int, float) or not np.isfinite(v) for v in noise) or noise[1] < 0):
            raise ValueError("Invalid background noise calibration.")
        if shape.shape != (3,) or shape.dtype.kind not in "iu" or np.any(shape < 3):
            raise ValueError("Dimensions du projet invalides.")
        def valid_stake_ranges(ranges):
            return (isinstance(ranges, list) and all(
                    isinstance(span, list) and len(span) == 2 and all(type(z) is int for z in span)
                    and 0 <= span[0] <= span[1] < shape[0] for span in ranges)
                    and all(a[1] < b[0] for a, b in zip(ranges, ranges[1:])))

        for mask in data.get("tuteurs", []):
            absent = mask.get("absent_z", [])
            if not valid_stake_ranges(absent):
                raise ValueError("Invalid absent stake slice ranges.")
            if "absence_marks" in mask:
                marks = mask["absence_marks"]
                if not isinstance(marks, dict) or not valid_stake_ranges(marks.get("fixed")):
                    raise ValueError("Invalid stake absence marks.")
                missing, present = marks.get("missing"), marks.get("present")
                if any(not isinstance(points, list) or any(type(z) is not int or not 0 <= z < shape[0] for z in points)
                       or points != sorted(set(points)) for points in (missing, present)):
                    raise ValueError("Invalid stake presence or absence slices.")
                if (set(missing) & set(present)
                        or absence_from_marks(int(shape[0]), missing, present, marks["fixed"]) != absent):
                    raise ValueError("Stake absence marks do not match the saved exclusion ranges.")
            pitch = mask.get("voxel_um")
            if pitch is not None and (type(pitch) not in (int, float) or not np.isfinite(pitch) or pitch <= 0):
                raise ValueError("Invalid stake voxel size.")
            nodes = np.asarray(mask["nodes"], dtype=float)
            axes = np.asarray(mask["axes"], dtype=float)
            radii = np.asarray(mask["radii"], dtype=float)
            if (nodes.ndim != 2 or nodes.shape[1] != 3 or not len(nodes) or
                    not np.isfinite(nodes).all() or np.any(np.diff(nodes[:,0]) <= 0) or
                    np.any(nodes[:,0] < 0) or np.any(nodes[:,0] >= shape[0]) or
                    radii.shape != (2,) or not np.isfinite(radii).all() or min(radii) <= 0 or
                    axes.shape != (2,2) or not np.allclose(axes.T@axes,np.eye(2))):
                raise ValueError("Invalid stake-mask geometry.")
            if "ellipses" in mask:
                ellipses = mask["ellipses"]
                auto = mask.get("origin") == "wizard"
                if (not isinstance(ellipses, list) or len(ellipses) != len(nodes)
                        or len(nodes) < 2 or (not auto and len(nodes) != 2)):
                    raise ValueError("Ellipses du tuteur invalides.")
                for ellipse, node in zip(ellipses, nodes):
                    axes = np.asarray(ellipse["axes"], dtype=float)
                    radii = np.asarray(ellipse["radii"], dtype=float)
                    if (ellipse["z"] != node[0] or radii.shape != (2,) or
                            not np.isfinite(radii).all() or min(radii) <= 0 or
                            axes.shape != (2,2) or not np.isfinite(axes).all() or
                            not np.allclose(axes.T@axes, np.eye(2))):
                        raise ValueError("Ellipses du tuteur invalides.")

        def points(value, single=False):
            a = np.asarray(value, dtype=float)
            if single:
                if a.shape != (3,):
                    raise ValueError("Point 3D invalide.")
            elif a.ndim != 2 or a.shape[1] != 3 or len(a) < 2:
                raise ValueError("Trajet 3D invalide.")
            if not np.isfinite(a).all() or np.any(a < 0) or np.any(a > shape-1):
                raise ValueError("Point hors volume.")

        for p in data["talles"]:
            points(p, single=True)
        slot = data.get("junction_slot")
        if slot is not None and (type(slot) is not int or not 1 <= slot <= len(data["talles"])):
            raise ValueError("Invalid root-shoot junction slot.")
        if data.get("shoot_transition") is not None:
            from .shoot_transition import validate_annotation
            validate_annotation(data["shoot_transition"], shape)
        if shoot_points.FIELD in data:
            shoot_points.validate_groups(data[shoot_points.FIELD], shape)
        if shoot_brush.FIELD in data:
            shoot_brush.validate(data[shoot_brush.FIELD],shape)
        if shoot_brush.JOINT_FIELD in data:
            shoot_brush.validate(data[shoot_brush.JOINT_FIELD], shape, joint=True)
        if shoot_brush.SEGMENTATION in data:
            shoot_brush.validate(data[shoot_brush.SEGMENTATION], shape, segmentation=True)
        if data.get("grain_surface") is not None:
            from .grain import validate_annotation as validate_grain
            validate_grain(data["grain_surface"], shape)
        if data.get("stone_mask") is not None:
            from .stones import validate_annotation as validate_stones
            validate_stones(data["stone_mask"], shape)
        if data.get("junction_mask") is not None:
            from .junction_mask import validate_annotation as validate_junction_mask
            validate_junction_mask(data["junction_mask"], shape)
        for p in data.get("points_en_attente", []):
            points(p, single=True)
        active = data.get("talle_active", 1 if data["talles"] else 0)
        if type(active) is not int or not (int(bool(data["talles"])) <= active <= len(data["talles"])):
            raise ValueError("Talle active inconnue.")
        roots = data["racines"]
        root_names(roots)
        centre = data.get("reseau_centre", {})
        if not isinstance(centre, dict) or not isinstance(centre.get("roots", []), list):
            raise ValueError("Invalid centerline network metadata.")
        for name in (centre.get("active"), centre.get("initial")):
            if name is not None and (not isinstance(name,str) or Path(name).name != name or not name.endswith(".pt")):
                raise ValueError("Invalid centerline checkpoint reference.")
        if not all(isinstance(key,str) and len(key)==64 and all(c in "0123456789abcdef" for c in key)
                   for key in centre.get("roots",[])):
            raise ValueError("Empreinte des annotations d’apprentissage invalide.")
        draft = data["brouillon"]
        for r in roots + ([] if draft is None else [draft]):
            if not isinstance(r["talle"], int) or not 1 <= r["talle"] <= len(data["talles"]):
                raise ValueError("Talle inconnue.")
            if not isinstance(r["type"], str):
                raise ValueError("Type de racine invalide.")
            points(r["seed"], single=True)
            points(r["path"])
            if "distal_endpoint" in r:
                endpoint = r["distal_endpoint"]
                if (not isinstance(endpoint, dict) or endpoint.get("kind") not in ("cut", "probable_tip", "unknown")
                        or not isinstance(endpoint.get("reason"), str)):
                    raise ValueError("Invalid distal endpoint observation.")
                if endpoint["kind"] == "cut" and (
                    type(endpoint.get("axis")) is not int or endpoint["axis"] not in (0, 1, 2)
                    or type(endpoint.get("side")) is not int or endpoint["side"] not in (-1, 1)
                ):
                    raise ValueError("Invalid acquisition face for distal endpoint.")
            guess = r.get("tiller_guess")
            if guess is not None:
                if not isinstance(guess,dict) or guess.get("kind")!="estimated":
                    raise ValueError("Invalid estimated connection.")
                path = guess["path"]
                if not isinstance(path,list) or not path:
                    raise ValueError("Empty estimated connection.")
                for p in path:
                    points(p,single=True)
                if (not np.array_equal(path[0],r["seed"]) or
                        not np.array_equal(path[-1],data["talles"][r["talle"]-1]) or
                        type(guess["last_tracked"]) is not int or not 0<=guess["last_tracked"]<len(path)):
                    raise ValueError("Invalid estimated-connection endpoints or transition.")
            if "raw_path" in r:
                points(r["raw_path"])
        if not preserve_legacy:
            data.pop("reseau_departs", None)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Projet illisible : {exc}") from exc
    return data
