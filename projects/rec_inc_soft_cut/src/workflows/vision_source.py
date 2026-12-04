"""Immutable 1014 archive and native-coordinate experiment interface."""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
from src.tracking.fixed_grid import FixedGridProcessor, grid_0915_config


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


class Trial:
    def __init__(self, root, case):
        base = Path(root).resolve()
        self.case = case
        movie = base / "data/videos/20261014" / case
        self.movie = movie.with_suffix(".mp4")
        self.import_path = movie.with_suffix(".json")
        self.manifest = read_json(self.import_path)
        self.map_path = movie.with_name(case + "_alignment.npz")
        alignment = load_arrays(self.map_path)
        self.source = alignment["source_indices"].astype(np.int64)
        if not np.array_equal(alignment["frame_indices"], np.arange(len(self.source))) or np.any(np.diff(self.source) <= 0):
            raise ValueError("Invalid imported source frame map")
        if digest(self.movie) != self.manifest["output_sha256"]:
            raise ValueError("Stored source video fingerprint mismatch")
        self.track = base / "results/20261014_1005_1014_batch/tracks" / case
        self.masks = self.track / "segmentation" / case / "semantic_masks"
        self.norm = self.track / "normalized_lossless.mkv"
        self.old = base / "results/20261024_n_group_first_1mm" / case
        self.metadata = read_json(self.old / "metadata.json")
        self.contact = int(self.metadata["source_first_frame"])
        self.mm = self.metadata["scale_um_per_px"] / 1000
        self.fps = float(self.metadata["time"]["acquisition_fps_from_header"])
        if self.fps != 200:
            raise ValueError("Unexpected acquisition clock")
        q = load_arrays(self.track / "queries.npz")
        self.seed = q["seed_points"].astype(np.float32)
        self.ids, self.layer, self.station = q["point_ids"], q["depth_layer"], q["surface_station"]
        ref = load_arrays(self.track / "original_surface_reference.npz")
        self.tangent = ref["tangent"]
        self.center = ref["boundary_xy"][np.argmin(abs(ref["surface_s_px"] - ref["contact_s_px"]))]
        delta = self.seed - self.center
        self.address = delta @ self.tangent
        radius = np.linalg.norm(delta, axis=1) * self.mm
        self.region = np.select([radius <= .25, (radius <= 1) & (self.address < 0), radius <= 1, radius <= 2],
                                [0, 1, 2, 3], default=-1).astype(np.int8)
        self.grid = FixedGridProcessor(grid_0915_config())

    def labels(self, index):
        path = self.masks / f"f{index:06d}.png"
        return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None

    def initial(self):
        cap = cv2.VideoCapture(str(self.norm))
        ok, frame = cap.read()
        cap.release()
        if not ok or self.labels(0) is None:
            raise ValueError("Missing native initial texture or semantic labels")
        return gray(frame), self.labels(0)

    def cohort(self, per_zone):
        # Stable subsampling in original ID order includes the original surface and volume grid.
        take = []
        for zone in range(4):
            ix = np.flatnonzero(self.region == zone)
            ix = ix[np.argsort(self.ids[ix])]
            if not len(ix):
                raise ValueError(f"Empty reference region {zone}")
            take.extend(ix[np.linspace(0, len(ix)-1, min(per_zone, len(ix)), dtype=int)])
        return np.asarray(take, dtype=int)


ZONES = ("center", "middle_left", "middle_right", "far")
