"""Frozen real-texture challenges with exact inverse image warps and forward ID truth."""
import argparse
from dataclasses import fields
from pathlib import Path
import time

import cv2
import numpy as np

from src.tracking.material_patch_tracker import MaterialPatchConfig, MaterialPatchTracker
from src.workflows.vision_source import Trial, read_json, write_json, digest

SCENES = ("rigid", "nonlinear", "occlusion")


class Challenge:
    """Two successive shears have an analytic inverse even at the largest deformation."""
    def __init__(self, trial, per_zone):
        frame, labels = trial.initial()
        self.ix = trial.cohort(per_zone)
        self.ids = trial.ids[self.ix]
        self.regions = trial.region[self.ix]
        self.seed = trial.seed[self.ix]
        self.center = trial.center
        # Preserve the native pixel pitch. Bound the rendering domain, with a tracking halo.
        lo = np.maximum(np.floor(self.seed.min(axis=0) - [60, 65]).astype(int), 0)
        hi = np.minimum(np.ceil(self.seed.max(axis=0) + [60, 65]).astype(int), frame.shape[::-1])
        self.origin = lo.astype(np.float32)
        self.p = self.seed - self.origin
        self.c = self.center - self.origin
        ys, xs = slice(lo[1], hi[1]), slice(lo[0], hi[0])
        self.texture = frame[ys, xs]
        self.material = (labels[ys, xs] == 1).astype(np.uint8)
        self.grid = trial.grid.mask()[ys, xs]
        sy, sx = np.where(labels == 2)
        self.tip = np.array([np.median(sx[sy >= sy.max()-2]), sy.max()]) - self.origin
        # Include the imaged upper shaft above the semantic timestamp exclusion.
        self.blade = np.pad((labels[min(sy):max(sy)+1, min(sx):max(sx)+1] == 2).astype(np.uint8),
                            ((90, 0), (0, 0)), mode="edge")
        self.blade_tex = np.pad(frame[min(sy):max(sy)+1, min(sx):max(sx)+1], ((90, 0), (0, 0)), mode="edge")
        self.blade_x = min(sx) - lo[0]
        self.blade_y = min(sy) - lo[1] - 90
        self.y, self.x = np.indices(self.texture.shape, dtype=np.float32)

    def frame(self, scene, index, count):
        t = index / (count-1)
        a = .5 - .5*np.cos(2*np.pi*t)
        mov = (7.25*a, -4.6*a)
        if scene == "rigid":
            mx, my = self.x-mov[0], self.y-mov[1]
            truth = self.p + mov
        else:
            def u(y):
                return 24*a*np.exp(-((y-self.c[1])/55)**2) + mov[0]

            def v(x):
                return 28*a*np.exp(-((x-self.c[0])/54)**2) + mov[1]

            my = self.y - v(self.x)
            mx = self.x - u(my)
            tx = self.p[:, 0] + u(self.p[:, 1])
            truth = np.column_stack((tx, self.p[:, 1] + v(tx)))
        remap = lambda arr, mode: cv2.remap(arr, mx.astype(np.float32), my.astype(np.float32), mode,
                                            borderMode=cv2.BORDER_REPLICATE)
        img = remap(self.texture, cv2.INTER_CUBIC)
        material = remap(self.material, cv2.INTER_NEAREST).astype(bool)
        blade = np.zeros(img.shape, np.uint8)
        glare = np.zeros_like(blade)
        if scene == "occlusion":
            # Rigid native-scale measured silhouette, plus a transient specular band and an attenuation field.
            transform = np.float32([[1, 0, self.blade_x + 14*a], [0, 1, self.blade_y + 165*a]])
            size = img.shape[::-1]
            blade = cv2.warpAffine(self.blade, transform, size, flags=cv2.INTER_NEAREST)
            body = cv2.warpAffine(self.blade_tex, transform, size)
            bx, by = self.tip + [14*a, 165*a]
            shadow = 1 - .78*a*np.exp(-((self.x-bx-11)/23)**2 - ((self.y-by+17)/44)**2)
            img = (img*shadow).astype(np.uint8)
            if a > .28:
                glare = ((np.abs(self.x-bx+13) < 3) & (np.abs(self.y-by+5) < 16) & material).astype(np.uint8)
                img[glare > 0] = 255
            img[blade > 0] = body[blade > 0]
        # The segmentation undercalls the visible contour by one native pixel. Identical input to both trackers.
        supplied_blade = cv2.erode(blade, np.ones((3, 3), np.uint8)).astype(bool)
        observations = material & ~supplied_blade & ~self.grid
        xy = np.rint(truth).astype(int)
        blocked = blade[xy[:, 1], xy[:, 0]] > 0
        shiny = glare[xy[:, 1], xy[:, 0]] > 0
        return img, observations, supplied_blade, truth.astype(np.float32), blocked, shiny


def run(args):
    cv2.setNumThreads(2)
    trial = Trial(args.archive, args.case)
    gen = Challenge(trial, args.per_zone)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(case=args.case, source_sha256=trial.manifest["output_sha256"], normalized_sha256=digest(trial.norm),
                ids=gen.ids.tolist(), rigid_frames=args.rigid_frames, other_frames=args.frames,
                crop_origin=gen.origin.tolist(), conditional_mm_per_px=trial.mm,
                protocol_sha256=digest(Path(__file__)), acquisition_hz=200, per_zone=args.per_zone)
    protocol = out / "protocol.json"
    if protocol.exists() and read_json(protocol) != spec:
        raise ValueError("Qualification protocol changed; use a fresh directory")
    write_json(protocol, spec)
    saved = read_json(trial.track / "material_independent.json")["config"]
    cfg = MaterialPatchConfig(**{f.name:saved[f.name] for f in fields(MaterialPatchConfig) if f.name in saved})
    for scene in SCENES:
        file = out / f"{args.method}_{scene}.npz"
        if file.exists():
            raise FileExistsError(file)
        count = args.rigid_frames if scene == "rigid" else args.frames
        values = {k:[] for k in ("truth", "positions", "valid", "fb", "blocked", "glare", "seconds", "status")}
        for i in range(count):
            img, mat, blade, truth, blocked, shiny = gen.frame(scene, i, count)
            start = time.perf_counter()
            if i == 0:
                if args.method == "legacy":
                    engine = MaterialPatchTracker(img, mat, gen.p, config=cfg, blade_mask=blade)
                else:
                    from src.tracking.qualified_flow import QualifiedFlow, QualityConfig
                    engine = QualifiedFlow(img, mat, gen.p, blade,QualityConfig(blade_margin_px=args.blade_margin_px))
                pos = gen.p.copy()
                xy = np.rint(pos).astype(int)
                valid = mat[xy[:, 1], xy[:, 0]] if args.method == "legacy" else engine.initial_valid
                fb = np.full(len(pos), np.nan)
                status = np.where(valid, 1, 0)
            elif args.method == "legacy":
                r = engine.step(img, mat, blade_mask=blade)
                pos, fb = r["positions"], r["cycle_error"]
                valid = r["supported"] & ~r["inferred"] & ~r["ambiguous"] & ~r["blade_occluded"]
                status = np.select([valid, r["blade_occluded"]], [1, 2], 3)
            else:
                r = engine.step(img, mat, blade)
                pos, fb, status = r["positions"], r["fb"], r["status"]
                valid = status == 1
            elapsed = time.perf_counter()-start
            for k,v in zip(values,(truth, pos.copy(), valid, fb, blocked, shiny, elapsed, status)):
                values[k].append(v)
        np.savez_compressed(file, **{k:np.asarray(v) for k,v in values.items()},
                            point_ids=gen.ids, region=gen.regions, frame_id=np.arange(count))
        print(scene, count, "tracker_seconds", round(sum(values["seconds"]),2), flush=True)
    if args.method=="qualified":
        write_json(out/"qualified_config.json",dict(blade_margin_px=args.blade_margin_px))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--case", default="1014n33a1")
    parser.add_argument("--method", choices=["legacy","qualified"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-zone", type=int, default=12)
    parser.add_argument("--frames", type=int, default=121)
    parser.add_argument("--blade-margin-px", type=int, default=4)
    parser.add_argument("--rigid-frames", type=int, default=1001)
    run(parser.parse_args())
