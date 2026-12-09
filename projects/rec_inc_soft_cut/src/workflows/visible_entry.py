"""Estimate visible entry locations and conditional surface addresses in a loading replay."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from src.analysis.visible_entry_contact import entry_material_address, measured_skin, near_skin_path, surface_address
from src.analysis.visible_entry_geometry import OpticalBlade, visible_entry, RADIUS, TOP
from src.tracking.fixed_grid import FixedGridProcessor, grid_0915_config


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def read_labels(directory, index):
    def read(i):
        path = directory / f"{i:04d}.png"
        return cv2.imread(str(path),cv2.IMREAD_GRAYSCALE) if path.is_file() else None

    labels = read(index)
    if labels is not None:
        return labels
    left,right = read(index-1),read(index+1)
    if left is None or right is None:
        raise ValueError(f"Missing rubber/air/blade masks around sampled index {index}")
    return np.where((left==2)|(right==2),2,np.where((left==1)&(right==1),1,0)).astype(np.uint8)


def lookup(image, coords, outside):
    ok = np.isfinite(coords).all(1)
    xy = np.rint(np.where(ok[:,None],coords,0)).astype(int)
    x,y = xy.T
    inside = ok & (x>=0) & (y>=0) & (x<image.shape[1]) & (y<image.shape[0])
    out = np.full(len(xy),outside,float)
    out[inside] = image[y[inside],x[inside]]
    return out


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda:stream.read(1<<20),b""):
            h.update(buf)
    return h.hexdigest()


def calculate(observations, tracks_path, output, grid):
    cv2.setNumThreads(1)
    output.mkdir(parents=True,exist_ok=True)
    for name in ("entry.csv","metadata.json","optics.npz"):
        if (output/name).exists():
            raise FileExistsError(f"Use a fresh output directory. Found {output/name}")
    cal = json.loads((observations/"calibration.json").read_text(encoding="utf8"))
    blade = archive(observations/"blade_tracking.npz")
    sampling = archive(observations/"slip_geometry.npz")
    query = archive(observations/"queries.npz")
    reference = archive(observations/"reference_surface.npz")
    tracks = archive(tracks_path)
    frames = np.load(observations/"gray.npy", mmap_mode="r", allow_pickle=False)
    sel = sampling["local_index"]
    tips = blade["tip_xy"]
    if (not np.array_equal(tracks["point_ids"],query["point_ids"]) or
            not np.array_equal(tracks["source_frames"],blade["frame_id"]) or
            not np.array_equal(blade["frame_id"][sel],sampling["source_frame"]) or
            not np.all(np.diff(sel)>0) or sel[0]!=cal["contact_index"] or sel[-1]!=cal["reversal_index"]):
        raise ValueError("Mismatched point IDs, reference frame or loading interval")
    if cal["scale_um_px"]<=0 or not cal["scale_ok"]:
        raise ValueError("Conditional video scale did not pass its source checks")
    preprocess = FixedGridProcessor(grid_0915_config()) if grid=="0915" else np.asarray

    def image_at(i):
        return preprocess(frames[i])

    distance_to_surface = cal["surface_slope"]*tips[:,0]+cal["surface_intercept_px"]-tips[:,1]
    air_indices = np.flatnonzero((np.arange(len(tips))<sel[0]) & (distance_to_surface>50) & (tips[:,1]>77))
    optics, reserved = OpticalBlade.calibrate(image_at,tips,air_indices)
    air_mask = optics.contrast>=12
    signed = (cv2.distanceTransform(air_mask.astype("uint8"),cv2.DIST_L2,5)-
              cv2.distanceTransform((~air_mask).astype("uint8"),cv2.DIST_L2,5))
    seeds = query["seed_points"]
    s0 = np.nan
    observed_initial = np.nan
    initial_offset = np.nan
    rows = []
    for j, i in enumerate(sel):
        image = image_at(i)
        pose = optics.pose(image,tips[i])
        hit = visible_entry(image,pose,optics)
        entry, sensitivity,route = hit if hit else (np.full(2,np.nan),np.nan,"")
        row = dict(source_frame=int(blade["frame_id"][i]), time_s=blade["time_s"][i], travel_mm=blade["depth_mm"][i],
                   registered_tip_x=tips[i,0],registered_tip_y=tips[i,1],optical_tip_x=pose[0],optical_tip_y=pose[1],
                   visible_entry_x=entry[0],visible_entry_y=entry[1],method=route,entry_spread_px=sensitivity,
                   apparent_address_px=np.nan,entry_migration_um=np.nan,reference_normal_px=np.nan,
                   map_holdout_px=np.nan,map_radii_spread_px=np.nan)
        if hit:
            pos = tracks["positions"][i]
            seen = (tracks["source"][i]>0) & query["is_core_point"]
            if j==0:
                addr,depth = surface_address(reference,entry)
                skin = measured_skin(reference,seeds,query["surface_station"],query["depth_layer"],pos,seen)
                start = near_skin_path(skin,reference["surface_s_px"],entry,maximum_gap=6.)
                if start and abs(depth)<=6 and abs(start["address"]-addr)<=3:
                    observed_initial=start["address"]
            labels = read_labels(observations/"masks",i)
            support = (seen & (lookup(labels,pos,0)==1) & (pos[:,0]>=entry[0]-2)
                       & (lookup(signed,pos-pose+[RADIUS,TOP],-999.)<=1) & (query["surface_station"]>=0))
            mapped = entry_material_address(reference,seeds,pos,support,entry)
            if mapped:
                if j==0 and np.isfinite(observed_initial):
                    initial_offset = mapped["address"]-observed_initial
                    if abs(initial_offset)<=3.:
                        s0=mapped["address"]
                row.update(apparent_address_px=mapped["address"],reference_normal_px=mapped["reference_depth"],
                           map_holdout_px=mapped["holdout_px"],map_radii_spread_px=mapped["scale_spread"],
                           entry_migration_um=(mapped["address"]-s0)*cal["scale_um_px"])
        rows.append(row)
    false_air = sum(visible_entry(image_at(i),pt[1],optics) is not None for i,pt in reserved)
    with (output/"entry.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:"" if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v for k,v in row.items()})
    np.savez_compressed(output/"optics.npz",air_template=optics.template,heldout_air_indices=[i for i,_ in reserved])
    inputs = [observations/f for f in ("gray.npy","calibration.json","blade_tracking.npz","queries.npz",
                                        "reference_surface.npz","slip_geometry.npz")]
    meta=dict(trial=cal["case"],measurement="Original-surface address migration at a visible right-flank entry, conditional on the local material map.",
              sensitivity="Spread of optical boundary estimates in image pixels. This is not a confidence interval.",
              sample_count=len(rows),visible_points=sum(bool(r["method"]) for r in rows),
              conditional_amounts=int(sum(np.isfinite(r["entry_migration_um"]) for r in rows)),
              initial_address_px=float(s0) if np.isfinite(s0) else None,
              initial_skin_bracket_px=float(observed_initial) if np.isfinite(observed_initial) else None,
              initial_map_minus_skin_px=float(initial_offset) if np.isfinite(initial_offset) else None,
              scale_um_px=cal["scale_um_px"],scale_source="Nominal downward speed divided by exposed shaft speed in camera pixels/s",
              depth_reference=cal.get("relative_to"),down_speed_um_s=cal["speed_um_s"],
              grid=grid,heldout_air=len(reserved),false_entries_in_air=false_air,
              source_sha256={p.name:_digest(p) for p in inputs+[tracks_path]})
    (output/"metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf8")
    return meta


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations",required=True,type=Path,help="Calibrated case directory with gray.npy, masks, surface and blade observations")
    parser.add_argument("--tracks",required=True,type=Path,help="Loading-only fixed-ID tracks.npz")
    parser.add_argument("--out",required=True,type=Path,help="Fresh output directory")
    parser.add_argument("--grid",required=True,choices=("0915","none"),help="Acquisition grid treatment")
    args=parser.parse_args(argv)
    meta=calculate(args.observations,args.tracks,args.out,args.grid)
    print(f"{meta['trial']}: {meta['visible_points']} visible entries, {meta['conditional_amounts']} conditional migrations")
    return 0
