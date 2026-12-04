"""Full-cycle shaft measurements and noise checks on image-supported stationary background."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.analysis.rigid_blade_reference import UpperShaftReference
from src.workflows.vision_source import Trial, gray, load_arrays, write_json


def static_rois(trial, image):
    labels = trial.labels(0)
    grid = cv2.dilate(trial.grid.mask().astype(np.uint8),np.ones((25,25),np.uint8)) > 0
    y,x = np.indices(labels.shape)
    caption = (x>=890) & (y<=120)
    inside = (x>=15)&(x<labels.shape[1]-15)&(y>=15)&(y<labels.shape[0]-15)&~caption
    background = (labels == 0) & (y > 55) & (np.abs(x-trial.center[0]) > 65) & inside
    rubber = (labels == 1) & (np.hypot(x-trial.center[0],y-trial.center[1])*trial.mm > 2.5)
    out = []
    for mask in (background, rubber):
        interior = cv2.erode((mask&inside).astype(np.uint8),np.ones((29,29),np.uint8)).astype(bool) & ~grid
        if not out:
            photometric=interior & (x%12==0) & (y%12==0)
        pts = cv2.goodFeaturesToTrack(image,100,.03,14,mask=interior.astype(np.uint8),blockSize=7)
        pts = np.empty((0,2),np.float32) if pts is None else pts.reshape(-1,2)
        out.append(np.asarray([p for p in pts if cv2.getRectSubPix(image,(13,13),tuple(p)).std() >= 4],
                              np.float32).reshape(-1,2))
    return out,photometric


def shaft_run(trial, output):
    cap = cv2.VideoCapture(str(trial.movie))
    tip = load_arrays(trial.track/"geometry.npz")["tips_px"][0]
    shifts, scores, agreement, bands, gaps = [], [], [], [], []
    samples = [[],[]]
    background_dn=[]
    for i in range(len(trial.source)):
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"Early video EOF at retained image {i}")
        if i == 0:
            ref = UpperShaftReference(frame, tip)
            im0 = trial.grid(gray(frame))
            noise_points,background_sample = static_rois(trial, im0)
        shift, score, spread, n = ref.locate(frame)
        shifts.append(shift)
        scores.append(score)
        agreement.append(spread)
        bands.append(n)
        gap = np.nan
        if n and i < trial.contact+240:
            labels = trial.labels(i)
            if labels is not None:
                tx,ty = np.rint(tip+shift).astype(int)
                ya,yb = max(0,ty-15), min(len(labels),ty+110)
                stripes = labels[ya:yb,max(0,tx-3):tx+4]
                # Require both observed blade and rubber in the same native columns.
                sep = []
                for col in stripes.T:
                    steel, specimen = np.flatnonzero(col == 2), np.flatnonzero(col == 1)
                    if len(steel) and len(specimen) and specimen[-1] > steel[-1]:
                        below = specimen[specimen > steel[-1]]
                        sep.append(below[0]-steel[-1]-1)
                if len(sep) >= 3:
                    gap = float(np.median(sep))
        gaps.append(gap)
        if 0 < i < min(trial.contact//2,40):
            im = trial.grid(gray(frame))
            background_dn.extend(np.abs(im[background_sample].astype(np.int16)-im0[background_sample]).tolist())
            for j, pts in enumerate(noise_points):
                if not len(pts):
                    continue
                q, good, _ = cv2.calcOpticalFlowPyrLK(im0, im, pts, None, winSize=(19,19),maxLevel=2)
                back, good2, _ = cv2.calcOpticalFlowPyrLK(im, im0, q, None, winSize=(19,19),maxLevel=2)
                keep = good.ravel().astype(bool) & good2.ravel().astype(bool) & (np.linalg.norm(back-pts,axis=1)<.4)
                if keep.sum() >= 3:
                    samples[j].extend(np.linalg.norm(q[keep]-pts[keep],axis=1).tolist())
    cap.release()
    np.savez_compressed(output/"shaft.npz", shift_px=np.asarray(shifts), score=scores, agreement_px=agreement,
                        bands=bands,gap_px=gaps, tip_at_first=tip)
    noise={key:dict(initial_features=len(pts), accepted_samples=len(s),
               p95_px=float(np.percentile(s,95)) if s else None)
               for key,pts,s in zip(("background", "remote_precontact_rubber"),noise_points,samples)}
    noise["background_intensity"]=dict(samples=len(background_dn),sampled_pixels=int(background_sample.sum()),
                    p95_abs_change_dn=float(np.percentile(background_dn,95)) if background_dn else None)
    write_json(output/"static_noise.json",noise)
    print(trial.case, "rigid observations", np.count_nonzero(bands), "/", len(bands),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True)
    parser.add_argument("--case",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    cv2.setNumThreads(2)
    path=Path(args.output)
    path.mkdir(parents=True,exist_ok=True)
    if (path/"shaft.npz").exists():
        raise FileExistsError(path/"shaft.npz")
    shaft_run(Trial(args.archive,args.case),path)
